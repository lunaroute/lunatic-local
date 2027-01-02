//! Zero-NCCL PCIe-only `TP=1` / `TP=2` topology discovery, `PeerBarPush` vs. `HostMappedPush`
//! startup transport auto-tuner, and CUDA-Graph-capturable communication ring handles.

use crate::params::{
    PpPleGatherArgs, PpTransferArgs, Tp2AllReduceArgs, Tp2StepArgs, Tp2VocabRedArgs,
};
use crate::rdma::{discover_roce_rails, IbvLib, RdmaHostBuffer, RdmaMr, RdmaRail};
use crate::rdma_proxy::{
    rdma_dual_rail_threshold, RdmaMailbox, RdmaProxy, RdmaRailExchange, RdmaRingHandshake,
    RdmaRingLayout, RdmaSlotFlags, RdmaSlotRegion, RDMA_MAILBOX_BUF_BYTES, RDMA_MAX_RAILS,
    RDMA_MAX_REGIONS, RDMA_MAX_SLOTS,
};
use crate::runtime::{Context, Device, DeviceBuffer, Event, HostMappedBuffer, Kernels, LaunchConfig, Stream};
use anyhow::{bail, ensure, Context as _, Result};
use std::net::Ipv4Addr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub const TP2_RING_SLOTS: usize = 4;
pub const TP2_DEFAULT_SYNCS_PER_STEP: i32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpTransportMode {
    /// Direct PCIe BAR (or NVLink) posted writes into peer VRAM (`cuCtxEnablePeerAccess`).
    PeerBarPush,
    /// Universal PCIe fallback via cacheline-aligned pinned system RAM (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
    HostMappedPush,
    /// Two-node dual-rail RoCEv2 RDMA ring mirrored by a pinned CPU `RdmaProxy` thread.
    RdmaProxy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpBulkMode {
    /// SM posted-write AllReduce (`tp2_push_sum_bf16` / optional `tp2_push_sum_fp8`).
    DirectPush,
    /// Hardware Copy-Engine P2P DMA (`cuMemcpyPeerAsync`) with block-scaled FP8 E4M3 pack/unpack.
    PeerDmaFp8,
    /// Hardware Copy-Engine P2P DMA (`cuMemcpyPeerAsync`) with exact BF16 payloads.
    PeerDmaBf16,
    /// Hardware Copy-Engine Host-Staging DMA (`DtoH` -> flag -> `HtoD`) with FP8 E4M3 pack/unpack.
    HostDmaFp8,
    /// Hardware Copy-Engine Host-Staging DMA (`DtoH` -> flag -> `HtoD`) with exact BF16 payloads.
    HostDmaBf16,
}

/// Select the fastest bulk prefill AllReduce mode over `PeerBarPush` (NVLink 3.0 or PCIe P2P BAR)
/// across all three candidates: SM `DirectPush` (exact BF16), `PeerDmaBf16` (exact BF16 `cuMemcpyPeerAsync`),
/// and `PeerDmaFp8` (1.88x compressed `cuMemcpyPeerAsync`). Prefers exact BF16 whenever within 0.5 us of FP8.
pub fn pick_peer_bulk_mode(
    no_dma: bool,
    force_bf16: bool,
    direct_us: f64,
    peer_bf16_us: Option<f64>,
    peer_fp8_us: Option<f64>,
) -> TpBulkMode {
    if no_dma {
        return TpBulkMode::DirectPush;
    }
    let bf16_t = peer_bf16_us.unwrap_or(f64::INFINITY);
    let fp8_t = if force_bf16 { f64::INFINITY } else { peer_fp8_us.unwrap_or(f64::INFINITY) };
    let best_dma = bf16_t.min(fp8_t);
    if !best_dma.is_finite() || direct_us <= best_dma + 0.5 {
        return TpBulkMode::DirectPush;
    }
    if bf16_t <= fp8_t + 0.5 {
        TpBulkMode::PeerDmaBf16
    } else {
        TpBulkMode::PeerDmaFp8
    }
}
/// Select bulk prefill AllReduce path independently from small-vector decode transport.
pub fn pick_bulk_mode(
    transport: TpTransportMode,
    no_dma: bool,
    dma_bf16: bool,
    peer_dma_us: Option<f64>,
    direct_push_us: f64,
) -> TpBulkMode {
    if no_dma {
        return TpBulkMode::DirectPush;
    }
    match transport {
        TpTransportMode::HostMappedPush => {
            if dma_bf16 { TpBulkMode::HostDmaBf16 } else { TpBulkMode::HostDmaFp8 }
        }
        TpTransportMode::PeerBarPush => {
            if dma_bf16 {
                pick_peer_bulk_mode(false, true, direct_push_us, peer_dma_us, None)
            } else {
                pick_peer_bulk_mode(false, false, direct_push_us, None, peer_dma_us)
            }
        }
        TpTransportMode::RdmaProxy => TpBulkMode::DirectPush,
    }
}

fn default_dma_min_elems() -> usize {
    std::env::var("LUNATIC_TP_DMA_MIN_ELEMS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.max(1024).next_multiple_of(32))
        .unwrap_or(65_536)
}

/// Ring slot index for micro-benchmark iteration `iter` (cycles `0..TP2_RING_SLOTS` so consecutive
/// iterations never collide on the same peer inbox slot).
pub fn bench_ring_sync_idx(iter: usize) -> i32 {
    (iter & (TP2_RING_SLOTS - 1)) as i32
}

/// Choose `(rows, hidden)` for the startup bulk-prefill transport benchmark so the benchmarked
/// payload always meets `>= dma_min_elems` and fits inside `slot_stride_elems`.
pub fn bulk_bench_shape(slot_stride_elems: usize, dma_min_elems: usize) -> Option<(usize, usize)> {
    const BULK_HIDDEN: usize = 2048;
    let preferred = if slot_stride_elems >= 128 * BULK_HIDDEN {
        128 * BULK_HIDDEN
    } else {
        64 * BULK_HIDDEN
    };
    let target = dma_min_elems.max(preferred);
    let rows = target.div_ceil(BULK_HIDDEN).max(1);
    if rows.saturating_mul(BULK_HIDDEN) <= slot_stride_elems {
        Some((rows, BULK_HIDDEN))
    } else {
        None
    }
}

/// Score PCIe proximity of two `"DDDD:BB:DD.F"` bus IDs (higher = closer on the same PCIe root complex / quadrant).
pub fn pcie_pair_affinity_score(bus_a: &str, bus_b: &str) -> u32 {
    let parse_dom_bus = |s: &str| -> Option<(u32, u32)> {
        let mut it = s.trim().split(':');
        let dom = u32::from_str_radix(it.next()?, 16).ok()?;
        let bus = u32::from_str_radix(it.next()?, 16).ok()?;
        Some((dom, bus))
    };
    let (Some((da, ba)), Some((db, bb))) = (parse_dom_bus(bus_a), parse_dom_bus(bus_b)) else {
        return 0;
    };
    if da != db {
        return 1;
    }
    let diff = ba.abs_diff(bb);
    // On AMD EPYC 4-quadrant systems (`01/02`, `46/47`, `81/82`, `c1/c2`), quadrants span 0x40 bus numbers
    // and co-quadrant root ports differ by 1..=8 bus numbers!
    let same_quadrant = (ba >> 5) == (bb >> 5);
    let base = if same_quadrant { 1_000 } else { 100 };
    base + 256u32.saturating_sub(diff)
}

/// Pick the best 2-GPU PCIe pair from `(ordinal, pci_bus_id)` candidates.
pub fn pick_best_pcie_pair(candidates: &[(usize, String)]) -> Option<[usize; 2]> {
    if candidates.len() < 2 {
        return None;
    }
    let mut best: Option<(u32, [usize; 2])> = None;
    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let score = pcie_pair_affinity_score(&candidates[i].1, &candidates[j].1);
            let pair = [candidates[i].0, candidates[j].0];
            if best.is_none_or(|(bs, _)| score > bs) {
                best = Some((score, pair));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Pick the best 2-GPU pair preferring direct NVLink/P2P (`p2p_ranks` lower = faster),
/// breaking ties with PCIe bus proximity (`pcie_pair_affinity_score`).
pub fn pick_best_tp2_pair(candidates: &[(usize, String)], p2p_ranks: &[(usize, usize, i32)]) -> Option<[usize; 2]> {
    pick_tp_pair(candidates, p2p_ranks, &[])
}

// Host-staged collectives run at the speed of the narrowest link. Use
// negotiated width but not current_link_speed (GPUs downclock when idle).
fn link_widths(candidates: &[(usize, String)]) -> Vec<(usize, u32)> {
    candidates.iter().map(|(ord, bus)| {
        let path = format!("/sys/bus/pci/devices/{}/current_link_width", bus.to_ascii_lowercase());
        let width = std::fs::read_to_string(path).ok()?.trim().parse().ok()?;
        Some((*ord, width))
    }).collect::<Option<Vec<_>>>().unwrap_or_default()
}

fn pick_tp_pair(
    candidates: &[(usize, String)],
    p2p_ranks: &[(usize, usize, i32)],
    widths: &[(usize, u32)],
) -> Option<[usize; 2]> {
    if candidates.len() < 2 {
        return None;
    }
    let find_rank = |a: usize, b: usize| -> Option<i32> {
        p2p_ranks
            .iter()
            .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
            .map(|&(_, _, r)| r)
    };
    let width = |ord| widths.iter().find(|&&(i, _)| i == ord).map_or(0, |&(_, w)| w);
    let mut best = None;
    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let (oa, ba) = (&candidates[i].0, &candidates[i].1);
            let (ob, bb) = (&candidates[j].0, &candidates[j].1);
            let pcie = pcie_pair_affinity_score(ba, bb);
            let key = match find_rank(*oa, *ob) {
                Some(r) => (1u8, i32::MAX.saturating_sub(r), 0, pcie),
                None => (0u8, 0i32, width(*oa).min(width(*ob)), pcie),
            };
            if best.is_none_or(|(bk, _)| key > bk) {
                best = Some((key, [*oa, *ob]));
            }
        }
    }
    best.map(|(_, p)| p)
}

#[test]
fn host_staging_prefers_wide_pairs_but_preserves_p2p_priority() {
    let cards = [(0, "0000:01:00.0".into()), (1, "0000:02:00.0".into()),
                 (2, "0000:81:00.0".into()), (3, "0000:82:00.0".into())];
    let widths = [(0, 16), (1, 8), (2, 16), (3, 16)];
    assert_eq!(pick_tp_pair(&cards, &[], &widths), Some([2, 3]));
    assert_eq!(pick_tp_pair(&cards, &[(0, 1, 0)], &widths), Some([0, 1]));
    assert_eq!(pick_tp_pair(&cards, &[], &[]), Some([0, 1]));
}

/// Resolve TP=1/2/4 from optional `--devices` / `LUNATIC_DEVICES` or NVLink/PCIe topology.
pub fn resolve_tp_devices(tp_size: usize, explicit_devices: Option<&str>) -> Result<Vec<Device>> {
    ensure!(
        matches!(tp_size, 1 | 2 | 4),
        "only TP=1, TP=2 and TP=4 are supported (got TP={tp_size})"
    );
    let env_devs = std::env::var("LUNATIC_DEVICES").ok();
    let spec = explicit_devices.or(env_devs.as_deref()).map(str::trim).filter(|s| !s.is_empty());

    if let Some(s) = spec {
        let ords: Vec<usize> = s
            .split(',')
            .map(|p| p.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("invalid --devices list {s:?}: {e}"))?;
        ensure!(
            ords.len() == tp_size,
            "--devices {s:?} specifies {} device(s), but --tp {tp_size} requires {tp_size}",
            ords.len()
        );
        let mut uniq = ords.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() != ords.len() {
            bail!("--tp {tp_size} requires distinct GPU ordinals, got {:?}", ords);
        }
        return ords.into_iter().map(Device::get).collect();
    }

    if tp_size == 1 {
        return Ok(vec![Device::get(0)?]);
    }

    let count = Device::count()?;
    ensure!(count >= tp_size, "--tp {tp_size} requested, but only {count} CUDA GPU(s) detected");
    let mut devs = Vec::with_capacity(count);
    let mut cands = Vec::with_capacity(count);
    for ord in 0..count {
        let d = Device::get(ord)?;
        if d.sm()?.cc_num() >= 80 {
            let bus = d.pci_bus_id().unwrap_or_default();
            cands.push((ord, bus));
            devs.push(d);
        }
    }
    ensure!(
        cands.len() >= tp_size,
        "--tp {tp_size} requires {tp_size} sm_80+ CUDA GPUs, but only {} found",
        cands.len()
    );
    let mut p2p_ranks = Vec::new();
    for i in 0..devs.len() {
        for j in (i + 1)..devs.len() {
            if let Some(rank) = devs[i].p2p_perf_rank(&devs[j]) {
                p2p_ranks.push((devs[i].ordinal(), devs[j].ordinal(), rank));
            }
        }
    }
    // Fall back to proximity alone if sysfs is unavailable for any card.
    let widths = link_widths(&cands);
    let mut remaining = cands;
    let mut chosen: Vec<usize> = Vec::with_capacity(tp_size);
    while chosen.len() < tp_size {
        let pair = pick_tp_pair(&remaining, &p2p_ranks, &widths)
            .ok_or_else(|| anyhow::anyhow!("failed to pair {tp_size} CUDA GPUs for TP"))?;
        remaining.retain(|(ord, _)| *ord != pair[0] && *ord != pair[1]);
        chosen.extend_from_slice(&pair);
    }
    chosen.into_iter().map(Device::get).collect()
}

/// Resolve `pp_size` pipeline stages × `tp_size` (`1` or `2`) tensor-parallel devices (`total = pp_size * tp_size`).
/// When `--devices` is omitted and `tp_size == 2`, greedily pairs co-quadrant NVLink/PHB GPUs via `pick_best_tp2_pair`
/// (e.g. `[(0,1), (2,3), (4,5), (6,7)]` on 8× RTX 3090 EPYC, `[(0,1), (3,4), (5,6)]` on 7-GPU EPYC).
pub fn resolve_pp_tp_devices(
    pp_size: usize,
    tp_size: usize,
    explicit_devices: Option<&str>,
) -> Result<Vec<Vec<Device>>> {
    ensure!((1..=8).contains(&pp_size), "unsupported --pp {pp_size} (expected 1..=8)");
    ensure!(tp_size == 1 || tp_size == 2, "only TP=1 and TP=2 are supported (got TP={tp_size})");
    let total = pp_size * tp_size;
    let env_devs = std::env::var("LUNATIC_DEVICES").ok();
    let spec = explicit_devices.or(env_devs.as_deref()).map(str::trim).filter(|s| !s.is_empty());

    if let Some(s) = spec {
        let ords: Vec<usize> = s
            .split(',')
            .map(|p| p.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("invalid --devices list {s:?}: {e}"))?;
        ensure!(
            ords.len() == total,
            "--devices {s:?} specifies {} device(s), but --pp {pp_size} --tp {tp_size} requires {total}",
            ords.len()
        );
        let mut stages = Vec::with_capacity(pp_size);
        for chunk in ords.chunks_exact(tp_size) {
            if tp_size == 2 && chunk[0] == chunk[1] {
                bail!("--tp 2 stage requires two distinct GPU ordinals, got {:?}", chunk);
            }
            let mut stage_devs = Vec::with_capacity(tp_size);
            for &ord in chunk {
                stage_devs.push(Device::get(ord)?);
            }
            stages.push(stage_devs);
        }
        return Ok(stages);
    }

    if pp_size == 1 {
        return Ok(vec![resolve_tp_devices(tp_size, None)?]);
    }

    let count = Device::count()?;
    ensure!(
        count >= total,
        "--pp {pp_size} --tp {tp_size} requires {total} CUDA GPUs, but only {count} detected"
    );
    let mut devs = Vec::with_capacity(count);
    let mut cands = Vec::with_capacity(count);
    for ord in 0..count {
        let d = Device::get(ord)?;
        if d.sm()?.cc_num() >= 80 {
            let bus = d.pci_bus_id().unwrap_or_default();
            cands.push((ord, bus));
            devs.push(d);
        }
    }
    ensure!(
        cands.len() >= total,
        "--pp {pp_size} --tp {tp_size} requires {total} sm_80+ GPUs, but only {} found",
        cands.len()
    );
    if tp_size == 1 {
        return Ok(cands
            .into_iter()
            .take(pp_size)
            .map(|(ord, _)| Ok(vec![Device::get(ord)?]))
            .collect::<Result<Vec<_>>>()?);
    }

    let mut p2p_ranks = Vec::new();
    for i in 0..devs.len() {
        for j in (i + 1)..devs.len() {
            if let Some(rank) = devs[i].p2p_perf_rank(&devs[j]) {
                p2p_ranks.push((devs[i].ordinal(), devs[j].ordinal(), rank));
            }
        }
    }
    let mut remaining = cands;
    let mut stages = Vec::with_capacity(pp_size);
    for _ in 0..pp_size {
        let pair = pick_best_tp2_pair(&remaining, &p2p_ranks)
            .ok_or_else(|| anyhow::anyhow!("failed to pair {pp_size}x TP=2 stages"))?;
        remaining.retain(|(ord, _)| *ord != pair[0] && *ord != pair[1]);
        stages.push(vec![Device::get(pair[0])?, Device::get(pair[1])?]);
    }
    Ok(stages)
}

/// Per-rank device pointers bound into `tp_comm.cu` kernels (valid across CUDA Graph captures).
#[derive(Clone)]
pub struct TpRankEndpoints {
    pub rank: usize,
    pub n_ranks: usize,
    pub mode: TpTransportMode,
    pub bulk_mode: TpBulkMode,
    pub dma_min_elems: usize,
    pub local_ctx_raw: usize,
    pub peer_ctx_raw: usize,
    pub state_ptr: u64,
    pub remote_inbox_base: u64,
    pub local_inbox_base: u64,
    pub remote_inbox_host: usize,
    pub local_inbox_host: usize,
    pub dma_stage_ptr: u64,
    pub dma_stage_bytes: usize,
    pub dma_rx_stream: Option<Arc<Stream>>,
    pub dma_ev_start: Option<Arc<Event>>,
    pub dma_ev_done: Option<Arc<Event>>,
    pub remote_flags: u64,
    pub local_flags: u64,
    pub remote_pkt_base: u64,
    pub local_pkt_base: u64,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
    pub rdma_fp8: bool,
}

impl TpRankEndpoints {
    pub fn launch_begin_step(&self, kernels: &Kernels, stream: &Stream) -> Result<()> {
        let mut a = Tp2StepArgs { state: self.state_ptr };
        unsafe { kernels.launch("tp2_begin_step", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_allreduce_bf16(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_in: u64,
        residual_in: u64,
        norm_w: u64,
        sum_out: u64,
        norm_out: u64,
        q8_out: u64,
        q8_ds_out: u64,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let total = rows * hidden;
        ensure!(
            total <= self.slot_stride_elems,
            "TP={} AllReduce payload {} elems exceeds ring slot capacity {}",
            self.n_ranks,
            total,
            self.slot_stride_elems
        );
        if self.n_ranks == 4 {
            let mut a = Tp2AllReduceArgs {
                state: self.state_ptr,
                local_in,
                residual_in,
                norm_w,
                remote_inbox_base: self.remote_inbox_base,
                local_inbox_base: 0,
                remote_flags: self.remote_flags,
                local_flags: self.rank as u64,
                sum_out,
                norm_out,
                q8_out,
                q8_ds_out,
                rows: rows as i32,
                hidden: hidden as i32,
                slot_stride_elems: self.slot_stride_elems as i32,
                sync_idx,
                syncs_per_step: self.syncs_per_step,
                eps,
            };
            let can_dma = self.bulk_mode == TpBulkMode::HostDmaFp8
                && norm_w == 0
                && eps >= 0.0
                && (total & 31) == 0
                && total >= self.dma_min_elems
                && self.remote_inbox_host != 0
                && self.dma_stage_ptr != 0;
            if can_dma {
                let n_b32 = total / 32;
                let slot = (sync_idx as usize) & (TP2_RING_SLOTS - 1);
                let slot_rank_bytes = self.slot_stride_elems * 2;
                let max_ctas = kernels.sm_count.max(1);

                // 2-Stage GPU Reduce-Scatter + All-Gather (`(total & 127) == 0`): cuts PCIe RX traffic in HALF
                // (`0.75x + 0.25x = 1.00x` TX + `0.75x + 0.75x = 1.50x` RX vs `1.00x` TX + `3.00x` RX broadcast!).
                if (total & 127) == 0
                    && total >= 65_536
                    && std::env::var("LUNATIC_TP4_RS_AG").ok().as_deref() != Some("0")
                {
                    let q_b32 = n_b32 / 4;
                    let q_raw_bytes = ((q_b32 * 34) + 15) & !15;
                    let q_stride = (q_raw_bytes + 255) & !255;
                    if 8 * q_stride <= self.dma_stage_bytes && 5 * q_stride <= slot_rank_bytes {
                        let dma_tx = self.dma_stage_ptr;                       // [4, q_stride]
                        let dma_rx = self.dma_stage_ptr + (4 * q_stride) as u64; // [3, q_stride]
                        let dma_red = self.dma_stage_ptr + (7 * q_stride) as u64; // [1, q_stride]
                        let own_host_base = self.remote_inbox_host + (slot * 4 + self.rank) * slot_rank_bytes;
                        let ctas_full = (n_b32 as u32).div_ceil(8 * 4).clamp(1, max_ctas);
                        let ctas_q = (q_b32 as u32).div_ceil(8 * 4).clamp(1, max_ctas);
                        let ctas_3q = ((3 * q_b32) as u32).div_ceil(8 * 4).clamp(1, max_ctas);

                        let mut pa = a;
                        pa.remote_inbox_base = dma_tx;
                        pa.slot_stride_elems = q_stride as i32;

                        let mut f0 = a;
                        f0.sync_idx = sync_idx; // sub = 0
                        let mut f1 = a;
                        f1.sync_idx = sync_idx | (1 << 16); // sub = 1

                        let mut rsa = a;
                        rsa.remote_inbox_base = dma_tx + (self.rank * q_stride) as u64;
                        rsa.local_inbox_base = dma_rx;
                        rsa.norm_out = dma_red;
                        rsa.slot_stride_elems = q_stride as i32;

                        let mut aga = a;
                        aga.local_inbox_base = dma_rx;
                        aga.slot_stride_elems = q_stride as i32;

                        unsafe {
                            // 1. Pack 4 quarters + DtoH ONLY the 3 peer quarters (coalescing contiguous ranges!)
                            kernels.launch("tp4_dma_pack_fp8_q4", &LaunchConfig::new([ctas_full, 1, 1], [256, 1, 1], stream), &mut pa)?;
                            if self.rank > 0 {
                                crate::runtime::copy_dtoh_raw_async(
                                    own_host_base as *mut u8,
                                    dma_tx,
                                    self.rank * q_stride,
                                    stream,
                                )?;
                            }
                            if self.rank < 3 {
                                let hi_off = (self.rank + 1) * q_stride;
                                crate::runtime::copy_dtoh_raw_async(
                                    (own_host_base + hi_off) as *mut u8,
                                    dma_tx + hi_off as u64,
                                    (3 - self.rank) * q_stride,
                                    stream,
                                )?;
                            }
                            kernels.launch("tp4_dma_sync_flag_sub", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut f0)?;

                            // 2. HtoD ONLY quarter `self.rank` from each of the 3 peers -> sum + repack reduced quarter!
                            let mut pi = 0usize;
                            for src in 0..4 {
                                if src == self.rank {
                                    continue;
                                }
                                let peer_q = (self.remote_inbox_host + (slot * 4 + src) * slot_rank_bytes + self.rank * q_stride) as *const u8;
                                crate::runtime::copy_htod_raw_async(
                                    dma_rx + (pi * q_stride) as u64,
                                    peer_q,
                                    q_raw_bytes,
                                    stream,
                                )?;
                                pi += 1;
                            }
                            kernels.launch("tp4_dma_rs_sum_repack_fp8", &LaunchConfig::new([ctas_q, 1, 1], [256, 1, 1], stream), &mut rsa)?;

                            // 3. All-Gather: DtoH reduced quarter `self.rank` into disjoint offset `4 * q_stride`, sync, HtoD 3 peer reduced quarters!
                            crate::runtime::copy_dtoh_raw_async(
                                (own_host_base + 4 * q_stride) as *mut u8,
                                dma_red,
                                q_raw_bytes,
                                stream,
                            )?;
                            kernels.launch("tp4_dma_sync_flag_sub", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut f1)?;
                            let mut pi = 0usize;
                            for src in 0..4 {
                                if src == self.rank {
                                    continue;
                                }
                                let peer_red = (self.remote_inbox_host + (slot * 4 + src) * slot_rank_bytes + 4 * q_stride) as *const u8;
                                crate::runtime::copy_htod_raw_async(
                                    dma_rx + (pi * q_stride) as u64,
                                    peer_red,
                                    q_raw_bytes,
                                    stream,
                                )?;
                                pi += 1;
                            }
                            kernels.launch("tp4_dma_ag_unpack_fp8", &LaunchConfig::new([ctas_3q, 1, 1], [256, 1, 1], stream), &mut aga)?;
                        }
                        return Ok(());
                    }
                }

                let pack_bytes = ((n_b32 * 34) + 15) & !15;
                let stage_stride = (pack_bytes + 255) & !255;
                if 4 * stage_stride <= self.dma_stage_bytes && pack_bytes <= slot_rank_bytes {
                    let ctas = (n_b32 as u32).div_ceil(8 * 4).clamp(1, max_ctas);
                    let dma_tx = self.dma_stage_ptr;
                    let dma_rx = self.dma_stage_ptr + stage_stride as u64;
                    let own_host = (self.remote_inbox_host + (slot * 4 + self.rank) * slot_rank_bytes) as *mut u8;
                    let mut pa = a;
                    pa.remote_inbox_base = dma_tx;
                    let mut ua = a;
                    ua.remote_inbox_base = dma_tx;
                    ua.local_inbox_base = dma_rx;
                    ua.slot_stride_elems = stage_stride as i32;
                    unsafe {
                        kernels.launch("tp2_dma_pack_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut pa)?;
                        crate::runtime::copy_dtoh_raw_async(own_host, dma_tx, pack_bytes, stream)?;
                        kernels.launch("tp4_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                        let mut pi = 0usize;
                        for src in 0..4 {
                            if src == self.rank {
                                continue;
                            }
                            let peer_host = (self.remote_inbox_host + (slot * 4 + src) * slot_rank_bytes) as *const u8;
                            crate::runtime::copy_htod_raw_async(
                                dma_rx + (pi * stage_stride) as u64,
                                peer_host,
                                pack_bytes,
                                stream,
                            )?;
                            pi += 1;
                        }
                        kernels.launch("tp4_dma_unpack_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut ua)?;
                    }
                    return Ok(());
                }
            }
            let ctas = if norm_w != 0 || eps < 0.0 || total <= 65_536 {
                1u32
            } else {
                (total as u32).div_ceil(8 * 256 * 2).clamp(1, 64)
            };
            let tpb = if ctas == 1 && rows == 1 && hidden >= 4096 { 512u32 } else { 256u32 };
            let kname = if ctas == 1 && std::env::var("LUNATIC_AR_FAST_FENCE").ok().as_deref() != Some("0") {
                "tp4_push_sum_bf16_fast"
            } else {
                "tp4_push_sum_bf16"
            };
            let cfg = crate::qsc_cuda::pdl_cfg([ctas, 1, 1], [tpb, 1, 1], stream, ctas == 1);
            return unsafe { kernels.launch(kname, &cfg, &mut a) };
        }
        let mut a = Tp2AllReduceArgs {
            state: self.state_ptr,
            local_in,
            residual_in,
            norm_w,
            remote_inbox_base: self.remote_inbox_base,
            local_inbox_base: self.local_inbox_base,
            remote_flags: self.remote_flags,
            local_flags: self.local_flags,
            sum_out,
            norm_out,
            q8_out,
            q8_ds_out,
            rows: rows as i32,
            hidden: hidden as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            eps,
        };
        // Hardware DMA Copy-Engine bulk prefill AllReduce (`total >= dma_min_elems`, non-graphed prefill):
        // Strictly gated off for fused RMSNorm / F32-residual (`norm_w != 0 || eps < 0.0`) and decode/verify
        // (`total < dma_min_elems`), so all CUDA-Graphed decode paths stay on single-CTA in-graph `tp2_push_sum_bf16`.
        let can_dma = self.bulk_mode != TpBulkMode::DirectPush
            && norm_w == 0
            && eps >= 0.0
            && (total & 31) == 0
            && total >= self.dma_min_elems;
        if can_dma {
            let slot = (sync_idx as usize) & (TP2_RING_SLOTS - 1);
            let slot_byte_off = slot * self.slot_stride_elems * 2;
            let n_b32 = total / 32;
            let max_ctas = kernels.sm_count.max(1);
            let ctas = (n_b32 as u32).div_ceil(8 * 4).clamp(1, max_ctas);
            let c8 = ((total / 8) as u32).div_ceil(256).clamp(1, max_ctas);
            let pack_bytes = ((n_b32 * 34) + 15) & !15;

            match self.bulk_mode {
                TpBulkMode::HostDmaBf16
                    if self.remote_inbox_host != 0 && self.local_inbox_host != 0 && self.dma_stage_ptr != 0 =>
                {
                    let rem_host = (self.remote_inbox_host + slot_byte_off) as *mut u8;
                    let loc_host = (self.local_inbox_host + slot_byte_off) as *const u8;
                    let bytes = total * 2;
                    let mut sa = a;
                    sa.local_inbox_base = self.dma_stage_ptr;
                    unsafe {
                        crate::runtime::copy_dtoh_raw_async(rem_host, local_in, bytes, stream)?;
                        kernels.launch("tp2_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                        crate::runtime::copy_htod_raw_async(self.dma_stage_ptr, loc_host, bytes, stream)?;
                        kernels.launch("tp2_dma_sum_bf16", &LaunchConfig::new([c8, 1, 1], [256, 1, 1], stream), &mut sa)?;
                    }
                    return Ok(());
                }
                TpBulkMode::HostDmaFp8
                    if self.remote_inbox_host != 0 && self.local_inbox_host != 0 && self.dma_stage_ptr != 0 =>
                {
                    let rem_host = (self.remote_inbox_host + slot_byte_off) as *mut u8;
                    let loc_host = (self.local_inbox_host + slot_byte_off) as *const u8;
                    let rx_stage_off = (pack_bytes + 255) & !255;
                    let use_pipe = total >= 131_072
                        && rx_stage_off + pack_bytes <= self.dma_stage_bytes
                        && self.dma_rx_stream.is_some()
                        && std::env::var("LUNATIC_TP_DMA_PIPE").ok().as_deref() != Some("0");
                    if use_pipe {
                        // Wave 4B: Full-Duplex 4-Slice Pipelined PCIe Gen4 DMA AllReduce!
                        // Overlaps TX `DtoH(slice s+1)` on `stream` with RX `HtoD(slice s)` on `dma_rx_stream`
                        // using disjoint `dma_tx` and `dma_rx` staging halves (zero race, zero CPU sync!).
                        let rx_stream = self.dma_rx_stream.as_ref().unwrap();
                        let ev_start = self.dma_ev_start.as_ref().unwrap();
                        let ev_done = self.dma_ev_done.as_ref().unwrap();
                        let dma_tx = self.dma_stage_ptr;
                        let dma_rx = self.dma_stage_ptr + rx_stage_off as u64;
                        let mut pa = a;
                        pa.remote_inbox_base = dma_tx;
                        let mut ua = a;
                        ua.local_inbox_base = dma_rx;

                        const N_SLICES: usize = 4;
                        let slice_bytes = (pack_bytes / N_SLICES) & !255;
                        unsafe {
                            kernels.launch("tp2_dma_pack_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut pa)?;
                            ev_start.record(stream)?;
                            ev_start.wait_on(rx_stream)?;

                            for s in 0..N_SLICES {
                                let off = s * slice_bytes;
                                let len = if s + 1 == N_SLICES { pack_bytes - off } else { slice_bytes };
                                let mut fa = a;
                                fa.sync_idx = sync_idx | ((s as i32) << 16);
                                crate::runtime::copy_dtoh_raw_async(rem_host.add(off), dma_tx + off as u64, len, stream)?;
                                kernels.launch("tp2_dma_signal_sub", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut fa)?;
                                kernels.launch("tp2_dma_wait_sub", &LaunchConfig::new([1, 1, 1], [1, 1, 1], rx_stream), &mut fa)?;
                                crate::runtime::copy_htod_raw_async(dma_rx + off as u64, loc_host.add(off), len, rx_stream)?;
                            }
                            ev_done.record(rx_stream)?;
                            ev_done.wait_on(stream)?;
                            kernels.launch("tp2_dma_unpack_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut ua)?;
                        }
                        return Ok(());
                    }
                    let mut pa = a;
                    pa.remote_inbox_base = self.dma_stage_ptr;
                    let mut ua = a;
                    ua.local_inbox_base = self.dma_stage_ptr;
                    unsafe {
                        kernels.launch("tp2_dma_pack_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut pa)?;
                        crate::runtime::copy_dtoh_raw_async(rem_host, self.dma_stage_ptr, pack_bytes, stream)?;
                        kernels.launch("tp2_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                        crate::runtime::copy_htod_raw_async(self.dma_stage_ptr, loc_host, pack_bytes, stream)?;
                        kernels.launch("tp2_dma_unpack_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut ua)?;
                    }
                    return Ok(());
                }
                TpBulkMode::PeerDmaBf16 if self.peer_ctx_raw != 0 && self.local_ctx_raw != 0 => {
                    let rem_slot = self.remote_inbox_base + slot_byte_off as u64;
                    let loc_slot = self.local_inbox_base + slot_byte_off as u64;
                    let bytes = total * 2;
                    let mut sa = a;
                    sa.local_inbox_base = loc_slot;
                    unsafe {
                        crate::runtime::copy_peer_raw_async(
                            rem_slot,
                            self.peer_ctx_raw,
                            local_in,
                            self.local_ctx_raw,
                            bytes,
                            stream,
                        )?;
                        kernels.launch("tp2_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                        kernels.launch("tp2_dma_sum_bf16", &LaunchConfig::new([c8, 1, 1], [256, 1, 1], stream), &mut sa)?;
                    }
                    return Ok(());
                }
                TpBulkMode::PeerDmaFp8
                    if self.peer_ctx_raw != 0 && self.local_ctx_raw != 0 && self.dma_stage_ptr != 0 =>
                {
                    let rem_slot = self.remote_inbox_base + slot_byte_off as u64;
                    let loc_slot = self.local_inbox_base + slot_byte_off as u64;
                    let mut pa = a;
                    pa.remote_inbox_base = self.dma_stage_ptr;
                    let mut ua = a;
                    ua.local_inbox_base = loc_slot;
                    unsafe {
                        kernels.launch("tp2_dma_pack_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut pa)?;
                        crate::runtime::copy_peer_raw_async(
                            rem_slot,
                            self.peer_ctx_raw,
                            self.dma_stage_ptr,
                            self.local_ctx_raw,
                            pack_bytes,
                            stream,
                        )?;
                        kernels.launch("tp2_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                        kernels.launch("tp2_dma_unpack_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut ua)?;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }

        let max_bulk_ctas = if self.mode == TpTransportMode::RdmaProxy {
            std::env::var("LUNATIC_RDMA_MAX_CTAS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or((kernels.sm_count / 2).clamp(1, 24))
                .max(1)
        } else {
            64u32
        };

        // Optional SM-polled block-scaled FP8 E4M3 PCIe/RDMA AllReduce (`LUNATIC_TP_FP8_AR=1`,
        // or `LUNATIC_RDMA_FP8=1` synchronized across ranks via `RdmaRingHandshake`).
        let use_fp8 = norm_w == 0
            && eps >= 0.0
            && (total & 31) == 0
            && total >= 16_384
            && (self.rdma_fp8
                || std::env::var("LUNATIC_TP_FP8_AR").ok().as_deref() == Some("1"));
        if use_fp8 {
            let n_b32 = (total / 32) as u32;
            let ctas = n_b32.div_ceil(8 * 4).clamp(1, max_bulk_ctas);
            return unsafe {
                kernels.launch("tp2_push_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut a)
            };
        }
        // Multi-CTA register-cached fast AllReduce (`LUNATIC_TP2_MULTICTA_PUSH`, default ON):
        // tiles `n_u4 <= 8 * 1024` across `1..=8` CTAs so `w=7..15` verify pushes/pulls concurrently
        // across multiple SMs over PCIe with zero `fence.sc.sys` and zero `local_in` re-reads.
        let multi_push = norm_w == 0
            && residual_in == 0
            && eps >= 0.0
            && (total & 7) == 0
            && total <= 65_536
            && std::env::var("LUNATIC_TP2_MULTICTA_PUSH").ok().as_deref() != Some("0");
        let ctas = if multi_push {
            ((total / 8) as u32).div_ceil(1024).clamp(1, 8)
        } else if norm_w != 0 || eps < 0.0 || total <= 65_536 {
            1u32
        } else {
            (total as u32).div_ceil(8 * 256 * 2).clamp(1, max_bulk_ctas)
        };
        let tpb = if ctas == 1 && rows == 1 && hidden >= 4096 { 512u32 } else { 256u32 };
        let kname = if (ctas == 1 || multi_push)
            && std::env::var("LUNATIC_AR_FAST_FENCE").ok().as_deref() != Some("0")
        {
            "tp2_push_sum_bf16_fast"
        } else {
            "tp2_push_sum_bf16"
        };
        unsafe { kernels.launch(kname, &LaunchConfig::new([ctas, 1, 1], [tpb, 1, 1], stream), &mut a) }
    }

    /// Fused BF16 AllReduce + 4-stream HC combine + optional RMSNorm/Q8 (`hc == 4`,
    /// `hidden % 128 == 0`, `hidden <= 4096`). `LUNATIC_FUSED_AR_HC=1` keeps the existing
    /// single-CTA path for rows 1..=4. Rows 5..=8 default to row-parallel consumers on
    /// sm_86 with hidden=2048 and HostMappedPush. `LUNATIC_Q4_FUSED_AR_HC8=0` disables this, `=1` forces other
    /// supported shapes. Set flags identically on both ranks before graph capture.
    /// The grid must fit on the device (at least one SM per CTA); a single producer CTA
    /// publishes the complete small payload. No PDL overlap or changed arithmetic.
    /// Returns `Ok(true)` if launched, `Ok(false)` when caller should run unfused AllReduce + HC combine/norm.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_allreduce_hc_combine_norm_q8(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_in: u64,
        inject_w: u64,
        res_hc: u64,
        norm_w: u64,
        out_f32: u64,
        out_bf16: u64,
        out_q8: u64,
        out_ds: u64,
        rows: usize,
        hidden: usize,
        hc: usize,
        eps: f32,
    ) -> Result<bool> {
        let row_parallel = (5..=8).contains(&rows)
            && match std::env::var("LUNATIC_Q4_FUSED_AR_HC8").as_deref() {
                Ok("1") => true,
                Ok(_) => false,
                Err(_) => kernels.sm == crate::runtime::Sm::Sm86 && hidden == 2048
                    && self.mode == TpTransportMode::HostMappedPush,
            };
        let enabled = if row_parallel {
            kernels.sm_count as usize >= rows
        } else {
            (1..=4).contains(&rows)
                && std::env::var("LUNATIC_FUSED_AR_HC").ok().as_deref() == Some("1")
        };
        let Some(total) = rows.checked_mul(hidden) else { return Ok(false) };
        if !enabled
            || self.n_ranks != 2
            || hc != 4
            || hidden == 0
            || (hidden & 127) != 0
            || hidden > 4096
            || (row_parallel && norm_w != 0 && hidden > 2560)
            || out_bf16 != 0
            || total > self.slot_stride_elems
        {
            return Ok(false);
        }
        let mut a = Tp2AllReduceArgs {
            state: self.state_ptr,
            local_in,
            residual_in: inject_w,
            norm_w,
            remote_inbox_base: self.remote_inbox_base,
            local_inbox_base: self.local_inbox_base,
            remote_flags: self.remote_flags,
            local_flags: self.local_flags,
            sum_out: res_hc,
            norm_out: out_f32,
            q8_out: out_q8,
            q8_ds_out: out_ds,
            rows: rows as i32,
            hidden: hidden as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            eps,
        };
        let tpb = (hidden / 4) as u32;
        let ctas = if row_parallel { rows as u32 } else { 1 };
        let cfg = crate::qsc_cuda::pdl_cfg([ctas, 1, 1], [tpb, 1, 1], stream, !row_parallel);
        unsafe {
            kernels.launch("tp2_ar_hc_combine_norm_q8_v4", &cfg, &mut a)?;
        }
        Ok(true)
    }

    /// Exchange the `rows <= 4` Q8P/Q6KP `thr` floats (`meta[t * 4 + 3]`) across all TP ranks in 16 bytes
    /// so tail-vocabulary ranks tighten their rescore threshold to the global winning seed logit!
    pub fn launch_sync_q8p_thr(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        meta_ptr: u64,
        rows: usize,
    ) -> Result<()> {
        let mut a = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits: 0,
            draft_toks: 0,
            remote_pkt_base: self.remote_pkt_base,
            local_pkt_base: self.local_pkt_base,
            remote_flags: self.remote_flags,
            local_flags: if self.n_ranks == 4 { self.rank as u64 } else { self.local_flags },
            out_toks: meta_ptr,
            rows: rows as i32,
            local_vocab: 0,
            vocab_offset: 0,
            unpadded_vocab: 0,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin: 0.0,
            _pad: 0,
        };
        let kname = if self.n_ranks == 4 { "tp4_q8p_sync_thr" } else { "tp2_q8p_sync_thr" };
        let cfg = crate::qsc_cuda::pdl_cfg([1, 1, 1], [32, 1, 1], stream, true);
        unsafe { kernels.launch(kname, &cfg, &mut a) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_vocab_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_logits: u64,
        draft_toks: u64,
        out_toks: u64,
        rows: usize,
        local_vocab: usize,
        vocab_offset: usize,
        unpadded_vocab: usize,
        spec_margin: f32,
    ) -> Result<()> {
        self.launch_vocab_argmax_ex(
            kernels,
            stream,
            sync_idx,
            local_logits,
            draft_toks,
            out_toks,
            rows,
            local_vocab,
            vocab_offset,
            unpadded_vocab,
            spec_margin,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_vocab_argmax_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_logits: u64,
        draft_toks: u64,
        out_toks: u64,
        rows: usize,
        local_vocab: usize,
        vocab_offset: usize,
        unpadded_vocab: usize,
        spec_margin: f32,
        verify_skip_last: i32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut a = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits,
            draft_toks,
            remote_pkt_base: self.remote_pkt_base,
            local_pkt_base: self.local_pkt_base,
            remote_flags: self.remote_flags,
            local_flags: if self.n_ranks == 4 { self.rank as u64 } else { self.local_flags },
            out_toks,
            rows: rows as i32,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: unpadded_vocab as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin,
            _pad: verify_skip_last,
        };
        let (kname, gx) = if self.n_ranks == 4 {
            ("tp4_vocab_argmax_reduce", 1u32)
        } else {
            ("tp2_vocab_argmax_reduce", rows.min(64).max(1) as u32)
        };
        unsafe { kernels.launch(kname, &LaunchConfig::new([gx, 1, 1], [256, 1, 1], stream), &mut a) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_vocab_sample(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_logits: u64,
        packed_stage1: u64,
        sample_cfg_ptr: u64,
        out_tok: u64,
        local_vocab: usize,
        vocab_offset: usize,
        unpadded_vocab: usize,
    ) -> Result<()> {
        let mut s1 = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits,
            draft_toks: 0,
            remote_pkt_base: 0,
            local_pkt_base: 0,
            remote_flags: 0,
            local_flags: 0,
            out_toks: packed_stage1,
            rows: 1,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: unpadded_vocab as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin: 0.0,
            _pad: 0,
        };
        unsafe {
            kernels.launch("tp2_sample_topk_stage1", &LaunchConfig::new([64, 1, 1], [256, 1, 1], stream), &mut s1)?;
        }
        let mut s2 = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits: packed_stage1,
            draft_toks: sample_cfg_ptr,
            remote_pkt_base: self.remote_pkt_base,
            local_pkt_base: self.local_pkt_base,
            remote_flags: self.remote_flags,
            local_flags: if self.n_ranks == 4 { self.rank as u64 } else { self.local_flags },
            out_toks: out_tok,
            rows: 1,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: unpadded_vocab as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin: 0.0,
            _pad: 0,
        };
        let kname = if self.n_ranks == 4 { "tp4_sample_reduce" } else { "tp2_sample_reduce" };
        unsafe { kernels.launch(kname, &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut s2) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_vocab_sample_verify(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        sync_idx: i32,
        local_logits: u64,
        packed_stage1: u64,
        verify_cfg_ptr: u64,
        out_toks: u64,
        rows: usize,
        local_vocab: usize,
        vocab_offset: usize,
        unpadded_vocab: usize,
    ) -> Result<()> {
        let slot = (sync_idx as usize) & (TP2_RING_SLOTS - 1);
        let slot_off = (slot * self.slot_stride_elems * 2) as u64;
        let mut s1 = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits,
            draft_toks: 0,
            remote_pkt_base: 0,
            local_pkt_base: 0,
            remote_flags: 0,
            local_flags: 0,
            out_toks: packed_stage1,
            rows: rows as i32,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: unpadded_vocab as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin: 0.0,
            _pad: 0,
        };
        unsafe {
            kernels.launch("tp2_sample_topk_stage1", &LaunchConfig::new([64, rows as u32, 1], [256, 1, 1], stream), &mut s1)?;
        }
        if self.n_ranks == 4 {
            let mut s2 = Tp2VocabRedArgs {
                state: self.state_ptr,
                local_logits: packed_stage1,
                draft_toks: verify_cfg_ptr,
                remote_pkt_base: self.remote_inbox_base,
                local_pkt_base: 0,
                remote_flags: self.remote_flags,
                local_flags: self.rank as u64,
                out_toks,
                rows: rows as i32,
                local_vocab: local_vocab as i32,
                vocab_offset: vocab_offset as i32,
                unpadded_vocab: unpadded_vocab as i32,
                sync_idx,
                syncs_per_step: self.syncs_per_step,
                spec_margin: 0.0,
                _pad: self.slot_stride_elems as i32,
            };
            return unsafe {
                kernels.launch("tp4_sample_verify_reduce", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut s2)
            };
        }
        let mut s2 = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits: packed_stage1,
            draft_toks: verify_cfg_ptr,
            remote_pkt_base: self.remote_inbox_base + slot_off,
            local_pkt_base: self.local_inbox_base + slot_off,
            remote_flags: self.remote_flags,
            local_flags: self.local_flags,
            out_toks,
            rows: rows as i32,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: unpadded_vocab as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            spec_margin: 0.0,
            _pad: 0,
        };
        unsafe { kernels.launch("tp2_sample_verify_reduce", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut s2) }
    }
}

enum TransportStorage {
    PeerVram {
        _inbox0: DeviceBuffer,
        _inbox1: DeviceBuffer,
        _flags0: DeviceBuffer,
        _flags1: DeviceBuffer,
        _pkts0: DeviceBuffer,
        _pkts1: DeviceBuffer,
        _dma0: DeviceBuffer,
        _dma1: DeviceBuffer,
    },
    HostMapped {
        _inbox0: HostMappedBuffer,
        _inbox1: HostMappedBuffer,
        _flags0: HostMappedBuffer,
        _flags1: HostMappedBuffer,
        _pkts0: HostMappedBuffer,
        _pkts1: HostMappedBuffer,
        _dma0: DeviceBuffer,
        _dma1: DeviceBuffer,
    },
    Rdma {
        // IMPORTANT: `proxy` MUST be dropped first (joining the background thread) before
        // `_mrs` are deregistered and before the backing `RdmaHostBuffer`s are freed!
        proxy: RdmaProxy,
        _mrs: Vec<RdmaMr>,
        _tx_inbox: RdmaHostBuffer,
        _rx_inbox: RdmaHostBuffer,
        _tx_pkt: RdmaHostBuffer,
        _rx_pkt: RdmaHostBuffer,
        _tx_flags: RdmaHostBuffer,
        _rx_flags: RdmaHostBuffer,
        _rx_rail_flags: RdmaHostBuffer,
    },
}

/// Owns the shared `TP=2` communication rings across `(ctx0, ctx1)`.
pub struct Tp2Comm {
    pub mode: TpTransportMode,
    pub bulk_mode: TpBulkMode,
    pub endpoints: [TpRankEndpoints; 2],
    _states: [DeviceBuffer; 2],
    _storage: TransportStorage,
}

fn init_tp2_state(ctx: &Context) -> Result<DeviceBuffer> {
    let st = DeviceBuffer::alloc(ctx, 512)?;
    st.zero()?;
    Ok(st)
}

impl Tp2Comm {
    fn build_host_mapped(
        ctx0: &Context,
        ctx1: &Context,
        slot_stride_elems: usize,
        syncs_per_step: i32,
        bulk_mode: TpBulkMode,
    ) -> Result<(TpTransportMode, [TpRankEndpoints; 2], [DeviceBuffer; 2], TransportStorage)> {
        let inbox_bytes = TP2_RING_SLOTS * slot_stride_elems * 2;
        let flag_bytes = TP2_RING_SLOTS * 128; // 128B cacheline per flag
        let pkt_bytes = TP2_RING_SLOTS * 64 * 16;

        let st0 = init_tp2_state(ctx0)?;
        let st1 = init_tp2_state(ctx1)?;

        let use_wc = std::env::var("LUNATIC_TP_NO_WC").ok().as_deref() != Some("1");
        let inbox0 = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctx0, inbox_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctx0, inbox_bytes)?
        };
        let inbox1 = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctx0, inbox_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctx0, inbox_bytes)?
        };
        let flags0 = HostMappedBuffer::alloc_zeroed(ctx0, flag_bytes)?;
        let flags1 = HostMappedBuffer::alloc_zeroed(ctx0, flag_bytes)?;
        let pkts0 = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctx0, pkt_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctx0, pkt_bytes)?
        };
        let pkts1 = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctx0, pkt_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctx0, pkt_bytes)?
        };
        let dma_stage_bytes = (slot_stride_elems * 3).max(512);
        let dma0 = DeviceBuffer::alloc(ctx0, dma_stage_bytes)?;
        let dma1 = DeviceBuffer::alloc(ctx1, dma_stage_bytes)?;
        let rx0 = Arc::new(Stream::new(ctx0, 0)?);
        let rx1 = Arc::new(Stream::new(ctx1, 0)?);
        let evs0 = Arc::new(Event::new_disable_timing(ctx0)?);
        let evs1 = Arc::new(Event::new_disable_timing(ctx1)?);
        let evd0 = Arc::new(Event::new_disable_timing(ctx0)?);
        let evd1 = Arc::new(Event::new_disable_timing(ctx1)?);
        let dma_min_elems = default_dma_min_elems();

        let ep0 = TpRankEndpoints {
            rank: 0,
            n_ranks: 2,
            mode: TpTransportMode::HostMappedPush,
            bulk_mode,
            dma_min_elems,
            local_ctx_raw: 0,
            peer_ctx_raw: 0,
            state_ptr: st0.ptr(),
            remote_inbox_base: inbox0.device_ptr_for(ctx0)?,
            local_inbox_base: inbox1.device_ptr_for(ctx0)?,
            remote_inbox_host: inbox0.host_ptr() as usize,
            local_inbox_host: inbox1.host_ptr() as usize,
            dma_stage_ptr: dma0.ptr(),
            dma_stage_bytes,
            dma_rx_stream: Some(rx0),
            dma_ev_start: Some(evs0),
            dma_ev_done: Some(evd0),
            remote_flags: flags0.device_ptr_for(ctx0)?,
            local_flags: flags1.device_ptr_for(ctx0)?,
            remote_pkt_base: pkts0.device_ptr_for(ctx0)?,
            local_pkt_base: pkts1.device_ptr_for(ctx0)?,
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8: false,
        };
        let ep1 = TpRankEndpoints {
            rank: 1,
            n_ranks: 2,
            mode: TpTransportMode::HostMappedPush,
            bulk_mode,
            dma_min_elems,
            local_ctx_raw: 0,
            peer_ctx_raw: 0,
            state_ptr: st1.ptr(),
            remote_inbox_base: inbox1.device_ptr_for(ctx1)?,
            local_inbox_base: inbox0.device_ptr_for(ctx1)?,
            remote_inbox_host: inbox1.host_ptr() as usize,
            local_inbox_host: inbox0.host_ptr() as usize,
            dma_stage_ptr: dma1.ptr(),
            dma_stage_bytes,
            dma_rx_stream: Some(rx1),
            dma_ev_start: Some(evs1),
            dma_ev_done: Some(evd1),
            remote_flags: flags1.device_ptr_for(ctx1)?,
            local_flags: flags0.device_ptr_for(ctx1)?,
            remote_pkt_base: pkts1.device_ptr_for(ctx1)?,
            local_pkt_base: pkts0.device_ptr_for(ctx1)?,
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8: false,
        };
        Ok((
            TpTransportMode::HostMappedPush,
            [ep0, ep1],
            [st0, st1],
            TransportStorage::HostMapped {
                _inbox0: inbox0,
                _inbox1: inbox1,
                _flags0: flags0,
                _flags1: flags1,
                _pkts0: pkts0,
                _pkts1: pkts1,
                _dma0: dma0,
                _dma1: dma1,
            },
        ))
    }

    fn build_peer_vram(
        ctx0: &Context,
        ctx1: &Context,
        slot_stride_elems: usize,
        syncs_per_step: i32,
        bulk_mode: TpBulkMode,
    ) -> Result<(TpTransportMode, [TpRankEndpoints; 2], [DeviceBuffer; 2], TransportStorage)> {
        let inbox_bytes = TP2_RING_SLOTS * slot_stride_elems * 2;
        let flag_bytes = TP2_RING_SLOTS * 128;
        let pkt_bytes = TP2_RING_SLOTS * 64 * 16;

        let st0 = init_tp2_state(ctx0)?;
        let st1 = init_tp2_state(ctx1)?;

        let inbox0 = DeviceBuffer::alloc(ctx0, inbox_bytes)?;
        inbox0.zero()?;
        let inbox1 = DeviceBuffer::alloc(ctx1, inbox_bytes)?;
        inbox1.zero()?;
        let flags0 = DeviceBuffer::alloc(ctx0, flag_bytes)?;
        flags0.zero()?;
        let flags1 = DeviceBuffer::alloc(ctx1, flag_bytes)?;
        flags1.zero()?;
        let pkts0 = DeviceBuffer::alloc(ctx0, pkt_bytes)?;
        pkts0.zero()?;
        let pkts1 = DeviceBuffer::alloc(ctx1, pkt_bytes)?;
        pkts1.zero()?;
        let dma_stage_bytes = (slot_stride_elems * 2).max(256);
        let dma0 = DeviceBuffer::alloc(ctx0, dma_stage_bytes)?;
        let dma1 = DeviceBuffer::alloc(ctx1, dma_stage_bytes)?;
        let dma_min_elems = default_dma_min_elems();

        let ep0 = TpRankEndpoints {
            rank: 0,
            n_ranks: 2,
            mode: TpTransportMode::PeerBarPush,
            bulk_mode,
            dma_min_elems,
            local_ctx_raw: ctx0.raw() as usize,
            peer_ctx_raw: ctx1.raw() as usize,
            state_ptr: st0.ptr(),
            remote_inbox_base: inbox1.ptr(),
            local_inbox_base: inbox0.ptr(),
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: dma0.ptr(),
            dma_stage_bytes,
            dma_rx_stream: None,
            dma_ev_start: None,
            dma_ev_done: None,
            remote_flags: flags1.ptr(),
            local_flags: flags0.ptr(),
            remote_pkt_base: pkts1.ptr(),
            local_pkt_base: pkts0.ptr(),
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8: false,
        };
        let ep1 = TpRankEndpoints {
            rank: 1,
            n_ranks: 2,
            mode: TpTransportMode::PeerBarPush,
            bulk_mode,
            dma_min_elems,
            local_ctx_raw: ctx1.raw() as usize,
            peer_ctx_raw: ctx0.raw() as usize,
            state_ptr: st1.ptr(),
            remote_inbox_base: inbox0.ptr(),
            local_inbox_base: inbox1.ptr(),
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: dma1.ptr(),
            dma_stage_bytes,
            dma_rx_stream: None,
            dma_ev_start: None,
            dma_ev_done: None,
            remote_flags: flags0.ptr(),
            local_flags: flags1.ptr(),
            remote_pkt_base: pkts0.ptr(),
            local_pkt_base: pkts1.ptr(),
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8: false,
        };
        Ok((
            TpTransportMode::PeerBarPush,
            [ep0, ep1],
            [st0, st1],
            TransportStorage::PeerVram {
                _inbox0: inbox0,
                _inbox1: inbox1,
                _flags0: flags0,
                _flags1: flags1,
                _pkts0: pkts0,
                _pkts1: pkts1,
                _dma0: dma0,
                _dma1: dma1,
            },
        ))
    }

    fn bench_endpoints_shape(
        eps: &[TpRankEndpoints; 2],
        ctx0: &Context,
        ctx1: &Context,
        k0: &Kernels,
        k1: &Kernels,
        rows: usize,
        hidden: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<f64> {
        let s0 = Stream::new(ctx0, 0)?;
        let s1 = Stream::new(ctx1, 0)?;
        let total = rows * hidden;
        let b0 = DeviceBuffer::alloc(ctx0, total * 2)?;
        b0.zero()?;
        let b1 = DeviceBuffer::alloc(ctx1, total * 2)?;
        b1.zero()?;

        let run_iters = |n: usize| -> Result<()> {
            std::thread::scope(|scope| -> Result<()> {
                let h1 = scope.spawn(|| -> Result<()> {
                    for i in 0..n {
                        eps[1].launch_begin_step(k1, &s1)?;
                        eps[1].launch_allreduce_bf16(
                            k1,
                            &s1,
                            bench_ring_sync_idx(i),
                            b1.ptr(),
                            0,
                            0,
                            b1.ptr(),
                            0,
                            0,
                            0,
                            rows,
                            hidden,
                            1e-6,
                        )?;
                    }
                    s1.synchronize()
                });
                for i in 0..n {
                    eps[0].launch_begin_step(k0, &s0)?;
                    eps[0].launch_allreduce_bf16(
                        k0,
                        &s0,
                        bench_ring_sync_idx(i),
                        b0.ptr(),
                        0,
                        0,
                        b0.ptr(),
                        0,
                        0,
                        0,
                        rows,
                        hidden,
                        1e-6,
                    )?;
                }
                s0.synchronize()?;
                h1.join().unwrap()
            })
        };

        run_iters(warmup)?;
        let t0 = Instant::now();
        run_iters(iters)?;
        let p0 = t0.elapsed().as_secs_f64() / iters as f64;
        let t1 = Instant::now();
        run_iters(iters)?;
        let p1 = t1.elapsed().as_secs_f64() / iters as f64;
        Ok(p0.min(p1))
    }

    /// Construct a `PeerBarPush` communicator with an explicit `TpBulkMode` (for parity & microbench tests).
    pub fn open_peer_for_test(
        ctx0: &Context,
        ctx1: &Context,
        max_rows: usize,
        max_hidden: usize,
        syncs_per_step: i32,
        bulk_mode: TpBulkMode,
    ) -> Result<Self> {
        let slot_stride_elems = (max_rows.max(16) * max_hidden.max(256)).next_multiple_of(128);
        let (mode, endpoints, _states, _storage) =
            Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, bulk_mode)?;
        Ok(Self { mode, bulk_mode, endpoints, _states, _storage })
    }

    /// Construct a `HostMappedPush` communicator with an explicit `TpBulkMode` (for parity & regression tests).
    pub fn open_host_for_test(
        ctx0: &Context,
        ctx1: &Context,
        max_rows: usize,
        max_hidden: usize,
        syncs_per_step: i32,
        bulk_mode: TpBulkMode,
    ) -> Result<Self> {
        let slot_stride_elems = (max_rows.max(16) * max_hidden.max(256)).next_multiple_of(128);
        let (mode, endpoints, _states, _storage) =
            Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step, bulk_mode)?;
        Ok(Self { mode, bulk_mode, endpoints, _states, _storage })
    }

    fn tune_peer_bulk_mode(
        ctx0: &Context,
        ctx1: &Context,
        k0: &Kernels,
        k1: &Kernels,
        slot_stride_elems: usize,
        syncs_per_step: i32,
        no_dma: bool,
        dma_bf16: bool,
    ) -> Result<TpBulkMode> {
        let dma_min = default_dma_min_elems();
        let Some((bulk_rows, bulk_hidden)) = (!no_dma).then(|| bulk_bench_shape(slot_stride_elems, dma_min)).flatten() else {
            return Ok(TpBulkMode::DirectPush);
        };
        let direct_cand = Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, TpBulkMode::DirectPush)?;
        let direct_us = Self::bench_endpoints_shape(&direct_cand.1, ctx0, ctx1, k0, k1, bulk_rows, bulk_hidden, 16, 32)
            .unwrap_or(f64::INFINITY) * 1e6;
        drop(direct_cand);

        let peer_bf16_cand = Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, TpBulkMode::PeerDmaBf16)?;
        let peer_bf16_us = Self::bench_endpoints_shape(&peer_bf16_cand.1, ctx0, ctx1, k0, k1, bulk_rows, bulk_hidden, 16, 32)
            .ok()
            .map(|s| s * 1e6);
        drop(peer_bf16_cand);

        let peer_fp8_us = if dma_bf16 {
            None
        } else {
            let peer_fp8_cand = Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, TpBulkMode::PeerDmaFp8)?;
            let us = Self::bench_endpoints_shape(&peer_fp8_cand.1, ctx0, ctx1, k0, k1, bulk_rows, bulk_hidden, 16, 32)
                .ok()
                .map(|s| s * 1e6);
            drop(peer_fp8_cand);
            us
        };

        Ok(pick_peer_bulk_mode(no_dma, dma_bf16, direct_us, peer_bf16_us, peer_fp8_us))
    }

    /// Open and auto-tune a `TP=2` PCIe communication ring between `(ctx0, ctx1)`.
    /// Benchmarks decode latency (`4.6 KiB`) and bulk prefill (`512 KiB`) independently.
    /// Honors `LUNATIC_TP_MODE=p2p|host`, `LUNATIC_TP_NO_DMA=1`, `LUNATIC_TP_DMA_BF16=1`, and `LUNATIC_TP_DMA_MIN_ELEMS`.
    pub fn open_auto(
        ctx0: &Context,
        ctx1: &Context,
        k0: &Kernels,
        k1: &Kernels,
        max_rows: usize,
        max_hidden: usize,
        syncs_per_step: i32,
    ) -> Result<Self> {
        let slot_stride_elems = (max_rows.max(16) * max_hidden.max(256)).next_multiple_of(128);
        let forced = std::env::var("LUNATIC_TP_MODE").ok();
        let force_host = forced.as_deref().is_some_and(|v| v.eq_ignore_ascii_case("host"));
        let force_p2p = forced.as_deref().is_some_and(|v| v.eq_ignore_ascii_case("p2p"));
        let no_dma = std::env::var("LUNATIC_TP_NO_DMA").ok().as_deref() == Some("1");
        let dma_bf16 = std::env::var("LUNATIC_TP_DMA_BF16").ok().as_deref() == Some("1");
        let host_bulk = pick_bulk_mode(TpTransportMode::HostMappedPush, no_dma, dma_bf16, None, f64::INFINITY);

        let p2p_ok = !force_host && ctx0.enable_peer_access(ctx1)? && ctx1.enable_peer_access(ctx0)?;
        if force_p2p && !p2p_ok {
            bail!("LUNATIC_TP_MODE=p2p requested, but PCIe P2P BAR access is not supported between devices");
        }

        if p2p_ok && force_p2p {
            let bulk_mode = Self::tune_peer_bulk_mode(ctx0, ctx1, k0, k1, slot_stride_elems, syncs_per_step, no_dma, dma_bf16)?;
            let (mode, endpoints, _states, _storage) =
                Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, bulk_mode)?;
            return Ok(Self { mode, bulk_mode, endpoints, _states, _storage });
        }

        if !p2p_ok {
            let (mode, endpoints, _states, _storage) =
                Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step, host_bulk)?;
            return Ok(Self { mode, bulk_mode: host_bulk, endpoints, _states, _storage });
        }

        // Both P2P BAR and HostMapped are available: time warmed-up decode syncs (min of 2 passes) and keep PeerBarPush
        // unless HostMapped decisively beats it (since PeerBarPush also unlocks 1-hop PeerDma bulk prefill!).
        let p2p_cand = Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, TpBulkMode::DirectPush)?;
        let p2p_us = Self::bench_endpoints_shape(&p2p_cand.1, ctx0, ctx1, k0, k1, 1, 2304, 32, 64).unwrap_or(f64::INFINITY) * 1e6;
        drop(p2p_cand);

        let host_cand = Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step, host_bulk);
        if let Ok(hc) = host_cand {
            let host_us = Self::bench_endpoints_shape(&hc.1, ctx0, ctx1, k0, k1, 1, 2304, 32, 64).unwrap_or(f64::INFINITY) * 1e6;
            drop(hc);
            if host_us + 0.50 < p2p_us {
                let (mode, endpoints, _states, _storage) =
                    Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step, host_bulk)?;
                return Ok(Self { mode, bulk_mode: host_bulk, endpoints, _states, _storage });
            }
        }

        let bulk_mode = Self::tune_peer_bulk_mode(ctx0, ctx1, k0, k1, slot_stride_elems, syncs_per_step, no_dma, dma_bf16)?;
        let (mode, endpoints, _states, _storage) =
            Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step, bulk_mode)?;
        Ok(Self { mode, bulk_mode, endpoints, _states, _storage })
    }

    /// Open a single-rank two-node RDMA `TP=2` communicator (`TpTransportMode::RdmaProxy`) plus
    /// its dedicated 16 KiB inline [`RdmaMailbox`] on Rail 0.
    ///
    /// Returns `(comm, mailbox)` where `comm.endpoints[rank]` points at local coherent UMA TX/RX
    /// buffers mirrored to the peer node by the background [`RdmaProxy`] thread.
    pub fn open_rdma(
        ctx: &Context,
        rank: usize,
        slot_stride_elems: usize,
        syncs_per_step: i32,
        exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>,
    ) -> Result<(Self, Arc<RdmaMailbox>)> {
        Self::open_rdma_with_peer_ip(ctx, rank, slot_stride_elems, syncs_per_step, None, exchange)
    }

    /// Like [`Self::open_rdma`], optionally preferring active RoCEv2 rails matching `peer_ip`'s `/24`.
    pub fn open_rdma_with_peer_ip(
        ctx: &Context,
        rank: usize,
        slot_stride_elems: usize,
        syncs_per_step: i32,
        peer_ip: Option<Ipv4Addr>,
        exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>,
    ) -> Result<(Self, Arc<RdmaMailbox>)> {
        ensure!(rank < 2, "Tp2Comm::open_rdma requires rank 0 or 1, got {rank}");
        let slot_stride_elems = slot_stride_elems.max(256).next_multiple_of(128);

        let lib = IbvLib::load()?;
        let rail_infos = discover_roce_rails(peer_ip)?;
        ensure!(
            !rail_infos.is_empty(),
            "Tp2Comm::open_rdma: no active RoCEv2 RDMA rails discovered"
        );
        let n_local_rails = rail_infos.len().min(RDMA_MAX_RAILS);
        let mut rails = Vec::with_capacity(n_local_rails);
        for info in &rail_infos[..n_local_rails] {
            rails.push(RdmaRail::open(&lib, info)?);
        }

        let inbox_slot_bytes = slot_stride_elems * 2;
        let inbox_bytes = TP2_RING_SLOTS * inbox_slot_bytes;
        let pkt_slot_bytes = 64 * 16;
        let pkt_bytes = TP2_RING_SLOTS * pkt_slot_bytes;
        let flag_bytes = TP2_RING_SLOTS * 128;
        let rail_flag_bytes = RDMA_MAX_RAILS * TP2_RING_SLOTS * 128;

        let tx_inbox = RdmaHostBuffer::alloc_zeroed(ctx, inbox_bytes)?;
        let rx_inbox = RdmaHostBuffer::alloc_zeroed(ctx, inbox_bytes)?;
        let tx_pkt = RdmaHostBuffer::alloc_zeroed(ctx, pkt_bytes)?;
        let rx_pkt = RdmaHostBuffer::alloc_zeroed(ctx, pkt_bytes)?;
        let tx_flags = RdmaHostBuffer::alloc_zeroed(ctx, flag_bytes)?;
        let rx_flags = RdmaHostBuffer::alloc_zeroed(ctx, flag_bytes)?;
        let rx_rail_flags = RdmaHostBuffer::alloc_zeroed(ctx, rail_flag_bytes)?;

        let mb_tx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mb_rx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mut mb_tx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_rx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_qps = Vec::with_capacity(n_local_rails);

        let mut data_qps = Vec::with_capacity(n_local_rails);
        let mut tx_inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut tx_pkt_lkey = [0u32; RDMA_MAX_RAILS];
        let mut mrs: Vec<RdmaMr> = Vec::with_capacity(n_local_rails * 6);
        let mut local_rail_exchanges = Vec::with_capacity(n_local_rails);

        for (ri, rail) in rails.iter().enumerate() {
            let m_tx_inbox = rail.reg_mr(&tx_inbox)?;
            let m_rx_inbox = rail.reg_mr(&rx_inbox)?;
            let m_tx_pkt = rail.reg_mr(&tx_pkt)?;
            let m_rx_pkt = rail.reg_mr(&rx_pkt)?;
            let m_rx_flags = rail.reg_mr(&rx_flags)?;
            let m_rx_rail_flags = rail.reg_mr(&rx_rail_flags)?;
            let qp = rail.create_qp(128, 256)?;

            let m_mb_tx = rail.reg_mr(&mb_tx_buf)?;
            let m_mb_rx = rail.reg_mr(&mb_rx_buf)?;
            let mb_qp = rail.create_qp(128, 256)?;

            tx_inbox_lkey[ri] = m_tx_inbox.lkey();
            tx_pkt_lkey[ri] = m_tx_pkt.lkey();

            local_rail_exchanges.push(RdmaRailExchange {
                dev_name: rail.info().dev_name.clone(),
                data_qp: qp.local_info(),
                mailbox_qp: Some(mb_qp.local_info()),
                rx_inbox: m_rx_inbox.remote_info(),
                rx_pkt: Some(m_rx_pkt.remote_info()),
                rx_bulk: None,
                rx_flags: m_rx_flags.remote_info(),
                rx_rail_flags: m_rx_rail_flags.remote_info(),
                mailbox_rx: Some(m_mb_rx.remote_info()),
            });

            data_qps.push(qp);
            mb_tx_mrs.push(m_mb_tx);
            mb_rx_mrs.push(m_mb_rx);
            mb_qps.push(mb_qp);
            mrs.push(m_tx_inbox);
            mrs.push(m_rx_inbox);
            mrs.push(m_tx_pkt);
            mrs.push(m_rx_pkt);
            mrs.push(m_rx_flags);
            mrs.push(m_rx_rail_flags);
        }

        let local_gids: Vec<[u8; 16]> = local_rail_exchanges
            .iter()
            .map(|r| r.data_qp.gid)
            .collect();
        let local_fp8 = std::env::var("LUNATIC_RDMA_FP8").ok().as_deref() == Some("1");
        let peer_hs = exchange(RdmaRingHandshake {
            rails: local_rail_exchanges,
            rdma_fp8: local_fp8,
        })?;
        let rdma_fp8 = local_fp8 || peer_hs.rdma_fp8;
        ensure!(
            !peer_hs.rails.is_empty(),
            "Tp2Comm::open_rdma: peer handshake reported 0 RDMA rails"
        );
        let peer_gids: Vec<[u8; 16]> = peer_hs.rails.iter().map(|r| r.data_qp.gid).collect();
        let rail_pairs = match_peer_rail_pairs(&local_gids, &peer_gids);
        let n_rails = rail_pairs.len();
        ensure!(
            n_rails >= 1,
            "Tp2Comm::open_rdma: no matching RDMA rails between peers"
        );

        // Select local rail resources in matched pair order (preserving asymmetric 1-rail vs 2-rail matches).
        let mut rails_opt: Vec<Option<_>> = rails.into_iter().map(Some).collect();
        let mut qps_opt: Vec<Option<_>> = data_qps.into_iter().map(Some).collect();
        let mut mb_tx_opt: Vec<Option<_>> = mb_tx_mrs.into_iter().map(Some).collect();
        let mut mb_rx_opt: Vec<Option<_>> = mb_rx_mrs.into_iter().map(Some).collect();
        let mut mb_qp_opt: Vec<Option<_>> = mb_qps.into_iter().map(Some).collect();

        let mut rails = Vec::with_capacity(n_rails);
        let mut data_qps = Vec::with_capacity(n_rails);
        let mut mb_tx_mrs = Vec::with_capacity(n_rails);
        let mut mb_rx_mrs = Vec::with_capacity(n_rails);
        let mut mb_qps = Vec::with_capacity(n_rails);
        let mut sel_local_gids = Vec::with_capacity(n_rails);
        let mut sel_tx_inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut sel_tx_pkt_lkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_idx = Vec::with_capacity(n_rails);

        for (ri, &(li, pi)) in rail_pairs.iter().enumerate() {
            ensure!(
                pi < RDMA_MAX_RAILS && pi < peer_hs.rails.len(),
                "Tp2Comm::open_rdma: matched peer rail index {pi} out of bounds (max={RDMA_MAX_RAILS}, peer_rails={})",
                peer_hs.rails.len()
            );
            rails.push(rails_opt[li].take().context("duplicate matched local rail")?);
            data_qps.push(qps_opt[li].take().context("duplicate matched local QP")?);
            mb_tx_mrs.push(mb_tx_opt[li].take().context("duplicate matched mailbox TX MR")?);
            mb_rx_mrs.push(mb_rx_opt[li].take().context("duplicate matched mailbox RX MR")?);
            mb_qps.push(mb_qp_opt[li].take().context("duplicate matched mailbox QP")?);
            sel_local_gids.push(local_gids[li]);
            sel_tx_inbox_lkey[ri] = tx_inbox_lkey[li];
            sel_tx_pkt_lkey[ri] = tx_pkt_lkey[li];
            peer_idx.push(pi);
        }
        drop(mb_qp_opt);
        drop(mb_tx_opt);
        drop(mb_rx_opt);
        drop(qps_opt);
        drop(rails_opt);
        let tx_inbox_lkey = sel_tx_inbox_lkey;
        let tx_pkt_lkey = sel_tx_pkt_lkey;
        let local_gids = sel_local_gids;

        // Validate peer MR sizes, non-zero base addresses, and cross-rail base address equality
        // before connecting QPs or launching RdmaProxy.
        let mut peer_inbox_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_pkt_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_flags_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_rail_flags_rkey = [0u32; RDMA_MAX_RAILS];

        let p0 = &peer_hs.rails[peer_idx[0]];
        let peer_inbox_base = p0.rx_inbox.addr;
        let peer_pkt_base = p0
            .rx_pkt
            .context("peer RDMA handshake missing rx_pkt MR")?
            .addr;
        let peer_flags_base = p0.rx_flags.addr;
        let peer_rail_flags_base = p0.rx_rail_flags.addr;

        for ri in 0..n_rails {
            let pi = peer_idx[ri];
            let pr = &peer_hs.rails[pi];
            let pr_pkt = pr
                .rx_pkt
                .with_context(|| format!("peer RDMA rail {} missing rx_pkt MR", pr.dev_name))?;
            let need_rail_flag_bytes = rail_flag_bytes.max((pi + 1) * TP2_RING_SLOTS * 128);

            ensure!(
                pr.rx_inbox.addr != 0 && pr.rx_inbox.len as usize >= inbox_bytes,
                "peer RDMA rail {} rx_inbox MR invalid (addr=0x{:x}, len={}, need>={inbox_bytes})",
                pr.dev_name,
                pr.rx_inbox.addr,
                pr.rx_inbox.len
            );
            ensure!(
                pr_pkt.addr != 0 && pr_pkt.len as usize >= pkt_bytes,
                "peer RDMA rail {} rx_pkt MR invalid (addr=0x{:x}, len={}, need>={pkt_bytes})",
                pr.dev_name,
                pr_pkt.addr,
                pr_pkt.len
            );
            ensure!(
                pr.rx_flags.addr != 0 && pr.rx_flags.len as usize >= flag_bytes,
                "peer RDMA rail {} rx_flags MR invalid (addr=0x{:x}, len={}, need>={flag_bytes})",
                pr.dev_name,
                pr.rx_flags.addr,
                pr.rx_flags.len
            );
            ensure!(
                pr.rx_rail_flags.addr != 0 && pr.rx_rail_flags.len as usize >= need_rail_flag_bytes,
                "peer RDMA rail {} rx_rail_flags MR invalid (addr=0x{:x}, len={}, need>={need_rail_flag_bytes})",
                pr.dev_name,
                pr.rx_rail_flags.addr,
                pr.rx_rail_flags.len
            );
            ensure!(
                pr.rx_inbox.addr == peer_inbox_base,
                "peer RDMA rail {} rx_inbox base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_inbox.addr,
                peer_inbox_base
            );
            ensure!(
                pr_pkt.addr == peer_pkt_base,
                "peer RDMA rail {} rx_pkt base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr_pkt.addr,
                peer_pkt_base
            );
            ensure!(
                pr.rx_flags.addr == peer_flags_base,
                "peer RDMA rail {} rx_flags base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_flags.addr,
                peer_flags_base
            );
            ensure!(
                pr.rx_rail_flags.addr == peer_rail_flags_base,
                "peer RDMA rail {} rx_rail_flags base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_rail_flags.addr,
                peer_rail_flags_base
            );

            peer_inbox_rkey[ri] = pr.rx_inbox.rkey;
            peer_pkt_rkey[ri] = pr_pkt.rkey;
            peer_flags_rkey[ri] = pr.rx_flags.rkey;
            peer_rail_flags_rkey[ri] = pr.rx_rail_flags.rkey;
        }

        for ri in 0..n_rails {
            rails[ri].connect_qp(&data_qps[ri], &peer_hs.rails[peer_idx[ri]].data_qp)?;
        }

        // Symmetrically choose the mailbox rail pair across both nodes using `min(local_gid, peer_gid)`
        // so both peers connect the same rail even if they discovered interfaces in opposite order.
        let mb_local_ri = (0..n_rails)
            .filter(|&ri| {
                let pr = &peer_hs.rails[peer_idx[ri]];
                pr.mailbox_qp.is_some() && pr.mailbox_rx.is_some()
            })
            .min_by_key(|&ri| {
                let lg = local_gids[ri];
                let pg = peer_hs.rails[peer_idx[ri]].data_qp.gid;
                lg.min(pg)
            })
            .context("peer RDMA handshake missing mailbox_qp/mailbox_rx on any matched rail")?;
        let pr_mb = &peer_hs.rails[peer_idx[mb_local_ri]];
        let peer_mb_qp = pr_mb
            .mailbox_qp
            .as_ref()
            .context("peer RDMA handshake missing mailbox_qp")?;
        let peer_mb_rx = pr_mb
            .mailbox_rx
            .context("peer RDMA handshake missing mailbox_rx")?;
        ensure!(
            peer_mb_rx.addr != 0 && peer_mb_rx.len as usize >= RDMA_MAILBOX_BUF_BYTES,
            "peer RDMA mailbox_rx MR invalid (addr=0x{:x}, len={}, need>={RDMA_MAILBOX_BUF_BYTES})",
            peer_mb_rx.addr,
            peer_mb_rx.len
        );

        let mb_qp = mb_qps.swap_remove(mb_local_ri);
        let mb_tx_mr = mb_tx_mrs.swap_remove(mb_local_ri);
        let mb_rx_mr = mb_rx_mrs.swap_remove(mb_local_ri);
        drop(mb_qps);
        drop(mb_tx_mrs);
        drop(mb_rx_mrs);
        rails[mb_local_ri].connect_qp(&mb_qp, peer_mb_qp)?;

        // Build per-slot region & flag mapping for RdmaProxy
        let mut flags = [RdmaSlotFlags::default(); RDMA_MAX_SLOTS];
        let mut regions: [[Option<RdmaSlotRegion>; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS] =
            [[None; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS];

        for slot in 0..TP2_RING_SLOTS {
            let slot_flag_off = (slot * 128) as u64;
            let mut rf_host = [0u64; RDMA_MAX_RAILS];
            let mut rf_rem = [0u64; RDMA_MAX_RAILS];
            for ri in 0..n_rails {
                let off_loc = ((ri * TP2_RING_SLOTS + slot) * 128) as u64;
                let off_rem = ((peer_idx[ri] * TP2_RING_SLOTS + slot) * 128) as u64;
                rf_host[ri] = rx_rail_flags.host_ptr() as u64 + off_loc;
                rf_rem[ri] = peer_rail_flags_base + off_rem;
            }
            flags[slot] = RdmaSlotFlags {
                tx_flag_host: tx_flags.host_ptr() as u64 + slot_flag_off,
                rx_flag_host: rx_flags.host_ptr() as u64 + slot_flag_off,
                rx_flag_remote: peer_flags_base + slot_flag_off,
                rx_flag_rkey: peer_flags_rkey,
                rx_rail_flag_host: rf_host,
                rx_rail_flag_remote: rf_rem,
                rx_rail_flag_rkey: peer_rail_flags_rkey,
            };

            let inbox_off = (slot * inbox_slot_bytes) as u64;
            regions[0][slot] = Some(RdmaSlotRegion {
                tx_host_base: tx_inbox.host_ptr() as u64 + inbox_off,
                tx_lkey: tx_inbox_lkey,
                rx_remote_base: peer_inbox_base + inbox_off,
                rx_rkey: peer_inbox_rkey,
                capacity: inbox_slot_bytes,
            });

            let pkt_off = (slot * pkt_slot_bytes) as u64;
            regions[1][slot] = Some(RdmaSlotRegion {
                tx_host_base: tx_pkt.host_ptr() as u64 + pkt_off,
                tx_lkey: tx_pkt_lkey,
                rx_remote_base: peer_pkt_base + pkt_off,
                rx_rkey: peer_pkt_rkey,
                capacity: pkt_slot_bytes,
            });
        }

        let ncpus = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        let pin_cpu = if ncpus >= 4 {
            Some((ncpus as usize) - 1 - (rank & 1))
        } else {
            None
        };

        let shared_abort = Arc::new(AtomicBool::new(false));
        let layout = RdmaRingLayout {
            n_slots: TP2_RING_SLOTS,
            flags,
            regions,
            dual_rail_threshold: rdma_dual_rail_threshold(),
            pin_cpu,
            external_abort: Some(Arc::clone(&shared_abort)),
        };

        let mb_rail = rails[mb_local_ri].clone();
        let proxy = RdmaProxy::start(rails, data_qps, layout)?;
        let mailbox = Arc::new(RdmaMailbox::new(
            mb_rail,
            mb_qp,
            mb_tx_buf,
            mb_rx_buf,
            mb_tx_mr,
            mb_rx_mr,
            peer_mb_rx,
            shared_abort,
        )?);

        let st_active = init_tp2_state(ctx)?;
        let st_dummy = init_tp2_state(ctx)?;
        let active_ep = TpRankEndpoints {
            rank,
            n_ranks: 2,
            mode: TpTransportMode::RdmaProxy,
            bulk_mode: TpBulkMode::DirectPush,
            dma_min_elems: usize::MAX,
            local_ctx_raw: 0,
            peer_ctx_raw: 0,
            state_ptr: st_active.ptr(),
            remote_inbox_base: tx_inbox.dev_ptr(),
            local_inbox_base: rx_inbox.dev_ptr(),
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: 0,
            dma_stage_bytes: 0,
            dma_rx_stream: None,
            dma_ev_start: None,
            dma_ev_done: None,
            remote_flags: tx_flags.dev_ptr(),
            local_flags: rx_flags.dev_ptr(),
            remote_pkt_base: tx_pkt.dev_ptr(),
            local_pkt_base: rx_pkt.dev_ptr(),
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8,
        };
        let dummy_ep = TpRankEndpoints {
            rank: 1 - rank,
            n_ranks: 2,
            mode: TpTransportMode::RdmaProxy,
            bulk_mode: TpBulkMode::DirectPush,
            dma_min_elems: usize::MAX,
            local_ctx_raw: 0,
            peer_ctx_raw: 0,
            state_ptr: 0,
            remote_inbox_base: 0,
            local_inbox_base: 0,
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: 0,
            dma_stage_bytes: 0,
            dma_rx_stream: None,
            dma_ev_start: None,
            dma_ev_done: None,
            remote_flags: 0,
            local_flags: 0,
            remote_pkt_base: 0,
            local_pkt_base: 0,
            slot_stride_elems,
            syncs_per_step,
            rdma_fp8: false,
        };

        let (endpoints, states) = if rank == 0 {
            ([active_ep, dummy_ep], [st_active, st_dummy])
        } else {
            ([dummy_ep, active_ep], [st_dummy, st_active])
        };

        let comm = Self {
            mode: TpTransportMode::RdmaProxy,
            bulk_mode: TpBulkMode::DirectPush,
            endpoints,
            _states: states,
            _storage: TransportStorage::Rdma {
                proxy,
                _mrs: mrs,
                _tx_inbox: tx_inbox,
                _rx_inbox: rx_inbox,
                _tx_pkt: tx_pkt,
                _rx_pkt: rx_pkt,
                _tx_flags: tx_flags,
                _rx_flags: rx_flags,
                _rx_rail_flags: rx_rail_flags,
            },
        };
        Ok((comm, mailbox))
    }

    /// Returns a reference to the active [`RdmaProxy`] when running in [`TpTransportMode::RdmaProxy`].
    pub fn rdma_proxy(&self) -> Option<&RdmaProxy> {
        match &self._storage {
            TransportStorage::Rdma { proxy, .. } => Some(proxy),
            _ => None,
        }
    }

    /// Wakes the background [`RdmaProxy`] thread if running in RDMA mode (no-op otherwise).
    pub fn wake_rdma(&self) {
        if let Some(p) = self.rdma_proxy() {
            p.wake();
        }
    }

    /// Aborts the background [`RdmaProxy`] and poisons local GPU `rx_flags` with `u64::MAX`
    /// so any spinning collective kernel exits immediately (no-op for non-RDMA modes).
    pub fn abort_rdma(&self) {
        if let Some(p) = self.rdma_proxy() {
            p.abort();
        }
    }
}

/// Lock-free 2-slot host-mapped pipeline link between Producer GPU (Stage `s`, TP rank `r`) and
/// Consumer GPU (Stage `s+1`, TP rank `r`), supporting CUDA-Graph decode push/pull and Copy-Engine DMA prefill!
/// Decode (`pp_push_f32`/`pp_pull_f32`, graphed) and bulk DMA prefill (`pp_dma_*`, non-graphed) use
/// independent 2-slot rings and sequence counters so CUDA Graph replays never desync DMA slot parity.
#[derive(Clone)]
pub struct PpLinkEnd {
    pub state_seq_ptr: u64,
    pub ring_dev_ptr: u64,
    pub ready_flags_ptr: u64,
    pub free_flags_ptr: u64,
    pub decode_slot_stride_elems: usize,
    pub dma_state_seq_ptr: u64,
    pub dma_ring_dev_ptr: u64,
    pub dma_ring_host_ptr: usize,
    pub dma_ready_flags_ptr: u64,
    pub dma_free_flags_ptr: u64,
    pub dma_slot_stride_elems: usize,
    pub dma_host_seq: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub dma_min_elems: usize,
}

impl PpLinkEnd {
    /// Producer push of `elems` FP32 values (`res_hc`). Uses Copy-Engine `DtoH` DMA + 1-thread GPU flags
    /// for bulk non-graphed prefill (`allow_dma && elems >= dma_min_elems`) or graphed `pp_push_f32` for small decode!
    pub fn launch_push_f32(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        src_dev_ptr: u64,
        elems: usize,
        allow_dma: bool,
    ) -> Result<()> {
        if elems == 0 {
            return Ok(());
        }
        if allow_dma && elems >= self.dma_min_elems && self.dma_ring_host_ptr != 0 {
            ensure!(elems <= self.dma_slot_stride_elems, "PpLink DMA push {elems} > cap {}", self.dma_slot_stride_elems);
            let slot = (self.dma_host_seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 1) as usize;
            let mut a = PpTransferArgs {
                state_seq: self.dma_state_seq_ptr,
                src: 0,
                dst: 0,
                ring_base: self.dma_ring_dev_ptr,
                ready_flags: self.dma_ready_flags_ptr,
                free_flags: self.dma_free_flags_ptr,
                elems: elems as i32,
                slot_stride_elems: self.dma_slot_stride_elems as i32,
                fixed_slot: slot as i32,
                _pad: 0,
            };
            let dst_host = (self.dma_ring_host_ptr + slot * self.dma_slot_stride_elems * 4) as *mut u8;
            unsafe {
                kernels.launch("pp_dma_wait_free", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut a)?;
                crate::runtime::copy_dtoh_raw_async(dst_host, src_dev_ptr, elems * 4, stream)?;
                kernels.launch("pp_dma_signal_ready", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut a)?;
            }
            return Ok(());
        }
        ensure!(elems <= self.decode_slot_stride_elems, "PpLink push {elems} > cap {}", self.decode_slot_stride_elems);
        let mut a = PpTransferArgs {
            state_seq: self.state_seq_ptr,
            src: src_dev_ptr,
            dst: 0,
            ring_base: self.ring_dev_ptr,
            ready_flags: self.ready_flags_ptr,
            free_flags: self.free_flags_ptr,
            elems: elems as i32,
            slot_stride_elems: self.decode_slot_stride_elems as i32,
            fixed_slot: -1,
            _pad: 0,
        };
        unsafe { kernels.launch("pp_push_f32", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut a) }
    }

    /// Consumer pull of `elems` FP32 values into `dst_dev_ptr`.
    pub fn launch_pull_f32(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        dst_dev_ptr: u64,
        elems: usize,
        allow_dma: bool,
    ) -> Result<()> {
        if elems == 0 {
            return Ok(());
        }
        if allow_dma && elems >= self.dma_min_elems && self.dma_ring_host_ptr != 0 {
            ensure!(elems <= self.dma_slot_stride_elems, "PpLink DMA pull {elems} > cap {}", self.dma_slot_stride_elems);
            let slot = (self.dma_host_seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 1) as usize;
            let mut a = PpTransferArgs {
                state_seq: self.dma_state_seq_ptr,
                src: 0,
                dst: 0,
                ring_base: self.dma_ring_dev_ptr,
                ready_flags: self.dma_ready_flags_ptr,
                free_flags: self.dma_free_flags_ptr,
                elems: elems as i32,
                slot_stride_elems: self.dma_slot_stride_elems as i32,
                fixed_slot: slot as i32,
                _pad: 0,
            };
            let src_host = (self.dma_ring_host_ptr + slot * self.dma_slot_stride_elems * 4) as *const u8;
            unsafe {
                kernels.launch("pp_dma_wait_ready", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut a)?;
                crate::runtime::copy_htod_raw_async(dst_dev_ptr, src_host, elems * 4, stream)?;
                kernels.launch("pp_dma_signal_free", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut a)?;
            }
            return Ok(());
        }
        ensure!(elems <= self.decode_slot_stride_elems, "PpLink pull {elems} > cap {}", self.decode_slot_stride_elems);
        let mut a = PpTransferArgs {
            state_seq: self.state_seq_ptr,
            src: 0,
            dst: dst_dev_ptr,
            ring_base: self.ring_dev_ptr,
            ready_flags: self.ready_flags_ptr,
            free_flags: self.free_flags_ptr,
            elems: elems as i32,
            slot_stride_elems: self.decode_slot_stride_elems as i32,
            fixed_slot: -1,
            _pad: 0,
        };
        unsafe { kernels.launch("pp_pull_f32", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut a) }
    }
}

/// Owned backing storage for a 2-slot pipeline link (`Producer -> Consumer`).
pub struct PpLink {
    pub producer: PpLinkEnd,
    pub consumer: PpLinkEnd,
    _prod_state: DeviceBuffer,
    _cons_state: DeviceBuffer,
    _ring: HostMappedBuffer,
    _ready: HostMappedBuffer,
    _free: HostMappedBuffer,
    _dma_prod_state: DeviceBuffer,
    _dma_cons_state: DeviceBuffer,
    _dma_ring: HostMappedBuffer,
    _dma_ready: HostMappedBuffer,
    _dma_free: HostMappedBuffer,
}

impl PpLink {
    pub fn new(prod_ctx: &Context, cons_ctx: &Context, max_f32_elems: usize) -> Result<Self> {
        let dma_slot_stride_elems = max_f32_elems.max(256).next_multiple_of(64);
        let dma_min_elems = std::env::var("LUNATIC_PP_DMA_MIN_ELEMS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(65_536);
        let decode_slot_stride_elems = dma_slot_stride_elems.min(dma_min_elems.max(65_536)).next_multiple_of(64);
        let prod_state = DeviceBuffer::alloc(prod_ctx, 64)?;
        let cons_state = DeviceBuffer::alloc(cons_ctx, 64)?;
        prod_state.zero()?;
        cons_state.zero()?;
        let ring = HostMappedBuffer::alloc_zeroed_wc(prod_ctx, 2 * decode_slot_stride_elems * 4)?;
        let ready = HostMappedBuffer::alloc_zeroed(prod_ctx, 2 * 16 * 8)?;
        let free = HostMappedBuffer::alloc_zeroed(prod_ctx, 2 * 16 * 8)?;

        let dma_prod_state = DeviceBuffer::alloc(prod_ctx, 64)?;
        let dma_cons_state = DeviceBuffer::alloc(cons_ctx, 64)?;
        dma_prod_state.zero()?;
        dma_cons_state.zero()?;
        // Coherent pinned host DRAM for Copy-Engine `DtoH` -> `HtoD` DMA (avoid WC write-combining reordering!).
        let dma_ring = HostMappedBuffer::alloc_zeroed(prod_ctx, 2 * dma_slot_stride_elems * 4)?;
        let dma_ready = HostMappedBuffer::alloc_zeroed(prod_ctx, 2 * 16 * 8)?;
        let dma_free = HostMappedBuffer::alloc_zeroed(prod_ctx, 2 * 16 * 8)?;

        let dma_ring_host_ptr = dma_ring.host_ptr() as usize;
        let producer = PpLinkEnd {
            state_seq_ptr: prod_state.ptr(),
            ring_dev_ptr: ring.device_ptr_for(prod_ctx)?,
            ready_flags_ptr: ready.device_ptr_for(prod_ctx)?,
            free_flags_ptr: free.device_ptr_for(prod_ctx)?,
            decode_slot_stride_elems,
            dma_state_seq_ptr: dma_prod_state.ptr(),
            dma_ring_dev_ptr: dma_ring.device_ptr_for(prod_ctx)?,
            dma_ring_host_ptr,
            dma_ready_flags_ptr: dma_ready.device_ptr_for(prod_ctx)?,
            dma_free_flags_ptr: dma_free.device_ptr_for(prod_ctx)?,
            dma_slot_stride_elems,
            dma_host_seq: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            dma_min_elems,
        };
        let consumer = PpLinkEnd {
            state_seq_ptr: cons_state.ptr(),
            ring_dev_ptr: ring.device_ptr_for(cons_ctx)?,
            ready_flags_ptr: ready.device_ptr_for(cons_ctx)?,
            free_flags_ptr: free.device_ptr_for(cons_ctx)?,
            decode_slot_stride_elems,
            dma_state_seq_ptr: dma_cons_state.ptr(),
            dma_ring_dev_ptr: dma_ring.device_ptr_for(cons_ctx)?,
            dma_ring_host_ptr,
            dma_ready_flags_ptr: dma_ready.device_ptr_for(cons_ctx)?,
            dma_free_flags_ptr: dma_free.device_ptr_for(cons_ctx)?,
            dma_slot_stride_elems,
            dma_host_seq: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            dma_min_elems,
        };
        Ok(Self {
            producer,
            consumer,
            _prod_state: prod_state,
            _cons_state: cons_state,
            _ring: ring,
            _ready: ready,
            _free: free,
            _dma_prod_state: dma_prod_state,
            _dma_cons_state: dma_cons_state,
            _dma_ring: dma_ring,
            _dma_ready: dma_ready,
            _dma_free: dma_free,
        })
    }
}

/// Distributed all-GPU `VramSharded` PLE scatter/gather communicator across `W = PP * TP` GPUs.
#[derive(Clone)]
pub struct PpPleEndpoint {
    pub state_seq_ptr: u64,
    pub pull_seq_ptr: u64,
    pub shared_bf16_ptr: u64,
    pub ready_flags_ptr: u64,
    pub free_flags_ptr: u64,
    pub rank_id: usize,
    pub world_size: usize,
    pub local_dim: usize,
    pub full_dim: usize,
    pub col_offset: usize,
    pub slot_stride_elems: usize,
    pub stage0_tp_size: usize,
}

impl PpPleEndpoint {
    pub fn launch_scatter(&self, kernels: &Kernels, stream: &Stream, local_bf16: u64, m: usize) -> Result<()> {
        let mut a = PpPleGatherArgs {
            state_seq: self.state_seq_ptr,
            local_bf16,
            shared_bf16: self.shared_bf16_ptr,
            dst_bf16: 0,
            ready_flags: self.ready_flags_ptr,
            free_flags: self.free_flags_ptr,
            m: m as i32,
            local_dim: self.local_dim as i32,
            full_dim: self.full_dim as i32,
            col_offset: self.col_offset as i32,
            rank_id: self.rank_id as i32,
            world_size: self.world_size as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            stage0_tp_size: self.stage0_tp_size as i32,
        };
        unsafe { kernels.launch("pp_ple_scatter_bf16", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut a) }
    }

    pub fn launch_pull(&self, kernels: &Kernels, stream: &Stream, dst_bf16: u64, m: usize) -> Result<()> {
        let mut a = PpPleGatherArgs {
            state_seq: self.pull_seq_ptr,
            local_bf16: 0,
            shared_bf16: self.shared_bf16_ptr,
            dst_bf16,
            ready_flags: self.ready_flags_ptr,
            free_flags: self.free_flags_ptr,
            m: m as i32,
            local_dim: self.local_dim as i32,
            full_dim: self.full_dim as i32,
            col_offset: self.col_offset as i32,
            rank_id: self.rank_id as i32,
            world_size: self.world_size as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            stage0_tp_size: self.stage0_tp_size as i32,
        };
        unsafe { kernels.launch("pp_ple_pull_bf16", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut a) }
    }
}

pub struct PpPleComm {
    pub endpoints: Vec<PpPleEndpoint>,
    _states: Vec<DeviceBuffer>,
    _pull_states: Vec<DeviceBuffer>,
    _shared: HostMappedBuffer,
    _ready: HostMappedBuffer,
    _free: HostMappedBuffer,
}

impl PpPleComm {
    pub fn new(
        ctxs: &[&Context],
        max_rows: usize,
        full_dim: usize,
        local_dim: usize,
        stage0_tp_size: usize,
    ) -> Result<Self> {
        let world_size = ctxs.len();
        ensure!(world_size > 0 && world_size <= 16 && local_dim * world_size == full_dim);
        let slot_stride_elems = (max_rows.max(16) * full_dim).next_multiple_of(64);
        let shared = HostMappedBuffer::alloc_zeroed_wc(ctxs[0], 2 * slot_stride_elems * 2)?;
        let ready = HostMappedBuffer::alloc_zeroed(ctxs[0], 2 * 16 * 16 * 8)?;
        let free = HostMappedBuffer::alloc_zeroed(ctxs[0], 2 * 2 * 16 * 8)?;
        let mut states = Vec::with_capacity(world_size);
        let mut pull_states = Vec::with_capacity(world_size);
        let mut endpoints = Vec::with_capacity(world_size);
        for (r, ctx) in ctxs.iter().enumerate() {
            let st = DeviceBuffer::alloc(ctx, 64)?;
            let pst = DeviceBuffer::alloc(ctx, 64)?;
            st.zero()?;
            pst.zero()?;
            endpoints.push(PpPleEndpoint {
                state_seq_ptr: st.ptr(),
                pull_seq_ptr: pst.ptr(),
                shared_bf16_ptr: shared.device_ptr_for(ctx)?,
                ready_flags_ptr: ready.device_ptr_for(ctx)?,
                free_flags_ptr: free.device_ptr_for(ctx)?,
                rank_id: r,
                world_size,
                local_dim,
                full_dim,
                col_offset: r * local_dim,
                slot_stride_elems,
                stage0_tp_size,
            });
            states.push(st);
            pull_states.push(pst);
        }
        Ok(Self {
            endpoints,
            _states: states,
            _pull_states: pull_states,
            _shared: shared,
            _ready: ready,
            _free: free,
        })
    }
}

/// Owns the shared `TP=4` zero-NCCL host-mapped posted-write rings + Copy-Engine FP8 DMA staging across 4 GPUs.
/// Communicator for a multi-GPU Inkling TP group (`TP=2` via `Tp2Comm` or `TP=4` via `Tp4Comm`).
#[derive(Clone)]
pub enum InklingTpComm {
    Tp2(Arc<Tp2Comm>),
    Tp4(Arc<Tp4Comm>),
}

impl InklingTpComm {
    pub fn mode(&self) -> TpTransportMode {
        match self {
            Self::Tp2(c) => c.mode,
            Self::Tp4(c) => c.mode,
        }
    }

    pub fn endpoints(&self) -> Vec<TpRankEndpoints> {
        match self {
            Self::Tp2(c) => c.endpoints.to_vec(),
            Self::Tp4(c) => c.endpoints.to_vec(),
        }
    }
}

pub struct Tp4Comm {
    pub mode: TpTransportMode,
    pub bulk_mode: TpBulkMode,
    pub endpoints: [TpRankEndpoints; 4],
    _states: [DeviceBuffer; 4],
    _inboxes: HostMappedBuffer,
    _flags: HostMappedBuffer,
    _pkts: HostMappedBuffer,
    _dmas: [DeviceBuffer; 4],
}

impl Tp4Comm {
    pub fn open_auto(
        ctxs: [&Context; 4],
        max_rows: usize,
        hidden: usize,
        syncs_per_step: i32,
    ) -> Result<Self> {
        let slot_stride_elems = (max_rows.max(16) * hidden.max(256)).next_multiple_of(64);
        let inbox_bytes = TP2_RING_SLOTS * 4 * slot_stride_elems * 2;
        let flag_bytes = TP2_RING_SLOTS * 4 * 128; // 128B cacheline per (slot, rank)
        let pkt_bytes = TP2_RING_SLOTS * 4 * 64 * 16;

        let use_wc = std::env::var("LUNATIC_TP_NO_WC").ok().as_deref() != Some("1");
        let inboxes = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctxs[0], inbox_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctxs[0], inbox_bytes)?
        };
        let flags = HostMappedBuffer::alloc_zeroed(ctxs[0], flag_bytes)?;
        let pkts = if use_wc {
            HostMappedBuffer::alloc_zeroed_wc(ctxs[0], pkt_bytes)?
        } else {
            HostMappedBuffer::alloc_zeroed(ctxs[0], pkt_bytes)?
        };

        let bulk_mode = match std::env::var("LUNATIC_TP_BULK").ok().as_deref() {
            Some("push") | Some("direct") => TpBulkMode::DirectPush,
            _ => TpBulkMode::HostDmaFp8,
        };
        let pack_max = (((slot_stride_elems / 32) * 34) + 255) & !255;
        let dma_stage_bytes = (4 * pack_max).max(1024);
        let dma_min_elems = default_dma_min_elems();
        let inbox_host = inboxes.host_ptr() as usize;

        let st0 = init_tp2_state(ctxs[0])?;
        let st1 = init_tp2_state(ctxs[1])?;
        let st2 = init_tp2_state(ctxs[2])?;
        let st3 = init_tp2_state(ctxs[3])?;
        let dma0 = DeviceBuffer::alloc(ctxs[0], dma_stage_bytes)?;
        let dma1 = DeviceBuffer::alloc(ctxs[1], dma_stage_bytes)?;
        let dma2 = DeviceBuffer::alloc(ctxs[2], dma_stage_bytes)?;
        let dma3 = DeviceBuffer::alloc(ctxs[3], dma_stage_bytes)?;

        let mk_ep = |rank: usize, ctx: &Context, st: &DeviceBuffer, dma: &DeviceBuffer| -> Result<TpRankEndpoints> {
            Ok(TpRankEndpoints {
                rank,
                n_ranks: 4,
                mode: TpTransportMode::HostMappedPush,
                bulk_mode,
                dma_min_elems,
                local_ctx_raw: 0,
                peer_ctx_raw: 0,
                state_ptr: st.ptr(),
                remote_inbox_base: inboxes.device_ptr_for(ctx)?,
                local_inbox_base: 0,
                remote_inbox_host: inbox_host,
                local_inbox_host: inbox_host,
                dma_stage_ptr: dma.ptr(),
                dma_stage_bytes,
                dma_rx_stream: None,
                dma_ev_start: None,
                dma_ev_done: None,
                remote_flags: flags.device_ptr_for(ctx)?,
                local_flags: rank as u64,
                remote_pkt_base: pkts.device_ptr_for(ctx)?,
                local_pkt_base: 0,
                slot_stride_elems,
                syncs_per_step,
                rdma_fp8: false,
            })
        };

        let ep0 = mk_ep(0, ctxs[0], &st0, &dma0)?;
        let ep1 = mk_ep(1, ctxs[1], &st1, &dma1)?;
        let ep2 = mk_ep(2, ctxs[2], &st2, &dma2)?;
        let ep3 = mk_ep(3, ctxs[3], &st3, &dma3)?;

        Ok(Self {
            mode: TpTransportMode::HostMappedPush,
            bulk_mode,
            endpoints: [ep0, ep1, ep2, ep3],
            _states: [st0, st1, st2, st3],
            _inboxes: inboxes,
            _flags: flags,
            _pkts: pkts,
            _dmas: [dma0, dma1, dma2, dma3],
        })
    }
}

/// Extracts the `/24` IPv4 subnet `[a, b, c]` from an IPv4-mapped RoCEv2 GID (`::ffff:a.b.c.d`).
fn gid_ipv4_subnet24(gid: &[u8; 16]) -> Option<[u8; 3]> {
    if gid[..10] == [0u8; 10]
        && gid[10] == 0xff
        && gid[11] == 0xff
        && gid[12..16] != [0, 0, 0, 0]
    {
        Some([gid[12], gid[13], gid[14]])
    } else {
        None
    }
}

/// Symmetrically matches local RDMA rails (`0..local_gids.len().min(RDMA_MAX_RAILS)`) against
/// peer RDMA rails (`0..peer_gids.len().min(RDMA_MAX_RAILS)`) by `/24` IPv4 subnet whenever both
/// sides have distinct IPv4 `/24` subnets and share at least one `/24` match; otherwise falls back
/// to positional pairs `(0..n).map(|i| (i, i))`.
pub(crate) fn match_peer_rail_pairs(
    local_gids: &[[u8; 16]],
    peer_gids: &[[u8; 16]],
) -> Vec<(usize, usize)> {
    let n_loc = local_gids.len().min(RDMA_MAX_RAILS);
    let n_peer = peer_gids.len().min(RDMA_MAX_RAILS);
    let n_min = n_loc.min(n_peer);
    if n_min == 0 {
        return Vec::new();
    }
    let local_subs: Vec<Option<[u8; 3]>> = local_gids[..n_loc].iter().map(gid_ipv4_subnet24).collect();
    let peer_subs: Vec<Option<[u8; 3]>> = peer_gids[..n_peer].iter().map(gid_ipv4_subnet24).collect();

    let all_local_distinct = local_subs.iter().all(Option::is_some)
        && (0..n_loc).all(|i| ((i + 1)..n_loc).all(|j| local_subs[i] != local_subs[j]));
    let all_peer_distinct = peer_subs.iter().all(Option::is_some)
        && (0..n_peer).all(|i| ((i + 1)..n_peer).all(|j| peer_subs[i] != peer_subs[j]));

    if all_local_distinct && all_peer_distinct {
        let mut matched = Vec::with_capacity(n_min);
        for (li, ls) in local_subs.iter().enumerate() {
            if let Some(pi) = peer_subs.iter().position(|ps| ps == ls) {
                matched.push((li, pi));
            }
        }
        if !matched.is_empty() {
            return matched;
        }
    }
    (0..n_min).map(|i| (i, i)).collect()
}

#[cfg(test)]
mod rdma_rail_match_tests {
    use super::*;

    fn v4_gid(a: u8, b: u8, c: u8, d: u8) -> [u8; 16] {
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d]
    }

    #[test]
    fn subnet24_matching_handles_swapped_rails_asymmetric_1v2_and_cap() {
        let l = [v4_gid(192, 168, 100, 10), v4_gid(192, 168, 101, 10)];
        // Swapped peer order -> pairs 100.x with 100.x and 101.x with 101.x
        let p_swapped = [v4_gid(192, 168, 101, 11), v4_gid(192, 168, 100, 11)];
        assert_eq!(match_peer_rail_pairs(&l, &p_swapped), vec![(0, 1), (1, 0)]);

        // Symmetric 1-rail vs 2-rail: [101.10] <-> [100.11, 101.11] in BOTH directions!
        let single_101 = [v4_gid(192, 168, 101, 10)];
        let dual_100_101 = [v4_gid(192, 168, 100, 11), v4_gid(192, 168, 101, 11)];
        assert_eq!(match_peer_rail_pairs(&single_101, &dual_100_101), vec![(0, 1)]);
        assert_eq!(match_peer_rail_pairs(&dual_100_101, &single_101), vec![(1, 0)]);

        // Peer reporting > RDMA_MAX_RAILS (3 rails): index 2 is ignored so peer_idx < RDMA_MAX_RAILS
        let peer_three = [
            v4_gid(192, 168, 100, 11),
            v4_gid(192, 168, 102, 11),
            v4_gid(192, 168, 101, 11),
        ];
        let pairs_capped = match_peer_rail_pairs(&l, &peer_three);
        assert_eq!(pairs_capped, vec![(0, 0)]);
        assert!(pairs_capped.iter().all(|&(_, pi)| pi < RDMA_MAX_RAILS));

        // Loopback -> identical order [(0, 0), (1, 1)]
        assert_eq!(match_peer_rail_pairs(&l, &l), vec![(0, 0), (1, 1)]);

        // Same subnet on both local rails -> positional fallback [(0, 0), (1, 1)]
        let l_same = [v4_gid(10, 0, 0, 1), v4_gid(10, 0, 0, 2)];
        let p_same = [v4_gid(10, 0, 0, 3), v4_gid(10, 0, 0, 4)];
        assert_eq!(match_peer_rail_pairs(&l_same, &p_same), vec![(0, 0), (1, 1)]);

        // Non-IPv4 (link-local) GIDs -> positional fallback [(0, 0), (1, 1)]
        let ll = [[0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]; 2];
        assert_eq!(match_peer_rail_pairs(&ll, &ll), vec![(0, 0), (1, 1)]);
    }
}
