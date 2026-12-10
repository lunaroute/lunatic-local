//! Zero-NCCL PCIe-only `TP=1` / `TP=2` topology discovery, `PeerBarPush` vs. `HostMappedPush`
//! startup transport auto-tuner, and CUDA-Graph-capturable communication ring handles.

use crate::params::{Tp2AllReduceArgs, Tp2StepArgs, Tp2VocabRedArgs};
use crate::runtime::{Context, Device, DeviceBuffer, HostMappedBuffer, Kernels, LaunchConfig, Stream};
use anyhow::{bail, ensure, Result};
use std::time::Instant;

pub const TP2_RING_SLOTS: usize = 4;
pub const TP2_DEFAULT_SYNCS_PER_STEP: i32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpTransportMode {
    /// Direct PCIe BAR (or NVLink) posted writes into peer VRAM (`cuCtxEnablePeerAccess`).
    PeerBarPush,
    /// Universal PCIe fallback via cacheline-aligned pinned system RAM (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
    HostMappedPush,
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

/// Resolve `[ordinal]` (`tp=1`) or `[ord0, ord1]` (`tp=2`) from optional `--devices` / `LUNATIC_DEVICES` or PCIe topology.
pub fn resolve_tp_devices(tp_size: usize, explicit_devices: Option<&str>) -> Result<Vec<Device>> {
    ensure!(tp_size == 1 || tp_size == 2, "only TP=1 and TP=2 are supported (got TP={tp_size})");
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
        if tp_size == 2 && ords[0] == ords[1] {
            bail!("--tp 2 requires two distinct GPU ordinals, got {:?}", ords);
        }
        return ords.into_iter().map(Device::get).collect();
    }

    if tp_size == 1 {
        return Ok(vec![Device::get(0)?]);
    }

    let count = Device::count()?;
    ensure!(count >= 2, "--tp 2 requested, but only {count} CUDA GPU(s) detected");
    let mut cands = Vec::with_capacity(count);
    for ord in 0..count {
        let d = Device::get(ord)?;
        if d.sm()?.cc_num() >= 80 {
            let bus = d.pci_bus_id().unwrap_or_default();
            cands.push((ord, bus));
        }
    }
    let pair = pick_best_pcie_pair(&cands).unwrap_or([0, 1]);
    Ok(vec![Device::get(pair[0])?, Device::get(pair[1])?])
}

/// Per-rank device pointers bound into `tp_comm.cu` kernels (valid across CUDA Graph captures).
#[derive(Clone, Copy, Debug)]
pub struct TpRankEndpoints {
    pub rank: usize,
    pub mode: TpTransportMode,
    pub state_ptr: u64,
    pub remote_inbox_base: u64,
    pub local_inbox_base: u64,
    pub remote_inbox_host: usize,
    pub local_inbox_host: usize,
    pub dma_stage_ptr: u64,
    pub remote_flags: u64,
    pub local_flags: u64,
    pub remote_pkt_base: u64,
    pub local_pkt_base: u64,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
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
            "TP=2 AllReduce payload {} elems exceeds ring slot capacity {}",
            total,
            self.slot_stride_elems
        );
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
        // Hardware DMA Copy-Engine prefill AllReduce for `HostMappedPush` (`total >= 65,536`, non-graphed prefill):
        // Uses dedicated PCIe DMA Copy Engines (`cuMemcpyDtoHAsync` + 1-thread GPU flag + `cuMemcpyHtoDAsync`)
        // with coalesced block-scaled FP8 E4M3 (`~5.7x` faster than SM `ld.global.cv` BF16 reads!), or exact BF16
        // via `LUNATIC_TP_DMA_BF16=1`, or opt-out via `LUNATIC_TP_NO_DMA=1`.
        let use_dma = self.mode == TpTransportMode::HostMappedPush
            && norm_w == 0
            && eps >= 0.0
            && (total & 31) == 0
            && total >= 65_536
            && self.remote_inbox_host != 0
            && self.local_inbox_host != 0
            && self.dma_stage_ptr != 0
            && std::env::var("LUNATIC_TP_NO_DMA").ok().as_deref() != Some("1");
        if use_dma {
            let dma_bf16 = std::env::var("LUNATIC_TP_DMA_BF16").ok().as_deref() == Some("1");
            let slot = (sync_idx as usize) & (TP2_RING_SLOTS - 1);
            let slot_byte_off = slot * self.slot_stride_elems * 2;
            let rem_host = (self.remote_inbox_host + slot_byte_off) as *mut u8;
            let loc_host = (self.local_inbox_host + slot_byte_off) as *const u8;
            let n_b32 = total / 32;
            let ctas = (n_b32 as u32).div_ceil(8 * 4).clamp(1, 82);

            if dma_bf16 {
                let bytes = total * 2;
                let mut sa = a;
                sa.local_inbox_base = self.dma_stage_ptr;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(rem_host, local_in, bytes, stream)?;
                    kernels.launch("tp2_dma_sync_flag", &LaunchConfig::new([1, 1, 1], [1, 1, 1], stream), &mut a)?;
                    crate::runtime::copy_htod_raw_async(self.dma_stage_ptr, loc_host, bytes, stream)?;
                    let c8 = ((total / 8) as u32).div_ceil(256).clamp(1, 82);
                    kernels.launch("tp2_dma_sum_bf16", &LaunchConfig::new([c8, 1, 1], [256, 1, 1], stream), &mut sa)?;
                }
            } else {
                let pack_bytes = ((n_b32 * 34) + 15) & !15;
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
            }
            return Ok(());
        }

        // Optional SM-polled block-scaled FP8 E4M3 PCIe AllReduce (`LUNATIC_TP_FP8_AR=1`).
        let use_fp8 = norm_w == 0
            && eps >= 0.0
            && (total & 31) == 0
            && total >= 16_384
            && std::env::var("LUNATIC_TP_FP8_AR").ok().as_deref() == Some("1");
        if use_fp8 {
            let n_b32 = (total / 32) as u32;
            let ctas = n_b32.div_ceil(8 * 4).clamp(1, 64);
            return unsafe {
                kernels.launch("tp2_push_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], stream), &mut a)
            };
        }
        // Single CTA for decode/verify (`total <= 65,536` or fused RMSNorm); 512 threads for wide `H >= 4096` decode!
        let ctas = if norm_w != 0 || eps < 0.0 || total <= 65_536 {
            1u32
        } else {
            (total as u32).div_ceil(8 * 256 * 2).clamp(1, 64)
        };
        let tpb = if ctas == 1 && rows == 1 && hidden >= 4096 { 512u32 } else { 256u32 };
        unsafe { kernels.launch("tp2_push_sum_bf16", &LaunchConfig::new([ctas, 1, 1], [tpb, 1, 1], stream), &mut a) }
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
        let mut a = Tp2VocabRedArgs {
            state: self.state_ptr,
            local_logits,
            draft_toks,
            remote_pkt_base: self.remote_pkt_base,
            local_pkt_base: self.local_pkt_base,
            remote_flags: self.remote_flags,
            local_flags: self.local_flags,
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
        unsafe { kernels.launch("tp2_vocab_argmax_reduce", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut a) }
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
}

/// Owns the shared `TP=2` communication rings across `(ctx0, ctx1)`.
pub struct Tp2Comm {
    pub mode: TpTransportMode,
    pub endpoints: [TpRankEndpoints; 2],
    _states: [DeviceBuffer; 2],
    _storage: TransportStorage,
}

impl Tp2Comm {
    fn build_host_mapped(
        ctx0: &Context,
        ctx1: &Context,
        slot_stride_elems: usize,
        syncs_per_step: i32,
    ) -> Result<(TpTransportMode, [TpRankEndpoints; 2], [DeviceBuffer; 2], TransportStorage)> {
        let inbox_bytes = TP2_RING_SLOTS * slot_stride_elems * 2;
        let flag_bytes = TP2_RING_SLOTS * 128; // 128B cacheline per flag
        let pkt_bytes = TP2_RING_SLOTS * 64 * 16;

        let st0 = DeviceBuffer::alloc(ctx0, 64)?;
        st0.zero()?;
        let st1 = DeviceBuffer::alloc(ctx1, 64)?;
        st1.zero()?;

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
        let dma_stage_bytes = (slot_stride_elems * 2).max(256);
        let dma0 = DeviceBuffer::alloc(ctx0, dma_stage_bytes)?;
        let dma1 = DeviceBuffer::alloc(ctx1, dma_stage_bytes)?;

        let ep0 = TpRankEndpoints {
            rank: 0,
            mode: TpTransportMode::HostMappedPush,
            state_ptr: st0.ptr(),
            remote_inbox_base: inbox0.device_ptr_for(ctx0)?,
            local_inbox_base: inbox1.device_ptr_for(ctx0)?,
            remote_inbox_host: inbox0.host_ptr() as usize,
            local_inbox_host: inbox1.host_ptr() as usize,
            dma_stage_ptr: dma0.ptr(),
            remote_flags: flags0.device_ptr_for(ctx0)?,
            local_flags: flags1.device_ptr_for(ctx0)?,
            remote_pkt_base: pkts0.device_ptr_for(ctx0)?,
            local_pkt_base: pkts1.device_ptr_for(ctx0)?,
            slot_stride_elems,
            syncs_per_step,
        };
        let ep1 = TpRankEndpoints {
            rank: 1,
            mode: TpTransportMode::HostMappedPush,
            state_ptr: st1.ptr(),
            remote_inbox_base: inbox1.device_ptr_for(ctx1)?,
            local_inbox_base: inbox0.device_ptr_for(ctx1)?,
            remote_inbox_host: inbox1.host_ptr() as usize,
            local_inbox_host: inbox0.host_ptr() as usize,
            dma_stage_ptr: dma1.ptr(),
            remote_flags: flags1.device_ptr_for(ctx1)?,
            local_flags: flags0.device_ptr_for(ctx1)?,
            remote_pkt_base: pkts1.device_ptr_for(ctx1)?,
            local_pkt_base: pkts0.device_ptr_for(ctx1)?,
            slot_stride_elems,
            syncs_per_step,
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
    ) -> Result<(TpTransportMode, [TpRankEndpoints; 2], [DeviceBuffer; 2], TransportStorage)> {
        let inbox_bytes = TP2_RING_SLOTS * slot_stride_elems * 2;
        let flag_bytes = TP2_RING_SLOTS * 128;
        let pkt_bytes = TP2_RING_SLOTS * 64 * 16;

        let st0 = DeviceBuffer::alloc(ctx0, 64)?;
        st0.zero()?;
        let st1 = DeviceBuffer::alloc(ctx1, 64)?;
        st1.zero()?;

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

        let ep0 = TpRankEndpoints {
            rank: 0,
            mode: TpTransportMode::PeerBarPush,
            state_ptr: st0.ptr(),
            remote_inbox_base: inbox1.ptr(),
            local_inbox_base: inbox0.ptr(),
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: 0,
            remote_flags: flags1.ptr(),
            local_flags: flags0.ptr(),
            remote_pkt_base: pkts1.ptr(),
            local_pkt_base: pkts0.ptr(),
            slot_stride_elems,
            syncs_per_step,
        };
        let ep1 = TpRankEndpoints {
            rank: 1,
            mode: TpTransportMode::PeerBarPush,
            state_ptr: st1.ptr(),
            remote_inbox_base: inbox0.ptr(),
            local_inbox_base: inbox1.ptr(),
            remote_inbox_host: 0,
            local_inbox_host: 0,
            dma_stage_ptr: 0,
            remote_flags: flags0.ptr(),
            local_flags: flags1.ptr(),
            remote_pkt_base: pkts0.ptr(),
            local_pkt_base: pkts1.ptr(),
            slot_stride_elems,
            syncs_per_step,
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
            },
        ))
    }

    fn bench_endpoints(
        eps: &[TpRankEndpoints; 2],
        ctx0: &Context,
        ctx1: &Context,
        k0: &Kernels,
        k1: &Kernels,
    ) -> Result<f64> {
        let s0 = Stream::new(ctx0, 0)?;
        let s1 = Stream::new(ctx1, 0)?;
        let n_elems = 2304usize; // 4.6 KiB decode vector
        let b0 = DeviceBuffer::alloc(ctx0, n_elems * 2)?;
        b0.zero()?;
        let b1 = DeviceBuffer::alloc(ctx1, n_elems * 2)?;
        b1.zero()?;

        let run_iters = |iters: usize| -> Result<()> {
            std::thread::scope(|scope| -> Result<()> {
                let h1 = scope.spawn(|| -> Result<()> {
                    for _ in 0..iters {
                        eps[1].launch_begin_step(k1, &s1)?;
                        eps[1].launch_allreduce_bf16(k1, &s1, 0, b1.ptr(), 0, 0, b1.ptr(), 0, 0, 0, 1, n_elems, 1e-6)?;
                    }
                    s1.synchronize()
                });
                for _ in 0..iters {
                    eps[0].launch_begin_step(k0, &s0)?;
                    eps[0].launch_allreduce_bf16(k0, &s0, 0, b0.ptr(), 0, 0, b0.ptr(), 0, 0, 0, 1, n_elems, 1e-6)?;
                }
                s0.synchronize()?;
                h1.join().unwrap()
            })
        };

        run_iters(8)?; // warmup
        let t0 = Instant::now();
        run_iters(32)?;
        Ok(t0.elapsed().as_secs_f64() / 32.0)
    }

    /// Open and auto-tune a `TP=2` PCIe communication ring between `(ctx0, ctx1)`.
    /// Honors `LUNATIC_TP_MODE=p2p|host` for explicit testing/override.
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

        let p2p_ok = !force_host && ctx0.enable_peer_access(ctx1)? && ctx1.enable_peer_access(ctx0)?;
        if force_p2p && !p2p_ok {
            bail!("LUNATIC_TP_MODE=p2p requested, but PCIe P2P BAR access is not supported between devices");
        }

        if p2p_ok && force_p2p {
            let (mode, endpoints, _states, _storage) =
                Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step)?;
            return Ok(Self { mode, endpoints, _states, _storage });
        }

        if !p2p_ok {
            let (mode, endpoints, _states, _storage) =
                Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step)?;
            return Ok(Self { mode, endpoints, _states, _storage });
        }

        // Both P2P BAR and HostMapped are available: time 32 decode syncs (~0.3 ms) and keep the faster transport!
        let p2p_cand = Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step)?;
        let p2p_us = Self::bench_endpoints(&p2p_cand.1, ctx0, ctx1, k0, k1).unwrap_or(f64::INFINITY) * 1e6;
        drop(p2p_cand);

        let host_cand = Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step);
        if let Ok(hc) = host_cand {
            let host_us = Self::bench_endpoints(&hc.1, ctx0, ctx1, k0, k1).unwrap_or(f64::INFINITY) * 1e6;
            if host_us + 0.25 < p2p_us {
                // Re-allocate fresh zeroed state counters after micro-bench
                let (mode, endpoints, _states, _storage) =
                    Self::build_host_mapped(ctx0, ctx1, slot_stride_elems, syncs_per_step)?;
                return Ok(Self { mode, endpoints, _states, _storage });
            }
        }

        let (mode, endpoints, _states, _storage) =
            Self::build_peer_vram(ctx0, ctx1, slot_stride_elems, syncs_per_step)?;
        Ok(Self { mode, endpoints, _states, _storage })
    }
}
