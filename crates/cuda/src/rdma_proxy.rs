//! Dual-rail RoCEv2 RDMA ring proxy (`RdmaProxy`) and inline lockstep mailbox (`RdmaMailbox`).
//!
//! [`RdmaProxy`] is layout-agnostic: callers supply per-`(region_id, slot)` TX/RX mappings
//! ([`RdmaRingLayout`]), allowing `Tp2Comm`, `GlimmerTpComm`, and `Neutrino` to share the exact
//! same single-rail low-latency (`< 32 KiB`, direct GPU flag write) and dual-rail striped
//! (`>= 32 KiB`, 64B-aligned split + peer-proxy join) transport engine with zero duplication.

use crate::rdma::{
    RdmaHostBuffer, RdmaMr, RdmaMrInfo, RdmaQp, RdmaQpInfo, RdmaRail, RdmaWc,
};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum number of concurrent ConnectX-7 RoCEv2 rails supported by [`RdmaProxy`].
pub const RDMA_MAX_RAILS: usize = 2;
/// Maximum number of data regions addressable by `rem_flag[7]` (`0=inbox, 1=pkt, 2=bulk`; `3=flag_only`).
pub const RDMA_MAX_REGIONS: usize = 3;
/// Maximum number of ring slots supported by [`RdmaProxy`].
pub const RDMA_MAX_SLOTS: usize = 4;
/// Byte offset of the 64-bit RDMA descriptor inside each 128B flag slot (`word [7]`, byte 56 —
/// same 64B cacheline as `seq` at offset 0, disjoint from words `[0..3]` used by 4-slice
/// pipelined `HostDmaFp8`).
pub const RDMA_FLAG_DESC_BYTE_OFF: u64 = 56;
/// Default payload byte threshold at or above which 2-rail striping activates (`32 KiB`).
pub const RDMA_DEFAULT_DUAL_MIN_BYTES: usize = 32 * 1024;
/// Region ID sentinel meaning "flag-only synchronization, zero payload bytes".
pub const RDMA_REGION_FLAG_ONLY: usize = 3;

/// Number of slots in [`RdmaMailbox`] (4 slots × 4 KiB = 16 KiB total).
pub const RDMA_MAILBOX_SLOTS: usize = 4;
/// Bytes per [`RdmaMailbox`] slot.
pub const RDMA_MAILBOX_SLOT_BYTES: usize = 4096;
/// Byte offset of the 8-byte monotonic sequence flag at the end of each mailbox slot.
pub const RDMA_MAILBOX_FLAG_OFF: usize = RDMA_MAILBOX_SLOT_BYTES - 8;
/// Maximum payload bytes per [`RdmaMailbox::send_bytes`] call (`4080` bytes).
pub const RDMA_MAILBOX_MAX_PAYLOAD: usize = RDMA_MAILBOX_FLAG_OFF - 8;
/// Total byte size of a [`RdmaMailbox`] TX or RX buffer (`16 KiB`).
pub const RDMA_MAILBOX_BUF_BYTES: usize = RDMA_MAILBOX_SLOTS * RDMA_MAILBOX_SLOT_BYTES;

const SQ_BUDGET: u64 = 96;
const SIGNAL_INTERVAL_WRS: u64 = 16;
const IDLE_SPIN_BEFORE_CHECK: u32 = 4096;
const IDLE_BACKOFF_AFTER: Duration = Duration::from_millis(2);
const IDLE_PARK_TIMEOUT: Duration = Duration::from_micros(50);

/// Returns the active dual-rail striping threshold in bytes (`LUNATIC_RDMA_DUAL_MIN_BYTES`, default `32 KiB`).
pub fn rdma_dual_rail_threshold() -> usize {
    std::env::var("LUNATIC_RDMA_DUAL_MIN_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.max(128))
        .unwrap_or(RDMA_DEFAULT_DUAL_MIN_BYTES)
}

/// Per-rail QP + remote MR metadata exchanged over TCP during RDMA ring bring-up.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaRailExchange {
    pub dev_name: String,
    pub data_qp: RdmaQpInfo,
    pub mailbox_qp: Option<RdmaQpInfo>,
    pub rx_inbox: RdmaMrInfo,
    pub rx_pkt: Option<RdmaMrInfo>,
    pub rx_bulk: Option<RdmaMrInfo>,
    pub rx_flags: RdmaMrInfo,
    pub rx_rail_flags: RdmaMrInfo,
    pub mailbox_rx: Option<RdmaMrInfo>,
}

/// Complete RDMA ring handshake exchanged between Rank 0 and Rank 1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaRingHandshake {
    pub rails: Vec<RdmaRailExchange>,
    #[serde(default)]
    pub rdma_fp8: bool,
}

/// Per-`(region_id, slot)` TX/RX byte-range mapping passed to [`RdmaProxy`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RdmaSlotRegion {
    /// Local host virtual address of this `(region, slot)`'s TX buffer (written by local GPU).
    pub tx_host_base: u64,
    /// Per-rail `lkey` for `tx_host_base`.
    pub tx_lkey: [u32; RDMA_MAX_RAILS],
    /// Peer remote virtual address of this `(region, slot)`'s RX buffer (read by peer GPU).
    pub rx_remote_base: u64,
    /// Per-rail `rkey` for `rx_remote_base`.
    pub rx_rkey: [u32; RDMA_MAX_RAILS],
    /// Maximum valid bytes for this slot (`byte_off + byte_len <= capacity`).
    pub capacity: usize,
}

/// Per-slot flag addresses (all 128B cacheline-aligned: `[0] = seq`, `[7]` (`+56 B`) = descriptor).
#[derive(Clone, Copy, Debug, Default)]
pub struct RdmaSlotFlags {
    /// Local host address of `tx_flag[0]` (`*const AtomicU64`; descriptor is at `+RDMA_FLAG_DESC_BYTE_OFF`).
    pub tx_flag_host: u64,
    /// Local host address of `rx_flag[0]` (`*const AtomicU64`, polled by local GPU).
    pub rx_flag_host: u64,
    /// Peer remote address of `rx_flag[0]` (written directly by Rail 0 on single-rail path).
    pub rx_flag_remote: u64,
    /// Per-rail `rkey` for `rx_flag_remote`.
    pub rx_flag_rkey: [u32; RDMA_MAX_RAILS],
    /// Local host addresses `[rail0, rail1]` polled for dual-rail RX completion join.
    pub rx_rail_flag_host: [u64; RDMA_MAX_RAILS],
    /// Peer remote addresses `[rail0, rail1]` written by dual-rail TX splits.
    pub rx_rail_flag_remote: [u64; RDMA_MAX_RAILS],
    /// Per-rail `rkey` for `rx_rail_flag_remote[rail]`.
    pub rx_rail_flag_rkey: [u32; RDMA_MAX_RAILS],
}

/// Complete per-slot buffer & flag layout passed to [`RdmaProxy::start`].
#[derive(Clone, Debug)]
pub struct RdmaRingLayout {
    pub n_slots: usize,
    pub flags: [RdmaSlotFlags; RDMA_MAX_SLOTS],
    pub regions: [[Option<RdmaSlotRegion>; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS],
    pub dual_rail_threshold: usize,
    /// Optional CPU core to pin the proxy thread to when sysfs P-core detection is unavailable
    /// (overridden by `LUNATIC_RDMA_PIN_CPU` / `LUNATIC_RDMA_PIN_CORE` / `LUNATIC_RDMA_NO_PIN=1`).
    pub pin_cpu: Option<usize>,
    /// Optional shared abort flag (e.g., shared with [`RdmaMailbox`] and TCP control plane).
    pub external_abort: Option<Arc<AtomicBool>>,
}

struct ProxyShared {
    stop: AtomicBool,
    aborted: AtomicBool,
    wake_requested: AtomicBool,
    external_abort: Option<Arc<AtomicBool>>,
    n_slots: usize,
    rx_flag_hosts: [u64; RDMA_MAX_SLOTS],
    last_error: Mutex<Option<String>>,
}

impl ProxyShared {
    #[inline]
    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
            || self
                .external_abort
                .as_ref()
                .is_some_and(|a| a.load(Ordering::Acquire))
    }

    #[inline]
    fn poison_rx_flags(&self) {
        for slot in 0..self.n_slots {
            let ptr = self.rx_flag_hosts[slot];
            if ptr != 0 {
                let flag = unsafe { &*(ptr as *const AtomicU64) };
                flag.fetch_max(u64::MAX, Ordering::AcqRel);
            }
        }
    }

    fn record_error(&self, msg: String) {
        if let Ok(mut guard) = self.last_error.lock() {
            if guard.is_none() {
                *guard = Some(msg);
            }
        }
    }
}

/// Pinned background CPU thread mirroring GPU ring writes over 1 or 2 RoCEv2 RDMA rails.
pub struct RdmaProxy {
    shared: Arc<ProxyShared>,
    handle: Option<JoinHandle<()>>,
}

impl RdmaProxy {
    /// Spawns the background RDMA proxy thread over `rails` and `qps` (1 or 2 active rails).
    ///
    /// # Safety contract
    /// All host buffers referenced by `layout` and their registered [`RdmaMr`]s must outlive
    /// this [`RdmaProxy`] (Rust struct drop order: place `RdmaProxy` before `_mrs` and buffers).
    pub fn start(
        rails: Vec<RdmaRail>,
        qps: Vec<RdmaQp>,
        layout: RdmaRingLayout,
    ) -> Result<Self> {
        ensure!(
            !rails.is_empty() && rails.len() <= RDMA_MAX_RAILS,
            "RdmaProxy requires 1..={RDMA_MAX_RAILS} rails, got {}",
            rails.len()
        );
        ensure!(
            rails.len() == qps.len(),
            "RdmaProxy rails/qps count mismatch ({} vs {})",
            rails.len(),
            qps.len()
        );
        ensure!(
            layout.n_slots >= 1 && layout.n_slots <= RDMA_MAX_SLOTS,
            "RdmaProxy n_slots must be in 1..={RDMA_MAX_SLOTS}, got {}",
            layout.n_slots
        );

        let mut rx_flag_hosts = [0u64; RDMA_MAX_SLOTS];
        for s in 0..layout.n_slots {
            ensure!(
                layout.flags[s].tx_flag_host != 0 && layout.flags[s].rx_flag_host != 0,
                "RdmaProxy slot {s} has null tx/rx flag pointer"
            );
            rx_flag_hosts[s] = layout.flags[s].rx_flag_host;
        }

        let shared = Arc::new(ProxyShared {
            stop: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            wake_requested: AtomicBool::new(false),
            external_abort: layout.external_abort.clone(),
            n_slots: layout.n_slots,
            rx_flag_hosts,
            last_error: Mutex::new(None),
        });

        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("lunatic-rdma-proxy".to_string())
            .spawn(move || proxy_thread_main(rails, qps, layout, shared_bg))?;

        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    /// Wakes the proxy thread immediately if it has entered idle backoff.
    #[inline]
    pub fn wake(&self) {
        self.shared.wake_requested.store(true, Ordering::Release);
        if let Some(h) = &self.handle {
            h.thread().unpark();
        }
    }

    /// Marks the link aborted and poisons every local GPU `rx_flag` with `u64::MAX` so any
    /// GPU kernel spinning in `ld.acquire.sys` exits immediately without deadlocking.
    pub fn abort(&self) {
        self.shared.aborted.store(true, Ordering::Release);
        if let Some(ext) = &self.shared.external_abort {
            ext.store(true, Ordering::Release);
        }
        self.shared.poison_rx_flags();
        self.wake();
    }

    /// Returns true if [`abort`](Self::abort) or a fatal RDMA error has been triggered.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.shared.is_aborted()
    }

    /// Returns the first fatal error recorded by the proxy thread, if any.
    pub fn last_error(&self) -> Option<String> {
        self.shared.last_error.lock().ok().and_then(|g| g.clone())
    }

    /// Cleanly stops and joins the proxy thread.
    pub fn join_and_drop(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        // Poison rx_flags on teardown as well so no late/orphaned GPU kernel can spin forever.
        self.shared.poison_rx_flags();
        self.wake();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for RdmaProxy {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn select_pcore_from_sysfs() -> Option<usize> {
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut best: Option<(u64, usize)> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        let Ok(cpu_id) = suffix.parse::<usize>() else {
            continue;
        };
        let cpu_dir = entry.path();
        if let Ok(online) = std::fs::read_to_string(cpu_dir.join("online")) {
            if online.trim() != "1" {
                continue;
            }
        }
        let Ok(freq_str) = std::fs::read_to_string(cpu_dir.join("cpufreq/cpuinfo_max_freq")) else {
            continue;
        };
        let Ok(freq) = freq_str.trim().parse::<u64>() else {
            continue;
        };
        match best {
            Some((best_freq, best_cpu))
                if freq < best_freq || (freq == best_freq && cpu_id <= best_cpu) => {}
            _ => best = Some((freq, cpu_id)),
        }
    }
    best.map(|(_, cpu_id)| cpu_id)
}

fn pin_current_thread_to_pcore(fallback_cpu: Option<usize>) {
    if std::env::var("LUNATIC_RDMA_NO_PIN").ok().as_deref() == Some("1") {
        return;
    }
    let cpu = if let Ok(raw) = std::env::var("LUNATIC_RDMA_PIN_CPU") {
        let s = raw.trim();
        if s == "-1" || s.eq_ignore_ascii_case("off") {
            return;
        }
        s.parse::<usize>().ok()
    } else if let Ok(raw) = std::env::var("LUNATIC_RDMA_PIN_CORE") {
        raw.trim().parse::<usize>().ok()
    } else {
        select_pcore_from_sysfs().or(fallback_cpu)
    };
    let Some(cpu_id) = cpu else {
        return;
    };
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if cpu_id < libc::CPU_SETSIZE as usize {
            libc::CPU_SET(cpu_id, &mut set);
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

/// Computes the 64B-aligned dual-rail split `(half0, half1)` for a payload of `byte_len` bytes.
/// Guarantees `half0 >= 64`, `half0 % 64 == 0`, and `half0 + half1 == byte_len` (zero dropped
/// trailing bytes, even for odd BF16 sizes like `32770`).
#[inline]
pub fn split_dual_rail_bytes(byte_len: usize) -> (usize, usize) {
    let half0 = ((byte_len / 2) & !63).max(64).min(byte_len);
    let half1 = byte_len - half0;
    (half0, half1)
}

fn drain_cq_rail(
    rail: &RdmaRail,
    qp: &RdmaQp,
    sq_head: &mut u64,
    wcs: &mut [RdmaWc; 16],
) -> Result<usize> {
    let n = rail.poll_cq(qp, wcs)?;
    for wc in &wcs[..n] {
        if !wc.is_ok() {
            bail!(
                "RDMA proxy CQ error on `{}` qpn={}: wr_id={} status={} vendor_err=0x{:x}",
                rail.info().dev_name,
                qp.qpn(),
                wc.wr_id,
                wc.status,
                wc.vendor_err
            );
        }
        if wc.wr_id > *sq_head {
            *sq_head = wc.wr_id;
        }
    }
    Ok(n)
}

fn ensure_sq_space(
    rail: &RdmaRail,
    qp: &RdmaQp,
    sq_tail: u64,
    sq_head: &mut u64,
    need_wrs: u64,
    shared: &ProxyShared,
    wcs: &mut [RdmaWc; 16],
) -> Result<bool> {
    while sq_tail.saturating_sub(*sq_head) + need_wrs > SQ_BUDGET {
        if shared.stop.load(Ordering::Acquire) || shared.is_aborted() {
            return Ok(false);
        }
        let n = drain_cq_rail(rail, qp, sq_head, wcs)?;
        if n == 0 {
            std::hint::spin_loop();
        }
    }
    Ok(true)
}

fn proxy_thread_main(
    rails: Vec<RdmaRail>,
    mut qps: Vec<RdmaQp>,
    layout: RdmaRingLayout,
    shared: Arc<ProxyShared>,
) {
    pin_current_thread_to_pcore(layout.pin_cpu);

    let n_rails = rails.len();
    let n_slots = layout.n_slots;
    let dual_threshold = layout.dual_rail_threshold.max(128);

    let mut last_tx_seq = [0u64; RDMA_MAX_SLOTS];
    let mut last_rx_dual_seq = [0u64; RDMA_MAX_SLOTS];
    let mut sq_tail = [0u64; RDMA_MAX_RAILS];
    let mut sq_head = [0u64; RDMA_MAX_RAILS];
    let mut last_sig_tail = [0u64; RDMA_MAX_RAILS];
    let mut wcs = [RdmaWc::default(); 16];

    let mut idle_spins: u32 = 0;
    let mut idle_since: Option<Instant> = None;

    let fail_and_poison = |msg: String, shared: &ProxyShared| {
        eprintln!("[rdma-proxy] fatal error: {msg}");
        shared.record_error(msg);
        shared.aborted.store(true, Ordering::Release);
        if let Some(ext) = &shared.external_abort {
            ext.store(true, Ordering::Release);
        }
        shared.poison_rx_flags();
    };

    'active: loop {
        if shared.stop.load(Ordering::Acquire) {
            break 'active;
        }
        if shared.is_aborted() {
            shared.poison_rx_flags();
            break 'active;
        }

        let mut active = false;

        // 1. Poll GPU TX flags and post RDMA_WRITEs (Relaxed check -> Acquire fence only on hit
        // so ARM64 does not serialize all 4 cacheline loads with `ldar` on every idle spin).
        for slot in 0..n_slots {
            let f = &layout.flags[slot];
            let tx_flag0 = unsafe { &*(f.tx_flag_host as *const AtomicU64) };
            let seq = tx_flag0.load(Ordering::Relaxed);
            if seq <= last_tx_seq[slot] || seq == u64::MAX {
                continue;
            }
            std::sync::atomic::fence(Ordering::Acquire);
            let tx_flag_desc =
                unsafe { &*((f.tx_flag_host + RDMA_FLAG_DESC_BYTE_OFF) as *const AtomicU64) };
            let desc = tx_flag_desc.load(Ordering::Relaxed);
            last_tx_seq[slot] = seq;
            active = true;

            let region_id = ((desc >> 56) & 0xFF) as usize;
            let byte_off = ((desc >> 32) & 0xFF_FFFF) as usize;
            let byte_len = (desc & 0xFFFF_FFFF) as usize;

            if region_id == RDMA_REGION_FLAG_ONLY || byte_len == 0 {
                // Flag-only sync on Rail 0
                match ensure_sq_space(
                    &rails[0],
                    &qps[0],
                    sq_tail[0],
                    &mut sq_head[0],
                    1,
                    &shared,
                    &mut wcs,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        shared.poison_rx_flags();
                        break 'active;
                    }
                    Err(e) => {
                        fail_and_poison(format!("{e:#}"), &shared);
                        break 'active;
                    }
                }
                let next_tail = sq_tail[0] + 1;
                let signaled = next_tail.saturating_sub(last_sig_tail[0]) >= SIGNAL_INTERVAL_WRS;
                if let Err(e) = rails[0].post_write_with_flag(
                    &qps[0],
                    0,
                    0,
                    0,
                    0,
                    0,
                    seq,
                    f.rx_flag_remote,
                    f.rx_flag_rkey[0],
                    next_tail,
                    signaled,
                ) {
                    fail_and_poison(format!("{e:#}"), &shared);
                    break 'active;
                }
                sq_tail[0] = next_tail;
                if signaled {
                    last_sig_tail[0] = next_tail;
                }
                continue;
            }

            let Some(reg) = layout
                .regions
                .get(region_id)
                .and_then(|slots| slots[slot])
            else {
                fail_and_poison(
                    format!("invalid RDMA descriptor region_id={region_id} slot={slot} desc=0x{desc:016x}"),
                    &shared,
                );
                break 'active;
            };
            if byte_off.saturating_add(byte_len) > reg.capacity {
                fail_and_poison(
                    format!(
                        "RDMA descriptor overflow: region={region_id} slot={slot} off={byte_off} len={byte_len} > cap={}",
                        reg.capacity
                    ),
                    &shared,
                );
                break 'active;
            }

            if n_rails >= 2 && byte_len >= dual_threshold {
                // Dual-rail 50/50 striped bulk transfer (64B aligned, zero dropped tail bytes)
                let (half0, half1) = split_dual_rail_bytes(byte_len);

                for r in 0..2 {
                    match ensure_sq_space(
                        &rails[r],
                        &qps[r],
                        sq_tail[r],
                        &mut sq_head[r],
                        2,
                        &shared,
                        &mut wcs,
                    ) {
                        Ok(true) => {}
                        Ok(false) => {
                            shared.poison_rx_flags();
                            break 'active;
                        }
                        Err(e) => {
                            fail_and_poison(format!("{e:#}"), &shared);
                            break 'active;
                        }
                    }
                }

                let next0 = sq_tail[0] + 2;
                let next1 = sq_tail[1] + 2;

                if let Err(e) = rails[0].post_write_with_flag(
                    &qps[0],
                    reg.tx_host_base + byte_off as u64,
                    reg.tx_lkey[0],
                    half0 as u32,
                    reg.rx_remote_base + byte_off as u64,
                    reg.rx_rkey[0],
                    seq,
                    f.rx_rail_flag_remote[0],
                    f.rx_rail_flag_rkey[0],
                    next0,
                    true,
                ) {
                    fail_and_poison(format!("rail0 dual-rail write failed: {e:#}"), &shared);
                    break 'active;
                }
                sq_tail[0] = next0;
                last_sig_tail[0] = next0;

                if let Err(e) = rails[1].post_write_with_flag(
                    &qps[1],
                    reg.tx_host_base + (byte_off + half0) as u64,
                    reg.tx_lkey[1],
                    half1 as u32,
                    reg.rx_remote_base + (byte_off + half0) as u64,
                    reg.rx_rkey[1],
                    seq,
                    f.rx_rail_flag_remote[1],
                    f.rx_rail_flag_rkey[1],
                    next1,
                    true,
                ) {
                    fail_and_poison(format!("rail1 dual-rail write failed: {e:#}"), &shared);
                    break 'active;
                }
                sq_tail[1] = next1;
                last_sig_tail[1] = next1;
            } else {
                // Single-rail low-latency fast path (direct GPU flag write, zero peer-CPU hop!)
                match ensure_sq_space(
                    &rails[0],
                    &qps[0],
                    sq_tail[0],
                    &mut sq_head[0],
                    2,
                    &shared,
                    &mut wcs,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        shared.poison_rx_flags();
                        break 'active;
                    }
                    Err(e) => {
                        fail_and_poison(format!("{e:#}"), &shared);
                        break 'active;
                    }
                }
                let next_tail = sq_tail[0] + 2;
                let signaled = byte_len >= 16_384
                    || next_tail.saturating_sub(last_sig_tail[0]) >= SIGNAL_INTERVAL_WRS;
                if let Err(e) = rails[0].post_write_with_flag(
                    &qps[0],
                    reg.tx_host_base + byte_off as u64,
                    reg.tx_lkey[0],
                    byte_len as u32,
                    reg.rx_remote_base + byte_off as u64,
                    reg.rx_rkey[0],
                    seq,
                    f.rx_flag_remote,
                    f.rx_flag_rkey[0],
                    next_tail,
                    signaled,
                ) {
                    fail_and_poison(format!("rail0 single-rail write failed: {e:#}"), &shared);
                    break 'active;
                }
                sq_tail[0] = next_tail;
                if signaled {
                    last_sig_tail[0] = next_tail;
                }
            }
        }

        // 2. Poll dual-rail RX completion join flags and release peer GPU flag
        if n_rails >= 2 {
            for slot in 0..n_slots {
                let f = &layout.flags[slot];
                let rf0 = unsafe { &*(f.rx_rail_flag_host[0] as *const AtomicU64) };
                let s0 = rf0.load(Ordering::Relaxed);
                if s0 <= last_rx_dual_seq[slot] || s0 == u64::MAX {
                    continue;
                }
                let rf1 = unsafe { &*(f.rx_rail_flag_host[1] as *const AtomicU64) };
                let s1 = rf1.load(Ordering::Relaxed);
                if s1 == s0 {
                    std::sync::atomic::fence(Ordering::Acquire);
                    last_rx_dual_seq[slot] = s0;
                    // Acquire fence after both rail flags + AcqRel fetch_max guarantees both DMA halves
                    // are visible before the GPU observes `s0`, and never overwrites `u64::MAX`.
                    let rx_flag = unsafe { &*(f.rx_flag_host as *const AtomicU64) };
                    rx_flag.fetch_max(s0, Ordering::AcqRel);
                    active = true;
                }
            }
        }

        // 3. Reap CQs on every active rail:
        //    - Active hot path: poll only when signaled WRs are pending (`last_sig_tail > sq_head`).
        //    - Idle path: also poll when any WR (including unsignaled) is in flight (`sq_tail > sq_head`)
        //      so error WCs such as `IBV_WC_RETRY_EXC_ERR` are reaped promptly.
        for r in 0..n_rails {
            let should_poll = (active && last_sig_tail[r] > sq_head[r])
                || (!active
                    && sq_tail[r] > sq_head[r]
                    && (idle_since.is_some() || (idle_spins & 63) == 0));
            if should_poll {
                match drain_cq_rail(&rails[r], &qps[r], &mut sq_head[r], &mut wcs) {
                    Ok(n) => {
                        if n > 0 {
                            active = true;
                        }
                    }
                    Err(e) => {
                        fail_and_poison(format!("{e:#}"), &shared);
                        break 'active;
                    }
                }
            }
        }

        // 4. Idle backoff after 2 ms of inactivity (lock-free park_timeout, unparked by wake())
        if active
            || (shared.wake_requested.load(Ordering::Relaxed)
                && shared.wake_requested.swap(false, Ordering::AcqRel))
        {
            idle_spins = 0;
            idle_since = None;
        } else {
            idle_spins = idle_spins.wrapping_add(1);
            if idle_since.is_none() && idle_spins < IDLE_SPIN_BEFORE_CHECK {
                std::hint::spin_loop();
            } else {
                let since = *idle_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= IDLE_BACKOFF_AFTER {
                    thread::park_timeout(IDLE_PARK_TIMEOUT);
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    }

    // Destroy all QPs immediately on abort/error so the HCA rejects any further peer RDMA_WRITEs
    // into `rx_flags`, then hold `rx_flags` poisoned until `Drop`/`join_and_drop` sets `stop`.
    qps.clear();
    if !shared.stop.load(Ordering::Acquire) {
        while !shared.stop.load(Ordering::Acquire) {
            shared.poison_rx_flags();
            thread::park_timeout(IDLE_PARK_TIMEOUT);
        }
    }
    shared.poison_rx_flags();
}

// ============================================================================
// RdmaMailbox: 16 KiB inline RDMA ring on Rail 0 for per-token / speculative sync
// ============================================================================

struct MailboxTxState {
    qp: RdmaQp,
    sq_tail: u64,
    sq_head: u64,
    last_sig_tail: u64,
    slot_wr_id: [u64; RDMA_MAILBOX_SLOTS],
}

/// 16 KiB (4 × 4 KiB slots) inline RDMA ring on Rail 0 for low-latency host-to-host lockstep
/// sync (`TpTokenGate`, `TpDraftSync`, `TpInklingDraftSync`, `TpQ35TreeSync`, Glimmer tree).
///
/// Field drop order ensures `qp` and MRs are destroyed before the backing `RdmaHostBuffer`s.
pub struct RdmaMailbox {
    rail: RdmaRail,
    tx: Mutex<MailboxTxState>,
    _tx_mr: RdmaMr,
    _rx_mr: RdmaMr,
    tx_lkey: u32,
    peer_rx: RdmaMrInfo,
    tx_buf: RdmaHostBuffer,
    rx_buf: RdmaHostBuffer,
    aborted: Arc<AtomicBool>,
}

unsafe impl Send for RdmaMailbox {}
unsafe impl Sync for RdmaMailbox {}

impl RdmaMailbox {
    /// Constructs an [`RdmaMailbox`] from pre-connected Rail 0 QP and registered 16 KiB TX/RX buffers.
    pub fn new(
        rail: RdmaRail,
        qp: RdmaQp,
        tx_buf: RdmaHostBuffer,
        rx_buf: RdmaHostBuffer,
        tx_mr: RdmaMr,
        rx_mr: RdmaMr,
        peer_rx: RdmaMrInfo,
        aborted: Arc<AtomicBool>,
    ) -> Result<Self> {
        ensure!(
            tx_buf.len() >= RDMA_MAILBOX_BUF_BYTES && rx_buf.len() >= RDMA_MAILBOX_BUF_BYTES,
            "RdmaMailbox requires >= {RDMA_MAILBOX_BUF_BYTES} B TX/RX buffers"
        );
        ensure!(
            peer_rx.len as usize >= RDMA_MAILBOX_BUF_BYTES,
            "RdmaMailbox peer RX MR too small ({} < {RDMA_MAILBOX_BUF_BYTES})",
            peer_rx.len
        );
        let tx_lkey = tx_mr.lkey();
        Ok(Self {
            rail,
            tx: Mutex::new(MailboxTxState {
                qp,
                sq_tail: 0,
                sq_head: 0,
                last_sig_tail: 0,
                slot_wr_id: [0; RDMA_MAILBOX_SLOTS],
            }),
            _tx_mr: tx_mr,
            _rx_mr: rx_mr,
            tx_lkey,
            peer_rx,
            tx_buf,
            rx_buf,
            aborted,
        })
    }

    /// Sends `payload` (`<= 4080 B`) tagged with monotonic sequence `seq` (`1..u64::MAX`) to peer.
    /// Payloads `<= 248 B` (`8 + len <= 256`) are transmitted via `IBV_SEND_INLINE`.
    pub fn send_bytes(&self, seq: u64, payload: &[u8]) -> Result<()> {
        ensure!(
            seq > 0 && seq != u64::MAX,
            "RdmaMailbox seq must be in 1..u64::MAX, got {seq}"
        );
        ensure!(
            payload.len() <= RDMA_MAILBOX_MAX_PAYLOAD,
            "RdmaMailbox payload {} B exceeds max {RDMA_MAILBOX_MAX_PAYLOAD} B",
            payload.len()
        );
        if self.aborted.load(Ordering::Acquire) {
            bail!("RdmaMailbox aborted");
        }

        let slot = (seq as usize) & (RDMA_MAILBOX_SLOTS - 1);
        let slot_off = slot * RDMA_MAILBOX_SLOT_BYTES;
        let total_len = 8 + payload.len();

        let mut tx_guard = self
            .tx
            .lock()
            .map_err(|_| anyhow::anyhow!("RdmaMailbox mutex poisoned"))?;
        let tx = &mut *tx_guard;

        let mut wcs = [RdmaWc::default(); 16];
        // Wait for any previous non-inline DMA read of this TX slot (and ensure SQ room)
        let need_slot_done = tx.slot_wr_id[slot];
        while tx.sq_head < need_slot_done || tx.sq_tail.saturating_sub(tx.sq_head) + 2 > SQ_BUDGET {
            if self.aborted.load(Ordering::Acquire) {
                bail!("RdmaMailbox aborted while waiting for CQ");
            }
            let n = drain_cq_rail(&self.rail, &tx.qp, &mut tx.sq_head, &mut wcs)
                .inspect_err(|_| self.abort())?;
            if n == 0 {
                std::hint::spin_loop();
            }
        }

        // Write `[len: u64 | payload]` into local TX slot
        let tx_base = self.tx_buf.host_ptr() as u64 + slot_off as u64;
        unsafe {
            let dst = tx_base as *mut u8;
            std::ptr::copy_nonoverlapping(
                &(payload.len() as u64).to_le_bytes()[0],
                dst,
                8,
            );
            if !payload.is_empty() {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), dst.add(8), payload.len());
            }
        }

        let is_non_inline = (total_len as u32) > tx.qp.max_inline();
        let next_tail = tx.sq_tail + 2;
        let signaled = is_non_inline
            || next_tail.saturating_sub(tx.last_sig_tail) >= SIGNAL_INTERVAL_WRS;

        let remote_slot = self.peer_rx.addr + slot_off as u64;
        self.rail
            .post_write_with_flag(
                &tx.qp,
                tx_base,
                self.tx_lkey,
                total_len as u32,
                remote_slot,
                self.peer_rx.rkey,
                seq,
                remote_slot + RDMA_MAILBOX_FLAG_OFF as u64,
                self.peer_rx.rkey,
                next_tail,
                signaled,
            )
            .inspect_err(|_| self.abort())?;

        tx.sq_tail = next_tail;
        if signaled {
            tx.last_sig_tail = next_tail;
        }
        if is_non_inline {
            tx.slot_wr_id[slot] = next_tail;
        }

        // Opportunistic non-blocking CQ drain
        let _ = drain_cq_rail(&self.rail, &tx.qp, &mut tx.sq_head, &mut wcs)
            .inspect_err(|_| self.abort())?;
        Ok(())
    }

    /// Waits for sequence `seq` from the peer and returns the payload bytes, or `None`
    /// immediately on [`abort`](Self::abort).
    pub fn recv_bytes(&self, seq: u64) -> Option<Vec<u8>> {
        if seq == 0 || seq == u64::MAX {
            return None;
        }
        let slot = (seq as usize) & (RDMA_MAILBOX_SLOTS - 1);
        let slot_off = slot * RDMA_MAILBOX_SLOT_BYTES;
        let rx_base = self.rx_buf.host_ptr() as u64 + slot_off as u64;
        let flag = unsafe { &*((rx_base + RDMA_MAILBOX_FLAG_OFF as u64) as *const AtomicU64) };

        let mut spins: u32 = 0;
        let mut idle_since: Option<Instant> = None;

        loop {
            let got = flag.load(Ordering::Acquire);
            if got == u64::MAX || self.aborted.load(Ordering::Acquire) {
                return None;
            }
            if got >= seq {
                let len = unsafe {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(rx_base as *const u8, b.as_mut_ptr(), 8);
                    u64::from_le_bytes(b) as usize
                };
                if len > RDMA_MAILBOX_MAX_PAYLOAD {
                    return None;
                }
                let mut out = vec![0u8; len];
                if len > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (rx_base + 8) as *const u8,
                            out.as_mut_ptr(),
                            len,
                        );
                    }
                }
                return Some(out);
            }

            spins = spins.saturating_add(1);
            if spins < IDLE_SPIN_BEFORE_CHECK {
                std::hint::spin_loop();
            } else {
                let since = *idle_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= IDLE_BACKOFF_AFTER {
                    thread::sleep(IDLE_PARK_TIMEOUT);
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    }

    /// Aborts the mailbox and poisons all RX slot flags with `u64::MAX` so any blocked
    /// [`recv_bytes`](Self::recv_bytes) returns `None` immediately.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        for slot in 0..RDMA_MAILBOX_SLOTS {
            let slot_off = slot * RDMA_MAILBOX_SLOT_BYTES;
            let flag = unsafe {
                &*((self.rx_buf.host_ptr() as u64 + slot_off as u64 + RDMA_MAILBOX_FLAG_OFF as u64)
                    as *const AtomicU64)
            };
            flag.fetch_max(u64::MAX, Ordering::AcqRel);
        }
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_rail_split_alignment_preserves_odd_sizes() {
        for len in [128usize, 32768, 32770, 32771, 65535, 65536, 4 * 1024 * 1024 + 2] {
            let (h0, h1) = split_dual_rail_bytes(len);
            assert!(h0 >= 64, "len={len}: half0={h0}");
            assert_eq!(h0 % 64, 0, "len={len}: half0={h0} not 64B aligned");
            assert_eq!(h0 + h1, len, "len={len}: half0+half1 != len");
        }
    }

    #[test]
    fn rdma_ring_handshake_defaults_rdma_fp8_false() {
        let hs: RdmaRingHandshake = serde_json::from_str(r#"{"rails":[]}"#).unwrap();
        assert!(!hs.rdma_fp8);
    }
}
