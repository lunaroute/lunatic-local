//! CUDA NVMe MoE expert streaming (`.moe.qsc` v2 + `<model>.moe.prof` + `moe_cache::ExpertSlotPool`).
//!
//! Enables oversized MoE GGUF checkpoints (`qwen4exp`, `qwen35moe`, ...) to run on discrete CUDA GPUs
//! (e.g. 1× 24 GiB RTX 3090 running 35B–180B MoE models) without modifying any MoE compute kernels:
//! - Allocates one VRAM `ExpertSlotPool` per `(kind, hidden, inter, canons)` class + one shared full-layer
//!   staging buffer per class.
//! - Uses `memmap2::Mmap` on `.moe.qsc` / GGUF shards (zero `pread` syscalls, zero intermediate copy)
//!   with a persistent worker pool and an optional Tier-2 Host RAM split-expert cache (`LUNATIC_MOE_HOST_CACHE_MB`).
//! - At `M = 1` (`act_kind & 0x100`), when `QscMoeMeta::supports_direct_m1` holds, writes the resolved
//!   VRAM slot IDs directly into `expert_offsets[n_experts + 1..]` and launches the exact hand-tuned
//!   `M = 1` kernels directly against the VRAM slot pool (**zero** VRAM-to-VRAM staging copies).
//! - At `M = 2..16` (MTP / DFlash / BurstEdit) or non-direct `M = 1`, resolves active experts through the
//!   VRAM slot pool, gathers only the active experts `pool -> stage` in **one** `qsc_gather_slots` kernel
//!   launch, and runs `QscMoeExperts::launch_prequant_ptrs` on `stage`.
//! - At bulk prefill (`active > n_experts / 2` or `active > pool_slots`), streams active experts
//!   sequentially into `stage` without polluting the `ExpertSlotPool` (scan-resistant).

use anyhow::{anyhow, ensure, Context as _, Result};
use gguf::Gguf;
use memmap2::Mmap;
use moe_cache::{resolve_profile_path, ExpertSlotPool, MoeProfile, PoolConfig};
use quant::Canonical;
use sidecar::{canonical_id, BundleProjKind, ExpertBundleGroup, MoeBundleOpts, Sidecar};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::params::{QscGatherSlotsArgs, QscSplitDesc, QscSplitRawArgs};
use crate::qsc_cuda::{stream_bytes_per_block, QscMoeExperts, QscMoeMeta, QscMoePtrs};
use crate::runtime::{
    copy_dtoh_raw_async as memcpy_dtoh_async, copy_htod_raw_async as memcpy_htod_async, Context,
    Device, DeviceBuffer, Kernels, LaunchConfig, PinnedStaging, Stream,
};

/// Parse `--moe-stream` / `LUNATIC_MOE_STREAM` mode (`Auto` by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeStreamMode {
    Auto,
    On,
    Off,
}

impl MoeStreamMode {
    pub fn from_env() -> Self {
        match std::env::var("LUNATIC_MOE_STREAM").ok().as_deref().map(str::trim) {
            Some("1" | "on" | "true" | "always" | "force") => Self::On,
            Some("0" | "off" | "false" | "never") => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Inspect a GGUF header (0 weight bytes read) and split total bytes into `(pinned_trunk_bytes, routed_expert_bytes)`.
pub fn split_gguf_moe_bytes(g: &Gguf) -> (u64, u64) {
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    let has_separate_output = g.tensors.iter().any(|t| t.name == "output.weight");
    let block_count = g.meta.get_u32(&format!("{arch}.block_count")).unwrap_or(0);
    let nextn = g.meta.get_u32(&format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    let trunk_layers = block_count.saturating_sub(nextn);
    let mut trunk = 0u64;
    let mut routed = 0u64;
    for t in &g.tensors {
        if arch == "qwen4exp" && t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        if has_separate_output && t.name == "token_embd.weight" {
            continue;
        }
        let is_mtp_layer = nextn > 0
            && block_count > 0
            && t.name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(n, _)| n.parse::<u32>().ok())
                .is_some_and(|il| il >= trunk_layers);
        let is_routed = !is_mtp_layer
            && (t.dims.len() == 3 || (t.dims.len() == 4 && t.dims[3] == 1))
            && t.name.starts_with("blk.")
            && (t.name.ends_with(".ffn_gate_exps.weight")
                || t.name.ends_with(".ffn_up_exps.weight")
                || t.name.ends_with(".ffn_gate_up_exps.weight")
                || t.name.ends_with(".ffn_down_exps.weight"));
        if is_routed {
            routed = routed.saturating_add(t.nbytes);
        } else {
            trunk = trunk.saturating_add(t.nbytes);
        }
    }
    (trunk, routed)
}

/// Decide whether `g` should open/build a `.moe.qsc` v2 streaming sidecar on CUDA (`TP = 1`)
/// given `gpu_vram_bytes` and estimated `kv_and_state_bytes`.
pub fn should_stream_moe_gguf(g: &Gguf, gpu_vram_bytes: u64, kv_and_state_bytes: u64) -> bool {
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    if !matches!(arch, "qwen4exp" | "qwen35moe") {
        return false;
    }
    let (trunk_bytes, routed_bytes) = split_gguf_moe_bytes(g);
    if routed_bytes == 0 {
        return false;
    }
    match MoeStreamMode::from_env() {
        MoeStreamMode::Off => false,
        MoeStreamMode::On => true,
        MoeStreamMode::Auto => {
            if std::env::var("LUNATIC_MOE_CACHE_MB").is_ok()
                || std::env::var("LUNATIC_MOE_CACHE_SLOTS").is_ok()
            {
                return true;
            }
            if gpu_vram_bytes == 0 {
                return false;
            }
            let safety_margin = (1024u64 << 20).min(gpu_vram_bytes / 12);
            let full_needed = trunk_bytes
                .saturating_add(routed_bytes)
                .saturating_add(kv_and_state_bytes)
                .saturating_add(safety_margin);
            let min_stream_needed = trunk_bytes
                .saturating_add(kv_and_state_bytes)
                .saturating_add(routed_bytes / 16)
                .saturating_add(safety_margin);
            full_needed > gpu_vram_bytes && min_stream_needed <= gpu_vram_bytes
        }
    }
}

fn available_disk_bytes(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        unsafe {
            let mut sfs: libc::statfs = std::mem::zeroed();
            if libc::statfs(c.as_ptr(), &mut sfs) == 0 {
                return Some((sfs.f_bavail as u64).saturating_mul(sfs.f_bsize as u64));
            }
        }
    }
    None
}

/// Open or atomically build `<model>.moe.qsc` v2 for CUDA streaming MoE execution.
/// Automatically selects `direct_gguf = true` (trunk-only ~2 GiB `.moe.qsc` + direct GGUF expert streaming)
/// when free disk space `< 1.125 * model_bytes` or `LUNATIC_MOE_DIRECT_GGUF=1`.
pub fn open_or_build_moe_sidecar(g: &Gguf, align: u64) -> Result<Sidecar> {
    let sc_path = sidecar::moe_sidecar_path(&g.path);
    let eff_align = align.max(sidecar::BUNDLE_ALIGN);
    let stale = match Sidecar::open(&sc_path) {
        Ok(s) => s.needs_rebuild(g) || s.bundles().is_empty() || s.header().align < eff_align,
        Err(_) => true,
    };
    if stale {
        let (trunk_b, routed_b) = split_gguf_moe_bytes(g);
        let total_b = trunk_b.saturating_add(routed_b);
        let direct_env = std::env::var("LUNATIC_MOE_DIRECT_GGUF").ok();
        let direct_gguf = match direct_env.as_deref().map(str::trim) {
            Some("1" | "true" | "on") => true,
            Some("0" | "false" | "off") => false,
            _ => available_disk_bytes(&sc_path)
                .is_some_and(|free_b| free_b < total_b.saturating_add(total_b / 8)),
        };
        eprintln!(
            "lunatic-local CUDA: building MoE streaming sidecar {} ({})...",
            sc_path.display(),
            if direct_gguf {
                "compact trunk-only + direct GGUF expert streaming"
            } else {
                "16 KiB expert bundles"
            }
        );
        let t0 = std::time::Instant::now();
        sidecar::build_moe_streaming(
            g,
            &sc_path,
            eff_align,
            MoeBundleOpts {
                pin_params: Some(false),
                disk_orders: None,
                direct_gguf,
            },
        )?;
        eprintln!(
            "lunatic-local CUDA: built {} in {:.1}s",
            sc_path.display(),
            t0.elapsed().as_secs_f64()
        );
    }
    Sidecar::open(&sc_path).with_context(|| format!("open MoE sidecar {}", sc_path.display()))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CudaMoeStreamStats {
    pub hits: u64,
    pub misses: u64,
    pub host_ram_hits: u64,
    pub prefill_full_layers: u64,
    pub bytes_read: u64,
    pub pool_slots: usize,
    pub pool_vram_bytes: usize,
    pub stage_vram_bytes: usize,
    pub host_cache_bytes: usize,
    pub direct_gguf: bool,
    pub sync_us: u64,
    pub io_split_us: u64,
    pub htod_us: u64,
    pub dtod_us: u64,
    pub calls_m1: u64,
    pub calls_sparse: u64,
}

impl CudaMoeStreamStats {
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            1.0
        } else {
            self.hits as f64 / tot as f64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CudaPoolClassKey {
    kind: u8,
    hidden: u32,
    inter: u32,
    w13_canon: Canonical,
    up_canon: Canonical,
    dn_canon: Canonical,
}

/// Byte geometry for one expert slot in `QscMoeExperts` layout.
#[derive(Clone, Copy, Debug)]
struct ExpertSlotGeom {
    kind: BundleProjKind,
    hidden: usize,
    inter: usize,
    w13_canon: Canonical,
    up_canon: Canonical,
    dn_canon: Canonical,
    sep_w3: bool,
    gate_c: usize,
    gate_p: usize,
    up_p: usize,
    w13_c: usize,
    w13_p: usize,
    w3_c: usize,
    w3_p: usize,
    w2_c: usize,
    w2_p: usize,
    /// Total contiguous staging bytes for one expert packed as `[w13_c, w13_p, w3_c, w3_p, w2_c, w2_p]`.
    packed_bytes: usize,
}

/// Returns `Some((c_len, p_len, params_first))` if `canon` is a 1- or 2-segment format supported
/// by the GPU-side `qsc_split_raw_slots` deinterleaver.
fn gpu_split_layout(canon: Canonical) -> Option<(i32, i32, i32)> {
    use quant::{segments, STREAM_CODES};
    let segs = segments(canon);
    if segs.len() == 1 && segs[0].0 == STREAM_CODES {
        Some((segs[0].2 as i32, 0, 0))
    } else if segs.len() == 2 {
        let (s0, l0) = (segs[0].0, segs[0].2 as i32);
        let l1 = segs[1].2 as i32;
        if s0 == STREAM_CODES {
            Some((l0, l1, 0))
        } else {
            Some((l1, l0, 1))
        }
    } else {
        None
    }
}

impl ExpertSlotGeom {
    fn gpu_split_ready(&self) -> bool {
        gpu_split_layout(self.w13_canon).is_some()
            && gpu_split_layout(self.up_canon).is_some()
            && gpu_split_layout(self.dn_canon).is_some()
    }

    fn from_group(grp: &ExpertBundleGroup) -> Self {
        let hidden = grp.hidden as usize;
        let inter = grp.inter as usize;
        let (cpb_g, ppb_g) = stream_bytes_per_block(grp.w13_canon);
        let be_g = grp.w13_canon.block_elems() as usize;
        let (cpb_u, ppb_u) = stream_bytes_per_block(grp.up_canon);
        let be_u = grp.up_canon.block_elems() as usize;
        let (cpb_d, ppb_d) = stream_bytes_per_block(grp.dn_canon);
        let be_d = grp.dn_canon.block_elems() as usize;

        let (gate_c, gate_p, up_p, sep_w3, w13_c, w13_p, w3_c, w3_p) = match grp.kind {
            BundleProjKind::SplitGateUpDown => {
                let gc = inter * (hidden / be_g) * cpb_g;
                let gp = inter * (hidden / be_g) * ppb_g;
                let uc = inter * (hidden / be_u) * cpb_u;
                let up = inter * (hidden / be_u) * ppb_u;
                if grp.w13_canon == grp.up_canon {
                    (gc, gp, up, false, gc + uc, gp + up, 0, 0)
                } else {
                    (gc, gp, up, true, gc, gp, uc, up)
                }
            }
            BundleProjKind::FusedGateUpDown => {
                let gc = 2 * inter * (hidden / be_g) * cpb_g;
                let gp = 2 * inter * (hidden / be_g) * ppb_g;
                (gc, gp, 0, false, gc, gp, 0, 0)
            }
            BundleProjKind::TwoProjUpDown => {
                let gc = inter * (hidden / be_g) * cpb_g;
                let gp = inter * (hidden / be_g) * ppb_g;
                (gc, gp, 0, false, gc, gp, 0, 0)
            }
        };
        let w2_c = hidden * (inter / be_d) * cpb_d;
        let w2_p = hidden * (inter / be_d) * ppb_d;
        let packed_bytes = w13_c + w13_p + w3_c + w3_p + w2_c + w2_p;
        Self {
            kind: grp.kind,
            hidden,
            inter,
            w13_canon: grp.w13_canon,
            up_canon: grp.up_canon,
            dn_canon: grp.dn_canon,
            sep_w3,
            gate_c,
            gate_p,
            up_p,
            w13_c,
            w13_p,
            w3_c,
            w3_p,
            w2_c,
            w2_p,
            packed_bytes,
        }
    }

    fn meta(&self, n_experts: usize) -> QscMoeMeta {
        QscMoeMeta {
            w13_canonical: self.w13_canon,
            w13_fmt: canonical_id(self.w13_canon) as i32,
            w3_canonical: self.sep_w3.then_some(self.up_canon),
            w3_fmt: if self.sep_w3 {
                canonical_id(self.up_canon) as i32
            } else {
                -1
            },
            w2_canonical: self.dn_canon,
            w2_fmt: canonical_id(self.dn_canon) as i32,
            n_experts,
            inter: self.inter,
            hidden: self.hidden,
        }
    }
}

struct VramExpertArray {
    w13_codes: DeviceBuffer,
    w13_params: Option<DeviceBuffer>,
    w3_codes: Option<DeviceBuffer>,
    w3_params: Option<DeviceBuffer>,
    w2_codes: DeviceBuffer,
    w2_params: Option<DeviceBuffer>,
    vram_bytes: usize,
}

impl VramExpertArray {
    fn alloc(ctx: &Context, geom: &ExpertSlotGeom, count: usize) -> Result<Self> {
        let c = count.max(1);
        let mut vram = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuffer> {
            let b = bytes.max(256);
            vram = vram.saturating_add(b);
            DeviceBuffer::alloc(ctx, b)
        };
        let w13_codes = alloc(c * geom.w13_c)?;
        let w13_params = if geom.w13_p > 0 {
            Some(alloc(c * geom.w13_p)?)
        } else {
            None
        };
        let w3_codes = if geom.sep_w3 && geom.w3_c > 0 {
            Some(alloc(c * geom.w3_c)?)
        } else {
            None
        };
        let w3_params = if geom.sep_w3 && geom.w3_p > 0 {
            Some(alloc(c * geom.w3_p)?)
        } else {
            None
        };
        let w2_codes = alloc(c * geom.w2_c)?;
        let w2_params = if geom.w2_p > 0 {
            Some(alloc(c * geom.w2_p)?)
        } else {
            None
        };
        Ok(Self {
            w13_codes,
            w13_params,
            w3_codes,
            w3_params,
            w2_codes,
            w2_params,
            vram_bytes: vram,
        })
    }

    fn ptrs(&self, w13_exp_scale: u64, w2_exp_scale: u64) -> QscMoePtrs {
        QscMoePtrs {
            w13_codes: self.w13_codes.ptr(),
            w13_params: self.w13_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w13_exp_scale,
            w3_codes: self.w3_codes.as_ref().map_or(0, DeviceBuffer::ptr),
            w3_params: self.w3_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_codes: self.w2_codes.ptr(),
            w2_params: self.w2_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_exp_scale,
        }
    }

    fn stream_ptrs(&self) -> [u64; 6] {
        [
            self.w13_codes.ptr(),
            self.w13_params.as_ref().map_or(0, DeviceBuffer::ptr),
            self.w3_codes.as_ref().map_or(0, DeviceBuffer::ptr),
            self.w3_params.as_ref().map_or(0, DeviceBuffer::ptr),
            self.w2_codes.ptr(),
            self.w2_params.as_ref().map_or(0, DeviceBuffer::ptr),
        ]
    }

    /// Copy one packed expert (`[w13_c, w13_p, w3_c, w3_p, w2_c, w2_p]`) from pinned host pointer
    /// `src_ptr` into slot `slot_idx` asynchronously on `stream`.
    fn upload_packed_expert_async(
        &self,
        geom: &ExpertSlotGeom,
        slot_idx: usize,
        src_ptr: *const u8,
        stream: &Stream,
    ) -> Result<()> {
        let mut off = 0usize;
        unsafe {
            memcpy_htod_async(
                self.w13_codes.ptr() + (slot_idx * geom.w13_c) as u64,
                src_ptr.add(off),
                geom.w13_c,
                stream,
            )?;
            off += geom.w13_c;
            if let Some(ref p) = self.w13_params {
                memcpy_htod_async(
                    p.ptr() + (slot_idx * geom.w13_p) as u64,
                    src_ptr.add(off),
                    geom.w13_p,
                    stream,
                )?;
                off += geom.w13_p;
            }
            if let Some(ref c3) = self.w3_codes {
                memcpy_htod_async(
                    c3.ptr() + (slot_idx * geom.w3_c) as u64,
                    src_ptr.add(off),
                    geom.w3_c,
                    stream,
                )?;
                off += geom.w3_c;
            }
            if let Some(ref p3) = self.w3_params {
                memcpy_htod_async(
                    p3.ptr() + (slot_idx * geom.w3_p) as u64,
                    src_ptr.add(off),
                    geom.w3_p,
                    stream,
                )?;
                off += geom.w3_p;
            }
            memcpy_htod_async(
                self.w2_codes.ptr() + (slot_idx * geom.w2_c) as u64,
                src_ptr.add(off),
                geom.w2_c,
                stream,
            )?;
            off += geom.w2_c;
            if let Some(ref p2) = self.w2_params {
                memcpy_htod_async(
                    p2.ptr() + (slot_idx * geom.w2_p) as u64,
                    src_ptr.add(off),
                    geom.w2_p,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Batched VRAM-to-VRAM gather of `n_items` `(src_slot, dst_slot)` pairs in ONE CUDA kernel launch.
    fn gather_slots_async(
        &self,
        dst: &VramExpertArray,
        geom: &ExpertSlotGeom,
        d_pairs: u64,
        n_items: usize,
        kernels: &Kernels,
        stream: &Stream,
    ) -> Result<()> {
        if n_items == 0 {
            return Ok(());
        }
        let max_stream_bytes = geom
            .w13_c
            .max(geom.w13_p)
            .max(geom.w3_c)
            .max(geom.w3_p)
            .max(geom.w2_c)
            .max(geom.w2_p);
        // Each thread copies 16 B (`uint4`); 256 threads/CTA = 4 KiB/CTA; target ~4-16 CTAs per expert.
        let blocks_per_item = ((max_stream_bytes.div_ceil(4096)).div_ceil(4)).clamp(1, 16) as u32;
        let mut args = QscGatherSlotsArgs {
            src: self.stream_ptrs(),
            dst: dst.stream_ptrs(),
            bytes: [
                geom.w13_c as i64,
                geom.w13_p as i64,
                geom.w3_c as i64,
                geom.w3_p as i64,
                geom.w2_c as i64,
                geom.w2_p as i64,
            ],
            pairs: d_pairs,
            n_items: n_items as i32,
            _pad: 0,
        };
        unsafe {
            kernels.launch(
                "qsc_gather_slots",
                &LaunchConfig::new([n_items as u32, blocks_per_item, 1], [256, 1, 1], stream),
                &mut args,
            )?;
        }
        Ok(())
    }
}

/// Tier-2 Host RAM cache of already-split `packed_bytes` experts (`[w13_c, w13_p, w3_c, w3_p, w2_c, w2_p]`).
/// Eliminates repeated `split_raw_blocks_into_slot` + disk/page-cache faults when VRAM evicts an expert.
struct HostRamCache {
    exp_bytes: usize,
    cap_slots: usize,
    slab: Vec<u8>,
    key_to_slot: HashMap<(u32, u16), usize>,
    slot_owner: Vec<Option<(u32, u16)>>,
    next_evict: usize,
}

impl HostRamCache {
    fn new(exp_bytes: usize, cap_slots: usize) -> Self {
        if cap_slots == 0 || exp_bytes == 0 {
            return Self {
                exp_bytes,
                cap_slots: 0,
                slab: Vec::new(),
                key_to_slot: HashMap::new(),
                slot_owner: Vec::new(),
                next_evict: 0,
            };
        }
        Self {
            exp_bytes,
            cap_slots,
            slab: vec![0u8; cap_slots * exp_bytes],
            key_to_slot: HashMap::with_capacity(cap_slots),
            slot_owner: vec![None; cap_slots],
            next_evict: 0,
        }
    }

    #[inline]
    fn get_slot(&self, il: u32, eid: u16) -> Option<usize> {
        self.key_to_slot.get(&(il, eid)).copied()
    }

    #[inline]
    fn slab_ptr(&self) -> *const u8 {
        self.slab.as_ptr()
    }

    /// Reserve a slot for `(il, eid)` (round-robin eviction when full) and return its slot index.
    fn reserve_slot(&mut self, il: u32, eid: u16) -> Option<usize> {
        if self.cap_slots == 0 {
            return None;
        }
        if let Some(&s) = self.key_to_slot.get(&(il, eid)) {
            return Some(s);
        }
        let s = self.next_evict;
        self.next_evict = (self.next_evict + 1) % self.cap_slots;
        if let Some(old) = self.slot_owner[s].take() {
            self.key_to_slot.remove(&old);
        }
        self.slot_owner[s] = Some((il, eid));
        self.key_to_slot.insert((il, eid), s);
        Some(s)
    }

    fn insert_from_slice(&mut self, il: u32, eid: u16, packed: &[u8]) {
        if let Some(s) = self.reserve_slot(il, eid) {
            let off = s * self.exp_bytes;
            self.slab[off..off + self.exp_bytes].copy_from_slice(packed);
        }
    }
}

struct PoolClass {
    geom: ExpertSlotGeom,
    pool: ExpertSlotPool,
    vram_pool: VramExpertArray,
    vram_stage: VramExpertArray,
    host_cache: HostRamCache,
    layer_indices: Vec<usize>,
}

struct LayerInfo {
    class_idx: usize,
    group: ExpertBundleGroup,
}

/// Read-only memory-mapped backing store shared with persistent I/O worker threads.
struct BackingMaps {
    sc_mmap: Mmap,
    gguf_mmaps: Vec<Mmap>,
    layers: HashMap<usize, LayerInfo>,
}

/// One fetch job for the persistent lock-free worker pool.
/// - `raw_copy == true`: straight contiguous `memcpy` of raw GGUF projection `proj` from `mmap` into `dst_c_ptr`
///   (GPU `qsc_split_raw_slots` deinterleaves codes & params at 936 GB/s).
/// - `raw_copy == false`: CPU-side split (`.moe.qsc` bundles, 3-segment formats, or Tier-2 RAM cache).
#[derive(Clone, Copy)]
struct FetchTask {
    il: u32,
    eid: u16,
    /// `0 = gate/w13`, `1 = up`, `2 = down`, `u8::MAX = full expert` (`.moe.qsc` bundle or Tier-2 RAM memcpy).
    proj: u8,
    raw_copy: bool,
    dst_c_ptr: usize,
    dst_c_len: usize,
    dst_p_ptr: usize,
    dst_p_len: usize,
    /// Non-zero when the expert is already cached in Tier-2 Host RAM (`host_src_ptr` -> `dst_c_ptr` memcpy).
    host_src_ptr: usize,
}

struct LockFreePool {
    maps: Arc<BackingMaps>,
    epoch: AtomicU64,
    next_idx: AtomicUsize,
    done_count: AtomicUsize,
    bytes_read: AtomicU64,
    shutdown: AtomicBool,
    /// Written by main thread before bumping `epoch` (`Release`), read by workers after seeing `epoch` (`Acquire`).
    geom: std::cell::UnsafeCell<Option<ExpertSlotGeom>>,
    tasks: std::cell::UnsafeCell<Vec<FetchTask>>,
    err: Mutex<Option<String>>,
    /// Fallback sleep parker for idle periods between requests (workers spin ~150 µs before parking).
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

unsafe impl Sync for LockFreePool {}
unsafe impl Send for LockFreePool {}

impl LockFreePool {
    fn run_task(&self, geom: &ExpertSlotGeom, task: &FetchTask) -> Result<u64> {
        if task.host_src_ptr != 0 {
            let src = unsafe { std::slice::from_raw_parts(task.host_src_ptr as *const u8, task.dst_c_len) };
            let dst = unsafe { std::slice::from_raw_parts_mut(task.dst_c_ptr as *mut u8, task.dst_c_len) };
            dst.copy_from_slice(src);
            return Ok(0);
        }
        if task.proj == u8::MAX {
            let dst = unsafe { std::slice::from_raw_parts_mut(task.dst_c_ptr as *mut u8, geom.packed_bytes) };
            return read_expert_from_mmap(&self.maps, geom, task.il, task.eid, dst);
        }
        let li = self
            .maps
            .layers
            .get(&(task.il as usize))
            .ok_or_else(|| anyhow!("missing bundle for layer {}", task.il))?;
        let grp = &li.group;
        let j = task.proj as usize;
        let raw_len = grp.pinned_params_lens[j] as usize;
        if raw_len == 0 {
            return Ok(0);
        }
        let packed = grp.pinned_params_offs[j];
        let shard = (packed >> 56) as usize;
        let base = packed & ((1u64 << 56) - 1);
        let off = (base + (task.eid as u64) * (raw_len as u64)) as usize;
        let mm = self
            .maps
            .gguf_mmaps
            .get(shard)
            .ok_or_else(|| anyhow!("GGUF shard {shard} out of range"))?;
        let raw = mm
            .get(off..off + raw_len)
            .ok_or_else(|| anyhow!("GGUF shard {shard} offset {off}+{raw_len} out of bounds"))?;
        if task.raw_copy {
            let dst = unsafe { std::slice::from_raw_parts_mut(task.dst_c_ptr as *mut u8, raw_len) };
            dst.copy_from_slice(raw);
            return Ok(raw_len as u64);
        }
        let canon = match j {
            0 => geom.w13_canon,
            1 => geom.up_canon,
            _ => geom.dn_canon,
        };
        let dc = unsafe { std::slice::from_raw_parts_mut(task.dst_c_ptr as *mut u8, task.dst_c_len) };
        let dp = if task.dst_p_len > 0 {
            unsafe { std::slice::from_raw_parts_mut(task.dst_p_ptr as *mut u8, task.dst_p_len) }
        } else {
            &mut []
        };
        split_raw_blocks_into_slot(raw, canon, dc, dp);
        Ok(raw_len as u64)
    }

    fn drain_tasks(&self, geom: &ExpertSlotGeom, tasks: &[FetchTask]) {
        let n = tasks.len();
        loop {
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            match self.run_task(geom, &tasks[idx]) {
                Ok(b) => {
                    if b > 0 {
                        self.bytes_read.fetch_add(b, Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let mut eg = self.err.lock().unwrap();
                    if eg.is_none() {
                        *eg = Some(format!("{e:#}"));
                    }
                }
            }
            self.done_count.fetch_add(1, Ordering::Release);
        }
    }
}

/// Persistent lock-free spin-then-park worker pool (`n_workers` background threads + main thread).
struct MoeWorkers {
    n_threads: usize,
    pool: Arc<LockFreePool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl MoeWorkers {
    fn new(maps: Arc<BackingMaps>) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(2, 8);
        let n_bg = n_threads.saturating_sub(1).max(1);
        let pool = Arc::new(LockFreePool {
            maps,
            epoch: AtomicU64::new(0),
            next_idx: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            bytes_read: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            geom: std::cell::UnsafeCell::new(None),
            tasks: std::cell::UnsafeCell::new(Vec::new()),
            err: Mutex::new(None),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_bg);
        for tid in 0..n_bg {
            let p = Arc::clone(&pool);
            let h = std::thread::Builder::new()
                .name(format!("lunatic-moe-io-{tid}"))
                .spawn(move || {
                    let mut last_epoch = 0u64;
                    loop {
                        // Brief spin window (~150 µs) so consecutive layers during decode incur ZERO futex syscalls.
                        let mut cur = p.epoch.load(Ordering::Acquire);
                        if cur == last_epoch && !p.shutdown.load(Ordering::Acquire) {
                            let mut spins = 0u32;
                            while cur == last_epoch && !p.shutdown.load(Ordering::Acquire) {
                                if spins < 4000 {
                                    std::hint::spin_loop();
                                    spins += 1;
                                } else {
                                    let lk = p.park_mu.lock().unwrap();
                                    cur = p.epoch.load(Ordering::Acquire);
                                    if cur == last_epoch && !p.shutdown.load(Ordering::Acquire) {
                                        drop(p.park_cv.wait(lk).unwrap());
                                    }
                                    spins = 0;
                                }
                                cur = p.epoch.load(Ordering::Acquire);
                            }
                        }
                        if p.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        last_epoch = cur;
                        let geom = unsafe { (*p.geom.get()).unwrap() };
                        let tasks = unsafe { &*p.tasks.get() };
                        p.drain_tasks(&geom, tasks);
                    }
                })
                .expect("spawn lunatic-moe-io worker");
            handles.push(h);
        }
        Self {
            n_threads,
            pool,
            handles,
        }
    }

    fn execute(&self, geom: ExpertSlotGeom, tasks: &[FetchTask]) -> Result<u64> {
        let n = tasks.len();
        if n == 0 {
            return Ok(0);
        }
        if n == 1 {
            return self.pool.run_task(&geom, &tasks[0]);
        }
        unsafe {
            *self.pool.geom.get() = Some(geom);
            let tv = &mut *self.pool.tasks.get();
            tv.clear();
            tv.extend_from_slice(tasks);
        }
        self.pool.next_idx.store(0, Ordering::Relaxed);
        self.pool.done_count.store(0, Ordering::Relaxed);
        self.pool.bytes_read.store(0, Ordering::Relaxed);
        if let Ok(mut eg) = self.pool.err.lock() {
            *eg = None;
        }
        self.pool.epoch.fetch_add(1, Ordering::Release);
        self.pool.park_cv.notify_all();

        // Main thread participates directly (zero wake latency for task 0!).
        let tv = unsafe { &*self.pool.tasks.get() };
        self.pool.drain_tasks(&geom, tv);

        while self.pool.done_count.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
        if let Some(err) = self.pool.err.lock().unwrap().take() {
            return Err(anyhow!(err));
        }
        Ok(self.pool.bytes_read.load(Ordering::Relaxed))
    }
}

impl Drop for MoeWorkers {
    fn drop(&mut self) {
        self.pool.shutdown.store(true, Ordering::Release);
        {
            let _lk = self.pool.park_mu.lock().unwrap();
            self.pool.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline(always)]
fn split_fixed_params_codes<const P: usize, const C: usize>(
    raw: &[u8],
    dst_codes: &mut [u8],
    dst_params: &mut [u8],
) {
    let bb = P + C;
    let n_blk = raw.len() / bb;
    debug_assert_eq!(n_blk * bb, raw.len());
    let mut sp = raw.as_ptr();
    let mut dp = dst_params.as_mut_ptr();
    let mut dc = dst_codes.as_mut_ptr();
    unsafe {
        for _ in 0..n_blk {
            std::ptr::copy_nonoverlapping(sp, dp, P);
            std::ptr::copy_nonoverlapping(sp.add(P), dc, C);
            sp = sp.add(bb);
            dp = dp.add(P);
            dc = dc.add(C);
        }
    }
}

#[inline(always)]
fn split_fixed_codes_params<const C: usize, const P: usize>(
    raw: &[u8],
    dst_codes: &mut [u8],
    dst_params: &mut [u8],
) {
    let bb = C + P;
    let n_blk = raw.len() / bb;
    debug_assert_eq!(n_blk * bb, raw.len());
    let mut sp = raw.as_ptr();
    let mut dc = dst_codes.as_mut_ptr();
    let mut dp = dst_params.as_mut_ptr();
    unsafe {
        for _ in 0..n_blk {
            std::ptr::copy_nonoverlapping(sp, dc, C);
            std::ptr::copy_nonoverlapping(sp.add(C), dp, P);
            sp = sp.add(bb);
            dc = dc.add(C);
            dp = dp.add(P);
        }
    }
}

fn split_raw_blocks_into_slot(raw: &[u8], canon: Canonical, dst_codes: &mut [u8], dst_params: &mut [u8]) {
    use quant::{segments, STREAM_CODES};
    match canon {
        Canonical::Q4K => return split_fixed_params_codes::<16, 128>(raw, dst_codes, dst_params),
        Canonical::Q5K => return split_fixed_params_codes::<16, 160>(raw, dst_codes, dst_params),
        Canonical::Q6K => return split_fixed_codes_params::<192, 18>(raw, dst_codes, dst_params),
        Canonical::Iq4Xs => return split_fixed_params_codes::<8, 128>(raw, dst_codes, dst_params),
        Canonical::Q8 => return split_fixed_params_codes::<2, 32>(raw, dst_codes, dst_params),
        Canonical::Q4_0 | Canonical::Iq4Nl => {
            return split_fixed_params_codes::<2, 16>(raw, dst_codes, dst_params);
        }
        Canonical::Mxfp4 => return split_fixed_params_codes::<1, 16>(raw, dst_codes, dst_params),
        Canonical::Q4_1 => return split_fixed_params_codes::<4, 16>(raw, dst_codes, dst_params),
        Canonical::Nvfp4 => return split_fixed_params_codes::<4, 32>(raw, dst_codes, dst_params),
        Canonical::Q3K => return split_fixed_codes_params::<96, 14>(raw, dst_codes, dst_params),
        Canonical::Iq3Xxs => return split_fixed_params_codes::<2, 96>(raw, dst_codes, dst_params),
        Canonical::Iq2Xxs => return split_fixed_params_codes::<2, 64>(raw, dst_codes, dst_params),
        _ => {}
    }
    let segs = segments(canon);
    let bb = canon.block_bytes() as usize;
    if segs.len() == 2 {
        let (s0, o0, l0) = (segs[0].0, segs[0].1 as usize, segs[0].2 as usize);
        let (_s1, o1, l1) = (segs[1].0, segs[1].1 as usize, segs[1].2 as usize);
        let mut ci = 0usize;
        let mut pi = 0usize;
        if s0 == STREAM_CODES {
            for blk in raw.chunks_exact(bb) {
                dst_codes[ci..ci + l0].copy_from_slice(&blk[o0..o0 + l0]);
                dst_params[pi..pi + l1].copy_from_slice(&blk[o1..o1 + l1]);
                ci += l0;
                pi += l1;
            }
        } else {
            for blk in raw.chunks_exact(bb) {
                dst_params[pi..pi + l0].copy_from_slice(&blk[o0..o0 + l0]);
                dst_codes[ci..ci + l1].copy_from_slice(&blk[o1..o1 + l1]);
                pi += l0;
                ci += l1;
            }
        }
        return;
    }
    if segs.len() == 1 {
        dst_codes.copy_from_slice(raw);
        return;
    }
    let mut ci = 0usize;
    let mut pi = 0usize;
    for blk in raw.chunks_exact(bb) {
        for &(stream, start, len) in segs {
            let (st, ln) = (start as usize, len as usize);
            if stream == STREAM_CODES {
                dst_codes[ci..ci + ln].copy_from_slice(&blk[st..st + ln]);
                ci += ln;
            } else {
                dst_params[pi..pi + ln].copy_from_slice(&blk[st..st + ln]);
                pi += ln;
            }
        }
    }
}

/// Zero-syscall, zero-alloc read of one expert `(il, eid)` directly from `BackingMaps` into `dst`.
fn read_expert_from_mmap(
    maps: &BackingMaps,
    geom: &ExpertSlotGeom,
    il: u32,
    eid: u16,
    dst: &mut [u8],
) -> Result<u64> {
    let li = maps
        .layers
        .get(&(il as usize))
        .ok_or_else(|| anyhow!("missing bundle for layer {il}"))?;
    let grp = &li.group;
    debug_assert_eq!(dst.len(), geom.packed_bytes);
    let (w13_c_dst, rest) = dst.split_at_mut(geom.w13_c);
    let (w13_p_dst, rest) = rest.split_at_mut(geom.w13_p);
    let (w3_c_dst, rest) = rest.split_at_mut(geom.w3_c);
    let (w3_p_dst, rest) = rest.split_at_mut(geom.w3_p);
    let (w2_c_dst, w2_p_dst) = rest.split_at_mut(geom.w2_c);

    if grp.direct_gguf {
        let read_proj = |j: usize, canon: Canonical, dc: &mut [u8], dp: &mut [u8]| -> Result<u64> {
            let raw_len = grp.pinned_params_lens[j] as usize;
            if raw_len == 0 {
                return Ok(0);
            }
            let packed = grp.pinned_params_offs[j];
            let shard = (packed >> 56) as usize;
            let base = packed & ((1u64 << 56) - 1);
            let off = (base + (eid as u64) * (raw_len as u64)) as usize;
            let mm = maps
                .gguf_mmaps
                .get(shard)
                .ok_or_else(|| anyhow!("GGUF shard {shard} out of range"))?;
            let raw = mm
                .get(off..off + raw_len)
                .ok_or_else(|| anyhow!("GGUF shard {shard} offset {off}+{raw_len} out of bounds"))?;
            split_raw_blocks_into_slot(raw, canon, dc, dp);
            Ok(raw_len as u64)
        };
        let mut bytes = 0u64;
        match geom.kind {
            BundleProjKind::SplitGateUpDown if !geom.sep_w3 => {
                let (gc, uc) = w13_c_dst.split_at_mut(geom.gate_c);
                let (gp, up) = w13_p_dst.split_at_mut(geom.gate_p);
                bytes += read_proj(0, geom.w13_canon, gc, gp)?;
                bytes += read_proj(1, geom.up_canon, uc, up)?;
            }
            BundleProjKind::SplitGateUpDown => {
                bytes += read_proj(0, geom.w13_canon, w13_c_dst, w13_p_dst)?;
                bytes += read_proj(1, geom.up_canon, w3_c_dst, w3_p_dst)?;
            }
            BundleProjKind::FusedGateUpDown | BundleProjKind::TwoProjUpDown => {
                bytes += read_proj(0, geom.w13_canon, w13_c_dst, w13_p_dst)?;
            }
        }
        bytes += read_proj(2, geom.dn_canon, w2_c_dst, w2_p_dst)?;
        Ok(bytes)
    } else {
        let disk_slot = *grp
            .disk_order
            .get(eid as usize)
            .ok_or_else(|| anyhow!("eid {eid} out of range for layer {}", grp.layer_idx))?
            as u64;
        let slab_off = (grp.file_off + disk_slot * grp.bundle_stride) as usize;
        let slab_len = grp.bundle_stride as usize;
        let slab = maps
            .sc_mmap
            .get(slab_off..slab_off + slab_len)
            .ok_or_else(|| anyhow!(".moe.qsc slab {slab_off}+{slab_len} out of bounds"))?;
        let mut bytes = slab_len as u64;

        let sub = |idx: usize| -> &[u8] {
            let o = grp.sub_offs[idx] as usize;
            let l = grp.sub_lens[idx] as usize;
            &slab[o..o + l]
        };
        let pinned_slice = |proj: usize, per_exp: usize| -> Result<&[u8]> {
            let off = (grp.pinned_params_offs[proj] + (eid as u64) * (per_exp as u64)) as usize;
            maps.sc_mmap
                .get(off..off + per_exp)
                .ok_or_else(|| anyhow!(".moe.qsc pinned params {off}+{per_exp} out of bounds"))
        };

        match geom.kind {
            BundleProjKind::SplitGateUpDown if !geom.sep_w3 => {
                let (gc, uc) = w13_c_dst.split_at_mut(geom.gate_c);
                gc.copy_from_slice(sub(0));
                uc.copy_from_slice(sub(1));
                if geom.w13_p > 0 {
                    let (gp, up) = w13_p_dst.split_at_mut(geom.gate_p);
                    if grp.params_pinned {
                        gp.copy_from_slice(pinned_slice(0, geom.gate_p)?);
                        up.copy_from_slice(pinned_slice(1, geom.up_p)?);
                        bytes += (geom.gate_p + geom.up_p) as u64;
                    } else {
                        gp.copy_from_slice(sub(3));
                        up.copy_from_slice(sub(4));
                    }
                }
            }
            BundleProjKind::SplitGateUpDown => {
                w13_c_dst.copy_from_slice(sub(0));
                w3_c_dst.copy_from_slice(sub(1));
                if geom.w13_p > 0 {
                    if grp.params_pinned {
                        w13_p_dst.copy_from_slice(pinned_slice(0, geom.w13_p)?);
                        bytes += geom.w13_p as u64;
                    } else {
                        w13_p_dst.copy_from_slice(sub(3));
                    }
                }
                if geom.w3_p > 0 {
                    if grp.params_pinned {
                        w3_p_dst.copy_from_slice(pinned_slice(1, geom.w3_p)?);
                        bytes += geom.w3_p as u64;
                    } else {
                        w3_p_dst.copy_from_slice(sub(4));
                    }
                }
            }
            BundleProjKind::FusedGateUpDown | BundleProjKind::TwoProjUpDown => {
                w13_c_dst.copy_from_slice(sub(0));
                if geom.w13_p > 0 {
                    if grp.params_pinned {
                        w13_p_dst.copy_from_slice(pinned_slice(0, geom.w13_p)?);
                        bytes += geom.w13_p as u64;
                    } else {
                        w13_p_dst.copy_from_slice(sub(3));
                    }
                }
            }
        }
        w2_c_dst.copy_from_slice(sub(2));
        if geom.w2_p > 0 {
            if grp.params_pinned {
                w2_p_dst.copy_from_slice(pinned_slice(2, geom.w2_p)?);
                bytes += geom.w2_p as u64;
            } else {
                w2_p_dst.copy_from_slice(sub(5));
            }
        }
        Ok(bytes)
    }
}

pub struct CudaMoeStreamer {
    classes: Vec<PoolClass>,
    maps: Arc<BackingMaps>,
    workers: MoeWorkers,
    /// Pinned host buffer for reading router outputs (`d_eoff`, up to 1024 `i32`s = 4 KiB).
    h_eoff: PinnedStaging,
    /// Pinned host buffer for writing remapped `slot_ids` or gather `(src, dst)` pairs (up to 1024 `i32`s = 4 KiB).
    h_slots: PinnedStaging,
    /// Device buffer holding `(src_slot, dst_slot)` pairs for `qsc_gather_slots`.
    d_gather_pairs: DeviceBuffer,
    /// Device staging buffer for wave-pipelined GPU raw-block splitting (`qsc_split_raw_slots`).
    d_raw_stage: DeviceBuffer,
    /// Pinned host & device buffers for `QscSplitDesc` descriptors.
    h_split_descs: PinnedStaging,
    d_split_descs: DeviceBuffer,
    /// Pinned host staging buffer for parallel miss / full-layer transfers (`<= 32 MiB`).
    h_stage: PinnedStaging,
    profile_path: Option<PathBuf>,
    profile: Option<MoeProfile>,
    stats: CudaMoeStreamStats,
    /// Reusable scratch vectors (avoid per-layer heap allocations).
    active_buf: Vec<(u16, f32)>,
    task_buf: Vec<FetchTask>,
}

impl CudaMoeStreamer {
    /// Allocate VRAM slot pools + shared per-class layer staging buffers from remaining free VRAM,
    /// initialize mmap + persistent workers + Tier-2 Host RAM cache, load `<model>.moe.prof`,
    /// and LBA-prewarm the hottest experts.
    pub fn new(
        ctx: &Context,
        dev: &Device,
        kernels: &Kernels,
        stream: &Stream,
        g: &Gguf,
        sc: &Sidecar,
    ) -> Result<Self> {
        let bundles = sc.bundles();
        ensure!(
            !bundles.is_empty(),
            "CudaMoeStreamer requires a v2 .moe.qsc sidecar with expert bundles"
        );

        let sc_file = File::open(sc.path())
            .with_context(|| format!("open {} for MoE streaming", sc.path().display()))?;
        let sc_mmap = unsafe { Mmap::map(&sc_file) }
            .with_context(|| format!("mmap {}", sc.path().display()))?;
        let any_direct_gguf = bundles.iter().any(|b| b.direct_gguf);
        let mut gguf_mmaps = Vec::new();
        if any_direct_gguf {
            for sp in g.all_shard_paths() {
                let f = File::open(&sp)
                    .with_context(|| format!("open GGUF shard {} for MoE streaming", sp.display()))?;
                let mm = unsafe { Mmap::map(&f) }
                    .with_context(|| format!("mmap GGUF shard {}", sp.display()))?;
                gguf_mmaps.push(mm);
            }
        }

        // 1. Group layers by exact `CudaPoolClassKey`.
        let mut key_to_class: HashMap<CudaPoolClassKey, usize> = HashMap::new();
        let mut class_geoms: Vec<ExpertSlotGeom> = Vec::new();
        let mut class_layers: Vec<Vec<usize>> = Vec::new();
        let mut class_max_nexp: Vec<usize> = Vec::new();
        let mut class_total_exps: Vec<usize> = Vec::new();
        let mut class_bundle_stride: Vec<u64> = Vec::new();
        let mut layer_map: HashMap<usize, LayerInfo> = HashMap::new();

        for grp in bundles {
            let key = CudaPoolClassKey {
                kind: grp.kind as u8,
                hidden: grp.hidden,
                inter: grp.inter,
                w13_canon: grp.w13_canon,
                up_canon: grp.up_canon,
                dn_canon: grp.dn_canon,
            };
            let ci = *key_to_class.entry(key).or_insert_with(|| {
                let idx = class_geoms.len();
                class_geoms.push(ExpertSlotGeom::from_group(grp));
                class_layers.push(Vec::new());
                class_max_nexp.push(0);
                class_total_exps.push(0);
                class_bundle_stride.push(grp.bundle_stride.max(4096));
                idx
            });
            let il = grp.layer_idx as usize;
            class_layers[ci].push(il);
            class_max_nexp[ci] = class_max_nexp[ci].max(grp.n_experts as usize);
            class_total_exps[ci] += grp.n_experts as usize;
            layer_map.insert(
                il,
                LayerInfo {
                    class_idx: ci,
                    group: grp.clone(),
                },
            );
        }

        // 2. Allocate per-class full-layer staging buffers first so we know exact remaining free VRAM.
        let mut stage_bufs = Vec::with_capacity(class_geoms.len());
        let mut total_stage_vram = 0usize;
        for ci in 0..class_geoms.len() {
            let sb = VramExpertArray::alloc(ctx, &class_geoms[ci], class_max_nexp[ci])?;
            total_stage_vram += sb.vram_bytes;
            stage_bufs.push(sb);
        }

        // 3. Determine VRAM budget for the ExpertSlotPool(s) and Tier-2 Host RAM cache budget.
        let _ = dev;
        let (free_vram, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let headroom = ((512usize << 20).min(total_vram / 16)).max(256usize << 20);
        let auto_budget = free_vram.saturating_sub(headroom);
        let env_mb = std::env::var("LUNATIC_MOE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let env_slots = std::env::var("LUNATIC_MOE_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let pool_budget_bytes = match env_mb {
            Some(mb) => (mb << 20).min(auto_budget.max(64 << 20)),
            None => auto_budget,
        };

        let total_weight: u128 = (0..class_geoms.len())
            .map(|ci| class_total_exps[ci] as u128 * class_geoms[ci].packed_bytes as u128)
            .sum::<u128>()
            .max(1);

        // Opt-in Tier-2 Host RAM split-expert cache (`LUNATIC_MOE_HOST_CACHE_MB=<MiB>`; default 0,
        // since `mmap` + persistent workers already reuse the OS page cache with zero page-fault overhead).
        let host_cache_budget_bytes: usize = std::env::var("LUNATIC_MOE_HOST_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(0);

        let mut classes = Vec::with_capacity(class_geoms.len());
        let mut total_pool_slots = 0usize;
        let mut total_pool_vram = 0usize;
        let mut total_host_cache_bytes = 0usize;
        let mut max_exp_bytes = 0usize;

        for (ci, vram_stage) in stage_bufs.into_iter().enumerate() {
            let geom = class_geoms[ci];
            max_exp_bytes = max_exp_bytes.max(geom.packed_bytes);
            let max_logical = class_total_exps[ci];
            let slots = if let Some(forced) = env_slots {
                forced.clamp(1, max_logical)
            } else {
                let share = ((pool_budget_bytes as u128)
                    * (class_total_exps[ci] as u128 * geom.packed_bytes as u128)
                    / total_weight) as usize;
                let min_s = 16usize.min(max_logical);
                (share / geom.packed_bytes.max(1)).clamp(min_s, max_logical)
            };
            let vram_pool = VramExpertArray::alloc(ctx, &geom, slots)?;
            total_pool_slots += slots;
            total_pool_vram += vram_pool.vram_bytes;

            // Only allocate Tier-2 Host RAM cache if not all experts already fit in VRAM.
            let host_slots = if slots < max_logical && host_cache_budget_bytes > 0 {
                let h_share = ((host_cache_budget_bytes as u128)
                    * (class_total_exps[ci] as u128 * geom.packed_bytes as u128)
                    / total_weight) as usize;
                (h_share / geom.packed_bytes.max(1)).min(max_logical)
            } else {
                0
            };
            let host_cache = HostRamCache::new(geom.packed_bytes, host_slots);
            total_host_cache_bytes += host_slots * geom.packed_bytes;

            let pool = ExpertSlotPool::new(PoolConfig {
                total_slots: slots as u32,
                bundle_stride: class_bundle_stride[ci],
            });
            classes.push(PoolClass {
                geom,
                pool,
                vram_pool,
                vram_stage,
                host_cache,
                layer_indices: std::mem::take(&mut class_layers[ci]),
            });
        }

        // 4. Allocate pinned host staging buffers + device gather/split staging buffers.
        let h_eoff = PinnedStaging::alloc(ctx, 4096)?;
        let h_slots = PinnedStaging::alloc(ctx, 4096)?;
        let d_gather_pairs = DeviceBuffer::alloc(ctx, 4096)?;
        let stage_cap = (32usize << 20).max(max_exp_bytes.saturating_mul(8));
        let h_stage = PinnedStaging::alloc(ctx, stage_cap)?;
        let d_raw_stage = DeviceBuffer::alloc(ctx, stage_cap)?;
        let h_split_descs = PinnedStaging::alloc(ctx, 16 * 1024)?;
        let d_split_descs = DeviceBuffer::alloc(ctx, 16 * 1024)?;

        // 5. Open or initialize persistent `<model>.moe.prof`.
        let n_layers_u32 = bundles.iter().map(|b| b.layer_idx + 1).max().unwrap_or(0);
        let max_nexp_u32 = bundles.iter().map(|b| b.n_experts).max().unwrap_or(0);
        let prof_path = resolve_profile_path(&g.path, &sc.header().hparams_fp, None);
        let profile = prof_path.as_ref().map(|pp| {
            MoeProfile::load_checked(pp, &sc.header().hparams_fp, n_layers_u32, max_nexp_u32)
                .ok()
                .unwrap_or_else(|| {
                    MoeProfile::new(sc.header().hparams_fp, n_layers_u32, max_nexp_u32, 8, false)
                })
        });

        let maps = Arc::new(BackingMaps {
            sc_mmap,
            gguf_mmaps,
            layers: layer_map,
        });
        let workers = MoeWorkers::new(Arc::clone(&maps));

        let mut me = Self {
            classes,
            maps,
            workers,
            h_eoff,
            h_slots,
            d_gather_pairs,
            d_raw_stage,
            h_split_descs,
            d_split_descs,
            h_stage,
            profile_path: prof_path,
            profile,
            stats: CudaMoeStreamStats {
                pool_slots: total_pool_slots,
                pool_vram_bytes: total_pool_vram,
                stage_vram_bytes: total_stage_vram,
                host_cache_bytes: total_host_cache_bytes,
                direct_gguf: any_direct_gguf,
                ..Default::default()
            },
            active_buf: Vec::with_capacity(64),
            task_buf: Vec::with_capacity(64),
        };

        // 6. Startup LBA-sorted prewarm.
        let t_pre = std::time::Instant::now();
        me.prewarm(kernels, stream)?;
        eprintln!(
            "lunatic-local CUDA moe-stream: {} ({} pool slots, {:.2} GiB VRAM pool + {:.2} GiB staging + {:.2} GiB RAM cache, {} io threads, prewarmed in {:.2}s)",
            if any_direct_gguf { "direct GGUF" } else { ".moe.qsc bundles" },
            total_pool_slots,
            total_pool_vram as f64 / (1u64 << 30) as f64,
            total_stage_vram as f64 / (1u64 << 30) as f64,
            total_host_cache_bytes as f64 / (1u64 << 30) as f64,
            me.workers.n_threads,
            t_pre.elapsed().as_secs_f64(),
        );
        Ok(me)
    }

    pub fn stats(&self) -> CudaMoeStreamStats {
        self.stats
    }

    pub fn vram_bytes(&self) -> usize {
        self.stats.pool_vram_bytes + self.stats.stage_vram_bytes
    }

    fn prewarm(&mut self, kernels: &Kernels, stream: &Stream) -> Result<()> {
        let mut total_bytes = 0u64;
        for ci in 0..self.classes.len() {
            let cap = self.classes[ci].pool.total_slots() as usize;
            if cap == 0 {
                continue;
            }
            let layer_indices = self.classes[ci].layer_indices.clone();
            let bundle_kib = (self.classes[ci].geom.packed_bytes / 1024).max(1) as u32;
            let mut warm: Vec<(u32, u16, f32, u32)> = Vec::new();
            if let Some(ref prof) = self.profile {
                let mut per_layer_nexp = Vec::new();
                for &il in &layer_indices {
                    if let Some(li) = self.maps.layers.get(&il) {
                        per_layer_nexp.push((il as u32, li.group.n_experts, bundle_kib));
                    }
                }
                let picked = prof.select_warm_experts(&per_layer_nexp, cap, 2);
                for (il, eid, score) in picked {
                    warm.push((il, eid, score, bundle_kib));
                }
            }
            if warm.is_empty() {
                let mut eid = 0u16;
                'outer: loop {
                    let mut any = false;
                    for &il in &layer_indices {
                        if let Some(li) = self.maps.layers.get(&il) {
                            if (eid as u32) < li.group.n_experts {
                                any = true;
                                warm.push((il as u32, eid, 1.0, bundle_kib));
                                if warm.len() >= cap {
                                    break 'outer;
                                }
                            }
                        }
                    }
                    if !any {
                        break;
                    }
                    eid = eid.saturating_add(1);
                }
            }
            let mut seeded = self.classes[ci].pool.seed_warm_experts(&warm);
            seeded.sort_unstable_by_key(|&(_slot, il, eid)| {
                self.maps
                    .layers
                    .get(&(il as usize))
                    .map(|li| Self::expert_disk_key(&li.group, eid))
                    .unwrap_or((0, 0))
            });
            total_bytes += self.load_slot_batch(ci, &seeded, false, kernels, stream)?;
        }
        stream.synchronize()?;
        self.stats.bytes_read = self.stats.bytes_read.saturating_add(total_bytes);
        Ok(())
    }

    fn expert_disk_key(grp: &ExpertBundleGroup, eid: u16) -> (u64, u64) {
        if grp.direct_gguf {
            let packed = grp.pinned_params_offs[0];
            let shard = packed >> 56;
            let base = packed & ((1u64 << 56) - 1);
            (shard, base + (eid as u64) * grp.pinned_params_lens[0])
        } else {
            let dslot = grp.disk_order.get(eid as usize).copied().unwrap_or(0) as u64;
            (0, grp.file_off + dslot * grp.bundle_stride)
        }
    }

    /// Parallel mmap/host-cache read into `h_stage`, optional Tier-2 RAM populate, then async HtoD
    /// into either `vram_pool` (`to_stage == false`) or `vram_stage` (`to_stage == true`).
    /// Each item is `(dst_slot, phys_layer, eid)`.
    fn load_slot_batch(
        &mut self,
        ci: usize,
        items: &[(u32, u32, u16)],
        to_stage: bool,
        kernels: &Kernels,
        stream: &Stream,
    ) -> Result<u64> {
        if items.is_empty() {
            return Ok(0);
        }
        let geom = self.classes[ci].geom;
        let exp_b = geom.packed_bytes;
        let has_host_cache = self.classes[ci].host_cache.cap_slots > 0;
        let use_gpu_split = !has_host_cache
            && geom.gpu_split_ready()
            && self
                .maps
                .layers
                .get(&(items[0].1 as usize))
                .is_some_and(|li| li.group.direct_gguf);

        if use_gpu_split {
            return self.load_slot_batch_gpu_split(ci, items, to_stage, kernels, stream);
        }

        let max_per_chunk = (self.h_stage.len() / exp_b).max(1);
        let mut total_bytes = 0u64;

        for chunk in items.chunks(max_per_chunk) {
            let n = chunk.len();
            let base_dst = self.h_stage.as_mut_slice().as_mut_ptr() as usize;
            let host_slab_ptr = self.classes[ci].host_cache.slab_ptr() as usize;

            self.task_buf.clear();
            let mut ram_hits = 0u64;
            let mut cache_misses_in_chunk: Vec<(usize, u32, u16)> = Vec::new();
            for (i, &(_slot, il, eid)) in chunk.iter().enumerate() {
                let dst0 = base_dst + i * exp_b;
                if let Some(hs) = self.classes[ci].host_cache.get_slot(il, eid) {
                    ram_hits += 1;
                    self.task_buf.push(FetchTask {
                        il,
                        eid,
                        proj: u8::MAX,
                        raw_copy: false,
                        dst_c_ptr: dst0,
                        dst_c_len: exp_b,
                        dst_p_ptr: 0,
                        dst_p_len: 0,
                        host_src_ptr: host_slab_ptr + hs * exp_b,
                    });
                } else {
                    if has_host_cache {
                        cache_misses_in_chunk.push((i, il, eid));
                    }
                    let is_direct = self
                        .maps
                        .layers
                        .get(&(il as usize))
                        .is_some_and(|li| li.group.direct_gguf);
                    if is_direct {
                        let w13_c_off = dst0;
                        let w13_p_off = w13_c_off + geom.w13_c;
                        let w3_c_off = w13_p_off + geom.w13_p;
                        let w3_p_off = w3_c_off + geom.w3_c;
                        let w2_c_off = w3_p_off + geom.w3_p;
                        let w2_p_off = w2_c_off + geom.w2_c;
                        match geom.kind {
                            BundleProjKind::SplitGateUpDown if !geom.sep_w3 => {
                                self.task_buf.push(FetchTask {
                                    il,
                                    eid,
                                    proj: 0,
                                    raw_copy: false,
                                    dst_c_ptr: w13_c_off,
                                    dst_c_len: geom.gate_c,
                                    dst_p_ptr: w13_p_off,
                                    dst_p_len: geom.gate_p,
                                    host_src_ptr: 0,
                                });
                                self.task_buf.push(FetchTask {
                                    il,
                                    eid,
                                    proj: 1,
                                    raw_copy: false,
                                    dst_c_ptr: w13_c_off + geom.gate_c,
                                    dst_c_len: geom.w13_c - geom.gate_c,
                                    dst_p_ptr: w13_p_off + geom.gate_p,
                                    dst_p_len: geom.up_p,
                                    host_src_ptr: 0,
                                });
                            }
                            BundleProjKind::SplitGateUpDown => {
                                self.task_buf.push(FetchTask {
                                    il,
                                    eid,
                                    proj: 0,
                                    raw_copy: false,
                                    dst_c_ptr: w13_c_off,
                                    dst_c_len: geom.w13_c,
                                    dst_p_ptr: w13_p_off,
                                    dst_p_len: geom.w13_p,
                                    host_src_ptr: 0,
                                });
                                self.task_buf.push(FetchTask {
                                    il,
                                    eid,
                                    proj: 1,
                                    raw_copy: false,
                                    dst_c_ptr: w3_c_off,
                                    dst_c_len: geom.w3_c,
                                    dst_p_ptr: w3_p_off,
                                    dst_p_len: geom.w3_p,
                                    host_src_ptr: 0,
                                });
                            }
                            BundleProjKind::FusedGateUpDown | BundleProjKind::TwoProjUpDown => {
                                self.task_buf.push(FetchTask {
                                    il,
                                    eid,
                                    proj: 0,
                                    raw_copy: false,
                                    dst_c_ptr: w13_c_off,
                                    dst_c_len: geom.w13_c,
                                    dst_p_ptr: w13_p_off,
                                    dst_p_len: geom.w13_p,
                                    host_src_ptr: 0,
                                });
                            }
                        }
                        self.task_buf.push(FetchTask {
                            il,
                            eid,
                            proj: 2,
                            raw_copy: false,
                            dst_c_ptr: w2_c_off,
                            dst_c_len: geom.w2_c,
                            dst_p_ptr: w2_p_off,
                            dst_p_len: geom.w2_p,
                            host_src_ptr: 0,
                        });
                    } else {
                        self.task_buf.push(FetchTask {
                            il,
                            eid,
                            proj: u8::MAX,
                            raw_copy: false,
                            dst_c_ptr: dst0,
                            dst_c_len: exp_b,
                            dst_p_ptr: 0,
                            dst_p_len: 0,
                            host_src_ptr: 0,
                        });
                    }
                }
            }
            self.stats.host_ram_hits += ram_hits;

            let t_io = std::time::Instant::now();
            total_bytes += self.workers.execute(geom, &self.task_buf)?;
            let io_us = t_io.elapsed().as_micros() as u64;

            // Async HtoD immediately so GPU DMA starts BEFORE any optional Tier-2 RAM populate!
            let t_htod = std::time::Instant::now();
            let target = if to_stage {
                &self.classes[ci].vram_stage
            } else {
                &self.classes[ci].vram_pool
            };
            let base_ptr = self.h_stage.as_ptr();
            for (i, &(dst_slot, _il, _eid)) in chunk.iter().enumerate() {
                let src_ptr = unsafe { base_ptr.add(i * exp_b) };
                target.upload_packed_expert_async(&geom, dst_slot as usize, src_ptr, stream)?;
            }
            let htod_us = t_htod.elapsed().as_micros() as u64;

            if has_host_cache && !cache_misses_in_chunk.is_empty() {
                let t_pop = std::time::Instant::now();
                let h_slice = unsafe { std::slice::from_raw_parts(base_ptr, n * exp_b) };
                for (i, il, eid) in cache_misses_in_chunk {
                    self.classes[ci]
                        .host_cache
                        .insert_from_slice(il, eid, &h_slice[i * exp_b..(i + 1) * exp_b]);
                }
                self.stats.io_split_us += t_pop.elapsed().as_micros() as u64;
            }

            if items.len() > max_per_chunk {
                stream.synchronize()?;
            }
            self.stats.io_split_us += io_us;
            self.stats.htod_us += htod_us;
        }
        Ok(total_bytes)
    }

    /// Wave-pipelined GPU-side raw-block deinterleaver (`direct_gguf`):
    /// CPU copies contiguous raw GGUF projections from `mmap` -> `h_stage` (no CPU block-splitting!),
    /// then ONE `cuMemcpyHtoDAsync_v2` per wave + ONE `qsc_split_raw_slots` kernel deinterleaves
    /// directly into `vram_pool`/`vram_stage` at 936 GB/s while CPU prepares the next wave!
    fn load_slot_batch_gpu_split(
        &mut self,
        ci: usize,
        items: &[(u32, u32, u16)],
        to_stage: bool,
        kernels: &Kernels,
        stream: &Stream,
    ) -> Result<u64> {
        let geom = self.classes[ci].geom;
        let exp_b = geom.packed_bytes;
        let (c0, p0, pf0) = gpu_split_layout(geom.w13_canon).unwrap();
        let (c1, p1, pf1) = gpu_split_layout(geom.up_canon).unwrap();
        let (c2, p2, pf2) = gpu_split_layout(geom.dn_canon).unwrap();
        let desc_sz = std::mem::size_of::<QscSplitDesc>();
        let max_descs = self.h_split_descs.len() / desc_sz;
        // Up to 3 descriptors per expert, aligned to 16 B per projection inside `h_stage`/`d_raw_stage`.
        let exp_cap_bytes = exp_b + 64;
        let max_per_chunk = (self.h_stage.len() / exp_cap_bytes)
            .min(max_descs / 3)
            .max(1);
        let target_ptrs = if to_stage {
            self.classes[ci].vram_stage.stream_ptrs()
        } else {
            self.classes[ci].vram_pool.stream_ptrs()
        };
        let mut total_bytes = 0u64;

        for chunk in items.chunks(max_per_chunk) {
            // Partition chunk into 2–4 waves so CPU `memcpy` of wave `w+1` overlaps PCIe DMA + GPU split of wave `w`.
            let wave_len = if chunk.len() >= 4 {
                chunk.len().div_ceil(4)
            } else if chunk.len() >= 2 {
                chunk.len().div_ceil(2)
            } else {
                1
            };
            let h_base = self.h_stage.as_mut_slice().as_mut_ptr() as usize;
            let d_base = self.d_raw_stage.ptr();
            let mut stage_cursor = 0usize;
            let mut desc_cursor = 0usize;

            for wave in chunk.chunks(wave_len) {
                let wave_start_off = stage_cursor;
                let wave_desc_start = desc_cursor;
                self.task_buf.clear();
                let mut descs: Vec<QscSplitDesc> = Vec::with_capacity(wave.len() * 3);

                for &(dst_slot, il, eid) in wave {
                    let s = dst_slot as u64;
                    let grp = &self
                        .maps
                        .layers
                        .get(&(il as usize))
                        .ok_or_else(|| anyhow!("missing bundle for layer {il}"))?
                        .group;
                    let mut push_proj = |j: usize,
                                         dst_c: u64,
                                         dst_p: u64,
                                         c_len: i32,
                                         p_len: i32,
                                         pf: i32| {
                        let raw_len = grp.pinned_params_lens[j] as usize;
                        if raw_len == 0 {
                            return;
                        }
                        let off = stage_cursor;
                        stage_cursor = (stage_cursor + raw_len).next_multiple_of(16);
                        self.task_buf.push(FetchTask {
                            il,
                            eid,
                            proj: j as u8,
                            raw_copy: true,
                            dst_c_ptr: h_base + off,
                            dst_c_len: raw_len,
                            dst_p_ptr: 0,
                            dst_p_len: 0,
                            host_src_ptr: 0,
                        });
                        let bb = (c_len + p_len) as usize;
                        descs.push(QscSplitDesc {
                            src_off: off as u64,
                            dst_c_ptr: dst_c,
                            dst_p_ptr: dst_p,
                            n_blocks: (raw_len / bb) as i32,
                            c_len,
                            p_len,
                            params_first: pf,
                        });
                    };

                    match geom.kind {
                        BundleProjKind::SplitGateUpDown if !geom.sep_w3 => {
                            let dc0 = target_ptrs[0] + s * geom.w13_c as u64;
                            let dp0 = if geom.w13_p > 0 {
                                target_ptrs[1] + s * geom.w13_p as u64
                            } else {
                                0
                            };
                            push_proj(0, dc0, dp0, c0, p0, pf0);
                            push_proj(
                                1,
                                dc0 + geom.gate_c as u64,
                                if dp0 != 0 { dp0 + geom.gate_p as u64 } else { 0 },
                                c1,
                                p1,
                                pf1,
                            );
                        }
                        BundleProjKind::SplitGateUpDown => {
                            let dc0 = target_ptrs[0] + s * geom.w13_c as u64;
                            let dp0 = if geom.w13_p > 0 {
                                target_ptrs[1] + s * geom.w13_p as u64
                            } else {
                                0
                            };
                            let dc1 = target_ptrs[2] + s * geom.w3_c as u64;
                            let dp1 = if geom.w3_p > 0 {
                                target_ptrs[3] + s * geom.w3_p as u64
                            } else {
                                0
                            };
                            push_proj(0, dc0, dp0, c0, p0, pf0);
                            push_proj(1, dc1, dp1, c1, p1, pf1);
                        }
                        BundleProjKind::FusedGateUpDown | BundleProjKind::TwoProjUpDown => {
                            let dc0 = target_ptrs[0] + s * geom.w13_c as u64;
                            let dp0 = if geom.w13_p > 0 {
                                target_ptrs[1] + s * geom.w13_p as u64
                            } else {
                                0
                            };
                            push_proj(0, dc0, dp0, c0, p0, pf0);
                        }
                    }
                    let dc2 = target_ptrs[4] + s * geom.w2_c as u64;
                    let dp2 = if geom.w2_p > 0 {
                        target_ptrs[5] + s * geom.w2_p as u64
                    } else {
                        0
                    };
                    push_proj(2, dc2, dp2, c2, p2, pf2);
                }

                let t_io = std::time::Instant::now();
                total_bytes += self.workers.execute(geom, &self.task_buf)?;
                self.stats.io_split_us += t_io.elapsed().as_micros() as u64;

                let wave_bytes = stage_cursor - wave_start_off;
                let n_descs = descs.len();
                let desc_bytes = n_descs * desc_sz;
                let h_desc_off = wave_desc_start * desc_sz;
                desc_cursor += n_descs;

                let t_htod = std::time::Instant::now();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        descs.as_ptr() as *const u8,
                        self.h_split_descs.as_mut_slice().as_mut_ptr().add(h_desc_off),
                        desc_bytes,
                    );
                    memcpy_htod_async(
                        d_base + wave_start_off as u64,
                        (h_base + wave_start_off) as *const u8,
                        wave_bytes,
                        stream,
                    )?;
                    memcpy_htod_async(
                        self.d_split_descs.ptr() + h_desc_off as u64,
                        self.h_split_descs.as_ptr().add(h_desc_off),
                        desc_bytes,
                        stream,
                    )?;
                }
                let max_blks = descs.iter().map(|d| d.n_blocks as usize).max().unwrap_or(1);
                let blocks_per_desc = (max_blks.div_ceil(256)).clamp(1, 16) as u32;
                let mut args = QscSplitRawArgs {
                    raw_base: d_base,
                    descs: self.d_split_descs.ptr() + h_desc_off as u64,
                    n_descs: n_descs as i32,
                    _pad: 0,
                };
                unsafe {
                    kernels.launch(
                        "qsc_split_raw_slots",
                        &LaunchConfig::new([n_descs as u32, blocks_per_desc, 1], [256, 1, 1], stream),
                        &mut args,
                    )?;
                }
                self.stats.htod_us += t_htod.elapsed().as_micros() as u64;
            }

            if items.len() > max_per_chunk {
                stream.synchronize()?;
            }
        }
        Ok(total_bytes)
    }

    /// Execute routed MoE experts for `layer_idx` after the router has written `expert_offsets_ptr`
    /// and `dst2src_ptr` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layer(
        &mut self,
        layer_idx: usize,
        w13_exp_scale: u64,
        w2_exp_scale: u64,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        dst2src_ptr: u64,
        expert_offsets_ptr: u64,
        weights_ptr: u64,
        mid_q8_ptr: u64,
        mid_ds_ptr: u64,
        partials_ptr: u64,
        tokens: usize,
        top_k: usize,
        act_kind: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let li = self
            .maps
            .layers
            .get(&layer_idx)
            .ok_or_else(|| anyhow!("layer {layer_idx} missing from CudaMoeStreamer"))?;
        let ci = li.class_idx;
        let n_experts = li.group.n_experts as usize;
        let geom = self.classes[ci].geom;
        let meta = geom.meta(n_experts);
        let bundle_kib = (geom.packed_bytes / 1024).max(1) as u32;
        let has_exp_scales = w13_exp_scale != 0 || w2_exp_scale != 0;

        // Fast path: `M == 1` with `act_kind & 0x100` (direct `expert_offsets[n_experts + 1 + 0..top_k]`).
        if tokens == 1 && (act_kind & 0x100) != 0 {
            self.stats.calls_m1 += 1;
            let t_sync = std::time::Instant::now();
            let direct_off = expert_offsets_ptr + ((n_experts + 1) * 4) as u64;
            unsafe {
                memcpy_dtoh_async(
                    self.h_eoff.as_mut_slice().as_mut_ptr(),
                    direct_off,
                    top_k * 4,
                    stream,
                )?;
            }
            stream.synchronize()?;
            self.stats.sync_us += t_sync.elapsed().as_micros() as u64;

            self.active_buf.clear();
            let raw_ids: &[i32] = bytemuck::cast_slice(&self.h_eoff.as_mut_slice()[..top_k * 4]);
            for &id in raw_ids {
                let eid = (id.clamp(0, (n_experts - 1) as i32)) as u16;
                self.active_buf.push((eid, 1.0));
            }

            let grp = self.maps.layers.get(&layer_idx).unwrap().group.clone();
            let pin_gen = self.classes[ci].pool.advance_generation();
            let resolved = self.classes[ci].pool.resolve_layer(
                layer_idx as u32,
                &self.active_buf,
                bundle_kib,
                pin_gen,
                false,
                |eid| Self::expert_disk_key(&grp, eid).1,
            )?;

            self.stats.hits += resolved.hits as u64;
            self.stats.misses += resolved.misses.len() as u64;

            if let Some(ref mut prof) = self.profile {
                let w = 1.0 / top_k.max(1) as f32;
                let pairs: Vec<(u16, f32)> = self.active_buf.iter().map(|&(e, _)| (e, w)).collect();
                prof.record_decode_layer(layer_idx as u32, &pairs, None);
                if layer_idx + 1 >= self.maps.layers.len() {
                    prof.finish_decode_step(1);
                }
            }

            if !resolved.misses.is_empty() {
                let batch: Vec<(u32, u32, u16)> = resolved
                    .misses
                    .iter()
                    .map(|m| (m.slot_id, m.phys_layer, m.eid))
                    .collect();
                let bytes = self.load_slot_batch(ci, &batch, false, kernels, stream)?;
                self.stats.bytes_read = self.stats.bytes_read.saturating_add(bytes);
            }

            if meta.supports_direct_m1(has_exp_scales) {
                let slots_i32: &mut [i32] =
                    bytemuck::cast_slice_mut(&mut self.h_slots.as_mut_slice()[..top_k * 4]);
                for (i, &s) in resolved.slot_ids.iter().enumerate() {
                    slots_i32[i] = s as i32;
                }
                unsafe {
                    memcpy_htod_async(direct_off, self.h_slots.as_ptr(), top_k * 4, stream)?;
                }
                let ptrs = self.classes[ci].vram_pool.ptrs(w13_exp_scale, w2_exp_scale);
                return QscMoeExperts::launch_prequant_ptrs(
                    &meta,
                    &ptrs,
                    kernels,
                    stream,
                    x_bf16_ptr,
                    x_q8_ptr,
                    x_ds_ptr,
                    dst2src_ptr,
                    expert_offsets_ptr,
                    weights_ptr,
                    mid_q8_ptr,
                    mid_ds_ptr,
                    partials_ptr,
                    tokens,
                    top_k,
                    act_kind,
                    gate_cap,
                    up_cap,
                );
            } else {
                let t_dtod = std::time::Instant::now();
                let n_pairs = self.active_buf.len();
                let pairs_i32: &mut [i32] =
                    bytemuck::cast_slice_mut(&mut self.h_slots.as_mut_slice()[..n_pairs * 8]);
                for (i, (&(eid, _), &slot)) in
                    self.active_buf.iter().zip(resolved.slot_ids.iter()).enumerate()
                {
                    pairs_i32[i * 2] = slot as i32;
                    pairs_i32[i * 2 + 1] = eid as i32;
                }
                unsafe {
                    memcpy_htod_async(
                        self.d_gather_pairs.ptr(),
                        self.h_slots.as_ptr(),
                        n_pairs * 8,
                        stream,
                    )?;
                }
                self.classes[ci].vram_pool.gather_slots_async(
                    &self.classes[ci].vram_stage,
                    &geom,
                    self.d_gather_pairs.ptr(),
                    n_pairs,
                    kernels,
                    stream,
                )?;
                self.stats.dtod_us += t_dtod.elapsed().as_micros() as u64;
                let ptrs = self.classes[ci].vram_stage.ptrs(w13_exp_scale, w2_exp_scale);
                return QscMoeExperts::launch_prequant_ptrs(
                    &meta,
                    &ptrs,
                    kernels,
                    stream,
                    x_bf16_ptr,
                    x_q8_ptr,
                    x_ds_ptr,
                    dst2src_ptr,
                    expert_offsets_ptr,
                    weights_ptr,
                    mid_q8_ptr,
                    mid_ds_ptr,
                    partials_ptr,
                    tokens,
                    top_k,
                    act_kind,
                    gate_cap,
                    up_cap,
                );
            }
        }

        // General `M > 1` (or non-direct `M == 1`): read `expert_offsets[0..=n_experts]`.
        let t_sync = std::time::Instant::now();
        let eoff_bytes = (n_experts + 1) * 4;
        ensure!(
            eoff_bytes <= self.h_eoff.len(),
            "n_experts={n_experts} exceeds h_eoff staging capacity"
        );
        unsafe {
            memcpy_dtoh_async(
                self.h_eoff.as_mut_slice().as_mut_ptr(),
                expert_offsets_ptr,
                eoff_bytes,
                stream,
            )?;
        }
        stream.synchronize()?;
        self.stats.sync_us += t_sync.elapsed().as_micros() as u64;

        self.active_buf.clear();
        let eoff: &[i32] = bytemuck::cast_slice(&self.h_eoff.as_mut_slice()[..eoff_bytes]);
        for eid in 0..n_experts {
            let cnt = eoff[eid + 1] - eoff[eid];
            if cnt > 0 {
                self.active_buf.push((eid as u16, cnt as f32));
            }
        }
        if self.active_buf.is_empty() {
            return Ok(());
        }

        let u = self.active_buf.len();
        let pool_slots = self.classes[ci].pool.total_slots() as usize;

        if u <= pool_slots && u <= n_experts / 2 {
            self.stats.calls_sparse += 1;
            let grp = self.maps.layers.get(&layer_idx).unwrap().group.clone();
            let pin_gen = self.classes[ci].pool.advance_generation();
            let resolved = self.classes[ci].pool.resolve_layer(
                layer_idx as u32,
                &self.active_buf,
                bundle_kib,
                pin_gen,
                tokens > 16,
                |eid| Self::expert_disk_key(&grp, eid).1,
            )?;
            self.stats.hits += resolved.hits as u64;
            self.stats.misses += resolved.misses.len() as u64;

            if let Some(ref mut prof) = self.profile {
                if tokens <= 16 {
                    let tot: f32 = self.active_buf.iter().map(|&(_, c)| c).sum::<f32>().max(1.0);
                    let pairs: Vec<(u16, f32)> = self
                        .active_buf
                        .iter()
                        .map(|&(e, c)| (e, c / tot))
                        .collect();
                    prof.record_decode_layer(layer_idx as u32, &pairs, None);
                    if layer_idx + 1 >= self.maps.layers.len() {
                        prof.finish_decode_step(tokens as u32);
                    }
                } else {
                    let eids_only: Vec<u16> = self.active_buf.iter().map(|&(e, _)| e).collect();
                    prof.record_prefill_layer(layer_idx as u32, &eids_only);
                    if layer_idx + 1 >= self.maps.layers.len() {
                        prof.finish_prefill_chunk(tokens as u32);
                    }
                }
            }

            if !resolved.misses.is_empty() {
                let batch: Vec<(u32, u32, u16)> = resolved
                    .misses
                    .iter()
                    .map(|m| (m.slot_id, m.phys_layer, m.eid))
                    .collect();
                let bytes = self.load_slot_batch(ci, &batch, false, kernels, stream)?;
                self.stats.bytes_read = self.stats.bytes_read.saturating_add(bytes);
            }

            let t_dtod = std::time::Instant::now();
            let pairs_i32: &mut [i32] =
                bytemuck::cast_slice_mut(&mut self.h_slots.as_mut_slice()[..u * 8]);
            for (i, (&(eid, _), &slot)) in
                self.active_buf.iter().zip(resolved.slot_ids.iter()).enumerate()
            {
                pairs_i32[i * 2] = slot as i32;
                pairs_i32[i * 2 + 1] = eid as i32;
            }
            unsafe {
                memcpy_htod_async(
                    self.d_gather_pairs.ptr(),
                    self.h_slots.as_ptr(),
                    u * 8,
                    stream,
                )?;
            }
            self.classes[ci].vram_pool.gather_slots_async(
                &self.classes[ci].vram_stage,
                &geom,
                self.d_gather_pairs.ptr(),
                u,
                kernels,
                stream,
            )?;
            self.stats.dtod_us += t_dtod.elapsed().as_micros() as u64;
        } else {
            // Bulk prefill: stream all active experts of this layer directly into `vram_stage`
            // in ascending disk order without polluting the `ExpertSlotPool` (scan-resistant!).
            let grp = self.maps.layers.get(&layer_idx).unwrap().group.clone();
            let mut batch: Vec<(u32, u32, u16)> = self
                .active_buf
                .iter()
                .map(|&(eid, _)| (eid as u32, layer_idx as u32, eid))
                .collect();
            batch.sort_unstable_by_key(|&(_, _, eid)| Self::expert_disk_key(&grp, eid));
            let bytes = self.load_slot_batch(ci, &batch, true, kernels, stream)?;
            self.stats.bytes_read = self.stats.bytes_read.saturating_add(bytes);
            self.stats.prefill_full_layers += 1;

            if let Some(ref mut prof) = self.profile {
                let eids_only: Vec<u16> = self.active_buf.iter().map(|&(e, _)| e).collect();
                prof.record_prefill_layer(layer_idx as u32, &eids_only);
                if layer_idx + 1 >= self.maps.layers.len() {
                    prof.finish_prefill_chunk(tokens as u32);
                }
            }
        }

        let ptrs = self.classes[ci].vram_stage.ptrs(w13_exp_scale, w2_exp_scale);
        QscMoeExperts::launch_prequant_ptrs(
            &meta,
            &ptrs,
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            dst2src_ptr,
            expert_offsets_ptr,
            weights_ptr,
            mid_q8_ptr,
            mid_ds_ptr,
            partials_ptr,
            tokens,
            top_k,
            act_kind,
            gate_cap,
            up_cap,
        )
    }
}

impl Drop for CudaMoeStreamer {
    fn drop(&mut self) {
        if std::env::var("LUNATIC_MOE_STATS").ok().as_deref() == Some("1") {
            let s = self.stats;
            eprintln!(
                "lunatic-local CUDA moe-stream stats: hits={} misses={} ({:.1}% VRAM hit, ram_hits={}), m1_calls={} sparse_calls={} prefill_full={}, disk_read={:.2} GiB | sync={:.1}ms io+split={:.1}ms htod={:.1}ms dtod={:.1}ms",
                s.hits,
                s.misses,
                s.hit_rate() * 100.0,
                s.host_ram_hits,
                s.calls_m1,
                s.calls_sparse,
                s.prefill_full_layers,
                s.bytes_read as f64 / (1u64 << 30) as f64,
                s.sync_us as f64 / 1000.0,
                s.io_split_us as f64 / 1000.0,
                s.htod_us as f64 / 1000.0,
                s.dtod_us as f64 / 1000.0,
            );
        }
        if let (Some(pp), Some(prof)) = (self.profile_path.as_ref(), self.profile.as_mut()) {
            if prof.is_dirty() {
                let _ = prof.save_sync(pp);
            }
        }
    }
}
