//! Cross-engine MoE NVMe expert streaming orchestrator (`.moe.qsc` v2 + `<model>.moe.prof` + `vk::GpuExpertIo`).
//!
//! Shared across `Qwen4Gpu`, `Qwen35Gpu` (and extensible to `NemotronHGpu`, `FlintGpu`, `InklingGpu`, `NemoChonk`):
//! - Allocates one wired GPU `ExpertSlotPool` buffer per `PoolClassKey` + 1–2 (`ping`/`pong`) sequential prefill
//!   layer-staging buffers, keeping `MTLResidencySet` 100% static after engine load.
//! - Prewarms the top LBA-sorted hot experts from `<model>.moe.prof` in one coalesced sequential read at startup.
//! - Resolves `M = 1` (`i_exp_ids`) and `M > 1` (`i_dedup`) decode/verify router outputs in-place, recording
//!   accepted-token statistics (excluding rejected speculative draft tokens) and checkpointing `<model>.moe.prof`.
//! - Dynamically switches per layer during prefill / `eval_logits_batch` between scan-resistant slot-pool miss
//!   fetches (below NVMe bandwidth crossover) and async `ping`/`pong` full-layer sequential streaming (above crossover).

#[cfg(target_os = "linux")]
pub mod plan;
#[cfg(target_os = "linux")]
pub mod linux;

use anyhow::{anyhow, ensure, Context, Result};
use gguf::Gguf;
use moe_cache::{
    coalesce_lba_ops, resolve_profile_path, ExpertSlotPool, LbaReadOp, MoeProfile, NvmeMetrics,
    NvmeProbe, PoolClassKey, PoolConfig,
};
use quant::Canonical;
use sidecar::{BundleProjKind, ExpertBundleGroup, MoeBundleOpts, Sidecar};
use std::path::PathBuf;
use vk::{Buf, Gpu, GpuExpertIo, GpuIoTicket, LbaIoOp};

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
    let mut trunk = 0u64;
    let mut routed = 0u64;
    for t in &g.tensors {
        if arch == "qwen4exp" && t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        if has_separate_output && t.name == "token_embd.weight" {
            continue;
        }
        let is_routed = t.dims.len() == 3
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

/// Decide whether `g` should open/build a `.moe.qsc` v2 streaming sidecar given `gpu_working_set_bytes`
/// and estimated `kv_and_state_bytes`.
pub fn should_stream_moe_gguf(
    g: &Gguf,
    gpu_working_set_bytes: u64,
    kv_and_state_bytes: u64,
) -> bool {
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
            if gpu_working_set_bytes == 0 {
                return false;
            }
            let safety_margin = (256u64 << 20).min(gpu_working_set_bytes / 16);
            let full_needed = trunk_bytes
                .saturating_add(routed_bytes)
                .saturating_add(kv_and_state_bytes)
                .saturating_add(safety_margin);
            let min_stream_needed = trunk_bytes
                .saturating_add(kv_and_state_bytes)
                .saturating_add(routed_bytes / 16)
                .saturating_add(safety_margin);
            full_needed > gpu_working_set_bytes && min_stream_needed <= gpu_working_set_bytes
        }
    }
}

fn available_disk_bytes(path: & std::path::Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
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

/// Open or atomically build `<model>.moe.qsc` v2 for streaming MoE execution.
/// Automatically selects `direct_gguf = true` (trunk-only ~2 GiB `.moe.qsc` + direct `F_NOCACHE` GGUF expert streaming,
/// saving ~18-20 GiB of disk & 85s of first-boot build!) when free disk space `< 1.35 * model_bytes` or `LUNATIC_MOE_DIRECT_GGUF=1`.
pub fn open_or_build_moe_sidecar(g: &Gguf, align: u64, gpu_working_set_bytes: u64) -> Result<Sidecar> {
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
        let pin_params = if direct_gguf {
            Some(false)
        } else if gpu_working_set_bytes > trunk_b.saturating_add(10u64 << 30) && routed_b > 0 {
            Some(true)
        } else {
            None
        };
        eprintln!(
            "building MoE streaming sidecar {} ({})...",
            sc_path.display(),
            if direct_gguf { "compact trunk-only + direct GGUF expert streaming" } else { "16 KiB expert bundles" }
        );
        sidecar::build_moe_streaming(
            g,
            &sc_path,
            eff_align,
            MoeBundleOpts { pin_params, disk_orders: None, direct_gguf },
        )?;
    }
    Sidecar::open(&sc_path)
}

#[derive(Clone, Copy)]
struct DirectProjTask {
    shard: usize,
    file_off: u64,
    raw_len: usize,
    canon: Canonical,
    dst_codes_addr: usize,
    dst_params_addr: usize,
    codes_len: usize,
    params_len: usize,
}

/// Demand-paged zero-dirty-heap CPU embedding table:
/// - In MoE streaming mode (`prefer_mmap = true`), maps ONLY the page-aligned `token_embd.weight`
///   span of `<model>.gguf` with `MADV_RANDOM` (`0` bytes of dirty anonymous heap RAM -> `0` macOS swapouts!).
/// - In 100%-resident mode (`prefer_mmap = false`), keeps an in-RAM `Vec<u8>`.
pub enum HostEmbTable {
    Owned(Vec<u8>),
    Mmap {
        mmap: memmap2::Mmap,
        rel_off: usize,
        len: usize,
    },
}

impl HostEmbTable {
    pub fn load(g: &Gguf, name: &str, prefer_mmap: bool) -> Result<Self> {
        if prefer_mmap {
            if let Ok((shard_idx, file_off, byte_len)) = g.tensor_file_location(name) {
                let paths = g.all_shard_paths();
                if let Some(p) = paths.get(shard_idx) {
                    if let Ok(f) = std::fs::File::open(p) {
                        let page_mask = 16_383u64;
                        let page_off = file_off & !page_mask;
                        let rel_off = (file_off - page_off) as usize;
                        let map_len = rel_off + (byte_len as usize);
                        if let Ok(mmap) = unsafe {
                            memmap2::MmapOptions::new()
                                .offset(page_off)
                                .len(map_len)
                                .map(&f)
                        } {
                            #[cfg(unix)]
                            unsafe {
                                let _ = libc::madvise(
                                    mmap.as_ptr() as *mut libc::c_void,
                                    mmap.len(),
                                    libc::MADV_RANDOM,
                                );
                            }
                            return Ok(Self::Mmap {
                                mmap,
                                rel_off,
                                len: byte_len as usize,
                            });
                        }
                    }
                }
            }
        }
        Ok(Self::Owned(g.tensor_bytes(name)?.to_vec()))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mmap { mmap, rel_off, len } => &mmap[*rel_off..*rel_off + *len],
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
    let n_blks = raw.len() / bb;
    assert!(dst_params.len() >= n_blks * P && dst_codes.len() >= n_blks * C);
    unsafe {
        let mut sp = raw.as_ptr();
        let mut dp = dst_params.as_mut_ptr();
        let mut dc = dst_codes.as_mut_ptr();
        for _ in 0..n_blks {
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
    let n_blks = raw.len() / bb;
    assert!(dst_codes.len() >= n_blks * C && dst_params.len() >= n_blks * P);
    unsafe {
        let mut sp = raw.as_ptr();
        let mut dc = dst_codes.as_mut_ptr();
        let mut dp = dst_params.as_mut_ptr();
        for _ in 0..n_blks {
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
    // Compile-time-constant specialized NEON / vector loops (zero `memcpy` calls, zero slice bounds checks!):
    match canon {
        Canonical::Q4K => return split_fixed_params_codes::<16, 128>(raw, dst_codes, dst_params),
        Canonical::Q5K => return split_fixed_params_codes::<16, 160>(raw, dst_codes, dst_params),
        Canonical::Q6K => return split_fixed_codes_params::<192, 18>(raw, dst_codes, dst_params),
        Canonical::Iq4Xs => return split_fixed_params_codes::<8, 128>(raw, dst_codes, dst_params),
        Canonical::Q8 => return split_fixed_params_codes::<2, 32>(raw, dst_codes, dst_params),
        Canonical::Q4_0 | Canonical::Iq4Nl => return split_fixed_params_codes::<2, 16>(raw, dst_codes, dst_params),
        Canonical::Q4_1 => return split_fixed_params_codes::<4, 16>(raw, dst_codes, dst_params),
        Canonical::Nvfp4 => return split_fixed_params_codes::<4, 32>(raw, dst_codes, dst_params),
        Canonical::Q3K => return split_fixed_codes_params::<96, 14>(raw, dst_codes, dst_params),
        Canonical::Iq3Xxs => return split_fixed_params_codes::<2, 96>(raw, dst_codes, dst_params),
        Canonical::Iq2Xxs => return split_fixed_params_codes::<2, 64>(raw, dst_codes, dst_params),
        _ => {}
    }
    let segs = segments(canon);
    let bb = canon.block_bytes() as usize;
    // Fast 2-segment inner loop (covers Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, IQ3_XXS, IQ2_XXS, Q3_K, NVFP4, Q4_0, Q4_1, Q5_0, Q5_1, IQ1_M)!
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

const DIRECT_PAGE_ALIGN: usize = 16_384;
const DIRECT_COALESCE_GAP: u64 = 64 << 10;

struct PageAlignedScratch {
    ptr: *mut u8,
    cap: usize,
}

unsafe impl Send for PageAlignedScratch {}

impl PageAlignedScratch {
    fn new(min_cap: usize) -> Result<Self> {
        let cap = min_cap.max(DIRECT_PAGE_ALIGN).next_multiple_of(DIRECT_PAGE_ALIGN);
        let mut raw: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut raw, DIRECT_PAGE_ALIGN, cap) };
        if rc != 0 || raw.is_null() {
            anyhow::bail!("posix_memalign(16384, {cap}) failed with rc={rc}");
        }
        Ok(Self { ptr: raw as *mut u8, cap })
    }

    fn ensure_cap(&mut self, min_cap: usize) -> Result<&mut [u8]> {
        if min_cap > self.cap {
            *self = Self::new(min_cap.next_power_of_two())?;
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) })
    }
}

impl Drop for PageAlignedScratch {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { libc::free(self.ptr as *mut libc::c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

fn exec_direct_tasks_aligned(
    shards: &[(std::fs::File, u64)],
    tasks: &[DirectProjTask],
    scratch: &mut PageAlignedScratch,
) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let align_u64 = DIRECT_PAGE_ALIGN as u64;
    let mut i = 0usize;
    while i < tasks.len() {
        let t0 = &tasks[i];
        if t0.raw_len == 0 {
            i += 1;
            continue;
        }
        let shard = t0.shard;
        let file_len = shards[shard].1;
        let aligned_start = t0.file_off & !(align_u64 - 1);
        let mut raw_end = t0.file_off + (t0.raw_len as u64);
        let mut j = i + 1;
        // Coalesce adjacent LBA slices within 64 KiB and <= 8 MiB span into a single 16 KiB-page-aligned DMA!
        while j < tasks.len() {
            let tj = &tasks[j];
            if tj.raw_len == 0 {
                j += 1;
                continue;
            }
            if tj.shard != shard {
                break;
            }
            let next_end = tj.file_off + (tj.raw_len as u64);
            if tj.file_off > raw_end + DIRECT_COALESCE_GAP || (next_end - aligned_start) > (8 << 20) {
                break;
            }
            raw_end = raw_end.max(next_end);
            j += 1;
        }
        let aligned_end = ((raw_end + align_u64 - 1) & !(align_u64 - 1)).min(file_len);
        let read_len = (aligned_end - aligned_start) as usize;
        let buf = scratch.ensure_cap(read_len.next_multiple_of(DIRECT_PAGE_ALIGN))?;
        shards[shard].0.read_exact_at(&mut buf[..read_len], aligned_start)?;
        for t in &tasks[i..j] {
            if t.raw_len == 0 {
                continue;
            }
            let rel = (t.file_off - aligned_start) as usize;
            let dst_c = unsafe { std::slice::from_raw_parts_mut(t.dst_codes_addr as *mut u8, t.codes_len) };
            let dst_p = if t.params_len > 0 {
                unsafe { std::slice::from_raw_parts_mut(t.dst_params_addr as *mut u8, t.params_len) }
            } else {
                &mut [][..]
            };
            split_raw_blocks_into_slot(&buf[rel..rel + t.raw_len], t.canon, dst_c, dst_p);
        }
        i = j;
    }
    Ok(())
}

pub const DEEP_LA_HORIZON: usize = 2;
pub const SLOT_EMPTY: u8 = 0;
pub const SLOT_INFLIGHT: u8 = 1;
pub const SLOT_GATE_UP_READY: u8 = 2;
pub const SLOT_ALL_READY: u8 = 3;

/// Quantize a stacked multi-layer `gamma`-corrected lookahead router matrix `[(h_la * n_exp), n_embd]`
/// into canonical `Q8_0` (`codes`: `32` `i8`/blk, `params`: `2`-byte `f16` scale/blk) so one single `< 8 us`
/// GEMV predicts routing across the next `1..=DEEP_LA_HORIZON` layers while correcting RMSNorm channel drift!
pub fn quantize_gamma_lookahead_q8(
    future_routers: &[(&[f32], &[f32])],
    gamma_cur: &[f32],
    n_embd: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(n_embd % 32, 0);
    let n_blks_per_row = n_embd / 32;
    let total_rows: usize = future_routers.iter().map(|(r, _)| r.len() / n_embd).sum();
    let mut codes = Vec::with_capacity(total_rows * n_embd);
    let mut params = Vec::with_capacity(total_rows * n_blks_per_row * 2);
    let mut ratio = vec![1.0f32; n_embd];

    for &(w_next, gamma_next) in future_routers {
        for d in 0..n_embd {
            let gc = gamma_cur.get(d).copied().unwrap_or(1.0);
            let gn = gamma_next.get(d).copied().unwrap_or(1.0);
            ratio[d] = if gc.abs() > 1e-6 {
                (gn / gc).clamp(-16.0, 16.0)
            } else {
                1.0
            };
        }
        let n_rows = w_next.len() / n_embd;
        for r in 0..n_rows {
            let row = &w_next[r * n_embd..(r + 1) * n_embd];
            for b in 0..n_blks_per_row {
                let base = b * 32;
                let mut amax = 0.0f32;
                let mut scaled = [0.0f32; 32];
                for k in 0..32 {
                    let v = row[base + k] * ratio[base + k];
                    scaled[k] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d_f16 = half::f16::from_f32(amax / 127.0);
                let d_val = d_f16.to_f32();
                let inv = if d_val > 0.0 { 1.0 / d_val } else { 0.0 };
                params.extend_from_slice(&d_f16.to_le_bytes());
                for k in 0..32 {
                    let q = (scaled[k] * inv).round().clamp(-127.0, 127.0) as i8;
                    codes.push(q as u8);
                }
            }
        }
    }
    (codes, params)
}

pub struct DirectIoTicket {
    rx: std::sync::mpsc::Receiver<Result<()>>,
    expected: usize,
}

type StateNotify = (std::sync::Mutex<u64>, std::sync::Condvar, std::sync::atomic::AtomicUsize);

struct SlotCompletion {
    slot_states: std::sync::Arc<Vec<std::sync::atomic::AtomicU8>>,
    slot_id: usize,
    rem_gu: std::sync::atomic::AtomicU8,
    rem_all: std::sync::atomic::AtomicU8,
    is_prefetch: bool,
    inflight_prefetches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    res_mask_word_addr: usize,
    res_mask_bit: u32,
    notify: std::sync::Arc<StateNotify>,
}

enum DirectWorkItem {
    SlotProjGroup {
        entries: Vec<(DirectProjTask, bool, std::sync::Arc<SlotCompletion>)>,
    },
    Bulk {
        tasks: Vec<DirectProjTask>,
        done: std::sync::mpsc::Sender<Result<()>>,
    },
}

struct DirectQueues {
    urgent_q: std::collections::VecDeque<DirectWorkItem>,
    prefetch_q: std::collections::VecDeque<DirectWorkItem>,
    closed: bool,
}

/// Multi-worker (`QD = 8`) priority work-stealing `16 KiB`-aligned `F_NOCACHE` (`cluster_nocopy_read`)
/// GGUF reader + `[codes | params]` slot splitter:
/// - Urgent demand misses (`urgent_q`) preempt multi-layer lookahead prefetches (`prefetch_q`)!
/// - Signals `SLOT_GATE_UP_READY` as soon as `w13 + up` land so GPU Stage-1 GEMV overlaps `down` SSD I/O!
struct DirectGgufPool {
    nw: usize,
    q: std::sync::Arc<(std::sync::Mutex<DirectQueues>, std::sync::Condvar)>,
    notify: std::sync::Arc<StateNotify>,
}

impl Drop for DirectGgufPool {
    fn drop(&mut self) {
        let (mu, cv) = &*self.q;
        if let Ok(mut g) = mu.lock() {
            g.closed = true;
            cv.notify_all();
        }
    }
}

impl DirectGgufPool {
    fn new(
        g: &Gguf,
        n_workers: usize,
        notify: std::sync::Arc<StateNotify>,
    ) -> Result<Self> {
        use std::sync::atomic::Ordering;
        let paths = g.all_shard_paths();
        let mut files = Vec::with_capacity(paths.len());
        for p in &paths {
            let f = std::fs::File::open(p)
                .with_context(|| format!("cannot open GGUF shard {} for direct MoE streaming", p.display()))?;
            let flen = f.metadata()?.len();
            #[cfg(target_os = "macos")]
            unsafe {
                use std::os::unix::io::AsRawFd;
                let _ = libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
                let _ = libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
            }
            #[cfg(target_os = "linux")]
            unsafe {
                use std::os::unix::io::AsRawFd;
                let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            }
            files.push((f, flen));
        }
        let shards = std::sync::Arc::new(files);
        let nw = n_workers.max(1);
        let q = std::sync::Arc::new((
            std::sync::Mutex::new(DirectQueues {
                urgent_q: std::collections::VecDeque::with_capacity(64),
                prefetch_q: std::collections::VecDeque::with_capacity(128),
                closed: false,
            }),
            std::sync::Condvar::new(),
        ));
        for wi in 0..nw {
            let sh = std::sync::Arc::clone(&shards);
            let q_cl = std::sync::Arc::clone(&q);
            std::thread::Builder::new()
                .name(format!("lunatic-moe-io-{wi}"))
                .spawn(move || {
                    let mut scratch = PageAlignedScratch::new(2 << 20).expect("page-aligned scratch");
                    loop {
                        let item = {
                            let (mu, cv) = &*q_cl;
                            let mut lk = mu.lock().unwrap();
                            loop {
                                if let Some(it) = lk.urgent_q.pop_front() {
                                    break Some(it);
                                }
                                if let Some(it) = lk.prefetch_q.pop_front() {
                                    break Some(it);
                                }
                                if lk.closed {
                                    break None;
                                }
                                lk = cv.wait(lk).unwrap();
                            }
                        };
                        let Some(item) = item else { break };
                        match item {
                            DirectWorkItem::Bulk { tasks, done } => {
                                let res = exec_direct_tasks_aligned(&sh, &tasks, &mut scratch);
                                let _ = done.send(res);
                            }
                            DirectWorkItem::SlotProjGroup { entries } => {
                                let tasks: Vec<DirectProjTask> = entries.iter().map(|(t, _, _)| *t).collect();
                                let _ = exec_direct_tasks_aligned(&sh, &tasks, &mut scratch);
                                for (_, is_gate_up, comp) in entries {
                                    if is_gate_up && comp.rem_gu.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        let _ = comp.slot_states[comp.slot_id].compare_exchange(
                                            SLOT_INFLIGHT,
                                            SLOT_GATE_UP_READY,
                                            Ordering::SeqCst,
                                            Ordering::Relaxed,
                                        );
                                        let (nmu, ncv, nwait) = &*comp.notify;
                                        if nwait.load(Ordering::SeqCst) > 0 {
                                            if let Ok(mut ep) = nmu.lock() {
                                                *ep = ep.wrapping_add(1);
                                                ncv.notify_all();
                                            }
                                        }
                                    }
                                    if comp.rem_all.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        if comp.res_mask_word_addr != 0 {
                                            let atom = unsafe {
                                                &*(comp.res_mask_word_addr as *const std::sync::atomic::AtomicU32)
                                            };
                                            atom.fetch_or(comp.res_mask_bit, Ordering::Release);
                                        }
                                        if comp.is_prefetch {
                                            comp.inflight_prefetches.fetch_sub(1, Ordering::Release);
                                        }
                                        comp.slot_states[comp.slot_id].store(SLOT_ALL_READY, Ordering::SeqCst);
                                        let (nmu, ncv, nwait) = &*comp.notify;
                                        if nwait.load(Ordering::SeqCst) > 0 {
                                            if let Ok(mut ep) = nmu.lock() {
                                                *ep = ep.wrapping_add(1);
                                                ncv.notify_all();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                })?;
        }
        Ok(Self { nw, q, notify })
    }

    fn enqueue_slot_entries(
        &self,
        mut gu_entries: Vec<(DirectProjTask, bool, std::sync::Arc<SlotCompletion>)>,
        mut dn_entries: Vec<(DirectProjTask, bool, std::sync::Arc<SlotCompletion>)>,
        urgent: bool,
    ) {
        if gu_entries.is_empty() && dn_entries.is_empty() {
            return;
        }
        let build_groups = |mut list: Vec<(DirectProjTask, bool, std::sync::Arc<SlotCompletion>)>| -> Vec<DirectWorkItem> {
            if list.is_empty() {
                return Vec::new();
            }
            list.sort_unstable_by_key(|(t, _, _)| (t.shard, t.file_off));
            let mut groups = Vec::new();
            let mut cur: Vec<(DirectProjTask, bool, std::sync::Arc<SlotCompletion>)> = Vec::new();
            let mut cur_shard = 0usize;
            let mut cur_start = 0u64;
            let mut cur_end = 0u64;
            for item in list {
                let t = &item.0;
                if cur.is_empty() {
                    cur_shard = t.shard;
                    cur_start = t.file_off & !((DIRECT_PAGE_ALIGN as u64) - 1);
                    cur_end = t.file_off + (t.raw_len as u64);
                    cur.push(item);
                } else if t.shard == cur_shard
                    && t.file_off <= cur_end + DIRECT_COALESCE_GAP
                    && (t.file_off + (t.raw_len as u64) - cur_start) <= (8 << 20)
                {
                    cur_end = cur_end.max(t.file_off + (t.raw_len as u64));
                    cur.push(item);
                } else {
                    groups.push(DirectWorkItem::SlotProjGroup {
                        entries: std::mem::take(&mut cur),
                    });
                    cur_shard = t.shard;
                    cur_start = t.file_off & !((DIRECT_PAGE_ALIGN as u64) - 1);
                    cur_end = t.file_off + (t.raw_len as u64);
                    cur.push(item);
                }
            }
            if !cur.is_empty() {
                groups.push(DirectWorkItem::SlotProjGroup { entries: cur });
            }
            groups
        };
        let gu_groups = build_groups(std::mem::take(&mut gu_entries));
        let dn_groups = build_groups(std::mem::take(&mut dn_entries));
        let count = gu_groups.len() + dn_groups.len();
        let (mu, cv) = &*self.q;
        let mut lk = mu.lock().unwrap();
        if urgent {
            for it in gu_groups {
                lk.urgent_q.push_back(it);
            }
            for it in dn_groups {
                lk.urgent_q.push_back(it);
            }
        } else {
            for it in gu_groups {
                lk.prefetch_q.push_back(it);
            }
            for it in dn_groups {
                lk.prefetch_q.push_back(it);
            }
        }
        if count == 1 {
            cv.notify_one();
        } else {
            cv.notify_all();
        }
    }

    fn submit_async(&self, mut tasks: Vec<DirectProjTask>) -> Result<DirectIoTicket> {
        let (dtx, drx) = std::sync::mpsc::channel::<Result<()>>();
        if tasks.is_empty() {
            return Ok(DirectIoTicket { rx: drx, expected: 0 });
        }
        tasks.sort_unstable_by_key(|t| (t.shard, t.file_off));
        let nw = self.nw.min(tasks.len());
        let chunk_sz = tasks.len().div_ceil(nw);
        let mut sent = 0usize;
        {
            let (mu, cv) = &*self.q;
            let mut lk = mu.lock().unwrap();
            for ch in tasks.chunks(chunk_sz) {
                if !ch.is_empty() {
                    lk.urgent_q.push_back(DirectWorkItem::Bulk {
                        tasks: ch.to_vec(),
                        done: dtx.clone(),
                    });
                    sent += 1;
                }
            }
            cv.notify_all();
        }
        Ok(DirectIoTicket { rx: drx, expected: sent })
    }

    fn wait(&self, tk: DirectIoTicket) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for _ in 0..tk.expected {
            match tk.rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow!("DirectGgufPool worker channel closed prematurely"));
                    }
                }
            }
        }
        let _ = &self.notify;
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    fn execute(&self, tasks: Vec<DirectProjTask>) -> Result<()> {
        let tk = self.submit_async(tasks)?;
        self.wait(tk)
    }
}

pub enum MoeIoTicket {
    Empty,
    Mtl(GpuIoTicket),
    Direct(DirectIoTicket),
}

pub enum DecodeM1Plan {
    /// All `k_exp` routed experts are `SLOT_ALL_READY` in `SlotPool` (`i_exp_ids` already written;
    /// continuous background multi-layer lookahead prefetch keeps running uninterrupted).
    AllHit { pin_gen: u64 },
    /// `1..k_exp` experts are still streaming (`pending_slots`): `i_exp_ids` holds `hit_ids`
    /// (`0xFFFF_FFFF` on pending misses) so caller launches `[Shared Expert + Ready Hit Experts]` on GPU,
    /// then pipelines `[Miss Gate+Up]` as soon as `SLOT_GATE_UP_READY` lands while `down` finishes!
    SplitHitMiss {
        class_idx: usize,
        has_any_hit: bool,
        miss_ids: Vec<u32>,
        pending_slots: Vec<u32>,
        pin_gen: u64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct StreamProjBinding {
    pub pool_ci: usize,
    pub pool_pi: usize,
    pub stage_ci: [usize; 2],
    pub stage_pi: [usize; 2],
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
    pub exp_c_bytes: u32,
    pub exp_p_bytes: u32,
    pub pinned_params: bool,
}

#[derive(Clone, Debug)]
pub struct StreamLayerBindings {
    pub kind: BundleProjKind,
    /// `w13` (`gate` for `SplitGateUpDown`, `gate_up` for `FusedGateUpDown`, `up` for `TwoProjUpDown`).
    pub w13: StreamProjBinding,
    /// Separate `up` binding (`Some` iff `kind == SplitGateUpDown`).
    pub up: Option<StreamProjBinding>,
    /// `down` projection binding.
    pub down: StreamProjBinding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMoeSource {
    SlotPool,
    Stage(usize),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoeStreamStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub total_slots: u64,
    pub resident_slots: u64,
    pub full_layer_prefills: u64,
}

impl MoeStreamStats {
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            1.0
        } else {
            self.hits as f64 / tot as f64
        }
    }
}

struct ClassPool {
    pool: ExpertSlotPool,
    i_pool_buf: usize,
    slot_states: std::sync::Arc<Vec<std::sync::atomic::AtomicU8>>,
}

struct MtlPrefetchFlight {
    class_idx: usize,
    slot_id: u32,
    phys_layer: usize,
    eid: u16,
    is_prefetch: bool,
    ticket: GpuIoTicket,
}

pub struct ModelMoeStreamer {
    io: GpuExpertIo,
    direct_pool: Option<DirectGgufPool>,
    state_notify: std::sync::Arc<StateNotify>,
    inflight_prefetches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    mtl_flights: std::collections::VecDeque<MtlPrefetchFlight>,
    nvme: NvmeMetrics,
    pools: Vec<ClassPool>,
    layer_to_class: Vec<usize>,
    layer_groups: Vec<ExpertBundleGroup>,
    layer_bindings: Vec<StreamLayerBindings>,
    layer_miss_ema: Vec<f32>,
    i_res_mask: usize,
    res_mask_base_addr: usize,
    res_words_per_layer: usize,
    cache_bias: f32,
    i_stage_bufs: Vec<usize>,
    stage_cap_slots: usize,
    stage_inflight: [Option<(usize, GpuIoTicket)>; 2],
    full_layer_prefills: u64,
    profile: MoeProfile,
    profile_path: Option<PathBuf>,
    prev_decode_eids: Option<(u32, Vec<u16>)>,
    /// Stashed `[layer][token_idx]` `(logical_eid, rw)` lists during `M > 1` speculative verify,
    /// committed to `profile` ONLY for `0..n_kept` accepted tokens!
    pending_verify: Vec<Vec<Vec<(u16, f32)>>>,
    pending_verify_m: usize,
}

impl ModelMoeStreamer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        n_layers: usize,
        k_exp: usize,
        m_cap: usize,
        kv_reserve_bytes: u64,
        #[cfg(target_os = "linux")] load_plan: Option<&linux::LoadPlan>,
    ) -> Result<Self> {
        ensure!(!sc.bundles().is_empty(), "Sidecar {} has no v2 MoE bundles", sc.path().display());

        let mut layer_groups = Vec::with_capacity(n_layers);
        let mut max_experts = 1u32;
        let mut max_layer_bytes = 16_384u64;
        for il in 0..n_layers {
            let grp = sc
                .bundle_for_layer(il as u32)
                .with_context(|| format!("missing .moe.qsc bundle for blk.{il}"))?
                .clone();
            max_experts = max_experts.max(grp.n_experts);
            max_layer_bytes = max_layer_bytes.max((grp.n_experts as u64) * grp.bundle_stride);
            layer_groups.push(grp);
        }

        // Group layers into shared format-class pools by `(bundle_stride, sub_offs)`.
        let mut class_keys: Vec<PoolClassKey> = Vec::new();
        let mut class_layer_bytes: Vec<u64> = Vec::new();
        let mut layer_to_class = Vec::with_capacity(n_layers);
        for grp in &layer_groups {
            let key = PoolClassKey {
                bundle_stride: grp.bundle_stride,
                sub_offs: grp.sub_offs,
            };
            let ci = if let Some(pos) = class_keys.iter().position(|k| *k == key) {
                pos
            } else {
                class_keys.push(key);
                class_layer_bytes.push(0);
                class_keys.len() - 1
            };
            class_layer_bytes[ci] += (grp.n_experts as u64) * grp.bundle_stride;
            layer_to_class.push(ci);
        }

        // Allocate 1 or 2 (`ping`/`pong`) sequential prefill layer staging buffers first.
        // Reserve ~1.4 GiB beyond `used_so_far + kv_reserve_bytes` for GDN/conv state, prefill CoopMat scratch,
        // Metal 4 PSOs/command buffers, and history banks so total wired allocations stay strictly inside `recommended_ws`.
        let used_so_far = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
        let ws = gpu.device_local_heap_bytes();
        let post_moe_reserve = (1728u64 << 20).min(ws / 4);
        let avail_after_kv = ws.saturating_sub(
            used_so_far
                .saturating_add(kv_reserve_bytes)
                .saturating_add(post_moe_reserve),
        );
        let any_direct_gguf = layer_groups.iter().any(|grp| grp.direct_gguf);
        let max_bundle_stride = layer_groups
            .iter()
            .map(|g| g.bundle_stride)
            .max()
            .unwrap_or(16_384)
            .max(16_384);
        // Allocate TWO compact ~32 MiB `ping`/`pong` micro-stage buffers (instead of 456..912 MiB full-layer
        // staging buffers!), returning +300..848 MiB of wired RAM straight back into `SlotPool` while enabling
        // double-buffered hit/miss GPU || SSD overlap during large prefills!
        let stage_cap_slots = (((32u64 << 20) / max_bundle_stride) as usize)
            .clamp(8, max_experts.max(8) as usize);
        let micro_stage_bytes = (stage_cap_slots as u64) * max_bundle_stride;
        let n_stage = 2usize;

        // Determine per-class slot counts from explicit override (`LUNATIC_MOE_CACHE_SLOTS` / `LUNATIC_MOE_CACHE_MB`)
        // or dynamic working-set headroom.
        let explicit_slots = std::env::var("LUNATIC_MOE_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v > 0);
        let explicit_mb = std::env::var("LUNATIC_MOE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0);

        let stage_total = (n_stage as u64) * micro_stage_bytes;
        let pool_budget_bytes = if let Some(mb) = explicit_mb {
            mb.checked_mul(1 << 20).context("MoE cache MiB overflow")?
        } else {
            avail_after_kv
                .saturating_sub(stage_total)
                .max(micro_stage_bytes)
        };
        let total_routed_bytes: u64 = class_layer_bytes.iter().sum::<u64>().max(1);
        let min_step_slots = ((m_cap.max(1) * k_exp.max(1)) as u32).max(8);

        #[cfg(target_os = "linux")]
        let partition = if gpu.is_integrated() {
            let budget = explicit_slots.map(plan::PoolBudget::SlotsPerClass)
                .unwrap_or(plan::PoolBudget::Bytes(pool_budget_bytes));
            let p = if let Some(load) = load_plan {
                load.recheck(gpu, &layer_groups, k_exp as u32, m_cap.max(1) as u32)?
            } else {
                plan::plan_pools(&layer_groups, k_exp as u32, m_cap.max(1) as u32, budget, plan::PoolLimits::from_gpu(gpu))?
            };
            eprintln!("moe-stream: {} bytes in {} groups, 2 x {} stage bytes", p.pool_bytes, p.groups.len(), p.stage_bytes);
            class_keys = p.groups.iter().map(|g| g.key).collect();
            layer_to_class = p.layer_to_group;
            Some((p.stage_slots, p.stage_bytes, p.groups.iter().map(|g| g.slots).collect::<Vec<_>>()))
        } else { None };
        #[cfg(not(target_os = "linux"))]
        let partition: Option<(usize, u64, Vec<u32>)> = None;
        let (stage_cap_slots, micro_stage_bytes, planned_slots) = partition.unwrap_or((stage_cap_slots, micro_stage_bytes, vec![]));
        let mut i_stage_bufs = Vec::with_capacity(n_stage);
        for _ in 0..n_stage {
            keep.push(gpu.alloc(micro_stage_bytes)?);
            i_stage_bufs.push(keep.len() - 1);
        }
        let mut pools = Vec::with_capacity(class_keys.len());
        for (ci, key) in class_keys.iter().enumerate() {
            let max_class_slots: u32 = layer_groups
                .iter()
                .enumerate()
                .filter(|&(il, _)| layer_to_class[il] == ci)
                .map(|(_, grp)| grp.n_experts)
                .sum::<u32>()
                .min(65_535);
            let slots = if let Some(&s) = planned_slots.get(ci) {
                s
            } else if let Some(s) = explicit_slots {
                s.max(k_exp as u32).min(max_class_slots)
            } else {
                let share = ((pool_budget_bytes as u128) * (class_layer_bytes[ci] as u128)
                    / (total_routed_bytes as u128)) as u64;
                let raw = (share / key.bundle_stride.max(1)) as u32;
                raw.max(min_step_slots).min(max_class_slots)
            };
            let pool_bytes = (slots as u64) * key.bundle_stride;
            let pbuf = gpu.alloc(pool_bytes)?;
            keep.push(pbuf);
            let i_pool_buf = keep.len() - 1;
            let slot_states = std::sync::Arc::new(
                (0..slots)
                    .map(|_| std::sync::atomic::AtomicU8::new(SLOT_EMPTY))
                    .collect::<Vec<_>>(),
            );
            pools.push(ClassPool {
                pool: ExpertSlotPool::new(PoolConfig {
                    total_slots: slots,
                    bundle_stride: key.bundle_stride,
                }),
                i_pool_buf,
                slot_states,
            });
        }

        // Allocate compact GPU residency bitmask (`[n_layers, res_words_per_layer]` u32 words, e.g. 1.28 KiB)
        // for optional `--moe-cache-bias` tail-rank tie-breaking!
        let res_words_per_layer = ((max_experts.max(1) as usize) + 31) / 32;
        let res_mask_bytes = ((n_layers * res_words_per_layer * 4).max(16)) as u64;
        let res_mask_buf = gpu.alloc(res_mask_bytes)?;
        let zero_mask = vec![0u8; res_mask_bytes as usize];
        gpu.write_buf(&res_mask_buf, &zero_mask)?;
        let res_mask_base_addr = if res_mask_buf.host_visible && !res_mask_buf.ptr.is_null() {
            res_mask_buf.ptr as usize
        } else {
            0usize
        };
        keep.push(res_mask_buf);
        let i_res_mask = keep.len() - 1;
        let cache_bias = std::env::var("LUNATIC_MOE_CACHE_BIAS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 2.0);

        // Build per-layer zero-copy `Buf` subviews into `i_pool_buf` and `i_stage_bufs` + pinned scale uploads!
        let mut layer_bindings = Vec::with_capacity(n_layers);
        for (il, grp) in layer_groups.iter().enumerate() {
            let ci_class = layer_to_class[il];
            let i_pool_buf = pools[ci_class].i_pool_buf;
            let pool_total_len = keep[i_pool_buf].size;

            let mut make_proj = |proj_idx: usize, canon: Canonical, k: u32, rows: u32| -> Result<StreamProjBinding> {
                let c_off = grp.sub_offs[proj_idx] as u64;
                let pool_ci_buf = gpu.subview(&keep[i_pool_buf], c_off, pool_total_len - c_off)?;
                keep.push(pool_ci_buf);
                let pool_ci = keep.len() - 1;

                let mut stage_ci = [i_dummy; 2];
                for s in 0..n_stage {
                    let sb_len = keep[i_stage_bufs[s]].size;
                    let sub = gpu.subview(&keep[i_stage_bufs[s]], c_off, sb_len - c_off)?;
                    keep.push(sub);
                    stage_ci[s] = keep.len() - 1;
                }
                if n_stage == 1 {
                    stage_ci[1] = stage_ci[0];
                }

                let (pool_pi, stage_pi, exp_p_bytes, pinned_params) = if grp.params_pinned {
                    let pbytes = sc.pinned_bundle_params(grp, proj_idx);
                    if pbytes.is_empty() {
                        (i_dummy, [i_dummy, i_dummy], 0u32, true)
                    } else {
                        let pb = kernels::upload_sidecar_stream(
                            gpu,
                            sc,
                            grp.pinned_params_offs[proj_idx],
                            pbytes,
                        )?;
                        keep.push(pb);
                        let pi = keep.len() - 1;
                        let p_per = (pbytes.len() / (grp.n_experts as usize)) as u32;
                        (pi, [pi, pi], p_per, true)
                    }
                } else {
                    let p_len = grp.sub_lens[3 + proj_idx];
                    if p_len == 0 {
                        (i_dummy, [i_dummy, i_dummy], 0u32, false)
                    } else {
                        let p_off = grp.sub_offs[3 + proj_idx] as u64;
                        let p_sub = gpu.subview(&keep[i_pool_buf], p_off, pool_total_len - p_off)?;
                        keep.push(p_sub);
                        let p_idx = keep.len() - 1;

                        let mut st_pi = [i_dummy; 2];
                        for s in 0..n_stage {
                            let sb_len = keep[i_stage_bufs[s]].size;
                            let sub = gpu.subview(&keep[i_stage_bufs[s]], p_off, sb_len - p_off)?;
                            keep.push(sub);
                            st_pi[s] = keep.len() - 1;
                        }
                        if n_stage == 1 {
                            st_pi[1] = st_pi[0];
                        }
                        (p_idx, st_pi, grp.bundle_stride as u32, false)
                    }
                };

                Ok(StreamProjBinding {
                    pool_ci,
                    pool_pi,
                    stage_ci,
                    stage_pi,
                    canon,
                    k,
                    rows,
                    exp_c_bytes: grp.bundle_stride as u32,
                    exp_p_bytes,
                    pinned_params,
                })
            };

            let w13_rows = match grp.kind {
                BundleProjKind::FusedGateUpDown => grp.inter * 2,
                _ => grp.inter,
            };
            let w13 = make_proj(0, grp.w13_canon, grp.hidden, w13_rows)?;
            let up = if grp.kind == BundleProjKind::SplitGateUpDown {
                Some(make_proj(1, grp.up_canon, grp.hidden, grp.inter)?)
            } else {
                None
            };
            let down = make_proj(2, grp.dn_canon, grp.inter, grp.hidden)?;

            layer_bindings.push(StreamLayerBindings {
                kind: grp.kind,
                w13,
                up,
                down,
            });
        }

        // Open direct NVMe DMA handle & measure drive read bandwidth (< 30 ms).
        let state_notify = std::sync::Arc::new((
            std::sync::Mutex::new(0u64),
            std::sync::Condvar::new(),
            std::sync::atomic::AtomicUsize::new(0),
        ));
        let inflight_prefetches = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let direct_pool = if any_direct_gguf {
            Some(DirectGgufPool::new(g, 8, std::sync::Arc::clone(&state_notify))?)
        } else {
            None
        };
        let probe_path = if any_direct_gguf { g.path.as_path() } else { sc.path() };
        let io = gpu.open_expert_io(sc.path())?;
        let nvme = NvmeProbe::probe_file(probe_path, max_layer_bytes / (max_experts.max(1) as u64));

        // Load or initialize persistent `<model>.moe.prof` and LBA-sort prewarm all slot pools!
        let fp = sc.header().hparams_fp;
        let profile_path = resolve_profile_path(&g.path, &fp, None);
        let profile = match profile_path.as_deref() {
            Some(p) if p.exists() => match MoeProfile::load_checked(p, &fp, n_layers as u32, max_experts) {
                Ok(prof) => {
                    eprintln!(
                        "moe-stream: loaded warm profile {} ({} decode tokens)",
                        p.display(),
                        prof.total_decode_tokens
                    );
                    prof
                }
                Err(err) => {
                    eprintln!("moe-stream: ignoring stale/corrupt profile {}: {err}", p.display());
                    MoeProfile::new(fp, n_layers as u32, max_experts, k_exp as u32, false)
                }
            },
            _ => MoeProfile::new(fp, n_layers as u32, max_experts, k_exp as u32, false),
        };

        let mut this = Self {
            io,
            direct_pool,
            state_notify,
            inflight_prefetches,
            mtl_flights: std::collections::VecDeque::with_capacity(32),
            nvme,
            pools,
            layer_to_class,
            layer_groups,
            layer_bindings,
            layer_miss_ema: vec![1.0f32; n_layers],
            i_res_mask,
            res_mask_base_addr,
            res_words_per_layer,
            cache_bias,
            i_stage_bufs,
            stage_cap_slots,
            stage_inflight: [None, None],
            full_layer_prefills: 0,
            profile,
            profile_path,
            prev_decode_eids: None,
            pending_verify: vec![Vec::new(); n_layers],
            pending_verify_m: 0,
        };
        this.prewarm_from_profile(keep)?;
        Ok(this)
    }

    #[inline]
    fn res_mask_word_addr_and_bit(&self, il: usize, eid: u16) -> (usize, u32) {
        if self.res_mask_base_addr == 0 {
            return (0, 0);
        }
        let word_idx = il * self.res_words_per_layer + ((eid as usize) >> 5);
        let addr = self.res_mask_base_addr + word_idx * 4;
        let bit = 1u32 << ((eid as u32) & 31);
        (addr, bit)
    }

    #[inline]
    fn set_res_mask_bit(&self, il: usize, eid: u16, present: bool) {
        use std::sync::atomic::{AtomicU32, Ordering};
        let (addr, bit) = self.res_mask_word_addr_and_bit(il, eid);
        if addr == 0 {
            return;
        }
        let atom = unsafe { &*(addr as *const AtomicU32) };
        if present {
            atom.fetch_or(bit, Ordering::Release);
        } else {
            atom.fetch_and(!bit, Ordering::Release);
        }
    }

    pub fn res_mask_buf_idx(&self) -> usize {
        self.i_res_mask
    }

    pub fn res_words_per_layer(&self) -> u32 {
        self.res_words_per_layer as u32
    }

    pub fn cache_bias(&self) -> f32 {
        self.cache_bias
    }

    fn prewarm_from_profile(&mut self, keep: &[Buf]) -> Result<()> {
        for ci in 0..self.pools.len() {
            let class_layers: Vec<(u32, u32, u32)> = self
                .layer_groups
                .iter()
                .enumerate()
                .filter(|&(il, _)| self.layer_to_class[il] == ci)
                .map(|(il, g)| (il as u32, g.n_experts, ((g.bundle_stride >> 10) as u32).max(1)))
                .collect();
            let cap = self.pools[ci].pool.total_slots() as usize;
            let min_floor = (cap / class_layers.len().max(1)).min(4);
            let warm = self.profile.select_warm_experts(&class_layers, cap, min_floor);
            let warm_with_kib: Vec<(u32, u16, f32, u32)> = warm
                .into_iter()
                .map(|(l, e, sc)| {
                    let kib = ((self.layer_groups[l as usize].bundle_stride >> 10) as u32).max(1);
                    (l, e, sc, kib)
                })
                .collect();
            let seeded = self.pools[ci].pool.seed_warm_experts(&warm_with_kib);
            if seeded.is_empty() {
                continue;
            }
            let stride = self.pools[ci].pool.bundle_stride();
            let i_pbuf = self.pools[ci].i_pool_buf;
            if let Some(ref dp) = self.direct_pool {
                let mut tasks = Vec::with_capacity(seeded.len() * 3);
                for &(slot_id, l, eid) in &seeded {
                    self.push_direct_tasks_for_slot(&keep[i_pbuf], l as usize, eid, slot_id, stride, &mut tasks);
                }
                dp.execute(tasks)?;
            } else {
                let mut lba_ops: Vec<LbaReadOp> = seeded
                    .iter()
                    .map(|&(slot_id, l, eid)| {
                        let grp = &self.layer_groups[l as usize];
                        let disk_slot = grp.disk_order[eid as usize] as u64;
                        LbaReadOp {
                            file_off: grp.file_off + disk_slot * stride,
                            dst_byte_off: (slot_id as u64) * stride,
                            byte_len: stride as usize,
                        }
                    })
                    .collect();
                coalesce_lba_ops(&mut lba_ops);
                let vk_ops: Vec<LbaIoOp> = lba_ops
                    .into_iter()
                    .map(|o| LbaIoOp {
                        file_off: o.file_off,
                        dst_off: o.dst_byte_off,
                        byte_len: o.byte_len,
                    })
                    .collect();
                let ticket = self.io.submit_reads(&keep[i_pbuf], &vk_ops, false)?;
                self.io.wait(ticket)?;
            }
            for (slot_id, l, eid) in seeded {
                self.pools[ci].slot_states[slot_id as usize]
                    .store(SLOT_ALL_READY, std::sync::atomic::Ordering::Release);
                self.set_res_mask_bit(l as usize, eid, true);
            }
        }
        Ok(())
    }

    fn push_direct_tasks_for_slot(
        &self,
        dst_buf: &Buf,
        il: usize,
        logical_eid: u16,
        slot_id: u32,
        stride: u64,
        out: &mut Vec<DirectProjTask>,
    ) {
        let grp = &self.layer_groups[il];
        let base_addr = (dst_buf.ptr as usize) + ((slot_id as u64 * stride) as usize);
        let canons = [grp.w13_canon, grp.up_canon, grp.dn_canon];
        for proj_idx in 0..3 {
            let raw_per = grp.pinned_params_lens[proj_idx] as usize;
            if raw_per == 0 {
                continue;
            }
            let loc = grp.pinned_params_offs[proj_idx];
            let shard = (loc >> 56) as usize;
            let tensor_off = loc & ((1u64 << 56) - 1);
            let file_off = tensor_off + (logical_eid as u64) * (raw_per as u64);
            let c_off = grp.sub_offs[proj_idx] as usize;
            let c_len = grp.sub_lens[proj_idx] as usize;
            let p_off = grp.sub_offs[3 + proj_idx] as usize;
            let p_len = grp.sub_lens[3 + proj_idx] as usize;
            out.push(DirectProjTask {
                shard,
                file_off,
                raw_len: raw_per,
                canon: canons[proj_idx],
                dst_codes_addr: base_addr + c_off,
                dst_params_addr: base_addr + p_off,
                codes_len: c_len,
                params_len: p_len,
            });
        }
    }

    pub fn layer_bindings(&self, il: usize) -> &StreamLayerBindings {
        &self.layer_bindings[il]
    }

    pub fn stats(&self) -> MoeStreamStats {
        let mut st = MoeStreamStats {
            full_layer_prefills: self.full_layer_prefills,
            ..Default::default()
        };
        for cp in &self.pools {
            st.hits += cp.pool.stats.hits;
            st.misses += cp.pool.stats.misses;
            st.bytes_read += cp.pool.stats.bytes_read;
            st.total_slots += cp.pool.total_slots() as u64;
            st.resident_slots += cp.pool.resident_count() as u64;
        }
        st
    }

    /// Fraction of total model routed experts that fit simultaneously in the wired GPU slot pool (`0.0..=1.0`).
    pub fn model_residency_ratio(&self) -> f64 {
        let total_model_exps: u64 = self.layer_groups.iter().map(|g| g.n_experts as u64).sum();
        let cap_slots: u64 = self.pools.iter().map(|cp| cp.pool.total_slots() as u64).sum();
        if total_model_exps == 0 {
            1.0
        } else {
            (cap_slots as f64 / total_model_exps as f64).min(1.0)
        }
    }

    #[inline]
    fn pack_shader_id(params_pinned: bool, slot_id: u32, logical_eid: u16) -> u32 {
        if params_pinned {
            (slot_id & 0xFFFF) | ((logical_eid as u32) << 16)
        } else {
            slot_id
        }
    }

    fn enqueue_slot_misses_pipelined(
        &mut self,
        keep: &[Buf],
        class_idx: usize,
        misses: &[moe_cache::SlotMiss],
        urgent: bool,
        is_prefetch: bool,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        if misses.is_empty() {
            return Ok(());
        }
        let stride = self.pools[class_idx].pool.bundle_stride();
        let i_pbuf = self.pools[class_idx].i_pool_buf;
        let dst_buf = &keep[i_pbuf];
        for m in misses {
            if let Some(ev) = m.evicted {
                self.set_res_mask_bit(ev.phys_layer as usize, ev.eid, false);
            }
            self.pools[class_idx].slot_states[m.slot_id as usize].store(SLOT_INFLIGHT, Ordering::Release);
        }

        if let Some(ref dp) = self.direct_pool {
            let mut gu_items = Vec::with_capacity(misses.len() * 2);
            let mut dn_items = Vec::with_capacity(misses.len());
            for m in misses {
                let il = m.phys_layer as usize;
                let grp = &self.layer_groups[il];
                let base_addr = (dst_buf.ptr as usize) + ((m.slot_id as u64 * stride) as usize);
                let canons = [grp.w13_canon, grp.up_canon, grp.dn_canon];
                let mut n_gu = 0u8;
                let mut n_dn = 0u8;
                for proj_idx in 0..3 {
                    if grp.pinned_params_lens[proj_idx] > 0 {
                        if proj_idx < 2 {
                            n_gu += 1;
                        } else {
                            n_dn += 1;
                        }
                    }
                }
                let n_all = n_gu + n_dn;
                if n_all == 0 {
                    self.set_res_mask_bit(il, m.eid, true);
                    self.pools[class_idx].slot_states[m.slot_id as usize].store(SLOT_ALL_READY, Ordering::Release);
                    continue;
                }
                if is_prefetch {
                    self.inflight_prefetches.fetch_add(1, Ordering::AcqRel);
                }
                let (rm_addr, rm_bit) = self.res_mask_word_addr_and_bit(il, m.eid);
                let comp = std::sync::Arc::new(SlotCompletion {
                    slot_states: std::sync::Arc::clone(&self.pools[class_idx].slot_states),
                    slot_id: m.slot_id as usize,
                    rem_gu: std::sync::atomic::AtomicU8::new(n_gu),
                    rem_all: std::sync::atomic::AtomicU8::new(n_all),
                    is_prefetch,
                    inflight_prefetches: std::sync::Arc::clone(&self.inflight_prefetches),
                    res_mask_word_addr: rm_addr,
                    res_mask_bit: rm_bit,
                    notify: std::sync::Arc::clone(&self.state_notify),
                });
                if n_gu == 0 {
                    let _ = self.pools[class_idx].slot_states[m.slot_id as usize].compare_exchange(
                        SLOT_INFLIGHT,
                        SLOT_GATE_UP_READY,
                        Ordering::Release,
                        Ordering::Relaxed,
                    );
                }
                for proj_idx in 0..3 {
                    let raw_per = grp.pinned_params_lens[proj_idx] as usize;
                    if raw_per == 0 {
                        continue;
                    }
                    let loc = grp.pinned_params_offs[proj_idx];
                    let shard = (loc >> 56) as usize;
                    let tensor_off = loc & ((1u64 << 56) - 1);
                    let file_off = tensor_off + (m.eid as u64) * (raw_per as u64);
                    let task = DirectProjTask {
                        shard,
                        file_off,
                        raw_len: raw_per,
                        canon: canons[proj_idx],
                        dst_codes_addr: base_addr + (grp.sub_offs[proj_idx] as usize),
                        dst_params_addr: base_addr + (grp.sub_offs[3 + proj_idx] as usize),
                        codes_len: grp.sub_lens[proj_idx] as usize,
                        params_len: grp.sub_lens[3 + proj_idx] as usize,
                    };
                    let item = (task, proj_idx < 2, std::sync::Arc::clone(&comp));
                    if proj_idx < 2 {
                        gu_items.push(item);
                    } else {
                        dn_items.push(item);
                    }
                }
            }
            dp.enqueue_slot_entries(gu_items, dn_items, urgent);
            return Ok(());
        }

        for m in misses {
            let tk = self.io.submit_reads(
                dst_buf,
                &[LbaIoOp {
                    file_off: m.file_off,
                    dst_off: (m.slot_id as u64) * stride,
                    byte_len: stride as usize,
                }],
                urgent,
            )?;
            if tk.0 == 0 {
                self.set_res_mask_bit(m.phys_layer as usize, m.eid, true);
                self.pools[class_idx].slot_states[m.slot_id as usize].store(SLOT_ALL_READY, Ordering::Release);
            } else {
                if is_prefetch {
                    self.inflight_prefetches.fetch_add(1, Ordering::AcqRel);
                }
                self.mtl_flights.push_back(MtlPrefetchFlight {
                    class_idx,
                    slot_id: m.slot_id,
                    phys_layer: m.phys_layer as usize,
                    eid: m.eid,
                    is_prefetch,
                    ticket: tk,
                });
            }
        }
        Ok(())
    }

    fn poll_mtl_flights(&mut self, wait_match: Option<(usize, &[u32])>) -> Result<()> {
        use std::sync::atomic::Ordering;
        if self.mtl_flights.is_empty() {
            return Ok(());
        }
        let mut remaining = std::collections::VecDeque::with_capacity(self.mtl_flights.len());
        while let Some(fl) = self.mtl_flights.pop_front() {
            let must_wait = match wait_match {
                Some((ci, slots)) => ci == fl.class_idx && slots.contains(&fl.slot_id),
                None => false,
            };
            if must_wait || self.io.is_ready(fl.ticket) {
                self.io.wait(fl.ticket)?;
                self.set_res_mask_bit(fl.phys_layer, fl.eid, true);
                if fl.is_prefetch {
                    self.inflight_prefetches.fetch_sub(1, Ordering::Release);
                }
                self.pools[fl.class_idx].slot_states[fl.slot_id as usize]
                    .store(SLOT_ALL_READY, Ordering::Release);
            } else {
                remaining.push_back(fl);
            }
        }
        self.mtl_flights = remaining;
        Ok(())
    }

    pub fn wait_slots_gate_up_ready(&mut self, class_idx: usize, pending_slots: &[u32]) -> Result<bool> {
        use std::sync::atomic::Ordering;
        if pending_slots.is_empty() {
            return Ok(true);
        }
        if self.direct_pool.is_none() {
            self.poll_mtl_flights(Some((class_idx, pending_slots)))?;
            return Ok(true);
        }
        let states = &self.pools[class_idx].slot_states;
        let check = || -> Option<bool> {
            let mut all_full = true;
            for &sid in pending_slots {
                let st = states[sid as usize].load(Ordering::Acquire);
                if st < SLOT_GATE_UP_READY {
                    return None;
                }
                if st < SLOT_ALL_READY {
                    all_full = false;
                }
            }
            Some(all_full)
        };
        if let Some(full) = check() {
            return Ok(full);
        }
        let (mu, cv, nwait) = &*self.state_notify;
        let mut lk = mu.lock().unwrap();
        nwait.fetch_add(1, Ordering::SeqCst);
        let res = loop {
            if let Some(full) = check() {
                break full;
            }
            lk = cv.wait(lk).unwrap();
        };
        nwait.fetch_sub(1, Ordering::SeqCst);
        Ok(res)
    }

    pub fn wait_slots_all_ready(&mut self, class_idx: usize, pending_slots: &[u32]) -> Result<()> {
        use std::sync::atomic::Ordering;
        if pending_slots.is_empty() {
            return Ok(());
        }
        if self.direct_pool.is_none() {
            return self.poll_mtl_flights(Some((class_idx, pending_slots)));
        }
        let states = &self.pools[class_idx].slot_states;
        let is_done = || {
            pending_slots
                .iter()
                .all(|&sid| states[sid as usize].load(Ordering::Acquire) >= SLOT_ALL_READY)
        };
        if is_done() {
            return Ok(());
        }
        let (mu, cv, nwait) = &*self.state_notify;
        let mut lk = mu.lock().unwrap();
        nwait.fetch_add(1, Ordering::SeqCst);
        while !is_done() {
            lk = cv.wait(lk).unwrap();
        }
        nwait.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    }

    pub fn wait_all_inflight(&mut self) -> Result<()> {
        use std::sync::atomic::Ordering;
        while let Some(fl) = self.mtl_flights.pop_front() {
            self.io.wait(fl.ticket)?;
            self.set_res_mask_bit(fl.phys_layer, fl.eid, true);
            if fl.is_prefetch {
                self.inflight_prefetches.fetch_sub(1, Ordering::Release);
            }
            self.pools[fl.class_idx].slot_states[fl.slot_id as usize]
                .store(SLOT_ALL_READY, Ordering::Release);
        }
        if self.direct_pool.is_some() {
            let all_idle = || {
                self.inflight_prefetches.load(Ordering::Acquire) == 0
                    && self.pools.iter().all(|cp| {
                        cp.slot_states.iter().all(|s| {
                            let v = s.load(Ordering::Acquire);
                            v == SLOT_EMPTY || v == SLOT_ALL_READY
                        })
                    })
            };
            if !all_idle() {
                let (mu, cv, nwait) = &*self.state_notify;
                let mut lk = mu.lock().unwrap();
                nwait.fetch_add(1, Ordering::SeqCst);
                while !all_idle() {
                    lk = cv.wait(lk).unwrap();
                }
                nwait.fetch_sub(1, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    fn submit_pool_misses_async(
        &mut self,
        keep: &[Buf],
        class_idx: usize,
        misses: &[moe_cache::SlotMiss],
        high_prio: bool,
    ) -> Result<MoeIoTicket> {
        use std::sync::atomic::Ordering;
        for m in misses {
            if let Some(ev) = m.evicted {
                self.set_res_mask_bit(ev.phys_layer as usize, ev.eid, false);
            }
        }
        if misses.is_empty() {
            return Ok(MoeIoTicket::Empty);
        }
        let stride = self.pools[class_idx].pool.bundle_stride();
        let i_pbuf = self.pools[class_idx].i_pool_buf;
        let tk = if let Some(ref dp) = self.direct_pool {
            let mut tasks = Vec::with_capacity(misses.len() * 3);
            for m in misses {
                self.push_direct_tasks_for_slot(
                    &keep[i_pbuf],
                    m.phys_layer as usize,
                    m.eid,
                    m.slot_id,
                    stride,
                    &mut tasks,
                );
            }
            MoeIoTicket::Direct(dp.submit_async(tasks)?)
        } else {
            let mut ops: Vec<LbaReadOp> = misses
                .iter()
                .map(|m| LbaReadOp {
                    file_off: m.file_off,
                    dst_byte_off: (m.slot_id as u64) * stride,
                    byte_len: stride as usize,
                })
                .collect();
            coalesce_lba_ops(&mut ops);
            let vk_ops: Vec<LbaIoOp> = ops
                .into_iter()
                .map(|o| LbaIoOp {
                    file_off: o.file_off,
                    dst_off: o.dst_byte_off,
                    byte_len: o.byte_len,
                })
                .collect();
            MoeIoTicket::Mtl(self.io.submit_reads(&keep[i_pbuf], &vk_ops, high_prio)?)
        };
        for m in misses {
            self.pools[class_idx].slot_states[m.slot_id as usize].store(SLOT_ALL_READY, Ordering::Release);
            self.set_res_mask_bit(m.phys_layer as usize, m.eid, true);
        }
        Ok(tk)
    }

    pub fn wait_io_ticket(&self, tk: MoeIoTicket) -> Result<()> {
        match tk {
            MoeIoTicket::Empty => Ok(()),
            MoeIoTicket::Mtl(t) => self.io.wait(t),
            MoeIoTicket::Direct(t) => {
                if let Some(ref dp) = self.direct_pool {
                    dp.wait(t)
                } else {
                    Ok(())
                }
            }
        }
    }

    fn execute_pool_misses(&mut self, keep: &[Buf], class_idx: usize, misses: &[moe_cache::SlotMiss], high_prio: bool) -> Result<()> {
        let tk = self.submit_pool_misses_async(keep, class_idx, misses, high_prio)?;
        self.wait_io_ticket(tk)
    }

    fn submit_stage_chunk_async(
        &mut self,
        keep: &[Buf],
        il: usize,
        stage_slot: usize,
        eids: &[u16],
    ) -> Result<MoeIoTicket> {
        if eids.is_empty() {
            return Ok(MoeIoTicket::Empty);
        }
        let grp = &self.layer_groups[il];
        let ci = self.layer_to_class[il];
        let stride = grp.bundle_stride;
        self.pools[ci].pool.stats.misses += eids.len() as u64;
        self.pools[ci].pool.stats.bytes_read += (eids.len() as u64) * stride;
        let dst_buf = &keep[self.i_stage_bufs[stage_slot]];
        if let Some(ref dp) = self.direct_pool {
            let mut tasks = Vec::with_capacity(eids.len() * 3);
            for (slot_idx, &eid) in eids.iter().enumerate() {
                self.push_direct_tasks_for_slot(dst_buf, il, eid, slot_idx as u32, stride, &mut tasks);
            }
            return Ok(MoeIoTicket::Direct(dp.submit_async(tasks)?));
        }
        let mut ops: Vec<LbaReadOp> = eids
            .iter()
            .enumerate()
            .map(|(slot_idx, &eid)| {
                let disk_slot = grp.disk_order[eid as usize] as u64;
                LbaReadOp {
                    file_off: grp.file_off + disk_slot * stride,
                    dst_byte_off: (slot_idx as u64) * stride,
                    byte_len: stride as usize,
                }
            })
            .collect();
        coalesce_lba_ops(&mut ops);
        let vk_ops: Vec<LbaIoOp> = ops
            .into_iter()
            .map(|o| LbaIoOp {
                file_off: o.file_off,
                dst_off: o.dst_byte_off,
                byte_len: o.byte_len,
            })
            .collect();
        let tk = self.io.submit_reads(dst_buf, &vk_ops, false)?;
        Ok(MoeIoTicket::Mtl(tk))
    }

    pub fn prepare_decode_m1_pipelined(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        il: usize,
        i_exp_ids: usize,
        i_exp_rw: usize,
        k_exp: usize,
    ) -> Result<DecodeM1Plan> {
        use std::sync::atomic::Ordering;
        self.poll_mtl_flights(None)?;
        if il == 0 {
            self.prev_decode_eids = None;
        }
        let mut raw_ids = [0u32; 32];
        let mut raw_rw = [0.0f32; 32];
        let ids_sl = &mut raw_ids[..k_exp];
        let rw_sl = &mut raw_rw[..k_exp];
        gpu.read_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice_mut(ids_sl))?;
        gpu.read_buf_at(&keep[i_exp_rw], 0, bytemuck::cast_slice_mut(rw_sl))?;

        let grp = &self.layer_groups[il];
        let params_pinned = grp.params_pinned;
        let ne = grp.n_experts;
        let ci = self.layer_to_class[il];
        let mut req: Vec<(u16, f32)> = Vec::with_capacity(k_exp);
        for j in 0..k_exp {
            let eid = (ids_sl[j].min(ne - 1)) as u16;
            req.push((eid, rw_sl[j]));
        }

        let kib = ((grp.bundle_stride >> 10) as u32).max(1);
        let pin_gen = self.pools[ci].pool.advance_generation();
        let file_off = grp.file_off;
        let stride = grp.bundle_stride;
        let disk_order = &grp.disk_order;
        let states_guard = std::sync::Arc::clone(&self.pools[ci].slot_states);
        let resolved = self.pools[ci].pool.resolve_layer_guarded(
            il as u32,
            &req,
            kib,
            pin_gen,
            false,
            |e| file_off + (disk_order[e as usize] as u64) * stride,
            |sid| {
                let st = states_guard[sid as usize].load(Ordering::Acquire);
                st == SLOT_EMPTY || st == SLOT_ALL_READY
            },
        )?;

        self.layer_miss_ema[il] = 0.92 * self.layer_miss_ema[il] + 0.08 * (resolved.misses.len() as f32);

        if !resolved.misses.is_empty() {
            self.enqueue_slot_misses_pipelined(keep, ci, &resolved.misses, true, false)?;
        }

        let prev_ref = self
            .prev_decode_eids
            .as_ref()
            .map(|(pl, v)| (*pl, v.as_slice()));
        self.profile.record_decode_layer(il as u32, &req, prev_ref);
        self.prev_decode_eids = Some((il as u32, req.iter().map(|&(e, _)| e).collect()));

        if il + 1 == self.layer_groups.len() {
            self.profile.finish_decode_step(1);
            if let Some(ref p) = self.profile_path {
                self.profile.maybe_checkpoint_background(p);
            }
        }

        let mut hit_ids = [0xFFFF_FFFFu32; 32];
        let mut miss_ids = vec![0xFFFF_FFFFu32; k_exp];
        let mut pending_slots: Vec<u32> = Vec::new();
        let mut has_any_hit = false;
        for j in 0..k_exp {
            let sid = resolved.slot_ids[j];
            let packed = Self::pack_shader_id(params_pinned, sid, req[j].0);
            if self.pools[ci].slot_states[sid as usize].load(Ordering::Acquire) >= SLOT_ALL_READY {
                hit_ids[j] = packed;
                has_any_hit = true;
            } else {
                miss_ids[j] = packed;
                if !pending_slots.contains(&sid) {
                    pending_slots.push(sid);
                }
            }
        }

        if pending_slots.is_empty() {
            gpu.write_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice(&hit_ids[..k_exp]))?;
            return Ok(DecodeM1Plan::AllHit { pin_gen });
        }

        gpu.write_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice(&hit_ids[..k_exp]))?;
        Ok(DecodeM1Plan::SplitHitMiss {
            class_idx: ci,
            has_any_hit,
            miss_ids,
            pending_slots,
            pin_gen,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_deep_lookahead(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        il: usize,
        h_la: usize,
        i_la_ids: usize,
        i_la_rw: usize,
        k_exp: usize,
        _active_pin_gen: u64,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        if h_la == 0 || il + 1 >= self.layer_groups.len() {
            return Ok(());
        }
        let qd_cap = if self.nvme.bw_rand_qd8_gbps >= 4.0 { 6usize } else { 4usize };
        let max_inflight = if self.model_residency_ratio() < 0.45 { 3usize } else { qd_cap };
        let mut cur_inflight = self.inflight_prefetches.load(Ordering::Relaxed);
        if cur_inflight >= max_inflight {
            return Ok(());
        }

        let eff_h = h_la.min(self.layer_groups.len() - 1 - il).min(DEEP_LA_HORIZON);
        let tot = eff_h * k_exp;
        let mut la_ids = [0u32; DEEP_LA_HORIZON * 32];
        let mut la_rw = [0.0f32; DEEP_LA_HORIZON * 32];
        gpu.read_buf_at(&keep[i_la_ids], 0, bytemuck::cast_slice_mut(&mut la_ids[..tot]))?;
        gpu.read_buf_at(&keep[i_la_rw], 0, bytemuck::cast_slice_mut(&mut la_rw[..tot]))?;

        for step in 1..=eff_h {
            if cur_inflight >= max_inflight {
                break;
            }
            let target_il = il + step;
            let miss_ema = self.layer_miss_ema[target_il];
            let (top_check, min_rw, step_cap) = match step {
                1 => (k_exp.min(4), 0.055f32, 2usize),
                2 => (k_exp.min(3), 0.105f32, if miss_ema > 0.6 { 1 } else { 0 }),
                3 => (k_exp.min(2), 0.145f32, if miss_ema > 1.0 { 1 } else { 0 }),
                _ => (1usize, 0.190f32, if miss_ema > 1.3 { 1 } else { 0 }),
            };
            if step_cap == 0 {
                continue;
            }
            let row_off = (step - 1) * k_exp;
            let grp = &self.layer_groups[target_il];
            let ne = grp.n_experts;
            let ci = self.layer_to_class[target_il];
            let budget_here = step_cap.min(max_inflight - cur_inflight);
            let mut cand: Vec<(u16, f32)> = Vec::with_capacity(budget_here);
            for j in 0..top_check {
                let rw = la_rw[row_off + j];
                if rw < min_rw {
                    continue;
                }
                let eid = (la_ids[row_off + j].min(ne - 1)) as u16;
                if self.pools[ci].pool.lookup_only(target_il as u32, eid).is_none()
                    && !cand.iter().any(|&(e, _)| e == eid)
                {
                    cand.push((eid, rw));
                    if cand.len() >= budget_here {
                        break;
                    }
                }
            }
            if cand.is_empty() {
                continue;
            }
            let kib = ((grp.bundle_stride >> 10) as u32).max(1);
            let file_off = grp.file_off;
            let stride = grp.bundle_stride;
            let disk_order = &grp.disk_order;
            let states_guard = std::sync::Arc::clone(&self.pools[ci].slot_states);
            let same_class_ahead = ((il + 1)..=target_il)
                .filter(|&l| self.layer_to_class[l] == ci)
                .count() as u64;
            let future_pin = self.pools[ci]
                .pool
                .current_generation()
                .saturating_add(same_class_ahead);
            let Ok(resolved) = self.pools[ci].pool.resolve_layer_guarded(
                target_il as u32,
                &cand,
                kib,
                future_pin,
                true,
                |e| file_off + (disk_order[e as usize] as u64) * stride,
                |sid| {
                    let st = states_guard[sid as usize].load(Ordering::Acquire);
                    st == SLOT_EMPTY || st == SLOT_ALL_READY
                },
            ) else {
                break;
            };
            if !resolved.misses.is_empty() {
                let added = resolved.misses.len();
                self.enqueue_slot_misses_pipelined(keep, ci, &resolved.misses, false, true)?;
                cur_inflight += added;
            }
        }
        Ok(())
    }

    /// Resolve an `M = 1` decode layer (`i_exp_ids[0..k_exp]`, `i_exp_rw[0..k_exp]`), DMA any missing
    /// bundles from NVMe, rewrite `i_exp_ids` with physical `slot_id`s, and record accepted decode telemetry.
    pub fn resolve_decode_m1(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        il: usize,
        i_exp_ids: usize,
        i_exp_rw: usize,
        k_exp: usize,
    ) -> Result<()> {
        if il == 0 {
            self.wait_all_inflight()?;
            self.prev_decode_eids = None;
        }
        let mut raw_ids = [0u32; 32];
        let mut raw_rw = [0.0f32; 32];
        let ids_sl = &mut raw_ids[..k_exp];
        let rw_sl = &mut raw_rw[..k_exp];
        gpu.read_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice_mut(ids_sl))?;
        gpu.read_buf_at(&keep[i_exp_rw], 0, bytemuck::cast_slice_mut(rw_sl))?;

        let grp = &self.layer_groups[il];
        let params_pinned = grp.params_pinned;
        let ne = grp.n_experts;
        let mut req: Vec<(u16, f32)> = Vec::with_capacity(k_exp);
        for j in 0..k_exp {
            let eid = (ids_sl[j].min(ne - 1)) as u16;
            req.push((eid, rw_sl[j]));
        }

        let ci = self.layer_to_class[il];
        let kib = ((grp.bundle_stride >> 10) as u32).max(1);
        let pin_gen = self.pools[ci].pool.advance_generation();
        let file_off = grp.file_off;
        let stride = grp.bundle_stride;
        let disk_order = &grp.disk_order;
        let resolved = self.pools[ci].pool.resolve_layer(
            il as u32,
            &req,
            kib,
            pin_gen,
            false,
            |e| file_off + (disk_order[e as usize] as u64) * stride,
        )?;
        self.execute_pool_misses(keep, ci, &resolved.misses, true)?;

        for j in 0..k_exp {
            ids_sl[j] = Self::pack_shader_id(params_pinned, resolved.slot_ids[j], req[j].0);
        }
        gpu.write_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice(ids_sl))?;

        let prev_ref = self
            .prev_decode_eids
            .as_ref()
            .map(|(pl, v)| (*pl, v.as_slice()));
        self.profile.record_decode_layer(il as u32, &req, prev_ref);
        self.prev_decode_eids = Some((il as u32, req.iter().map(|&(e, _)| e).collect()));

        if il + 1 == self.layer_groups.len() {
            self.profile.finish_decode_step(1);
            if let Some(ref p) = self.profile_path {
                self.profile.maybe_checkpoint_background(p);
            }
        }
        Ok(())
    }

    /// Pipelined `M > 1` deduplicated verify resolution (`i_dedup`, `i_exp_ids`, `i_exp_rw`):
    /// - If all `n_uniq` unique experts hit in `SlotPool`, rewrites `i_dedup` and returns `DecodeM1Plan::AllHit`.
    /// - If `1..n_uniq` miss, writes `hit_dedup` (`0xFFFF_FFFF` on misses) to `i_dedup`, kicks off async SSD
    ///   miss reads (`miss_io`), and returns `DecodeM1Plan::SplitHitMiss` (`miss_ids` holds the full `miss_dedup`
    ///   word slice!) so `[Shared Expert + All Hit Unique Experts]` executes on GPU in parallel with `miss_io`!
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_verify_dedup_pipelined(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        il: usize,
        i_dedup: usize,
        i_exp_ids: usize,
        i_exp_rw: usize,
        m: usize,
        k_exp: usize,
    ) -> Result<DecodeM1Plan> {
        use std::sync::atomic::Ordering;
        self.poll_mtl_flights(None)?;
        if il == 0 {
            self.pending_verify_m = m;
            for v in &mut self.pending_verify {
                v.clear();
            }
        }
        let max_uniq = m * k_exp;
        let entry_words = 2 + m;
        let dedup_words = 1 + max_uniq * entry_words;
        let mut dedup = vec![0u32; dedup_words];
        let read_bytes = ((dedup_words * 4) as u64).min(keep[i_dedup].size);
        let actual_words = (read_bytes / 4) as usize;
        dedup.truncate(actual_words);
        gpu.read_buf_at(&keep[i_dedup], 0, bytemuck::cast_slice_mut(&mut dedup))?;

        let n_uniq = (dedup[0] as usize).min((actual_words.saturating_sub(1)) / entry_words);
        let grp = &self.layer_groups[il];
        let params_pinned = grp.params_pinned;
        let ne = grp.n_experts;

        let tot_sel = m * k_exp;
        let mut raw_ids = vec![0u32; tot_sel];
        let mut raw_rw = vec![0.0f32; tot_sel];
        gpu.read_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice_mut(&mut raw_ids))?;
        gpu.read_buf_at(&keep[i_exp_rw], 0, bytemuck::cast_slice_mut(&mut raw_rw))?;
        let mut per_tok = Vec::with_capacity(m);
        for ti in 0..m {
            let mut tv = Vec::with_capacity(k_exp);
            for j in 0..k_exp {
                let eid = (raw_ids[ti * k_exp + j].min(ne - 1)) as u16;
                tv.push((eid, raw_rw[ti * k_exp + j]));
            }
            per_tok.push(tv);
        }
        self.pending_verify[il] = per_tok;

        let ci = self.layer_to_class[il];
        let mut req: Vec<(u16, f32)> = Vec::with_capacity(n_uniq);
        for u in 0..n_uniq {
            let eid = (dedup[1 + u * entry_words].min(ne - 1)) as u16;
            req.push((eid, 0.25));
        }

        let kib = ((grp.bundle_stride >> 10) as u32).max(1);
        let pin_gen = self.pools[ci].pool.advance_generation();
        let file_off = grp.file_off;
        let stride = grp.bundle_stride;
        let disk_order = &grp.disk_order;
        let states_guard = std::sync::Arc::clone(&self.pools[ci].slot_states);
        let resolved = self.pools[ci].pool.resolve_layer_guarded(
            il as u32,
            &req,
            kib,
            pin_gen,
            false,
            |e| file_off + (disk_order[e as usize] as u64) * stride,
            |sid| {
                let st = states_guard[sid as usize].load(Ordering::Acquire);
                st == SLOT_EMPTY || st == SLOT_ALL_READY
            },
        )?;
        if !resolved.misses.is_empty() {
            self.enqueue_slot_misses_pipelined(keep, ci, &resolved.misses, true, false)?;
        }

        let write_words = 1 + n_uniq * entry_words;
        let mut hit_dedup = dedup[..write_words].to_vec();
        let mut miss_dedup = dedup[..write_words].to_vec();
        let mut pending_slots: Vec<u32> = Vec::new();
        let mut has_any_hit = false;
        for u in 0..n_uniq {
            let sid = resolved.slot_ids[u];
            let packed = Self::pack_shader_id(params_pinned, sid, req[u].0);
            if self.pools[ci].slot_states[sid as usize].load(Ordering::Acquire) >= SLOT_ALL_READY {
                hit_dedup[1 + u * entry_words] = packed;
                miss_dedup[1 + u * entry_words] = 0xFFFF_FFFF;
                has_any_hit = true;
            } else {
                hit_dedup[1 + u * entry_words] = 0xFFFF_FFFF;
                miss_dedup[1 + u * entry_words] = packed;
                if !pending_slots.contains(&sid) {
                    pending_slots.push(sid);
                }
            }
        }
        gpu.write_buf_at(&keep[i_dedup], 0, bytemuck::cast_slice(&hit_dedup))?;
        if pending_slots.is_empty() {
            return Ok(DecodeM1Plan::AllHit { pin_gen });
        }
        Ok(DecodeM1Plan::SplitHitMiss {
            class_idx: ci,
            has_any_hit,
            miss_ids: miss_dedup,
            pending_slots,
            pin_gen,
        })
    }

    /// Resolve an `M > 1` deduplicated verify layer (`i_dedup`, `i_exp_ids`, `i_exp_rw`).
    /// Stashes per-token routing choices so `commit_verified_tokens(n_kept)` records ONLY accepted tokens!
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_verify_dedup(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        il: usize,
        i_dedup: usize,
        i_exp_ids: usize,
        i_exp_rw: usize,
        m: usize,
        k_exp: usize,
    ) -> Result<()> {
        if il == 0 {
            self.wait_all_inflight()?;
            self.pending_verify_m = m;
            for v in &mut self.pending_verify {
                v.clear();
            }
        }
        let max_uniq = m * k_exp;
        let entry_words = 2 + m;
        let dedup_words = 1 + max_uniq * entry_words;
        let mut dedup = vec![0u32; dedup_words];
        let read_bytes = ((dedup_words * 4) as u64).min(keep[i_dedup].size);
        let actual_words = (read_bytes / 4) as usize;
        dedup.truncate(actual_words);
        gpu.read_buf_at(&keep[i_dedup], 0, bytemuck::cast_slice_mut(&mut dedup))?;

        let n_uniq = (dedup[0] as usize).min((actual_words.saturating_sub(1)) / entry_words);
        let grp = &self.layer_groups[il];
        let params_pinned = grp.params_pinned;
        let ne = grp.n_experts;

        // Also read raw `[m * k_exp]` ids + weights to stash per-token stats for later `commit_verified_tokens`.
        let tot_sel = m * k_exp;
        let mut raw_ids = vec![0u32; tot_sel];
        let mut raw_rw = vec![0.0f32; tot_sel];
        gpu.read_buf_at(&keep[i_exp_ids], 0, bytemuck::cast_slice_mut(&mut raw_ids))?;
        gpu.read_buf_at(&keep[i_exp_rw], 0, bytemuck::cast_slice_mut(&mut raw_rw))?;
        let mut per_tok = Vec::with_capacity(m);
        for ti in 0..m {
            let mut tv = Vec::with_capacity(k_exp);
            for j in 0..k_exp {
                let eid = (raw_ids[ti * k_exp + j].min(ne - 1)) as u16;
                tv.push((eid, raw_rw[ti * k_exp + j]));
            }
            per_tok.push(tv);
        }
        self.pending_verify[il] = per_tok;

        let mut req: Vec<(u16, f32)> = Vec::with_capacity(n_uniq);
        for u in 0..n_uniq {
            let eid = (dedup[1 + u * entry_words].min(ne - 1)) as u16;
            req.push((eid, 0.25));
        }

        let ci = self.layer_to_class[il];
        let kib = ((grp.bundle_stride >> 10) as u32).max(1);
        let pin_gen = self.pools[ci].pool.advance_generation();
        let file_off = grp.file_off;
        let stride = grp.bundle_stride;
        let disk_order = &grp.disk_order;
        let resolved = self.pools[ci].pool.resolve_layer(
            il as u32,
            &req,
            kib,
            pin_gen,
            false,
            |e| file_off + (disk_order[e as usize] as u64) * stride,
        )?;
        self.execute_pool_misses(keep, ci, &resolved.misses, true)?;

        for u in 0..n_uniq {
            dedup[1 + u * entry_words] = Self::pack_shader_id(params_pinned, resolved.slot_ids[u], req[u].0);
        }
        let write_words = 1 + n_uniq * entry_words;
        gpu.write_buf_at(&keep[i_dedup], 0, bytemuck::cast_slice(&dedup[..write_words]))?;
        Ok(())
    }

    /// Commit ONLY the `0..n_kept` accepted tokens from the most recent `M > 1` verification step into `MoeProfile`.
    pub fn commit_verified_tokens(&mut self, n_kept: usize) {
        if self.pending_verify_m == 0 || n_kept == 0 {
            self.pending_verify_m = 0;
            return;
        }
        let eff_kept = n_kept.min(self.pending_verify_m);
        for ti in 0..eff_kept {
            let mut prev: Option<(u32, Vec<u16>)> = None;
            for il in 0..self.layer_groups.len() {
                if let Some(tok_req) = self.pending_verify.get(il).and_then(|v| v.get(ti)) {
                    let prev_ref = prev.as_ref().map(|(pl, v)| (*pl, v.as_slice()));
                    self.profile.record_decode_layer(il as u32, tok_req, prev_ref);
                    prev = Some((il as u32, tok_req.iter().map(|&(e, _)| e).collect()));
                }
            }
        }
        self.profile.finish_decode_step(eff_kept as u32);
        self.pending_verify_m = 0;
        if let Some(ref p) = self.profile_path {
            self.profile.maybe_checkpoint_background(p);
        }
    }

    /// Overlapped prefill / `eval_logits_batch` layer executor:
    /// 1. Dispatches all resident `SlotPool` hit tiles immediately on the GPU (`t = 0.00 ms`, zero wait!)
    /// 2. Simultaneously streams ONLY the missing experts (sorted by LBA) in `2 x 32 MiB` `ping`/`pong`
    ///    micro-batches so GPU CoopMat GEMMs and NVMe DMA run continuously in parallel without evicting
    ///    a single warm decode expert from `SlotPool`!
    pub fn run_prefill_layer_pipelined<F>(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        ttab_buf: &Buf,
        il: usize,
        n_tokens: usize,
        mut launch_moe_mm_async: F,
    ) -> Result<f64>
    where
        F: FnMut(&Gpu, PrefillMoeSource, u32) -> Result<vk::GpuCmdTicket>,
    {
        self.wait_all_inflight()?;
        self.drain_stage_inflight();

        let mut hdr = [0u32; 1];
        gpu.read_buf_at(ttab_buf, 0, bytemuck::cast_slice_mut(&mut hdr))?;
        let n_tiles = hdr[0] as usize;
        if n_tiles == 0 {
            return Ok(0.0);
        }
        let words = 1 + 3 * n_tiles;
        ensure!((words * 4) as u64 <= ttab_buf.size, "prefill ttab n_tiles={n_tiles} overflows buffer");
        let mut ttab = vec![0u32; words];
        gpu.read_buf_at(ttab_buf, 0, bytemuck::cast_slice_mut(&mut ttab))?;

        let grp = &self.layer_groups[il];
        let params_pinned = grp.params_pinned;
        let ne = grp.n_experts;
        let ci = self.layer_to_class[il];

        let mut uniq_eids: Vec<u16> = Vec::with_capacity(n_tiles.min(ne as usize));
        let mut tok_cnt = vec![0u32; ne as usize];
        for t in 0..n_tiles {
            let eid = (ttab[1 + 3 * t].min(ne - 1)) as u16;
            if tok_cnt[eid as usize] == 0 {
                uniq_eids.push(eid);
            }
            tok_cnt[eid as usize] += ttab[1 + 3 * t + 2];
        }
        self.profile.record_prefill_layer(il as u32, &uniq_eids);
        if il + 1 == self.layer_groups.len() {
            self.profile.finish_prefill_chunk(n_tokens as u32);
        }

        // Partition unique active experts into resident `SlotPool` hits vs SSD misses!
        let mut hit_slot_map = vec![u32::MAX; ne as usize];
        let mut miss_eids: Vec<u16> = Vec::new();
        for &eid in &uniq_eids {
            if let Some(slot_id) = self.pools[ci].pool.lookup_only(il as u32, eid) {
                hit_slot_map[eid as usize] = slot_id;
            } else {
                miss_eids.push(eid);
            }
        }

        let force_stage = std::env::var("LUNATIC_MOE_FORCE_FULL_PF").ok().as_deref() == Some("1");
        let pool_free_slots = (self.pools[ci].pool.total_slots() as usize)
            .saturating_sub(self.pools[ci].pool.resident_count());

        // Fast direct-into-SlotPool path ONLY when 0 misses or cold pool still has free empty slots
        // (so even `n_tokens = 8..16` bursts use overlapped `hit_ttab || ping/pong` when `SlotPool` is full!).
        if !force_stage && (miss_eids.is_empty() || miss_eids.len() <= pool_free_slots) {
            let req: Vec<(u16, f32)> = uniq_eids.iter().map(|&e| (e, 0.125)).collect();
            let kib = ((grp.bundle_stride >> 10) as u32).max(1);
            let pin_gen = self.pools[ci].pool.advance_generation();
            let file_off = grp.file_off;
            let stride = grp.bundle_stride;
            let disk_order = &grp.disk_order;
            let resolved = self.pools[ci].pool.resolve_layer(
                il as u32,
                &req,
                kib,
                pin_gen,
                n_tokens > 16,
                |e| file_off + (disk_order[e as usize] as u64) * stride,
            )?;
            self.execute_pool_misses(keep, ci, &resolved.misses, true)?;
            let mut eid_to_slot = vec![0u32; ne as usize];
            for (idx, &e) in uniq_eids.iter().enumerate() {
                eid_to_slot[e as usize] = resolved.slot_ids[idx];
            }
            for t in 0..n_tiles {
                let eid = (ttab[1 + 3 * t].min(ne - 1)) as u16;
                ttab[1 + 3 * t] = Self::pack_shader_id(params_pinned, eid_to_slot[eid as usize], eid);
            }
            gpu.write_buf_at(ttab_buf, 0, bytemuck::cast_slice(&ttab))?;
            let tk = launch_moe_mm_async(gpu, PrefillMoeSource::SlotPool, n_tiles as u32)?;
            return gpu.wait_cmd(tk);
        }

        // Small burst verify (`n_tokens <= 16`, e.g. `BurstEdit`!):
        // Overlap GPU execution of resident `SlotPool` hit tiles with SSD DMA directly into newly allocated
        // `SlotPool` slots so repeated code/edit tokens stay cached in RAM across subsequent bursts!
        if !force_stage && n_tokens <= 16 && uniq_eids.len() <= self.pools[ci].pool.total_slots() as usize {
            let req: Vec<(u16, f32)> = uniq_eids.iter().map(|&e| (e, 0.25)).collect();
            let kib = ((grp.bundle_stride >> 10) as u32).max(1);
            let pin_gen = self.pools[ci].pool.advance_generation();
            let file_off = grp.file_off;
            let stride = grp.bundle_stride;
            let disk_order = &grp.disk_order;
            let resolved = self.pools[ci].pool.resolve_layer(
                il as u32,
                &req,
                kib,
                pin_gen,
                false,
                |e| file_off + (disk_order[e as usize] as u64) * stride,
            )?;
            let miss_io = self.submit_pool_misses_async(keep, ci, &resolved.misses, true)?;
            let mut eid_to_slot = vec![0u32; ne as usize];
            for (idx, &e) in uniq_eids.iter().enumerate() {
                eid_to_slot[e as usize] = resolved.slot_ids[idx];
            }
            let mut hit_ttab = Vec::with_capacity(words);
            let mut miss_ttab = Vec::with_capacity(words);
            hit_ttab.push(0u32);
            miss_ttab.push(0u32);
            let mut n_h = 0u32;
            let mut n_m = 0u32;
            for t in 0..n_tiles {
                let eid = (ttab[1 + 3 * t].min(ne - 1)) as u16;
                let packed = Self::pack_shader_id(params_pinned, eid_to_slot[eid as usize], eid);
                if hit_slot_map[eid as usize] != u32::MAX {
                    hit_ttab.push(packed);
                    hit_ttab.push(ttab[1 + 3 * t + 1]);
                    hit_ttab.push(ttab[1 + 3 * t + 2]);
                    n_h += 1;
                } else {
                    miss_ttab.push(packed);
                    miss_ttab.push(ttab[1 + 3 * t + 1]);
                    miss_ttab.push(ttab[1 + 3 * t + 2]);
                    n_m += 1;
                }
            }
            let mut secs = 0.0f64;
            let hit_tk = if n_h > 0 {
                hit_ttab[0] = n_h;
                gpu.write_buf_at(ttab_buf, 0, bytemuck::cast_slice(&hit_ttab))?;
                Some(launch_moe_mm_async(gpu, PrefillMoeSource::SlotPool, n_h)?)
            } else {
                None
            };
            if let Some(tk) = hit_tk {
                secs += gpu.wait_cmd(tk)?;
            }
            self.wait_io_ticket(miss_io)?;
            if n_m > 0 {
                miss_ttab[0] = n_m;
                gpu.write_buf_at(ttab_buf, 0, bytemuck::cast_slice(&miss_ttab))?;
                let mtk = launch_moe_mm_async(gpu, PrefillMoeSource::SlotPool, n_m)?;
                secs += gpu.wait_cmd(mtk)?;
            }
            return Ok(secs);
        }

        // Overlapped Hit/Miss Micro-Stage Pipeline:
        // 1. Build `hit_ttab` for all resident experts and launch immediately on GPU (`t = 0.00 ms`)!
        self.full_layer_prefills += 1;
        let mut total_secs = 0.0f64;
        let mut prev_gpu_tk: Option<vk::GpuCmdTicket> = None;

        if !force_stage {
            let mut hit_ttab = Vec::with_capacity(words);
            hit_ttab.push(0u32);
            let mut n_hit_tiles = 0u32;
            for t in 0..n_tiles {
                let eid = (ttab[1 + 3 * t].min(ne - 1)) as u16;
                let slot_id = hit_slot_map[eid as usize];
                if slot_id != u32::MAX {
                    self.pools[ci].pool.stats.hits += 1;
                    hit_ttab.push(Self::pack_shader_id(params_pinned, slot_id, eid));
                    hit_ttab.push(ttab[1 + 3 * t + 1]);
                    hit_ttab.push(ttab[1 + 3 * t + 2]);
                    n_hit_tiles += 1;
                }
            }
            if n_hit_tiles > 0 {
                hit_ttab[0] = n_hit_tiles;
                gpu.write_buf_at(ttab_buf, 0, bytemuck::cast_slice(&hit_ttab))?;
                prev_gpu_tk = Some(launch_moe_mm_async(gpu, PrefillMoeSource::SlotPool, n_hit_tiles)?);
            }
        } else {
            // Forced staging test path: stream all `uniq_eids` through `ping`/`pong` micro-stages.
            miss_eids = uniq_eids;
        }

        if miss_eids.is_empty() {
            if let Some(tk) = prev_gpu_tk {
                total_secs += gpu.wait_cmd(tk)?;
            }
            return Ok(total_secs);
        }

        // Sort missing experts monotonically by disk LBA and stream in double-buffered `ping`/`pong` chunks!
        miss_eids.sort_unstable_by_key(|&e| self.layer_groups[il].disk_order[e as usize]);
        let hard_cap = self.stage_cap_slots.max(1);
        // Split short/medium prompt miss sets (`12 .. 3*hard_cap` experts, typical for 32..160-token chat turns)
        // into >= 3 ping/pong sub-chunks (>= 4 experts each so worker threads & LBA runs coalesce) so GPU `MoeMm`
        // overlaps with NVMe reads instead of waiting on a single monolithic chunk.
        let cap = if miss_eids.len() >= 12 && miss_eids.len() < hard_cap.saturating_mul(3) {
            miss_eids.len().div_ceil(3).max(4).min(hard_cap)
        } else {
            hard_cap
        };
        let chunks: Vec<&[u16]> = miss_eids.chunks(cap).collect();

        // Kick off Chunk 0 SSD read into `stage_buf[0]` (`ping`) IMMEDIATELY while GPU runs `hit_ttab`!
        let mut cur_io = Some(self.submit_stage_chunk_async(keep, il, 0, chunks[0])?);

        for (ci_chunk, &ch_eids) in chunks.iter().enumerate() {
            let stage_slot = ci_chunk % self.i_stage_bufs.len();
            if let Some(io_tk) = cur_io.take() {
                self.wait_io_ticket(io_tk)?;
            }
            // Immediately start streaming Chunk `ci_chunk + 1` into the alternate `pong` buffer
            // BEFORE waiting on GPU or launching Chunk `ci_chunk` so SSD never idles!
            if ci_chunk + 1 < chunks.len() {
                let next_slot = (ci_chunk + 1) % self.i_stage_bufs.len();
                cur_io = Some(self.submit_stage_chunk_async(keep, il, next_slot, chunks[ci_chunk + 1])?);
            }

            // Build `chunk_ttab` while previous GPU `MoeMm` finishes!
            let mut eid_to_stage = vec![u32::MAX; self.layer_groups[il].n_experts as usize];
            for (local_slot, &eid) in ch_eids.iter().enumerate() {
                eid_to_stage[eid as usize] = local_slot as u32;
            }
            let grp = &self.layer_groups[il];
            let ne = grp.n_experts;
            let mut chunk_ttab = Vec::with_capacity(1 + 3 * n_tiles);
            chunk_ttab.push(0u32);
            let mut n_ch_tiles = 0u32;
            for t in 0..n_tiles {
                let eid = (ttab[1 + 3 * t].min(ne - 1)) as u16;
                let st_slot = eid_to_stage[eid as usize];
                if st_slot != u32::MAX {
                    chunk_ttab.push(Self::pack_shader_id(params_pinned, st_slot, eid));
                    chunk_ttab.push(ttab[1 + 3 * t + 1]);
                    chunk_ttab.push(ttab[1 + 3 * t + 2]);
                    n_ch_tiles += 1;
                }
            }

            if let Some(tk) = prev_gpu_tk.take() {
                total_secs += gpu.wait_cmd(tk)?;
            }
            if n_ch_tiles > 0 {
                chunk_ttab[0] = n_ch_tiles;
                gpu.write_buf_at(ttab_buf, 0, bytemuck::cast_slice(&chunk_ttab))?;
                prev_gpu_tk = Some(launch_moe_mm_async(gpu, PrefillMoeSource::Stage(stage_slot), n_ch_tiles)?);
            }
        }

        if let Some(tk) = prev_gpu_tk {
            total_secs += gpu.wait_cmd(tk)?;
        }
        Ok(total_secs)
    }

    pub fn drain_stage_inflight(&mut self) {
        for slot in &mut self.stage_inflight {
            if let Some((_, tk)) = slot.take() {
                let _ = self.io.wait(tk);
            }
        }
    }

    pub fn flush_profile(&mut self) -> Result<bool> {
        let _ = self.wait_all_inflight();
        self.drain_stage_inflight();
        match self.profile_path.as_deref() {
            Some(p) => self.profile.save_sync(p).map_err(|e| anyhow!("{e:#}")),
            None => Ok(false),
        }
    }
}

impl Drop for ModelMoeStreamer {
    fn drop(&mut self) {
        let _ = self.flush_profile();
    }
}
