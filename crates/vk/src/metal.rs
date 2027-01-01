use anyhow::{bail, Result};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

#[repr(C)]
pub(crate) struct LmtlDevice {
    _priv: [u8; 0],
}
#[repr(C)]
pub(crate) struct LmtlBuf {
    _priv: [u8; 0],
}
#[repr(C)]
struct LmtlPipeline {
    _priv: [u8; 0],
}
#[repr(C)]
struct LmtlRecorded {
    _priv: [u8; 0],
}
#[repr(C)]
struct LmtlIoFile {
    _priv: [u8; 0],
}
#[repr(C)]
pub(crate) struct LmtlEvent {
    _priv: [u8; 0],
}

#[repr(C)]
struct LmtlIoReadOp {
    file_off: u64,
    dst_off: u64,
    byte_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LmtlDeviceInfo {
    name: [c_char; 128],
    apple_family: u32,
    has_metal4: u32,
    has_mpp_matmul: u32,
    has_nax: u32,
    has_bfloat: u32,
    max_threads_per_tg: u32,
    max_tg_mem_bytes: u32,
    msl_version: u32,
    recommended_ws: u64,
    total_ram: u64,
    max_buf_len: u64,
    page_size: u64,
}

const LMTL_OP_DISPATCH: u32 = 0;
const LMTL_OP_COPY: u32 = 1;
const LMTL_OP_FILL: u32 = 2;
const LMTL_OP_DISPATCH_INDIRECT: u32 = 3;
const LMTL_OP_SIGNAL_EVENT: u32 = 4;
const LMTL_OP_WAIT_EVENT: u32 = 5;

#[repr(C)]
struct LmtlOp {
    kind: u32,
    barrier_before: u32,
    pipe: *mut LmtlPipeline,
    bufs: *const *mut LmtlBuf,
    n_bufs: u32,
    push_ptr: *const u8,
    push_len: u32,
    push_slot: u32,
    gx: u32,
    gy: u32,
    gz: u32,
    lx: u32,
    src: *mut LmtlBuf,
    src_off: u64,
    dst: *mut LmtlBuf,
    dst_off: u64,
    size: u64,
    fill_val: u32,
    event: *mut LmtlEvent,
    event_val: u64,
}

unsafe extern "C" {
    fn lmtl_device_create(err_out: *mut c_char, err_cap: usize) -> *mut LmtlDevice;
    fn lmtl_device_create_streaming(cap: u64, err_out: *mut c_char, err_cap: usize) -> *mut LmtlDevice;
    fn lmtl_device_destroy(dev: *mut LmtlDevice);
    fn lmtl_device_get_info(dev: *mut LmtlDevice, out_info: *mut LmtlDeviceInfo);

    fn lmtl_buf_alloc(dev: *mut LmtlDevice, size: u64, err_out: *mut c_char, err_cap: usize) -> *mut LmtlBuf;
    fn lmtl_buf_import(
        dev: *mut LmtlDevice,
        host_ptr: *mut c_void,
        size: u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LmtlBuf;
    fn lmtl_buf_from_iosurface(
        dev: *mut LmtlDevice,
        iosurface_ref: *mut c_void,
        size: u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LmtlBuf;
    fn lmtl_buf_subview(parent: *mut LmtlBuf, offset: u64, size: u64) -> *mut LmtlBuf;
    fn lmtl_buf_destroy(dev: *mut LmtlDevice, buf: *mut LmtlBuf);
    fn lmtl_buf_host_ptr(buf: *mut LmtlBuf) -> *mut u8;
    fn lmtl_buf_gpu_addr(buf: *mut LmtlBuf) -> u64;
    fn lmtl_nonresident_import_bytes(dev: *mut LmtlDevice) -> u64;
    fn lmtl_buf_note_hotness(
        dev: *mut LmtlDevice,
        bufs: *const *mut LmtlBuf,
        deltas: *const u32,
        count: u32,
        decay_shift: u32,
    );

    fn lmtl_pipeline_create(
        dev: *mut LmtlDevice,
        msl_src: *const c_char,
        msl_len: usize,
        entry_name: *const c_char,
        spec_ids: *const u32,
        spec_vals: *const u32,
        n_specs: u32,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LmtlPipeline;
    #[allow(dead_code)]
    fn lmtl_pipeline_destroy(pipe: *mut LmtlPipeline);
    fn lmtl_pipeline_max_threads(pipe: *mut LmtlPipeline) -> u32;
    #[allow(dead_code)]
    fn lmtl_pipeline_simd_width(pipe: *mut LmtlPipeline) -> u32;

    fn lmtl_run_ops(
        dev: *mut LmtlDevice,
        ops: *const LmtlOp,
        n_ops: usize,
        iters: u32,
        out_mean_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_run_ops_async(
        dev: *mut LmtlDevice,
        ops: *const LmtlOp,
        n_ops: usize,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;

    fn lmtl_record_ops(
        dev: *mut LmtlDevice,
        ops: *const LmtlOp,
        n_ops: usize,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LmtlRecorded;
    fn lmtl_submit_streaming(
        dev: *mut LmtlDevice,
        recs: *const *mut LmtlRecorded,
        count: usize,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_recorded(
        dev: *mut LmtlDevice,
        rec: *mut LmtlRecorded,
        out_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_recorded_async(
        dev: *mut LmtlDevice,
        rec: *mut LmtlRecorded,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_recorded_pair(
        dev: *mut LmtlDevice,
        rec_a: *mut LmtlRecorded,
        rec_b: *mut LmtlRecorded,
        out_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_recorded_triple(
        dev: *mut LmtlDevice,
        rec_a: *mut LmtlRecorded,
        rec_b: *mut LmtlRecorded,
        rec_c: *mut LmtlRecorded,
        out_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_recorded_steps(rec: *mut LmtlRecorded) -> u32;
    fn lmtl_submit_runs(
        dev: *mut LmtlDevice,
        runs: *const LmtlRun,
        n_runs: usize,
        out_secs: *mut f64,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_runs_gated_start(
        dev: *mut LmtlDevice,
        pre_runs: *const LmtlRun,
        n_pre: usize,
        post_runs: *const LmtlRun,
        n_post: usize,
        out_gate_val: *mut u64,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_runs_gated_finish(
        dev: *mut LmtlDevice,
        gate_val: u64,
        ticket: u64,
        out_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_submit_runs_gated_signal(
        dev: *mut LmtlDevice,
        gate_val: u64,
    );
    fn lmtl_submit_recorded_pair_async(
        dev: *mut LmtlDevice,
        rec_a: *mut LmtlRecorded,
        rec_b: *mut LmtlRecorded,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_wait_cmd(
        dev: *mut LmtlDevice,
        ticket: u64,
        out_secs: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_settle_async(
        dev: *mut LmtlDevice,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_recorded_destroy(dev: *mut LmtlDevice, rec: *mut LmtlRecorded);

    fn lmtl_io_open(
        dev: *mut LmtlDevice,
        path: *const c_char,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LmtlIoFile;
    fn lmtl_io_submit(
        io: *mut LmtlIoFile,
        dst_buf: *mut LmtlBuf,
        ops: *const LmtlIoReadOp,
        n_ops: usize,
        out_ticket: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lmtl_io_is_ready(io: *mut LmtlIoFile, ticket: u64) -> i32;
    fn lmtl_io_wait(io: *mut LmtlIoFile, ticket: u64, err_out: *mut c_char, err_cap: usize) -> i32;
    fn lmtl_io_destroy(io: *mut LmtlIoFile);
}

fn err_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CoopMatCaps {
    pub supported: bool,
    pub f16_m: u32,
    pub f16_n: u32,
    pub f16_k: u32,
    pub i8_m: u32,
    pub i8_n: u32,
    pub i8_k: u32,
}

/// (source hash, source length, specialization, math mode): the runtime compiles in the mode `LUNATIC_MTL_MATH`
/// names when the pipeline is first built, so a cached pipeline must not be reused under another mode.
type PipeCacheKey = (u64, usize, Vec<(u32, u32)>, u8);

fn math_mode_tag() -> u8 {
    match std::env::var("LUNATIC_MTL_MATH").as_deref() {
        Ok("safe") => 1,
        Ok("relaxed") => 2,
        _ => 0,
    }
}

struct DevHandle {
    raw: *mut LmtlDevice,
    pipe_cache: Mutex<HashMap<PipeCacheKey, usize>>,
    region_cache: Mutex<Vec<std::sync::Weak<ImportedRegion>>>,
}
unsafe impl Send for DevHandle {}
unsafe impl Sync for DevHandle {}

impl Drop for DevHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lmtl_device_destroy(self.raw) };
        }
    }
}

static SHARED_METAL_DEV: Mutex<Option<(bool, std::sync::Weak<DevHandle>)>> = Mutex::new(None);

/// Cached whole-file zero-copy mmap parent buffer so thousands of `.qsc` tensors
/// share ONE `newBufferWithBytesNoCopy` kernel wiring entry via `lmtl_buf_subview`.
struct ImportedRegion {
    base: usize,
    aligned_len: u64,
    raw_buf: *mut LmtlBuf,
    dev: Arc<DevHandle>,
}
unsafe impl Send for ImportedRegion {}
unsafe impl Sync for ImportedRegion {}

impl Drop for ImportedRegion {
    fn drop(&mut self) {
        if !self.raw_buf.is_null() {
            unsafe { lmtl_buf_destroy(self.dev.raw, self.raw_buf) };
        }
    }
}

pub struct Gpu {
    dev: Arc<DevHandle>,
    info: LmtlDeviceInfo,
    pub subgroup: (u32, u32, u32),
    pub has_ssc: bool,
    pub required_subgroup_size: Option<u32>,
    pub compute_full_subgroups: bool,
    pub coop_mat_f16: bool,
    pub coop_mat_i8_rdna3: bool,
    pub coop_mat_i8_xmx: bool,
    pub atomic_f32_add: bool,
    pub max_mem_alloc_size: u64,
    pub coopmat: CoopMatCaps,
    pub coopmat_modes: Vec<String>,
    pub allocated: AtomicU64,
    residency_checked: AtomicU64,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// a dispatch or an offset device copy inside one submission
/// Borrowed handle to a Metal `MTLSharedEvent` owned by an `ane::AneHandoff`.
#[derive(Clone, Copy)]
pub struct SharedEventRef<'a> {
    pub(crate) raw: *mut LmtlEvent,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> SharedEventRef<'a> {
    pub(crate) fn from_raw(raw: *mut LmtlEvent) -> Self {
        Self {
            raw,
            _marker: std::marker::PhantomData,
        }
    }
}

pub enum Item<'a> {
    Dispatch(&'a Pipe, &'a [u8], u32),
    /// 2D compute dispatch (groups_x, groups_y, barrier_before)
    Dispatch2(&'a Pipe, &'a [u8], u32, u32, bool),
    /// 3D compute dispatch (groups_x, groups_y, groups_z, barrier_before)
    Dispatch3(&'a Pipe, &'a [u8], u32, u32, u32, bool),
    /// Indirect compute dispatch reading `(gx, gy, gz)` (`[u32; 3]`) from `(indirect_buf, byte_offset, barrier_before)`.
    DispatchIndirect(&'a Pipe, &'a [u8], &'a Buf, u64, bool),
    Copy(&'a Buf, u64, &'a Buf, u64, u64),
    Fill(&'a Buf, u64, u64, u32, bool),
    /// Signal a Metal shared event (e.g. to release a queued ANE evaluation).
    SignalEvent(SharedEventRef<'a>, u64),
    /// Wait on a Metal shared event (e.g. for an ANE evaluation to finish).
    WaitEvent(SharedEventRef<'a>, u64),
}

pub struct RecordedCmd {
    raw: *mut LmtlRecorded,
    dev: Arc<DevHandle>,
}

unsafe impl Send for RecordedCmd {}
unsafe impl Sync for RecordedCmd {}

impl Drop for RecordedCmd {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lmtl_recorded_destroy(self.dev.raw, self.raw) };
        }
    }
}

impl RecordedCmd {
    /// Steps recorded: one per item given to `record_items`.
    pub fn n_steps(&self) -> u32 {
        unsafe { lmtl_recorded_steps(self.raw) }
    }
}

#[repr(C)]
struct LmtlRun {
    rec: *mut LmtlRecorded,
    first: u32,
    count: u32,
    barrier: u32,
}

/// Steps `[first, first + count)` of a recording, for `Gpu::submit_runs`. `barrier` decides alone whether the first of
/// them waits for the runs before it, whatever was recorded; the others keep their recorded barriers.
#[derive(Clone, Copy)]
pub struct Run<'a> {
    pub cmd: &'a RecordedCmd,
    pub first: u32,
    pub count: u32,
    pub barrier: bool,
}

impl<'a> Run<'a> {
    /// The whole recording, after everything before it.
    pub fn whole(cmd: &'a RecordedCmd) -> Self {
        Self { cmd, first: 0, count: cmd.n_steps(), barrier: true }
    }
}

pub type RecordedChain = Vec<RecordedCmd>;

pub struct Buf {
    raw: *mut LmtlBuf,
    pub size: u64,
    pub ptr: *mut u8,
    pub host_visible: bool,
    gpu_addr: u64,
    dev: Arc<DevHandle>,
    _parent_region: Option<Arc<ImportedRegion>>,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Drop for Buf {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lmtl_buf_destroy(self.dev.raw, self.raw) };
        }
    }
}

impl Buf {
    pub fn raw_handle(&self) -> u64 {
        self.gpu_addr
    }

    /// # Safety
    /// caller must ensure no GPU work is in flight on this buffer
    pub unsafe fn as_slice_mut<'a>(&self, len: usize) -> &'a mut [u8] { unsafe {
        std::slice::from_raw_parts_mut(self.ptr, len)
    }}
}

pub struct Pipe {
    raw: *mut LmtlPipeline,
    slot_bufs: Vec<*mut LmtlBuf>,
    pub push_size: u32,
    push_slot: u32,
    pub local_size: u32,
    pub n_bufs: u32,
    pub binds: Vec<(u64, usize, u64)>,
    _dev: Arc<DevHandle>,
}

impl Pipe {
    /// Most threads per threadgroup the compiled pipeline can run. Metal decides that by its register use, and a
    /// dispatch that asks for more (`local_size`) gets this many without an error.
    pub fn max_threads(&self) -> u32 {
        unsafe { lmtl_pipeline_max_threads(self.raw) }
    }
}

unsafe impl Send for Pipe {}
unsafe impl Sync for Pipe {}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct ParsedLmtl<'a> {
    n_slots: usize,
    push_slot: u32,
    flags: u8,
    slot_to_vk: [u8; 30],
    msl_src: &'a [u8],
}

fn parse_lmtl(blob: &[u8]) -> Result<ParsedLmtl<'_>> {
    if blob.len() < 38 || &blob[0..4] != b"LMTL" {
        bail!("invalid Metal shader blob (missing LMTL header)");
    }
    let n_slots = (blob[4] as usize).min(30);
    let push_slot = blob[5] as u32;
    let flags = blob[6];
    let mut slot_to_vk = [0u8; 30];
    slot_to_vk.copy_from_slice(&blob[8..38]);
    Ok(ParsedLmtl {
        n_slots,
        push_slot,
        flags,
        slot_to_vk,
        msl_src: &blob[38..],
    })
}

impl Gpu {
    pub fn new() -> Result<Self> {
        if std::env::var("LUNATIC_FORCE_NO_GPU")
            .ok()
            .is_some_and(|s| !s.is_empty() && s != "0")
        {
            bail!("Metal device init failed: LUNATIC_FORCE_NO_GPU active");
        }
        let want_m4 = std::env::var("LUNATIC_METAL4").ok().as_deref() != Some("0");
        let dev = {
            let mut guard = SHARED_METAL_DEV.lock().unwrap();
            if let Some((cached_m4, ref weak)) = *guard {
                if cached_m4 == want_m4 {
                    match weak.upgrade() { Some(existing) => {
                        existing
                    } _ => {
                        let mut err = [0 as c_char; 1024];
                        let raw_dev = unsafe { lmtl_device_create(err.as_mut_ptr(), err.len()) };
                        if raw_dev.is_null() {
                            bail!("Metal device init failed: {}", err_from_buf(&err));
                        }
                        let created = Arc::new(DevHandle {
                            raw: raw_dev,
                            pipe_cache: Mutex::new(HashMap::new()),
                            region_cache: Mutex::new(Vec::new()),
                        });
                        *guard = Some((want_m4, Arc::downgrade(&created)));
                        created
                    }}
                } else {
                    let mut err = [0 as c_char; 1024];
                    let raw_dev = unsafe { lmtl_device_create(err.as_mut_ptr(), err.len()) };
                    if raw_dev.is_null() {
                        bail!("Metal device init failed: {}", err_from_buf(&err));
                    }
                    let created = Arc::new(DevHandle {
                        raw: raw_dev,
                        pipe_cache: Mutex::new(HashMap::new()),
                        region_cache: Mutex::new(Vec::new()),
                    });
                    *guard = Some((want_m4, Arc::downgrade(&created)));
                    created
                }
            } else {
                let mut err = [0 as c_char; 1024];
                let raw_dev = unsafe { lmtl_device_create(err.as_mut_ptr(), err.len()) };
                if raw_dev.is_null() {
                    bail!("Metal device init failed: {}", err_from_buf(&err));
                }
                let created = Arc::new(DevHandle {
                    raw: raw_dev,
                    pipe_cache: Mutex::new(HashMap::new()),
                    region_cache: Mutex::new(Vec::new()),
                });
                *guard = Some((want_m4, Arc::downgrade(&created)));
                created
            }
        };
        Self::from_device(dev)
    }

    /// Isolated Metal 3 queue: leave room outside the persistent residency
    /// set for transient setBuffer bindings without changing other engines.
    pub fn new_streaming(residency_cap: u64) -> Result<Self> {
        if residency_cap == 0 { bail!("streaming requires a nonzero residency cap"); }
        let mut err = [0 as c_char; 1024];
        let raw = unsafe { lmtl_device_create_streaming(residency_cap, err.as_mut_ptr(), err.len()) };
        if raw.is_null() { bail!("Metal streaming device init failed: {}", err_from_buf(&err)); }
        Self::from_device(Arc::new(DevHandle {
            raw,
            pipe_cache: Mutex::new(HashMap::new()),
            region_cache: Mutex::new(Vec::new()),
        }))
    }

    fn from_device(dev: Arc<DevHandle>) -> Result<Self> {
        let mut info: LmtlDeviceInfo = unsafe { std::mem::zeroed() };
        unsafe { lmtl_device_get_info(dev.raw, &mut info) };

        let mut coopmat_modes = Vec::new();
        if info.apple_family >= 7 {
            coopmat_modes.push("8x8x8 f16xf16+f32->f32 (simdgroup_matrix)".to_string());
        }
        if info.has_bfloat != 0 {
            coopmat_modes.push("8x8x8 bf16xbf16+f32->f32 (simdgroup_matrix)".to_string());
        }
        if info.has_nax != 0 {
            coopmat_modes.push("64x32xK f16/bf16/i8/fp8/fp4->f32 (Metal 4 MPP matmul2d NAX)".to_string());
        }

        // Enable Apple hardware matrix CoopMat (`simdgroup_matrix` on M1-M4 / `matmul2d` NAX on M5+)
        // by default (`LUNATIC_WMMA=0` opts out).
        let enable_wmma = std::env::var("LUNATIC_WMMA").ok().as_deref() != Some("0") && info.apple_family >= 7;
        let coopmat = if enable_wmma {
            CoopMatCaps {
                supported: true,
                f16_m: 8,
                f16_n: 16,
                f16_k: 16,
                i8_m: if info.has_nax != 0 { 32 } else { 0 },
                i8_n: if info.has_nax != 0 { 32 } else { 0 },
                i8_k: if info.has_nax != 0 { 32 } else { 0 },
            }
        } else {
            CoopMatCaps::default()
        };

        let atomic_f32_add = info.apple_family >= 9
            && std::env::var("LUNATIC_ATOMIC_F32").ok().as_deref() != Some("0");

        Ok(Self {
            dev,
            info,
            subgroup: (32, 32, 32),
            has_ssc: false,
            required_subgroup_size: Some(32),
            compute_full_subgroups: true,
            coop_mat_f16: enable_wmma,
            coop_mat_i8_rdna3: false,
            coop_mat_i8_xmx: false,
            atomic_f32_add,
            max_mem_alloc_size: info.max_buf_len,
            coopmat,
            coopmat_modes,
            allocated: AtomicU64::new(0),
            residency_checked: AtomicU64::new(0),
        })
    }

    pub fn device_name(&self) -> String {
        unsafe { CStr::from_ptr(self.info.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn has_metal4(&self) -> bool {
        self.info.has_metal4 != 0
    }

    pub fn has_mpp_matmul(&self) -> bool {
        self.info.has_mpp_matmul != 0
    }

    pub fn has_nax(&self) -> bool {
        self.info.has_nax != 0
    }

    /// Whether shaders can call `matmul2d`, on any Apple GPU: they compile as Metal 4 (macOS 26+ and its SDK). Shaders
    /// test `__METAL_VERSION__ >= 400` for this. `has_metal4` is about the command queue, so `LUNATIC_METAL4=0` clears
    /// that one only.
    pub fn has_matmul2d(&self) -> bool {
        self.info.msl_version >= 400
    }

    pub fn apple_family(&self) -> u32 {
        self.info.apple_family
    }

    pub fn info(&self) -> String {
        let mut s = String::new();
        s += &format!("device: {} (Apple{} family)\n", self.device_name(), self.info.apple_family);
        s += &format!(
            "backend: Metal {} (NAX={}, bfloat={})\n",
            if self.info.has_metal4 != 0 { "4 (MTL4CommandQueue + MTL4ArgumentTable + MTLResidencySet)" } else { "3 (Concurrent Compute)" },
            self.info.has_nax != 0,
            self.info.has_bfloat != 0
        );
        s += &format!(
            "subgroup: size=32 max_threads_per_tg={} shared={} KiB page={} KiB\n",
            self.info.max_threads_per_tg,
            self.info.max_tg_mem_bytes / 1024,
            self.info.page_size / 1024
        );
        s += &format!(
            "unified memory: recommended_ws={:.2} GiB, total_ram={:.2} GiB, max_buf={:.2} GiB\n",
            self.info.recommended_ws as f64 / (1u64 << 30) as f64,
            self.info.total_ram as f64 / (1u64 << 30) as f64,
            self.info.max_buf_len as f64 / (1u64 << 30) as f64
        );
        s += &format!("coopmat: {:?}\n", self.coopmat);
        for m in &self.coopmat_modes {
            s += &format!("  cm: {m}\n");
        }
        s
    }

    pub fn device_local_heap_bytes(&self) -> u64 {
        self.info.recommended_ws
    }

    pub fn total_heap_bytes(&self) -> u64 {
        self.info.total_ram
    }

    pub fn min_import_align(&self) -> u64 {
        self.info.page_size
    }

    pub fn alloc(&self, size: u64) -> Result<Buf> {
        self.allocated.fetch_add(size, Ordering::Relaxed);
        let mut err = [0 as c_char; 512];
        let raw = unsafe { lmtl_buf_alloc(self.dev.raw, size, err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            bail!("Metal alloc({size} B) failed: {}", err_from_buf(&err));
        }
        let ptr = unsafe { lmtl_buf_host_ptr(raw) };
        let gpu_addr = unsafe { lmtl_buf_gpu_addr(raw) };
        Ok(Buf {
            raw,
            size,
            ptr,
            host_visible: true,
            gpu_addr,
            dev: Arc::clone(&self.dev),
            _parent_region: None,
        })
    }

    /// Create a zero-copy byte-offset subview into an existing GPU `Buf` (`offset` should be 256-byte aligned).
    /// Does not duplicate memory or register separate `MTLResidencySet` allocations; caller keeps `parent` alive.
    pub fn subview(&self, parent: &Buf, offset: u64, size: u64) -> Result<Buf> {
        if offset.saturating_add(size) > parent.size {
            bail!("Metal subview(off={offset}, size={size}) exceeds parent size {}", parent.size);
        }
        let sub_raw = unsafe { lmtl_buf_subview(parent.raw, offset, size) };
        if sub_raw.is_null() {
            bail!("lmtl_buf_subview(off={offset}, size={size}) failed");
        }
        let ptr = unsafe { lmtl_buf_host_ptr(sub_raw) };
        let gpu_addr = unsafe { lmtl_buf_gpu_addr(sub_raw) };
        Ok(Buf {
            raw: sub_raw,
            size,
            ptr,
            host_visible: parent.host_visible,
            gpu_addr,
            dev: Arc::clone(&self.dev),
            _parent_region: parent._parent_region.clone(),
        })
    }

    /// Open a direct NVMe -> wired `MTLBuffer` streaming handle combining:
    /// - Uncached `F_NOCACHE` + `F_RDAHEAD=0` `pread` for single high-priority misses (`~45 us`, 0 UBC pages), and
    /// - Hardware ANS `MTLIOCommandQueue` + `MTLSharedEvent` DMA for multi-bundle batches & async lookahead prefetches.
    pub fn open_expert_io(&self, path: &std::path::Path) -> Result<GpuExpertIo> {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::io::AsRawFd;

        let file = std::fs::File::open(path)
            .map_err(|e| anyhow::anyhow!("cannot open MoE bundle file {}: {e}", path.display()))?;
        unsafe {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| anyhow::anyhow!("NUL byte in path {}", path.display()))?;
        let mut err = [0 as c_char; 512];
        let raw_io = unsafe { lmtl_io_open(self.dev.raw, c_path.as_ptr(), err.as_mut_ptr(), err.len()) };
        let mtl_io = if raw_io.is_null() { None } else { Some(raw_io) };
        Ok(GpuExpertIo {
            file,
            mtl_io,
            _dev: Arc::clone(&self.dev),
        })
    }

    /// Zero-copy page-aligned host-memory import (`newBufferWithBytesNoCopy`).
    pub fn import(&self, ptr: *const u8, len: u64) -> Result<Buf> {
        let mut err = [0 as c_char; 512];
        let raw = unsafe {
            lmtl_buf_import(self.dev.raw, ptr as *mut c_void, len, err.as_mut_ptr(), err.len())
        };
        if raw.is_null() {
            bail!("Metal zero-copy import failed: {}", err_from_buf(&err));
        }
        self.allocated.fetch_add(len, Ordering::Relaxed);
        let host_ptr = unsafe { lmtl_buf_host_ptr(raw) };
        let gpu_addr = unsafe { lmtl_buf_gpu_addr(raw) };
        Ok(Buf {
            raw,
            size: len,
            ptr: host_ptr,
            host_visible: true,
            gpu_addr,
            dev: Arc::clone(&self.dev),
            _parent_region: None,
        })
    }

    /// Zero-copy sub-buffer view over a `MAP_SHARED` `.qsc` sidecar mmap!
    /// Imports page-aligned windows (`<= 4 GiB`, always within `[device maxBufferLength]` even for
    /// 15–40+ GiB sidecars on 16 GB Macs!) into Metal's `MTLResidencySet` and returns a lightweight
    /// `(MTLBuffer, offset, gpuAddress + offset)` subview with zero bytes copied.
    pub fn import_from_mmap(&self, mmap_bytes: &[u8], sub_off: u64, sub_len: u64) -> Result<Buf> {
        if sub_len == 0 || (sub_off + sub_len) > mmap_bytes.len() as u64 {
            bail!("invalid subview range {sub_off}..+ {sub_len} in {} B mmap", mmap_bytes.len());
        }
        let ps = self.info.page_size;
        let mmap_base = mmap_bytes.as_ptr() as usize;
        if (mmap_base as u64 & (ps - 1)) != 0 {
            bail!("mmap base is not page-aligned");
        }
        // POSIX mmap maps whole hardware pages through the end of the file's final page.
        // Near the working-set limit use exact page spans. A tensor crossing a fixed
        // window otherwise gets counted twice (its own span plus adjacent windows),
        // which can push an otherwise fitting MoE model out of Metal residency.
        let total_aligned_len = (mmap_bytes.len() as u64).next_multiple_of(ps);
        if total_aligned_len < (4u64 << 20)
            && std::env::var("LUNATIC_FORCE_NOCOPY").ok().as_deref() != Some("1")
        {
            let b = self.alloc(sub_len)?;
            let s = sub_off as usize;
            let e = (s + sub_len as usize).min(mmap_bytes.len());
            if e > s {
                self.write_buf(&b, &mmap_bytes[s..e])?;
            }
            return Ok(b);
        }
        let max_buf_aligned = (self.info.max_buf_len.max(ps)) & !(ps - 1);
        let ws_thresh = (self.info.recommended_ws / 4).saturating_mul(3);
        let win_target = if total_aligned_len > self.info.recommended_ws {
            // Preserve hotness-based windowing for oversubscribed models.
            256u64 << 20
        } else if ws_thresh > 0 && total_aligned_len > ws_thresh {
            ps
        } else {
            4u64 << 30
        };
        let grid_win = win_target.min(max_buf_aligned) & !(ps - 1);

        let (win_off, win_len) = if total_aligned_len <= grid_win {
            (0u64, total_aligned_len)
        } else {
            let sub_end = sub_off + sub_len;
            let first_chunk = sub_off / grid_win;
            let last_chunk = (sub_end - 1) / grid_win;
            if first_chunk == last_chunk {
                let wo = first_chunk * grid_win;
                let wl = grid_win.min(total_aligned_len - wo);
                (wo, wl)
            } else {
                // Tensor straddles a window boundary: map its exact page-aligned span.
                let wo = sub_off & !(ps - 1);
                let we = sub_end.next_multiple_of(ps).min(total_aligned_len);
                if we - wo > max_buf_aligned {
                    bail!("single tensor span ({} B) exceeds Metal maxBufferLength ({max_buf_aligned} B)", we - wo);
                }
                (wo, we - wo)
            }
        };

        let base = mmap_base + (win_off as usize);
        let aligned_len = win_len;
        let rel_off = sub_off - win_off;

        let region = {
            let mut cache = self.dev.region_cache.lock().unwrap();
            cache.retain(|w| w.strong_count() > 0);
            match cache
                .iter()
                .filter_map(|w| w.upgrade())
                .find(|r| r.base == base && r.aligned_len == aligned_len)
            { Some(existing) => {
                existing
            } _ => {
                let mut err = [0 as c_char; 512];
                let raw_parent = unsafe {
                    lmtl_buf_import(
                        self.dev.raw,
                        base as *mut c_void,
                        aligned_len,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                if raw_parent.is_null() {
                    bail!("Metal mmap region import failed: {}", err_from_buf(&err));
                }
                self.allocated.fetch_add(aligned_len, Ordering::Relaxed);
                let reg = Arc::new(ImportedRegion {
                    base,
                    aligned_len,
                    raw_buf: raw_parent,
                    dev: Arc::clone(&self.dev),
                });
                cache.push(Arc::downgrade(&reg));
                reg
            }}
        };
        let sub_raw = unsafe { lmtl_buf_subview(region.raw_buf, rel_off, sub_len) };
        if sub_raw.is_null() {
            bail!("lmtl_buf_subview failed");
        }
        let ptr = unsafe { lmtl_buf_host_ptr(sub_raw) };
        let gpu_addr = unsafe { lmtl_buf_gpu_addr(sub_raw) };
        Ok(Buf {
            raw: sub_raw,
            size: sub_len,
            ptr,
            host_visible: true,
            gpu_addr,
            dev: Arc::clone(&self.dev),
            _parent_region: Some(region),
        })
    }

    /// Import only the page-aligned span of one mmap range (not the whole shared window around it).
    pub fn import_from_mmap_span(&self, mmap_bytes: &[u8], sub_off: u64, sub_len: u64) -> Result<Buf> {
        if sub_len == 0 || sub_off.saturating_add(sub_len) > mmap_bytes.len() as u64 {
            return self.import_from_mmap(mmap_bytes, sub_off, sub_len);
        }
        let ps = self.min_import_align();
        let start = (sub_off & !(ps - 1)) as usize;
        let end = (sub_off + sub_len) as usize;
        self.import_from_mmap(&mmap_bytes[start..end], sub_off - start as u64, sub_len)
    }

    /// Check after allocating scratch: pinned allocations reduce the import budget.
    pub fn nonresident_import_bytes(&self) -> u64 {
        unsafe { lmtl_nonresident_import_bytes(self.dev.raw) }
    }

    /// Metal 4 accesses imported buffers by raw address, so a model whose
    /// weights do not fit in the residency working set silently reads zeros.
    pub fn ensure_imports_resident(&self, owner: &str) -> Result<()> {
        if !self.has_metal4() {
            return Ok(());
        }
        let used = self.allocated.load(std::sync::atomic::Ordering::Relaxed);
        if self.residency_checked.load(std::sync::atomic::Ordering::Relaxed) == used {
            return Ok(());
        }
        let missing = self.nonresident_import_bytes();
        if missing != 0 {
            bail!(
                "{owner}: {:.0} MiB of model weights are outside the Metal working set ({:.2} GiB available); refusing to run with silently unreadable weights. Reduce --ctx or --slots, choose a smaller quantization, or increase the wired memory limit.",
                missing as f64 / (1u64 << 20) as f64,
                self.device_local_heap_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
        self.residency_checked.store(used, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Feed `ds4`-style decayed routing/miss hotness updates to `MTLResidencySet` window pinning.
    pub fn note_buf_hotness(&self, touches: &[(&Buf, u32)], decay_shift: u32) {
        if touches.is_empty() && decay_shift == 0 {
            return;
        }
        let mut ptrs: Vec<*mut LmtlBuf> = Vec::with_capacity(touches.len());
        let mut deltas: Vec<u32> = Vec::with_capacity(touches.len());
        for &(b, d) in touches {
            ptrs.push(b.raw);
            deltas.push(d);
        }
        unsafe {
            lmtl_buf_note_hotness(
                self.dev.raw,
                ptrs.as_ptr(),
                deltas.as_ptr(),
                ptrs.len() as u32,
                decay_shift,
            );
        }
    }

    pub fn write_buf(&self, buf: &Buf, data: &[u8]) -> Result<()> {
        self.write_buf_at(buf, 0, data)
    }

    pub fn write_buf_at(&self, buf: &Buf, off: u64, data: &[u8]) -> Result<()> {
        assert!(off + data.len() as u64 <= buf.size);
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.add(off as usize), data.len());
            }
        }
        Ok(())
    }

    /// Populate `[off .. off + len)` directly in unified memory without an intermediate host `Vec` or `memcpy`.
    pub fn write_buf_with<F: FnOnce(&mut [u8])>(&self, buf: &Buf, off: u64, len: usize, f: F) -> Result<()> {
        self.try_write_buf_with(buf, off, len, |dst| {
            f(dst);
            Ok(())
        })
    }

    /// Fallible variant of [`Self::write_buf_with`] for direct zero-copy gathers into unified memory.
    pub fn try_write_buf_with<F: FnOnce(&mut [u8]) -> Result<()>>(
        &self,
        buf: &Buf,
        off: u64,
        len: usize,
        f: F,
    ) -> Result<()> {
        assert!(off + len as u64 <= buf.size);
        if len == 0 {
            return f(&mut []);
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.ptr.add(off as usize), len) };
        f(dst)
    }

    pub fn alloc_readback(&self, size: u64) -> Result<Buf> {
        self.alloc(size)
    }

    pub fn read_buf(&self, buf: &Buf, out: &mut [u8]) -> Result<()> {
        self.read_buf_at(buf, 0, out)
    }

    pub fn read_buf_at(&self, buf: &Buf, off: u64, out: &mut [u8]) -> Result<()> {
        assert!(off + out.len() as u64 <= buf.size);
        if !out.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(buf.ptr.add(off as usize), out.as_mut_ptr(), out.len());
            }
        }
        Ok(())
    }

    pub fn new_pipe(
        &self,
        spv: &[u8],
        bufs: &[&Buf],
        push_size: u32,
        local_size: u32,
        spec: &[(u32, u32)],
    ) -> Result<Pipe> {
        self.new_pipe_sg(spv, bufs, push_size, local_size, spec, None)
    }

    pub fn new_pipe_sg(
        &self,
        spv: &[u8],
        bufs: &[&Buf],
        push_size: u32,
        local_size: u32,
        spec: &[(u32, u32)],
        _req_sg_override: impl Into<Option<u32>>,
    ) -> Result<Pipe> {
        self.compile_pipe(parse_lmtl(spv)?, bufs, push_size, local_size, spec)
    }

    /// Native MSL with contiguous buffer indices and push constants after the last binding.
    pub fn native_pipe(&self, src: &str, bufs: &[&Buf], push_size: u32, local_size: u32) -> Result<Pipe> {
        if bufs.len() > 30 { bail!("too many Metal bindings"); }
        self.compile_pipe(ParsedLmtl {
            n_slots: bufs.len(), push_slot: bufs.len() as u32, flags: 0,
            slot_to_vk: std::array::from_fn(|i| i as u8), msl_src: src.as_bytes(),
        }, bufs, push_size, local_size, &[])
    }

    fn compile_pipe(&self, parsed: ParsedLmtl<'_>, bufs: &[&Buf], push_size: u32, local_size: u32, spec: &[(u32, u32)]) -> Result<Pipe> {
        let key: PipeCacheKey = (fnv64(parsed.msl_src), parsed.msl_src.len(), spec.to_vec(), math_mode_tag());
        let raw_pipe = {
            let mut cache = self.dev.pipe_cache.lock().unwrap();
            if let Some(&p_addr) = cache.get(&key) {
                p_addr as *mut LmtlPipeline
            } else {
                let spec_ids: Vec<u32> = spec.iter().map(|&(id, _)| id).collect();
                let spec_vals: Vec<u32> = spec.iter().map(|&(_, v)| v).collect();
                let entry = CString::new("main0").unwrap();
                let mut err = [0 as c_char; 2048];
                let compiled = unsafe {
                    lmtl_pipeline_create(
                        self.dev.raw,
                        parsed.msl_src.as_ptr() as *const c_char,
                        parsed.msl_src.len(),
                        entry.as_ptr(),
                        spec_ids.as_ptr(),
                        spec_vals.as_ptr(),
                        spec.len() as u32,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                if compiled.is_null() {
                    let preview = String::from_utf8_lossy(
                        &parsed.msl_src[..parsed.msl_src.len().min(400)],
                    );
                    bail!(
                        "Metal shader compile failed: {}\n--- shader preview ---\n{}",
                        err_from_buf(&err),
                        preview
                    );
                }
                cache.insert(key, compiled as usize);
                compiled
            }
        };

        let mut slot_bufs = Vec::with_capacity(parsed.n_slots);
        for slot in 0..parsed.n_slots {
            let vk_idx = parsed.slot_to_vk[slot] as usize;
            if vk_idx < bufs.len() {
                slot_bufs.push(bufs[vk_idx].raw);
            } else {
                slot_bufs.push(std::ptr::null_mut());
            }
        }

        // Flag bit 1: shaders ported from SIMD16 XMX where each 16-lane subgroup maps 1:1
        // to one 32-lane Apple `simdgroup` (doubles `local_size`, capped at 1024).
        let eff_local = if (parsed.flags & 2) != 0 {
            (local_size * 2).min(self.info.max_threads_per_tg)
        } else {
            local_size
        };

        Ok(Pipe {
            raw: raw_pipe,
            slot_bufs,
            push_size,
            push_slot: parsed.push_slot,
            local_size: eff_local,
            n_bufs: bufs.len() as u32,
            binds: bufs
                .iter()
                .map(|b| (b.gpu_addr, b.ptr as usize, b.size))
                .collect(),
            _dev: Arc::clone(&self.dev),
        })
    }

    pub(crate) fn raw_device(&self) -> *mut LmtlDevice {
        self.dev.raw
    }

    pub(crate) unsafe fn wrap_iosurface(&self, iosurface_ref: *mut c_void, size: u64) -> Result<Buf> {
        let mut err = [0 as c_char; 512];
        let raw = unsafe {
            lmtl_buf_from_iosurface(self.dev.raw, iosurface_ref, size, err.as_mut_ptr(), err.len())
        };
        if raw.is_null() {
            bail!("Metal wrap_iosurface failed: {}", err_from_buf(&err));
        }
        let ptr = unsafe { lmtl_buf_host_ptr(raw) };
        let gpu_addr = unsafe { lmtl_buf_gpu_addr(raw) };
        self.allocated.fetch_add(size, Ordering::Relaxed);
        Ok(Buf {
            raw,
            size,
            ptr,
            host_visible: true,
            gpu_addr,
            dev: Arc::clone(&self.dev),
            _parent_region: None,
        })
    }

    fn item_to_op(it: &Item<'_>, default_bar: bool) -> LmtlOp {
        match it {
            Item::Dispatch(pipe, push, gx) => LmtlOp {
                kind: LMTL_OP_DISPATCH,
                barrier_before: default_bar as u32,
                pipe: pipe.raw,
                bufs: pipe.slot_bufs.as_ptr(),
                n_bufs: pipe.slot_bufs.len() as u32,
                push_ptr: push.as_ptr(),
                push_len: push.len() as u32,
                push_slot: pipe.push_slot,
                gx: *gx,
                gy: 1,
                gz: 1,
                lx: pipe.local_size,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::Dispatch2(pipe, push, gx, gy, bar) => LmtlOp {
                kind: LMTL_OP_DISPATCH,
                barrier_before: *bar as u32,
                pipe: pipe.raw,
                bufs: pipe.slot_bufs.as_ptr(),
                n_bufs: pipe.slot_bufs.len() as u32,
                push_ptr: push.as_ptr(),
                push_len: push.len() as u32,
                push_slot: pipe.push_slot,
                gx: *gx,
                gy: *gy,
                gz: 1,
                lx: pipe.local_size,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::Dispatch3(pipe, push, gx, gy, gz, bar) => LmtlOp {
                kind: LMTL_OP_DISPATCH,
                barrier_before: *bar as u32,
                pipe: pipe.raw,
                bufs: pipe.slot_bufs.as_ptr(),
                n_bufs: pipe.slot_bufs.len() as u32,
                push_ptr: push.as_ptr(),
                push_len: push.len() as u32,
                push_slot: pipe.push_slot,
                gx: *gx,
                gy: *gy,
                gz: *gz,
                lx: pipe.local_size,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::DispatchIndirect(pipe, push, ind_buf, ind_off, bar) => LmtlOp {
                kind: LMTL_OP_DISPATCH_INDIRECT,
                barrier_before: *bar as u32,
                pipe: pipe.raw,
                bufs: pipe.slot_bufs.as_ptr(),
                n_bufs: pipe.slot_bufs.len() as u32,
                push_ptr: push.as_ptr(),
                push_len: push.len() as u32,
                push_slot: pipe.push_slot,
                gx: 1,
                gy: 1,
                gz: 1,
                lx: pipe.local_size,
                src: ind_buf.raw,
                src_off: *ind_off,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::Copy(src, src_off, dst, dst_off, size) => LmtlOp {
                kind: LMTL_OP_COPY,
                barrier_before: 1,
                pipe: std::ptr::null_mut(),
                bufs: std::ptr::null(),
                n_bufs: 0,
                push_ptr: std::ptr::null(),
                push_len: 0,
                push_slot: 0xFF,
                gx: 0,
                gy: 0,
                gz: 0,
                lx: 0,
                src: src.raw,
                src_off: *src_off,
                dst: dst.raw,
                dst_off: *dst_off,
                size: *size,
                fill_val: 0,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::Fill(dst, dst_off, size, val, bar) => LmtlOp {
                kind: LMTL_OP_FILL,
                barrier_before: *bar as u32,
                pipe: std::ptr::null_mut(),
                bufs: std::ptr::null(),
                n_bufs: 0,
                push_ptr: std::ptr::null(),
                push_len: 0,
                push_slot: 0xFF,
                gx: 0,
                gy: 0,
                gz: 0,
                lx: 0,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: dst.raw,
                dst_off: *dst_off,
                size: *size,
                fill_val: *val,
                event: std::ptr::null_mut(),
                event_val: 0,
            },
            Item::SignalEvent(ev, val) => LmtlOp {
                kind: LMTL_OP_SIGNAL_EVENT,
                barrier_before: 0,
                pipe: std::ptr::null_mut(),
                bufs: std::ptr::null(),
                n_bufs: 0,
                push_ptr: std::ptr::null(),
                push_len: 0,
                push_slot: 0xFF,
                gx: 0,
                gy: 0,
                gz: 0,
                lx: 0,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: ev.raw,
                event_val: *val,
            },
            Item::WaitEvent(ev, val) => LmtlOp {
                kind: LMTL_OP_WAIT_EVENT,
                barrier_before: 0,
                pipe: std::ptr::null_mut(),
                bufs: std::ptr::null(),
                n_bufs: 0,
                push_ptr: std::ptr::null(),
                push_len: 0,
                push_slot: 0xFF,
                gx: 0,
                gy: 0,
                gz: 0,
                lx: 0,
                src: std::ptr::null_mut(),
                src_off: 0,
                dst: std::ptr::null_mut(),
                dst_off: 0,
                size: 0,
                fill_val: 0,
                event: ev.raw,
                event_val: *val,
            },
        }
    }

    pub fn run_items(&self, items: &[Item], iters: u32) -> Result<f64> {
        self.ensure_imports_resident("Metal")?;
        let ops: Vec<LmtlOp> = items.iter().map(|it| Self::item_to_op(it, true)).collect();
        let mut mean_secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_run_ops(
                self.dev.raw,
                ops.as_ptr(),
                ops.len(),
                iters,
                &mut mean_secs,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("Metal run_items failed: {}", err_from_buf(&err));
        }
        Ok(mean_secs)
    }

    pub fn run_items_async(&self, items: &[Item]) -> Result<crate::GpuCmdTicket> {
        self.ensure_imports_resident("Metal")?;
        if items.is_empty() {
            return Ok(crate::GpuCmdTicket(0));
        }
        let ops: Vec<LmtlOp> = items.iter().map(|it| Self::item_to_op(it, true)).collect();
        let mut tk = 0u64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_run_ops_async(
                self.dev.raw,
                ops.as_ptr(),
                ops.len(),
                &mut tk,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("Metal run_items_async failed: {}", err_from_buf(&err));
        }
        Ok(crate::GpuCmdTicket(tk))
    }

    pub fn record_items(&self, items: &[Item]) -> Result<RecordedCmd> {
        let ops: Vec<LmtlOp> = items.iter().map(|it| Self::item_to_op(it, true)).collect();
        let mut err = [0 as c_char; 1024];
        let raw = unsafe {
            lmtl_record_ops(self.dev.raw, ops.as_ptr(), ops.len(), err.as_mut_ptr(), err.len())
        };
        if raw.is_null() {
            bail!("Metal record_items failed: {}", err_from_buf(&err));
        }
        Ok(RecordedCmd {
            raw,
            dev: Arc::clone(&self.dev),
        })
    }

    pub fn record_chain(&self, items: &[Item], batch: usize) -> Result<RecordedChain> {
        assert!(batch > 0);
        items.chunks(batch).map(|ch| self.record_items(ch)).collect()
    }

    pub fn submit_chain(&self, chain: &RecordedChain) -> Result<f64> {
        chain.iter().try_fold(0.0, |secs, cmd| Ok(secs + self.submit_recorded(cmd)?))
    }

    /// Submit a bounded Metal 3 chain and drain the queue before returning.
    pub fn submit_streaming(&self, commands: &[RecordedCmd]) -> Result<()> {
        if self.has_metal4() || commands.iter().any(|c| !Arc::ptr_eq(&self.dev, &c.dev)) {
            bail!("streaming requires a single Metal 3 device");
        }
        let raw: Vec<_> = commands.iter().map(|c| c.raw).collect();
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_streaming(self.dev.raw, raw.as_ptr(), raw.len(), err.as_mut_ptr(), err.len())
        };
        if rc != 0 { bail!("Metal streaming failed: {}", err_from_buf(&err)); }
        Ok(())
    }

    pub fn submit_recorded(&self, rec: &RecordedCmd) -> Result<f64> {
        self.ensure_imports_resident("Metal")?;
        let mut secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_recorded(self.dev.raw, rec.raw, &mut secs, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_recorded failed: {}", err_from_buf(&err));
        }
        Ok(secs)
    }

    pub fn submit_recorded_async(&self, rec: &RecordedCmd) -> Result<crate::GpuCmdTicket> {
        self.ensure_imports_resident("Metal")?;
        let mut tk = 0u64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_recorded_async(self.dev.raw, rec.raw, &mut tk, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_recorded_async failed: {}", err_from_buf(&err));
        }
        Ok(crate::GpuCmdTicket(tk))
    }

    /// Encode two disjoint pre-recorded command graphs into a single Metal command buffer / encoder
    /// and wait for completion (eliminating inter-graph command-buffer split and wait overhead).
    /// Encode up to three pre-recorded command graphs (e.g. `[ReplaySSM, df2_commit, df2_propose]`)
    /// into a single Metal command buffer / encoder with intra-encoder barriers and wait once.
    pub fn submit_recorded_triple(
        &self,
        rec_a: Option<&RecordedCmd>,
        rec_b: Option<&RecordedCmd>,
        rec_c: &RecordedCmd,
    ) -> Result<f64> {
        self.ensure_imports_resident("Metal")?;
        let mut secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let pa = rec_a.map_or(std::ptr::null_mut(), |r| r.raw);
        let pb = rec_b.map_or(std::ptr::null_mut(), |r| r.raw);
        let rc = unsafe {
            lmtl_submit_recorded_triple(self.dev.raw, pa, pb, rec_c.raw, &mut secs, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_recorded_triple failed: {}", err_from_buf(&err));
        }
        Ok(secs)
    }

    pub fn submit_recorded_pair(&self, rec_a: &RecordedCmd, rec_b: &RecordedCmd) -> Result<f64> {
        self.ensure_imports_resident("Metal")?;
        let mut secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_recorded_pair(self.dev.raw, rec_a.raw, rec_b.raw, &mut secs, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_recorded_pair failed: {}", err_from_buf(&err));
        }
        Ok(secs)
    }

    /// Encode two disjoint pre-recorded command graphs into a single Metal command buffer / encoder
    /// and return immediately without blocking the CPU thread.
    pub fn submit_recorded_pair_async(&self, rec_a: &RecordedCmd, rec_b: &RecordedCmd) -> Result<crate::GpuCmdTicket> {
        self.ensure_imports_resident("Metal")?;
        let mut tk = 0u64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_recorded_pair_async(self.dev.raw, rec_a.raw, rec_b.raw, &mut tk, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_recorded_pair_async failed: {}", err_from_buf(&err));
        }
        Ok(crate::GpuCmdTicket(tk))
    }

    fn submit_runs_impl(&self, runs: &[Run], ticket: Option<&mut u64>) -> Result<f64> {
        self.ensure_imports_resident("Metal")?;
        let raw: Vec<LmtlRun> = runs
            .iter()
            .map(|r| LmtlRun { rec: r.cmd.raw, first: r.first, count: r.count, barrier: r.barrier as u32 })
            .collect();
        let mut secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let tk = ticket.map_or(std::ptr::null_mut(), |t| t as *mut u64);
        let rc = unsafe {
            lmtl_submit_runs(self.dev.raw, raw.as_ptr(), raw.len(), &mut secs, tk, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal submit_runs failed: {}", err_from_buf(&err));
        }
        Ok(secs)
    }

    /// Encode runs of recorded steps, in order, into one command buffer and wait for it. Lets steps of several
    /// recordings run side by side (`barrier: false`) and share one recording between passes of different make-up.
    /// Never uses the recordings' indirect command buffers (`LUNATIC_ICB`).
    pub fn submit_runs(&self, runs: &[Run]) -> Result<f64> {
        self.submit_runs_impl(runs, None)
    }

    /// `submit_runs` without waiting.
    pub fn submit_runs_async(&self, runs: &[Run]) -> Result<crate::GpuCmdTicket> {
        let mut tk = 0u64;
        self.submit_runs_impl(runs, Some(&mut tk))?;
        Ok(crate::GpuCmdTicket(tk))
    }

    /// Submit `pre` immediately on the GPU queue, queue a shared-event wait followed by `post` back-to-back
    /// without draining the GPU between them, run `between` on the CPU while `pre` executes, signal the gate
    /// event (always, even if `between` fails or panics), and wait for `post` to complete.
    ///
    /// Eliminates the Metal 4 inter-submission GPU drain bubble when overlapping CPU I/O (such as `PleTable`
    /// NVMe `pread` gathers) with Layer-0 GPU execution.
    pub fn submit_runs_gated<F, E>(&self, pre: &[Run], post: &[Run], between: F) -> Result<f64>
    where
        F: FnOnce() -> std::result::Result<(), E>,
        E: Into<anyhow::Error>,
    {
        let has_pre = pre.iter().any(|r| r.count > 0);
        let has_post = post.iter().any(|r| r.count > 0);
        if !has_pre {
            between().map_err(Into::into)?;
            return self.submit_runs(post);
        }
        if !has_post {
            let secs = self.submit_runs(pre)?;
            between().map_err(Into::into)?;
            return Ok(secs);
        }
        self.ensure_imports_resident("Metal")?;
        let raw_pre: Vec<LmtlRun> = pre
            .iter()
            .map(|r| LmtlRun { rec: r.cmd.raw, first: r.first, count: r.count, barrier: r.barrier as u32 })
            .collect();
        let raw_post: Vec<LmtlRun> = post
            .iter()
            .map(|r| LmtlRun { rec: r.cmd.raw, first: r.first, count: r.count, barrier: r.barrier as u32 })
            .collect();
        let mut gate_val = 0u64;
        let mut tk = 0u64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_runs_gated_start(
                self.dev.raw,
                raw_pre.as_ptr(),
                raw_pre.len(),
                raw_post.as_ptr(),
                raw_post.len(),
                &mut gate_val,
                &mut tk,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("Metal submit_runs_gated_start failed: {}", err_from_buf(&err));
        }
        struct GateGuard<'a> {
            gpu: &'a Gpu,
            gate_val: u64,
            ticket: u64,
            finished: bool,
        }
        impl GateGuard<'_> {
            fn finish(&mut self) -> Result<f64> {
                if self.finished {
                    return Ok(0.0);
                }
                self.finished = true;
                let mut secs = 0.0f64;
                let mut err = [0 as c_char; 1024];
                let rc = unsafe {
                    lmtl_submit_runs_gated_finish(
                        self.gpu.dev.raw,
                        self.gate_val,
                        self.ticket,
                        &mut secs,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                if rc != 0 {
                    bail!("Metal submit_runs_gated_finish failed: {}", err_from_buf(&err));
                }
                Ok(secs)
            }
        }
        impl Drop for GateGuard<'_> {
            fn drop(&mut self) {
                let _ = self.finish();
            }
        }
        let mut guard = GateGuard { gpu: self, gate_val, ticket: tk, finished: false };
        let between_res = between();
        let wait_res = guard.finish();
        between_res.map_err(Into::into)?;
        wait_res
    }

    /// Like [`Self::submit_runs_gated`], but signals the gate after `between` completes and returns
    /// the in-flight [`crate::GpuCmdTicket`] without waiting for `post`, so a speculative `DecodeAhead`
    /// tail command buffer can be queued immediately on the next async ring slot before `wait_cmd`.
    pub fn submit_runs_gated_async<F, E>(
        &self,
        pre: &[Run],
        post: &[Run],
        between: F,
    ) -> Result<crate::GpuCmdTicket>
    where
        F: FnOnce() -> std::result::Result<(), E>,
        E: Into<anyhow::Error>,
    {
        let has_pre = pre.iter().any(|r| r.count > 0);
        let has_post = post.iter().any(|r| r.count > 0);
        if !has_pre {
            between().map_err(Into::into)?;
            return self.submit_runs_async(post);
        }
        if !has_post {
            let tk = self.submit_runs_async(pre)?;
            if let Err(e) = between() {
                let _ = self.wait_cmd(tk);
                return Err(e.into());
            }
            return Ok(tk);
        }
        self.ensure_imports_resident("Metal")?;
        let raw_pre: Vec<LmtlRun> = pre
            .iter()
            .map(|r| LmtlRun { rec: r.cmd.raw, first: r.first, count: r.count, barrier: r.barrier as u32 })
            .collect();
        let raw_post: Vec<LmtlRun> = post
            .iter()
            .map(|r| LmtlRun { rec: r.cmd.raw, first: r.first, count: r.count, barrier: r.barrier as u32 })
            .collect();
        let mut gate_val = 0u64;
        let mut tk = 0u64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_submit_runs_gated_start(
                self.dev.raw,
                raw_pre.as_ptr(),
                raw_pre.len(),
                raw_post.as_ptr(),
                raw_post.len(),
                &mut gate_val,
                &mut tk,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("Metal submit_runs_gated_start failed: {}", err_from_buf(&err));
        }
        struct AsyncGateGuard<'a> {
            gpu: &'a Gpu,
            gate_val: u64,
            ticket: u64,
            armed: bool,
        }
        impl Drop for AsyncGateGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut secs = 0.0f64;
                    let mut err = [0 as c_char; 1024];
                    unsafe {
                        lmtl_submit_runs_gated_finish(
                            self.gpu.dev.raw,
                            self.gate_val,
                            self.ticket,
                            &mut secs,
                            err.as_mut_ptr(),
                            err.len(),
                        );
                    }
                }
            }
        }
        let mut guard = AsyncGateGuard { gpu: self, gate_val, ticket: tk, armed: true };
        if let Err(e) = between() {
            drop(guard);
            return Err(e.into());
        }
        guard.armed = false;
        unsafe { lmtl_submit_runs_gated_signal(self.dev.raw, gate_val) };
        Ok(crate::GpuCmdTicket(tk))
    }

    pub fn wait_cmd(&self, ticket: crate::GpuCmdTicket) -> Result<f64> {
        if ticket.0 == 0 {
            return Ok(0.0);
        }
        let mut secs = 0.0f64;
        let mut err = [0 as c_char; 1024];
        let rc = unsafe {
            lmtl_wait_cmd(self.dev.raw, ticket.0, &mut secs, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal wait_cmd failed: {}", err_from_buf(&err));
        }
        Ok(secs)
    }

    /// Wait for all currently in-flight asynchronous Metal submissions to finish before mutating
    /// shared buffers or dropping speculative tail work.
    pub fn settle_async(&self) -> Result<()> {
        let mut err = [0 as c_char; 1024];
        let rc = unsafe { lmtl_settle_async(self.dev.raw, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            bail!("Metal settle_async failed: {}", err_from_buf(&err));
        }
        Ok(())
    }

    pub fn run_many(&self, items: &[(&Pipe, &[u8], u32)], iters: u32) -> Result<f64> {
        let wrapped: Vec<Item<'_>> = items
            .iter()
            .map(|&(p, push, gx)| Item::Dispatch(p, push, gx))
            .collect();
        self.run_items(&wrapped, iters)
    }

    pub fn copy(&self, src: &Buf, dst: &Buf, size: u64) -> Result<()> {
        let items = [Item::Copy(src, 0, dst, 0, size)];
        self.run_items(&items, 1)?;
        Ok(())
    }

    pub fn run(&self, pipe: &Pipe, push: &[u8], groups: u32, iters: u32) -> Result<f64> {
        let items = [Item::Dispatch(pipe, push, groups)];
        self.run_items(&items, iters)
    }
}

/// Dual-engine macOS NVMe -> wired `MTLBuffer` streamer (`F_NOCACHE` `pread` + `MTLIOCommandQueue` DMA).
pub struct GpuExpertIo {
    file: std::fs::File,
    mtl_io: Option<*mut LmtlIoFile>,
    _dev: Arc<DevHandle>,
}

unsafe impl Send for GpuExpertIo {}
unsafe impl Sync for GpuExpertIo {}

impl Drop for GpuExpertIo {
    fn drop(&mut self) {
        if let Some(raw) = self.mtl_io.take() {
            unsafe { lmtl_io_destroy(raw) };
        }
    }
}

impl GpuExpertIo {
    pub fn submit_reads(
        &self,
        dst: &Buf,
        ops: &[crate::LbaIoOp],
        high_priority: bool,
    ) -> Result<crate::GpuIoTicket> {
        use std::os::unix::fs::FileExt;

        if ops.is_empty() {
            return Ok(crate::GpuIoTicket(0));
        }
        // Fast path 1: single synchronous decode miss -> direct `F_NOCACHE` `pread` into wired `MTLBuffer` host_ptr
        // (`0` command-buffer setup latency, `0` XNU UBC cache pressure).
        if (ops.len() == 1 && high_priority) || self.mtl_io.is_none() {
            for op in ops {
                if op.byte_len == 0 {
                    continue;
                }
                if op.dst_off.saturating_add(op.byte_len as u64) > dst.size {
                    bail!("GpuExpertIo pread out of destination buffer bounds");
                }
                let dst_slice = unsafe {
                    std::slice::from_raw_parts_mut(dst.ptr.add(op.dst_off as usize), op.byte_len)
                };
                self.file.read_exact_at(dst_slice, op.file_off)?;
            }
            return Ok(crate::GpuIoTicket(0));
        }

        // Fast path 2: multi-bundle batch or async background lookahead -> hardware ANS `MTLIOCommandQueue` DMA!
        let raw_io = self.mtl_io.unwrap();
        let raw_ops: Vec<LmtlIoReadOp> = ops
            .iter()
            .map(|o| LmtlIoReadOp {
                file_off: o.file_off,
                dst_off: o.dst_off,
                byte_len: o.byte_len as u64,
            })
            .collect();
        let mut ticket = 0u64;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            lmtl_io_submit(
                raw_io,
                dst.raw,
                raw_ops.as_ptr(),
                raw_ops.len(),
                &mut ticket,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("MTLIOCommandQueue submit failed: {}", err_from_buf(&err));
        }
        Ok(crate::GpuIoTicket(ticket))
    }

    pub fn is_ready(&self, ticket: crate::GpuIoTicket) -> bool {
        if ticket.0 == 0 {
            return true;
        }
        match self.mtl_io {
            Some(raw_io) => unsafe { lmtl_io_is_ready(raw_io, ticket.0) != 0 },
            None => true,
        }
    }

    pub fn wait(&self, ticket: crate::GpuIoTicket) -> Result<()> {
        if ticket.0 == 0 {
            return Ok(());
        }
        if let Some(raw_io) = self.mtl_io {
            let mut err = [0 as c_char; 512];
            let rc = unsafe { lmtl_io_wait(raw_io, ticket.0, err.as_mut_ptr(), err.len()) };
            if rc != 0 {
                bail!("MTLIOCommandQueue wait failed: {}", err_from_buf(&err));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc, dealloc, Layout};

    struct Aligned {
        ptr: *mut u8,
        layout: Layout,
    }

    impl Aligned {
        fn new(size: usize, align: usize) -> Self {
            let layout = Layout::from_size_align(size, align).expect("valid alignment");
            let ptr = unsafe { alloc(layout) };
            assert!(!ptr.is_null());
            Self { ptr, layout }
        }
    }

    impl Drop for Aligned {
        fn drop(&mut self) {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }

    impl std::ops::Deref for Aligned {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
        }
    }

    impl std::ops::DerefMut for Aligned {
        fn deref_mut(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
        }
    }

    #[test]
    fn import_from_mmap_span_maps_only_page_span() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        let ps = gpu.min_import_align() as usize;
        assert!(ps.is_power_of_two());
        let off = ps - 7; // unaligned, and the request crosses the first page boundary
        // The >= 4 MiB span takes the zero-copy import path rather than the small-tensor copy path.
        let len = (4usize << 20) + 57;
        let mut mem = Aligned::new(len + off + 2 * ps, ps);
        for (i, b) in mem.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let before = gpu.allocated.load(Ordering::Relaxed);
        let buf = gpu.import_from_mmap_span(&mem, off as u64, len as u64)?;
        let after = gpu.allocated.load(Ordering::Relaxed);
        assert_eq!(buf.size, len as u64);
        let mut got = vec![0u8; len];
        gpu.read_buf(&buf, &mut got)?;
        assert_eq!(got, &mem[off..off + len]);
        let expected = (off + len).next_multiple_of(ps) - (off & !(ps - 1));
        assert_eq!(after - before, expected as u64);
        assert!(after - before < mem.len() as u64);
        assert!(gpu.import_from_mmap_span(&mem, mem.len() as u64 - 4, 16).is_err());
        Ok(())
    }
}
