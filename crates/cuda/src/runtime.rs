//! Lean CUDA driver, memory, stream, module, ELF cubin registry, and CUDA Graph wrappers.

use crate::params::KernelArgs;
use crate::{BUILD_SM, CUBIN_TABLES, CUBINS, CUBINS_EXTRA, EXTRA_SM};
use anyhow::{Result, anyhow, bail};
use cudarc::driver::sys;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

#[inline]
pub fn check(r: sys::CUresult, what: &str) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(anyhow!("{what}: {r:?}"))
    }
}

static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

pub fn init() -> Result<()> {
    let res = INIT.get_or_init(|| {
        if !unsafe { sys::is_culib_present() } {
            return Err("libcuda.so.1 not found".into());
        }
        check(unsafe { sys::cuInit(0) }, "cuInit").map_err(|e| e.to_string())
    });
    res.clone().map_err(|e| anyhow!("{e}"))
}

pub(crate) struct CtxGuard(());
impl CtxGuard {
    pub(crate) fn push(ctx: sys::CUcontext) -> Result<Self> {
        check(
            unsafe { sys::cuCtxPushCurrent_v2(ctx) },
            "cuCtxPushCurrent_v2",
        )?;
        Ok(Self(()))
    }
}
impl Drop for CtxGuard {
    fn drop(&mut self) {
        let mut popped: sys::CUcontext = std::ptr::null_mut();
        let _ = unsafe { sys::cuCtxPopCurrent_v2(&mut popped) };
    }
}

pub use crate::host::{Sm, available_host_memory, parse_unbounded_cgroup_v2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device {
    ordinal: usize,
    raw: sys::CUdevice,
}

impl Device {
    pub fn count() -> Result<usize> {
        init()?;
        let mut count = 0i32;
        check(
            unsafe { sys::cuDeviceGetCount(&mut count) },
            "cuDeviceGetCount",
        )?;
        Ok(count.max(0) as usize)
    }

    pub fn get(ordinal: usize) -> Result<Self> {
        let count = Self::count()?;
        if ordinal >= count {
            bail!("CUDA device ordinal {ordinal} out of range (count {count})");
        }
        let mut raw: sys::CUdevice = 0;
        check(
            unsafe { sys::cuDeviceGet(&mut raw, ordinal as i32) },
            "cuDeviceGet",
        )?;
        Ok(Self { ordinal, raw })
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub fn raw(&self) -> sys::CUdevice {
        self.raw
    }

    pub fn name(&self) -> Result<String> {
        let mut buf = [0 as std::ffi::c_char; 256];
        check(
            unsafe { sys::cuDeviceGetName(buf.as_mut_ptr(), 256, self.raw) },
            "cuDeviceGetName",
        )?;
        buf[255] = 0;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn pci_bus_id(&self) -> Result<String> {
        let mut buf = [0 as std::ffi::c_char; 64];
        check(
            unsafe { sys::cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as i32, self.raw) },
            "cuDeviceGetPCIBusId",
        )?;
        buf[buf.len() - 1] = 0;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    fn attr(&self, a: sys::CUdevice_attribute) -> Result<i32> {
        let mut v = 0i32;
        check(
            unsafe { sys::cuDeviceGetAttribute(&mut v, a, self.raw) },
            "cuDeviceGetAttribute",
        )?;
        Ok(v)
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        use sys::CUdevice_attribute::*;
        Ok((
            self.attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    pub fn sm(&self) -> Result<Sm> {
        Ok(Sm::from_cc(self.compute_capability()?))
    }

    pub fn sm_count(&self) -> Result<i32> {
        self.attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }

    pub fn is_integrated(&self) -> Result<bool> {
        Ok(self.attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)? != 0)
    }

    pub fn l2_cache_bytes(&self) -> Result<usize> {
        Ok(self
            .attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?
            .max(0) as usize)
    }

    /// Queries total device memory via `cuDeviceTotalMem_v2` without creating or retaining a CUDA context.
    pub fn total_mem(&self) -> Result<usize> {
        let mut bytes = 0usize;
        check(
            unsafe { sys::cuDeviceTotalMem_v2(&mut bytes, self.raw) },
            "cuDeviceTotalMem_v2",
        )?;
        Ok(bytes)
    }

    pub fn can_access_peer(&self, peer: &Device) -> Result<bool> {
        if self.raw == peer.raw {
            return Ok(true);
        }
        let mut can = 0i32;
        check(
            unsafe { sys::cuDeviceCanAccessPeer(&mut can, self.raw, peer.raw) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(can != 0)
    }

    /// Returns bidirectional P2P performance rank (`CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK`,
    /// lower = faster, e.g. NVLink < PCIe P2P) if direct peer access is supported in both directions.
    pub fn p2p_perf_rank(&self, peer: &Device) -> Option<i32> {
        if self.raw == peer.raw {
            return None;
        }
        if !self.can_access_peer(peer).ok()? || !peer.can_access_peer(self).ok()? {
            return None;
        }
        let mut r01 = 0i32;
        let mut r10 = 0i32;
        let ok01 = unsafe {
            sys::cuDeviceGetP2PAttribute(
                &mut r01,
                sys::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
                self.raw,
                peer.raw,
            )
        } == sys::CUresult::CUDA_SUCCESS;
        let ok10 = unsafe {
            sys::cuDeviceGetP2PAttribute(
                &mut r10,
                sys::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
                peer.raw,
                self.raw,
            )
        } == sys::CUresult::CUDA_SUCCESS;
        if ok01 && ok10 {
            Some(r01.max(r10))
        } else {
            None
        }
    }
}

struct CtxInner {
    raw: sys::CUcontext,
    dev: Device,
}
unsafe impl Send for CtxInner {}
unsafe impl Sync for CtxInner {}
impl Drop for CtxInner {
    fn drop(&mut self) {
        let _ = unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.dev.raw) };
    }
}

#[derive(Clone)]
pub struct Context {
    inner: Arc<CtxInner>,
}

impl Context {
    pub fn primary(dev: &Device) -> Result<Self> {
        let mut raw: sys::CUcontext = std::ptr::null_mut();
        check(
            unsafe { sys::cuDevicePrimaryCtxRetain(&mut raw, dev.raw) },
            "cuDevicePrimaryCtxRetain",
        )?;
        check(unsafe { sys::cuCtxSetCurrent(raw) }, "cuCtxSetCurrent")?;
        Ok(Self {
            inner: Arc::new(CtxInner { raw, dev: *dev }),
        })
    }

    pub fn bind(&self) -> Result<()> {
        check(
            unsafe { sys::cuCtxSetCurrent(self.inner.raw) },
            "cuCtxSetCurrent",
        )
    }

    pub fn raw(&self) -> sys::CUcontext {
        self.inner.raw
    }

    pub fn device(&self) -> Device {
        self.inner.dev
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let _g = CtxGuard::push(self.inner.raw)?;
        let (mut free, mut total) = (0usize, 0usize);
        check(
            unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free, total))
    }

    /// Available memory for context/slot admission before scratch reserve.
    /// On integrated GB10 (`Sm121a`), `cuMemGetInfo` tracks `MemFree` and omits reclaimable file cache;
    /// `integrated_host_memory()` bounds `MemAvailable` by cgroup v2 reclaimable headroom.
    pub fn memory_for_slots(&self) -> Result<usize> {
        let (free, total) = self.mem_info()?;
        let device = self.device();
        if matches!(device.sm(), Ok(Sm::Sm121a)) && matches!(device.is_integrated(), Ok(true)) {
            if let Some(available) = crate::host::integrated_host_memory() {
                return Ok(available.min(total));
            }
        }
        Ok(free)
    }

    /// Enables direct P2P BAR access from `self` into `peer` if supported by hardware/PCIe root complex.
    pub fn enable_peer_access(&self, peer: &Context) -> Result<bool> {
        if self.inner.raw == peer.inner.raw {
            return Ok(true);
        }
        if !self.inner.dev.can_access_peer(&peer.inner.dev)? {
            return Ok(false);
        }
        let _g = CtxGuard::push(self.inner.raw)?;
        let r = unsafe { sys::cuCtxEnablePeerAccess(peer.inner.raw, 0) };
        match r {
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                Ok(true)
            }
            sys::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED => Ok(false),
            other => {
                check(other, "cuCtxEnablePeerAccess")?;
                Ok(true)
            }
        }
    }
}

pub struct Stream {
    raw: sys::CUstream,
    ctx: Context,
    qsc_strip: std::sync::Mutex<Option<(u64, usize)>>,
}
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new(ctx: &Context, priority: i32) -> Result<Self> {
        let _g = CtxGuard::push(ctx.raw())?;
        let (mut least, mut greatest) = (0i32, 0i32);
        check(
            unsafe { sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest) },
            "cuCtxGetStreamPriorityRange",
        )?;
        let p = priority.clamp(greatest.min(least), least.max(greatest));
        let mut raw: sys::CUstream = std::ptr::null_mut();
        check(
            unsafe {
                sys::cuStreamCreateWithPriority(
                    &mut raw,
                    sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                    p,
                )
            },
            "cuStreamCreateWithPriority",
        )?;
        Ok(Self {
            raw,
            ctx: ctx.clone(),
            qsc_strip: std::sync::Mutex::new(None),
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuStreamSynchronize(self.raw) },
            "cuStreamSynchronize",
        )
    }

    pub fn context(&self) -> &Context {
        &self.ctx
    }

    pub fn raw(&self) -> sys::CUstream {
        self.raw
    }

    /// Returns a stream-private reusable device scratch buffer of at least `min_bytes` (for L2-resident
    /// strip dequant -> pure BF16 HMMA prefill). Lazily allocated once per stream and freed on Drop;
    /// stream-private so concurrent `stream` + `stream_aux` graphs never race on it.
    pub fn qsc_strip_buf(&self, min_bytes: usize) -> Result<u64> {
        let mut guard = self.qsc_strip.lock().unwrap();
        if let Some((ptr, cap)) = *guard {
            if cap >= min_bytes {
                return Ok(ptr);
            }
            let _g = CtxGuard::push(self.ctx.raw())?;
            let _ = unsafe { sys::cuStreamSynchronize(self.raw) };
            let _ = unsafe { sys::cuMemFree_v2(ptr) };
            *guard = None;
        }
        let alloc_bytes = min_bytes.max(10 * 1024 * 1024);
        let _g = CtxGuard::push(self.ctx.raw())?;
        let mut ptr: u64 = 0;
        check(
            unsafe { sys::cuMemAlloc_v2(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2(qsc_strip)",
        )?;
        *guard = Some((ptr, alloc_bytes));
        Ok(ptr)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
            if let Ok(mut guard) = self.qsc_strip.lock() {
                if let Some((ptr, _)) = guard.take() {
                    let _ = unsafe { sys::cuMemFree_v2(ptr) };
                }
            }
            let _ = unsafe { sys::cuStreamDestroy_v2(self.raw) };
        }
    }
}

pub fn memset_zero_async(ptr: u64, bytes: usize, stream: &Stream) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    check(
        unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, stream.raw()) },
        "cuMemsetD8Async",
    )
}

/// Async Device-to-Pinned-Host DMA copy using the hardware Copy Engine (`cuMemcpyDtoHAsync_v2`).
pub unsafe fn copy_dtoh_raw_async(
    dst_host: *mut u8,
    src_dev: u64,
    bytes: usize,
    stream: &Stream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    check(
        unsafe { sys::cuMemcpyDtoHAsync_v2(dst_host as *mut c_void, src_dev, bytes, stream.raw()) },
        "cuMemcpyDtoHAsync_v2",
    )
}

/// Async Pinned-Host-to-Device DMA copy using the hardware Copy Engine (`cuMemcpyHtoDAsync_v2`).
pub unsafe fn copy_htod_raw_async(
    dst_dev: u64,
    src_host: *const u8,
    bytes: usize,
    stream: &Stream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    check(
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst_dev, src_host as *const c_void, bytes, stream.raw())
        },
        "cuMemcpyHtoDAsync_v2",
    )
}

/// Async Peer-to-Peer Device DMA copy using the hardware Copy Engine (`cuMemcpyPeerAsync`, or
/// `cuMemcpyDtoDAsync_v2` when both contexts are identical for single-GPU simulated TP=2 tests).
pub unsafe fn copy_peer_raw_async(
    dst_dev: u64,
    dst_ctx_raw: usize,
    src_dev: u64,
    src_ctx_raw: usize,
    bytes: usize,
    stream: &Stream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    if dst_ctx_raw == src_ctx_raw {
        return check(
            unsafe { sys::cuMemcpyDtoDAsync_v2(dst_dev, src_dev, bytes, stream.raw()) },
            "cuMemcpyDtoDAsync_v2",
        );
    }
    check(
        unsafe {
            sys::cuMemcpyPeerAsync(
                dst_dev,
                dst_ctx_raw as sys::CUcontext,
                src_dev,
                src_ctx_raw as sys::CUcontext,
                bytes,
                stream.raw(),
            )
        },
        "cuMemcpyPeerAsync",
    )
}

pub struct DeviceBuffer {
    ptr: u64,
    len: usize,
    ctx: Context,
}
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(ctx: &Context, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                ctx: ctx.clone(),
            });
        }
        let _g = CtxGuard::push(ctx.raw())?;
        let mut ptr: sys::CUdeviceptr = 0;
        check(
            unsafe { sys::cuMemAlloc_v2(&mut ptr, bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self {
            ptr,
            len: bytes,
            ctx: ctx.clone(),
        })
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn zero(&self) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuMemsetD8_v2(self.ptr, 0, self.len) },
            "cuMemsetD8_v2",
        )?;
        check(
            unsafe { sys::cuStreamSynchronize(std::ptr::null_mut()) },
            "cuStreamSynchronize",
        )
    }

    pub fn zero_async(&self, stream: &Stream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuMemsetD8Async(self.ptr, 0, self.len, stream.raw()) },
            "cuMemsetD8Async",
        )
    }

    pub fn write(&self, off: usize, src: &[u8]) -> Result<()> {
        if off.checked_add(src.len()).is_none_or(|e| e > self.len) {
            bail!("DeviceBuffer::write {off}+{} > {}", src.len(), self.len);
        }
        if src.is_empty() {
            return Ok(());
        }
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe {
                sys::cuMemcpyHtoD_v2(
                    self.ptr + off as u64,
                    src.as_ptr() as *const c_void,
                    src.len(),
                )
            },
            "cuMemcpyHtoD_v2",
        )?;
        check(
            unsafe { sys::cuStreamSynchronize(std::ptr::null_mut()) },
            "cuStreamSynchronize",
        )
    }

    pub fn write_async(&self, off: usize, src: &[u8], stream: &Stream) -> Result<()> {
        unsafe { self.write_from_ptr_async(off, src.as_ptr(), src.len(), stream) }
    }

    /// Asynchronous host-to-device copy from a raw host pointer (truly non-blocking DMA when `src` is pinned).
    ///
    /// # Safety
    /// `src` must be valid for reads of `len` bytes until the copy completes on `stream` (or immediately if pinned).
    pub unsafe fn write_from_ptr_async(
        &self,
        off: usize,
        src: *const u8,
        len: usize,
        stream: &Stream,
    ) -> Result<()> {
        if off.checked_add(len).is_none_or(|e| e > self.len) {
            bail!(
                "DeviceBuffer::write_from_ptr_async {off}+{len} > {}",
                self.len
            );
        }
        if len == 0 {
            return Ok(());
        }
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.ptr + off as u64,
                    src as *const c_void,
                    len,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn read(&self, off: usize, dst: &mut [u8]) -> Result<()> {
        if off.checked_add(dst.len()).is_none_or(|e| e > self.len) {
            bail!("DeviceBuffer::read {off}+{} > {}", dst.len(), self.len);
        }
        if dst.is_empty() {
            return Ok(());
        }
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe {
                sys::cuMemcpyDtoH_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr + off as u64,
                    dst.len(),
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
                let _ = unsafe { sys::cuMemFree_v2(self.ptr) };
            }
        }
    }
}

/// Page-locked host buffer mapped into the CUDA device address space (`CU_MEMHOSTALLOC_DEVICEMAP`).
/// Saves `0.86 GiB` VRAM on `embed.weight` while keeping a stable `CUdeviceptr` across CUDA Graphs.
/// Cached page-locked host staging buffer (`CU_MEMHOSTALLOC_PORTABLE`, no device mapping and no
/// write-combining). CPU writes stay in cache, so it is the right staging side of
/// `cuMemcpyHtoDAsync_v2` for one-shot weight uploads (a `DEVICEMAP` buffer is device-mapped and
/// slower to fill from the host).
pub struct PinnedStaging {
    host_ptr: *mut u8,
    len: usize,
    ctx: Context,
}
unsafe impl Send for PinnedStaging {}
unsafe impl Sync for PinnedStaging {}

impl PinnedStaging {
    pub fn alloc(ctx: &Context, len: usize) -> Result<Self> {
        let alloc_len = len.max(256);
        let _g = CtxGuard::push(ctx.raw())?;
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { sys::cuMemHostAlloc(&mut host_ptr, alloc_len, sys::CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc",
        )?;
        Ok(Self {
            host_ptr: host_ptr as *mut u8,
            len,
            ctx: ctx.clone(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.host_ptr as *const u8
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
            let _ = unsafe { sys::cuMemFreeHost(self.host_ptr as *mut c_void) };
        }
    }
}

pub struct HostMappedBuffer {
    host_ptr: *mut c_void,
    dev_ptr: u64,
    len: usize,
    ctx: Context,
}
unsafe impl Send for HostMappedBuffer {}
unsafe impl Sync for HostMappedBuffer {}

impl HostMappedBuffer {
    pub fn alloc_zeroed(ctx: &Context, len: usize) -> Result<Self> {
        Self::alloc_zeroed_flags(
            ctx,
            len,
            sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
        )
    }

    /// GPU-to-GPU write-combined mapped host memory (`CU_MEMHOSTALLOC_WRITECOMBINED`) — unsnooped PCIe posted writes; never read from CPU.
    pub fn alloc_zeroed_wc(ctx: &Context, len: usize) -> Result<Self> {
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP
            | sys::CU_MEMHOSTALLOC_PORTABLE
            | sys::CU_MEMHOSTALLOC_WRITECOMBINED;
        Self::alloc_zeroed_flags(ctx, len, flags)
    }

    fn alloc_zeroed_flags(ctx: &Context, len: usize, flags: u32) -> Result<Self> {
        let alloc_len = len.max(256);
        let _g = CtxGuard::push(ctx.raw())?;
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { sys::cuMemHostAlloc(&mut host_ptr, alloc_len, flags) },
            "cuMemHostAlloc",
        )?;
        unsafe {
            std::ptr::write_bytes(host_ptr as *mut u8, 0, alloc_len);
        }
        let mut dev_ptr: sys::CUdeviceptr = 0;
        if let Err(e) = check(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, host_ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            let _ = unsafe { sys::cuMemFreeHost(host_ptr) };
            return Err(e);
        }
        Ok(Self {
            host_ptr,
            dev_ptr,
            len,
            ctx: ctx.clone(),
        })
    }

    pub fn from_bytes(ctx: &Context, src: &[u8]) -> Result<Self> {
        let alloc_len = src.len().max(256);
        let _g = CtxGuard::push(ctx.raw())?;
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
        check(
            unsafe { sys::cuMemHostAlloc(&mut host_ptr, alloc_len, flags) },
            "cuMemHostAlloc",
        )?;
        unsafe {
            if !src.is_empty() {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr as *mut u8, src.len());
            }
            if alloc_len > src.len() {
                std::ptr::write_bytes(
                    (host_ptr as *mut u8).add(src.len()),
                    0,
                    alloc_len - src.len(),
                );
            }
        }
        let mut dev_ptr: sys::CUdeviceptr = 0;
        if let Err(e) = check(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, host_ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            let _ = unsafe { sys::cuMemFreeHost(host_ptr) };
            return Err(e);
        }
        Ok(Self {
            host_ptr,
            dev_ptr,
            len: src.len(),
            ctx: ctx.clone(),
        })
    }

    pub fn ptr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr as *mut u8
    }

    /// Returns a `CUdeviceptr` mapped into `ctx`'s address space (valid across multiple GPUs via `CU_MEMHOSTALLOC_PORTABLE`).
    pub fn device_ptr_for(&self, ctx: &Context) -> Result<u64> {
        if ctx.raw() == self.ctx.raw() {
            return Ok(self.dev_ptr);
        }
        let _g = CtxGuard::push(ctx.raw())?;
        let mut dev_ptr: sys::CUdeviceptr = 0;
        check(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, self.host_ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        )?;
        Ok(dev_ptr)
    }

    pub fn host_slice(&self) -> &[u8] {
        if self.len == 0 || self.host_ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.host_ptr as *const u8, self.len) }
        }
    }

    pub fn host_slice_mut(&mut self) -> &mut [u8] {
        if self.len == 0 || self.host_ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr as *mut u8, self.len) }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostMappedBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
                let _ = unsafe { sys::cuMemFreeHost(self.host_ptr) };
            }
        }
    }
}

/// Policy for placing Qwen4 QSA KV caches in GPU-mapped pinned host RAM (`HostMappedBuffer`)
/// via CUDA UVA (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostKvMode {
    /// Keep KV in VRAM when requested context/slots fit; auto-spill to UVA pinned host RAM on discrete GPUs only.
    #[default]
    Auto,
    /// Force UVA pinned host-RAM KV (fails cleanly if host KV budget is insufficient).
    ForceOn,
    /// Never spill KV to host RAM; keep KV strictly in device VRAM.
    ForceOff,
}

impl HostKvMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "1" | "true" | "on" | "yes" => Some(Self::ForceOn),
            "0" | "false" | "off" | "no" => Some(Self::ForceOff),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("LUNATIC_HOST_KV")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// GPU-addressable KV storage backed by either device VRAM or UVA-mapped pinned host RAM.
/// Uses regular snooped pinned RAM (not write-combined) so PCIe reads benefit from CPU LLC and UVA copies stay fast.
pub enum KvBuf {
    Device(DeviceBuffer),
    Host(HostMappedBuffer),
}

impl KvBuf {
    pub fn alloc(ctx: &Context, len: usize, use_host: bool) -> Result<Self> {
        if use_host {
            Ok(Self::Host(HostMappedBuffer::alloc_zeroed(ctx, len)?))
        } else {
            Ok(Self::Device(DeviceBuffer::alloc(ctx, len)?))
        }
    }

    pub fn ptr(&self) -> u64 {
        match self {
            Self::Device(d) => d.ptr(),
            Self::Host(h) => h.ptr(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Device(d) => d.len(),
            Self::Host(h) => h.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host(_))
    }

    pub fn zero(&mut self) -> Result<()> {
        match self {
            Self::Device(d) => d.zero(),
            Self::Host(h) => {
                h.host_slice_mut().fill(0);
                Ok(())
            }
        }
    }
}

/// Default prefill chunk size: `2048` on 20+ GiB GPUs (e.g. RTX A6000 / 24 GiB RTX 3090, +38–41% MoE `pp2048`/`pp4096`
/// for ~0.4–0.7 GiB scratch; dense `Qwen3.5` clamps to `1024`), `1024` on `TP >= 2` sub-20 GiB GPUs,
/// and `512` on `TP=1` sub-20 GiB GPUs. The final `finish_open` clamp still requires >= 4 GiB free VRAM after upload.
pub fn default_prefill_chunk(tp_size: usize, total_vram_bytes: usize) -> usize {
    const GIB: usize = 1usize << 30;
    if total_vram_bytes >= 80 * GIB {
        4096
    } else if total_vram_bytes >= 20 * GIB {
        2048
    } else if tp_size > 1 {
        1024
    } else {
        512
    }
}

/// Default GPU `PrefixSlot` count: scales up to `4` on 48+ GiB GPUs (up to 128K context),
/// compacts to `1` (`> 4K`) / `2` (`<= 4K`) on `< 20 GiB` cards (e.g. RTX 5060 Ti 16GB),
/// and keeps 24/32 GiB footprints unchanged (`3` <= 64K, `2` > 64K).
pub fn default_prefix_slots(total_vram_bytes: usize, ctx_len: usize) -> usize {
    const GIB: usize = 1usize << 30;
    if total_vram_bytes >= 40 * GIB && ctx_len <= 131_072 {
        4
    } else if total_vram_bytes == 0 {
        2
    } else if total_vram_bytes < 20 * GIB {
        if ctx_len <= 4_096 { 2 } else { 1 }
    } else if ctx_len <= 65_536 {
        3
    } else {
        2
    }
}

/// Per-rank pinned host RAM budget for Tier-2 prefix-cache recurrent anchors and
/// delta-synced KV bank mirrors (0 disables host-side prefix tiering).
/// Deterministic across TP/PP ranks: reads `LUNATIC_HOST_CACHE_MB` (total process MiB)
/// or defaults to `clamp(envelope / 6, 512 MiB, 8 GiB)` divided by `tp_size`, where the
/// envelope is the smallest of `MemTotal`, `MemAvailable`, and the cgroup memory headroom.
pub fn host_prefix_cache_budget_bytes(tp_size: usize) -> usize {
    host_prefix_cache_budget_bytes_net(tp_size, 0)
}

/// Same as [`host_prefix_cache_budget_bytes`], minus `unique_pinned_bytes` already mlocked once
/// at process level (e.g. a shared host-mapped `token_embd` table) BEFORE dividing across `world_size`
/// ranks. Call once in `open` / `open_tp2` / `open_pp_tp` and pass the identical per-rank budget to
/// every rank so live `MemAvailable` / cgroup changes cannot desynchronize `CacheConfig` across ranks.
pub fn host_prefix_cache_budget_bytes_net(world_size: usize, unique_pinned_bytes: usize) -> usize {
    let explicit_mb = std::env::var("LUNATIC_HOST_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let envelope = [
        read_linux_mem_total_bytes(),
        read_linux_mem_available_bytes(),
        read_cgroup_mem_headroom_bytes(),
    ]
    .into_iter()
    .filter(|&b| b > 0)
    .min();
    compute_host_prefix_cache_budget_from_envelope(
        envelope,
        explicit_mb,
        world_size,
        unique_pinned_bytes,
    )
}

pub(crate) fn compute_host_prefix_cache_budget_from_envelope(
    envelope: Option<usize>,
    explicit_mb: Option<usize>,
    world_size: usize,
    unique_pinned_bytes: usize,
) -> usize {
    let div = world_size.max(1);
    if let Some(mb) = explicit_mb {
        return (mb << 20) / div;
    }
    let proc_budget = match envelope {
        Some(e) if e > 0 => (e / 6).clamp(512 << 20, 8192 << 20).min(e / 2),
        _ => 1024 << 20,
    };
    proc_budget.saturating_sub(unique_pinned_bytes) / div
}

/// Per-rank pinned host RAM budget for UVA host-RAM KV caches (`LUNATIC_HOST_KV_MB` overrides
/// total process MiB; otherwise reserves `max(4 GiB, envelope / 4)` and caps at `envelope / 2`,
/// subtracting `already_pinned_bytes` once before dividing across `world_size` ranks).
pub fn host_kv_budget_bytes_net(world_size: usize, already_pinned_bytes: usize) -> usize {
    let explicit_mb = std::env::var("LUNATIC_HOST_KV_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let envelope = [
        read_linux_mem_total_bytes(),
        read_linux_mem_available_bytes(),
        read_cgroup_mem_headroom_bytes(),
    ]
    .into_iter()
    .filter(|&b| b > 0)
    .min();
    compute_host_kv_budget_from_envelope(envelope, explicit_mb, world_size, already_pinned_bytes)
}

pub(crate) fn compute_host_kv_budget_from_envelope(
    envelope: Option<usize>,
    explicit_mb: Option<usize>,
    world_size: usize,
    already_pinned_bytes: usize,
) -> usize {
    const MIN_OS_RESERVE: usize = 4usize << 30;
    let div = world_size.max(1);
    if let Some(mb) = explicit_mb {
        return (mb << 20) / div;
    }
    let proc_budget = match envelope {
        Some(e) if e > 0 => {
            let reserve = (e / 4).max(MIN_OS_RESERVE);
            e.saturating_sub(reserve).min(e / 2)
        }
        _ => 0,
    };
    proc_budget.saturating_sub(already_pinned_bytes) / div
}

fn read_linux_mem_total_bytes() -> usize {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

fn read_linux_mem_available_bytes() -> usize {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

/// Headroom under the process's cgroup memory limit (`memory.max` on v2, `memory.limit_in_bytes`
/// on v1) net of non-reclaimable charge; `0` when the cgroup sets no limit (v2 `max`, v1 unlimited)
/// or neither file exists. Subtracts reclaimable page cache (`file` on v2 `memory.stat`,
/// `total_inactive_file` / `cache` on v1 `memory.stat`) so reading large GGUFs does not falsely
/// report `0` host-KV headroom inside containers.
fn read_cgroup_mem_headroom_bytes() -> usize {
    const V2_MAX: &str = "/sys/fs/cgroup/memory.max";
    const V2_CURRENT: &str = "/sys/fs/cgroup/memory.current";
    const V2_STAT: &str = "/sys/fs/cgroup/memory.stat";
    const V1_LIMIT: &str = "/sys/fs/cgroup/memory/memory.limit_in_bytes";
    const V1_USAGE: &str = "/sys/fs/cgroup/memory/memory.usage_in_bytes";
    const V1_STAT: &str = "/sys/fs/cgroup/memory/memory.stat";
    fn read_num(path: &str) -> Option<usize> {
        let text = std::fs::read_to_string(path).ok()?;
        let t = text.trim();
        if t.is_empty() || t == "max" {
            return None;
        }
        t.parse::<usize>().ok()
    }
    fn read_stat_key(path: &str, key: &str) -> Option<usize> {
        let text = std::fs::read_to_string(path).ok()?;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            if it.next() == Some(key) {
                return it.next()?.parse::<usize>().ok();
            }
        }
        None
    }
    let (limit, usage, reclaimable) = if let Some(lim) = read_num(V2_MAX) {
        let cur = read_num(V2_CURRENT).unwrap_or(0);
        let rec = read_stat_key(V2_STAT, "inactive_file")
            .or_else(|| read_stat_key(V2_STAT, "file"))
            .unwrap_or(0);
        (lim, cur, rec)
    } else if let Some(lim) = read_num(V1_LIMIT) {
        let cur = read_num(V1_USAGE).unwrap_or(0);
        let rec = read_stat_key(V1_STAT, "total_inactive_file")
            .or_else(|| read_stat_key(V1_STAT, "cache"))
            .unwrap_or(0);
        (lim, cur, rec)
    } else {
        return 0;
    };
    // cgroup v1 spells "unlimited" as a page-rounded `long` max (~2^63).
    cgroup_headroom_from_stats(limit, usage, reclaimable)
}

#[inline]
pub(crate) fn cgroup_headroom_from_stats(limit: usize, usage: usize, reclaimable: usize) -> usize {
    if limit == 0 || limit >= (1usize << 62) {
        return 0;
    }
    let effective_usage = usage.saturating_sub(reclaimable);
    limit.saturating_sub(effective_usage)
}

/// Query minimum total VRAM across the target `TP` device(s) using `cuDeviceTotalMem_v2`
/// (zero CUDA context creation on excluded GPUs; honors `--devices` / `LUNATIC_DEVICES`).
pub fn min_device_total_vram_bytes_pp_tp(
    pp_size: usize,
    tp_size: usize,
    explicit_devices: Option<&str>,
) -> usize {
    let devs: Vec<Device> = if pp_size > 1 {
        let Ok(stages) =
            crate::tp::resolve_pp_tp_devices(pp_size, tp_size.max(1), explicit_devices)
        else {
            return 0;
        };
        stages.into_iter().flatten().collect()
    } else {
        let Ok(d) = crate::tp::resolve_tp_devices(tp_size.max(1), explicit_devices) else {
            return 0;
        };
        d
    };
    devs.iter()
        .filter_map(|d| d.total_mem().ok())
        .min()
        .unwrap_or(0)
}

pub fn min_device_total_vram_bytes(tp_size: usize, explicit_devices: Option<&str>) -> usize {
    let pp_size = std::env::var("LUNATIC_PP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&p| (1..=8).contains(&p))
        .unwrap_or(1);
    min_device_total_vram_bytes_pp_tp(pp_size, tp_size, explicit_devices)
}

/// Returns `true` when `token_embd` should reside in GPU VRAM rather than pinned host RAM:
/// keeps 24/32 GiB cards host-mapped by default, promotes 48+ GiB cards (e.g. RTX A6000) when
/// at least 24 GiB headroom remains after the embedding table, and honors `INK_HOST_EMBED`/`INK_DEVICE_EMBED`.
pub fn should_prefer_device_embed(
    total_vram_bytes: usize,
    free_vram_bytes: usize,
    embed_bytes: usize,
    force_device: bool,
    force_host: bool,
) -> bool {
    if force_host {
        return false;
    }
    if force_device {
        return true;
    }
    const GIB: usize = 1 << 30;
    total_vram_bytes >= 40 * GIB && free_vram_bytes >= embed_bytes.saturating_add(24 * GIB)
}

/// Device-accessible weight buffer backed either by pinned host RAM (`HostMapped`) or GPU VRAM (`Device`).
pub enum MemBuffer {
    Device(DeviceBuffer),
    HostMapped(Arc<HostMappedBuffer>, u64),
}

impl MemBuffer {
    /// Places buffer in GPU VRAM when `should_prefer_device_embed` returns `true` (e.g. 48 GiB A6000
    /// or `INK_DEVICE_EMBED=1`), otherwise attempts `CU_MEMHOSTALLOC_DEVICEMAP` pinned host RAM first,
    /// falling back cleanly to `DeviceBuffer` if `RLIMIT_MEMLOCK` is restricted.
    pub fn upload_host_mapped_or_device(ctx: &Context, bytes: &[u8]) -> Result<Self> {
        let (raw_free, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let free_vram = ctx.memory_for_slots().unwrap_or(raw_free);
        let prefer_device = should_prefer_device_embed(
            total_vram,
            free_vram,
            bytes.len(),
            crate::runner::env_flag("INK_DEVICE_EMBED"),
            crate::runner::env_flag("INK_HOST_EMBED"),
        );
        if !prefer_device {
            if let Ok(hm) = HostMappedBuffer::from_bytes(ctx, bytes) {
                let p = hm.ptr();
                return Ok(Self::HostMapped(Arc::new(hm), p));
            }
        }
        let b = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
        if !bytes.is_empty() {
            b.write(0, bytes)?;
        }
        Ok(Self::Device(b))
    }

    /// Maps an existing portable `HostMapped` buffer into `other_ctx` with zero host RAM duplication,
    /// or uploads `fallback_bytes` into `other_ctx` VRAM if `self` is device-backed.
    pub fn share_for_context(&self, other_ctx: &Context, fallback_bytes: &[u8]) -> Result<Self> {
        match self {
            Self::HostMapped(hm, _) => {
                let p = hm.device_ptr_for(other_ctx)?;
                Ok(Self::HostMapped(Arc::clone(hm), p))
            }
            Self::Device(_) => Self::upload_host_mapped_or_device(other_ctx, fallback_bytes),
        }
    }

    pub fn ptr(&self) -> u64 {
        match self {
            Self::Device(b) => b.ptr(),
            Self::HostMapped(_, p) => *p,
        }
    }

    pub fn ptr_for(&self, ctx: &Context) -> Result<u64> {
        match self {
            Self::Device(b) => Ok(b.ptr()),
            Self::HostMapped(b, _) => b.device_ptr_for(ctx),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Device(b) => b.len(),
            Self::HostMapped(b, _) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_host_mapped(&self) -> bool {
        matches!(self, Self::HostMapped(_, _))
    }
}

pub fn copy_dtod_async(dst: u64, src: u64, bytes: usize, stream: &Stream) -> Result<()> {
    if bytes == 0 || dst == src {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    check(
        unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.raw()) },
        "cuMemcpyDtoDAsync_v2",
    )
}

pub fn copy_uva_async(dst: u64, src: u64, bytes: usize, stream: &Stream) -> Result<()> {
    if bytes == 0 || dst == src {
        return Ok(());
    }
    let _g = CtxGuard::push(stream.context().raw())?;
    check(
        unsafe { sys::cuMemcpyAsync(dst, src, bytes, stream.raw()) },
        "cuMemcpyAsync",
    )
}

struct ModInner {
    raw: sys::CUmodule,
    ctx: Context,
}
unsafe impl Send for ModInner {}
unsafe impl Sync for ModInner {}
impl Drop for ModInner {
    fn drop(&mut self) {
        if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
            let _ = unsafe { sys::cuModuleUnload(self.raw) };
        }
    }
}

#[derive(Clone)]
pub struct Module {
    inner: Arc<ModInner>,
}

impl Module {
    pub fn from_cubin(ctx: &Context, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            bail!("empty cubin image");
        }
        let mut aligned = vec![0u64; image.len().div_ceil(8) + 1];
        unsafe {
            std::ptr::copy_nonoverlapping(
                image.as_ptr(),
                aligned.as_mut_ptr() as *mut u8,
                image.len(),
            )
        };
        let _g = CtxGuard::push(ctx.raw())?;
        let mut raw: sys::CUmodule = std::ptr::null_mut();
        check(
            unsafe { sys::cuModuleLoadData(&mut raw, aligned.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(Self {
            inner: Arc::new(ModInner {
                raw,
                ctx: ctx.clone(),
            }),
        })
    }

    pub fn function(&self, name: &str) -> Result<Function> {
        let cname = CString::new(name)?;
        let _g = CtxGuard::push(self.inner.ctx.raw())?;
        let mut raw: sys::CUfunction = std::ptr::null_mut();
        check(
            unsafe { sys::cuModuleGetFunction(&mut raw, self.inner.raw, cname.as_ptr()) },
            name,
        )?;
        let needs_100k_smem = name.starts_with("qsc_gemm_hmma_bf16_")
            || name.starts_with("qsc_gemm_imma32_")
            || name.starts_with("qsc_gemm_mxfp8_")
            || name.starts_with("qsc_gemm_nvfp4_w4a16_rep_")
            || name.starts_with("qsc_gemm_nvfp4_w4a4_rep_")
            || name == "gl_swiglu_quant_nvfp4_sm120"
            || name.starts_with("gl_postnorm_res_")
            || name.starts_with("gl_embed_")
            || name.starts_with("gl_attn_prefill_mxfp8_")
            || name == "gl_df2_attn_paged_tc_part"
            || ((name.starts_with("qsc_moe_w13_") || name.starts_with("qsc_moe_w2_"))
                && (name.contains("_imma") || name.contains("_hmma")))
            || name == "q4_gdn_chunk16_tc"
            || name.starts_with("q4_gdn_wy32_")
            || name == "q4_qsa_prefill_tc"
            || name.starts_with("q4_qsa_idx_score_")
            || name.starts_with("asr_gemm_hmma_")
            || name.starts_with("asr_cohere_enc_attn")
            || name.starts_with("asr_whisp_enc_attn")
            || name.starts_with("nt_pee_enc_attn")
            || name.starts_with("nh_attn_nope_prefill_tc_")
            || name.starts_with("vit_gemm_hmma_")
            || name.starts_with("vit_fa_hmma_")
            || name.starts_with("nd_seg_fa_hmma_")
            || name.starts_with("pplx_seg_fa_hmma_")
            || name.starts_with("pplx_gemm_imma32_w8a8_")
            || name.starts_with("pplx_gemm_hmma_bf16_")
            || name.starts_with("vi_gemm_tf32_")
            || name.starts_with("c2_bf16_gemm_")
            || name == "fl_attn_prefill_tc"
            || name == "gl_attn_prefill_tc"
            || name == "gl_attn_prefill_tc_q256"
            || name == "gl_attn_prefill_q8_tc"
            || name == "gl_attn_gqa16_tc_part"
            || name == "gl_attn_gqa16_tc_part_m16"
            || name == "gl_attn_paged_batched_gqa16_tc_part"
            || name == "ink2_w8a16_hmma_bf16_128x128"
            || name.starts_with("ink2_rows_gemm_nt")
            || name == "ink2_gqa_verify_tc_splitk"
            || name == "ink2_gqa_prefill_tc"
            || name == "ink2_gqa_prefill_fp8_tc"
            || name == "ink2_nvfp4_w13_swiglu"
            || name == "ink2_nvfp4_w2"
            || name == "ink2_mxfp8_w13_swiglu"
            || name == "ink2_mxfp8_w2";
        if needs_100k_smem {
            // Unlock full 100 KiB shared memory carveout on sm_86 so 40 KiB double-buffered HMMA/IMMA tiles run at 2 CTAs/SM!
            let _ = unsafe {
                sys::cuFuncSetAttribute(
                    raw,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )
            };
        }
        Ok(Function {
            raw,
            _mod: self.inner.clone(),
        })
    }
}

#[derive(Clone)]
pub struct Function {
    raw: sys::CUfunction,
    _mod: Arc<ModInner>,
}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    pub fn allow_nonportable_cluster(&self) -> Result<()> {
        let _g = CtxGuard::push(self._mod.ctx.raw())?;
        check(
            unsafe {
                sys::cuFuncSetAttribute(
                    self.raw,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                    1,
                )
            },
            "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED",
        )
    }

    pub fn set_max_dyn_smem(&self, bytes: u32) -> Result<()> {
        let _g = CtxGuard::push(self._mod.ctx.raw())?;
        check(
            unsafe {
                sys::cuFuncSetAttribute(
                    self.raw,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                )
            },
            "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
        )
    }

    pub fn max_active_blocks_per_sm(&self, block_size: u32, dyn_smem: usize) -> Result<u32> {
        let _g = CtxGuard::push(self._mod.ctx.raw())?;
        let mut n = 0i32;
        check(
            unsafe {
                sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    &mut n,
                    self.raw,
                    block_size as i32,
                    dyn_smem,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n.max(1) as u32)
    }
}

pub struct Event {
    raw: sys::CUevent,
    ctx: Context,
}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new_disable_timing(ctx: &Context) -> Result<Self> {
        let _g = CtxGuard::push(ctx.raw())?;
        let mut raw: sys::CUevent = std::ptr::null_mut();
        check(
            unsafe {
                sys::cuEventCreate(&mut raw, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
            },
            "cuEventCreate",
        )?;
        Ok(Self {
            raw,
            ctx: ctx.clone(),
        })
    }

    pub fn new_timed(ctx: &Context) -> Result<Self> {
        let _g = CtxGuard::push(ctx.raw())?;
        let mut raw: sys::CUevent = std::ptr::null_mut();
        check(
            unsafe { sys::cuEventCreate(&mut raw, sys::CUevent_flags::CU_EVENT_DEFAULT as u32) },
            "cuEventCreate(timed)",
        )?;
        Ok(Self {
            raw,
            ctx: ctx.clone(),
        })
    }

    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        let mut ms = 0.0f32;
        check(
            unsafe { sys::cuEventElapsedTime_v2(&mut ms, start.raw, self.raw) },
            "cuEventElapsedTime_v2",
        )?;
        Ok(ms)
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuEventRecord(self.raw, stream.raw()) },
            "cuEventRecord",
        )
    }

    pub fn wait_on(&self, stream: &Stream) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuStreamWaitEvent(stream.raw(), self.raw, 0) },
            "cuStreamWaitEvent",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuEventSynchronize(self.raw) },
            "cuEventSynchronize",
        )
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
            let _ = unsafe { sys::cuEventDestroy_v2(self.raw) };
        }
    }
}

pub struct LaunchConfig<'a> {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cluster: Option<[u32; 3]>,
    pub smem: u32,
    pub pdl: bool,
    pub stream: &'a Stream,
}

impl<'a> LaunchConfig<'a> {
    pub fn new(grid: [u32; 3], block: [u32; 3], stream: &'a Stream) -> Self {
        Self {
            grid,
            block,
            cluster: None,
            smem: 0,
            pdl: false,
            stream,
        }
    }
}

pub fn cubin_kernel_names(image: &[u8]) -> Result<Vec<String>> {
    kernel_names_from_elf(image)
}

pub fn has_cuda_gpu() -> bool {
    has_cuda_devices(1)
}

pub fn has_cuda_devices(min_devices: usize) -> bool {
    let force_no_gpu = std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some();
    let require_gpu = require_gpu_env();
    if skip_cuda_probe(force_no_gpu, require_gpu) {
        return false;
    }
    let count = if init().is_ok() {
        Device::count().unwrap_or(0)
    } else {
        0
    };
    let ok = count >= min_devices && Device::get(0).is_ok();
    assert!(
        !require_gpu || ok,
        "LUNATIC_REQUIRE_GPU=1 but fewer than {min_devices} CUDA device(s) available (found {count})"
    );
    ok
}

fn require_gpu_env() -> bool {
    matches!(
        std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    )
}

/// Whether CUDA tests should fail when their GPU requirements cannot be met.
pub fn require_gpu_requested() -> bool {
    require_gpu_env()
}

fn skip_cuda_probe(force_no_gpu: bool, require_gpu: bool) -> bool {
    assert!(
        !(force_no_gpu && require_gpu),
        "LUNATIC_FORCE_NO_GPU conflicts with LUNATIC_REQUIRE_GPU=1"
    );
    force_no_gpu
}

#[cfg(test)]
#[test]
#[should_panic(expected = "LUNATIC_FORCE_NO_GPU conflicts with LUNATIC_REQUIRE_GPU=1")]
fn cuda_probe_rejects_conflicting_gpu_flags() {
    assert!(!skip_cuda_probe(false, false));
    assert!(!skip_cuda_probe(false, true));
    assert!(skip_cuda_probe(true, false));
    skip_cuda_probe(true, true);
}

pub fn kernel_names_from_elf(image: &[u8]) -> Result<Vec<String>> {
    if image.len() < 0x40
        || image[..4] != [0x7f, b'E', b'L', b'F']
        || image[4] != 2
        || image[5] != 1
    {
        bail!("invalid ELF64 LE cubin");
    }
    let u16_at = |o: usize| u16::from_le_bytes(image[o..o + 2].try_into().unwrap()) as usize;
    let u32_at = |o: usize| u32::from_le_bytes(image[o..o + 4].try_into().unwrap()) as usize;
    let u64_at = |o: usize| u64::from_le_bytes(image[o..o + 8].try_into().unwrap()) as usize;
    let shoff = u64_at(0x28);
    let shentsize = u16_at(0x3A);
    let shnum = u16_at(0x3C);
    let shstrndx = u16_at(0x3E);
    let hdr = |i: usize| shoff + i * shentsize;
    let str_off = u64_at(hdr(shstrndx) + 0x18);
    let str_size = u64_at(hdr(shstrndx) + 0x20);
    let strtab = &image[str_off..str_off + str_size];
    let mut names = Vec::new();
    for i in 0..shnum {
        let noff = u32_at(hdr(i));
        let rest = &strtab[noff..];
        let len = rest.iter().position(|&c| c == 0).unwrap_or(0);
        let s = std::str::from_utf8(&rest[..len])?;
        if let Some(k) = s.strip_prefix(".text.") {
            if !k.is_empty() {
                names.push(k.to_string());
            }
        }
    }
    Ok(names)
}

pub struct Kernels {
    ctx: Context,
    pub sm: Sm,
    pub sm_count: u32,
    _modules: Vec<Module>,
    funcs: HashMap<String, Function>,
}

pub fn cubins_for_arch(
    arch: &str,
) -> Option<(&'static str, &'static [(&'static str, &'static [u8])])> {
    if let Some(&(a, tbl)) = CUBIN_TABLES
        .iter()
        .find(|&&(a, tbl)| a == arch && !tbl.is_empty())
    {
        return Some((a, tbl));
    }
    if BUILD_SM == arch && !CUBINS.is_empty() {
        return Some((BUILD_SM, CUBINS));
    }
    if EXTRA_SM == arch && !CUBINS_EXTRA.is_empty() {
        return Some((EXTRA_SM, CUBINS_EXTRA));
    }
    // Same-major Ampere/Ada binary compatibility fallback (e.g. `sm_89` / `sm_87` -> `sm_86` -> `sm_80`)
    let fallbacks: &[&str] = match arch {
        "sm_89" | "sm_87" => &["sm_86", "sm_80"],
        "sm_86" => &["sm_80"],
        _ => &[],
    };
    for &fb in fallbacks {
        if let Some(&(a, tbl)) = CUBIN_TABLES
            .iter()
            .find(|&&(a, tbl)| a == fb && !tbl.is_empty())
        {
            return Some((a, tbl));
        }
    }
    None
}

impl Kernels {
    /// Automatically selects the matching embedded ELF `.cubin` table from `CUBIN_TABLES`.
    pub fn load_auto(ctx: &Context, sm: Sm) -> Result<Self> {
        let arch = sm.arch_name();
        let Some((_matched_arch, table)) = cubins_for_arch(&arch) else {
            let avail: Vec<&str> = CUBIN_TABLES.iter().map(|&(a, _)| a).collect();
            bail!(
                "no embedded cubins for device {arch} (available={avail:?}, BUILD_SM={BUILD_SM:?}, EXTRA_SM={EXTRA_SM:?}); rebuild with CUDA_ARCHS={arch} or CUDA_SM={arch}"
            );
        };
        let mut modules = Vec::with_capacity(table.len());
        let mut funcs = HashMap::new();
        for &(stem, bytes) in table {
            let names = kernel_names_from_elf(bytes)?;
            let m =
                Module::from_cubin(ctx, bytes).map_err(|e| anyhow!("load cubin {stem}: {e}"))?;
            for name in names {
                let f = m.function(&name)?;
                if sm.has_clusters() {
                    let _ = f.allow_nonportable_cluster();
                }
                // `q4_gdn_prefill_chunk32` uses static shared arrays and launches with zero dynamic bytes.
                if name.starts_with("ink2_rows_gemm_nt")
                    || name.starts_with("ink2_rows_gemv_")
                    || name == "nc_dsa_topk_merge"
                {
                    let _ = f
                        .set_max_dyn_smem(98_304)
                        .or_else(|_| f.set_max_dyn_smem(65_536));
                }
                funcs.insert(name, f);
            }
            modules.push(m);
        }
        let sm_count = ctx.device().sm_count().unwrap_or(82).max(1) as u32;
        Ok(Self {
            ctx: ctx.clone(),
            sm,
            sm_count,
            _modules: modules,
            funcs,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.funcs.contains_key(name)
    }

    /// Compact/mid-range Blackwell (`sm_121a` GB10 48 SMs, or `sm_120a` `<= 84` SMs: RTX 5060 30 SMs,
    /// RTX 5060 Ti 36 SMs, RTX 5070 48 SMs, RTX 5070 Ti 70 SMs, RTX 5080 84 SMs; excludes 170/188-SM 5090/PRO 6000).
    #[inline]
    pub fn is_compact_blackwell(&self) -> bool {
        self.sm == Sm::Sm121a || (self.sm == Sm::Sm120a && self.sm_count <= 84)
    }

    pub fn function(&self, name: &str) -> Result<&Function> {
        self.funcs
            .get(name)
            .ok_or_else(|| anyhow!("missing CUDA kernel {name}"))
    }

    /// Returns a hardware-guaranteed co-resident CTA count (`sm_count * min(max_active_blocks, cap_per_sm)`).
    pub fn persistent_cta_grid(&self, name: &str, block_size: u32, cap_per_sm: u32) -> Result<u32> {
        let sms = self.ctx.device().sm_count()?.max(1) as u32;
        let max_b = self
            .function(name)?
            .max_active_blocks_per_sm(block_size, 0)?;
        Ok((sms * max_b.min(cap_per_sm.max(1))).max(1))
    }

    /// # Safety
    /// Caller guarantees `args` pointers are valid on `self.ctx` for the duration of kernel execution / graph replay.
    pub unsafe fn launch<A: KernelArgs>(
        &self,
        name: &str,
        cfg: &LaunchConfig,
        args: &mut A,
    ) -> Result<()> {
        if cfg.grid.contains(&0) || cfg.block.contains(&0) {
            bail!(
                "zero grid/block dim for {name}: grid={:?} block={:?}",
                cfg.grid,
                cfg.block
            );
        }
        let f = self.function(name)?;
        let mut attrs = Vec::with_capacity(2);
        if cfg.pdl && self.sm.has_pdl() {
            let mut a: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
            a.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            a.value.programmaticStreamSerializationAllowed = 1;
            attrs.push(a);
        }
        if let Some([x, y, z]) = cfg.cluster.filter(|_| self.sm.has_clusters()) {
            let mut a: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
            a.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            a.value.clusterDim = sys::CUlaunchAttributeValue_union__bindgen_ty_1 { x, y, z };
            attrs.push(a);
        }
        let raw_cfg = sys::CUlaunchConfig {
            gridDimX: cfg.grid[0],
            gridDimY: cfg.grid[1],
            gridDimZ: cfg.grid[2],
            blockDimX: cfg.block[0],
            blockDimY: cfg.block[1],
            blockDimZ: cfg.block[2],
            sharedMemBytes: cfg.smem,
            hStream: cfg.stream.raw(),
            attrs: if attrs.is_empty() {
                std::ptr::null_mut()
            } else {
                attrs.as_mut_ptr()
            },
            numAttrs: attrs.len() as u32,
        };
        let _g = CtxGuard::push(self.ctx.raw())?;
        let mut params = [args as *mut A as *mut c_void];
        check(
            unsafe {
                sys::cuLaunchKernelEx(&raw_cfg, f.raw, params.as_mut_ptr(), std::ptr::null_mut())
            },
            name,
        )
    }
}

struct GraphRoot(sys::CUgraph);
unsafe impl Send for GraphRoot {}
unsafe impl Sync for GraphRoot {}
impl Drop for GraphRoot {
    fn drop(&mut self) {
        let _ = unsafe { sys::cuGraphDestroy(self.0) };
    }
}

pub struct Graph {
    raw: sys::CUgraph,
    _root: Arc<GraphRoot>,
    ctx: Context,
}
unsafe impl Send for Graph {}

impl Graph {
    pub fn begin_capture_relaxed(stream: &Stream) -> Result<Capture<'_>> {
        let _g = CtxGuard::push(stream.context().raw())?;
        check(
            unsafe {
                sys::cuStreamBeginCapture_v2(
                    stream.raw(),
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                )
            },
            "cuStreamBeginCapture_v2",
        )?;
        Ok(Capture {
            stream,
            done: false,
            _thread: PhantomData,
        })
    }

    pub fn instantiate(&self, flags: u64) -> Result<GraphExec> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        let mut raw: sys::CUgraphExec = std::ptr::null_mut();
        check(
            unsafe { sys::cuGraphInstantiateWithFlags(&mut raw, self.raw, flags) },
            "cuGraphInstantiateWithFlags",
        )?;
        Ok(GraphExec {
            raw,
            ctx: self.ctx.clone(),
        })
    }
}

pub struct Capture<'s> {
    stream: &'s Stream,
    done: bool,
    _thread: PhantomData<*const ()>,
}

impl Capture<'_> {
    pub fn end(mut self) -> Result<Graph> {
        let _g = CtxGuard::push(self.stream.context().raw())?;
        self.done = true;
        let mut raw: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(self.stream.raw(), &mut raw) };
        if let Err(e) = check(r, "cuStreamEndCapture") {
            if !raw.is_null() {
                let _ = unsafe { sys::cuGraphDestroy(raw) };
            }
            return Err(e);
        }
        Ok(Graph {
            raw,
            _root: Arc::new(GraphRoot(raw)),
            ctx: self.stream.context().clone(),
        })
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if !self.done {
            if let Ok(_g) = CtxGuard::push(self.stream.context().raw()) {
                let mut raw: sys::CUgraph = std::ptr::null_mut();
                if unsafe { sys::cuStreamEndCapture(self.stream.raw(), &mut raw) }
                    == sys::CUresult::CUDA_SUCCESS
                    && !raw.is_null()
                {
                    let _ = unsafe { sys::cuGraphDestroy(raw) };
                }
            }
        }
    }
}

pub struct GraphExec {
    raw: sys::CUgraphExec,
    ctx: Context,
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl GraphExec {
    pub fn upload(&self, s: &Stream) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuGraphUpload(self.raw, s.raw()) },
            "cuGraphUpload",
        )
    }

    pub fn launch(&self, s: &Stream) -> Result<()> {
        let _g = CtxGuard::push(self.ctx.raw())?;
        check(
            unsafe { sys::cuGraphLaunch(self.raw, s.raw()) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
            let _ = unsafe { sys::cuGraphExecDestroy(self.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_budget_subtracts_unique_pinned_once_before_world_division_and_bounds_tight_envelope() {
        // 4 GiB envelope -> proc_budget = 682 MiB. With 400 MiB shared pinned embed across TP=2,
        // process net is 282 MiB -> 141 MiB/rank (not 341 - 400 = 0 MiB double-charged!).
        assert_eq!(
            compute_host_prefix_cache_budget_from_envelope(Some(4096 << 20), None, 2, 400 << 20),
            (((4096usize << 20) / 6).saturating_sub(400 << 20)) / 2
        );
        // Tight 256 MiB cgroup envelope must not clamp UP to 512 MiB!
        assert!(
            compute_host_prefix_cache_budget_from_envelope(Some(256 << 20), None, 1, 0)
                <= (128 << 20)
        );
        // Explicit LUNATIC_HOST_CACHE_MB overrides envelope cleanly and divides evenly across ranks.
        assert_eq!(
            compute_host_prefix_cache_budget_from_envelope(
                Some(256 << 20),
                Some(1024),
                4,
                500 << 20
            ),
            (1024 << 20) / 4
        );
    }

    #[test]
    fn host_kv_mode_parses_aliases_and_defaults_auto() {
        assert_eq!(HostKvMode::parse("auto"), Some(HostKvMode::Auto));
        assert_eq!(HostKvMode::parse("1"), Some(HostKvMode::ForceOn));
        assert_eq!(HostKvMode::parse("true"), Some(HostKvMode::ForceOn));
        assert_eq!(HostKvMode::parse("ON"), Some(HostKvMode::ForceOn));
        assert_eq!(HostKvMode::parse("0"), Some(HostKvMode::ForceOff));
        assert_eq!(HostKvMode::parse("false"), Some(HostKvMode::ForceOff));
        assert_eq!(HostKvMode::parse("off"), Some(HostKvMode::ForceOff));
        assert_eq!(HostKvMode::parse("invalid"), None);
    }

    #[test]
    fn host_kv_budget_reserves_os_headroom_and_divides_across_ranks() {
        const GIB: usize = 1usize << 30;
        // 128 GiB host -> default cap = envelope / 2 = 64 GiB (leaves 64 GiB >= max(4 GiB, 32 GiB))
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(128 * GIB), None, 1, 0),
            64 * GIB
        );
        // 64 GiB host, TP=2, 4 GiB already pinned -> (32 - 4) / 2 = 14 GiB per rank
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(64 * GIB), None, 2, 4 * GIB),
            14 * GIB
        );
        // Tight 6 GiB cgroup -> reserve 4 GiB -> only 2 GiB usable (below envelope/2 = 3 GiB)
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(6 * GIB), None, 1, 0),
            2 * GIB
        );
        // Very tight 3 GiB container -> 0 usable
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(3 * GIB), None, 1, 0),
            0
        );
        // Explicit LUNATIC_HOST_KV_MB overrides default cap and divides across ranks
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(128 * GIB), Some(40_960), 2, 0),
            20_480 << 20
        );
        assert_eq!(
            compute_host_kv_budget_from_envelope(Some(128 * GIB), Some(0), 1, 0),
            0
        );
    }

    #[test]
    fn cgroup_headroom_subtracts_reclaimable_file_cache() {
        const GIB: usize = 1usize << 30;
        // 85 GiB cgroup filled with 80 GiB of reclaimable file cache + 4 GiB anon => 81 GiB headroom.
        assert_eq!(
            cgroup_headroom_from_stats(85 * GIB, 84 * GIB, 80 * GIB),
            81 * GIB
        );
        // Unlimited cgroup v1 sentinel (>= 2^62) reports 0 (no limit).
        assert_eq!(
            cgroup_headroom_from_stats(1usize << 62, 10 * GIB, 5 * GIB),
            0
        );
        // Reclaimable > usage saturates cleanly at full limit.
        assert_eq!(
            cgroup_headroom_from_stats(64 * GIB, 4 * GIB, 8 * GIB),
            64 * GIB
        );
    }
}
