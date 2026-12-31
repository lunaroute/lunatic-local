//! Safe Rust wrapper around the Apple Neural Engine (ANE) Objective-C++ runtime bridge
//! (`objc/ane_rt.{h,mm}`) for overlapped GPU + ANE prefill FFN execution on Apple Silicon.

use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr, CString};

use crate::metal::{LmtlDevice, LmtlEvent, SharedEventRef};
use crate::{Buf, Gpu};

#[repr(C)]
struct LaneProgram {
    _priv: [u8; 0],
}
#[repr(C)]
struct LaneBinding {
    _priv: [u8; 0],
}
#[repr(C)]
struct LaneHandoff {
    _priv: [u8; 0],
}

unsafe extern "C" {
    fn lane_available(reason_out: *mut c_char, reason_cap: usize) -> i32;
    fn lane_surface_create(
        rows: u32,
        width: u32,
        is_fp16: u32,
        out_stride_bytes: *mut u32,
        out_alloc_bytes: *mut u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn lane_surface_destroy(iosurface_ref: *mut c_void);

    fn lane_program_create(
        mil_text: *const c_char,
        mil_len: usize,
        weights_blob: *const u8,
        weights_len: usize,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LaneProgram;
    fn lane_program_destroy(prog: *mut LaneProgram);
    fn lane_program_procedure(
        prog: *mut LaneProgram,
        fn_name: *const c_char,
        out_proc_idx: *mut u32,
    ) -> i32;
    fn lane_program_input_count(prog: *mut LaneProgram, proc_idx: u32) -> i32;
    fn lane_program_input_name(
        prog: *mut LaneProgram,
        proc_idx: u32,
        arg_idx: u32,
    ) -> *const c_char;

    fn lane_binding_create(
        prog: *mut LaneProgram,
        proc_idx: u32,
        input_surfaces: *const *mut c_void,
        n_inputs: u32,
        output_surface: *mut c_void,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LaneBinding;
    fn lane_binding_destroy(bind: *mut LaneBinding);

    fn lane_handoff_create(
        dev: *mut LmtlDevice,
        timeout_ms: u32,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut LaneHandoff;
    fn lane_handoff_destroy(h: *mut LaneHandoff);
    fn lane_handoff_event(h: *mut LaneHandoff) -> *mut LmtlEvent;
    fn lane_handoff_event_lane(h: *mut LaneHandoff, lane: u32) -> *mut LmtlEvent;
    fn lane_handoff_next(h: *mut LaneHandoff) -> u64;
    fn lane_handoff_next_lane(h: *mut LaneHandoff, lane: u32) -> u64;
    fn lane_handoff_enqueue_lane(
        h: *mut LaneHandoff,
        lane: u32,
        prog: *mut LaneProgram,
        bind: *mut LaneBinding,
        wait_val: u64,
        signal_val: u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lane_handoff_finish(
        h: *mut LaneHandoff,
        out_total_ms: *mut f64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn lane_handoff_retire(h: *mut LaneHandoff, reason: *const c_char);
    fn lane_handoff_retired(h: *mut LaneHandoff) -> i32;
}

fn cstr_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    Int8,
    Fp16,
}

impl Element {
    pub const fn bytes(self) -> u32 {
        match self {
            Element::Int8 => 1,
            Element::Fp16 => 2,
        }
    }

    pub const fn mil_type(self) -> &'static str {
        match self {
            Element::Int8 => "int8",
            Element::Fp16 => "fp16",
        }
    }
}

/// Returns `Ok(())` when the private `AppleNeuralEngine` interface is available and matches
/// all expected selectors, or `Err(reason)` otherwise.
pub fn check_available() -> Result<()> {
    let mut buf = [0 as c_char; 512];
    let ok = unsafe { lane_available(buf.as_mut_ptr(), buf.len()) };
    if ok == 1 {
        Ok(())
    } else {
        bail!("{}", cstr_from_buf(&buf))
    }
}

/// Zero-copy `IOSurface` shared between Metal (`buf`) and Apple Neural Engine (`raw_surface`).
pub struct AneSurface {
    raw_surface: *mut c_void,
    pub buf: Buf,
    pub element: Element,
    pub stride_bytes: u32,
}

unsafe impl Send for AneSurface {}
unsafe impl Sync for AneSurface {}

impl Drop for AneSurface {
    fn drop(&mut self) {
        if !self.raw_surface.is_null() {
            unsafe { lane_surface_destroy(self.raw_surface) };
            self.raw_surface = std::ptr::null_mut();
        }
    }
}

impl AneSurface {
    pub fn create(gpu: &Gpu, rows: u32, width: u32, element: Element) -> Result<Self> {
        let mut stride_bytes = 0u32;
        let mut alloc_bytes = 0u64;
        let mut err = [0 as c_char; 512];
        let raw_surface = unsafe {
            lane_surface_create(
                rows,
                width,
                u32::from(element == Element::Fp16),
                &mut stride_bytes,
                &mut alloc_bytes,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if raw_surface.is_null() {
            bail!("ANE surface create failed: {}", cstr_from_buf(&err));
        }
        let buf = match unsafe { gpu.wrap_iosurface(raw_surface, alloc_bytes) } {
            Ok(b) => b,
            Err(e) => {
                unsafe { lane_surface_destroy(raw_surface) };
                return Err(e);
            }
        };
        Ok(Self {
            raw_surface,
            buf,
            element,
            stride_bytes,
        })
    }

    pub fn mil_strides(&self, rows: u32) -> String {
        let stride = (self.stride_bytes / self.element.bytes()) as u64;
        let plane = (rows as u64) * stride;
        format!("[{plane}, {plane}, {stride}, 1]")
    }

    pub fn mil_buffer_type(&self, rows: u32, width: u32) -> String {
        format!(
            "tensor_buffer<{}, shape=[1, 1, {rows}, {width}], strides={}, interleave_factors=[1, 1, 1, 1]>",
            self.element.mil_type(),
            self.mil_strides(rows)
        )
    }
}

/// Builds a CoreML MIL `BLOBFILE` (`weights.bin`) containing one FP16 constant tensor at offset 64.
pub fn constant_blob_f16(values_f16_bits: &[u16]) -> Vec<u8> {
    const CONSTANT_OFFSET: usize = 64;
    const DATA_OFFSET: usize = 128;
    let data_bytes = std::mem::size_of_val(values_f16_bits);
    let mut blob = vec![0u8; DATA_OFFSET + data_bytes];
    blob[0..4].copy_from_slice(&1u32.to_le_bytes()); // blob count
    blob[4..8].copy_from_slice(&2u32.to_le_bytes()); // storage version
    blob[CONSTANT_OFFSET..CONSTANT_OFFSET + 4].copy_from_slice(&0xdeadbeefu32.to_le_bytes());
    blob[CONSTANT_OFFSET + 4..CONSTANT_OFFSET + 8].copy_from_slice(&1u32.to_le_bytes()); // fp16
    blob[CONSTANT_OFFSET + 8..CONSTANT_OFFSET + 16]
        .copy_from_slice(&(data_bytes as u64).to_le_bytes());
    blob[CONSTANT_OFFSET + 16..CONSTANT_OFFSET + 24]
        .copy_from_slice(&(DATA_OFFSET as u64).to_le_bytes());
    blob[DATA_OFFSET..].copy_from_slice(bytemuck::cast_slice(values_f16_bits));
    blob
}

pub const CONSTANT_BLOB_OFFSET: u64 = 64;

pub struct AneProgram {
    raw: *mut LaneProgram,
}

unsafe impl Send for AneProgram {}
unsafe impl Sync for AneProgram {}

impl Drop for AneProgram {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lane_program_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl AneProgram {
    pub fn compile_and_load(mil_text: &str, weights_blob: &[u8]) -> Result<Self> {
        let mut err = [0 as c_char; 1024];
        let raw = unsafe {
            lane_program_create(
                mil_text.as_ptr() as *const c_char,
                mil_text.len(),
                weights_blob.as_ptr(),
                weights_blob.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if raw.is_null() {
            bail!("ANE program compile/load failed: {}", cstr_from_buf(&err));
        }
        Ok(Self { raw })
    }

    pub fn procedure(&self, name: &str) -> Result<u32> {
        let cname = CString::new(name)?;
        let mut idx = 0u32;
        let rc = unsafe { lane_program_procedure(self.raw, cname.as_ptr(), &mut idx) };
        if rc != 0 {
            bail!("ANE program has no procedure named '{name}'");
        }
        Ok(idx)
    }

    pub fn input_names(&self, proc_idx: u32) -> Result<Vec<String>> {
        let count = unsafe { lane_program_input_count(self.raw, proc_idx) };
        if count < 0 {
            bail!("invalid ANE procedure index {proc_idx}");
        }
        let mut names = Vec::with_capacity(count as usize);
        for i in 0..(count as u32) {
            let ptr = unsafe { lane_program_input_name(self.raw, proc_idx, i) };
            if ptr.is_null() {
                bail!("null ANE input name at index {i}");
            }
            names.push(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned());
        }
        Ok(names)
    }

    pub fn bind(
        &self,
        proc_idx: u32,
        inputs: &[&AneSurface],
        output: &AneSurface,
    ) -> Result<AneBinding> {
        let in_ptrs: Vec<*mut c_void> = inputs.iter().map(|s| s.raw_surface).collect();
        let mut err = [0 as c_char; 512];
        let raw = unsafe {
            lane_binding_create(
                self.raw,
                proc_idx,
                in_ptrs.as_ptr(),
                in_ptrs.len() as u32,
                output.raw_surface,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if raw.is_null() {
            bail!("ANE binding failed: {}", cstr_from_buf(&err));
        }
        Ok(AneBinding { raw })
    }
}

pub struct AneBinding {
    raw: *mut LaneBinding,
}

unsafe impl Send for AneBinding {}
unsafe impl Sync for AneBinding {}

impl Drop for AneBinding {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lane_binding_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct AneHandoff {
    raw: *mut LaneHandoff,
}

unsafe impl Send for AneHandoff {}
unsafe impl Sync for AneHandoff {}

impl Drop for AneHandoff {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { lane_handoff_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl AneHandoff {
    pub fn new(gpu: &Gpu, timeout_ms: u32) -> Result<Self> {
        let mut err = [0 as c_char; 512];
        let raw = unsafe {
            lane_handoff_create(gpu.raw_device(), timeout_ms, err.as_mut_ptr(), err.len())
        };
        if raw.is_null() {
            bail!("ANE handoff create failed: {}", cstr_from_buf(&err));
        }
        Ok(Self { raw })
    }

    pub fn event(&self) -> SharedEventRef<'_> {
        SharedEventRef::from_raw(unsafe { lane_handoff_event(self.raw) })
    }

    pub fn event_lane(&self, lane: usize) -> SharedEventRef<'_> {
        SharedEventRef::from_raw(unsafe { lane_handoff_event_lane(self.raw, (lane & 1) as u32) })
    }

    pub fn next_value(&self) -> u64 {
        unsafe { lane_handoff_next(self.raw) }
    }

    pub fn next_value_lane(&self, lane: usize) -> u64 {
        unsafe { lane_handoff_next_lane(self.raw, (lane & 1) as u32) }
    }

    pub fn enqueue(
        &self,
        prog: &AneProgram,
        bind: &AneBinding,
        wait_val: u64,
        signal_val: u64,
    ) -> Result<()> {
        self.enqueue_lane(0, prog, bind, wait_val, signal_val)
    }

    pub fn enqueue_lane(
        &self,
        lane: usize,
        prog: &AneProgram,
        bind: &AneBinding,
        wait_val: u64,
        signal_val: u64,
    ) -> Result<()> {
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            lane_handoff_enqueue_lane(
                self.raw,
                (lane & 1) as u32,
                prog.raw,
                bind.raw,
                wait_val,
                signal_val,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("ANE enqueue failed: {}", cstr_from_buf(&err));
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<f64> {
        let mut total_ms = 0.0f64;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            lane_handoff_finish(self.raw, &mut total_ms, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("ANE handoff failed: {}", cstr_from_buf(&err));
        }
        Ok(total_ms)
    }

    pub fn retire(&self, reason: &str) {
        let c = CString::new(reason).ok();
        let ptr = c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe { lane_handoff_retire(self.raw, ptr) };
    }

    pub fn is_retired(&self) -> bool {
        unsafe { lane_handoff_retired(self.raw) != 0 }
    }
}
