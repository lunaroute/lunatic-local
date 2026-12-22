//! Vulkan compute harness: device, host-memory import, pipeline + dispatch.
//! The kernel-level bandwidth work here was measured at 100-103.5 GB/s on the
//! Arc B390, against llama.cpp's 82 GB/s decode.

#[cfg(not(target_os = "macos"))]
mod device;
#[cfg(not(target_os = "macos"))]
mod expert_io;
#[cfg(not(target_os = "macos"))]
mod pipe;
#[cfg(target_os = "macos")]
mod metal;

#[cfg(not(target_os = "macos"))]
pub use device::{enumerate_devices, CoopMatCaps, Gpu, VkDeviceKind, VkDeviceProbe};
#[cfg(not(target_os = "macos"))]
pub use expert_io::GpuExpertIo;
#[cfg(not(target_os = "macos"))]
pub use pipe::{Buf, Item, Pipe, RecordedChain, RecordedCmd};

#[cfg(target_os = "macos")]
pub use metal::{Buf, CoopMatCaps, Gpu, GpuExpertIo, Item, Pipe, RecordedChain, RecordedCmd};

/// Contiguous NVMe -> GPU slot read descriptor (`16 KiB` aligned for direct DMA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LbaIoOp {
    pub file_off: u64,
    pub dst_off: u64,
    pub byte_len: usize,
}

/// Completion handle for an asynchronous `GpuExpertIo::submit_reads` batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuIoTicket(pub u64);

/// Completion handle for an asynchronous `Gpu::submit_recorded_async` / `Gpu::run_items_async` submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuCmdTicket(pub u64);

const BW_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bw_read.spv"));
pub const FLAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flag.spv"));

/// GPU<->CPU handshake pipes over a host-visible u32 flag buffer.
/// op 0 = signal (write), op 1 = wait (volatile spin). Both take 12-byte
/// pushes: {op, idx, val}. The flags buffer must be host-visible.
pub fn flag_pipes(gpu: &Gpu, flags: &Buf) -> anyhow::Result<(Pipe, Pipe)> {
    // the shader declares 6 bindings; ops 0/1 never touch the plane
    // bindings, but the set must be complete for ANV
    let b = &[flags, flags, flags, flags, flags, flags];
    let signal = gpu.new_pipe(FLAG_SPV, b, 12, 1, &[])?;
    let wait = gpu.new_pipe(FLAG_SPV, b, 12, 1, &[])?;
    Ok((signal, wait))
}

/// checksum pipe: FNV-hashes a line-sample of `plane` plus all of
/// `scales` into flags[idx]. The push is flag_push(2, idx, n) with
/// n = the plane's u32 word count (scales = n/8 words).
pub fn checksum_pipe(gpu: &Gpu, flags: &Buf, plane: &Buf, scales: &Buf) -> anyhow::Result<Pipe> {
    gpu.new_pipe(FLAG_SPV, &[flags, plane, scales], 12, 1, &[])
}

/// publish pipe (op 4): single-thread scalar copy plane+sa -> twins,
/// then hash the twins into flags[idx]. Push: flag_push(4, idx, words).
pub fn publish_pipe(
    gpu: &Gpu, flags: &Buf, plane: &Buf, sa: &Buf, twin: &Buf, twin_sa: &Buf,
) -> anyhow::Result<Pipe> {
    gpu.new_pipe(FLAG_SPV, &[flags, plane, sa, twin, twin_sa, flags], 12, 1, &[])
}

/// consume pipe (op 5): GPU-side copy of the CPU's staged rows
/// staging[split..rows) -> out[split..rows). The staging is read
/// VOLATILE (bypasses the GPU L2; the CPU's writes cannot invalidate
/// it — measured). Push: flag_push(5, split, rows).
pub fn consume_pipe(
    gpu: &Gpu, flags: &Buf, staging: &Buf, out: &Buf,
) -> anyhow::Result<Pipe> {
    gpu.new_pipe(FLAG_SPV, &[flags, flags, flags, out, flags, staging], 12, 1, &[])
}

/// flag push bytes: {op, idx, val}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FlagPush {
    pub op: u32,
    pub idx: u32,
    pub val: u32,
}

pub fn flag_push(op: u32, idx: u32, val: u32) -> Vec<u8> {
    bytemuck::bytes_of(&FlagPush { op, idx, val }).to_vec()
}

/// Streaming-read bandwidth over `bytes` with `threads` lanes. Returns seconds
/// per iteration, so the caller can turn it into GB/s.
pub fn probe_bw(gpu: &Gpu, bytes: u64, threads: u32) -> anyhow::Result<f64> {
    const LOCAL: u32 = 256;
    let src = gpu.alloc(bytes & !15)?;
    let n_vec4 = (bytes / 16) as u32;
    // fill so the reads cannot be optimised away or deduplicated
    unsafe {
        let s = src.as_slice_mut(bytes as usize);
        let mut x: u64 = 0x243F_6A88_85A3_08D3;
        for chunk in s.chunks_exact_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }
    let out = gpu.alloc(threads as u64 * 4)?;
    let pipe = gpu.new_pipe(BW_SPV, &[&src, &out], 8, LOCAL, &[(0, LOCAL)])?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pc {
        n_vec4: u32,
        n_threads: u32,
    }
    let pc = Pc { n_vec4, n_threads: threads };
    let groups = threads / LOCAL;
    gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 1)?;
    gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 5)
}

/// Bytes the device can see; used by the memory budget and by tests.
pub fn device_report() -> anyhow::Result<String> {
    Ok(Gpu::new()?.info())
}

/// True when `e` or anything in its chain is `VK_ERROR_DEVICE_LOST`. A lost device
/// never recovers: every later submit on it fails the same way.
#[cfg(not(target_os = "macos"))]
pub fn is_device_lost(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|c| c.downcast_ref::<ash::vk::Result>() == Some(&ash::vk::Result::ERROR_DEVICE_LOST))
}

#[cfg(target_os = "macos")]
pub fn is_device_lost(_e: &anyhow::Error) -> bool {
    false
}
