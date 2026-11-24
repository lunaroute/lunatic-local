//! Vulkan compute harness: device, host-memory import, pipeline + dispatch.
//! The kernel-level bandwidth work here was measured at 100-103.5 GB/s on the
//! Arc B390, against llama.cpp's 82 GB/s decode.

mod device;
mod pipe;

pub use device::Gpu;
pub use pipe::{Buf, Item, Pipe};

const BW_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bw_read.spv"));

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
