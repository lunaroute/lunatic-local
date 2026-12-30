//! Native Linux Vulkan engine for Caramel-2 (`crates/vk/shaders/caramel_vk.comp`): FP32
//! activations and arena, BF16 weights widened in-kernel, FP32 accumulation. A port of the Metal
//! engine (`crates/model/src/caramel_gpu/`) with the F32-only op set and one SPIR-V module
//! (`kernels::caramel_vk::CARAMEL_VK_SPV`, `OP` + workgroup size as specialization constants).

use crate::caramel::{config::CaramelConfig, tables};
use anyhow::{Context, Result};

mod engine;
mod vocoder;
pub use engine::CaramelVk;
pub use vocoder::CaramelVocoderGpu;
use std::path::Path;
use vk::{Buf, Gpu, Item, Pipe};

/// Push constants shared by every op (see `Params` in `caramel.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CaramelParams {
    pub n0: u32,
    pub n1: u32,
    pub n2: u32,
    pub n3: u32,
    pub n4: u32,
    pub n5: u32,
    /// Offsets into the FP32 activation arena (`o0..o4`) or into the u32 aux buffer (`o4`/`o2` per op).
    pub o0: u32,
    pub o1: u32,
    pub o2: u32,
    pub o3: u32,
    pub o4: u32,
    pub f0: f32,
    pub f1: f32,
}

impl CaramelParams {
    pub fn new(n0: usize, n1: usize, n2: usize, n3: usize) -> Self {
        Self { n0: n0 as u32, n1: n1 as u32, n2: n2 as u32, n3: n3 as u32, n4: 0, n5: 0, o0: 0, o1: 0, o2: 0, o3: 0, o4: 0, f0: 0.0, f1: 0.0 }
    }
    pub fn offsets(mut self, o0: usize, o1: usize, o2: usize, o3: usize, o4: usize) -> Self {
        self.o0 = o0 as u32;
        self.o1 = o1 as u32;
        self.o2 = o2 as u32;
        self.o3 = o3 as u32;
        self.o4 = o4 as u32;
        self
    }
}

/// Op ids of `caramel_vk.comp` (`OP` specialization constant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum COps {
    Linear = 0,
    Rmsnorm = 1,
    Rope = 2,
    KvWrite = 3,
    Attn = 4,
    Swiglu = 5,
    Add = 6,
    Silu = 7,
    Fsq = 8,
    FlowUpdate = 9,
    SeqBuild = 10,
    Concat2 = 11,
    Embed = 12,
    BuildRows = 13,
    Concat2Rows = 14,
    CopyStrided = 15,
    VocSnake = 16,
    VocDwConv = 17,
    VocPwConv = 18,
    VocConvT = 19,
    VocOutConv = 20,
    GateUpSwiglu = 21,
    QkvProj = 22,
}

impl COps {
    /// Workgroup size each op is compiled and dispatched with (`WG` specialization constant 1).
    pub fn local(self) -> u32 {
        match self {
            COps::Linear | COps::Rope | COps::Attn => 128,
            _ => 256,
        }
    }
}

/// Compile one op bound to `bufs` (4 fixed bindings: the arena plus three typeless views; missing
/// slots are padded with `bufs[0]`).
pub fn compile_op(gpu: &Gpu, op: COps, bufs: &[&Buf], _defines: &str) -> Result<Pipe> {
    // Fixed 6-buffer descriptor set: 0 = f32 arena, 1..3 = typeless views (weights / f32 tables /
    // u32 aux), 4 = vec4 weight view, 5 = vec4 arena view. Unused slots are padded with `bufs[0]`.
    let mut b: Vec<&Buf> = bufs.to_vec();
    while b.len() < 6 {
        b.push(bufs[0]);
    }
    let local = op.local();
    gpu.new_pipe(
        kernels::caramel_vk::CARAMEL_VK_SPV,
        &b[..6],
        std::mem::size_of::<CaramelParams>() as u32,
        local,
        &[(0, op as u32), (1, local)],
    )
    .with_context(|| format!("compile caramel op {op:?}"))
}

pub fn alloc_f32(gpu: &Gpu, len: usize) -> Result<Buf> {
    gpu.alloc((len * 4) as u64)
}

pub fn upload_f32(gpu: &Gpu, v: &[f32]) -> Result<Buf> {
    let b = gpu.alloc((v.len() * 4) as u64)?;
    gpu.write_buf(&b, bytemuck::cast_slice(v))?;
    Ok(b)
}

/// Write into an existing buffer at a float offset.
pub fn write_f32_at(gpu: &Gpu, buf: &Buf, elem_off: usize, v: &[f32]) -> Result<()> {
    gpu.write_buf_at(buf, (elem_off * 4) as u64, bytemuck::cast_slice(v))
}

pub fn write_u32_at(gpu: &Gpu, buf: &Buf, elem_off: usize, v: &[u32]) -> Result<()> {
    gpu.write_buf_at(buf, (elem_off * 4) as u64, bytemuck::cast_slice(v))
}

pub fn alloc_u32(gpu: &Gpu, len: usize) -> Result<Buf> {
    gpu.alloc((len * 4) as u64)
}

pub fn upload_u32(gpu: &Gpu, v: &[u32]) -> Result<Buf> {
    let b = gpu.alloc((v.len() * 4) as u64)?;
    gpu.write_buf(&b, bytemuck::cast_slice(v))?;
    Ok(b)
}

pub fn upload_bytes(gpu: &Gpu, v: &[u8]) -> Result<Buf> {
    let b = gpu.alloc(v.len() as u64)?;
    gpu.write_buf(&b, v)?;
    Ok(b)
}

pub fn read_f32(gpu: &Gpu, b: &Buf, len: usize) -> Result<Vec<f32>> {
    read_f32_at(gpu, b, 0, len)
}

pub fn read_f32_at(gpu: &Gpu, b: &Buf, elem_off: usize, len: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; len];
    gpu.read_buf_at(b, (elem_off * 4) as u64, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}


/// RoPE tables `(cos, sin)` as device buffers for `cache_len` rows.
pub fn upload_rope(gpu: &Gpu, cache_len: usize, cfg: &CaramelConfig) -> Result<(Buf, Buf)> {
    let (cos, sin) = tables::rope_table(cache_len, 128, cfg.backbone.rope_theta, &cfg.backbone.rope_short_factor)?;
    Ok((upload_f32(gpu, &cos)?, upload_f32(gpu, &sin)?))
}

/// 2D grid `(gx, gy)` for a `Linear` dispatch (default `BM = 64`):
/// `m == 1`: `(ceil(n/8), 1)` (2 output rows per simdgroup, 8 rows per 128-thread tg);
/// `m > 1`:  `(ceil(n/64), ceil(m/32))`.
pub fn linear_grid(m: usize, _k: usize, n: usize) -> (u32, u32) {
    if m == 1 {
        ((n as u32).div_ceil(8), 1)
    } else {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(32))
    }
}

pub fn linear_grid_bm(m: usize, n: usize, bm: u32) -> (u32, u32) {
    if m == 1 {
        ((n as u32).div_ceil(8), 1)
    } else {
        ((n as u32).div_ceil(bm), (m as u32).div_ceil(32))
    }
}

/// Dispatch an op with its push constants (1D grid).
pub fn dispatch<'a>(pipe: &'a Pipe, p: &'a CaramelParams, groups: u32) -> Item<'a> {
    Item::Dispatch(pipe, bytemuck::bytes_of(p), groups)
}

/// Dispatch an op with a 2D grid and explicit `barrier_before`.
pub fn dispatch2<'a>(pipe: &'a Pipe, p: &'a CaramelParams, gx: u32, gy: u32, barrier: bool) -> Item<'a> {
    Item::Dispatch2(pipe, bytemuck::bytes_of(p), gx, gy, barrier)
}


