//! Native Apple Silicon Metal engine for Caramel-2. Weights are imported zero-copy from the
//! safetensors mmaps (BF16, widened in-kernel); activations are FP32. See `caramel.metal` for
//! the ops and `docs/superpowers/specs/2026-12-26-caramel2-metal-design.md` for the design.

use crate::caramel::{config::CaramelConfig, tables, weights::CaramelWeights};
use anyhow::{Context, Result};

mod engine;
mod vocoder;
pub use engine::CaramelGpu;
pub use vocoder::CaramelVocoderGpu;
use std::path::Path;
use vk::{Buf, Gpu, Item, Pipe};

pub const MSL: &str = include_str!("../caramel.metal");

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

/// Op ids of `caramel.metal` (`#define OP`).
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
}

impl COps {
    /// Threadgroup size each op is compiled and dispatched with.
    pub fn local(self) -> u32 {
        match self {
            COps::Linear | COps::Rope => 128,
            COps::Attn => 32,
            _ => 256,
        }
    }

    /// Shader source with this op selected, optionally after extra `#define` lines (NAX tests).
    pub fn source(self, defines: &str) -> String {
        format!("{defines}#define OP {}\n{MSL}", self as u32)
    }
}

/// Compile one op bound to `bufs` (buffers are fixed per pipeline, as `vk::Gpu::native_pipe` requires).
pub fn compile_op(gpu: &Gpu, op: COps, bufs: &[&Buf], defines: &str) -> Result<Pipe> {
    gpu.native_pipe(&op.source(defines), bufs, std::mem::size_of::<CaramelParams>() as u32, op.local())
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

/// 2D grid `(gx, gy)` for a `Linear` dispatch:
/// `m == 1`:                    `(ceil(n/8), 1)` (2 output rows per simdgroup, 8 rows per 128-thread tg);
/// `m > 1 && n <= 1024 && k >= 2048`: `(ceil(n/32), ceil(m/32))` (BM=32 doubles occupancy on o_proj/down_proj);
/// otherwise `m > 1`:           `(ceil(n/64), ceil(m/32))` (BM=64, BN=32).
pub fn linear_grid(m: usize, k: usize, n: usize) -> (u32, u32) {
    if m == 1 {
        ((n as u32).div_ceil(8), 1)
    } else if n <= 1024 && k >= 2048 {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(32))
    } else {
        ((n as u32).div_ceil(64), (m as u32).div_ceil(32))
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


