//! Native Linux Vulkan engine for Caramel-2: FP32 activations and arena, BF16 weights widened
//! in-kernel, FP32 accumulation. A port of the Metal engine (`crates/model/src/caramel_gpu/`).
//! Kernels (`kernels::caramel_vk`): `caramel_vk.comp` (core ops, `OP` + workgroup size as
//! specialization constants), `caramel_voc.comp` (vocoder ops 16..20, no shared memory),
//! `caramel_xmx.comp` (Linear on Intel XMX `8x16x16` F16 cooperative matrices; exact FP32 GEMV for
//! M <= 4, FP32-accumulating F16 tile for M > 4).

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
            COps::Linear | COps::Rope => 128,
            COps::Attn => 32,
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
    if op == COps::Linear && linear_uses_xmx(gpu) {
        // Intel Xe2/Xe3 XMX: 8x16x16 F16 cooperative matrices on 16-lane subgroups.
        return gpu
            .new_pipe_sg(
                kernels::caramel_vk::CARAMEL_XMX_SPV,
                &b[..6],
                std::mem::size_of::<CaramelParams>() as u32,
                128,
                &[],
                16u32,
            )
            .with_context(|| "compile caramel XMX linear op".to_string());
    }
    if op == COps::Linear && linear_uses_wmma(gpu) {
        // AMD RDNA 3/3.5 WMMA: 16x16x16 F16 cooperative matrices on 32-lane subgroups.
        return gpu
            .new_pipe_sg(
                kernels::caramel_vk::CARAMEL_WMMA_SPV,
                &b[..6],
                std::mem::size_of::<CaramelParams>() as u32,
                128,
                &[],
                32u32,
            )
            .with_context(|| "compile caramel WMMA linear op".to_string());
    }
    let spv = match op {
        COps::VocSnake | COps::VocDwConv | COps::VocPwConv | COps::VocConvT | COps::VocOutConv => kernels::caramel_vk::CARAMEL_VOC_SPV,
        _ => kernels::caramel_vk::CARAMEL_VK_SPV,
    };
    gpu.new_pipe(
        spv,
        &b[..6],
        std::mem::size_of::<CaramelParams>() as u32,
        local,
        &[(0, op as u32), (1, local)],
    )
    .with_context(|| format!("compile caramel op {op:?}"))
}

/// True when `compile_op` routes `Linear` to the XMX cooperative-matrix kernel (`8x16x16` F16
/// tiles on 16-lane subgroups; exact FP32 GEMV for `M <= 4`, 32x32 tile above). `LUNATIC_CARAMEL_XMX=0`
/// keeps the FP32 SIMD kernel everywhere.
pub fn linear_uses_xmx(gpu: &Gpu) -> bool {
    gpu.coopmat.supported
        && gpu.coopmat.f16_m == 8
        && std::env::var("LUNATIC_CARAMEL_XMX").map(|v| v != "0").unwrap_or(true)
}

/// True when `compile_op` routes `Linear` to the RDNA 3/3.5 WMMA cooperative-matrix kernel
/// (`16x16x16` F16 tiles on 32-lane subgroups; exact FP32 GEMV for `M <= 4`, 32x32 tile above).
/// `LUNATIC_CARAMEL_WMMA=0` keeps the FP32 SIMD kernel everywhere.
pub fn linear_uses_wmma(gpu: &Gpu) -> bool {
    gpu.coopmat.supported
        && gpu.coopmat.f16_m == 16
        && gpu.subgroup.1 <= 32
        && gpu.subgroup.2 >= 32
        && std::env::var("LUNATIC_CARAMEL_WMMA").map(|v| v != "0").unwrap_or(true)
}

/// True when `Linear` uses either XMX or RDNA WMMA cooperative-matrix tiles.
pub fn linear_uses_coopmat(gpu: &Gpu) -> bool {
    linear_uses_xmx(gpu) || linear_uses_wmma(gpu)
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

/// 2D grid `(gx, gy)` for the FP32 SIMD `Linear` op (128-thread workgroups):
/// `m == 1`: `(ceil(n/8), 1)` (8 output rows per workgroup, 16 threads per row);
/// `m > 1`:  `(ceil(n/32), ceil(m/32))` (32 output rows x 32 tokens per workgroup).
pub fn linear_grid(m: usize, _k: usize, n: usize) -> (u32, u32) {
    if m == 1 {
        ((n as u32).div_ceil(8), 1)
    } else {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(32))
    }
}

/// Active `Linear` kernel backend for the current Vulkan device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinearMode {
    Simd,
    Xmx,
    Wmma,
}

/// Select the `Linear` kernel mode (`Xmx` on Intel Xe, `Wmma` on AMD RDNA 3/3.5, else `Simd`).
pub fn linear_mode(gpu: &Gpu) -> LinearMode {
    if linear_uses_xmx(gpu) {
        LinearMode::Xmx
    } else if linear_uses_wmma(gpu) {
        LinearMode::Wmma
    } else {
        LinearMode::Simd
    }
}

/// Grid for `Linear` matching `linear_mode(gpu)`:
/// - `Simd`: `(ceil(n/8), 1)` for `m == 1`, `(ceil(n/32), ceil(m/32))` otherwise.
/// - `Xmx`:  `(ceil(n/8), 1)` for `m <= 4`, `(ceil(n/32), ceil(m/32))` otherwise.
/// - `Wmma`: `(ceil(n/8), 1)` for `m <= 4`, token-major `(ceil(m/64), ceil(n/64))` otherwise.
pub fn linear_grid_mode(m: usize, k: usize, n: usize, mode: LinearMode) -> (u32, u32) {
    match mode {
        LinearMode::Simd => linear_grid(m, k, n),
        LinearMode::Xmx => {
            if m <= 4 {
                ((n as u32).div_ceil(8), 1)
            } else {
                ((n as u32).div_ceil(32), (m as u32).div_ceil(32))
            }
        }
        LinearMode::Wmma => {
            if m <= 4 {
                ((n as u32).div_ceil(8), 1)
            } else if m <= 32 {
                ((n as u32).div_ceil(32), 1)
            } else {
                ((m as u32).div_ceil(64), (n as u32).div_ceil(64))
            }
        }
    }
}

/// Grid for `Linear` when `xmx` is selected: the XMX kernel runs the exact FP32 small-M GEMV
/// path for `M <= 4` (`ceil(n/8)` workgroups) and the 32x32 cooperative-matrix tile above it.
pub fn linear_grid_xmx(m: usize, _k: usize, n: usize, xmx: bool) -> (u32, u32) {
    linear_grid_mode(m, _k, n, if xmx { LinearMode::Xmx } else { LinearMode::Simd })
}

/// Dispatch an op with its push constants (1D grid).
pub fn dispatch<'a>(pipe: &'a Pipe, p: &'a CaramelParams, groups: u32) -> Item<'a> {
    Item::Dispatch(pipe, bytemuck::bytes_of(p), groups)
}

/// Dispatch an op with a 2D grid and explicit `barrier_before`.
pub fn dispatch2<'a>(pipe: &'a Pipe, p: &'a CaramelParams, gx: u32, gy: u32, barrier: bool) -> Item<'a> {
    Item::Dispatch2(pipe, bytemuck::bytes_of(p), gx, gy, barrier)
}


