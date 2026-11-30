//! Inkling 2 Mini Vulkan kernels: dp4a Q8_0, expert-indexed dp4a NVFP4 + misc,
//! fused Inkling-2 elementwise/conv/depth-mix/loop-ctrl/router/SiTU/clip ops,
//! and on-the-fly relative-bias zero-sink f16-KV attention.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const GEMV_Q8_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_q8.spv"));
pub const GEMV_NVFP4_ID_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_nvfp4_id.spv"));
pub const GEMV_ID_MISC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_id_misc.spv"));
pub const INK_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_ops.spv"));
pub const INK_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn.spv"));

// ink_ops.comp op codes
pub const OP_RMS_NORM_W_QUANT: u32 = 0;
pub const OP_DEPTH_MIX: u32 = 1;
pub const OP_LOOP_PRE: u32 = 2;
pub const OP_GEMV_F32: u32 = 3;
pub const OP_LOOP_CTRL_UP: u32 = 4;
pub const OP_SHORT_CONV: u32 = 5;
pub const OP_L2_CLIP: u32 = 6;
pub const OP_HEAD_RMS_UNIT: u32 = 7;
pub const OP_SIGMOID_MUL_QUANT: u32 = 8;
pub const OP_ROUTER_TOP8: u32 = 9;
pub const OP_SITU_QUANT: u32 = 10;
pub const OP_PUSH_NORM: u32 = 11;
pub const OP_SOFTCAP_ARGMAX: u32 = 12;
pub const OP_COPY_F32: u32 = 13;
pub const OP_ARGMAX_REDUCE: u32 = 14;

// gemv_id_misc.comp FMT spec-const values
pub const MISC_Q5_0: u32 = 0;
pub const MISC_IQ4_NL: u32 = 1;
pub const MISC_IQ4_XS: u32 = 2;
pub const MISC_Q4_K: u32 = 3;
pub const MISC_Q5_K: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ8 {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNvfp4Id {
    pub n_rows: u32,
    pub n_blocks64: u32,
    pub act_stride_u32: u32,
    pub sa_stride: u32,
    pub apply_rw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcIdMisc {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub act_stride_u32: u32,
    pub sa_stride: u32,
    pub apply_rw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcInkOp {
    pub op: u32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn ink_op_push(op: u32, a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcInkOp { op, a0, a1, a2, a3, a4, f0, f1 }).to_vec()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcInkAttn {
    pub op: u32,
    pub use_frame: u32,
    pub pos: u32,
    pub ring_mask: u32,
    pub window: u32,
    pub extent: u32,
    pub slot_base: u32,
    pub n_kv: u32,
    pub gqa_rep: u32,
    pub kq_scale: f32,
}

pub fn pipe_q8(gpu: &Gpu, codes: &Buf, params: &Buf, q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
    gpu.new_pipe(GEMV_Q8_SPV, &[codes, params, q8, sa, out], 12, 256, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id(
    gpu: &Gpu,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe(
        GEMV_NVFP4_ID_SPV,
        &[codes, params, q8, sa, ids, w_scale, r_weight, out],
        20,
        256,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc(
    gpu: &Gpu,
    fmt: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe(
        GEMV_ID_MISC_SPV,
        &[codes, params, q8, sa, ids, r_weight, out],
        20,
        256,
        &[(0, fmt)],
    )
}

pub fn pipe_ink_op(gpu: &Gpu, b0: &Buf, b1: &Buf, b2: &Buf, b3: &Buf, b4: &Buf, b5: &Buf) -> Result<Pipe> {
    gpu.new_pipe(INK_OPS_SPV, &[b0, b1, b2, b3, b4, b5], 32, 256, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_attn(
    gpu: &Gpu,
    b0: &Buf,
    b1: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    rel_bias: &Buf,
    sinks: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe(INK_ATTN_SPV, &[b0, b1, k_cache, v_cache, rel_bias, sinks, out, frame], 40, 256, &[])
}
