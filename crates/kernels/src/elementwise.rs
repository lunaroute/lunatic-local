//! Elementwise/norm op dispatch over elementwise.comp: one pipeline per
//! (buffer binding set), op + shape via push constants. Math mirrors
//! crates/model/src/cpu.rs 1:1 (see the parity test).
use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const ELEM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/elementwise.spv"));

pub const RMS_NORM: u32 = 0;
pub const SILU: u32 = 1;
pub const SILU_MUL: u32 = 2;
pub const ADD: u32 = 3;
pub const SIGMUL: u32 = 4;
pub const ALPHA_BETA: u32 = 5;
pub const GATED_NORM: u32 = 6;
pub const L2_GROUP: u32 = 7;
pub const ROPE: u32 = 8;
pub const ARGMAX: u32 = 9;
pub const CONV: u32 = 10;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Push {
    pub op: u32,
    pub n: u32,
    pub p0: f32,
    pub p1: f32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
}

pub fn push(op: u32, n: u32, p0: f32, p1: f32, a0: u32, a1: u32, a2: u32) -> Vec<u8> {
    bytemuck::bytes_of(&Push { op, n, p0, p1, a0, a1, a2 }).to_vec()
}

pub const HEAD_NORM: u32 = 11;
pub const UNSPLIT: u32 = 12;
pub const RMS_NORM_OUT: u32 = 13;
pub const QUANT: u32 = 14;
pub const RMS_NORM_QUANT: u32 = 19;
pub const GATED_NORM_QUANT: u32 = 20;
pub const SILU_MUL_QUANT: u32 = 21;
pub const SIGMUL_QUANT: u32 = 22;
pub const ADD_RMS_NORM_QUANT: u32 = 23;
pub const GEMV_Q8_ROW: u32 = 24;
pub const PF_RMS_NORM_F16: u32 = 25;
pub const PF_GDN_AB_CONV: u32 = 26;
pub const PF_GDN_GATE_F16: u32 = 27;
pub const PF_SWIGLU_F16: u32 = 28;
pub const PF_ATTN_PREP_KV: u32 = 29;
pub const PF_BATCH_ARGMAX: u32 = 30;
pub const M1_ATTN_PREP_KV: u32 = 31;
pub const CONV_AB: u32 = 32;
pub const PF_PACK_TAP_F16: u32 = 33;

/// One pipeline with the five bindings fixed at creation: A, B, W, V, OUT (+ optional Y_add, pos_buf on Metal).
pub struct Elem {
    pub pipe: Pipe,
}

impl Elem {
    pub fn new(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf) -> Result<Self> {
        Ok(Elem {
            pipe: gpu.new_pipe(ELEM_SPV, &[a, b, w, v, out], 28, 256, &[])?,
        })
    }

    pub fn new_ext(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf, y_add: &Buf, pos_buf: &Buf) -> Result<Self> {
        Ok(Elem {
            pipe: gpu.new_pipe(ELEM_SPV, &[a, b, w, v, out, y_add, pos_buf], 28, 256, &[])?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_ext8(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf, y_add: &Buf, pos_buf: &Buf, ext7: &Buf) -> Result<Self> {
        Ok(Elem {
            pipe: gpu.new_pipe(ELEM_SPV, &[a, b, w, v, out, y_add, pos_buf, ext7], 28, 256, &[])?,
        })
    }

    /// Workgroup count for an op.
    pub fn groups(op: u32, n: u32, a0: u32) -> u32 {
        match op {
            SILU | SILU_MUL | ADD | SIGMUL | CONV | UNSPLIT => n.div_ceil(256),
            SILU_MUL_QUANT | SIGMUL_QUANT => n.div_ceil(256),
            QUANT => (n / 32).div_ceil(256),
            RMS_NORM | RMS_NORM_OUT | RMS_NORM_QUANT | ARGMAX => 1,
            ALPHA_BETA => a0.div_ceil(256),
            GATED_NORM | GATED_NORM_QUANT | L2_GROUP | ROPE => a0, // one workgroup per head/group
            _ => 1,
        }
    }
}
