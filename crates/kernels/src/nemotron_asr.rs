//! Vulkan and Metal kernel descriptors for NVIDIA Nemotron 3.5 ASR Streaming 0.6B.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const NEMOTRON_ASR_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_asr_ops.spv"));

pub const NEM_OP_SUB_CONV0: u32 = 0;
pub const NEM_OP_SUB_DW: u32 = 1;
pub const NEM_OP_SUB_BIAS_SILU: u32 = 2;
pub const NEM_OP_LAYERNORM_F16: u32 = 3;
pub const NEM_OP_SILU_F16: u32 = 4;
pub const NEM_OP_RES_ADD_F16: u32 = 5;
pub const NEM_OP_CONV_GLU_CAUSAL: u32 = 6;
pub const NEM_OP_LN_SILU_F16: u32 = 7;
pub const NEM_OP_REL_ATTN: u32 = 8;
pub const NEM_OP_BIAS_RELU_F16: u32 = 9;
pub const NEM_OP_BIAS_F32: u32 = 10;
pub const NEM_OP_JOINT_HEAD_F16: u32 = 11;
pub const NEM_OP_JOINT_ARGMAX: u32 = 12;
pub const NEM_OP_LSTM_GATES_F16: u32 = 13;
pub const NEM_OP_LSTM_UPDATE: u32 = 14;
pub const NEM_OP_DEC_PROJ_F16: u32 = 15;
pub const NEM_OP_MAMBA2_STEP: u32 = 16;
pub const NEM_OP_JOINT_HEAD_Q4_1: u32 = 17;
pub const NEM_OP_LSTM_GATES_Q4_1: u32 = 18;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNemotronAsr {
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn nem_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcNemotronAsr { a0, a1, a2, a3, a4, a5, f0, f1 }).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nem_op(
    gpu: &Gpu,
    op: u32,
    wg: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe_sg(
        NEMOTRON_ASR_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcNemotronAsr>() as u32,
        wg,
        #[cfg(target_os = "macos")]
        &[(0, op)],
        #[cfg(not(target_os = "macos"))]
        &[(0, op), (2, wg)],
        32,
    )
}
