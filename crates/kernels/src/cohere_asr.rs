//! Vulkan and Metal kernel descriptors for Cohere Transcribe 2.0 (Nano & Full).

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const COHERE_ASR_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cohere_asr_ops.spv"));

pub const COHERE_OP_SUB_CONV0: u32 = 0;
pub const COHERE_OP_SUB_DW_PW: u32 = 1;
pub const COHERE_OP_RMS_NORM_F16: u32 = 2;
pub const COHERE_OP_SWIGLU_BIAS_F16: u32 = 3;
pub const COHERE_OP_RES_ADD_BIAS: u32 = 4;
pub const COHERE_OP_ENC_QKV_NORM_ROPE: u32 = 5;
pub const COHERE_OP_ENC_ATTN: u32 = 6;
pub const COHERE_OP_CONV_GLU_DW_SILU: u32 = 7;
pub const COHERE_OP_CROSS_KV_PREP: u32 = 8;
pub const COHERE_OP_DEC_EMBED: u32 = 9;
pub const COHERE_OP_DEC_RMS_NORM_Q8: u32 = 10;
pub const COHERE_OP_DEC_SELF_ATTN: u32 = 11;
pub const COHERE_OP_DEC_CROSS_ATTN: u32 = 12;
pub const COHERE_OP_DEC_SWIGLU_Q8: u32 = 13;
pub const COHERE_OP_DEC_F16_GEMV: u32 = 14;
pub const COHERE_OP_DEC_ARGMAX: u32 = 15;
pub const COHERE_OP_DEC_QUANT_Q8: u32 = 16;
pub const COHERE_OP_DEC_RES_ADD: u32 = 17;
pub const COHERE_OP_DEC_Q4_GEMV: u32 = 18;
pub const COHERE_OP_SUB_BIAS_SILU: u32 = 19;
pub const COHERE_OP_DEC_Q4_1_GEMV: u32 = 20;
pub const COHERE_OP_DEC_Q5_0_GEMV: u32 = 21;
pub const COHERE_OP_DEC_BF16_GEMV: u32 = 22;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcCohereAsr {
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn cohere_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcCohereAsr { a0, a1, a2, a3, a4, a5, f0, f1 }).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_cohere_op_spec(
    gpu: &Gpu,
    op: u32,
    spec1: u32,
    wg: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
) -> Result<Pipe> {
    #[cfg(not(target_os = "macos"))]
    if op == COHERE_OP_ENC_ATTN {
        anyhow::ensure!(wg == 64 && matches!(spec1, 64 | 96 | 160), "ASR attention requires head dimension 64, 96 or 160");
        if gpu.coopmat.f16_m == 8 {
            return gpu.new_pipe_sg(
                include_bytes!(concat!(env!("OUT_DIR"), "/asr_attn_xmx.spv")),
                &[b0, b1, b2, b3, b4], std::mem::size_of::<PcCohereAsr>() as u32,
                32, &[(0, op), (1, spec1), (2, 32)], 16,
            );
        }
    }
    gpu.new_pipe_sg(
        COHERE_ASR_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcCohereAsr>() as u32,
        wg,
        #[cfg(target_os = "macos")]
        &[(0, op), (1, spec1)],
        #[cfg(not(target_os = "macos"))]
        &[(0, op), (1, spec1), (2, wg)],
        32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_cohere_op(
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
    pipe_cohere_op_spec(gpu, op, 160, wg, b0, b1, b2, b3, b4, b5, b6)
}
