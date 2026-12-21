//! Native Wave32 Vulkan and Apple Silicon Metal kernel descriptors for OpenAI Whisper (Large v3 & Large v3 Turbo).

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const WHISPER_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/whisper_ops.spv"));

pub const WHISP_OP_IM2COL_F16: u32 = 0;
pub const WHISP_OP_BIAS_GELU_F16: u32 = 1;
pub const WHISP_OP_CONV2_POS_INIT: u32 = 2;
pub const WHISP_OP_ENC_LAYERNORM_F16: u32 = 3;
pub const WHISP_OP_ENC_QKV_BIAS_SPLIT: u32 = 4;
/// Encoder FlashAttention, Dh = 64. Push: a0 = T, a1 = H, f0 = softmax scale. a3 is an optional key
/// count (0 = all T keys; otherwise keys at index >= a3 are masked) and works on Metal only. Off
/// macOS this op runs as Cohere's `COHERE_OP_ENC_ATTN`, which ignores a3 and reads a2 as the per-head
/// output stride (0 = the head size), so callers pass a2 = 0; a GLSL port of a caller that masks keys
/// must first add the key count to `encoderAttention` and `shortAttention` in `cohere_asr_ops.comp`.
pub const WHISP_OP_ENC_ATTN_D64: u32 = 5;
pub const WHISP_OP_CROSS_KV_SPLIT: u32 = 6;
pub const WHISP_OP_DEC_EMBED: u32 = 7;
pub const WHISP_OP_DEC_LAYERNORM_Q8: u32 = 8;
pub const WHISP_OP_DEC_SELF_ATTN_D64: u32 = 9;
pub const WHISP_OP_DEC_CROSS_ATTN_D64: u32 = 10;
pub const WHISP_OP_DEC_BIAS_GELU_Q8: u32 = 11;
pub const WHISP_OP_DEC_ADD_BIAS: u32 = 12;
pub const WHISP_OP_DEC_QUANT_Q8: u32 = 13;
pub const WHISP_OP_DEC_F16_GEMV_BIAS: u32 = 14;
pub const WHISP_OP_DEC_BF16_GEMV_BIAS: u32 = 15;
pub const WHISP_OP_DEC_Q4_0_GEMV_BIAS: u32 = 16;
pub const WHISP_OP_DEC_Q4_1_GEMV_BIAS: u32 = 17;
pub const WHISP_OP_DEC_Q5_0_GEMV_BIAS: u32 = 18;
pub const WHISP_OP_DEC_ARGMAX: u32 = 19;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcWhisper {
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn whisp_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcWhisper { a0, a1, a2, a3, a4, a5, f0, f1 }).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_whisp_op(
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
    #[cfg(not(target_os = "macos"))]
    {
        use crate::cohere_asr::*;
        // The same packed weights and bindings are used by both decoders.
        // Whisper additionally passes a bias flag in a2 for these projections.
        let shared = match op {
            WHISP_OP_ENC_ATTN_D64 => Some(COHERE_OP_ENC_ATTN),
            WHISP_OP_DEC_F16_GEMV_BIAS => Some(COHERE_OP_DEC_F16_GEMV),
            WHISP_OP_DEC_BF16_GEMV_BIAS => Some(COHERE_OP_DEC_BF16_GEMV),
            WHISP_OP_DEC_Q4_0_GEMV_BIAS => Some(COHERE_OP_DEC_Q4_GEMV),
            WHISP_OP_DEC_Q4_1_GEMV_BIAS => Some(COHERE_OP_DEC_Q4_1_GEMV),
            WHISP_OP_DEC_Q5_0_GEMV_BIAS => Some(COHERE_OP_DEC_Q5_0_GEMV),
            _ => None,
        };
        if let Some(id) = shared {
            return pipe_cohere_op_spec(gpu, id, 64, wg, b0, b1, b2, b3, b4, b5, b6);
        }
    }
    gpu.new_pipe_sg(
        WHISPER_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcWhisper>() as u32,
        wg,
        #[cfg(target_os = "macos")]
        &[(0, op)],
        #[cfg(not(target_os = "macos"))]
        &[(0, op), (2, wg)],
        32,
    )
}
