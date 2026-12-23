//! Vulkan kernel descriptors for Nemotron 3.5 Transcribe (PEE audio encoder + speaker fusion).
//!
//! Shaders are RDNA Wave32 WMMA (`pee_attn_d128`, `nemotron_pee_ops`); the PEE matrix products
//! reuse `qwen4_mm` (F16 weights, F16 activations) and LayerNorm/im2col reuse `whisper_ops`.
//! Bindings and push constants are documented in the shader sources.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

#[cfg(not(target_os = "macos"))]
pub const NEMOTRON_PEE_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_pee_ops.spv"));
#[cfg(not(target_os = "macos"))]
pub const PEE_ATTN_D128_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pee_attn_d128.spv"));
#[cfg(not(target_os = "macos"))]
pub const PEE_MM_RNE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_f16_rne_wmma.spv"));

/// QKV split + optional per-head Q/K LayerNorm + NeoX partial half-split RoPE.
pub const PEE_OP_QKV_NORM_ROPE: u32 = 0;
/// Speaker-cache pooling + threshold + diarizer kernel injection + ASR LayerNorm (in place).
pub const PEE_OP_FUSE_INPLACE_F16: u32 = 1;
/// F16 + F32 bias -> F32 conversion.
pub const PEE_OP_F16_BIAS_TO_F32: u32 = 2;

/// Queries per workgroup of the PEE Dh=128 attention kernel.
pub const PEE_ATTN_ROWS: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcPee {
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub f0: f32,
    pub f1: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn pee_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcPee { a0, a1, a2, a3, a4, a5, f0, f1 }).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_pee_op(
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
    return gpu.new_pipe_sg(
        NEMOTRON_PEE_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcPee>() as u32,
        wg,
        &[(0, op), (2, wg)],
        32,
    );
    #[cfg(target_os = "macos")]
    {
        let _ = (gpu, op, wg, b0, b1, b2, b3, b4, b5, b6);
        anyhow::bail!("Nemotron 3.5 Transcribe PEE kernels are Vulkan (RDNA WMMA) only")
    }
}

/// F16x16 WMMA GEMM with F16 output rounded to nearest even (matching CUDA/torch), used by the
/// PEE encoder so every F16 conversion in the audio path matches the reference.
pub fn pipe_pee_mm(gpu: &Gpu, l: crate::nemotron3_diar::DiarMmL, w: &Buf, x: &Buf, y: &Buf, dummy: &Buf) -> Result<Pipe> {
    use crate::qwen4::{PcQ4Mm, Q4_MM_F16};
    #[cfg(not(target_os = "macos"))]
    return gpu.new_pipe_sg(
        PEE_MM_RNE_SPV,
        &[w, dummy, x, y, dummy, dummy],
        std::mem::size_of::<PcQ4Mm>() as u32,
        l.wg,
        &[
            (0, Q4_MM_F16),
            (1, 1),
            (2, 1),
            (3, l.bm),
            (4, l.bn),
            (5, l.wg),
            (6, 0),
            (7, l.sg_m),
            (8, u32::from(l.swap)),
        ],
        32,
    );
    #[cfg(target_os = "macos")]
    {
        let _ = (gpu, l, w, x, y, dummy);
        anyhow::bail!("PEE GEMM is Vulkan (RDNA WMMA) only")
    }
}

/// Bidirectional Wave32 FlashAttention for the PEE ASR branch (Dh = 128), same push constants
/// as Whisper: a0 = L, a1 = H, a2 = d (0 -> 128), a3 = keys (0 -> L), f0 = softmax scale.
pub fn pipe_pee_attn(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, y: &Buf) -> Result<Pipe> {
    #[cfg(not(target_os = "macos"))]
    {
        use crate::whisper::PcWhisper;
        gpu.new_pipe_sg(
            PEE_ATTN_D128_SPV,
            &[q, k, v, y],
            std::mem::size_of::<PcWhisper>() as u32,
            64,
            &[(2, 64)],
            32,
        )
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (gpu, q, k, v, y);
        anyhow::bail!("PEE Dh=128 attention is Vulkan (RDNA WMMA) only")
    }
}
