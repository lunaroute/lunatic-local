//! Vulkan compute kernel descriptors for Qwen3-TTS-12Hz.
//!
//! Mirrors the Apple Silicon Metal TTS op table (`crates/model/src/qwen3_tts.metal`) across three
//! shader modules built from `crates/vk/shaders/tts_common.glsl`: `tts_ops.comp` (linear GEMVs,
//! norms, attention, activations; minimal static shared memory), `tts_conv.comp` (tiled causal and
//! transposed convolutions with shared-memory tiles) and `tts_sampler.comp` (on-GPU vocabulary
//! sampler). All pipelines bind eight storage buffers (binding 7 is the `FrameState` buffer or a
//! dummy); `op` and the workgroup size are specialization constants.

use anyhow::{bail, Result};
use vk::{Buf, Gpu, Pipe};

pub const TTS_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tts_ops.spv"));
pub const TTS_CONV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tts_conv.spv"));
pub const TTS_SAMPLER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tts_sampler.spv"));

/// Pick the shader module that owns `op` (split to keep large shared-memory arrays out of the
/// linear/norm pipelines, where occupancy matters).
fn tts_spv(op: u32) -> &'static [u8] {
    match op {
        TTS_OP_SAMPLER | TTS_OP_TALKER_SAMPLER => TTS_SAMPLER_SPV,
        TTS_OP_CAUSAL_CONV | TTS_OP_HIST_TAIL | TTS_OP_DW_CONV | TTS_OP_CONVT | TTS_OP_CONVT_OA
        | TTS_OP_CONV_TILED | TTS_OP_CONVT_OA_TILED | TTS_OP_CONVT_TILED => TTS_CONV_SPV,
        _ => TTS_OPS_SPV,
    }
}

pub const TTS_OP_F16_LINEAR: u32 = 0;
pub const TTS_OP_Q8_LINEAR: u32 = 1;
pub const TTS_OP_RMSNORM: u32 = 2;
pub const TTS_OP_QK_NORM_ROPE_KV: u32 = 3;
pub const TTS_OP_ATTN: u32 = 4;
pub const TTS_OP_SWIGLU: u32 = 5;
pub const TTS_OP_RES_ADD: u32 = 6;
pub const TTS_OP_EMBED_GATHER: u32 = 7;
pub const TTS_OP_RVQ_GATHER: u32 = 8;
pub const TTS_OP_RVQ_PROJ: u32 = 9;
pub const TTS_OP_CAUSAL_CONV: u32 = 10;
pub const TTS_OP_HIST_TAIL: u32 = 11;
pub const TTS_OP_DW_CONV: u32 = 12;
pub const TTS_OP_LAYERNORM: u32 = 13;
pub const TTS_OP_GELU: u32 = 14;
pub const TTS_OP_SNAKE: u32 = 15;
pub const TTS_OP_CONVT: u32 = 16;
pub const TTS_OP_CONVT_OA: u32 = 17;
pub const TTS_OP_CLAMP: u32 = 18;
pub const TTS_OP_SWA_SNAPSHOT: u32 = 19;
pub const TTS_OP_ADD_BIAS: u32 = 20;
pub const TTS_OP_SAMPLER: u32 = 21;
pub const TTS_OP_RES_ADD_RMSNORM: u32 = 22;
pub const TTS_OP_TEXT_GEMM: u32 = 23;
pub const TTS_OP_NEXT_EMBED: u32 = 24;
pub const TTS_OP_CONV_TILED: u32 = 25;
pub const TTS_OP_CONVT_OA_TILED: u32 = 26;
pub const TTS_OP_CONVT_TILED: u32 = 27;
pub const TTS_OP_COPY_LAST_ROW: u32 = 28;
pub const TTS_OP_ROPE_ATTN_FUSED: u32 = 30;
/// Talker C0 sampler: OP 21's algorithm over the full 3072-word Talker vocabulary with the
/// `[vocab-1024, vocab)` suppression window (EOS kept) and the signed repetition penalty.
pub const TTS_OP_TALKER_SAMPLER: u32 = 31;
/// Advance a `FrameState` in place (`pos += 1`, `hist_len = pos`), binding 7, one thread.
pub const TTS_OP_FRAME_ADVANCE: u32 = 32;

pub const TTS_N_BINDINGS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcTts {
    pub n0: u32,
    pub n1: u32,
    pub n2: u32,
    pub n3: u32,
    pub n4: u32,
    pub n5: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn tts_push(
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    n4: u32,
    n5: u32,
    f0: f32,
    f1: f32,
) -> Vec<u8> {
    bytemuck::bytes_of(&PcTts { n0, n1, n2, n3, n4, n5, f0, f1 }).to_vec()
}

/// True when the device exposes the 32-lane subgroup the TTS kernels are compiled for.
pub fn tts_supported(gpu: &Gpu) -> bool {
    let (native, min, max) = gpu.subgroup;
    let want32 = min <= 32 && max >= 32;
    (gpu.has_ssc && want32) || native == 32
}

/// Create a TTS op pipeline. The device must provide 32-lane subgroups (AMD RDNA Wave32).
pub fn pipe_tts_op(
    gpu: &Gpu,
    op: u32,
    wg: u32,
    bufs: [&Buf; TTS_N_BINDINGS],
) -> Result<Pipe> {
    let (native, min, max) = gpu.subgroup;
    let want32 = min <= 32 && max >= 32;
    if !(gpu.has_ssc && want32) && native != 32 {
        bail!(
            "Qwen3-TTS Vulkan kernels require 32-lane subgroups (device subgroup size {native}, range {min}..{max})"
        );
    }
    let req_sg = if gpu.has_ssc && want32 { Some(32) } else { None };
    gpu.new_pipe_sg(
        tts_spv(op),
        &bufs,
        std::mem::size_of::<PcTts>() as u32,
        wg,
        &[(0, op), (2, wg)],
        req_sg,
    )
}
