//! Meta Muse Glimmer 1.0 / 1.5 (`muse-glimmer`) Vulkan compute kernels.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const GLIMMER_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glimmer_ops.spv"));

pub const GL_OP_EMBD_NORM_PRE_NORM_Q: u32 = 0;
pub const GL_OP_EMBD_NORM_PRE_NORM_F16: u32 = 1;
pub const GL_OP_POST_NORM_RES_PRE_NORM_Q: u32 = 2;
pub const GL_OP_POST_NORM_RES_PRE_NORM_F16: u32 = 3;
pub const GL_OP_QK_NORM_ROPE_KV: u32 = 4;
pub const GL_OP_ATTN_GATE_Q: u32 = 5;
pub const GL_OP_ATTN_GATE_F16: u32 = 6;
pub const GL_OP_SWIGLU_Q: u32 = 7;
pub const GL_OP_SWIGLU_F16: u32 = 8;
pub const GL_OP_LOGIT_SCALE_SOFTCAP: u32 = 9;
pub const GL_OP_ARGMAX_ROWS: u32 = 10;
pub const GL_OP_COPY_LAST: u32 = 11;
pub const GL_OP_TREE_COMPACT_KV: u32 = 12;

#[allow(clippy::too_many_arguments)]
pub fn pipe_glimmer_op(
    gpu: &Gpu,
    spec_op: u32,
    kv_q8: bool,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            GLIMMER_OPS_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op), (1, kv_q8 as u32)],
            32,
        )
    } else {
        gpu.new_pipe(
            GLIMMER_OPS_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op), (1, kv_q8 as u32)],
        )
    }
}
