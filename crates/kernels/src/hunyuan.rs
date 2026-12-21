//! Vulkan GQA-4 attention + relocated QK-norm/RoPE/KV kernels for Tencent Hy-MT3
//! (`hunyuan-dense`, `hunyuan_attn.comp`).

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const HUNYUAN_ATTN_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/hunyuan_attn.spv"));

pub const HY_ATTN_OP_SPLIT_PART: u32 = 0;
pub const HY_ATTN_OP_SPLIT_MERGE: u32 = 1;
pub const HY_ATTN_OP_QK_ROPE_KV_SLOTS: u32 = 2;
pub const HY_ATTN_OP_PACKED_PREFILL: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcHyAttn {
    pub layer: u32,
    pub kv_len: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub split_k: u32,
    pub shared_len: u32,
    pub f0: f32,
    pub f1: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn hy_attn_push(
    layer: u32,
    kv_len: u32,
    n_head: u32,
    n_kv: u32,
    split_k: u32,
    shared_len: u32,
    f0: f32,
    f1: f32,
) -> Vec<u8> {
    bytemuck::bytes_of(&PcHyAttn {
        layer,
        kv_len,
        n_head,
        n_kv,
        split_k,
        shared_len,
        f0,
        f1,
    })
    .to_vec()
}

pub fn pipe_hy_attn(
    gpu: &Gpu,
    op: u32,
    out_mode: u32,
    bufs: &[&Buf],
) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(HUNYUAN_ATTN_SPV, bufs, 32, 256, &[(0, op), (1, out_mode)], 32)
    } else {
        gpu.new_pipe(HUNYUAN_ATTN_SPV, bufs, 32, 256, &[(0, op), (1, out_mode)])
    }
}
