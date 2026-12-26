//! GPU kernels for Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`):
//! - `nemotron_h_ops`: fused RMSNorm + Q8/F16, Mamba-2 Conv1D+SiLU, Mamba-2 Selective Scan
//!   with dual-bank ping-pong + read-only segmented mode, Grouped RMSNorm, ReLU²,
//!   MoE Sigmoid+TopK router, `M >= 2` MoE dedup+replication, NoPE KV write, MTP `[e|h]`
//!   concatenation, mean-subtracted LayerNorm, and argmax.
//! - `nemotron_h_attn`: Split-K decode + Causal NoPE FlashAttention-2 prefill & `eval_logits_batch`.
//! - `nemotron_h_moe_mm`: `BK = 32`, locked `BN = 32` grouped MoE ReLU² / Down GEMM across all 23 formats.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const NEMOTRON_H_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_ops.spv"));
pub const NEMOTRON_H_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_attn.spv"));
pub const NEMOTRON_H_MOE_MM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_moe_mm.spv"));
pub const NEMOTRON_H_MOE_MM_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_moe_mm_wmma.spv"));
pub const NEMOTRON_H_SSD_CHUNK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_h_ssd_chunk.spv"));

pub const NH_OP_RMSNORM_Q8: u32 = 0;
pub const NH_OP_RES_ADD_RMSNORM_Q8: u32 = 1;
pub const NH_OP_RMSNORM_F16: u32 = 2;
pub const NH_OP_RES_ADD_RMSNORM_F16: u32 = 3;
pub const NH_OP_MAMBA2_CONV_SILU: u32 = 4;
pub const NH_OP_MAMBA2_SSM_SCAN: u32 = 5;
pub const NH_OP_GROUPED_RMSNORM: u32 = 6;
pub const NH_OP_RELU2_ACT: u32 = 7;
pub const NH_OP_ROUTER_SIGMOID_TOPK: u32 = 8;
pub const NH_OP_MOE_DEDUP_M: u32 = 9;
pub const NH_OP_MOE_COMBINE_ADD: u32 = 10;
pub const NH_OP_KV_WRITE: u32 = 11;
pub const NH_OP_MTP_EH_CONCAT: u32 = 12;
pub const NH_OP_LAYERNORM: u32 = 13;
pub const NH_OP_ARGMAX_ROWS: u32 = 14;
pub const NH_OP_MOE_SORT_TILES: u32 = 15;
pub const NH_OP_PACK_OR_ADD: u32 = 16;

/// Locked MoE GEMM N-tile width guaranteeing exact `eval_logits_batch` invariance (`BAT = 100.0`).
pub const NH_MOE_BN: u32 = 32;
pub const NH_MOE_BM: u32 = 128;

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn nh_op_push(
    op: u32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    a4: u32,
    f0: f32,
    f1: f32,
) -> [u32; 8] {
    [op, a0, a1, a2, a3, a4, f0.to_bits(), f1.to_bits()]
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNhAttn {
    pub layer_slot: u32,
    pub kv_len: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub n_segs_or_m: u32,
    pub split_k: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNhMoeMm {
    pub m: u32,
    pub k: u32,
    pub k_exp: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nh_op(gpu: &Gpu, spec_op: u32, bufs: [&Buf; 8]) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(NEMOTRON_H_OPS_SPV, &bufs, 32, 256, &[(0, spec_op)], 32)
    } else {
        gpu.new_pipe(NEMOTRON_H_OPS_SPV, &bufs, 32, 256, &[(0, spec_op)])
    }
}

pub fn pipe_nh_ssd_chunk(gpu: &Gpu, bufs: [&Buf; 6]) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(NEMOTRON_H_SSD_CHUNK_SPV, &bufs, 32, 256, &[], 32)
    } else {
        gpu.new_pipe(NEMOTRON_H_SSD_CHUNK_SPV, &bufs, 32, 256, &[])
    }
}

pub fn pipe_nh_attn(gpu: &Gpu, hd: u32, op: u32, bufs: [&Buf; 5]) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            NEMOTRON_H_ATTN_SPV,
            &bufs,
            28,
            256,
            &[(0, hd), (1, op)],
            32,
        )
    } else {
        gpu.new_pipe(NEMOTRON_H_ATTN_SPV, &bufs, 28, 256, &[(0, hd), (1, op)])
    }
}

pub fn pipe_nh_moe_mm(
    gpu: &Gpu,
    mode: u32,
    fmt: u32,
    out_f16: u32,
    bufs: [&Buf; 8],
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    let spv = if use_w32 {
        NEMOTRON_H_MOE_MM_WMMA_SPV
    } else {
        NEMOTRON_H_MOE_MM_SPV
    };
    #[cfg(target_os = "macos")]
    {
        use crate::qwen4::Q4_MOE_IQ4NL;
        let use_sg1 = gpu.has_mpp_matmul() && fmt == Q4_MOE_IQ4NL;
        let wg = if use_sg1 {
            if mode == 1 { 64 } else { 128 }
        } else {
            256
        };
        return gpu.new_pipe_sg(
            spv,
            &bufs,
            12,
            wg,
            &[(0, mode), (1, fmt), (2, out_f16), (3, u32::from(use_sg1))],
            32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    gpu.new_pipe_sg(
        spv,
        &bufs,
        12,
        256,
        &[(0, mode), (1, fmt), (2, out_f16)],
        if use_w32 { 32 } else { 16 },
    )
}
