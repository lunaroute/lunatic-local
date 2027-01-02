//! GPU kernels for NVIDIA Nemotron 3.5 Decision 8B (`mistral3` bidirectional Ministral-3).

use anyhow::{bail, Result};
use vk::{Buf, Gpu, Pipe};

pub const ND_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_decision_ops.spv"));
pub const ND_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_decision_attn.spv"));
pub const PPLX_LORA_B_ADD_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pplx_lora_b_add.spv"));

pub const ND_OP_RMSNORM_F16: u32 = 0;
pub const ND_OP_RES_ADD_RMSNORM_F16: u32 = 1;
pub const ND_OP_ROPE_QK_F16: u32 = 2;
pub const ND_OP_SWIGLU_F16: u32 = 3;
pub const ND_OP_GATHER_NORM_F16: u32 = 4;
pub const ND_OP_Q35_Q_NORM_MROPE_F16: u32 = 5;
pub const ND_OP_Q35_KV_NORM_MROPE_F16: u32 = 6;
pub const ND_OP_Q35_ATTN_GATE_F16: u32 = 7;
pub const ND_OP_GATHER_PAIR_U32: u32 = 8;
pub const ND_OP_LORA_ADD: u32 = 9;
pub const ND_OP_QUANT_Q8_128: u32 = 10;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNdOp {
    pub op: u32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub f0: f32,
    pub f1: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn nd_op_push(op: u32, a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcNdOp { op, a0, a1, a2, a3, a4, f0, f1 }).to_vec()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNdAttn {
    pub n_head: u32,
    pub n_kv: u32,
    pub n_segs: u32,
    pub pad: u32,
    pub scale: f32,
}

pub fn attn_br() -> u32 {
    attn_br_for_hd(128)
}

pub fn attn_br_for_hd(head_dim: u32) -> u32 {
    if cfg!(target_os = "macos") {
        if head_dim > 128 { 16 } else { 32 }
    } else {
        16
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nd_op(
    gpu: &Gpu,
    spec_op: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    if gpu.subgroup.1 < 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(ND_OPS_SPV, &[b0, b1, b2, b3, b4, b5, b6, b7], 32, 256, &[(0, spec_op)], 32)
    } else {
        gpu.new_pipe(ND_OPS_SPV, &[b0, b1, b2, b3, b4, b5, b6, b7], 32, 256, &[(0, spec_op)])
    }
}

/// Whether the decision attention runs its Neural-Accelerator path: a head size of 128 on a Metal
/// device with the accelerators, opt-in with `LUNATIC_DEC_ATTN=1`. The tile path is the default
/// on every device until the kernel passes the decision set the plan holds for it.
pub fn attn_long_context(gpu: &Gpu, head_dim: u32) -> bool {
    if !cfg!(target_os = "macos") || head_dim != 128 || !gpu.has_nax() {
        return false;
    }
    std::env::var("LUNATIC_DEC_ATTN").as_deref() == Ok("1")
}

/// States of at most this many tokens may use [`attn_long_context`]'s path; longer ones keep the
/// tile path, because on a 100,000-token state whose tile-path answers sat at the threshold it
/// changed two of three choices (probabilities by up to 0.066), while at 8K to 32K tokens it
/// kept every choice of the frozen set.
pub const ATTENTION_LONG_CONTEXT_MAX_TOKENS: u32 = 32_768;

/// [`ATTENTION_LONG_CONTEXT_MAX_TOKENS`], or `LUNATIC_DEC_ATTN_MAX_TOKENS` when it names a
/// smaller limit.
pub fn attention_long_context_max_tokens() -> u32 {
    std::env::var("LUNATIC_DEC_ATTN_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .map_or(ATTENTION_LONG_CONTEXT_MAX_TOKENS, |v| v.min(ATTENTION_LONG_CONTEXT_MAX_TOKENS))
}



pub fn pipe_nd_attn(
    gpu: &Gpu,
    head_dim: u32,
    q_f16: &Buf,
    k_f16: &Buf,
    v_f16: &Buf,
    out_f16: &Buf,
    seg_table: &Buf,
) -> Result<Pipe> {
    // Strictly the tile path: every other user of this wrapper (the pplx decider, which shares
    // the shader with its own geometry and slack) keeps it; the Neural-Accelerator path is chosen
    // explicitly by `pipe_nd_attn_with` in the engines that supply its geometry.
    pipe_nd_attn_with(gpu, head_dim, q_f16, k_f16, v_f16, out_f16, seg_table, false)
}

/// As [`pipe_nd_attn`], with the Neural-Accelerator path (`long_context`) selected explicitly, so
/// an engine can hold one pipe of each kind and choose per request.
#[allow(clippy::too_many_arguments)]
pub fn pipe_nd_attn_with(
    gpu: &Gpu,
    head_dim: u32,
    q_f16: &Buf,
    k_f16: &Buf,
    v_f16: &Buf,
    out_f16: &Buf,
    seg_table: &Buf,
    long_context: bool,
) -> Result<Pipe> {
    let br = attn_br_for_hd(head_dim);
    let long_ctx = long_context;
    let specs_3 = [(0, head_dim), (1, br), (2, 1u32)];
    let specs_mac = [(0, head_dim), (1, br)];
    let specs_vk = [(0, head_dim)];
    let specs: &[(u32, u32)] = if cfg!(target_os = "macos") {
        if long_ctx { &specs_3 } else { &specs_mac }
    } else {
        &specs_vk
    };
    // The Neural-Accelerator path runs four simdgroups per threadgroup; the tile path runs eight.
    let threads = if long_ctx { 128 } else { 256 };
    let mac_bufs = [q_f16, k_f16, v_f16, out_f16, seg_table, k_f16, v_f16];
    let other_bufs = [q_f16, k_f16, v_f16, out_f16, seg_table];
    let bufs: &[&Buf] = if cfg!(target_os = "macos") { &mac_bufs } else { &other_bufs };
    if gpu.subgroup.1 < 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(ND_ATTN_SPV, bufs, 20, threads, specs, 32)
    } else {
        gpu.new_pipe(ND_ATTN_SPV, bufs, 20, threads, specs)
    }
}

/// Split-source bidirectional segment attention: span 0 reads cached `state_k/v` and span 1 reads
/// suffix-local `suffix_k/v` with the same key tile order/reduction as the combined layout.
/// `long_context` selects the Neural-Accelerator path, `paired` the paired-head tile (Apple7-9).
/// Metal only; other backends return an error.
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
pub fn pipe_nd_attn_split(
    gpu: &Gpu,
    head_dim: u32,
    q_f16: &Buf,
    state_k_f16: &Buf,
    state_v_f16: &Buf,
    out_f16: &Buf,
    seg_table: &Buf,
    suffix_k_f16: &Buf,
    suffix_v_f16: &Buf,
    long_context: bool,
    paired: bool,
) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        if long_context && paired {
            bail!("split-source decision attention cannot pair heads on the Neural-Accelerator path");
        }
        let br = if paired { ND_ATTN_PAIRED_BR } else { attn_br_for_hd(head_dim) };
        let mut specs: Vec<(u32, u32)> = vec![(0, head_dim), (1, br), (3, 1u32)];
        let mut threads = 256u32;
        if long_context {
            specs.push((2, 1u32));
            threads = 128;
        } else if paired {
            specs.push((ND_ATTN_HEAD_GROUP_SPEC, 2u32));
            threads = 384;
        }
        let bufs = [
            q_f16,
            state_k_f16,
            state_v_f16,
            out_f16,
            seg_table,
            suffix_k_f16,
            suffix_v_f16,
        ];
        if gpu.subgroup.1 < 32 && gpu.subgroup.2 >= 32 {
            gpu.new_pipe_sg(ND_ATTN_SPV, &bufs, 20, threads, &specs, 32)
        } else {
            gpu.new_pipe(ND_ATTN_SPV, &bufs, 20, threads, &specs)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("split-source Decision attention is only available on Metal")
    }
}

/// Query rows of one head that a threadgroup covers in the paired-head tile.
pub const ND_ATTN_PAIRED_BR: u32 = 24;
/// The attention shader's specialization constant that selects the paired-head tile (two heads
/// that share a key-value head in one threadgroup of 384 threads); the stock tile leaves it at 1.
const ND_ATTN_HEAD_GROUP_SPEC: u32 = 4;
/// The specialization layout the paired-head tile compiles with: 24 rows of each of two heads.
pub const ND_ATTN_PAIRED_SPECS: [(u32, u32); 3] = [(0, 128), (1, ND_ATTN_PAIRED_BR), (ND_ATTN_HEAD_GROUP_SPEC, 2)];

/// The decision attention pipe over the paired-head tile: one threadgroup covers two heads that
/// share a key-value head, so the keys and values are staged once for both. Only for
/// `head_dim == 128` with the stock 32-row tile; the pipe is bound like `pipe_nd_attn`.
pub fn pipe_nd_attn_paired(
    gpu: &Gpu,
    q_f16: &Buf,
    k_f16: &Buf,
    v_f16: &Buf,
    out_f16: &Buf,
    seg_table: &Buf,
) -> Result<Pipe> {
    let mac_bufs = [q_f16, k_f16, v_f16, out_f16, seg_table, k_f16, v_f16];
    let other_bufs = [q_f16, k_f16, v_f16, out_f16, seg_table];
    let bufs: &[&Buf] = if cfg!(target_os = "macos") { &mac_bufs } else { &other_bufs };
    let specs: &[(u32, u32)] = &ND_ATTN_PAIRED_SPECS;
    if gpu.subgroup.1 < 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(ND_ATTN_SPV, bufs, 20, 384, specs, 32)
    } else {
        gpu.new_pipe(ND_ATTN_SPV, bufs, 20, 384, specs)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLoraBAdd {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub x_stride: u32,
    pub x_col_off: u32,
    pub y_stride: u32,
    pub y_col_off: u32,
    pub pad: u32,
}

pub fn pipe_pplx_lora_b_add(
    gpu: &Gpu,
    out_f16: bool,
    bm: u32,
    bn: u32,
    w_f16: &Buf,
    x_f16: &Buf,
    y_out: &Buf,
) -> Result<(Pipe, u32, u32)> {
    let (eff_bm, eff_bn, wg) = if cfg!(target_os = "macos") {
        (bm, bn, 128u32)
    } else {
        (32u32, 32u32, 256u32)
    };
    let specs = [(0, u32::from(out_f16)), (1, eff_bm), (2, eff_bn)];
    let pipe = if cfg!(target_os = "macos") {
        gpu.new_pipe_sg(PPLX_LORA_B_ADD_SPV, &[w_f16, x_f16, y_out], 32, wg, &specs, 32)?
    } else {
        gpu.new_pipe(PPLX_LORA_B_ADD_SPV, &[w_f16, x_f16, y_out], 32, wg, &specs)?
    };
    Ok((pipe, eff_bm, eff_bn))
}
