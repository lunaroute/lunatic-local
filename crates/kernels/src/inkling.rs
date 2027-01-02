//! Inkling 2 Mini Vulkan kernels: dp4a Q8_0, expert-indexed dp4a NVFP4 + misc,
//! fused Inkling-2 elementwise/conv/depth-mix/loop-ctrl/router/SiTU/clip ops,
//! and on-the-fly relative-bias zero-sink f16-KV attention.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const GEMV_Q8_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_q8.spv"));
pub const GEMV_NVFP4_ID_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_nvfp4_id.spv"));
pub const GEMV_ID_MISC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_id_misc.spv"));
pub const GEMM_F32_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32.spv"));
pub const GEMM_Q8_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8.spv"));
pub const GEMM_Q8_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_wmma.spv"));
pub const GEMM_KQ_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq.spv"));
pub const GEMM_KQ_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq_wmma.spv"));
pub const GEMM_DECIDER_I8_128_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_decider_i8_128.spv"));
pub const GEMM_KQ_XMX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq_xmx.spv"));
pub const GEMM_KQ_XMX_T128_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq_xmx_t128.spv"));
pub const GEMM_KQ_Q6K_XMX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq_q6k_xmx.spv"));
pub const GEMM_KQ_Q6K_XMX_T128_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_kq_q6k_xmx_t128.spv"));
pub const GEMM_NVFP4_MOE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_nvfp4_moe.spv"));
pub const GEMM_NVFP4_MOE_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_nvfp4_moe_wmma.spv"));
pub const GEMM_MISC_MOE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_misc_moe.spv"));
pub const INK_OPS_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_ops_sc.spv"));
pub const INK_ATTN_PREFILL_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn_prefill_sc.spv"));
pub const INK_ATTN_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn_sc.spv"));
pub const INK_KV_PREP_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_kv_prep_sc.spv"));
pub const GEMM_F32_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32_sc.spv"));
pub const GEMM_MISC_MOE_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_misc_moe_sc.spv"));
pub const GEMM_MISC_MOE_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_misc_moe_wmma.spv"));
pub const INK_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_ops.spv"));
pub const INK_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn.spv"));
pub const INK_ATTN_PREFILL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn_prefill.spv"));
pub const INK_ATTN_PREFILL_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_attn_prefill_wmma.spv"));
pub const INK_KV_PREP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ink_kv_prep.spv"));
pub const DSPARK_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark_ops.spv"));
pub const DSPARK_OPS_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark_ops_sc.spv"));

pub const DS_CTX_MIX_NORM_Q: u32 = 0;
pub const DS_KV_INJECT_ROPE: u32 = 1;
pub const DS_RMS_NORM_Q: u32 = 2;
pub const DS_QK_NORM_ROPE: u32 = 3;
pub const DS_BLOCK_ATTN_Q: u32 = 4;
pub const DS_RES_ADD_NORM_Q: u32 = 5;
pub const DS_SWIGLU_Q: u32 = 6;
pub const DS_RES_ADD: u32 = 7;
pub const DS_MARKOV_JOINT: u32 = 8;
pub const DS_MARKOV_STATE_UPD: u32 = 9;
pub const DS_MARKOV_W2_ARGMAX: u32 = 10;
pub const DS_ARGMAX_REDUCE256: u32 = 11;

// ink_ops.comp op codes
pub const OP_RMS_NORM_W_QUANT: u32 = 0;
pub const OP_DEPTH_MIX: u32 = 1;
pub const OP_LOOP_PRE: u32 = 2;
pub const OP_GEMV_F32: u32 = 3;
pub const OP_LOOP_CTRL_UP: u32 = 4;
pub const OP_SHORT_CONV: u32 = 5;
pub const OP_L2_CLIP: u32 = 6;
pub const OP_HEAD_RMS_UNIT: u32 = 7;
pub const OP_SIGMOID_MUL_QUANT: u32 = 8;
pub const OP_ROUTER_TOP8: u32 = 9;
pub const OP_SITU_QUANT: u32 = 10;
pub const OP_PUSH_NORM: u32 = 11;
pub const OP_SOFTCAP_ARGMAX: u32 = 12;
pub const OP_COPY_F32: u32 = 13;
pub const OP_ARGMAX_REDUCE: u32 = 14;
pub const OP_DEPTH_MIX_NORM_Q: u32 = 15;
pub const OP_ROUTER_DEDUP: u32 = 16;
pub const OP_MOE_GROUP: u32 = 17;
/// Wave32 attention gate: packed Q8_0 weights times unquantized F32 input.
pub const OP_GATE_Q8_F32: u32 = 18;

// gemv_id_misc.comp FMT spec-const values
pub const MISC_Q5_0: u32 = 0;
pub const MISC_IQ4_NL: u32 = 1;
pub const MISC_IQ4_XS: u32 = 2;
pub const MISC_Q4_K: u32 = 3;
pub const MISC_Q5_K: u32 = 4;
pub const MISC_Q8_0: u32 = 5;
pub const MISC_Q6_K: u32 = 6;
pub const MISC_Q2_K: u32 = 7;
pub const MISC_IQ3_S: u32 = 8;
pub const MISC_Q3_K: u32 = 9;
pub const MISC_Q4_0: u32 = 10;
pub const MISC_Q4_1: u32 = 11;
pub const MISC_Q5_1: u32 = 12;
pub const MISC_IQ3_XXS: u32 = 13;
pub const MISC_IQ2_S: u32 = 14;
pub const MISC_IQ2_XS: u32 = 15;
pub const MISC_IQ2_XXS: u32 = 16;
pub const MISC_IQ1_S: u32 = 17;
pub const MISC_IQ1_M: u32 = 18;
pub const MISC_BF16: u32 = 19;
pub const MISC_F16: u32 = 20;
pub const MISC_F32: u32 = 21;
pub const MISC_MXFP4: u32 = 22;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ8 {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcGemmF32 {
    pub n_rows: u32,
    pub k: u32,
    pub x_off: u32,
    pub n_tok: u32,
    pub x_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcGemm {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub n_tok: u32,
    /// `gemm_kq_xmx` / `gemm_kq`: 1 = the dispatch grid is (token tiles, row tiles) so the token
    /// tiles of one 64-row weight tile run consecutively and reuse it from L2. 0 = (rows, tokens).
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcNvfp4Id {
    pub n_rows: u32,
    pub n_blocks64: u32,
    pub act_stride_u32: u32,
    pub sa_stride: u32,
    pub apply_rw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcIdMisc {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub act_stride_u32: u32,
    pub sa_stride: u32,
    pub apply_rw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcInkOp {
    pub op: u32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn ink_op_push(op: u32, a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcInkOp { op, a0, a1, a2, a3, a4, f0, f1 }).to_vec()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcInkAttn {
    pub op: u32,
    pub use_frame: u32,
    pub pos: u32,
    pub ring_mask: u32,
    pub window: u32,
    pub extent: u32,
    pub slot_base: u32,
    pub n_kv: u32,
    pub gqa_rep: u32,
    pub kq_scale: f32,
}

/// Contiguous `[M][n_rows]` batched K-quant GEMV (`gemv_kq.comp` with `CONTIG=1`).
/// Supports `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K` (used for Inkling `lm_head` and KQ attention projections).
#[allow(clippy::too_many_arguments)]
pub fn pipe_kq_contig_m(
    gpu: &Gpu,
    canon: quant::Canonical,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_kq_contig_m_spec(gpu, canon, m, 0, codes, params, q8, sa, out)
}

/// Fixed-width M=1 projections: let RADV fold row strides and unroll short
/// sweeps. Q4_K did not benefit from specialization on the 890M.
pub fn pipe_kq_single(gpu: &Gpu, canon: quant::Canonical, k: u32, bufs: [&Buf; 5]) -> Result<Pipe> {
    let (fmt, cb, pb) = kq_layout(canon)?;
    let spec = [(0, fmt), (1, cb), (2, pb), (5, k / 256)];
    let specialize = crate::qwen4::use_qsa_wave32(gpu)
        && matches!(canon, quant::Canonical::Q5K | quant::Canonical::Q6K);
    gpu.new_pipe(crate::KQ_SPV, &bufs, 8, 256, &spec[..if specialize { 4 } else { 3 }])
}

pub fn kq_layout(canon: quant::Canonical) -> Result<(u32, u32, u32)> {
    Ok(match canon {
        quant::Canonical::Q2K => (2, 64, 20),
        quant::Canonical::Q3K => (3, 96, 14),
        quant::Canonical::Q4K => (5, 128, 16),
        quant::Canonical::Q5K => (6, 160, 16),
        quant::Canonical::Q6K => (7, 192, 18),
        other => anyhow::bail!("K-quant GEMV: unsupported format {other:?}"),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_kq_contig_m_spec(
    gpu: &Gpu,
    canon: quant::Canonical,
    m: u32,
    spec5_nb: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_kq_contig_m_spec_rows(gpu, canon, m, spec5_nb, false, codes, params, q8, sa, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_kq_contig_m_spec_rows(
    gpu: &Gpu,
    canon: quant::Canonical,
    m: u32,
    spec5_nb: u32,
    two_rows: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let (fmt, cb, pb) = kq_layout(canon)?;
    anyhow::ensure!(
        spec5_nb == 0 || cfg!(target_os = "macos"),
        "pipe_kq_contig_m_spec: non-zero spec5_nb ({spec5_nb}) is only supported on Metal (macOS)"
    );
    let contig = u32::from(m > 1);
    let mut spec = vec![(0, fmt), (1, cb), (2, pb), (3, m), (4, contig)];
    if spec5_nb != 0 {
        spec.push((5, spec5_nb));
    }
    if cfg!(target_os = "macos")
        && two_rows
        && (matches!(canon, quant::Canonical::Q4K | quant::Canonical::Q5K)
            || (canon == quant::Canonical::Q6K && spec5_nb != 1))
    {
        spec.push((6, 1));
    }
    if cfg!(target_os = "macos") {
        // 256-thread threadgroups; enables the Q4_K/Q5_K shared scale table/fast block for
        // one-row decode callers outside GpuDecode too. SPEC_3 > 1 stays on the stock block.
        spec.push((7, 1));
    }
    gpu.new_pipe(
        crate::KQ_SPV,
        &[codes, params, q8, sa, out, out, out, out, out, out, out, out],
        8,
        256,
        &spec,
    )
}

pub fn gemm_q8_tile_n(_gpu: &Gpu) -> u32 {
    64
}

pub fn gemm_nvfp4_tile_n(_gpu: &Gpu) -> u32 {
    64
}

pub fn pipe_gemm_f32(gpu: &Gpu, w: &Buf, x: &Buf, out: &Buf) -> Result<Pipe> {
    // `LUNATIC_GEMM_F32_NATIVE` (default ON): native Metal port of `gemm_f32.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_GEMM_F32_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe(if native { GEMM_F32_SPV } else { GEMM_F32_SC_SPV }, &[w, x, out], 20, 128, &[])
}

pub fn pipe_gemm_q8(gpu: &Gpu, codes: &Buf, params: &Buf, q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
    if gpu.coop_mat_i8_rdna3 {
        gpu.new_pipe_sg(GEMM_Q8_WMMA_SPV, &[codes, params, q8, sa, out], 16, 128, &[], Some(32))
    } else {
        gpu.new_pipe(GEMM_Q8_SPV, &[codes, params, q8, sa, out], 16, 256, &[])
    }
}

pub fn pipe_gemm_kq_dp4a(
    gpu: &Gpu,
    canon: quant::Canonical,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let (fmt, cb, pb) = match canon {
        quant::Canonical::Q2K => (2u32, 64u32, 20u32),
        quant::Canonical::Q3K => (3u32, 96u32, 14u32),
        quant::Canonical::Q4K => (5, 128, 16),
        quant::Canonical::Q5K => (6, 160, 16),
        quant::Canonical::Q6K => (7, 192, 18),
        other => anyhow::bail!("pipe_gemm_kq_dp4a: unsupported format {other:?}"),
    };
    gpu.new_pipe(GEMM_KQ_SPV, &[codes, params, q8, sa, out], 16, 256, &[(0, fmt), (1, cb), (2, pb)])
}

pub fn pipe_gemm_kq(
    gpu: &Gpu,
    canon: quant::Canonical,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let (fmt, cb, pb) = match canon {
        quant::Canonical::Q2K => (2u32, 64u32, 20u32),
        quant::Canonical::Q3K => (3u32, 96u32, 14u32),
        quant::Canonical::Q4K => (5, 128, 16),
        quant::Canonical::Q5K => (6, 160, 16),
        quant::Canonical::Q6K => (7, 192, 18),
        quant::Canonical::Q8 => (0, 32, 2),
        quant::Canonical::Iq4Xs => (8, 128, 8),
        other => anyhow::bail!("pipe_gemm_kq: unsupported format {other:?}"),
    };
    // Q6_K on Intel Xe: the XMX kernel with masked per-16-sub-block mma (`gemm_kq_q6k_xmx.comp`).
    if canon == quant::Canonical::Q6K && q6k_xmx_enabled(gpu) {
        return pipe_gemm_kq_q6k_xmx(gpu, codes, params, q8, sa, out, false);
    }
    // Q8_0 (FORMAT 0) and IQ4_XS (FORMAT 8) exist only in the int8 cooperative-matrix kernels:
    // Wave32 WMMA (RDNA 3/3.5) or XMX 8x16x32 (Intel Xe2/Xe3). Q4_K / Q5_K also run on Intel XMX
    // (affine per 32-block); Q6_K runs the masked-activation `gemm_kq_q6k_xmx.comp` there, and
    // Q2_K/Q3_K have per-16-block scales and stay on the dp4a kernel.
    anyhow::ensure!(
        !matches!(canon, quant::Canonical::Q8 | quant::Canonical::Iq4Xs)
            || gpu.coop_mat_i8_rdna3
            || gpu.coop_mat_i8_xmx,
        "pipe_gemm_kq: {canon:?} weights require RDNA int8 WMMA or Intel XMX int8 coopmat"
    );
    if gpu.coop_mat_i8_rdna3 {
        gpu.new_pipe_sg(GEMM_KQ_WMMA_SPV, &[codes, params, q8, sa, out], 16, 128, &[(0, fmt), (1, cb), (2, pb)], Some(32))
    } else if gpu.coop_mat_i8_xmx
        && matches!(
            canon,
            quant::Canonical::Q8 | quant::Canonical::Iq4Xs | quant::Canonical::Q4K | quant::Canonical::Q5K
        )
    {
        gpu.new_pipe_sg(GEMM_KQ_XMX_SPV, &[codes, params, q8, sa, out], 16, 128, &[(0, fmt), (1, cb), (2, pb)], Some(16))
    } else {
        gpu.new_pipe(GEMM_KQ_SPV, &[codes, params, q8, sa, out], 16, 256, &[(0, fmt), (1, cb), (2, pb)])
    }
}

/// RDNA 3/3.5 decision-engine 128-block int8 WMMA GEMM (`gemm_decider_i8_128.comp`).
/// Bindings: int8 weight codes `[row][k]`, f32 weight scales `[row][k/128]`, int8 activations
/// `[tok][k]`, f32 activation scales `[tok][k/128]`, f32 output `[tok][n_rows]`.
/// Push: `PcGemm { n_rows, n_blocks: k/128, n_tok, pad }`.
pub fn pipe_gemm_decider_i8_128(
    gpu: &Gpu,
    codes: &Buf,
    wscale: &Buf,
    q8: &Buf,
    ascale: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe_sg(
        GEMM_DECIDER_I8_128_SPV,
        &[codes, wscale, q8, ascale, out],
        16,
        256,
        &[],
        Some(32),
    )
}

/// Q6_K prefill GEMM on Intel Xe XMX: per-16-element scales need two masked-activation mma per
/// 32-block (`gemm_kq_q6k_xmx.comp`); `t128` selects the WG 256 / 128-token variant.
/// `LUNATIC_Q6K_XMX=0` keeps the dp4a `gemm_kq` path.
pub fn q6k_xmx_enabled(gpu: &Gpu) -> bool {
    gpu.coop_mat_i8_xmx && std::env::var("LUNATIC_Q6K_XMX").map(|v| v != "0").unwrap_or(true)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_gemm_kq_q6k_xmx(
    gpu: &Gpu,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
    t128: bool,
) -> Result<Pipe> {
    if t128 {
        gpu.new_pipe_sg(GEMM_KQ_Q6K_XMX_T128_SPV, &[codes, params, q8, sa, out], 16, 256, &[], Some(16))
    } else {
        gpu.new_pipe_sg(GEMM_KQ_Q6K_XMX_SPV, &[codes, params, q8, sa, out], 16, 128, &[], Some(16))
    }
}

/// 128-token-tile variant of the Intel XMX `gemm_kq_xmx` pipeline (`-DXMX_T128=1`, WG 256 = 4
/// row x 4 token SIMD16 subgroups, 64 rows x 128 tokens per workgroup). Returns `None` unless
/// the GPU and quantization take the XMX int8 path (`pipe_gemm_kq` selects it there).
#[allow(clippy::too_many_arguments)]
pub fn pipe_gemm_kq_xmx_t128(
    gpu: &Gpu,
    canon: quant::Canonical,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Option<Pipe>> {
    if canon == quant::Canonical::Q6K {
        return Ok(if q6k_xmx_enabled(gpu) {
            Some(pipe_gemm_kq_q6k_xmx(gpu, codes, params, q8, sa, out, true)?)
        } else {
            None
        });
    }
    let (fmt, cb, pb) = match canon {
        quant::Canonical::Q4K => (5u32, 128u32, 16u32),
        quant::Canonical::Q5K => (6, 160, 16),
        quant::Canonical::Q8 => (0, 32, 2),
        quant::Canonical::Iq4Xs => (8, 128, 8),
        _ => return Ok(None),
    };
    if !gpu.coop_mat_i8_xmx {
        return Ok(None);
    }
    Ok(Some(gpu.new_pipe_sg(
        GEMM_KQ_XMX_T128_SPV,
        &[codes, params, q8, sa, out],
        16,
        256,
        &[(0, fmt), (1, cb), (2, pb)],
        Some(16),
    )?))
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_gemm_nvfp4_moe(
    gpu: &Gpu,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    tiles: &Buf,
    sorted_slots: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    if gpu.coop_mat_i8_rdna3 {
        gpu.new_pipe_sg(
            GEMM_NVFP4_MOE_WMMA_SPV,
            &[codes, params, q8, sa, tiles, sorted_slots, w_scale, r_weight, out],
            20,
            256,
            &[],
            Some(32),
        )
    } else {
        gpu.new_pipe(
            GEMM_NVFP4_MOE_SPV,
            &[codes, params, q8, sa, tiles, sorted_slots, w_scale, r_weight, out],
            20,
            128,
            &[],
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_gemm_misc_moe(
    gpu: &Gpu,
    fmt: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    tiles: &Buf,
    sorted_slots: &Buf,
    r_weight: &Buf,
    out: &Buf,
    apply_rw: u32,
    tab: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_MISC_MOE_NATIVE` (default ON): native Metal `simdgroup_matrix` kernel for the
    // formats it implements (FMT 0..=5 plus the IQ/K/Q4/Q5 extended formats 8..=18) with apply_rw 0/1.
    // `=0` reverts to the SPIRV-Cross path for all formats (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_MISC_MOE_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    // IQ codebook tables are only read by FMT 8/13..=18; the binding is passed for every format so
    // all backends share one pipeline ABI.
    if gpu.coop_mat_i8_rdna3 && fmt <= 7 {
        // RDNA3 WMMA variant still implements FMT 0..=7 (and the fused-SiTU/atomic apply_rw modes).
        gpu.new_pipe_sg(
            GEMM_MISC_MOE_WMMA_SPV,
            &[codes, params, q8, sa, tiles, sorted_slots, r_weight, out],
            20,
            128,
            &[(0, fmt)],
            Some(32),
        )
    } else if cfg!(target_os = "macos") && native && (fmt <= 5 || (8..=18).contains(&fmt)) && apply_rw <= 1 {
        // Native Metal kernel on macOS (SPIRV-Cross elsewhere).
        gpu.new_pipe(
            GEMM_MISC_MOE_SPV,
            &[codes, params, q8, sa, tiles, sorted_slots, r_weight, out, tab],
            20,
            128,
            &[(0, fmt)],
        )
    } else {
        // SPIRV-Cross fallback on macOS (Q6_K / Q2_K split-halves scales, fused SiTU, atomic down),
        // and the direct Vulkan path on Linux (incl. RDNA3 extended formats).
        gpu.new_pipe(
            GEMM_MISC_MOE_SC_SPV,
            &[codes, params, q8, sa, tiles, sorted_slots, r_weight, out, tab],
            20,
            256,
            &[(0, fmt)],
        )
    }
}

pub fn pipe_q8(gpu: &Gpu, codes: &Buf, params: &Buf, q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
    pipe_q8_m(gpu, 1, codes, params, q8, sa, out)
}

pub fn pipe_q8_m(gpu: &Gpu, m: u32, codes: &Buf, params: &Buf, q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
    pipe_q8_m_rows(gpu, m, false, codes, params, q8, sa, out)
}

pub fn pipe_q8_m_rows(gpu: &Gpu, m: u32, two_rows: bool, codes: &Buf, params: &Buf, q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(GEMV_Q8_SPV, &[codes, params, q8, sa, out], 12, 256, &[(0, m), (2, two_rows as u32)], 32)
    } else {
        gpu.new_pipe(GEMV_Q8_SPV, &[codes, params, q8, sa, out], 12, 256, &[(0, m), (2, two_rows as u32)])
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id(
    gpu: &Gpu,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_nvfp4_id_m(gpu, 1, codes, params, q8, sa, ids, w_scale, r_weight, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id_m_opt(
    gpu: &Gpu,
    m: u32,
    use_swar: bool,
    two_rows: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out],
            20,
            256,
            &[(0, m), (1, use_swar as u32), (2, two_rows as u32)],
            32,
        )
    } else {
        gpu.new_pipe(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out],
            20,
            256,
            &[(0, m), (1, use_swar as u32), (2, two_rows as u32)],
        )
    }
}

/// Dense NVFP4 GEMV over `m` activation rows in ONE weight sweep (`m` = 2 or 4): the `M = 1`
/// path of `gemv_nvfp4_id.comp` with `EXTRA_ROWS = m - 1` (the same trick Flint's Vulkan verify
/// uses, `crates/model/src/flint_gpu.rs`). `q8` / `sa` hold the `m` token rows contiguously
/// (stride `k / 4` words / `k / 32` floats), `out` is `[m][n_rows]`; grid `(ceil(n_rows / 8), 1)`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id_dense_rows(
    gpu: &Gpu,
    m: u32,
    use_swar: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(m == 2 || m == 4, "dense multi-row NVFP4 GEMV supports m = 2 or 4 (got {m})");
    let spec = [(0u32, 1u32), (1, use_swar as u32), (2, 0), (3, m - 1)];
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids, w_scale, r_weight, out],
            20,
            256,
            &spec,
            32,
        )
    } else {
        gpu.new_pipe(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids, w_scale, r_weight, out],
            20,
            256,
            &spec,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id_m_strided(
    gpu: &Gpu,
    m: u32,
    use_swar: bool,
    two_rows: bool,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let mut spec = vec![(0, m), (1, use_swar as u32), (2, two_rows as u32)];
    if exp_c_bytes != 0 {
        spec.push((5, exp_c_bytes));
        spec.push((6, exp_p_bytes));
        if pinned_params {
            spec.push((7, 1));
        }
    }
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out],
            20,
            256,
            &spec,
            32,
        )
    } else {
        gpu.new_pipe(
            GEMV_NVFP4_ID_SPV,
            &[codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out],
            20,
            256,
            &spec,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id_m_swar(
    gpu: &Gpu,
    m: u32,
    use_swar: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_nvfp4_id_m_opt(gpu, m, use_swar, false, codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_nvfp4_id_m(
    gpu: &Gpu,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    w_scale: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_nvfp4_id_m_swar(gpu, m, false, codes, params, q8, sa, ids_or_dedup, w_scale, r_weight, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc(
    gpu: &Gpu,
    fmt: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m(gpu, fmt, 1, codes, params, q8, sa, ids, r_weight, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m_tab(gpu, fmt, m, codes, params, q8, sa, ids_or_dedup, r_weight, out, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m_tab_rows(gpu, fmt, m, false, codes, params, q8, sa, ids_or_dedup, r_weight, out, tab)
}

/// Like [`pipe_id_misc_m_tab`], optionally enabling multi-row-per-simdgroup (`rows_per_sg` = 1, 2, or 4)
/// for supported formats (`Q5_0`, `Q8_0`, `Q4_0`, `Q4_1`) on macOS Metal.
#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab_r(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    rows_per_sg: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m_tab_r_blocks(gpu, fmt, m, rows_per_sg, 0, codes, params, q8, sa, ids_or_dedup, r_weight, out, tab)
}

/// Like [`pipe_id_misc_m_tab_r`], with `fixed_blocks` fixing the block count at compile time
/// (Metal `SPEC_2`) so IQ/grid generic pipelines allocate SLM for the actual K only.
#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab_r_blocks(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    rows_per_sg: u32,
    fixed_blocks: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    let mut spec = vec![(0, fmt), (1, m)];
    if cfg!(target_os = "macos") {
        let spec4 = match rows_per_sg {
            8 => 3,
            4 => 2,
            2 => 1,
            _ => 0,
        };
        if spec4 != 0 {
            spec.push((4, spec4));
        }
        if fixed_blocks != 0 {
            spec.push((2, fixed_blocks));
        }
    }
    gpu.new_pipe(
        GEMV_ID_MISC_SPV,
        &[codes, params, q8, sa, ids_or_dedup, r_weight, out, tab],
        20,
        256,
        &spec,
    )
}

/// Like [`pipe_id_misc_m_tab`], optionally enabling 2-row-per-simdgroup (`SPEC_4 = 1`)
/// for supported formats (`Q5_0`, `Q8_0`, `Q4_0`) on macOS Metal (`gx = n_rows.div_ceil(16)`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab_rows(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    two_rows: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m_tab_r(
        gpu,
        fmt,
        m,
        if two_rows { 2 } else { 1 },
        codes,
        params,
        q8,
        sa,
        ids_or_dedup,
        r_weight,
        out,
        tab,
    )
}

/// Strided expert-slot pool variant of [`pipe_id_misc_m_tab_rows`]:
/// - `exp_c_bytes == 0`: identical to packed legacy `.qsc` v1 layout.
/// - `exp_c_bytes > 0`: advances `codes` by `(id & 0xFFFF) * exp_c_bytes` and `params` by
///   `((pinned_params ? (id >> 16) : id) * exp_p_bytes)` in 64-bit byte arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab_strided(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    two_rows: bool,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    pipe_id_misc_m_tab_strided_blocks(
        gpu, fmt, m, two_rows, 0, exp_c_bytes, exp_p_bytes, pinned_params,
        codes, params, q8, sa, ids_or_dedup, r_weight, out, tab,
    )
}

/// Like [`pipe_id_misc_m_tab_strided`], with `fixed_blocks` fixing the block count at compile time
/// (Metal `SPEC_2`) so IQ/grid generic pipelines allocate SLM for the actual K only.
#[allow(clippy::too_many_arguments)]
pub fn pipe_id_misc_m_tab_strided_blocks(
    gpu: &Gpu,
    fmt: u32,
    m: u32,
    two_rows: bool,
    fixed_blocks: u32,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    ids_or_dedup: &Buf,
    r_weight: &Buf,
    out: &Buf,
    tab: &Buf,
) -> Result<Pipe> {
    let mut spec = vec![(0, fmt), (1, m)];
    if cfg!(target_os = "macos") && two_rows {
        spec.push((4, 1));
    }
    if cfg!(target_os = "macos") && fixed_blocks != 0 {
        spec.push((2, fixed_blocks));
    }
    if exp_c_bytes != 0 {
        spec.push((5, exp_c_bytes));
        spec.push((6, exp_p_bytes));
        if pinned_params {
            spec.push((7, 1));
        }
    }
    gpu.new_pipe(
        GEMV_ID_MISC_SPV,
        &[codes, params, q8, sa, ids_or_dedup, r_weight, out, tab],
        20,
        256,
        &spec,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dspark_op_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    let words = [a0, a1, a2, a3, a4, a5, f0.to_bits(), f1.to_bits()];
    bytemuck::cast_slice(&words).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_dspark_op(
    gpu: &Gpu,
    op: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
    b8: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_DSPARK_OPS_NATIVE` (default ON): native Metal port of `dspark_ops.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_DSPARK_OPS_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe(if native { DSPARK_OPS_SPV } else { DSPARK_OPS_SC_SPV }, &[b0, b1, b2, b3, b4, b5, b6, b7, b8], 32, 256, &[(0, op)])
}

pub fn pipe_ink_op(gpu: &Gpu, b0: &Buf, b1: &Buf, b2: &Buf, b3: &Buf, b4: &Buf, b5: &Buf) -> Result<Pipe> {
    gpu.new_pipe(INK_OPS_SPV, &[b0, b1, b2, b3, b4, b5], 32, 256, &[])
}

/// Specialized `ink_ops` pipeline compiled for a single `op` via specialization constant 0,
/// so Mesa/ANV dead-code-eliminates all other ops and allocates minimum GRFs/SLM per op.
pub fn pipe_ink_op_spec(gpu: &Gpu, op: u32, b0: &Buf, b1: &Buf, b2: &Buf, b3: &Buf, b4: &Buf, b5: &Buf) -> Result<Pipe> {
    pipe_ink_op_m(gpu, op, 1, b0, b1, b2, b3, b4, b5)
}

/// Specialized `ink_ops` pipeline for batched `m`-token execution (spec consts: 0=op, 1=batch_m).
#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_op_m(gpu: &Gpu, op: u32, m: u32, b0: &Buf, b1: &Buf, b2: &Buf, b3: &Buf, b4: &Buf, b5: &Buf) -> Result<Pipe> {
    pipe_ink_op_m_ex(gpu, op, m, 0, b0, b1, b2, b3, b4, b5)
}

/// Specialized `ink_ops` pipeline with optional segmented short-conv spec const (`SPEC_2 = seg_mode`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_op_m_ex(
    gpu: &Gpu,
    op: u32,
    m: u32,
    seg_mode: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_INK_OPS_NATIVE` (default ON): native Metal port of `ink_ops.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_INK_OPS_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    let spec: &[(u32, u32)] = if seg_mode != 0 {
        &[(0, op), (1, m), (2, seg_mode)]
    } else {
        &[(0, op), (1, m)]
    };
    if native {
        gpu.new_pipe(INK_OPS_SPV, &[b0, b1, b2, b3, b4, b5], 32, 256, spec)
    } else {
        gpu.new_pipe(INK_OPS_SC_SPV, &[b0, b1, b2, b3, b4, b5], 32, 256, spec)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcInkKvPrep {
    pub k_st_off: u32,
    pub v_st_off: u32,
    pub has_dyn: u32,
    pub ring_mask: u32,
    pub slot_base: u32,
    pub n_kv: u32,
    pub conv_sc: f32,
    pub qk_clip: f32,
    pub eps: f32,
    pub snap_stride: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_kv_prep(
    gpu: &Gpu,
    k_raw: &Buf,
    v_raw: &Buf,
    k_cw: &Buf,
    v_cw: &Buf,
    k_dyn: &Buf,
    v_dyn: &Buf,
    conv_state: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    pipe_ink_kv_prep_m(gpu, 1, k_raw, v_raw, k_cw, v_cw, k_dyn, v_dyn, conv_state, k_cache, v_cache, frame)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_kv_prep_m(
    gpu: &Gpu,
    m: u32,
    k_raw: &Buf,
    v_raw: &Buf,
    k_cw: &Buf,
    v_cw: &Buf,
    k_dyn: &Buf,
    v_dyn: &Buf,
    conv_state: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_KV_PREP_NATIVE` (default ON): native Metal port of `ink_kv_prep.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_KV_PREP_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe(
        if native { INK_KV_PREP_SPV } else { INK_KV_PREP_SC_SPV },
        &[k_raw, v_raw, k_cw, v_cw, k_dyn, v_dyn, conv_state, k_cache, v_cache, frame],
        40,
        128,
        &[(0, m)],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_attn(
    gpu: &Gpu,
    b0: &Buf,
    b1: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    rel_bias: &Buf,
    sinks: &Buf,
    out: &Buf,
    frame: &Buf,
    gate: &Buf,
    q8_out: &Buf,
    sa_out: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_ATTN_NATIVE` (default ON): native Metal port of `ink_attn.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_ATTN_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe(
        if native { INK_ATTN_SPV } else { INK_ATTN_SC_SPV },
        &[b0, b1, k_cache, v_cache, rel_bias, sinks, out, frame, gate, q8_out, sa_out],
        40,
        256,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_attn_spec(
    gpu: &Gpu,
    op: u32,
    b0: &Buf,
    b1: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    rel_bias: &Buf,
    sinks: &Buf,
    out: &Buf,
    frame: &Buf,
    gate: &Buf,
    q8_out: &Buf,
    sa_out: &Buf,
) -> Result<Pipe> {
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_ATTN_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe(
        if native { INK_ATTN_SPV } else { INK_ATTN_SC_SPV },
        &[b0, b1, k_cache, v_cache, rel_bias, sinks, out, frame, gate, q8_out, sa_out],
        40,
        256,
        &[(0, op)],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_ink_attn_prefill(
    gpu: &Gpu,
    b0: &Buf,
    b1: &Buf,
    k_cache: &Buf,
    v_cache: &Buf,
    rel_bias: &Buf,
    sinks: &Buf,
    out: &Buf,
    frame: &Buf,
    gate: &Buf,
    q8_out: &Buf,
    sa_out: &Buf,
) -> Result<Pipe> {
    let bufs = [b0, b1, k_cache, v_cache, rel_bias, sinks, out, frame, gate, q8_out, sa_out];
    // `LUNATIC_ATTN_PREFILL_NATIVE` (default ON): native Metal port of `ink_attn_prefill.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_ATTN_PREFILL_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    if gpu.coop_mat_f16 && gpu.coop_mat_i8_rdna3 {
        gpu.new_pipe_sg(INK_ATTN_PREFILL_WMMA_SPV, &bufs, 40, 128, &[], Some(32))
    } else if native {
        gpu.new_pipe(INK_ATTN_PREFILL_SPV, &bufs, 40, 256, &[])
    } else {
        gpu.new_pipe(INK_ATTN_PREFILL_SC_SPV, &bufs, 40, 256, &[])
    }
}
