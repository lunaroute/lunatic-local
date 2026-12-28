//! Qwen4 (`qwen4exp`) Vulkan kernels: fused HC/PLE/GDN/MoE/BF16/MTP ops,
//! parameterized Gated DeltaNet state updates, and Qwen Sparse Attention (QSA).

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const QWEN4_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_ops.spv"));
pub const QWEN4_GDN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_gdn.spv"));
pub const QWEN4_QSA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa.spv"));
pub const QWEN4_MM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm.spv"));
pub const QWEN4_MM_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_wmma.spv"));
pub const QWEN4_MOE_MM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_moe_mm.spv"));
pub const QWEN4_MOE_MM_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_moe_mm_wmma.spv"));
pub const QWEN4_GDN_CHUNK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_gdn_chunk.spv"));
pub const QWEN4_GDN_CHUNK_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_gdn_chunk_wmma.spv"));
pub const QWEN4_QSA_FA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa.spv"));
pub const QWEN4_QSA_FA_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma.spv"));
pub const QWEN4_QSA_FA_SPARSE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_sparse.spv"));
pub const QWEN4_QSA_DEC_XMX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_dec_xmx.spv"));
pub const QWEN4_QSA_IDX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_idx.spv"));
pub const QWEN4_PF_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_pf_ops.spv"));
pub const QWEN4_PF_OPS_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_pf_ops_sc.spv"));
pub const Q6KP_SCREEN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q6kp_screen.spv"));
pub const Q6KP_SCREEN_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q6kp_screen_sc.spv"));

pub const Q6KP_OP_REPACK: u32 = 0;
pub const Q6KP_OP_XMETA: u32 = 1;
pub const Q6KP_OP_SCREEN: u32 = 2;
pub const Q6KP_OP_SEED: u32 = 3;
pub const Q6KP_OP_RESCORE: u32 = 4;
pub const Q6KP_OP_FINALIZE: u32 = 5;
pub const Q6KP_OP_FULL_LOGITS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ6kp {
    pub n_rows: u32,
    pub k: u32,
    pub lo2_off_u32: u32,
    pub pad: u32,
}

#[allow(clippy::too_many_arguments)]
/// Repack canonical Q6_K sidecar codes `[n_rows * n_blk * 192]` into planar Q6KP (`hi4` + `lo2`)
/// directly on CPU in parallel (~20 ms for 417 MB -> ZERO extra transient GPU VRAM during load!).
pub fn repack_q6k_to_q6kp_cpu(src: &[u8], n_rows: usize, k: usize) -> (Vec<u8>, u32) {
    let nb = k / 256;
    let src_u32: &[u32] = bytemuck::cast_slice(src);
    let mut dst_u32 = vec![0u32; n_rows * nb * 48];
    let hi_u32_len = n_rows * nb * 32;
    let (hi_all, lo_all) = dst_u32.split_at_mut(hi_u32_len);

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_rows = n_rows.div_ceil(n_threads);
    let src_row_w = nb * 48;
    let hi_row_w = nb * 32;
    let lo_row_w = nb * 16;

    std::thread::scope(|s| {
        let mut hi_rest = hi_all;
        let mut lo_rest = lo_all;
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= n_rows { break; }
            let cnt = chunk_rows.min(n_rows - r0);
            let (hi_c, hi_t) = hi_rest.split_at_mut(cnt * hi_row_w);
            let (lo_c, lo_t) = lo_rest.split_at_mut(cnt * lo_row_w);
            hi_rest = hi_t;
            lo_rest = lo_t;
            let src_c = &src_u32[r0 * src_row_w..(r0 + cnt) * src_row_w];
            s.spawn(move || {
                for r in 0..cnt {
                    let sr = &src_c[r * src_row_w..(r + 1) * src_row_w];
                    let hr = &mut hi_c[r * hi_row_w..(r + 1) * hi_row_w];
                    let lr = &mut lo_c[r * lo_row_w..(r + 1) * lo_row_w];
                    for b in 0..nb {
                        let bc = b * 48;
                        for sub in 0..16usize {
                            let half128 = sub >> 3;
                            let q_grp = (sub >> 1) & 3;
                            let hi16 = sub & 1;
                            let ql_o = bc + half128 * 16 + (q_grp & 1) * 8 + hi16 * 4;
                            let qh_o = bc + 32 + half128 * 8 + hi16 * 4;
                            let nib_sh = (q_grp >> 1) * 4;
                            let qh_sh = q_grp * 2;
                            let u0 = ((sr[ql_o] >> nib_sh) & 0x0F0F_0F0F) | (((sr[qh_o] >> qh_sh) & 0x0303_0303) << 4);
                            let u1 = ((sr[ql_o + 1] >> nib_sh) & 0x0F0F_0F0F) | (((sr[qh_o + 1] >> qh_sh) & 0x0303_0303) << 4);
                            let u2 = ((sr[ql_o + 2] >> nib_sh) & 0x0F0F_0F0F) | (((sr[qh_o + 2] >> qh_sh) & 0x0303_0303) << 4);
                            let u3 = ((sr[ql_o + 3] >> nib_sh) & 0x0F0F_0F0F) | (((sr[qh_o + 3] >> qh_sh) & 0x0303_0303) << 4);
                            let h0 = (u0 >> 2) & 0x0F0F_0F0F;
                            let h1 = (u1 >> 2) & 0x0F0F_0F0F;
                            let h2 = (u2 >> 2) & 0x0F0F_0F0F;
                            let h3 = (u3 >> 2) & 0x0F0F_0F0F;
                            hr[b * 32 + sub * 2] = h0 | (h2 << 4);
                            hr[b * 32 + sub * 2 + 1] = h1 | (h3 << 4);
                            lr[b * 16 + sub] = (u0 & 0x0303_0303)
                                | ((u1 & 0x0303_0303) << 2)
                                | ((u2 & 0x0303_0303) << 4)
                                | ((u3 & 0x0303_0303) << 6);
                        }
                    }
                }
            });
        }
    });
    let mut dst_bytes = vec![0u8; dst_u32.len() * 4];
    dst_bytes.copy_from_slice(bytemuck::cast_slice(&dst_u32));
    (dst_bytes, hi_u32_len as u32)
}

pub fn pipe_q6kp_op(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    // `LUNATIC_Q6KP_SCREEN_NATIVE` (default ON): native Metal port of `q6kp_screen.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_Q6KP_SCREEN_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe_sg(
        if native { Q6KP_SCREEN_SPV } else { Q6KP_SCREEN_SC_SPV },
        &[b0, b1, b2, b3, b4, b5, b6, b7],
        16,
        128,
        &[(0, spec_op), (1, batch_m)],
        Some(32),
    )
}

// qwen4_pf_ops.comp op codes
pub const PF_OP_HC_NORM_F16: u32 = 0;
pub const PF_OP_HC_LO_SILU_F16: u32 = 1;
pub const PF_OP_PLE_CONV_ADD: u32 = 2;
pub const PF_OP_GDN_CONV_SILU: u32 = 3;
pub const PF_OP_GDN_NORM_GATE_F16: u32 = 4;
pub const PF_OP_IDX_K_POOL: u32 = 5;
pub const PF_OP_MOE_SORT_TILES: u32 = 6;
pub const PF_OP_SWIGLU_F16: u32 = 7;
pub const PF_OP_MOE_SHEXP_COMBINE: u32 = 8;
pub const PF_OP_COPY_LAST_RES: u32 = 9;
pub const PF_OP_F32_TO_F16: u32 = 10;
pub const PF_OP_MTP_PREP_F16: u32 = 11;
pub const PF_OP_HC_COMBINE_NORM_F16: u32 = 12;
pub const PF_OP_IDX_Q_PREP_F16: u32 = 13;
pub const PF_OP_RMS_NORM_F16: u32 = 14;
pub const PF_OP_MOE_GATHER_X_F16: u32 = 15;

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_op(
    gpu: &Gpu,
    spec_op: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
) -> Result<Pipe> {
    pipe_q4_pf_op8(gpu, spec_op, b0, b1, b2, b3, b4, b5, b5, b5)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_op8(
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
    // `LUNATIC_QWEN4_PF_OPS_NATIVE` (default ON): native Metal port of `qwen4_pf_ops.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_QWEN4_PF_OPS_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    let spv = if native { QWEN4_PF_OPS_SPV } else { QWEN4_PF_OPS_SC_SPV };
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            spv,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op)],
            32,
        )
    } else {
        gpu.new_pipe(
            spv,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op)],
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4QsaFa {
    pub layer: u32,
    pub ctx: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub n_tokens: u32,
    pub scale: f32,
    pub mask_stride: u32,
    pub tmask_stride: u32,
}

#[cfg(not(target_os = "macos"))]
fn int8_qk(gpu: &Gpu, kv_q8: bool) -> bool {
    kv_q8 && use_qsa_wave32(gpu) && gpu.coop_mat_i8_rdna3
        && std::env::var("LUNATIC_QSA_INT8").as_deref() == Ok("1")
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_fa_opt(
    gpu: &Gpu,
    kv_q8: bool,
    sparse: bool,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    smask: &Buf,
    tmask: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    let shader = if use_w32 { QWEN4_QSA_FA_WMMA_SPV } else { QWEN4_QSA_FA_SPV };
    #[cfg(not(target_os = "macos"))]
    let shader = if int8_qk(gpu, kv_q8) {
        &include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_int8.spv"))[..]
    } else { shader };
    gpu.new_pipe_sg(
        shader,
        &[q_buf, gate, kv_cache, out_f16, frame, smask, tmask],
        32,
        256,
        &[(0, kv_q8 as u32), (1, sparse as u32)],
        if use_w32 { 32 } else { 16 },
    )
}

pub fn pipe_q4_qsa_fa(
    gpu: &Gpu,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    pipe_q4_qsa_fa_opt(gpu, false, false, q_buf, gate, kv_cache, out_f16, frame, frame, frame)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4QsaFaSparse {
    pub layer: u32,
    pub ctx: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub n_tokens: u32,
    pub top_blk: u32,
    pub scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_fa_sparse(
    gpu: &Gpu,
    kv_q8: bool,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    union_blks: &Buf,
) -> Result<Pipe> {
    #[cfg(not(target_os = "macos"))]
    if use_qsa_wave32(gpu) {
        return gpu.new_pipe_sg(
            if int8_qk(gpu, kv_q8) {
                include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_gather_int8.spv"))
            } else {
                include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_gather.spv"))
            },
            &[q_buf, gate, kv_cache, out_f16, frame, union_blks], 28, 256,
            &[(0, kv_q8 as u32)], 32,
        );
    }
    gpu.new_pipe_sg(
        QWEN4_QSA_FA_SPARSE_SPV,
        &[q_buf, gate, kv_cache, out_f16, frame, union_blks],
        28,
        256,
        &[(0, kv_q8 as u32)],
        16,
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4QsaDecXmx {
    pub layer: u32,
    pub ctx: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub top_blk: u32,
    pub split_k: u32,
    pub scale: f32,
}

/// Wave32 uses one subgroup per query head, not a cooperative matrix.
pub fn use_qsa_wave32(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos") && gpu.coopmat.f16_m == 16 && gpu.has_ssc
        && gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_dec_xmx(
    gpu: &Gpu,
    spec_op: u32,
    kv_q8: bool,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
) -> Result<Pipe> {
    #[cfg(not(target_os = "macos"))]
    if use_qsa_wave32(gpu) {
        return gpu.new_pipe_sg(
            include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_dec_wave32.spv")),
            &[b0, b1, b2, b3, b4, b5], 28, 256,
            &[(0, spec_op), (1, kv_q8 as u32)], 32,
        );
    }
    let wg = if spec_op == 0 { 128u32 } else { 256u32 };
    gpu.new_pipe_sg(
        QWEN4_QSA_DEC_XMX_SPV,
        &[b0, b1, b2, b3, b4, b5],
        28,
        wg,
        &[(0, spec_op), (1, kv_q8 as u32), (2, wg)],
        16,
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4QsaIdx {
    pub layer: u32,
    pub max_pool: u32,
    pub q_off: u32,
    pub q_cnt: u32,
    pub top_blk: u32,
    pub scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_idx(
    gpu: &Gpu,
    spec_op: u32,
    idx_q_f16: &Buf,
    idx_pool: &Buf,
    scores_f16: &Buf,
    sel_blocks: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    let wg = if spec_op == 0 { 128u32 } else { 256u32 };
    #[cfg(not(target_os = "macos"))]
    if use_qsa_wave32(gpu) {
        return gpu.new_pipe_sg(
            include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_idx_wmma.spv")),
            &[idx_q_f16, idx_pool, scores_f16, sel_blocks, frame], 24, wg,
            &[(0, spec_op), (1, wg)], 32,
        );
    }
    gpu.new_pipe_sg(
        QWEN4_QSA_IDX_SPV,
        &[idx_q_f16, idx_pool, scores_f16, sel_blocks, frame],
        24,
        wg,
        &[(0, spec_op), (1, wg)],
        16,
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4GdnChunk {
    pub block: u32,
    pub n_v_heads: u32,
    pub n_k_heads: u32,
    pub conv_dim: u32,
    pub snap_stride: u32,
    pub n_tokens: u32,
}

pub fn pipe_q4_gdn_chunk(
    gpu: &Gpu,
    qkv: &Buf,
    gb: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    pipe_q4_gdn_chunk_opt(gpu, false, qkv, gb, state, out, frame)
}

pub const Q4_GDN_CHUNK_GY: u32 = 2;

pub fn pipe_q4_gdn_chunk_opt(
    gpu: &Gpu,
    qkv_f16: bool,
    qkv: &Buf,
    gb: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    gpu.new_pipe_sg(
        if use_w32 { QWEN4_GDN_CHUNK_WMMA_SPV } else { QWEN4_GDN_CHUNK_SPV },
        &[qkv, gb, state, out, frame],
        24,
        256,
        &[(0, qkv_f16 as u32)],
        if use_w32 { 32 } else { 16 },
    )
}

pub const Q4_MOE_IQ4XS: u32 = 0;
pub const Q4_MOE_Q4K: u32 = 1;
pub const Q4_MOE_Q5K: u32 = 2;
pub const Q4_MOE_NVFP4: u32 = 3;
pub const Q4_MOE_Q6K: u32 = 4;
pub const Q4_MOE_Q8: u32 = 5;
pub const Q4_MOE_IQ3S: u32 = 6;
pub const Q4_MOE_Q3K: u32 = 7;
pub const Q4_MOE_Q2K: u32 = 8;
pub const Q4_MOE_IQ3XXS: u32 = 9;
pub const Q4_MOE_IQ2S: u32 = 10;
pub const Q4_MOE_IQ2XS: u32 = 11;
pub const Q4_MOE_IQ2XXS: u32 = 12;
pub const Q4_MOE_IQ1S: u32 = 13;
pub const Q4_MOE_IQ1M: u32 = 14;
pub const Q4_MOE_Q4_0: u32 = 15;
pub const Q4_MOE_Q4_1: u32 = 16;
pub const Q4_MOE_Q5_0: u32 = 17;
pub const Q4_MOE_Q5_1: u32 = 18;
pub const Q4_MOE_IQ4NL: u32 = 19;
pub const Q4_MOE_BF16: u32 = 20;
pub const Q4_MOE_F16: u32 = 21;
pub const Q4_MOE_F32: u32 = 22;
pub const Q4_MOE_MXFP4: u32 = 23;

/// Single source of truth mapping any of the 24 `Canonical` GGUF formats to `qwen4_mm`
/// across BOTH Vulkan CoopMat (`qwen4_mm.comp`) and Metal 4 (`qwen4_mm.metal`).
pub fn canonical_mm_fmt(c: quant::Canonical) -> u32 {
    use quant::Canonical::*;
    match c {
        Q8 => Q4_MM_Q8,
        Q4K => Q4_MM_Q4K,
        Q5K => Q4_MM_Q5K,
        Q6K => Q4_MM_Q6K,
        Bf16 => Q4_MM_BF16,
        F32 => Q4_MM_F32,
        F16 => Q4_MM_F16,
        Nvfp4 => Q4_MM_NVFP4,
        Iq4Xs => Q4_MM_IQ4XS,
        Iq2S => Q4_MM_IQ2S,
        Iq3Xxs => Q4_MM_IQ3XXS,
        Iq3S => Q4_MM_IQ3S,
        Q2K => Q4_MM_Q2K,
        Q3K => Q4_MM_Q3K,
        Iq2Xs => Q4_MM_IQ2XS,
        Iq2Xxs => Q4_MM_IQ2XXS,
        Iq1S => Q4_MM_IQ1S,
        Iq1M => Q4_MM_IQ1M,
        Q4_0 => Q4_MM_Q4_0,
        Q4_1 => Q4_MM_Q4_1,
        Q5_0 => Q4_MM_Q5_0,
        Q5_1 => Q4_MM_Q5_1,
        Iq4Nl => Q4_MM_IQ4NL,
        Mxfp4 => Q4_MM_MXFP4,
    }
}

/// Single source of truth mapping any of the 24 `Canonical` GGUF formats to `qwen4_moe_mm` (`FMT = 0..23`)
/// across BOTH Vulkan CoopMat (`qwen4_moe_mm.comp`) and Metal 4 (`qwen4_moe_mm.metal`).
pub fn canonical_moe_fmt(c: quant::Canonical) -> u32 {
    use quant::Canonical::*;
    match c {
        Iq4Xs => Q4_MOE_IQ4XS,
        Q4K => Q4_MOE_Q4K,
        Q5K => Q4_MOE_Q5K,
        Nvfp4 => Q4_MOE_NVFP4,
        Q6K => Q4_MOE_Q6K,
        Q8 => Q4_MOE_Q8,
        Iq3S => Q4_MOE_IQ3S,
        Q3K => Q4_MOE_Q3K,
        Q2K => Q4_MOE_Q2K,
        Iq3Xxs => Q4_MOE_IQ3XXS,
        Iq2S => Q4_MOE_IQ2S,
        Iq2Xs => Q4_MOE_IQ2XS,
        Iq2Xxs => Q4_MOE_IQ2XXS,
        Iq1S => Q4_MOE_IQ1S,
        Iq1M => Q4_MOE_IQ1M,
        Q4_0 => Q4_MOE_Q4_0,
        Q4_1 => Q4_MOE_Q4_1,
        Q5_0 => Q4_MOE_Q5_0,
        Q5_1 => Q4_MOE_Q5_1,
        Iq4Nl => Q4_MOE_IQ4NL,
        Bf16 => Q4_MOE_BF16,
        F16 => Q4_MOE_F16,
        F32 => Q4_MOE_F32,
        Mxfp4 => Q4_MOE_MXFP4,
    }
}

/// Single source of truth mapping 22 `Canonical` formats (`all except F32 & NVFP4`) to `gemv_id_misc`
/// across BOTH Vulkan (`gemv_id_misc.comp`) and Metal 4 (`gemv_id_misc.metal`).
pub fn canonical_misc_fmt(c: quant::Canonical) -> Option<u32> {
    use crate::inkling::*;
    use quant::Canonical::*;
    Some(match c {
        Q5_0 => MISC_Q5_0,
        Iq4Nl => MISC_IQ4_NL,
        Iq4Xs => MISC_IQ4_XS,
        Q4K => MISC_Q4_K,
        Q5K => MISC_Q5_K,
        Q8 => MISC_Q8_0,
        Q6K => MISC_Q6_K,
        Q2K => MISC_Q2_K,
        Iq3S => MISC_IQ3_S,
        Q3K => MISC_Q3_K,
        Q4_0 => MISC_Q4_0,
        Q4_1 => MISC_Q4_1,
        Q5_1 => MISC_Q5_1,
        Iq3Xxs => MISC_IQ3_XXS,
        Iq2S => MISC_IQ2_S,
        Iq2Xs => MISC_IQ2_XS,
        Iq2Xxs => MISC_IQ2_XXS,
        Iq1S => MISC_IQ1_S,
        Iq1M => MISC_IQ1_M,
        Bf16 => MISC_BF16,
        F16 => MISC_F16,
        Mxfp4 => MISC_MXFP4,
        F32 | Nvfp4 => return None,
    })
}

/// Returns `true` if `c` requires the IQ grid lookup table (`kernels::tables_u32()`).
pub fn canonical_needs_iq_tab(c: quant::Canonical) -> bool {
    matches!(
        c,
        quant::Canonical::Iq1S
            | quant::Canonical::Iq1M
            | quant::Canonical::Iq2Xxs
            | quant::Canonical::Iq2Xs
            | quant::Canonical::Iq2S
            | quant::Canonical::Iq3Xxs
            | quant::Canonical::Iq3S
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4MoeMm {
    pub m: u32,
    pub k: u32,
    pub k_exp: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_mm(
    gpu: &Gpu,
    mode: u32,
    fmt: u32,
    bn: u32,
    out_f16: bool,
    codes: &Buf,
    params: &Buf,
    x_f16: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux_in: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_q4_moe_mm_ws(gpu, mode, fmt, bn, out_f16, codes, params, x_f16, sorted_slots, tile_table, aux_in, out, aux_in)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_mm_ws(
    gpu: &Gpu,
    mode: u32,
    fmt: u32,
    bn: u32,
    out_f16: bool,
    codes: &Buf,
    params: &Buf,
    x_f16: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux_in: &Buf,
    out: &Buf,
    exp_scales: &Buf,
) -> Result<Pipe> {
    pipe_q4_moe_mm_ws_acc(gpu, mode, fmt, bn, out_f16, false, codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_mm_ws_acc(
    gpu: &Gpu,
    mode: u32,
    fmt: u32,
    bn: u32,
    out_f16: bool,
    f16_acc: bool,
    codes: &Buf,
    params: &Buf,
    x_f16: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux_in: &Buf,
    out: &Buf,
    exp_scales: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    let wg = if cfg!(target_os = "macos") {
        if (bn == 32 || bn == 64) && gpu.has_mpp_matmul() && mode == 2 && !f16_acc && fmt != Q4_MOE_NVFP4 {
            64u32
        } else if bn == 64 {
            512u32
        } else if bn == 32 {
            256u32
        } else if bn == 16 || !gpu.has_nax() {
            128u32
        } else {
            64u32
        }
    } else {
        256u32
    };
    let bufs_8 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales];
    let bufs_9 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales, params];
    let bufs: &[&Buf] = if cfg!(target_os = "macos") { &bufs_9 } else { &bufs_8 };
    gpu.new_pipe_sg(
        if use_w32 { QWEN4_MOE_MM_WMMA_SPV } else { QWEN4_MOE_MM_SPV },
        bufs,
        12,
        wg,
        &[(0, mode), (1, fmt), (2, bn), (3, out_f16 as u32), (4, if use_w32 { 0 } else { f16_acc as u32 })],
        if use_w32 { 32 } else { 16 },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_mm_strided(
    gpu: &Gpu,
    mode: u32,
    fmt: u32,
    bn: u32,
    out_f16: bool,
    f16_acc: bool,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    codes: &Buf,
    params: &Buf,
    x_f16: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux_in: &Buf,
    out: &Buf,
    exp_scales: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    let wg = if cfg!(target_os = "macos") {
        if (bn == 32 || bn == 64) && gpu.has_mpp_matmul() && mode == 2 && !f16_acc && fmt != Q4_MOE_NVFP4 {
            64u32
        } else if bn == 64 {
            512u32
        } else if bn == 32 {
            256u32
        } else if bn == 16 || !gpu.has_nax() {
            128u32
        } else {
            64u32
        }
    } else {
        256u32
    };
    let mut spec = vec![
        (0, mode),
        (1, fmt),
        (2, bn),
        (3, out_f16 as u32),
        (4, if use_w32 { 0 } else { f16_acc as u32 }),
    ];
    if exp_c_bytes != 0 {
        spec.push((5, exp_c_bytes));
        spec.push((6, exp_p_bytes));
        if pinned_params {
            spec.push((7, 1));
        }
    }
    let bufs_8 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales];
    let bufs_9 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales, params];
    let bufs: &[&Buf] = if cfg!(target_os = "macos") { &bufs_9 } else { &bufs_8 };
    gpu.new_pipe_sg(
        if use_w32 { QWEN4_MOE_MM_WMMA_SPV } else { QWEN4_MOE_MM_SPV },
        bufs,
        12,
        wg,
        &spec,
        if use_w32 { 32 } else { 16 },
    )
}

/// Fused Apple Silicon Metal `MODE = 4` Grouped MoE `Gate + Up + SwiGLU -> BF16` (`BM_OUT = BM / 2` per tensor,
/// loading `x_f16` into `sh_b` once and handing off FP16 `gate` via `sh_a` SRAM with zero intermediate DRAM traffic).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_gate_up_strided(
    gpu: &Gpu,
    fmt: u32,
    bn: u32,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    gate_codes: &Buf,
    gate_params: &Buf,
    up_codes: &Buf,
    up_params: &Buf,
    x_f16: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    out_bf16: &Buf,
    exp_scales: &Buf,
) -> Result<Pipe> {
    let wg = if (bn == 32 || bn == 64) && gpu.has_mpp_matmul() && fmt != Q4_MOE_NVFP4 {
        64u32
    } else if bn == 64 {
        512u32
    } else if bn == 32 {
        256u32
    } else if bn == 16 || !gpu.has_nax() {
        128u32
    } else {
        64u32
    };
    let mut spec = vec![(0, 4u32), (1, fmt), (2, bn), (3, 1u32), (4, 0u32)];
    if exp_c_bytes != 0 {
        spec.push((5, exp_c_bytes));
        spec.push((6, exp_p_bytes));
        if pinned_params {
            spec.push((7, 1));
        }
    }
    gpu.new_pipe_sg(
        QWEN4_MOE_MM_SPV,
        &[gate_codes, gate_params, x_f16, sorted_slots, tile_table, up_codes, out_bf16, exp_scales, up_params],
        12,
        wg,
        &spec,
        16,
    )
}

// qwen4_mm.comp FMT codes
pub const Q4_MM_Q8: u32 = 0;
pub const Q4_MM_Q4K: u32 = 1;
pub const Q4_MM_Q5K: u32 = 2;
pub const Q4_MM_Q6K: u32 = 3;
pub const Q4_MM_BF16: u32 = 4;
pub const Q4_MM_F32: u32 = 5;
pub const Q4_MM_F16: u32 = 6;
pub const Q4_MM_NVFP4: u32 = 7;
pub const Q4_MM_IQ4XS: u32 = 8;
pub const Q4_MM_IQ2S: u32 = 9;
pub const Q4_MM_IQ3XXS: u32 = 10;
pub const Q4_MM_IQ3S: u32 = 11;
pub const Q4_MM_Q2K: u32 = 12;
pub const Q4_MM_Q3K: u32 = 13;
pub const Q4_MM_IQ2XS: u32 = 14;
pub const Q4_MM_IQ2XXS: u32 = 15;
pub const Q4_MM_IQ1S: u32 = 16;
pub const Q4_MM_IQ1M: u32 = 17;
pub const Q4_MM_Q4_0: u32 = 18;
pub const Q4_MM_Q4_1: u32 = 19;
pub const Q4_MM_Q5_0: u32 = 20;
pub const Q4_MM_Q5_1: u32 = 21;
pub const Q4_MM_IQ4NL: u32 = 22;
/// Vulkan ASR: Q4_1 blocks in [row / 32, k / 32, row % 32] order.
pub const Q4_MM_Q4_1_TILE: u32 = 23;
/// Q4_K with one lossless FP32 scale/offset pair per 256 weights (Glimmer INT4).
pub const Q4_MM_Q4K_UNIFORM: u32 = 24;
/// MXFP4 (32-elem blocks: 1-byte E8M0 scale + 16-byte E2M1 nibbles).
pub const Q4_MM_MXFP4: u32 = 25;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4Mm {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub split_k: u32,
    pub hc: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm_q8(
    gpu: &Gpu,
    fmt: u32,
    out_mode: u32,
    bm: u32,
    bn: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    y: &Buf,
    aux_in: &Buf,
    sa: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(cfg!(target_os = "macos") && out_mode != 2, "pipe_q4_mm_q8 requires macOS Metal and out_mode != 2");
    // On Apple10+ (M5/M6+ NAX), `(32, 8)` uses `WG = 64` (2 simdgroups -> `SUB_M = 16, SUB_N = 8`),
    // keeping 32-row threadgroup granularity for 16..20-core M5/M5 Pro occupancy while satisfying
    // `SUB_M % 16 == 0` for hardware NAX `matmul2d(16, 8, 64)`! On M1-M4, `WG = 128` (`SG_M = 4`, `8x8`
    // sub-tile) keeps 4 WGs/core with software-pipelined register prefetch.
    let (wg, sg_m) = match (bm, bn) {
        (128, 256) | (64, 256) => (1024u32, 4u32),
        (128, 128) => (512u32, 4u32),
        (64, 128) => (256u32, 2u32),
        (128, 64) => (256u32, 4u32),
        (32, 8) if gpu.has_nax() && out_mode != 3 => (64u32, 2u32),
        (64, 16) | (_, 8) => (128u32, 4u32),
        (128, _) => (128u32, 4u32),
        _ => (128u32, 2u32),
    };
    gpu.new_pipe_sg(
        QWEN4_MM_SPV,
        &[codes, params, q8, y, aux_in, sa],
        20,
        wg,
        &[(0, fmt), (1, 2u32), (2, out_mode), (3, bm), (4, bn), (5, wg), (6, 0u32), (7, sg_m)],
        16,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm(
    gpu: &Gpu,
    fmt: u32,
    x_f16: bool,
    out_mode: u32,
    bm: u32,
    bn: u32,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    y: &Buf,
    aux_in: &Buf,
    aux_out: &Buf,
) -> Result<Pipe> {
    pipe_q4_mm_acc(gpu, fmt, x_f16, out_mode, bm, bn, false, codes, params, x, y, aux_in, aux_out)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm_acc(
    gpu: &Gpu,
    fmt: u32,
    x_f16: bool,
    out_mode: u32,
    bm: u32,
    bn: u32,
    f16_acc: bool,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    y: &Buf,
    aux_in: &Buf,
    aux_out: &Buf,
) -> Result<Pipe> {
    pipe_q4_mm_acc_grid(gpu, fmt, x_f16, out_mode, bm, bn, f16_acc, false, codes, params, x, y, aux_in, aux_out)
}

/// `pipe_q4_mm_acc` with `SWAP_GRID`: dispatch as `(n_tiles, m_tiles, 1)` so every N tile of one
/// weight block runs consecutively and reuses it from L2 (Wave32 WMMA only; ignored elsewhere).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm_acc_grid(
    gpu: &Gpu,
    fmt: u32,
    x_f16: bool,
    out_mode: u32,
    bm: u32,
    bn: u32,
    f16_acc: bool,
    swap_grid: bool,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    y: &Buf,
    aux_in: &Buf,
    aux_out: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16;
    if use_w32 {
        anyhow::ensure!(
            bm >= 16 && bm % 16 == 0 && bn >= 16 && bn % 16 == 0,
            "pipe_q4_mm_acc: RDNA3 Wave32 WMMA requires bm,bn multiples of 16 (got {bm}x{bn})"
        );
        let m16 = bm / 16;
        let n16 = bn / 16;
        // On RDNA 3 / 3.5 Wave32, keep RM*CN <= 8 (<=64 VGPRs -> zero scratch spill, 4+ waves/SIMD!).
        let wg_w32 = if bm >= 128 && bn >= 256 {
            512u32
        } else if bm >= 128 && bn >= 128 {
            256u32
        } else if m16 * n16 < 4 {
            64u32
        } else {
            128u32
        };
        let n_sg = wg_w32 / 32;
        let sg_m_w32 = [4u32, 2, 1, 8, 16]
            .into_iter()
            .find(|&s| s <= n_sg && n_sg % s == 0 && m16 % s == 0 && n16 % (n_sg / s) == 0)
            .unwrap_or(1);
        return gpu.new_pipe_sg(
            QWEN4_MM_WMMA_SPV,
            &[codes, params, x, y, aux_in, aux_out],
            20,
            wg_w32,
            &[(0, fmt), (1, x_f16 as u32), (2, out_mode), (3, bm), (4, bn), (5, wg_w32), (6, 0u32), (7, sg_m_w32), (8, swap_grid as u32)],
            32,
        );
    }
    let _ = swap_grid;
    if cfg!(target_os = "macos") {
        let (wg, sg_m) = match (bm, bn) {
            (128, 256) | (64, 256) => (1024u32, 4u32),
            (128, 128) => (512u32, 4u32),
            (64, 128) => (256u32, 2u32),
            (128, 64) => (256u32, 4u32),
            (32, 8) if gpu.has_nax() && !f16_acc && out_mode != 3 => (64u32, 2u32),
            (64, 16) | (_, 8) => (128u32, 4u32),
            (128, _) => (128u32, 4u32),
            _ => (128u32, 2u32),
        };
        return gpu.new_pipe_sg(
            QWEN4_MM_SPV,
            &[codes, params, x, y, aux_in, aux_out],
            20,
            wg,
            &[(0, fmt), (1, x_f16 as u32), (2, out_mode), (3, bm), (4, bn), (5, wg), (6, f16_acc as u32), (7, sg_m)],
            16,
        );
    }
    // Intel Xe2/Xe3 SIMD16 8x16x16 CoopMat: guarantee RM >= 1 and CN >= 1 for every valid (bm, bn) tile!
    anyhow::ensure!(
        bm >= 8 && bm % 8 == 0 && bn >= 16 && bn % 16 == 0,
        "pipe_q4_mm_acc: Intel Xe SIMD16 CoopMat requires bm%8==0 and bn%16==0 (got {bm}x{bn})"
    );
    let m8 = bm / 8;
    let n16 = bn / 16;
    let wg = if (bm == 128 || bm == 64) && bn == 256 {
        512u32
    } else if m8 * n16 < 8 {
        64u32
    } else {
        128u32
    };
    let n_sg = wg / 16;
    let pref = if bm == 64 && bn == 128 {
        [2u32, 4, 8, 1]
    } else {
        [4u32, 8, 2, 1]
    };
    let sg_m = pref
        .into_iter()
        .find(|&s| s <= n_sg && n_sg % s == 0 && m8 % s == 0 && n16 % (n_sg / s) == 0)
        .ok_or_else(|| anyhow::anyhow!("pipe_q4_mm_acc: no valid SIMD16 subgroup grid for {bm}x{bn} (wg={wg})"))?;
    gpu.new_pipe_sg(
        QWEN4_MM_SPV,
        &[codes, params, x, y, aux_in, aux_out],
        20,
        wg,
        &[(0, fmt), (1, x_f16 as u32), (2, out_mode), (3, bm), (4, bn), (5, wg), (6, f16_acc as u32), (7, sg_m)],
        16,
    )
}

// qwen4_ops.comp op codes
pub const Q4_OP_HC_NORM_Q: u32 = 0;
pub const Q4_OP_HC_LO_SILU_Q: u32 = 1;
pub const Q4_OP_HC_GATE_MIX_Q: u32 = 2;
pub const Q4_OP_HC_COMBINE: u32 = 3;
pub const Q4_OP_PLE_GATE_NORM: u32 = 4;
pub const Q4_OP_PLE_CONV_ADD: u32 = 5;
pub const Q4_OP_GDN_CONV_SILU: u32 = 6;
pub const Q4_OP_GDN_QK_NORM_GB: u32 = 7;
pub const Q4_OP_GDN_NORM_GATE_Q: u32 = 8;
pub const Q4_OP_ROUTER_TOP8: u32 = 9;
pub const Q4_OP_ROUTER_DEDUP: u32 = 10;
pub const Q4_OP_SWIGLU_Q: u32 = 11;
pub const Q4_OP_MOE_SHEXP_COMBINE: u32 = 12;
pub const Q4_OP_GEMV_BF16: u32 = 13;
pub const Q4_OP_MTP_PREP_Q: u32 = 14;
pub const Q4_OP_HC_COMBINE_NORM_Q: u32 = 15;
pub const Q4_OP_RMS_NORM_Q: u32 = 16;
pub const Q4_OP_DF2_CONV: u32 = 17;
pub const Q4_OP_DF2_KV_COMMIT: u32 = 18;
pub const Q4_OP_DF2_ATTN_PREP: u32 = 19;
pub const Q4_OP_DF2_ATTN_RING: u32 = 20;
pub const Q4_OP_DF2_TOPK16: u32 = 21;
pub const Q4_OP_PACK_TAP_F16: u32 = 22;
pub const Q4_OP_DF2_SWIGLU_F16: u32 = 23;
pub const Q4_OP_DF2_INIT_BLOCK: u32 = 24;
pub const Q4_OP_F16_TO_Q8: u32 = 25;
pub const Q4_OP_MOE_COMBINE_NORM_Q: u32 = 26;
pub const Q4_OP_HC_UP_GATE_MIX_Q: u32 = 27;
pub const Q4_OP_TREE_COMPACT_KV: u32 = 28;
pub const Q4_RMODE_TREE: u32 = 0x0800_0000;

// qwen4_qsa.comp op codes
pub const QSA_OP_PREP: u32 = 0;
pub const QSA_OP_IDX_PREP: u32 = 1;
pub const QSA_OP_IDX_SCORE: u32 = 2;
pub const QSA_OP_IDX_TOPK: u32 = 3;
pub const QSA_OP_ATTN_GATE_Q: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4Op {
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
pub fn q4_op_push(op: u32, a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcQ4Op { op, a0, a1, a2, a3, a4, f0, f1 }).to_vec()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4Gdn {
    pub block: u32,
    pub n_v_heads: u32,
    pub n_k_heads: u32,
    pub s_v: u32,
    pub conv_dim: u32,
    pub snap_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4Qsa {
    pub op: u32,
    pub layer: u32,
    pub ctx: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub n_rot: u32,
    pub top_blk: u32,
    pub f0: f32,
    pub f1: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_op(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
) -> Result<Pipe> {
    pipe_q4_op7(gpu, spec_op, batch_m, b0, b1, b2, b3, b4, b5, b5)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_op7(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
) -> Result<Pipe> {
    pipe_q4_op10(gpu, spec_op, batch_m, b0, b1, b2, b3, b4, b5, b6, b6, b6, b6)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_op10(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
    b8: &Buf,
    b9: &Buf,
) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            QWEN4_OPS_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7, b8, b9],
            32,
            256,
            &[(0, spec_op), (1, batch_m)],
            32,
        )
    } else {
        gpu.new_pipe(
            QWEN4_OPS_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7, b8, b9],
            32,
            256,
            &[(0, spec_op), (1, batch_m)],
        )
    }
}

pub fn pipe_q4_gdn(
    gpu: &Gpu,
    batch_m: u32,
    qkv: &Buf,
    gb: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(QWEN4_GDN_SPV, &[qkv, gb, state, out, frame], 24, 128, &[(0, batch_m)], 32)
    } else {
        gpu.new_pipe(QWEN4_GDN_SPV, &[qkv, gb, state, out, frame], 24, 128, &[(0, batch_m)])
    }
}

/// Q8_0 GEMV pipeline with compile-time specialization for token batch `m`,
/// single-row (`one_row`), and dual-row (`two_rows`) reduction strategies.
pub fn pipe_q8_m_opt_rows(
    gpu: &Gpu,
    m: u32,
    one_row: bool,
    two_rows: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let two = (!one_row && two_rows) as u32;
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            crate::inkling::GEMV_Q8_SPV,
            &[codes, params, q8, sa, out],
            12,
            256,
            &[(0, m), (1, one_row as u32), (2, two)],
            32,
        )
    } else {
        gpu.new_pipe(
            crate::inkling::GEMV_Q8_SPV,
            &[codes, params, q8, sa, out],
            12,
            256,
            &[(0, m), (1, one_row as u32), (2, two)],
        )
    }
}

pub fn pipe_q8_m_opt(
    gpu: &Gpu,
    m: u32,
    one_row: bool,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    pipe_q8_m_opt_rows(gpu, m, one_row, false, codes, params, q8, sa, out)
}

/// Hardware-Matrix (`simdgroup_matrix` on M1–M4, `matmul2d` NAX on M5+) batched `Q8_0` kernel
/// (`BM = 64` rows/WG, `WG = 128`, `SPEC_3 = 1`; `gx = rows.div_ceil(64)`) for `m in 1..=8` on macOS Metal.
pub fn pipe_q8_m_mma(
    gpu: &Gpu,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(cfg!(target_os = "macos") && (1..=8).contains(&m), "pipe_q8_m_mma requires macOS Metal and m in 1..=8");
    gpu.new_pipe_sg(
        crate::inkling::GEMV_Q8_SPV,
        &[codes, params, q8, sa, out],
        12,
        128,
        &[(0, m), (1, 0), (2, 0), (3, 1)],
        32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    pipe_q4_qsa_kv(gpu, spec_op, batch_m, false, b0, b1, b2, b3, b4, b5, b6, b7)
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_kv(
    gpu: &Gpu,
    spec_op: u32,
    batch_m: u32,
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
            QWEN4_QSA_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            40,
            256,
            &[(0, spec_op), (1, batch_m), (2, kv_q8 as u32)],
            32,
        )
    } else {
        gpu.new_pipe(
            QWEN4_QSA_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            40,
            256,
            &[(0, spec_op), (1, batch_m), (2, kv_q8 as u32)],
        )
    }
}
