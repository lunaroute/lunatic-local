//! RecursiveSI Flint (`flint`) Vulkan kernels: fused elementwise/router/MoE ops and
//! XMX GQA-8 attention with learned `attn_sinks`, SWA-513 ring, and NoPE global KV.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const FLINT_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flint_ops.spv"));
pub const FLINT_OPS_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flint_ops_sc.spv"));
pub const FLINT_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flint_attn.spv"));
pub const FLINT_ATTN_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flint_attn_wmma.spv"));

/// Fixed-width Metal decode specializations. The block counts are compile-time
/// bounds on both activation staging and weight loads; keep the push in sync.
#[cfg(target_os = "macos")]
pub fn pipe_flint_iq2xxs(gpu: &Gpu, pc: &crate::inkling::PcIdMisc, bufs: [&Buf; 8]) -> Result<(Pipe, u32)> {
    anyhow::ensure!(matches!(pc.n_blocks, 2 | 8), "expected K=512 or K=2048");
    let wg = if pc.n_blocks == 2 { 512 } else { 1024 };
    let p = gpu.new_pipe(
        crate::inkling::GEMV_ID_MISC_SPV, &bufs, 20, wg,
        &[(0, crate::inkling::MISC_IQ2_XXS), (1, 1), (2, pc.n_blocks), (3, wg)],
    )?;
    Ok((p, pc.n_rows.div_ceil(wg / 32)))
}

#[cfg(target_os = "macos")]
pub fn pipe_flint_q4k(gpu: &Gpu, pc: &crate::PcL4t, bufs: [&Buf; 5]) -> Result<(Pipe, u32)> {
    anyhow::ensure!(matches!(pc.n_blocks, 4 | 8 | 16), "expected K=1024, 2048 or 4096");
    let [codes, params, q8, sa, out] = bufs;
    let wg = if pc.n_blocks == 4 { 256 } else { 512 };
    let p = gpu.new_pipe(
        crate::KQ_SPV,
        &[codes, params, q8, sa, out, out, out, out, out, out, out, out],
        8, wg, &[(0, 5), (1, 128), (2, 16), (3, 1), (4, 1), (5, pc.n_blocks)],
    )?;
    Ok((p, pc.n_rows.div_ceil(wg / 32)))
}

pub const FL_OP_RMSNORM_Q: u32 = 0;
pub const FL_OP_RES_ADD_RMSNORM_Q: u32 = 1;
pub const FL_OP_QK_NORM_ROPE_KV: u32 = 2;
pub const FL_OP_ROUTER_SIGMOID_TOP6: u32 = 3;
pub const FL_OP_SWIGLU_Q: u32 = 4;
pub const FL_OP_MOE_SHEXP_ADD_NORM_Q: u32 = 5;
pub const FL_OP_RMSNORM_F16: u32 = 6;
pub const FL_OP_RES_ADD_RMSNORM_F16: u32 = 7;
pub const FL_OP_SWIGLU_F16: u32 = 8;
pub const FL_OP_MOE_SHEXP_COMBINE_NORM_F16: u32 = 9;
pub const FL_OP_COPY_LAST: u32 = 10;
pub const FL_OP_ARGMAX_ROWS: u32 = 11;

#[allow(clippy::too_many_arguments)]
pub fn pipe_flint_op(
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
    // `LUNATIC_FLINT_OPS_NATIVE` (default ON): native Metal port of `flint_ops.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_FLINT_OPS_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    let spv = if native { FLINT_OPS_SPV } else { FLINT_OPS_SC_SPV };
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            spv,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op), (1, kv_q8 as u32)],
            32,
        )
    } else {
        gpu.new_pipe(
            spv,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            32,
            256,
            &[(0, spec_op), (1, kv_q8 as u32)],
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcFlintAttn {
    pub layer: u32,
    pub kv_len: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub n_swa: u32,
    pub split_k: u32,
    pub scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_flint_attn(
    gpu: &Gpu,
    spec_op: u32,
    kv_q8: bool,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
) -> Result<Pipe> {
    let use_w32 = gpu.coopmat.f16_m == 16 || (gpu.coopmat.f16_m != 8 && gpu.subgroup.0 >= 32);
    if use_w32 {
        let wg = if spec_op == 0 { 256u32 } else { 128u32 };
        gpu.new_pipe_sg(
            FLINT_ATTN_WMMA_SPV,
            &[b0, b1, b2, b3, b4],
            28,
            wg,
            &[(0, spec_op), (1, kv_q8 as u32), (2, wg)],
            32,
        )
    } else {
        let wg = if spec_op == 2 { 256u32 } else { 128u32 };
        gpu.new_pipe_sg(
            FLINT_ATTN_SPV,
            &[b0, b1, b2, b3, b4],
            28,
            wg,
            &[(0, spec_op), (1, kv_q8 as u32), (2, wg)],
            16,
        )
    }
}
