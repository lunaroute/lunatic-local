//! Vision Transformer (`vit_ops.comp` + `vit_fa_xmx.comp`) Vulkan kernel wrappers for `qwen3vl` and `inkling2v`.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const VIT_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vit_ops.spv"));
pub const VIT_OPS_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vit_ops_sc.spv"));
pub const VIT_FA_XMX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vit_fa_xmx.spv"));

pub const VIT_OP_LAYERNORM_F16: u32 = 0;
pub const VIT_OP_BIAS_ROPE_QKV: u32 = 1;
pub const VIT_OP_ATTN_BIDIR_F16: u32 = 2;
pub const VIT_OP_BIAS_LS_RES_LN_F16: u32 = 3;
pub const VIT_OP_BIAS_GELU_F16: u32 = 4;
pub const VIT_OP_MERGE_F16: u32 = 5;
pub const VIT_OP_PIXSHUFFLE_F16: u32 = 6;
pub const VIT_OP_RMSNORM_F32: u32 = 7;
pub const VIT_OP_QUANT_Q8: u32 = 8;

#[allow(clippy::too_many_arguments)]
pub fn pipe_vit_op(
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
    #[cfg(not(target_os = "macos"))]
    if spec_op == VIT_OP_BIAS_ROPE_QKV && use_vit_wmma(gpu) {
        let shader = include_bytes!(concat!(env!("OUT_DIR"), "/vit_rope_wmma.spv"));
        return gpu.new_pipe_sg(shader, &[b0, b1, b2, b3, b4, b5, b6, b7], 32, 64, &[], Some(32));
    }
    // `LUNATIC_VIT_OPS_NATIVE` (default ON): native Metal port of `vit_ops.comp`.
    // `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_VIT_OPS_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    gpu.new_pipe_sg(
        if native { VIT_OPS_SPV } else { VIT_OPS_SC_SPV },
        &[b0, b1, b2, b3, b4, b5, b6, b7],
        32,
        256,
        &[(0, spec_op)],
        Some(32),
    )
}

/// QKV + bias + 2D RoPE written as head-major **F16** (`vit_rope_wmma.comp`) for a cooperative-matrix
/// attention kernel (`COHERE_OP_ENC_ATTN` on RDNA WMMA and Intel Arc XMX, `vit_fa_xmx`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_vit_rope_f16(
    gpu: &Gpu,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        let _ = (gpu, b0, b1, b2, b3, b4, b5, b6, b7);
        anyhow::bail!("pipe_vit_rope_f16 is a Vulkan shader (macOS uses vit_ops.metal)")
    }
    #[cfg(not(target_os = "macos"))]
    {
        let shader = include_bytes!(concat!(env!("OUT_DIR"), "/vit_rope_wmma.spv"));
        gpu.new_pipe_sg(shader, &[b0, b1, b2, b3, b4, b5, b6, b7], 32, 64, &[], Some(32))
    }
}

pub fn use_vit_wmma(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos") && gpu.coopmat.f16_m == 16
}

/// Hardware Xe2/Xe3 8x16x16 XMX Cooperative Matrix bidirectional FlashAttention-2 (`d_head <= 80`).
pub fn pipe_vit_fa_xmx(
    gpu: &Gpu,
    q: &Buf,
    k: &Buf,
    v: &Buf,
    out_f16: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe_sg(VIT_FA_XMX_SPV, &[q, k, v, out_f16], 32, 128, &[], Some(16))
}
