//! Vulkan (RDNA Wave32 WMMA) and Apple Silicon Metal kernel descriptors for
//! Nemotron 3.5 Transcribe (PEE audio encoder + speaker fusion).
//!
//! PEE matrix products reuse `qwen4_mm` (F16 weights, F16 activations, IEEE RNE F16 outputs)
//! and LayerNorm/im2col reuse `whisper_ops`. Bindings and push constants are documented in the
//! shader sources (`nemotron_pee_ops.{comp,metal}`, `pee_attn_d128.{comp,metal}`).

use crate::nemotron3_diar::DiarMmL;
use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const NEMOTRON_PEE_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron_pee_ops.spv"));
pub const PEE_MM_GENERIC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pee_mm_generic.spv"));
pub const PEE_ATTN_D128_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pee_attn_d128.spv"));
/// AMD RDNA 3/3.5 Wave32 (`16x16x16`) variant of the PEE attention; `PEE_ATTN_D128_SPV` is the
/// generic threadwise kernel on Linux and the native Metal blob on macOS.
pub const PEE_ATTN_D128_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pee_attn_d128_wmma.spv"));
#[cfg(not(target_os = "macos"))]
pub const PEE_MM_RNE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_f16_rne_wmma.spv"));

/// QKV split + optional per-head Q/K LayerNorm + NeoX partial half-split RoPE.
pub const PEE_OP_QKV_NORM_ROPE: u32 = 0;
/// Speaker-cache pooling + threshold + diarizer kernel injection + ASR LayerNorm (in place).
pub const PEE_OP_FUSE_INPLACE_F16: u32 = 1;
/// F16 + F32 bias -> F32 conversion.
pub const PEE_OP_F16_BIAS_TO_F32: u32 = 2;

/// Queries per workgroup of the PEE Dh=128 attention kernel (32 on both Metal and RDNA Vulkan).
pub const PEE_ATTN_ROWS: u32 = 32;

/// Fixed 64x64 non-swapped tile of `pee_mm_generic.comp` — the dispatch grid and the shader must agree.
pub const PEE_MM_GENERIC_LAY: DiarMmL = DiarMmL { bm: 64, bn: 64, wg: 128, sg_m: 4, swap: false };

/// PEE GEMM layout for a device `f16_m` and `LUNATIC_PEE_MM` value: 64x64 non-swapped on Metal
/// (`qwen4_mm.metal`), 64x128 swapped on Linux RDNA Wave32 WMMA (`qwen4_mm_f16_rne_wmma`), 64x64
/// non-swapped on Intel Xe2/Xe3 XMX (`qwen4_mm` `8x16x16` branch, wg 128), and always the generic
/// layout when `LUNATIC_PEE_MM=generic` picks `pee_mm_generic.comp`.
pub fn pee_mm_layout_for(f16_m: u32, env: Option<&str>) -> Result<DiarMmL> {
    if cfg!(target_os = "macos") {
        return Ok(DiarMmL { bm: 64, bn: 64, wg: 128, sg_m: 2, swap: false });
    }
    if pee_mm_use_generic(env)? {
        return Ok(PEE_MM_GENERIC_LAY);
    }
    Ok(if f16_m == 16 {
        DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: true }
    } else {
        PEE_MM_GENERIC_LAY
    })
}

/// [`pee_mm_layout_for`] for the loaded device and the process environment. A bogus
/// `LUNATIC_PEE_MM` is reported by `pipe_pee_mm`; here it falls back to the generic layout.
pub fn pee_mm_layout(gpu: &Gpu) -> DiarMmL {
    pee_mm_layout_for(gpu.coopmat.f16_m, std::env::var("LUNATIC_PEE_MM").ok().as_deref())
        .unwrap_or(PEE_MM_GENERIC_LAY)
}

/// Dispatch grid `(gx, gy, 1)` for a PEE GEMM with output rows `m` and tokens `n`.
pub fn pee_mm_grid(l: DiarMmL, m: u32, n: u32) -> (u32, u32, u32) {
    let (mx, ny) = (m.div_ceil(l.bm), n.div_ceil(l.bn));
    if l.swap { (ny, mx, 1) } else { (mx, ny, 1) }
}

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
    gpu.new_pipe_sg(
        NEMOTRON_PEE_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcPee>() as u32,
        wg,
        #[cfg(target_os = "macos")]
        &[(0, op)],
        #[cfg(not(target_os = "macos"))]
        &[(0, op), (2, wg)],
        32,
    )
}

/// `LUNATIC_PEE_MM`: unset / `auto` -> the device default (Intel XMX `qwen4_mm`, RDNA WMMA);
/// `generic` -> the threadwise `pee_mm_generic` shader. Anything else is an error.
pub fn pee_mm_use_generic(v: Option<&str>) -> Result<bool> {
    match v {
        None | Some("" | "auto") => Ok(false),
        Some("generic") => Ok(true),
        Some(other) => anyhow::bail!("LUNATIC_PEE_MM={other}: expected `auto` or `generic`"),
    }
}

/// Generic threadwise F16 GEMM (`pee_mm_generic.comp`, wg 128, 64x64 tile); `LUNATIC_PEE_MM=generic`.
pub fn pipe_pee_mm_generic(gpu: &Gpu, l: DiarMmL, w: &Buf, x: &Buf, y: &Buf, dummy: &Buf) -> Result<Pipe> {
    use crate::qwen4::PcQ4Mm;
    anyhow::ensure!(
        l.bm == PEE_MM_GENERIC_LAY.bm && l.bn == PEE_MM_GENERIC_LAY.bn && !l.swap,
        "pee_mm_generic requires the 64x64 non-swapped layout (got {}x{} swap={})",
        l.bm, l.bn, l.swap
    );
    let _ = (l.wg, l.sg_m);
    gpu.new_pipe_sg(
        PEE_MM_GENERIC_SPV,
        &[w, dummy, x, y, dummy, dummy],
        std::mem::size_of::<PcQ4Mm>() as u32,
        128,
        &[],
        0,
    )
}

/// F16 GEMM with RNE F16 output (matching CUDA/torch), used by the PEE encoder.
pub fn pipe_pee_mm(gpu: &Gpu, l: DiarMmL, w: &Buf, x: &Buf, y: &Buf, dummy: &Buf) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        use crate::qwen4::{pipe_q4_mm_acc, Q4_MM_F16};
        let _ = (l.wg, l.sg_m, l.swap);
        pipe_q4_mm_acc(gpu, Q4_MM_F16, true, 1, l.bm, l.bn, false, w, dummy, x, y, dummy, dummy)
    }
    #[cfg(not(target_os = "macos"))]
    {
        use crate::qwen4::Q4_MM_F16;
        if pee_mm_use_generic(std::env::var("LUNATIC_PEE_MM").ok().as_deref())? {
            return pipe_pee_mm_generic(gpu, l, w, x, y, dummy);
        }
        if gpu.coopmat.f16_m == 16 {
            use crate::qwen4::PcQ4Mm;
            gpu.new_pipe_sg(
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
            )
        } else {
            // Intel Xe2/Xe3 XMX `8x16x16` branch of `qwen4_mm`; it derives wg/sg_m itself.
            crate::qwen4::pipe_q4_mm_acc(gpu, Q4_MM_F16, true, 1, l.bm, l.bn, false, w, dummy, x, y, dummy, dummy)
        }
    }
}

/// Bidirectional FlashAttention for the PEE ASR branch (Dh = 128), same push constants
/// as Whisper: a0 = L, a1 = H, a2 = d (0 -> 128), a3 = keys (0 -> L), f0 = softmax scale.
pub fn pipe_pee_attn(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, y: &Buf) -> Result<Pipe> {
    use crate::whisper::PcWhisper;
    #[cfg(target_os = "macos")]
    {
        gpu.new_pipe_sg(
            PEE_ATTN_D128_SPV,
            &[q, k, v, y],
            std::mem::size_of::<PcWhisper>() as u32,
            128,
            &[],
            32,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let spv = if gpu.coopmat.f16_m == 16 { PEE_ATTN_D128_WMMA_SPV } else { PEE_ATTN_D128_SPV };
        gpu.new_pipe_sg(
            spv,
            &[q, k, v, y],
            std::mem::size_of::<PcWhisper>() as u32,
            64,
            &[(2, 64)],
            32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::pee_mm_use_generic;

    #[test]
    fn pee_mm_use_generic_parses_env() {
        assert!(!pee_mm_use_generic(None).unwrap());
        assert!(!pee_mm_use_generic(Some("auto")).unwrap());
        assert!(!pee_mm_use_generic(Some("")).unwrap());
        assert!(pee_mm_use_generic(Some("generic")).unwrap());
        assert!(pee_mm_use_generic(Some("bogus")).is_err());
    }

    #[test]
    fn pee_mm_layout_pins_the_generic_tile() {
        use super::{pee_mm_layout_for, PEE_MM_GENERIC_LAY as G};
        if cfg!(target_os = "macos") {
            return;
        }
        let rdna = pee_mm_layout_for(16, None).unwrap();
        assert!(rdna.swap && rdna.bn == 128, "RDNA default is 64x128 swapped");
        for f16_m in [16u32, 8] {
            let g = pee_mm_layout_for(f16_m, Some("generic")).unwrap();
            assert!(
                g.bm == G.bm && g.bn == G.bn && !g.swap,
                "LUNATIC_PEE_MM=generic must use the 64x64 non-swapped grid on f16_m={f16_m}, got {}x{} swap={}",
                g.bm, g.bn, g.swap
            );
        }
        assert!(pee_mm_layout_for(16, Some("bogus")).is_err());
    }
}
