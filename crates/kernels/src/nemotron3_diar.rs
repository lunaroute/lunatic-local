//! Vulkan (Intel XMX and AMD RDNA Wave32 WMMA) and Apple Silicon Metal kernel descriptors for
//! Nemotron-3-Diarization (Streaming Sortformer).
//!
//! The encoder layer reuses Whisper's `WHISP_OP_ENC_LAYERNORM_F16`, `WHISP_OP_ENC_ATTN_D64` and
//! `WHISP_OP_IM2COL_F16`, and the `qwen4_mm` shader for matrix products.
//! Each op's buffers, push constants, threadgroup size and grid are
//! documented on its id below and in `nemotron3_diar_ops.metal`. The shaders hard-code their
//! threadgroup size, so pass the matching `DIAR_WG_*` as `wg` to [`pipe_diar_op`].
//! On Vulkan the matrix kernels pick Intel XMX (`8x16x16`, SIMD16) or RDNA 3/3.5 WMMA
//! (`16x16x16`, Wave32) from the device's cooperative-matrix shape, and attention likewise
//! dispatches to `asr_attn_xmx` or `diar_attn_wmma`.

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const NEMOTRON3_DIAR_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemotron3_diar_ops.spv"));

/// Gather rows then `input_layer_norm` into the f32 residual.
/// b0 = embeds f32 `[n_enc, D]`, b1 = silence_embeds f32 `[D]`, b2 = src i32 `[L]`
/// (`>= 0`: row of embeds, `-1`: silence), b3 = ln_w f32 `[D]`, b4 = ln_b f32 `[D]`, b5 = h f32 `[L, D]`.
/// Push: a0 = L, a1 = D (multiple of 4), f0 = eps. Grid `(L, 1, 1)`, wg [`DIAR_WG_GATHER_LN`].
pub const DIAR_OP_GATHER_LN: u32 = 0;
/// Split `qkv` f16 `[L, 3*H*Dh]` into Q, K, V f16 `[H, L, Dh]` (the layout `WHISP_OP_ENC_ATTN_D64`
/// reads) with rotate-half RoPE on Q and K. b0 = qkv, b1 = rope table from [`rope_table`],
/// b2 = Q, b3 = K, b4 = V. Push: a0 = L, a1 = H, a2 = Dh (multiple of 4). Position of row t is t.
/// Grid `(L, 1, 1)`, wg [`DIAR_WG_QKV_ROPE_SPLIT`].
pub const DIAR_OP_QKV_ROPE_SPLIT: u32 = 1;
/// In place `x = gelu_erf(x + bias)`. b0 = x f16 `[rows, D]`, b1 = bias f32 `[D]`.
/// Push: a0 = D (multiple of 4), a1 = rows. Grid `(ceil(D/4 / 256), rows, 1)`, wg [`DIAR_WG_ELEMENTWISE`].
pub const DIAR_OP_BIAS_GELU_ERF_F16: u32 = 2;
/// In place `x = x + bias`, then ReLU when a2 = 1. b0 = x f16 `[rows, cols]`, b1 = bias f32 `[cols]`.
/// Push: a0 = cols (multiple of 4), a1 = rows, a2 = relu. Grid `(ceil(cols/4 / 256), rows, 1)`,
/// wg [`DIAR_WG_ELEMENTWISE`].
pub const DIAR_OP_BIAS_ACT_F16: u32 = 3;
/// Classification head tail, one threadgroup per encoder frame t (sub-frame s is row 8t+s):
/// `logits10[r] = out_proj(relu(dense[r] + dense_b))`, `probs80[t] = mean_s sigmoid(logits10[8t+s])`.
/// b0 = dense output f16 `[8L, Hd]`, b1 = dense bias f32 `[Hd]`, b2 = out_proj weight f32 `[8, Hd]`
/// (PyTorch `[out, in]`), b3 = out_proj bias f32 `[8]`, b4 = logits10 f32 `[8L, 8]`, b5 = probs80 f32 `[L, 8]`.
/// Push: a0 = L, a1 = Hd. Grid `(L, 1, 1)`, wg [`DIAR_WG_HEAD_OUT`].
pub const DIAR_OP_HEAD_OUT: u32 = 4;
/// `WHISP_OP_ENC_LAYERNORM_F16` with the residual add taken from a split-K GEMM's f32 partial sums:
/// `h[t] += sum_s part[s, t] + bias` (when S > 0), then `out[t] = LN(h[t])` as f16. b0 = h f32
/// `[T, D]` (in/out), b1 = ln_w f32 `[D]`, b2 = ln_b f32 `[D]`, b3 = out f16 `[T, D]`, b4 = part f32
/// `[S, T, D]`, b5 = bias f32 `[D]`. Push: a0 = D (multiple of 4), a1 = S (0 = no add), a2 = T,
/// f0 = eps. Grid `(T, 1, 1)`, wg [`DIAR_WG_LN_SPLITK`].
pub const DIAR_OP_LN_SPLITK: u32 = 5;
/// Plain LayerNorm `out = LN(h)` for D <= 512, reading h once (two values per thread cached in
/// registers). b0 = h f32 `[T, D]`, b1 = ln_w f32 `[D]`, b2 = ln_b f32 `[D]`, b3 = out f16 `[T, D]`.
/// Push: a0 = D, f0 = eps. Grid `(T, 1, 1)`, wg [`DIAR_WG_LN_SPLITK`].
pub const DIAR_OP_LN_CACHE: u32 = 6;

pub const DIAR_WG_GATHER_LN: u32 = 128;
pub const DIAR_WG_QKV_ROPE_SPLIT: u32 = 256;
pub const DIAR_WG_ELEMENTWISE: u32 = 256;
pub const DIAR_WG_HEAD_OUT: u32 = 256;
pub const DIAR_WG_LN_SPLITK: u32 = 256;

/// Matrix-tile and grid layout for one of the diariser's GEMMs (see [`diar_mm_layout`]).
#[derive(Clone, Copy, Debug)]
pub struct DiarMmL {
    pub bm: u32,
    pub bn: u32,
    pub wg: u32,
    pub sg_m: u32,
    /// Dispatch N tiles in x and M tiles in y (weight blocks stay hot in L2 across token tiles).
    pub swap: bool,
}

/// Epilogue of a diariser GEMM (all F16 weights, F16 activations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarMmMode {
    /// Plain projection.
    Plain,
    /// F16 output with F32 bias and erf GELU (FC1).
    GeluBias,
    /// F32 output += previous residual + bias (RDNA o_proj / fc2).
    ResidualBias,
}

/// Which matrix product a layout is for.
#[derive(Clone, Copy, Debug)]
pub enum DiarMmRole {
    Qkv,
    O,
    Fc1,
    Fc2,
    Proj,
    Conv,
    Dense,
    Embed,
}

/// Square matrix tile edge used by the embedding projection and the generic WMMA pipe: 64 on
/// Metal and RDNA 3/3.5 Wave32, 128 on Intel Xe XMX.
pub fn diar_mm_tile(gpu: &Gpu) -> u32 {
    if cfg!(target_os = "macos") || gpu.coopmat.f16_m == 16 { 64 } else { 128 }
}

/// Steps with fewer rows than this use the RDNA short-step 64x64 tile layout.
pub const DIAR_SHORT_STEP_ROWS: usize = 512;

/// Long-step WMMA tile layout (see [`diar_mm_layout_for`]).
pub fn diar_mm_layout(gpu: &Gpu, role: DiarMmRole) -> DiarMmL {
    diar_mm_layout_for(gpu, role, usize::MAX)
}

/// Per-role matrix tile layout for a step of `tokens` rows. Intel Xe XMX keeps 128x128 tiles
/// (8 XMX accumulators per subgroup in 128-GRF Small-GRF mode) and Metal keeps 64x64. RDNA 3/3.5
/// uses 64x128/128x128 tiles on long steps and 64x64 tiles below 512 rows.
pub fn diar_mm_layout_for(gpu: &Gpu, role: DiarMmRole, tokens: usize) -> DiarMmL {
    if cfg!(target_os = "macos") {
        return DiarMmL { bm: 64, bn: 64, wg: 256, sg_m: 4, swap: false };
    }
    if gpu.coopmat.f16_m != 16 {
        let swap = !matches!(role, DiarMmRole::Embed | DiarMmRole::Dense);
        return DiarMmL { bm: 128, bn: 128, wg: 256, sg_m: 4, swap };
    }
    if tokens < DIAR_SHORT_STEP_ROWS && !matches!(role, DiarMmRole::Embed) {
        // Few token tiles: keep more workgroups (N/64) and let every role share one grid order.
        return DiarMmL { bm: 64, bn: 64, wg: 256, sg_m: 4, swap: true };
    }
    match role {
        // K=512 matrices with F16 output: weights dominate; swap keeps a weight block hot in L2.
        DiarMmRole::Qkv => DiarMmL { bm: 128, bn: 128, wg: 256, sg_m: 4, swap: true },
        DiarMmRole::Fc1 | DiarMmRole::Proj | DiarMmRole::Conv => DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: true },
        // F32-output residual projections and the K=2048 fc2: X is larger than L2, keep M-sliced.
        DiarMmRole::O | DiarMmRole::Fc2 => DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: false },
        DiarMmRole::Dense => DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: false },
        DiarMmRole::Embed => {
            let t = diar_mm_tile(gpu);
            DiarMmL { bm: t, bn: t, wg: 256, sg_m: 4, swap: false }
        }
    }
}

/// Queries per workgroup of the diariser attention kernel: 64 on Metal, 32 on Vulkan.
pub fn diar_attn_rows(_gpu: &Gpu) -> u32 {
    if cfg!(target_os = "macos") { 64 } else { 32 }
}

/// Same push constants and grid as Whisper: Intel XMX (`asr_attn_xmx`) or RDNA Wave32 WMMA
/// (`diar_attn_wmma`, two 32-lane waves, 32 queries per workgroup).
pub fn pipe_diar_attn(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, y: &Buf, _dummy: &Buf) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        use crate::whisper::{pipe_whisp_op, ATTN_WG, WHISP_OP_ENC_ATTN_D64};
        pipe_whisp_op(gpu, WHISP_OP_ENC_ATTN_D64, ATTN_WG, q, k, v, y, _dummy, _dummy, _dummy)
    }
    #[cfg(not(target_os = "macos"))]
    {
        use crate::whisper::PcWhisper;
        if gpu.coopmat.f16_m == 16 {
            // AMD RDNA 3 / 3.5 Wave32: two 32-lane waves, 16x16x16 cooperative matrix.
            return gpu.new_pipe_sg(
                include_bytes!(concat!(env!("OUT_DIR"), "/diar_attn_wmma.spv")),
                &[q, k, v, y],
                std::mem::size_of::<PcWhisper>() as u32,
                64,
                &[(2, 64)],
                32,
            );
        }
        gpu.new_pipe_sg(
            include_bytes!(concat!(env!("OUT_DIR"), "/asr_attn_xmx.spv")),
            &[q, k, v, y],
            std::mem::size_of::<PcWhisper>() as u32,
            32,
            &[(1, 64), (2, 32), (3, 1)],
            16,
        )
    }
}

/// F16 matrix product with the diariser's `qwen4_mm` specializations: `gelu_bias` fuses FC1's
/// bias and erf GELU after F16 rounding (Intel XMX `qwen4_mm_diar`, RDNA Wave32
/// `qwen4_mm_diar_wmma`); without it, the generic F16 GEMM shader is used.
#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn pipe_diar_mm(
    gpu: &Gpu,
    l: DiarMmL,
    w: &Buf,
    x: &Buf,
    y: &Buf,
    dummy: &Buf,
    partials: bool,
    bias: Option<&Buf>,
    residual: Option<&Buf>,
    mode: DiarMmMode,
) -> Result<Pipe> {
    use crate::qwen4::{PcQ4Mm, Q4_MM_F16, QWEN4_MM_SPV, QWEN4_MM_WMMA_SPV};
    let wmma = gpu.coopmat.f16_m == 16;
    let spv: &[u8] = match (wmma, mode) {
        (true, DiarMmMode::ResidualBias) => include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar_residual_wmma.spv")),
        (true, DiarMmMode::GeluBias) => include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar_wmma.spv")),
        (true, DiarMmMode::Plain) => QWEN4_MM_WMMA_SPV,
        (false, DiarMmMode::ResidualBias) => include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar_residual.spv")),
        (false, DiarMmMode::GeluBias) => include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar.spv")),
        (false, DiarMmMode::Plain) => QWEN4_MM_SPV,
    };
    gpu.new_pipe_sg(
        spv,
        &[w, dummy, x, y, bias.unwrap_or(dummy), residual.unwrap_or(dummy)],
        std::mem::size_of::<PcQ4Mm>() as u32,
        l.wg,
        &[
            (0, Q4_MM_F16),
            (1, 1),
            (2, u32::from(!partials)),
            (3, l.bm),
            (4, l.bn),
            (5, l.wg),
            (6, 0),
            (7, l.sg_m),
            (8, u32::from(l.swap)),
        ],
        if wmma { 32 } else { 16 },
    )
}

/// Fused QKV projection + RoPE + head split (Intel XMX & RDNA WMMA): `w` is F16 `[3D, D]`, `x` F16
/// `[L, D]`, outputs `q`/`k`/`v` F16 `[H, L, 64]` and `rope` f32 table from [`rope_table`].
/// Same grid and push constants as [`pipe_diar_mm`].
#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn pipe_diar_qkv_rope_mm(
    gpu: &Gpu,
    l: DiarMmL,
    w: &Buf,
    x: &Buf,
    q: &Buf,
    k: &Buf,
    v: &Buf,
    rope: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    use crate::qwen4::{PcQ4Mm, Q4_MM_F16};
    let wmma = gpu.coopmat.f16_m == 16;
    anyhow::ensure!(
        l.bm % 64 == 0 && (wmma || (l.sg_m > 0 && (l.wg / 16) / l.sg_m <= 4 && 16 * l.bm <= 20 * l.bn)),
        "unsupported QKV RoPE tile layout {l:?}"
    );
    let spv: &[u8] = if wmma {
        include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar_qkv_rope_wmma.spv"))
    } else {
        include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar_qkv_rope.spv"))
    };
    gpu.new_pipe_sg(
        spv,
        &[w, dummy, x, dummy, dummy, dummy, q, k, v, rope],
        std::mem::size_of::<PcQ4Mm>() as u32,
        l.wg,
        &[
            (0, Q4_MM_F16),
            (1, 1),
            (2, 0),
            (3, l.bm),
            (4, l.bn),
            (5, l.wg),
            (6, 0),
            (7, l.sg_m),
            (8, u32::from(l.swap)),
        ],
        if wmma { 32 } else { 16 },
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcDiar {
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
pub fn diar_push(a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, f0: f32, f1: f32) -> Vec<u8> {
    bytemuck::bytes_of(&PcDiar { a0, a1, a2, a3, a4, a5, f0, f1 }).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_diar_op(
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
        NEMOTRON3_DIAR_OPS_SPV,
        &[b0, b1, b2, b3, b4, b5, b6],
        std::mem::size_of::<PcDiar>() as u32,
        wg,
        #[cfg(target_os = "macos")]
        &[(0, op)],
        #[cfg(not(target_os = "macos"))]
        &[(0, op), (2, wg)],
        32,
    )
}

/// RoPE cos/sin table for positions `0..max_l`, interleaved f32 `[max_l, head_dim/2, 2]`:
/// element `(p * head_dim/2 + i) * 2` is `cos(p * inv_freq[i])` and `+ 1` is the sin.
/// `inv_freq[i] = 1 / theta^(2i/head_dim)` is rounded to f32 as the reference builds it in torch;
/// the angle and its cos/sin are taken in f64 and stored as f32. Dims `i` and `i + head_dim/2`
/// share frequency `i` (the reference's `cat(freqs, freqs)`).
pub fn rope_table(max_l: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32)).collect();
    let mut t = Vec::with_capacity(max_l * half * 2);
    for p in 0..max_l {
        for &f in &inv {
            let ang = p as f64 * f as f64;
            t.push(ang.cos() as f32);
            t.push(ang.sin() as f32);
        }
    }
    t
}
