//! Intel Vulkan and Apple Silicon Metal kernel descriptors for Nemotron-3-Diarization (Streaming Sortformer).
//!
//! The encoder layer reuses Whisper's `WHISP_OP_ENC_LAYERNORM_F16`, `WHISP_OP_ENC_ATTN_D64` and
//! `WHISP_OP_IM2COL_F16`, and the `qwen4_mm` shader for matrix products.
//! Each op's buffers, push constants, threadgroup size and grid are
//! documented on its id below and in `nemotron3_diar_ops.metal`. The shaders hard-code their
//! threadgroup size, so pass the matching `DIAR_WG_*` as `wg` to [`pipe_diar_op`].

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

pub const DIAR_WG_GATHER_LN: u32 = 128;
pub const DIAR_WG_QKV_ROPE_SPLIT: u32 = 256;
pub const DIAR_WG_ELEMENTWISE: u32 = 256;
pub const DIAR_WG_HEAD_OUT: u32 = 256;
pub const DIAR_WG_LN_SPLITK: u32 = 256;

pub const DIAR_MM_TILE: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };

/// Same push constants and grid as Whisper, with register-resident Q and probabilities on Xe.
pub fn pipe_diar_attn(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, y: &Buf, _dummy: &Buf) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        use crate::whisper::{pipe_whisp_op, ATTN_WG, WHISP_OP_ENC_ATTN_D64};
        pipe_whisp_op(gpu, WHISP_OP_ENC_ATTN_D64, ATTN_WG, q, k, v, y, _dummy, _dummy, _dummy)
    }
    #[cfg(not(target_os = "macos"))]
    gpu.new_pipe_sg(
        include_bytes!(concat!(env!("OUT_DIR"), "/asr_attn_xmx.spv")),
        &[q, k, v, y],
        std::mem::size_of::<crate::whisper::PcWhisper>() as u32,
        32,
        &[(1, 64), (2, 32), (3, 1)],
        16,
    )
}

/// Xe SIMD16: 4x4 subgroups per tile. Only FC1 supplies a bias for the fused GELU.
#[cfg(not(target_os = "macos"))]
pub fn pipe_diar_xmx(gpu: &Gpu, w: &Buf, x: &Buf, y: &Buf, dummy: &Buf, partials: bool, gelu_bias: Option<&Buf>) -> Result<Pipe> {
    use crate::qwen4::{PcQ4Mm, Q4_MM_F16, QWEN4_MM_SPV};
    let spv = if gelu_bias.is_some() {
        include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_mm_diar.spv")).as_slice()
    } else {
        QWEN4_MM_SPV
    };
    gpu.new_pipe_sg(
        spv,
        &[w, dummy, x, y, gelu_bias.unwrap_or(dummy), dummy],
        std::mem::size_of::<PcQ4Mm>() as u32,
        256,
        &[(0, Q4_MM_F16), (1, 1), (2, u32::from(!partials)), (3, DIAR_MM_TILE), (4, DIAR_MM_TILE), (5, 256), (6, 0), (7, 4)],
        16,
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
