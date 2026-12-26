//! Vulkan compute kernel descriptors for the SpeechBrain ECAPA-TDNN Voice ID engine
//! (`crates/model/src/speaker_embedding/vk.rs`, shader `crates/vk/shaders/voice_id_ops.comp`).
//!
//! One shader module, one pipeline per op, one storage binding: binding 0 is a single FP32 arena
//! holding every weight, fbank table and scratch buffer, and each op's operands are float-element
//! offsets in the 72-byte push constant block. No subgroup intrinsics and no cooperative-matrix,
//! so the kernels run on any Vulkan 1.3 compute device (AMD RDNA Wave32/Wave64, Intel Xe, NVIDIA).
use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const VOICE_ID_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/voice_id_ops.spv"));

/// `C[M, N] = A[M, K] * B[K, N]` with the fused epilogue `+ bias[M]`, ReLU (a3 bit 0), folded
/// BatchNorm `* scale[M] + shift[M]` (bit 2), tanh (bit 1). `a` = (M, N, K, flags, a4, xmode, S, a7),
/// `o` = (A, B, C, bias, scale, shift, aux, partials). `xmode` (`a5`) selects how the B rows are
/// gathered (see `vi_x` in the shader: plain rows, Res2Net pass-through / chaining add, ASP global
/// context, or reflect-padded im2col from a frame-major or channel-major input with kernel width
/// `a4` and dilation | pad << 8 in the bits of `f1`); `a6 = S > 1` splits K. A rows must start on a
/// 4-float-aligned arena offset and `K` must be a multiple of 4.
/// Grid `(ceil(N/VI_GEMM_BT) * S, ceil(M/VI_GEMM_BN), 1)`.
pub const VI_OP_GEMM: u32 = 0;
/// GEMM workgroup tile: [`VI_GEMM_BN`] output rows x [`VI_GEMM_BT`] frames (specialization
/// constants 1 and 3; multiples of 16 with `BN * BT <= 1024` accumulator slots).
pub const VI_GEMM_BN: u32 = 128;
pub const VI_GEMM_BT: u32 = 64;
/// GEMM workgroup size (specialization constant 2; a multiple of 16).
pub const VI_GEMM_WG: u32 = 128;
/// GEMM k-step depth (specialization constant 4; a multiple of 4).
pub const VI_GEMM_BK: u32 = 32;
/// In-place ReLU / BN / tanh. `a` = (C, T, flags); `o` = (x, scale, shift). Flags: 1 relu, 2 tanh.
pub const VI_OP_POST: u32 = 2;
/// Channel mean over time. `a` = (C, T); `o` = (x, out); grid `(C, 1, 1)`.
pub const VI_OP_TIME_MEAN: u32 = 3;
/// SE scale + residual. `a` = (C, T); `o` = (h2, se, x, out).
pub const VI_OP_SE_SCALE: u32 = 4;
/// (Weighted) channel mean/std over time. `a` = (C, T, has_w); `o` = (x, w, mean, std);
/// grid `(C, 1, 1)`.
pub const VI_OP_STATS: u32 = 5;
/// Per-channel softmax over time. `a` = (C, T); `o` = (scores); grid `(C, 1, 1)`.
pub const VI_OP_SOFTMAX_TIME: u32 = 6;
/// `mean_var_norm_emb` + L2. `a` = (D, std_norm, glob_std_len == D); `o` = (raw, mean, std, out).
pub const VI_OP_FINALIZE: u32 = 7;
/// SpeechBrain fbank per frame. `a` = (pcm_len, hop, n_fft, n_bins, n_mels), `f0` = amin;
/// `o` = (pcm, window, cos, sin, mel_fb, db, frame_max, ranges). Grid `(T, 1, 1)`.
pub const VI_OP_FBANK_DB: u32 = 8;
/// fbank top_db floor + per-mel sentence normalization. `a` = (T, n_mels, std_norm), `f0` =
/// top_db; `o` = (db, frame_max); grid `(n_mels, 1, 1)`.
pub const VI_OP_FBANK_NORM: u32 = 9;
/// Stream `a0` floats at `o0` through L2 (one 16-byte read per lane). `a0` is rounded up to a
/// multiple of `4 * VI_WG`; the tail stays inside the arena. Grid `(ceil(a0 / (4 * VI_WG)), 1, 1)`.
/// Dispatch without a preceding barrier so it overlaps the previous dispatch.
/// Split-K reduction: `out[i] = act(sum_s part[s * M * N + i] + bias[i / N])` with the GEMM
/// epilogue flags in a3. `a` = (M, N, S, flags); `o` = (part, out, bias, scale, shift).
/// Grid `(ceil(M * N / VI_WG), 1, 1)`. With `a6 = S > 1` the GEMM writes raw partials `[S][M][N]`
/// at `o6` and takes `S` slices along grid x (`WGID.x = tile * S + slice`).
pub const VI_OP_GEMM_REDUCE: u32 = 1;

/// Threadgroup size of every voice id op (>= 256 so reductions and the fbank DFT fit one group).
pub const VI_WG: u32 = 256;

/// Push constants of the voice id shader: dims/flags (`a`), arena float offsets (`o`), two floats.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcVi {
    pub a: [u32; 8],
    pub o: [u32; 8],
    pub f0: f32,
    pub f1: f32,
}
const _: () = assert!(std::mem::size_of::<PcVi>() == 72);

/// Create one voice id op pipeline bound to the single arena buffer.
pub fn pipe_vi_op(gpu: &Gpu, op: u32, arena: &Buf) -> Result<Pipe> {
    let is_gemm = op == VI_OP_GEMM;
    gpu.new_pipe_sg(
        VOICE_ID_OPS_SPV,
        &[arena],
        std::mem::size_of::<PcVi>() as u32,
        if is_gemm { VI_GEMM_WG } else { VI_WG },
        &[(0, op), (1, VI_GEMM_BN), (2, if is_gemm { VI_GEMM_WG } else { VI_WG }), (3, VI_GEMM_BT)],
        None::<u32>,
    )
}
