//! Vulkan / Metal compute kernel descriptors for the SpeechBrain ECAPA-TDNN Voice ID engine
//! (`crates/model/src/speaker_embedding/vk.rs`, shaders `crates/vk/shaders/voice_id_ops.comp`
//! and `voice_id_fbank.comp`).
//!
//! One shader module per op group, one pipeline per op, one storage binding: binding 0 is a
//! single FP32 arena holding every weight, fbank table and scratch buffer, and each op's
//! operands are float-element offsets in the 72-byte push constant block. No subgroup intrinsics
//! and no cooperative-matrix, so the kernels run on any Vulkan 1.3 compute device (AMD RDNA
//! Wave32/Wave64, Intel Xe, NVIDIA). On Apple Silicon `voice_id_ops` is the native Metal port
//! `crates/vk/metal_shaders/voice_id_ops.metal` (an 8 x 4 = 32-accumulator GEMM tile; the
//! Vulkan 16 x 4 tile spills on an Apple GPU) and `voice_id_fbank` is transpiled to MSL by
//! `crates/kernels/build.rs`. Intel Xe Vulkan uses the Vulkan shader with the 64-row tile
//! (`vi_gemm_tile`) for the same reason (32 accumulators instead of 64; the 128-row tile spills
//! on Xe's 128-GRF file: Arc B390 30 s network 609 ms -> 45 ms).
use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

pub const VOICE_ID_OPS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/voice_id_ops.spv"));
pub const VOICE_ID_FBANK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/voice_id_fbank.spv"));

/// Shader module that owns `op`: the fbank frontend (ops 8, 9) is separate so each module's
/// static threadgroup memory fits Apple Metal's 32 KiB limit.
fn voice_id_spv(op: u32) -> &'static [u8] {
    match op {
        VI_OP_FBANK_DB | VI_OP_FBANK_NORM => VOICE_ID_FBANK_SPV,
        _ => VOICE_ID_OPS_SPV,
    }
}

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
/// constants 1 and 3; multiples of 16 with `BN * BT <= 1024` accumulator slots). Apple Metal uses
/// 64 rows so a thread holds 8 x 4 = 32 FP32 accumulators instead of 16 x 4 = 64, which spills
/// (0.23 -> 1.7 TFLOPS on an M4); `voice_id_ops.metal` is the native Metal port.
pub const VI_GEMM_BN: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };
pub const VI_GEMM_BT: u32 = 64;
/// GEMM workgroup size (specialization constant 2; a multiple of 16).
pub const VI_GEMM_WG: u32 = 128;

/// GEMM tile for this device: `(BN rows, BT frames, WG threads)`. The default 128 x 64 tile puts
/// 16 x 4 = 64 FP32 accumulators in one thread, which fits RDNA's 256-VGPR file but spills on
/// Intel Xe's 128-GRF file (like Apple's Metal shader, which uses its own 8 x 4 = 32-accumulator
/// tile): on an Arc B390 with the real ECAPA checkpoint the 30 s clip's network time measured
/// 609 ms -> 45 ms with `64 x 64` (1 s 39 -> 7.3 ms); correctness is unchanged (same k order).
pub fn vi_gemm_tile(gpu: &Gpu) -> (u32, u32, u32) {
    #[cfg(not(target_os = "macos"))]
    let wide = gpu.props.vendor_id != 0x8086;
    #[cfg(target_os = "macos")]
    let wide = false;
    if wide { (VI_GEMM_BN, VI_GEMM_BT, VI_GEMM_WG) } else { (64, 64, VI_GEMM_WG) }
}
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
/// SpeechBrain fbank per frame. `a` = (pcm_len, hop, n_fft, n_bins, n_mels, T frames), `f0` = amin;
/// `o` = (pcm, window, cos, sin, mel_fb, db, frame_max, ranges). Grid `(ceil(T / VI_FBANK_NF), 1, 1)`.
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
/// Frames per workgroup of `VI_OP_FBANK_DB` (`VI_NF` in `voice_id_fbank.comp`); the op's grid
/// x is `ceil(T / VI_FBANK_NF)`.
pub const VI_FBANK_NF: u32 = 4;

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
    let (bn, bt, wg) = if is_gemm { vi_gemm_tile(gpu) } else { (VI_GEMM_BN, VI_GEMM_BT, VI_GEMM_WG) };
    gpu.new_pipe_sg(
        voice_id_spv(op),
        &[arena],
        std::mem::size_of::<PcVi>() as u32,
        if is_gemm { wg } else { VI_WG },
        &[(0, op), (1, bn), (2, if is_gemm { wg } else { VI_WG }), (3, bt)],
        None::<u32>,
    )
}
