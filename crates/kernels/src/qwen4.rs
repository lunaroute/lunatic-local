//! Qwen4 (`qwen4exp`) Vulkan kernels: fused HC/PLE/GDN/MoE/BF16/MTP ops,
//! parameterized Gated DeltaNet state updates, and Qwen Sparse Attention (QSA).

use anyhow::Result;
use vk::{Buf, Gpu, Pipe};

/// Storage format of a Qwen4 QSA KV cache row (per head of `hd` dimensions).
/// Passed to Metal/Vulkan shaders as specialization constant `KV_FMT` (`0 = F16`, `1 = Q8_0`, `2 = NVFP4`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Qwen4KvFmt {
    /// Packed FP16 (`hd * 2` bytes = `512 B` for `hd = 256`).
    F16 = 0,
    /// Per-32-element Q8_0 (`16 B` FP16 scales + `hd` int8 codes = `272 B` for `hd = 256`).
    Q8 = 1,
    /// Native QAT NVFP4 (`16 B` E4M3 scales + `hd / 2` packed E2M1 nibbles = `144 B` for `hd = 256`, Metal only).
    Nvfp4 = 2,
}

impl Qwen4KvFmt {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Number of `u32` words per KV head row of `hd` dimensions.
    /// Note: quantized QSA shaders (`Q8` and `Nvfp4`) use fixed 8-warp (256-dim) row layouts
    /// (`68` and `36` `u32` words respectively) regardless of `hd`.
    #[inline]
    pub const fn head_u32(self, hd: usize) -> usize {
        match self {
            Self::F16 => hd / 2,
            Self::Q8 => 68,
            Self::Nvfp4 => 36,
        }
    }

    /// Number of bytes per KV head row of `hd` dimensions.
    #[inline]
    pub const fn head_bytes(self, hd: usize) -> usize {
        self.head_u32(hd) * 4
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8_0",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl From<bool> for Qwen4KvFmt {
    #[inline]
    fn from(kv_q8: bool) -> Self {
        if kv_q8 { Self::Q8 } else { Self::F16 }
    }
}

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
#[cfg(target_os = "macos")]
pub const QWEN4_QSA_FA_NAX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_nax.spv"));
#[cfg(not(target_os = "macos"))]
pub const QWEN4_QSA_FA_NAX_SPV: &[u8] = &[];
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
pub const PF_OP_WHT128_F16: u32 = 16;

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
    // `PF_OP_WHT128_F16` exists only in the native Metal shader (`qwen4_pf_ops.metal`), not the SPIRV-Cross path.
    let spv = if native || spec_op == PF_OP_WHT128_F16 { QWEN4_PF_OPS_SPV } else { QWEN4_PF_OPS_SC_SPV };
    let pipe = if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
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
    }?;
    match spec_op {
        PF_OP_MOE_SORT_TILES => require_threads(pipe, "the MoE prefill sort"),
        PF_OP_MOE_GATHER_X_F16 => require_threads(pipe, "the MoE prefill gather"),
        PF_OP_MOE_SHEXP_COMBINE => require_threads(pipe, "the MoE prefill combine"),
        _ => Ok(pipe),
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
fn int8_qk(gpu: &Gpu, kv_fmt: Qwen4KvFmt) -> bool {
    kv_fmt == Qwen4KvFmt::Q8 && use_qsa_wave32(gpu) && gpu.coop_mat_i8_rdna3
        && std::env::var("LUNATIC_QSA_INT8").as_deref() == Ok("1")
}

#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_fa_opt(
    gpu: &Gpu,
    kv_fmt: impl Into<Qwen4KvFmt>,
    sparse: bool,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    smask: &Buf,
    tmask: &Buf,
) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    #[cfg(not(target_os = "macos"))]
    anyhow::ensure!(kv_fmt != Qwen4KvFmt::Nvfp4, "NVFP4 KV cache is only supported on macOS Metal");
    let use_w32 = gpu.coopmat.f16_m == 16;
    #[cfg(target_os = "macos")]
    let shader = if use_w32 { QWEN4_QSA_FA_WMMA_SPV } else { QWEN4_QSA_FA_SPV };
    #[cfg(not(target_os = "macos"))]
    let shader = if use_w32 { QWEN4_QSA_FA_WMMA_SPV } else { QWEN4_QSA_FA_SPV };
    #[cfg(not(target_os = "macos"))]
    let shader = if int8_qk(gpu, kv_fmt) {
        &include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_int8.spv"))[..]
    } else { shader };
    gpu.new_pipe_sg(
        shader,
        &[q_buf, gate, kv_cache, out_f16, frame, smask, tmask],
        32,
        256,
        &[(0, kv_fmt.as_u32()), (1, sparse as u32)],
        if use_w32 { 32 } else { 16 },
    )
}


/// Experimental M5+ NAX dense causal prefill attention. Same bindings/push as
/// `pipe_q4_qsa_fa_opt`; only valid for F16 KV, no sparse mask, and non-segmented
/// calls with `n_tokens > 0`. Callers must use 16-row query tiles.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_fa_nax(
    gpu: &Gpu,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe_sg(
        QWEN4_QSA_FA_NAX_SPV,
        &[q_buf, gate, kv_cache, out_f16, frame, frame, frame],
        32,
        256,
        &[(0, Qwen4KvFmt::F16.as_u32()), (1, 0)],
        16,
    )
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_fa_nax(
    _gpu: &Gpu,
    _q_buf: &Buf,
    _gate: &Buf,
    _kv_cache: &Buf,
    _out_f16: &Buf,
    _frame: &Buf,
) -> Result<Pipe> {
    anyhow::bail!("qwen4_qsa_fa_nax is only available on macOS Metal")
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
    kv_fmt: impl Into<Qwen4KvFmt>,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    union_blks: &Buf,
) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    #[cfg(not(target_os = "macos"))]
    anyhow::ensure!(kv_fmt != Qwen4KvFmt::Nvfp4, "NVFP4 KV cache is only supported on macOS Metal");
    #[cfg(not(target_os = "macos"))]
    if use_qsa_wave32(gpu) {
        return gpu.new_pipe_sg(
            if int8_qk(gpu, kv_fmt) {
                include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_gather_int8.spv"))
            } else {
                include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_fa_wmma_gather.spv"))
            },
            &[q_buf, gate, kv_cache, out_f16, frame, union_blks], 28, 256,
            &[(0, kv_fmt.as_u32())], 32,
        );
    }
    gpu.new_pipe_sg(
        QWEN4_QSA_FA_SPARSE_SPV,
        &[q_buf, gate, kv_cache, out_f16, frame, union_blks],
        28,
        256,
        &[(0, kv_fmt.as_u32())],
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
    kv_fmt: impl Into<Qwen4KvFmt>,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    #[cfg(not(target_os = "macos"))]
    anyhow::ensure!(kv_fmt != Qwen4KvFmt::Nvfp4, "NVFP4 KV cache is only supported on macOS Metal");
    #[cfg(not(target_os = "macos"))]
    if use_qsa_wave32(gpu) {
        return gpu.new_pipe_sg(
            include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_dec_wave32.spv")),
            &[b0, b1, b2, b3, b4, b5], 28, 256,
            &[(0, spec_op), (1, kv_fmt.as_u32())], 32,
        );
    }
    let wg = if spec_op == 0 { 128u32 } else { 256u32 };
    gpu.new_pipe_sg(
        QWEN4_QSA_DEC_XMX_SPV,
        &[b0, b1, b2, b3, b4, b5],
        28,
        wg,
        &[(0, spec_op), (1, kv_fmt.as_u32()), (2, wg)],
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

#[cfg(target_os = "macos")]
const QWEN4_GDN_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_gdn_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_GDN_NAX: &[u8] = &[];

#[cfg(target_os = "macos")]
const QWEN4_QSA_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_qsa_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_QSA_NAX: &[u8] = &[];

/// Whether this GPU runs `qwen4_qsa_nax.metal`: like `verify_nax_ok`, reads back once where a lane's operands lie.
pub fn qsa_nax_ok(gpu: &Gpu) -> bool {
    static LAYOUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let probe = || -> Result<bool> {
        let out = gpu.alloc_readback(32 * 192 * 4)?;
        let p = gpu.new_pipe_sg(QWEN4_QSA_NAX, &[&out; 7], 4, 32, &[(0, 2), (1, 0), (2, 0)], 32)?;
        gpu.run_items(&[vk::Item::Dispatch2(&p, &[0; 4], 1, 1, false)], 1)?;
        let mut got = vec![0u32; 32 * 192];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
        Ok((0..32usize).all(|lane| {
            let (x, y) = ((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4 & 1) * 4 + (lane >> 1 & 3));
            let (got, word) = (&got[lane * 192..], |low: usize, high: usize| (low | high << 8) as u32);
            (0..16).all(|e| got[e] == word(e / 8 * 16 + x + e % 4, y + e / 4 % 2 * 8))
                && (0..16).all(|e| got[16 + e] == word(x + e % 4, y + e / 4 * 8))
                && (0..32).all(|e| got[32 + e] == word(e / 8 % 2 * 16 + x + e % 4, y + (e / 16 * 2 + e / 4 % 2) * 8))
                && (0..32).step_by(4).all(|e| (1..4).all(|i| got[64 + e + i] == got[64 + e] + i as u32))
                && (0..32).all(|e| got[96 + e] == word(e / 16 * 16 + x + e % 4, y + e / 4 % 4 * 8))
                && (0..64).all(|e| got[128 + e] == word(e / 8 % 2 * 16 + x + e % 4, y + (e / 16 * 2 + e / 4 % 2) * 8))
        }))
    };
    gpu.has_nax() && *LAYOUT.get_or_init(|| probe().unwrap_or(false))
}

/// Operator 0 of `pipe_q4_qsa_idx` (4 index heads of 128) on the matrix units of M5+ (`qwen4_qsa_nax.metal`). Same buffers
/// and `PcQ4QsaIdx`, but `gx = q_cnt.div_ceil(16)`, and `gy` threadgroups share out the blocks, any number of them. Scores
/// of blocks past a token's own are not all written, nor any where a tile's tokens have at most `top_blk` blocks.
pub fn pipe_q4_qsa_idx_nax(gpu: &Gpu, idx_q_f16: &Buf, idx_pool: &Buf, scores_f16: &Buf, frame: &Buf) -> Result<Pipe> {
    anyhow::ensure!(qsa_nax_ok(gpu), "pipe_q4_qsa_idx_nax needs an M5 or later");
    let bufs = [idx_q_f16, idx_pool, scores_f16, scores_f16, frame, frame, frame];
    require_threads(gpu.new_pipe_sg(QWEN4_QSA_NAX, &bufs, 24, 128, &[(0, 3), (1, 0), (2, 0)], 32)?, "the indexer's scores")
}

/// Whether `pipe_q4_df2_attn_ring_nax` supports this DFlash-2 ring attention shape on this GPU.
pub fn df2_attn_ring_nax_supported(gpu: &Gpu, nh: u32, nkv: u32, hd: u32) -> bool {
    hd == 128 && nkv > 0 && nh > 0 && nh % nkv == 0 && verify_nax_ok(gpu)
}

/// Threadgroup grid `(gx, gy)` for `pipe_q4_df2_attn_ring_nax` (or `pipe_q4_df2_attn_ring_nax_variant` with `row_tile`).
pub fn df2_attn_ring_nax_grid_for(nh: u32, nkv: u32, bs: u32, row_tile: u32) -> (u32, u32) {
    let gqa = nh / nkv;
    (nkv * gqa.div_ceil(8), bs.div_ceil(row_tile))
}

/// Default threadgroup grid `(gx, gy)` for `pipe_q4_df2_attn_ring_nax`.
pub fn df2_attn_ring_nax_grid(nh: u32, nkv: u32, bs: u32) -> (u32, u32) {
    df2_attn_ring_nax_grid_for(nh, nkv, bs, 2)
}

/// Variant selector (`0`: `ROW_TILE=2, SGS=8, STEP_KV=256`; `1`: `ROW_TILE=1, SGS=8, STEP_KV=256`; `2`: `ROW_TILE=2, SGS=4, STEP_KV=128`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_df2_attn_ring_nax_variant(
    gpu: &Gpu,
    variant: u32,
    q: &Buf,
    k_ring: &Buf,
    v_ring: &Buf,
    noise: &Buf,
    out_f16: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(
        variant <= 2 && verify_nax_ok(gpu),
        "pipe_q4_df2_attn_ring_nax requires an M5 or later and variant 0..=2"
    );
    let threads = if variant == 2 { 128 } else { 256 };
    let bufs = [q, k_ring, v_ring, noise, out_f16, frame, frame];
    require_threads(
        gpu.new_pipe_sg(QWEN4_QSA_NAX, &bufs, 32, threads, &[(0, 4), (1, variant), (2, 0)], 32)?,
        "DFlash-2 ring attention",
    )
}

/// `Q4_OP_DF2_ATTN_RING` on the matrix units of M5+ (`qwen4_qsa_nax.metal`, kind 4). Drop-in replacement taking the
/// exact same 6 buffers (`q, k_ring, v_ring, noise, out_f16, frame`) and `PcQ4Op` push constants as `Q4_OP_DF2_ATTN_RING`;
/// dispatch with grid `df2_attn_ring_nax_grid(nh, nkv, bs)`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_df2_attn_ring_nax(
    gpu: &Gpu,
    q: &Buf,
    k_ring: &Buf,
    v_ring: &Buf,
    noise: &Buf,
    out_f16: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    pipe_q4_df2_attn_ring_nax_variant(gpu, 0, q, k_ring, v_ring, noise, out_f16, frame)
}

/// Bytes of the `staged` scratch of `pipe_q4_qsa_prefill_nax` for `groups` groups of 4 tokens, segments' groups apart.
pub fn qsa_nax_scratch(n_kv: usize, groups: usize) -> u64 {
    (groups * n_kv * 32 * 256 * 2) as u64
}

/// The prompt attention for 8 query heads of 256 a KV head on the matrix units of M5+ (`qwen4_qsa_nax.metal`):
/// `[stage, sparse, dense]`, all with the grid and `PcQ4QsaFaSparse` of `pipe_q4_qsa_fa_sparse`. The first puts the queries
/// into `staged` (`qsa_nax_scratch`) and needs no block lists yet. Behind a barrier follows `sparse`, which does as
/// `pipe_q4_qsa_fa_sparse`, or `dense`, which does as `pipe_q4_qsa_fa_opt` without masks.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_prefill_nax(
    gpu: &Gpu,
    kv_fmt: impl Into<Qwen4KvFmt>,
    q_buf: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    union_blks: &Buf,
    staged: &Buf,
) -> Result<[Pipe; 3]> {
    let kv_fmt = kv_fmt.into();
    anyhow::ensure!(qsa_nax_ok(gpu), "pipe_q4_qsa_prefill_nax needs an M5 or later");
    let bufs = [q_buf, gate, kv_cache, out_f16, frame, union_blks, staged];
    let pipe = |kind: u32, dense: u32| {
        require_threads(gpu.new_pipe_sg(QWEN4_QSA_NAX, &bufs, 28, 256, &[(0, kind), (1, kv_fmt.as_u32()), (2, dense)], 32)?, "the prompt attention")
    };
    Ok([pipe(0, 0)?, pipe(1, 0)?, pipe(1, 1)?])
}

/// Tokens a block of `pipe_q4_gdn_nax` takes.
pub const GDN_NAX_BLOCK: usize = 16;

/// Bytes of the two scratch buffers of `pipe_q4_gdn_nax` for `blocks` blocks: the normalized keys and queries, and the
/// blocks' solutions. Segments share no block, so a read-only batch of `s` segments of `l` tokens each takes up to
/// `(sum(l.div_ceil(4)) + 3 * s) / 4`.
pub fn gdn_nax_scratch(n_k_heads: usize, n_v_heads: usize, blocks: usize) -> (u64, u64) {
    ((blocks * n_k_heads * 2 * GDN_NAX_BLOCK * 128 * 2) as u64, (blocks * n_v_heads * 2256) as u64)
}

/// `pipe_q4_gdn_chunk_opt` (FP16 `qkv`) on the matrix units of M5+ (`qwen4_gdn_nax.metal`), in two dispatches that share
/// `PcQ4GdnChunk`: the block solve (`gx = n_k_heads`, `gy` = blocks of 16 tokens of the longest segment) and, behind a
/// barrier, the scan (`gx = n_v_heads`, `gy = Q4_GDN_CHUNK_GY`). `state_f16` must agree with bit 31 of `snap_stride`;
/// `keys` and `solutions` are scratch (`gdn_nax_scratch`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_nax(
    gpu: &Gpu,
    state_f16: bool,
    heads_per_key: u32,
    qkv: &Buf,
    gb: &Buf,
    keys: &Buf,
    solutions: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<(Pipe, Pipe)> {
    anyhow::ensure!(verify_nax_ok(gpu), "pipe_q4_gdn_nax needs an M5 or later");
    let bufs = [qkv, gb, keys, solutions, state, out, frame];
    let spec = |kind: u32| [(0, kind), (1, state_f16 as u32), (2, heads_per_key)];
    Ok((
        require_threads(gpu.new_pipe_sg(QWEN4_GDN_NAX, &bufs, 24, 32 * heads_per_key, &spec(0), 32)?, "the recurrent block solve")?,
        require_threads(gpu.new_pipe_sg(QWEN4_GDN_NAX, &bufs, 24, 256 / Q4_GDN_CHUNK_GY, &spec(1), 32)?, "the recurrent scan")?,
    ))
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

/// For shaders that split their work over a fixed number of threads: an error if this GPU would run `pipe` with fewer,
/// which leaves part of the output unwritten. Vulkan pipelines contain their size, so only Metal needs asking.
pub fn require_threads(pipe: Pipe, shader: &str) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    anyhow::ensure!(
        pipe.local_size <= pipe.max_threads(),
        "{shader} needs {} threads per threadgroup, but this GPU allows it {}; refusing to compute wrong results",
        pipe.local_size,
        pipe.max_threads()
    );
    #[cfg(not(target_os = "macos"))]
    let _ = shader;
    Ok(pipe)
}

/// Whether `qwen4_moe_mm.metal` takes its two-simdgroup `matmul2d` tile (`USE_SG1_MPP` there).
fn moe_mm_two_simdgroups(gpu: &Gpu, mode: u32, fmt: u32, bn: u32, f16_acc: bool) -> bool {
    gpu.has_mpp_matmul() && matches!(bn, 32 | 64) && matches!(mode, 2 | 4) && !f16_acc && fmt != Q4_MOE_NVFP4
}

/// Whether the fused gate+up tile (`pipe_q4_moe_gate_up_strided`) reads activations gathered into sorted order
/// (`PF_OP_MOE_GATHER_X_F16`) rather than by token.
pub fn moe_gate_up_reads_gathered(gpu: &Gpu, fmt: u32, bn: u32) -> bool {
    moe_mm_two_simdgroups(gpu, 4, fmt, bn, false)
}

/// Threads per threadgroup of `qwen4_moe_mm.metal`. Must equal its `WG_MOE` for the same specialization: Metal takes
/// the size at dispatch, so a mismatch gives wrong output rather than an error. The shader checks it (`SPEC_8`).
fn moe_mm_metal_wg(gpu: &Gpu, mode: u32, fmt: u32, bn: u32, f16_acc: bool) -> u32 {
    match bn {
        _ if moe_mm_two_simdgroups(gpu, mode, fmt, bn, f16_acc) => 64,
        64 => 512,
        32 => 256,
        _ => 128,
    }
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
        moe_mm_metal_wg(gpu, mode, fmt, bn, f16_acc)
    } else {
        256u32
    };
    let bufs_8 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales];
    let bufs_9 = [codes, params, x_f16, sorted_slots, tile_table, aux_in, out, exp_scales, params];
    let bufs: &[&Buf] = if cfg!(target_os = "macos") { &bufs_9 } else { &bufs_8 };
    let mut spec = vec![(0, mode), (1, fmt), (2, bn), (3, out_f16 as u32), (4, if use_w32 { 0 } else { f16_acc as u32 })];
    if cfg!(target_os = "macos") {
        spec.push((8, wg));
    }
    let pipe = gpu.new_pipe_sg(
        if use_w32 { QWEN4_MOE_MM_WMMA_SPV } else { QWEN4_MOE_MM_SPV },
        bufs,
        12,
        wg,
        &spec,
        if use_w32 { 32 } else { 16 },
    )?;
    require_threads(pipe, "the MoE expert matrix multiply")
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
        moe_mm_metal_wg(gpu, mode, fmt, bn, f16_acc)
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
    if cfg!(target_os = "macos") {
        spec.push((8, wg));
    }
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
    let pipe = gpu.new_pipe_sg(
        if use_w32 { QWEN4_MOE_MM_WMMA_SPV } else { QWEN4_MOE_MM_SPV },
        bufs,
        12,
        wg,
        &spec,
        if use_w32 { 32 } else { 16 },
    )?;
    require_threads(pipe, "the MoE expert matrix multiply")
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
    let wg = moe_mm_metal_wg(gpu, 4, fmt, bn, false);
    let mut spec = vec![(0, 4u32), (1, fmt), (2, bn), (3, 1u32), (4, 0u32), (8, wg)];
    if exp_c_bytes != 0 {
        spec.push((5, exp_c_bytes));
        spec.push((6, exp_p_bytes));
        if pinned_params {
            spec.push((7, 1));
        }
    }
    let pipe = gpu.new_pipe_sg(
        QWEN4_MOE_MM_SPV,
        &[gate_codes, gate_params, x_f16, sorted_slots, tile_table, up_codes, out_bf16, exp_scales, up_params],
        12,
        wg,
        &spec,
        16,
    )?;
    require_threads(pipe, "the MoE expert matrix multiply")
}

#[cfg(target_os = "macos")]
const QWEN4_VERIFY_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_verify_nax.spv"));
/// Metal only: `verify_nax_ok` is false on Vulkan.
#[cfg(not(target_os = "macos"))]
const QWEN4_VERIFY_NAX: &[u8] = &[];

/// Most tokens of the `qwen4_verify_nax.metal` kernels that keep no state of a conversation: the dense and expert tiles,
/// the hyper-connection's mix and the routing (up to 32 rows for packed lanes). Single-stream state steps take up to 16.
pub const VERIFY_NAX_TOKENS: u32 = 32;

fn verify_pipe(gpu: &Gpu, bufs: &[&Buf], push: u32, threads: u32, spec: &[(u32, u32)]) -> Result<Pipe> {
    require_threads(gpu.new_pipe_sg(QWEN4_VERIFY_NAX, bufs, push, threads, spec, 32)?, "the verify pass")
}

/// Q8_0, BF16 or F16 projection of `m <= 16` tokens on the M5+ matrix units (`qwen4_verify_nax.metal`, kind 0). Same
/// buffers and `PcQ8` as `pipe_q8_m_opt_rows`, but BF16 and F16 take FP32 activations as `q8`. A threadgroup takes `cols`
/// (16 or 32) weight rows, of which the tensor needs at least that many, and splits their K among `splits` simdgroups;
/// `gx = rows.div_ceil(cols)`. With `mode = 2` and `cols = 32` it stores each tile's largest sums and their rows only, for
/// `OP_ARGMAX_REDUCE`. A token's results do not depend on `m`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_dense_verify_nax(
    gpu: &Gpu,
    canon: quant::Canonical,
    m: u32,
    cols: u32,
    splits: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(verify_nax_ok(gpu) && (1..=VERIFY_NAX_TOKENS).contains(&m) && matches!(cols, 16 | 32), "pipe_dense_verify_nax: m={m} cols={cols}");
    let fmt = match canon {
        quant::Canonical::Q8 => 0,
        quant::Canonical::Bf16 => 1,
        quant::Canonical::F16 => 2,
        quant::Canonical::Q4_0 => 3,
        c => anyhow::bail!("pipe_dense_verify_nax: {c:?}"),
    };
    verify_pipe(gpu, &[codes, params, q8, sa, out], 12, splits * 32, &[(0, 0), (1, fmt), (2, m), (3, cols), (4, splits)])
}

/// Rows per threadgroup of the two `qwen4_verify_nax.metal` MoE tiles: gate + up (32 of each) and down.
pub const VERIFY_NAX_GATE_UP_ROWS: u32 = 32;
pub const VERIFY_NAX_DOWN_ROWS: u32 = 64;

/// Whether the `qwen4_verify_nax.metal` MoE tiles take these experts (`fmt` is a `Q4_MOE_*` code) on this GPU.
pub fn moe_verify_nax_supported(gpu: &Gpu, fmt: u32, rows: u32, k: u32) -> bool {
    matches!(fmt, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K | Q4_MOE_Q8)
        && rows % 64 == 0
        && k % 256 == 0
        && verify_nax_ok(gpu)
}

/// Whether this GPU runs `qwen4_verify_nax.metal`. Its tiles fill `matmul2d`'s operands from registers, so they rely on
/// which lane holds which element. Apple calls that layout implementation defined; this reads it back once, and any
/// other layout turns the tiles off.
pub fn verify_nax_ok(gpu: &Gpu) -> bool {
    static LAYOUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cases = [
        (16, 32, 0), (32, 32, 0), (32, 16, 0),
        (16, 32, 1), (32, 32, 1),
        (16, 32, 5), (32, 32, 5), (32, 16, 5),
        (32, 32, 3),
    ];
    gpu.has_nax() && *LAYOUT.get_or_init(|| cases.into_iter().all(|(c, d, t)| lane_layout_ok(gpu, c, d, t).unwrap_or(false)))
}

/// Public wrapper for probing `qwen4_verify_nax.metal` `KIND 3` operand/destination lane layouts in tests.
pub fn verify_nax_layout_ok(gpu: &Gpu, cols: usize, depth: usize, types: u32) -> Result<bool> {
    lane_layout_ok(gpu, cols, depth, types)
}

/// Whether the lanes hold the operands of `matmul2d(16, cols, depth)` as `qwen4_verify_nax.metal` and
/// `qwen4_prefill_nax.metal` take for granted; `types` is `SPEC_1` of the former's kind 3.
fn lane_layout_ok(gpu: &Gpu, cols: usize, depth: usize, types: u32) -> Result<bool> {
    let out = gpu.alloc_readback(32 * 64 * 4)?;
    let p = gpu.new_pipe_sg(QWEN4_VERIFY_NAX, &[&out; 9], 4, 32, &[(0, 3), (1, types), (2, 8), (3, cols as u32), (4, depth as u32)], 32)?;
    gpu.run_items(&[vk::Item::Dispatch2(&p, &[0; 4], 1, 1, false)], 1)?;
    let mut got = vec![0u32; 32 * 64];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
    let runs = cols / 8;
    Ok((0..32usize).all(|lane| {
        let (k, row) = ((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4 & 1) * 4 + (lane >> 1 & 3));
        // Element `e` of an operand with `runs` rows per lane.
        let at = |e: usize, runs: usize| ((e / (4 * runs) * 16 + k + e % 4) | (row + 8 * (e / 4 % runs)) << 8) as u32;
        let got = &got[lane * 64..][..64];
        // The right operand by columns: 32 of them, 32 inputs.
        let by_column = |e: usize| {
            let (t, j) = (e / 8 % 2, e / 16 * 2 + e / 4 % 2);
            ((t * 16 + k + e % 4) | (row + 8 * j) << 8) as u32
        };
        // The destination lies like the left operand, with columns for inputs.
        (0..depth / 2).all(|e| got[e] == at(e, 2))
            && (0..depth / 4 * runs).all(|e| got[16 + e] == if types == 3 { by_column(e) } else { at(e, runs) })
            && (0..cols / 2).all(|e| got[48 + e] == at(e, 2))
    }))
}

/// Gate + up + SwiGLU (`gate_up`) or down of the routed experts for a verify pass of `m` tokens, on the M5+ matrix units,
/// with the arithmetic of the expert GEMV that M=1 runs: Q8_0 activations `x`/`x_sa`, by token for gate + up and by
/// sorted slot for down, whose input the former writes as Q8_0 to `out`/`out_sa`. The two therefore go together. Down
/// writes FP32 by token-major slot, times `aux`'s routing weights; `aux` is the up codes in gate + up. `PcQ4MoeMm`, one
/// tile per expert; a threadgroup has `2 * splits` simdgroups.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_verify_nax(
    gpu: &Gpu,
    gate_up: bool,
    fmt: u32,
    m: u32,
    splits: u32,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    x_sa: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux: &Buf,
    up_params: &Buf,
    out: &Buf,
    out_sa: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!((1..=VERIFY_NAX_TOKENS).contains(&m) && verify_nax_ok(gpu), "pipe_q4_moe_verify_nax: m={m}");
    let bufs = [codes, params, x, sorted_slots, tile_table, aux, out, x_sa, up_params, out_sa];
    let spec = [(0, if gate_up { 1 } else { 2 }), (1, fmt), (2, m), (3, 32), (4, splits)];
    verify_pipe(gpu, &bufs, 12, 64 * splits, &spec)
}

/// Push constants for `pipe_q4_moe_chained_verify_nax` (`qwen4_moe_chained_nax.metal`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4MoeChained {
    pub n_ff: u32,
    pub e: u32,
    pub k_exp: u32,
    pub polls: u32,
}

#[cfg(target_os = "macos")]
fn moe_chained_blob() -> &'static [u8] {
    static BLOB: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    BLOB.get_or_init(|| {
        const SRC: &str = include_str!("../../vk/metal_shaders/qwen4_moe_chained_nax.metal");
        let mut h = vec![0u8; 38];
        h[0..4].copy_from_slice(b"LMTL");
        h[4] = 15;
        h[5] = 30;
        h[6] = 1;
        for i in 0..15 {
            h[8 + i] = i as u8;
        }
        h.extend_from_slice(SRC.as_bytes());
        h
    })
}

/// Chained `gate + up + SwiGLU -> Q8_0 -> down` in a single indirect dispatch on Apple10+ (M5+, Metal 4).
/// `dn_splits = 1` runs 4 SGs x 32 = 128 rows/TG (`D = e / 128`, requires `D <= 64`, i.e. `e <= 8192`);
/// `dn_splits = 2` runs 64 rows/TG (`D = e / 64`, requires `D <= 64`, i.e. `e <= 4096`).
/// `grids` must hold `16 + max_tiles * (1 + D)` u32 words (`grids[8..11]` = indirect 1D grid, `grids[16..]` = counters).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_chained_verify_nax(
    gpu: &Gpu,
    fmt_gu: u32,
    fmt_dn: u32,
    m: u32,
    dn_splits: u32,
    g_codes: &Buf,
    g_params: &Buf,
    u_codes: &Buf,
    u_params: &Buf,
    d_codes: &Buf,
    d_params: &Buf,
    x_q8: &Buf,
    x_sa: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    rw: &Buf,
    exp_q8: &Buf,
    exp_sa: &Buf,
    exp_down: &Buf,
    grids: &Buf,
) -> Result<Pipe> {
    let valid_fmt = |f: u32| matches!(f, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K | Q4_MOE_Q8);
    anyhow::ensure!(
        valid_fmt(fmt_gu) && valid_fmt(fmt_dn) && (1..=VERIFY_NAX_TOKENS).contains(&m) && matches!(dn_splits, 1 | 2) && verify_nax_ok(gpu),
        "pipe_q4_moe_chained_verify_nax: fmt_gu={fmt_gu} fmt_dn={fmt_dn} m={m} dn_splits={dn_splits}"
    );
    #[cfg(target_os = "macos")]
    {
        let bufs = [
            g_codes, g_params, u_codes, u_params, d_codes, d_params, x_q8, x_sa,
            sorted_slots, tile_table, rw, exp_q8, exp_sa, exp_down, grids,
        ];
        let spec = [(0, fmt_gu), (1, fmt_dn), (2, m), (3, dn_splits)];
        return gpu.new_pipe_sg(moe_chained_blob(), &bufs, 16, 128, &spec, 32);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (fmt_gu, fmt_dn, dn_splits, g_codes, g_params, u_codes, u_params, d_codes, d_params, x_q8, x_sa, sorted_slots, tile_table, rw, exp_q8, exp_sa, exp_down, grids);
        anyhow::bail!("pipe_q4_moe_chained_verify_nax is macOS Apple10+ only")
    }
}

/// A hyper-connection's Q8_0 up projection (`[4 n, 256]`) fused with `Q4_OP_HC_GATE_MIX_Q`. Push `q4_op_push(op, n, 256, 0, 0, 0, 1 / 4, 0)`, 128 threads (4 simdgroups, 1 per stream), `gx = n / 32`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_hc_mix_verify_nax(
    gpu: &Gpu,
    m: u32,
    codes: &Buf,
    params: &Buf,
    q8: &Buf,
    sa: &Buf,
    xn: &Buf,
    cur: &Buf,
    cur_q8: &Buf,
    cur_sa: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!((1..=VERIFY_NAX_TOKENS).contains(&m) && verify_nax_ok(gpu), "pipe_q4_hc_mix_verify_nax: m={m}");
    let bufs = [codes, params, q8, sa, xn, cur, cur_q8, cur_sa];
    verify_pipe(gpu, &bufs, 32, 128, &[(0, 5), (1, 0), (2, m), (3, 32)])
}

/// `Q4_OP_MOE_COMBINE_NORM_Q` (10 buffers) or `Q4_OP_HC_COMBINE_NORM_Q` (7) for `n = 2048`, four columns a lane. Same
/// buffers, push constants and grid as in `qwen4_ops`; 4 streams.
pub fn pipe_q4_combine_norm_verify(gpu: &Gpu, bufs: &[&Buf]) -> Result<Pipe> {
    anyhow::ensure!(gpu.has_nax() && matches!(bufs.len(), 7 | 10), "pipe_q4_combine_norm_verify: {} buffers", bufs.len());
    let mut all = bufs.to_vec();
    all.resize(10, bufs[0]);
    verify_pipe(gpu, &all, 32, 128, &[(0, 6), (1, (bufs.len() == 7) as u32), (2, 8), (3, 32)])
}

/// `QSA_OP_IDX_SCORE` for `m <= 16` tokens of 4 index heads of 128 on the M5+ matrix units. Buffers and `PcQ4Qsa` as
/// `pipe_q4_qsa`; `gx = (ctx / 4).div_ceil(32)`.
pub fn pipe_q4_idx_score_verify_nax(gpu: &Gpu, m: u32, queries: &Buf, pool: &Buf, scores: &Buf, frame: &Buf) -> Result<Pipe> {
    anyhow::ensure!((1..=16).contains(&m) && verify_nax_ok(gpu), "pipe_q4_idx_score_verify_nax: m={m}");
    let bufs = [queries, pool, scores, scores, scores, scores, scores, frame, scores, scores];
    let cols = if m <= 4 { 16 } else { 32 };
    verify_pipe(gpu, &bufs, 40, 64, &[(0, 7), (1, 0), (2, m), (3, cols)])
}

/// Operator 0 of `pipe_q4_qsa_dec_xmx` on the M5+ matrix units, for 8 query heads of 256 per KV head, `m <= 16` tokens.
/// When `m <= 8`, tree ancestor masks are read from `frame[10..12]` (8 bits/token); when `m > 8`, from `frame[16..24]`
/// (16 bits/token). Same buffers, push constants and grid as `pipe_q4_qsa_dec_xmx`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_dec_nax_m(gpu: &Gpu, m: u32, kv_fmt: impl Into<Qwen4KvFmt>, q: &Buf, kv: &Buf, sel: &Buf, part_o: &Buf, part_ml: &Buf, frame: &Buf) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    anyhow::ensure!((1..=16).contains(&m) && verify_nax_ok(gpu), "pipe_q4_qsa_dec_nax_m: m={m}");
    let bufs = [q, kv, sel, part_o, part_ml, frame, part_o, part_o, part_o, part_o];
    verify_pipe(gpu, &bufs, 28, 128, &[(0, 8), (1, kv_fmt.as_u32()), (2, m), (3, 32)])
}

/// Operator 0 of `pipe_q4_qsa_dec_xmx` on the M5+ matrix units, for 8 query heads of 256 per KV head (up to 8 tokens).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_dec_nax(gpu: &Gpu, kv_fmt: impl Into<Qwen4KvFmt>, q: &Buf, kv: &Buf, sel: &Buf, part_o: &Buf, part_ml: &Buf, frame: &Buf) -> Result<Pipe> {
    pipe_q4_qsa_dec_nax_m(gpu, 8, kv_fmt, q, kv, sel, part_o, part_ml, frame)
}

/// Push constants of `pipe_q4_gdn_verify_nax`: `PcQ4Gdn`'s and `Q4_OP_GDN_NORM_GATE_Q`'s.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4GdnVerify {
    pub block: u32,
    pub n_v_heads: u32,
    pub n_k_heads: u32,
    /// Row length of `qkvz`, whose gate inputs start at `conv_dim`.
    pub z_stride: u32,
    pub conv_dim: u32,
    pub snap_stride: u32,
    pub eps: f32,
}

/// `pipe_q4_gdn` followed by `Q4_OP_GDN_NORM_GATE_Q` (sigmoid gate), for verify passes (`m <= 16`) that leave the state
/// alone (rmode bit 29), on the M5+ matrix units: F16 states of 128 x 128 a head. `gx = n_v_heads`, 128 threads.
/// When `wht128` is true, applies normalized 128-point Walsh-Hadamard transform to each head before Q8_0 quantization.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_verify_nax_opt(gpu: &Gpu, m: u32, wht128: bool, qkv: &Buf, gb: &Buf, state: &Buf, frame: &Buf, qkvz: &Buf, norm: &Buf, out_q8: &Buf, out_sa: &Buf) -> Result<Pipe> {
    anyhow::ensure!((1..=16).contains(&m) && verify_nax_ok(gpu), "pipe_q4_gdn_verify_nax: m={m}");
    let bufs = [qkv, gb, state, out_q8, frame, qkvz, norm, out_sa, out_sa, out_sa];
    verify_pipe(gpu, &bufs, 28, 128, &[(0, 4), (1, u32::from(wht128)), (2, m), (3, 32)])
}

/// `pipe_q4_gdn` followed by `Q4_OP_GDN_NORM_GATE_Q` (sigmoid gate), for verify passes (`m <= 16`) that leave the state
/// alone (rmode bit 29), on the M5+ matrix units: F16 states of 128 x 128 a head. `gx = n_v_heads`, 128 threads.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_verify_nax(gpu: &Gpu, m: u32, qkv: &Buf, gb: &Buf, state: &Buf, frame: &Buf, qkvz: &Buf, norm: &Buf, out_q8: &Buf, out_sa: &Buf) -> Result<Pipe> {
    pipe_q4_gdn_verify_nax_opt(gpu, m, false, qkv, gb, state, frame, qkvz, norm, out_q8, out_sa)
}

/// Push constants for `pipe_q4_gdn_conv_qk_gb_verify` (`SPEC_0 == 10` in `qwen4_verify_nax.metal`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4GdnConvQk {
    pub conv_dim: u32,
    pub layer_conv_off: u32,
    pub qkvz_dim: u32,
    pub gdn_conv_elems: u32,
    pub nk: u32,
    pub nv: u32,
    pub flags: u32,
    pub eps: f32,
}

/// Fused `Q4_OP_GDN_CONV_SILU` + `Q4_OP_GDN_QK_NORM_GB` for `d_state = 128` (`m <= 16`).
/// Grid: `(2 * nk + nv + 1, 1, 1)`, 128 threads/TG.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_conv_qk_gb_verify(
    gpu: &Gpu,
    m: u32,
    qkvz: &Buf,
    conv_w: &Buf,
    gdn_conv: &Buf,
    qkv_silu: &Buf,
    ba: &Buf,
    ssm_dt: &Buf,
    ssm_a: &Buf,
    gb: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!((1..=16).contains(&m) && verify_nax_ok(gpu), "pipe_q4_gdn_conv_qk_gb_verify: m={m}");
    let bufs = [qkvz, conv_w, gdn_conv, qkv_silu, ba, ssm_dt, ssm_a, gb, frame, frame];
    verify_pipe(gpu, &bufs, 32, 128, &[(0, 10), (1, 0), (2, m), (3, 32)])
}

/// Push constants for `pipe_q4_sh_gu_swiglu_verify_nax` (`SPEC_0 == 11` in `qwen4_verify_nax.metal`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4ShGu {
    pub n_ff: u32,
    pub n_blocks: u32,
    pub pad0: u32,
    pub pad1: u32,
}

/// Fused shared-expert `Q8_0` gate + up + SwiGLU + `Q8_0` quantization (`m <= 32`, `splits = 1|2|4`).
/// Grid: `(n_ff / 32, 1, 1)`, `64 * splits` threads/TG.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_sh_gu_swiglu_verify_nax(
    gpu: &Gpu,
    m: u32,
    splits: u32,
    codes: &Buf,
    params: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    out_q8: &Buf,
    out_sa: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(
        (1..=VERIFY_NAX_TOKENS).contains(&m) && matches!(splits, 1 | 2 | 4) && verify_nax_ok(gpu),
        "pipe_q4_sh_gu_swiglu_verify_nax: m={m} splits={splits}"
    );
    let bufs = [codes, params, act_q8, act_sa, out_q8, out_sa, out_sa, out_sa, out_sa, out_sa];
    verify_pipe(gpu, &bufs, 16, 64 * splits, &[(0, 11), (1, 0), (2, m), (3, 32), (4, splits)])
}

/// `Q4_OP_ROUTER_TOP8` without a bias and `PF_OP_MOE_SORT_TILES` in one, for `m <= 32` tokens, 8 of 256 experts each and
/// tiles of at least `m` tokens. Push `q4_op_push(op, 0, 0, 0, 0, grids, expert_weights_scale, 0)` with `grids` as the
/// latter's `ind_arg`; one threadgroup of 256. `ttab` needs `1 + 3 * min(256, m * 8)` u32s, `sslots` needs `m * 8`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_route_verify(gpu: &Gpu, m: u32, logits: &Buf, weights: &Buf, sorted_slots: &Buf, tile_table: &Buf, grids: &Buf) -> Result<Pipe> {
    anyhow::ensure!((1..=VERIFY_NAX_TOKENS).contains(&m) && gpu.has_nax(), "pipe_q4_route_verify: m={m}");
    let bufs = [logits, weights, sorted_slots, tile_table, grids, grids, grids, grids, grids, grids];
    verify_pipe(gpu, &bufs, 32, 256, &[(0, 9), (1, 0), (2, m), (3, 32)])
}

/// `pipe_q4_route_verify` for a pass of up to 32 tokens, of which only those in use bring experts: bit t of word `a0` (the
/// first after `op` in the push constants) of `rows` stands for token t (`0..31`). The slots and weights of the others
/// stay unwritten. `ttab` needs `1 + 3 * min(256, m * 8)` u32s, `sslots` needs `m * 8`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_route_verify_rows(gpu: &Gpu, m: u32, logits: &Buf, weights: &Buf, sorted_slots: &Buf, tile_table: &Buf, grids: &Buf, rows: &Buf) -> Result<Pipe> {
    anyhow::ensure!((1..=VERIFY_NAX_TOKENS).contains(&m) && gpu.has_nax(), "pipe_q4_route_verify_rows: m={m}");
    let bufs = [logits, weights, sorted_slots, tile_table, grids, rows, rows, rows, rows, rows];
    verify_pipe(gpu, &bufs, 32, 256, &[(0, 9), (1, 1), (2, m), (3, 32)])
}

#[cfg(target_os = "macos")]
const QWEN4_PREFILL_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_prefill_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_PREFILL_NAX: &[u8] = &[];

#[cfg(target_os = "macos")]
const QWEN4_PREFILL_INT8_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_prefill_int8_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_PREFILL_INT8_NAX: &[u8] = &[];

/// Push constants for `qwen4_prefill_int8_nax.metal`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcQ4PfInt8 {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub pad: u32,
}

/// Whether `qwen4_prefill_int8_nax.metal` supports this Q8_0, Q4_0, or Q4_1 dense projection on this GPU.
/// `kgrp` is `0` (per-row full K) or a group size (e.g. `256` / `512` / `2048`) dividing `k`.
pub fn mm_prefill_int8_nax_supported(gpu: &Gpu, canon: quant::Canonical, out_mode: u32, rows: u32, k: u32, kgrp: u32) -> bool {
    matches!(canon, quant::Canonical::Q8 | quant::Canonical::Q4_0 | quant::Canonical::Q4_1)
        && out_mode <= 2
        && (canon == quant::Canonical::Q8 || out_mode <= 1)
        && rows >= 64
        && k >= 256
        && k % 256 == 0
        && (kgrp == 0 || (kgrp >= 256 && k % kgrp == 0))
        && (out_mode != 2 || kgrp == 0)
        && prefill_nax_ok(gpu)
}

/// Repack Q4_1 weights `(codes, params)` into per-`kgrp` `int8_t` `(w_i8, w_sc)` (`qwen4_prefill_int8_nax.metal`, kind 0, `SPEC_2 = 2`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_repack_q4_1(
    gpu: &Gpu,
    kgrp: u32,
    codes: &Buf,
    params: &Buf,
    w_i8: &Buf,
    w_sc: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    let spec = [(0, 0), (1, 128), (2, 2), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[codes, params, w_i8, w_sc, dummy, dummy, dummy, dummy, dummy], 16, 128, &spec, 32)?, "prefill INT8 Q4_1 weight repack")
}

/// Repack Q4_0 weights `(codes, params)` into per-`kgrp` `int8_t` `(w_i8, w_sc)` (`qwen4_prefill_int8_nax.metal`, kind 0, `SPEC_2 = 1`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_repack_q4_0(
    gpu: &Gpu,
    kgrp: u32,
    codes: &Buf,
    params: &Buf,
    w_i8: &Buf,
    w_sc: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    let spec = [(0, 0), (1, 128), (2, 1), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[codes, params, w_i8, w_sc, dummy, dummy, dummy, dummy, dummy], 16, 128, &spec, 32)?, "prefill INT8 Q4_0 weight repack")
}

/// Repack Q8_0 weights `(codes, params)` into per-`kgrp` `int8_t` `(w_i8, w_sc)` (`qwen4_prefill_int8_nax.metal`, kind 0).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_repack_q8(
    gpu: &Gpu,
    kgrp: u32,
    codes: &Buf,
    params: &Buf,
    w_i8: &Buf,
    w_sc: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    let spec = [(0, 0), (1, 128), (2, 0), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[codes, params, w_i8, w_sc, dummy, dummy, dummy, dummy, dummy], 16, 128, &spec, 32)?, "prefill INT8 weight repack")
}

/// Quantize F16 activations `x_f16 [N, K]` into per-`kgrp` `int8_t` `(x_i8, x_sc)` (`qwen4_prefill_int8_nax.metal`, kind 1).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_quant_x(
    gpu: &Gpu,
    kgrp: u32,
    x_f16: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    let spec = [(0, 1), (1, 128), (2, 0), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[x_f16, dummy, x_i8, x_sc, dummy, dummy, dummy, dummy, dummy], 16, 128, &spec, 32)?, "prefill INT8 activation quantize")
}

/// `execution_simdgroups<4>` INT8xINT8->INT32 NAX matmul (`qwen4_prefill_int8_nax.metal`, kind 2).
/// Tile: `64 tokens x tn weight rows` (`tn in {64, 128}`). Grid: `[M.div_ceil(tn), N.div_ceil(64), 1]`, 128 threads.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_matmul(
    gpu: &Gpu,
    tn: u32,
    out_f16: bool,
    kgrp: u32,
    w_i8: &Buf,
    w_sc: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(matches!(tn, 64 | 128) && prefill_nax_ok(gpu), "pipe_q4_pf_int8_matmul: tn={tn}");
    let spec = [(0, 2), (1, tn), (2, u32::from(out_f16)), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[w_i8, w_sc, x_i8, x_sc, out, out, out, out, out], 16, 128, &spec, 32)?, "prefill INT8 matmul")
}

/// Fused INT8xINT8->INT32 NAX matmul + `HC_LO_SILU_F16` (`qwen4_prefill_int8_nax.metal`, kind 2, `SPEC_2 = 2`).
/// Writes F16 `SiLU(v / hc)` for `row < lr` into `out_lo_f16` and F32 `2*sigmoid(v / hc)` for `row >= lr` into `out_inj`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_matmul_hc_lo(
    gpu: &Gpu,
    tn: u32,
    kgrp: u32,
    w_i8: &Buf,
    w_sc: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    out_lo_f16: &Buf,
    out_inj: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(matches!(tn, 64 | 128) && prefill_nax_ok(gpu), "pipe_q4_pf_int8_matmul_hc_lo: tn={tn}");
    let spec = [(0, 2), (1, tn), (2, 2), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[w_i8, w_sc, x_i8, x_sc, out_lo_f16, out_inj, out_inj, out_inj, out_inj], 16, 128, &spec, 32)?, "prefill INT8 hc_lo matmul")
}

/// Companion inject-only INT8 NAX kernel (`qwen4_prefill_int8_nax.metal`, kind 4): computes `2*sigmoid(v / hc)` for
/// rows `[lr .. lr + hc)` inside a tiny `tn`-row clamped tile (`tn in {16, 32}`) in parallel with the `M = lr` main tile.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_matmul_hc_inj(
    gpu: &Gpu,
    tn: u32,
    kgrp: u32,
    w_i8: &Buf,
    w_sc: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    out_inj: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(matches!(tn, 16 | 32) && prefill_nax_ok(gpu), "pipe_q4_pf_int8_matmul_hc_inj: tn={tn}");
    let spec = [(0, 4), (1, tn), (2, 0), (3, kgrp)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[w_i8, w_sc, x_i8, x_sc, out_inj, out_inj, out_inj, out_inj, out_inj], 16, 128, &spec, 32)?, "prefill INT8 hc_inj matmul")
}

/// Fused INT8xINT8->INT32 NAX `HC_UP_MIX` (`qwen4_prefill_int8_nax.metal`, kind 3, `matmul2d(32, 32, K)` x 4 SGs).
/// Accumulates `xn_f16 / (1 + exp(-g)) / hc` across `hc` streams into `out_f16` (and `out_f32` when `!skip_f32`).
/// `k_fixed`: compile-time K (e.g. `256`) or `0` for dynamic K.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_hc_up_mix(
    gpu: &Gpu,
    skip_f32: bool,
    k_fixed: u32,
    w_i8: &Buf,
    w_sc: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    xn_f16: &Buf,
    out_f16: &Buf,
    out_f32: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(prefill_nax_ok(gpu), "pipe_q4_pf_int8_hc_up_mix requires M5+ prefill NAX");
    let spec = [(0, 3), (1, 32), (2, u32::from(skip_f32)), (3, k_fixed)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[w_i8, w_sc, x_i8, x_sc, xn_f16, out_f16, out_f32, out_f32, out_f32], 16, 128, &spec, 32)?, "prefill INT8 hc_up_mix")
}

/// Quantize BF16 `[N, K]` into per-256-block `(out_i8, out_sc)` (`qwen4_prefill_int8_nax.metal`, kind 5).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_quant_bf16_256(
    gpu: &Gpu,
    x_bf16: &Buf,
    out_i8: &Buf,
    out_sc: &Buf,
    dummy: &Buf,
) -> Result<Pipe> {
    let spec = [(0, 5), (1, 0), (2, 0), (3, 0)];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[x_bf16, dummy, out_i8, out_sc, dummy, dummy, dummy, dummy, dummy], 16, 128, &spec, 32)?, "prefill INT8 BF16 quantize")
}

/// Register-fed INT8xINT8->INT32 NAX MoE (`qwen4_prefill_int8_nax.metal`, kind 6 = gate_up, kind 7 = down).
/// Supports resident `IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K` with zero TG weight staging (32 tokens/pass).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_moe(
    gpu: &Gpu,
    gate_up: bool,
    fmt: u32,
    codes: &Buf,
    params: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    sslots: &Buf,
    ttab: &Buf,
    aux: &Buf,
    up_params: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(
        matches!(fmt, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K) && prefill_nax_ok(gpu),
        "pipe_q4_pf_int8_moe: fmt={fmt}"
    );
    let spec = [(0, if gate_up { 6 } else { 7 }), (1, fmt), (2, 2), (3, 0)];
    require_threads(
        gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[codes, params, x_i8, x_sc, sslots, ttab, aux, up_params, out], 12, 64, &spec, 32)?,
        "prefill INT8 MoE",
    )
}

/// Threadgroup tiles of `qwen4_prefill_nax.metal`: tokens of the dense kinds, and weight rows of the dense, the gate + up
/// and the down kind.
pub const PREFILL_NAX_TOKENS: u32 = 32;
pub const PREFILL_NAX_ROWS: u32 = 128;
pub const PREFILL_NAX_GATE_UP_ROWS: u32 = 32;
pub const PREFILL_NAX_DOWN_ROWS: u32 = 64;

/// Whether this GPU runs `qwen4_prefill_nax.metal`, whose tiles rely on the lane layout as `verify_nax_ok`'s do.
pub fn prefill_nax_ok(gpu: &Gpu) -> bool {
    static LAYOUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    gpu.has_nax() && *LAYOUT.get_or_init(|| [0, 1, 2, 4].into_iter().all(|types| lane_layout_ok(gpu, 32, 32, types).unwrap_or(false)))
}

/// Whether `pipe_q4_mm_prefill_nax` takes this projection of F16 activations: `rows` (of one stream if `out_mode` is 2)
/// by `k`, with its K in `split_k` parts at most.
pub fn mm_prefill_nax_supported(gpu: &Gpu, canon: quant::Canonical, out_mode: u32, rows: u32, k: u32, split_k: u32) -> bool {
    use quant::Canonical::*;
    matches!(canon, Q8 | Q4_0 | Q4K | Q5K | Q6K | Iq4Xs | Bf16 | F16 | F32)
        && out_mode <= 2
        && (canon != Q4_0 || out_mode <= 1)
        && rows >= 32
        && rows % 4 == 0
        && k % (256 * split_k.max(1)) == 0
        && prefill_nax_ok(gpu)
}

/// `pipe_q4_mm` for F16 activations on the M5+ matrix units, any number of tokens: same buffers, output modes 0 to 2
/// and `PcQ4Mm`, whose `split_k` parts of K it stores one after another. Grid
/// `(m.div_ceil(PREFILL_NAX_ROWS), n.div_ceil(PREFILL_NAX_TOKENS), split_k)`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm_prefill_nax(gpu: &Gpu, canon: quant::Canonical, out_mode: u32, codes: &Buf, params: &Buf, x: &Buf, y: &Buf, aux_in: &Buf, aux_out: &Buf) -> Result<Pipe> {
    pipe_q4_mm_prefill_nax_opt(gpu, canon, out_mode, PREFILL_NAX_ROWS / 32, false, codes, params, x, y, aux_in, aux_out)
}

/// Variant of `pipe_q4_mm_prefill_nax` with custom `sgs` (simdgroups per threadgroup, 32 rows/sg) and optional
/// `skip_f32_out` for `out_mode == 2` (`HC_UP_MIX` when `pf_cur_f32` is unread).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_mm_prefill_nax_opt(
    gpu: &Gpu,
    canon: quant::Canonical,
    out_mode: u32,
    sgs: u32,
    skip_f32_out: bool,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    y: &Buf,
    aux_in: &Buf,
    aux_out: &Buf,
) -> Result<Pipe> {
    let (kind, out) = if out_mode == 2 { (3, u32::from(skip_f32_out)) } else { (0, out_mode) };
    let spec = [(0, kind), (1, canonical_moe_fmt(canon)), (2, out), (3, sgs)];
    let bufs = [codes, params, x, y, aux_in, aux_out, y, y, y];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_NAX, &bufs, 20, sgs * 32, &spec, 32)?, "the prefill projection")
}

/// Whether `pipe_q4_moe_prefill_nax` takes these experts (`fmt` is a `Q4_MOE_*` code).
pub fn moe_prefill_nax_supported(gpu: &Gpu, fmt: u32, rows: u32, k: u32) -> bool {
    matches!(fmt, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K | Q4_MOE_Q8 | Q4_MOE_BF16)
        && rows % 64 == 0
        && k % 256 == 0
        && prefill_nax_ok(gpu)
}

/// `pipe_q4_moe_gate_up_strided` (`gate_up`; `aux` is the up codes) or mode 2 of `pipe_q4_moe_mm_strided` with F16
/// output (`aux` is the routing weights) on the M5+ matrix units, for tiles of any number of tokens. Gate + up reads its
/// F16 activations by token, so they need no gathering. `PcQ4MoeMm`; `gx = m / PREFILL_NAX_GATE_UP_ROWS` or
/// `m / PREFILL_NAX_DOWN_ROWS`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_moe_prefill_nax(
    gpu: &Gpu,
    gate_up: bool,
    fmt: u32,
    exp_c_bytes: u32,
    exp_p_bytes: u32,
    pinned_params: bool,
    codes: &Buf,
    params: &Buf,
    x: &Buf,
    sorted_slots: &Buf,
    tile_table: &Buf,
    aux: &Buf,
    up_params: &Buf,
    out: &Buf,
) -> Result<Pipe> {
    let spec = [
        (0, if gate_up { 1 } else { 2 }),
        (1, fmt),
        (3, 2),
        (5, exp_c_bytes),
        (6, exp_p_bytes),
        (7, (exp_c_bytes != 0 && pinned_params) as u32),
    ];
    let bufs = [codes, params, x, sorted_slots, tile_table, aux, out, out, up_params];
    require_threads(gpu.new_pipe_sg(QWEN4_PREFILL_NAX, &bufs, 12, 64, &spec, 32)?, "the prefill expert tile")
}

#[cfg(target_os = "macos")]
const QWEN4_PF_OPS_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_pf_ops_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_PF_OPS_NAX: &[u8] = &[];

fn pf_ops_nax_pipe(gpu: &Gpu, bufs: &[&Buf], push: u32, threads: u32, spec: &[(u32, u32)]) -> Result<Pipe> {
    anyhow::ensure!(gpu.has_nax(), "qwen4_pf_ops_nax.metal needs an M5 or later");
    require_threads(gpu.new_pipe_sg(QWEN4_PF_OPS_NAX, bufs, push, threads, spec, 32)?, "a prefill pass")
}

/// Tokens and channels a threadgroup of `pipe_q4_pf_gdn_conv_nax` takes.
pub const PF_CONV_NAX_TOKENS: u32 = 32;
pub const PF_CONV_NAX_CHANNELS: u32 = 512;

/// The feed-forward half's norms: `PF_OP_HC_COMBINE_NORM_F16` (same push and buffers, but `gx = 1`) of an F16 mixer output,
/// which leaves the streams as they were for `pipe_q4_pf_moe_combine_nax` to add it. 4 streams of 2048.
/// `in_bf16`: read in-slot BF16 streams instead of FP32.
pub fn pipe_q4_pf_mixer_norm_nax(gpu: &Gpu, in_bf16: bool, streams: &Buf, mixer_f16: &Buf, inject: &Buf, norm: &Buf, out_f16: &Buf) -> Result<Pipe> {
    pf_ops_nax_pipe(gpu, &[streams, mixer_f16, inject, norm, out_f16, out_f16, out_f16, out_f16, out_f16, out_f16, out_f16, out_f16], 32, 512, &[(0, 0), (1, 512), (2, u32::from(in_bf16)), (4, 0)])
}

/// Variant of `pipe_q4_pf_mixer_norm_nax` that also quantizes normed streams into `(out_i8, out_sc)` in registers
/// (`quant_mode`: `1` = full-K `kgrp=0`, `2048` = per-stream `kgrp=2048`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_mixer_norm_nax_i8(gpu: &Gpu, in_bf16: bool, quant_mode: u32, streams: &Buf, mixer_f16: &Buf, inject: &Buf, norm: &Buf, out_f16: &Buf, out_i8: &Buf, out_sc: &Buf) -> Result<Pipe> {
    pf_ops_nax_pipe(gpu, &[streams, mixer_f16, inject, norm, out_f16, out_f16, out_f16, out_f16, out_f16, out_f16, out_i8, out_sc], 32, 512, &[(0, 0), (1, 512), (2, u32::from(in_bf16)), (4, quant_mode)])
}

/// `PF_OP_MOE_SHEXP_COMBINE` (same push and grid) of an F16 shared expert and `x`, which also adds the mixer's output to
/// the streams. 4 streams of 2048 and 8 experts a token. `bufs`: the experts by sorted slot, the shared expert, `x`, its
/// gate, the injection weights with the slots, the streams, the next norm, its output, the mixer's output, its weights.
/// `in_bf16` / `out_bf16`: read/write in-slot BF16 streams instead of FP32.
pub fn pipe_q4_pf_moe_combine_nax(gpu: &Gpu, in_bf16: bool, out_bf16: bool, bufs: &[&Buf; 10]) -> Result<Pipe> {
    let all = [bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[7], bufs[7]];
    pf_ops_nax_pipe(gpu, &all, 32, 256, &[(0, 1), (1, 256), (2, u32::from(in_bf16)), (3, u32::from(out_bf16)), (4, 0)])
}

/// Variant of `pipe_q4_pf_moe_combine_nax` that also quantizes next-layer normed streams into `(out_i8, out_sc)` in registers
/// (`quant_mode`: `1` = full-K `kgrp=0`, `2048` = per-stream `kgrp=2048`).
pub fn pipe_q4_pf_moe_combine_nax_i8(gpu: &Gpu, in_bf16: bool, out_bf16: bool, quant_mode: u32, bufs: &[&Buf; 10], out_i8: &Buf, out_sc: &Buf) -> Result<Pipe> {
    let all = [bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], out_i8, out_sc];
    pf_ops_nax_pipe(gpu, &all, 32, 256, &[(0, 1), (1, 256), (2, u32::from(in_bf16)), (3, u32::from(out_bf16)), (4, quant_mode)])
}

/// `PF_OP_GDN_CONV_SILU` (same buffers and push), for a multiple of 4 channels. Grid: channels over
/// `PF_CONV_NAX_CHANNELS` and tokens (of the longest segment) over `PF_CONV_NAX_TOKENS`, both rounded up, and segments.
pub fn pipe_q4_pf_gdn_conv_nax(gpu: &Gpu, qkvz_f16: &Buf, taps: &Buf, states: &Buf, out_f16: &Buf, frame: &Buf) -> Result<Pipe> {
    let threads = PF_CONV_NAX_CHANNELS / 4;
    pf_ops_nax_pipe(gpu, &[qkvz_f16, taps, states, out_f16, frame, frame, frame, frame, frame, frame, frame, frame], 32, threads, &[(0, 2), (1, PF_CONV_NAX_TOKENS), (2, threads)])
}

/// Metal-only segmented cold-lane `PF_OP_PLE_CONV_ADD` (`qwen4_pf_ops_nax.metal`, kind 5).
/// Same buffers and push constants as `PF_OP_PLE_CONV_ADD`; supports `fr[7] & 0x80000000` per-segment state write-out.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_ple_conv_nax(gpu: &Gpu, ple_in: &Buf, conv_w: &Buf, states: &Buf, ple_add: &Buf, res_hc: &Buf, frame: &Buf) -> Result<Pipe> {
    pf_ops_nax_pipe(gpu, &[ple_in, conv_w, states, ple_add, res_hc, frame, frame, frame, frame, frame, frame, frame], 32, 256, &[(0, 5)])
}

/// `QSA_OP_PREP` and the first of `pipe_q4_qsa_prefill_nax` in one, with the latter's grid and push, for 64 rotated
/// values a head: F16 projections to staged queries, FP32 gates and the cache's keys and values.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_prep_nax(gpu: &Gpu, kv_fmt: impl Into<Qwen4KvFmt>, eps: f32, rope_base: f32, q_f16: &Buf, k_f16: &Buf, v_f16: &Buf, norms: &Buf, staged: &Buf, gates: &Buf, kv: &Buf, frame: &Buf) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    let spec = [(0, 3), (1, kv_fmt.as_u32()), (2, eps.to_bits()), (3, rope_base.to_bits())];
    pf_ops_nax_pipe(gpu, &[q_f16, k_f16, v_f16, norms, staged, gates, kv, frame, frame, frame, frame, frame], 28, 256, &spec)
}

/// Fused `PF_OP_GDN_NORM_GATE_F16` + per-token INT8 quantization directly into `(out_i8, out_sc)` for `w_out` INT8 NAX
/// (`qwen4_pf_ops_nax.metal`, kind 4; `nv = 32, hd = 128`). Grid: `[1, N, 1]`, 256 threads.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_gdn_norm_gate_i8_nax(
    gpu: &Gpu,
    gdn_out: &Buf,
    qkvz_f16: &Buf,
    norm_w: &Buf,
    out_i8: &Buf,
    out_sc: &Buf,
) -> Result<Pipe> {
    pf_ops_nax_pipe(
        gpu,
        &[gdn_out, qkvz_f16, norm_w, out_i8, out_sc, out_sc, out_sc, out_sc, out_sc, out_sc, out_sc, out_sc],
        32,
        256,
        &[(0, 4)],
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

/// Row tile of the 8-token `qwen4_mm` GEMM on Metal. The 64-row tile reaches the Neural Accelerators (M5+), but
/// needs 8192 rows to fill the GPU: below that the 32-row `simdgroup_matrix` tile is 1.2-2.3x faster there too.
pub fn mm8_tile_rows(gpu: &Gpu, rows: u32) -> u32 {
    if gpu.has_nax() && rows >= 8192 { 64 } else { 32 }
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
    // `(32, 8)` keeps `WG = 128` (`SG_M = 4`, `8x8` sub-tiles, `simdgroup_matrix`) on every Apple GPU. On M5 a
    // `WG = 64` variant with `16x8` sub-tiles for `matmul2d` measured 1.3-3.4x slower below 8192 rows: half the
    // simdgroups stage each K tile, and that staging, not the multiply, sets the time at 8 tokens.
    let (wg, sg_m) = match (bm, bn) {
        (128, 256) | (64, 256) => (1024u32, 4u32),
        (128, 128) => (512u32, 4u32),
        (64, 128) => (256u32, 2u32),
        (128, 64) => (256u32, 4u32),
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

/// `out_mode` of `qwen4_mm` that dequantizes a tensor's rows into plain 16-bit weights at `y`
/// (row-major `[rows][k]`, the layout of the F16 weight format); one threadgroup per 64 rows.
pub const Q4_MM_OUT_DEQ_F16: u32 = 4;

/// Metal only: dequantize `codes` and `params` (a tensor of `rows` by `k` weights) into the
/// 16-bit buffer `out`, in one dispatch of `rows / 64` threadgroups.
pub fn pipe_q4_dequant_f16(gpu: &Gpu, fmt: u32, codes: &Buf, params: &Buf, tab: &Buf, out: &Buf, dummy: &Buf) -> Result<Pipe> {
    pipe_q4_mm_acc(gpu, fmt, true, Q4_MM_OUT_DEQ_F16, 64, 64, false, codes, params, dummy, out, tab, dummy)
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
    if cfg!(target_os = "macos") {
        let (wg, sg_m) = match (bm, bn) {
            // On the base M1, use eight simdgroups for the Q4_1 encoder tile.
            // Each simdgroup owns half as many output columns; the K loop,
            // packed weights, and threadgroup-memory tile are unchanged.
            (64, 64) if fmt == Q4_MM_Q4_1 && x_f16 && out_mode == 1 && !f16_acc
                && gpu.apple_family() == 7 && gpu.device_name() == "Apple M1" => (256u32, 2u32),
            (128, 256) | (64, 256) => (1024u32, 4u32),
            (128, 128) => (512u32, 4u32),
            (64, 128) => (256u32, 2u32),
            (128, 64) => (256u32, 4u32),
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
        &[
            (0, fmt),
            (1, x_f16 as u32),
            (2, out_mode),
            (3, bm),
            (4, bn),
            (5, wg),
            (6, f16_acc as u32),
            (7, sg_m),
            (8, swap_grid as u32),
        ],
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
/// Not in `qwen4_ops`: tags in the push constants of `pipe_q4_hc_mix_verify_nax` and `pipe_q4_route_verify`, which
/// profiles go by.
pub const Q4_OP_HC_UP_MIX_VERIFY: u32 = 29;
pub const Q4_OP_ROUTE_VERIFY: u32 = 30;
pub const Q4_OP_WHT128_Q8: u32 = 31;
pub const Q4_RMODE_TREE: u32 = 0x0800_0000;

// qwen4_qsa.comp op codes
pub const QSA_OP_PREP: u32 = 0;
pub const QSA_OP_IDX_PREP: u32 = 1;
pub const QSA_OP_IDX_SCORE: u32 = 2;
pub const QSA_OP_IDX_TOPK: u32 = 3;
pub const QSA_OP_ATTN_GATE_Q: u32 = 4;
pub const QSA_OP_ATTN_GATE_WHT_Q: u32 = 5;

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

/// Lean state-only GDN commit specialization (`qwen4_gdn.metal` `SPEC_1 = 1` on macOS Metal):
/// drops the unused `sh_st` (8-16 KiB) and `q_m`/`o_m` (40-80 regs/thread) during `ReplaySSM`.
/// Falls back to `pipe_q4_gdn` on non-macOS Vulkan targets.
pub fn pipe_q4_gdn_state_only(
    gpu: &Gpu,
    batch_m: u32,
    qkv: &Buf,
    gb: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    #[cfg(target_os = "macos")]
    {
        if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
            return gpu.new_pipe_sg(QWEN4_GDN_SPV, &[qkv, gb, state, out, frame], 24, 128, &[(0, batch_m), (1, 1)], 32);
        }
    }
    pipe_q4_gdn(gpu, batch_m, qkv, gb, state, out, frame)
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
    kv_fmt: impl Into<Qwen4KvFmt>,
    b0: &Buf,
    b1: &Buf,
    b2: &Buf,
    b3: &Buf,
    b4: &Buf,
    b5: &Buf,
    b6: &Buf,
    b7: &Buf,
) -> Result<Pipe> {
    let kv_fmt = kv_fmt.into();
    #[cfg(not(target_os = "macos"))]
    anyhow::ensure!(kv_fmt != Qwen4KvFmt::Nvfp4, "NVFP4 KV cache is only supported on macOS Metal");
    if gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 {
        gpu.new_pipe_sg(
            QWEN4_QSA_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            40,
            256,
            &[(0, spec_op), (1, batch_m), (2, kv_fmt.as_u32())],
            32,
        )
    } else {
        gpu.new_pipe(
            QWEN4_QSA_SPV,
            &[b0, b1, b2, b3, b4, b5, b6, b7],
            40,
            256,
            &[(0, spec_op), (1, batch_m), (2, kv_fmt.as_u32())],
        )
    }
}

// ---- M5+ Prefill GPU SOTA helpers (INT8 QSA NAX & fast single-half GDN NAX) ----

/// Probes Apple10 INT8 `matmul2d` cooperative-tensor lane layouts via `qwen4_qsa_nax.metal` `SPEC_0=2, SPEC_1=1`.
#[cfg(target_os = "macos")]
pub fn probe_qsa_nax_int8_layouts(gpu: &Gpu) -> Result<Vec<u32>> {
    let out = gpu.alloc_readback(32 * 224 * 4)?;
    let p = gpu.new_pipe_sg(QWEN4_QSA_NAX, &[&out; 7], 4, 32, &[(0, 2), (1, 1), (2, 0)], 32)?;
    gpu.run_items(&[vk::Item::Dispatch2(&p, &[0; 4], 1, 1, false)], 1)?;
    let mut got = vec![0u32; 32 * 224];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
    Ok(got)
}

/// Whether this GPU verifies the exact Apple10 INT8/UINT8 `matmul2d` lane layouts for `qsa_nax` (`SPEC_0=9,11`) and `MOE32`.
pub fn qsa_nax_int8_ok(gpu: &Gpu) -> bool {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = gpu;
        false
    }
    #[cfg(target_os = "macos")]
    {
        static LAYOUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let probe = || -> Result<bool> {
            let got = probe_qsa_nax_int8_layouts(gpu)?;
            let got_u8 = probe_qsa_u8_layouts(gpu)?;
            Ok((0..32usize).all(|lane| {
                let (x, y) = ((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4 & 1) * 4 + (lane >> 1 & 3));
                let word = |low: usize, high: usize| (low | (high << 8)) as u32;
                let g = &got[lane * 224..];
                let u = &got_u8[lane * 224..];
                let layout32 = |e: usize| word(e / 8 % 2 * 16 + x + e % 4, y + (e / 16 * 2 + e / 4 % 2) * 8);
                let layout_b32 = |e: usize| word(e / 16 * 16 + x + e % 4, y + e / 4 % 4 * 8);
                (0..16).all(|e| g[e] == word(e / 8 * 16 + x + e % 4, y + e / 4 % 2 * 8))
                    && (0..16).all(|e| g[16 + e] == word(x + e % 4, y + e / 4 * 8))
                    && (0..32).all(|e| g[32 + e] == layout32(e))
                    && (0..32).all(|e| g[64 + e] == layout32(e))
                    && (0..32).all(|e| g[96 + e] == layout32(e))
                    && (0..32).all(|e| g[128 + e] == layout32(e))
                    && (0..32).all(|e| g[160 + e] == layout_b32(e))
                    && (0..32).all(|e| g[192 + e] == layout32(e))
                    && (0..16).all(|e| u[e] == word(x + e % 4, y + e / 4 * 8))
                    && (0..16).all(|e| u[16 + e] == word(x + e % 4, y + e / 4 * 8))
                    && (0..64).all(|e| u[32 + e] == word(e / 16 * 16 + x + e % 4, y + e / 4 % 4 * 8))
                    && (0..32).all(|e| u[96 + e] == layout32(e))
            }))
        };
        qsa_nax_ok(gpu) && *LAYOUT.get_or_init(|| probe().unwrap_or(false))
    }
}

/// Fast single-half M5+ GDN block solve + scan (`qwen4_gdn_nax.metal`, `SPEC_3 = 1`): uses `matmul2d(16, 32, 32)`
/// for `S [K Q]'` and single power-of-2 scaled FP16 operands (9 matmuls/block vs 28 in split-FP32 mode).
/// `scan_gy` must divide 8 (`2`, `4`, or `8`); scan dispatches with `gy = scan_gy`, `256 / scan_gy` threads/TG.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_nax_fast(
    gpu: &Gpu,
    state_f16: bool,
    heads_per_key: u32,
    scan_gy: u32,
    qkv: &Buf,
    gb: &Buf,
    keys: &Buf,
    solutions: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<(Pipe, Pipe)> {
    anyhow::ensure!(
        verify_nax_ok(gpu) && matches!(scan_gy, 2 | 4 | 8),
        "pipe_q4_gdn_nax_fast needs M5+ and scan_gy in {{2, 4, 8}}"
    );
    let bufs = [qkv, gb, keys, solutions, state, out, frame];
    let spec = |kind: u32| [(0, kind), (1, state_f16 as u32), (2, heads_per_key), (3, 1)];
    Ok((
        require_threads(gpu.new_pipe_sg(QWEN4_GDN_NAX, &bufs, 24, 32 * heads_per_key, &spec(0), 32)?, "fast recurrent block solve")?,
        require_threads(gpu.new_pipe_sg(QWEN4_GDN_NAX, &bufs, 24, 256 / scan_gy, &spec(1), 32)?, "fast recurrent scan")?,
    ))
}

/// M5+ INT8 block indexer encoder & scorer (`qwen4_qsa_nax.metal`, `SPEC_0 = 8, 9`; adapted from Splash 1.9.2).
/// Returns `[code_pipe, score_pipe]`. `codes_buf` holds `(max_pool_pad + n_pad * 4) * 128` bytes;
/// `scales_buf` holds `(max_pool_pad + n_pad * 4) * 4` bytes. Both alias inside dead `i_med0` (0 B extra VRAM!).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_idx_i8_nax(
    gpu: &Gpu,
    idx_q_f16: &Buf,
    idx_pool: &Buf,
    codes_buf: &Buf,
    scales_buf: &Buf,
    scores_f16: &Buf,
    frame: &Buf,
) -> Result<[Pipe; 2]> {
    anyhow::ensure!(qsa_nax_int8_ok(gpu), "pipe_q4_qsa_idx_i8_nax needs Apple10+ INT8 NAX");
    let p_code = require_threads(
        gpu.new_pipe_sg(QWEN4_QSA_NAX, &[idx_q_f16, idx_pool, codes_buf, scales_buf, frame, frame, frame], 24, 256, &[(0, 8), (1, 0), (2, 0)], 32)?,
        "INT8 indexer encode",
    )?;
    let p_score = require_threads(
        gpu.new_pipe_sg(QWEN4_QSA_NAX, &[codes_buf, scales_buf, scores_f16, frame, frame, frame, frame], 24, 256, &[(0, 9), (1, 0), (2, 0)], 32)?,
        "INT8 indexer score",
    )?;
    Ok([p_code, p_score])
}

/// Probe `QK_I8 (32,16,32, transB=false)` and `PV_U8 (32,32,64, transB=true)` Apple10 lane layouts.
#[cfg(target_os = "macos")]
pub fn probe_qsa_u8_layouts(gpu: &Gpu) -> Result<Vec<u32>> {
    let out = gpu.alloc_readback(32 * 224 * 4)?;
    let p = gpu.new_pipe_sg(QWEN4_QSA_NAX, &[&out; 7], 28, 32, &[(0, 2), (1, 2), (2, 0)], 32)?;
    gpu.run_items(&[vk::Item::Dispatch(&p, &[0u8; 28], 1)], 1)?;
    let mut got = vec![0u32; 32 * 224];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
    Ok(got)
}

/// M5+ 1-scale blocked INT8 QSA prefill attention (`qwen4_qsa_nax.metal`, `SPEC_0 = 10, 11`):
/// returns `[repack_kv, sparse_i8, dense_i8]`.
/// `kv1_scratch` aliases inside dead `i_big0` (needs `n_kv * n_blks * 2080` bytes; 0 B extra VRAM!).
/// Adapted from Splash 1.9.2 `common/sparse_chunk_tile.h` (Apache-2.0).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_qsa_prefill_1scale_nax(
    gpu: &Gpu,
    kv_fmt: impl Into<Qwen4KvFmt>,
    kv1_scratch: &Buf,
    gate: &Buf,
    kv_cache: &Buf,
    out_f16: &Buf,
    frame: &Buf,
    union_blks: &Buf,
    staged: &Buf,
) -> Result<[Pipe; 3]> {
    let kv_fmt = kv_fmt.into();
    anyhow::ensure!(qsa_nax_int8_ok(gpu), "pipe_q4_qsa_prefill_1scale_nax needs Apple10+ INT8 NAX");
    anyhow::ensure!(
        matches!(kv_fmt, Qwen4KvFmt::Q8 | Qwen4KvFmt::Nvfp4),
        "pipe_q4_qsa_prefill_1scale_nax requires Q8 or NVFP4 KV"
    );
    let bufs = [kv1_scratch, gate, kv_cache, out_f16, frame, union_blks, staged];
    let repack = require_threads(
        gpu.new_pipe_sg(QWEN4_QSA_NAX, &bufs, 28, 128, &[(0, 10), (1, kv_fmt.as_u32()), (2, 0)], 32)?,
        "1-scale KV repack",
    )?;
    let fa = |dense: u32| {
        require_threads(
            gpu.new_pipe_sg(QWEN4_QSA_NAX, &bufs, 28, 256, &[(0, 11), (1, kv_fmt.as_u32()), (2, dense)], 32)?,
            "1-scale INT8 prompt attention",
        )
    };
    Ok([repack, fa(0)?, fa(1)?])
}

/// Fast single-half GDN scan outputting coalesced FP16 `out` (`SPEC_3 = 1, SPEC_4 = 1`, 2x lower DRAM traffic
/// and zero uncoalesced 4B writes!). Pairs with `pipe_q4_pf_gdn_norm_gate_i8_nax_f16`.
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_gdn_nax_fast_scan_f16(
    gpu: &Gpu,
    state_f16: bool,
    heads_per_key: u32,
    scan_gy: u32,
    qkv: &Buf,
    gb: &Buf,
    keys: &Buf,
    solutions: &Buf,
    state: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(
        verify_nax_ok(gpu) && matches!(scan_gy, 2 | 4 | 8),
        "pipe_q4_gdn_nax_fast_scan_f16 needs M5+ and scan_gy in {{2, 4, 8}}"
    );
    let bufs = [qkv, gb, keys, solutions, state, out, frame];
    let spec = [(0, 1), (1, state_f16 as u32), (2, heads_per_key), (3, 1), (4, 1)];
    require_threads(gpu.new_pipe_sg(QWEN4_GDN_NAX, &bufs, 24, 256 / scan_gy, &spec, 32)?, "fast recurrent scan f16")
}

/// Fused `GDN_NORM_GATE_I8` reading FP16 `gdn_out` (`qwen4_pf_ops_nax.metal`, `SPEC_0 = 4, SPEC_1 = 1`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_gdn_norm_gate_i8_nax_f16(
    gpu: &Gpu,
    gdn_out_f16: &Buf,
    qkvz_f16: &Buf,
    norm_w: &Buf,
    out_i8: &Buf,
    out_sc: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(gpu.has_nax(), "pipe_q4_pf_gdn_norm_gate_i8_nax_f16 needs M5+");
    let d = out_sc;
    require_threads(
        gpu.new_pipe_sg(QWEN4_PF_OPS_NAX, &[gdn_out_f16, qkvz_f16, norm_w, out_i8, out_sc, d, d, d, d, d, d, d], 32, 256, &[(0, 4), (1, 1)], 32)?,
        "prefill GDN norm+gate+INT8 (f16 in)",
    )
}

/// Fused INT8 `HC_UP_MIX` reading INT8 normed streams `(xn_i8, xn_sc)` instead of FP16 `xn_f16`
/// (`qwen4_prefill_int8_nax.metal`, `SPEC_0 = 3, SPEC_2 = 2`), halving `xn` DRAM reads and eliminating
/// the FP16 `xn_f16` write in `store_norms` (`SPEC_4 = 2`)!
#[allow(clippy::too_many_arguments)]
pub fn pipe_q4_pf_int8_hc_up_mix_i8(
    gpu: &Gpu,
    k_fixed: u32,
    w_i8: &Buf,
    w_sc: &Buf,
    x_i8: &Buf,
    x_sc: &Buf,
    xn_i8: &Buf,
    xn_sc: &Buf,
    out_f16: &Buf,
) -> Result<Pipe> {
    anyhow::ensure!(prefill_nax_ok(gpu), "pipe_q4_pf_int8_hc_up_mix_i8 requires M5+ prefill NAX");
    let spec = [(0, 3), (1, 32), (2, 2), (3, k_fixed)];
    require_threads(
        gpu.new_pipe_sg(QWEN4_PREFILL_INT8_NAX, &[w_i8, w_sc, x_i8, x_sc, xn_i8, out_f16, xn_sc, xn_sc, xn_sc], 16, 128, &spec, 32)?,
        "prefill INT8 hc_up_mix (i8 xn)",
    )
}
