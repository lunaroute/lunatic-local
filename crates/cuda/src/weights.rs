//! Device weight loader for Inkling 2 (`inkling2` & `inkling2_loop`), skipping `model.visual.*` in Phase 1.

use crate::config::{ExpertPrecision, Inkling2Config, Inkling2QuantConfig};
use crate::params::{
    Ink2Fp8QuantArgs, Ink2Fp8TcGemmArgs, Ink2MoeMxfp8Args, Ink2MoeRepackArgs, Ink2RowsGemmArgs,
    Ink2RowsGemmSeg, Ink2VocabRedArgs, Ink2W8A16GemmArgs,
};
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Stream};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::Result;

pub fn upload_bytes(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    ctx.bind()?;
    let b = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
    if !bytes.is_empty() {
        b.write(0, bytes)?;
    }
    Ok(b)
}

pub fn upload_f32s(ctx: &Context, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(ctx, bytemuck::cast_slice(vals))
}

fn read_f32_vec(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let raw = st.get(name, Dtype::F32, shape)?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub struct DevController {
    pub down: LinearWeight,
    pub gain_forget: LinearWeight,
    pub forget_rows: usize,
    pub rank: usize,
}

impl DevController {
    #[inline]
    pub fn bf16_gain_ptr(&self) -> Option<u64> {
        match &self.gain_forget {
            LinearWeight::Bf16(b) => Some(b.ptr()),
            _ => None,
        }
    }

    #[inline]
    pub fn bf16_forget_ptr(&self) -> Option<u64> {
        match &self.gain_forget {
            LinearWeight::Bf16(b) => Some(b.ptr() + (self.forget_rows * self.rank * 2) as u64),
            _ => None,
        }
    }

    #[inline]
    pub fn bf16_down_ptr(&self) -> Option<u64> {
        match &self.down {
            LinearWeight::Bf16(b) => Some(b.ptr()),
            _ => None,
        }
    }
}

pub enum DevExperts {
    Nvfp4 {
        w13: DeviceBuffer,
        w13_scale: DeviceBuffer,
        w13_amax: DeviceBuffer,
        w13_denom: DeviceBuffer,
        w2: DeviceBuffer,
        w2_scale: DeviceBuffer,
        w2_amax: DeviceBuffer,
        w2_denom: DeviceBuffer,
        repacked: bool,
    },
    Mxfp8 {
        w13: DeviceBuffer,
        w13_scale: DeviceBuffer,
        w2: DeviceBuffer,
        w2_scale: DeviceBuffer,
        repacked: bool,
    },
    Bf16 {
        w13: DeviceBuffer,
        w2: DeviceBuffer,
    },
    Qsc(crate::qsc_cuda::QscMoeExperts),
}

#[allow(clippy::too_many_arguments)]
fn repack_moe_buf(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    staging: &DeviceBuffer,
    kname: &str,
    src_bytes: &[u8],
    n_experts: usize,
    rows: usize,
    row_bytes: usize,
    col_div: usize,
) -> Result<DeviceBuffer> {
    ctx.bind()?;
    staging.write_async(0, src_bytes, stream)?;
    let dst = DeviceBuffer::alloc(ctx, src_bytes.len().max(16))?;
    let mut rp = Ink2MoeRepackArgs {
        src: staging.ptr(),
        dst: dst.ptr(),
        n_experts: n_experts as i32,
        rows: rows as i32,
        row_bytes: row_bytes as i32,
        _pad: 0,
    };
    let grid = [((rows / 16) * (row_bytes / col_div)) as u32, n_experts as u32, 1];
    unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [32, 1, 1], stream), &mut rp)? };
    Ok(dst)
}

pub struct DevLayerWeights {
    pub is_local: bool,
    pub attn_norm: Option<DeviceBuffer>,
    pub q_input_norm: Option<DeviceBuffer>,
    pub k_input_norm: Option<DeviceBuffer>,
    pub v_input_norm: Option<DeviceBuffer>,
    pub mlp_norm: DeviceBuffer,
    pub q_all_pack: LinearWeight,
    pub q_only_pack_rows: usize,
    pub kv_pack_rows: usize,
    pub full_pack_rows: usize,
    pub wk_row_offset: usize,
    pub wv_row_offset: usize,
    pub wo: LinearWeight,
    pub q_clip_scale: DeviceBuffer,
    pub rel_clip_scale: DeviceBuffer,
    pub rel_proj: DeviceBuffer,
    pub rel_extent: usize,
    pub k_sconv_w: DeviceBuffer,
    pub v_sconv_w: DeviceBuffer,
    pub attn_sconv_w: DeviceBuffer,
    pub mlp_sconv_w: DeviceBuffer,
    pub controllers: Option<[DevController; 4]>,
    pub gate_w: DeviceBuffer,
    pub gate_b: Option<DeviceBuffer>,
    pub experts: DevExperts,
}

#[allow(clippy::too_many_arguments)]
pub fn launch_bf16_linear_ex(
    kernels: &Kernels,
    stream: &Stream,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
    mode: i32,
    softcap: f32,
    unpadded_n: i32,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let mut ga = Ink2W8A16GemmArgs {
        x_bf16: x_ptr,
        w_codes: w_ptr,
        w_scales: 0,
        out: out_ptr,
        scratch: 0,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        mode,
        softcap,
        _pad: unpadded_n,
    };
    let (kname, grid, use_pdl) = if m <= 16 && k.is_multiple_of(64) {
        ("ink2_bf16_gemm_m16", [(n as u32).div_ceil(16), 1, 1], true)
    } else if m == 1 {
        ("ink2_bf16_gemv_m1", [(n as u32).div_ceil(4), 1, 1], true)
    } else if m <= 16 {
        ("ink2_bf16_gemm_m16", [(n as u32).div_ceil(16), 1, 1], true)
    } else {
        ("ink2_bf16_tc_gemm_64x64", [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1], false)
    };
    let mut lcfg = LaunchConfig::new(grid, [128, 1, 1], stream);
    lcfg.pdl = use_pdl && !crate::runner::env_flag("INK_NO_PDL");
    unsafe { kernels.launch(kname, &lcfg, &mut ga) }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_bf16_linear(
    kernels: &Kernels,
    stream: &Stream,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    launch_bf16_linear_ex(kernels, stream, x_ptr, w_ptr, out_ptr, m, n, k, 0, 0.0, 0)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_bf16_linear_f32(
    kernels: &Kernels,
    stream: &Stream,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    launch_bf16_linear_ex(kernels, stream, x_ptr, w_ptr, out_ptr, m, n, k, 1, 0.0, 0)
}

pub enum LinearWeight {
    Bf16(DeviceBuffer),
    Fp8 {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
    Mxfp8 {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
}

#[derive(Clone, Copy)]
pub enum LinearWeightRef<'a> {
    Bf16 {
        ptr: u64,
        _lt: std::marker::PhantomData<&'a ()>,
    },
    Fp8 {
        codes_ptr: u64,
        scales_ptr: u64,
        _lt: std::marker::PhantomData<&'a ()>,
    },
    Mxfp8 {
        codes_ptr: u64,
        scales_ptr: u64,
        _lt: std::marker::PhantomData<&'a ()>,
    },
}

impl<'a> LinearWeightRef<'a> {
    #[inline]
    pub fn rows_gemm_seg_step(
        &self,
        x_ptr: u64,
        out_ptr: u64,
        n: usize,
        prev_tile_end: i32,
        tile_rows: i32,
        evict_first: bool,
    ) -> Ink2RowsGemmSeg {
        let tiles = (n as i32 + tile_rows - 1) / tile_rows;
        let ev = if evict_first { 4 } else { 0 };
        match *self {
            Self::Bf16 { ptr, .. } => Ink2RowsGemmSeg {
                w_codes: ptr,
                w_scales: 0,
                x_bf16: x_ptr,
                out: out_ptr,
                n: n as i32,
                tile_end: prev_tile_end + tiles,
                flags: 2 | ev,
                _pad: 0,
            },
            Self::Fp8 { codes_ptr, scales_ptr, .. } => Ink2RowsGemmSeg {
                w_codes: codes_ptr,
                w_scales: scales_ptr,
                x_bf16: x_ptr,
                out: out_ptr,
                n: n as i32,
                tile_end: prev_tile_end + tiles,
                flags: ev,
                _pad: 0,
            },
            Self::Mxfp8 { codes_ptr, scales_ptr, .. } => Ink2RowsGemmSeg {
                w_codes: codes_ptr,
                w_scales: scales_ptr,
                x_bf16: x_ptr,
                out: out_ptr,
                n: n as i32,
                tile_end: prev_tile_end + tiles,
                flags: 1 | ev,
                _pad: 0,
            },
        }
    }

    #[inline]
    pub fn rows_gemm_seg(
        &self,
        x_ptr: u64,
        out_ptr: u64,
        n: usize,
        prev_tile_end: i32,
        evict_first: bool,
    ) -> Ink2RowsGemmSeg {
        self.rows_gemm_seg_step(x_ptr, out_ptr, n, prev_tile_end, 16, evict_first)
    }

    #[inline]
    pub fn rows_gemm_splits(total_n: usize, k: usize, all_bf16: bool) -> u32 {
        if total_n > 65_536 {
            let stages = if all_bf16 { k / 128 } else { k / 256 };
            return if stages <= 1 { 1 } else { 2 };
        }
        let stages = k / 128;
        if stages >= 8 && stages.is_multiple_of(8) {
            8
        } else if stages >= 6 && stages.is_multiple_of(6) {
            6
        } else if stages >= 4 && stages.is_multiple_of(4) {
            4
        } else if stages >= 3 && stages.is_multiple_of(3) {
            3
        } else {
            stages.clamp(1, 8) as u32
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rows_gemm_segments(
        segs: &[Ink2RowsGemmSeg],
        kernels: &Kernels,
        stream: &Stream,
        m: usize,
        k: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: i32,
        argmax_idxs: u64,
    ) -> Result<()> {
        if m == 0 || segs.is_empty() || segs.len() > 3 {
            return Ok(());
        }
        let total_tiles = segs.last().unwrap().tile_end;
        if total_tiles <= 0 {
            return Ok(());
        }
        let total_n: usize = segs.iter().map(|s| s.n.max(0) as usize).sum();
        let any_bf16 = segs.iter().any(|s| (s.flags & 2) != 0);
        let aligned_128 = segs
            .iter()
            .all(|s| (s.w_codes & 15) == 0 && (s.x_bf16 & 15) == 0 && ((s.flags & 1) == 0 || (s.w_scales & 3) == 0));
        let aligned_256 = aligned_128
            && segs.iter().all(|s| (s.flags & 1) == 0 || (s.w_scales & 7) == 0);
        let fast_gemv_m2 = m <= 2
            && mode != 3
            && !any_bf16
            && aligned_128
            && k >= 256
            && (k & 255) == 0
            && k <= 9_216
            && (1_024..=65_536).contains(&total_n)
            && crate::runner::env_flag("INK_GEMV_M2")
            && !crate::runner::env_flag("INK_OLD_ROWS8");
        let fast_nt128 = !fast_gemv_m2
            && mode != 3
            && total_n <= 65_536
            && !any_bf16
            && aligned_128
            && k >= 128
            && (k & 127) == 0
            && !crate::runner::env_flag("INK_OLD_ROWS8");
        let fast_256 = !fast_gemv_m2
            && !fast_nt128
            && !any_bf16
            && aligned_256
            && k >= 256
            && (k & 255) == 0
            && !crate::runner::env_flag("INK_OLD_ROWS8");
        let (kname, grid_x, block_x, smem_bytes) = if fast_gemv_m2 {
            let kn = if m == 1 { "ink2_rows_gemv_m1" } else { "ink2_rows_gemv_m2" };
            (kn, (total_tiles as u32) * 4, 128u32, (m * k * 2) as u32)
        } else if fast_nt128 {
            let sp = Self::rows_gemm_splits(total_n, k, false);
            let kn = match m {
                1..=8 => "ink2_rows_gemm_nt128_1",
                9..=16 => "ink2_rows_gemm_nt128_2",
                17..=24 => "ink2_rows_gemm_nt128_3",
                _ => "ink2_rows_gemm_nt128_4",
            };
            (kn, total_tiles as u32, sp * 32, sp * 6_144)
        } else if fast_256 {
            let stages = k / 256;
            let sp = if stages <= 1 {
                1
            } else if total_n > 65_536 {
                2
            } else if stages >= 4 && stages.is_multiple_of(4) {
                4
            } else if stages >= 3 && stages.is_multiple_of(3) {
                3
            } else {
                stages.clamp(1, 4) as u32
            };
            let kn = match m {
                1..=8 => "ink2_rows_gemm_nt1",
                9..=16 => "ink2_rows_gemm_nt2",
                17..=24 => "ink2_rows_gemm_nt3",
                _ => "ink2_rows_gemm_nt4",
            };
            (kn, total_tiles as u32, sp * 32, sp * 12_288)
        } else {
            ("ink2_rows_gemm_s2", total_tiles as u32, 64, 0)
        };
        let mut args = Ink2RowsGemmArgs {
            seg: [Ink2RowsGemmSeg::default(); 3],
            argmax_idxs,
            seg_count: segs.len() as i32,
            m: m as i32,
            k: k as i32,
            mode,
            softcap,
            unpadded_n,
        };
        for (i, s) in segs.iter().enumerate() {
            args.seg[i] = *s;
        }
        let mut lcfg = LaunchConfig::new([grid_x, 1, 1], [block_x, 1, 1], stream);
        lcfg.smem = smem_bytes;
        lcfg.pdl = !crate::runner::env_flag("INK_NO_PDL");
        unsafe { kernels.launch(kname, &lcfg, &mut args) }
    }

    /// Fused `m <= 16` LM-head GEMM + per-tile argmax (`mode == 3`) + `ink2_vocab_argmax_stage2`,
    /// avoiding the 6.4 MB global logits write + read on greedy decode & speculative verification!
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn launch_greedy_argmax_with_margin(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        scratch_vals_and_idxs_ptr: u64,
        out_tok_ptr: u64,
        draft_toks_ptr: u64,
        spec_margin: f32,
        m: usize,
        vocab_size: usize,
        k: usize,
        softcap: f32,
        unpadded_vocab: usize,
    ) -> Result<()> {
        if m == 0 || vocab_size == 0 {
            return Ok(());
        }
        let num_tiles = vocab_size.div_ceil(16);
        let vals_bytes = ((m * num_tiles * 4) + 255) & !255;
        let part_vals = scratch_vals_and_idxs_ptr;
        let part_idxs = scratch_vals_and_idxs_ptr + vals_bytes as u64;
        let seg = self.rows_gemm_seg_step(x_ptr, part_vals, vocab_size, 0, 16, true);
        Self::launch_rows_gemm_segments(
            &[seg],
            kernels,
            stream,
            m,
            k,
            3,
            softcap,
            unpadded_vocab as i32,
            part_idxs,
        )?;
        let (m_logits, m_wcodes, m_anchor, m_wscales, m_packed) =
            if spec_margin > 0.0 && draft_toks_ptr != 0 && m > 1 {
                if let LinearWeightRef::Fp8 { codes_ptr, scales_ptr, .. } = *self {
                    let packed = (u64::from(spec_margin.to_bits()) << 32) | u64::from(softcap.to_bits());
                    (x_ptr, codes_ptr, draft_toks_ptr, scales_ptr, packed)
                } else {
                    (0, 0, 0, 0, 0)
                }
            } else {
                (0, 0, 0, 0, 0)
            };
        let mut r2 = Ink2VocabRedArgs {
            logits: m_logits,
            draft_logits: m_wcodes,
            anchor_tok: m_anchor,
            part_vals,
            part_idxs,
            out_tok: out_tok_ptr,
            temp_ptr: m_wscales,
            rng_ptr: m_packed,
            rows: m as i32,
            vocab_size: k as i32,
            unpadded_vocab: unpadded_vocab as i32,
            num_parts: num_tiles as i32,
        };
        let mut lcfg = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], stream);
        lcfg.pdl = !crate::runner::env_flag("INK_NO_PDL");
        unsafe { kernels.launch("ink2_vocab_argmax_stage2", &lcfg, &mut r2) }
    }

    pub fn launch_greedy_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        scratch_vals_and_idxs_ptr: u64,
        out_tok_ptr: u64,
        m: usize,
        vocab_size: usize,
        k: usize,
        softcap: f32,
        unpadded_vocab: usize,
    ) -> Result<()> {
        self.launch_greedy_argmax_with_margin(
            kernels,
            stream,
            x_ptr,
            scratch_vals_and_idxs_ptr,
            out_tok_ptr,
            0,
            0.0,
            m,
            vocab_size,
            k,
            softcap,
            unpadded_vocab,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_w8a16(
        codes_ptr: u64,
        scales_ptr: u64,
        is_mxfp8: bool,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: i32,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let verify_row_inv = (mode & 64) != 0;
        let base_mode = mode & 15;
        let w_flag = if is_mxfp8 { 16 } else { 0 };

        // 1a. Pre-Blackwell (`!has_nvfp4_hw()`, e.g. sm_86 RTX 3090 / sm_89 RTX 4090): direct
        //     `W8(E4M3/MXFP8) x A16(BF16)` `128x128x64` `HMMA.16816.F32.BF16` — avoids software-emulated
        //     `QMMA.SF.16832` (`#if LF_ARCH >= 1200`), skips `ink2_mxfp8_quant_x`, and enables Split-K!
        if !kernels.sm.has_nvfp4_hw()
            && m > 16
            && (k >= 1024 || n >= 2048)
            && k.is_multiple_of(64)
            && (codes_ptr & 15) == 0
            && (x_ptr & 15) == 0
            && (!is_mxfp8 || (scales_ptr & 1) == 0)
            && !crate::runner::env_flag("INK_NO_W8A16_HMMA")
        {
            let m_tiles = (m as u32).div_ceil(128).max(1);
            let n_tiles = (n as u32).div_ceil(128).max(1);
            let k_steps = (k / 64) as u32;
            let mut split_k = 1u32;
            let mut split_ptr = 0u64;
            if let Some((ptr, cap)) = split_scratch.filter(|_| !crate::runner::env_flag("INK_NO_SPLITK")) {
                if m <= 64 && k_steps >= 2 {
                    let base_ctas = m_tiles.saturating_mul(n_tiles).max(1);
                    let target = (kernels.sm_count as u32).max(32);
                    let want = target.div_ceil(base_ctas).clamp(2, 16);
                    let plane_bytes = m.saturating_mul(n).saturating_mul(4).max(1);
                    let max_by_cap = (cap / plane_bytes) as u32;
                    let split = want.min(k_steps).min(max_by_cap);
                    if split >= 2 {
                        split_k = split;
                        split_ptr = ptr;
                    }
                }
            }
            if split_k > 1 {
                let mut tc = Ink2Fp8TcGemmArgs {
                    x_q: x_ptr,
                    x_scale: 0,
                    w_codes: codes_ptr,
                    w_scales: scales_ptr,
                    out: split_ptr,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    mode: base_mode | w_flag,
                    softcap,
                    unpadded_n,
                };
                let grid = [m_tiles, n_tiles, split_k];
                let mut lcfg = LaunchConfig::new(grid, [256, 1, 1], stream);
                lcfg.pdl = false;
                unsafe { kernels.launch("ink2_w8a16_hmma_bf16_128x128", &lcfg, &mut tc)? };
                let total = m.saturating_mul(n).max(1) as u32;
                let rgrid = [total.div_ceil(256).clamp(1, 512), 1, 1];
                let mut ra = Ink2W8A16GemmArgs {
                    x_bf16: 0,
                    w_codes: split_ptr,
                    w_scales: 0,
                    out: out_ptr,
                    scratch: split_k as u64,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    mode: base_mode,
                    softcap,
                    _pad: unpadded_n,
                };
                let mut rcfg = LaunchConfig::new(rgrid, [256, 1, 1], stream);
                rcfg.pdl = false;
                return unsafe { kernels.launch("ink2_w8a16_hmma_bf16_splitk_reduce", &rcfg, &mut ra) };
            }
            let mut tc = Ink2Fp8TcGemmArgs {
                x_q: x_ptr,
                x_scale: 0,
                w_codes: codes_ptr,
                w_scales: scales_ptr,
                out: out_ptr,
                m: m as i32,
                n: n as i32,
                k: k as i32,
                mode: base_mode | w_flag,
                softcap,
                unpadded_n,
            };
            let grid = [m_tiles, n_tiles, 1];
            return unsafe {
                kernels.launch("ink2_w8a16_hmma_bf16_128x128", &LaunchConfig::new(grid, [256, 1, 1], stream), &mut tc)
            };
        }

        // 1b. Prefill (`M > 16`) SM120 `QMMA.SF.16832` 128x128 Tensor-Core GEMM
        if m > 16 && k.is_multiple_of(64) && (codes_ptr & 15) == 0 {
            if let Some((xq_ptr, xs_ptr)) = mxfp8_scratch.filter(|&(xq, xs)| (xq & 15) == 0 && (xs & 1) == 0 && (!is_mxfp8 || (scales_ptr & 1) == 0)) {
                let mut qx = Ink2MoeMxfp8Args {
                    x: x_ptr,
                    x_q: xq_ptr,
                    x_scale: xs_ptr,
                    tokens: m as i32,
                    hidden: k as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], stream), &mut qx)?;
                }
                let mut tc = Ink2Fp8TcGemmArgs {
                    x_q: xq_ptr,
                    x_scale: xs_ptr,
                    w_codes: codes_ptr,
                    w_scales: scales_ptr,
                    out: out_ptr,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    mode: base_mode | w_flag,
                    softcap,
                    unpadded_n,
                };
                let ctas_128 = (n as u32).div_ceil(128) * (m as u32).div_ceil(128);
                if ctas_128 < 128 && !crate::runner::env_flag("INK_NO_TC64") {
                    let grid = [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1];
                    return unsafe { kernels.launch("ink2_fp8_tc_gemm_64x64", &LaunchConfig::new(grid, [128, 1, 1], stream), &mut tc) };
                }
                let grid = [(n as u32).div_ceil(128), (m as u32).div_ceil(128), 1];
                return unsafe { kernels.launch("ink2_fp8_tc_gemm_128x128", &LaunchConfig::new(grid, [256, 1, 1], stream), &mut tc) };
            }
        }

        // 2. Small-M (`1..=16`) single-launch warp-ring `ink2_rows_gemm` (zero `splitk_reduce` launch,
        //    pre-`pdl_wait` weight ring prime, and `L2::evict_first` on large vocab matrices!)
        let _ = verify_row_inv;
        let use_pdl_env = !crate::runner::env_flag("INK_NO_PDL");
        if m <= 24
            && k >= 128
            && (k & 127) == 0
            && (codes_ptr & 15) == 0
            && (x_ptr & 15) == 0
        {
            let seg = Ink2RowsGemmSeg {
                w_codes: codes_ptr,
                w_scales: scales_ptr,
                x_bf16: x_ptr,
                out: out_ptr,
                n: n as i32,
                tile_end: (n as i32 + 15) / 16,
                flags: (if is_mxfp8 { 1 } else { 0 }) | (if n > 16384 { 4 } else { 0 }),
                _pad: 0,
            };
            return Self::launch_rows_gemm_segments(
                &[seg],
                kernels,
                stream,
                m,
                k,
                base_mode,
                softcap,
                unpadded_n,
                0,
            );
        }

        let mut ga = Ink2W8A16GemmArgs {
            x_bf16: x_ptr,
            w_codes: codes_ptr,
            w_scales: scales_ptr,
            out: out_ptr,
            scratch: 0,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            mode: base_mode | w_flag,
            softcap,
            _pad: unpadded_n,
        };
        let (kname, grid, use_pdl) = if m <= 16 && (!is_mxfp8 || k.is_multiple_of(32)) {
            ("ink2_w8a16_gemm_m16", [(n as u32).div_ceil(16), 1, 1], true)
        } else {
            ("ink2_w8a16_gemm_m64", [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1], false)
        };
        let mut lcfg = LaunchConfig::new(grid, [128, 1, 1], stream);
        lcfg.pdl = use_pdl && use_pdl_env;
        unsafe { kernels.launch(kname, &lcfg, &mut ga) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(&self, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.gemm_bf16_ex(kernels, stream, x_ptr, out_ptr, m, n, k, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        self.gemm_bf16_ex_split(kernels, stream, x_ptr, out_ptr, m, n, k, mxfp8_scratch, None)
    }

    /// `gemm_bf16_ex` with an explicit split-K scratch buffer (`ptr`, byte capacity) for small-M prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ex_split(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        self.gemm_bf16_mode(kernels, stream, x_ptr, out_ptr, m, n, k, 0, mxfp8_scratch, split_scratch)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_verify(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        self.gemm_bf16_verify_split(kernels, stream, x_ptr, out_ptr, m, n, k, mxfp8_scratch, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_verify_split(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        self.gemm_bf16_mode(kernels, stream, x_ptr, out_ptr, m, n, k, 64, mxfp8_scratch, split_scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_mode(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        match *self {
            Self::Bf16 { ptr, .. } => {
                if (mode & 64) != 0 && m == 1 {
                    // Row-invariant verify(m=1) on BF16 uses ink2_bf16_gemm_m16 so m=1..8 share identical HMMA sums!
                    let mut ga = Ink2W8A16GemmArgs {
                        x_bf16: x_ptr,
                        w_codes: ptr,
                        w_scales: 0,
                        out: out_ptr,
                        scratch: 0,
                        m: 1,
                        n: n as i32,
                        k: k as i32,
                        mode: 0,
                        softcap: 0.0,
                        _pad: 0,
                    };
                    let mut lcfg = LaunchConfig::new([(n as u32).div_ceil(16), 1, 1], [128, 1, 1], stream);
                    lcfg.pdl = !crate::runner::env_flag("INK_NO_PDL");
                    unsafe { kernels.launch("ink2_bf16_gemm_m16", &lcfg, &mut ga) }
                } else {
                    launch_bf16_linear(kernels, stream, x_ptr, ptr, out_ptr, m, n, k)
                }
            }
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, false, kernels, stream, x_ptr, out_ptr, m, n, k, mode, 0.0, 0, mxfp8_scratch, split_scratch)
            }
            Self::Mxfp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, true, kernels, stream, x_ptr, out_ptr, m, n, k, mode, 0.0, 0, mxfp8_scratch, split_scratch)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(&self, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.gemm_f32_ex(kernels, stream, x_ptr, out_ptr, m, n, k, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        match *self {
            Self::Bf16 { ptr, .. } => launch_bf16_linear_f32(kernels, stream, x_ptr, ptr, out_ptr, m, n, k),
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, false, kernels, stream, x_ptr, out_ptr, m, n, k, 1, 0.0, 0, mxfp8_scratch, None)
            }
            Self::Mxfp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, true, kernels, stream, x_ptr, out_ptr, m, n, k, 1, 0.0, 0, mxfp8_scratch, None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_splitk_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        split_k: u32,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<bool> {
        if split_k <= 1 || m <= 16 || (k & 63) != 0 {
            return Ok(false);
        }
        let Some((xq_ptr, xs_ptr)) = mxfp8_scratch else {
            return Ok(false);
        };
        let (codes_ptr, scales_ptr, w_flag) = match *self {
            Self::Fp8 { codes_ptr, scales_ptr, .. } => (codes_ptr, scales_ptr, 0i32),
            Self::Mxfp8 { codes_ptr, scales_ptr, .. } => (codes_ptr, scales_ptr, 16i32),
            Self::Bf16 { .. } => return Ok(false),
        };
        let mut qx = Ink2MoeMxfp8Args {
            x: x_ptr,
            x_q: xq_ptr,
            x_scale: xs_ptr,
            tokens: m as i32,
            hidden: k as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], stream), &mut qx)?;
        }
        let mut tc = Ink2Fp8TcGemmArgs {
            x_q: xq_ptr,
            x_scale: xs_ptr,
            w_codes: codes_ptr,
            w_scales: scales_ptr,
            out: out_ptr,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            mode: 1 | w_flag,
            softcap: 0.0,
            unpadded_n: 0,
        };
        let grid = [(n as u32).div_ceil(64), (m as u32).div_ceil(64), split_k];
        unsafe { kernels.launch("ink2_fp8_tc_gemm_64x64", &LaunchConfig::new(grid, [128, 1, 1], stream), &mut tc)? };
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<bool> {
        self.gemm_softcap_f32_ex(kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<bool> {
        self.gemm_softcap_f32_ex_split(kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n, mxfp8_scratch, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32_ex_split(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        self.gemm_softcap_f32_mode(kernels, stream, x_ptr, out_ptr, m, n, k, 2, softcap, unpadded_n, mxfp8_scratch, split_scratch)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32_verify(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<bool> {
        self.gemm_softcap_f32_verify_split(kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n, mxfp8_scratch, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32_verify_split(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        self.gemm_softcap_f32_mode(kernels, stream, x_ptr, out_ptr, m, n, k, 2 | 64, softcap, unpadded_n, mxfp8_scratch, split_scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_softcap_f32_mode(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
        split_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        match *self {
            Self::Bf16 { ptr, .. } => {
                if (mode & 64) != 0 && m <= 16 {
                    let mut ga = Ink2W8A16GemmArgs {
                        x_bf16: x_ptr,
                        w_codes: ptr,
                        w_scales: 0,
                        out: out_ptr,
                        scratch: 0,
                        m: m as i32,
                        n: n as i32,
                        k: k as i32,
                        mode: 2,
                        softcap,
                        _pad: unpadded_n as i32,
                    };
                    let mut lcfg = LaunchConfig::new([(n as u32).div_ceil(16), 1, 1], [128, 1, 1], stream);
                    lcfg.pdl = !crate::runner::env_flag("INK_NO_PDL");
                    unsafe {
                        kernels.launch("ink2_bf16_gemm_m16", &lcfg, &mut ga)?;
                    }
                } else {
                    launch_bf16_linear_ex(kernels, stream, x_ptr, ptr, out_ptr, m, n, k, 2, softcap, unpadded_n as i32)?;
                }
                Ok(true)
            }
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, false, kernels, stream, x_ptr, out_ptr, m, n, k, mode, softcap, unpadded_n as i32, mxfp8_scratch, split_scratch)?;
                Ok(true)
            }
            Self::Mxfp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, true, kernels, stream, x_ptr, out_ptr, m, n, k, mode, softcap, unpadded_n as i32, mxfp8_scratch, split_scratch)?;
                Ok(true)
            }
        }
    }
}

impl LinearWeight {
    pub fn as_ref(&self) -> LinearWeightRef<'_> {
        self.slice_rows(0, 0)
    }

    pub fn slice_rows(&self, row0: usize, cols: usize) -> LinearWeightRef<'_> {
        match self {
            Self::Bf16(w) => LinearWeightRef::Bf16 {
                ptr: w.ptr() + (row0 * cols * 2) as u64,
                _lt: std::marker::PhantomData,
            },
            Self::Fp8 { codes, scales } => LinearWeightRef::Fp8 {
                codes_ptr: codes.ptr() + (row0 * cols) as u64,
                scales_ptr: scales.ptr() + (row0 * 4) as u64,
                _lt: std::marker::PhantomData,
            },
            Self::Mxfp8 { codes, scales } => LinearWeightRef::Mxfp8 {
                codes_ptr: codes.ptr() + (row0 * cols) as u64,
                scales_ptr: scales.ptr() + (row0 * (cols / 32)) as u64,
                _lt: std::marker::PhantomData,
            },
        }
    }

    pub fn quantize_ref_bf16(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        ctx.bind()?;
        let codes = DeviceBuffer::alloc(ctx, (rows * cols).max(16))?;
        let scales = DeviceBuffer::alloc(ctx, (rows * 4).max(16))?;
        let mut qa = Ink2Fp8QuantArgs {
            src_bf16: bf16.ptr(),
            dst_codes: codes.ptr(),
            dst_scales: scales.ptr(),
            rows: rows as i32,
            cols: cols as i32,
        };
        let lcfg = LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], stream);
        unsafe { kernels.launch("ink2_quant_bf16_to_e4m3_rowwise", &lcfg, &mut qa)? };
        stream.synchronize()?;
        Ok(Self::Fp8 { codes, scales })
    }

    pub fn quantize_from_bf16(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let out = Self::quantize_ref_bf16(ctx, stream, kernels, &bf16, rows, cols)?;
        drop(bf16);
        Ok(out)
    }

    pub fn quantize_mxfp8_from_bf16(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if !cols.is_multiple_of(32) {
            return Self::quantize_from_bf16(ctx, stream, kernels, bf16, rows, cols);
        }
        ctx.bind()?;
        let codes = DeviceBuffer::alloc(ctx, (rows * cols).max(16))?;
        let scales = DeviceBuffer::alloc(ctx, (rows * (cols / 32)).max(16))?;
        let mut qa = Ink2MoeMxfp8Args {
            x: bf16.ptr(),
            w13: codes.ptr(),
            w13_scale: scales.ptr(),
            tokens: rows as i32,
            hidden: cols as i32,
            ..Default::default()
        };
        let lcfg = LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], stream);
        unsafe { kernels.launch("ink2_mxfp8_quant_w", &lcfg, &mut qa)? };
        stream.synchronize()?;
        drop(bf16);
        Ok(Self::Mxfp8 { codes, scales })
    }

    pub fn fp8_ptrs(&self) -> Option<(u64, u64)> {
        match self {
            Self::Fp8 { codes, scales } => Some((codes.ptr(), scales.ptr())),
            _ => None,
        }
    }

    pub fn main_ptr_and_bytes(&self) -> (u64, u32) {
        match self {
            Self::Bf16(b) => (b.ptr(), b.len().min(u32::MAX as usize) as u32),
            Self::Fp8 { codes, .. } | Self::Mxfp8 { codes, .. } => {
                (codes.ptr(), codes.len().min(u32::MAX as usize) as u32)
            }
        }
    }

    pub fn from_bf16_maybe_fp8(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
        enable_fp8: bool,
    ) -> Result<Self> {
        if enable_fp8 {
            Self::quantize_from_bf16(ctx, stream, kernels, bf16, rows, cols)
        } else {
            Ok(Self::Bf16(bf16))
        }
    }

    pub fn from_bf16_maybe_mxfp8(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
        enable_mxfp8: bool,
    ) -> Result<Self> {
        if enable_mxfp8 {
            Self::quantize_mxfp8_from_bf16(ctx, stream, kernels, bf16, rows, cols)
        } else {
            Ok(Self::Bf16(bf16))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(&self, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.as_ref().gemm_bf16(kernels, stream, x_ptr, out_ptr, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(&self, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.as_ref().gemm_f32(kernels, stream, x_ptr, out_ptr, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<bool> {
        self.as_ref().gemm_softcap_f32(kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n)
    }
}

pub struct InklingWeights {
    pub embed_w: MemBuffer,
    pub embed_norm_w: DeviceBuffer,
    pub norm_w: DeviceBuffer,
    pub unembed_w: LinearWeight,
    pub attn_queries_scaled: Vec<DeviceBuffer>,
    pub mlp_queries_scaled: Vec<DeviceBuffer>,
    pub output_query_scaled: DeviceBuffer,
    pub loop_attn_kv_queries: Vec<DeviceBuffer>,
    pub loop_mlp_queries: Vec<DeviceBuffer>,
    pub loop_pass_all_queries: Option<DeviceBuffer>,
    pub layers: Vec<DevLayerWeights>,
}

fn slice_rows_bytes<'a>(src: &'a [u8], row0: usize, n_rows: usize, row_bytes: usize) -> &'a [u8] {
    &src[row0 * row_bytes..(row0 + n_rows) * row_bytes]
}

fn slice_cols_bytes(src: &[u8], rows: usize, full_row_bytes: usize, col_byte0: usize, col_bytes: usize) -> Vec<u8> {
    if col_byte0 == 0 && col_bytes == full_row_bytes {
        return src[..rows * full_row_bytes].to_vec();
    }
    let mut out = Vec::with_capacity(rows * col_bytes);
    for r in 0..rows {
        let base = r * full_row_bytes + col_byte0;
        out.extend_from_slice(&src[base..base + col_bytes]);
    }
    out
}

fn slice_moe_w13_interleaved_bytes(
    src: &[u8],
    n_experts: usize,
    full_inter: usize,
    inter0: usize,
    local_inter: usize,
    row_bytes: usize,
) -> Vec<u8> {
    if inter0 == 0 && local_inter == full_inter {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(n_experts * 2 * local_inter * row_bytes);
    for exp in 0..n_experts {
        let exp_base = exp * 2 * full_inter;
        out.extend_from_slice(slice_rows_bytes(src, exp_base + 2 * inter0, 2 * local_inter, row_bytes));
    }
    out
}

impl InklingWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        st: &Safetensors,
        cfg: &Inkling2Config,
        quant: Option<&Inkling2QuantConfig>,
        fp8_dense_in: bool,
        mxfp8_wo: bool,
    ) -> Result<Self> {
        Self::load_sharded(ctx, stream, kernels, st, cfg, quant, fp8_dense_in, mxfp8_wo, None, 0, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_sharded(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        st: &Safetensors,
        full_cfg: &Inkling2Config,
        quant: Option<&Inkling2QuantConfig>,
        fp8_dense_in: bool,
        mxfp8_wo: bool,
        shared_embed: Option<&MemBuffer>,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        anyhow::ensure!(matches!(tp_size, 1 | 2 | 4), "unsupported tp_size {tp_size}");
        anyhow::ensure!(tp_rank < tp_size, "tp_rank {tp_rank} >= tp_size {tp_size}");
        let local_cfg = full_cfg.sharded_rank(tp_size, tp_rank)?;
        let ft = &full_cfg.text;
        let t = &local_cfg.text;
        let h = t.hidden_size;
        let hd = t.head_dim;
        let full_q_dim = ft.num_attention_heads * hd;
        let full_kv_dim = ft.num_key_value_heads * hd;
        let full_r_dim = ft.num_attention_heads * ft.d_rel;
        let q_dim = t.num_attention_heads * hd;
        let kv_dim = t.num_key_value_heads * hd;
        let r_dim = t.num_attention_heads * t.d_rel;
        let qh0 = tp_rank * t.num_attention_heads;
        let kvh0 = tp_rank * t.num_key_value_heads;
        let full_inter = ft.intermediate_size;
        let (inter0, inter) = crate::config::Inkling2Config::ink_inter_split(full_inter, tp_rank, tp_size)?;
        debug_assert_eq!(inter, t.intermediate_size);
        let sc = t.sconv_kernel_size;
        let inv_sqrt_h = (h as f32).sqrt().recip();

        let unembed_name = if st.has("model.llm.unembed.weight") { "model.llm.unembed.weight" } else { "lm_head.weight" };
        let raw_emb = st.get("model.llm.embed.weight", Dtype::Bf16, &[t.vocab_size, h])?;
        let embed_w = match shared_embed {
            Some(existing) => existing.share_for_context(ctx, raw_emb)?,
            None => MemBuffer::upload_host_mapped_or_device(ctx, raw_emb)?,
        };
        let embed_norm_w = upload_bytes(ctx, st.get("model.llm.embed_norm.weight", Dtype::Bf16, &[h])?)?;
        let norm_w = upload_bytes(ctx, st.get("model.llm.norm.weight", Dtype::Bf16, &[h])?)?;
        let unembed_w = LinearWeight::Bf16(upload_bytes(ctx, st.get(unembed_name, Dtype::Bf16, &[t.vocab_size, h])?)?);

        let mut attn_queries_scaled = Vec::with_capacity(t.num_hidden_layers - 1);
        for l in 1..t.num_hidden_layers {
            let shape: &[usize] = if t.is_local_layer(l) { &[h] } else { &[3, h] };
            let raw = read_f32_vec(st, &format!("model.llm.attn_res.attn_queries.{}", l - 1), shape)?;
            let scaled: Vec<f32> = raw.into_iter().map(|v| v * inv_sqrt_h).collect();
            attn_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let mut mlp_queries_scaled = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let raw = read_f32_vec(st, &format!("model.llm.attn_res.mlp_queries.{l}"), &[h])?;
            let scaled: Vec<f32> = raw.into_iter().map(|v| v * inv_sqrt_h).collect();
            mlp_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let out_q: Vec<f32> = read_f32_vec(st, "model.llm.attn_res.output_query", &[h])?
            .into_iter()
            .map(|v| v * inv_sqrt_h)
            .collect();
        let output_query_scaled = upload_f32s(ctx, &out_q)?;

        let mut loop_attn_kv_queries = Vec::new();
        let mut loop_mlp_queries = Vec::new();
        let mut loop_pass_all_queries = None;
        if let Some(lc) = &t.loop_config {
            let core = lc.core_end - lc.core_start;
            let q = read_f32_vec(st, "model.llm.middle_cycle_cross_pass_queries", &[2 * core, h])?;
            let kvq = read_f32_vec(st, "model.llm.middle_cycle_cross_pass_kv_queries", &[2 * core, h])?;
            let mut all_pass_q = Vec::with_capacity(4 * core * h);
            for c in 0..core {
                let mut q3 = Vec::with_capacity(3 * h);
                q3.extend(q[(2 * c) * h..(2 * c + 1) * h].iter().map(|&v| v * inv_sqrt_h));
                q3.extend(kvq[(2 * c) * h..(2 * c + 1) * h].iter().map(|&v| v * inv_sqrt_h));
                q3.extend(kvq[(2 * c + 1) * h..(2 * c + 2) * h].iter().map(|&v| v * inv_sqrt_h));
                all_pass_q.extend_from_slice(&q3);
                loop_attn_kv_queries.push(upload_f32s(ctx, &q3)?);

                let q1: Vec<f32> = q[(2 * c + 1) * h..(2 * c + 2) * h].iter().map(|&v| v * inv_sqrt_h).collect();
                all_pass_q.extend_from_slice(&q1);
                loop_mlp_queries.push(upload_f32s(ctx, &q1)?);
            }
            loop_pass_all_queries = Some(upload_f32s(ctx, &all_pass_q)?);
        }

        let repack_staging = DeviceBuffer::alloc(ctx, (t.n_routed_experts * 2 * inter * h).max(16))?;
        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let is_local = t.is_local_layer(l);
            let full_dyn_cols = ft.num_key_value_heads * sc;
            let dyn_cols = t.num_key_value_heads * sc;
            let (attn_norm, q_input_norm, k_input_norm, v_input_norm, k_sconv_w, k_sconv_proj_b, v_sconv_w, v_sconv_proj_b) =
                if is_local {
                    let kw_full = st.get(&format!("{p}.attn.k_sconv.weight"), Dtype::Bf16, &[full_kv_dim, 1, sc])?;
                    let vw_full = st.get(&format!("{p}.attn.v_sconv.weight"), Dtype::Bf16, &[full_kv_dim, 1, sc])?;
                    (
                        Some(upload_bytes(ctx, st.get(&format!("{p}.attn_norm.weight"), Dtype::Bf16, &[h])?)?),
                        None,
                        None,
                        None,
                        upload_bytes(ctx, slice_rows_bytes(kw_full, kvh0 * hd, kv_dim, sc * 2))?,
                        None,
                        upload_bytes(ctx, slice_rows_bytes(vw_full, kvh0 * hd, kv_dim, sc * 2))?,
                        None,
                    )
                } else {
                    let kw_full = st.get(&format!("{p}.attn.k_sconv.static_w"), Dtype::Bf16, &[sc, full_kv_dim])?;
                    let vw_full = st.get(&format!("{p}.attn.v_sconv.static_w"), Dtype::Bf16, &[sc, full_kv_dim])?;
                    let kp_full = st.get(&format!("{p}.attn.k_sconv.weight_proj"), Dtype::Bf16, &[full_dyn_cols, h])?;
                    let vp_full = st.get(&format!("{p}.attn.v_sconv.weight_proj"), Dtype::Bf16, &[full_dyn_cols, h])?;
                    (
                        None,
                        Some(upload_bytes(ctx, st.get(&format!("{p}.q_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        Some(upload_bytes(ctx, st.get(&format!("{p}.k_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        Some(upload_bytes(ctx, st.get(&format!("{p}.v_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        upload_bytes(ctx, &slice_cols_bytes(kw_full, sc, full_kv_dim * 2, kvh0 * hd * 2, kv_dim * 2))?,
                        Some(slice_rows_bytes(kp_full, kvh0 * sc, dyn_cols, h * 2)),
                        upload_bytes(ctx, &slice_cols_bytes(vw_full, sc, full_kv_dim * 2, kvh0 * hd * 2, kv_dim * 2))?,
                        Some(slice_rows_bytes(vp_full, kvh0 * sc, dyn_cols, h * 2)),
                    )
                };

            let wq_b = slice_rows_bytes(st.get(&format!("{p}.attn.wq_du.weight"), Dtype::Bf16, &[full_q_dim, h])?, qh0 * hd, q_dim, h * 2);
            let wk_b = slice_rows_bytes(st.get(&format!("{p}.attn.wk_dv.weight"), Dtype::Bf16, &[full_kv_dim, h])?, kvh0 * hd, kv_dim, h * 2);
            let wv_b = slice_rows_bytes(st.get(&format!("{p}.attn.wv_dv.weight"), Dtype::Bf16, &[full_kv_dim, h])?, kvh0 * hd, kv_dim, h * 2);
            let wr_b = slice_rows_bytes(st.get(&format!("{p}.attn.wr_du.weight"), Dtype::Bf16, &[full_r_dim, h])?, qh0 * t.d_rel, r_dim, h * 2);
            let gate_b = slice_rows_bytes(st.get(&format!("{p}.attn.gate_attn.weight"), Dtype::Bf16, &[full_q_dim, h])?, qh0 * hd, q_dim, h * 2);
            let sink_b = slice_rows_bytes(st.get(&format!("{p}.attn.attn_sink_proj.weight"), Dtype::Bf16, &[ft.num_attention_heads, h])?, qh0, t.num_attention_heads, h * 2);

            let q_only_pack_rows = q_dim + r_dim + q_dim + t.num_attention_heads;
            let kv_pack_rows = if is_local { kv_dim } else { kv_dim + dyn_cols };
            let full_pack_rows = q_only_pack_rows + 2 * kv_pack_rows;
            let mut pack_bytes = Vec::with_capacity(full_pack_rows * h * 2);
            pack_bytes.extend_from_slice(wq_b);
            pack_bytes.extend_from_slice(wr_b);
            pack_bytes.extend_from_slice(gate_b);
            pack_bytes.extend_from_slice(sink_b);
            pack_bytes.extend_from_slice(wk_b);
            if let Some(kp) = k_sconv_proj_b {
                pack_bytes.extend_from_slice(kp);
            }
            pack_bytes.extend_from_slice(wv_b);
            if let Some(vp) = v_sconv_proj_b {
                pack_bytes.extend_from_slice(vp);
            }

            let rel_extent = if is_local { t.sliding_window_size } else { t.rel_extent };
            let controllers = if let Some(lc) = &t.loop_config {
                if t.is_core_layer(l) {
                    let load_c = |m: &str| -> Result<DevController> {
                        let d_bf16 = upload_bytes(ctx, st.get(&format!("{p}.controllers.{m}.down_weight"), Dtype::Bf16, &[lc.gate_rank, 2 * h])?)?;
                        let g_bytes = st.get(&format!("{p}.controllers.{m}.gain_weight"), Dtype::Bf16, &[h, lc.gate_rank])?;
                        let f_bytes = st.get(&format!("{p}.controllers.{m}.forget_weight"), Dtype::Bf16, &[h, lc.gate_rank])?;
                        let mut gf = Vec::with_capacity(g_bytes.len() + f_bytes.len());
                        gf.extend_from_slice(g_bytes);
                        gf.extend_from_slice(f_bytes);
                        let gf_bf16 = upload_bytes(ctx, &gf)?;
                        let quant_ctrl = fp8_dense_in && !crate::runner::env_flag("INK_BF16_CTRL");
                        Ok(DevController {
                            down: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, d_bf16, lc.gate_rank, 2 * h, quant_ctrl)?,
                            gain_forget: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, gf_bf16, 2 * h, lc.gate_rank, quant_ctrl)?,
                            forget_rows: h,
                            rank: lc.gate_rank,
                        })
                    };
                    Some([load_c("attn")?, load_c("k")?, load_c("v")?, load_c("mlp")?])
                } else {
                    None
                }
            } else {
                None
            };

            let e = t.n_routed_experts;
            let prec = quant.map_or(ExpertPrecision::Bf16, |q| q.expert_precision(l));
            let experts = match prec {
                ExpertPrecision::Nvfp4 => {
                    anyhow::ensure!(
                        inter.is_multiple_of(64),
                        "Inkling NVFP4 experts require local intermediate_size divisible by 64 (got {inter} from full {full_inter} at TP={tp_size})"
                    );
                    let w13_full = st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::U8, &[e, 2 * full_inter, h / 2])?;
                    let s13_full = st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::F8E4M3, &[e, 2 * full_inter, h / 16])?;
                    let w2_full = st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::U8, &[e, h, full_inter / 2])?;
                    let s2_full = st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::F8E4M3, &[e, h, full_inter / 16])?;
                    let w13_v = slice_moe_w13_interleaved_bytes(w13_full, e, full_inter, inter0, inter, h / 2);
                    let s13_v = slice_moe_w13_interleaved_bytes(s13_full, e, full_inter, inter0, inter, h / 16);
                    let w2_v = slice_cols_bytes(w2_full, e * h, full_inter / 2, inter0 / 2, inter / 2);
                    let s2_v = slice_cols_bytes(s2_full, e * h, full_inter / 16, inter0 / 16, inter / 16);
                    let can_repack = (2 * inter).is_multiple_of(16)
                        && h.is_multiple_of(64)
                        && inter.is_multiple_of(64);
                    let (w13, w13_scale, w2, w2_scale) = if can_repack {
                        (
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w13_v, e, 2 * inter, h / 2, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &s13_v, e, 2 * inter, h / 16, 4)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w2_v, e, h, inter / 2, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &s2_v, e, h, inter / 16, 4)?,
                        )
                    } else {
                        (upload_bytes(ctx, &w13_v)?, upload_bytes(ctx, &s13_v)?, upload_bytes(ctx, &w2_v)?, upload_bytes(ctx, &s2_v)?)
                    };
                    DevExperts::Nvfp4 {
                        w13,
                        w13_scale,
                        w13_amax: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w13_weight_amax"), Dtype::F32, &[e])?)?,
                        w13_denom: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"), Dtype::F32, &[1])?)?,
                        w2,
                        w2_scale,
                        w2_amax: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w2_weight_amax"), Dtype::F32, &[e])?)?,
                        w2_denom: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"), Dtype::F32, &[1])?)?,
                        repacked: can_repack,
                    }
                }
                ExpertPrecision::Mxfp8 => {
                    anyhow::ensure!(inter.is_multiple_of(32), "MXFP8 local inter {inter} must be divisible by 32");
                    let w13_full = st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::F8E4M3, &[e, 2 * full_inter, h])?;
                    let s13_full = st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::U8, &[e, 2 * full_inter, h / 32])?;
                    let w2_full = st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::F8E4M3, &[e, h, full_inter])?;
                    let s2_full = st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::U8, &[e, h, full_inter / 32])?;
                    let w13_v = slice_moe_w13_interleaved_bytes(w13_full, e, full_inter, inter0, inter, h);
                    let s13_v = slice_moe_w13_interleaved_bytes(s13_full, e, full_inter, inter0, inter, h / 32);
                    let w2_v = slice_cols_bytes(w2_full, e * h, full_inter, inter0, inter);
                    let s2_v = slice_cols_bytes(s2_full, e * h, full_inter / 32, inter0 / 32, inter / 32);
                    let can_repack = (2 * inter).is_multiple_of(16)
                        && h.is_multiple_of(64)
                        && inter.is_multiple_of(64);
                    let (w13, w13_scale, w2, w2_scale) = if can_repack {
                        (
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w13_v, e, 2 * inter, h, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_mxfp8_scales_mma", &s13_v, e, 2 * inter, h / 32, 2)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w2_v, e, h, inter, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_mxfp8_scales_mma", &s2_v, e, h, inter / 32, 2)?,
                        )
                    } else {
                        (upload_bytes(ctx, &w13_v)?, upload_bytes(ctx, &s13_v)?, upload_bytes(ctx, &w2_v)?, upload_bytes(ctx, &s2_v)?)
                    };
                    DevExperts::Mxfp8 {
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        repacked: can_repack,
                    }
                }
                ExpertPrecision::Bf16 => {
                    let w13_full = st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::Bf16, &[e, 2 * full_inter, h])?;
                    let w2_full = st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::Bf16, &[e, h, full_inter])?;
                    DevExperts::Bf16 {
                        w13: upload_bytes(ctx, &slice_moe_w13_interleaved_bytes(w13_full, e, full_inter, inter0, inter, h * 2))?,
                        w2: upload_bytes(ctx, &slice_cols_bytes(w2_full, e * h, full_inter * 2, inter0 * 2, inter * 2))?,
                    }
                }
            };

            let q_pack_bf16 = upload_bytes(ctx, &pack_bytes)?;
            let q_all_pack = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, q_pack_bf16, full_pack_rows, h, fp8_dense_in)?;
            let wo_full = st.get(&format!("{p}.attn.wo_ud.weight"), Dtype::Bf16, &[h, full_q_dim])?;
            let wo_bf16 = upload_bytes(ctx, &slice_cols_bytes(wo_full, h, full_q_dim * 2, qh0 * hd * 2, q_dim * 2))?;
            let wo = LinearWeight::from_bf16_maybe_mxfp8(ctx, stream, kernels, wo_bf16, h, q_dim, mxfp8_wo)?;
            let qc_full = st.get(&format!("{p}.attn.q_l2_clip.scale"), Dtype::Bf16, &[ft.num_attention_heads, hd])?;
            let rc_full = st.get(&format!("{p}.attn.rel_l2_clip.scale"), Dtype::Bf16, &[ft.num_attention_heads, t.d_rel])?;
            layers.push(DevLayerWeights {
                is_local,
                attn_norm,
                q_input_norm,
                k_input_norm,
                v_input_norm,
                mlp_norm: upload_bytes(ctx, st.get(&format!("{p}.mlp_norm.weight"), Dtype::Bf16, &[h])?)?,
                q_all_pack,
                q_only_pack_rows,
                kv_pack_rows,
                full_pack_rows,
                wk_row_offset: q_only_pack_rows,
                wv_row_offset: q_only_pack_rows + kv_pack_rows,
                wo,
                q_clip_scale: upload_bytes(ctx, slice_rows_bytes(qc_full, qh0, t.num_attention_heads, hd * 2))?,
                rel_clip_scale: upload_bytes(ctx, slice_rows_bytes(rc_full, qh0, t.num_attention_heads, t.d_rel * 2))?,
                rel_proj: {
                    let rp_raw = st.get(&format!("{p}.attn.rel_logits_proj.proj"), Dtype::Bf16, &[t.d_rel, rel_extent])?;
                    if t.d_rel == 16 {
                        let mut both = Vec::with_capacity(rp_raw.len() * 2);
                        both.extend_from_slice(rp_raw);
                        for col in 0..rel_extent {
                            for d in 0..16 {
                                let off = (d * rel_extent + col) * 2;
                                both.push(rp_raw[off]);
                                both.push(rp_raw[off + 1]);
                            }
                        }
                        upload_bytes(ctx, &both)?
                    } else {
                        upload_bytes(ctx, rp_raw)?
                    }
                },
                rel_extent,
                k_sconv_w,
                v_sconv_w,
                attn_sconv_w: upload_bytes(ctx, st.get(&format!("{p}.attn_sconv.weight"), Dtype::Bf16, &[h, 1, sc])?)?,
                mlp_sconv_w: upload_bytes(ctx, st.get(&format!("{p}.mlp_sconv.weight"), Dtype::Bf16, &[h, 1, sc])?)?,
                controllers,
                gate_w: upload_bytes(ctx, st.get(&format!("{p}.mlp.gate.weight"), Dtype::Bf16, &[e, h])?)?,
                gate_b: if t.use_gate_bias {
                    Some(upload_bytes(ctx, st.get(&format!("{p}.mlp.gate.bias"), Dtype::F32, &[e])?)?)
                } else {
                    None
                },
                experts,
            });
        }

        stream.synchronize()?;
        drop(repack_staging);
        Ok(Self {
            embed_w,
            embed_norm_w,
            norm_w,
            unembed_w,
            attn_queries_scaled,
            mlp_queries_scaled,
            output_query_scaled,
            loop_attn_kv_queries,
            loop_mlp_queries,
            loop_pass_all_queries,
            layers,
        })
    }

    /// Load `InklingWeights` from an `inkling2_loop` GGUF + faithful `.qsc` sidecar:
    /// - `token_embd.weight` is dequantized once in parallel into `HostMappedBuffer` (`0 MB` VRAM!).
    /// - MoE experts (`ffn_gate_up_exps` + `ffn_down_exps`, `~90%` of model bytes) stay untouched in `.qsc`
    ///   (`IQ4_XS`, `NVFP4` w/ `.scale`, `K-quants`, `Q8_0`, `IQ3_*`) via `DevExperts::Qsc` (`dp4a` + `284 TOPS` `IMMA.16816`).
    /// - Dense attention, loop controllers, and `output.weight` pack into `InklingCuda`'s fused `Fp8`/`Mxfp8`/`Bf16` layouts.
    #[allow(clippy::too_many_arguments)]
    pub fn load_gguf_qsc(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        full_cfg: &Inkling2Config,
        fp8_dense_in: bool,
        mxfp8_wo: bool,
        shared_embed: Option<&MemBuffer>,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        use anyhow::Context as _;
        use half::bf16;
        use quant::{dequant_row, Canonical};

        fn gguf_f32(g: &gguf::Gguf, name: &str) -> Result<Vec<f32>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
            let ne: usize = t.dims.iter().product::<u64>() as usize;
            let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
            let mut out = vec![0.0f32; ne];
            dequant_row(canon, g.tensor_bytes(name)?, &mut out);
            Ok(out)
        }

        fn f32s_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            out
        }

        fn gguf_2d_bf16_padded(g: &gguf::Gguf, name: &str, pad_rows: usize, cols: usize) -> Result<Vec<u8>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
            let src_cols = t.dims[0] as usize;
            let src_rows = t.dims.get(1).copied().unwrap_or(1) as usize;
            if src_cols != cols || src_rows > pad_rows {
                anyhow::bail!("{name}: unexpected dims [{src_cols}, {src_rows}] vs [{cols}, <={pad_rows}]");
            }
            let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let src_row_bytes = (cols / be) * bb;
            let raw = g.tensor_bytes(name)?;
            let mut out = vec![0u8; pad_rows * cols * 2];
            let copy_rows = src_rows.min(pad_rows);
            let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16).max(1);
            let chunk_rows = copy_rows.div_ceil(n_threads).max(1);
            std::thread::scope(|scope| {
                let mut rest = &mut out[..copy_rows * cols * 2];
                for tid in 0..n_threads {
                    let r0 = tid * chunk_rows;
                    if r0 >= copy_rows {
                        break;
                    }
                    let rc = (copy_rows - r0).min(chunk_rows);
                    let (dst_chunk, next_rest) = rest.split_at_mut(rc * cols * 2);
                    rest = next_rest;
                    let src_chunk = &raw[r0 * src_row_bytes..(r0 + rc) * src_row_bytes];
                    scope.spawn(move || {
                        let mut frow = vec![0.0f32; cols];
                        for r in 0..rc {
                            dequant_row(canon, &src_chunk[r * src_row_bytes..(r + 1) * src_row_bytes], &mut frow);
                            let dst_r = &mut dst_chunk[r * cols * 2..(r + 1) * cols * 2];
                            for (c, &v) in frow.iter().enumerate() {
                                let b = bf16::from_f32(v).to_bits().to_le_bytes();
                                dst_r[c * 2] = b[0];
                                dst_r[c * 2 + 1] = b[1];
                            }
                        }
                    });
                }
            });
            Ok(out)
        }

        let local_cfg = full_cfg.sharded_rank(tp_size, tp_rank)?;
        let ft = &full_cfg.text;
        let t = &local_cfg.text;
        let h = t.hidden_size;
        let hd = t.head_dim;
        let full_q_dim = ft.num_attention_heads * hd;
        let full_kv_dim = ft.num_key_value_heads * hd;
        let full_r_dim = ft.num_attention_heads * ft.d_rel;
        let q_dim = t.num_attention_heads * hd;
        let kv_dim = t.num_key_value_heads * hd;
        let r_dim = t.num_attention_heads * t.d_rel;
        let qh0 = tp_rank * t.num_attention_heads;
        let kvh0 = tp_rank * t.num_key_value_heads;
        let sc_k = t.sconv_kernel_size;
        let inv_sqrt_h = (h as f32).sqrt().recip();
        let dontneed = tp_rank + 1 == tp_size;

        let embed_w = if let Some(existing) = shared_embed {
            if existing.is_host_mapped() {
                existing.share_for_context(ctx, &[])?
            } else {
                let emb_bytes = gguf_2d_bf16_padded(g, "token_embd.weight", t.vocab_size, h)?;
                existing.share_for_context(ctx, &emb_bytes)?
            }
        } else {
            let emb_bytes = gguf_2d_bf16_padded(g, "token_embd.weight", t.vocab_size, h)?;
            MemBuffer::upload_host_mapped_or_device(ctx, &emb_bytes)?
        };
        if dontneed {
            if let Some(ee) = sc.tensor("token_embd.weight") {
                sc.advise_dontneed(ee);
            }
        }

        let embed_norm_w = upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, "token_embd_norm.weight")?))?;
        let norm_w = upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, "output_norm.weight")?))?;
        let unembed_bytes = gguf_2d_bf16_padded(g, "output.weight", t.vocab_size, h)?;
        let unembed_w = LinearWeight::Bf16(upload_bytes(ctx, &unembed_bytes)?);
        drop(unembed_bytes);
        if dontneed {
            if let Some(oe) = sc.tensor("output.weight") {
                sc.advise_dontneed(oe);
            }
        }

        let mut attn_queries_scaled = Vec::with_capacity(t.num_hidden_layers - 1);
        for l in 1..t.num_hidden_layers {
            let scaled: Vec<f32> = gguf_f32(g, &format!("blk.{l}.attn_res_query.weight"))?
                .into_iter()
                .map(|v| v * inv_sqrt_h)
                .collect();
            attn_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let mut mlp_queries_scaled = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let scaled: Vec<f32> = gguf_f32(g, &format!("blk.{l}.ffn_res_query.weight"))?
                .into_iter()
                .map(|v| v * inv_sqrt_h)
                .collect();
            mlp_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let out_q: Vec<f32> = gguf_f32(g, "output_res_query.weight")?
            .into_iter()
            .map(|v| v * inv_sqrt_h)
            .collect();
        let output_query_scaled = upload_f32s(ctx, &out_q)?;

        let mut loop_attn_kv_queries = Vec::new();
        let mut loop_mlp_queries = Vec::new();
        let mut loop_pass_all_queries = None;
        if let Some(lc) = &t.loop_config {
            let core = lc.core_end - lc.core_start;
            let mut all_pass_q = Vec::with_capacity(4 * core * h);
            for c in 0..core {
                let ip = lc.core_start + c;
                let mq: Vec<f32> = gguf_f32(g, &format!("blk.{ip}.loop_msg_query.weight"))?
                    .into_iter()
                    .map(|v| v * inv_sqrt_h)
                    .collect();
                loop_attn_kv_queries.push(upload_f32s(ctx, &mq[..3 * h])?);
                loop_mlp_queries.push(upload_f32s(ctx, &mq[3 * h..4 * h])?);
                all_pass_q.extend_from_slice(&mq);
            }
            loop_pass_all_queries = Some(upload_f32s(ctx, &all_pass_q)?);
        }

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let is_local = t.is_local_layer(l);
            let full_dyn_cols = ft.num_key_value_heads * sc_k;
            let dyn_cols = t.num_key_value_heads * sc_k;
            let (attn_norm, q_input_norm, k_input_norm, v_input_norm, k_sconv_w, k_sconv_proj_b, v_sconv_w, v_sconv_proj_b) =
                if is_local {
                    let kw_full = f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_k_conv.weight"))?);
                    let vw_full = f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_v_conv.weight"))?);
                    (
                        Some(upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_norm.weight"))?))?),
                        None,
                        None,
                        None,
                        upload_bytes(ctx, slice_rows_bytes(&kw_full, kvh0 * hd, kv_dim, sc_k * 2))?,
                        None,
                        upload_bytes(ctx, slice_rows_bytes(&vw_full, kvh0 * hd, kv_dim, sc_k * 2))?,
                        None,
                    )
                } else {
                    let transpose_rev_sconv = |src: &[f32]| -> Vec<u8> {
                        let mut tr = vec![0.0f32; sc_k * kv_dim];
                        for c_local in 0..kv_dim {
                            let c_glob = kvh0 * hd + c_local;
                            for lag in 0..sc_k {
                                tr[lag * kv_dim + c_local] = src[c_glob * sc_k + (sc_k - 1 - lag)];
                            }
                        }
                        f32s_to_bf16_bytes(&tr)
                    };
                    let kw = gguf_f32(g, &format!("blk.{l}.attn_k_conv.weight"))?;
                    let vw = gguf_f32(g, &format!("blk.{l}.attn_v_conv.weight"))?;
                    let kp_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_k_conv_proj.weight"), full_dyn_cols, h)?;
                    let vp_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_v_conv_proj.weight"), full_dyn_cols, h)?;
                    (
                        None,
                        Some(upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_q_inp_norm.weight"))?))?),
                        Some(upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_k_inp_norm.weight"))?))?),
                        Some(upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_v_inp_norm.weight"))?))?),
                        upload_bytes(ctx, &transpose_rev_sconv(&kw))?,
                        Some(slice_rows_bytes(&kp_full, kvh0 * sc_k, dyn_cols, h * 2).to_vec()),
                        upload_bytes(ctx, &transpose_rev_sconv(&vw))?,
                        Some(slice_rows_bytes(&vp_full, kvh0 * sc_k, dyn_cols, h * 2).to_vec()),
                    )
                };

            let wq_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_q.weight"), full_q_dim, h)?;
            let wk_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_k.weight"), full_kv_dim, h)?;
            let wv_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_v.weight"), full_kv_dim, h)?;
            let wr_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_rel.weight"), full_r_dim, h)?;
            let gate_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_gate.weight"), full_q_dim, h)?;
            let sink_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_sink_proj.weight"), ft.num_attention_heads, h)?;

            let q_only_pack_rows = q_dim + r_dim + q_dim + t.num_attention_heads;
            let kv_pack_rows = if is_local { kv_dim } else { kv_dim + dyn_cols };
            let full_pack_rows = q_only_pack_rows + 2 * kv_pack_rows;
            let mut pack_bytes = Vec::with_capacity(full_pack_rows * h * 2);
            pack_bytes.extend_from_slice(slice_rows_bytes(&wq_full, qh0 * hd, q_dim, h * 2));
            pack_bytes.extend_from_slice(slice_rows_bytes(&wr_full, qh0 * t.d_rel, r_dim, h * 2));
            pack_bytes.extend_from_slice(slice_rows_bytes(&gate_full, qh0 * hd, q_dim, h * 2));
            pack_bytes.extend_from_slice(slice_rows_bytes(&sink_full, qh0, t.num_attention_heads, h * 2));
            pack_bytes.extend_from_slice(slice_rows_bytes(&wk_full, kvh0 * hd, kv_dim, h * 2));
            if let Some(ref kp) = k_sconv_proj_b {
                pack_bytes.extend_from_slice(kp);
            }
            pack_bytes.extend_from_slice(slice_rows_bytes(&wv_full, kvh0 * hd, kv_dim, h * 2));
            if let Some(ref vp) = v_sconv_proj_b {
                pack_bytes.extend_from_slice(vp);
            }
            if dontneed {
                for drop_name in [
                    format!("blk.{l}.attn_q.weight"),
                    format!("blk.{l}.attn_k.weight"),
                    format!("blk.{l}.attn_v.weight"),
                    format!("blk.{l}.attn_rel.weight"),
                    format!("blk.{l}.attn_gate.weight"),
                    format!("blk.{l}.attn_sink_proj.weight"),
                    format!("blk.{l}.attn_output.weight"),
                ] {
                    if let Some(de) = sc.tensor(&drop_name) {
                        sc.advise_dontneed(de);
                    }
                }
            }

            let q_pack_bf16 = upload_bytes(ctx, &pack_bytes)?;
            let q_all_pack = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, q_pack_bf16, full_pack_rows, h, fp8_dense_in)?;
            let wo_full = gguf_2d_bf16_padded(g, &format!("blk.{l}.attn_output.weight"), h, full_q_dim)?;
            let wo_bf16 = upload_bytes(ctx, &slice_cols_bytes(&wo_full, h, full_q_dim * 2, qh0 * hd * 2, q_dim * 2))?;
            let wo = LinearWeight::from_bf16_maybe_mxfp8(ctx, stream, kernels, wo_bf16, h, q_dim, mxfp8_wo)?;

            let controllers = if let Some(lc) = &t.loop_config {
                if t.is_core_layer(l) {
                    let load_c = |m_tag: &str| -> Result<DevController> {
                        let d_bytes = gguf_2d_bf16_padded(g, &format!("blk.{l}.loop_{m_tag}_ctrl_down.weight"), lc.gate_rank, 2 * h)?;
                        let g_bytes = gguf_2d_bf16_padded(g, &format!("blk.{l}.loop_{m_tag}_ctrl_gain.weight"), h, lc.gate_rank)?;
                        let f_bytes = gguf_2d_bf16_padded(g, &format!("blk.{l}.loop_{m_tag}_ctrl_forget.weight"), h, lc.gate_rank)?;
                        let mut gf = Vec::with_capacity(g_bytes.len() + f_bytes.len());
                        gf.extend_from_slice(&g_bytes);
                        gf.extend_from_slice(&f_bytes);
                        let d_bf16 = upload_bytes(ctx, &d_bytes)?;
                        let gf_bf16 = upload_bytes(ctx, &gf)?;
                        let quant_ctrl = fp8_dense_in && !crate::runner::env_flag("INK_BF16_CTRL");
                        Ok(DevController {
                            down: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, d_bf16, lc.gate_rank, 2 * h, quant_ctrl)?,
                            gain_forget: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, gf_bf16, 2 * h, lc.gate_rank, quant_ctrl)?,
                            forget_rows: h,
                            rank: lc.gate_rank,
                        })
                    };
                    Some([load_c("q")?, load_c("k")?, load_c("v")?, load_c("ffn")?])
                } else {
                    None
                }
            } else {
                None
            };

            let rel_extent = if is_local { t.sliding_window_size } else { t.rel_extent };
            let rel_proj = {
                let rb_er = gguf_f32(g, &format!("blk.{l}.attn_rel_bias.weight"))?;
                let mut rp_de = vec![0.0f32; t.d_rel * rel_extent];
                for col in 0..rel_extent {
                    for d in 0..t.d_rel {
                        rp_de[d * rel_extent + col] = rb_er[col * t.d_rel + d];
                    }
                }
                if t.d_rel == 16 {
                    rp_de.extend_from_slice(&rb_er);
                }
                upload_bytes(ctx, &f32s_to_bf16_bytes(&rp_de))?
            };

            let gu_scales = gguf_f32(g, &format!("blk.{l}.ffn_gate_up_exps.scale")).ok();
            let dn_scales = gguf_f32(g, &format!("blk.{l}.ffn_down_exps.scale")).ok();
            let gu_name = format!("blk.{l}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{l}.ffn_down_exps.weight");
            let e13_opt = sc.tensor(&gu_name);
            let e2_opt = sc.tensor(&dn_name);
            let full_inter = ft.intermediate_size;
            let (inter0, inter) = crate::config::Inkling2Config::ink_inter_split(full_inter, tp_rank, tp_size)?;
            debug_assert_eq!(inter, t.intermediate_size);
            let e_cnt = t.n_routed_experts;
            let can_fast_nvfp4 = !crate::runner::env_flag("INK_FORCE_QSC_NVFP4")
                && inter.is_multiple_of(64)
                && h.is_multiple_of(16)
                && e13_opt.is_some_and(|e| e.canonical == Canonical::Nvfp4)
                && e2_opt.is_some_and(|e| e.canonical == Canonical::Nvfp4);

            let experts = if can_fast_nvfp4 {
                let e13 = e13_opt.unwrap();
                let e2 = e2_opt.unwrap();
                let repack_8b = |src8: &[u8], dst8: &mut [u8]| {
                    for j in 0..4 {
                        let a = src8[2 * j];
                        let b = src8[2 * j + 1];
                        dst8[j] = (a & 0x0F) | ((b & 0x0F) << 4);
                        dst8[4 + j] = (a >> 4) | (b & 0xF0);
                    }
                };
                let c13_src = sc.codes(e13);
                let p13_src = sc.params(e13);
                let rc13 = h / 2;
                let rp13 = h / 16;
                let mut w13_v = vec![0u8; e_cnt * 2 * inter * rc13];
                let mut s13_v = vec![0u8; e_cnt * 2 * inter * rp13];
                std::thread::scope(|scope| {
                    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
                    let exp_per = e_cnt.div_ceil(n_thr).max(1);
                    let mut w_rest = w13_v.as_mut_slice();
                    let mut s_rest = s13_v.as_mut_slice();
                    for tid in 0..n_thr {
                        let e0 = tid * exp_per;
                        if e0 >= e_cnt {
                            break;
                        }
                        let ec = (e_cnt - e0).min(exp_per);
                        let (wc, wn) = w_rest.split_at_mut(ec * 2 * inter * rc13);
                        let (sc_sl, sn) = s_rest.split_at_mut(ec * 2 * inter * rp13);
                        w_rest = wn;
                        s_rest = sn;
                        scope.spawn(move || {
                            for le in 0..ec {
                                let exp = e0 + le;
                                let src_exp_base = exp * 2 * full_inter;
                                for r in 0..inter {
                                    for (pair_off, src_r) in [(0usize, src_exp_base + inter0 + r), (1usize, src_exp_base + full_inter + inter0 + r)] {
                                        let dst_r = (le * 2 * inter) + 2 * r + pair_off;
                                        let sc_in = &c13_src[src_r * rc13..(src_r + 1) * rc13];
                                        let sc_out = &mut wc[dst_r * rc13..(dst_r + 1) * rc13];
                                        for (chunk_in, chunk_out) in sc_in.chunks_exact(8).zip(sc_out.chunks_exact_mut(8)) {
                                            repack_8b(chunk_in, chunk_out);
                                        }
                                        sc_sl[dst_r * rp13..(dst_r + 1) * rp13]
                                            .copy_from_slice(&p13_src[src_r * rp13..(src_r + 1) * rp13]);
                                    }
                                }
                            }
                        });
                    }
                });

                let c2_src = sc.codes(e2);
                let p2_src = sc.params(e2);
                let full_rc2 = full_inter / 2;
                let full_rp2 = full_inter / 16;
                let rc2 = inter / 2;
                let rp2 = inter / 16;
                let c2_off = inter0 / 2;
                let p2_off = inter0 / 16;
                let tot_r2 = e_cnt * h;
                let mut w2_v = vec![0u8; tot_r2 * rc2];
                let mut s2_v = vec![0u8; tot_r2 * rp2];
                std::thread::scope(|scope| {
                    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
                    let row_per = tot_r2.div_ceil(n_thr).max(1);
                    let mut w_rest = w2_v.as_mut_slice();
                    let mut s_rest = s2_v.as_mut_slice();
                    for tid in 0..n_thr {
                        let r0 = tid * row_per;
                        if r0 >= tot_r2 {
                            break;
                        }
                        let rc = (tot_r2 - r0).min(row_per);
                        let (wc, wn) = w_rest.split_at_mut(rc * rc2);
                        let (sc_sl, sn) = s_rest.split_at_mut(rc * rp2);
                        w_rest = wn;
                        s_rest = sn;
                        scope.spawn(move || {
                            for lr in 0..rc {
                                let gr = r0 + lr;
                                let sc_in = &c2_src[gr * full_rc2 + c2_off..gr * full_rc2 + c2_off + rc2];
                                let sc_out = &mut wc[lr * rc2..(lr + 1) * rc2];
                                for (chunk_in, chunk_out) in sc_in.chunks_exact(8).zip(sc_out.chunks_exact_mut(8)) {
                                    repack_8b(chunk_in, chunk_out);
                                }
                                sc_sl[lr * rp2..(lr + 1) * rp2]
                                    .copy_from_slice(&p2_src[gr * full_rp2 + p2_off..gr * full_rp2 + p2_off + rp2]);
                            }
                        });
                    }
                });
                if dontneed {
                    sc.advise_dontneed(e13);
                    sc.advise_dontneed(e2);
                }

                let can_repack = (2 * inter).is_multiple_of(16) && h.is_multiple_of(64) && inter.is_multiple_of(64);
                let (w13, w13_scale, w2, w2_scale) = if can_repack {
                    let repack_staging = DeviceBuffer::alloc(ctx, (e_cnt * 2 * inter * rc13).max(e_cnt * h * rc2).max(16))?;
                    (
                        repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w13_v, e_cnt, 2 * inter, rc13, 32)?,
                        repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &s13_v, e_cnt, 2 * inter, rp13, 4)?,
                        repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &w2_v, e_cnt, h, rc2, 32)?,
                        repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &s2_v, e_cnt, h, rp2, 4)?,
                    )
                } else {
                    (upload_bytes(ctx, &w13_v)?, upload_bytes(ctx, &s13_v)?, upload_bytes(ctx, &w2_v)?, upload_bytes(ctx, &s2_v)?)
                };
                let ones_e = vec![1.0f32; e_cnt];
                DevExperts::Nvfp4 {
                    w13,
                    w13_scale,
                    w13_amax: upload_f32s(ctx, gu_scales.as_deref().unwrap_or(&ones_e))?,
                    w13_denom: upload_f32s(ctx, &[1.0f32])?,
                    w2,
                    w2_scale,
                    w2_amax: upload_f32s(ctx, dn_scales.as_deref().unwrap_or(&ones_e))?,
                    w2_denom: upload_f32s(ctx, &[1.0f32])?,
                    repacked: can_repack,
                }
            } else {
                DevExperts::Qsc(crate::qsc_cuda::QscMoeExperts::upload_with_split(
                    ctx,
                    sc,
                    &gu_name,
                    gu_scales.as_deref(),
                    &dn_name,
                    dn_scales.as_deref(),
                    t.n_routed_experts,
                    ft.intermediate_size,
                    h,
                    inter0,
                    inter,
                    dontneed,
                )?)
            };

            let gate_b = if t.use_gate_bias {
                Some(upload_f32s(ctx, &gguf_f32(g, &format!("blk.{l}.exp_probs_b.bias"))?)?)
            } else {
                None
            };

            let qc_full = f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_q_clip.weight"))?);
            let rc_full = f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_rel_clip.weight"))?);
            layers.push(DevLayerWeights {
                is_local,
                attn_norm,
                q_input_norm,
                k_input_norm,
                v_input_norm,
                mlp_norm: upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.ffn_norm.weight"))?))?,
                q_all_pack,
                q_only_pack_rows,
                kv_pack_rows,
                full_pack_rows,
                wk_row_offset: q_only_pack_rows,
                wv_row_offset: q_only_pack_rows + kv_pack_rows,
                wo,
                q_clip_scale: upload_bytes(ctx, slice_rows_bytes(&qc_full, qh0, t.num_attention_heads, hd * 2))?,
                rel_clip_scale: upload_bytes(ctx, slice_rows_bytes(&rc_full, qh0, t.num_attention_heads, t.d_rel * 2))?,
                rel_proj,
                rel_extent,
                k_sconv_w,
                v_sconv_w,
                attn_sconv_w: upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.attn_post_conv.weight"))?))?,
                mlp_sconv_w: upload_bytes(ctx, &f32s_to_bf16_bytes(&gguf_f32(g, &format!("blk.{l}.ffn_post_conv.weight"))?))?,
                controllers,
                gate_w: upload_bytes(ctx, &gguf_2d_bf16_padded(g, &format!("blk.{l}.ffn_gate_inp.weight"), t.n_routed_experts, h)?)?,
                gate_b,
                experts,
            });
        }

        stream.synchronize()?;
        Ok(Self {
            embed_w,
            embed_norm_w,
            norm_w,
            unembed_w,
            attn_queries_scaled,
            mlp_queries_scaled,
            output_query_scaled,
            loop_attn_kv_queries,
            loop_mlp_queries,
            loop_pass_all_queries,
            layers,
        })
    }
}
