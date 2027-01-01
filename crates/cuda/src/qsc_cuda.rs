//! Canonical `.qsc` sidecar CUDA tensor uploaders, boundary-safe `TP=2` row/col slicers,
//! and `dp4a` / `IMMA.16816` (`284 TOPS` on RTX 3090) kernel launchers.

use crate::params::{FlintMoeArgs, QscLinearArgs, QscMoeArgs, QscQuantXArgs, QscScreenArgs, QscSplitKReduceArgs};
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use crate::weights::{upload_bytes, upload_f32s};
use anyhow::{ensure, Context as _, Result};
use half::f16;
use quant::{dequant_block, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use sidecar::{canonical_id, Entry, Sidecar};
use std::sync::OnceLock;

#[inline]
pub(crate) fn qsc_pdl_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !crate::runner::env_flag("INK_NO_PDL"))
}

#[inline]
pub(crate) fn pdl_cfg<'a>(grid: [u32; 3], block: [u32; 3], stream: &'a Stream, enable: bool) -> LaunchConfig<'a> {
    let mut cfg = LaunchConfig::new(grid, block, stream);
    cfg.pdl = enable && qsc_pdl_enabled();
    cfg
}

pub fn stream_bytes_per_block(c: Canonical) -> (usize, usize) {
    let mut cpb = 0usize;
    let mut ppb = 0usize;
    for &(st, _, len) in segments(c) {
        if st == STREAM_CODES {
            cpb += len as usize;
        } else if st == STREAM_PARAMS {
            ppb += len as usize;
        }
    }
    (cpb, ppb)
}

/// Reassemble one on-disk ggml block `[0..block_bytes]` from split `(codes, params)` streams.
fn rebuild_ggml_block(
    c: Canonical,
    codes: &[u8],
    c_off: usize,
    params: &[u8],
    p_off: usize,
    dst: &mut [u8],
) {
    let (mut co, mut po) = (0usize, 0usize);
    for &(st, start, len) in segments(c) {
        let len = len as usize;
        let start = start as usize;
        if st == STREAM_CODES {
            dst[start..start + len].copy_from_slice(&codes[c_off + co..c_off + co + len]);
            co += len;
        } else {
            dst[start..start + len].copy_from_slice(&params[p_off + po..p_off + po + len]);
            po += len;
        }
    }
}

/// Pack a contiguous `f32` row slice (`len % 32 == 0`) into canonical `Canonical::Q8` (`Q8_0`: 32B codes + 2B f16 scale).
pub fn pack_f32_slice_to_q8(vals: &[f32], out_codes: &mut Vec<u8>, out_params: &mut Vec<u8>) {
    assert_eq!(vals.len() % 32, 0, "Q8_0 repack slice must be a multiple of 32");
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_f16 = f16::from_f32(amax / 127.0);
        let d = d_f16.to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out_params.extend_from_slice(&d_f16.to_bits().to_le_bytes());
        for &v in blk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out_codes.push(q as u8);
        }
    }
}

/// Extract a `[row0..row0+n_rows, col0..col0+n_cols]` sub-matrix from a `.qsc` entry on host:
/// - If `col0 % block_elems == 0 && n_cols % block_elems == 0`, performs an exact zero-requantization byte slice!
/// - Otherwise (e.g. `TP=2` `K`-split cutting a 256-element `IQ4_XS`/`K-quant` superblock at 128), losslessly
///   repacks into 32-element `Canonical::Q8` (`Q8_0`) blocks (`n_cols % 32 == 0`).
pub fn slice_qsc_submatrix_host(
    sc: &Sidecar,
    e: &Entry,
    total_cols: usize,
    row0: usize,
    n_rows: usize,
    col0: usize,
    n_cols: usize,
) -> Result<(Canonical, Vec<u8>, Vec<u8>)> {
    let c = e.canonical;
    let be = c.block_elems() as usize;
    ensure!(total_cols % be == 0, "{}: cols {} not divisible by block_elems {}", e.name, total_cols, be);
    ensure!(col0 + n_cols <= total_cols, "{}: col slice {}+{} > {}", e.name, col0, n_cols, total_cols);
    ensure!(row0 + n_rows <= e.rows as usize, "{}: row slice {}+{} > {}", e.name, row0, n_rows, e.rows);

    let (cpb, ppb) = stream_bytes_per_block(c);
    let blocks_per_row = total_cols / be;
    let src_codes = sc.codes(e);
    let src_params = sc.params(e);

    if col0 % be == 0 && n_cols % be == 0 {
        let b0 = col0 / be;
        let nb = n_cols / be;
        let row_c_stride = blocks_per_row * cpb;
        let row_p_stride = blocks_per_row * ppb;
        let slice_c_len = nb * cpb;
        let slice_p_len = nb * ppb;

        if b0 == 0 && nb == blocks_per_row {
            let c_start = row0 * row_c_stride;
            let p_start = row0 * row_p_stride;
            return Ok((
                c,
                src_codes[c_start..c_start + n_rows * slice_c_len].to_vec(),
                if ppb > 0 {
                    src_params[p_start..p_start + n_rows * slice_p_len].to_vec()
                } else {
                    Vec::new()
                },
            ));
        }

        let mut dst_c = Vec::with_capacity(n_rows * slice_c_len);
        let mut dst_p = Vec::with_capacity(n_rows * slice_p_len);
        for r in row0..(row0 + n_rows) {
            let cs = r * row_c_stride + b0 * cpb;
            dst_c.extend_from_slice(&src_codes[cs..cs + slice_c_len]);
            if ppb > 0 {
                let ps = r * row_p_stride + b0 * ppb;
                dst_p.extend_from_slice(&src_params[ps..ps + slice_p_len]);
            }
        }
        return Ok((c, dst_c, dst_p));
    }

    // Fast exact 32-element sub-block slice for `Canonical::Iq4Xs` -> `Canonical::Iq4Nl` (4.5 bpw, verbatim 16B nibbles, ZERO rounding!)
    if c == Canonical::Iq4Xs && col0 % 32 == 0 && n_cols % 32 == 0 {
        let out_blks = n_cols / 32;
        let mut dst_c = Vec::with_capacity(n_rows * out_blks * 16);
        let mut dst_p = Vec::with_capacity(n_rows * out_blks * 2);
        let sb0 = col0 / 32;
        for r in row0..(row0 + n_rows) {
            for sb in sb0..(sb0 + out_blks) {
                let blk = sb / 8;
                let ib = sb % 8;
                let blk_idx = r * blocks_per_row + blk;
                let pp = &src_params[blk_idx * ppb..(blk_idx + 1) * ppb];
                let cp = &src_codes[blk_idx * cpb + ib * 16..blk_idx * cpb + (ib + 1) * 16];
                let d = f16::from_bits(u16::from_le_bytes([pp[0], pp[1]])).to_f32();
                let scales_h = u16::from_le_bytes([pp[2], pp[3]]);
                let ls = (((pp[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as u32)
                    | ((((scales_h >> (2 * ib)) & 3) as u32) << 4);
                let dl = f16::from_f32(d * (ls as f32 - 32.0));
                dst_p.extend_from_slice(&dl.to_bits().to_le_bytes());
                dst_c.extend_from_slice(cp);
            }
        }
        return Ok((Canonical::Iq4Nl, dst_c, dst_p));
    }

    // General straddled 256-superblock boundary: dequantize affected rows and repack `[col0..col0+n_cols)` to 32-elem Q8_0.
    ensure!(
        n_cols % 32 == 0,
        "{}: unaligned K-shard n_cols {} must be a multiple of 32 for Q8_0 repack",
        e.name,
        n_cols
    );
    let bb = c.block_bytes() as usize;
    let out_blks = n_cols / 32;
    let mut dst_c = Vec::with_capacity(n_rows * out_blks * 32);
    let mut dst_p = Vec::with_capacity(n_rows * out_blks * 2);
    let mut raw_blk = vec![0u8; bb];
    let mut row_f32 = vec![0.0f32; total_cols];

    for r in row0..(row0 + n_rows) {
        for b in 0..blocks_per_row {
            let blk_idx = r * blocks_per_row + b;
            rebuild_ggml_block(c, src_codes, blk_idx * cpb, src_params, blk_idx * ppb, &mut raw_blk);
            dequant_block(c, &raw_blk, &mut row_f32[b * be..(b + 1) * be]);
        }
        pack_f32_slice_to_q8(&row_f32[col0..col0 + n_cols], &mut dst_c, &mut dst_p);
    }
    Ok((Canonical::Q8, dst_c, dst_p))
}

pub struct QscLinear {
    pub codes: DeviceBuffer,
    pub params: Option<DeviceBuffer>,
    pub tensor_scale: Option<DeviceBuffer>,
    pub canonical: Canonical,
    pub fmt: i32,
    pub rows: usize,
    pub cols: usize,
    /// Non-zero when a `Q6_K` weight (e.g., `lm_head`) has been repacked in-place to planar `Q6KP`
    /// (`hi4` at offset `0`, `lo2` at byte offset `q6kp_lo2_off`) for screened exact argmax!
    pub q6kp_lo2_off: usize,
    /// R3-B2: Non-zero when Q4_K `codes` has been repacked in-place to planar `Q4KP`
    /// (`hi2` at offset `0`, `lo2` at byte offset `q4kp_lo2_off`) for screened exact `w_mtp_output` argmax!
    pub q4kp_lo2_off: usize,
    /// True when `Canonical::Nvfp4` `codes` and `params` have been repacked in-place into
    /// warp-coalesced `[rows/16, cols/64, 32] uint4` + `[rows/16, cols/64, 16] uint32_t` tiles on `sm_120a`.
    pub nvfp4_rep_sm120: bool,
    /// `Some` when a `Canonical::Q8` weight (e.g., `lm_head`) has been repacked into a `4`-bit `hi4`
    /// nibble screen buffer (`rows * cols / 2` bytes) for screened exact greedy argmax (`Q8P`).
    pub q8p_hi4: Option<DeviceBuffer>,
    /// Optional pre-repacked `MXFP8` (`E4M3` + `UE8M0`) shadow of a `Canonical::Q8` weight for
    /// `m >= 128` batched `DFlash-2` `QMMA.SF.16832` (`C = 1` keeps exact `Q8_0` `codes`/`params`).
    pub mxfp8_q8_sm120: Option<(DeviceBuffer, DeviceBuffer)>,
}

/// Choose Split-K factor for `128x128x64` prefill GEMM based on actual device `sm_count`
/// (e.g. `36` on RTX 5060 Ti, `82` on RTX 3090, `84` on RTX A6000, `170` on RTX 5090).
pub fn compute_prefill_split_k(gn: u32, gm: u32, max_sk: u32, sm_count: u32, mode: i32) -> u32 {
    let tiles = gn.saturating_mul(gm);
    if mode == 1 && tiles > 0 && max_sk > 1 && tiles <= (sm_count / 2).max(16) {
        sm_count.max(1).div_ceil(tiles).min(max_sk)
    } else {
        1
    }
}

/// For the opt-in `Sm::Sm121a` (`GB10`) `W4A4` `smallm64` path (`LUNATIC_W4A4_SMALLM64=1`), force
/// `split_k = 1` across the `[sm_count, 3 * sm_count)` CTA band (`48..144`); sub-1-wave and
/// `>= 3 * sm_count` grids keep `sk_raw`.
pub fn sm121a_sk_band(sm_count: u32, ctas: u32, max_sk: u32, sk_raw: u32) -> u32 {
    let _ = max_sk;
    if sm_count <= ctas && ctas < sm_count.saturating_mul(3) {
        1
    } else {
        sk_raw
    }
}

impl QscLinear {
    pub fn from_host_streams(
        ctx: &Context,
        canonical: Canonical,
        codes_bytes: &[u8],
        params_bytes: &[u8],
        rows: usize,
        cols: usize,
        scalar_scale: Option<f32>,
    ) -> Result<Self> {
        let codes = upload_bytes(ctx, codes_bytes)?;
        let params = if !params_bytes.is_empty() {
            Some(upload_bytes(ctx, params_bytes)?)
        } else {
            None
        };
        let tensor_scale = match scalar_scale {
            Some(s) if (s - 1.0).abs() > 1e-7 => Some(upload_f32s(ctx, &[s])?),
            _ => None,
        };
        Ok(Self {
            codes,
            params,
            tensor_scale,
            canonical,
            fmt: canonical_id(canonical) as i32,
            rows,
            cols,
            q6kp_lo2_off: 0,
            q4kp_lo2_off: 0,
            nvfp4_rep_sm120: false,
            q8p_hi4: None,
            mxfp8_q8_sm120: None,
        })
    }

    /// Repack a `Canonical::Nvfp4` weight (`rows % 16 == 0, cols % 64 == 0`) in-place into warp-coalesced
    /// `[rows/16, cols/64, 32] uint4` + `[rows/16, cols/64, 16] uint32_t` `sm_120a` MMA tiles (`0` net extra VRAM).
    pub fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.nvfp4_rep_sm120
            || self.canonical != Canonical::Nvfp4
            || !kernels.sm.has_nvfp4_hw()
            || (self.rows & 15) != 0
            || (self.cols & 63) != 0
            || crate::runner::env_flag("LUNATIC_NO_NVFP4_REP")
        {
            return Ok(false);
        }
        let Some(ref src_params) = self.params else {
            return Ok(false);
        };
        let dst_c = DeviceBuffer::alloc(ctx, self.codes.len())?;
        let dst_p = DeviceBuffer::alloc(ctx, src_params.len())?;
        let n_tiles = ((self.rows / 16) * (self.cols / 64)) as u32;
        let mut sa = QscScreenArgs {
            hi4: dst_c.ptr(),
            lo2: dst_p.ptr(),
            x_q8: self.codes.ptr(),
            params: src_params.ptr(),
            n: self.rows as i32,
            k: self.cols as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "qsc_repack_nvfp4_sm120",
                &LaunchConfig::new([n_tiles, 1, 1], [32, 1, 1], stream),
                &mut sa,
            )?;
        }
        stream.synchronize()?;
        self.codes = dst_c;
        self.params = Some(dst_p);
        self.nvfp4_rep_sm120 = true;
        Ok(true)
    }

    /// Copy single row `src_row` from `src` into `dst_row` of `self` when both are `nvfp4_rep_sm120`.
    pub fn copy_nvfp4_rep_row_from(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        src: &Self,
        src_row: usize,
        dst_row: usize,
    ) -> Result<()> {
        ensure!(
            self.nvfp4_rep_sm120 && src.nvfp4_rep_sm120 && self.cols == src.cols,
            "copy_nvfp4_rep_row_from requires matching repacked NVFP4 matrices"
        );
        let mut sa = QscScreenArgs {
            hi4: self.codes.ptr(),
            lo2: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: src.codes.ptr(),
            params: src.params.as_ref().map_or(0, DeviceBuffer::ptr),
            m: src_row as i32,
            n: dst_row as i32,
            k: self.cols as i32,
            ..Default::default()
        };
        let n_b64 = (self.cols / 64) as u32;
        unsafe {
            kernels.launch(
                "qsc_copy_repacked_nvfp4_row_sm120",
                &LaunchConfig::new([n_b64, 1, 1], [32, 1, 1], stream),
                &mut sa,
            )
        }
    }

    pub fn is_q6kp(&self) -> bool {
        self.q6kp_lo2_off > 0
    }

    pub fn is_q8p(&self) -> bool {
        self.q8p_hi4.is_some()
    }

    pub fn device_bytes(&self) -> usize {
        self.codes.len()
            + self.params.as_ref().map_or(0, DeviceBuffer::len)
            + self.tensor_scale.as_ref().map_or(0, DeviceBuffer::len)
            + self.q8p_hi4.as_ref().map_or(0, DeviceBuffer::len)
            + self.mxfp8_q8_sm120.as_ref().map_or(0, |(c, p)| c.len() + p.len())
    }

    /// Pre-repack a `Canonical::Q8` weight (`rows % 16 == 0, cols % 64 == 0`) into an `MXFP8`
    /// (`E4M3` + `UE8M0`) shadow for `m >= 128` batched `DFlash-2` `QMMA.SF.16832`, keeping
    /// `self.codes` / `self.params` untouched for `C = 1` `Q8_0` parity.
    pub fn enable_mxfp8_q8_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.mxfp8_q8_sm120.is_some()
            || self.canonical != Canonical::Q8
            || !kernels.sm.has_nvfp4_hw()
            || (self.rows & 15) != 0
            || (self.cols & 63) != 0
            || crate::runner::env_flag("LUNATIC_NO_DF2_MXFP8")
        {
            return Ok(false);
        }
        let Some(ref src_params) = self.params else {
            return Ok(false);
        };
        let n_tiles16 = self.rows / 16;
        let n_b64 = self.cols / 64;
        let w_fp8 = DeviceBuffer::alloc(ctx, n_tiles16 * n_b64 * 1024)?;
        let ws_ue8 = DeviceBuffer::alloc(ctx, n_tiles16 * n_b64 * 64)?;
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: src_params.ptr(),
            x: w_fp8.ptr(),
            x_q8_ds: ws_ue8.ptr(),
            tensor_sc: 0,
            out: 0,
            m: 0,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 0,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 0,
        };
        unsafe {
            kernels.launch(
                "qsc_repack_q8_to_mxfp8_sm120",
                &LaunchConfig::new([n_b64 as u32, (n_tiles16 as u32).div_ceil(8), 1], [256, 1, 1], stream),
                &mut la,
            )?;
        }
        stream.synchronize()?;
        self.mxfp8_q8_sm120 = Some((w_fp8, ws_ue8));
        Ok(true)
    }

    /// Pre-repack a `Canonical::Nvfp4` weight (`rows % 16 == 0, cols % 64 == 0`) first into
    /// Blackwell `nvfp4_rep_sm120` layout and then into an `MXFP8` (`E4M3` + `UE8M0`) shadow via
    /// `qsc_unpack_w_nvfp4_to_mxfp8_sm120` so large-M `QMMA.SF.16832` runs with zero inner-loop
    /// unpack ALU while small-M can still read 4-bit `nvfp4_rep_sm120` bit-for-bit identically.
    pub fn enable_nvfp4_mxfp8_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.mxfp8_q8_sm120.is_some()
            || self.canonical != Canonical::Nvfp4
            || !kernels.sm.has_nvfp4_hw()
            || (self.rows & 15) != 0
            || (self.cols & 63) != 0
        {
            return Ok(false);
        }
        if !self.nvfp4_rep_sm120 && !self.enable_nvfp4_rep_sm120(ctx, kernels, stream)? {
            return Ok(false);
        }
        let Some(ref src_params) = self.params else {
            return Ok(false);
        };
        let n_tiles16 = self.rows / 16;
        let n_b64 = self.cols / 64;
        let w_fp8 = DeviceBuffer::alloc(ctx, n_tiles16 * n_b64 * 1024)?;
        let ws_ue8 = DeviceBuffer::alloc(ctx, n_tiles16 * n_b64 * 64)?;
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: src_params.ptr(),
            x: w_fp8.ptr(),
            x_q8_ds: ws_ue8.ptr(),
            tensor_sc: 0,
            out: 0,
            m: 0,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 0,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 0,
        };
        unsafe {
            kernels.launch(
                "qsc_unpack_w_nvfp4_to_mxfp8_sm120",
                &LaunchConfig::new([n_b64 as u32, (n_tiles16 as u32).div_ceil(8), 1], [256, 1, 1], stream),
                &mut la,
            )?;
        }
        stream.synchronize()?;
        self.mxfp8_q8_sm120 = Some((w_fp8, ws_ue8));
        Ok(true)
    }

    /// Repack a `Q8_0` `lm_head` into a `4`-bit `hi4` nibble screen buffer (`rows * cols / 2` bytes extra VRAM)
    /// so greedy decode screens only `hi4` + `f16` scales (`53.1%` of bytes) and rescores survivors bit-exactly
    /// off the original `Q8_0` codes + `f16` scales.
    pub fn enable_q8p_screen(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.q8p_hi4.is_some()
            || self.canonical != Canonical::Q8
            || self.rows < 16384
            || (self.cols & 255) != 0
            || std::env::var("LUNATIC_NO_Q8P").ok().as_deref() == Some("1")
        {
            return Ok(false);
        }
        let hi4_bytes = self.rows * (self.cols / 2);
        let dst = DeviceBuffer::alloc(ctx, hi4_bytes)?;
        let total_chunks = (self.rows * (self.cols / 32)) as u64;
        let grid_x = total_chunks.div_ceil(256) as u32;
        let mut sa = QscScreenArgs {
            hi4: dst.ptr(),
            lo2: self.codes.ptr(), // original `Q8_0` codes, kept for the exact rescore
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: self.codes.ptr(), // source raw `Q8_0` codes
            x_ds: 0,
            x_abs: 0,
            upper: 0,
            meta: 0,
            out_vals: 0,
            out_idxs: 0,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            m: 1,
            n: self.rows as i32,
            k: self.cols as i32,
            vocab_off: 0,
        };
        unsafe {
            kernels.launch("qsc_repack_q8_to_q8p", &LaunchConfig::new([grid_x, 1, 1], [256, 1, 1], stream), &mut sa)?;
        }
        stream.synchronize()?;
        self.q8p_hi4 = Some(dst);
        Ok(true)
    }

    /// Launch bit-exact screened `Q8P` greedy argmax (`m == 1`) inside a CUDA Graph / stream.
    /// Writes `out_vals[0]` (if non-zero) and `out_idxs[0] = best_row + vocab_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q8p_screened_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        x_abs_ptr: u64,
        upper_ptr: u64,
        meta_ptr: u64,
        out_vals_ptr: u64,
        out_idxs_ptr: u64,
        m: usize,
        vocab_off: usize,
    ) -> Result<()> {
        self.launch_q8p_screened_argmax_tp(
            kernels,
            stream,
            x_q8_ptr,
            x_ds_ptr,
            x_abs_ptr,
            upper_ptr,
            meta_ptr,
            out_vals_ptr,
            out_idxs_ptr,
            m,
            vocab_off,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_q8p_screened_argmax_tp(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        x_abs_ptr: u64,
        upper_ptr: u64,
        meta_ptr: u64,
        out_vals_ptr: u64,
        out_idxs_ptr: u64,
        m: usize,
        vocab_off: usize,
        tp_sync: Option<(&crate::tp::TpRankEndpoints, i32)>,
    ) -> Result<()> {
        let Some(ref hi4) = self.q8p_hi4 else {
            return Err(anyhow::anyhow!("Q8P screen requires a repacked Q8P weight"));
        };
        ensure!((1..=16).contains(&m), "Q8P screen supports 1 <= m <= 16, got {m}");
        let mut sa = QscScreenArgs {
            hi4: hi4.ptr(),
            lo2: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: x_q8_ptr,
            x_ds: x_ds_ptr,
            x_abs: x_abs_ptr,
            upper: upper_ptr,
            meta: meta_ptr,
            out_vals: out_vals_ptr,
            out_idxs: out_idxs_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            vocab_off: vocab_off as i32,
        };
        unsafe {
            kernels.launch("qsc_q6kp_xmeta", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], stream, true), &mut sa)?;
            if m == 1 {
                let g1 = (self.rows as u32).div_ceil(8);
                kernels.launch("qsc_q8p_screen_m1", &pdl_cfg([g1, 1, 1], [128, 1, 1], stream, true), &mut sa)?;
            } else {
                let gm = (self.rows as u32).div_ceil(4);
                let sk = if m <= 4 {
                    "qsc_q8p_screen_m4"
                } else if m <= 8 {
                    "qsc_q8p_screen_m8"
                } else {
                    "qsc_q8p_screen_m16"
                };
                kernels.launch(sk, &pdl_cfg([gm, 1, 1], [128, 1, 1], stream, true), &mut sa)?;
            }
            kernels.launch("qsc_q8p_seed", &pdl_cfg([m as u32, 1, 1], [32, 1, 1], stream, true), &mut sa)?;
        }
        if let Some((ep, sync_idx)) = tp_sync {
            if m <= 4 && std::env::var("LUNATIC_Q8P_NO_SYNC_THR").ok().as_deref() != Some("1") {
                ep.launch_sync_q8p_thr(kernels, stream, sync_idx, meta_ptr, m)?;
            }
        }
        unsafe {
            kernels.launch("qsc_q8p_rescore", &pdl_cfg([kernels.sm_count.max(36), m as u32, 1], [128, 1, 1], stream, true), &mut sa)?;
            kernels.launch("qsc_q6kp_finalize", &pdl_cfg([1, 1, 1], [32, 1, 1], stream, true), &mut sa)?;
        }
        Ok(())
    }

    pub fn is_q4kp(&self) -> bool {
        self.q4kp_lo2_off > 0
    }

    /// R3-B2: Repack a large `Canonical::Q4K` `w_mtp_output` matrix into planar `Q4KP` (`hi2` + `lo2`, ZERO extra VRAM!)
    /// so M=1 greedy argmax reads only `hi2` + `params` (55.6% bytes) and rescores surviving rows bit-exactly!
    pub fn enable_q4kp_screen(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.q4kp_lo2_off > 0
            || self.canonical != Canonical::Q4K
            || self.rows < 8192
            || (self.cols & 255) != 0
            || std::env::var("LUNATIC_MTP_Q4KP").ok().as_deref() == Some("0")
        {
            return Ok(false);
        }
        let n_blocks = self.cols / 256;
        let lo2_off = self.rows * n_blocks * 64;
        let total_bytes = self.rows * n_blocks * 128;
        ensure!(self.codes.len() >= total_bytes, "Q4KP repack buffer too small");
        let dst = DeviceBuffer::alloc(ctx, total_bytes)?;
        let total_pairs = self.rows * n_blocks * 4;
        let grid_x = total_pairs.div_ceil(256) as u32;
        let mut sa = QscScreenArgs {
            hi4: dst.ptr(),
            lo2: dst.ptr() + lo2_off as u64,
            x_q8: self.codes.ptr(),
            n: self.rows as i32,
            k: self.cols as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch("qsc_repack_q4k_to_q4kp", &LaunchConfig::new([grid_x, 1, 1], [256, 1, 1], stream), &mut sa)?;
        }
        stream.synchronize()?;
        self.codes = dst;
        self.q4kp_lo2_off = lo2_off;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4kp_screened_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        x_abs_ptr: u64,
        upper_ptr: u64,
        meta_ptr: u64,
        out_vals_ptr: u64,
        out_idxs_ptr: u64,
        vocab_off: usize,
    ) -> Result<()> {
        ensure!(self.q4kp_lo2_off > 0, "Q4KP screen requires repacked Q4KP");
        let mut sa = QscScreenArgs {
            hi4: self.codes.ptr(),
            lo2: self.codes.ptr() + self.q4kp_lo2_off as u64,
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: x_q8_ptr,
            x_ds: x_ds_ptr,
            x_abs: x_abs_ptr,
            upper: upper_ptr,
            meta: meta_ptr,
            out_vals: out_vals_ptr,
            out_idxs: out_idxs_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            m: 1,
            n: self.rows as i32,
            k: self.cols as i32,
            vocab_off: vocab_off as i32,
        };
        unsafe {
            kernels.launch("qsc_q6kp_xmeta", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut sa)?;
            let g1 = (self.rows as u32).div_ceil(8);
            kernels.launch("qsc_q4kp_screen_m1", &LaunchConfig::new([g1, 1, 1], [128, 1, 1], stream), &mut sa)?;
            kernels.launch("qsc_q4kp_seed", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut sa)?;
            kernels.launch("qsc_q4kp_rescore", &LaunchConfig::new([82, 1, 1], [128, 1, 1], stream), &mut sa)?;
            kernels.launch("qsc_q6kp_finalize", &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream), &mut sa)?;
        }
        Ok(())
    }

    /// Repack a `Q6_K` `lm_head` weight in-place into planar `Q6KP` (`hi4` + `lo2`, 0 extra net VRAM)
    /// so greedy decode screens only `hi4 + params` (`69.5%` of bytes) and rescores the ~1..20 survivors bit-exactly.
    pub fn enable_q6kp_screen(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<bool> {
        if self.q6kp_lo2_off > 0
            || self.canonical != Canonical::Q6K
            || self.rows < 16384
            || (self.cols & 255) != 0
            || std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() == Some("1")
        {
            return Ok(false);
        }
        let n_blocks = self.cols / 256;
        let lo2_off = self.rows * n_blocks * 128;
        let total_bytes = self.rows * n_blocks * 192;
        ensure!(self.codes.len() >= total_bytes, "Q6_K codes buffer too small for Q6KP repack");
        let dst = DeviceBuffer::alloc(ctx, total_bytes)?;
        let total_sub16 = (self.rows * n_blocks * 16) as u64;
        let grid_x = total_sub16.div_ceil(256) as u32;
        let mut sa = QscScreenArgs {
            hi4: dst.ptr(),
            lo2: dst.ptr() + lo2_off as u64,
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: self.codes.ptr(), // source raw Q6_K codes
            x_ds: 0,
            x_abs: 0,
            upper: 0,
            meta: 0,
            out_vals: 0,
            out_idxs: 0,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            m: 1,
            n: self.rows as i32,
            k: self.cols as i32,
            vocab_off: 0,
        };
        unsafe {
            kernels.launch("qsc_repack_q6k_to_q6kp", &LaunchConfig::new([grid_x, 1, 1], [256, 1, 1], stream), &mut sa)?;
        }
        stream.synchronize()?;
        self.codes = dst;
        self.q6kp_lo2_off = lo2_off;
        Ok(true)
    }

    /// Launch bit-exact screened Q6KP greedy argmax (`1 <= m <= 16`) inside a CUDA Graph / stream.
    /// Writes `out_vals[0..m]` (if non-zero) and `out_idxs[0..m] = best_row + vocab_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q6kp_screened_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        x_abs_ptr: u64,
        upper_ptr: u64,
        meta_ptr: u64,
        out_vals_ptr: u64,
        out_idxs_ptr: u64,
        m: usize,
        vocab_off: usize,
    ) -> Result<()> {
        ensure!(
            self.q6kp_lo2_off > 0 && (1..=16).contains(&m),
            "Q6KP screen requires repacked Q6KP and 1 <= m <= 16, got {m}"
        );
        let mut sa = QscScreenArgs {
            hi4: self.codes.ptr(),
            lo2: self.codes.ptr() + self.q6kp_lo2_off as u64,
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x_q8: x_q8_ptr,
            x_ds: x_ds_ptr,
            x_abs: x_abs_ptr,
            upper: upper_ptr,
            meta: meta_ptr,
            out_vals: out_vals_ptr,
            out_idxs: out_idxs_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            vocab_off: vocab_off as i32,
        };
        unsafe {
            kernels.launch("qsc_q6kp_xmeta", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], stream, true), &mut sa)?;
            if m == 1 {
                let g1 = (self.rows as u32).div_ceil(8);
                kernels.launch("qsc_q6kp_screen_m1", &pdl_cfg([g1, 1, 1], [128, 1, 1], stream, true), &mut sa)?;
            } else {
                let gm = (self.rows as u32).div_ceil(4);
                let sk = if m <= 4 {
                    "qsc_q6kp_screen_m4"
                } else if m <= 8 {
                    "qsc_q6kp_screen_m8"
                } else {
                    "qsc_q6kp_screen_m16"
                };
                kernels.launch(sk, &pdl_cfg([gm, 1, 1], [128, 1, 1], stream, true), &mut sa)?;
            }
            kernels.launch("qsc_q6kp_seed", &pdl_cfg([m as u32, 1, 1], [32, 1, 1], stream, true), &mut sa)?;
            kernels.launch("qsc_q6kp_rescore", &pdl_cfg([kernels.sm_count.max(36), m as u32, 1], [128, 1, 1], stream, true), &mut sa)?;
            kernels.launch("qsc_q6kp_finalize", &pdl_cfg([1, 1, 1], [32, 1, 1], stream, true), &mut sa)?;
        }
        Ok(())
    }

    pub fn upload_full(
        ctx: &Context,
        sc: &Sidecar,
        name: &str,
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        let cols = e.dims[0] as usize;
        let rows = e.rows as usize;
        let out = Self::from_host_streams(ctx, e.canonical, sc.codes(e), sc.params(e), rows, cols, scalar_scale)?;
        if dontneed {
            sc.advise_dontneed(e);
        }
        Ok(out)
    }

    pub fn upload_submatrix(
        ctx: &Context,
        sc: &Sidecar,
        name: &str,
        row0: usize,
        n_rows: usize,
        col0: usize,
        n_cols: usize,
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        let total_cols = e.dims[0] as usize;
        let (canon, c_bytes, p_bytes) =
            slice_qsc_submatrix_host(sc, e, total_cols, row0, n_rows, col0, n_cols)?;
        let out = Self::from_host_streams(ctx, canon, &c_bytes, &p_bytes, n_rows, n_cols, scalar_scale)?;
        if dontneed {
            sc.advise_dontneed(e);
        }
        Ok(out)
    }

    /// Merge multiple row-sliced `.qsc` tensors of identical `(Canonical, cols)` into one contiguous `QscLinear`
    /// (e.g. Flint `[Q ; K ; V]` or `[gate ; up]` when their `.scale` scalars match).
    pub fn upload_merged_rows(
        ctx: &Context,
        sc: &Sidecar,
        parts: &[(&str, usize, usize)], // (tensor_name, row0, n_rows)
        cols: usize,
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Option<Self>> {
        if parts.is_empty() {
            return Ok(None);
        }
        let first_e = sc.tensor(parts[0].0).with_context(|| format!("missing .qsc tensor {}", parts[0].0))?;
        let canon = first_e.canonical;
        for &(name, _, _) in &parts[1..] {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            if e.canonical != canon || e.dims[0] as usize != cols {
                return Ok(None);
            }
        }
        let mut all_c = Vec::new();
        let mut all_p = Vec::new();
        let mut total_rows = 0usize;
        for &(name, row0, n_rows) in parts {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            let (c, cb, pb) = slice_qsc_submatrix_host(sc, e, cols, row0, n_rows, 0, cols)?;
            if c != canon {
                return Ok(None);
            }
            all_c.extend_from_slice(&cb);
            all_p.extend_from_slice(&pb);
            total_rows += n_rows;
            if dontneed {
                sc.advise_dontneed(e);
            }
        }
        Ok(Some(Self::from_host_streams(
            ctx,
            canon,
            &all_c,
            &all_p,
            total_rows,
            cols,
            scalar_scale,
        )?))
    }

    /// Merge multiple multi-range row-sliced `.qsc` tensors of identical `(Canonical, cols)` into one contiguous `QscLinear`
    /// (e.g. Qwen3.5 GDN `[attn_qkv ; attn_gate]` and `[ssm_beta ; ssm_alpha]` with modulo TP=2 head ranges).
    pub fn upload_merged_row_ranges(
        ctx: &Context,
        sc: &Sidecar,
        parts: &[(&str, &[(usize, usize)])],
        cols: usize,
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Option<Self>> {
        if parts.is_empty() {
            return Ok(None);
        }
        let first_e = sc.tensor(parts[0].0).with_context(|| format!("missing .qsc tensor {}", parts[0].0))?;
        let canon = first_e.canonical;
        for &(name, _) in &parts[1..] {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            if e.canonical != canon || e.dims[0] as usize != cols {
                return Ok(None);
            }
        }
        let mut all_c = Vec::new();
        let mut all_p = Vec::new();
        let mut total_rows = 0usize;
        for &(name, ranges) in parts {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            for &(row0, n_rows) in ranges {
                let (c, cb, pb) = slice_qsc_submatrix_host(sc, e, cols, row0, n_rows, 0, cols)?;
                if c != canon {
                    return Ok(None);
                }
                all_c.extend_from_slice(&cb);
                all_p.extend_from_slice(&pb);
                total_rows += n_rows;
            }
            if dontneed {
                sc.advise_dontneed(e);
            }
        }
        Ok(Some(Self::from_host_streams(
            ctx,
            canon,
            &all_c,
            &all_p,
            total_rows,
            cols,
            scalar_scale,
        )?))
    }

    /// Concatenate multiple `(row0, n_rows)` slices from a `.qsc` entry (e.g. non-contiguous `TP=2` GDN heads).
    pub fn upload_row_ranges(
        ctx: &Context,
        sc: &Sidecar,
        name: &str,
        row_ranges: &[(usize, usize)],
        col0: usize,
        n_cols: usize,
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Self> {
        ensure!(!row_ranges.is_empty(), "{name}: empty row_ranges");
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        let total_cols = e.dims[0] as usize;
        let mut canon_opt: Option<Canonical> = None;
        let mut c_all = Vec::new();
        let mut p_all = Vec::new();
        let mut total_rows = 0usize;
        for &(r0, nr) in row_ranges {
            if nr == 0 {
                continue;
            }
            let (c_sub, cb, pb) = slice_qsc_submatrix_host(sc, e, total_cols, r0, nr, col0, n_cols)?;
            if let Some(prev) = canon_opt {
                ensure!(prev == c_sub, "{name}: mismatched canonical across row ranges ({prev:?} vs {c_sub:?})");
            } else {
                canon_opt = Some(c_sub);
            }
            c_all.extend_from_slice(&cb);
            p_all.extend_from_slice(&pb);
            total_rows += nr;
        }
        let canon = canon_opt.unwrap_or(e.canonical);
        let out = Self::from_host_streams(ctx, canon, &c_all, &p_all, total_rows, n_cols, scalar_scale)?;
        if dontneed {
            sc.advise_dontneed(e);
        }
        Ok(out)
    }

    /// Concatenate multiple block-aligned `(col0, n_cols)` `K`-ranges per row from a `.qsc` entry
    /// (e.g. `TP=2` GDN `ssm_out` slicing `[0..1024) ∪ [2048..3072)` or `[1024..2048) ∪ [3072..4096)`).
    pub fn upload_col_ranges(
        ctx: &Context,
        sc: &Sidecar,
        name: &str,
        row0: usize,
        n_rows: usize,
        col_ranges: &[(usize, usize)],
        scalar_scale: Option<f32>,
        dontneed: bool,
    ) -> Result<Self> {
        ensure!(!col_ranges.is_empty(), "{name}: empty col_ranges");
        if col_ranges.len() == 1 {
            let (c0, nc) = col_ranges[0];
            return Self::upload_submatrix(ctx, sc, name, row0, n_rows, c0, nc, scalar_scale, dontneed);
        }
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        let total_cols = e.dims[0] as usize;
        let c = e.canonical;
        let be = c.block_elems() as usize;
        ensure!(total_cols % be == 0, "{name}: cols {total_cols} not divisible by {be}");
        ensure!(row0 + n_rows <= e.rows as usize, "{name}: row slice out of range");

        let total_slice_cols: usize = col_ranges.iter().map(|&(_, nc)| nc).sum();
        let all_aligned = col_ranges.iter().all(|&(c0, nc)| c0 % be == 0 && nc % be == 0);
        let (cpb, ppb) = stream_bytes_per_block(c);
        let blocks_per_row = total_cols / be;
        let src_c = sc.codes(e);
        let src_p = sc.params(e);

        let (out_canon, c_bytes, p_bytes) = if all_aligned {
            let out_bpr = total_slice_cols / be;
            let mut dst_c = Vec::with_capacity(n_rows * out_bpr * cpb);
            let mut dst_p = Vec::with_capacity(n_rows * out_bpr * ppb);
            let row_cs = blocks_per_row * cpb;
            let row_ps = blocks_per_row * ppb;
            for r in row0..(row0 + n_rows) {
                for &(c0, nc) in col_ranges {
                    let b0 = c0 / be;
                    let nb = nc / be;
                    let cs = r * row_cs + b0 * cpb;
                    dst_c.extend_from_slice(&src_c[cs..cs + nb * cpb]);
                    if ppb > 0 {
                        let ps = r * row_ps + b0 * ppb;
                        dst_p.extend_from_slice(&src_p[ps..ps + nb * ppb]);
                    }
                }
            }
            (c, dst_c, dst_p)
        } else {
            ensure!(total_slice_cols % 32 == 0, "{name}: unaligned col_ranges sum {total_slice_cols} % 32 != 0");
            let bb = c.block_bytes() as usize;
            let out_bpr = total_slice_cols / 32;
            let mut dst_c = Vec::with_capacity(n_rows * out_bpr * 32);
            let mut dst_p = Vec::with_capacity(n_rows * out_bpr * 2);
            let mut raw_blk = vec![0u8; bb];
            let mut row_f32 = vec![0.0f32; total_cols];
            let mut cat_f32 = Vec::with_capacity(total_slice_cols);
            for r in row0..(row0 + n_rows) {
                for b in 0..blocks_per_row {
                    let blk_idx = r * blocks_per_row + b;
                    rebuild_ggml_block(c, src_c, blk_idx * cpb, src_p, blk_idx * ppb, &mut raw_blk);
                    dequant_block(c, &raw_blk, &mut row_f32[b * be..(b + 1) * be]);
                }
                cat_f32.clear();
                for &(c0, nc) in col_ranges {
                    cat_f32.extend_from_slice(&row_f32[c0..c0 + nc]);
                }
                pack_f32_slice_to_q8(&cat_f32, &mut dst_c, &mut dst_p);
            }
            (Canonical::Q8, dst_c, dst_p)
        };

        let out = Self::from_host_streams(ctx, out_canon, &c_bytes, &p_bytes, n_rows, total_slice_cols, scalar_scale)?;
        if dontneed {
            sc.advise_dontneed(e);
        }
        Ok(out)
    }

    /// `IMMA.16832` prefill kernel (`64x128` / `128x128`) for canonical 32-element-subblock
    /// formats. Returns `(kernel, bn, bm)` (tile N, tile M).
    fn imma32_prefill_kernel(&self, use_bm64: bool, m: usize) -> Option<(&'static str, u32, u32)> {
        match (self.canonical, use_bm64) {
            (Canonical::Iq4Xs, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq4xs_64x128", 128u32, 64u32)),
            (Canonical::Iq4Xs, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq4xs_128x128", 128u32, 128u32)),
            (Canonical::Q4K, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q4k_64x128", 128u32, 64u32)),
            (Canonical::Q4K, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q4k_128x128", 128u32, 128u32)),
            (Canonical::Q5K, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q5k_64x128", 128u32, 64u32)),
            (Canonical::Q5K, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q5k_128x128", 128u32, 128u32)),
            (Canonical::Q6K, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q6k_64x128", 128u32, 64u32)),
            (Canonical::Q6K, false) if m >= 32 && (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q6k_128x128", 128u32, 128u32)),
            (Canonical::Q8, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q8_64x128", 128u32, 64u32)),
            (Canonical::Q8, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q8_128x128", 128u32, 128u32)),
            (Canonical::Iq3S, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq3s_64x128", 128u32, 64u32)),
            (Canonical::Iq3S, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq3s_128x128", 128u32, 128u32)),
            (Canonical::Iq3Xxs, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq3xxs_64x128", 128u32, 64u32)),
            (Canonical::Iq3Xxs, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq3xxs_128x128", 128u32, 128u32)),
            (Canonical::Iq4Nl, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_iq4nl_64x128", 128u32, 64u32)),
            (Canonical::Iq4Nl, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_iq4nl_128x128", 128u32, 128u32)),
            (Canonical::Q5_0, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q5_0_64x128", 128u32, 64u32)),
            (Canonical::Q5_0, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q5_0_128x128", 128u32, 128u32)),
            (Canonical::Q4_0, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q4_0_64x128", 128u32, 64u32)),
            (Canonical::Q4_0, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q4_0_128x128", 128u32, 128u32)),
            (Canonical::Q4_1, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q4_1_64x128", 128u32, 64u32)),
            (Canonical::Q4_1, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q4_1_128x128", 128u32, 128u32)),
            (Canonical::Q5_1, true) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q5_1_64x128", 128u32, 64u32)),
            (Canonical::Q5_1, false) if (self.cols & 63) == 0 => Some(("qsc_gemm_imma32_q5_1_128x128", 128u32, 128u32)),
            (Canonical::Iq2Xxs, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2xxs_64x128", 128u32, 64u32)),
            (Canonical::Iq2Xxs, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2xxs_128x128", 128u32, 128u32)),
            (Canonical::Iq1S, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq1s_64x128", 128u32, 64u32)),
            (Canonical::Iq1S, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq1s_128x128", 128u32, 128u32)),
            (Canonical::Iq2S, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2s_64x128", 128u32, 64u32)),
            (Canonical::Iq2S, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2s_128x128", 128u32, 128u32)),
            (Canonical::Iq2Xs, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2xs_64x128", 128u32, 64u32)),
            (Canonical::Iq2Xs, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq2xs_128x128", 128u32, 128u32)),
            (Canonical::Iq1M, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq1m_64x128", 128u32, 64u32)),
            (Canonical::Iq1M, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_iq1m_128x128", 128u32, 128u32)),
            (Canonical::Q3K, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q3k_64x128", 128u32, 64u32)),
            (Canonical::Q3K, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q3k_128x128", 128u32, 128u32)),
            (Canonical::Q2K, true) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q2k_64x128", 128u32, 64u32)),
            (Canonical::Q2K, false) if (self.cols & 255) == 0 => Some(("qsc_gemm_imma32_q2k_128x128", 128u32, 128u32)),
            (Canonical::Nvfp4, true) if (self.cols & 63) == 0 && !crate::runner::env_flag("LUNATIC_NVFP4_HMMA") => {
                Some(("qsc_gemm_imma32_nvfp4_64x128", 128u32, 64u32))
            }
            (Canonical::Nvfp4, false) if (self.cols & 63) == 0 && !crate::runner::env_flag("LUNATIC_NVFP4_HMMA") => {
                Some(("qsc_gemm_imma32_nvfp4_128x128", 128u32, 128u32))
            }
            _ => None,
        }
    }

    /// Small-M (`1..=16`) verify GEMM kernel with deterministic Split-K support for canonical
    /// formats, returned as `(kernel, split_mode_shift)`. The coalesced `_m{8,16}_tc` kernels
    /// (`qsc_gemm_imma32_coal_m_impl`) encode Split-K in `mode >> 16`, while the swap-AB
    /// `_m{8,16}` kernels (`qsc_gemm_imma32_smallm_impl`, used by `NVFP4`) use `mode >> 8`.
    /// Both write one FP32 partial plane per `blockIdx.y` at `out + plane * m * n`.
    pub fn verify_splitk_kernel(&self, m: usize) -> Option<(&'static str, u32)> {
        if m == 0 || m > 16 || self.nvfp4_rep_sm120 {
            return None;
        }
        let m8 = m <= 8;
        // Coalesced `BK=128` kernels (`cols % 128 == 0` keeps `n_bk = k / 128` exact).
        let coal = |name: &'static str| Some((name, 16u32));
        match self.canonical {
            // `qsc_gemm_imma32_q8_m{8,16}_tc` uses `BK = 256`, so `Q8` requires `cols % 256 == 0`.
            Canonical::Q8 if (self.cols & 255) == 0 => coal(if m8 { "qsc_gemm_imma32_q8_m8_tc" } else { "qsc_gemm_imma32_q8_m16_tc" }),
            Canonical::Q4K if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q4k_m8_tc" } else { "qsc_gemm_imma32_q4k_m16_tc" }),
            Canonical::Q5K if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q5k_m8_tc" } else { "qsc_gemm_imma32_q5k_m16_tc" }),
            Canonical::Q6K if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q6k_m8_tc" } else { "qsc_gemm_imma32_q6k_m16_tc" }),
            Canonical::Q4_0 if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q4_0_m8_tc" } else { "qsc_gemm_imma32_q4_0_m16_tc" }),
            Canonical::Q4_1 if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q4_1_m8_tc" } else { "qsc_gemm_imma32_q4_1_m16_tc" }),
            Canonical::Q5_0 if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q5_0_m8_tc" } else { "qsc_gemm_imma32_q5_0_m16_tc" }),
            Canonical::Q5_1 if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q5_1_m8_tc" } else { "qsc_gemm_imma32_q5_1_m16_tc" }),
            Canonical::Iq4Nl if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq4nl_m8_tc" } else { "qsc_gemm_imma32_iq4nl_m16_tc" }),
            Canonical::Iq4Xs if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq4xs_m8_tc" } else { "qsc_gemm_imma32_iq4xs_m16_tc" }),
            Canonical::Iq3S if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq3s_m8_tc" } else { "qsc_gemm_imma32_iq3s_m16_tc" }),
            Canonical::Iq3Xxs if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq3xxs_m8_tc" } else { "qsc_gemm_imma32_iq3xxs_m16_tc" }),
            Canonical::Iq2S if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq2s_m8_tc" } else { "qsc_gemm_imma32_iq2s_m16_tc" }),
            Canonical::Iq2Xs if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq2xs_m8_tc" } else { "qsc_gemm_imma32_iq2xs_m16_tc" }),
            Canonical::Iq2Xxs if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq2xxs_m8_tc" } else { "qsc_gemm_imma32_iq2xxs_m16_tc" }),
            Canonical::Iq1S if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq1s_m8_tc" } else { "qsc_gemm_imma32_iq1s_m16_tc" }),
            Canonical::Iq1M if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_iq1m_m8_tc" } else { "qsc_gemm_imma32_iq1m_m16_tc" }),
            Canonical::Q2K if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q2k_m8_tc" } else { "qsc_gemm_imma32_q2k_m16_tc" }),
            Canonical::Q3K if (self.cols & 127) == 0 => coal(if m8 { "qsc_gemm_imma32_q3k_m8_tc" } else { "qsc_gemm_imma32_q3k_m16_tc" }),
            // Swap-AB (`BK=64`) kernel: `NVFP4` has no coalesced `_tc` variant.
            Canonical::Nvfp4 if (self.cols & 63) == 0 => Some((
                if m8 { "qsc_gemm_imma32_nvfp4_m8" } else { "qsc_gemm_imma32_nvfp4_m16" },
                8u32,
            )),
            _ => None,
        }
    }

    /// Deterministic Split-K launch of [`Self::verify_splitk_kernel`]: `split_k` FP32 partial
    /// planes are written to `partials_ptr` and reduced (fixed plane order) into `out_ptr` with
    /// `out_mode` (`0` = BF16, `1` = F32). Returns `Ok(false)` when no split kernel applies, in
    /// which case the caller falls back to `launch_prequant`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_verify_splitk(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8: u64,
        x_ds: u64,
        out_ptr: u64,
        out_mode: i32,
        partials_ptr: u64,
        m: usize,
        split_k: usize,
    ) -> Result<bool> {
        let Some((kname, shift)) = self.verify_splitk_kernel(m) else {
            return Ok(false);
        };
        if self.rows == 0 || self.q6kp_lo2_off > 0 || self.q4kp_lo2_off > 0 || self.nvfp4_rep_sm120 || x_q8 == 0 {
            return Ok(false);
        }
        let step = if shift == 8 { 64 } else { 128 };
        let n_ksteps = self.cols / step;
        if n_ksteps < 2 {
            return Ok(false);
        }
        let split_k = split_k.min(n_ksteps).min(255);
        if split_k < 2 {
            return Ok(false);
        }
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_q8,
            x_q8_ds: x_ds,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: partials_ptr,
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 1 | ((split_k as i32) << shift),
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 1,
        };
        let grid = [(self.rows as u32).div_ceil(64), split_k as u32, 1];
        unsafe {
            kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la)?;
        }
        let total = m * self.rows;
        let mut ra = QscSplitKReduceArgs {
            partials: partials_ptr,
            out: out_ptr,
            total_elems: total as i32,
            split_k: split_k as i32,
            mode: out_mode,
            unpadded_n: 0,
            n: self.rows as i32,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "qsc_splitk_reduce_f32",
                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut ra,
            )?;
        }
        Ok(true)
    }

    /// Drafter-scoped `Q8_0` Split-K GEMM helper (`GlimmerDFlash2Cuda` conv/selector projections only).
    /// Leaves global `QscLinear::launch_prequant_ex` untouched so `/v1/decisions` `0.00000000` batch
    /// invariance across `Q8_0` target models cannot change across `m`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_df2_q8_splitk(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        m: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        if m >= 128
            && x_bf16_ptr != 0
            && kernels.sm.has_nvfp4_hw()
            && !crate::runner::env_flag("LUNATIC_NO_DF2_MXFP8")
        {
            if let (Some((w_fp8, ws_ue8)), Some((sp_ptr, sp_bytes))) =
                (&self.mxfp8_q8_sm120, splitk_scratch.filter(|&(p, _)| p != 0))
            {
                let m_pad8 = (m + 7) & !7;
                let fp8_bytes = (m_pad8 * self.cols + 255) & !255;
                let ue8_bytes = (m_pad8 * (self.cols / 16) + 255) & !255;
                let x_need = fp8_bytes + ue8_bytes;
                if sp_bytes >= x_need {
                    let x_fp8_ptr = sp_ptr;
                    let x_ue8_ptr = sp_ptr + fp8_bytes as u64;
                    let rem_ptr = sp_ptr + x_need as u64;
                    let rem_bytes = sp_bytes - x_need;
                    let mut qa = QscQuantXArgs {
                        x_bf16: x_bf16_ptr,
                        x_q8: x_fp8_ptr,
                        x_ds: x_ue8_ptr,
                        rows: m as i32,
                        cols: self.cols as i32,
                    };
                    let q_threads = if self.cols > 16_384 { 512u32 } else { 256u32 };
                    unsafe {
                        kernels.launch(
                            "qsc_quant_x_mxfp8_sm120",
                            &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream),
                            &mut qa,
                        )?;
                    }
                    let gn = (self.rows as u32).div_ceil(128);
                    let gm = (m as u32).div_ceil(128);
                    let tiles = gn.saturating_mul(gm);
                    let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                    let wave = kernels.sm_count.saturating_mul(2);
                    let want_sk = if tiles < wave {
                        (wave / tiles.max(1)).clamp(1, max_sk)
                    } else {
                        1u32
                    };
                    let plane = m.saturating_mul(self.rows).saturating_mul(4);
                    let sk = if want_sk > 1 && plane > 0 && rem_bytes >= plane * want_sk as usize {
                        want_sk
                    } else {
                        1u32
                    };
                    let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") { 0 } else { 0x10000 };
                    let mut ga = QscLinearArgs {
                        codes: w_fp8.ptr(),
                        params: ws_ue8.ptr(),
                        x: x_fp8_ptr,
                        x_q8_ds: x_ue8_ptr,
                        tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                        out: if sk > 1 { rem_ptr } else { out_ptr },
                        m: m as i32,
                        n: self.rows as i32,
                        k: self.cols as i32,
                        fmt: self.fmt,
                        mode: 1 | ((sk as i32) << 8) | l2_swizzle,
                        softcap: 0.0,
                        unpadded_n: 0,
                        x_is_q8: 0,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                            &LaunchConfig::new([gm, gn, sk], [256, 1, 1], stream),
                            &mut ga,
                        )?;
                    }
                    if sk > 1 {
                        let total = (m * self.rows) as i32;
                        let mut ra = QscSplitKReduceArgs {
                            partials: rem_ptr,
                            out: out_ptr,
                            total_elems: total,
                            split_k: sk as i32,
                            mode: 1,
                            unpadded_n: 0,
                            n: self.rows as i32,
                            softcap: 0.0,
                        };
                        unsafe {
                            kernels.launch(
                                "qsc_splitk_reduce_f32",
                                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                                &mut ra,
                            )?;
                        }
                    }
                    return Ok(());
                }
            }
        }
        if m > 32
            && self.rows >= 256
            && self.canonical == Canonical::Q8
            && self.cols >= 1024
            && (self.cols & 255) == 0
            && x_q8_ptr != 0
            && x_ds_ptr != 0
            && kernels.sm.has_imma_s8()
            && !crate::runner::env_flag("LUNATIC_NO_DF2_Q8_SPLITK")
        {
            if let Some((sp_ptr, sp_bytes)) = splitk_scratch.filter(|&(p, _)| p != 0) {
                let target_ctas = (kernels.sm_count as usize).saturating_mul(2);
                let gn128 = self.rows.div_ceil(128);
                let gm128 = m.div_ceil(128);
                let use_bm64 = m <= 64
                    || (m <= 256
                        && kernels.sm_count <= 48
                        && gn128.saturating_mul(gm128) < kernels.sm_count as usize);
                let bm = if use_bm64 { 64 } else { 128 };
                let ctas = gn128 * m.div_ceil(bm);
                if ctas < target_ctas {
                    let want_sk = target_ctas.div_ceil(ctas.max(1)).clamp(2, 8);
                    if self.try_launch_prefill_splitk(
                        kernels, stream, x_q8_ptr, x_ds_ptr, out_ptr, m, 1, sp_ptr, sp_bytes, want_sk,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
        let eff_bf16 = if x_q8_ptr != 0 && x_ds_ptr != 0 { 0 } else { x_bf16_ptr };
        self.launch_prequant_ex(
            kernels, stream, eff_bf16, x_q8_ptr, x_ds_ptr, out_ptr, m, 1, 0.0, 0, splitk_scratch,
        )
    }

    /// Deterministic Split-K prefill GEMM for canonical quantized weights (`m >= 17`).
    /// Mirrors the `IMMA.16832` prefill dispatch, but takes an explicit `split_k` instead of the
    /// `mode == 1`-gated [`compute_prefill_split_k`] heuristic, so BF16-output TP callers can
    /// fill the GPU on short prefill grids (e.g. narrow `attn_k` / `attn_v` shards).
    /// Returns `Ok(false)` when no split-capable kernel matches.
    #[allow(clippy::too_many_arguments)]
    pub fn try_launch_prefill_splitk(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_q8: u64,
        x_ds: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        partials_ptr: u64,
        partials_bytes: usize,
        split_k: usize,
    ) -> Result<bool> {
        if m < 17
            || split_k < 2
            || self.rows == 0
            || x_q8 == 0
            || !kernels.sm.has_imma_s8()
            || self.q6kp_lo2_off > 0
            || self.q4kp_lo2_off > 0
        {
            return Ok(false);
        }
        let gn128 = (self.rows as u32).div_ceil(128);
        let gm128 = (m as u32).div_ceil(128);
        let use_bm64 = m >= 17
            && (m <= 64 || (m <= 256 && kernels.sm_count <= 48 && gn128.saturating_mul(gm128) < kernels.sm_count))
            && !crate::runner::env_flag("LUNATIC_NO_PF_64X128");
        let Some((kname, bn, bm)) = self.imma32_prefill_kernel(use_bm64, m) else {
            return Ok(false);
        };
        let plane_bytes = m.saturating_mul(self.rows).saturating_mul(4);
        if plane_bytes == 0 || partials_ptr == 0 {
            return Ok(false);
        }
        let fit = (partials_bytes / plane_bytes).min(255);
        let split_k = split_k.min(fit).min(((self.cols / 128).max(1) / 2).clamp(1, 8));
        if split_k < 2 {
            return Ok(false);
        }
        let gn = (self.rows as u32).div_ceil(bn);
        let gm = (m as u32).div_ceil(bm);
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_q8,
            x_q8_ds: x_ds,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: partials_ptr,
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 1 | ((split_k as i32) << 8),
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 1,
        };
        unsafe {
            kernels.launch(
                kname,
                &LaunchConfig::new([gm, gn, split_k as u32], [256, 1, 1], stream),
                &mut la,
            )?;
        }
        let total = m * self.rows;
        let mut ra = QscSplitKReduceArgs {
            partials: partials_ptr,
            out: out_ptr,
            total_elems: total as i32,
            split_k: split_k as i32,
            mode,
            unpadded_n: 0,
            n: self.rows as i32,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "qsc_splitk_reduce_f32",
                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut ra,
            )?;
        }
        Ok(true)
    }

    /// Shared prefill Tensor-Core helper:
    /// 1. Full-rate `284 TOPS` `IMMA.16832.S32.S8` (`128x128x128`, L2-swizzled `[gm, gn, split_k]`)
    ///    for 32-elem-subblock quantized formats (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`).
    /// 2. Exact FP32-accumulated `HMMA.16816.F32.BF16` (`128x128x64`, L2-swizzled `[gm, gn, split_k]`) for
    ///    16-elem-subblock / dense formats (`NVFP4`, `Q6_K`, `BF16`, `F16`, `F32`) with zero overflow.
    /// When `split_k > 1`, writes contiguous partial planes into `splitk_scratch` and reduces deterministically
    /// via `qsc_splitk_reduce_f32` (zero FP32 `atomicAdd`); clamps `split_k = 1` when no scratch fits.
    #[allow(clippy::too_many_arguments)]
    fn try_launch_hmma_prefill(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        mut la: QscLinearArgs,
        allow_w4a4_sm120: bool,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        if m < 9 || !kernels.sm.has_imma_s8() {
            return Ok(false);
        }
        // Swap-AB `IMMA.16832 / 16816` verify/drafter kernel for `9 <= m <= 16` (`BM = 16, BN = 64`, deterministic `split_k = 1`!)
        if m <= 16 && la.x_is_q8 != 0 && self.rows >= 256 && self.rows <= 262_144 {
            let km16 = match self.canonical {
                Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_nvfp4_m16"),
                Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q4k_m16"),
                Canonical::Q8 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q8_m16"),
                Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq4xs_m16"),
                _ => None,
            };
            if let Some(kname) = km16 {
                let gn = (self.rows as u32).div_ceil(64);
                la.mode = mode | (1 << 8);
                unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gn, 1, 1], [128, 1, 1], stream), &mut la)?;
                }
                return Ok(true);
            }
        }
        let clamp_sk = |raw_sk: u32| -> (u32, u64) {
            if raw_sk <= 1 {
                return (1, out_ptr);
            }
            let Some((sp_ptr, sp_bytes)) = splitk_scratch else {
                return (1, out_ptr);
            };
            let plane_bytes = m.saturating_mul(self.rows).saturating_mul(4);
            if plane_bytes == 0 || sp_ptr == 0 {
                return (1, out_ptr);
            }
            let fit = (sp_bytes / plane_bytes).min(raw_sk as usize) as u32;
            if fit > 1 {
                (fit, sp_ptr)
            } else {
                (1, out_ptr)
            }
        };
        let unpadded_n = la.unpadded_n;
        let softcap = la.softcap;
        let reduce_sk = |sp_ptr: u64, sk: u32| -> Result<()> {
            let total = (m * self.rows) as i32;
            let mut ra = QscSplitKReduceArgs {
                partials: sp_ptr,
                out: out_ptr,
                total_elems: total,
                split_k: sk as i32,
                mode,
                unpadded_n,
                n: self.rows as i32,
                softcap,
            };
            unsafe {
                kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut ra,
                )
            }
        };

        // 1. Full-rate `IMMA.16832/16816.S32.S8` (`128x128`, magic-seeded zero-`I2FP`, lossless W4A8!)
        let force_nvfp4_w4a4 = self.canonical == Canonical::Nvfp4
            && kernels.sm.has_nvfp4_hw()
            && x_bf16_ptr != 0
            && (self.cols & 63) == 0
            && (la.x_is_q8 == 0 || allow_w4a4_sm120 || crate::runner::env_flag("LUNATIC_NVFP4_DENSE_W4A4"))
            && !crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4");
        if la.x_is_q8 != 0 && !force_nvfp4_w4a4 {
            let gn128 = (self.rows as u32).div_ceil(128);
            let gm128 = (m as u32).div_ceil(128);
            let use_bm64 = m >= 17
                && (m <= 64 || (m <= 256 && kernels.sm_count <= 48 && gn128.saturating_mul(gm128) < kernels.sm_count))
                && !crate::runner::env_flag("LUNATIC_NO_PF_64X128");
            let kimma32 = self.imma32_prefill_kernel(use_bm64, m);
            if let Some((kname, bn, bm)) = kimma32 {
                let gn = (self.rows as u32).div_ceil(bn);
                let gm = (m as u32).div_ceil(bm);
                let max_sk = ((self.cols / 128).max(1) / 2).clamp(1, 8) as u32;
                // Keep Split-K based on 128-token M-tiles (`gm128`) so `64x128` is 100% bit-identical to `128x128`!
                let raw_sk = compute_prefill_split_k(gn, gm128, max_sk, kernels.sm_count, mode);
                let (split_k, gemm_out) = clamp_sk(raw_sk);
                la.out = gemm_out;
                la.mode = (if split_k > 1 { 1 } else { mode }) | ((split_k as i32) << 8);
                unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gm, gn, split_k], [256, 1, 1], stream), &mut la)?;
                }
                if split_k > 1 {
                    reduce_sk(gemm_out, split_k)?;
                }
                return Ok(true);
            }
        }
        if m < 16 {
            return Ok(false);
        }

        if x_bf16_ptr == 0 {
            return Ok(false);
        }
        // 1b. Native Blackwell `sm_120a` `m16n8k64` `NVFP4` (`OMMA.SF` W4A4 when `x_q8 == 0` or `LUNATIC_NVFP4_DENSE_W4A4=1`)
        if force_nvfp4_w4a4 {
            let gn = (self.rows as u32).div_ceil(128);
            let gm = (m as u32).div_ceil(128);
            let max_sk = ((self.cols / 64) / 4).clamp(1, 4) as u32;
            let raw_sk = compute_prefill_split_k(gn, gm, max_sk, kernels.sm_count, mode);
            let (split_k, gemm_out) = clamp_sk(raw_sk);
            la.x = x_bf16_ptr;
            la.x_q8_ds = 0;
            la.x_is_q8 = 0;
            la.out = gemm_out;
            la.mode = (if split_k > 1 { 1 } else { mode }) | ((split_k as i32) << 8);
            unsafe {
                kernels.launch("qsc_gemm_nvfp4_sm120_128x128", &LaunchConfig::new([gm, gn, split_k], [256, 1, 1], stream), &mut la)?;
            }
            if split_k > 1 {
                reduce_sk(gemm_out, split_k)?;
            }
            return Ok(true);
        }
        // 2. Exact FP32-acc `HMMA.16816.F32.BF16` (`128x128x64`, L2-swizzled `[gm, gn, split_k]`, zero overflow!)
        let khmma = match self.canonical {
            Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemm_hmma_bf16_nvfp4_128x128"),
            Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_hmma_bf16_iq4xs_128x128"),
            Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_hmma_bf16_q4k_128x128"),
            Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemm_hmma_bf16_q5k_128x128"),
            Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemm_hmma_bf16_q6k_128x128"),
            Canonical::Q8 if (self.cols & 63) == 0 => Some("qsc_gemm_hmma_bf16_q8_128x128"),
            Canonical::Bf16 if (self.cols & 63) == 0 => Some("qsc_gemm_hmma_bf16_bf16_128x128"),
            Canonical::F16 if (self.cols & 63) == 0 => Some("qsc_gemm_hmma_bf16_f16_128x128"),
            Canonical::F32 if (self.cols & 63) == 0 => Some("qsc_gemm_hmma_bf16_f32_128x128"),
            _ => None,
        };
        if let Some(kname) = khmma {
            let gn = (self.rows as u32).div_ceil(128);
            let gm = (m as u32).div_ceil(128);
            let max_sk = ((self.cols / 64) / 4).clamp(1, 4) as u32;
            let raw_sk = compute_prefill_split_k(gn, gm, max_sk, kernels.sm_count, mode);
            let (split_k, gemm_out) = clamp_sk(raw_sk);
            la.x = x_bf16_ptr;
            la.x_q8_ds = 0;
            la.x_is_q8 = 0;
            la.out = gemm_out;
            la.mode = (if split_k > 1 { 1 } else { mode }) | ((split_k as i32) << 8);
            unsafe {
                kernels.launch(kname, &LaunchConfig::new([gm, gn, split_k], [256, 1, 1], stream), &mut la)?;
            }
            if split_k > 1 {
                reduce_sk(gemm_out, split_k)?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Deterministic Split-K `M == 1` GEMV writing `split_k` contiguous partial planes `[split_k, rows]` (`f32`)
    /// into `out_ptr` (saturates 170-SM RTX 5090 on narrow long-K matrices like `hc_down [260, 8192]`).
    /// Returns `Ok(true)` if launched, `Ok(false)` if format/alignment is unsupported (caller falls back to `launch_prequant`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_launch_m1_splitk(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        split_k: usize,
    ) -> Result<bool> {
        if self.rows == 0 || self.cols == 0 || split_k < 2 || self.q6kp_lo2_off > 0 || self.q4kp_lo2_off > 0 {
            return Ok(false);
        }
        let is_scalar = matches!(self.canonical, Canonical::Bf16 | Canonical::F32);
        let kname = match self.canonical {
            Canonical::Iq4Xs if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq4xs_m1_sk"),
            Canonical::Q4K if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_q4k_m1_sk"),
            Canonical::Q5K if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_q5k_m1_sk"),
            Canonical::Q6K if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_q6k_m1_sk"),
            Canonical::Q8 if (self.cols & 31) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_q8_m1_sk"),
            Canonical::Iq3S if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq3s_m1_sk"),
            Canonical::Iq3Xxs if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq3xxs_m1_sk"),
            Canonical::Iq2S if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq2s_m1_sk"),
            Canonical::Iq2Xxs if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq2xxs_m1_sk"),
            Canonical::Iq4Nl if (self.cols & 31) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_iq4nl_m1_sk"),
            Canonical::Q3K if (self.cols & 255) == 0 && (self.cols / 32) >= split_k => Some("qsc_gemv_q3k_m1_sk"),
            Canonical::Bf16 if x_bf16_ptr != 0 && (self.cols & 7) == 0 && (self.cols / 8) >= split_k => Some("qsc_gemv_bf16_m1_sk"),
            Canonical::F32 if x_bf16_ptr != 0 && (self.cols & 7) == 0 && (self.cols / 8) >= split_k => Some("qsc_gemv_f32_m1_sk"),
            _ => None,
        };
        let Some(kname) = kname else {
            return Ok(false);
        };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: if is_scalar { x_bf16_ptr } else { x_q8_ptr },
            x_q8_ds: if is_scalar { 0 } else { x_ds_ptr },
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: out_ptr,
            m: 1,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 1,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: i32::from(!is_scalar),
        };
        let grid = [(self.rows as u32).div_ceil(4), split_k as u32, 1];
        unsafe {
            kernels.launch(kname, &pdl_cfg(grid, [128, 1, 1], stream, true), &mut la)?;
        }
        Ok(true)
    }

    /// Batch-invariant prequant launch (used by `NemotronDecisionCuda`): locks ONE fixed kernel
    /// and a `(N, K)`-only `split_k` (independent of `m`!) so `Q = 1` and `Q = N` share identical
    /// accumulation trees (`0.000000` JevBench BAT invariance!) while saturating all SMs.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prequant_bat_invariant(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        if m == 0 || self.rows == 0 {
            return Ok(());
        }
        let is_scalar = matches!(self.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16);
        let (x_ptr, ds_ptr, x_is_q8) = if is_scalar {
            (x_bf16_ptr, 0, 0)
        } else {
            ensure!(self.cols % 16 == 0, "QscLinear cols {} must be divisible by 16", self.cols);
            (x_q8_ptr, x_ds_ptr, 1)
        };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_ptr,
            x_q8_ds: ds_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: out_ptr,
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8,
        };
        if !is_scalar && kernels.sm.has_imma_s8() && x_is_q8 != 0 {
            let kimma32 = match self.canonical {
                Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq4xs_128x128"),
                Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q4k_128x128"),
                Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q5k_128x128"),
                Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q6k_128x128"),
                Canonical::Q8 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q8_128x128"),
                Canonical::Q4_0 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q4_0_128x128"),
                Canonical::Q4_1 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q4_1_128x128"),
                Canonical::Q5_0 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q5_0_128x128"),
                Canonical::Q5_1 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q5_1_128x128"),
                Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3s_128x128"),
                Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3xxs_128x128"),
                Canonical::Iq4Nl if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_iq4nl_128x128"),
                Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xxs_128x128"),
                Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1s_128x128"),
                Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2s_128x128"),
                Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xs_128x128"),
                Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1m_128x128"),
                Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q3k_128x128"),
                Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q2k_128x128"),
                Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_nvfp4_128x128"),
                _ => None,
            };
            if let Some(kname) = kimma32 {
                let gn = (self.rows as u32).div_ceil(128);
                let gm = (m as u32).div_ceil(128);
                // Strictly `(N, K)`-dependent `split_k` (never depends on `m`!) so Q=1 and Q=N
                // accumulate in bit-identical order while saturating all SMs (narrow w_k/w_v/w_q/w_o/w_down AND w_gate/w_up)!
                let max_sk = ((self.cols / 128).max(1) / 2).clamp(1, 16) as u32;
                let want_sk = if gn <= 16 {
                    16u32.min(max_sk)
                } else if gn <= 32 {
                    8u32.min(max_sk)
                } else if gn <= 128 {
                    2u32.min(max_sk)
                } else {
                    1u32
                };
                let (sk, sp_ptr) = if want_sk > 1 {
                    if let Some((ptr, bytes)) = splitk_scratch {
                        let need = m.saturating_mul(self.rows).saturating_mul(4).saturating_mul(want_sk as usize);
                        if ptr != 0 && bytes >= need { (want_sk, ptr) } else { (1u32, out_ptr) }
                    } else { (1u32, out_ptr) }
                } else { (1u32, out_ptr) };
                la.out = sp_ptr;
                la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gm, gn, sk], [256, 1, 1], stream), &mut la)?;
                }
                if sk > 1 {
                    let total = (m * self.rows) as i32;
                    let mut ra = QscSplitKReduceArgs {
                        partials: sp_ptr,
                        out: out_ptr,
                        total_elems: total,
                        split_k: sk as i32,
                        mode,
                        unpadded_n: 0,
                        n: self.rows as i32,
                        softcap: 0.0,
                    };
                    unsafe {
                        kernels.launch("qsc_splitk_reduce_f32", &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream), &mut ra)?;
                    }
                }
                return Ok(());
            }
        }
        if is_scalar && (self.cols & 63) == 0 {
            let ksc = match self.canonical {
                Canonical::Bf16 => Some("qsc_gemm_hmma_bf16_bf16_128x128"),
                Canonical::F16 => Some("qsc_gemm_hmma_bf16_f16_128x128"),
                Canonical::F32 => Some("qsc_gemm_hmma_bf16_f32_128x128"),
                _ => None,
            };
            if let Some(kname) = ksc {
                let gn = (self.rows as u32).div_ceil(128);
                let gm = (m as u32).div_ceil(128);
                la.mode = mode | (1 << 8);
                return unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gm, gn, 1], [256, 1, 1], stream), &mut la)
                };
            }
        }
        let grid = [(self.rows as u32).div_ceil(64), (m as u32).div_ceil(32), 1];
        let kname = match self.canonical {
            Canonical::Nvfp4 => "qsc_gemm_imma_nvfp4_64x32",
            _ => "qsc_gemm_imma_64x32",
        };
        unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la) }
    }

    /// Launch using already-quantized `Q8_1_16` `(x_q8_ptr, x_ds_ptr)` (plus `x_bf16_ptr` for scalar weights),
    /// eliminating redundant `qsc_quant_x_q8_1_16` launches when multiple projections share one input!
    /// Uses `split_k = 1` (100% deterministic); call `launch_prequant_ex` with a dedicated scratch buffer
    /// to enable deterministic Split-K on narrow/medium prefill projections.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prequant(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<()> {
        self.launch_prequant_ex(
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            out_ptr,
            m,
            mode,
            softcap,
            unpadded_n,
            None,
        )
    }

    /// Like `launch_prequant`, with an optional per-stream FP32 partial buffer `(ptr, bytes)` for
    /// deterministic Split-K prefill reduction (`split_k` clamps cleanly to `1` if `None` or too small).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prequant_ex(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        self.launch_prequant_w4a4(
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            out_ptr,
            m,
            mode,
            softcap,
            unpadded_n,
            false,
            splitk_scratch,
        )
    }

    /// Returns whether `launch_prequant_w4a4` on a repacked `nvfp4_rep_sm120` matrix requires
    /// Whether a repacked Blackwell `NVFP4` linear needs Q8 activation quantization at batch `m`
    /// (assuming `splitk_scratch >= x_need` is provided when `W4A4` / `MXFP8` are used).
    /// On all Blackwell GPUs (`has_nvfp4_hw()`), `W4A16` covers `m <= 64` and `MXFP8` / `128x128`
    /// `W4A4` cover `m >= 65`, so Q8 activation quantization is never needed unless opted out.
    pub fn nvfp4_rep_needs_q8_for(kernels: &Kernels, _m: usize) -> bool {
        !kernels.sm.has_nvfp4_hw()
            || crate::runner::env_flag("LUNATIC_NO_W4A16_SM120")
            || crate::runner::env_flag("LUNATIC_NO_MXFP8_SM120")
            || crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4")
    }

    pub fn nvfp4_rep_needs_q8(sm: Sm, _m: usize) -> bool {
        !sm.has_nvfp4_hw()
            || crate::runner::env_flag("LUNATIC_NO_W4A16_SM120")
            || crate::runner::env_flag("LUNATIC_NO_MXFP8_SM120")
            || crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4")
    }

    /// Returns `Some((x_fp4_ptr, x_sf_ptr))` inside `splitk_scratch` when `launch_prequant_w4a4(..., allow_w4a4_sm120 = true)`
    /// will take the `sm_120a` `NVFP4` `W4A4` Tensor-Core path, allowing upstream kernels (SwiGLU / RMSNorm)
    /// to fuse activation quantization directly into `splitk_scratch` and pass `x_bf16_ptr = u64::MAX`.
    pub fn nvfp4_w4a4_prequant_layout(
        &self,
        kernels: &Kernels,
        m: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Option<(u64, u64)> {
        if m == 0
            || self.rows == 0
            || !self.nvfp4_rep_sm120
            || !kernels.sm.has_nvfp4_hw()
            || self.cols < 64
            || self.cols % 64 != 0
            || crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4")
            || crate::runner::env_flag("LUNATIC_NO_FUSED_NVFP4_QUANT")
        {
            return None;
        }
        let (sp_ptr, sp_bytes) = splitk_scratch?;
        let m_pad8 = (m + 7) & !7;
        let fp4_bytes = (m_pad8 * (self.cols / 2) + 255) & !255;
        let sf_and_outer = (m_pad8 * (self.cols / 16) + m_pad8 * 4 + 255) & !255;
        let x_need = fp4_bytes + sf_and_outer;
        if sp_ptr != 0 && sp_bytes >= x_need {
            Some((sp_ptr, sp_ptr + fp4_bytes as u64))
        } else {
            None
        }
    }

    /// Returns `true` when `w_ffn_gu` (`[2 * n_ff, h]`) can run the bit-identical fused `gate + up -> SwiGLU BF16`
    /// (`mode = 3`) epilogue into `[m, n_ff]` `BF16` on `Sm::Sm121a`.
    pub fn can_fused_gu_swiglu_bf16_sm121a(
        &self,
        kernels: &Kernels,
        m: usize,
        n_ff: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> bool {
        // `mode = 3` (fused gate+up SwiGLU) at `1..=32` is implemented only in `smallm64` (`Sm::Sm121a`);
        // `m >= 128` runs in `128x128`/`96x128` across all compact Blackwell GPUs (`Sm121a` and `<=64`-SM `Sm120a`).
        let small_ok = (1..=32).contains(&m)
            && kernels.sm == crate::runtime::Sm::Sm121a
            && !crate::runner::env_flag("LUNATIC_NO_W4A4_SMALLM64")
            && !crate::runner::env_flag("LUNATIC_W4A4_SMALLM128");
        self.nvfp4_rep_sm120
            && kernels.sm.has_nvfp4_hw()
            && (m >= 128 || (kernels.is_compact_blackwell() && small_ok))
            && self.rows == 2 * n_ff
            && self.rows >= 8192
            && self.rows.is_multiple_of(128)
            && self.nvfp4_w4a4_prequant_layout(kernels, m, splitk_scratch).is_some()
            && !crate::runner::env_flag("LUNATIC_NO_W4A4_SM120")
            && !crate::runner::env_flag("LUNATIC_NO_FUSED_GU_SWIGLU")
    }

    /// Returns `(x_fp4_ptr, x_sf_ptr)` in `splitk_scratch` for a two-term (`[2 * m, cols]`) `NVFP4` input.
    pub fn nvfp4_w4a4_2term_prequant_layout(
        &self,
        kernels: &Kernels,
        m: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Option<(u64, u64)> {
        if m == 0
            || !self.nvfp4_rep_sm120
            || !kernels.sm.has_nvfp4_hw()
            || (!kernels.is_compact_blackwell() && m < 128)
            || (self.cols % 64) != 0
            || crate::runner::env_flag("LUNATIC_NO_W4A4_SM120")
        {
            return None;
        }
        let m2_pad8 = ((m + 3) & !3) * 2;
        let fp4_bytes = (m2_pad8 * (self.cols / 2) + 255) & !255;
        let sf_and_outer = (m2_pad8 * (self.cols / 16) + m2_pad8 * 4 + 255) & !255;
        let x_need = fp4_bytes + sf_and_outer;
        let (sp_ptr, sp_bytes) = splitk_scratch?;
        if sp_ptr == 0 || sp_bytes < x_need {
            return None;
        }
        Some((sp_ptr, sp_ptr + fp4_bytes as u64))
    }

    /// Two-term (`x ≈ q0 + q1`) `NVFP4` `OMMA.SF.16864` GEMM writing `[m, rows]` `BF16` directly (`Sm::Sm121a`).
    /// Pass `x_bf16_ptr == u64::MAX` when `splitk_scratch` already holds pre-quantized 2-term `(x_fp4, x_sf)`.
    pub fn launch_nvfp4_w4a4_2term_bf16_out(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        out_bf16_ptr: u64,
        m: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        if m == 0 || self.rows == 0 {
            return Ok(true);
        }
        if !self.nvfp4_rep_sm120
            || !kernels.sm.has_nvfp4_hw()
            || (!kernels.is_compact_blackwell() && m < 128)
            || x_bf16_ptr == 0
            || (self.cols % 64) != 0
            || crate::runner::env_flag("LUNATIC_NO_W4A4_SM120")
        {
            return Ok(false);
        }
        let already_2term = x_bf16_ptr == u64::MAX;
        let m_pad4 = (m + 3) & !3;
        let m2 = m * 2;
        let m2_pad8 = m_pad4 * 2;
        let fp4_bytes = (m2_pad8 * (self.cols / 2) + 255) & !255;
        let sf_and_outer = (m2_pad8 * (self.cols / 16) + m2_pad8 * 4 + 255) & !255;
        let x_need = fp4_bytes + sf_and_outer;
        let Some((sp_ptr, sp_bytes)) = splitk_scratch else {
            return Ok(false);
        };
        if sp_ptr == 0 || sp_bytes < x_need {
            return Ok(false);
        }
        let use_pdl = false;
        let x_fp4_ptr = sp_ptr;
        let x_sf_ptr = sp_ptr + fp4_bytes as u64;
        if !already_2term {
            let mut qa = QscQuantXArgs {
                x_bf16: x_bf16_ptr,
                x_q8: x_fp4_ptr,
                x_ds: x_sf_ptr,
                rows: m as i32,
                cols: self.cols as i32,
            };
            let n_b64_q = self.cols / 64;
            let q_threads = if n_b64_q <= 128 {
                128u32
            } else if n_b64_q <= 256 {
                256u32
            } else if n_b64_q <= 320 {
                320u32
            } else {
                512u32
            };
            unsafe {
                kernels.launch(
                    "qsc_quant_x_nvfp4_2term_sm120",
                    &pdl_cfg([m_pad4 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                    &mut qa,
                )?;
            }
        }
        let use_128 = self.rows >= 8192;
        let (tile_m_sz, tile_n_sz, blk_threads, kname) = if use_128 {
            (128u32, 128u32, 256u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120")
        } else {
            (64u32, 64u32, 128u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_64x64_sm120")
        };
        let gm = (m2 as u32).div_ceil(tile_m_sz);
        let gn = (self.rows as u32).div_ceil(tile_n_sz);
        let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") { 0 } else { 0x10000 }
            | if crate::runner::env_flag("LUNATIC_NO_L2_FIFO") { 0x20000 } else { 0 };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_fp4_ptr,
            x_q8_ds: x_sf_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: out_bf16_ptr,
            m: m2 as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 4 | (1 << 8) | l2_swizzle,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 0,
        };
        unsafe {
            kernels.launch(
                kname,
                &pdl_cfg([gm, gn, 1], [blk_threads, 1, 1], stream, use_pdl),
                &mut la,
            )?;
        }
        Ok(true)
    }

    /// Two-term (`x ≈ q0 + q1`) fused `NVFP4` `OMMA.SF.16864` greedy argmax (`m >= 128` on `Sm::Sm121a`).
    /// Note: `part_vals_ptr` must hold at least `2 * m * ceil(rows / 128) * 4` bytes (satisfied by `d_arg_vals`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w4a4_2term_greedy_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        m: usize,
        part_vals_ptr: u64,
        out_ids_ptr: u64,
        unpadded_n: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<bool> {
        if m < 128
            || m > 512
            || self.rows == 0
            || !self.nvfp4_rep_sm120
            || !kernels.sm.has_nvfp4_hw()
            || x_bf16_ptr == 0
            || part_vals_ptr == 0
            || out_ids_ptr == 0
            || (self.cols % 64) != 0
            || crate::runner::env_flag("LUNATIC_NO_W4A4_SM120")
            || crate::runner::env_flag("LUNATIC_NO_2TERM_HEAD")
        {
            return Ok(false);
        }
        let valid_n = if unpadded_n > 0 { self.rows.min(unpadded_n) } else { self.rows };
        if valid_n == 0 {
            return Ok(false);
        }
        let m_pad4 = (m + 3) & !3;
        let m2 = m * 2;
        let m2_pad8 = m_pad4 * 2;
        let fp4_bytes = (m2_pad8 * (self.cols / 2) + 255) & !255;
        let sf_and_outer = (m2_pad8 * (self.cols / 16) + m2_pad8 * 4 + 255) & !255;
        let x_need = fp4_bytes + sf_and_outer;
        let Some((sp_ptr, sp_bytes)) = splitk_scratch else {
            return Ok(false);
        };
        if sp_ptr == 0 || sp_bytes < x_need {
            return Ok(false);
        }
        let x_fp4_ptr = sp_ptr;
        let x_sf_ptr = sp_ptr + fp4_bytes as u64;
        let mut qa = QscQuantXArgs {
            x_bf16: x_bf16_ptr,
            x_q8: x_fp4_ptr,
            x_ds: x_sf_ptr,
            rows: m as i32,
            cols: self.cols as i32,
        };
        let n_b64_q = self.cols / 64;
        let q_threads = if n_b64_q <= 128 {
            128u32
        } else if n_b64_q <= 256 {
            256u32
        } else if n_b64_q <= 320 {
            320u32
        } else {
            512u32
        };
        let use_pdl = false;
        unsafe {
            kernels.launch(
                "qsc_quant_x_nvfp4_2term_sm120",
                &pdl_cfg([m_pad4 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                &mut qa,
            )?;
        }
        let gm = (m2 as u32).div_ceil(128);
        let gn128 = (valid_n as u32).div_ceil(128);
        let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") { 0 } else { 0x10000 }
            | if crate::runner::env_flag("LUNATIC_NO_L2_FIFO") { 0x20000 } else { 0 };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_fp4_ptr,
            x_q8_ds: x_sf_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: part_vals_ptr,
            m: m2 as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 6 | (1 << 8) | l2_swizzle,
            softcap: 0.0,
            unpadded_n: unpadded_n as i32,
            x_is_q8: 0,
        };
        unsafe {
            kernels.launch(
                "qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120",
                &pdl_cfg([gm, gn128, 1], [256, 1, 1], stream, use_pdl),
                &mut la,
            )?;
        }
        let part_idxs_ptr = part_vals_ptr + ((m * gn128 as usize) * 4) as u64;
        let mut ha = crate::params::GlimmerHeadArgs {
            logits: 0,
            part_vals: part_vals_ptr,
            part_idxs: part_idxs_ptr,
            out_ids: out_ids_ptr,
            m: m as i32,
            vocab: valid_n as i32,
            num_parts: gn128 as i32,
            apply_in_place: 0,
            logit_scale: 1.0,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "gl_argmax_stage2",
                &pdl_cfg([m as u32, 1, 1], [256, 1, 1], stream, false),
                &mut ha,
            )?;
        }
        Ok(true)
    }

    /// Launch a repacked `nvfp4_rep_sm120` `W4A4` GEMM whose input was pre-quantized into `splitk_scratch`
    /// (via `nvfp4_w4a4_prequant_layout`) and write `BF16` (`base_mode == 0`) output directly.
    pub fn launch_prequant_nvfp4_bf16_out(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        out_bf16_ptr: u64,
        m: usize,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        self.launch_prequant_w4a4(
            kernels,
            stream,
            u64::MAX,
            0,
            0,
            out_bf16_ptr,
            m,
            0,
            0.0,
            0,
            true,
            splitk_scratch,
        )
    }

    /// Fused two-stage greedy `NVFP4` `W4A16` argmax (`1 <= m <= 32` on `Sm::Sm120a`, `1 <= m <= 64` on `Sm::Sm121a`, when `Split-K == 1`)
    /// without writing or re-reading `[m, vocab]` F32 `d_logits`. Returns `Ok(false)` when `Split-K > 1` or non-`NVFP4`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w4a16_greedy_argmax(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        m: usize,
        part_vals_ptr: u64,
        part_idxs_ptr: u64,
        out_ids_ptr: u64,
    ) -> Result<bool> {
        self.launch_nvfp4_w4a16_greedy_argmax_unpadded(
            kernels,
            stream,
            x_bf16_ptr,
            m,
            part_vals_ptr,
            part_idxs_ptr,
            out_ids_ptr,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w4a16_greedy_argmax_unpadded(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        m: usize,
        part_vals_ptr: u64,
        part_idxs_ptr: u64,
        out_ids_ptr: u64,
        unpadded_n: usize,
    ) -> Result<bool> {
        let w4a16_argmax_max_m = 512usize;
        if m == 0
            || m > w4a16_argmax_max_m
            || self.rows == 0
            || self.cols == 0
            || self.cols % 64 != 0
            || !self.nvfp4_rep_sm120
            || !kernels.sm.has_nvfp4_hw()
            || x_bf16_ptr == 0
            || part_vals_ptr == 0
            || part_idxs_ptr == 0
            || out_ids_ptr == 0
            || crate::runner::env_flag("LUNATIC_NO_W4A16_SM120")
            || crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4")
            || crate::runner::env_flag("LUNATIC_NO_FUSED_NVFP4_ARGMAX")
        {
            return Ok(false);
        }
        let valid_n = if unpadded_n > 0 { self.rows.min(unpadded_n) } else { self.rows };
        if valid_n == 0 {
            return Ok(false);
        }
        let gn128 = (valid_n as u32).div_ceil(128);
        let use_m96 = kernels.is_compact_blackwell()
            && (65..=192).contains(&m)
            && !crate::runner::env_flag("LUNATIC_NO_W4A16_M96");
        let use_m64 = !use_m96 && m > 32;
        let gm = if use_m96 {
            (m as u32).div_ceil(96)
        } else if use_m64 {
            (m as u32).div_ceil(64)
        } else {
            (m as u32).div_ceil(32)
        };
        let tiles = gn128.saturating_mul(gm);
        let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
        let sk_raw = kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).clamp(1, max_sk);
        let want_sk = if tiles >= kernels.sm_count.saturating_mul(2) {
            1u32
        } else if kernels.sm_count >= 128 {
            sk_raw.max(2.min(max_sk))
        } else if sk_raw == 1
            && tiles > kernels.sm_count
            && tiles < kernels.sm_count.saturating_mul(4)
            && !tiles.is_multiple_of(kernels.sm_count)
            && max_sk >= 2
        {
            2
        } else {
            sk_raw
        };
        if want_sk > 1 {
            return Ok(false);
        }
        let l2_swizzle = if (use_m96 || use_m64) && gm > 1 && !crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") {
            0x10000
        } else {
            0
        };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_bf16_ptr,
            x_q8_ds: part_idxs_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: part_vals_ptr,
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode: 5 | (1 << 8) | l2_swizzle,
            softcap: 0.0,
            unpadded_n: unpadded_n as i32,
            x_is_q8: 0,
        };
        let kname = if use_m96 {
            "qsc_gemm_nvfp4_w4a16_rep_m96_n128_sm120"
        } else if use_m64 {
            "qsc_gemm_nvfp4_w4a16_rep_m64_sm120"
        } else {
            "qsc_gemm_nvfp4_w4a16_rep_smallm_sm120"
        };
        unsafe {
            kernels.launch(
                kname,
                &pdl_cfg([gn128, gm, 1], [256, 1, 1], stream, false),
                &mut la,
            )?;
        }
        let mut ha = crate::params::GlimmerHeadArgs {
            logits: 0,
            part_vals: part_vals_ptr,
            part_idxs: part_idxs_ptr,
            out_ids: out_ids_ptr,
            m: m as i32,
            vocab: valid_n as i32,
            num_parts: gn128 as i32,
            apply_in_place: 0,
            logit_scale: 1.0,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "gl_argmax_stage2",
                &pdl_cfg([m as u32, 1, 1], [256, 1, 1], stream, false),
                &mut ha,
            )?;
        }
        Ok(true)
    }

    /// Like `launch_prequant_ex`, with caller-scoped `allow_w4a4_sm120` enabling Blackwell `OMMA.SF.16864`
    /// W4A4 NVFP4 prefill (`M > 16`) on QAT-trained FFN projections while keeping attention / `lm_head` W4A8/W4A16.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prequant_w4a4(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: usize,
        allow_w4a4_sm120: bool,
        splitk_scratch: Option<(u64, usize)>,
    ) -> Result<()> {
        if m == 0 || self.rows == 0 {
            return Ok(());
        }
        // A Q6KP/Q4KP-repacked matrix (`hi4`+`lo2` / `hi2`+`lo2` planar layout) is only decoded by
        // the `m <= 4` GEMV/screened-argmax dispatch; no other kernel understands the layout, so
        // refuse instead of silently decoding it as interleaved Q6_K/Q4_K.
        ensure!(
            (self.q6kp_lo2_off == 0 && self.q4kp_lo2_off == 0) || m <= 4,
            "Q6KP/Q4KP-repacked matrix supports m <= 4 only (got m={m})"
        );
        let is_scalar = matches!(self.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16);
        let (x_ptr, ds_ptr, x_is_q8) = if is_scalar {
            if x_bf16_ptr != 0 {
                (x_bf16_ptr, 0, 0)
            } else {
                (x_q8_ptr, x_ds_ptr, 1)
            }
        } else {
            ensure!(self.cols % 16 == 0, "QscLinear cols {} must be divisible by 16", self.cols);
            if x_q8_ptr != 0 {
                (x_q8_ptr, x_ds_ptr, 1)
            } else {
                (x_bf16_ptr, 0, 0)
            }
        };
        let mut la = QscLinearArgs {
            codes: self.codes.ptr(),
            params: self.params.as_ref().map_or(0, DeviceBuffer::ptr),
            x: x_ptr,
            x_q8_ds: ds_ptr,
            tensor_sc: self.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            out: out_ptr,
            m: m as i32,
            n: self.rows as i32,
            k: self.cols as i32,
            fmt: self.fmt,
            mode,
            softcap,
            unpadded_n: unpadded_n as i32,
            x_is_q8,
        };
        if self.q6kp_lo2_off > 0 && m <= 4 && la.x_is_q8 != 0 {
            let grid = [(self.rows as u32).div_ceil(4), 1, 1];
            return unsafe {
                kernels.launch("qsc_gemv_q6kp_m4", &pdl_cfg(grid, [128, 1, 1], stream, true), &mut la)
            };
        }
        // Fast warp-coalesced `sm_120a`/`sm_121a` pre-repacked `NVFP4` (`M = 1..=32` zero-barrier `smallm` + `M = 33..=64` single-sweep `m64` on `Sm121a`, opt-in 8-warp SMEM `smallm128`, and `M >= 65`/`256` 2-stage `cp.async.cg` `128x128`)!
        if self.nvfp4_rep_sm120 {
            let use_pdl = false;
            let is_sm121a = kernels.is_compact_blackwell();
            let w4a4_small_max_m = if is_sm121a { 64usize } else { 32usize };
            let w4a16_max_m = if is_sm121a
                && (crate::runner::env_flag("LUNATIC_W4A16_QKVG_VERIFY")
                    || crate::runner::env_flag("LUNATIC_W4A16_WO_VERIFY"))
            {
                192usize
            } else if is_sm121a && crate::runner::env_flag("LUNATIC_W4A4_M32_TILED") {
                16usize
            } else {
                64usize
            };
            let mxfp8_min_m = 65usize;
            let already_nvfp4 = x_bf16_ptr == u64::MAX;
            let want_w4a4 = allow_w4a4_sm120
                && kernels.sm.has_nvfp4_hw()
                && x_bf16_ptr != 0
                && !crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4");
            if want_w4a4 {
                let m_pad8 = (m + 7) & !7;
                let fp4_bytes = (m_pad8 * (self.cols / 2) + 255) & !255;
                let sf_and_outer = (m_pad8 * (self.cols / 16) + m_pad8 * 4 + 255) & !255;
                let x_need = fp4_bytes + sf_and_outer;
                if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                    if sp_ptr != 0 && sp_bytes >= x_need {
                        let x_fp4_ptr = sp_ptr;
                        let x_sf_ptr = sp_ptr + fp4_bytes as u64;
                        let rem_ptr = sp_ptr + x_need as u64;
                        let rem_bytes = sp_bytes - x_need;
                        if !already_nvfp4 {
                            let mut qa = QscQuantXArgs {
                                x_bf16: x_bf16_ptr,
                                x_q8: x_fp4_ptr,
                                x_ds: x_sf_ptr,
                                rows: m as i32,
                                cols: self.cols as i32,
                            };
                            let n_b64_q = self.cols / 64;
                            let q_threads = if n_b64_q <= 128 {
                                128u32
                            } else if n_b64_q <= 256 {
                                256u32
                            } else if n_b64_q <= 320 {
                                320u32
                            } else {
                                512u32
                            };
                            unsafe {
                                kernels.launch(
                                    "qsc_quant_x_nvfp4_sm120",
                                    &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                                    &mut qa,
                                )?;
                            }
                        }
                        la.x = x_fp4_ptr;
                        la.x_q8_ds = x_sf_ptr;
                        la.x_is_q8 = 0;
                        if m <= w4a4_small_max_m {
                            // On 48-SM integrated GB10 (`Sm121a`), zero-K-barrier 2-warp `smallm` (`1..=32`) and
                            // single-sweep `m64` (`33..=64`) avoid CTA-wide `cp.async` + `__syncthreads()` stalls
                            // and half-wave quantization (`39936 / 32 = 1248 = 48 * 26` exact waves vs `312 = 6.5` waves),
                            // beating `smallm128` by `-4.1 ms/rnd` on verify and `+1.02 tok/s` on `M=1`.
                            // Keep `smallm128` opt-in across all Blackwell targets (`LUNATIC_W4A4_SMALLM128=1`).
                            let use_smallm128 = crate::runner::env_flag("LUNATIC_W4A4_SMALLM128")
                                && !crate::runner::env_flag("LUNATIC_NO_W4A4_SMALLM128");
                            if use_smallm128 {
                                let gn128 = (self.rows as u32).div_ceil(128);
                                let gm32 = (m as u32).div_ceil(32);
                                let tiles = gn128.saturating_mul(gm32);
                                let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                                let sk_raw = kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).clamp(1, max_sk);
                                let want_sk = if kernels.sm_count >= 128 {
                                    sk_raw.max(2.min(max_sk))
                                } else if sk_raw == 1
                                    && tiles > kernels.sm_count
                                    && tiles < kernels.sm_count.saturating_mul(4)
                                    && !tiles.is_multiple_of(kernels.sm_count)
                                    && max_sk >= 2
                                {
                                    2
                                } else {
                                    sk_raw
                                };
                                let plane = m.saturating_mul(self.rows).saturating_mul(4);
                                let sk = if want_sk > 1 && plane > 0 && rem_bytes >= plane * want_sk as usize {
                                    want_sk
                                } else {
                                    1u32
                                };
                                la.out = if sk > 1 { rem_ptr } else { out_ptr };
                                la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                                unsafe {
                                    kernels.launch(
                                        "qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120",
                                        &pdl_cfg([gn128, gm32, sk], [256, 1, 1], stream, use_pdl),
                                        &mut la,
                                    )?;
                                }
                                if sk > 1 {
                                    let total = (m * self.rows) as i32;
                                    let mut ra = QscSplitKReduceArgs {
                                        partials: rem_ptr,
                                        out: out_ptr,
                                        total_elems: total,
                                        split_k: sk as i32,
                                        mode,
                                        unpadded_n: la.unpadded_n,
                                        n: self.rows as i32,
                                        softcap: la.softcap,
                                    };
                                    unsafe {
                                        kernels.launch(
                                            "qsc_splitk_reduce_f32",
                                            &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                                            &mut ra,
                                        )?;
                                    }
                                }
                                return Ok(());
                            }
                            let gn32 = (self.rows as u32).div_ceil(32);
                            let gn64 = (self.rows as u32).div_ceil(64);
                            // Keep `smallm64` strictly on `Sm::Sm121a` (`GB10`): on 16 GiB `Sm::Sm120a` cards
                            // its larger `M=32` Split-K scratch exceeds `rem_bytes` and drops `sk` from `2->1`,
                            // causing an `M=1` vs `M=32` parity flip and slower `Tree=16` throughput (`220` vs `242 tok/s`).
                            let allow_smallm64 = kernels.sm == Sm::Sm121a
                                && !crate::runner::env_flag("LUNATIC_NO_W4A4_SMALLM64");
                            // One `sk` per projection across all `m` so the Split-K reduction tree is identical at M=1 and M=64.
                            let ctas_for_sk = if allow_smallm64 { gn64 } else { gn32 };
                            let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                            let sk_raw = if ctas_for_sk < kernels.sm_count.saturating_mul(2) {
                                4u32.min(max_sk)
                            } else if ctas_for_sk < kernels.sm_count.saturating_mul(4)
                                || (is_sm121a
                                    && ctas_for_sk < kernels.sm_count.saturating_mul(8)
                                    && !ctas_for_sk.is_multiple_of(kernels.sm_count))
                            {
                                2u32.min(max_sk)
                            } else {
                                1u32
                            };
                            let want_sk = if (mode & 0xFF) == 3 {
                                1u32
                            } else if allow_smallm64 {
                                sm121a_sk_band(kernels.sm_count, ctas_for_sk, max_sk, sk_raw)
                            } else {
                                sk_raw
                            };
                            let plane = m.saturating_mul(self.rows).saturating_mul(4);
                            let sk = if want_sk > 1 && plane > 0 && rem_bytes >= plane * want_sk as usize {
                                want_sk
                            } else {
                                1u32
                            };
                            la.out = if sk > 1 { rem_ptr } else { out_ptr };
                            la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                            let gn48 = (self.rows as u32).div_ceil(48);
                            let (w4a4_kname, grid_x, blk_x) = if m <= 16 && allow_smallm64 {
                                ("qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120", gn64, 128u32)
                            } else if m <= 32
                                && allow_smallm64
                                && sk == 1
                                && (mode & 0xFF) != 3
                                && self.rows >= 4096
                                && self.rows < 16_384
                                && crate::runner::env_flag("LUNATIC_W4A4_SMALLM48")
                            {
                                ("qsc_gemm_nvfp4_w4a4_rep_smallm48_sm120", gn48, 96u32)
                            } else if m <= 32
                                && allow_smallm64
                                && (mode & 0xFF) != 3
                                && crate::runner::env_flag("LUNATIC_W4A4_SMALLM32X32")
                            {
                                ("qsc_gemm_nvfp4_w4a4_rep_smallm32x32_sm120", gn32, 128u32)
                            } else if m <= 32 && allow_smallm64 {
                                ("qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120", gn64, 128u32)
                            } else if m > 32 {
                                ("qsc_gemm_nvfp4_w4a4_rep_m64_sm120", gn32, 64u32)
                            } else {
                                ("qsc_gemm_nvfp4_w4a4_rep_smallm_sm120", gn32, 64u32)
                            };
                            unsafe {
                                kernels.launch(
                                    w4a4_kname,
                                    &pdl_cfg([grid_x, 1, sk], [blk_x, 1, 1], stream, use_pdl),
                                    &mut la,
                                )?;
                            }
                            if sk > 1 {
                                let total = (m * self.rows) as i32;
                                let mut ra = QscSplitKReduceArgs {
                                    partials: rem_ptr,
                                    out: out_ptr,
                                    total_elems: total,
                                    split_k: sk as i32,
                                    mode,
                                    unpadded_n: la.unpadded_n,
                                    n: self.rows as i32,
                                    softcap: la.softcap,
                                };
                                unsafe {
                                    kernels.launch(
                                        "qsc_splitk_reduce_f32",
                                        &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                                        &mut ra,
                                    )?;
                                }
                            }
                            return Ok(());
                        } else {
                            let is_swiglu_bf16 = (mode & 0xFF) == 3;
                            let is_swiglu_nvfp4 = (mode & 0xFF) == 7;
                            let is_swiglu_any = is_swiglu_bf16 || is_swiglu_nvfp4;
                            let use_256x32_gu = is_swiglu_bf16
                                && is_sm121a
                                && m == 256
                                && (self.rows & 31) == 0
                                && crate::runner::env_flag("LUNATIC_W4A4_256X32_GU");
                            let use_256x32_out = !is_swiglu_any
                                && (mode & 0xFF) == 0
                                && is_sm121a
                                && m == 256
                                && (self.rows & 31) == 0
                                && crate::runner::env_flag("LUNATIC_W4A4_256X32_OUT");
                            let use_256x32 = use_256x32_gu || use_256x32_out;
                            let allow_n48 = !use_256x32
                                && !is_swiglu_any
                                && (mode & 0xFF) < 4
                                && is_sm121a
                                && m <= 384
                                && self.rows >= 2048
                                && self.rows < 8192
                                && !crate::runner::env_flag("LUNATIC_NO_W4A4_N48");
                            let use_96x48 = allow_n48 && !m.is_multiple_of(128) && m.is_multiple_of(96);
                            let use_128x48 = allow_n48
                                && !use_96x48
                                && (m.is_multiple_of(128) || (129..=256).contains(&m));
                            let use_128x64_swiglu = !use_256x32
                                && is_swiglu_bf16
                                && is_sm121a
                                && m <= 384
                                && m.is_multiple_of(128)
                                && (self.rows & 63) == 0
                                && crate::runner::env_flag("LUNATIC_W4A4_128X64");
                            let use_192x32 = !use_256x32
                                && !is_swiglu_any
                                && !use_128x48
                                && !use_96x48
                                && is_sm121a
                                && (97..=192).contains(&m)
                                && self.rows >= 4096
                                && self.rows < 16_384
                                && crate::runner::env_flag("LUNATIC_W4A4_192X32");
                            let use_96x128 = !use_256x32
                                && !is_swiglu_nvfp4
                                && !use_128x48
                                && !use_96x48
                                && !use_128x64_swiglu
                                && !use_192x32
                                && is_sm121a
                                && m <= 384
                                && m.is_multiple_of(96)
                                && (is_swiglu_bf16 || self.rows >= 8192)
                                && !crate::runner::env_flag("LUNATIC_NO_W4A4_96X128");
                            let use_64x64 = !use_256x32
                                && !is_swiglu_any
                                && !use_128x48
                                && !use_96x48
                                && !use_128x64_swiglu
                                && !use_192x32
                                && !use_96x128
                                && is_sm121a
                                && m <= 384
                                && self.rows < 16_384
                                && (!m.is_multiple_of(128) || crate::runner::env_flag("LUNATIC_FORCE_W4A4_64X64"))
                                && !crate::runner::env_flag("LUNATIC_NO_W4A4_64X64");
                            let (tile_m_sz, tile_n_sz, ctas_per_sm, blk_threads, kname) = if use_256x32 {
                                (256u32, 32u32, 2u32, 256u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_256x32_sm120")
                            } else if use_128x48 {
                                (128u32, 48u32, 3u32, 192u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_128x48_sm120")
                            } else if use_96x48 {
                                (96u32, 48u32, 3u32, 192u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_96x48_sm120")
                            } else if use_128x64_swiglu {
                                (128u32, 64u32, 2u32, 256u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_128x64_sm120")
                            } else if use_192x32 {
                                (192u32, 32u32, 3u32, 128u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_192x32_sm120")
                            } else if use_96x128 {
                                (96u32, 128u32, 2u32, 256u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_96x128_sm120")
                            } else if use_64x64 {
                                (64u32, 64u32, 4u32, 128u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_64x64_sm120")
                            } else {
                                (128u32, 128u32, 2u32, 256u32, "qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120")
                            };
                            let gn = (self.rows as u32).div_ceil(tile_n_sz);
                            let gm = (m as u32).div_ceil(tile_m_sz);
                            let tiles = gn.saturating_mul(gm);
                            let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                            let wave = kernels.sm_count.saturating_mul(ctas_per_sm);
                            let want_sk = if is_swiglu_any {
                                1u32
                            } else if tiles < wave {
                                wave.div_ceil(tiles.max(1)).min(max_sk)
                            } else {
                                1u32
                            };
                            let plane = m.saturating_mul(self.rows).saturating_mul(4);
                            let sk = if want_sk > 1 && plane > 0 && rem_bytes >= plane * want_sk as usize {
                                want_sk
                            } else {
                                1u32
                            };
                            let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") {
                                0
                            } else {
                                0x10000
                            } | if crate::runner::env_flag("LUNATIC_NO_L2_FIFO") {
                                0x20000
                            } else {
                                0
                            };
                            la.out = if sk > 1 { rem_ptr } else { out_ptr };
                            la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8) | l2_swizzle;
                            unsafe {
                                kernels.launch(
                                    kname,
                                    &pdl_cfg([gm, gn, sk], [blk_threads, 1, 1], stream, use_pdl),
                                    &mut la,
                                )?;
                            }
                            if sk > 1 {
                                let total = (m * self.rows) as i32;
                                let mut ra = QscSplitKReduceArgs {
                                    partials: rem_ptr,
                                    out: out_ptr,
                                    total_elems: total,
                                    split_k: sk as i32,
                                    mode,
                                    unpadded_n: la.unpadded_n,
                                    n: self.rows as i32,
                                    softcap: la.softcap,
                                };
                                unsafe {
                                    kernels.launch(
                                        "qsc_splitk_reduce_f32",
                                        &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                                        &mut ra,
                                    )?;
                                }
                            }
                            return Ok(());
                        }
                    }
                }
            }
            // Exact W4A16 (`HMMA.16816.F16` on `M <= w4a16_max_m`) & `QMMA.SF.16832` (`MXFP8` on `M >= mxfp8_min_m`) on `sm_120a`/`sm_121a`,
            // with lossless W4A8 `IMMA.16816` fallback!
            if m <= w4a16_max_m && kernels.sm.has_nvfp4_hw() && x_bf16_ptr != 0 && !crate::runner::env_flag("LUNATIC_NO_W4A16_SM120") {
                let gn128 = (self.rows as u32).div_ceil(128);
                let use_m96 = kernels.is_compact_blackwell()
                    && (65..=192).contains(&m)
                    && !crate::runner::env_flag("LUNATIC_NO_W4A16_M96");
                let use_m64 = !use_m96 && m > 32;
                let gm = if use_m96 {
                    (m as u32).div_ceil(96)
                } else if use_m64 {
                    (m as u32).div_ceil(64)
                } else {
                    (m as u32).div_ceil(32)
                };
                let tiles = gn128.saturating_mul(gm);
                let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                // Wave-aware Split-K across all `has_nvfp4_hw()` Blackwell SMs (`tiles * split_k ≈ 2 * sm_count`).
                let sk_raw = kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).clamp(1, max_sk);
                let want_sk = if m > 64 && tiles >= kernels.sm_count.saturating_mul(2) {
                    1u32
                } else if kernels.sm_count >= 128 {
                    sk_raw.max(2.min(max_sk))
                } else if sk_raw == 1
                    && tiles > kernels.sm_count
                    && tiles < kernels.sm_count.saturating_mul(4)
                    && !tiles.is_multiple_of(kernels.sm_count)
                    && max_sk >= 2
                {
                    2
                } else {
                    sk_raw
                };
                let plane = m.saturating_mul(self.rows).saturating_mul(4);
                let (sk, gemm_out) = if want_sk > 1 && plane > 0 {
                    if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                        if sp_ptr != 0 && sp_bytes >= plane * want_sk as usize {
                            (want_sk, sp_ptr)
                        } else {
                            (1u32, out_ptr)
                        }
                    } else {
                        (1u32, out_ptr)
                    }
                } else {
                    (1u32, out_ptr)
                };
                let l2_swizzle = if sk == 1
                    && (use_m96 || use_m64)
                    && gm > 1
                    && !crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE")
                {
                    0x10000
                } else {
                    0
                };
                la.x = x_bf16_ptr;
                la.x_q8_ds = 0;
                la.x_is_q8 = 0;
                la.out = gemm_out;
                la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8) | l2_swizzle;
                let w4a16_kname = if use_m96 {
                    "qsc_gemm_nvfp4_w4a16_rep_m96_n128_sm120"
                } else if use_m64 {
                    "qsc_gemm_nvfp4_w4a16_rep_m64_sm120"
                } else {
                    "qsc_gemm_nvfp4_w4a16_rep_smallm_sm120"
                };
                unsafe {
                    kernels.launch(
                        w4a16_kname,
                        &pdl_cfg([gn128, gm, sk], [256, 1, 1], stream, use_pdl),
                        &mut la,
                    )?;
                }
                if sk > 1 {
                    let total = (m * self.rows) as i32;
                    let mut ra = QscSplitKReduceArgs {
                        partials: gemm_out,
                        out: out_ptr,
                        total_elems: total,
                        split_k: sk as i32,
                        mode,
                        unpadded_n: la.unpadded_n,
                        n: self.rows as i32,
                        softcap: la.softcap,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_splitk_reduce_f32",
                            &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                            &mut ra,
                        )?;
                    }
                }
                return Ok(());
            }
            if m >= mxfp8_min_m && kernels.sm.has_nvfp4_hw() && x_bf16_ptr != 0 && !crate::runner::env_flag("LUNATIC_NO_MXFP8_SM120") {
                let m_pad8 = (m + 7) & !7;
                let fp8_bytes = (m_pad8 * self.cols + 255) & !255;
                let ue8_bytes = (m_pad8 * (self.cols / 16) + 255) & !255;
                let x_need = fp8_bytes + ue8_bytes;
                if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                    if sp_ptr != 0 && sp_bytes >= x_need {
                        let x_fp8_ptr = sp_ptr;
                        let x_ue8_ptr = sp_ptr + fp8_bytes as u64;
                        let rem_ptr = sp_ptr + x_need as u64;
                        let rem_bytes = sp_bytes - x_need;
                        let mut qa = QscQuantXArgs {
                            x_bf16: x_bf16_ptr,
                            x_q8: x_fp8_ptr,
                            x_ds: x_ue8_ptr,
                            rows: m as i32,
                            cols: self.cols as i32,
                        };
                        let q_threads = if self.cols > 16_384 { 512u32 } else { 256u32 };
                        unsafe {
                            kernels.launch(
                                "qsc_quant_x_mxfp8_sm120",
                                &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream),
                                &mut qa,
                            )?;
                        }
                        let gn = (self.rows as u32).div_ceil(128);
                        let gm = (m as u32).div_ceil(128);
                        let n_tiles16 = self.rows / 16;
                        let n_b64 = self.cols / 64;
                        let w_fp8_bytes = (n_tiles16 * n_b64 * 1024 + 255) & !255;
                        let ws_ue8_bytes = (n_tiles16 * n_b64 * 64 + 255) & !255;
                        let w_need = w_fp8_bytes + ws_ue8_bytes;
                        if gm >= 8 && rem_bytes >= w_need && !crate::runner::env_flag("LUNATIC_NO_PREUNPACK_W_MXFP8") {
                            let w_fp8_ptr = rem_ptr;
                            let ws_ue8_ptr = rem_ptr + w_fp8_bytes as u64;
                            let rem2_ptr = rem_ptr + w_need as u64;
                            let rem2_bytes = rem_bytes - w_need;
                            let mut ua = la;
                            ua.x = w_fp8_ptr;
                            ua.x_q8_ds = ws_ue8_ptr;
                            unsafe {
                                kernels.launch(
                                    "qsc_unpack_w_nvfp4_to_mxfp8_sm120",
                                    &LaunchConfig::new([n_b64 as u32, (n_tiles16 as u32).div_ceil(8), 1], [256, 1, 1], stream),
                                    &mut ua,
                                )?;
                            }
                            let tiles = gn.saturating_mul(gm);
                            let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                            let want_sk = if tiles < kernels.sm_count.saturating_mul(2) {
                                kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).min(max_sk)
                            } else {
                                1u32
                            };
                            let plane = m.saturating_mul(self.rows).saturating_mul(4);
                            let sk = if want_sk > 1 && plane > 0 && rem2_bytes >= plane * want_sk as usize {
                                want_sk
                            } else {
                                1u32
                            };
                            let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") {
                                0
                            } else {
                                0x10000
                            };
                            let mut ga = la;
                            ga.codes = w_fp8_ptr;
                            ga.params = ws_ue8_ptr;
                            ga.x = x_fp8_ptr;
                            ga.x_q8_ds = x_ue8_ptr;
                            ga.x_is_q8 = 0;
                            ga.out = if sk > 1 { rem2_ptr } else { out_ptr };
                            ga.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8) | l2_swizzle;
                            unsafe {
                                kernels.launch(
                                    "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                                    &LaunchConfig::new([gm, gn, sk], [256, 1, 1], stream),
                                    &mut ga,
                                )?;
                            }
                            if sk > 1 {
                                let total = (m * self.rows) as i32;
                                let mut ra = QscSplitKReduceArgs {
                                    partials: rem2_ptr,
                                    out: out_ptr,
                                    total_elems: total,
                                    split_k: sk as i32,
                                    mode,
                                    unpadded_n: la.unpadded_n,
                                    n: self.rows as i32,
                                    softcap: la.softcap,
                                };
                                unsafe {
                                    kernels.launch(
                                        "qsc_splitk_reduce_f32",
                                        &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                                        &mut ra,
                                    )?;
                                }
                            }
                            return Ok(());
                        }
                        let tiles = gn.saturating_mul(gm);
                        let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                        let want_sk = if tiles < kernels.sm_count.saturating_mul(2) {
                            kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).min(max_sk)
                        } else {
                            1u32
                        };
                        let plane = m.saturating_mul(self.rows).saturating_mul(4);
                        let sk = if want_sk > 1 && plane > 0 && rem_bytes >= plane * want_sk as usize {
                            want_sk
                        } else {
                            1u32
                        };
                        la.x = x_fp8_ptr;
                        la.x_q8_ds = x_ue8_ptr;
                        la.x_is_q8 = 0;
                        la.out = if sk > 1 { rem_ptr } else { out_ptr };
                        la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                        unsafe {
                            kernels.launch(
                                "qsc_gemm_imma32_nvfp4_mxfp8_rep_128x128_sm120",
                                &LaunchConfig::new([gm, gn, sk], [256, 1, 1], stream),
                                &mut la,
                            )?;
                        }
                        if sk > 1 {
                            let total = (m * self.rows) as i32;
                            let mut ra = QscSplitKReduceArgs {
                                partials: rem_ptr,
                                out: out_ptr,
                                total_elems: total,
                                split_k: sk as i32,
                                mode,
                                unpadded_n: la.unpadded_n,
                                n: self.rows as i32,
                                softcap: la.softcap,
                            };
                            unsafe {
                                kernels.launch(
                                    "qsc_splitk_reduce_f32",
                                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                                    &mut ra,
                                )?;
                            }
                        }
                        return Ok(());
                    }
                }
            }
            ensure!(
                la.x_is_q8 != 0,
                "nvfp4_rep_sm120 W4A8 requires prequantized Q8_1_16 activations (or sufficient splitk_scratch for W4A4)"
            );
            if m <= 16 {
                let gn32 = (self.rows as u32).div_ceil(32);
                let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                let want_sk = if gn32 < kernels.sm_count.saturating_mul(2) {
                    4u32.min(max_sk)
                } else if gn32 < kernels.sm_count.saturating_mul(4) {
                    2u32.min(max_sk)
                } else {
                    1u32
                };
                let plane = m.saturating_mul(self.rows).saturating_mul(4);
                let (sk, gemm_out) = if want_sk > 1 && plane > 0 {
                    if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                        if sp_ptr != 0 && sp_bytes >= plane * want_sk as usize {
                            (want_sk, sp_ptr)
                        } else {
                            (1u32, out_ptr)
                        }
                    } else {
                        (1u32, out_ptr)
                    }
                } else {
                    (1u32, out_ptr)
                };
                la.out = gemm_out;
                la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                unsafe {
                    kernels.launch(
                        "qsc_gemm_nvfp4_w4a8_rep_smallm",
                        &pdl_cfg([gn32, 1, sk], [64, 1, 1], stream, use_pdl),
                        &mut la,
                    )?;
                }
                if sk > 1 {
                    let total = (m * self.rows) as i32;
                    let mut ra = QscSplitKReduceArgs {
                        partials: gemm_out,
                        out: out_ptr,
                        total_elems: total,
                        split_k: sk as i32,
                        mode,
                        unpadded_n: la.unpadded_n,
                        n: self.rows as i32,
                        softcap: la.softcap,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_splitk_reduce_f32",
                            &pdl_cfg([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream, use_pdl),
                            &mut ra,
                        )?;
                    }
                }
                return Ok(());
            } else {
                let gn = (self.rows as u32).div_ceil(64);
                let gm = (m as u32).div_ceil(128);
                let tiles = gn.saturating_mul(gm);
                let max_sk = ((self.cols / 64) / 4).clamp(1, 8) as u32;
                let want_sk = if tiles < kernels.sm_count.saturating_mul(2) {
                    kernels.sm_count.saturating_mul(2).div_ceil(tiles.max(1)).min(max_sk)
                } else {
                    1u32
                };
                let plane = m.saturating_mul(self.rows).saturating_mul(4);
                let (sk, gemm_out) = if want_sk > 1 && plane > 0 {
                    if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                        if sp_ptr != 0 && sp_bytes >= plane * want_sk as usize {
                            (want_sk, sp_ptr)
                        } else {
                            (1u32, out_ptr)
                        }
                    } else {
                        (1u32, out_ptr)
                    }
                } else {
                    (1u32, out_ptr)
                };
                la.out = gemm_out;
                la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
                unsafe {
                    kernels.launch(
                        "qsc_gemm_imma32_nvfp4_w4a8_rep_64x128",
                        &LaunchConfig::new([gm, gn, sk], [256, 1, 1], stream),
                        &mut la,
                    )?;
                }
                if sk > 1 {
                    let total = (m * self.rows) as i32;
                    let mut ra = QscSplitKReduceArgs {
                        partials: gemm_out,
                        out: out_ptr,
                        total_elems: total,
                        split_k: sk as i32,
                        mode,
                        unpadded_n: la.unpadded_n,
                        n: self.rows as i32,
                        softcap: la.softcap,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_splitk_reduce_f32",
                            &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                            &mut ra,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        // Fast `HMMA.16816.F32.BF16` small-M (`5 <= m <= 16`) with Split-K for narrow `BF16` matrices (`w_attn_conv_proj`, `w_ffn_conv_proj`, `w_sel_hidden`)!
        if (5..=16).contains(&m)
            && self.canonical == Canonical::Bf16
            && x_bf16_ptr != 0
            && (self.cols & 31) == 0
            && kernels.sm.has_imma_s8()
            && splitk_scratch.is_some()
        {
            let gn32 = (self.rows as u32).div_ceil(32);
            let max_sk = ((self.cols / 32) / 4).clamp(1, 8) as u32;
            let want_sk = if gn32 < kernels.sm_count.saturating_mul(2) {
                kernels.sm_count.div_ceil(gn32.max(1)).clamp(2, 8).min(max_sk)
            } else {
                1u32
            };
            let plane = m.saturating_mul(self.rows).saturating_mul(4);
            let (sk, gemm_out) = if want_sk > 1 && plane > 0 {
                if let Some((sp_ptr, sp_bytes)) = splitk_scratch {
                    if sp_ptr != 0 && sp_bytes >= plane * want_sk as usize {
                        (want_sk, sp_ptr)
                    } else {
                        (1u32, out_ptr)
                    }
                } else {
                    (1u32, out_ptr)
                }
            } else {
                (1u32, out_ptr)
            };
            la.x = x_bf16_ptr;
            la.x_q8_ds = 0;
            la.x_is_q8 = 0;
            la.out = gemm_out;
            la.mode = (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8);
            unsafe {
                kernels.launch(
                    "qsc_gemm_hmma_bf16_smallm",
                    &LaunchConfig::new([gn32, 1, sk], [64, 1, 1], stream),
                    &mut la,
                )?;
            }
            if sk > 1 {
                let total = (m * self.rows) as i32;
                let mut ra = QscSplitKReduceArgs {
                    partials: gemm_out,
                    out: out_ptr,
                    total_elems: total,
                    split_k: sk as i32,
                    mode,
                    unpadded_n: la.unpadded_n,
                    n: self.rows as i32,
                    softcap: la.softcap,
                };
                unsafe {
                    kernels.launch(
                        "qsc_splitk_reduce_f32",
                        &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                        &mut ra,
                    )?;
                }
            }
            return Ok(());
        }
        // Coalesced `L2::256B` BF16 GEMV for `9 <= m <= 16` (eliminates 87.5%-padded `128x128` HMMA on BF16 DFlash2 B=16!)
        if (9..=16).contains(&m)
            && self.canonical == Canonical::Bf16
            && x_bf16_ptr != 0
            && (self.cols & 7) == 0
            && std::env::var("LUNATIC_COAL_M16").ok().as_deref() != Some("0")
        {
            la.x = x_bf16_ptr;
            la.x_q8_ds = 0;
            la.x_is_q8 = 0;
            let grid = [(self.rows as u32).div_ceil(4), 1, 1];
            return unsafe {
                kernels.launch("qsc_gemv_bf16_m16_coal", &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la)
            };
        }
        // 100%-coalesced Swap-AB `IMMA.16832 / 16816.S32.S8` verify GEMM for `9 <= m <= 16` (`284 TOPS` + coalesced GDDR6X/GDDR7!)
        // (For `5 <= m <= 8` on formats with `_m8_coal`, zero-SMEM `qsc_gemv_*_m8_coal` wins via higher occupancy & zero sync;
        // formats without `_m16_coal` allow `rows >= 256` so narrow K/V projections never fall back to 87.5%-padded `128x128`!)
        if (9..=16).contains(&m)
            && kernels.sm.has_imma_s8()
            && !is_scalar
            && la.x_is_q8 != 0
            && self.rows >= 256
            && std::env::var("LUNATIC_COAL_TC_M16").ok().as_deref() != Some("0")
        {
            let r1024 = self.rows >= 1024;
            let ktc = match self.canonical {
                Canonical::Iq4Xs if r1024 && (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq4xs_m16_tc"),
                Canonical::Q4K if r1024 && (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q4k_m16_tc"),
                Canonical::Q5K if r1024 && (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q5k_m16_tc"),
                Canonical::Q6K if r1024 && (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q6k_m16_tc"),
                Canonical::Q8 if r1024 && (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q8_m16_tc"),
                Canonical::Iq4Nl if r1024 && (self.cols & 127) == 0 => Some("qsc_gemm_imma32_iq4nl_m16_tc"),
                Canonical::Q5_0 if r1024 && (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q5_0_m16_tc"),
                Canonical::Q4_0 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_0_m16_tc"),
                Canonical::Q4_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_1_m16_tc"),
                Canonical::Q5_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q5_1_m16_tc"),
                Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1s_m16_tc"),
                Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1m_m16_tc"),
                Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xxs_m16_tc"),
                Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xs_m16_tc"),
                Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2s_m16_tc"),
                Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3xxs_m16_tc"),
                Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3s_m16_tc"),
                Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q2k_m16_tc"),
                Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q3k_m16_tc"),
                _ => None,
            };
            if let Some(kname) = ktc {
                let gn = (self.rows as u32).div_ceil(64);
                return unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gn, 1, 1], [128, 1, 1], stream), &mut la)
                };
            }
        }
        // 100%-coalesced Swap-AB `IMMA.16832 / 16816.S32.S8` verify GEMM for `17 <= m <= 32` (`BM = 32, BN = 64`)
        if (17..=32).contains(&m)
            && kernels.sm.has_imma_s8()
            && !is_scalar
            && la.x_is_q8 != 0
            && self.rows >= 256
            && std::env::var("LUNATIC_COAL_TC_M16").ok().as_deref() != Some("0")
        {
            let ktc = match self.canonical {
                Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq4xs_m32_tc"),
                Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q4k_m32_tc"),
                Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q5k_m32_tc"),
                Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q6k_m32_tc"),
                Canonical::Q8 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q8_m32_tc"),
                Canonical::Iq4Nl if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_iq4nl_m32_tc"),
                Canonical::Q5_0 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q5_0_m32_tc"),
                Canonical::Q4_0 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_0_m32_tc"),
                Canonical::Q4_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_1_m32_tc"),
                Canonical::Q5_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q5_1_m32_tc"),
                Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1s_m32_tc"),
                Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1m_m32_tc"),
                Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xxs_m32_tc"),
                Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xs_m32_tc"),
                Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2s_m32_tc"),
                Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3xxs_m32_tc"),
                Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3s_m32_tc"),
                Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q2k_m32_tc"),
                Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q3k_m32_tc"),
                _ => None,
            };
            if let Some(kname) = ktc {
                let gn = (self.rows as u32).div_ceil(64);
                let wave = kernels.sm_count.saturating_mul(2);
                let n_bk = self.cols / 128;
                if gn < wave && n_bk >= 8 {
                    if let Some((sp_ptr, sp_bytes)) = splitk_scratch.filter(|&(p, _)| p != 0) {
                        let plane = m.saturating_mul(self.rows).saturating_mul(4);
                        let fit = if plane > 0 { (sp_bytes / plane).min(16) } else { 0 };
                        let want = wave.div_ceil(gn.max(1)).min((n_bk / 2) as u32) as usize;
                        let sk = want.min(fit);
                        if sk >= 2 {
                            let mut la_sk = la;
                            la_sk.out = sp_ptr;
                            la_sk.mode = 1 | ((sk as i32) << 16);
                            unsafe {
                                kernels.launch(kname, &LaunchConfig::new([gn, sk as u32, 1], [128, 1, 1], stream), &mut la_sk)?;
                            }
                            let total = (m * self.rows) as i32;
                            let mut ra = QscSplitKReduceArgs {
                                partials: sp_ptr,
                                out: out_ptr,
                                total_elems: total,
                                split_k: sk as i32,
                                mode,
                                unpadded_n: la.unpadded_n,
                                n: self.rows as i32,
                                softcap: la.softcap,
                            };
                            return unsafe {
                                kernels.launch(
                                    "qsc_splitk_reduce_f32",
                                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                                    &mut ra,
                                )
                            };
                        }
                    }
                }
                return unsafe {
                    kernels.launch(kname, &LaunchConfig::new([gn, 1, 1], [128, 1, 1], stream), &mut la)
                };
            }
        }
        // 100%-coalesced L2::256B verify GEMV fallback for `5 <= m <= 16` (`Q6_K`, narrow N < 1024, non-128 K)
        if (5..=16).contains(&m)
            && !is_scalar
            && la.x_is_q8 != 0
            && (self.cols & 31) == 0
            && std::env::var("LUNATIC_COAL_M16").ok().as_deref() != Some("0")
        {
            let kcoal = if m <= 8 {
                match self.canonical {
                    Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_m8_coal"),
                    Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_m8_coal"),
                    Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_m8_coal"),
                    Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_m8_coal"),
                    Canonical::Q8 => Some("qsc_gemv_q8_m8_coal"),
                    Canonical::Iq4Nl => Some("qsc_gemv_iq4nl_m8_coal"),
                    Canonical::Q5_0 => Some("qsc_gemv_q5_0_m8_coal"),
                    Canonical::Q4_0 => Some("qsc_gemv_q4_0_m8_coal"),
                    Canonical::Q5_1 => Some("qsc_gemv_q5_1_m8_coal"),
                    Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemv_iq1s_m8_coal"),
                    Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemv_iq1m_m8_coal"),
                    Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_m8_coal"),
                    Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_m8_coal"),
                    Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_m8_coal"),
                    Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_m8_coal"),
                    Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_m8_coal"),
                    Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_m8_coal"),
                    Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemv_q3k_m8_coal"),
                    Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_m8_coal"),
                    _ => None,
                }
            } else {
                match self.canonical {
                    Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_m16_coal"),
                    Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_m16_coal"),
                    Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_m16_coal"),
                    Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_m16_coal"),
                    Canonical::Q8 => Some("qsc_gemv_q8_m16_coal"),
                    Canonical::Iq4Nl => Some("qsc_gemv_iq4nl_m16_coal"),
                    Canonical::Q5_0 => Some("qsc_gemv_q5_0_m16_coal"),
                    Canonical::Q4_0 => Some("qsc_gemv_q4_0_m16_coal"),
                    Canonical::Q5_1 => Some("qsc_gemv_q5_1_m16_coal"),
                    Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemv_iq1s_m16_coal"),
                    Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemv_iq1m_m16_coal"),
                    Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_m16_coal"),
                    Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_m16_coal"),
                    Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_m16_coal"),
                    Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_m16_coal"),
                    Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_m16_coal"),
                    Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_m16_coal"),
                    Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemv_q3k_m16_coal"),
                    Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_m16_coal"),
                    _ => None,
                }
            };
            if let Some(kname) = kcoal {
                let grid = [(self.rows as u32).div_ceil(4), 1, 1];
                return unsafe {
                    kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la)
                };
            }
        }
        if m <= 8 {
            let use_pdl = m <= 4;
            if is_scalar && x_bf16_ptr != 0 && (self.cols & 7) == 0 {
                let rtr_fast = self.rows <= 512
                    && self.cols >= 1024
                    && std::env::var("LUNATIC_ROUTER_FAST").ok().as_deref() != Some("0");
                let k_sc = match self.canonical {
                    Canonical::Bf16 => Some(if rtr_fast { "qsc_gemv_bf16_1r_m4" } else { "qsc_gemv_bf16_m4" }),
                    Canonical::F16 => Some(if rtr_fast { "qsc_gemv_f16_1r_m4" } else { "qsc_gemv_f16_m4" }),
                    Canonical::F32 => Some(if rtr_fast { "qsc_gemv_f32_1r_m4" } else { "qsc_gemv_f32_m4" }),
                    _ => None,
                };
                if let Some(kname) = k_sc {
                    la.x = x_bf16_ptr;
                    la.x_q8_ds = 0;
                    la.x_is_q8 = 0;
                    let grid = if rtr_fast {
                        [self.rows as u32, 1, 1]
                    } else {
                        [(self.rows as u32).div_ceil(4), 1, 1]
                    };
                    return unsafe {
                        kernels.launch(kname, &pdl_cfg(grid, [128, 1, 1], stream, use_pdl), &mut la)
                    };
                }
            }
            // Swap-AB `IMMA.16832 / 16816` verify kernel for `5 <= m <= 8` (`256 <= rows <= 262144`, deterministic `split_k=1`!)
            if (5..=8).contains(&m) && kernels.sm.has_imma_s8() && !is_scalar && la.x_is_q8 != 0 && self.rows >= 256 && self.rows <= 262_144 {
                let km8 = match self.canonical {
                    Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq4xs_m8"),
                    Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_nvfp4_m8"),
                    Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q4k_m8"),
                    Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q5k_m8"),
                    Canonical::Q8 if (self.cols & 63) == 0 => Some("qsc_gemm_imma32_q8_m8"),
                    Canonical::Q4_0 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_0_m8_tc"),
                    Canonical::Q4_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q4_1_m8_tc"),
                    Canonical::Q5_1 if (self.cols & 127) == 0 => Some("qsc_gemm_imma32_q5_1_m8_tc"),
                    Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1s_m8_tc"),
                    Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq1m_m8_tc"),
                    Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xxs_m8_tc"),
                    Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2xs_m8_tc"),
                    Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq2s_m8_tc"),
                    Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3xxs_m8_tc"),
                    Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_iq3s_m8_tc"),
                    Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q2k_m8_tc"),
                    Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q3k_m8_tc"),
                    Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemm_imma32_q6k_m8_tc"),
                    _ => None,
                };
                if let Some(kname) = km8 {
                    let gn = (self.rows as u32).div_ceil(64);
                    la.mode = mode | (1 << 8);
                    return unsafe {
                        kernels.launch(kname, &LaunchConfig::new([gn, 1, 1], [128, 1, 1], stream), &mut la)
                    };
                }
            }
            // 4-row/warp + `L2::evict_first` `M == 1` `NVFP4` GEMV (`16` rows/CTA, 4x less x_q8 traffic!)
            if m == 1
                && self.canonical == Canonical::Nvfp4
                && (self.cols & 63) == 0
                && self.rows >= 1024
                && self.cols >= 2048
                && std::env::var("LUNATIC_NVFP4_4ROW").ok().as_deref() != Some("0")
            {
                let grid = [(self.rows as u32).div_ceil(16), 1, 1];
                return unsafe {
                    kernels.launch("qsc_gemv_nvfp4_m1_4row", &pdl_cfg(grid, [128, 1, 1], stream, true), &mut la)
                };
            }
            // 2-row/warp ILP M=1 specialized GEMV (`8` rows/CTA, 2x less x_q8 L1 traffic, 2x GDDR6X MLP!)
            // Gate on `cols >= 1024` (`n_b32 >= 32`) so narrow-K matrices (`cols = 128..512`, e.g. `w_sh_down`)
            // use subwarp `qsc_gemv_*_m4` (`grp_lanes = 8` or `16`) instead of leaving 50–87.5% of warp lanes idle!
            if m == 1
                && !is_scalar
                && (self.cols & 31) == 0
                && self.cols >= 1024
                && (self.rows >= 512 || (self.rows >= 256 && self.cols >= 2048))
            {
                let use_q8_cs = std::env::var("LUNATIC_Q8_CS").ok().as_deref() != Some("0");
                let k2row = match self.canonical {
                    Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_m1"),
                    Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_m1"),
                    Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_m1"),
                    Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_m1"),
                    Canonical::Q6K if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_m1"),
                    Canonical::Q8 if use_q8_cs => Some("qsc_gemv_q8_m1_cs"),
                    Canonical::Q8 => Some("qsc_gemv_q8_m1"),
                    Canonical::Iq1S if (self.cols & 255) == 0 => Some("qsc_gemv_iq1s_m1"),
                    Canonical::Iq1M if (self.cols & 255) == 0 => Some("qsc_gemv_iq1m_m1"),
                    Canonical::Iq2Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_2r_m1_pf"),
                    Canonical::Iq2Xs if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_2r_m1_pf"),
                    Canonical::Iq2S if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_2r_m1_pf"),
                    Canonical::Iq3Xxs if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_2r_m1_pf"),
                    Canonical::Iq3S if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_2r_m1_pf"),
                    Canonical::Iq4Nl => Some("qsc_gemv_iq4nl_m1"),
                    Canonical::Q5_0 => Some("qsc_gemv_q5_0_m1"),
                    Canonical::Q2K if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_2r_m1_pf"),
                    Canonical::Q3K if (self.cols & 255) == 0 => Some("qsc_gemv_q3k_m1"),
                    _ => None,
                };
                if let Some(kname) = k2row {
                    let grid = [(self.rows as u32).div_ceil(8), 1, 1];
                    return unsafe {
                        kernels.launch(kname, &pdl_cfg(grid, [128, 1, 1], stream, true), &mut la)
                    };
                }
            }
            // R2-1 + Wave 4D: 2-row/warp compile-time-M + `L2::256B` prefetch GEMV for M in {2,3,4} on wide matrices!
            if matches!(m, 2 | 3 | 4)
                && (self.cols & 31) == 0
                && (self.rows >= 512 || (self.canonical == Canonical::Q8 && self.rows >= 256))
                && self.cols >= 1024
                && std::env::var("LUNATIC_GEMV_M4_FAST").ok().as_deref() != Some("0")
            {
                let use_pf = std::env::var("LUNATIC_L2_PREFETCH").ok().as_deref() != Some("0");
                let k2r_m = match (self.canonical, m, use_pf) {
                    (Canonical::Q8, 2, true) => Some("qsc_gemv_q8_2r_m2_pf"),
                    (Canonical::Q8, 3, true) => Some("qsc_gemv_q8_2r_m3_pf"),
                    (Canonical::Q8, _, true) => Some("qsc_gemv_q8_2r_m4_pf"),
                    (Canonical::Q8, 2, false) => Some("qsc_gemv_q8_2r_m2"),
                    (Canonical::Q8, 3, false) => Some("qsc_gemv_q8_2r_m3"),
                    (Canonical::Q8, _, false) => Some("qsc_gemv_q8_2r_m4"),
                    (Canonical::Iq4Xs, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_2r_m2_pf"),
                    (Canonical::Iq4Xs, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_2r_m3_pf"),
                    (Canonical::Iq4Xs, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq4xs_2r_m4_pf"),
                    (Canonical::Q4K, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_2r_m2_pf"),
                    (Canonical::Q4K, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_2r_m3_pf"),
                    (Canonical::Q4K, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q4k_2r_m4_pf"),
                    (Canonical::Q5K, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_2r_m2_pf"),
                    (Canonical::Q5K, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_2r_m3_pf"),
                    (Canonical::Q5K, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q5k_2r_m4_pf"),
                    (Canonical::Q6K, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_2r_m2_pf"),
                    (Canonical::Q6K, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_2r_m3_pf"),
                    (Canonical::Q6K, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q6k_2r_m4_pf"),
                    (Canonical::Iq4Nl, 2, _) => Some("qsc_gemv_iq4nl_2r_m2_pf"),
                    (Canonical::Iq4Nl, 3, _) => Some("qsc_gemv_iq4nl_2r_m3_pf"),
                    (Canonical::Iq4Nl, _, _) => Some("qsc_gemv_iq4nl_2r_m4_pf"),
                    (Canonical::Q5_0, 2, _) => Some("qsc_gemv_q5_0_2r_m2_pf"),
                    (Canonical::Q5_0, 3, _) => Some("qsc_gemv_q5_0_2r_m3_pf"),
                    (Canonical::Q5_0, _, _) => Some("qsc_gemv_q5_0_2r_m4_pf"),
                    (Canonical::Nvfp4, 2, _) if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_2r_m2_pf"),
                    (Canonical::Nvfp4, 3, _) if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_2r_m3_pf"),
                    (Canonical::Nvfp4, _, _) if (self.cols & 63) == 0 => Some("qsc_gemv_nvfp4_2r_m4_pf"),
                    (Canonical::Iq3S, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_2r_m2_pf"),
                    (Canonical::Iq3S, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_2r_m3_pf"),
                    (Canonical::Iq3S, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3s_2r_m4_pf"),
                    (Canonical::Iq3Xxs, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_2r_m2_pf"),
                    (Canonical::Iq3Xxs, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_2r_m3_pf"),
                    (Canonical::Iq3Xxs, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq3xxs_2r_m4_pf"),
                    (Canonical::Iq2S, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_2r_m2_pf"),
                    (Canonical::Iq2S, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_2r_m3_pf"),
                    (Canonical::Iq2S, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2s_2r_m4_pf"),
                    (Canonical::Iq2Xs, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_2r_m2_pf"),
                    (Canonical::Iq2Xs, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_2r_m3_pf"),
                    (Canonical::Iq2Xs, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xs_2r_m4_pf"),
                    (Canonical::Iq2Xxs, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_2r_m2_pf"),
                    (Canonical::Iq2Xxs, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_2r_m3_pf"),
                    (Canonical::Iq2Xxs, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_iq2xxs_2r_m4_pf"),
                    (Canonical::Q2K, 2, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_2r_m2_pf"),
                    (Canonical::Q2K, 3, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_2r_m3_pf"),
                    (Canonical::Q2K, _, _) if (self.cols & 255) == 0 => Some("qsc_gemv_q2k_2r_m4_pf"),
                    _ => None,
                };
                if let Some(kname) = k2r_m {
                    let grid = [(self.rows as u32).div_ceil(8), 1, 1];
                    return unsafe {
                        kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la)
                    };
                }
            }
            // Keep `rows_per_cta = 4` (32-lane warp) on `NVFP4` so narrow-K `M=2..4` matches `M=1` warp reduction bit-for-bit!
            let rows_per_cta: u32 = if !is_scalar && (self.cols & 31) == 0 && self.canonical != Canonical::Nvfp4 {
                let nb32 = self.cols / 32;
                if nb32 <= 4 { 32 } else if nb32 <= 8 { 16 } else if nb32 <= 16 { 8 } else { 4 }
            } else {
                4
            };
            let grid = [(self.rows as u32).div_ceil(rows_per_cta), 1, 1];
            let kname = if m <= 4 && (self.cols & 31) == 0 {
                match self.canonical {
                    Canonical::Q8 => "qsc_gemv_q8_m4",
                    Canonical::Q4K => "qsc_gemv_q4k_m4",
                    Canonical::Q5K => "qsc_gemv_q5k_m4",
                    Canonical::Q6K => "qsc_gemv_q6k_m4",
                    Canonical::Iq4Xs => "qsc_gemv_iq4xs_m4",
                    Canonical::Nvfp4 => "qsc_gemv_nvfp4_m4",
                    Canonical::Iq1S => "qsc_gemv_iq1s_m4",
                    Canonical::Iq1M => "qsc_gemv_iq1m_m4",
                    Canonical::Iq2Xxs => "qsc_gemv_iq2xxs_m4",
                    Canonical::Iq2Xs => "qsc_gemv_iq2xs_m4",
                    Canonical::Iq2S => "qsc_gemv_iq2s_m4",
                    Canonical::Iq3Xxs => "qsc_gemv_iq3xxs_m4",
                    Canonical::Iq3S => "qsc_gemv_iq3s_m4",
                    Canonical::Iq4Nl => "qsc_gemv_iq4nl_m4",
                    Canonical::Q5_0 => "qsc_gemv_q5_0_m4",
                    Canonical::Q2K => "qsc_gemv_q2k_m4",
                    Canonical::Q3K => "qsc_gemv_q3k_m4",
                    _ => "qsc_gemv_dp4a",
                }
            } else {
                "qsc_gemv_dp4a"
            };
            unsafe { kernels.launch(kname, &pdl_cfg(grid, [128, 1, 1], stream, use_pdl), &mut la) }
        } else {
            // Pure `HMMA.16816.F32.BF16` / `IMMA.16832` prefill (deterministic Split-K via `splitk_scratch`)
            if self.try_launch_hmma_prefill(
                kernels,
                stream,
                x_bf16_ptr,
                out_ptr,
                m,
                mode,
                la,
                allow_w4a4_sm120,
                splitk_scratch,
            )? {
                return Ok(());
            }
            if m >= 64 {
                let k128 = match self.canonical {
                    Canonical::Iq4Xs if (self.cols & 255) == 0 => Some("qsc_gemm_imma_iq4xs_64x128"),
                    Canonical::Nvfp4 if (self.cols & 63) == 0 => Some("qsc_gemm_imma_nvfp4_64x128"),
                    Canonical::Q4K if (self.cols & 255) == 0 => Some("qsc_gemm_imma_q4k_64x128"),
                    Canonical::Q5K if (self.cols & 255) == 0 => Some("qsc_gemm_imma_q5k_64x128"),
                    Canonical::Q8 if (self.cols & 63) == 0 => Some("qsc_gemm_imma_q8_64x128"),
                    _ => None,
                };
                if let Some(kname) = k128 {
                    let grid = [(self.rows as u32).div_ceil(64), (m as u32).div_ceil(128), 1];
                    return unsafe {
                        kernels.launch(kname, &LaunchConfig::new(grid, [256, 1, 1], stream), &mut la)
                    };
                }
            }
            let grid = [(self.rows as u32).div_ceil(64), (m as u32).div_ceil(32), 1];
            let kname = match self.canonical {
                Canonical::Nvfp4 => "qsc_gemm_imma_nvfp4_64x32",
                _ => "qsc_gemm_imma_64x32",
            };
            unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut la) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        q8_scratch: (u64, u64), // (d_xq_ptr [M, K], d_xds_ptr [M, K/16] float2)
        out_ptr: u64,
        m: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<()> {
        if m == 0 || self.rows == 0 {
            return Ok(());
        }
        let is_scalar = matches!(self.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16);
        let (x_q8_ptr, x_ds_ptr) = if is_scalar {
            (0, 0)
        } else {
            ensure!(self.cols % 16 == 0, "QscLinear cols {} must be divisible by 16", self.cols);
            let mut qa = QscQuantXArgs {
                x_bf16: x_bf16_ptr,
                x_q8: q8_scratch.0,
                x_ds: q8_scratch.1,
                rows: m as i32,
                cols: self.cols as i32,
            };
            unsafe {
                kernels.launch(
                    "qsc_quant_x_q8_1_16",
                    &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], stream),
                    &mut qa,
                )?;
            }
            (q8_scratch.0, q8_scratch.1)
        };
        self.launch_prequant_ex(
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            out_ptr,
            m,
            mode,
            softcap,
            unpadded_n,
            None,
        )
    }
}

pub(crate) struct QscMoeScratch {
    pub router: DeviceBuffer,
    pub(crate) ids: DeviceBuffer,
    pub(crate) weights: DeviceBuffer,
    pub(crate) offsets: DeviceBuffer,
    pub(crate) dst2src: DeviceBuffer,
    pub(crate) mid_q8: DeviceBuffer,
    pub(crate) mid_ds: DeviceBuffer,
    pub(crate) partials: DeviceBuffer,
}

impl QscMoeScratch {
    pub fn allocate(
        ctx: &Context,
        max_rows: usize,
        n_exp: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> Result<Self> {
        let alloc = |n: usize| DeviceBuffer::alloc(ctx, crate::runner::align256(n.max(16)));
        let pairs = max_rows * top_k;
        let offsets = alloc((n_exp + 2 + 128.max(top_k)) * 4)?;
        offsets.zero()?;
        Ok(Self {
            router: alloc(max_rows * n_exp * 4)?,
            ids: alloc(pairs * 4)?,
            weights: alloc(pairs * 4)?,
            offsets,
            dst2src: alloc(pairs * 4)?,
            mid_q8: alloc(pairs * inter)?,
            mid_ds: alloc(pairs * (inter / 16).max(1) * 8)?,
            partials: alloc(pairs * hidden * 4)?,
        })
    }

    pub fn launch_routed(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        experts: &QscMoeExperts,
        ma: &mut FlintMoeArgs,
        x: [u64; 3],
    ) -> Result<()> {
        ma.router_logits = self.router.ptr();
        ma.out_ids = self.ids.ptr();
        ma.out_weights = self.weights.ptr();
        ma.expert_offsets = self.offsets.ptr();
        ma.dst2src = self.dst2src.ptr();
        ma.exp_partials = self.partials.ptr();
        let m = ma.m as usize;
        let cfg = pdl_cfg([1, 1, 1], [256, 1, 1], stream, m <= 4);
        unsafe {
            if m <= 8 {
                kernels.launch("fl_router_topk", &cfg, ma)?;
            } else {
                let rows = LaunchConfig::new([(m as u32).div_ceil(8), 1, 1], [256, 1, 1], stream);
                kernels.launch("fl_router_topk_stage1", &rows, ma)?;
                kernels.launch("fl_router_topk_stage2", &cfg, ma)?;
            }
        }
        experts.launch_prequant(
            kernels, stream, x[0], x[1], x[2], ma.dst2src, ma.expert_offsets, ma.out_weights,
            self.mid_q8.ptr(), self.mid_ds.ptr(), ma.exp_partials, m, ma.top_k as usize,
            if m == 1 { 1 | 0x100 } else if m <= 8 { 1 | 0x200 } else { 1 }, 0.0, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_routed_streamed(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        streamer: &mut crate::moe_stream::CudaMoeStreamer,
        layer_idx: usize,
        w13_exp_scale: u64,
        w2_exp_scale: u64,
        ma: &mut FlintMoeArgs,
        x: [u64; 3],
    ) -> Result<()> {
        ma.router_logits = self.router.ptr();
        ma.out_ids = self.ids.ptr();
        ma.out_weights = self.weights.ptr();
        ma.expert_offsets = self.offsets.ptr();
        ma.dst2src = self.dst2src.ptr();
        ma.exp_partials = self.partials.ptr();
        let m = ma.m as usize;
        let cfg = pdl_cfg([1, 1, 1], [256, 1, 1], stream, m <= 4);
        unsafe {
            if m <= 8 {
                kernels.launch("fl_router_topk", &cfg, ma)?;
            } else {
                let rows = LaunchConfig::new([(m as u32).div_ceil(8), 1, 1], [256, 1, 1], stream);
                kernels.launch("fl_router_topk_stage1", &rows, ma)?;
                kernels.launch("fl_router_topk_stage2", &cfg, ma)?;
            }
        }
        streamer.launch_layer(
            layer_idx,
            w13_exp_scale,
            w2_exp_scale,
            kernels,
            stream,
            x[0],
            x[1],
            x[2],
            ma.dst2src,
            ma.expert_offsets,
            ma.out_weights,
            self.mid_q8.ptr(),
            self.mid_ds.ptr(),
            ma.exp_partials,
            m,
            ma.top_k as usize,
            if m == 1 { 1 | 0x100 } else if m <= 8 { 1 | 0x200 } else { 1 },
            0.0,
            0.0,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QscMoePtrs {
    pub w13_codes: u64,
    pub w13_params: u64,
    pub w13_exp_scale: u64,
    pub w3_codes: u64,
    pub w3_params: u64,
    pub w2_codes: u64,
    pub w2_params: u64,
    pub w2_exp_scale: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QscMoeMeta {
    pub w13_canonical: Canonical,
    pub w13_fmt: i32,
    pub w3_canonical: Option<Canonical>,
    pub w3_fmt: i32,
    pub w2_canonical: Canonical,
    pub w2_fmt: i32,
    pub n_experts: usize,
    pub inter: usize,
    pub hidden: usize,
}

impl QscMoeMeta {
    /// Returns `true` when `M = 1` (`act_kind & 0x100`) dispatches BOTH `w13` and `w2` to the
    /// direct `expert_offsets[n_experts + 1 + act_idx]` kernels (zero `s_off` table scan), so
    /// physical VRAM slot IDs can be written directly into `expert_offsets[n_experts + 1..]`
    /// with zero VRAM-to-VRAM staging copies.
    pub(crate) fn supports_direct_m1(&self, has_exp_scales: bool) -> bool {
        if has_exp_scales
            || self.w3_canonical.is_some()
            || (self.inter & 31) != 0
            || (self.hidden & 31) != 0
        {
            return false;
        }
        let use_iq_fast = std::env::var("LUNATIC_IQ_MOE_FAST").ok().as_deref() != Some("0");
        let w13_ok = match self.w13_canonical {
            Canonical::Nvfp4
            | Canonical::Iq4Xs
            | Canonical::Iq4Nl
            | Canonical::Q4K
            | Canonical::Q5K
            | Canonical::Q8
            | Canonical::Q2K
            | Canonical::Q3K
            | Canonical::Q6K => true,
            Canonical::Iq3S
            | Canonical::Iq3Xxs
            | Canonical::Iq2Xxs
            | Canonical::Iq2S
            | Canonical::Iq2Xs
            | Canonical::Iq1S
            | Canonical::Iq1M => use_iq_fast,
            _ => false,
        };
        let w2_ok = match self.w2_canonical {
            Canonical::Nvfp4
            | Canonical::Iq4Xs
            | Canonical::Iq4Nl
            | Canonical::Q4K
            | Canonical::Q5K
            | Canonical::Q8
            | Canonical::Q2K
            | Canonical::Q3K
            | Canonical::Q6K
            | Canonical::Q4_0
            | Canonical::Q5_0
            | Canonical::Q5_1 => true,
            Canonical::Iq3S
            | Canonical::Iq3Xxs
            | Canonical::Iq2Xxs
            | Canonical::Iq2S
            | Canonical::Iq2Xs
            | Canonical::Iq1S
            | Canonical::Iq1M => use_iq_fast && (self.inter & 255) == 0,
            _ => false,
        };
        w13_ok && w2_ok
    }
}

pub struct QscMoeExperts {
    pub w13_codes: DeviceBuffer,
    pub w13_params: Option<DeviceBuffer>,
    pub w13_exp_scale: Option<DeviceBuffer>,
    pub w13_canonical: Canonical,
    pub w13_fmt: i32,
    /// Optional separate `up_exps` when `ffn_gate_exps` and `ffn_up_exps` use different `Canonical` formats.
    pub w3_codes: Option<DeviceBuffer>,
    pub w3_params: Option<DeviceBuffer>,
    pub w3_canonical: Option<Canonical>,
    pub w3_fmt: i32,
    pub w2_codes: DeviceBuffer,
    pub w2_params: Option<DeviceBuffer>,
    pub w2_exp_scale: Option<DeviceBuffer>,
    pub w2_canonical: Canonical,
    pub w2_fmt: i32,
    pub n_experts: usize,
    pub inter: usize,
    pub hidden: usize,
}

impl QscMoeExperts {
    /// Upload this rank's uniform `intermediate_size / tp_size` shard (all callers except Inkling TP=4).
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        ctx: &Context,
        sc: &Sidecar,
        w13_name: &str,
        w13_scales: Option<&[f32]>,
        w2_name: &str,
        w2_scales: Option<&[f32]>,
        n_experts: usize,
        full_inter: usize,
        hidden: usize,
        tp_rank: usize,
        tp_size: usize,
        dontneed: bool,
    ) -> Result<Self> {
        ensure!(matches!(tp_size, 1 | 2 | 4), "unsupported tp_size {tp_size}");
        ensure!(tp_rank < tp_size, "tp_rank {tp_rank} >= tp_size {tp_size}");
        ensure!(full_inter % tp_size == 0, "inter {full_inter} not divisible by tp_size {tp_size}");
        let local_inter = full_inter / tp_size;
        let inter_off = tp_rank * local_inter;
        Self::upload_with_split(
            ctx, sc, w13_name, w13_scales, w2_name, w2_scales, n_experts, full_inter, hidden,
            inter_off, local_inter, dontneed,
        )
    }

    /// Upload an explicit `[inter_off, inter_off + local_inter)` intermediate shard (supports Inkling's
    /// uneven 64-block TP=4 split such as `[320, 320, 256, 256]` of `1152`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_with_split(
        ctx: &Context,
        sc: &Sidecar,
        w13_name: &str,
        w13_scales: Option<&[f32]>,
        w2_name: &str,
        w2_scales: Option<&[f32]>,
        n_experts: usize,
        full_inter: usize,
        hidden: usize,
        inter_off: usize,
        local_inter: usize,
        dontneed: bool,
    ) -> Result<Self> {
        ensure!(local_inter > 0 && inter_off + local_inter <= full_inter,
            "invalid MoE inter split [{inter_off}, {}) of {full_inter}", inter_off + local_inter);

        let e13 = sc.tensor(w13_name).with_context(|| format!("missing .qsc tensor {w13_name}"))?;
        let e2 = sc.tensor(w2_name).with_context(|| format!("missing .qsc tensor {w2_name}"))?;

        let (w13_canon, w13_c, w13_p, w2_canon, w2_c, w2_p) = if inter_off == 0 && local_inter == full_inter {
            (
                e13.canonical,
                sc.codes(e13).to_vec(),
                sc.params(e13).to_vec(),
                e2.canonical,
                sc.codes(e2).to_vec(),
                sc.params(e2).to_vec(),
            )
        } else {
            // 1. `w13` has shape `[hidden, 2 * full_inter, n_experts]` (`rows = 2 * full_inter * n_experts`).
            //    For each expert `e`, take `gate` rows `[inter_off .. inter_off + local_inter)` and
            //    `up` rows `[full_inter + inter_off .. full_inter + inter_off + local_inter)`.
            let be13 = e13.canonical.block_elems() as usize;
            let (cpb13, ppb13) = stream_bytes_per_block(e13.canonical);
            let bpr13 = hidden / be13;
            let rc13 = bpr13 * cpb13;
            let rp13 = bpr13 * ppb13;
            let src_c13 = sc.codes(e13);
            let src_p13 = sc.params(e13);
            let mut c13 = Vec::with_capacity(n_experts * 2 * local_inter * rc13);
            let mut p13 = Vec::with_capacity(n_experts * 2 * local_inter * rp13);
            for exp in 0..n_experts {
                let exp_row_base = exp * 2 * full_inter;
                for base_r in [exp_row_base + inter_off, exp_row_base + full_inter + inter_off] {
                    let cs = base_r * rc13;
                    c13.extend_from_slice(&src_c13[cs..cs + local_inter * rc13]);
                    if rp13 > 0 {
                        let ps = base_r * rp13;
                        p13.extend_from_slice(&src_p13[ps..ps + local_inter * rp13]);
                    }
                }
            }

            // 2. `w2` has shape `[full_inter, hidden, n_experts]` (`rows = hidden * n_experts`, `cols = full_inter`).
            //    Slice `K` columns `[inter_off .. inter_off + local_inter)` across all `hidden * n_experts` rows!
            let (c2_canon, c2, p2) = slice_qsc_submatrix_host(
                sc,
                e2,
                full_inter,
                0,
                n_experts * hidden,
                inter_off,
                local_inter,
            )?;
            (e13.canonical, c13, p13, c2_canon, c2, p2)
        };

        if dontneed {
            sc.advise_dontneed(e13);
            sc.advise_dontneed(e2);
        }

        let w13_exp_scale = if let Some(s) = w13_scales {
            let mut both = Vec::with_capacity(2 * n_experts);
            both.extend_from_slice(s);
            both.extend_from_slice(s);
            Some(upload_f32s(ctx, &both)?)
        } else {
            None
        };

        Ok(Self {
            w13_codes: upload_bytes(ctx, &w13_c)?,
            w13_params: if !w13_p.is_empty() { Some(upload_bytes(ctx, &w13_p)?) } else { None },
            w13_exp_scale,
            w13_canonical: w13_canon,
            w13_fmt: canonical_id(w13_canon) as i32,
            w3_codes: None,
            w3_params: None,
            w3_canonical: None,
            w3_fmt: -1,
            w2_codes: upload_bytes(ctx, &w2_c)?,
            w2_params: if !w2_p.is_empty() { Some(upload_bytes(ctx, &w2_p)?) } else { None },
            w2_exp_scale: w2_scales.map(|s| upload_f32s(ctx, s)).transpose()?,
            w2_canonical: w2_canon,
            w2_fmt: canonical_id(w2_canon) as i32,
            n_experts,
            inter: local_inter,
            hidden,
        })
    }

    /// Upload separate 3D `ffn_gate_exps.weight` (`[hidden, full_inter, n_experts]`) and
    /// `ffn_up_exps.weight` (`[hidden, full_inter, n_experts]`) `.qsc` tensors (Qwen4 / Qwen3.5 MoE schema),
    /// merging each expert's local shard into `[gate_local ; up_local]` when formats match, or keeping
    /// separate `(w13, w3)` buffers with zero extra VRAM when `gate_exps` and `up_exps` use different formats!
    #[allow(clippy::too_many_arguments)]
    pub fn upload_split_gate_up(
        ctx: &Context,
        sc: &Sidecar,
        gate_name: &str,
        up_name: &str,
        gate_scales: Option<&[f32]>,
        up_scales: Option<&[f32]>,
        down_name: &str,
        w2_scales: Option<&[f32]>,
        n_experts: usize,
        full_inter: usize,
        hidden: usize,
        tp_rank: usize,
        tp_size: usize,
        dontneed: bool,
    ) -> Result<Self> {
        ensure!(matches!(tp_size, 1 | 2 | 4), "unsupported tp_size {tp_size}");
        ensure!(tp_rank < tp_size, "tp_rank {tp_rank} >= tp_size {tp_size}");
        ensure!(full_inter % tp_size == 0, "inter {full_inter} not divisible by tp_size {tp_size}");

        let eg = sc.tensor(gate_name).with_context(|| format!("missing .qsc tensor {gate_name}"))?;
        let eu = sc.tensor(up_name).with_context(|| format!("missing .qsc tensor {up_name}"))?;
        let e2 = sc.tensor(down_name).with_context(|| format!("missing .qsc tensor {down_name}"))?;
        let w13_canon = eg.canonical;
        let local_inter = full_inter / tp_size;
        let inter_off = tp_rank * local_inter;

        let be_g = eg.canonical.block_elems() as usize;
        let (cpb_g, ppb_g) = stream_bytes_per_block(eg.canonical);
        let bpr_g = hidden / be_g;
        let rc_g = bpr_g * cpb_g;
        let rp_g = bpr_g * ppb_g;
        let gc_src = sc.codes(eg);
        let gp_src = sc.params(eg);

        let (w13_c, w13_p, w3_opt) = if eg.canonical == eu.canonical {
            let uc_src = sc.codes(eu);
            let up_src = sc.params(eu);
            let mut w13_c = Vec::with_capacity(n_experts * 2 * local_inter * rc_g);
            let mut w13_p = Vec::with_capacity(n_experts * 2 * local_inter * rp_g);
            for exp in 0..n_experts {
                let base_r = exp * full_inter + inter_off;
                let cs = base_r * rc_g;
                w13_c.extend_from_slice(&gc_src[cs..cs + local_inter * rc_g]);
                w13_c.extend_from_slice(&uc_src[cs..cs + local_inter * rc_g]);
                if rp_g > 0 {
                    let ps = base_r * rp_g;
                    w13_p.extend_from_slice(&gp_src[ps..ps + local_inter * rp_g]);
                    w13_p.extend_from_slice(&up_src[ps..ps + local_inter * rp_g]);
                }
            }
            (w13_c, w13_p, None)
        } else {
            let be_u = eu.canonical.block_elems() as usize;
            let (cpb_u, ppb_u) = stream_bytes_per_block(eu.canonical);
            let bpr_u = hidden / be_u;
            let rc_u = bpr_u * cpb_u;
            let rp_u = bpr_u * ppb_u;
            let uc_src = sc.codes(eu);
            let up_src = sc.params(eu);
            let mut w1_c = Vec::with_capacity(n_experts * local_inter * rc_g);
            let mut w1_p = Vec::with_capacity(n_experts * local_inter * rp_g);
            let mut w3_c = Vec::with_capacity(n_experts * local_inter * rc_u);
            let mut w3_p = Vec::with_capacity(n_experts * local_inter * rp_u);
            for exp in 0..n_experts {
                let base_r = exp * full_inter + inter_off;
                let csg = base_r * rc_g;
                w1_c.extend_from_slice(&gc_src[csg..csg + local_inter * rc_g]);
                if rp_g > 0 {
                    let psg = base_r * rp_g;
                    w1_p.extend_from_slice(&gp_src[psg..psg + local_inter * rp_g]);
                }
                let csu = base_r * rc_u;
                w3_c.extend_from_slice(&uc_src[csu..csu + local_inter * rc_u]);
                if rp_u > 0 {
                    let psu = base_r * rp_u;
                    w3_p.extend_from_slice(&up_src[psu..psu + local_inter * rp_u]);
                }
            }
            (w1_c, w1_p, Some((eu.canonical, w3_c, w3_p)))
        };

        let (w2_canon, w2_c, w2_p) = if tp_size == 1 {
            (e2.canonical, sc.codes(e2).to_vec(), sc.params(e2).to_vec())
        } else {
            slice_qsc_submatrix_host(sc, e2, full_inter, 0, n_experts * hidden, inter_off, local_inter)?
        };

        if dontneed {
            sc.advise_dontneed(eg);
            sc.advise_dontneed(eu);
            sc.advise_dontneed(e2);
        }

        let w13_exp_scale = if gate_scales.is_some() || up_scales.is_some() {
            let mut both = Vec::with_capacity(2 * n_experts);
            if let Some(gs) = gate_scales {
                both.extend_from_slice(gs);
            } else {
                both.resize(n_experts, 1.0f32);
            }
            if let Some(us) = up_scales {
                both.extend_from_slice(us);
            } else {
                both.resize(2 * n_experts, 1.0f32);
            }
            Some(upload_f32s(ctx, &both)?)
        } else {
            None
        };

        let (w3_codes, w3_params, w3_canonical, w3_fmt) = if let Some((c3, c3_bytes, p3_bytes)) = w3_opt {
            (
                Some(upload_bytes(ctx, &c3_bytes)?),
                if !p3_bytes.is_empty() { Some(upload_bytes(ctx, &p3_bytes)?) } else { None },
                Some(c3),
                canonical_id(c3) as i32,
            )
        } else {
            (None, None, None, -1)
        };

        Ok(Self {
            w13_codes: upload_bytes(ctx, &w13_c)?,
            w13_params: if !w13_p.is_empty() { Some(upload_bytes(ctx, &w13_p)?) } else { None },
            w13_exp_scale,
            w13_canonical: w13_canon,
            w13_fmt: canonical_id(w13_canon) as i32,
            w3_codes,
            w3_params,
            w3_canonical,
            w3_fmt,
            w2_codes: upload_bytes(ctx, &w2_c)?,
            w2_params: if !w2_p.is_empty() { Some(upload_bytes(ctx, &w2_p)?) } else { None },
            w2_exp_scale: w2_scales.map(|s| upload_f32s(ctx, s)).transpose()?,
            w2_canonical: w2_canon,
            w2_fmt: canonical_id(w2_canon) as i32,
            n_experts,
            inter: local_inter,
            hidden,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        dst2src_ptr: u64,
        expert_offsets_ptr: u64,
        weights_ptr: u64,
        mid_q8_ptr: u64,
        mid_ds_ptr: u64,
        partials_ptr: u64,
        tokens: usize,
        top_k: usize,
        act_kind: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let mut qa = QscQuantXArgs {
            x_bf16: x_bf16_ptr,
            x_q8: x_q8_ptr,
            x_ds: x_ds_ptr,
            rows: tokens as i32,
            cols: self.hidden as i32,
        };
        unsafe {
            kernels.launch(
                "qsc_quant_x_q8_1_16",
                &LaunchConfig::new([tokens as u32, 1, 1], [128, 1, 1], stream),
                &mut qa,
            )?;
        }
        self.launch_prequant(
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            dst2src_ptr,
            expert_offsets_ptr,
            weights_ptr,
            mid_q8_ptr,
            mid_ds_ptr,
            partials_ptr,
            tokens,
            top_k,
            act_kind,
            gate_cap,
            up_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_prequant(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        dst2src_ptr: u64,
        expert_offsets_ptr: u64,
        weights_ptr: u64,
        mid_q8_ptr: u64,
        mid_ds_ptr: u64,
        partials_ptr: u64,
        tokens: usize,
        top_k: usize,
        act_kind: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<()> {
        let ptrs = QscMoePtrs {
            w13_codes: self.w13_codes.ptr(),
            w13_params: self.w13_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w13_exp_scale: self.w13_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
            w3_codes: self.w3_codes.as_ref().map_or(0, DeviceBuffer::ptr),
            w3_params: self.w3_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_codes: self.w2_codes.ptr(),
            w2_params: self.w2_params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_exp_scale: self.w2_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
        };
        let meta = QscMoeMeta {
            w13_canonical: self.w13_canonical,
            w13_fmt: self.w13_fmt,
            w3_canonical: self.w3_canonical,
            w3_fmt: self.w3_fmt,
            w2_canonical: self.w2_canonical,
            w2_fmt: self.w2_fmt,
            n_experts: self.n_experts,
            inter: self.inter,
            hidden: self.hidden,
        };
        Self::launch_prequant_ptrs(
            &meta,
            &ptrs,
            kernels,
            stream,
            x_bf16_ptr,
            x_q8_ptr,
            x_ds_ptr,
            dst2src_ptr,
            expert_offsets_ptr,
            weights_ptr,
            mid_q8_ptr,
            mid_ds_ptr,
            partials_ptr,
            tokens,
            top_k,
            act_kind,
            gate_cap,
            up_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_prequant_ptrs(
        meta: &QscMoeMeta,
        ptrs: &QscMoePtrs,
        kernels: &Kernels,
        stream: &Stream,
        x_bf16_ptr: u64,
        x_q8_ptr: u64,
        x_ds_ptr: u64,
        dst2src_ptr: u64,
        expert_offsets_ptr: u64,
        weights_ptr: u64,
        mid_q8_ptr: u64,
        mid_ds_ptr: u64,
        partials_ptr: u64,
        tokens: usize,
        top_k: usize,
        act_kind: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }

        let total_pairs = tokens * top_k;
        let mut ma = QscMoeArgs {
            x_bf16: x_bf16_ptr,
            x_q8: x_q8_ptr,
            x_ds: x_ds_ptr,
            dst2src: dst2src_ptr,
            expert_offsets: expert_offsets_ptr,
            weights: weights_ptr,
            w13_codes: ptrs.w13_codes,
            w13_params: ptrs.w13_params,
            w13_exp_scale: ptrs.w13_exp_scale,
            w2_codes: ptrs.w2_codes,
            w2_params: ptrs.w2_params,
            w2_exp_scale: ptrs.w2_exp_scale,
            mid_q8: mid_q8_ptr,
            mid_ds: mid_ds_ptr,
            partials: partials_ptr,
            tokens: tokens as i32,
            hidden: meta.hidden as i32,
            inter: meta.inter as i32,
            top_k: top_k as i32,
            n_experts: meta.n_experts as i32,
            w13_fmt: meta.w13_fmt,
            w2_fmt: meta.w2_fmt,
            act_kind: act_kind & !0x200,
            gate_cap,
            up_cap,
            w3_codes: ptrs.w3_codes,
            w3_params: ptrs.w3_params,
            w3_fmt: meta.w3_fmt,
            _pad_w3: 0,
        };

        let sep_w3 = ptrs.w3_codes != 0;
        let use_iq_fast = std::env::var("LUNATIC_IQ_MOE_FAST").ok().as_deref() != Some("0");
        let m1_k13 = if sep_w3 {
            None
        } else {
            match meta.w13_canonical {
                Canonical::Nvfp4 => Some("qsc_moe_w13_nvfp4_m1"),
                Canonical::Iq4Xs => Some("qsc_moe_w13_iq4xs_m1"),
                Canonical::Iq4Nl => Some("qsc_moe_w13_iq4nl_m1"),
                Canonical::Q4K => Some("qsc_moe_w13_q4k_m1"),
                Canonical::Q5K => Some("qsc_moe_w13_q5k_m1"),
                Canonical::Q8 => Some("qsc_moe_w13_q8_m1"),
                Canonical::Q2K => Some("qsc_moe_w13_q2k_m1"),
                Canonical::Q3K => Some("qsc_moe_w13_q3k_m1"),
                Canonical::Q6K => Some("qsc_moe_w13_q6k_m1"),
                Canonical::Iq3S if use_iq_fast => Some("qsc_moe_w13_iq3s_m1"),
                Canonical::Iq3Xxs if use_iq_fast => Some("qsc_moe_w13_iq3xxs_m1"),
                Canonical::Iq2Xxs if use_iq_fast => Some("qsc_moe_w13_iq2xxs_m1"),
                Canonical::Iq2S if use_iq_fast => Some("qsc_moe_w13_iq2s_m1"),
                Canonical::Iq2Xs if use_iq_fast => Some("qsc_moe_w13_iq2xs_m1"),
                Canonical::Iq1S if use_iq_fast => Some("qsc_moe_w13_iq1s_m1"),
                Canonical::Iq1M if use_iq_fast => Some("qsc_moe_w13_iq1m_m1"),
                _ => None,
            }
        };
        let is_m1_w2_8l = use_iq_fast
            && (act_kind & 0x100) != 0
            && (((meta.inter & 255) == 0
                && matches!(
                    meta.w2_canonical,
                    Canonical::Iq3S
                        | Canonical::Iq3Xxs
                        | Canonical::Iq2Xxs
                        | Canonical::Iq2S
                        | Canonical::Iq2Xs
                        | Canonical::Iq4Nl
                        | Canonical::Iq4Xs
                        | Canonical::Q5K
                        | Canonical::Q6K
                        | Canonical::Iq1S
                        | Canonical::Iq1M
                ))
                || ((meta.inter & 31) == 0 && meta.w2_canonical == Canonical::Q8)
                || ((meta.inter & 63) == 0 && meta.w2_canonical == Canonical::Nvfp4));
        let m1_k2 = match meta.w2_canonical {
            Canonical::Nvfp4 if is_m1_w2_8l => Some("qsc_moe_w2_nvfp4_m1_8l"),
            Canonical::Nvfp4 => Some("qsc_moe_w2_nvfp4_m1"),
            Canonical::Iq4Xs if is_m1_w2_8l => Some("qsc_moe_w2_iq4xs_m1_8l"),
            Canonical::Iq4Xs => Some("qsc_moe_w2_iq4xs_m1"),
            Canonical::Iq4Nl if is_m1_w2_8l => Some("qsc_moe_w2_iq4nl_m1_8l"),
            Canonical::Iq4Nl => Some("qsc_moe_w2_iq4nl_m1"),
            Canonical::Q4K => Some("qsc_moe_w2_q4k_m1"),
            Canonical::Q5K if is_m1_w2_8l => Some("qsc_moe_w2_q5k_m1_8l"),
            Canonical::Q5K => Some("qsc_moe_w2_q5k_m1"),
            Canonical::Q8 if is_m1_w2_8l => Some("qsc_moe_w2_q8_m1_8l"),
            Canonical::Q8 => Some("qsc_moe_w2_q8_m1"),
            Canonical::Q2K => Some("qsc_moe_w2_q2k_m1"),
            Canonical::Q3K => Some("qsc_moe_w2_q3k_m1"),
            Canonical::Q6K if is_m1_w2_8l => Some("qsc_moe_w2_q6k_m1_8l"),
            Canonical::Q6K => Some("qsc_moe_w2_q6k_m1"),
            Canonical::Q4_0 => Some("qsc_moe_w2_q4_0_m1"),
            Canonical::Q5_0 => Some("qsc_moe_w2_q5_0_m1"),
            Canonical::Q5_1 => Some("qsc_moe_w2_q5_1_m1"),
            Canonical::Iq3S if is_m1_w2_8l => Some("qsc_moe_w2_iq3s_m1_8l"),
            Canonical::Iq3Xxs if is_m1_w2_8l => Some("qsc_moe_w2_iq3xxs_m1_8l"),
            Canonical::Iq2Xxs if is_m1_w2_8l => Some("qsc_moe_w2_iq2xxs_m1_8l"),
            Canonical::Iq2S if is_m1_w2_8l => Some("qsc_moe_w2_iq2s_m1_8l"),
            Canonical::Iq2Xs if is_m1_w2_8l => Some("qsc_moe_w2_iq2xs_m1_8l"),
            Canonical::Iq1S if is_m1_w2_8l => Some("qsc_moe_w2_iq1s_m1_8l"),
            Canonical::Iq1M if is_m1_w2_8l => Some("qsc_moe_w2_iq1m_m1_8l"),
            _ => None,
        };
        // The `_m1` kernels read `expert_offsets[n_experts + 1 + slot]` (direct active-expert
        // layout), which only an `act_kind & 0x100` router writes; any other caller (Inkling,
        // `act_kind == 0`) must stay on the compaction kernels (`total_pairs <= 128` branch).
        if tokens == 1
            && (act_kind & 0x100) != 0
            && (m1_k13.is_some() || m1_k2.is_some())
            && (meta.inter & 31) == 0
            && (meta.hidden & 31) == 0
        {
            if let Some(k13_m1) = m1_k13 {
                let g13 = [top_k as u32, (meta.inter as u32) / 16, 1];
                let use_q8_512 = meta.w13_canonical == Canonical::Q8
                    && std::env::var("LUNATIC_MOE_512").ok().as_deref() == Some("1");
                let (k13_name, b13) = if use_q8_512 {
                    ("qsc_moe_w13_q8_m1_512", 512u32)
                } else {
                    (k13_m1, 256u32)
                };
                unsafe {
                    kernels.launch(k13_name, &pdl_cfg(g13, [b13, 1, 1], stream, true), &mut ma)?;
                }
            } else {
                let g13 = [total_pairs as u32, (meta.inter as u32).div_ceil(32), 1];
                unsafe {
                    kernels.launch("qsc_moe_w13_act_dp4a", &pdl_cfg(g13, [256, 1, 1], stream, true), &mut ma)?;
                }
            }
            if let Some(k2_m1) = m1_k2 {
                let use_q8_64r = meta.w2_canonical == Canonical::Q8
                    && matches!(meta.inter, 128 | 256)
                    && (act_kind & 0x100) != 0
                    && std::env::var("LUNATIC_MOE_ILP").ok().as_deref() != Some("0");
                let use_4l = meta.w2_canonical == Canonical::Q4K
                    && meta.inter > 0
                    && (meta.inter & 255) == 0
                    && (act_kind & 0x100) != 0
                    && std::env::var("LUNATIC_MOE_ILP").ok().as_deref() != Some("0");
                let nb32_w2 = meta.inter / 32;
                let w2_rows_per_cta: u32 = if use_4l || use_q8_64r {
                    64
                } else if is_m1_w2_8l {
                    32
                } else if nb32_w2 <= 8 {
                    32
                } else if nb32_w2 <= 16 {
                    16
                } else {
                    8
                };
                let g2 = [top_k as u32, (meta.hidden as u32).div_ceil(w2_rows_per_cta), 1];
                let k2_name = if use_q8_64r {
                    "qsc_moe_w2_q8_m1_64r"
                } else if use_4l {
                    "qsc_moe_w2_q4k_m1_4l"
                } else {
                    k2_m1
                };
                unsafe {
                    kernels.launch(k2_name, &pdl_cfg(g2, [256, 1, 1], stream, true), &mut ma)?;
                }
            } else {
                let nb32_w2 = meta.inter / 32;
                let w2_rows_per_cta: u32 = if nb32_w2 <= 8 { 32 } else if nb32_w2 <= 16 { 16 } else { 8 };
                let g2 = [total_pairs as u32, (meta.hidden as u32).div_ceil(w2_rows_per_cta), 1];
                unsafe {
                    kernels.launch("qsc_moe_w2_dp4a", &pdl_cfg(g2, [256, 1, 1], stream, true), &mut ma)?;
                }
            }
        } else if total_pairs <= 128 {
            let use_o1 = (act_kind & 0x200) != 0 && std::env::var("LUNATIC_MOE_O1").ok().as_deref() != Some("0") && !sep_w3;
            let use_ilp = use_o1 && std::env::var("LUNATIC_MOE_ILP").ok().as_deref() != Some("0");
            let use_lpt = use_ilp && std::env::var("LUNATIC_MOE_LPT").ok().as_deref() != Some("0");
            let use_w13_16_iq4xs = use_ilp && meta.w13_canonical == Canonical::Iq4Xs && (meta.inter & 15) == 0 && (meta.hidden & 255) == 0;
            let use_w13_16_spec = use_iq_fast
                && use_lpt
                && (meta.inter & 15) == 0
                && (((meta.hidden & 255) == 0
                    && matches!(
                        meta.w13_canonical,
                        Canonical::Iq3S
                            | Canonical::Iq3Xxs
                            | Canonical::Iq2Xxs
                            | Canonical::Iq2S
                            | Canonical::Iq2Xs
                            | Canonical::Q4K
                            | Canonical::Q5K
                            | Canonical::Q6K
                            | Canonical::Iq4Nl
                            | Canonical::Iq1S
                            | Canonical::Iq1M
                    ))
                    || ((meta.hidden & 31) == 0 && meta.w13_canonical == Canonical::Q8)
                    || ((meta.hidden & 63) == 0 && meta.w13_canonical == Canonical::Nvfp4));
            let use_w13_16 = use_w13_16_iq4xs || use_w13_16_spec;
            let use_w2_4l = (act_kind & 0x200) != 0 && std::env::var("LUNATIC_MOE_ILP").ok().as_deref() != Some("0") && meta.w2_canonical == Canonical::Q4K && meta.inter > 0 && (meta.inter & 255) == 0;
            let use_w2_8l_lpt = use_iq_fast
                && use_lpt
                && meta.inter > 0
                && (((meta.inter & 255) == 0
                    && matches!(
                        meta.w2_canonical,
                        Canonical::Iq3S
                            | Canonical::Iq3Xxs
                            | Canonical::Iq2Xxs
                            | Canonical::Iq2S
                            | Canonical::Iq2Xs
                            | Canonical::Iq4Nl
                            | Canonical::Iq4Xs
                            | Canonical::Q5K
                            | Canonical::Q6K
                            | Canonical::Iq1S
                            | Canonical::Iq1M
                    ))
                    || ((meta.inter & 31) == 0 && meta.w2_canonical == Canonical::Q8)
                    || ((meta.inter & 63) == 0 && meta.w2_canonical == Canonical::Nvfp4));
            let nb32_w2 = meta.inter / 32;
            let use_pdl = tokens <= 4;
            let use_q8_4l_lpt = use_w2_8l_lpt && meta.w2_canonical == Canonical::Q8 && meta.inter == 128;
            let w2_rows_per_cta: u32 = if use_w2_4l || use_q8_4l_lpt {
                64
            } else if use_w2_8l_lpt {
                32
            } else if nb32_w2 <= 8 {
                32
            } else if nb32_w2 <= 16 {
                16
            } else {
                8
            };
            let g13 = if use_w13_16 && use_lpt {
                [(meta.inter as u32) / 16, total_pairs as u32, 1]
            } else if use_w13_16 {
                [total_pairs as u32, (meta.inter as u32) / 16, 1]
            } else {
                [total_pairs as u32, (meta.inter as u32).div_ceil(32), 1]
            };
            let g2 = if (use_w2_4l && use_lpt) || use_w2_8l_lpt {
                [(meta.hidden as u32).div_ceil(w2_rows_per_cta), total_pairs as u32, 1]
            } else {
                [total_pairs as u32, (meta.hidden as u32).div_ceil(w2_rows_per_cta), 1]
            };
            let k13 = if sep_w3 {
                "qsc_moe_w13_act_dp4a"
            } else {
                match meta.w13_canonical {
                    Canonical::Iq4Xs if use_w13_16_iq4xs && use_lpt => "qsc_moe_w13_iq4xs_o1_16_lpt",
                    Canonical::Iq4Xs if use_w13_16_iq4xs => "qsc_moe_w13_iq4xs_o1_16",
                    Canonical::Iq4Xs if use_o1 => "qsc_moe_w13_iq4xs_o1",
                    Canonical::Iq4Xs => "qsc_moe_w13_iq4xs_dp4a",
                    Canonical::Iq3S if use_w13_16_spec => "qsc_moe_w13_iq3s_o1_16_lpt",
                    Canonical::Iq3Xxs if use_w13_16_spec => "qsc_moe_w13_iq3xxs_o1_16_lpt",
                    Canonical::Iq2Xxs if use_w13_16_spec => "qsc_moe_w13_iq2xxs_o1_16_lpt",
                    Canonical::Iq2S if use_w13_16_spec => "qsc_moe_w13_iq2s_o1_16_lpt",
                    Canonical::Iq2Xs if use_w13_16_spec => "qsc_moe_w13_iq2xs_o1_16_lpt",
                    Canonical::Q4K if use_w13_16_spec => "qsc_moe_w13_q4k_o1_16_lpt",
                    Canonical::Q5K if use_w13_16_spec => "qsc_moe_w13_q5k_o1_16_lpt",
                    Canonical::Q6K if use_w13_16_spec => "qsc_moe_w13_q6k_o1_16_lpt",
                    Canonical::Iq4Nl if use_w13_16_spec => "qsc_moe_w13_iq4nl_o1_16_lpt",
                    Canonical::Iq1S if use_w13_16_spec => "qsc_moe_w13_iq1s_o1_16_lpt",
                    Canonical::Iq1M if use_w13_16_spec => "qsc_moe_w13_iq1m_o1_16_lpt",
                    Canonical::Q8 if use_w13_16_spec => "qsc_moe_w13_q8_o1_16_lpt",
                    Canonical::Nvfp4 if use_w13_16_spec => "qsc_moe_w13_nvfp4_o1_16_lpt",
                    Canonical::Iq3S => "qsc_moe_w13_iq3s_dp4a",
                    Canonical::Iq3Xxs => "qsc_moe_w13_iq3xxs_dp4a",
                    Canonical::Iq2Xxs => "qsc_moe_w13_iq2xxs_dp4a",
                    Canonical::Iq2S => "qsc_moe_w13_iq2s_dp4a",
                    Canonical::Iq2Xs => "qsc_moe_w13_iq2xs_dp4a",
                    Canonical::Iq1S => "qsc_moe_w13_iq1s_dp4a",
                    Canonical::Iq1M => "qsc_moe_w13_iq1m_dp4a",
                    Canonical::Iq4Nl => "qsc_moe_w13_iq4nl_dp4a",
                    Canonical::Q4K => "qsc_moe_w13_q4k_dp4a",
                    Canonical::Nvfp4 => "qsc_moe_w13_nvfp4_dp4a",
                    Canonical::Q5K => "qsc_moe_w13_q5k_dp4a",
                    Canonical::Q8 => "qsc_moe_w13_q8_dp4a",
                    Canonical::Q2K => "qsc_moe_w13_q2k_dp4a",
                    Canonical::Q3K => "qsc_moe_w13_q3k_dp4a",
                    Canonical::Q6K => "qsc_moe_w13_q6k_dp4a",
                    _ => "qsc_moe_w13_act_dp4a",
                }
            };
            let k2 = match meta.w2_canonical {
                Canonical::Q4K if use_w2_4l && use_lpt => "qsc_moe_w2_q4k_o1_4l_lpt",
                Canonical::Q4K if use_w2_4l => "qsc_moe_w2_q4k_o1_4l",
                Canonical::Q4K if use_o1 => "qsc_moe_w2_q4k_o1",
                Canonical::Q4K => "qsc_moe_w2_q4k_dp4a",
                Canonical::Iq3S if use_w2_8l_lpt => "qsc_moe_w2_iq3s_o1_8l_lpt",
                Canonical::Iq3Xxs if use_w2_8l_lpt => "qsc_moe_w2_iq3xxs_o1_8l_lpt",
                Canonical::Iq2Xxs if use_w2_8l_lpt => "qsc_moe_w2_iq2xxs_o1_8l_lpt",
                Canonical::Iq2S if use_w2_8l_lpt => "qsc_moe_w2_iq2s_o1_8l_lpt",
                Canonical::Iq2Xs if use_w2_8l_lpt => "qsc_moe_w2_iq2xs_o1_8l_lpt",
                Canonical::Iq4Nl if use_w2_8l_lpt => "qsc_moe_w2_iq4nl_o1_8l_lpt",
                Canonical::Iq4Xs if use_w2_8l_lpt => "qsc_moe_w2_iq4xs_o1_8l_lpt",
                Canonical::Iq4Xs => "qsc_moe_w2_iq4xs_dp4a",
                Canonical::Iq4Nl => "qsc_moe_w2_iq4nl_dp4a",
                Canonical::Q5K if use_w2_8l_lpt => "qsc_moe_w2_q5k_o1_8l_lpt",
                Canonical::Q6K if use_w2_8l_lpt => "qsc_moe_w2_q6k_o1_8l_lpt",
                Canonical::Iq1S if use_w2_8l_lpt => "qsc_moe_w2_iq1s_o1_8l_lpt",
                Canonical::Iq1M if use_w2_8l_lpt => "qsc_moe_w2_iq1m_o1_8l_lpt",
                Canonical::Q8 if use_q8_4l_lpt => "qsc_moe_w2_q8_o1_4l_lpt",
                Canonical::Q8 if use_w2_8l_lpt => "qsc_moe_w2_q8_o1_8l_lpt",
                Canonical::Nvfp4 if use_w2_8l_lpt => "qsc_moe_w2_nvfp4_o1_8l_lpt",
                Canonical::Iq3S => "qsc_moe_w2_iq3s_dp4a",
                Canonical::Iq3Xxs => "qsc_moe_w2_iq3xxs_dp4a",
                Canonical::Iq2Xxs => "qsc_moe_w2_iq2xxs_dp4a",
                Canonical::Iq2S => "qsc_moe_w2_iq2s_dp4a",
                Canonical::Iq2Xs => "qsc_moe_w2_iq2xs_dp4a",
                Canonical::Iq1S => "qsc_moe_w2_iq1s_dp4a",
                Canonical::Iq1M => "qsc_moe_w2_iq1m_dp4a",
                Canonical::Nvfp4 => "qsc_moe_w2_nvfp4_dp4a",
                Canonical::Q5K => "qsc_moe_w2_q5k_dp4a",
                Canonical::Q8 => "qsc_moe_w2_q8_dp4a",
                Canonical::Q2K => "qsc_moe_w2_q2k_dp4a",
                Canonical::Q3K => "qsc_moe_w2_q3k_dp4a",
                Canonical::Q6K => "qsc_moe_w2_q6k_dp4a",
                _ => "qsc_moe_w2_dp4a",
            };
            unsafe {
                kernels.launch(k13, &pdl_cfg(g13, [256, 1, 1], stream, use_pdl), &mut ma)?;
                kernels.launch(k2, &pdl_cfg(g2, [256, 1, 1], stream, use_pdl), &mut ma)?;
            }
        } else {
            let grid_batches = total_pairs.clamp(32, 256) as u32;
            let n13_tiles = (meta.inter as u32).div_ceil(32);
            let n2_tiles = (meta.hidden as u32).div_ceil(64);
            let use_hmma = x_bf16_ptr != 0 && kernels.sm.has_imma_s8();
            let has_imma32 = kernels.sm.has_imma_s8();
            // Live RTX 5060 Ti A/B: grouped MoE NVFP4 is weight-BW bound when average tokens/expert < 64
            // (e.g. 256-expert Flint chunk=1024 -> M_e=24: HMMA.BF16 beats dynamic-quant m16n8k64 by +38%).
            // Enable native sm_120a m16n8k64 MoE only when compute-bound (M_e >= 64) or explicitly forced.
            let use_sm120_nvfp4 = x_bf16_ptr != 0
                && kernels.sm.has_nvfp4_hw()
                && meta.inter <= 2048
                && !crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4")
                && (total_pairs >= meta.n_experts.saturating_mul(64)
                    || crate::runner::env_flag("LUNATIC_FORCE_SM120_NVFP4_MOE"));
            let k13 = if sep_w3 {
                "qsc_moe_w13_act_imma"
            } else {
                match meta.w13_canonical {
                    Canonical::Iq4Xs if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq4xs_imma32",
                    Canonical::Q4K if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_q4k_imma32",
                    Canonical::Q5K if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_q5k_imma32",
                    Canonical::Q8 if has_imma32 && (meta.hidden & 127) == 0 => "qsc_moe_w13_q8_imma32",
                    Canonical::Iq3S if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq3s_imma32",
                    Canonical::Iq3Xxs if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq3xxs_imma32",
                    Canonical::Iq2Xxs if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq2xxs_imma32",
                    Canonical::Iq2S if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq2s_imma32",
                    Canonical::Iq2Xs if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq2xs_imma32",
                    Canonical::Iq4Nl if has_imma32 && use_iq_fast && (meta.hidden & 127) == 0 => "qsc_moe_w13_iq4nl_imma32",
                    Canonical::Iq1S if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq1s_imma32",
                    Canonical::Iq1M if has_imma32 && use_iq_fast && (meta.hidden & 255) == 0 => "qsc_moe_w13_iq1m_imma32",
                    Canonical::Q2K if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_q2k_imma32",
                    Canonical::Q3K if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_q3k_imma32",
                    Canonical::Q6K if has_imma32 && (meta.hidden & 255) == 0 => "qsc_moe_w13_q6k_imma32",
                    Canonical::Nvfp4 if use_sm120_nvfp4 && (meta.hidden & 63) == 0 && total_pairs <= meta.n_experts * 16 => "qsc_moe_w13_nvfp4_sm120_m32",
                    Canonical::Nvfp4 if use_sm120_nvfp4 && (meta.hidden & 63) == 0 => "qsc_moe_w13_nvfp4_sm120",
                    Canonical::Nvfp4 if use_hmma && (meta.hidden & 63) == 0 => "qsc_moe_w13_nvfp4_hmma",
                    Canonical::Nvfp4 => "qsc_moe_w13_nvfp4_imma",
                    _ => "qsc_moe_w13_act_imma",
                }
            };
            let k2 = match meta.w2_canonical {
                Canonical::Iq4Xs if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_iq4xs_imma32",
                Canonical::Q4K if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_q4k_imma32",
                Canonical::Q5K if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_q5k_imma32",
                Canonical::Q8 if has_imma32 && (meta.inter & 31) == 0 => "qsc_moe_w2_q8_imma32",
                Canonical::Q4_0 if has_imma32 && (meta.inter & 31) == 0 => "qsc_moe_w2_q4_0_imma32",
                Canonical::Q5_0 if has_imma32 && (meta.inter & 31) == 0 => "qsc_moe_w2_q5_0_imma32",
                Canonical::Q5_1 if has_imma32 && (meta.inter & 31) == 0 => "qsc_moe_w2_q5_1_imma32",
                Canonical::Iq3S if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq3s_imma32",
                Canonical::Iq3Xxs if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq3xxs_imma32",
                Canonical::Iq2Xxs if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq2xxs_imma32",
                Canonical::Iq2S if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq2s_imma32",
                Canonical::Iq2Xs if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq2xs_imma32",
                Canonical::Iq4Nl if has_imma32 && use_iq_fast && (meta.inter & 31) == 0 => "qsc_moe_w2_iq4nl_imma32",
                Canonical::Iq1S if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq1s_imma32",
                Canonical::Iq1M if has_imma32 && use_iq_fast && (meta.inter & 255) == 0 => "qsc_moe_w2_iq1m_imma32",
                Canonical::Q2K if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_q2k_imma32",
                Canonical::Q3K if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_q3k_imma32",
                Canonical::Q6K if has_imma32 && (meta.inter & 255) == 0 => "qsc_moe_w2_q6k_imma32",
                Canonical::Nvfp4 if use_sm120_nvfp4 && (meta.inter & 63) == 0 && total_pairs <= meta.n_experts * 16 => "qsc_moe_w2_nvfp4_sm120_m32",
                Canonical::Nvfp4 if use_sm120_nvfp4 && (meta.inter & 63) == 0 => "qsc_moe_w2_nvfp4_sm120",
                Canonical::Nvfp4 if use_hmma && (meta.inter & 63) == 0 => "qsc_moe_w2_nvfp4_hmma",
                Canonical::Nvfp4 => "qsc_moe_w2_nvfp4_imma",
                _ => "qsc_moe_w2_imma",
            };
            let use_sm120_k13 = k13.starts_with("qsc_moe_w13_nvfp4_sm120");
            let use_sm120_k2 = k2.starts_with("qsc_moe_w2_nvfp4_sm120");
            let grid_b_eff = if k13.ends_with("_m32") || k2.ends_with("_m32") {
                total_pairs.clamp(32, meta.n_experts.max(256)) as u32
            } else {
                grid_batches
            };
            // Swapped `[n_tiles, grid_batches, 1]` for `_imma32` and `_sm120` keeps all N-tiles of each expert co-resident in L2!
            let g13 = if k13.ends_with("_imma32") || use_sm120_k13 {
                [n13_tiles, grid_b_eff, 1]
            } else {
                [grid_batches, n13_tiles, 1]
            };
            let g2 = if k2.ends_with("_imma32") || use_sm120_k2 {
                [n2_tiles, grid_b_eff, 1]
            } else {
                [grid_batches, n2_tiles, 1]
            };
            let b13 = if k13 == "qsc_moe_w13_nvfp4_sm120" { 256u32 } else { 128u32 };
            let b2 = if k2 == "qsc_moe_w2_nvfp4_sm120" { 256u32 } else { 128u32 };
            if use_sm120_k13 {
                let m_pad8 = (tokens + 7) & !7;
                let fp4_bytes = (m_pad8 * (meta.hidden / 2) + 255) & !255;
                let n_b64_q = meta.hidden / 64;
                let q_threads = if n_b64_q <= 128 {
                    128u32
                } else if n_b64_q <= 256 {
                    256u32
                } else if n_b64_q <= 320 {
                    320u32
                } else {
                    512u32
                };
                let mut qa = QscQuantXArgs {
                    x_bf16: x_bf16_ptr,
                    x_q8: partials_ptr,
                    x_ds: partials_ptr + fp4_bytes as u64,
                    rows: tokens as i32,
                    cols: meta.hidden as i32,
                };
                unsafe {
                    kernels.launch(
                        "qsc_quant_x_nvfp4_sm120",
                        &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream),
                        &mut qa,
                    )?;
                }
            }
            unsafe {
                kernels.launch(k13, &LaunchConfig::new(g13, [b13, 1, 1], stream), &mut ma)?;
            }
            if use_sm120_k2 {
                let n_sub16 = (meta.inter / 16) as u32;
                let q_threads = n_sub16.next_multiple_of(32).clamp(32, 128);
                unsafe {
                    kernels.launch(
                        "qsc_quant_mid_q8_to_nvfp4_sm120",
                        &LaunchConfig::new([total_pairs as u32, 1, 1], [q_threads, 1, 1], stream),
                        &mut ma,
                    )?;
                }
            }
            unsafe {
                kernels.launch(k2, &LaunchConfig::new(g2, [b2, 1, 1], stream), &mut ma)?;
            }
        }
        Ok(())
    }
}
