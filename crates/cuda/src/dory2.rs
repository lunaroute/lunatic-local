//! Native zero-`cuBLAS` CUDA engine for NVIDIA **Dory 2.0 4B** (`dory2`) on the
//! GB10 (`sm_121a`), and any other NVIDIA CUDA target `QscLinear` supports.
//!
//! - Every projection and the LM head are `QscLinear`s: a projection group is
//!   split into maximal contiguous runs sharing `(canonical, NVFP4 global scale)`
//!   and each run is uploaded through `QscLinear::upload_merged_rows` (falling
//!   back to one `QscLinear` per tensor when the run cannot merge).
//! - The DeltaProduct convolution / preparation / recurrence, the attention
//!   kernels and the elementwise norms, seam and gated emits live in
//!   `crates/cuda/cu/dory2_ops.cu` (plain FMA, f32 accumulate, f16 KV with
//!   64-bit offsets).
//! - Loop conditioning is computed on the CPU in f32 for every loop count up to
//!   `max_loops` by `model::dory2::build_cond_table` and uploaded once.
//! - One target lane, `per_loop` KV caches (`3 + 3·K`), `12 + 11·K`
//!   DeltaProduct instances; a different `K` resets the lane.
//!
//! The model maths is `docs/superpowers/specs/2026-12-24-dory2-metal-design.md`
//! and the oracle is the CPU reference `model::dory2::Dory2Cpu`.

use crate::params::{Dory2AttnArgs, Dory2ElemArgs, Dory2GdpArgs};
use crate::qsc_cuda::QscLinear;
use crate::runner::{
    env_flag, sample_host_logits_with_presence, try_capture_graph, CudaSampleCfg, CudaSpecStats,
};
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, GraphExec, Kernels, LaunchConfig, MemBuffer, Sm, Stream,
};
use crate::weights::upload_f32s;
use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use model::dory2::{
    build_cond_table, CondOffK, Dory2CondTables, Dory2Config, Dory2LayerKind, Dory2KvMode, Dory2Opts,
    Dory2Quant, Dory2Visit, DORY2_ANCHOR_RING, DORY2_LAST_LOOP_UNSUPPORTED,
};
use model::sample::argmax;
use prefix_cache::{AnchorKind, PrefixReport, PromptHints, MIN_ANCHOR_LEN};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::time::Instant;

// Operation codes of `d2_elem`; mirrored at the top of `dory2_ops.cu`.
const DORY2_OP_NORM: i32 = 1;
const DORY2_OP_RESID: i32 = 2;
const DORY2_OP_RELU2: i32 = 3;
const DORY2_OP_SEAM_UPDATE: i32 = 4;
const DORY2_OP_SEAM_EXIT: i32 = 5;
const DORY2_OP_EMIT: i32 = 6;
const DORY2_OP_GATE_NORM: i32 = 7;
const DORY2_OP_RESID_NORM: i32 = 8;

/// Threads per CTA of the elementwise and DeltaProduct kernels.
const D2_BLOCK: u32 = 256;
/// Split-K factor of the M=1 attention decode.
const D2_ATTN_SPLIT_K_MAX: i32 = 32;
/// Threads per CTA of the attention kernels (also the max `head_dim`).
const D2_ATTN_BLOCK: u32 = 128;
/// Deterministic Split-K partial scratch for `QscLinear::launch_prequant_ex`.
const D2_SPLITK_BYTES: usize = 64 << 20;
/// Maximum Split-K over the active list of the `M = 1` `ReLU²`-sparse `ffn_down` GEMV.
const D2_SPARSE_SK_MAX: u32 = 32;

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

/// A tensor widened to f32, checking its GGUF dims.
fn tensor_f32(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    ensure!(got == dims, "tensor {name} has dims {got:?}, expected {dims:?}");
    gguf_f32(g, name)
}

/// A 2-D tensor widened to dense BF16 bytes (`rows × cols`).
fn gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let raw = g.tensor_bytes(name)?;
    let mut out = vec![0u8; rows * cols * 2];
    let mut frow = vec![0.0f32; cols];
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let src_row = (cols / be) * bb;
    for r in 0..rows {
        dequant_row(canon, &raw[r * src_row..(r + 1) * src_row], &mut frow);
        let dst = &mut out[r * cols * 2..(r + 1) * cols * 2];
        for (c, &v) in frow.iter().enumerate() {
            let b = half::bf16::from_f32(v).to_bits().to_le_bytes();
            dst[c * 2] = b[0];
            dst[c * 2 + 1] = b[1];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One projection group: the `.qsc` uploads of the parts in canonical order
/// plus one f32 `[cap, rows]` output buffer per `QscLinear`.
///
/// Parts of a group that share `(canonical, scalar_scale)` are merged into one
/// `QscLinear` (fewer projection launches, fewer activation reads); a run that
/// `upload_merged_rows` refuses is uploaded one tensor per `QscLinear`. Each
/// part is a `(linear index, row offset, row stride)` slice, so a consumer
/// kernel reads a part with its own row stride and column offset.
struct ProjGroup {
    parts: Vec<(usize, usize)>,
    /// Deferred per-part output scale (`1.0` unless the part was merged into an
    /// unscaled NVFP4 matrix so its `weight_scale_2` is applied by the consumer).
    part_scales: Vec<f32>,
    linears: Vec<QscLinear>,
    outs: Vec<DeviceBuffer>,
}

impl ProjGroup {
    fn part_ptr(&self, part: usize, row: usize) -> u64 {
        let (lin, off) = self.parts[part];
        let stride = self.linears[lin].rows;
        self.outs[lin].ptr() + ((row * stride + off) * 4) as u64
    }

    fn part_stride(&self, part: usize) -> usize {
        self.linears[self.parts[part].0].rows
    }
}

struct GdpW {
    proj: ProjGroup,
    out: QscLinear,
    ssm_a: DeviceBuffer,
    dt_bias: DeviceBuffer,
    conv_w: DeviceBuffer,
    norm: DeviceBuffer,
}

enum SparseDown {
    Bf16(DeviceBuffer),
    Q8 { codes: DeviceBuffer, scales: DeviceBuffer },
}

enum MixerW {
    Mlp {
        up: QscLinear,
        down: QscLinear,
        /// Transposed `ffn_down` (`[n_ff, d]`, BF16 for BF16 weights, Q8_0 for
        /// quantized weights) for the `M = 1` `ReLU²`-sparse decode path.
        down_t: Option<SparseDown>,
    },
    Attn { qkv: ProjGroup, o: QscLinear },
    Gdp(Box<GdpW>),
}

struct LayerW {
    norm: DeviceBuffer,
    adapter: Option<(QscLinear, QscLinear)>,
    mixer: MixerW,
}

struct Dory2Weights {
    embed: MemBuffer,
    layers: Vec<LayerW>,
    output_norm: DeviceBuffer,
    entry_norm: DeviceBuffer,
    state_update: QscLinear,
    state_update_bias: DeviceBuffer,
    /// `softplus(state_alpha.weight)`.
    alpha: DeviceBuffer,
    output: QscLinear,
    /// True when some weight is not a scalar format (NVFP4 / Q8), so every
    /// projection input also needs its `Q8_1_16` copy.
    needs_q8: bool,
}

impl Dory2Weights {
    /// One weight matrix: `QscLinear::upload_full` with its NVFP4 global scale,
    /// repacked for `sm_120a`/`sm_121a` when it is `Canonical::Nvfp4`.
    /// Quantize one or more floating-point (`Bf16`/`F16`/`F32`) sidecar tensors (sharing `cols`,
    /// `cols % 32 == 0`) in parallel on CPU into a single contiguous `(codes, params)` stream
    /// for `Canonical::Q8` (`Q8_0`) or `Canonical::Q4_1` (`Q4_1`).
    fn quantize_float_tensors_to_qsc(
        ctx: &Context,
        sc: &Sidecar,
        names: &[&str],
        cols: usize,
        target: Canonical,
    ) -> Result<(QscLinear, Vec<usize>)> {
        ensure!(cols % 32 == 0, "on-load quant requires cols ({cols}) % 32 == 0");
        ensure!(matches!(target, Canonical::Q8 | Canonical::Q4_1), "unsupported on-load quant {target:?}");
        let nb32 = cols / 32;
        let mut row_counts = Vec::with_capacity(names.len());
        let mut total_rows = 0usize;
        for &name in names {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            ensure!(e.dims[0] as usize == cols, "{name}: cols {} != {cols}", e.dims[0]);
            row_counts.push(e.rows as usize);
            total_rows += e.rows as usize;
        }
        let (code_b_per_blk, param_b_per_blk) = match target {
            Canonical::Q8 => (32usize, 2usize),
            Canonical::Q4_1 => (16usize, 4usize),
            _ => unreachable!(),
        };
        let row_code_b = nb32 * code_b_per_blk;
        let row_param_b = nb32 * param_b_per_blk;
        let mut codes = vec![0u8; total_rows * row_code_b];
        let mut params = vec![0u8; total_rows * row_param_b];

        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
        let mut row_base = 0usize;
        for (&name, &rows) in names.iter().zip(&row_counts) {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            let canon = e.canonical;
            let src_codes = sc.codes(e);
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let src_row_b = (cols / be) * bb;
            let dst_codes = &mut codes[row_base * row_code_b..(row_base + rows) * row_code_b];
            let dst_params = &mut params[row_base * row_param_b..(row_base + rows) * row_param_b];
            let rows_per = rows.div_ceil(n_threads).max(1);
            std::thread::scope(|scope| {
                let mut r0 = 0usize;
                for (cc, pc) in dst_codes
                    .chunks_mut(rows_per * row_code_b)
                    .zip(dst_params.chunks_mut(rows_per * row_param_b))
                {
                    let cnt = cc.len() / row_code_b;
                    let src_slice = &src_codes[r0 * src_row_b..(r0 + cnt) * src_row_b];
                    scope.spawn(move || {
                        let mut frow = vec![0.0f32; cols];
                        for lr in 0..cnt {
                            dequant_row(canon, &src_slice[lr * src_row_b..(lr + 1) * src_row_b], &mut frow);
                            let cr = &mut cc[lr * row_code_b..(lr + 1) * row_code_b];
                            let pr = &mut pc[lr * row_param_b..(lr + 1) * row_param_b];
                            match target {
                                Canonical::Q8 => {
                                    for b in 0..nb32 {
                                        let sb = &frow[b * 32..(b + 1) * 32];
                                        let mut amax = 0.0f32;
                                        for &v in sb {
                                            amax = amax.max(v.abs());
                                        }
                                        let dh = half::f16::from_f32(amax * (1.0 / 127.0));
                                        pr[b * 2..b * 2 + 2].copy_from_slice(&dh.to_le_bytes());
                                        let d = dh.to_f32();
                                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                                        let cb = &mut cr[b * 32..(b + 1) * 32];
                                        for j in 0..32 {
                                            cb[j] = (sb[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                                        }
                                    }
                                }
                                Canonical::Q4_1 => {
                                    for b in 0..nb32 {
                                        let sb = &frow[b * 32..(b + 1) * 32];
                                        let mut vmin = f32::INFINITY;
                                        let mut vmax = f32::NEG_INFINITY;
                                        for &v in sb {
                                            vmin = vmin.min(v);
                                            vmax = vmax.max(v);
                                        }
                                        let dh = half::f16::from_f32((vmax - vmin) * (1.0 / 15.0));
                                        let mh = half::f16::from_f32(vmin);
                                        pr[b * 4..b * 4 + 2].copy_from_slice(&dh.to_le_bytes());
                                        pr[b * 4 + 2..b * 4 + 4].copy_from_slice(&mh.to_le_bytes());
                                        let d = dh.to_f32();
                                        let m = mh.to_f32();
                                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                                        let cb = &mut cr[b * 16..(b + 1) * 16];
                                        for j in 0..16 {
                                            let q0 = ((sb[j] - m) * inv).round().clamp(0.0, 15.0) as u8;
                                            let q1 = ((sb[j + 16] - m) * inv).round().clamp(0.0, 15.0) as u8;
                                            cb[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                                        }
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                    });
                    r0 += cnt;
                }
            });
            row_base += rows;
        }
        let lin = QscLinear::from_host_streams(ctx, target, &codes, &params, total_rows, cols, None)?;
        Ok((lin, row_counts))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_linear(
        ctx: &Context,
        kernels: &Kernels,
        stream: &Stream,
        g: &Gguf,
        sc: &Sidecar,
        name: &str,
        enable_rep: bool,
        target_q: Option<Canonical>,
    ) -> Result<QscLinear> {
        if let Some(tq) = target_q {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            let cols = e.dims[0] as usize;
            if cols % 32 == 0 && matches!(e.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                let (lin, _) = Self::quantize_float_tensors_to_qsc(ctx, sc, &[name], cols, tq)?;
                return Ok(lin);
            }
        }
        let scale = crate::qwen35::read_nvfp4_scalar_scale(g, name)?;
        let mut lin = QscLinear::upload_full(ctx, sc, name, scale, true)?;
        if enable_rep {
            lin.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        Ok(lin)
    }

    /// Transposed BF16 copy (`[cols, rows]`) of one matrix for the `M = 1`
    /// `ReLU²`-sparse `ffn_down` kernel (`d2_ffn_down_sparse`).
    fn transposed_bf16(ctx: &Context, sc: &Sidecar, g: &Gguf, name: &str, cols: usize, rows: usize) -> Result<DeviceBuffer> {
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        ensure!(
            e.dims[0] as usize == cols && e.rows as usize == rows,
            "{name}: dims {:?} != [{cols}, {rows}]",
            e.dims
        );
        let scale = crate::qwen35::read_nvfp4_scalar_scale(g, name)?.unwrap_or(1.0);
        let canon = e.canonical;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        ensure!(cols % be == 0, "{name}: width {cols} is not a multiple of the block size {be}");
        let nb = cols / be;
        let nblk = rows * nb;
        let cpb = sc.codes(e);
        let ppb = sc.params(e);
        ensure!(cpb.len() == nblk * (cpb.len() / nblk.max(1)), "{name}: codes length");
        let clen = cpb.len() / nblk;
        let plen = if ppb.is_empty() { 0 } else { ppb.len() / nblk };
        let mut out = vec![0u16; cols * rows];
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
        let rows_per = rows.div_ceil(n_threads).max(1);
        // Threads handle disjoint output rows, so their scattered transposed cells
        // `(k, row)` are disjoint.
        #[derive(Clone, Copy)]
        struct OutPtr(*mut u16);
        unsafe impl Send for OutPtr {}
        impl OutPtr {
            fn set(self, i: usize, v: u16) {
                unsafe { *self.0.add(i) = v };
            }
        }
        let dst = OutPtr(out.as_mut_ptr());
        std::thread::scope(|scope| {
            for (ti, chunk) in (0..rows).step_by(rows_per).enumerate() {
                let _ = ti;
                let r0 = chunk;
                let r1 = (r0 + rows_per).min(rows);
                let dst = dst;
                scope.spawn(move || {
                    let mut blk = vec![0u8; bb];
                    let mut vals = vec![0f32; be];
                    for r in r0..r1 {
                        for b in 0..nb {
                            let i = r * nb + b;
                            blk.iter_mut().for_each(|x| *x = 0);
                            let cb = &cpb[i * clen..(i + 1) * clen];
                            let pb = if plen > 0 { &ppb[i * plen..(i + 1) * plen] } else { &ppb[..0] };
                            let (mut co, mut po) = (0usize, 0usize);
                            for &(stream, off, len) in quant::segments(canon) {
                                let (off, len) = (off as usize, len as usize);
                                if stream == 0 {
                                    blk[off..off + len].copy_from_slice(&cb[co..co + len]);
                                    co += len;
                                } else {
                                    blk[off..off + len].copy_from_slice(&pb[po..po + len]);
                                    po += len;
                                }
                            }
                            quant::dequant_row(canon, &blk, &mut vals);
                            for j in 0..be {
                                let k = b * be + j;
                                let v = half::bf16::from_f32(vals[j] * scale).to_bits();
                                dst.set(k * rows + r, v);
                            }
                        }
                    }
                });
            }
        });
        let bytes: Vec<u8> = out.iter().flat_map(|&b| b.to_le_bytes()).collect();
        crate::weights::upload_bytes(ctx, &bytes)
    }

    /// Transposed `Q8_0` copy (`codes: i8 [cols, rows]`, `scales: f16 [cols, rows/32]`)
    /// of one quantized `ffn_down` matrix (`1.88x` smaller VRAM & bandwidth than BF16).
    fn transposed_q8(
        ctx: &Context,
        sc: &Sidecar,
        g: &Gguf,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<(DeviceBuffer, DeviceBuffer)> {
        let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
        ensure!(
            e.dims[0] as usize == cols && e.rows as usize == rows && rows % 32 == 0,
            "{name}: dims {:?} != [{cols}, {rows}] (rows must be 32-aligned)",
            e.dims
        );
        let scale = crate::qwen35::read_nvfp4_scalar_scale(g, name)?.unwrap_or(1.0);
        let canon = e.canonical;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        ensure!(cols % be == 0, "{name}: width {cols} is not a multiple of the block size {be}");
        let nb = cols / be;
        let nblk = rows * nb;
        let cpb = sc.codes(e);
        let ppb = sc.params(e);
        let clen = cpb.len() / nblk;
        let plen = if ppb.is_empty() { 0 } else { ppb.len() / nblk };
        // Dequantize + transpose into f32 `[cols, rows]`, then quantize each row per 32.
        let mut trans = vec![0f32; cols * rows];
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
        let rows_per = rows.div_ceil(n_threads).max(1);
        #[derive(Clone, Copy)]
        struct F32Ptr(*mut f32);
        unsafe impl Send for F32Ptr {}
        impl F32Ptr {
            fn set(self, i: usize, v: f32) {
                unsafe { *self.0.add(i) = v };
            }
        }
        let dst = F32Ptr(trans.as_mut_ptr());
        std::thread::scope(|scope| {
            for r0 in (0..rows).step_by(rows_per) {
                let r1 = (r0 + rows_per).min(rows);
                scope.spawn(move || {
                    let mut blk = vec![0u8; bb];
                    let mut vals = vec![0f32; be];
                    for r in r0..r1 {
                        for b in 0..nb {
                            let i = r * nb + b;
                            blk.iter_mut().for_each(|x| *x = 0);
                            let cb = &cpb[i * clen..(i + 1) * clen];
                            let pb = if plen > 0 { &ppb[i * plen..(i + 1) * plen] } else { &ppb[..0] };
                            let (mut co, mut po) = (0usize, 0usize);
                            for &(stream, off, len) in quant::segments(canon) {
                                let (off, len) = (off as usize, len as usize);
                                if stream == 0 {
                                    blk[off..off + len].copy_from_slice(&cb[co..co + len]);
                                    co += len;
                                } else {
                                    blk[off..off + len].copy_from_slice(&pb[po..po + len]);
                                    po += len;
                                }
                            }
                            quant::dequant_row(canon, &blk, &mut vals);
                            for j in 0..be {
                                dst.set((b * be + j) * rows + r, vals[j] * scale);
                            }
                        }
                    }
                });
            }
        });
        let nb32 = rows / 32;
        let mut qcodes = vec![0u8; cols * rows];
        let mut qscales = vec![0u16; cols * nb32];
        let cols_per = cols.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            let mut c_rest = qcodes.as_mut_slice();
            let mut s_rest = qscales.as_mut_slice();
            let mut k0 = 0usize;
            while k0 < cols {
                let cnt = cols_per.min(cols - k0);
                let (cc, ct) = c_rest.split_at_mut(cnt * rows);
                let (sc_sl, st) = s_rest.split_at_mut(cnt * nb32);
                c_rest = ct;
                s_rest = st;
                let src = &trans[k0 * rows..(k0 + cnt) * rows];
                scope.spawn(move || {
                    for lr in 0..cnt {
                        let sr = &src[lr * rows..(lr + 1) * rows];
                        let cr = &mut cc[lr * rows..(lr + 1) * rows];
                        let pr = &mut sc_sl[lr * nb32..(lr + 1) * nb32];
                        for b in 0..nb32 {
                            let sb = &sr[b * 32..(b + 1) * 32];
                            let mut amax = 0.0f32;
                            for &v in sb { amax = amax.max(v.abs()); }
                            let dh = half::f16::from_f32(amax * (1.0 / 127.0));
                            pr[b] = dh.to_bits();
                            let d = dh.to_f32();
                            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let cb = &mut cr[b * 32..(b + 1) * 32];
                            for j in 0..32 {
                                cb[j] = (sb[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        }
                    }
                });
                k0 += cnt;
            }
        });
        let codes_dev = crate::weights::upload_bytes(ctx, &qcodes)?;
        let scales_dev = crate::weights::upload_bytes(ctx, bytemuck::cast_slice(&qscales))?;
        Ok((codes_dev, scales_dev))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_group(
        ctx: &Context,
        kernels: &Kernels,
        stream: &Stream,
        g: &Gguf,
        sc: &Sidecar,
        names: &[String],
        cols: usize,
        cap: usize,
        enable_rep: bool,
        target_q: Option<Canonical>,
    ) -> Result<ProjGroup> {
        ensure!(!names.is_empty(), "empty projection group");
        let mut canon = Vec::with_capacity(names.len());
        let mut rows = Vec::with_capacity(names.len());
        let mut scale = Vec::with_capacity(names.len());
        for name in names {
            let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
            ensure!(
                e.dims[0] as usize == cols,
                "tensor {name} has {} columns, expected {cols}",
                e.dims[0]
            );
            canon.push(e.canonical);
            rows.push(e.rows as usize);
            scale.push(crate::qwen35::read_nvfp4_scalar_scale(g, name)?);
        }
        if let Some(tq) = target_q {
            if cols % 32 == 0
                && canon.iter().all(|c| matches!(c, Canonical::Bf16 | Canonical::F16 | Canonical::F32))
            {
                let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let (lin, rcs) = Self::quantize_float_tensors_to_qsc(ctx, sc, &name_refs, cols, tq)?;
                let mut parts = Vec::with_capacity(rcs.len());
                let mut off = 0usize;
                for r in rcs {
                    parts.push((0usize, off));
                    off += r;
                }
                let part_scales = vec![1.0f32; parts.len()];
                let out_buf = DeviceBuffer::alloc(ctx, (cap * off * 4).max(16))?;
                return Ok(ProjGroup {
                    parts,
                    part_scales,
                    linears: vec![lin],
                    outs: vec![out_buf],
                });
            }
        }
        let mut parts: Vec<(usize, usize)> = Vec::with_capacity(names.len());
        let mut part_scales: Vec<f32> = Vec::with_capacity(names.len());
        let mut linears: Vec<QscLinear> = Vec::new();
        let mut i = 0usize;
        while i < names.len() {
            // Maximal contiguous run sharing canonical format. For NVFP4, parts
            // with different positive `weight_scale_2` still merge into one
            // unscaled matrix and defer their linear scale to `part_scales`
            // (exact: `(s * W) x == s * (W x)`). Only merge when the merged row
            // count preserves 16-row alignment for `sm_120a`/`sm_121a` repack.
            let mut j = i + 1;
            let mut sum_rows = rows[i];
            let scale_ok = |s: Option<f32>| s.map_or(true, |v| v.is_finite() && v > 0.0);
            while j < names.len()
                && canon[j] == canon[i]
                && (crate::qwen35::scales_match(scale[i], scale[j])
                    || (canon[i] == Canonical::Nvfp4 && scale_ok(scale[i]) && scale_ok(scale[j])))
            {
                // Avoid merging an aligned NVFP4 tensor with a non-16-aligned one (toy dims).
                if canon[i] == Canonical::Nvfp4 && (sum_rows & 15) == 0 && (rows[j] & 15) != 0 {
                    break;
                }
                sum_rows += rows[j];
                j += 1;
            }
            if j - i > 1 {
                let same_sc = (i + 1..j).all(|p| crate::qwen35::scales_match(scale[i], scale[p]));
                let merged_sc = if same_sc { scale[i] } else { None };
                let refs: Vec<(&str, usize, usize)> =
                    (i..j).map(|p| (names[p].as_str(), 0, rows[p])).collect();
                if let Some(merged) = QscLinear::upload_merged_rows(ctx, sc, &refs, cols, merged_sc, true)? {
                    let lin = linears.len();
                    let mut off = 0usize;
                    for p in i..j {
                        parts.push((lin, off));
                        part_scales.push(if same_sc { 1.0 } else { scale[p].unwrap_or(1.0) });
                        off += rows[p];
                    }
                    linears.push(merged);
                    i = j;
                    continue;
                }
            }
            for p in i..j {
                let lin = linears.len();
                linears.push(QscLinear::upload_full(ctx, sc, &names[p], scale[p], true)?);
                parts.push((lin, 0));
                part_scales.push(1.0);
            }
            i = j;
        }
        ensure!(parts.len() == names.len(), "projection group part bookkeeping");
        if enable_rep {
            for lin in &mut linears {
                lin.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        let mut outs = Vec::with_capacity(linears.len());
        for lin in &linears {
            outs.push(DeviceBuffer::alloc(ctx, (cap * lin.rows * 4).max(16))?);
        }
        Ok(ProjGroup { parts, part_scales, linears, outs })
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        kernels: &Kernels,
        stream: &Stream,
        g: &Gguf,
        sc: &Sidecar,
        cfg: &Dory2Config,
        cap: usize,
        req_quant: Dory2Quant,
    ) -> Result<Self> {
        let d = cfg.n_embd;
        let head_q = match req_quant {
            Dory2Quant::Q8_0 | Dory2Quant::Q4_1 => Some(Canonical::Q8),
            Dory2Quant::Bf16 | Dory2Quant::Native => None,
        };
        let trunk_q = match req_quant {
            Dory2Quant::Q8_0 => Some(Canonical::Q8),
            Dory2Quant::Q4_1 => Some(Canonical::Q4_1),
            Dory2Quant::Bf16 | Dory2Quant::Native => None,
        };
        let enable_rep = matches!(kernels.sm, Sm::Sm120a | Sm::Sm121a);
        let n_mlp = cfg.layers.iter().filter(|&&k| k == Dory2LayerKind::Mlp).count();
        let down_t_bytes = n_mlp * cfg.n_ff * d * 2;
        let sparse = match std::env::var("LUNATIC_DORY_SPARSE").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => ctx.memory_for_slots().map_or(true, |avail| avail >= down_t_bytes + (4usize << 30)),
        };
        let embed_bytes = gguf_2d_bf16(g, "token_embd.weight")?;
        let embed = MemBuffer::upload_host_mapped_or_device(ctx, &embed_bytes)?;
        let output_norm = upload_f32s(ctx, &tensor_f32(g, "output_norm.weight", &[d])?)?;
        let entry_norm = upload_f32s(ctx, &tensor_f32(g, "loop_entry_norm.weight", &[d])?)?;
        let state_update_bias = upload_f32s(ctx, &tensor_f32(g, "state_update.bias", &[d])?)?;
        let alpha: Vec<f32> = tensor_f32(g, "state_alpha.weight", &[d])?.into_iter().map(softplus).collect();
        let alpha = upload_f32s(ctx, &alpha)?;
        let state_update =
            Self::upload_linear(ctx, kernels, stream, g, sc, "state_update.weight", enable_rep, head_q)?;
        let mut output = Self::upload_linear(ctx, kernels, stream, g, sc, "output.weight", enable_rep, head_q)?;
        let _ = output.enable_q8p_screen(ctx, kernels, stream)?;

        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;

        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (p, &kind) in cfg.layers.iter().enumerate() {
            let pfx = |s: &str| format!("blk.{p}.{s}");
            let norm = upload_f32s(ctx, &tensor_f32(g, &pfx("attn_norm.weight"), &[d])?)?;
            let adapter = if p >= cfg.n_input {
                Some((
                    Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("loop_adapter_down.weight"), enable_rep, head_q)?,
                    Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("loop_adapter_up.weight"), enable_rep, head_q)?,
                ))
            } else {
                None
            };
            let mixer = match kind {
                Dory2LayerKind::Mlp => {
                    let up = Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("ffn_up.weight"), enable_rep, trunk_q)?;
                    let down = Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("ffn_down.weight"), enable_rep, trunk_q)?;
                    let down_t = if sparse {
                        if down.canonical == Canonical::Bf16 {
                            Some(SparseDown::Bf16(Self::transposed_bf16(
                                ctx, sc, g, &pfx("ffn_down.weight"), cfg.n_ff, d,
                            )?))
                        } else {
                            let (codes, scales) = Self::transposed_q8(
                                ctx, sc, g, &pfx("ffn_down.weight"), cfg.n_ff, d,
                            )?;
                            Some(SparseDown::Q8 { codes, scales })
                        }
                    } else {
                        None
                    };
                    MixerW::Mlp { up, down, down_t }
                }
                Dory2LayerKind::Attn => {
                    let qkv = Self::upload_group(
                        ctx,
                        kernels,
                        stream,
                        g,
                        sc,
                        &[pfx("attn_q.weight"), pfx("attn_k.weight"), pfx("attn_v.weight")],
                        d,
                        cap,
                        enable_rep,
                        trunk_q,
                    )?;
                    let o = Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("attn_output.weight"), enable_rep, trunk_q)?;
                    MixerW::Attn { qkv, o }
                }
                Dory2LayerKind::Gdp => {
                    // Order `[v | k | q | z | a | b]` so the leading `conv_dim`
                    // channels match `ssm_conv1d.weight`.
                    let proj = Self::upload_group(
                        ctx,
                        kernels,
                        stream,
                        g,
                        sc,
                        &[
                            pfx("attn_v.weight"),
                            pfx("attn_k.weight"),
                            pfx("attn_q.weight"),
                            pfx("attn_gate.weight"),
                            pfx("ssm_alpha.weight"),
                            pfx("ssm_beta.weight"),
                        ],
                        d,
                        cap,
                        enable_rep,
                        trunk_q,
                    )?;
                    let out = Self::upload_linear(ctx, kernels, stream, g, sc, &pfx("ssm_out.weight"), enable_rep, trunk_q)?;
                    let ssm_a = upload_f32s(ctx, &tensor_f32(g, &pfx("ssm_a"), &[hv])?)?;
                    let dt_bias = upload_f32s(ctx, &tensor_f32(g, &pfx("ssm_dt.bias"), &[hv])?)?;
                    let conv_w = upload_f32s(
                        ctx,
                        &tensor_f32(g, &pfx("ssm_conv1d.weight"), &[cfg.gdp_conv_kernel, cfg.conv_dim()])?,
                    )?;
                    let norm = upload_f32s(ctx, &tensor_f32(g, &pfx("ssm_norm.weight"), &[vd])?)?;
                    MixerW::Gdp(Box::new(GdpW { proj, out, ssm_a, dt_bias, conv_w, norm }))
                }
            };
            layers.push(LayerW { norm, adapter, mixer });
        }
        // Every linear was uploaded; check whether any is a quantized format.
        let is_quant = |w: &QscLinear| !matches!(w.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16);
        let mut needs_q8 = is_quant(&state_update) || is_quant(&output);
        for lw in &layers {
            if let Some((down, up)) = &lw.adapter {
                needs_q8 |= is_quant(down) || is_quant(up);
            }
            let group_quant = |g: &ProjGroup| g.linears.iter().any(is_quant);
            match &lw.mixer {
                MixerW::Mlp { up, down, .. } => needs_q8 |= is_quant(up) || is_quant(down),
                MixerW::Attn { qkv, o } => needs_q8 |= group_quant(qkv) || is_quant(o),
                MixerW::Gdp(w) => needs_q8 |= group_quant(&w.proj) || is_quant(&w.out),
            }
        }
        g.advise_dontneed();
        sc.advise_dontneed_all();
        Ok(Self {
            embed,
            layers,
            output_norm,
            entry_norm,
            state_update,
            state_update_bias,
            alpha,
            output,
            needs_q8,
        })
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// A f32 activation buffer `[rows, cols]` together with the BF16 and
/// `Q8_1_16` copies `QscLinear::launch_prequant_ex` reads.
struct Act {
    f32: DeviceBuffer,
    bf16: DeviceBuffer,
    q8: DeviceBuffer,
    ds: DeviceBuffer,
    cols: usize,
    quant: bool,
}

impl Act {
    fn new(ctx: &Context, rows: usize, cols: usize, quant: bool) -> Result<Self> {
        ensure!(cols % 32 == 0, "Dory2Cuda activation width {cols} is not a multiple of 32");
        let n = (rows * cols).max(1);
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(16));
        let f32 = alloc(n * 4)?;
        let bf16 = alloc(n * 2)?;
        let (q8, ds) = if quant {
            (alloc(n)?, alloc((n / 16) * 8)?)
        } else {
            (alloc(16)?, alloc(16)?)
        };
        Ok(Self { f32, bf16, q8, ds, cols, quant })
    }

    /// `(bf16, q8, ds)` pointers for row `row0` (q8/ds are 0 when unused).
    fn x_f32(&self, row0: usize) -> u64 {
        self.f32.ptr() + (row0 * self.cols * 4) as u64
    }

    fn x_ptrs(&self, row0: usize) -> (u64, u64, u64) {
        let bf = self.bf16.ptr() + (row0 * self.cols * 2) as u64;
        if self.quant {
            (bf, self.q8.ptr() + (row0 * self.cols) as u64, self.ds.ptr() + (row0 * (self.cols / 16) * 8) as u64)
        } else {
            (bf, 0, 0)
        }
    }
}

struct Dory2Scratch {
    tokens: DeviceBuffer,
    /// Absolute position of row 0 of the current batch, read by the attention
    /// kernels on the device so a captured M=1 graph replays at any position.
    pos: DeviceBuffer,
    /// Residual stream of the input and output blocks (the loop's working
    /// residual is the same buffer: the input block's output is copied to
    /// `h_in` and `s` before the first loop).
    x: DeviceBuffer,
    h_in: DeviceBuffer,
    s: DeviceBuffer,
    xl: Act,
    su: DeviceBuffer,
    mo: DeviceBuffer,
    y: Act,
    ad_raw: DeviceBuffer,
    ad: Act,
    hbuf: Act,
    attn_o: Act,
    /// Contiguous `[rows, n_head * head_dim]` F32 copy of `q` for the Tensor-Core prefill kernel.
    q_contig: DeviceBuffer,
    part_o: DeviceBuffer,
    part_ml: DeviceBuffer,
    hn: Act,
    logits: DeviceBuffer,
    q8p_xabs: DeviceBuffer,
    q8p_meta: DeviceBuffer,
    d_argmax: DeviceBuffer,
    conv: DeviceBuffer,
    decay: DeviceBuffer,
    beta: DeviceBuffer,
    gdp_o: DeviceBuffer,
    pre: Act,
    splitk: DeviceBuffer,
    /// `ReLU²`-sparse `ffn_down`: active indices, values and count.
    sp_idx: DeviceBuffer,
    sp_val: DeviceBuffer,
    sp_cnt: DeviceBuffer,
    sp_part: DeviceBuffer,
    gdp_state: DeviceBuffer,
    gdp_tail: DeviceBuffer,
    /// Reusable single-layer read-only scratch for segmented `eval_logits_batch`.
    seg_gdp_state: DeviceBuffer,
    seg_gdp_tail: DeviceBuffer,
    kv: DeviceBuffer,
    gdp_state_stride: usize,
    gdp_tail_stride: usize,
}

impl Dory2Scratch {
    fn new(ctx: &Context, cfg: &Dory2Config, cap: usize, quant: bool, max_loops: usize, ctx_len: usize) -> Result<Self> {
        let d = cfg.n_embd;
        let (m, hv) = (cfg.gdp_householder, cfg.gdp_val_heads);
        let vd = hv * cfg.gdp_val_dim;
        let (qd, kvd) = (cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(16).next_multiple_of(16));
        let f = |len: usize| alloc(cap * len * 4);

        let gdp_state_stride = hv * cfg.gdp_val_dim * cfg.gdp_key_dim;
        let gdp_tail_stride = cfg.gdp_conv_kernel.saturating_sub(1) * cfg.conv_dim();
        let instances = cfg.gdp_instances(max_loops);
        let caches = cfg.attn_caches(max_loops);
        let kv_bytes = caches * ctx_len * 2 * kvd * 2;
        let kv = alloc(kv_bytes.max(256))?;

        Ok(Self {
            tokens: alloc(cap * 4)?,
            pos: alloc(16)?,
            x: f(d)?,
            h_in: f(d)?,
            s: f(d)?,
            xl: Act::new(ctx, cap, d, quant)?,
            su: f(d)?,
            mo: f(d)?,
            y: Act::new(ctx, cap, d, quant)?,
            ad_raw: f(cfg.adapter_rank)?,
            ad: Act::new(ctx, cap, cfg.adapter_rank, quant)?,
            hbuf: Act::new(ctx, cap, cfg.n_ff, quant)?,
            attn_o: Act::new(ctx, cap, qd, quant)?,
            q_contig: alloc(cap * qd * 4)?,
            part_o: alloc(D2_ATTN_SPLIT_K_MAX as usize * cfg.n_head * cfg.head_dim * 4)?,
            part_ml: alloc(D2_ATTN_SPLIT_K_MAX as usize * cfg.n_head * 2 * 4)?,
            hn: Act::new(ctx, 1, d, quant)?,
            logits: alloc(cfg.n_vocab * 4)?,
            q8p_xabs: alloc(4 * (d / 16).max(1) * 4)?,
            q8p_meta: alloc(4 * 32)?,
            d_argmax: alloc(16)?,
            conv: f(cfg.conv_dim())?,
            decay: f(hv)?,
            beta: f(m * hv)?,
            gdp_o: f(vd)?,
            pre: Act::new(ctx, cap, vd, quant)?,
            splitk: alloc(D2_SPLITK_BYTES)?,
            sp_idx: alloc(cfg.n_ff * 4)?,
            sp_val: alloc(cfg.n_ff * 4)?,
            sp_cnt: alloc(16)?,
            sp_part: alloc(D2_SPARSE_SK_MAX as usize * d * 4)?,
            gdp_state: alloc((instances * gdp_state_stride * 4).max(16))?,
            gdp_tail: alloc((instances * gdp_tail_stride * 4).max(16))?,
            seg_gdp_state: alloc((gdp_state_stride * 4).max(16))?,
            seg_gdp_tail: alloc((gdp_tail_stride * 4).max(16))?,
            kv,
            gdp_state_stride,
            gdp_tail_stride,
        })
    }
}

// ---------------------------------------------------------------------------
// Prefix anchors
// ---------------------------------------------------------------------------

/// What an anchor holds besides its snapshot.
struct AnchorMeta {
    /// The tokens from position 0 up to the anchor; their KV is in the pool.
    tokens: Vec<u32>,
    /// The system-and-tools anchor; never evicted while pinned.
    pinned: bool,
    /// Last taken or used, for oldest-first eviction.
    tick: u64,
}

/// One ring entry: a copy of the lane's DeltaProduct states and convolution
/// tails at the anchor position, allocated the first time the slot is used.
struct AnchorSlot {
    state: Option<DeviceBuffer>,
    tail: Option<DeviceBuffer>,
    meta: Option<AnchorMeta>,
}

/// How a request starts from the lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reuse {
    /// Nothing reusable: zero the recurrent state, prefill from token 0.
    Cold,
    /// The lane's history is a prefix of the prompt: carry on from its end.
    Live(usize),
    /// Restore ring slot `.0`, whose anchor holds the first `.1` tokens.
    Anchor(usize, usize),
}

impl Reuse {
    fn len(self) -> usize {
        match self {
            Reuse::Cold => 0,
            Reuse::Live(n) | Reuse::Anchor(_, n) => n,
        }
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// NVIDIA Dory 2.0 4B on CUDA: one target lane (per-loop KV caches and
/// DeltaProduct states) for the current loop count, sized at load for
/// `max_loops`, plus a ring of [`DORY2_ANCHOR_RING`] prefix anchors.
///
/// An anchor is a snapshot of every DeltaProduct visit's state and conv tail
/// at a token position, with the tokens up to it. Restoring one copies the
/// snapshot back and cuts the history (and so the KV, which is never read at
/// or past the history's end) to that position. The KV below an anchor is the
/// live pool's, so every write at position `p` drops the anchors longer than
/// `p`; every anchor left is therefore a prefix of what the pool holds. The
/// ring's worst case is eight snapshots of the `max_loops` state and tail; a
/// slot's storage is allocated the first time the slot is used.
pub struct Dory2Cuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    pub kernels: Kernels,
    cfg: Dory2Config,
    quant: Dory2Quant,
    loops: usize,
    default_loops: usize,
    max_loops: usize,
    ctx_cap: usize,
    chunk: usize,
    schedule: Vec<Dory2Visit>,
    history: Vec<u32>,
    anchors: Vec<AnchorSlot>,
    burst_state: Option<DeviceBuffer>,
    burst_tail: Option<DeviceBuffer>,
    tick: u64,
    hints: PromptHints,
    report: PrefixReport,
    last_prefix_hit: usize,
    graph_m1: Vec<Option<GraphExec>>,
    m1_warmed: Vec<bool>,
    graph_m1_greedy: Vec<Option<GraphExec>>,
    m1_greedy_warmed: Vec<bool>,
    weights: Dory2Weights,
    sc: Dory2Scratch,
    d_cond: DeviceBuffer,
    cond_offs: Vec<CondOffK>,
    /// `LUNATIC_DORY_F32X=0` disables the exact `bf16 × f32` `M = 1` GEMV for BF16 weights.
    f32x_off: bool,
    /// `100.0f` per element (`[n_head * 128]`): identity sigmoid gate (`1/(1+e^-100) == 1.0`) for `gl_attn_prefill_tc`.
    d_gate_open: DeviceBuffer,
    /// `LUNATIC_DORY_OLD_ATTN=1` forces the scalar per-warp prefill/decode attention kernels.
    old_attn: bool,
    /// Decode attention Split-K, auto-sized to saturate `kernels.sm_count`.
    attn_split_k: i32,
    /// Sparse `ffn_down` Split-K, auto-sized to saturate `kernels.sm_count`.
    sparse_sk: u32,
    /// FP4xFP4 `W4A4` prefill for repacked NVFP4 (`m >= 65`); default on for `sm_120a`/`sm_121a`, `LUNATIC_DORY_W4A4=0` opts out.
    allow_w4a4: bool,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

impl Dory2Cuda {
    /// Open the engine on `dev` with the sidecar `sc` of `g` at `ctx_len`
    /// tokens and prefill `chunk` tokens per batch. `opts` supplies the loop
    /// count (`loops`), the loop cap (`max_loops`) and the cache mode
    /// (`per_loop` only).
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        opts: Dory2Opts,
    ) -> Result<Self> {
        Self::open_on_device_with_quant(dev, g, sc, ctx_len, chunk, opts, Dory2Quant::Native)
    }

    pub fn open_on_device_with_quant(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        opts: Dory2Opts,
        req_quant: Dory2Quant,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, _) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let cfg = Dory2Config::from_gguf(g)?;

        ensure!(opts.kv_mode == Dory2KvMode::PerLoop, "{}", DORY2_LAST_LOOP_UNSUPPORTED);
        ensure!(
            (1..=cfg.max_loops).contains(&opts.max_loops),
            "Dory2Cuda max_loops {} is outside 1..={} (the model's dory2.num_loops)",
            opts.max_loops,
            cfg.max_loops
        );
        ensure!(
            (1..=opts.max_loops).contains(&opts.loops),
            "Dory2Cuda loops {} is outside 1..={} (max_loops)",
            opts.loops,
            opts.max_loops
        );
        ensure!(
            ctx_len <= cfg.n_ctx_train,
            "Dory2Cuda ctx {ctx_len} exceeds dory2.context_length {} (the model's trained context)",
            cfg.n_ctx_train
        );
        ensure!(ctx_len >= 1, "context length must be at least 1");
        // The attention kernels hold `head_dim` in at most 4 registers per lane
        // (one warp per query head) and read one output dim per thread of a
        // 128-thread CTA.
        ensure!(
            cfg.head_dim % 16 == 0 && cfg.head_dim <= D2_ATTN_BLOCK as usize,
            "Dory2Cuda attention.key_length {} must be a multiple of 16 and at most {}",
            cfg.head_dim,
            D2_ATTN_BLOCK
        );
        ensure!(
            cfg.n_head % cfg.n_head_kv == 0,
            "Dory2Cuda attention.head_count {} is not a multiple of attention.head_count_kv {}",
            cfg.n_head,
            cfg.n_head_kv
        );
        let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
        let gsz = vd / cfg.gdp_key_heads;
        ensure!(
            gsz % 16 == 0,
            "Dory2Cuda group width (inner_size / ssm.group_count) {gsz} must be a multiple of 16"
        );
        let caches = cfg.attn_caches(opts.max_loops) as u64;
        let kv_elems = caches
            .checked_mul(ctx_len as u64)
            .and_then(|v| v.checked_mul(2 * cfg.n_head_kv as u64 * cfg.head_dim as u64))
            .context("Dory2Cuda: KV pool element count overflows u64")?;
        ensure!(
            kv_elems < (1u64 << 63),
            "Dory2Cuda: {caches} KV caches x {ctx_len} tokens x 2 x {} x {} f16 exceeds the 64-bit KV address space",
            cfg.n_head_kv,
            cfg.head_dim
        );

        let cap = chunk.clamp(1, ctx_len);
        // The conditioning table is read from the GGUF, so build it before the
        // weight uploads advise the payload pages away.
        let tables = Dory2CondTables::build(g, &cfg)?;
        let (cond_tab, cond_offs) = build_cond_table(&cfg, &tables, opts.max_loops);
        let d_cond = upload_f32s(&ctx, &cond_tab)?;
        let weights = Dory2Weights::load(&ctx, &kernels, &stream, g, sc, &cfg, cap, req_quant)?;
        let quant = match req_quant {
            Dory2Quant::Q8_0 | Dory2Quant::Q4_1 if weights.needs_q8 => req_quant,
            _ if weights.needs_q8 => Dory2Quant::Native,
            _ => Dory2Quant::Bf16,
        };
        let scratch = Dory2Scratch::new(&ctx, &cfg, cap, weights.needs_q8, opts.max_loops, ctx_len)?;
        let schedule = cfg.schedule(opts.loops);

        let (free_now, _) = ctx.mem_info().unwrap_or((0, 0));
        let used_mib = free_before.saturating_sub(free_now) as f64 / (1024.0 * 1024.0);
        let dev_name = dev.name().unwrap_or_else(|_| "CUDA".into());
        eprintln!(
            "Dory2Cuda loaded ({dev_name} {}): {} dory2 (E={}, FF={}, {}/{}x{}H, GDP {}x{}/{}/{}x{}, vocab={}, ctx={}, chunk={}, K={}, max={}, kv=f16) {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(),
            cfg.layers.len(),
            cfg.n_embd,
            cfg.n_ff,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            cfg.gdp_householder,
            cfg.gdp_key_heads,
            cfg.gdp_key_dim,
            cfg.gdp_val_heads,
            cfg.gdp_val_dim,
            cfg.n_vocab,
            ctx_len,
            cap,
            opts.loops,
            opts.max_loops,
            used_mib,
            t0.elapsed().as_secs_f64() * 1e3,
        );

        let d_gate_open = upload_f32s(&ctx, &vec![100.0f32; cfg.n_head * cfg.head_dim])?;
        let attn_split_k = (((kernels.sm_count as usize * 4) / cfg.n_head_kv.max(1)).clamp(8, D2_ATTN_SPLIT_K_MAX as usize)) as i32;
        let sparse_ctas_x = (cfg.n_embd / 8).div_ceil(128).max(1);
        let sparse_sk = ((kernels.sm_count as usize * 2) / sparse_ctas_x).clamp(4, D2_SPARSE_SK_MAX as usize) as u32;
        let e = Self {
            dev,
            sm,
            ctx,
            stream,
            kernels,
            cfg,
            quant,
            loops: opts.loops,
            default_loops: opts.loops,
            max_loops: opts.max_loops,
            ctx_cap: ctx_len,
            chunk: cap,
            schedule,
            history: Vec::new(),
            anchors: Vec::new(),
            burst_state: None,
            burst_tail: None,
            tick: 0,
            hints: PromptHints::default(),
            report: PrefixReport::default(),
            last_prefix_hit: 0,
            graph_m1: (0..opts.max_loops).map(|_| None).collect(),
            m1_warmed: vec![false; opts.max_loops],
            graph_m1_greedy: (0..opts.max_loops).map(|_| None).collect(),
            m1_greedy_warmed: vec![false; opts.max_loops],
            weights,
            sc: scratch,
            d_cond,
            cond_offs,
            f32x_off: std::env::var("LUNATIC_DORY_F32X").ok().as_deref() == Some("0"),
            d_gate_open,
            old_attn: std::env::var("LUNATIC_DORY_OLD_ATTN").ok().as_deref() == Some("1"),
            attn_split_k,
            sparse_sk,
            allow_w4a4: matches!(sm, Sm::Sm120a | Sm::Sm121a) && std::env::var("LUNATIC_DORY_W4A4").ok().as_deref() != Some("0"),
            model_path: g.path.clone(),
            kv_snapshot: crate::kv_snapshot::env_path(&g.path),
        };
        e.zero_lane()?;
        Ok(e)
    }

    /// Open on `device` (a CUDA ordinal) with the loop settings from the
    /// `LUNATIC_DORY_*` variables and the default prefill chunk.
    pub fn open_default(g: &Gguf, sc: &Sidecar, ctx_len: usize, chunk: usize, device: u32) -> Result<Self> {
        Self::open_default_with_quant(g, sc, ctx_len, chunk, Dory2Quant::Native, device)
    }

    pub fn open_default_with_quant(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        quant: Dory2Quant,
        device: u32,
    ) -> Result<Self> {
        let cfg = Dory2Config::from_gguf(g)?;
        let opts = Dory2Opts::from_lookup(ctx_len, cfg.max_loops, &|k| std::env::var(k).ok())?;
        let dev = Device::get(device as usize)?;
        Self::open_on_device_with_quant(dev, g, sc, ctx_len, chunk, opts, quant)
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn backend_summary(&self) -> String {
        format!(
            "cuda TP=1 ({}), dory2 {}, K={}/{} max, kv=f16",
            self.device_name(),
            self.quant.name(),
            self.loops,
            self.max_loops
        )
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn default_loops(&self) -> usize {
        self.default_loops
    }

    pub fn max_loops(&self) -> usize {
        self.max_loops
    }

    pub fn quant(&self) -> Dory2Quant {
        self.quant
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// The model's trained context length (`dory2.context_length`).
    pub fn trained_ctx_len(&self) -> usize {
        self.cfg.n_ctx_train
    }

    /// Whether the `M = 1` decode graph for `loops` is captured: the first decode
    /// step at a loop count warms the launch list, the second captures it.
    pub fn m1_graph_captured(&self, loops: usize) -> bool {
        loops >= 1 && self.graph_m1.get(loops - 1).is_some_and(|g| g.is_some())
    }

    fn cond_ptr(&self, off: u32) -> u64 {
        self.d_cond.ptr() + off as u64 * 4
    }

    /// Zero every DeltaProduct state and convolution tail of the lane. The KV
    /// pool needs no clearing because positions at or past the history's end
    /// are never read.
    fn zero_lane(&self) -> Result<()> {
        self.sc.gdp_state.zero_async(&self.stream)?;
        self.sc.gdp_tail.zero_async(&self.stream)?;
        self.stream.synchronize()
    }

    fn clear_states(&mut self) -> Result<()> {
        self.history.clear();
        self.zero_lane()
    }

    pub fn tok_hist(&self) -> &[u32] {
        &self.history
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<std::path::PathBuf>) -> Result<()> {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(&self.model_path)));
        Ok(())
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        let kv_tok_bytes = 2 * self.cfg.n_head_kv * self.cfg.head_dim * 2;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Dory2,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: false,
            n_layers: self.cfg.layers.len(),
            kv_tok_bytes,
            mtp: false,
        }
    }

    /// `serve --kv-snapshot`: dump active loop KV `[0..len)` and live DeltaProduct state atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
        let Some((ref path, ident)) = self.kv_snapshot else {
            return Ok(false);
        };
        let len = self.history.len();
        if len == 0 {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.ctx.bind()?;
        self.stream.synchronize()?;

        let kv_tok_bytes = 2 * self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let caches = self.cfg.attn_caches(self.loops);
        let instances = self.cfg.gdp_instances(self.loops);
        let row_bytes = len * kv_tok_bytes;
        let cache_stride = self.ctx_cap * kv_tok_bytes;
        let st_bytes = instances * self.sc.gdp_state_stride * 4;
        let tl_bytes = instances * self.sc.gdp_tail_stride * 4;

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(self.loops);
        w.usize(len);
        w.tokens(&self.history);
        if row_bytes > 0 {
            let mut buf = vec![0u8; row_bytes];
            for slot in 0..caches {
                let src = self.sc.kv.ptr() + (slot * cache_stride) as u64;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, row_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        if st_bytes > 0 {
            let mut buf = vec![0u8; st_bytes];
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), self.sc.gdp_state.ptr(), st_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        if tl_bytes > 0 {
            let mut buf = vec![0u8; tl_bytes];
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), self.sc.gdp_tail.ptr(), tl_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "Dory2: saved kv snapshot {} ({len} tokens, loops={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            self.loops,
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Dory2: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok((len, loops)) => {
                eprintln!(
                    "Dory2: restored kv snapshot {} ({len} tokens, loops={loops}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Dory2: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset_state();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<(usize, usize)> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let loops = r.usize()?;
        ensure!(loops >= 1 && loops <= self.max_loops, "snapshot loops {loops} out of 1..={}", self.max_loops);
        let len = r.usize()?;
        ensure!(len > 0 && len <= self.ctx_cap, "invalid snapshot length {len}");
        let history = r.tokens(len)?;

        self.set_loops(loops)?;
        let kv_tok_bytes = 2 * self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let caches = self.cfg.attn_caches(loops);
        let instances = self.cfg.gdp_instances(loops);
        let row_bytes = len * kv_tok_bytes;
        let cache_stride = self.ctx_cap * kv_tok_bytes;
        let st_bytes = instances * self.sc.gdp_state_stride * 4;
        let tl_bytes = instances * self.sc.gdp_tail_stride * 4;

        self.ctx.bind()?;
        if row_bytes > 0 {
            for slot in 0..caches {
                let dst = self.sc.kv.ptr() + (slot * cache_stride) as u64;
                let s = r.bytes(row_bytes)?;
                unsafe {
                    crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), row_bytes, &self.stream)?;
                }
            }
        }
        if st_bytes > 0 {
            let s = r.bytes(st_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.sc.gdp_state.ptr(), s.as_ptr(), st_bytes, &self.stream)?;
            }
        }
        if tl_bytes > 0 {
            let s = r.bytes(tl_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.sc.gdp_tail.ptr(), s.as_ptr(), tl_bytes, &self.stream)?;
            }
        }
        r.finish()?;
        self.stream.synchronize()?;

        self.history = history;
        self.last_prefix_hit = 0;
        let _ = self.take_anchor(false);
        Ok((len, loops))
    }

    pub fn reset_state(&mut self) -> Result<()> {
        self.drop_anchors_beyond(0);
        self.last_prefix_hit = 0;
        self.clear_states()
    }

    /// Switch the lane's loop count. A different `K` resets the lane: its
    /// states are zeroed, its anchors and history dropped, so the next request
    /// is cold.
    pub fn set_loops(&mut self, loops: usize) -> Result<()> {
        ensure!(
            (1..=self.max_loops).contains(&loops),
            "loop count {loops} is outside 1..={} (max_loops)",
            self.max_loops
        );
        if loops == self.loops {
            return Ok(());
        }
        self.drop_anchors_beyond(0);
        self.last_prefix_hit = 0;
        self.history.clear();
        self.zero_lane()?;
        self.loops = loops;
        self.schedule = self.cfg.schedule(loops);
        Ok(())
    }

    /// Structural positions of the next prompt (from the server's renderer);
    /// prefill cuts its batches at them and anchors there.
    pub fn set_prompt_hints(&mut self, hints: PromptHints) {
        self.hints = hints;
    }

    /// What the last `eval_logits`, `eval_logits_batch` or `prime_prefix`
    /// reused. After `eval_logits_batch` it describes the prefix prime, not the
    /// last suffix.
    pub fn last_prefix_report(&self) -> PrefixReport {
        self.report.clone()
    }

    /// Tokens of the last restore that reused cached state (0 on a miss).
    pub fn last_prefix_hit(&self) -> usize {
        self.last_prefix_hit
    }

    /// Tokens of `ids` that `eval_logits` would reuse now. Changes nothing.
    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        self.plan_reuse(ids, false).len()
    }

    fn check_vocab(&self, ids: &[u32]) -> Result<()> {
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.n_vocab) {
            bail!("token id {bad} is outside the vocabulary of {}", self.cfg.n_vocab);
        }
        Ok(())
    }

    fn check_request(&self, ids: &[u32]) -> Result<()> {
        self.check_vocab(ids)?;
        ensure!(
            ids.len() <= self.ctx_cap,
            "prompt of {} tokens exceeds the context of {}",
            ids.len(),
            self.ctx_cap
        );
        Ok(())
    }

    /// The longest reusable start of `ids`: the history if it is a prefix, or
    /// the longest anchor that is, of at most `ids.len()` tokens with
    /// `allow_exact` and fewer otherwise.
    fn plan_reuse(&self, ids: &[u32], allow_exact: bool) -> Reuse {
        let limit = if allow_exact { ids.len() } else { ids.len().saturating_sub(1) };
        let h = &self.history;
        let live = if h.len() <= limit && ids.starts_with(h) { h.len() } else { 0 };
        let best = self
            .anchors
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.meta.as_ref().map(|m| (i, m.tokens.len(), &m.tokens)))
            .filter(|(_, l, t)| *l <= limit && ids.starts_with(t))
            .max_by_key(|&(_, l, _)| l);
        match best {
            Some((i, l, _)) if l > live => Reuse::Anchor(i, l),
            _ if live > 0 => Reuse::Live(live),
            _ => Reuse::Cold,
        }
    }

    /// Put the lane at the reusable start of `ids` and record the report;
    /// returns its length.
    fn begin(&mut self, ids: &[u32], allow_exact: bool) -> Result<usize> {
        let plan = self.plan_reuse(ids, allow_exact);
        let entries: Vec<&[u32]> = std::iter::once(self.history.as_slice())
            .chain(self.anchors.iter().filter_map(|a| a.meta.as_ref().map(|m| m.tokens.as_slice())))
            .collect();
        let report = prefix_cache::build_simple_report(ids, plan.len(), entries, false, false, false);
        match plan {
            Reuse::Cold => self.clear_states()?,
            Reuse::Live(_) => {}
            Reuse::Anchor(slot, _) => self.restore(slot)?,
        }
        self.report = report;
        self.last_prefix_hit = plan.len();
        Ok(plan.len())
    }

    /// Prime the lane with all of `prefix` and make sure an anchor holds it;
    /// returns the tokens reused. Like Metal's `prime`, the prompt hints place
    /// anchors inside the primed prefix too; the prefix end is anchored below.
    fn prime(&mut self, prefix: &[u32]) -> Result<usize> {
        let start = self.begin(prefix, true)?;
        if start < prefix.len() {
            let _ = self.prefill_from(prefix, start, true, false)?;
        }
        let pinned = self.hints.base_end == Some(prefix.len());
        self.take_anchor(pinned)?;
        Ok(start)
    }

    /// Drop every anchor longer than `pos` tokens.
    fn drop_anchors_beyond(&mut self, pos: usize) {
        for a in &mut self.anchors {
            if a.meta.as_ref().is_some_and(|m| m.tokens.len() > pos) {
                a.meta = None;
            }
        }
    }

    fn anchor_slot_of(&self, tokens: &[u32]) -> Option<usize> {
        self.anchors.iter().position(|a| a.meta.as_ref().is_some_and(|m| m.tokens == tokens))
    }

    /// Anchor the lane's current history, pinned or not. An anchor of the same
    /// tokens is reused; otherwise a free ring entry, a new one while the ring
    /// is short of [`DORY2_ANCHOR_RING`], or the oldest unpinned. A new pinned
    /// anchor unpins the previous one.
    fn take_anchor(&mut self, pinned: bool) -> Result<()> {
        if self.history.is_empty() {
            return Ok(());
        }
        self.tick += 1;
        let tick = self.tick;
        if pinned {
            for m in self.anchors.iter_mut().filter_map(|a| a.meta.as_mut()) {
                m.pinned = false;
            }
        }
        if let Some(i) = self.anchor_slot_of(&self.history) {
            let m = self.anchors[i].meta.as_mut().unwrap();
            m.tick = tick;
            m.pinned |= pinned;
            return Ok(());
        }
        let slot = if let Some(i) = self.anchors.iter().position(|a| a.meta.is_none()) {
            i
        } else if self.anchors.len() < DORY2_ANCHOR_RING {
            self.anchors.push(AnchorSlot { state: None, tail: None, meta: None });
            self.anchors.len() - 1
        } else {
            self.anchors
                .iter()
                .enumerate()
                .filter(|(_, a)| a.meta.as_ref().is_some_and(|m| !m.pinned))
                .min_by_key(|(_, a)| a.meta.as_ref().unwrap().tick)
                .map(|(i, _)| i)
                .context("every anchor is pinned")?
        };
        // The slot's old anchor goes first, so a failed copy leaves no anchor
        // pointing at a half-written snapshot.
        self.anchors[slot].meta = None;
        let a = &mut self.anchors[slot];
        if a.state.is_none() {
            a.state = Some(DeviceBuffer::alloc(&self.ctx, self.sc.gdp_state.len())?);
            a.tail = Some(DeviceBuffer::alloc(&self.ctx, self.sc.gdp_tail.len())?);
        }
        let (state, tail) = (a.state.as_ref().unwrap().ptr(), a.tail.as_ref().unwrap().ptr());
        copy_dtod_async(state, self.sc.gdp_state.ptr(), self.sc.gdp_state.len(), &self.stream)?;
        copy_dtod_async(tail, self.sc.gdp_tail.ptr(), self.sc.gdp_tail.len(), &self.stream)?;
        self.stream.synchronize()?;
        self.anchors[slot].meta = Some(AnchorMeta { tokens: self.history.clone(), pinned, tick });
        Ok(())
    }

    /// Copy ring slot `slot`'s snapshot back and cut the history to it.
    fn restore(&mut self, slot: usize) -> Result<()> {
        let (tokens, state, tail) = {
            let a = &self.anchors[slot];
            let m = a.meta.as_ref().context("restoring an empty anchor slot")?;
            let state = a.state.as_ref().context("anchor slot has no snapshot")?.ptr();
            let tail = a.tail.as_ref().context("anchor slot has no snapshot")?.ptr();
            (m.tokens.clone(), state, tail)
        };
        // History first: if the copy fails, the next request runs cold.
        self.history.clear();
        copy_dtod_async(self.sc.gdp_state.ptr(), state, self.sc.gdp_state.len(), &self.stream)?;
        copy_dtod_async(self.sc.gdp_tail.ptr(), tail, self.sc.gdp_tail.len(), &self.stream)?;
        self.stream.synchronize()?;
        self.history = tokens;
        self.tick += 1;
        self.anchors[slot].meta.as_mut().unwrap().tick = self.tick;
        Ok(())
    }

    /// Anchor targets strictly inside `(start, len)`: `base_end` (pinned),
    /// each breakpoint and `pre_gen_end`, as `plan_prefill_anchors` places
    /// them without periodic checkpoints.
    fn anchor_targets(&self, len: usize, start: usize) -> Vec<(usize, AnchorKind)> {
        let mut targets = self.hints.plan_prefill_anchors(len, start, 1, MIN_ANCHOR_LEN, 0);
        if let Some(p) = self.hints.pre_gen_end {
            if p >= MIN_ANCHOR_LEN && p > start && p < len {
                if let Some(t) = targets.iter_mut().find(|(q, _)| *q == p) {
                    t.1 = t.1.max(AnchorKind::PromptEnd);
                } else {
                    targets.push((p, AnchorKind::PromptEnd));
                    targets.sort_unstable_by_key(|&(q, _)| q);
                }
            }
        }
        targets
    }

    /// Prefill `ids[start..]` after a history equal to `ids[..start]`. With
    /// `anchored`, batches are cut at the hint targets and an anchor is taken
    /// at each. Returns the last token's logits if `want_logits`.
    fn prefill_from(&mut self, ids: &[u32], start: usize, anchored: bool, want_logits: bool) -> Result<Option<Vec<f32>>> {
        debug_assert!(start < ids.len());
        debug_assert_eq!(self.history.len(), start);
        debug_assert!(ids.starts_with(&self.history));
        let targets = if anchored { self.anchor_targets(ids.len(), start) } else { Vec::new() };
        let mut at = start;
        for &(p, kind) in &targets {
            let _ = self.feed(&ids[at..p], false)?;
            self.take_anchor(kind == AnchorKind::PinnedBase)?;
            at = p;
        }
        self.feed(&ids[at..], want_logits)
    }

    /// Feed `ids` starting after the lane's history and return the last token's
    /// logits when `want_logits`.
    fn run_batch(&mut self, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        ensure!(!ids.is_empty() && ids.len() <= self.chunk, "batch of {} tokens is outside 1..={}", ids.len(), self.chunk);
        self.drop_anchors_beyond(self.history.len());
        let r = self.run_batch_inner(ids, want_logits);
        match r {
            Ok(v) => {
                self.history.extend_from_slice(ids);
                Ok(v)
            }
            Err(e) => {
                self.history.clear();
                // A failed batch can leave the DeltaProduct states and conv
                // tails at mixed positions; zero them so the lane is a cold
                // start rather than a mix of old and new.
                if let Err(ze) = self.zero_lane() {
                    eprintln!("Dory2Cuda: zeroing the lane after a failed batch also failed: {ze:#}");
                }
                Err(e)
            }
        }
    }

    fn run_batch_inner(&mut self, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let n = ids.len();
        let toks: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        self.sc.tokens.write_async(0, bytemuck::cast_slice(&toks), &self.stream)?;
        // The attention kernels read the position from the device, so a
        // captured M=1 launch list replays at any position.
        self.sc.pos.write_async(0, &(self.history.len() as i32).to_le_bytes(), &self.stream)?;
        if n == 1 && want_logits {
            self.launch_m1_logits()?;
        } else {
            self.launch_batch_body(n, u8::from(want_logits))?;
        }
        if !want_logits {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.sc.logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(Some(logits))
    }

    /// The `M=1` decode launch list, captured per loop count into `graph_m1`
    /// (`try_capture_graph`), like `HunyuanCuda::advance_m1`. The token and
    /// position are written before the launch, so a replay reads them from
    /// device memory. `LUNATIC_NO_GRAPH=1` runs the launch list directly.
    fn launch_m1_logits(&mut self) -> Result<()> {
        let slot = self.loops - 1;
        if env_flag("LUNATIC_NO_GRAPH") {
            return self.launch_batch_body(1, 1);
        }
        if let Some(exec) = self.graph_m1[slot].as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.m1_warmed[slot] {
            self.launch_batch_body(1, 1)?;
            self.m1_warmed[slot] = true;
        } else {
            self.graph_m1[slot] = try_capture_graph(&self.stream, || self.launch_batch_body(1, 1))?;
        }
        Ok(())
    }

    /// `M = 1` decode through the `Q8P` screened greedy argmax head, captured per
    /// loop count into `graph_m1_greedy`. Writes the winning token id into `sc.d_argmax`.
    fn launch_m1_greedy(&mut self) -> Result<()> {
        let slot = self.loops - 1;
        if env_flag("LUNATIC_NO_GRAPH") {
            return self.launch_batch_body(1, 2);
        }
        if let Some(exec) = self.graph_m1_greedy[slot].as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.m1_greedy_warmed[slot] {
            self.launch_batch_body(1, 2)?;
            self.m1_greedy_warmed[slot] = true;
        } else {
            self.graph_m1_greedy[slot] = try_capture_graph(&self.stream, || self.launch_batch_body(1, 2))?;
        }
        Ok(())
    }

    /// Launch one batch of `n` tokens (`tokens` holds the ids, `pos` the start
    /// position). `head`: `0` = trunk only, `1` = full logits, `2` = `Q8P` screened argmax.
    fn launch_batch_body(&self, n: usize, head: u8) -> Result<()> {
        self.launch_batch_body_ex(n, head, None)
    }

    fn launch_batch_body_ex(&self, n: usize, head: u8, segs: Option<&[(usize, usize)]>) -> Result<()> {
        let c = &self.cfg;
        let d = c.n_embd;

        // 1. Embedding gather -> `x`.
        let mut em = Dory2ElemArgs { rows: n as i32, dim: d as i32, ..Default::default() };
        em.x = self.sc.tokens.ptr();
        em.y = self.weights.embed.ptr();
        em.out = self.sc.x.ptr();
        unsafe {
            self.kernels.launch(
                "d2_embed",
                &LaunchConfig::new([n as u32, 1, 1], [D2_BLOCK, 1, 1], &self.stream),
                &mut em,
            )?;
        }

        // 2. Input block, then `h_in = x` and `s = x`.
        let schedule = self.schedule.clone();
        let mut cursor = 0usize;
        self.run_block(&schedule[cursor..cursor + c.n_input], None, n, &self.sc.x, segs)?;
        cursor += c.n_input;
        self.copy_f32(self.sc.x.ptr(), self.sc.h_in.ptr(), n * d)?;
        self.copy_f32(self.sc.x.ptr(), self.sc.s.ptr(), n * d)?;

        // 3. The `K` loop visits.
        let ck = &self.cond_offs[self.loops - 1];
        for (k, lo) in ck.loops.iter().enumerate() {
            // `xl = s + h_in` (the state-update input).
            let mut e = self.elem_args(DORY2_OP_RESID, n, d);
            e.x = self.sc.s.ptr();
            e.y = self.sc.h_in.ptr();
            let su = &self.weights.state_update;
            (e.out, e.out_bf16, e.out_q8, e.out_ds) =
                self.emit_ptrs(&self.sc.xl, true, self.lin_needs_bf16(su, n), self.lin_needs_q8(su, n));
            self.launch_elem(&mut e, [n as u32, 1, 1])?;
            // The loop's residual stream: `x_loop` at loop 0, else the entry
            // norm with its conditioning and input mixing.
            if k == 0 {
                self.copy_f32(self.sc.xl.f32.ptr(), self.sc.x.ptr(), n * d)?;
            } else {
                let mut e = self.elem_args(DORY2_OP_NORM, n, d);
                e.x = self.sc.xl.f32.ptr();
                e.w = self.weights.entry_norm.ptr();
                e.flags = 1;
                e.w2 = self.cond_ptr(lo.entry_gamma);
                e.w3 = self.cond_ptr(lo.entry_beta);
                if c.input_mixing {
                    e.flags |= 2;
                    e.y = self.sc.h_in.ptr();
                    e.w4 = self.cond_ptr(lo.input_mix);
                }
                e.out = self.sc.x.ptr();
                self.launch_elem(&mut e, [n as u32, 1, 1])?;
            }
            let nr = lo.layers.len();
            self.run_block(&schedule[cursor..cursor + nr], Some(&lo.layers), n, &self.sc.x, segs)?;
            cursor += nr;
            // Loop seam: `beta = sigmoid(state_update(xl) + b) * softplus(alpha)`,
            // `s_new = s + beta * (x - s)`, `s += (exit_gate + [k == 0]) * (s_new - s)`.
            self.launch_proj(&self.weights.state_update, &self.sc.xl, 0, self.sc.su.ptr(), n)?;
            {
                let mut e = self.elem_args(DORY2_OP_SEAM_UPDATE, n, d);
                e.x = self.sc.su.ptr();
                e.y = self.sc.s.ptr();
                e.z = self.sc.x.ptr();
                e.w = self.weights.state_update_bias.ptr();
                e.w2 = self.weights.alpha.ptr();
                e.out = self.sc.mo.ptr();
                self.launch_elem(&mut e, [n as u32, 1, 1])?;
            }
            {
                let mut e = self.elem_args(DORY2_OP_SEAM_EXIT, n, d);
                e.x = self.sc.s.ptr();
                e.y = self.sc.mo.ptr();
                e.w = self.cond_ptr(lo.exit_gate);
                e.prior = if k == 0 { 1.0 } else { 0.0 };
                e.out = self.sc.s.ptr();
                self.launch_elem(&mut e, [n as u32, 1, 1])?;
            }
        }

        // 4. Output block on `x = s`.
        self.copy_f32(self.sc.s.ptr(), self.sc.x.ptr(), n * d)?;
        let no = ck.output.len();
        self.run_block(&schedule[cursor..cursor + no], Some(&ck.output), n, &self.sc.x, segs)?;
        cursor += no;
        debug_assert_eq!(cursor, schedule.len());

        if head != 0 {
            // 5. Final norm of the last row, then the output projection (M=1).
            let last = ((n - 1) * d * 4) as u64;
            let mut e = self.elem_args(DORY2_OP_NORM, 1, d);
            e.x = self.sc.x.ptr() + last;
            e.w = self.weights.output_norm.ptr();
            let out_w = &self.weights.output;
            (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                &self.sc.hn,
                self.lin_uses_f32x(out_w, 1),
                self.lin_needs_bf16(out_w, 1),
                self.lin_needs_q8(out_w, 1),
            );
            self.launch_elem(&mut e, [1, 1, 1])?;
            if head == 2 && out_w.is_q8p() {
                let (_, q8, ds) = self.sc.hn.x_ptrs(0);
                out_w.launch_q8p_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    q8,
                    ds,
                    self.sc.q8p_xabs.ptr(),
                    self.sc.logits.ptr(),
                    self.sc.q8p_meta.ptr(),
                    0,
                    self.sc.d_argmax.ptr(),
                    1,
                    0,
                )?;
            } else {
                self.launch_proj(out_w, &self.sc.hn, 0, self.sc.logits.ptr(), 1)?;
            }
        }
        Ok(())
    }

    fn elem_args(&self, op: i32, rows: usize, dim: usize) -> Dory2ElemArgs {
        Dory2ElemArgs {
            rows: rows as i32,
            dim: dim as i32,
            op,
            eps: self.cfg.rms_eps,
            ..Default::default()
        }
    }

    fn launch_elem(&self, a: &mut Dory2ElemArgs, grid: [u32; 3]) -> Result<()> {
        let block: u32 = if a.op == DORY2_OP_GATE_NORM {
            if a.group <= 512 { 64 } else { 128 }
        } else {
            let chunks = (a.dim as u32) >> 3;
            // Register-cached single-pass `n_iter == 1` for NORM / RESID_NORM (`dim=3072 -> 384 threads`).
            if (a.op == DORY2_OP_NORM || a.op == DORY2_OP_RESID_NORM) && chunks <= 512 {
                chunks.div_ceil(32).max(1) * 32
            } else if chunks <= 128 {
                128
            } else if chunks % 256 == 0 {
                256
            } else if chunks % 128 == 0 {
                128
            } else {
                D2_BLOCK
            }
        };
        unsafe {
            self.kernels.launch(
                "d2_elem",
                &LaunchConfig::new(grid, [block, 1, 1], &self.stream),
                a,
            )
        }
    }

    /// `out = x` over `elems` f32 elements (a `RESID` with no addend).
    fn copy_f32(&self, x: u64, out: u64, elems: usize) -> Result<()> {
        let dim = self.cfg.n_embd;
        debug_assert_eq!(elems % dim, 0);
        let rows = elems / dim;
        let mut e = self.elem_args(DORY2_OP_RESID, rows, dim);
        e.x = x;
        e.out = out;
        self.launch_elem(&mut e, [rows as u32, 1, 1])
    }

    /// `Q8_1_16` pointers for one projection: a repacked `sm_120a`/`sm_121a` NVFP4 weight
    /// reads `BF16` activations unless `nvfp4_rep_needs_q8` says otherwise; every other
    /// weight (Q8, BF16, un-repacked NVFP4) reads the quantized copy.
    fn lin_uses_f32x(&self, w: &QscLinear, m: usize) -> bool {
        m == 1 && w.canonical == Canonical::Bf16 && !self.f32x_off
    }

    fn lin_needs_q8(&self, w: &QscLinear, m: usize) -> bool {
        if matches!(w.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16) {
            return false;
        }
        !w.nvfp4_rep_sm120 || QscLinear::nvfp4_rep_needs_q8_for(&self.kernels, m)
    }

    fn lin_needs_bf16(&self, w: &QscLinear, m: usize) -> bool {
        !self.lin_uses_f32x(w, m) && !self.lin_needs_q8(w, m)
    }

    fn group_needs_q8(&self, g: &ProjGroup, m: usize) -> bool {
        g.linears.iter().any(|w| self.lin_needs_q8(w, m))
    }

    fn group_needs_bf16(&self, g: &ProjGroup, m: usize) -> bool {
        g.linears.iter().any(|w| self.lin_needs_bf16(w, m))
    }

    fn group_uses_f32x(&self, g: &ProjGroup, m: usize) -> bool {
        g.linears.iter().any(|w| self.lin_uses_f32x(w, m))
    }

    /// Output pointers `(f32, bf16, q8, ds)` for `d2_elem`, writing only the
    /// representations downstream consumers will actually read.
    fn emit_ptrs(&self, act: &Act, need_f32: bool, need_bf16: bool, need_q8: bool) -> (u64, u64, u64, u64) {
        let (b, q, d) = act.x_ptrs(0);
        let f = if need_f32 { act.f32.ptr() } else { 0 };
        let b = if need_bf16 || need_q8 { b } else { 0 };
        let (q, d) = if need_q8 { (q, d) } else { (0, 0) };
        (f, b, q, d)
    }

    fn act_q8(&self, w: &QscLinear, act: &Act, row0: usize, m: usize) -> (u64, u64, u64) {
        let (b, q, d) = act.x_ptrs(row0);
        if self.lin_needs_q8(w, m) { (b, q, d) } else { (b, 0, 0) }
    }

    /// One matrix `y = W x`. At `M = 1` a BF16 weight takes the exact `bf16 × f32`
    /// GEMV (`d2_bf16_gemv_f32x`, F32 activations, no BF16 rounding); every other
    /// format/m goes through `QscLinear::launch_prequant_ex`.
    fn launch_linear(&self, w: &QscLinear, act: &Act, row0: usize, out: u64, m: usize) -> Result<()> {
        if m == 1 && w.canonical == Canonical::Bf16 && !self.f32x_off {
            let mut ga = crate::params::Dory2GemvArgs {
                w: w.codes.ptr(),
                x: act.x_f32(row0),
                out,
                n: w.rows as i32,
                k: w.cols as i32,
            };
            return unsafe {
                self.kernels.launch(
                    "d2_bf16_gemv_f32x",
                    &LaunchConfig::new([(w.rows as u32).div_ceil(8), 1, 1], [256, 1, 1], &self.stream),
                    &mut ga,
                )
            };
        }
        let (b, q, d) = self.act_q8(w, act, row0, m);
        let sk = Some((self.sc.splitk.ptr(), self.sc.splitk.len()));
        let w4a4 = self.allow_w4a4 && m >= 65 && w.nvfp4_rep_sm120;
        w.launch_prequant_w4a4(&self.kernels, &self.stream, b, q, d, out, m, 1, 0.0, 0, w4a4, sk)
    }

    fn launch_proj(&self, w: &QscLinear, act: &Act, row0: usize, out: u64, m: usize) -> Result<()> {
        self.launch_linear(w, act, row0, out, m)
    }

    fn launch_group(&self, g: &ProjGroup, act: &Act, row0: usize, m: usize) -> Result<()> {
        for (i, lin) in g.linears.iter().enumerate() {
            self.launch_linear(lin, act, row0, g.outs[i].ptr(), m)?;
        }
        Ok(())
    }

    fn layer_mix_needs(&self, lw: &LayerW, rows: usize) -> (bool, bool, bool) {
        match &lw.mixer {
            MixerW::Mlp { up, .. } => (
                self.lin_uses_f32x(up, rows),
                self.lin_needs_bf16(up, rows),
                self.lin_needs_q8(up, rows),
            ),
            MixerW::Attn { qkv, .. } => (
                self.group_uses_f32x(qkv, rows),
                self.group_needs_bf16(qkv, rows),
                self.group_needs_q8(qkv, rows),
            ),
            MixerW::Gdp(w) => (
                self.group_uses_f32x(&w.proj, rows),
                self.group_needs_bf16(&w.proj, rows),
                self.group_needs_q8(&w.proj, rows),
            ),
        }
    }

    fn layer_norm_emit_ptrs(&self, lw: &LayerW, cond: Option<&model::dory2::LayerOff>, rows: usize) -> (u64, u64, u64, u64) {
        if cond.is_some() {
            let (down, _) = lw.adapter.as_ref().expect("conditioned layer without a loop adapter");
            self.emit_ptrs(
                &self.sc.y,
                true,
                self.lin_needs_bf16(down, rows),
                self.lin_needs_q8(down, rows),
            )
        } else {
            let (f, b, q) = self.layer_mix_needs(lw, rows);
            self.emit_ptrs(&self.sc.y, f, b, q)
        }
    }

    /// Run a contiguous slice of layers, fusing each layer's residual add with
    /// the following layer's `RMSNorm` (`DORY2_OP_RESID_NORM`).
    fn run_block(
        &self,
        visits: &[Dory2Visit],
        conds: Option<&[model::dory2::LayerOff]>,
        rows: usize,
        residual: &DeviceBuffer,
        segs: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        if visits.is_empty() {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        // Entry norm for the first layer in the block.
        let lw0 = &self.weights.layers[visits[0].layer];
        let c0 = conds.map(|cs| &cs[0]);
        let mut e = self.elem_args(DORY2_OP_NORM, rows, d);
        e.x = residual.ptr();
        e.w = lw0.norm.ptr();
        if let Some(off) = c0 {
            e.flags = 1;
            e.w2 = self.cond_ptr(off.gamma);
            e.w3 = self.cond_ptr(off.beta);
        }
        (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.layer_norm_emit_ptrs(lw0, c0, rows);
        self.launch_elem(&mut e, [rows as u32, 1, 1])?;

        for (i, &visit) in visits.iter().enumerate() {
            let cond = conds.map(|cs| &cs[i]);
            let next = visits.get(i + 1).map(|nv| (&self.weights.layers[nv.layer], conds.map(|cs| &cs[i + 1])));
            self.run_layer_body(visit, cond, next, rows, residual, segs)?;
        }
        Ok(())
    }

    /// Adapter + mixer + residual add (fused with next layer's `RMSNorm` when `next` is `Some`).
    fn run_layer_body(
        &self,
        visit: Dory2Visit,
        cond: Option<&model::dory2::LayerOff>,
        next: Option<(&LayerW, Option<&model::dory2::LayerOff>)>,
        rows: usize,
        residual: &DeviceBuffer,
        segs: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        let c = &self.cfg;
        let d = c.n_embd;
        let lw = &self.weights.layers[visit.layer];
        let (mix_f32, mix_bf16, mix_q8) = self.layer_mix_needs(lw, rows);

        if let Some(off) = cond {
            let (down, up) = lw.adapter.as_ref().expect("conditioned layer without a loop adapter");
            self.launch_proj(down, &self.sc.y, 0, self.sc.ad_raw.ptr(), rows)?;
            let fuse_q8_up = rows == 1
                && up.canonical == Canonical::Q8
                && (up.cols & 31) == 0
                && up.cols <= 1024
                && (up.rows & 31) == 0
                && up.params.is_some();
            if fuse_q8_up {
                let (out_f32, out_bf16, out_q8, out_ds) =
                    self.emit_ptrs(&self.sc.y, mix_f32, mix_bf16, mix_q8);
                let mut aa = crate::params::Dory2AdapterArgs {
                    ad_raw: self.sc.ad_raw.ptr(),
                    gate: self.cond_ptr(off.adapter_gate),
                    y_in: self.sc.y.f32.ptr(),
                    codes: up.codes.ptr(),
                    params: up.params.as_ref().unwrap().ptr(),
                    tensor_sc: up.tensor_scale.as_ref().map_or(0, |b| b.ptr()),
                    out_f32,
                    out_bf16,
                    out_q8,
                    out_ds,
                    dim: d as i32,
                    rank: c.adapter_rank as i32,
                };
                unsafe {
                    self.kernels.launch(
                        "d2_adapter_up_add_q8",
                        &LaunchConfig::new([(d as u32).div_ceil(32), 1, 1], [256, 1, 1], &self.stream),
                        &mut aa,
                    )?;
                }
            } else {
                let mut e = self.elem_args(DORY2_OP_EMIT, rows, c.adapter_rank);
                e.x = self.sc.ad_raw.ptr();
                e.w = self.cond_ptr(off.adapter_gate);
                (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                    &self.sc.ad,
                    self.lin_uses_f32x(up, rows),
                    self.lin_needs_bf16(up, rows),
                    self.lin_needs_q8(up, rows),
                );
                self.launch_elem(&mut e, [rows as u32, 1, 1])?;
                self.launch_proj(up, &self.sc.ad, 0, self.sc.mo.ptr(), rows)?;
                let mut e = self.elem_args(DORY2_OP_RESID, rows, d);
                e.x = self.sc.y.f32.ptr();
                e.y = self.sc.mo.ptr();
                (e.out, e.out_bf16, e.out_q8, e.out_ds) =
                    self.emit_ptrs(&self.sc.y, mix_f32, mix_bf16, mix_q8);
                self.launch_elem(&mut e, [rows as u32, 1, 1])?;
            }
        }

        match &lw.mixer {
            MixerW::Mlp { up, down, down_t } => {
                self.launch_proj(up, &self.sc.y, 0, self.sc.hbuf.f32.ptr(), rows)?;
                if rows == 1 {
                    if let Some(wt) = down_t {
                        // Fused `ReLU²` + `float4` compact + `uint4` split-K sparse GEMV.
                        let (w_ptr, ws_ptr, is_q8) = match wt {
                            SparseDown::Bf16(b) => (b.ptr(), 0u64, false),
                            SparseDown::Q8 { codes, scales } => (codes.ptr(), scales.ptr(), true),
                        };
                        let mut sa = crate::params::Dory2SparseArgs {
                            x: self.sc.hbuf.f32.ptr(),
                            out: self.sc.mo.ptr(),
                            out_idx: self.sc.sp_idx.ptr(),
                            out_val: self.sc.sp_val.ptr(),
                            cnt: self.sc.sp_cnt.ptr(),
                            w: w_ptr,
                            w_scales: ws_ptr,
                            part: self.sc.sp_part.ptr(),
                            dim: c.n_embd as i32,
                            n_ff: c.n_ff as i32,
                            sk: self.sparse_sk as i32,
                            pad: 0,
                        };
                        let cmp_block: u32 = if c.n_ff >= 2048 { 512 } else { 256 };
                        let dim4_ctas = ((c.n_embd / 4) as u32).div_ceil(256);
                        unsafe {
                            self.kernels.launch(
                                "d2_sparse_compact",
                                &LaunchConfig::new([1, 1, 1], [cmp_block, 1, 1], &self.stream),
                                &mut sa,
                            )?;
                            if is_q8 {
                                let dim16_ctas = ((c.n_embd / 16) as u32).div_ceil(64);
                                self.kernels.launch(
                                    "d2_ffn_down_sparse_q8",
                                    &LaunchConfig::new([dim16_ctas, self.sparse_sk, 1], [64, 1, 1], &self.stream),
                                    &mut sa,
                                )?;
                            } else {
                                let dim8_ctas = ((c.n_embd / 8) as u32).div_ceil(128);
                                self.kernels.launch(
                                    "d2_ffn_down_sparse",
                                    &LaunchConfig::new([dim8_ctas, self.sparse_sk, 1], [128, 1, 1], &self.stream),
                                    &mut sa,
                                )?;
                            }
                            if self.sparse_sk > 1 {
                                self.kernels.launch(
                                    "d2_sparse_reduce",
                                    &LaunchConfig::new([dim4_ctas, 1, 1], [256, 1, 1], &self.stream),
                                    &mut sa,
                                )?;
                            }
                        }
                    } else {
                        let mut e = self.elem_args(DORY2_OP_RELU2, 1, c.n_ff);
                        e.x = self.sc.hbuf.f32.ptr();
                        (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                            &self.sc.hbuf,
                            self.lin_uses_f32x(down, 1),
                            self.lin_needs_bf16(down, 1),
                            self.lin_needs_q8(down, 1),
                        );
                        self.launch_elem(&mut e, [1, 1, 1])?;
                        self.launch_proj(down, &self.sc.hbuf, 0, self.sc.mo.ptr(), 1)?;
                    }
                } else {
                    let sk = Some((self.sc.splitk.ptr(), self.sc.splitk.len()));
                    let prequant_nvfp4 = if rows >= 65
                        && self.allow_w4a4
                        && c.n_ff % 64 == 0
                        && (c.n_ff / 64) <= 256
                    {
                        down.nvfp4_w4a4_prequant_layout(&self.kernels, rows, sk)
                    } else {
                        None
                    };
                    if let Some((x_fp4, x_sf)) = prequant_nvfp4 {
                        let m_pad8 = ((rows + 7) & !7) as u32;
                        let n_b64 = (c.n_ff / 64) as u32;
                        let blk = n_b64.div_ceil(32).max(1) * 32;
                        let mut qa = crate::params::QscQuantXArgs {
                            x_bf16: self.sc.hbuf.f32.ptr(),
                            x_q8: x_fp4,
                            x_ds: x_sf,
                            rows: rows as i32,
                            cols: c.n_ff as i32,
                        };
                        unsafe {
                            self.kernels.launch(
                                "d2_relu2_nvfp4_sm120",
                                &LaunchConfig::new([m_pad8, 1, 1], [blk, 1, 1], &self.stream),
                                &mut qa,
                            )?;
                        }
                        down.launch_prequant_w4a4(
                            &self.kernels,
                            &self.stream,
                            u64::MAX,
                            0,
                            0,
                            self.sc.mo.ptr(),
                            rows,
                            1,
                            0.0,
                            0,
                            true,
                            sk,
                        )?;
                    } else {
                        let mut e = self.elem_args(DORY2_OP_RELU2, rows, c.n_ff);
                        e.x = self.sc.hbuf.f32.ptr();
                        (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                            &self.sc.hbuf,
                            false,
                            self.lin_needs_bf16(down, rows),
                            self.lin_needs_q8(down, rows),
                        );
                        self.launch_elem(&mut e, [rows as u32, 1, 1])?;
                        self.launch_proj(down, &self.sc.hbuf, 0, self.sc.mo.ptr(), rows)?;
                    }
                }
            }
            MixerW::Attn { qkv, o } => {
                self.launch_group(qkv, &self.sc.y, 0, rows)?;
                self.run_attention(qkv, o, visit.slot, rows, segs)?;
                self.launch_proj(o, &self.sc.attn_o, 0, self.sc.mo.ptr(), rows)?;
            }
            MixerW::Gdp(w) => {
                self.launch_group(&w.proj, &self.sc.y, 0, rows)?;
                self.run_gdp(w, visit.slot, rows, segs)?;
                self.launch_proj(&w.out, &self.sc.pre, 0, self.sc.mo.ptr(), rows)?;
            }
        }

        // `x += mixer_out` (gated by `1 + loop_gate`), fused with the next layer's `RMSNorm` when present.
        if let Some((next_lw, next_cond)) = next {
            let mut e = self.elem_args(DORY2_OP_RESID_NORM, rows, d);
            e.x = residual.ptr();
            e.y = self.sc.mo.ptr();
            if let Some(off) = cond {
                e.flags |= 1;
                e.w = self.cond_ptr(off.gate);
            }
            e.z = next_lw.norm.ptr();
            if let Some(noff) = next_cond {
                e.flags |= 2;
                e.w2 = self.cond_ptr(noff.gamma);
                e.w3 = self.cond_ptr(noff.beta);
            }
            (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.layer_norm_emit_ptrs(next_lw, next_cond, rows);
            self.launch_elem(&mut e, [rows as u32, 1, 1])
        } else {
            let mut e = self.elem_args(DORY2_OP_RESID, rows, d);
            e.x = residual.ptr();
            e.y = self.sc.mo.ptr();
            if let Some(off) = cond {
                e.flags = 1;
                e.w = self.cond_ptr(off.gate);
            }
            e.out = residual.ptr();
            self.launch_elem(&mut e, [rows as u32, 1, 1])
        }
    }

    fn run_attention(
        &self,
        qkv: &ProjGroup,
        o: &QscLinear,
        slot: usize,
        rows: usize,
        segs: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let qd = nh * hd;
        let mut aa = Dory2AttnArgs {
            rows: rows as i32,
            slot: slot as i32,
            kv_len: self.ctx_cap as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            head_dim: hd as i32,
            scale: qkv.part_scales[0] / (hd as f32).sqrt(),
            k_scale: qkv.part_scales[1],
            v_scale: qkv.part_scales[2],
            ..Default::default()
        };
        aa.pos = self.sc.pos.ptr();
        aa.q = qkv.part_ptr(0, 0);
        aa.q_stride = qkv.part_stride(0) as i32;
        aa.k = qkv.part_ptr(1, 0);
        aa.k_stride = qkv.part_stride(1) as i32;
        aa.v = qkv.part_ptr(2, 0);
        aa.v_stride = qkv.part_stride(2) as i32;
        aa.kv_cache = self.sc.kv.ptr();
        unsafe {
            self.kernels.launch(
                "d2_kv_write",
                &LaunchConfig::new([nkv as u32, rows as u32, 1], [D2_ATTN_BLOCK, 1, 1], &self.stream),
                &mut aa,
            )?;
        }
        aa.out = self.sc.attn_o.f32.ptr();
        let mut emit = true;
        if let Some(segs) = segs {
            let q_base = aa.q;
            let o_base = aa.out;
            let q_stride = aa.q_stride as usize;
            for &(seg_off, seg_len) in segs {
                aa.rows = seg_len as i32;
                aa.q = q_base + (seg_off * q_stride * 4) as u64;
                aa.out = o_base + (seg_off * qd * 4) as u64;
                aa.split_k = seg_off as i32;
                let warps = seg_len * nh;
                let blocks = (warps as u32).div_ceil(8);
                unsafe {
                    self.kernels.launch(
                        "d2_attn_prefill",
                        &LaunchConfig::new([blocks, 1, 1], [256, 1, 1], &self.stream),
                        &mut aa,
                    )?;
                }
            }
        } else if rows == 1 {
            aa.split_k = self.attn_split_k;
            aa.part_o = self.sc.part_o.ptr();
            aa.part_ml = self.sc.part_ml.ptr();
            let kname = if hd == 128 && nh == nkv * 3 && !self.old_attn {
                "d2_attn_decode_hd128_g3"
            } else {
                "d2_attn_decode"
            };
            unsafe {
                self.kernels.launch(
                    kname,
                    &LaunchConfig::new([nkv as u32, aa.split_k as u32, 1], [D2_ATTN_BLOCK, 1, 1], &self.stream),
                    &mut aa,
                )?;
                self.kernels.launch(
                    "d2_attn_reduce",
                    &LaunchConfig::new([nh as u32, 1, 1], [D2_ATTN_BLOCK, 1, 1], &self.stream),
                    &mut aa,
                )?;
            }
        } else if hd == 128 && !self.old_attn {
            // Tensor-Core FlashAttention prefill (`fl_attn_prefill_tc`, bf16 mma, f16 KV):
            // writes `attn_o.bf16` (and the `Q8_1_16` copy when the engine quantizes).
            let q_src = if aa.q_stride as usize == qd {
                aa.q
            } else {
                let mut qa = Dory2AttnArgs {
                    q: aa.q,
                    out: self.sc.q_contig.ptr(),
                    q_stride: aa.q_stride,
                    rows: rows as i32,
                    n_head: nh as i32,
                    head_dim: hd as i32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "d2_q_pack",
                        &LaunchConfig::new([rows as u32, 4, 1], [D2_ATTN_BLOCK, 1, 1], &self.stream),
                        &mut qa,
                    )?;
                }
                self.sc.q_contig.ptr()
            };
            // 2-stage `cp.async.cg` direct-F16 `HMMA.16816.F32.F16` FlashAttention-2 (`gl_attn_prefill_tc`),
            // identity gate (`gate_in = 100.0f`, `gate_row_stride = 0`), zero F16->BF16 conversion.
            let group = (nh / nkv).max(1);
            let toks_per_cta = (128 / group).max(1) as u32;
            let quant = self.lin_needs_q8(o, rows);
            let mut fa = crate::params::GlimmerAttnArgs {
                q_out: q_src,
                gate_in: self.d_gate_open.ptr(),
                kv_cache: self.sc.kv.ptr(),
                out_bf16: self.sc.attn_o.bf16.ptr(),
                out_q8: if quant { self.sc.attn_o.q8.ptr() } else { 0 },
                out_ds: if quant { self.sc.attn_o.ds.ptr() } else { 0 },
                frame: self.sc.pos.ptr(),
                m: rows as i32,
                layer_slot: slot as i32,
                kv_len: self.ctx_cap as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa: 0,
                split_k_and_flags: 0,
                gate_row_stride: 0,
                kq_scale: aa.scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "gl_attn_prefill_tc",
                    &LaunchConfig::new([(rows as u32).div_ceil(toks_per_cta), nkv as u32, 1], [256, 1, 1], &self.stream),
                    &mut fa,
                )?;
            }
            emit = false;
        } else {
            let warps = rows * nh;
            let blocks = (warps as u32).div_ceil(8);
            unsafe {
                self.kernels.launch(
                    "d2_attn_prefill",
                    &LaunchConfig::new([blocks, 1, 1], [256, 1, 1], &self.stream),
                    &mut aa,
                )?;
            }
        }
        if emit && !self.lin_uses_f32x(o, rows) {
            // Quantize the attention output for the output projection.
            let mut e = self.elem_args(DORY2_OP_EMIT, rows, qd);
            e.x = self.sc.attn_o.f32.ptr();
            (_, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                &self.sc.attn_o,
                false,
                self.lin_needs_bf16(o, rows),
                self.lin_needs_q8(o, rows),
            );
            self.launch_elem(&mut e, [rows as u32, 1, 1])?;
        }
        Ok(())
    }

    fn run_gdp(&self, w: &GdpW, slot: usize, rows: usize, segs: Option<&[(usize, usize)]>) -> Result<()> {
        let c = &self.cfg;
        let (m, hv) = (c.gdp_householder, c.gdp_val_heads);
        let vd = hv * c.gdp_val_dim;
        let gsz = vd / c.gdp_key_heads;
        let state = self.sc.gdp_state.ptr() + (slot * self.sc.gdp_state_stride * 4) as u64;
        let tail = self.sc.gdp_tail.ptr() + (slot * self.sc.gdp_tail_stride * 4) as u64;
        let cd = c.conv_dim();

        let launch_seg = |seg_off: usize, seg_len: usize, st_ptr: u64, tl_ptr: u64| -> Result<()> {
            let mut ga = Dory2GdpArgs {
                rows: seg_len as i32,
                conv_dim: cd as i32,
                conv_kernel: c.gdp_conv_kernel as i32,
                householder: m as i32,
                key_heads: c.gdp_key_heads as i32,
                key_dim: c.gdp_key_dim as i32,
                val_heads: hv as i32,
                val_dim: c.gdp_val_dim as i32,
                conv_w: w.conv_w.ptr(),
                tail: tl_ptr,
                conv: self.sc.conv.ptr(),
                ssm_a: w.ssm_a.ptr(),
                dt_bias: w.dt_bias.ptr(),
                decay: self.sc.decay.ptr(),
                beta: self.sc.beta.ptr(),
                state: st_ptr,
                o: self.sc.gdp_o.ptr() + (seg_off * vd * 4) as u64,
                ..Default::default()
            };
            for i in 0..6 {
                ga.proj[i] = w.proj.part_ptr(i, seg_off);
                ga.pstride[i] = w.proj.part_stride(i) as i32;
                ga.pscale[i] = w.proj.part_scales[i];
            }
            unsafe {
                let conv_ty = if c.gdp_conv_kernel == 4 && seg_len >= 32 {
                    (seg_len as u32).div_ceil(32)
                } else {
                    1
                };
                self.kernels.launch(
                    "d2_gdp_conv",
                    &LaunchConfig::new([(cd as u32).div_ceil(D2_BLOCK), conv_ty, 1], [D2_BLOCK, 1, 1], &self.stream),
                    &mut ga,
                )?;
                self.kernels.launch(
                    "d2_gdp_prep",
                    &LaunchConfig::new([seg_len as u32, 1, 1], [D2_BLOCK, 1, 1], &self.stream),
                    &mut ga,
                )?;
                if m == 3 && c.gdp_key_dim == 64 && c.gdp_val_dim == 32 {
                    if seg_len <= 4 {
                        self.kernels.launch(
                            "d2_gdp_recur_m1",
                            &LaunchConfig::new([hv as u32, 1, 1], [512, 1, 1], &self.stream),
                            &mut ga,
                        )?;
                    } else {
                        self.kernels.launch(
                            "d2_gdp_recur_fast",
                            &LaunchConfig::new([hv as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut ga,
                        )?;
                    }
                } else {
                    let smem = ((m + 1) * c.gdp_key_dim + m * c.gdp_val_dim + m) * 4;
                    let mut lc = LaunchConfig::new([hv as u32, 1, 1], [D2_BLOCK, 1, 1], &self.stream);
                    lc.smem = smem as u32;
                    self.kernels.launch("d2_gdp_recur", &lc, &mut ga)?;
                }
            }
            Ok(())
        };

        if let Some(segs) = segs {
            let st_bytes = self.sc.gdp_state_stride * 4;
            let tl_bytes = self.sc.gdp_tail_stride * 4;
            for &(seg_off, seg_len) in segs {
                if st_bytes > 0 {
                    copy_dtod_async(self.sc.seg_gdp_state.ptr(), state, st_bytes, &self.stream)?;
                }
                if tl_bytes > 0 {
                    copy_dtod_async(self.sc.seg_gdp_tail.ptr(), tail, tl_bytes, &self.stream)?;
                }
                launch_seg(seg_off, seg_len, self.sc.seg_gdp_state.ptr(), self.sc.seg_gdp_tail.ptr())?;
            }
        } else {
            launch_seg(0, rows, state, tail)?;
        }
        // `pre = RMSNorm_groups(o * silu(z)) * ssm_norm`.
        let mut e = self.elem_args(DORY2_OP_GATE_NORM, rows, vd);
        e.x = self.sc.gdp_o.ptr();
        e.y = w.proj.part_ptr(3, 0);
        e.y_stride = w.proj.part_stride(3) as i32;
        e.w = w.norm.ptr();
        e.group = gsz as i32;
        e.prior = w.proj.part_scales[3];
        (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
            &self.sc.pre,
            self.lin_uses_f32x(&w.out, rows),
            self.lin_needs_bf16(&w.out, rows),
            self.lin_needs_q8(&w.out, rows),
        );
        self.launch_elem(&mut e, [c.gdp_key_heads as u32, rows as u32, 1])
    }

    /// Feed `ids` in batches of at most `chunk`, returning the last token's logits.
    fn feed(&mut self, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        ensure!(!ids.is_empty(), "prefill needs at least one token");
        self.check_vocab(ids)?;
        ensure!(
            self.history.len() + ids.len() <= self.ctx_cap,
            "{} tokens after {} would exceed the context of {}",
            ids.len(),
            self.history.len(),
            self.ctx_cap
        );
        let mut at = 0usize;
        let mut last = None;
        while at < ids.len() {
            let n = (ids.len() - at).min(self.chunk);
            let want = want_logits && at + n == ids.len();
            last = self.run_batch(&ids[at..at + n], want)?;
            at += n;
        }
        Ok(last)
    }

    /// Append `ids` to the lane and return the last token's logits.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.feed(ids, true)?.context("prefill produced no logits")
    }

    /// One token, returning its logits.
    pub fn step(&mut self, tok: u32) -> Result<Vec<f32>> {
        self.check_vocab(&[tok])?;
        ensure!(
            self.history.len() + 1 <= self.ctx_cap,
            "token {tok} at position {} would exceed the context of {}",
            self.history.len(),
            self.ctx_cap
        );
        self.run_batch(&[tok], true)?.context("decode step produced no logits")
    }

    /// One token, returning its greedy argmax token id. When `output.weight` has
    /// a `Q8P` screen, runs the bit-exact screened argmax head inside a captured
    /// CUDA graph (~2x less `lm_head` DRAM traffic and 4-byte D2H).
    pub fn step_greedy(&mut self, tok: u32) -> Result<u32> {
        if !self.weights.output.is_q8p() {
            return Ok(argmax(&self.step(tok)?));
        }
        self.check_vocab(&[tok])?;
        ensure!(
            self.history.len() + 1 <= self.ctx_cap,
            "token {tok} at position {} would exceed the context of {}",
            self.history.len(),
            self.ctx_cap
        );
        self.drop_anchors_beyond(self.history.len());
        let pos0 = self.history.len() as i32;
        let tok_i = tok as i32;
        let run = (|| -> Result<u32> {
            self.sc.tokens.write_async(0, bytemuck::bytes_of(&tok_i), &self.stream)?;
            self.sc.pos.write_async(0, bytemuck::bytes_of(&pos0), &self.stream)?;
            self.launch_m1_greedy()?;
            self.stream.synchronize()?;
            let mut best = 0u32;
            self.sc.d_argmax.read(0, bytemuck::bytes_of_mut(&mut best))?;
            Ok(best)
        })();
        match run {
            Ok(best) => {
                self.history.push(tok);
                Ok(best)
            }
            Err(err) => {
                self.history.clear();
                if let Err(zerr) = self.zero_lane() {
                    eprintln!("Dory2Cuda: failed to zero lane after error: {zerr:#}");
                }
                Err(err)
            }
        }
    }

    /// Generate at most `max_new` tokens after `ids`: greedy (`sample = None`)
    /// or sampled with `sample_host_logits` and the given seed, stopping after
    /// any `eos_ids` token, when `sink` returns `false`, at `max_new` tokens or
    /// at the context limit. No speculation: `stats.cached_tokens` and
    /// `prefill_secs` describe the prompt prefill, `rounds` and `verify_secs`
    /// the `M = 1` decode steps.
    /// Verify `batch` (`2..=8` tokens = `[anchor, draft_1, ...]`) in one batched trunk pass,
    /// returning the greedy next-token prediction for every row `0..batch.len()`.
    /// Snapshots `(gdp_state, gdp_tail)` before running so [`Self::commit_burst_batch`] can
    /// roll back and replay only the accepted prefix on a partial accept (zero rollback on full accept).
    fn verify_burst_batch(&mut self, batch: &[u32]) -> Result<Vec<u32>> {
        let n = batch.len();
        ensure!((2..=self.chunk).contains(&n), "verify_burst_batch n={n} out of 2..={}", self.chunk);
        self.drop_anchors_beyond(self.history.len());
        if self.burst_state.is_none() {
            self.burst_state = Some(DeviceBuffer::alloc(&self.ctx, self.sc.gdp_state.len())?);
            self.burst_tail = Some(DeviceBuffer::alloc(&self.ctx, self.sc.gdp_tail.len())?);
        }
        copy_dtod_async(
            self.burst_state.as_ref().unwrap().ptr(),
            self.sc.gdp_state.ptr(),
            self.sc.gdp_state.len(),
            &self.stream,
        )?;
        copy_dtod_async(
            self.burst_tail.as_ref().unwrap().ptr(),
            self.sc.gdp_tail.ptr(),
            self.sc.gdp_tail.len(),
            &self.stream,
        )?;
        let toks: Vec<i32> = batch.iter().map(|&t| t as i32).collect();
        self.sc.tokens.write_async(0, bytemuck::cast_slice(&toks), &self.stream)?;
        self.sc.pos.write_async(0, &(self.history.len() as i32).to_le_bytes(), &self.stream)?;
        self.launch_batch_body(n, 0)?;

        let d = self.cfg.n_embd;
        let out_w = &self.weights.output;
        let use_q8p = out_w.is_q8p();
        let mut preds = Vec::with_capacity(n);
        let mut logits = if use_q8p { Vec::new() } else { vec![0f32; self.cfg.n_vocab] };
        for r in 0..n {
            let mut e = self.elem_args(DORY2_OP_NORM, 1, d);
            e.x = self.sc.x.ptr() + (r * d * 4) as u64;
            e.w = self.weights.output_norm.ptr();
            (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                &self.sc.hn,
                self.lin_uses_f32x(out_w, 1),
                self.lin_needs_bf16(out_w, 1),
                self.lin_needs_q8(out_w, 1),
            );
            self.launch_elem(&mut e, [1, 1, 1])?;
            if use_q8p {
                let (_, q8, ds) = self.sc.hn.x_ptrs(0);
                out_w.launch_q8p_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    q8,
                    ds,
                    self.sc.q8p_xabs.ptr(),
                    self.sc.logits.ptr(),
                    self.sc.q8p_meta.ptr(),
                    0,
                    self.sc.d_argmax.ptr(),
                    1,
                    0,
                )?;
                self.stream.synchronize()?;
                let mut id = [0u8; 4];
                self.sc.d_argmax.read(0, &mut id)?;
                preds.push(i32::from_le_bytes(id) as u32);
            } else {
                self.launch_proj(out_w, &self.sc.hn, 0, self.sc.logits.ptr(), 1)?;
                self.stream.synchronize()?;
                self.sc.logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                preds.push(argmax(&logits));
            }
        }
        Ok(preds)
    }

    fn commit_burst_batch(&mut self, batch: &[u32], eff_keep: usize) -> Result<()> {
        ensure!(eff_keep >= 1 && eff_keep <= batch.len(), "commit_burst_batch eff_keep={eff_keep}");
        if eff_keep < batch.len() {
            copy_dtod_async(
                self.sc.gdp_state.ptr(),
                self.burst_state.as_ref().unwrap().ptr(),
                self.sc.gdp_state.len(),
                &self.stream,
            )?;
            copy_dtod_async(
                self.sc.gdp_tail.ptr(),
                self.burst_tail.as_ref().unwrap().ptr(),
                self.sc.gdp_tail.len(),
                &self.stream,
            )?;
            let toks: Vec<i32> = batch[..eff_keep].iter().map(|&t| t as i32).collect();
            self.sc.tokens.write_async(0, bytemuck::cast_slice(&toks), &self.stream)?;
            self.sc.pos.write_async(0, &(self.history.len() as i32).to_le_bytes(), &self.stream)?;
            self.launch_batch_body(eff_keep, 0)?;
        }
        self.history.extend_from_slice(&batch[..eff_keep]);
        Ok(())
    }

    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.generate_stream_inner(ids, max_new, sample, None, &[], false, sink)
    }

    /// Generate at most `max_new` tokens after `ids`, with lossless greedy `BurstEdit` /
    /// `"prediction"` (`M <= 8`) speculative verification when `sample` is greedy and
    /// `LUNATIC_NO_BURST` is not set.
    pub fn generate_stream_with_burst(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.generate_stream_inner(ids, max_new, sample, prediction_tokens, shadow_views, true, sink)
    }

    fn generate_stream_inner(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        allow_burst: bool,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        ensure!(!ids.is_empty(), "empty prompt");
        self.check_request(ids)?;
        let mut out = Vec::with_capacity(max_new.min(256));
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            return Ok((out, stats));
        }
        let t0 = Instant::now();
        let (mut logits, hit) = self.eval_logits(ids)?;
        stats.cached_tokens = hit;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        let mut rng = sample.map(|(_, seed)| seed.max(1)).unwrap_or(1);
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            logits.len(),
        );
        let fast_greedy = sampling.is_none() && self.weights.output.is_q8p();
        let mut tok = match sampling {
            Some((cfg, _)) => sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp),
            None => argmax(&logits),
        };
        pp.record(tok);
        out.push(tok);
        if !sink(tok)
            || self.cfg.eos_ids.contains(&tok)
            || out.len() >= max_new
            || self.history.len() >= self.ctx_cap
        {
            return Ok((out, stats));
        }

        let use_burst = allow_burst
            && sampling.is_none()
            && !env_flag("LUNATIC_NO_BURST")
            && model::suffix::suffix_enabled()
            && self.chunk >= 2;
        if use_burst {
            let mut drafter = model::burst_draft::ShadowBurstDrafter::new(
                &self.history,
                prediction_tokens,
                shadow_views,
            );
            let mut gov = model::burst_draft::SpecGovernor::new();
            let max_draft = (self.chunk - 1).min(7);
            while out.len() < max_new && self.history.len() < self.ctx_cap {
                let cap = crate::host::max_burst_draft_tokens(out.len(), max_new, self.history.len(), self.ctx_cap)
                    .min(max_draft);
                if let Some(prop) = (cap > 0)
                    .then(|| drafter.propose(tok, cap))
                    .flatten()
                    .filter(|p| gov.allow_spec(p))
                {
                    let n_draft = prop.tokens.len();
                    let mut batch = Vec::with_capacity(1 + n_draft);
                    batch.push(tok);
                    batch.extend_from_slice(&prop.tokens);
                    let tv = Instant::now();
                    let preds = self.verify_burst_batch(&batch)?;
                    let n_acc = (0..n_draft).take_while(|&j| preds[j] == batch[j + 1]).count();
                    let bonus = preds[n_acc];

                    let mut stopped_at: Option<usize> = None;
                    for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                        out.push(dt);
                        if !sink(dt) || self.cfg.eos_ids.contains(&dt) || out.len() >= max_new {
                            stopped_at = Some(j + 1);
                            break;
                        }
                    }
                    let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                    self.commit_burst_batch(&batch, eff_keep)?;
                    let elapsed = tv.elapsed().as_secs_f64();
                    stats.verify_secs += elapsed;
                    stats.rounds += 1;
                    stats.drafted += n_draft;
                    stats.accepted += n_acc;
                    drafter.record_outcome(&prop, n_acc, bonus);
                    drafter.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);

                    if stopped_at.is_some() || out.len() >= max_new {
                        break;
                    }
                    tok = bonus;
                    out.push(tok);
                    if !sink(tok)
                        || self.cfg.eos_ids.contains(&tok)
                        || out.len() >= max_new
                        || self.history.len() >= self.ctx_cap
                    {
                        break;
                    }
                    continue;
                }

                let tv = Instant::now();
                let next = if fast_greedy {
                    self.step_greedy(tok)?
                } else {
                    logits = self.step(tok)?;
                    argmax(&logits)
                };
                let elapsed = tv.elapsed().as_secs_f64();
                stats.verify_secs += elapsed;
                stats.rounds += 1;
                drafter.push_committed(&[tok]);
                gov.record_plain_step(elapsed * 1e3);
                tok = next;
                out.push(tok);
                if !sink(tok)
                    || self.cfg.eos_ids.contains(&tok)
                    || out.len() >= max_new
                    || self.history.len() >= self.ctx_cap
                {
                    break;
                }
            }
            return Ok((out, stats));
        }

        loop {
            let tv = Instant::now();
            tok = if fast_greedy {
                self.step_greedy(tok)?
            } else {
                logits = self.step(tok)?;
                match sampling {
                    Some((cfg, _)) => sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp),
                    None => argmax(&logits),
                }
            };
            pp.record(tok);
            stats.rounds += 1;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            out.push(tok);
            if !sink(tok)
                || self.cfg.eos_ids.contains(&tok)
                || out.len() >= max_new
                || self.history.len() >= self.ctx_cap
            {
                break;
            }
        }
        Ok((out, stats))
    }

    /// Evaluate `ids`, reusing the longest history or anchor that is a strict
    /// prefix. Returns `(last-token logits, reused prefix tokens)`.
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        self.check_request(ids)?;
        let start = self.begin(ids, false)?;
        let logits = self
            .prefill_from(ids, start, true, true)?
            .context("prefill produced no logits")?;
        Ok((logits, start))
    }

    /// Prime the lane with `prefix` (all of it with `allow_exact`, otherwise
    /// all but its last token, so that `eval_logits(prefix)` still has a token
    /// to run) and anchor at its end. Returns the tokens primed.
    pub fn prime_prefix(&mut self, prefix: &[u32], allow_exact: bool) -> Result<usize> {
        self.check_request(prefix)?;
        let target = if allow_exact { prefix.len() } else { prefix.len().saturating_sub(1) };
        if target == 0 {
            return Ok(0);
        }
        self.prime(&prefix[..target])?;
        Ok(target)
    }

    /// Logits after `prefix ++ s` for each suffix `s`: the prefix is primed
    /// once (an exact anchor match is allowed) and each suffix starts from its
    /// anchor, so every suffix takes the same batches wherever it is in the
    /// list. Returns `(logits per suffix, prompt tokens reused)`, where a
    /// suffix after the first reuses the whole prefix.
    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        self.check_vocab(prefix)?;
        for s in suffixes {
            self.check_vocab(s)?;
        }
        let longest = suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
        ensure!(
            prefix.len() + longest <= self.ctx_cap,
            "prompt of {} tokens plus a {longest}-token suffix exceeds the context of {}",
            prefix.len(),
            self.ctx_cap
        );
        let mut out = Vec::with_capacity(suffixes.len());
        if prefix.is_empty() {
            for s in suffixes {
                self.clear_states()?;
                out.push(self.feed(s, true)?.context("prefill produced no logits")?);
            }
            return Ok((out, 0));
        }
        let reused = self.prime(prefix)?;
        let slot = self.anchor_slot_of(prefix).context("primed prefix has no anchor")?;
        let eff_cap = self.chunk.min(self.ctx_cap.saturating_sub(prefix.len()));
        if suffixes.len() < 2 || eff_cap < 2 {
            for s in suffixes {
                self.restore(slot)?;
                self.last_prefix_hit = prefix.len();
                out.push(self.feed(s, true)?.context("prefill produced no logits")?);
            }
            return Ok((out, reused + (suffixes.len() - 1) * prefix.len()));
        }

        // Pack independent suffixes into read-only segmented sub-batches of <= `eff_cap` tokens.
        self.restore(slot)?;
        self.last_prefix_hit = prefix.len();
        let mut idx = 0usize;
        while idx < suffixes.len() {
            if suffixes[idx].len() > eff_cap {
                self.restore(slot)?;
                out.push(self.feed(suffixes[idx], true)?.context("prefill produced no logits")?);
                self.restore(slot)?;
                idx += 1;
                continue;
            }
            let mut packed = Vec::new();
            let mut segs = Vec::new();
            while idx < suffixes.len() && packed.len() + suffixes[idx].len() <= eff_cap {
                let off = packed.len();
                packed.extend_from_slice(suffixes[idx]);
                segs.push((off, suffixes[idx].len()));
                idx += 1;
            }
            if segs.len() == 1 {
                self.restore(slot)?;
                out.push(self.feed(&packed, true)?.context("prefill produced no logits")?);
                self.restore(slot)?;
            } else {
                out.extend(self.run_batch_segmented(&packed, &segs)?);
            }
        }
        Ok((out, reused + (suffixes.len() - 1) * prefix.len()))
    }

    /// Read-only segmented batch pass: runs all dense GEMMs/norms/adapters once over `packed`
    /// while isolating NoPE attention and DeltaProduct state per segment `(seg_off, seg_len)`.
    /// Live prefix KV `[0..pos0)` and `gdp_state`/`gdp_tail` remain unmodified.
    fn run_batch_segmented(&mut self, packed: &[u32], segs: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        self.ctx.bind()?;
        let n = packed.len();
        let d = self.cfg.n_embd;
        let toks: Vec<i32> = packed.iter().map(|&t| t as i32).collect();
        self.sc.tokens.write_async(0, bytemuck::cast_slice(&toks), &self.stream)?;
        self.sc.pos.write_async(0, &(self.history.len() as i32).to_le_bytes(), &self.stream)?;
        self.launch_batch_body_ex(n, 0, Some(segs))?;

        let out_w = &self.weights.output;
        let mut results = Vec::with_capacity(segs.len());
        for &(seg_off, seg_len) in segs {
            let last = ((seg_off + seg_len - 1) * d * 4) as u64;
            let mut e = self.elem_args(DORY2_OP_NORM, 1, d);
            e.x = self.sc.x.ptr() + last;
            e.w = self.weights.output_norm.ptr();
            (e.out, e.out_bf16, e.out_q8, e.out_ds) = self.emit_ptrs(
                &self.sc.hn,
                self.lin_uses_f32x(out_w, 1),
                self.lin_needs_bf16(out_w, 1),
                self.lin_needs_q8(out_w, 1),
            );
            self.launch_elem(&mut e, [1, 1, 1])?;
            self.launch_proj(out_w, &self.sc.hn, 0, self.sc.logits.ptr(), 1)?;
            self.stream.synchronize()?;
            let mut logits = vec![0f32; self.cfg.n_vocab];
            self.sc.logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
            results.push(logits);
        }
        Ok(results)
    }
}
