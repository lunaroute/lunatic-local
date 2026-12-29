//! Consolidated Mistral safetensors GPU weight loader for `NemoChonk-Nano-95B-A7B-Preview`.
//!
//! Streams `58.94 GiB` (`60,861` tensors across `consolidated-00001..00004.safetensors`)
//! directly from `mmap` into `RTX PRO 6000` (`96 GB`) device memory without large host
//! allocations, converts `.qscale_weight`-paired `BF16` projections into `1x32` `MXFP8`
//! (`LinearWeight::Mxfp8`), stacks QKV/gate/conv/router projections to minimize kernel
//! launches, and skips unused multimodal `vision_encoder.*` weights.

use crate::nemochonk_config::{
    quantize_bf16_qscale_to_mxfp8_cpu, NemoBlockSpec, NemoChonkConfig, NemoFfnKind, NemoMixerKind,
};
use crate::nemochonk_tp::NemoTpShard;
use crate::params::NcBf16QscaleMxfp8Args;
use crate::qsc_cuda::QscLinear;
use crate::runner::CudaOpts;
use crate::runtime::{Context as CudaContext, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::LinearWeight;
use anyhow::{ensure, Context as _, Result};
use std::borrow::Cow;
use std::path::Path;

/// A row range of a `.qsc` sidecar tensor uploaded as its own `QscLinear` (see `NemoLinear::QscMulti`).
pub struct NemoQscPart {
    pub linear: QscLinear,
    pub rows: usize,
    pub len: usize,
}

/// A block projection: consolidated HF weights (`BF16` / `MXFP8` / `FP8`), a single `.qsc` GGUF
/// canonical tensor (any of the 23 relayout formats) driven by `QscLinear`, or a stacked projection
/// whose GGUF source tensors use different canonical formats (`QscMulti`).
pub enum NemoLinear {
    Dev(LinearWeight),
    Qsc(QscLinear),
    QscMulti {
        parts: Vec<NemoQscPart>,
        rows: usize,
        cols: usize,
    },
}

impl NemoLinear {
    pub fn dev(w: LinearWeight) -> Self {
        Self::Dev(w)
    }

    /// Row count of a `.qsc` linear (`0` for `Dev`, whose shapes are passed by the caller).
    pub fn qsc_shape(&self) -> Option<(usize, usize)> {
        match self {
            Self::Dev(_) => None,
            Self::Qsc(q) => Some((q.rows, q.cols)),
            Self::QscMulti { rows, cols, .. } => Some((*rows, *cols)),
        }
    }
}

/// Routed expert storage: native `MXFP4` (`E2M1` + `UE8M0`) from the consolidated checkpoint, or
/// GGUF canonical `.qsc` 3D expert tensors flattened to 2D (`[E * rows, cols]`).
pub enum NemoRoutedExpertsGpu {
    Mxfp4 {
        w1: DeviceBuffer,       // U8 [E, moe_hidden, latent_dim / 2]
        w1_scale: DeviceBuffer, // U8 [E, moe_hidden, latent_dim / 32]
        w2: DeviceBuffer,       // U8 [E, latent_dim, moe_hidden / 2]
        w2_scale: DeviceBuffer, // U8 [E, latent_dim, moe_hidden / 32]
    },
    Qsc {
        up: QscLinear,
        down: QscLinear,
        up_exp_scales: Option<DeviceBuffer>,
        down_exp_scales: Option<DeviceBuffer>,
    },
}

pub struct NemoWideConnGpu {
    pub read_logit: DeviceBuffer,      // BF16 [3] (HF) or pre-activated F32 [3] (GGUF)
    pub write_logit: DeviceBuffer,     // BF16 [3] or pre-activated F32 [3]
    pub retention_logit: DeviceBuffer, // BF16 [3] (HF) or GGUF diagonal F32 [3]
    /// GGUF full `num_residuals x num_residuals` F32 mix matrix (`None` on the consolidated HF path).
    pub mix3: Option<DeviceBuffer>,
}

pub struct NemoGdpGpu {
    /// Stacked `[wq (q_dim), wk (k_dim), wv (v_dim), wo_gate (o_dim), w_decay (H), w_beta (3*H)] x dim` BF16.
    pub w_proj_all: NemoLinear,
    /// Stacked `[q_conv1d (q_dim), k_conv1d (k_dim), v_conv1d (v_dim)] x 4` BF16.
    pub conv_w: DeviceBuffer,
    /// `A_log` (BF16 on the consolidated checkpoint) or pre-negated `-exp(A_log)` (F32 on GGUF).
    pub a_log: DeviceBuffer,
    pub dt_bias: DeviceBuffer,  // BF16 [H] (HF) or F32 [H] (GGUF)
    pub o_norm_w: DeviceBuffer, // BF16 [o_dim]
    pub wo: NemoLinear,         // BF16 [dim, o_dim]
}

pub struct NemoDsaGpu {
    /// Stacked `[wq (n_heads * hd), wk (hd), wv (hd)] x dim` (`MXFP8` or `BF16`).
    pub wqkv: NemoLinear,
    pub wo: NemoLinear,
    pub q_input_norm_w: DeviceBuffer, // BF16 [dim]
    pub q_input_norm_b: DeviceBuffer, // BF16 [dim]
    pub indexer_wq_b: NemoLinear,     // MXFP8 [dsa_n_heads * dsa_hd, dim]
    /// Stacked `[indexer.wk (dsa_hd), indexer.weights_proj (dsa_n_heads)] x dim` BF16.
    pub indexer_wk_weights: NemoLinear,
    pub indexer_k_norm_w: DeviceBuffer, // BF16 [dsa_hd]
    pub indexer_k_norm_b: DeviceBuffer, // BF16 [dsa_hd]
}

pub enum NemoMixerGpu {
    Gdp(NemoGdpGpu),
    Dsa(NemoDsaGpu),
}

pub struct NemoDenseFfnGpu {
    pub w1: NemoLinear, // MXFP8 [hidden_dim, dim]
    pub w2: NemoLinear, // MXFP8 [dim, hidden_dim]
}

pub struct NemoLatentMoEGpu {
    pub shortcut_read_logit: Option<DeviceBuffer>, // BF16 [3] (None on MTP)
    pub shortcut_pre_norm_w: DeviceBuffer,         // BF16 [dim]
    /// Consolidated HF: stacked `[gate (E), routed_expert_down_proj (latent_dim)] x dim` BF16.
    pub gate_and_down: Option<NemoLinear>,
    /// GGUF: `ffn_gate_inp.weight` dequantized to F32 `[E, dim]` (`nt_router_matmul_f32`).
    pub w_router: Option<DeviceBuffer>,
    /// GGUF: `ffn_latent_down.weight` `.qsc` (routed latent input projection).
    pub lat_down: Option<NemoLinear>,
    pub router_biases: DeviceBuffer, // F32 [E]
    pub experts: NemoRoutedExpertsGpu,
    pub routed_expert_norm_w: DeviceBuffer, // BF16 [latent_dim]
    pub routed_expert_up_proj: NemoLinear,  // BF16 [dim, latent_dim]
    pub shared_w1: NemoLinear,              // MXFP8 [moe_hidden * n_shared, dim]
    pub shared_w2: NemoLinear,              // MXFP8 [dim, moe_hidden * n_shared]
}

pub enum NemoFfnGpu {
    None,
    Dense {
        norm_w: DeviceBuffer,
        conn: NemoWideConnGpu,
        mlp: NemoDenseFfnGpu,
    },
    LatentMoE {
        norm_w: DeviceBuffer,
        conn: NemoWideConnGpu,
        moe: NemoLatentMoEGpu,
    },
}

pub struct NemoBlockGpu {
    pub spec: NemoBlockSpec,
    pub attn_norm_w: DeviceBuffer,
    pub attn_conn: NemoWideConnGpu,
    pub mixer: NemoMixerGpu,
    pub ffn: NemoFfnGpu,
}

pub struct NemoMtpGpu {
    pub norm_e_w: DeviceBuffer,
    pub norm_h_w: DeviceBuffer,
    pub mtp_linear: NemoLinear, // MXFP8 [dim, 2 * dim]
    pub attn_norm_w: DeviceBuffer,
    pub dsa: NemoDsaGpu,
    pub ffn_norm_w: DeviceBuffer,
    pub moe: NemoLatentMoEGpu,
    pub final_norm_w: DeviceBuffer,
}

pub struct NemoChonkWeights {
    pub tok_embeddings: DeviceBuffer,     // BF16 [vocab_size, dim]
    pub final_read_logit: DeviceBuffer,   // BF16 [3]
    pub final_norm_w: DeviceBuffer,       // BF16 [dim]
    pub lm_head: NemoLinear,              // BF16 [vocab_size, dim] or .qsc
    pub blocks: Vec<NemoBlockGpu>,
    pub mtp: Option<NemoMtpGpu>,
    pub total_vram_bytes: usize,
    /// `true` when loaded from a GGUF + `.qsc` sidecar (pre-activated hyper-connections,
    /// update-major GDP layout, `ReLU^2` clamped experts); `false` for the consolidated HF
    /// checkpoint.
    pub is_gguf: bool,
}

fn alloc_from_slice(ctx: &CudaContext, stream: &Stream, bytes: &[u8], total: &mut usize) -> Result<DeviceBuffer> {
    let buf = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
    if !bytes.is_empty() {
        buf.write_async(0, bytes, stream)?;
    }
    *total += buf.len();
    Ok(buf)
}

fn alloc_stacked_slices(
    ctx: &CudaContext,
    stream: &Stream,
    parts: &[&[u8]],
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let buf = DeviceBuffer::alloc(ctx, len.max(16))?;
    let mut off = 0usize;
    for p in parts {
        if !p.is_empty() {
            buf.write_async(off, p, stream)?;
            off += p.len();
        }
    }
    *total += buf.len();
    Ok(buf)
}

#[derive(Clone, Copy, Debug)]
struct Sub2D {
    row0: usize,
    rows: usize,
    col0: usize,
    cols: usize,
}

impl Sub2D {
    fn full(rows: usize, cols: usize) -> Self {
        Self { row0: 0, rows, col0: 0, cols }
    }

    fn rows(row0: usize, rows: usize, cols: usize) -> Self {
        Self { row0, rows, col0: 0, cols }
    }

    fn cols(col0: usize, cols: usize, rows: usize) -> Self {
        Self { row0: 0, rows, col0, cols }
    }
}

/// Borrow (or copy when column-slicing) a 2D submatrix from a `[full_rows, full_cols]` tensor.
fn read_sub2d<'a>(
    st: &'a Safetensors,
    name: &str,
    dtype: Dtype,
    full_rows: usize,
    full_cols: usize,
    sub: Sub2D,
) -> Result<Cow<'a, [u8]>> {
    let bytes = st.get(name, dtype, &[full_rows, full_cols])?;
    ensure!(
        sub.rows > 0 && sub.row0 + sub.rows <= full_rows && sub.cols > 0 && sub.col0 + sub.cols <= full_cols,
        "invalid submatrix {sub:?} for {name} [{full_rows}, {full_cols}]"
    );
    let elem = dtype.size_bytes();
    let row_bytes = full_cols * elem;
    if sub.col0 == 0 && sub.cols == full_cols {
        let start = sub.row0 * row_bytes;
        return Ok(Cow::Borrowed(&bytes[start..start + sub.rows * row_bytes]));
    }
    let mut out = vec![0u8; sub.rows * sub.cols * elem];
    let c_bytes = sub.cols * elem;
    let c_off = sub.col0 * elem;
    for r in 0..sub.rows {
        let src = &bytes[(sub.row0 + r) * row_bytes + c_off..(sub.row0 + r) * row_bytes + c_off + c_bytes];
        let dst = &mut out[r * c_bytes..(r + 1) * c_bytes];
        dst.copy_from_slice(src);
    }
    Ok(Cow::Owned(out))
}

/// Slice a 1D contiguous vector stored in a tensor of `full` elements (BF16 = 2 bytes/elem).
fn slice_vec_bytes<'a>(bytes: &'a [u8], elem_size: usize, off: usize, count: usize) -> &'a [u8] {
    &bytes[off * elem_size..(off + count) * elem_size]
}

#[allow(clippy::too_many_arguments)]
fn gpu_quantize_bf16_qscale_into(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    w_bytes: &[u8],
    qs_bytes: &[u8],
    rows: usize,
    cols: usize,
    c_ptr: u64,
    s_ptr: u64,
) -> Result<()> {
    let d_w = DeviceBuffer::alloc(ctx, w_bytes.len().max(16))?;
    let d_qs = DeviceBuffer::alloc(ctx, qs_bytes.len().max(16))?;
    d_w.write_async(0, w_bytes, stream)?;
    d_qs.write_async(0, qs_bytes, stream)?;
    let mut args = NcBf16QscaleMxfp8Args {
        bf16_in: d_w.ptr(),
        qscale_in: d_qs.ptr(),
        e4m3_out: c_ptr,
        ue8m0_out: s_ptr,
        rows: rows as i32,
        cols: cols as i32,
    };
    unsafe {
        kernels.launch(
            "nc_bf16_qscale_to_mxfp8",
            &LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], stream),
            &mut args,
        )?;
    }
    // Keep `d_w` and `d_qs` alive until conversion completes on `stream`.
    stream.synchronize()?;
    Ok(())
}

fn load_linear_maybe_mxfp8(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    prefix: &str,
    rows: usize,
    cols: usize,
    auto_quant_mxfp8: bool,
    total: &mut usize,
) -> Result<NemoLinear> {
    load_linear_sub(
        ctx,
        stream,
        kernels,
        st,
        prefix,
        rows,
        cols,
        Sub2D::full(rows, cols),
        auto_quant_mxfp8,
        total,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_linear_sub(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    prefix: &str,
    full_rows: usize,
    full_cols: usize,
    sub: Sub2D,
    auto_quant_mxfp8: bool,
    total: &mut usize,
) -> Result<NemoLinear> {
    let rows = sub.rows;
    let cols = sub.cols;
    let w_name = format!("{prefix}.weight");
    let qs_name = format!("{prefix}.qscale_weight");
    let w_bytes = read_sub2d(st, &w_name, Dtype::Bf16, full_rows, full_cols, sub)?;
    if st.has(&qs_name) {
        ensure!(
            sub.col0.is_multiple_of(32) && cols.is_multiple_of(32),
            "MXFP8 qscale submatrix on {prefix} requires 32-aligned columns (col0={}, cols={cols})",
            sub.col0
        );
        let qs_sub = Sub2D {
            row0: sub.row0,
            rows,
            col0: sub.col0 / 32,
            cols: cols / 32,
        };
        let qs_bytes = read_sub2d(st, &qs_name, Dtype::F32, full_rows, full_cols / 32, qs_sub)?;
        if cols.is_multiple_of(32) && rows > 0 {
            let c_buf = DeviceBuffer::alloc(ctx, rows * cols)?;
            let s_buf = DeviceBuffer::alloc(ctx, rows * (cols / 32))?;
            *total += c_buf.len() + s_buf.len();
            gpu_quantize_bf16_qscale_into(
                ctx,
                stream,
                kernels,
                w_bytes.as_ref(),
                qs_bytes.as_ref(),
                rows,
                cols,
                c_buf.ptr(),
                s_buf.ptr(),
            )?;
            Ok(NemoLinear::Dev(LinearWeight::Mxfp8 {
                codes: c_buf,
                scales: s_buf,
            }))
        } else {
            let (codes, scales) = quantize_bf16_qscale_to_mxfp8_cpu(&w_bytes, &qs_bytes, rows, cols)?;
            let c_buf = alloc_from_slice(ctx, stream, &codes, total)?;
            let s_buf = alloc_from_slice(ctx, stream, &scales, total)?;
            stream.synchronize()?;
            Ok(NemoLinear::Dev(LinearWeight::Mxfp8 {
                codes: c_buf,
                scales: s_buf,
            }))
        }
    } else if auto_quant_mxfp8 && cols.is_multiple_of(32) {
        let tmp = DeviceBuffer::alloc(ctx, w_bytes.len().max(16))?;
        tmp.write_async(0, w_bytes.as_ref(), stream)?;
        let lw = LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, rows, cols)?;
        *total += rows * cols + rows * (cols / 32);
        Ok(NemoLinear::Dev(lw))
    } else {
        Ok(NemoLinear::Dev(LinearWeight::Bf16(alloc_from_slice(ctx, stream, w_bytes.as_ref(), total)?)))
    }
}

#[derive(Clone, Copy)]
struct LinearPart<'a> {
    pfx: &'a str,
    full_rows: usize,
    row0: usize,
    rows: usize,
}

#[allow(clippy::too_many_arguments)]
fn load_stacked_linear_sub(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    parts: &[LinearPart<'_>],
    full_cols: usize,
    col0: usize,
    cols: usize,
    total: &mut usize,
) -> Result<NemoLinear> {
    ensure!(
        col0 + cols <= full_cols && (col0 == 0 || col0.is_multiple_of(32)) && cols.is_multiple_of(32),
        "stacked linear column slice must be 32-aligned (full_cols={full_cols}, col0={col0}, cols={cols})"
    );
    let all_have_qscale = parts.iter().all(|p| st.has(&format!("{}.qscale_weight", p.pfx)));
    let total_rows: usize = parts.iter().map(|p| p.rows).sum();
    if all_have_qscale {
        let c_buf = DeviceBuffer::alloc(ctx, total_rows * cols)?;
        let s_buf = DeviceBuffer::alloc(ctx, total_rows * (cols / 32))?;
        *total += c_buf.len() + s_buf.len();
        let mut r_off = 0usize;
        for p in parts {
            let sub = Sub2D { row0: p.row0, rows: p.rows, col0, cols };
            let qs_sub = Sub2D {
                row0: p.row0,
                rows: p.rows,
                col0: col0 / 32,
                cols: cols / 32,
            };
            let w_bytes = read_sub2d(st, &format!("{}.weight", p.pfx), Dtype::Bf16, p.full_rows, full_cols, sub)?;
            let qs_bytes = read_sub2d(st, &format!("{}.qscale_weight", p.pfx), Dtype::F32, p.full_rows, full_cols / 32, qs_sub)?;
            if cols.is_multiple_of(32) && p.rows > 0 {
                gpu_quantize_bf16_qscale_into(
                    ctx,
                    stream,
                    kernels,
                    w_bytes.as_ref(),
                    qs_bytes.as_ref(),
                    p.rows,
                    cols,
                    c_buf.ptr() + (r_off * cols) as u64,
                    s_buf.ptr() + (r_off * (cols / 32)) as u64,
                )?;
            } else {
                let (codes, scales) = quantize_bf16_qscale_to_mxfp8_cpu(&w_bytes, &qs_bytes, p.rows, cols)?;
                c_buf.write_async(r_off * cols, &codes, stream)?;
                s_buf.write_async(r_off * (cols / 32), &scales, stream)?;
                stream.synchronize()?;
            }
            r_off += p.rows;
        }
        Ok(NemoLinear::Dev(LinearWeight::Mxfp8 {
            codes: c_buf,
            scales: s_buf,
        }))
    } else {
        let mut owned = Vec::with_capacity(parts.len());
        for p in parts {
            let sub = Sub2D { row0: p.row0, rows: p.rows, col0, cols };
            owned.push(read_sub2d(st, &format!("{}.weight", p.pfx), Dtype::Bf16, p.full_rows, full_cols, sub)?);
        }
        let slices: Vec<&[u8]> = owned.iter().map(|v| v.as_ref()).collect();
        Ok(NemoLinear::Dev(LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &slices, total)?)))
    }
}

fn load_wide_conn(
    ctx: &CudaContext,
    stream: &Stream,
    st: &Safetensors,
    pfx: &str,
    n_res: usize,
    total: &mut usize,
) -> Result<NemoWideConnGpu> {
    Ok(NemoWideConnGpu {
        read_logit: alloc_from_slice(
            ctx,
            stream,
            st.get(&format!("{pfx}.reader.read_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
        write_logit: alloc_from_slice(
            ctx,
            stream,
            st.get(&format!("{pfx}.writer.write_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
        retention_logit: alloc_from_slice(
            ctx,
            stream,
            st.get(&format!("{pfx}.writer.discount.retention_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
        mix3: None,
    })
}

fn load_dsa(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    opts: CudaOpts,
    shard: &NemoTpShard,
    total: &mut usize,
) -> Result<NemoDsaGpu> {
    let wq_p = format!("{pfx}.attention.wq");
    let wk_p = format!("{pfx}.attention.wk");
    let wv_p = format!("{pfx}.attention.wv");
    let q_dim_full = cfg.n_heads * cfg.head_dim;
    let kv_dim_full = cfg.n_kv_heads * cfg.head_dim;
    let q_off = shard.dsa_head0 * cfg.head_dim;
    let q_rows = shard.dsa_heads * cfg.head_dim;
    let parts = [
        LinearPart { pfx: &wq_p, full_rows: q_dim_full, row0: q_off, rows: q_rows },
        LinearPart { pfx: &wk_p, full_rows: kv_dim_full, row0: 0, rows: kv_dim_full },
        LinearPart { pfx: &wv_p, full_rows: kv_dim_full, row0: 0, rows: kv_dim_full },
    ];
    let wqkv = load_stacked_linear_sub(ctx, stream, kernels, st, &parts, cfg.dim, 0, cfg.dim, total)?;
    let wo = load_linear_sub(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.attention.wo"),
        cfg.dim,
        q_dim_full,
        Sub2D::cols(q_off, q_rows, cfg.dim),
        opts.mxfp8_wo,
        total,
    )?;
    let q_input_norm_w = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.attention.indexer.q_input_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
        total,
    )?;
    let q_input_norm_b = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.attention.indexer.q_input_norm.bias"), Dtype::Bf16, &[cfg.dim])?,
        total,
    )?;
    let indexer_wq_b = load_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.attention.indexer.wq_b"),
        cfg.dsa_n_heads * cfg.dsa_head_dim,
        cfg.dim,
        opts.fp8_dense_in,
        total,
    )?;
    let iwk = st.get(
        &format!("{pfx}.attention.indexer.wk.weight"),
        Dtype::Bf16,
        &[cfg.dsa_head_dim, cfg.dim],
    )?;
    let iwp = st.get(
        &format!("{pfx}.attention.indexer.weights_proj.weight"),
        Dtype::Bf16,
        &[cfg.dsa_n_heads, cfg.dim],
    )?;
    let indexer_wk_weights = NemoLinear::Dev(LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &[iwk, iwp], total)?));
    let indexer_k_norm_w = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.attention.indexer.k_norm.weight"), Dtype::Bf16, &[cfg.dsa_head_dim])?,
        total,
    )?;
    let indexer_k_norm_b = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.attention.indexer.k_norm.bias"), Dtype::Bf16, &[cfg.dsa_head_dim])?,
        total,
    )?;
    Ok(NemoDsaGpu {
        wqkv,
        wo,
        q_input_norm_w,
        q_input_norm_b,
        indexer_wq_b,
        indexer_wk_weights,
        indexer_k_norm_w,
        indexer_k_norm_b,
    })
}

fn load_latent_moe(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    opts: CudaOpts,
    has_wide_reader: bool,
    shard: &NemoTpShard,
    total: &mut usize,
) -> Result<NemoLatentMoEGpu> {
    let shortcut_read_logit = if has_wide_reader {
        Some(alloc_from_slice(
            ctx,
            stream,
            st.get(&format!("{pfx}.shortcut_moe_reader.read_logit"), Dtype::Bf16, &[cfg.num_residuals])?,
            total,
        )?)
    } else {
        None
    };
    let shortcut_pre_norm_w = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.shortcut_moe_pre_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
        total,
    )?;
    let gate_b = st.get(
        &format!("{pfx}.gate.weight"),
        Dtype::Bf16,
        &[cfg.moe_num_experts, cfg.dim],
    )?;
    let down_b = st.get(
        &format!("{pfx}.routed_expert_down_proj.weight"),
        Dtype::Bf16,
        &[cfg.moe_latent_dim, cfg.dim],
    )?;
    let gate_and_down = NemoLinear::Dev(LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &[gate_b, down_b], total)?));

    let router_biases = if cfg.moe_use_bias {
        alloc_from_slice(
            ctx,
            stream,
            st.get(&format!("{pfx}.router_biases"), Dtype::F32, &[cfg.moe_num_experts])?,
            total,
        )?
    } else {
        let b = DeviceBuffer::alloc(ctx, cfg.moe_num_experts * 4)?;
        b.zero_async(stream)?;
        *total += b.len();
        b
    };

    let e_cnt = cfg.moe_num_experts;
    let full_hid = cfg.moe_expert_hidden_dim;
    let local_hid = shard.moe_hidden;
    let hid_off = shard.moe_hidden0;
    let w1_one = local_hid * (cfg.moe_latent_dim / 2);
    let w1s_one = local_hid * (cfg.moe_latent_dim / 32);
    let w2_one = cfg.moe_latent_dim * (local_hid / 2);
    let w2s_one = cfg.moe_latent_dim * (local_hid / 32);

    let experts_w1 = DeviceBuffer::alloc(ctx, e_cnt * w1_one)?;
    let experts_w1_scale = DeviceBuffer::alloc(ctx, e_cnt * w1s_one)?;
    let experts_w2 = DeviceBuffer::alloc(ctx, e_cnt * w2_one)?;
    let experts_w2_scale = DeviceBuffer::alloc(ctx, e_cnt * w2s_one)?;
    *total += experts_w1.len() + experts_w1_scale.len() + experts_w2.len() + experts_w2_scale.len();

    let w1_row_full = cfg.moe_latent_dim / 2;
    let w1s_row_full = cfg.moe_latent_dim / 32;
    let w2_row_full = full_hid / 2;
    let w2s_row_full = full_hid / 32;
    let w2_col0 = hid_off / 2;
    let w2s_col0 = hid_off / 32;
    for e in 0..e_cnt {
        let b_w1 = st.get(
            &format!("{pfx}.experts.{e}.w1.weight"),
            Dtype::U8,
            &[full_hid, w1_row_full],
        )?;
        let b_w1s = st.get(
            &format!("{pfx}.experts.{e}.w1.weight_scale"),
            Dtype::U8,
            &[full_hid, w1s_row_full],
        )?;
        let w1_local = &b_w1[hid_off * w1_row_full..(hid_off + local_hid) * w1_row_full];
        let w1s_local = &b_w1s[hid_off * w1s_row_full..(hid_off + local_hid) * w1s_row_full];
        let w2_local = read_sub2d(
            st,
            &format!("{pfx}.experts.{e}.w2.weight"),
            Dtype::U8,
            cfg.moe_latent_dim,
            w2_row_full,
            Sub2D::cols(w2_col0, local_hid / 2, cfg.moe_latent_dim),
        )?;
        let w2s_local = read_sub2d(
            st,
            &format!("{pfx}.experts.{e}.w2.weight_scale"),
            Dtype::U8,
            cfg.moe_latent_dim,
            w2s_row_full,
            Sub2D::cols(w2s_col0, local_hid / 32, cfg.moe_latent_dim),
        )?;
        experts_w1.write_async(e * w1_one, w1_local, stream)?;
        experts_w1_scale.write_async(e * w1s_one, w1s_local, stream)?;
        experts_w2.write_async(e * w2_one, w2_local.as_ref(), stream)?;
        experts_w2_scale.write_async(e * w2s_one, w2s_local.as_ref(), stream)?;
    }

    let routed_expert_norm_w = alloc_from_slice(
        ctx,
        stream,
        st.get(&format!("{pfx}.routed_expert_norm.weight"), Dtype::Bf16, &[cfg.moe_latent_dim])?,
        total,
    )?;
    let routed_expert_up_proj = load_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.routed_expert_up_proj"),
        cfg.dim,
        cfg.moe_latent_dim,
        opts.fp8_dense_in,
        total,
    )?;
    let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
    let (sh_local, sh_off) = if !shard.is_tp() || shard.replicate_shared {
        (sh_hid, 0)
    } else {
        let local = shard.local_inter(sh_hid);
        (local, shard.rank * local)
    };
    let shared_w1 = load_linear_sub(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.shared_experts.w1"),
        sh_hid,
        cfg.dim,
        Sub2D::rows(sh_off, sh_local, cfg.dim),
        opts.fp8_dense_in,
        total,
    )?;
    let shared_w2 = load_linear_sub(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.shared_experts.w2"),
        cfg.dim,
        sh_hid,
        Sub2D::cols(sh_off, sh_local, cfg.dim),
        opts.fp8_dense_in,
        total,
    )?;

    Ok(NemoLatentMoEGpu {
        shortcut_read_logit,
        shortcut_pre_norm_w,
        gate_and_down: Some(gate_and_down),
        w_router: None,
        lat_down: None,
        router_biases,
        experts: NemoRoutedExpertsGpu::Mxfp4 {
            w1: experts_w1,
            w1_scale: experts_w1_scale,
            w2: experts_w2,
            w2_scale: experts_w2_scale,
        },
        routed_expert_norm_w,
        routed_expert_up_proj,
        shared_w1,
        shared_w2,
    })
}

fn get_conv1d_slice<'a>(st: &'a Safetensors, name: &str, ch: usize, kw: usize) -> Result<&'a [u8]> {
    if let Ok(b) = st.get(name, Dtype::Bf16, &[ch, kw]) {
        Ok(b)
    } else {
        st.get(name, Dtype::Bf16, &[ch, 1, kw])
    }
}

impl NemoChonkWeights {
    pub fn load(
        ctx: &CudaContext,
        stream: &Stream,
        kernels: &Kernels,
        dir: &Path,
        cfg: &NemoChonkConfig,
        opts: CudaOpts,
        shard: &NemoTpShard,
    ) -> Result<Self> {
        let st = Safetensors::open_dir(dir)?;
        let mut total = 0usize;

        let emb_bytes = st.get("tok_embeddings.weight", Dtype::Bf16, &[cfg.vocab_size, cfg.dim])?;
        let tok_embeddings = alloc_from_slice(ctx, stream, emb_bytes, &mut total)?;
        let final_read_logit = alloc_from_slice(
            ctx,
            stream,
            st.get("wide_residual_readout.read_logit", Dtype::Bf16, &[cfg.num_residuals])?,
            &mut total,
        )?;
        let final_norm_w = alloc_from_slice(ctx, stream, st.get("norm.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
        // Vocabulary-parallel LM head under TP: each rank stores only its row slice.
        let (v_off, v_len) = shard.lm_head_rows(cfg);
        let lm_head = if cfg.tied_embeddings {
            if opts.fp8_unembed && cfg.dim.is_multiple_of(32) {
                let tmp = DeviceBuffer::alloc(ctx, emb_bytes[v_off * cfg.dim * 2..(v_off + v_len) * cfg.dim * 2].len().max(16))?;
                tmp.write_async(0, &emb_bytes[v_off * cfg.dim * 2..(v_off + v_len) * cfg.dim * 2], stream)?;
                total += v_len * (cfg.dim + cfg.dim / 32);
                NemoLinear::Dev(LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, v_len, cfg.dim)?)
            } else {
                NemoLinear::Dev(LinearWeight::Bf16(alloc_from_slice(ctx, stream, &emb_bytes[v_off * cfg.dim * 2..(v_off + v_len) * cfg.dim * 2], &mut total)?))
            }
        } else {
            load_linear_sub(
                ctx,
                stream,
                kernels,
                &st,
                "output",
                cfg.vocab_size,
                cfg.dim,
                Sub2D::rows(v_off, v_len, cfg.dim),
                opts.fp8_unembed,
                &mut total,
            )?
        };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for spec in &cfg.blocks {
            let mpfx = format!("layers.{}", spec.mixer_sublayer);
            let attn_norm_w = alloc_from_slice(
                ctx,
                stream,
                st.get(&format!("{mpfx}.attention_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let attn_conn = load_wide_conn(ctx, stream, &st, &format!("{mpfx}.attention_connection"), cfg.num_residuals, &mut total)?;
            let mixer = match spec.mixer {
                NemoMixerKind::Gdp => {
                    let h0 = shard.gdp_head0;
                    let hl = shard.gdp_heads;
                    let u = cfg.gdp_num_householder;
                    let k = cfg.gdp_qk_head_dim;
                    let v = cfg.gdp_v_head_dim;
                    let q_full = cfg.gdp_q_dim();
                    let k_full = cfg.gdp_k_dim();
                    let v_full = cfg.gdp_v_dim();
                    let g_full = cfg.gdp_o_dim();
                    let q_rows = hl * k;
                    let k_rows = hl * u * k;
                    let v_rows = hl * u * v;
                    let g_rows = hl * v;
                    let proj_rows = q_rows + k_rows + v_rows + g_rows + hl + hl * u;
                    let read_gdp = |name: &str, full_rows: usize, row0: usize, rows: usize| -> Result<Cow<'_, [u8]>> {
                        read_sub2d(
                            &st,
                            &format!("{mpfx}.attention.{name}.weight"),
                            Dtype::Bf16,
                            full_rows,
                            cfg.dim,
                            Sub2D::rows(row0, rows, cfg.dim),
                        )
                    };
                    let wq = read_gdp("wq", q_full, h0 * k, q_rows)?;
                    let wk = read_gdp("wk", k_full, h0 * u * k, k_rows)?;
                    let wv = read_gdp("wv", v_full, h0 * u * v, v_rows)?;
                    let wg = read_gdp("wo_gate", g_full, h0 * v, g_rows)?;
                    let wd = read_gdp("w_decay", cfg.gdp_v_heads, h0, hl)?;
                    let wb = read_gdp("w_beta", cfg.gdp_v_heads * u, h0 * u, hl * u)?;
                    let w_proj_all = if opts.fp8_dense_in && cfg.dim.is_multiple_of(32) {
                        let mut dummy_tot = 0usize;
                        let tmp = alloc_stacked_slices(
                            ctx,
                            stream,
                            &[wq.as_ref(), wk.as_ref(), wv.as_ref(), wg.as_ref(), wd.as_ref(), wb.as_ref()],
                            &mut dummy_tot,
                        )?;
                        total += proj_rows * (cfg.dim + cfg.dim / 32);
                        NemoLinear::Dev(LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, proj_rows, cfg.dim)?)
                    } else {
                        NemoLinear::Dev(LinearWeight::Bf16(alloc_stacked_slices(
                            ctx,
                            stream,
                            &[wq.as_ref(), wk.as_ref(), wv.as_ref(), wg.as_ref(), wd.as_ref(), wb.as_ref()],
                            &mut total,
                        )?))
                    };
                    let kw = cfg.gdp_conv_kernel;
                    let conv_part = |name: &str, full_ch: usize, row0: usize, rows: usize| -> Result<Cow<'_, [u8]>> {
                        let raw = get_conv1d_slice(&st, &format!("{mpfx}.attention.{name}.weight"), full_ch, kw)?;
                        let stride = full_ch * kw * 2;
                        if raw.len() != stride {
                            return Err(anyhow::anyhow!(
                                "unexpected {name} conv1d byte len {} (expected {stride})",
                                raw.len()
                            ));
                        }
                        let start = row0 * kw * 2;
                        Ok(Cow::Borrowed(&raw[start..start + rows * kw * 2]))
                    };
                    let qc = conv_part("q_conv1d", q_full, h0 * k, q_rows)?;
                    let kc = conv_part("k_conv1d", k_full, h0 * u * k, k_rows)?;
                    let vc = conv_part("v_conv1d", v_full, h0 * u * v, v_rows)?;
                    let conv_w = alloc_stacked_slices(ctx, stream, &[qc.as_ref(), kc.as_ref(), vc.as_ref()], &mut total)?;
                    let a_full = st.get(&format!("{mpfx}.attention.decay.A_log"), Dtype::Bf16, &[cfg.gdp_v_heads])?;
                    let a_log = alloc_from_slice(
                        ctx,
                        stream,
                        slice_vec_bytes(a_full, 2, h0, hl),
                        &mut total,
                    )?;
                    let dt_full = st.get(&format!("{mpfx}.attention.decay.dt_bias"), Dtype::Bf16, &[cfg.gdp_v_heads])?;
                    let dt_bias = alloc_from_slice(
                        ctx,
                        stream,
                        slice_vec_bytes(dt_full, 2, h0, hl),
                        &mut total,
                    )?;
                    let on_full = st.get(&format!("{mpfx}.attention.o_norm.weight"), Dtype::Bf16, &[cfg.gdp_o_dim()])?;
                    let o_norm_w = alloc_from_slice(
                        ctx,
                        stream,
                        slice_vec_bytes(on_full, 2, h0 * v, hl * v),
                        &mut total,
                    )?;
                    let wo = load_linear_sub(
                        ctx,
                        stream,
                        kernels,
                        &st,
                        &format!("{mpfx}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
                        Sub2D::cols(h0 * v, hl * v, cfg.dim),
                        opts.mxfp8_wo,
                        &mut total,
                    )?;
                    NemoMixerGpu::Gdp(NemoGdpGpu {
                        w_proj_all,
                        conv_w,
                        a_log,
                        dt_bias,
                        o_norm_w,
                        wo,
                    })
                }
                NemoMixerKind::Dsa { .. } => {
                    NemoMixerGpu::Dsa(load_dsa(ctx, stream, kernels, &st, &mpfx, cfg, opts, shard, &mut total)?)
                }
            };

            let ffn = if let Some(flid) = spec.consolidated_ffn_layer_id() {
                let fpfx = format!("layers.{flid}");
                let norm_w = alloc_from_slice(
                    ctx,
                    stream,
                    st.get(&format!("{fpfx}.ffn_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
                    &mut total,
                )?;
                let conn = load_wide_conn(ctx, stream, &st, &format!("{fpfx}.ffn_connection"), cfg.num_residuals, &mut total)?;
                match spec.ffn {
                    NemoFfnKind::Dense => {
                        let local_h = shard.local_inter(cfg.hidden_dim);
                        let h_off = shard.rank * local_h;
                        let w1 = load_linear_sub(
                            ctx,
                            stream,
                            kernels,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w1"),
                            cfg.hidden_dim,
                            cfg.dim,
                            Sub2D::rows(h_off, local_h, cfg.dim),
                            opts.fp8_dense_in,
                            &mut total,
                        )?;
                        let w2 = load_linear_sub(
                            ctx,
                            stream,
                            kernels,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w2"),
                            cfg.dim,
                            cfg.hidden_dim,
                            Sub2D::cols(h_off, local_h, cfg.dim),
                            opts.fp8_dense_in,
                            &mut total,
                        )?;
                        NemoFfnGpu::Dense {
                            norm_w,
                            conn,
                            mlp: NemoDenseFfnGpu { w1, w2 },
                        }
                    }
                    NemoFfnKind::LatentMoE => NemoFfnGpu::LatentMoE {
                        norm_w,
                        conn,
                        moe: load_latent_moe(ctx, stream, kernels, &st, &fpfx, cfg, opts, true, shard, &mut total)?,
                    },
                    NemoFfnKind::None => unreachable!(),
                }
            } else {
                NemoFfnGpu::None
            };

            // Sync once per block to bound in-flight async HtoD staging descriptors across 60k tensors.
            stream.synchronize()?;
            blocks.push(NemoBlockGpu {
                spec: spec.clone(),
                attn_norm_w,
                attn_conn,
                mixer,
                ffn,
            });
        }

        let mtp = if opts.load_mtp && cfg.mtp_n_layers > 0 && st.has("mtp_linear.weight") {
            let norm_e_w = alloc_from_slice(ctx, stream, st.get("mtp_norm_e.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            let norm_h_w = alloc_from_slice(ctx, stream, st.get("mtp_norm_h.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            let mtp_linear = load_linear_maybe_mxfp8(
                ctx,
                stream,
                kernels,
                &st,
                "mtp_linear",
                cfg.dim,
                cfg.dim * 2,
                opts.fp8_mtp,
                &mut total,
            )?;
            let attn_norm_w = alloc_from_slice(
                ctx,
                stream,
                st.get("mtp_layers.0.attention_norm.weight", Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let dsa = load_dsa(ctx, stream, kernels, &st, "mtp_layers.0", cfg, opts, shard, &mut total)?;
            let ffn_norm_w = alloc_from_slice(
                ctx,
                stream,
                st.get("mtp_layers.0.ffn_norm.weight", Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let moe = load_latent_moe(ctx, stream, kernels, &st, "mtp_layers.0", cfg, opts, false, shard, &mut total)?;
            let final_norm_w = alloc_from_slice(ctx, stream, st.get("mtp_norm.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            stream.synchronize()?;
            Some(NemoMtpGpu {
                norm_e_w,
                norm_h_w,
                mtp_linear,
                attn_norm_w,
                dsa,
                ffn_norm_w,
                moe,
                final_norm_w,
            })
        } else {
            None
        };

        stream.synchronize()?;
        if shard.rank + 1 == shard.n_ranks {
            st.advise_dontneed_except(&[]);
        }
        Ok(Self {
            tok_embeddings,
            final_read_logit,
            final_norm_w,
            lm_head,
            blocks,
            mtp,
            total_vram_bytes: total,
            is_gguf: false,
        })
    }
}

// ============================================================================
// GGUF + `.qsc` sidecar loader (`load_gguf`)
// ============================================================================

fn gguf_tensor<'a>(g: &'a gguf::Gguf, name: &str) -> Result<&'a gguf::TensorInfo> {
    g.tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))
}

fn gguf_deq_f32(g: &gguf::Gguf, name: &str, expected: usize) -> Result<Vec<f32>> {
    let t = gguf_tensor(g, name)?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    ensure!(ne == expected, "{name} has {ne} elements, expected {expected}");
    let canon = quant::Canonical::from_ggml(t.ty.with_context(|| format!("unknown type on {name}"))?)
        .with_context(|| format!("unsupported ggml type on {name}"))?;
    let mut out = vec![0.0f32; ne];
    quant::dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let sc = model::flint::read_weight_scale_scalar(g, name)?;
    if sc != 1.0 {
        for v in &mut out {
            *v *= sc;
        }
    }
    Ok(out)
}

fn upload_f32_slice(ctx: &CudaContext, stream: &Stream, vals: &[f32], total: &mut usize) -> Result<DeviceBuffer> {
    let bytes: &[u8] = bytemuck::cast_slice(vals);
    let buf = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
    buf.write_async(0, bytes, stream)?;
    *total += buf.len();
    Ok(buf)
}

fn upload_bf16_from_f32_slice(
    ctx: &CudaContext,
    stream: &Stream,
    vals: &[f32],
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let b16: Vec<u16> = vals.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
    let bytes: &[u8] = bytemuck::cast_slice(&b16);
    let buf = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
    buf.write_async(0, bytes, stream)?;
    *total += buf.len();
    Ok(buf)
}

fn gguf_alloc_f32(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    name: &str,
    expected: usize,
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let v = gguf_deq_f32(g, name, expected)?;
    upload_f32_slice(ctx, stream, &v, total)
}

fn gguf_alloc_bf16(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    name: &str,
    expected: usize,
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let v = gguf_deq_f32(g, name, expected)?;
    upload_bf16_from_f32_slice(ctx, stream, &v, total)
}

/// Dequantize a GGUF 2D tensor `[cols, rows]` into a BF16 device buffer `[rows, cols]`, in chunks so
/// huge tables (the `262,144 x 3,072` token embedding) never require one giant host allocation.
#[allow(clippy::too_many_arguments)]
fn gguf_upload_bf16_2d(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    name: &str,
    rows: usize,
    cols: usize,
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let t = gguf_tensor(g, name)?;
    let canon = quant::Canonical::from_ggml(t.ty.with_context(|| format!("unknown type on {name}"))?)
        .with_context(|| format!("unsupported ggml type on {name}"))?;
    ensure!(
        rows * cols == t.dims.iter().product::<u64>() as usize,
        "{name}: element count mismatch (expected {rows}x{cols})"
    );
    let be = canon.block_elems() as usize;
    ensure!(cols % be == 0, "{name}: cols {cols} not divisible by block {be}");
    let row_bytes = (cols / be) * canon.block_bytes() as usize;
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    let raw = g.tensor_bytes(name)?;
    ensure!(raw.len() >= rows * row_bytes, "{name}: truncated tensor bytes");
    let buf = DeviceBuffer::alloc(ctx, rows * cols * 2)?;
    const CHUNK_ROWS: usize = 8192;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    for r0 in (0..rows).step_by(CHUNK_ROWS) {
        let rn = CHUNK_ROWS.min(rows - r0);
        let mut out = vec![0u16; rn * cols];
        let chunk_rows = rn.div_ceil(n_threads).max(1);
        std::thread::scope(|s| {
            for (ti, dst) in out.chunks_mut(chunk_rows * cols).enumerate() {
                let rr0 = r0 + ti * chunk_rows;
                let cnt = dst.len() / cols;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for i in 0..cnt {
                        let r = rr0 + i;
                        let rb = &raw[r * row_bytes..(r + 1) * row_bytes];
                        quant::dequant_row(canon, rb, &mut f32_row);
                        let d = &mut dst[i * cols..(i + 1) * cols];
                        if scale != 1.0 {
                            for j in 0..cols {
                                d[j] = half::bf16::from_f32(f32_row[j] * scale).to_bits();
                            }
                        } else {
                            for j in 0..cols {
                                d[j] = half::bf16::from_f32(f32_row[j]).to_bits();
                            }
                        }
                    }
                });
            }
        });
        buf.write_async(r0 * cols * 2, bytemuck::cast_slice(&out), stream)?;
    }
    *total += buf.len();
    Ok(buf)
}

fn qsc_scale_opt(g: &gguf::Gguf, name: &str) -> Result<Option<f32>> {
    let s = model::flint::read_weight_scale_scalar(g, name)?;
    Ok(if (s - 1.0).abs() > 1e-7 { Some(s) } else { None })
}

fn qsc_sidecar_entry<'a>(sc: &'a sidecar::Sidecar, name: &str) -> Result<&'a sidecar::Entry> {
    sc.tensor(name).with_context(|| format!("missing .qsc sidecar tensor {name}"))
}

/// Upload `(row0, n_rows)` slices of one `.qsc` entry (contiguous when a single full range).
fn gguf_qsc_rows(
    ctx: &CudaContext,
    g: &gguf::Gguf,
    sc: &sidecar::Sidecar,
    name: &str,
    ranges: &[(usize, usize)],
    cols: usize,
) -> Result<QscLinear> {
    let e = qsc_sidecar_entry(sc, name)?;
    ensure!(
        e.dims[0] as usize == cols,
        "{name}: sidecar cols {} != expected {cols}",
        e.dims[0]
    );
    for &(r0, nr) in ranges {
        ensure!(
            r0 + nr <= e.rows as usize,
            "{name}: row range [{r0}, +{nr}) exceeds {} rows",
            e.rows
        );
    }
    let ranges: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(_, n)| n > 0).collect();
    ensure!(!ranges.is_empty(), "{name}: empty row ranges");
    QscLinear::upload_row_ranges(ctx, sc, name, &ranges, 0, cols, qsc_scale_opt(g, name)?, true)
}

/// Upload a whole `.qsc` entry (replicated on every rank).
fn gguf_qsc_full(ctx: &CudaContext, g: &gguf::Gguf, sc: &sidecar::Sidecar, name: &str) -> Result<QscLinear> {
    qsc_sidecar_entry(sc, name)?;
    QscLinear::upload_full(ctx, sc, name, qsc_scale_opt(g, name)?, true)
}

/// Upload a block-aligned column slice of a whole `.qsc` entry.
#[allow(clippy::too_many_arguments)]
fn gguf_qsc_cols(
    ctx: &CudaContext,
    g: &gguf::Gguf,
    sc: &sidecar::Sidecar,
    name: &str,
    rows: usize,
    col0: usize,
    n_cols: usize,
) -> Result<QscLinear> {
    let e = qsc_sidecar_entry(sc, name)?;
    ensure!(
        e.rows as usize == rows,
        "{name}: sidecar rows {} != expected {rows}",
        e.rows
    );
    QscLinear::upload_submatrix(ctx, sc, name, 0, rows, col0, n_cols, qsc_scale_opt(g, name)?, true)
}

/// Stacked `.qsc` projection: one `NemoLinear` per GGUF source tensor (different canonical formats
/// are common in mixed-precision quants); `NemoLinear::Qsc` when there is a single part.
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn gguf_qsc_stacked(
    ctx: &CudaContext,
    g: &gguf::Gguf,
    sc: &sidecar::Sidecar,
    parts: &[(&str, Vec<(usize, usize)>, usize)],
) -> Result<NemoLinear> {
    let total_rows: usize = parts.iter().map(|(_, r, _)| r.iter().map(|&(_, n)| n).sum::<usize>()).sum();
    let cols = parts[0].2;
    for &(name, _, c) in parts {
        ensure!(c == cols, "stacked .qsc parts must share cols ({cols} vs {c} on {name})");
    }
    if parts.len() == 1 {
        let (name, ranges, _) = &parts[0];
        if ranges.len() == 1 && ranges[0].0 == 0 {
            let e = qsc_sidecar_entry(sc, name)?;
            if e.rows as usize == ranges[0].1 {
                return Ok(NemoLinear::Qsc(gguf_qsc_full(ctx, g, sc, name)?));
            }
        }
        return Ok(NemoLinear::Qsc(gguf_qsc_rows(ctx, g, sc, name, ranges, cols)?));
    }
    // Homogeneous stacked projections (all parts share one canonical format + tensor scale) merge
    // into a single `QscLinear` — one GEMM launch and no per-part BF16 pack per forward pass.
    let first = qsc_sidecar_entry(sc, parts[0].0)?;
    let canon = first.canonical;
    let scales: Vec<Option<f32>> = parts
        .iter()
        .map(|(name, _, _)| qsc_scale_opt(g, name))
        .collect::<Result<Vec<_>>>()?;
    let homogeneous = parts.iter().all(|(name, _, _)| {
        matches!(qsc_sidecar_entry(sc, name), Ok(e) if e.canonical == canon)
    }) && scales.iter().all(|s| *s == scales[0]);
    if homogeneous {
        let merged: Vec<(&str, &[(usize, usize)])> = parts
            .iter()
            .map(|(name, ranges, _)| (*name, ranges.as_slice()))
            .collect();
        let prevent_single = merged.len() == 1;
        let _ = prevent_single;
        if let Some(q) = QscLinear::upload_merged_row_ranges(ctx, sc, &merged, cols, scales[0], true)? {
            return Ok(NemoLinear::Qsc(q));
        }
    }
    let mut out_parts = Vec::with_capacity(parts.len());
    for (name, ranges, _) in parts {
        let len = ranges.iter().map(|&(_, n)| n).sum::<usize>();
        let linear = gguf_qsc_rows(ctx, g, sc, name, ranges, cols)?;
        out_parts.push(NemoQscPart { linear, rows: len, len });
    }
    Ok(NemoLinear::QscMulti { parts: out_parts, rows: total_rows, cols })
}

/// Per-block wide connection (channel prefix `hc_attn` / `hc_ffn`).
fn gguf_wide_conn_block(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    pfx: &str,
    chan: &str,
    n_res: usize,
    total: &mut usize,
) -> Result<NemoWideConnGpu> {
    let read = gguf_deq_f32(g, &format!("{pfx}.hc_{chan}_read.weight"), n_res)?;
    let write = gguf_deq_f32(g, &format!("{pfx}.hc_{chan}_write.weight"), n_res)?;
    let mix = gguf_deq_f32(g, &format!("{pfx}.hc_{chan}_mix.weight"), n_res * n_res)?;
    let ret: Vec<f32> = (0..n_res).map(|s| mix[s * n_res + s]).collect();
    Ok(NemoWideConnGpu {
        read_logit: upload_f32_slice(ctx, stream, &read, total)?,
        write_logit: upload_f32_slice(ctx, stream, &write, total)?,
        retention_logit: upload_f32_slice(ctx, stream, &ret, total)?,
        mix3: Some(upload_f32_slice(ctx, stream, &mix, total)?),
    })
}

/// GGUF DSA mixer (`blk.N.*` / `blk.N.nextn` shares the prefix).
#[allow(clippy::too_many_arguments)]
fn gguf_load_dsa(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    sc: &sidecar::Sidecar,
    cfg: &NemoChonkConfig,
    shard: &NemoTpShard,
    pfx: &str,
    total: &mut usize,
) -> Result<NemoDsaGpu> {
    let kv_dim_full = cfg.n_kv_heads * cfg.head_dim;
    let q_off = shard.dsa_head0 * cfg.head_dim;
    let q_rows = shard.dsa_heads * cfg.head_dim;
    let wqkv = gguf_qsc_stacked(
        ctx,
        g,
        sc,
        &[
            (&format!("{pfx}.attn_q.weight"), vec![(q_off, q_rows)], cfg.dim),
            (&format!("{pfx}.attn_k.weight"), vec![(0, kv_dim_full)], cfg.dim),
            (&format!("{pfx}.attn_v.weight"), vec![(0, kv_dim_full)], cfg.dim),
        ],
    )?;
    let wo = NemoLinear::Qsc(gguf_qsc_cols(
        ctx,
        g,
        sc,
        &format!("{pfx}.attn_output.weight"),
        cfg.dim,
        q_off,
        q_rows,
    )?);
    let q_input_norm_w = gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.indexer.q_norm.weight"), cfg.dim, total)?;
    let q_input_norm_b = gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.indexer.q_norm.bias"), cfg.dim, total)?;
    let indexer_wq_b = NemoLinear::Qsc(gguf_qsc_full(
        ctx,
        g,
        sc,
        &format!("{pfx}.indexer.attn_q_b.weight"),
    )?);
    let indexer_wk_weights = gguf_qsc_stacked(
        ctx,
        g,
        sc,
        &[
            (&format!("{pfx}.indexer.attn_k.weight"), vec![(0, cfg.dsa_head_dim)], cfg.dim),
            (&format!("{pfx}.indexer.proj.weight"), vec![(0, cfg.dsa_n_heads)], cfg.dim),
        ],
    )?;
    let indexer_k_norm_w =
        gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.indexer.k_norm.weight"), cfg.dsa_head_dim, total)?;
    let indexer_k_norm_b =
        gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.indexer.k_norm.bias"), cfg.dsa_head_dim, total)?;
    Ok(NemoDsaGpu {
        wqkv,
        wo,
        q_input_norm_w,
        q_input_norm_b,
        indexer_wq_b,
        indexer_wk_weights,
        indexer_k_norm_w,
        indexer_k_norm_b,
    })
}

/// GGUF Latent Shortcut-MoE (`blk.N.*`, and the MTP block with `has_wide_reader = false`).
#[allow(clippy::too_many_arguments)]
fn gguf_load_latent_moe(
    ctx: &CudaContext,
    stream: &Stream,
    g: &gguf::Gguf,
    sc: &sidecar::Sidecar,
    cfg: &NemoChonkConfig,
    shard: &NemoTpShard,
    pfx: &str,
    has_wide_reader: bool,
    has_pre_norm: bool,
    total: &mut usize,
) -> Result<NemoLatentMoEGpu> {
    let shortcut_read_logit = if has_wide_reader {
        let v = gguf_deq_f32(g, &format!("{pfx}.hc_moe_read.weight"), cfg.num_residuals)?;
        Some(upload_f32_slice(ctx, stream, &v, total)?)
    } else {
        None
    };
    let shortcut_pre_norm_w = if has_pre_norm {
        gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.ffn_pre_exp_norm.weight"), cfg.dim, total)?
    } else {
        let b = DeviceBuffer::alloc(ctx, 16)?;
        *total += b.len();
        b
    };
    let w_router = gguf_alloc_f32(ctx, stream, g, &format!("{pfx}.ffn_gate_inp.weight"), cfg.moe_num_experts * cfg.dim, total)?;
    let lat_down = NemoLinear::Qsc(gguf_qsc_full(ctx, g, sc, &format!("{pfx}.ffn_latent_down.weight"))?);
    let router_biases = if cfg.moe_use_bias {
        gguf_alloc_f32(ctx, stream, g, &format!("{pfx}.exp_probs_b.bias"), cfg.moe_num_experts, total)?
    } else {
        let b = DeviceBuffer::alloc(ctx, cfg.moe_num_experts * 4)?;
        b.zero_async(stream)?;
        *total += b.len();
        b
    };
    let routed_expert_norm_w = gguf_alloc_bf16(
        ctx,
        stream,
        g,
        &format!("{pfx}.ffn_routed_norm.weight"),
        cfg.moe_latent_dim,
        total,
    )?;
    let routed_expert_up_proj =
        NemoLinear::Qsc(gguf_qsc_full(ctx, g, sc, &format!("{pfx}.ffn_latent_up.weight"))?);
    let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
    let (sh_local, sh_off) = if !shard.is_tp() || shard.replicate_shared {
        (sh_hid, 0)
    } else {
        let local = shard.local_inter(sh_hid);
        (local, shard.rank * local)
    };
    let shared_w1 = NemoLinear::Qsc(gguf_qsc_rows(
        ctx,
        g,
        sc,
        &format!("{pfx}.ffn_up_shexp.weight"),
        &[(sh_off, sh_local)],
        cfg.dim,
    )?);
    let shared_w2 = NemoLinear::Qsc(gguf_qsc_cols(
        ctx,
        g,
        sc,
        &format!("{pfx}.ffn_down_shexp.weight"),
        cfg.dim,
        sh_off,
        sh_local,
    )?);

    // Routed experts: flattened 3D `.qsc` `[E * rows, cols]`, sharded on the expert hidden dim.
    let e_cnt = cfg.moe_num_experts;
    let hid_full = cfg.moe_expert_hidden_dim;
    let hid_off = shard.moe_hidden0;
    let hid_local = shard.moe_hidden;
    let up_ranges: Vec<(usize, usize)> = (0..e_cnt)
        .map(|e| (e * hid_full + hid_off, hid_local))
        .collect();
    {
        let e = qsc_sidecar_entry(sc, &format!("{pfx}.ffn_down_exps.weight"))?;
        let be = e.canonical.block_elems() as usize;
        ensure!(
            hid_off % be == 0 && hid_local % be == 0,
            "{pfx}.ffn_down_exps: TP slice [{hid_off}, +{hid_local}) must be {be}-element block aligned ({} format)",
            e.canonical.name()
        );
    }
    let up = gguf_qsc_rows(ctx, g, sc, &format!("{pfx}.ffn_up_exps.weight"), &up_ranges, cfg.moe_latent_dim)?;
    let down = gguf_qsc_cols(
        ctx,
        g,
        sc,
        &format!("{pfx}.ffn_down_exps.weight"),
        e_cnt * cfg.moe_latent_dim,
        hid_off,
        hid_local,
    )?;
    let up_sc = model::flint::read_expert_scales(g, &format!("{pfx}.ffn_up_exps.weight"), e_cnt)?;
    let dn_sc = model::flint::read_expert_scales(g, &format!("{pfx}.ffn_down_exps.weight"), e_cnt)?;
    let up_exp_scales = if up_sc.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
        Some(upload_f32_slice(ctx, stream, &up_sc, total)?)
    } else {
        None
    };
    let down_exp_scales = if dn_sc.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
        Some(upload_f32_slice(ctx, stream, &dn_sc, total)?)
    } else {
        None
    };
    Ok(NemoLatentMoEGpu {
        shortcut_read_logit,
        shortcut_pre_norm_w,
        gate_and_down: None,
        w_router: Some(w_router),
        lat_down: Some(lat_down),
        router_biases,
        experts: NemoRoutedExpertsGpu::Qsc {
            up,
            down,
            up_exp_scales,
            down_exp_scales,
        },
        routed_expert_norm_w,
        routed_expert_up_proj,
        shared_w1,
        shared_w2,
    })
}

impl NemoChonkWeights {
    /// Load a `nemochonk` GGUF + resident `.qsc` sidecar (all 23 relayout formats) into CUDA
    /// device memory for `shard` (TP=1/2/4). Mirrors the Metal GGUF loader's tensor mapping and
    /// the consolidated loader's sharding.
    #[allow(clippy::too_many_arguments)]
    pub fn load_gguf(
        ctx: &CudaContext,
        stream: &Stream,
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        cfg: &NemoChonkConfig,
        shard: &NemoTpShard,
        mtp_opt: Option<(&gguf::Gguf, &sidecar::Sidecar)>,
        load_mtp: bool,
    ) -> Result<Self> {
        let mut total = 0usize;

        let tok_embeddings =
            gguf_upload_bf16_2d(ctx, stream, g, "token_embd.weight", cfg.vocab_size, cfg.dim, &mut total)?;
        let final_read_logit = {
            let v = gguf_deq_f32(g, "hc_head_read.weight", cfg.num_residuals)?;
            upload_f32_slice(ctx, stream, &v, &mut total)?
        };
        let final_norm_w = gguf_alloc_bf16(ctx, stream, g, "output_norm.weight", cfg.dim, &mut total)?;

        // Vocabulary-parallel LM head (tied to `token_embd.weight` when there is no `output.weight`).
        let (v_off, v_len) = shard.lm_head_rows(cfg);
        let lm_head = if cfg.tied_embeddings {
            NemoLinear::Qsc(gguf_qsc_rows(
                ctx,
                g,
                sc,
                "token_embd.weight",
                &[(v_off, v_len)],
                cfg.dim,
            )?)
        } else {
            NemoLinear::Qsc(gguf_qsc_rows(
                ctx,
                g,
                sc,
                "output.weight",
                &[(v_off, v_len)],
                cfg.dim,
            )?)
        };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let u_cnt = cfg.gdp_num_householder;
        for spec in &cfg.blocks {
            let il = spec.block_idx;
            let pfx = format!("blk.{il}");
            let attn_norm_w = gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.attn_norm.weight"), cfg.dim, &mut total)?;
            let attn_conn = gguf_wide_conn_block(ctx, stream, g, &pfx, "attn", cfg.num_residuals, &mut total)?;
            let mixer = match spec.mixer {
                NemoMixerKind::Gdp => {
                    let h0 = shard.gdp_head0;
                    let hl = shard.gdp_heads;
                    let k = cfg.gdp_qk_head_dim;
                    let v = cfg.gdp_v_head_dim;
                    let hqk = cfg.gdp_qk_heads;
                    let q_rows = hl * k;
                    let k_ranges: Vec<(usize, usize)> =
                        (0..u_cnt).map(|u| ((u * hqk + h0) * k, hl * k)).collect();
                    let v_ranges: Vec<(usize, usize)> =
                        (0..u_cnt).map(|u| ((u * cfg.gdp_v_heads + h0) * v, hl * v)).collect();
                    let beta_ranges: Vec<(usize, usize)> =
                        (0..u_cnt).map(|u| (u * cfg.gdp_v_heads + h0, hl)).collect();
                    let w_proj_all = gguf_qsc_stacked(
                        ctx,
                        g,
                        sc,
                        &[
                            (&format!("{pfx}.attn_q.weight"), vec![(h0 * k, q_rows)], cfg.dim),
                            (&format!("{pfx}.attn_k.weight"), k_ranges, cfg.dim),
                            (&format!("{pfx}.attn_v.weight"), v_ranges, cfg.dim),
                            (&format!("{pfx}.attn_gate.weight"), vec![(h0 * v, hl * v)], cfg.dim),
                            (&format!("{pfx}.ssm_alpha.weight"), vec![(h0, hl)], cfg.dim),
                            (&format!("{pfx}.ssm_beta.weight"), beta_ranges, cfg.dim),
                        ],
                    )?;

                    // Conv1D: slice local channels `[q | k (u-major) | v (u-major)] x kernel`.
                    let conv_full = gguf_deq_f32(
                        g,
                        &format!("{pfx}.ssm_conv1d.weight"),
                        cfg.gdp_conv_dim() * cfg.gdp_conv_kernel,
                    )?;
                    let kw = cfg.gdp_conv_kernel;
                    let q_dim_full = cfg.gdp_q_dim();
                    let k_tot_full = cfg.gdp_k_dim();
                    let mut conv_local: Vec<f32> = Vec::with_capacity((q_rows + 3 * hl * k + 3 * hl * v) * kw);
                    let push_chan = |dst: &mut Vec<f32>, ch0: usize, nch: usize| {
                        dst.extend_from_slice(&conv_full[ch0 * kw..(ch0 + nch) * kw]);
                    };
                    push_chan(&mut conv_local, h0 * k, q_rows);
                    for u in 0..u_cnt {
                        push_chan(&mut conv_local, q_dim_full + (u * hqk + h0) * k, hl * k);
                    }
                    for u in 0..u_cnt {
                        push_chan(&mut conv_local, q_dim_full + k_tot_full + (u * cfg.gdp_v_heads + h0) * v, hl * v);
                    }
                    let conv_w = upload_bf16_from_f32_slice(ctx, stream, &conv_local, &mut total)?;

                    // GGUF `ssm_a.weight` is pre-negated `-exp(A_log)` (F32) and `ssm_dt.bias` is F32.
                    let a_full = gguf_deq_f32(g, &format!("{pfx}.ssm_a.weight"), cfg.gdp_v_heads)?;
                    let a_log = upload_f32_slice(ctx, stream, &a_full[h0..h0 + hl], &mut total)?;
                    let dt_full = gguf_deq_f32(g, &format!("{pfx}.ssm_dt.bias"), cfg.gdp_v_heads)?;
                    let dt_bias = upload_f32_slice(ctx, stream, &dt_full[h0..h0 + hl], &mut total)?;
                    let on_full = gguf_deq_f32(g, &format!("{pfx}.ssm_norm.weight"), cfg.gdp_o_dim())?;
                    let o_norm_w = upload_bf16_from_f32_slice(
                        ctx,
                        stream,
                        &on_full[h0 * v..(h0 + hl) * v],
                        &mut total,
                    )?;
                    let wo = NemoLinear::Qsc(gguf_qsc_cols(
                        ctx,
                        g,
                        sc,
                        &format!("{pfx}.attn_output.weight"),
                        cfg.dim,
                        h0 * v,
                        hl * v,
                    )?);
                    NemoMixerGpu::Gdp(NemoGdpGpu {
                        w_proj_all,
                        conv_w,
                        a_log,
                        dt_bias,
                        o_norm_w,
                        wo,
                    })
                }
                NemoMixerKind::Dsa { .. } => {
                    NemoMixerGpu::Dsa(gguf_load_dsa(ctx, stream, g, sc, cfg, shard, &pfx, &mut total)?)
                }
            };

            let ffn = match spec.ffn {
                NemoFfnKind::None => NemoFfnGpu::None,
                NemoFfnKind::Dense => {
                    let norm_w = gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.ffn_norm.weight"), cfg.dim, &mut total)?;
                    let conn = gguf_wide_conn_block(ctx, stream, g, &pfx, "ffn", cfg.num_residuals, &mut total)?;
                    let local_h = shard.local_inter(cfg.hidden_dim);
                    let h_off = shard.rank * local_h;
                    let w1 = NemoLinear::Qsc(gguf_qsc_rows(
                        ctx,
                        g,
                        sc,
                        &format!("{pfx}.ffn_up.weight"),
                        &[(h_off, local_h)],
                        cfg.dim,
                    )?);
                    let w2 = NemoLinear::Qsc(gguf_qsc_cols(
                        ctx,
                        g,
                        sc,
                        &format!("{pfx}.ffn_down.weight"),
                        cfg.dim,
                        h_off,
                        local_h,
                    )?);
                    NemoFfnGpu::Dense {
                        norm_w,
                        conn,
                        mlp: NemoDenseFfnGpu { w1, w2 },
                    }
                }
                NemoFfnKind::LatentMoE => {
                    let norm_w = gguf_alloc_bf16(ctx, stream, g, &format!("{pfx}.ffn_norm.weight"), cfg.dim, &mut total)?;
                    let conn = gguf_wide_conn_block(ctx, stream, g, &pfx, "ffn", cfg.num_residuals, &mut total)?;
                    let has_pre_norm = cfg.moe_shortcut
                        && g.tensors
                            .iter()
                            .any(|t| t.name == format!("{pfx}.ffn_pre_exp_norm.weight"));
                    let moe = gguf_load_latent_moe(
                        ctx,
                        stream,
                        g,
                        sc,
                        cfg,
                        shard,
                        &pfx,
                        cfg.moe_shortcut,
                        has_pre_norm,
                        &mut total,
                    )?;
                    NemoFfnGpu::LatentMoE { norm_w, conn, moe }
                }
            };

            stream.synchronize()?;
            blocks.push(NemoBlockGpu {
                spec: spec.clone(),
                attn_norm_w,
                attn_conn,
                mixer,
                ffn,
            });
        }

        // Optional depth-3 MTP head (`blk.{n_trunk}.*`, inline or a sibling `mtp-*.gguf`).
        let n_trunk = n_trunk_blocks(cfg);
        let mtp_source: Option<(&gguf::Gguf, &sidecar::Sidecar)> = if !load_mtp || cfg.mtp_n_layers == 0 {
            None
        } else if sc.tensor(&format!("blk.{n_trunk}.nextn.eh_proj.weight")).is_some() {
            Some((g, sc))
        } else {
            mtp_opt.filter(|(_, msc)| msc.tensor(&format!("blk.{n_trunk}.nextn.eh_proj.weight")).is_some())
        };
        let mtp = if let Some((mg, msc)) = mtp_source {
            let pfx = format!("blk.{n_trunk}");
            let norm_e_w = gguf_alloc_bf16(ctx, stream, mg, &format!("{pfx}.nextn.enorm.weight"), cfg.dim, &mut total)?;
            let norm_h_w = gguf_alloc_bf16(ctx, stream, mg, &format!("{pfx}.nextn.hnorm.weight"), cfg.dim, &mut total)?;
            let mtp_linear = NemoLinear::Qsc(gguf_qsc_full(
                ctx,
                mg,
                msc,
                &format!("{pfx}.nextn.eh_proj.weight"),
            )?);
            let attn_norm_w = gguf_alloc_bf16(ctx, stream, mg, &format!("{pfx}.attn_norm.weight"), cfg.dim, &mut total)?;
            let dsa = gguf_load_dsa(ctx, stream, mg, msc, cfg, shard, &pfx, &mut total)?;
            let ffn_norm_w = gguf_alloc_bf16(ctx, stream, mg, &format!("{pfx}.ffn_norm.weight"), cfg.dim, &mut total)?;
            let has_pre_norm = mg
                .tensors
                .iter()
                .any(|t| t.name == format!("{pfx}.ffn_pre_exp_norm.weight"));
            let moe = gguf_load_latent_moe(ctx, stream, mg, msc, cfg, shard, &pfx, false, has_pre_norm, &mut total)?;
            let final_norm_w = gguf_alloc_bf16(
                ctx,
                stream,
                mg,
                &format!("{pfx}.nextn.shared_head_norm.weight"),
                cfg.dim,
                &mut total,
            )?;
            stream.synchronize()?;
            Some(NemoMtpGpu {
                norm_e_w,
                norm_h_w,
                mtp_linear,
                attn_norm_w,
                dsa,
                ffn_norm_w,
                moe,
                final_norm_w,
            })
        } else {
            None
        };

        stream.synchronize()?;
        Ok(Self {
            tok_embeddings,
            final_read_logit,
            final_norm_w,
            lm_head,
            blocks,
            mtp,
            total_vram_bytes: total,
            is_gguf: true,
        })
    }
}

/// Trunk block count (the MTP block sits after the trunk as `blk.{n_trunk}.*`).
fn n_trunk_blocks(cfg: &NemoChonkConfig) -> usize {
    cfg.blocks.iter().map(|b| b.block_idx + 1).max().unwrap_or(0)
}
