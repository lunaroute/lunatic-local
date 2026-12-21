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
use crate::params::NcBf16QscaleMxfp8Args;
use crate::runner::CudaOpts;
use crate::runtime::{Context as CudaContext, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::LinearWeight;
use anyhow::Result;
use std::path::Path;

pub struct NemoWideConnGpu {
    pub read_logit: DeviceBuffer,      // BF16 [3]
    pub write_logit: DeviceBuffer,     // BF16 [3]
    pub retention_logit: DeviceBuffer, // BF16 [3]
}

pub struct NemoGdpGpu {
    /// Stacked `[wq (q_dim), wk (k_dim), wv (v_dim), wo_gate (o_dim), w_decay (H), w_beta (3*H)] x dim` BF16.
    pub w_proj_all: LinearWeight,
    /// Stacked `[q_conv1d (q_dim), k_conv1d (k_dim), v_conv1d (v_dim)] x 4` BF16.
    pub conv_w: DeviceBuffer,
    pub a_log: DeviceBuffer,    // BF16 [H]
    pub dt_bias: DeviceBuffer,  // BF16 [H]
    pub o_norm_w: DeviceBuffer, // BF16 [o_dim]
    pub wo: LinearWeight,       // BF16 [dim, o_dim]
}

pub struct NemoDsaGpu {
    /// Stacked `[wq (n_heads * hd), wk (hd), wv (hd)] x dim` (`MXFP8` or `BF16`).
    pub wqkv: LinearWeight,
    pub wo: LinearWeight,
    pub q_input_norm_w: DeviceBuffer, // BF16 [dim]
    pub q_input_norm_b: DeviceBuffer, // BF16 [dim]
    pub indexer_wq_b: LinearWeight,   // MXFP8 [dsa_n_heads * dsa_hd, dim]
    /// Stacked `[indexer.wk (dsa_hd), indexer.weights_proj (dsa_n_heads)] x dim` BF16.
    pub indexer_wk_weights: LinearWeight,
    pub indexer_k_norm_w: DeviceBuffer, // BF16 [dsa_hd]
    pub indexer_k_norm_b: DeviceBuffer, // BF16 [dsa_hd]
}

pub enum NemoMixerGpu {
    Gdp(NemoGdpGpu),
    Dsa(NemoDsaGpu),
}

pub struct NemoDenseFfnGpu {
    pub w1: LinearWeight, // MXFP8 [hidden_dim, dim]
    pub w2: LinearWeight, // MXFP8 [dim, hidden_dim]
}

pub struct NemoLatentMoEGpu {
    pub shortcut_read_logit: Option<DeviceBuffer>, // BF16 [3] (None on MTP)
    pub shortcut_pre_norm_w: DeviceBuffer,         // BF16 [dim]
    /// Stacked `[gate (E), routed_expert_down_proj (latent_dim)] x dim` BF16 (`[512 + 768, 3072]`).
    pub gate_and_down: LinearWeight,
    pub router_biases: DeviceBuffer,               // F32 [E]
    pub experts_w1: DeviceBuffer,                  // U8 [E, moe_hidden, latent_dim / 2]
    pub experts_w1_scale: DeviceBuffer,            // U8 [E, moe_hidden, latent_dim / 32]
    pub experts_w2: DeviceBuffer,                  // U8 [E, latent_dim, moe_hidden / 2]
    pub experts_w2_scale: DeviceBuffer,            // U8 [E, latent_dim, moe_hidden / 32]
    pub routed_expert_norm_w: DeviceBuffer,        // BF16 [latent_dim]
    pub routed_expert_up_proj: LinearWeight,       // BF16 [dim, latent_dim]
    pub shared_w1: LinearWeight,                   // MXFP8 [moe_hidden * n_shared, dim]
    pub shared_w2: LinearWeight,                   // MXFP8 [dim, moe_hidden * n_shared]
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
    pub mtp_linear: LinearWeight, // MXFP8 [dim, 2 * dim]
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
    pub lm_head: LinearWeight,            // BF16 [vocab_size, dim]
    pub blocks: Vec<NemoBlockGpu>,
    pub mtp: Option<NemoMtpGpu>,
    pub total_vram_bytes: usize,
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
) -> Result<LinearWeight> {
    let w_name = format!("{prefix}.weight");
    let qs_name = format!("{prefix}.qscale_weight");
    let w_bytes = st.get(&w_name, Dtype::Bf16, &[rows, cols])?;
    if st.has(&qs_name) {
        let qs_bytes = st.get(&qs_name, Dtype::F32, &[rows, cols / 32])?;
        if cols.is_multiple_of(32) && rows > 0 {
            let c_buf = DeviceBuffer::alloc(ctx, rows * cols)?;
            let s_buf = DeviceBuffer::alloc(ctx, rows * (cols / 32))?;
            *total += c_buf.len() + s_buf.len();
            gpu_quantize_bf16_qscale_into(
                ctx,
                stream,
                kernels,
                w_bytes,
                qs_bytes,
                rows,
                cols,
                c_buf.ptr(),
                s_buf.ptr(),
            )?;
            Ok(LinearWeight::Mxfp8 {
                codes: c_buf,
                scales: s_buf,
            })
        } else {
            let (codes, scales) = quantize_bf16_qscale_to_mxfp8_cpu(w_bytes, qs_bytes, rows, cols)?;
            let c_buf = alloc_from_slice(ctx, stream, &codes, total)?;
            let s_buf = alloc_from_slice(ctx, stream, &scales, total)?;
            stream.synchronize()?;
            Ok(LinearWeight::Mxfp8 {
                codes: c_buf,
                scales: s_buf,
            })
        }
    } else if auto_quant_mxfp8 && cols.is_multiple_of(32) {
        let tmp = DeviceBuffer::alloc(ctx, w_bytes.len().max(16))?;
        tmp.write_async(0, w_bytes, stream)?;
        let lw = LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, rows, cols)?;
        *total += rows * cols + rows * (cols / 32);
        Ok(lw)
    } else {
        Ok(LinearWeight::Bf16(alloc_from_slice(ctx, stream, w_bytes, total)?))
    }
}

fn load_stacked_linear_maybe_mxfp8(
    ctx: &CudaContext,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    parts: &[(&str, usize)],
    cols: usize,
    total: &mut usize,
) -> Result<LinearWeight> {
    let all_have_qscale = parts.iter().all(|(p, _)| st.has(&format!("{p}.qscale_weight")));
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if all_have_qscale {
        let c_buf = DeviceBuffer::alloc(ctx, total_rows * cols)?;
        let s_buf = DeviceBuffer::alloc(ctx, total_rows * (cols / 32))?;
        *total += c_buf.len() + s_buf.len();
        let mut r_off = 0usize;
        for &(pfx, rows) in parts {
            let w_bytes = st.get(&format!("{pfx}.weight"), Dtype::Bf16, &[rows, cols])?;
            let qs_bytes = st.get(&format!("{pfx}.qscale_weight"), Dtype::F32, &[rows, cols / 32])?;
            if cols.is_multiple_of(32) && rows > 0 {
                gpu_quantize_bf16_qscale_into(
                    ctx,
                    stream,
                    kernels,
                    w_bytes,
                    qs_bytes,
                    rows,
                    cols,
                    c_buf.ptr() + (r_off * cols) as u64,
                    s_buf.ptr() + (r_off * (cols / 32)) as u64,
                )?;
            } else {
                let (codes, scales) = quantize_bf16_qscale_to_mxfp8_cpu(w_bytes, qs_bytes, rows, cols)?;
                c_buf.write_async(r_off * cols, &codes, stream)?;
                s_buf.write_async(r_off * (cols / 32), &scales, stream)?;
                stream.synchronize()?;
            }
            r_off += rows;
        }
        Ok(LinearWeight::Mxfp8 {
            codes: c_buf,
            scales: s_buf,
        })
    } else {
        let mut slices = Vec::with_capacity(parts.len());
        for &(pfx, rows) in parts {
            slices.push(st.get(&format!("{pfx}.weight"), Dtype::Bf16, &[rows, cols])?);
        }
        Ok(LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &slices, total)?))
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
    total: &mut usize,
) -> Result<NemoDsaGpu> {
    let wq_p = format!("{pfx}.attention.wq");
    let wk_p = format!("{pfx}.attention.wk");
    let wv_p = format!("{pfx}.attention.wv");
    let wqkv = load_stacked_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &[
            (&wq_p, cfg.n_heads * cfg.head_dim),
            (&wk_p, cfg.n_kv_heads * cfg.head_dim),
            (&wv_p, cfg.n_kv_heads * cfg.head_dim),
        ],
        cfg.dim,
        total,
    )?;
    let wo = load_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.attention.wo"),
        cfg.dim,
        cfg.n_heads * cfg.head_dim,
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
    let indexer_wk_weights = LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &[iwk, iwp], total)?);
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
    let gate_and_down = LinearWeight::Bf16(alloc_stacked_slices(ctx, stream, &[gate_b, down_b], total)?);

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
    let w1_one = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2);
    let w1s_one = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 32);
    let w2_one = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2);
    let w2s_one = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 32);

    let experts_w1 = DeviceBuffer::alloc(ctx, e_cnt * w1_one)?;
    let experts_w1_scale = DeviceBuffer::alloc(ctx, e_cnt * w1s_one)?;
    let experts_w2 = DeviceBuffer::alloc(ctx, e_cnt * w2_one)?;
    let experts_w2_scale = DeviceBuffer::alloc(ctx, e_cnt * w2s_one)?;
    *total += experts_w1.len() + experts_w1_scale.len() + experts_w2.len() + experts_w2_scale.len();

    for e in 0..e_cnt {
        let b_w1 = st.get(
            &format!("{pfx}.experts.{e}.w1.weight"),
            Dtype::U8,
            &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 2],
        )?;
        let b_w1s = st.get(
            &format!("{pfx}.experts.{e}.w1.weight_scale"),
            Dtype::U8,
            &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 32],
        )?;
        let b_w2 = st.get(
            &format!("{pfx}.experts.{e}.w2.weight"),
            Dtype::U8,
            &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 2],
        )?;
        let b_w2s = st.get(
            &format!("{pfx}.experts.{e}.w2.weight_scale"),
            Dtype::U8,
            &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 32],
        )?;
        experts_w1.write_async(e * w1_one, b_w1, stream)?;
        experts_w1_scale.write_async(e * w1s_one, b_w1s, stream)?;
        experts_w2.write_async(e * w2_one, b_w2, stream)?;
        experts_w2_scale.write_async(e * w2s_one, b_w2s, stream)?;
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
    let shared_w1 = load_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.shared_experts.w1"),
        sh_hid,
        cfg.dim,
        opts.fp8_dense_in,
        total,
    )?;
    let shared_w2 = load_linear_maybe_mxfp8(
        ctx,
        stream,
        kernels,
        st,
        &format!("{pfx}.shared_experts.w2"),
        cfg.dim,
        sh_hid,
        opts.fp8_dense_in,
        total,
    )?;

    Ok(NemoLatentMoEGpu {
        shortcut_read_logit,
        shortcut_pre_norm_w,
        gate_and_down,
        router_biases,
        experts_w1,
        experts_w1_scale,
        experts_w2,
        experts_w2_scale,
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
        let lm_head = if cfg.tied_embeddings {
            if opts.fp8_unembed && cfg.dim.is_multiple_of(32) {
                let tmp = DeviceBuffer::alloc(ctx, emb_bytes.len().max(16))?;
                tmp.write_async(0, emb_bytes, stream)?;
                total += cfg.vocab_size * (cfg.dim + cfg.dim / 32);
                LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, cfg.vocab_size, cfg.dim)?
            } else {
                LinearWeight::Bf16(alloc_from_slice(ctx, stream, emb_bytes, &mut total)?)
            }
        } else {
            load_linear_maybe_mxfp8(
                ctx,
                stream,
                kernels,
                &st,
                "output",
                cfg.vocab_size,
                cfg.dim,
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
                    let wq = st.get(&format!("{mpfx}.attention.wq.weight"), Dtype::Bf16, &[cfg.gdp_q_dim(), cfg.dim])?;
                    let wk = st.get(&format!("{mpfx}.attention.wk.weight"), Dtype::Bf16, &[cfg.gdp_k_dim(), cfg.dim])?;
                    let wv = st.get(&format!("{mpfx}.attention.wv.weight"), Dtype::Bf16, &[cfg.gdp_v_dim(), cfg.dim])?;
                    let wg = st.get(&format!("{mpfx}.attention.wo_gate.weight"), Dtype::Bf16, &[cfg.gdp_o_dim(), cfg.dim])?;
                    let wd = st.get(&format!("{mpfx}.attention.w_decay.weight"), Dtype::Bf16, &[cfg.gdp_v_heads, cfg.dim])?;
                    let wb = st.get(
                        &format!("{mpfx}.attention.w_beta.weight"),
                        Dtype::Bf16,
                        &[cfg.gdp_v_heads * cfg.gdp_num_householder, cfg.dim],
                    )?;
                    let proj_rows = cfg.gdp_q_dim()
                        + cfg.gdp_k_dim()
                        + cfg.gdp_v_dim()
                        + cfg.gdp_o_dim()
                        + cfg.gdp_v_heads
                        + cfg.gdp_v_heads * cfg.gdp_num_householder;
                    let w_proj_all = if opts.fp8_dense_in && cfg.dim.is_multiple_of(32) {
                        let mut dummy_tot = 0usize;
                        let tmp = alloc_stacked_slices(ctx, stream, &[wq, wk, wv, wg, wd, wb], &mut dummy_tot)?;
                        total += proj_rows * (cfg.dim + cfg.dim / 32);
                        LinearWeight::quantize_mxfp8_from_bf16(ctx, stream, kernels, tmp, proj_rows, cfg.dim)?
                    } else {
                        LinearWeight::Bf16(alloc_stacked_slices(
                            ctx,
                            stream,
                            &[wq, wk, wv, wg, wd, wb],
                            &mut total,
                        )?)
                    };
                    let qc = get_conv1d_slice(&st, &format!("{mpfx}.attention.q_conv1d.weight"), cfg.gdp_q_dim(), cfg.gdp_conv_kernel)?;
                    let kc = get_conv1d_slice(&st, &format!("{mpfx}.attention.k_conv1d.weight"), cfg.gdp_k_dim(), cfg.gdp_conv_kernel)?;
                    let vc = get_conv1d_slice(&st, &format!("{mpfx}.attention.v_conv1d.weight"), cfg.gdp_v_dim(), cfg.gdp_conv_kernel)?;
                    let conv_w = alloc_stacked_slices(ctx, stream, &[qc, kc, vc], &mut total)?;
                    let a_log = alloc_from_slice(
                        ctx,
                        stream,
                        st.get(&format!("{mpfx}.attention.decay.A_log"), Dtype::Bf16, &[cfg.gdp_v_heads])?,
                        &mut total,
                    )?;
                    let dt_bias = alloc_from_slice(
                        ctx,
                        stream,
                        st.get(&format!("{mpfx}.attention.decay.dt_bias"), Dtype::Bf16, &[cfg.gdp_v_heads])?,
                        &mut total,
                    )?;
                    let o_norm_w = alloc_from_slice(
                        ctx,
                        stream,
                        st.get(&format!("{mpfx}.attention.o_norm.weight"), Dtype::Bf16, &[cfg.gdp_o_dim()])?,
                        &mut total,
                    )?;
                    let wo = load_linear_maybe_mxfp8(
                        ctx,
                        stream,
                        kernels,
                        &st,
                        &format!("{mpfx}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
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
                    NemoMixerGpu::Dsa(load_dsa(ctx, stream, kernels, &st, &mpfx, cfg, opts, &mut total)?)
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
                        let w1 = load_linear_maybe_mxfp8(
                            ctx,
                            stream,
                            kernels,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w1"),
                            cfg.hidden_dim,
                            cfg.dim,
                            opts.fp8_dense_in,
                            &mut total,
                        )?;
                        let w2 = load_linear_maybe_mxfp8(
                            ctx,
                            stream,
                            kernels,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w2"),
                            cfg.dim,
                            cfg.hidden_dim,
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
                        moe: load_latent_moe(ctx, stream, kernels, &st, &fpfx, cfg, opts, true, &mut total)?,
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
            let dsa = load_dsa(ctx, stream, kernels, &st, "mtp_layers.0", cfg, opts, &mut total)?;
            let ffn_norm_w = alloc_from_slice(
                ctx,
                stream,
                st.get("mtp_layers.0.ffn_norm.weight", Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let moe = load_latent_moe(ctx, stream, kernels, &st, "mtp_layers.0", cfg, opts, false, &mut total)?;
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
        Ok(Self {
            tok_embeddings,
            final_read_logit,
            final_norm_w,
            lm_head,
            blocks,
            mtp,
            total_vram_bytes: total,
        })
    }
}
