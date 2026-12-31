//! Apple Silicon Metal & Linux Vulkan forward-pass engine for Perplexity `pplx-decider-v4`
//! (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B).
//!
//! Architecture:
//! - Quantized `.qsc` sidecar dense matmuls via `qwen4_mm` (all 24 formats, Metal 4 NAX / Vulkan WMMA / XMX)
//! - Causal Gated DeltaNet (`PF_OP_GDN_CONV_SILU`, `Q4_OP_GDN_QK_NORM_GB`, `qwen4_gdn_chunk`,
//!   `PF_OP_GDN_NORM_GATE_F16`) reusing ONE transient `(gdn_state, gdn_conv)` scratch pair across all layers
//! - Non-causal bidirectional output-gated full attention (`ND_OP_Q35_Q_NORM_MROPE_F16`,
//!   `ND_OP_Q35_KV_NORM_MROPE_F16`, `nemotron_decision_attn` at `HD = 256`, `ND_OP_Q35_ATTN_GATE_F16`)
//! - Zero persistent KV or recurrent cache; host-side F32 readout projection at `<|fim_suffix|>` markers.

use crate::flint::read_weight_scale_scalar;
use crate::pplx_decider::{PackedPplxBatch, PplxDeciderConfig};
use crate::qwen35::Qwen35Ffn;
use anyhow::{bail, Context, Result};
use gguf::Gguf;
use half::f16;
use kernels::nemotron_decision::{
    attn_br_for_hd, nd_op_push, pipe_nd_attn, pipe_nd_op, PcNdAttn, ND_OP_GATHER_NORM_F16,
    ND_OP_Q35_ATTN_GATE_F16, ND_OP_Q35_KV_NORM_MROPE_F16, ND_OP_Q35_Q_NORM_MROPE_F16,
    ND_OP_RES_ADD_RMSNORM_F16, ND_OP_RMSNORM_F16, ND_OP_SWIGLU_F16,
};
use kernels::qwen4::{
    canonical_mm_fmt, pipe_q4_gdn_chunk_opt, pipe_q4_mm_acc, pipe_q4_op, pipe_q4_pf_op,
    q4_op_push, PcQ4GdnChunk, PcQ4Mm, PF_OP_GDN_CONV_SILU, PF_OP_GDN_NORM_GATE_F16,
    Q4_GDN_CHUNK_GY, Q4_OP_GDN_QK_NORM_GB,
};
use kernels::tables_u32;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe};

const MAX_SEGS: usize = 512;

fn alloc_bytes(bufs: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4).next_multiple_of(4))?;
    bufs.push(b);
    Ok(bufs.len() - 1)
}

fn alloc_f32(bufs: &mut Vec<Buf>, gpu: &Gpu, len: usize) -> Result<usize> {
    alloc_bytes(bufs, gpu, (len.max(1) * 4) as u64)
}

fn alloc_u32(bufs: &mut Vec<Buf>, gpu: &Gpu, len: usize) -> Result<usize> {
    alloc_bytes(bufs, gpu, (len.max(1) * 4) as u64)
}

fn upload_f32(bufs: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let idx = alloc_f32(bufs, gpu, data.len())?;
    if !data.is_empty() {
        gpu.write_buf(&bufs[idx], bytemuck::cast_slice(data))?;
    }
    Ok(idx)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let ty = t.ty.with_context(|| format!("unknown ggml type for {name}"))?;
    let canon = Canonical::from_ggml(ty).with_context(|| format!("unmapped type {ty:?} for {name}"))?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn upload_sidecar_tensor(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<(usize, usize, Canonical, Vec<u64>)> {
    let e = sc
        .tensor(name)
        .with_context(|| format!("missing sidecar tensor {name}"))?;
    let cb = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
    keep.push(cb);
    let ci = keep.len() - 1;
    let pi = if e.params_len > 0 {
        let pb = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
        keep.push(pb);
        keep.len() - 1
    } else {
        i_dummy
    };
    sc.advise_dontneed(e);
    Ok((ci, pi, e.canonical, e.dims.clone()))
}

struct DenseW {
    ci: usize,
    pi: usize,
    i_ws: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl DenseW {
    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
    ) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        Ok(Self { ci, pi, i_ws, canon, k, rows })
    }

    /// Concatenate `[e, nv] ssm_beta` + `[e, nv] ssm_alpha` -> `[e, 2*nv]` F16 into one `DenseW`.
    fn upload_concat_ba_f16(
        gpu: &Gpu,
        g: &Gguf,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        beta_name: &str,
        alpha_name: &str,
        e: u32,
        nv: u32,
    ) -> Result<Self> {
        let read_rows = |name: &str| -> Result<Vec<f32>> {
            let t = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing tensor {name}"))?;
            let ty = t.ty.with_context(|| format!("unknown type for {name}"))?;
            let canon = Canonical::from_ggml(ty).with_context(|| format!("unmapped type {ty:?}"))?;
            let k = e as usize;
            let r = nv as usize;
            let rb = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
            let raw = g.tensor_bytes(name)?;
            let scale = read_weight_scale_scalar(g, name)?;
            let mut out = vec![0.0f32; r * k];
            for row in 0..r {
                dequant_row(canon, &raw[row * rb..(row + 1) * rb], &mut out[row * k..(row + 1) * k]);
            }
            if (scale - 1.0).abs() > f32::EPSILON {
                for v in &mut out {
                    *v *= scale;
                }
            }
            Ok(out)
        };
        let beta = read_rows(beta_name)?;
        let alpha = read_rows(alpha_name)?;
        let mut f16_bits = Vec::with_capacity(beta.len() + alpha.len());
        for &v in beta.iter().chain(alpha.iter()) {
            f16_bits.push(f16::from_f32(v).to_bits());
        }
        let bytes = bytemuck::cast_slice(&f16_bits);
        let ci = alloc_bytes(keep, gpu, bytes.len() as u64)?;
        gpu.write_buf(&keep[ci], bytes)?;
        let i_ws = upload_f32(keep, gpu, &[1.0])?;
        Ok(Self {
            ci,
            pi: i_dummy,
            i_ws,
            canon: Canonical::F16,
            k: e,
            rows: 2 * nv,
        })
    }

    fn pipe(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        i_tab: usize,
        i_dummy: usize,
        pipes: &mut Vec<Pipe>,
        x_buf: &Buf,
        y_buf: &Buf,
        out_f16: bool,
    ) -> Result<(usize, u32, u32)> {
        let fmt = canonical_mm_fmt(self.canon);
        let aux = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else {
            &keep[i_tab]
        };
        let dummy = &keep[i_dummy];
        // Lock a single consistent (64x64) tile across batch sizes for exact invariance.
        let (bm, bn) = (64u32, 64u32);
        let om = if out_f16 { 1 } else { 0 };
        let p = pipe_q4_mm_acc(
            gpu, fmt, true, om, bm, bn, false, &keep[self.ci], &keep[self.pi], x_buf, y_buf,
            aux, dummy,
        )?;
        pipes.push(p);
        Ok((pipes.len() - 1, bm, bn))
    }
}

enum MixerW {
    Gdn {
        w_qkv: DenseW,
        w_gate: Option<DenseW>,
        w_ba: DenseW,
        i_ssm_conv: usize,
        i_ssm_dt: usize,
        i_ssm_a: usize,
        i_ssm_norm: usize,
        w_out: DenseW,
    },
    Attn {
        w_q: DenseW,
        w_k: DenseW,
        w_v: DenseW,
        i_q_norm: usize,
        i_k_norm: usize,
        w_out: DenseW,
    },
}

struct LayerW {
    i_attn_norm: usize,
    i_post_norm: usize,
    mixer: MixerW,
    w_gate: DenseW,
    w_up: DenseW,
    w_down: DenseW,
}

enum LayerPipes {
    Gdn {
        p_an: usize,
        p_qkv: (usize, u32, u32),
        p_z: Option<(usize, u32, u32)>,
        p_ba: (usize, u32, u32),
        p_conv_ctx: usize,
        p_conv_seg: usize,
        p_gb: usize,
        p_gdn_ctx: usize,
        p_gdn_seg: usize,
        p_ng: usize,
        p_out: (usize, u32, u32),
        p_pn: usize,
        p_ff_g: (usize, u32, u32),
        p_ff_u: (usize, u32, u32),
        p_ff_d: (usize, u32, u32),
    },
    Attn {
        p_an: usize,
        p_q: (usize, u32, u32),
        p_k: (usize, u32, u32),
        p_v: (usize, u32, u32),
        p_q_prep: usize,
        p_kv_prep: usize,
        p_attn: usize,
        p_agate: usize,
        p_out: (usize, u32, u32),
        p_pn: usize,
        p_ff_g: (usize, u32, u32),
        p_ff_u: (usize, u32, u32),
        p_ff_d: (usize, u32, u32),
    },
}

#[allow(dead_code)]
struct Workspace {
    cap_n: usize,
    cap_q: usize,
    bufs: Vec<Buf>,
    i_h: usize,
    i_xn_f16: usize,
    i_sub: usize,
    // GDN scratch
    i_qkv_f16: usize,
    i_qkv_silu_f16: usize,
    i_z_f16: usize,
    i_ba: usize,
    i_gb: usize,
    i_gdn_state: usize,
    i_gdn_conv: usize,
    i_gdn_out: usize,
    i_gdn_norm_f16: usize,
    i_fr_ctx: usize,
    i_fr_seg: usize,
    // Full-attention scratch
    i_q_full: usize,
    i_k_in: usize,
    i_v_in: usize,
    i_q_f16: usize,
    i_gate_f16: usize,
    i_k_f16: usize,
    i_v_f16: usize,
    i_attn_f16: usize,
    i_attn_gated_f16: usize,
    i_mrope_pos: usize,
    i_seg_table: usize,
    // MLP scratch
    i_ff_gate: usize,
    i_ff_up: usize,
    i_ff_mid_f16: usize,
    // Output gather scratch
    i_readout_pos: usize,
    i_out_f16: usize,
    i_out_f32: usize,
    // Pipelines bound to these workspace buffers
    pipes: Vec<Pipe>,
    layers: Vec<LayerPipes>,
    p_swiglu: usize,
    p_final_add: usize,
    p_gather_norm: usize,
}

pub struct PplxDeciderGpu {
    pub cfg: PplxDeciderConfig,
    pub max_ctx: usize,
    keep: Vec<Buf>,
    i_dummy: usize,
    i_tab: usize,
    i_out_norm: usize,
    layers: Vec<LayerW>,
    ws: Option<Workspace>,
    te_canon: Canonical,
    te_row_bytes: usize,
    te_vocab: usize,
}

impl PplxDeciderGpu {
    pub fn new(
        g: &Gguf,
        cfg: &PplxDeciderConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        max_ctx: usize,
    ) -> Result<Self> {
        let q = &cfg.qwen35;
        let e = q.n_embd;
        let nv = q.dt_rank;
        if q.d_state != 128 {
            bail!("PplxDeciderGpu requires d_state == 128 (got {})", q.d_state);
        }
        if q.conv_kernel != 4 {
            bail!("PplxDeciderGpu requires conv_kernel == 4 (got {})", q.conv_kernel);
        }
        if q.head_dim == 0 || q.head_dim > 256 || q.head_dim % 16 != 0 {
            bail!("PplxDeciderGpu requires head_dim in 16..=256 multiple of 16 (got {})", q.head_dim);
        }

        let te = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let te_ty = te.ty.context("unsupported token_embd.weight type")?;
        let te_canon = Canonical::from_ggml(te_ty).context("unmapped token_embd type")?;
        let te_row_bytes = (e as usize / te_canon.block_elems() as usize) * te_canon.block_bytes() as usize;
        let te_vocab = te.dims.get(1).copied().unwrap_or(0) as usize;

        let mut keep: Vec<Buf> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 64)?;
        let tab = tables_u32();
        let i_tab = alloc_u32(&mut keep, gpu, tab.len())?;
        gpu.write_buf(&keep[i_tab], bytemuck::cast_slice(&tab))?;

        let out_norm = dequant_gguf_f32(g, "output_norm.weight")?;
        let i_out_norm = upload_f32(&mut keep, gpu, &out_norm)?;

        let mut layers = Vec::with_capacity(q.n_layer() as usize);
        for il in 0..q.n_layer() as usize {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let i_post_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let mixer = if q.is_recr[il] {
                let (w_qkv, w_gate) = if sc.tensor(&pfx("attn_qkv_gate.weight")).is_some() {
                    (DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_qkv_gate.weight"))?, None)
                } else {
                    (
                        DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_qkv.weight"))?,
                        Some(DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_gate.weight"))?),
                    )
                };
                let w_ba = if sc.tensor(&pfx("ssm_beta_alpha.weight")).is_some() {
                    DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ssm_beta_alpha.weight"))?
                } else {
                    DenseW::upload_concat_ba_f16(
                        gpu, g, &mut keep, i_dummy, &pfx("ssm_beta.weight"), &pfx("ssm_alpha.weight"), e, nv,
                    )?
                };
                let i_ssm_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?;
                let i_ssm_dt = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?)?;
                let i_ssm_a = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_a"))?)?;
                let i_ssm_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ssm_out.weight"))?;
                MixerW::Gdn { w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out }
            } else {
                let w_q = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_q.weight"))?;
                let w_k = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_k.weight"))?;
                let w_v = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_v.weight"))?;
                let i_q_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?)?;
                let i_k_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_output.weight"))?;
                MixerW::Attn { w_q, w_k, w_v, i_q_norm, i_k_norm, w_out }
            };
            let w_gate = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_gate.weight"))?;
            let w_up = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_up.weight"))?;
            let w_down = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_down.weight"))?;
            layers.push(LayerW { i_attn_norm, i_post_norm, mixer, w_gate, w_up, w_down });
        }

        Ok(Self {
            cfg: cfg.clone(),
            max_ctx: max_ctx.max(1),
            keep,
            i_dummy,
            i_tab,
            i_out_norm,
            layers,
            ws: None,
            te_canon,
            te_row_bytes,
            te_vocab,
        })
    }

    pub fn backend_summary(&self) -> &'static str {
        if cfg!(target_os = "macos") {
            "metal (pplx-decider-v4)"
        } else {
            "vulkan (pplx-decider-v4)"
        }
    }

    /// Look up F32 embeddings `[ids.len() * n_embd]` from `token_embd.weight`.
    pub fn embed_tokens(&self, g: &Gguf, ids: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.qwen35.n_embd as usize;
        let raw = g.tensor_bytes("token_embd.weight")?;
        let mut out = vec![0.0f32; ids.len() * e];
        for (i, &id) in ids.iter().enumerate() {
            let tid = id as usize;
            if tid >= self.te_vocab {
                bail!("token id {tid} out of range (vocab={})", self.te_vocab);
            }
            let off = tid * self.te_row_bytes;
            dequant_row(
                self.te_canon,
                &raw[off..off + self.te_row_bytes],
                &mut out[i * e..(i + 1) * e],
            );
        }
        Ok(out)
    }

    fn ensure_workspace(&mut self, gpu: &Gpu, need_n: usize, need_q: usize) -> Result<()> {
        let cap_n = need_n.max(64).next_multiple_of(64);
        let cap_q = need_q.max(16).next_multiple_of(16);
        if let Some(ws) = &self.ws {
            if ws.cap_n >= cap_n && ws.cap_q >= cap_q {
                return Ok(());
            }
        }
        let q = &self.cfg.qwen35;
        let e = q.n_embd as usize;
        let n_ff = match q.ffn {
            Qwen35Ffn::Dense { n_ff } => n_ff as usize,
            _ => bail!("pplx-decider-v4 requires dense FFN"),
        };
        let nh = q.head_count as usize;
        let nkv = q.head_count_kv as usize;
        let hd = q.head_dim as usize;
        let ds = q.d_state as usize;
        let nv = q.dt_rank as usize;
        let vd = q.d_inner as usize;
        let cd = q.conv_dim() as usize;

        let mut bufs = Vec::new();
        let i_h = alloc_f32(&mut bufs, gpu, cap_n * e)?;
        let i_xn_f16 = alloc_u32(&mut bufs, gpu, cap_n * (e / 2))?;
        let i_sub = alloc_f32(&mut bufs, gpu, cap_n * e)?;

        let i_qkv_f16 = alloc_u32(&mut bufs, gpu, cap_n * ((cd + vd) / 2))?;
        let i_qkv_silu_f16 = alloc_u32(&mut bufs, gpu, cap_n * (cd / 2))?;
        let i_z_f16 = alloc_u32(&mut bufs, gpu, cap_n * (vd / 2))?;
        let i_ba = alloc_f32(&mut bufs, gpu, cap_n * 2 * nv)?;
        let i_gb = alloc_f32(&mut bufs, gpu, cap_n * 2 * nv)?;
        // Only ONE layer's worth of transient GDN state/conv scratch (reused layer by layer).
        let i_gdn_state = alloc_f32(&mut bufs, gpu, nv * ds * ds)?;
        let i_gdn_conv = alloc_f32(&mut bufs, gpu, 3 * cd)?;
        let i_gdn_out = alloc_f32(&mut bufs, gpu, cap_n * vd)?;
        let i_gdn_norm_f16 = alloc_u32(&mut bufs, gpu, cap_n * (vd / 2))?;
        let i_fr_ctx = alloc_u32(&mut bufs, gpu, 16)?;
        let i_fr_seg = alloc_u32(&mut bufs, gpu, 8 + MAX_SEGS * 4)?;

        let i_q_full = alloc_f32(&mut bufs, gpu, cap_n * nh * 2 * hd)?;
        let i_k_in = alloc_f32(&mut bufs, gpu, cap_n * nkv * hd)?;
        let i_v_in = alloc_f32(&mut bufs, gpu, cap_n * nkv * hd)?;
        let i_q_f16 = alloc_u32(&mut bufs, gpu, cap_n * nh * (hd / 2))?;
        let i_gate_f16 = alloc_u32(&mut bufs, gpu, cap_n * nh * (hd / 2))?;
        let i_k_f16 = alloc_u32(&mut bufs, gpu, cap_n * nkv * (hd / 2))?;
        let i_v_f16 = alloc_u32(&mut bufs, gpu, cap_n * nkv * (hd / 2))?;
        let i_attn_f16 = alloc_u32(&mut bufs, gpu, cap_n * nh * (hd / 2))?;
        let i_attn_gated_f16 = alloc_u32(&mut bufs, gpu, cap_n * nh * (hd / 2))?;
        let i_mrope_pos = alloc_u32(&mut bufs, gpu, cap_n * 3)?;
        let i_seg_table = alloc_u32(&mut bufs, gpu, MAX_SEGS * 8)?;

        let i_ff_gate = alloc_f32(&mut bufs, gpu, cap_n * n_ff)?;
        let i_ff_up = alloc_f32(&mut bufs, gpu, cap_n * n_ff)?;
        let i_ff_mid_f16 = alloc_u32(&mut bufs, gpu, cap_n * (n_ff / 2))?;

        let i_readout_pos = alloc_u32(&mut bufs, gpu, cap_q)?;
        let i_out_f16 = alloc_u32(&mut bufs, gpu, cap_q * (e / 2))?;
        let i_out_f32 = alloc_f32(&mut bufs, gpu, cap_q * e)?;

        let dummy = &self.keep[self.i_dummy];
        let mut pipes = Vec::new();
        let mut layer_pipes = Vec::with_capacity(self.layers.len());

        for (il, lw) in self.layers.iter().enumerate() {
            let p_an = if il == 0 {
                let p = pipe_nd_op(
                    gpu, ND_OP_RMSNORM_F16, &bufs[i_h], &self.keep[lw.i_attn_norm], &bufs[i_xn_f16],
                    dummy, dummy, dummy, dummy, dummy,
                )?;
                pipes.push(p);
                pipes.len() - 1
            } else {
                let p = pipe_nd_op(
                    gpu, ND_OP_RES_ADD_RMSNORM_F16, &bufs[i_h], &bufs[i_sub], &self.keep[lw.i_attn_norm],
                    &bufs[i_xn_f16], dummy, dummy, dummy, dummy,
                )?;
                pipes.push(p);
                pipes.len() - 1
            };

            let p_pn = {
                let p = pipe_nd_op(
                    gpu, ND_OP_RES_ADD_RMSNORM_F16, &bufs[i_h], &bufs[i_sub], &self.keep[lw.i_post_norm],
                    &bufs[i_xn_f16], dummy, dummy, dummy, dummy,
                )?;
                pipes.push(p);
                pipes.len() - 1
            };
            let p_ff_g = lw.w_gate.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_ff_gate], false)?;
            let p_ff_u = lw.w_up.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_ff_up], false)?;
            let p_ff_d = lw.w_down.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_ff_mid_f16], &bufs[i_sub], false)?;

            match &lw.mixer {
                MixerW::Gdn { w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                    let p_qkv = w_qkv.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_qkv_f16], true)?;
                    let p_z = match w_gate {
                        Some(wg) => Some(wg.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_z_f16], true)?),
                        None => None,
                    };
                    let p_ba = w_ba.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_ba], false)?;

                    let p = pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_qkv_f16], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_qkv_silu_f16], dummy, &bufs[i_fr_ctx])?;
                    pipes.push(p);
                    let p_conv_ctx = pipes.len() - 1;

                    let p = pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_qkv_f16], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_qkv_silu_f16], dummy, &bufs[i_fr_seg])?;
                    pipes.push(p);
                    let p_conv_seg = pipes.len() - 1;

                    let p = pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, 1, &bufs[i_qkv_silu_f16], &bufs[i_ba], &self.keep[*i_ssm_dt], &self.keep[*i_ssm_a], &bufs[i_gb], dummy)?;
                    pipes.push(p);
                    let p_gb = pipes.len() - 1;

                    let p = pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_qkv_silu_f16], &bufs[i_gb], &bufs[i_gdn_state], &bufs[i_gdn_out], &bufs[i_fr_ctx])?;
                    pipes.push(p);
                    let p_gdn_ctx = pipes.len() - 1;

                    let p = pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_qkv_silu_f16], &bufs[i_gb], &bufs[i_gdn_state], &bufs[i_gdn_out], &bufs[i_fr_seg])?;
                    pipes.push(p);
                    let p_gdn_seg = pipes.len() - 1;

                    let z_buf = if w_gate.is_some() { &bufs[i_z_f16] } else { &bufs[i_qkv_f16] };
                    let p = pipe_q4_pf_op(gpu, PF_OP_GDN_NORM_GATE_F16, &bufs[i_gdn_out], z_buf, &self.keep[*i_ssm_norm], &bufs[i_gdn_norm_f16], dummy, dummy)?;
                    pipes.push(p);
                    let p_ng = pipes.len() - 1;

                    let p_out = w_out.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_gdn_norm_f16], &bufs[i_sub], false)?;
                    layer_pipes.push(LayerPipes::Gdn {
                        p_an, p_qkv, p_z, p_ba, p_conv_ctx, p_conv_seg, p_gb, p_gdn_ctx, p_gdn_seg, p_ng, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d,
                    });
                }
                MixerW::Attn { w_q, w_k, w_v, i_q_norm, i_k_norm, w_out } => {
                    let p_q = w_q.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_q_full], false)?;
                    let p_k = w_k.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_k_in], false)?;
                    let p_v = w_v.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_v_in], false)?;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_Q_NORM_MROPE_F16, &bufs[i_q_full], &self.keep[*i_q_norm], &bufs[i_mrope_pos],
                        &bufs[i_q_f16], &bufs[i_gate_f16], dummy, dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_q_prep = pipes.len() - 1;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_KV_NORM_MROPE_F16, &bufs[i_k_in], &bufs[i_v_in], &self.keep[*i_k_norm],
                        &bufs[i_mrope_pos], &bufs[i_k_f16], &bufs[i_v_f16], dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_kv_prep = pipes.len() - 1;

                    let p = pipe_nd_attn(
                        gpu, q.head_dim, &bufs[i_q_f16], &bufs[i_k_f16], &bufs[i_v_f16],
                        &bufs[i_attn_f16], &bufs[i_seg_table],
                    )?;
                    pipes.push(p);
                    let p_attn = pipes.len() - 1;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_ATTN_GATE_F16, &bufs[i_attn_f16], &bufs[i_gate_f16], &bufs[i_attn_gated_f16],
                        dummy, dummy, dummy, dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_agate = pipes.len() - 1;

                    let p_out = w_out.pipe(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_attn_gated_f16], &bufs[i_sub], false)?;
                    layer_pipes.push(LayerPipes::Attn {
                        p_an, p_q, p_k, p_v, p_q_prep, p_kv_prep, p_attn, p_agate, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d,
                    });
                }
            }
        }

        let p_swiglu = {
            let p = pipe_nd_op(
                gpu, ND_OP_SWIGLU_F16, &bufs[i_ff_gate], &bufs[i_ff_up], &bufs[i_ff_mid_f16],
                dummy, dummy, dummy, dummy, dummy,
            )?;
            pipes.push(p);
            pipes.len() - 1
        };
        // Final layer residual add into `i_h` (writes unused norm to `i_xn_f16`).
        let p_final_add = {
            let p = pipe_nd_op(
                gpu, ND_OP_RES_ADD_RMSNORM_F16, &bufs[i_h], &bufs[i_sub], &self.keep[self.i_out_norm],
                &bufs[i_xn_f16], dummy, dummy, dummy, dummy,
            )?;
            pipes.push(p);
            pipes.len() - 1
        };
        let p_gather_norm = {
            let p = pipe_nd_op(
                gpu, ND_OP_GATHER_NORM_F16, &bufs[i_h], &self.keep[self.i_out_norm], &bufs[i_readout_pos],
                &bufs[i_out_f16], &bufs[i_out_f32], dummy, dummy, dummy,
            )?;
            pipes.push(p);
            pipes.len() - 1
        };

        self.ws = Some(Workspace {
            cap_n,
            cap_q,
            bufs,
            i_h,
            i_xn_f16,
            i_sub,
            i_qkv_f16,
            i_qkv_silu_f16,
            i_z_f16,
            i_ba,
            i_gb,
            i_gdn_state,
            i_gdn_conv,
            i_gdn_out,
            i_gdn_norm_f16,
            i_fr_ctx,
            i_fr_seg,
            i_q_full,
            i_k_in,
            i_v_in,
            i_q_f16,
            i_gate_f16,
            i_k_f16,
            i_v_f16,
            i_attn_f16,
            i_attn_gated_f16,
            i_mrope_pos,
            i_seg_table,
            i_ff_gate,
            i_ff_up,
            i_ff_mid_f16,
            i_readout_pos,
            i_out_f16,
            i_out_f32,
            pipes,
            layers: layer_pipes,
            p_swiglu,
            p_final_add,
            p_gather_norm,
        });
        Ok(())
    }

    /// Execute one packed batch `[batch.n_tokens(), n_embd]` F32 and return
    /// `[batch.readout_positions.len()][n_codes]` raw readout logits (before temperature).
    pub fn eval_readouts(
        &mut self,
        gpu: &Gpu,
        embeds_f32: &[f32],
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let q = self.cfg.qwen35.clone();
        let e = q.n_embd as usize;
        let n_tok = batch.n_tokens();
        let n_readouts = batch.readout_positions.len();
        if n_tok == 0 || n_readouts == 0 {
            return Ok(Vec::new());
        }
        if n_tok > self.max_ctx {
            bail!(
                "pplx-decider sequence length {n_tok} exceeds configured --ctx {}",
                self.max_ctx
            );
        }
        if embeds_f32.len() != n_tok * e {
            bail!("embeds_f32 len {} != n_tok({n_tok}) * n_embd({e})", embeds_f32.len());
        }
        if batch.attn_segments.len() > MAX_SEGS || batch.gdn_seg_starts.len() > MAX_SEGS {
            bail!("too many segments for PplxDeciderGpu (max {MAX_SEGS})");
        }
        if readout_weights_f32.len() % e != 0 {
            bail!("readout_weights_f32 len {} not divisible by n_embd {e}", readout_weights_f32.len());
        }
        let n_codes = readout_weights_f32.len() / e;

        self.ensure_workspace(gpu, n_tok, n_readouts)?;
        let ws = self.ws.as_ref().unwrap();

        gpu.write_buf(&ws.bufs[ws.i_h], bytemuck::cast_slice(embeds_f32))?;
        let mrope_flat: Vec<u32> = batch.mrope_pos.iter().flat_map(|p| *p).collect();
        gpu.write_buf(&ws.bufs[ws.i_mrope_pos], bytemuck::cast_slice(&mrope_flat))?;
        gpu.write_buf(&ws.bufs[ws.i_seg_table], bytemuck::cast_slice(&batch.attn_segments))?;
        gpu.write_buf(&ws.bufs[ws.i_readout_pos], bytemuck::cast_slice(&batch.readout_positions))?;

        // Build GDN context & segmented frame descriptors.
        let n_gdn_segs = batch.gdn_seg_starts.len() as u32;
        if batch.isolated && batch.gdn_ctx_len > 0 {
            let fr_ctx: [u32; 8] = [0, 0, 1, batch.gdn_ctx_len as u32, 0, 0, 0, 0];
            gpu.write_buf(&ws.bufs[ws.i_fr_ctx], bytemuck::cast_slice(&fr_ctx))?;
        }
        let mut fr_seg = vec![0u32; 8 + batch.gdn_seg_starts.len() * 4];
        fr_seg[0] = 0;
        fr_seg[1] = 0;
        fr_seg[2] = 1;
        fr_seg[3] = 0x4000_0000u32 | (n_tok as u32);
        fr_seg[5] = n_gdn_segs;
        fr_seg[6] = 8; // stab offset
        fr_seg[7] = 0;
        for i in 0..batch.gdn_seg_starts.len() {
            let s = batch.gdn_seg_starts[i];
            let end = if i + 1 < batch.gdn_seg_starts.len() {
                batch.gdn_seg_starts[i + 1]
            } else {
                n_tok
            };
            fr_seg[8 + i * 4] = s as u32;
            fr_seg[8 + i * 4 + 1] = (end - s) as u32;
        }
        gpu.write_buf(&ws.bufs[ws.i_fr_seg], bytemuck::cast_slice(&fr_seg))?;

        let n32 = n_tok as u32;
        let e32 = q.n_embd;
        let n_ff = match q.ffn {
            Qwen35Ffn::Dense { n_ff } => n_ff,
            _ => bail!("pplx-decider-v4 requires dense FFN"),
        };
        let nh = q.head_count;
        let nkv = q.head_count_kv;
        let hd = q.head_dim;
        let ds = q.d_state;
        let nk = q.n_group;
        let nv = q.dt_rank;
        let vd = q.d_inner;
        let cd = q.conv_dim();
        let eps = q.rms_eps;
        let packed_sec = (q.rope_sections[0].max(0) as u32 & 0xFF)
            | ((q.rope_sections[1].max(0) as u32 & 0xFF) << 8)
            | ((q.rope_sections[2].max(0) as u32 & 0xFF) << 16);
        let attn_scale = (hd as f32).sqrt().recip();
        let br = attn_br_for_hd(hd);
        let max_seg_q = batch
            .attn_segments
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start))
            .max()
            .unwrap_or(1);
        let state_bytes = (nv as u64) * (ds as u64) * (ds as u64) * 4;
        let conv_bytes = 3 * (cd as u64) * 4;

        enum Step {
            Dispatch(usize, Vec<u8>, u32, u32, u32, bool),
            FillZero(usize, u64, bool),
        }
        let mut steps: Vec<Step> = Vec::with_capacity(self.layers.len() * 18 + 4);
        let push_mm = |steps: &mut Vec<Step>, p: (usize, u32, u32), m: u32, k: u32, bar: bool| {
            let (pi, bm, bn) = p;
            let pc = PcQ4Mm { m, n: n32, k, split_k: 1, hc: 1 };
            steps.push(Step::Dispatch(
                pi,
                bytemuck::bytes_of(&pc).to_vec(),
                m.div_ceil(bm),
                n32.div_ceil(bn),
                1,
                bar,
            ));
        };

        let p_norm_first = nd_op_push(ND_OP_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_res_norm = nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_swiglu_push = nd_op_push(ND_OP_SWIGLU_F16, n_ff, 0, 0, 0, 0, 0.0, 0.0);

        for (il, lp) in ws.layers.iter().enumerate() {
            let an_push = if il == 0 { p_norm_first.clone() } else { p_res_norm.clone() };
            match lp {
                LayerPipes::Gdn {
                    p_an, p_qkv, p_z, p_ba, p_conv_ctx, p_conv_seg, p_gb, p_gdn_ctx, p_gdn_seg, p_ng, p_out,
                    p_pn, p_ff_g, p_ff_u, p_ff_d,
                } => {
                    steps.push(Step::Dispatch(*p_an, an_push, 1, n32, 1, il > 0));
                    let fused_qz = p_z.is_none();
                    let qkv_stride = if fused_qz { cd + vd } else { cd };
                    push_mm(&mut steps, *p_qkv, qkv_stride, e32, true);
                    if let Some(pz) = p_z {
                        push_mm(&mut steps, *pz, vd, e32, false);
                    }
                    push_mm(&mut steps, *p_ba, 2 * nv, e32, false);

                    // Reset transient 1-layer GDN conv + state buffers to zero.
                    steps.push(Step::FillZero(ws.i_gdn_conv, conv_bytes, true));
                    steps.push(Step::FillZero(ws.i_gdn_state, state_bytes, false));

                    let conv_gx = cd.div_ceil(256);
                    if batch.isolated && batch.gdn_ctx_len > 0 {
                        steps.push(Step::Dispatch(
                            *p_conv_ctx,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, batch.gdn_ctx_len as u32, 0.0, 0.0),
                            conv_gx, 1, 1, true,
                        ));
                    }
                    if n_gdn_segs > 0 {
                        steps.push(Step::Dispatch(
                            *p_conv_seg,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, 0, 0.0, 0.0),
                            conv_gx, 1, n_gdn_segs, true,
                        ));
                    }

                    steps.push(Step::Dispatch(
                        *p_gb,
                        q4_op_push(Q4_OP_GDN_QK_NORM_GB, 0, ds, nv, cd, 0, eps, 0.0),
                        1, n32, 1, true,
                    ));

                    if batch.isolated && batch.gdn_ctx_len > 0 {
                        let pc_ctx = PcQ4GdnChunk {
                            block: 0,
                            n_v_heads: nv,
                            n_k_heads: nk,
                            conv_dim: cd,
                            snap_stride: 0,
                            n_tokens: batch.gdn_ctx_len as u32,
                        };
                        steps.push(Step::Dispatch(
                            *p_gdn_ctx,
                            bytemuck::bytes_of(&pc_ctx).to_vec(),
                            nv, Q4_GDN_CHUNK_GY, 1, true,
                        ));
                    }
                    if n_gdn_segs > 0 {
                        let pc_seg = PcQ4GdnChunk {
                            block: 0,
                            n_v_heads: nv,
                            n_k_heads: nk,
                            conv_dim: cd,
                            snap_stride: 0,
                            n_tokens: 0,
                        };
                        steps.push(Step::Dispatch(
                            *p_gdn_seg,
                            bytemuck::bytes_of(&pc_seg).to_vec(),
                            nv, Q4_GDN_CHUNK_GY, n_gdn_segs, true,
                        ));
                    }

                    let (z_off, z_stride) = if fused_qz { (cd, cd + vd) } else { (0, vd) };
                    steps.push(Step::Dispatch(
                        *p_ng,
                        q4_op_push(PF_OP_GDN_NORM_GATE_F16, ds, nv, z_off, z_stride, 1, eps, 0.0),
                        nv, n32, 1, true,
                    ));
                    push_mm(&mut steps, *p_out, e32, vd, true);

                    steps.push(Step::Dispatch(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                    push_mm(&mut steps, *p_ff_g, n_ff, e32, true);
                    push_mm(&mut steps, *p_ff_u, n_ff, e32, false);
                    steps.push(Step::Dispatch(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                    push_mm(&mut steps, *p_ff_d, e32, n_ff, true);
                }
                LayerPipes::Attn {
                    p_an, p_q, p_k, p_v, p_q_prep, p_kv_prep, p_attn, p_agate, p_out,
                    p_pn, p_ff_g, p_ff_u, p_ff_d,
                } => {
                    steps.push(Step::Dispatch(*p_an, an_push, 1, n32, 1, il > 0));
                    push_mm(&mut steps, *p_q, 2 * nh * hd, e32, true);
                    push_mm(&mut steps, *p_k, nkv * hd, e32, false);
                    push_mm(&mut steps, *p_v, nkv * hd, e32, false);

                    steps.push(Step::Dispatch(
                        *p_q_prep,
                        nd_op_push(ND_OP_Q35_Q_NORM_MROPE_F16, nh, hd, q.rope_dims, packed_sec, n32, eps, q.rope_base),
                        nh, n32, 1, true,
                    ));
                    steps.push(Step::Dispatch(
                        *p_kv_prep,
                        nd_op_push(ND_OP_Q35_KV_NORM_MROPE_F16, nkv, hd, q.rope_dims, packed_sec, n32, eps, q.rope_base),
                        nkv, n32, 1, false,
                    ));

                    let pc_attn = PcNdAttn {
                        n_head: nh,
                        n_kv: nkv,
                        n_segs: batch.attn_segments.len() as u32,
                        pad: 0,
                        scale: attn_scale,
                    };
                    steps.push(Step::Dispatch(
                        *p_attn,
                        bytemuck::bytes_of(&pc_attn).to_vec(),
                        max_seg_q.div_ceil(br), nh, batch.attn_segments.len() as u32, true,
                    ));

                    let total_pairs = n32 * nh * (hd / 2);
                    steps.push(Step::Dispatch(
                        *p_agate,
                        nd_op_push(ND_OP_Q35_ATTN_GATE_F16, total_pairs, 0, 0, 0, 0, 0.0, 0.0),
                        total_pairs.div_ceil(256), 1, 1, true,
                    ));
                    push_mm(&mut steps, *p_out, e32, nh * hd, true);

                    steps.push(Step::Dispatch(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                    push_mm(&mut steps, *p_ff_g, n_ff, e32, true);
                    push_mm(&mut steps, *p_ff_u, n_ff, e32, false);
                    steps.push(Step::Dispatch(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                    push_mm(&mut steps, *p_ff_d, e32, n_ff, true);
                }
            }
        }

        // Final residual add + gather-RMSNorm at readout positions.
        steps.push(Step::Dispatch(ws.p_final_add, p_res_norm, 1, n32, 1, true));
        steps.push(Step::Dispatch(
            ws.p_gather_norm,
            nd_op_push(ND_OP_GATHER_NORM_F16, e32, 0, 0, 0, 0, eps, 0.0),
            1, n_readouts as u32, 1, true,
        ));

        // Submit in bounded chunks on Linux Vulkan to stay under GPU compute lockup timeouts.
        let chunk_items = if cfg!(target_os = "macos") { usize::MAX } else { 128 };
        let items: Vec<Item> = steps
            .iter()
            .map(|st| match st {
                Step::Dispatch(pi, push, gx, gy, gz, bar) => {
                    Item::Dispatch3(&ws.pipes[*pi], push, *gx, *gy, *gz, *bar)
                }
                Step::FillZero(bi, sz, bar) => Item::Fill(&ws.bufs[*bi], 0, *sz, 0, *bar),
            })
            .collect();
        for chunk in items.chunks(chunk_items) {
            gpu.run_items(chunk, 1)?;
        }

        let mut h_raw = vec![0u8; n_readouts * e * 4];
        gpu.read_buf(&ws.bufs[ws.i_out_f32], &mut h_raw)?;
        let h_out: &[f32] = bytemuck::cast_slice(&h_raw);

        let mut results = Vec::with_capacity(n_readouts);
        for ri in 0..n_readouts {
            let hn = &h_out[ri * e..(ri + 1) * e];
            let mut logits = vec![0.0f32; n_codes];
            for c in 0..n_codes {
                let rw = &readout_weights_f32[c * e..(c + 1) * e];
                let mut s = 0.0f64;
                for j in 0..e {
                    s += hn[j] as f64 * rw[j] as f64;
                }
                logits[c] = s as f32;
            }
            results.push(logits);
        }
        Ok(results)
    }
}
