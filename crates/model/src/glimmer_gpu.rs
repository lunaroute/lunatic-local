//! Meta Muse Glimmer 1.0 / 1.5 (`muse-glimmer`, 30B dense) Vulkan compute engine.
//!
//! Optimized for AMD RDNA 3.5 (Strix Point / Radeon 890M) & Intel Xe / Apple Silicon:
//! - Bandwidth-saturated dp4a decode: `Q4_K` (`gemv_kq`, compile-time unrolled `BLOCKS`), `Q8_0`
//!   (`gemv_q8`) and `IQ4_XS` (`gemv_l4t`), plus the other K-quants through `gemv_kq`
//! - Hardware INT8 WMMA (`16x16x16 s8xs8->s32`, `gemm_kq_wmma`) for `M = 16` DFlash-2 verify AND prefill!
//!   Matches Muse Glimmer 1.5's native INT4w/INT8a quantization scheme with 2x the throughput of FP16 WMMA.
//!   Supports `Q2_K`..`Q6_K`, `Q8_0` (`FORMAT 0`) and `IQ4_XS` (`FORMAT 8`); other formats stay Metal/CUDA-only.
//! - Ultra-fused `glimmer_ops` (4-in-1 post-norm + residual + optional DFlash-2 tap + pre-norm + Q8)
//! - Zero-barrier concurrent `Q/K/V/Gate` and `FFN Gate/Up` dispatches
//! - Split-K Wave32 GQA-16 decode attention & WMMA FA2 prefill (`flint_attn_wmma`) with compact SWA-2048 ring
//!   + global NoPE `Q8_0` (or `F16`) KV cache (`7.07 KiB/tok` global -> fits 128K+ context on 32-64 GB UMA).

use crate::burst_draft::{ShadowBurstDrafter, SpecGovernor};
use crate::flint::dequant_gguf_row;
use crate::glimmer_vk::GlimmerConfig;
use crate::sample::{argmax, sample as sample_logits, sample_penalized, PresencePenalty, Rng, SampleCfg};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::flint::{pipe_flint_attn, PcFlintAttn};
use kernels::glimmer::*;
use kernels::inkling::{pipe_gemm_kq, PcGemm};
use kernels::qwen4::q4_op_push;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

const PF_CHUNK: usize = 256;
const VERIFY_B: usize = 16;
const DEC_SK: u32 = 8;

fn gl_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}

struct GlStep(usize, Vec<u8>, u32, u32, bool);

/// Per-row embeddings for `prompt[from..]` out of a full `[n_rows, h]` embedding matrix.
fn emb_rows_from<'a>(embs: Option<&'a [f32]>, from: usize, h: usize) -> Option<&'a [f32]> {
    embs.map(|e| &e[from * h..])
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

fn alloc_f32(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
    let b = gpu.alloc((n.max(1) * 4) as u64)?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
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
    let e = sc.tensor(name).with_context(|| format!("no tensor {name} in sidecar"))?;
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

struct GlDenseW {
    ci: usize,
    pi: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl GlDenseW {
    fn upload(gpu: &Gpu, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        Ok(Self { ci, pi, canon, k, rows })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_decode(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        asum_ok: bool,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        i_tab: usize,
    ) -> Result<(usize, Vec<u8>, u32)> {
        let (fmt, cb, pb, _we) = kernels::layout(self.canon)
            .with_context(|| format!("unsupported canon {:?} in GlimmerGpu", self.canon))?;
        match self.canon {
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let (fmt, cb, pb) = kernels::inkling::kq_layout(self.canon)?;
                let nb = self.k / 256;
                let bufs = [
                    &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                ];
                let has_asum = u32::from(asum_ok && self.canon == Canonical::Q4K);
                let nr = if has_asum == 1 && self.rows >= 1024 { 2u32 } else { 1u32 };
                let p = gpu.new_pipe_sg(
                    kernels::KQ_SPV,
                    &bufs,
                    8,
                    256,
                    &[(0, fmt), (1, cb), (2, pb), (3, 1u32), (4, 1u32), (5, nb), (7, has_asum), (8, nr)],
                    32,
                )?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: nb };
                let gx = self.rows.div_ceil(8 * nr);
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), gx))
            }
            Canonical::Iq4Xs => {
                let nb = self.k / 256;
                let bufs = [
                    &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                ];
                // BLOCKS = 0 -> block count comes from pc.n_blocks (same as the `M`-token L4T path).
                let p = gpu.new_pipe_sg(kernels::L4T_SPV, &bufs, 8, 256, &[(0, 1u32), (1, 0u32)], 32)?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: nb };
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::Q8 => {
                let nb = self.k / 32;
                let p = kernels::inkling::pipe_q8_m_rows(gpu, 1, false, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::inkling::PcQ8 { n_rows: self.rows, n_blocks: nb, mode: 0 };
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            _ => {
                let (p, push, gx) = kernels::gemv_generic_pipe(
                    gpu, self.canon, self.rows, self.k,
                    &keep[self.ci], &keep[self.pi], &keep[x_f32], &keep[out],
                    &keep[q8], &keep[sa], &keep[i_tab],
                )?;
                let pi = push_pipe(pipes, p);
                Ok((pi, push, gx))
            }
        }
    }

    /// Multi-token int8-activation GEMV for verify (`M = batch` tokens, output `[batch, rows]`):
    /// K-quants use `gemv_kq.comp` (dp4a, `CONTIG`), Q8_0 `gemv_q8.comp`, IQ4_XS `gemv_l4t.comp`
    /// (`CONTIG = 1` routes all tokens through `o0.outv[m * n_rows + row]`).
    #[allow(clippy::too_many_arguments)]
    fn pipe_gemv_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        asum_ok: bool,
        q8: usize,
        sa: usize,
        out: usize,
        batch: u32,
    ) -> Result<(usize, Vec<u8>, u32)> {
        match self.canon {
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let (fmt, cb, pb) = kernels::inkling::kq_layout(self.canon)?;
                let nb = self.k / 256;
                let bufs = [
                    &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                ];
                let has_asum = u32::from(asum_ok && self.canon == Canonical::Q4K);
                // `nr = 2` rows per workgroup doubles the weight reuse on RDNA. On Intel Xe (XMX,
                // 12 cores) the 8-token verify wants the wider workgroup grid (`nr = 1`: Arc B390
                // N=8 167 ms vs 188 ms at nr 2, 94 GB/s = DRAM ceiling) while the 16-token verify
                // needs `nr = 2` (230 ms vs 313 ms at nr 1).
                let default_nr = if gpu.coop_mat_i8_xmx && batch <= 8 { 1 } else { 2 };
                let req_nr: u32 = std::env::var("LUNATIC_GLIMMER_NR")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(default_nr);
                let nr = if has_asum == 1 && batch <= 16 && self.rows >= 1024 {
                    match req_nr {
                        4 => 4,
                        2 => 2,
                        _ => 1,
                    }
                } else {
                    1
                };
                let p = gpu.new_pipe_sg(
                    kernels::KQ_SPV,
                    &bufs,
                    8,
                    256,
                    &[(0, fmt), (1, cb), (2, pb), (3, batch), (4, 1u32), (5, nb), (7, has_asum), (8, nr)],
                    32,
                )?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: nb };
                let gx = self.rows.div_ceil(8 * nr);
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), gx))
            }
            Canonical::Q8 => {
                let nb = self.k / 32;
                let p = kernels::inkling::pipe_q8_m_rows(gpu, batch, false, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::inkling::PcQ8 { n_rows: self.rows, n_blocks: nb, mode: 0 };
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::Iq4Xs => {
                let nb = self.k / 256;
                let bufs = [
                    &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                    &keep[out], &keep[out], &keep[out], &keep[out],
                ];
                let p = gpu.new_pipe_sg(
                    kernels::L4T_SPV, &bufs, 8, 256,
                    &[(0, batch), (1, 0u32), (2, 1u32)],
                    32,
                )?;
                let pi = push_pipe(pipes, p);
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: nb };
                Ok((pi, bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            other => bail!("GlimmerGpu on Vulkan supports Q2_K..Q6_K, Q8_0 and IQ4_XS weights, not {other:?}"),
        }
    }

    /// Batched INT8 WMMA GEMM (`16x16x16 s8xs8->s32`, `gemm_kq_wmma.comp`):
    /// Takes Q8_0 activations (`q8`, `sa`), outputs F32 `[n_tok, n_rows]`.
    fn pipe_gemm_kq(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        q8: usize,
        sa: usize,
        out: usize,
    ) -> Result<usize> {
        let p = pipe_gemm_kq(gpu, self.canon, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
        Ok(push_pipe(pipes, p))
    }

    /// 128-token tile of `pipe_gemm_kq` (Intel XMX only; None on other backends).
    fn pipe_gemm_kq_t128(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        q8: usize,
        sa: usize,
        out: usize,
    ) -> Result<Option<usize>> {
        let p = kernels::inkling::pipe_gemm_kq_xmx_t128(
            gpu, self.canon, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out],
        )?;
        Ok(p.map(|p| push_pipe(pipes, p)))
    }

    /// Push constants matching `pipe_gemv_m`'s pipeline for a batch of `VERIFY_B` tokens.
    fn gemv_m_push(&self) -> Vec<u8> {
        match self.canon {
            Canonical::Q8 => bytemuck::bytes_of(&kernels::inkling::PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 }).to_vec(),
            _ => bytemuck::bytes_of(&kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 }).to_vec(),
        }
    }
}

struct GlLayerW {
    wq: GlDenseW,
    wk: GlDenseW,
    wv: GlDenseW,
    wgate: GlDenseW,
    wo: GlDenseW,
    wff_gate: GlDenseW,
    wff_up: GlDenseW,
    wff_down: GlDenseW,
    i_attn_norm: usize,
    i_post_attn_norm: usize,
    i_ffn_norm: usize,
    i_post_ffn_norm: usize,
    i_qk_norm: usize,
}

struct GlPfLayerPipes {
    v_q: usize,
    v_k: usize,
    v_v: usize,
    v_gate: usize,
    v_o: usize,
    v_ff_gate: usize,
    v_ff_up: usize,
    v_ff_down: usize,
    v_gx: [u32; 8],
    mm_q: usize,
    mm_k: usize,
    mm_v: usize,
    mm_gate: usize,
    mm_o: usize,
    mm_ff_gate: usize,
    mm_ff_up: usize,
    mm_ff_down: usize,
    /// 128-token-tile `gemm_kq_xmx` pipes ([q, k, v, gate, o, ff_gate, ff_up, ff_down]); equal to
    /// the 64-token ones when the backend has no XMX variant.
    mm128: [usize; 8],
    op_qk_rope: usize,
    op_attn_pf: usize,
    op_attn_gate_q: usize,
    op_post_attn: usize,
    op_swiglu_q: usize,
    op_post_ffn: usize,
    pool_idx: u32,
    is_swa: bool,
    use_rope: bool,
    tap_idx: u32,
}

pub struct GlimmerGpu {
    pub cfg: GlimmerConfig,
    pub ctx: u32,
    pub swa_ring_len: u32,
    pub kv_q8: bool,
    pub pos: u32,
    pub target_layers: Vec<usize>,
    /// Queries per `flint_attn` FA2 prefill workgroup: 32 on the XMX `flint_attn.comp`
    /// (SIMD16 `f16_m == 8`), 64 on the RDNA `flint_attn_wmma.comp`.
    attn_bq: u32,

    keep: Vec<Buf>,
    pipes: Vec<Pipe>,

    i_raw_emb: usize,
    i_logits: usize,
    i_argmax: usize,
    i_frame: usize,
    i_pf_raw_emb: usize,
    i_pf_q8: usize,
    i_pf_sa: usize,
    i_pf_argmax: usize,
    i_pf_frame: usize,
    i_pf_logits: usize,
    i_tap_f16: usize,
    i_dec_tap_f16: usize,
    i_kv_swa: usize,
    i_kv_glob: usize,

    pub i_lm_codes: usize,
    pub i_lm_params: usize,
    pub lm_canon: Canonical,

    dec_cmd: RecordedCmd,
    dec_greedy_cmd: RecordedCmd,
    verify8_cmd: RecordedCmd,
    verify16_cmd: RecordedCmd,

    pf_embd_pipe: usize,
    pf_layers: Vec<GlPfLayerPipes>,
    pf_copy_q8_pipe: usize,
    pf_copy_sa_pipe: usize,
    pf_lm_head_pipe: usize,
    pf_lm_head_push: Vec<u8>,
    pf_lm_head_gx: u32,
    v8_lm_pipe: usize,
    v8_lm_push: Vec<u8>,
    v8_lm_gx: u32,
    all_q4k: bool,
    pf_logit_scale_pipe: usize,
    tree_compact_pipe: usize,
    slot_stride_u32: u32,

    host_emb: Vec<f32>,
    host_pf_emb: Vec<f32>,
    host_logits: Vec<f32>,
    host_pf_logits: Vec<f32>,

    /// Tokens whose KV entries are live in `[0..pos)` (prefix-cache history).
    hist: Vec<u32>,
    /// Length of the DFlash-2 draft state; a prefix is only reusable with the drafter
    /// when it ends exactly here.
    df_prefix_len: usize,
    last_report: prefix_cache::PrefixReport,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

impl GlimmerGpu {
    pub fn new(g: &Gguf, cfg: &GlimmerConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        let target_layers = vec![2usize, 14, 26, 38, 50];
        Self::new_with_taps(g, cfg, sc, gpu, ctx, target_layers)
    }

    pub fn new_with_taps(
        g: &Gguf,
        cfg: &GlimmerConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        target_layers: Vec<usize>,
    ) -> Result<Self> {
        let kv_q8 = std::env::var("LUNATIC_GLIMMER_KV_F16")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let h = cfg.n_embd as usize;
        let n_ff = cfg.n_ff as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let vocab = cfg.vocab_size as usize;
        let n_layer = cfg.n_layer as usize;
        let n_taps = target_layers.len().max(1);

        let swa_ring_len = cfg.n_swa + PF_CHUNK as u32;
        let head_u32: u64 = if kv_q8 { 34 } else { (hd / 2) as u64 };
        let slot_stride_u32: u64 = 2 * (nkv as u64) * head_u32;

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_dummy = alloc_f32(&mut keep, gpu, 64)?;
        let i_tab = {
            let tab = kernels::tables_u32();
            let b = gpu.alloc((tab.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&tab))?;
            keep.push(b);
            keep.len() - 1
        };

        let i_no_sinks = upload_f32(&mut keep, gpu, &vec![-1e10f32; nh])?;

        let attn_bq: u32 = if gpu.coopmat.f16_m == 16 || (gpu.coopmat.f16_m != 8 && gpu.subgroup.0 >= 32) { 64 } else { 32 };

        let n_swa_layers = cfg.n_swa_layers() as u64;
        let n_glob_layers = cfg.n_global_layers() as u64;
        let swa_bytes = n_swa_layers.max(1) * (swa_ring_len as u64) * slot_stride_u32 * 4;
        let glob_bytes = n_glob_layers.max(1) * (ctx as u64) * slot_stride_u32 * 4;
        let i_kv_swa = alloc_bytes(&mut keep, gpu, swa_bytes)?;
        let i_kv_glob = alloc_bytes(&mut keep, gpu, glob_bytes)?;

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let wq = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.attn_q.weight"))?;
            let wk = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.attn_k.weight"))?;
            let wv = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.attn_v.weight"))?;
            let wgate = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.attn_gate.weight"))?;
            let wo = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.attn_output.weight"))?;
            let wff_gate = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.ffn_gate.weight"))?;
            let wff_up = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.ffn_up.weight"))?;
            let wff_down = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, &format!("blk.{l}.ffn_down.weight"))?;

            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{l}.attn_norm.weight"))?)?;
            let i_post_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{l}.post_attention_norm.weight"))?)?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{l}.ffn_norm.weight"))?)?;
            let i_post_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{l}.post_ffw_norm.weight"))?)?;
            let mut qkn = dequant_gguf_f32(g, &format!("blk.{l}.attn_q_norm.weight"))?;
            qkn.extend(dequant_gguf_f32(g, &format!("blk.{l}.attn_k_norm.weight"))?);
            let i_qk_norm = upload_f32(&mut keep, gpu, &qkn)?;

            layers.push(GlLayerW {
                wq, wk, wv, wgate, wo, wff_gate, wff_up, wff_down,
                i_attn_norm, i_post_attn_norm, i_ffn_norm, i_post_ffn_norm, i_qk_norm,
            });
        }
        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let w_lm = GlDenseW::upload(gpu, sc, &mut keep, i_dummy, "output.weight")?;
        let i_lm_codes = w_lm.ci;
        let i_lm_params = w_lm.pi;
        let lm_canon = w_lm.canon;
        // Mixed-quant files (e.g. AtomicChat Q3_K_M) mix Q4_K with other K-quants. The `sa`
        // layout is vec2(scale, scale*sum_q) only for all-Q4_K; a non-Q4_K consumer reads scalar
        // scales, so the asum layout is only safe when every matrix is Q4_K.
        let all_q4k = layers.iter().all(|l| {
            [l.wq.canon, l.wk.canon, l.wv.canon, l.wgate.canon, l.wo.canon,
             l.wff_gate.canon, l.wff_up.canon, l.wff_down.canon]
                .iter().all(|&c| c == Canonical::Q4K)
        }) && w_lm.canon == Canonical::Q4K;

        // Decode activation buffers (M = 1)
        let max_q_dim = h.max(n_ff).max(q_dim);
        let i_raw_emb = alloc_f32(&mut keep, gpu, h)?;
        let i_h = alloc_f32(&mut keep, gpu, h)?;
        let i_y = alloc_f32(&mut keep, gpu, h)?;
        let i_q8 = alloc_bytes(&mut keep, gpu, max_q_dim as u64)?;
        let i_sa = alloc_f32(&mut keep, gpu, (max_q_dim / 32) * 2)?;
        let i_q_raw = alloc_f32(&mut keep, gpu, q_dim)?;
        let i_k_raw = alloc_f32(&mut keep, gpu, kv_dim)?;
        let i_v_raw = alloc_f32(&mut keep, gpu, kv_dim)?;
        let i_gate = alloc_f32(&mut keep, gpu, q_dim)?;
        let i_q_out = alloc_f32(&mut keep, gpu, q_dim)?;
        let i_part_o = alloc_f32(&mut keep, gpu, (DEC_SK as usize) * nh * hd)?;
        let i_part_ml = alloc_f32(&mut keep, gpu, (DEC_SK as usize) * nh * 2)?;
        let i_attn_f16 = alloc_bytes(&mut keep, gpu, (q_dim * 2) as u64)?;
        let i_ff_gate = alloc_f32(&mut keep, gpu, n_ff)?;
        let i_ff_up = alloc_f32(&mut keep, gpu, n_ff)?;
        let i_logits = keep.len();
        keep.push(gpu.alloc_readback((vocab.max(1) * 4) as u64)?);
        let i_argmax = alloc_bytes(&mut keep, gpu, 16)?;
        let i_frame = alloc_bytes(&mut keep, gpu, 64 * 4)?;
        let i_dec_tap_f16 = alloc_bytes(&mut keep, gpu, (n_taps * h * 2) as u64)?;

        // Prefill & M=16 verify activation buffers (Q8_0 activations for INT8 WMMA!)
        let i_pf_raw_emb = alloc_f32(&mut keep, gpu, PF_CHUNK * h)?;
        let i_pf_h = alloc_f32(&mut keep, gpu, PF_CHUNK * h)?;
        let i_pf_y = alloc_f32(&mut keep, gpu, PF_CHUNK * h)?;
        let i_pf_q8 = alloc_bytes(&mut keep, gpu, (PF_CHUNK * max_q_dim) as u64)?;
        let i_pf_sa = alloc_f32(&mut keep, gpu, PF_CHUNK * (max_q_dim / 32) * 2)?;
        let i_pf_q_raw = alloc_f32(&mut keep, gpu, PF_CHUNK * q_dim)?;
        let i_pf_k_raw = alloc_f32(&mut keep, gpu, PF_CHUNK * kv_dim)?;
        let i_pf_v_raw = alloc_f32(&mut keep, gpu, PF_CHUNK * kv_dim)?;
        let i_pf_gate = alloc_f32(&mut keep, gpu, PF_CHUNK * q_dim)?;
        let i_pf_q_out = alloc_f32(&mut keep, gpu, PF_CHUNK * q_dim)?;
        let i_pf_attn_f16 = alloc_bytes(&mut keep, gpu, (PF_CHUNK * q_dim * 2) as u64)?;
        let i_pf_ff_gate = alloc_f32(&mut keep, gpu, PF_CHUNK * n_ff)?;
        let i_pf_ff_up = alloc_f32(&mut keep, gpu, PF_CHUNK * n_ff)?;
        let i_pf_logits = alloc_f32(&mut keep, gpu, VERIFY_B * vocab)?;
        let i_pf_argmax = alloc_bytes(&mut keep, gpu, (VERIFY_B * 4) as u64)?;
const PF_MAX_SEGS: usize = 256;

        let i_pf_frame = alloc_bytes(&mut keep, gpu, ((8 + PF_CHUNK + PF_MAX_SEGS * 4) * 4) as u64)?;
        let i_tap_f16 = alloc_bytes(&mut keep, gpu, (PF_CHUNK * n_taps * h * 2) as u64)?;

        let mut swa_idx = 0u32;
        let mut glob_idx = 0u32;
        let mut pool_indices = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            if cfg.is_swa[l] {
                pool_indices.push(swa_idx);
                swa_idx += 1;
            } else {
                pool_indices.push(glob_idx);
                glob_idx += 1;
            }
        }
        let tap_for_after_layer = |l: usize| -> u32 {
            target_layers
                .iter()
                .position(|&tl| tl == l + 1)
                .map(|idx| idx as u32)
                .unwrap_or(u32::MAX)
        };

        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        // ==================== Build M = 1 Decode Command Buffer ====================
        let mut dec_steps: Vec<GlStep> = Vec::with_capacity(n_layer * 14 + 8);
        let p_emb = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_EMBD_NORM_PRE_NORM_Q, kv_q8,
                &keep[i_raw_emb], &keep[i_h], &keep[layers[0].i_attn_norm],
                &keep[i_dummy], &keep[i_q8], &keep[i_sa], &keep[i_dummy], &keep[i_dummy],
            )?,
        );
        let asum_f: u32 = u32::from(all_q4k);
        dec_steps.push(GlStep(p_emb, q4_op_push(GL_OP_EMBD_NORM_PRE_NORM_Q, h as u32, 0, 0, 0, asum_f, cfg.rms_eps, 0.0), 1, 1, true));

        for l in 0..n_layer {
            let lw = &layers[l];
            let is_swa = cfg.is_swa[l];
            let use_rope = cfg.use_rope[l];
            let kv_pool = if is_swa { i_kv_swa } else { i_kv_glob };
            let kv_len = if is_swa { swa_ring_len } else { ctx };

            let (pq, qpush, qgx) = lw.wq.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_q_raw, i_tab)?;
            let (pk, kpush, kgx) = lw.wk.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_k_raw, i_tab)?;
            let (pv, vpush, vgx) = lw.wv.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_v_raw, i_tab)?;
            let (pg, gpush, ggx) = lw.wgate.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_gate, i_tab)?;
            dec_steps.push(GlStep(pq, qpush, qgx, 1, true));
            dec_steps.push(GlStep(pk, kpush, kgx, 1, false));
            dec_steps.push(GlStep(pv, vpush, vgx, 1, false));
            dec_steps.push(GlStep(pg, gpush, ggx, 1, false));

            let p_qk = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_QK_NORM_ROPE_KV, kv_q8,
                    &keep[i_q_raw], &keep[i_k_raw], &keep[i_v_raw], &keep[lw.i_qk_norm],
                    &keep[kv_pool], &keep[i_dummy], &keep[i_q_out], &keep[i_frame],
                )?,
            );
            let flags = ((use_rope as u32) << 1) | (is_swa as u32);
            dec_steps.push(GlStep(
                p_qk,
                q4_op_push(GL_OP_QK_NORM_ROPE_KV, pool_indices[l], kv_len, ((nh as u32) << 16) | (nkv as u32), flags, 0, cfg.rms_eps, cfg.rope_base),
                (nh + nkv) as u32, 1, true,
            ));

            let p_a0 = push_pipe(
                &mut pipes,
                pipe_flint_attn(gpu, 0, kv_q8, &keep[i_q_out], &keep[kv_pool], &keep[i_part_o], &keep[i_part_ml], &keep[i_frame])?,
            );
            let p_a3 = push_pipe(
                &mut pipes,
                pipe_flint_attn(gpu, 3, kv_q8, &keep[i_no_sinks], &keep[i_part_o], &keep[i_part_ml], &keep[i_attn_f16], &keep[i_dummy])?,
            );
            let pc_a = PcFlintAttn {
                layer: pool_indices[l], kv_len, n_head: nh as u32, n_kv: nkv as u32,
                n_swa: if is_swa { cfg.n_swa } else { 0 }, split_k: DEC_SK, scale: attn_scale,
            };
            let apush = bytemuck::bytes_of(&pc_a).to_vec();
            dec_steps.push(GlStep(p_a0, apush.clone(), DEC_SK, (nh / 8) as u32, true));
            dec_steps.push(GlStep(p_a3, apush, nh as u32, 1, true));

            let p_ag = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_ATTN_GATE_Q, kv_q8,
                    &keep[i_attn_f16], &keep[i_gate], &keep[i_dummy], &keep[i_dummy],
                    &keep[i_q8], &keep[i_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            dec_steps.push(GlStep(p_ag, q4_op_push(GL_OP_ATTN_GATE_Q, q_dim as u32, 0, 0, 0, asum_f, 0.0, 0.0), (q_dim / 256) as u32, 1, true));

            let (po, opush, ogx) = lw.wo.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_y, i_tab)?;
            dec_steps.push(GlStep(po, opush, ogx, 1, true));

            let p_pa = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_POST_NORM_RES_PRE_NORM_Q, kv_q8,
                    &keep[i_y], &keep[i_h], &keep[lw.i_post_attn_norm], &keep[lw.i_ffn_norm],
                    &keep[i_q8], &keep[i_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            dec_steps.push(GlStep(p_pa, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, u32::MAX, 0, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), 1, 1, true));

            let (pfg, fgpush, fggx) = lw.wff_gate.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_ff_gate, i_tab)?;
            let (pfu, fupush, fugx) = lw.wff_up.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_ff_up, i_tab)?;
            dec_steps.push(GlStep(pfg, fgpush, fggx, 1, true));
            dec_steps.push(GlStep(pfu, fupush, fugx, 1, false));

            let p_sw = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_SWIGLU_Q, kv_q8,
                    &keep[i_ff_gate], &keep[i_ff_up], &keep[i_dummy], &keep[i_dummy],
                    &keep[i_q8], &keep[i_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            dec_steps.push(GlStep(p_sw, q4_op_push(GL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, asum_f, 0.0, 0.0), (n_ff / 256) as u32, 1, true));

            let (pfd, fdpush, fdgx) = lw.wff_down.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_y, i_tab)?;
            dec_steps.push(GlStep(pfd, fdpush, fdgx, 1, true));

            let next_norm = if l + 1 < n_layer { layers[l + 1].i_attn_norm } else { i_out_norm };
            let tap_idx = tap_for_after_layer(l);
            let p_pf = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_POST_NORM_RES_PRE_NORM_Q, kv_q8,
                    &keep[i_y], &keep[i_h], &keep[lw.i_post_ffn_norm], &keep[next_norm],
                    &keep[i_q8], &keep[i_sa], &keep[i_dec_tap_f16], &keep[i_dummy],
                )?,
            );
            dec_steps.push(GlStep(p_pf, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, tap_idx, n_taps as u32, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), 1, 1, true));
        }

        let (plm, lmpush, lmgx) = w_lm.pipe_decode(gpu, &keep, &mut pipes, all_q4k, i_h, i_q8, i_sa, i_logits, i_tab)?;
        dec_steps.push(GlStep(plm, lmpush.clone(), lmgx, 1, true));

        let p_sc = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_LOGIT_SCALE_SOFTCAP, kv_q8,
                &keep[i_logits], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            )?,
        );
        dec_steps.push(GlStep(
            p_sc,
            q4_op_push(GL_OP_LOGIT_SCALE_SOFTCAP, vocab as u32, 0, 0, 0, 0, cfg.logit_scale, cfg.final_logit_softcapping),
            (vocab as u32).div_ceil(256), 1, true,
        ));

        let items: Vec<Item> = dec_steps.iter().map(|s| Item::Dispatch2(&pipes[s.0], &s.1, s.2, s.3, s.4)).collect();
        let dec_cmd = gpu.record_items(&items)?;

        let p_am = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_ARGMAX_ROWS, kv_q8,
                &keep[i_logits], &keep[i_argmax], &keep[i_dummy], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            )?,
        );
        dec_steps.push(GlStep(p_am, q4_op_push(GL_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
        let items_g: Vec<Item> = dec_steps.iter().map(|s| Item::Dispatch2(&pipes[s.0], &s.1, s.2, s.3, s.4)).collect();
        let dec_greedy_cmd = gpu.record_items(&items_g)?;

        // ==================== Build INT8 WMMA Prefill + M=16 Verify Pipelines ====================
        let pf_embd_pipe = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_EMBD_NORM_PRE_NORM_Q, kv_q8,
                &keep[i_pf_raw_emb], &keep[i_pf_h], &keep[layers[0].i_attn_norm],
                &keep[i_dummy], &keep[i_pf_q8], &keep[i_pf_sa], &keep[i_dummy], &keep[i_dummy],
            )?,
        );

        let mut pf_layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let lw = &layers[l];
            let is_swa = cfg.is_swa[l];
            let use_rope = cfg.use_rope[l];
            let kv_pool = if is_swa { i_kv_swa } else { i_kv_glob };
            let next_norm = if l + 1 < n_layer { layers[l + 1].i_attn_norm } else { i_out_norm };

            let (v_q, _, v_q_gx) = lw.wq.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_q_raw, VERIFY_B as u32)?;
            let (v_k, _, v_k_gx) = lw.wk.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_k_raw, VERIFY_B as u32)?;
            let (v_v, _, v_v_gx) = lw.wv.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_v_raw, VERIFY_B as u32)?;
            let (v_gate, _, v_gate_gx) = lw.wgate.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_gate, VERIFY_B as u32)?;
            let (v_o, _, v_o_gx) = lw.wo.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_y, VERIFY_B as u32)?;
            let (v_ff_gate, _, v_ff_gate_gx) = lw.wff_gate.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_ff_gate, VERIFY_B as u32)?;
            let (v_ff_up, _, v_ff_up_gx) = lw.wff_up.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_ff_up, VERIFY_B as u32)?;
            let (v_ff_down, _, v_ff_down_gx) = lw.wff_down.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_y, VERIFY_B as u32)?;

            let mm_q = lw.wq.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_q_raw)?;
            let mm_k = lw.wk.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_k_raw)?;
            let mm_v = lw.wv.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_v_raw)?;
            let mm_gate = lw.wgate.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_gate)?;
            let mm_o = lw.wo.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_y)?;
            let mm_ff_gate = lw.wff_gate.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_ff_gate)?;
            let mm_ff_up = lw.wff_up.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_ff_up)?;
            let mm_ff_down = lw.wff_down.pipe_gemm_kq(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_y)?;
            let mm128 = [
                lw.wq.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_q_raw)?,
                lw.wk.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_k_raw)?,
                lw.wv.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_v_raw)?,
                lw.wgate.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_gate)?,
                lw.wo.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_y)?,
                lw.wff_gate.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_ff_gate)?,
                lw.wff_up.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_ff_up)?,
                lw.wff_down.pipe_gemm_kq_t128(gpu, &keep, &mut pipes, i_pf_q8, i_pf_sa, i_pf_y)?,
            ];

            let op_qk_rope = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_QK_NORM_ROPE_KV, kv_q8,
                    &keep[i_pf_q_raw], &keep[i_pf_k_raw], &keep[i_pf_v_raw], &keep[lw.i_qk_norm],
                    &keep[kv_pool], &keep[i_dummy], &keep[i_pf_q_out], &keep[i_pf_frame],
                )?,
            );
            let op_attn_pf = push_pipe(
                &mut pipes,
                pipe_flint_attn(
                    gpu, 2, kv_q8,
                    &keep[i_pf_q_out], &keep[kv_pool], &keep[i_no_sinks], &keep[i_pf_attn_f16], &keep[i_pf_frame],
                )?,
            );
            let op_attn_gate_q = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_ATTN_GATE_Q, kv_q8,
                    &keep[i_pf_attn_f16], &keep[i_pf_gate], &keep[i_dummy], &keep[i_dummy],
                    &keep[i_pf_q8], &keep[i_pf_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            let op_post_attn = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_POST_NORM_RES_PRE_NORM_Q, kv_q8,
                    &keep[i_pf_y], &keep[i_pf_h], &keep[lw.i_post_attn_norm], &keep[lw.i_ffn_norm],
                    &keep[i_pf_q8], &keep[i_pf_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            let op_swiglu_q = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_SWIGLU_Q, kv_q8,
                    &keep[i_pf_ff_gate], &keep[i_pf_ff_up], &keep[i_dummy], &keep[i_dummy],
                    &keep[i_pf_q8], &keep[i_pf_sa], &keep[i_dummy], &keep[i_dummy],
                )?,
            );
            let op_post_ffn = push_pipe(
                &mut pipes,
                pipe_glimmer_op(
                    gpu, GL_OP_POST_NORM_RES_PRE_NORM_Q, kv_q8,
                    &keep[i_pf_y], &keep[i_pf_h], &keep[lw.i_post_ffn_norm], &keep[next_norm],
                    &keep[i_pf_q8], &keep[i_pf_sa], &keep[i_tap_f16], &keep[i_dummy],
                )?,
            );

            pf_layers.push(GlPfLayerPipes {
                v_q, v_k, v_v, v_gate, v_o, v_ff_gate, v_ff_up, v_ff_down,
                v_gx: [v_q_gx, v_k_gx, v_v_gx, v_gate_gx, v_o_gx, v_ff_gate_gx, v_ff_up_gx, v_ff_down_gx],
                mm_q, mm_k, mm_v, mm_gate, mm_o, mm_ff_gate, mm_ff_up, mm_ff_down,
                mm128: [
                    mm128[0].unwrap_or(mm_q),
                    mm128[1].unwrap_or(mm_k),
                    mm128[2].unwrap_or(mm_v),
                    mm128[3].unwrap_or(mm_gate),
                    mm128[4].unwrap_or(mm_o),
                    mm128[5].unwrap_or(mm_ff_gate),
                    mm128[6].unwrap_or(mm_ff_up),
                    mm128[7].unwrap_or(mm_ff_down),
                ],
                op_qk_rope, op_attn_pf, op_attn_gate_q, op_post_attn, op_swiglu_q, op_post_ffn,
                pool_idx: pool_indices[l],
                is_swa,
                use_rope,
                tap_idx: tap_for_after_layer(l),
            });
        }

        // Pre-record M = 16 coalesced dp4a verify command buffer!
        let (v_lm, v_lm_push, v_lm_gx) = w_lm.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_logits, VERIFY_B as u32)?;
        let v_am = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_ARGMAX_ROWS, kv_q8,
                &keep[i_pf_logits], &keep[i_pf_argmax], &keep[i_dummy], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            )?,
        );

        let mut v_steps: Vec<GlStep> = Vec::with_capacity(n_layer * 14 + 8);
        let vb = VERIFY_B as u32;
        v_steps.push(GlStep(
            pf_embd_pipe,
            q4_op_push(GL_OP_EMBD_NORM_PRE_NORM_Q, h as u32, 0, 0, 0, asum_f, cfg.rms_eps, 0.0),
            vb, 1, true,
        ));
        for (l, pl) in pf_layers.iter().enumerate() {
            let lw = &layers[l];
            let kv_len = if pl.is_swa { swa_ring_len } else { ctx };
            v_steps.push(GlStep(pl.v_q, lw.wq.gemv_m_push(), pl.v_gx[0], 1, true));
            v_steps.push(GlStep(pl.v_k, lw.wk.gemv_m_push(), pl.v_gx[1], 1, false));
            v_steps.push(GlStep(pl.v_v, lw.wv.gemv_m_push(), pl.v_gx[2], 1, false));
            v_steps.push(GlStep(pl.v_gate, lw.wgate.gemv_m_push(), pl.v_gx[3], 1, false));

            let flags = ((pl.use_rope as u32) << 1) | (pl.is_swa as u32);
            v_steps.push(GlStep(
                pl.op_qk_rope,
                q4_op_push(GL_OP_QK_NORM_ROPE_KV, pl.pool_idx, kv_len, ((nh as u32) << 16) | (nkv as u32), flags, 0, cfg.rms_eps, cfg.rope_base),
                (nh + nkv) as u32, vb, true,
            ));

            let pc_a = PcFlintAttn {
                layer: pl.pool_idx, kv_len, n_head: nh as u32, n_kv: nkv as u32,
                n_swa: if pl.is_swa { cfg.n_swa } else { 0 }, split_k: vb, scale: attn_scale,
            };
            v_steps.push(GlStep(pl.op_attn_pf, bytemuck::bytes_of(&pc_a).to_vec(), 1, nh as u32, true));
            v_steps.push(GlStep(pl.op_attn_gate_q, q4_op_push(GL_OP_ATTN_GATE_Q, q_dim as u32, 0, 0, 0, asum_f, 0.0, 0.0), (q_dim / 256) as u32, vb, true));

            v_steps.push(GlStep(pl.v_o, lw.wo.gemv_m_push(), pl.v_gx[4], 1, true));
            v_steps.push(GlStep(pl.op_post_attn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, u32::MAX, 0, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), vb, 1, true));

            v_steps.push(GlStep(pl.v_ff_gate, lw.wff_gate.gemv_m_push(), pl.v_gx[5], 1, true));
            v_steps.push(GlStep(pl.v_ff_up, lw.wff_up.gemv_m_push(), pl.v_gx[6], 1, false));
            v_steps.push(GlStep(pl.op_swiglu_q, q4_op_push(GL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, asum_f, 0.0, 0.0), (n_ff / 256) as u32, vb, true));

            v_steps.push(GlStep(pl.v_ff_down, lw.wff_down.gemv_m_push(), pl.v_gx[7], 1, true));
            v_steps.push(GlStep(pl.op_post_ffn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, pl.tap_idx, n_taps as u32, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), vb, 1, true));
        }
        v_steps.push(GlStep(v_lm, v_lm_push, v_lm_gx, 1, true));
        // logit_scale > 0 and softcap * tanh(x / softcap) are strictly monotonic -> skip before greedy argmax!
        v_steps.push(GlStep(v_am, q4_op_push(GL_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0), vb, 1, true));

        let v_items: Vec<Item> = v_steps.iter().map(|s| Item::Dispatch2(&pipes[s.0], &s.1, s.2, s.3, s.4)).collect();
        let verify16_cmd = gpu.record_items(&v_items)?;

        // Pre-record M = 8 coalesced dp4a verify command buffer!
        let v8b = 8u32;
        let mut v8_steps: Vec<GlStep> = Vec::with_capacity(n_layer * 14 + 8);
        v8_steps.push(GlStep(
            pf_embd_pipe,
            q4_op_push(GL_OP_EMBD_NORM_PRE_NORM_Q, h as u32, 0, 0, 0, asum_f, cfg.rms_eps, 0.0),
            v8b, 1, true,
        ));
        for (l, pl) in pf_layers.iter().enumerate() {
            let lw = &layers[l];
            let kv_len = if pl.is_swa { swa_ring_len } else { ctx };
            let (q8p, q8push, q8gx) = lw.wq.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_q_raw, v8b)?;
            let (k8p, k8push, k8gx) = lw.wk.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_k_raw, v8b)?;
            let (v8p, v8push, v8gx) = lw.wv.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_v_raw, v8b)?;
            let (g8p, g8push, g8gx) = lw.wgate.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_gate, v8b)?;
            let (o8p, o8push, o8gx) = lw.wo.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_y, v8b)?;
            let (fg8p, fg8push, fg8gx) = lw.wff_gate.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_ff_gate, v8b)?;
            let (fu8p, fu8push, fu8gx) = lw.wff_up.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_ff_up, v8b)?;
            let (fd8p, fd8push, fd8gx) = lw.wff_down.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_y, v8b)?;

            v8_steps.push(GlStep(q8p, q8push, q8gx, 1, true));
            v8_steps.push(GlStep(k8p, k8push, k8gx, 1, false));
            v8_steps.push(GlStep(v8p, v8push, v8gx, 1, false));
            v8_steps.push(GlStep(g8p, g8push, g8gx, 1, false));

            let flags = ((pl.use_rope as u32) << 1) | (pl.is_swa as u32);
            v8_steps.push(GlStep(
                pl.op_qk_rope,
                q4_op_push(GL_OP_QK_NORM_ROPE_KV, pl.pool_idx, kv_len, ((nh as u32) << 16) | (nkv as u32), flags, 0, cfg.rms_eps, cfg.rope_base),
                (nh + nkv) as u32, v8b, true,
            ));
            let pc_a = PcFlintAttn {
                layer: pl.pool_idx, kv_len, n_head: nh as u32, n_kv: nkv as u32,
                n_swa: if pl.is_swa { cfg.n_swa } else { 0 }, split_k: v8b, scale: attn_scale,
            };
            v8_steps.push(GlStep(pl.op_attn_pf, bytemuck::bytes_of(&pc_a).to_vec(), 1, nh as u32, true));
            v8_steps.push(GlStep(pl.op_attn_gate_q, q4_op_push(GL_OP_ATTN_GATE_Q, q_dim as u32, 0, 0, 0, asum_f, 0.0, 0.0), (q_dim / 256) as u32, v8b, true));
            v8_steps.push(GlStep(o8p, o8push, o8gx, 1, true));
            v8_steps.push(GlStep(pl.op_post_attn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, u32::MAX, 0, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), v8b, 1, true));
            v8_steps.push(GlStep(fg8p, fg8push, fg8gx, 1, true));
            v8_steps.push(GlStep(fu8p, fu8push, fu8gx, 1, false));
            v8_steps.push(GlStep(pl.op_swiglu_q, q4_op_push(GL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, asum_f, 0.0, 0.0), (n_ff / 256) as u32, v8b, true));
            v8_steps.push(GlStep(fd8p, fd8push, fd8gx, 1, true));
            v8_steps.push(GlStep(pl.op_post_ffn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, pl.tap_idx, n_taps as u32, 0, asum_f, cfg.post_norm_eps, cfg.rms_eps), v8b, 1, true));
        }
        let (v8_lm, v8_lm_push, v8_lm_gx) = w_lm.pipe_gemv_m(gpu, &keep, &mut pipes, all_q4k, i_pf_q8, i_pf_sa, i_pf_logits, v8b)?;
        v8_steps.push(GlStep(v8_lm, v8_lm_push.clone(), v8_lm_gx, 1, true));
        v8_steps.push(GlStep(v_am, q4_op_push(GL_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0), v8b, 1, true));
        let v8_items: Vec<Item> = v8_steps.iter().map(|s| Item::Dispatch2(&pipes[s.0], &s.1, s.2, s.3, s.4)).collect();
        let verify8_cmd = gpu.record_items(&v8_items)?;

        // Prefill tail: copy last token's Q8 & scales -> i_q8 / i_sa, then run fast 1-row gemv_kq LM head (HAS_ASUM=false)!
        let (pf_lm_head_pipe, pf_lm_head_push, pf_lm_head_gx) = if w_lm.canon == Canonical::Q4K {
            let (fmt, cb, pb, _) = kernels::layout(w_lm.canon).unwrap();
            let nb = w_lm.k / 256;
            let bufs = [
                &keep[w_lm.ci], &keep[w_lm.pi], &keep[i_q8], &keep[i_sa],
                &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
                &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
            ];
            let p = gpu.new_pipe_sg(
                kernels::KQ_SPV,
                &bufs,
                8,
                256,
                &[(0, fmt), (1, cb), (2, pb), (3, 1u32), (4, 1u32), (5, nb), (7, 0u32)],
                32,
            )?;
            let pi = push_pipe(&mut pipes, p);
            let pc = kernels::PcL4t { n_rows: w_lm.rows, n_blocks: nb };
            (pi, bytemuck::bytes_of(&pc).to_vec(), w_lm.rows.div_ceil(8))
        } else {
            (plm, lmpush, lmgx)
        };
        let pf_copy_q8_pipe = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_COPY_LAST, kv_q8,
                &keep[i_pf_q8], &keep[i_q8], &keep[i_dummy], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            )?,
        );
        let pf_copy_sa_pipe = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_COPY_LAST, kv_q8,
                &keep[i_pf_sa], &keep[i_sa], &keep[i_dummy], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            )?,
        );
        let tree_compact_pipe = push_pipe(
            &mut pipes,
            pipe_glimmer_op(
                gpu, GL_OP_TREE_COMPACT_KV, kv_q8,
                &keep[i_kv_swa], &keep[i_kv_glob], &keep[i_tap_f16], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_pf_frame],
            )?,
        );

        Ok(Self {
            cfg: cfg.clone(),
            ctx,
            swa_ring_len,
            kv_q8,
            pos: 0,
            target_layers,
            attn_bq,
            keep,
            pipes,
            i_raw_emb,
            i_logits,
            i_argmax,
            i_frame,
            i_pf_raw_emb,
            i_pf_q8,
            i_pf_sa,
            i_pf_argmax,
            i_pf_frame,
            i_pf_logits,
            i_tap_f16,
            i_dec_tap_f16,
            i_kv_swa,
            i_kv_glob,
            i_lm_codes,
            i_lm_params,
            lm_canon,
            dec_cmd,
            dec_greedy_cmd,
            verify8_cmd,
            verify16_cmd,
            pf_embd_pipe,
            pf_layers,
            pf_copy_q8_pipe,
            pf_copy_sa_pipe,
            pf_lm_head_pipe,
            pf_lm_head_push,
            pf_lm_head_gx,
            v8_lm_pipe: v8_lm,
            v8_lm_push,
            v8_lm_gx,
            all_q4k,
            pf_logit_scale_pipe: p_sc,
            tree_compact_pipe,
            slot_stride_u32: slot_stride_u32 as u32,
            host_emb: vec![0.0f32; h],
            host_pf_emb: vec![0.0f32; PF_CHUNK * h],
            host_logits: vec![0.0f32; vocab],
            host_pf_logits: vec![0.0f32; VERIFY_B * vocab],
            hist: Vec::new(),
            df_prefix_len: 0,
            last_report: prefix_cache::PrefixReport::default(),
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), gl_kv_snapshot_ident(&g.path))),
        })
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, gl_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3], df2_bytes: u64) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"GLKS");
        const VERSION: u32 = 1;
        let mut w = Vec::with_capacity(8 * 12);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.swa_ring_len as u64,
            self.kv_q8 as u64,
            self.cfg.n_swa_layers() as u64,
            self.cfg.n_global_layers() as u64,
            self.slot_stride_u32 as u64,
            df2_bytes,
        ]) {
            put(v);
        }
        w
    }

    /// Dump live SWA + Global KV (and optional DFlash-2 KV ring) to `<path>.tmp`, then atomically
    /// rename onto `<path>` so the next `serve` / proxy reload resumes without re-prefilling.
    pub fn save_kv_snapshot(
        &self,
        gpu: &Gpu,
        df2: Option<&crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu>,
    ) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let len = self.hist.len().min(self.pos as usize);
        if len < prefix_cache::MIN_ANCHOR_LEN {
            eprintln!("Glimmer: kv snapshot skipped: live history holds only {len} tokens");
            return Ok(false);
        }
        let n_swa = self.cfg.n_swa_layers() as u64;
        let n_glob = self.cfg.n_global_layers() as u64;
        let row_bytes = self.slot_stride_u32 as u64 * 4;
        let swa_rows = (len as u64).min(self.swa_ring_len as u64);
        let swa_layer_bytes = swa_rows * row_bytes;
        let glob_layer_bytes = len as u64 * row_bytes;
        let df2_snap_bytes = df2.map_or(0, |d| d.kv_snapshot_bytes());
        let has_df2_kv = df2.is_some() && self.df_prefix_len > 0 && self.df_prefix_len <= len;
        let stage_bytes = swa_layer_bytes
            .max(glob_layer_bytes)
            .max(if has_df2_kv { df2_snap_bytes } else { 0 })
            .max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident, df2_snap_bytes))?;
        let mut hdr = Vec::with_capacity(32);
        let df_len_saved = if has_df2_kv { self.df_prefix_len as u64 } else { 0 };
        for v in [len as u64, swa_rows, df_len_saved, has_df2_kv as u64] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        out.write_all(&hdr)?;
        out.write_all(bytemuck::cast_slice(&self.hist[..len]))?;

        let swa_stride = self.swa_ring_len as u64 * row_bytes;
        for l in 0..n_swa {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_swa], l * swa_stride, &stage, 0, swa_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..swa_layer_bytes as usize])?;
            out.write_all(&buf[..swa_layer_bytes as usize])?;
        }
        let glob_stride = self.ctx as u64 * row_bytes;
        for l in 0..n_glob {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_glob], l * glob_stride, &stage, 0, glob_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..glob_layer_bytes as usize])?;
            out.write_all(&buf[..glob_layer_bytes as usize])?;
        }
        if has_df2_kv {
            let df = df2.unwrap();
            let mut items = Vec::with_capacity(df.cfg.n_layer * 2);
            df.append_save_kv_items(&stage, &mut items);
            gpu.run_items(&items, 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..df2_snap_bytes as usize])?;
            out.write_all(&buf[..df2_snap_bytes as usize])?;
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Glimmer: wrote kv snapshot {} ({len} tokens, df2={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            has_df2_kv,
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a live KV snapshot saved by the previous process (including optional DFlash-2 ring).
    pub fn restore_kv_snapshot(
        &mut self,
        gpu: &Gpu,
        sc: &Sidecar,
        mut df2: Option<&mut crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu>,
    ) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let df2_snap_bytes = df2.as_deref().map_or(0, |d| d.kv_snapshot_bytes());
        let header = self.kv_snapshot_header(ident, df2_snap_bytes);
        let res = (|| -> Result<(Vec<u32>, usize, bool)> {
            let mut pos = 0usize;
            let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
                let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
                *pos += n;
                Ok(s)
            };
            ensure!(take(&mut pos, header.len())? == header.as_slice(), "written for a different model, context, drafter or KV geometry");
            let read_u64 = |pos: &mut usize| -> Result<u64> {
                Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
            };
            let len = read_u64(&mut pos)? as usize;
            let swa_rows = read_u64(&mut pos)? as usize;
            let df_len_saved = read_u64(&mut pos)? as usize;
            let has_df2_kv = read_u64(&mut pos)? != 0;
            let exp_swa_rows = len.min(self.swa_ring_len as usize);
            ensure!(
                len >= prefix_cache::MIN_ANCHOR_LEN
                    && len <= self.ctx as usize
                    && swa_rows == exp_swa_rows
                    && df_len_saved <= len
                    && (!has_df2_kv || df2.is_some()),
                "invalid snapshot bounds len={len} swa={swa_rows} df={df_len_saved}"
            );
            let tokens: Vec<u32> = take(&mut pos, len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let n_swa = self.cfg.n_swa_layers();
            let n_glob = self.cfg.n_global_layers();
            let row_bytes = self.slot_stride_u32 as usize * 4;
            let swa_layer_bytes = swa_rows * row_bytes;
            let glob_layer_bytes = len * row_bytes;
            let mut swa_slices = Vec::with_capacity(n_swa);
            for _ in 0..n_swa {
                swa_slices.push(take(&mut pos, swa_layer_bytes)?);
            }
            let mut glob_slices = Vec::with_capacity(n_glob);
            for _ in 0..n_glob {
                glob_slices.push(take(&mut pos, glob_layer_bytes)?);
            }
            let df_slice = if has_df2_kv {
                Some(take(&mut pos, df2_snap_bytes as usize)?)
            } else {
                None
            };
            ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

            let swa_stride = self.swa_ring_len as u64 * row_bytes as u64;
            for (l, data) in swa_slices.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_swa], l as u64 * swa_stride, data)?;
            }
            let glob_stride = self.ctx as u64 * row_bytes as u64;
            for (l, data) in glob_slices.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_glob], l as u64 * glob_stride, data)?;
            }
            if let (Some(df), Some(df_bytes)) = (df2.as_deref_mut(), df_slice) {
                df.write_kv_snapshot(gpu, df_bytes)?;
                df.observe_tokens(gpu, sc, &tokens)?;
            }
            Ok((tokens, if has_df2_kv { df_len_saved } else { 0 }, has_df2_kv))
        })();
        match res {
            Ok((tokens, df_len, has_df2)) => {
                let n = tokens.len();
                self.pos = n as u32;
                self.hist = tokens;
                self.df_prefix_len = df_len;
                eprintln!(
                    "Glimmer: restored kv snapshot {} ({n} tokens, df2={has_df2}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / (1u64 << 20) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Glimmer: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.hist.clear();
    }

    pub fn set_pos(&mut self, pos: u32) {
        self.pos = pos;
        let p = (pos as usize).min(self.hist.len());
        self.hist.truncate(p);
    }

    pub fn last_prefix_report(&self) -> prefix_cache::PrefixReport {
        self.last_report.clone()
    }

    /// Longest prefix of `ids` whose KV entries are still valid in the global cache and
    /// the SWA ring, leaving at least one token to prefill for logits. The SWA ring only
    /// keeps `PF_CHUNK` slots beyond the 2,048-token window, so a reused prefix is only
    /// trustworthy while the previous history end is at most `PF_CHUNK` tokens ahead.
    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        reusable_len(&self.hist, ids, PF_CHUNK as usize)
    }

    /// True when the DFlash-2 drafter KV ring already holds valid taps for `[0..reuse)`: either
    /// continuing from the exact end of the previous run, or rewinding before the ring has wrapped.
    pub fn df_can_reuse(&self, reuse: usize, df_window: usize) -> bool {
        reuse > 0
            && (reuse == self.df_prefix_len
                || (reuse < self.df_prefix_len && self.df_prefix_len <= df_window))
    }

    /// Same as `reusable_prefix_len`, accounting for a DFlash-2 drafter's ring window when active.
    pub fn reusable_prefix_len_with_draft(&self, ids: &[u32], df_window: Option<usize>) -> usize {
        let p = self.reusable_prefix_len(ids);
        match df_window {
            Some(win) if !self.df_can_reuse(p, win) => 0,
            _ => p,
        }
    }

    pub fn lm_head_bufs(&self) -> (&Buf, &Buf, Canonical) {
        (&self.keep[self.i_lm_codes], &self.keep[self.i_lm_params], self.lm_canon)
    }

    pub fn verify_tap_f16_buf(&self) -> &Buf {
        &self.keep[self.i_tap_f16]
    }

    pub fn decode_tap_f16_buf(&self) -> &Buf {
        &self.keep[self.i_dec_tap_f16]
    }

    fn write_dec_frame(&self, gpu: &Gpu, pos: u32) -> Result<()> {
        let mut fr = [0u32; 8];
        fr[0] = pos;
        fr[2] = self.cfg.n_swa_layers() as u32;
        fr[4] = self.cfg.n_global_layers() as u32;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&fr))
    }

    fn write_pf_frame(&self, gpu: &Gpu, pos0: u32, n_tok: u32) -> Result<()> {
        let mut fr = [0u32; 8];
        fr[0] = pos0;
        fr[1] = 0;
        fr[2] = self.cfg.n_swa_layers() as u32;
        fr[3] = n_tok;
        fr[4] = self.cfg.n_global_layers() as u32;
        gpu.write_buf(&self.keep[self.i_pf_frame], bytemuck::cast_slice(&fr))
    }

    fn write_pf_tree_frame(&self, gpu: &Gpu, pos0: u32, w: usize, anc_masks: &[u16], depths: &[u8]) -> Result<()> {
        let mut fr = [0u32; 40];
        fr[0] = pos0;
        fr[1] = 0;
        fr[2] = self.cfg.n_swa_layers() as u32;
        fr[3] = (w as u32) | 0x2000_0000;
        fr[4] = self.cfg.n_global_layers() as u32;
        for i in 0..w.min(16) {
            fr[8 + i] = anc_masks[i] as u32;
            fr[24 + i] = depths[i] as u32;
        }
        gpu.write_buf(&self.keep[self.i_pf_frame], bytemuck::cast_slice(&fr))
    }

    /// Compact accepted tree KV slots & tap rows `[pos0 + path[k]] -> [pos0 + k]` and advance `pos`/`hist`.
    pub fn compact_tree_kv(&mut self, gpu: &Gpu, pos0: u32, path: &[usize], accepted_inputs: &[u32]) -> Result<()> {
        anyhow::ensure!(!path.is_empty() && path.len() == accepted_inputs.len() && path[0] == 0, "invalid tree path");
        for w in path.windows(2) {
            anyhow::ensure!(w[1] > w[0], "tree path must be strictly increasing topological order");
        }
        let needs_compact = path.iter().enumerate().any(|(i, &p)| i != p);
        if needs_compact {
            let mut fr = [0u32; 24];
            fr[0] = pos0;
            fr[2] = self.cfg.n_swa_layers() as u32;
            fr[4] = self.cfg.n_global_layers() as u32;
            for (k, &p) in path.iter().enumerate().take(16) {
                fr[8 + k] = p as u32;
            }
            gpu.write_buf(&self.keep[self.i_pf_frame], bytemuck::cast_slice(&fr))?;
            let tap_row_u32 = (self.target_layers.len().max(1) * self.cfg.n_embd as usize / 2) as u32;
            let push = q4_op_push(
                GL_OP_TREE_COMPACT_KV,
                self.swa_ring_len,
                self.ctx,
                self.slot_stride_u32,
                path.len() as u32,
                tap_row_u32,
                0.0,
                0.0,
            );
            let gx = (self.cfg.n_swa_layers() + self.cfg.n_global_layers() + 1) as u32;
            gpu.run_items(&[Item::Dispatch2(&self.pipes[self.tree_compact_pipe], &push, gx, 1, true)], 1)?;
        }
        self.pos = pos0 + path.len() as u32;
        self.hist.truncate(pos0 as usize);
        self.hist.extend_from_slice(accepted_inputs);
        Ok(())
    }

    pub fn step(&mut self, g: &Gguf, gpu: &Gpu, tok: u32) -> Result<&[f32]> {
        if self.pos >= self.ctx {
            bail!("GlimmerGpu: context full (pos={} >= ctx={})", self.pos, self.ctx);
        }
        dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_emb)?;
        gpu.write_buf(&self.keep[self.i_raw_emb], bytemuck::cast_slice(&self.host_emb))?;
        self.write_dec_frame(gpu, self.pos)?;
        gpu.submit_recorded(&self.dec_cmd)?;
        self.hist.truncate(self.pos as usize);
        self.hist.push(tok);
        self.pos += 1;
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut self.host_logits))?;
        Ok(&self.host_logits)
    }

    pub fn step_greedy(&mut self, g: &Gguf, gpu: &Gpu, tok: u32) -> Result<u32> {
        if self.pos >= self.ctx {
            bail!("GlimmerGpu: context full (pos={} >= ctx={})", self.pos, self.ctx);
        }
        dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_emb)?;
        gpu.write_buf(&self.keep[self.i_raw_emb], bytemuck::cast_slice(&self.host_emb))?;
        self.write_dec_frame(gpu, self.pos)?;
        gpu.submit_recorded(&self.dec_greedy_cmd)?;
        self.hist.truncate(self.pos as usize);
        self.hist.push(tok);
        self.pos += 1;
        let mut out = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out[0])
    }

    pub fn verify_block8_greedy(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32; 8]) -> Result<[u32; 8]> {
        if self.pos + 8 > self.ctx {
            bail!("GlimmerGpu: context full in verify_block8 (pos={} + 8 > ctx={})", self.pos, self.ctx);
        }
        let h = self.cfg.n_embd as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_pf_emb[i * h..(i + 1) * h])?;
        }
        gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..8 * h]))?;
        self.write_pf_frame(gpu, self.pos, 8)?;
        gpu.submit_recorded(&self.verify8_cmd)?;
        self.hist.truncate(self.pos as usize);
        self.hist.extend_from_slice(tokens);
        self.pos += 8;
        let mut out = [0u32; 8];
        gpu.read_buf(&self.keep[self.i_pf_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn verify_block16_greedy(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32; VERIFY_B]) -> Result<[u32; VERIFY_B]> {
        if self.pos + VERIFY_B as u32 > self.ctx {
            bail!("GlimmerGpu: context full in verify_block16 (pos={} + 16 > ctx={})", self.pos, self.ctx);
        }
        let h = self.cfg.n_embd as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_pf_emb[i * h..(i + 1) * h])?;
        }
        gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..VERIFY_B * h]))?;
        self.write_pf_frame(gpu, self.pos, VERIFY_B as u32)?;
        gpu.submit_recorded(&self.verify16_cmd)?;
        self.hist.truncate(self.pos as usize);
        self.hist.extend_from_slice(tokens);
        self.pos += VERIFY_B as u32;
        let mut out = [0u32; VERIFY_B];
        gpu.read_buf(&self.keep[self.i_pf_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Verify an 8-node speculative tree in one pass using `verify8_cmd` (same GPU time as linear `verify_block8`).
    /// Caller must follow with [`Self::compact_tree_kv`] to keep the winning path in `[pos0..pos0+n_commit)`.
    pub fn verify_tree8_greedy(
        &mut self,
        g: &Gguf,
        gpu: &Gpu,
        tokens: &[u32; 8],
        anc_masks: &[u16; 8],
        depths: &[u8; 8],
    ) -> Result<[u32; 8]> {
        if self.pos + 8 > self.ctx {
            bail!("GlimmerGpu: context full in verify_tree8 (pos={} + 8 > ctx={})", self.pos, self.ctx);
        }
        let h = self.cfg.n_embd as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_pf_emb[i * h..(i + 1) * h])?;
        }
        gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..8 * h]))?;
        self.write_pf_tree_frame(gpu, self.pos, 8, anc_masks, depths)?;
        gpu.submit_recorded(&self.verify8_cmd)?;
        let mut out = [0u32; 8];
        gpu.read_buf(&self.keep[self.i_pf_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Verify a 16-node speculative tree in one pass using `verify16_cmd`.
    /// Caller must follow with [`Self::compact_tree_kv`] to keep the winning path in `[pos0..pos0+n_commit)`.
    pub fn verify_tree16_greedy(
        &mut self,
        g: &Gguf,
        gpu: &Gpu,
        tokens: &[u32; VERIFY_B],
        anc_masks: &[u16; VERIFY_B],
        depths: &[u8; VERIFY_B],
    ) -> Result<[u32; VERIFY_B]> {
        if self.pos + VERIFY_B as u32 > self.ctx {
            bail!("GlimmerGpu: context full in verify_tree16 (pos={} + 16 > ctx={})", self.pos, self.ctx);
        }
        let h = self.cfg.n_embd as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_pf_emb[i * h..(i + 1) * h])?;
        }
        gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..VERIFY_B * h]))?;
        self.write_pf_tree_frame(gpu, self.pos, VERIFY_B, anc_masks, depths)?;
        gpu.submit_recorded(&self.verify16_cmd)?;
        let mut out = [0u32; VERIFY_B];
        gpu.read_buf(&self.keep[self.i_pf_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn prefill(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32]) -> Result<&[f32]> {
        self.prefill_with_hook(g, gpu, tokens, |_, _, _| Ok(()))
    }

    pub fn prefill_with_hook<F>(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32], on_chunk: F) -> Result<&[f32]>
    where
        F: FnMut(&Buf, usize, u32) -> Result<()>,
    {
        self.prefill_embs_with_hook(g, gpu, tokens, None, on_chunk)
    }

    /// Prefill `tokens` (for the prefix history) with optional pre-computed embedding rows
    /// (`embs[row * n_embd..]`, one row per token) in place of `token_embd` lookups — image rows.
    pub fn prefill_embs_with_hook<F>(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32], embs: Option<&[f32]>, mut on_chunk: F) -> Result<&[f32]>
    where
        F: FnMut(&Buf, usize, u32) -> Result<()>,
    {
        if tokens.is_empty() {
            bail!("GlimmerGpu::prefill: empty tokens");
        }
        let base_pos = self.pos;
        self.hist.truncate(base_pos as usize);
        if tokens.len() == 1 && embs.is_none() {
            let start_pos = self.pos;
            let _ = self.step(g, gpu, tokens[0])?;
            on_chunk(&self.keep[self.i_dec_tap_f16], 1, start_pos)?;
            return Ok(&self.host_logits);
        }
        let h = self.cfg.n_embd as usize;
        let n_ff = self.cfg.n_ff as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let q_dim = nh * self.cfg.head_dim as usize;
        let kv_dim = nkv * self.cfg.head_dim as usize;
        let vocab = self.cfg.vocab_size as usize;
        let n_taps = self.target_layers.len().max(1);
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(PF_CHUNK);
            let is_last = off + chunk == tokens.len();
            let start_pos = self.pos;
            if self.pos + chunk as u32 > self.ctx {
                bail!("GlimmerGpu::prefill: exceeds ctx={}", self.ctx);
            }
            match embs {
                Some(rows) => self.host_pf_emb[..chunk * h].copy_from_slice(&rows[off * h..(off + chunk) * h]),
                None => {
                    for i in 0..chunk {
                        dequant_gguf_row(
                            g, "token_embd.weight", tokens[off + i] as usize,
                            &mut self.host_pf_emb[i * h..(i + 1) * h],
                        )?;
                    }
                }
            }
            gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..chunk * h]))?;
            self.write_pf_frame(gpu, self.pos, chunk as u32)?;

            let m = chunk as u32;
            // Token-tile-major grid: the token tiles of one 64-row weight tile launch consecutively
            // and reuse it from L2. At prefill chunk sizes (up to 256 tokens = 4 token tiles) the
            // default row-major grid streams every weight row once per token tile.
            let swap_grid = m > 64
                && std::env::var("LUNATIC_GLIMMER_PF_SWAP").map(|v| v != "0").unwrap_or(true);
            // 128-token XMX tile above 64 tokens (halves the weight/param loads per output).
            let t128_on = m > 64
                && std::env::var("LUNATIC_GLIMMER_PF_T128").map(|v| v != "0").unwrap_or(true);
            let pc_g = |rows: usize, k: usize| {
                bytemuck::bytes_of(&PcGemm {
                    n_rows: rows as u32,
                    n_blocks: (k / 256) as u32,
                    n_tok: m,
                    pad: u32::from(swap_grid),
                })
                .to_vec()
            };

            let mut steps: Vec<GlStep> = Vec::with_capacity(self.pf_layers.len() * 14 + 6);
            steps.push(GlStep(
                self.pf_embd_pipe,
                q4_op_push(GL_OP_EMBD_NORM_PRE_NORM_Q, h as u32, 0, 0, 0, 0, self.cfg.rms_eps, 0.0),
                m, 1, true,
            ));

            for pl in &self.pf_layers {
                let kv_len = if pl.is_swa { self.swa_ring_len } else { self.ctx };
                let use128 = t128_on && pl.mm128[0] != pl.mm_q;
                let tile = if use128 { 128u32 } else { 64u32 };
                let gy_m = m.div_ceil(tile);
                let mm = |p64: usize, p128: usize, rows: usize, k: usize, bar: bool| -> GlStep {
                    let n = (rows as u32).div_ceil(64);
                    let (gx, gy) = if swap_grid { (gy_m, n) } else { (n, gy_m) };
                    GlStep(if use128 { p128 } else { p64 }, pc_g(rows, k), gx, gy, bar)
                };
                steps.push(mm(pl.mm_q, pl.mm128[0], q_dim, h, true));
                steps.push(mm(pl.mm_k, pl.mm128[1], kv_dim, h, false));
                steps.push(mm(pl.mm_v, pl.mm128[2], kv_dim, h, false));
                steps.push(mm(pl.mm_gate, pl.mm128[3], q_dim, h, false));

                let flags = ((pl.use_rope as u32) << 1) | (pl.is_swa as u32);
                steps.push(GlStep(
                    pl.op_qk_rope,
                    q4_op_push(GL_OP_QK_NORM_ROPE_KV, pl.pool_idx, kv_len, ((nh as u32) << 16) | (nkv as u32), flags, 0, self.cfg.rms_eps, self.cfg.rope_base),
                    (nh + nkv) as u32, m, true,
                ));

                let pc_a = PcFlintAttn {
                    layer: pl.pool_idx, kv_len, n_head: nh as u32, n_kv: nkv as u32,
                    n_swa: if pl.is_swa { self.cfg.n_swa } else { 0 }, split_k: m, scale: attn_scale,
                };
                steps.push(GlStep(pl.op_attn_pf, bytemuck::bytes_of(&pc_a).to_vec(), m.div_ceil(self.attn_bq), nh as u32, true));
                steps.push(GlStep(pl.op_attn_gate_q, q4_op_push(GL_OP_ATTN_GATE_Q, q_dim as u32, 0, 0, 0, 0, 0.0, 0.0), (q_dim / 256) as u32, m, true));

                steps.push(mm(pl.mm_o, pl.mm128[4], h, q_dim, true));
                steps.push(GlStep(pl.op_post_attn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, u32::MAX, 0, 0, 0, self.cfg.post_norm_eps, self.cfg.rms_eps), m, 1, true));

                steps.push(mm(pl.mm_ff_gate, pl.mm128[5], n_ff, h, true));
                steps.push(mm(pl.mm_ff_up, pl.mm128[6], n_ff, h, false));
                steps.push(GlStep(pl.op_swiglu_q, q4_op_push(GL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0), (n_ff / 256) as u32, m, true));

                steps.push(mm(pl.mm_ff_down, pl.mm128[7], h, n_ff, true));
                steps.push(GlStep(pl.op_post_ffn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, pl.tap_idx, n_taps as u32, 0, 0, self.cfg.post_norm_eps, self.cfg.rms_eps), m, 1, true));
            }

            if is_last {
                let q8_u32 = (h / 4) as u32;
                let sa_u32 = (h / 32) as u32;
                steps.push(GlStep(
                    self.pf_copy_q8_pipe,
                    q4_op_push(GL_OP_COPY_LAST, q8_u32, (chunk as u32 - 1) * q8_u32, 0, 0, 0, 0.0, 0.0),
                    q8_u32.div_ceil(256), 1, true,
                ));
                steps.push(GlStep(
                    self.pf_copy_sa_pipe,
                    q4_op_push(GL_OP_COPY_LAST, sa_u32, (chunk as u32 - 1) * sa_u32, 0, 0, 0, 0.0, 0.0),
                    sa_u32.div_ceil(256), 1, false,
                ));
                steps.push(GlStep(self.pf_lm_head_pipe, self.pf_lm_head_push.clone(), self.pf_lm_head_gx, 1, true));
                steps.push(GlStep(
                    self.pf_logit_scale_pipe,
                    q4_op_push(GL_OP_LOGIT_SCALE_SOFTCAP, vocab as u32, 0, 0, 0, 0, self.cfg.logit_scale, self.cfg.final_logit_softcapping),
                    (vocab as u32).div_ceil(256), 1, true,
                ));
            }

            let items: Vec<Item> = steps.iter().map(|s| Item::Dispatch2(&self.pipes[s.0], &s.1, s.2, s.3, s.4)).collect();
            // Split long 52-layer prefill command lists into watchdog-sized batches so a single
            // compute submission stays well under amdgpu's 2 s ring timeout.
            const SUBMIT_ITEMS: usize = 160;
            if items.len() <= SUBMIT_ITEMS {
                gpu.run_items(&items, 1)?;
            } else {
                let chain = gpu.record_chain(&items, SUBMIT_ITEMS)?;
                gpu.submit_chain(&chain)?;
            }
            on_chunk(&self.keep[self.i_tap_f16], chunk, start_pos)?;
            self.pos += m;
            off += chunk;
            self.hist.extend_from_slice(&tokens[off - chunk..off]);
        }

        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut self.host_logits))?;
        Ok(&self.host_logits)
    }

    pub fn sample_next(&self, cfg: &SampleCfg, rng: &mut Rng) -> u32 {
        sample_logits(&self.host_logits, cfg, rng)
    }

    /// Evaluate logits for the final token of `ids` (for `/v1/decisions` & `/v1/systemone`),
    /// reusing the longest valid live prefix.
    pub fn eval_logits(&mut self, g: &Gguf, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        if ids.len() > self.ctx as usize {
            bail!("GlimmerGpu: prompt len {} exceeds ctx {}", ids.len(), self.ctx);
        }
        let reuse = self.reusable_prefix_len(ids);
        self.last_report = prefix_cache::build_simple_report(
            ids, reuse, std::iter::once(self.hist.as_slice()), false, false, false,
        );
        self.df_prefix_len = 0;
        if reuse == 0 {
            self.reset();
        } else {
            self.set_pos(reuse as u32);
        }
        let logits = self.prefill(g, gpu, &ids[reuse..])?.to_vec();
        Ok(logits)
    }

    /// Run one segmented read-only suffix batch `[0..sub_n)` (with `i_pf_raw_emb` and `i_pf_frame`
    /// already populated), returning `(question_idx, logits)` for each segment's final token.
    fn run_prefill_segmented(
        &mut self,
        gpu: &Gpu,
        sub_n: usize,
        n_segs: u32,
        max_seg_len: u32,
        seg_last_tok: &[(usize, usize)],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        let h = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_ff = self.cfg.n_ff as usize;
        let vocab = self.cfg.vocab_size as usize;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let n_taps = self.target_layers.len().max(1);

        let m = sub_n as u32;
        let swap_grid = m > 64
            && std::env::var("LUNATIC_GLIMMER_PF_SWAP").map(|v| v != "0").unwrap_or(true);
        let t128_on = m > 64
            && std::env::var("LUNATIC_GLIMMER_PF_T128").map(|v| v != "0").unwrap_or(true);
        let pc_g = |rows: usize, k: usize| {
            bytemuck::bytes_of(&PcGemm {
                n_rows: rows as u32,
                n_blocks: (k / 256) as u32,
                n_tok: m,
                pad: u32::from(swap_grid),
            })
            .to_vec()
        };
        struct GlStep3(usize, Vec<u8>, u32, u32, u32, bool);

        let mut steps: Vec<GlStep3> = Vec::with_capacity(self.pf_layers.len() * 14 + 2);
        steps.push(GlStep3(
            self.pf_embd_pipe,
            q4_op_push(GL_OP_EMBD_NORM_PRE_NORM_Q, h as u32, 0, 0, 0, 0, self.cfg.rms_eps, 0.0),
            m, 1, 1, true,
        ));

        let n_layers = self.pf_layers.len();
        for (li, pl) in self.pf_layers.iter().enumerate() {
            let kv_len = if pl.is_swa { self.swa_ring_len } else { self.ctx };
            let use128 = t128_on && pl.mm128[0] != pl.mm_q;
            let gy_m = m.div_ceil(if use128 { 128u32 } else { 64u32 });
            let mm = |p64: usize, p128: usize, rows: usize, k: usize, bar: bool| -> GlStep3 {
                let n = (rows as u32).div_ceil(64);
                let (gx, gy) = if swap_grid { (gy_m, n) } else { (n, gy_m) };
                GlStep3(if use128 { p128 } else { p64 }, pc_g(rows, k), gx, gy, 1, bar)
            };
            steps.push(mm(pl.mm_q, pl.mm128[0], q_dim, h, true));
            steps.push(mm(pl.mm_k, pl.mm128[1], kv_dim, h, false));
            steps.push(mm(pl.mm_v, pl.mm128[2], kv_dim, h, false));
            steps.push(mm(pl.mm_gate, pl.mm128[3], q_dim, h, false));

            let flags = ((pl.use_rope as u32) << 1) | (pl.is_swa as u32);
            steps.push(GlStep3(
                pl.op_qk_rope,
                q4_op_push(GL_OP_QK_NORM_ROPE_KV, pl.pool_idx, kv_len, ((nh as u32) << 16) | (nkv as u32), flags, 0, self.cfg.rms_eps, self.cfg.rope_base),
                (nh + nkv) as u32, m, 1, true,
            ));

            let pc_a = PcFlintAttn {
                layer: pl.pool_idx, kv_len, n_head: nh as u32, n_kv: nkv as u32,
                n_swa: if pl.is_swa { self.cfg.n_swa } else { 0 }, split_k: m, scale: attn_scale,
            };
            steps.push(GlStep3(
                pl.op_attn_pf,
                bytemuck::bytes_of(&pc_a).to_vec(),
                max_seg_len.div_ceil(self.attn_bq),
                nh as u32,
                n_segs,
                true,
            ));
            steps.push(GlStep3(pl.op_attn_gate_q, q4_op_push(GL_OP_ATTN_GATE_Q, q_dim as u32, 0, 0, 0, 0, 0.0, 0.0), (q_dim / 256) as u32, m, 1, true));

            steps.push(mm(pl.mm_o, pl.mm128[4], h, q_dim, true));
            steps.push(GlStep3(pl.op_post_attn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, u32::MAX, 0, 0, 0, self.cfg.post_norm_eps, self.cfg.rms_eps), m, 1, 1, true));

            steps.push(mm(pl.mm_ff_gate, pl.mm128[5], n_ff, h, true));
            steps.push(mm(pl.mm_ff_up, pl.mm128[6], n_ff, h, false));
            steps.push(GlStep3(pl.op_swiglu_q, q4_op_push(GL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0), (n_ff / 256) as u32, m, 1, true));

            steps.push(mm(pl.mm_ff_down, pl.mm128[7], h, n_ff, true));
            let last_asum = if li + 1 == n_layers { u32::from(self.all_q4k) } else { 0 };
            steps.push(GlStep3(pl.op_post_ffn, q4_op_push(GL_OP_POST_NORM_RES_PRE_NORM_Q, h as u32, pl.tap_idx, n_taps as u32, 0, last_asum, self.cfg.post_norm_eps, self.cfg.rms_eps), m, 1, 1, true));
        }

        let items: Vec<Item> = steps
            .iter()
            .map(|s| {
                if s.4 > 1 {
                    Item::Dispatch3(&self.pipes[s.0], &s.1, s.2, s.3, s.4, s.5)
                } else {
                    Item::Dispatch2(&self.pipes[s.0], &s.1, s.2, s.3, s.5)
                }
            })
            .collect();
        const SUBMIT_ITEMS: usize = 160;
        if items.len() <= SUBMIT_ITEMS {
            gpu.run_items(&items, 1)?;
        } else {
            let chain = gpu.record_chain(&items, SUBMIT_ITEMS)?;
            gpu.submit_chain(&chain)?;
        }

        // Batched 8-row LM head: reads output.weight once per 8 segments instead of once per segment.
        let q8_row_bytes = h as u64;
        let sa_row_bytes = ((h / 32) * 4 * if self.all_q4k { 2 } else { 1 }) as u64;
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcapping;
        let mut out = Vec::with_capacity(seg_last_tok.len());
        for chunk in seg_last_tok.chunks(8) {
            let mut head_items: Vec<Item> = Vec::with_capacity(chunk.len() * 2 + 1);
            for (j, &(_, last_tok)) in chunk.iter().enumerate() {
                if last_tok != j {
                    head_items.push(Item::Copy(
                        &self.keep[self.i_pf_q8],
                        last_tok as u64 * q8_row_bytes,
                        &self.keep[self.i_pf_q8],
                        j as u64 * q8_row_bytes,
                        q8_row_bytes,
                    ));
                    head_items.push(Item::Copy(
                        &self.keep[self.i_pf_sa],
                        last_tok as u64 * sa_row_bytes,
                        &self.keep[self.i_pf_sa],
                        j as u64 * sa_row_bytes,
                        sa_row_bytes,
                    ));
                }
            }
            head_items.push(Item::Dispatch2(
                &self.pipes[self.v8_lm_pipe],
                &self.v8_lm_push,
                self.v8_lm_gx,
                1,
                true,
            ));
            gpu.run_items(&head_items, 1)?;
            let k = chunk.len();
            gpu.read_buf_at(
                &self.keep[self.i_pf_logits],
                0,
                bytemuck::cast_slice_mut(&mut self.host_pf_logits[..k * vocab]),
            )?;
            for (j, &(qi, _)) in chunk.iter().enumerate() {
                let row = &mut self.host_pf_logits[j * vocab..(j + 1) * vocab];
                if scale != 1.0 || cap > 0.0 {
                    for v in row.iter_mut() {
                        let mut x = *v * scale;
                        if cap > 0.0 {
                            x = cap * (x / cap).tanh();
                        }
                        *v = x;
                    }
                }
                out.push((qi, row.to_vec()));
            }
        }
        Ok(out)
    }

    /// Evaluate a shared `prefix` plus independent `suffixes` via read-only segmented prefill
    /// batching (all segments share `[0..prefix.len())` KV without cross-segment visibility).
    pub fn eval_logits_batch(
        &mut self,
        g: &Gguf,
        gpu: &Gpu,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        for suf in suffixes {
            if prefix.len() + suf.len() > self.ctx as usize {
                bail!("Glimmer prefix+suffix exceeds ctx {}", self.ctx);
            }
        }
        if prefix.is_empty() || suffixes.len() == 1 {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let logits = self.eval_logits(g, gpu, &full)?;
                total_cached += self.last_report.restored_tokens;
                out.push(logits);
            }
            return Ok((out, total_cached));
        }

        const PF_MAX_SEGS: usize = 256;
        let pos0 = prefix.len();
        let swa_free = (self.swa_ring_len as usize).saturating_sub(self.cfg.n_swa as usize);
        let eff_cap = PF_CHUNK.min(swa_free).min(self.ctx as usize - pos0);

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut cur_sub: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if eff_cap == 0 || suf.len() > eff_cap {
                seq_indices.push(i);
                continue;
            }
            if !cur_sub.is_empty() && (cur_toks + suf.len() > eff_cap || cur_sub.len() >= PF_MAX_SEGS) {
                batches.push(std::mem::take(&mut cur_sub));
                cur_toks = 0;
            }
            cur_toks += suf.len();
            cur_sub.push(i);
        }
        if !cur_sub.is_empty() {
            batches.push(cur_sub);
        }

        let multi_batches: Vec<Vec<usize>> = batches
            .into_iter()
            .filter_map(|b| {
                if b.len() == 1 {
                    seq_indices.extend(b);
                    None
                } else {
                    Some(b)
                }
            })
            .collect();

        let mut total_cached = 0usize;
        if !multi_batches.is_empty() {
            // Prime/restore prefix ONCE before running all segmented sub-batches.
            let _ = self.prime_prefix(g, gpu, prefix)?;
            self.df_prefix_len = 0;
            let h = self.cfg.n_embd as usize;
            let n_swa_l = self.cfg.n_swa_layers() as u32;
            let n_glob_l = self.cfg.n_global_layers() as u32;

            for batch in multi_batches {
                let sub_n: usize = batch.iter().map(|&qi| suffixes[qi].len()).sum();
                let n_segs = batch.len() as u32;
                let mut frame = vec![0u32; 8 + sub_n + batch.len() * 4];
                frame[0] = pos0 as u32;
                frame[2] = n_swa_l;
                frame[3] = (sub_n as u32) | 0x4000_0000u32;
                frame[4] = n_glob_l;
                frame[5] = n_segs;
                frame[6] = (8 + sub_n) as u32;

                let mut cur_off = 0usize;
                let mut max_seg_len = 0u32;
                let mut seg_last_tok = Vec::with_capacity(batch.len());
                for (si, &qi) in batch.iter().enumerate() {
                    let suf = suffixes[qi];
                    for (ti, &tok) in suf.iter().enumerate() {
                        let g_tok = cur_off + ti;
                        dequant_gguf_row(
                            g,
                            "token_embd.weight",
                            tok as usize,
                            &mut self.host_pf_emb[g_tok * h..(g_tok + 1) * h],
                        )?;
                        frame[8 + g_tok] = (pos0 + ti) as u32;
                    }
                    let stab = 8 + sub_n + si * 4;
                    frame[stab] = cur_off as u32;
                    frame[stab + 1] = suf.len() as u32;
                    max_seg_len = max_seg_len.max(suf.len() as u32);
                    seg_last_tok.push((qi, cur_off + suf.len() - 1));
                    cur_off += suf.len();
                }

                gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..sub_n * h]))?;
                gpu.write_buf(&self.keep[self.i_pf_frame], bytemuck::cast_slice(&frame))?;
                for (qi, logits) in self.run_prefill_segmented(gpu, sub_n, n_segs, max_seg_len, &seg_last_tok)? {
                    results[qi] = Some(logits);
                    total_cached += pos0;
                }
                // Prefix `[0..pos0)` KV stayed intact; live cursor stays at `pos0`.
                self.pos = pos0 as u32;
                self.hist.truncate(pos0);
            }
        }

        for qi in seq_indices {
            let suf = suffixes[qi];
            let mut full = Vec::with_capacity(prefix.len() + suf.len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suf);
            let logits = self.eval_logits(g, gpu, &full)?;
            total_cached += self.last_report.restored_tokens;
            results[qi] = Some(logits);
        }

        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    /// Prime the live prefix for decision batches (`allow_exact = true`: reuses an exact
    /// prefix match without re-prefilling its final token).
    pub fn prime_prefix(&mut self, g: &Gguf, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            self.reset();
            return Ok(0);
        }
        let reuse = if self.hist.len() >= prefix.len() && self.hist[..prefix.len()] == *prefix {
            prefix.len()
        } else {
            self.reusable_prefix_len(prefix)
        };
        if reuse == 0 {
            self.reset();
        } else {
            self.set_pos(reuse as u32);
        }
        if reuse < prefix.len() {
            let _ = self.prefill(g, gpu, &prefix[reuse..])?;
        }
        self.last_report = prefix_cache::build_simple_report(
            prefix, reuse, std::iter::once(self.hist.as_slice()), false, false, false,
        );
        Ok(reuse)
    }

    fn prefill_embs(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32], embs: Option<&[f32]>) -> Result<&[f32]> {
        self.prefill_embs_with_hook(g, gpu, tokens, embs, |_, _, _| Ok(()))
    }

    /// Expand multimodal segments into prefix-history ids and embedding rows. Text rows embed via
    /// `token_embd`; image rows carry the projector output and enter `hist` as an FNV-1a digest of
    /// their embeddings (mod vocab), so prefix reuse never matches a different image at that position.
    fn mm_rows(&self, g: &Gguf, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<u32>, Vec<f32>)> {
        let h = self.cfg.n_embd as usize;
        let mut ids = Vec::new();
        let mut embs = Vec::new();
        let mut row = vec![0.0f32; h];
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(toks) => {
                    for &tok in *toks {
                        if tok as usize >= self.cfg.vocab_size as usize {
                            bail!("invalid Glimmer token {tok}");
                        }
                        dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut row)?;
                        embs.extend_from_slice(&row);
                        ids.push(tok);
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * h {
                        bail!("Glimmer image embedding dim mismatch: {} vs {}*{h}", img.embds.len(), img.n_tokens);
                    }
                    let mut digest = 0xcbf29ce484222325u64;
                    for b in bytemuck::cast_slice::<f32, u8>(&img.embds) {
                        digest = (digest ^ u64::from(*b)).wrapping_mul(0x100000001b3);
                    }
                    let digest = (digest % u64::from(self.cfg.vocab_size)) as u32;
                    ids.extend(std::iter::repeat_n(digest, img.n_tokens));
                    embs.extend_from_slice(&img.embds);
                }
            }
        }
        if ids.is_empty() {
            bail!("empty multimodal prompt");
        }
        if ids.len() > self.ctx as usize {
            bail!("GlimmerGpu: multimodal prompt len {} exceeds ctx {}", ids.len(), self.ctx);
        }
        Ok((ids, embs))
    }

    /// Evaluate logits for the final row of a multimodal prompt (for `/v1/decisions` & `/v1/systemone`).
    /// Prefix tokens the current history can supply for a multimodal prompt (same digest ids as
    /// `mm_rows`; cheap — `segs` already carry the ViT embeddings).
    pub fn reusable_prefix_len_mm(&self, g: &Gguf, segs: &[crate::vision::InputSegment<'_>]) -> Result<usize> {
        let (ids, _) = self.mm_rows(g, segs)?;
        Ok(self.reusable_prefix_len(&ids))
    }

    pub fn eval_logits_mm(&mut self, g: &Gguf, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let (ids, embs) = self.mm_rows(g, segs)?;
        let reuse = self.reusable_prefix_len(&ids);
        self.last_report = prefix_cache::build_simple_report(
            &ids, reuse, std::iter::once(self.hist.as_slice()), false, false, false,
        );
        self.df_prefix_len = 0;
        if reuse == 0 {
            self.reset();
        } else {
            self.set_pos(reuse as u32);
        }
        let h = self.cfg.n_embd as usize;
        let logits = self.prefill_embs(g, gpu, &ids[reuse..], Some(&embs[reuse * h..]))?.to_vec();
        Ok((logits, reuse))
    }

    /// Streaming multimodal generation. An optional DFlash-2 drafter runs on the generated text: the
    /// image rows reach the target as embeddings, so its KV/taps come from the committed target taps
    /// (`propose` only embeds generated anchor tokens by id). `serve` passes `None` whenever the
    /// prompt has a reusable prefix, so a repeated image keeps its image-digest prefix cache.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_mm<F>(
        &mut self,
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        df2: Option<&mut crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu>,
        segs: &[crate::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        on_tok: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let (ids, embs) = self.mm_rows(g, segs)?;
        self.generate_stream_embs(g, sc, gpu, df2, &ids, max_new, sample, prediction_tokens, shadow_views, Some(&embs), on_tok)
    }

    fn verify_block_logits(&mut self, g: &Gguf, gpu: &Gpu, tokens: &[u32], w: usize) -> Result<()> {
        if w != 8 && w != VERIFY_B {
            bail!("GlimmerGpu: unsupported verify width {w}");
        }
        if tokens.len() != w {
            bail!("GlimmerGpu: verify width {w} needs {w} tokens, got {}", tokens.len());
        }
        if self.pos as usize + w > self.ctx as usize {
            bail!("GlimmerGpu: context full in verify_block (pos={} + {w} > ctx={})", self.pos, self.ctx);
        }
        let h = self.cfg.n_embd as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut self.host_pf_emb[i * h..(i + 1) * h])?;
        }
        gpu.write_buf(&self.keep[self.i_pf_raw_emb], bytemuck::cast_slice(&self.host_pf_emb[..w * h]))?;
        self.write_pf_frame(gpu, self.pos, w as u32)?;
        gpu.submit_recorded(if w == 8 { &self.verify8_cmd } else { &self.verify16_cmd })?;
        self.hist.truncate(self.pos as usize);
        self.hist.extend_from_slice(tokens);
        self.pos += w as u32;
        let vocab = self.cfg.vocab_size as usize;
        self.host_pf_logits.resize(w * vocab, 0.0);
        gpu.read_buf(&self.keep[self.i_pf_logits], bytemuck::cast_slice_mut(&mut self.host_pf_logits[..w * vocab]))?;
        Ok(())
    }

    /// Streaming text generation: prefix-cache reuse, DFlash-2 (greedy or sampled), and
    /// draft-free `ShadowBurstDrafter` (`BurstEdit` / OpenAI `"prediction"`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        df2: Option<&mut crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu>,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        on_tok: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_stream_embs(g, sc, gpu, df2, prompt, max_new, sample, prediction_tokens, shadow_views, None, on_tok)
    }

    /// `generate_stream` with optional pre-computed embedding rows (`embs[row * n_embd..]`) for image positions.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_embs<F>(
        &mut self,
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        mut df2: Option<&mut crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu>,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        embs: Option<&[f32]>,
        mut on_tok: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let mut rng_state = sample.map(|(s, seed)| (s, Rng::new(seed)));
        let h_embd = self.cfg.n_embd as usize;
        let emb_tail = |from: usize| emb_rows_from(embs, from, h_embd);
        let greedy = rng_state.as_ref().map(|(s, _)| s.is_greedy_plain()).unwrap_or(true);
        let has_pp = rng_state.as_ref().is_some_and(|(s, _)| s.has_presence_penalty());
        let vocab = self.cfg.vocab_size as usize;
        let mut presence = PresencePenalty::from_sample(sample, vocab);
        let mut out = Vec::new();
        if max_new == 0 || prompt.is_empty() {
            self.reset();
            self.df_prefix_len = 0;
            return Ok(out);
        }
        if prompt.iter().any(|&t| t as usize >= vocab) {
            bail!("invalid Glimmer token");
        }
        if prompt.len() > self.ctx as usize {
            bail!("GlimmerGpu: prompt len {} exceeds ctx {}", prompt.len(), self.ctx);
        }
        let reuse = self.reusable_prefix_len(prompt);

        if !has_pp {
            if let Some(df) = df2.as_deref_mut() {
            let prof = std::env::var_os("LUNATIC_GLIMMER_DFLASH_TIMING").is_some();
            let t_prefill = std::time::Instant::now();
            let df_reuse = if self.df_can_reuse(reuse, df.cfg.sliding_window) { reuse } else { 0 };
            self.last_report = prefix_cache::build_simple_report(
                prompt, df_reuse, std::iter::once(self.hist.as_slice()), false, false, false,
            );
            if df_reuse == 0 {
                self.reset();
                df.reset_state(gpu)?;
            } else {
                self.set_pos(df_reuse as u32);
            }
            // Multimodal prompts carry image-digest ids (an FNV hash mod vocab, not real tokens);
            // skip the prompt shortlist upload there so they do not consume dynamic shortlist slots
            // (their KV/taps still reach the drafter through the committed target taps below).
            if embs.is_none() {
                df.observe_tokens(gpu, sc, &prompt[df_reuse..])?;
            }
            let n_taps = df.cfg.target_layers.len();
            let h = self.cfg.n_embd as usize;
            let tap_row_bytes = (n_taps * h * 2) as u64;

            let mut commit_ms = 0.0f64;
            let mut chunks = 0usize;
            let logits = {
                let l = self.prefill_embs_with_hook(g, gpu, &prompt[df_reuse..], emb_tail(df_reuse), |tap_buf, chunk, start_pos| {
                    let tc = std::time::Instant::now();
                    let bytes = chunk as u64 * tap_row_bytes;
                    gpu.run_items(&[Item::Copy(tap_buf, 0, df.taps_buf(), 0, bytes)], 1)?;
                    df.commit_staged_taps(gpu, chunk, start_pos)?;
                    commit_ms += tc.elapsed().as_secs_f64() * 1e3;
                    chunks += 1;
                    Ok(())
                })?;
                l.to_vec()
            };
            if prof {
                eprintln!(
                    "[df2] prefill {} tok ({} reused): {:.1} ms total, {chunks} chunk(s), drafter commit {commit_ms:.1} ms",
                    prompt.len() - df_reuse, df_reuse, t_prefill.elapsed().as_secs_f64() * 1e3
                );
            }
            let first = if greedy {
                argmax(&logits)
            } else {
                let (sc_cfg, rng) = rng_state.as_mut().unwrap();
                sample_logits(&logits, sc_cfg, rng)
            };
            out.push(first);
            if !on_tok(first) || out.len() >= max_new {
                self.df_prefix_len = self.pos as usize;
                return Ok(out);
            }
            df.observe_tokens(gpu, sc, &[first])?;

            let tree_width: usize = std::env::var("LUNATIC_GLIMMER_TREE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if self.lm_canon == Canonical::Q8 { 16 } else { 8 });
            let policy = crate::qwen4_spec::DraftPolicy::new(crate::qwen4_spec::StepCosts::untimed(true), false);
            let mut tree = crate::qwen4_dflash2_gpu::Df2DraftTree::default();
            let mut drafter = ShadowBurstDrafter::new(prompt, prediction_tokens, shadow_views);
            let mut anchor = first;
            let mut anchor_emb = vec![0.0f32; h];
            let mut block = Vec::with_capacity(df.cfg.block_size);
            let mut ema_acc = 4.0f32;
            let mut use_16 = false;
            while out.len() < max_new && self.pos + 8 <= self.ctx {
                let old_pos = self.pos;
                let (path, accepted_inputs, emitted, bonus, is_tree) = if greedy && tree_width >= 8 {
                    let rem = (max_new - out.len()).min((self.ctx - old_pos) as usize);
                    let max_d = rem.saturating_sub(1).min(15);
                    let bp = if max_d >= 2 { drafter.propose(anchor, max_d) } else { None };
                    // Exact OpenAI "prediction" hit (BurstEdit): skip drafter propose (`0 ms`) and verify directly!
                    if let Some(ref b) = bp.as_ref().filter(|b| b.from_prediction && b.tokens.len() >= 5) {
                        let d = b.tokens.len().min(max_d);
                        let w = if d + 1 > 8 && old_pos + 16 <= self.ctx { VERIFY_B } else { 8 };
                        let d = d.min(w - 1);
                        let mut padded = vec![anchor; w];
                        padded[1..1 + d].copy_from_slice(&b.tokens[..d]);
                        let pred = if w == 8 {
                            let mut b8 = [0u32; 8];
                            b8.copy_from_slice(&padded);
                            self.verify_block8_greedy(g, gpu, &b8)?.to_vec()
                        } else {
                            let mut b16 = [0u32; VERIFY_B];
                            b16.copy_from_slice(&padded);
                            self.verify_block16_greedy(g, gpu, &b16)?.to_vec()
                        };
                        let mut a = 0usize;
                        while a < d && pred[a] == padded[a + 1] {
                            a += 1;
                        }
                        let bonus = pred[a];
                        let n_commit = 1 + a;
                        let mut emitted = Vec::with_capacity(n_commit);
                        emitted.extend_from_slice(&padded[1..1 + a]);
                        emitted.push(bonus);
                        ((0..n_commit).collect::<Vec<_>>(), padded[..n_commit].to_vec(), emitted, bonus, false)
                    } else {
                        dequant_gguf_row(g, "token_embd.weight", anchor as usize, &mut anchor_emb)?;
                        let w = if tree_width >= 16 && old_pos + 16 <= self.ctx { VERIFY_B } else { 8 };
                        let burst_alt = bp
                            .as_ref()
                            .filter(|b| !b.tokens.is_empty())
                            .map(|b| (b.tokens.as_slice(), b.match_len));
                        let tp = prof.then(std::time::Instant::now);
                        df.propose_tree(
                            gpu, anchor, &anchor_emb, old_pos, w - 1, &policy, true, true, burst_alt, &mut tree,
                        )?;
                        let propose_ms = tp.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                        let tv = prof.then(std::time::Instant::now);
                        let pred = if w == 8 {
                            let (t8, m8, d8) = pad_df2_tree::<8>(&tree);
                            self.verify_tree8_greedy(g, gpu, &t8, &m8, &d8)?.to_vec()
                        } else {
                            let (t16, m16, d16) = pad_df2_tree::<16>(&tree);
                            self.verify_tree16_greedy(g, gpu, &t16, &m16, &d16)?.to_vec()
                        };
                        let verify_ms = tv.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                        let (path, accepted_inputs, emitted, bonus) = walk_df2_tree_greedy(&tree, &pred);
                        if prof {
                            eprintln!(
                                "[df2] round w={w} nodes={} propose {propose_ms:.1} ms verify {verify_ms:.1} ms -> {} tok",
                                tree.tokens.len(), emitted.len()
                            );
                        }
                        (path, accepted_inputs, emitted, bonus, true)
                    }
                } else {
                    dequant_gguf_row(g, "token_embd.weight", anchor as usize, &mut anchor_emb)?;
                    df.propose_block(gpu, anchor, &anchor_emb, old_pos, &mut block)?;
                    let w = if use_16 && old_pos + 16 <= self.ctx && block.len() >= 16 { 16usize } else { 8usize };
                    let mut padded = vec![*block.last().unwrap_or(&anchor); w];
                    padded[0] = anchor;
                    for i in 0..w.min(block.len()) {
                        padded[i] = block[i];
                    }
                    let d = block.len().saturating_sub(1).min(w - 1);
                    let (n_acc, bonus, emitted) = if greedy {
                        let pred = if w == 8 {
                            let mut b = [0u32; 8];
                            b.copy_from_slice(&padded);
                            self.verify_block8_greedy(g, gpu, &b)?.to_vec()
                        } else {
                            let mut b = [0u32; VERIFY_B];
                            b.copy_from_slice(&padded);
                            self.verify_block16_greedy(g, gpu, &b)?.to_vec()
                        };
                        let mut a = 0usize;
                        while a < d && pred[a] == padded[a + 1] {
                            a += 1;
                        }
                        let bonus = pred[a];
                        let mut emitted = Vec::with_capacity(a + 1);
                        emitted.extend_from_slice(&padded[1..1 + a]);
                        emitted.push(bonus);
                        (a, bonus, emitted)
                    } else {
                        self.verify_block_logits(g, gpu, &padded, w)?;
                        let (sc_cfg, rng) = rng_state.as_mut().unwrap();
                        let scale = self.cfg.logit_scale;
                        let cap = self.cfg.final_logit_softcapping;
                        let mut a = 0usize;
                        let mut bonus = 0u32;
                        let mut emitted = Vec::with_capacity(w);
                        for i in 0..w {
                            let row = &mut self.host_pf_logits[i * vocab..(i + 1) * vocab];
                            if scale != 1.0 || cap > 0.0 {
                                for v in row.iter_mut() {
                                    let mut x = *v * scale;
                                    if cap > 0.0 {
                                        x = cap * (x / cap).clamp(-10.0, 10.0).tanh();
                                    }
                                    *v = x;
                                }
                            }
                            let token = sample_logits(row, sc_cfg, rng);
                            if i < d && padded[i + 1] == token {
                                a += 1;
                                emitted.push(token);
                            } else {
                                bonus = token;
                                emitted.push(token);
                                break;
                            }
                        }
                        (a, bonus, emitted)
                    };
                    let n_commit = 1 + n_acc;
                    ema_acc = ema_acc * 0.65 + (n_commit as f32) * 0.35;
                    if !use_16 && ema_acc >= 5.5 {
                        use_16 = true;
                    } else if use_16 && ema_acc < 4.5 {
                        use_16 = false;
                    }
                    ((0..n_commit).collect::<Vec<_>>(), padded[..n_commit].to_vec(), emitted, bonus, false)
                };

                // Emit tokens first so `n_commit` never overshoots `max_new` or a stop token,
                // keeping `self.pos == self.df_prefix_len` aligned with the client transcript for Turn-2 reuse!
                let mut stop = false;
                let mut kept = 0usize;
                for &tk in &emitted {
                    out.push(tk);
                    kept += 1;
                    if !on_tok(tk) || out.len() >= max_new {
                        stop = true;
                        break;
                    }
                }
                let n_commit = kept.min(path.len()).max(1);
                let tc = prof.then(std::time::Instant::now);
                if is_tree {
                    self.compact_tree_kv(gpu, old_pos, &path[..n_commit], &accepted_inputs[..n_commit])?;
                } else {
                    self.set_pos(old_pos + n_commit as u32);
                }
                let compact_ms = tc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                let tc = prof.then(std::time::Instant::now);
                drafter.push_committed(&accepted_inputs[..n_commit]);
                let bytes = (n_commit as u64) * tap_row_bytes;
                gpu.run_items(&[Item::Copy(self.verify_tap_f16_buf(), 0, df.taps_buf(), 0, bytes)], 1)?;
                df.commit_staged_taps(gpu, n_commit, old_pos)?;
                df.observe_tokens(gpu, sc, &emitted[..kept])?;
                if prof {
                    eprintln!("[df2] post compact {compact_ms:.1} ms commit {:.1} ms", tc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3));
                }
                anchor = bonus;
                if stop {
                    break;
                }
            }
            self.df_prefix_len = self.pos as usize;
            return Ok(out);
            }
        }

        // Non-DFlash: prefix-cache reuse. Greedy uses BurstEdit/lookup; sampled uses the M=1 loop.
        self.last_report = prefix_cache::build_simple_report(
            prompt, reuse, std::iter::once(self.hist.as_slice()), false, false, false,
        );
        self.df_prefix_len = 0;
        if reuse == 0 {
            self.reset();
        } else {
            self.set_pos(reuse as u32);
        }
        let logits = self.prefill_embs(g, gpu, &prompt[reuse..], emb_tail(reuse))?.to_vec();
        let mut next = if greedy {
            argmax(&logits)
        } else {
            let (sc_cfg, rng) = rng_state.as_mut().unwrap();
            sample_penalized(&logits, sc_cfg, rng, &presence)
        };
        presence.record(next);
        out.push(next);
        if !on_tok(next) || out.len() >= max_new {
            return Ok(out);
        }
        if greedy {
            let mut drafter = ShadowBurstDrafter::new(prompt, prediction_tokens, shadow_views);
            let mut governor = SpecGovernor::new();
            governor.reset_for_request();
            let mut anchor = next;
            while out.len() < max_new && self.pos < self.ctx {
                let rem = (max_new - out.len()).min((self.ctx - self.pos) as usize);
                let max_d = rem.saturating_sub(1).min(15);
                let prop = if max_d >= 2 {
                    drafter.propose(anchor, max_d).filter(|bp| {
                        governor.allow_spec(bp)
                            && (bp.from_prediction
                                || bp.locked_cursor
                                || (bp.from_prompt && bp.match_len >= 5 && bp.tokens.len() >= 3)
                                || (bp.match_len >= 10 && bp.consistency >= 0.8))
                    })
                } else {
                    None
                };
                if let Some(bp) = prop {
                    let d = bp.tokens.len().min(max_d);
                    let w = if d + 1 <= 8 { 8usize } else { VERIFY_B };
                    if self.pos as usize + w > self.ctx as usize {
                        let t0 = std::time::Instant::now();
                        let nx = self.step_greedy(g, gpu, anchor)?;
                        governor.record_plain_step(t0.elapsed().as_secs_f64() * 1e3);
                        drafter.push_committed(&[anchor]);
                        out.push(nx);
                        anchor = nx;
                        if !on_tok(anchor) || out.len() >= max_new {
                            break;
                        }
                        continue;
                    }
                    let mut block = vec![anchor; w];
                    if d > 0 {
                        block[1..1 + d].copy_from_slice(&bp.tokens[..d]);
                    }
                    let old_pos = self.pos;
                    let t0 = std::time::Instant::now();
                    let pred = if w == 8 {
                        let mut b = [0u32; 8];
                        b.copy_from_slice(&block);
                        self.verify_block8_greedy(g, gpu, &b)?.to_vec()
                    } else {
                        let mut b = [0u32; VERIFY_B];
                        b.copy_from_slice(&block);
                        self.verify_block16_greedy(g, gpu, &b)?.to_vec()
                    };
                    let mut a = 0usize;
                    while a < d && pred[a] == block[a + 1] {
                        a += 1;
                    }
                    let bonus = pred[a];
                    self.set_pos(old_pos + 1 + a as u32);
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    if a > 0 {
                        governor.record_spec_step(dt, a + 1);
                    } else {
                        governor.record_plain_step(dt);
                    }
                    let mut emitted = Vec::with_capacity(a + 1);
                    emitted.extend_from_slice(&block[1..1 + a]);
                    emitted.push(bonus);
                    drafter.record_outcome(&bp, a, bonus);
                    let mut committed = Vec::with_capacity(1 + a);
                    committed.push(anchor);
                    committed.extend_from_slice(&block[1..1 + a]);
                    drafter.push_committed(&committed);
                    anchor = bonus;
                    let mut stop = false;
                    for &tk in &emitted {
                        out.push(tk);
                        if !on_tok(tk) || out.len() >= max_new {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                } else {
                    let t0 = std::time::Instant::now();
                    let nx = self.step_greedy(g, gpu, anchor)?;
                    governor.record_plain_step(t0.elapsed().as_secs_f64() * 1e3);
                    drafter.push_committed(&[anchor]);
                    out.push(nx);
                    anchor = nx;
                    if !on_tok(anchor) || out.len() >= max_new {
                        break;
                    }
                }
            }
        } else {
            while out.len() < max_new && self.pos < self.ctx {
                let lg = self.step(g, gpu, next)?.to_vec();
                let (sc_cfg, rng) = rng_state.as_mut().unwrap();
                next = sample_penalized(&lg, sc_cfg, rng, &presence);
                presence.record(next);
                out.push(next);
                if !on_tok(next) {
                    break;
                }
            }
        }
        Ok(out)
    }
}

/// Longest prefix of `ids` whose KV entries are live in `hist` (positions `[0..hist.len())`).
/// Leaves at least one token to prefill for logits, and requires the previous history end to be
/// at most `ring_slack` tokens ahead so the SWA ring has not wrapped over the reused window.
fn reusable_len(hist: &[u32], ids: &[u32], ring_slack: usize) -> usize {
    let max_len = ids.len().saturating_sub(1);
    if max_len == 0 || hist.is_empty() {
        return 0;
    }
    let n = max_len.min(hist.len());
    let mut p = 0;
    while p < n && ids[p] == hist[p] {
        p += 1;
    }
    if p == 0 || hist.len() - p > ring_slack {
        0
    } else {
        p
    }
}

/// Pad a `Df2DraftTree` (`1..=W` nodes) to fixed width `W` for `verify_tree{8,16}_greedy`.
pub fn pad_df2_tree<const W: usize>(tree: &crate::qwen4_dflash2_gpu::Df2DraftTree) -> ([u32; W], [u16; W], [u8; W]) {
    let n = tree.tokens.len().min(W);
    let root = tree.tokens.first().copied().unwrap_or(0);
    let mut toks = [root; W];
    let mut masks = [1u16; W];
    let mut depths = [1u8; W];
    for i in 0..n {
        toks[i] = tree.tokens[i];
        masks[i] = tree.anc_masks[i];
        depths[i] = tree.depths[i];
    }
    for i in n..W {
        masks[i] = 1u16 | (1u16 << i);
    }
    (toks, masks, depths)
}

/// Walk `tree` greedily against target predictions `pred[0..W]`, returning
/// `(accepted_path_indices, accepted_input_tokens, emitted_tokens, bonus_tok)`.
pub fn walk_df2_tree_greedy(
    tree: &crate::qwen4_dflash2_gpu::Df2DraftTree,
    pred: &[u32],
) -> (Vec<usize>, Vec<u32>, Vec<u32>, u32) {
    let n = tree.tokens.len().min(pred.len());
    let mut path = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n);
    let mut emitted = Vec::with_capacity(n);
    let mut cur = 0usize;
    path.push(0);
    inputs.push(tree.tokens[0]);
    loop {
        let tok = pred[cur];
        let mut next_node = None;
        for c in (cur + 1)..n {
            if tree.parents[c] as usize == cur && tree.tokens[c] == tok {
                next_node = Some(c);
                break;
            }
        }
        emitted.push(tok);
        if let Some(c) = next_node {
            path.push(c);
            inputs.push(tok);
            cur = c;
        } else {
            return (path, inputs, emitted, tok);
        }
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::reusable_len;

    #[test]
    fn reuses_extended_conversation_prefix() {
        let hist = [1u32, 2, 3, 4];
        let ids = [1u32, 2, 3, 4, 5, 6];
        assert_eq!(reusable_len(&hist, &ids, 256), 4);
    }

    #[test]
    fn caps_at_last_prompt_token() {
        let hist = [1u32, 2, 3];
        assert_eq!(reusable_len(&hist, &hist, 256), 2);
        assert_eq!(reusable_len(&hist, &[1, 2, 3, 9], 256), 3);
    }

    #[test]
    fn misses_on_divergence_or_empty() {
        assert_eq!(reusable_len(&[1, 2, 3], &[1, 9, 3, 4], 256), 1);
        assert_eq!(reusable_len(&[1, 2, 3], &[9, 2, 3, 4], 256), 0);
        assert_eq!(reusable_len(&[], &[1, 2], 256), 0);
        assert_eq!(reusable_len(&[1, 2], &[1], 256), 0);
    }

    #[test]
    fn rejects_prefix_whose_swa_ring_wrapped() {
        let hist: Vec<u32> = (0..600).collect();
        assert_eq!(reusable_len(&hist, &hist, 256), 599);
        assert_eq!(reusable_len(&hist[..400], &hist, 256), 400);
        let mut ids: Vec<u32> = (0..300).collect();
        ids.extend([99, 98]);
        assert_eq!(reusable_len(&hist, &ids, 256), 0);
    }
}
