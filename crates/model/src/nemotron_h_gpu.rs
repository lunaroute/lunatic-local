//! GPU execution engine for NVIDIA Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`):
//! - **Mamba-2 SSM layers** with causal 1D conv + dual-bank ping-pong persistent state (`M=1` / `M=2`)
//!   and read-only segmented mode for `eval_logits_batch`.
//! - **NoPE GQA Attention** with Split-K decode and FlashAttention-2 prefill / segmented `eval_logits_batch`.
//! - **ReLU² Dense MLP, MoE, and LatentMoE** with `BK=32`, locked `BN=32` MoE prefill (`nemotron_h_moe_mm`),
//!   and locked `(64, 64)` dense prefill (`qwen4_mm`) preserving exact `BAT = 100.0` batch invariance.
//! - **Optional MTP (`nextn`)** from inline trunk layers or external `mtp-*.gguf` sidecar, with mean-subtracted
//!   `LayerNorm` (`shared_head_norm`), `M=2` verify, and dual-bank Mamba-2 ping-pong state rollback.

use crate::burst_draft::{ShadowBurstDrafter, SpecGovernor};
use crate::flint::{read_expert_scales, read_weight_scale_scalar};
use crate::nemotron_h::{NemotronHConfig, NemotronHLayerKind};
use crate::sample::{argmax, sample_penalized, PresencePenalty, Rng, SampleCfg};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use std::io::Write as _;
use std::path::{Path, PathBuf};

fn nh_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}
use kernels::gemv_generic_pipe;
use kernels::inkling::{
    ink_op_push, pipe_id_misc_m_tab_rows, pipe_ink_op_m, pipe_kq_contig_m, pipe_nvfp4_id_m_opt,
    PcIdMisc, PcNvfp4Id, PcQ8, MISC_F32, OP_GEMV_F32,
};
use kernels::nemotron_h::{
    nh_op_push, pipe_nh_attn, pipe_nh_moe_mm, pipe_nh_op, pipe_nh_ssd_chunk, PcNhAttn, PcNhMoeMm,
    NH_MOE_BM, NH_MOE_BN, NH_OP_ARGMAX_ROWS, NH_OP_GROUPED_RMSNORM, NH_OP_KV_WRITE,
    NH_OP_LAYERNORM, NH_OP_MAMBA2_CONV_SILU, NH_OP_MAMBA2_SSM_SCAN, NH_OP_MOE_COMBINE_ADD,
    NH_OP_MOE_DEDUP_M, NH_OP_MOE_SORT_TILES, NH_OP_MTP_EH_CONCAT, NH_OP_PACK_OR_ADD,
    NH_OP_RELU2_ACT, NH_OP_RES_ADD_RMSNORM_F16, NH_OP_RES_ADD_RMSNORM_Q8, NH_OP_RMSNORM_F16,
    NH_OP_RMSNORM_Q8, NH_OP_ROUTER_SIGMOID_TOPK,
};
#[cfg(target_os = "macos")]
use kernels::qwen4::pipe_q4_mm_q8;
use kernels::qwen4::{
    canonical_misc_fmt, canonical_mm_fmt, canonical_moe_fmt, canonical_needs_iq_tab, pipe_q4_mm_acc,
    pipe_q4_op, pipe_q8_m_opt_rows, q4_op_push, PcQ4Mm, Q4_OP_GEMV_BF16,
};
use kernels::tables_u32;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

fn alloc_bytes(bufs: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4))?;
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

fn upload_u32(bufs: &mut Vec<Buf>, gpu: &Gpu, data: &[u32]) -> Result<usize> {
    let idx = alloc_u32(bufs, gpu, data.len())?;
    if !data.is_empty() {
        gpu.write_buf(&bufs[idx], bytemuck::cast_slice(data))?;
    }
    Ok(idx)
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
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

fn find_tensor<'a>(
    prim_g: &'a Gguf,
    prim_sc: &'a Sidecar,
    sec_g: Option<&'a Gguf>,
    sec_sc: Option<&'a Sidecar>,
    name: &str,
) -> Result<(&'a Gguf, &'a Sidecar)> {
    if prim_sc.tensor(name).is_some() {
        return Ok((prim_g, prim_sc));
    }
    if let (Some(g2), Some(sc2)) = (sec_g, sec_sc) {
        if sc2.tensor(name).is_some() {
            return Ok((g2, sc2));
        }
    }
    bail!("missing sidecar tensor {name}");
}

#[derive(Clone, Copy)]
struct NhQuantCtx<'a> {
    i_dummy: usize,
    i_zero_id: usize,
    i_one_f32: usize,
    i_tab: usize,
    i_dense_dedup: &'a [usize], // [0] unused, [m] = dense dedup for M = m
}

struct NhDenseW {
    ci: usize,
    pi: usize,
    i_ws: usize, // [1] f32 weight_scale for NVFP4
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl NhDenseW {
    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
        convert_f32_to_f16: bool,
    ) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let ws_val = if canon == Canonical::Nvfp4 {
            read_weight_scale_scalar(g, name)?
        } else {
            1.0
        };
        let i_ws = upload_f32(keep, gpu, &[ws_val])?;
        if canon == Canonical::F32 && convert_f32_to_f16 {
            let vals = dequant_gguf_f32(g, name)?;
            let mut f16v: Vec<u16> = Vec::with_capacity(vals.len());
            for v in vals {
                f16v.push(half::f16::from_f32(v).to_bits());
            }
            let bytes: &[u8] = bytemuck::cast_slice(&f16v);
            let len = (bytes.len() as u64).next_multiple_of(4).max(4);
            let b = gpu.alloc(len)?;
            gpu.write_buf(&b, bytes)?;
            keep[ci] = b;
            return Ok(Self {
                ci,
                pi: i_dummy,
                i_ws,
                canon: Canonical::F16,
                k,
                rows,
            });
        }
        Ok(Self {
            ci,
            pi,
            i_ws,
            canon,
            k,
            rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_decode(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        qctx: NhQuantCtx,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        let two_rows = self.rows >= 256 && self.k <= 2048;
        match self.canon {
            Canonical::Nvfp4 => {
                anyhow::ensure!(
                    m == 1 || self.k <= 2304,
                    "NhDenseW NVFP4 decode M={m} with k={} > 2304 should use MM fallback",
                    self.k
                );
                let use_swar = m == 1 && self.k <= 2048;
                let ids_buf = if m == 1 { qctx.i_zero_id } else { qctx.i_dense_dedup[m as usize] };
                let apply_rw = if m == 1 { 0 } else { 1 };
                let p = pipe_nvfp4_id_m_opt(
                    gpu,
                    m,
                    use_swar,
                    two_rows && m == 1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_buf],
                    &keep[self.i_ws],
                    &keep[qctx.i_one_f32],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: if m > 1 { self.k / 4 } else { 0 },
                    sa_stride: if m > 1 { self.k / 32 } else { 0 },
                    apply_rw,
                };
                let rpg = if two_rows && m == 1 { 16 } else { 8 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(rpg), 1))
            }
            Canonical::Q8 => {
                let one_row = self.rows <= 512 && self.k >= 2048;
                let q8_two_rows = cfg!(target_os = "macos") && !one_row && self.rows >= 512;
                let p = pipe_q8_m_opt_rows(
                    gpu,
                    m,
                    one_row,
                    q8_two_rows,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[out],
                )?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row {
                    self.rows
                } else if q8_two_rows {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let p = pipe_kq_contig_m(
                    gpu,
                    self.canon,
                    m,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[out],
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Bf16 | Canonical::F16 if x_f32 != qctx.i_dummy => {
                let d = &keep[qctx.i_dummy];
                let one_row = self.rows <= 256 && self.k >= 1024;
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::F32 if x_f32 != qctx.i_dummy => {
                let d = &keep[qctx.i_dummy];
                let one_row = self.rows <= 256;
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, 0, one_row as u32, self.k, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            other if canonical_misc_fmt(other).is_some() || other == Canonical::F32 => {
                // On macOS Metal, `M >= 3` dense IQ4_NL MTP/burst verify is ~1.3-1.6x faster via
                // hardware matrix `pipe_q4_mm_q8` (`64x8` simdgroup_matrix on M1-M4; `32x8`/`64x8`
                // `matmul2d(16, 8, 64)` NAX on M5+) than scalar-ALU `gemv_id_misc`.
                #[cfg(target_os = "macos")]
                if other == Canonical::Iq4Nl && (3..=8).contains(&m) && self.rows >= 512 && self.k % 32 == 0 {
                    let bm = if gpu.has_nax() && self.rows < 2048 { 32u32 } else { 64u32 };
                    let p = pipe_q4_mm_q8(
                        gpu,
                        canonical_mm_fmt(other),
                        0,
                        bm,
                        8,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[out],
                        &keep[qctx.i_tab],
                        &keep[sa],
                    )?;
                    let pc = PcQ4Mm { m: self.rows, n: m, k: self.k, split_k: 1, hc: 1 };
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(bm), 1));
                }
                let fmt = canonical_misc_fmt(other).unwrap_or(MISC_F32);
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let misc_two_rows = cfg!(target_os = "macos")
                    && matches!(other, Canonical::Q5_0 | Canonical::Q4_0 | Canonical::Q4_1 | Canonical::Iq4Nl)
                    && self.rows >= 512
                    && m <= 4;
                let gx = if misc_two_rows {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                if m > 1 {
                    let p = pipe_id_misc_m_tab_rows(
                        gpu,
                        fmt,
                        m,
                        misc_two_rows,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_dense_dedup[m as usize]],
                        &keep[qctx.i_one_f32],
                        &keep[out],
                        &keep[qctx.i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: self.k / 4,
                        sa_stride: self.k / 32,
                        apply_rw: 1,
                    };
                    Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
                } else {
                    let p = pipe_id_misc_m_tab_rows(
                        gpu,
                        fmt,
                        1,
                        misc_two_rows,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_zero_id],
                        &keep[qctx.i_one_f32],
                        &keep[out],
                        &keep[qctx.i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: 0,
                        sa_stride: 0,
                        apply_rw: 0,
                    };
                    Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
                }
            }
            other if m == 1 && x_f32 != qctx.i_dummy => {
                let (p, push, gx) = gemv_generic_pipe(
                    gpu,
                    other,
                    self.rows,
                    self.k,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[x_f32],
                    &keep[out],
                    &keep[q8],
                    &keep[sa],
                    &keep[qctx.i_tab],
                )?;
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            other => bail!("NhDenseW::pipe_decode unsupported quant {other:?} (m={m})"),
        }
    }

    /// Locked `(bm=64, bn=64)` prefill / `eval_logits_batch` matmul (`BAT = 100.0`).
    fn pipe_mm_locked(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        x_f16: &Buf,
        out_buf: &Buf,
        out_f16: bool,
        i_tab: usize,
    ) -> Result<(usize, u32, u32)> {
        let fmt = canonical_mm_fmt(self.canon);
        let aux = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else if canonical_needs_iq_tab(self.canon) {
            &keep[i_tab]
        } else {
            &keep[self.i_ws]
        };
        let (bm, bn) = mm_tile(gpu);
        let p = pipe_q4_mm_acc(
            gpu,
            fmt,
            true,
            u32::from(out_f16),
            bm,
            bn,
            false,
            &keep[self.ci],
            &keep[self.pi],
            x_f16,
            out_buf,
            aux,
            &keep[self.i_ws],
        )?;
        Ok((push_pipe(pipes, p), self.rows, self.k))
    }
}

struct NhExpsW {
    ci: usize,
    pi: usize,
    i_ws: usize, // [n_expert] f32 scales
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl NhExpsW {
    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
        n_exp: usize,
    ) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims[1] as u32;
        let scales = read_expert_scales(g, name, n_exp)?;
        let i_ws = upload_f32(keep, gpu, &scales)?;
        Ok(Self { ci, pi, i_ws, canon, k, rows })
    }

    fn moe_fmt(&self) -> u32 {
        canonical_moe_fmt(self.canon)
    }

    /// Decode GEMV for `m=1` (direct `ids`) or `m=2` (deduped via `NH_OP_MOE_DEDUP_M`,
    /// where `q8` is replicated into `q8_rep` when `apply_rw == 1` with `i_ones_rw`).
    #[allow(clippy::too_many_arguments)]
    fn pipe_decode_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        q8: usize,
        sa: usize,
        ids_or_dedup: usize,
        rw: usize,
        out: usize,
        is_down: bool,
        k_exp: u32,
        qctx: NhQuantCtx,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        let apply_rw = u32::from(is_down || m > 1);
        match self.canon {
            Canonical::Nvfp4 => {
                anyhow::ensure!(
                    m == 1 || self.k <= 2304,
                    "NhExpsW NVFP4 decode M={m} with k={} > 2304 must use moe_mm fallback",
                    self.k
                );
                let two_rows = self.k <= 512 && self.rows * k_exp >= 2048;
                let p = pipe_nvfp4_id_m_opt(
                    gpu,
                    m,
                    m == 1,
                    two_rows && m == 1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    &keep[self.i_ws],
                    &keep[rw],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: if apply_rw != 0 { self.k / 4 } else { 0 },
                    sa_stride: if apply_rw != 0 { self.k / 32 } else { 0 },
                    apply_rw,
                };
                let gx = if two_rows && m == 1 {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, m * k_exp))
            }
            other if canonical_misc_fmt(other).is_some() || other == Canonical::F32 => {
                let fmt = canonical_misc_fmt(other).unwrap_or(MISC_F32);
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let misc_two_rows = cfg!(target_os = "macos")
                    && matches!(other, Canonical::Q5_0 | Canonical::Q8 | Canonical::Q4_0 | Canonical::Q4_1 | Canonical::Iq4Nl)
                    && self.rows >= 512
                    && m <= 4;
                let gx = if misc_two_rows {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                let p = pipe_id_misc_m_tab_rows(
                    gpu,
                    fmt,
                    m,
                    misc_two_rows,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    &keep[rw],
                    &keep[out],
                    &keep[qctx.i_tab],
                )?;
                let pc = PcIdMisc {
                    n_rows: self.rows,
                    n_blocks: nb,
                    act_stride_u32: if apply_rw != 0 { self.k / 4 } else { 0 },
                    sa_stride: if apply_rw != 0 { self.k / 32 } else { 0 },
                    apply_rw,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, m * k_exp))
            }
            other => bail!("NhExpsW unsupported quant {other:?}"),
        }
    }

    /// Locked `BN = 32` grouped MoE prefill / batch GEMM (`MODE = 0` ReLU², `MODE = 1` Down).
    #[allow(clippy::too_many_arguments)]
    fn pipe_moe_mm_locked(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        mode: u32,
        out_f16: bool,
        xu: &Buf,
        sslots: &Buf,
        ttab: &Buf,
        aux: &Buf,
        out: &Buf,
        i_tab: usize,
    ) -> Result<usize> {
        let fmt = self.moe_fmt();
        let ws = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else {
            &keep[i_tab]
        };
        let p = pipe_nh_moe_mm(
            gpu,
            mode,
            fmt,
            u32::from(out_f16),
            [
                &keep[self.ci],
                &keep[self.pi],
                xu,
                sslots,
                ttab,
                aux,
                out,
                ws,
            ],
        )?;
        Ok(push_pipe(pipes, p))
    }
}

struct MambaW {
    m_idx: u32,
    w_in: NhDenseW,
    i_conv_w: usize,   // F32 [d_xbc, 4]
    i_conv_b: usize,   // F32 [d_xbc]
    i_ssm_params: usize, // F32 [dt_b(H) | ssm_a(H) | ssm_d(H)]
    i_ssm_norm: usize, // F32 [d_inner]
    w_out: NhDenseW,
}

struct AttnW {
    kv_slot: u32,
    w_q: NhDenseW,
    w_k: NhDenseW,
    w_v: NhDenseW,
    w_o: NhDenseW,
}

struct DenseMlpW {
    w_up: NhDenseW,
    w_down: NhDenseW,
}

struct MoeW {
    w_router: NhDenseW,
    i_exp_bias: usize,
    has_bias: bool,
    lat_down: Option<NhDenseW>,
    lat_up: Option<NhDenseW>,
    w_up_exps: NhExpsW,
    w_down_exps: NhExpsW,
    w_sh_up: NhDenseW,
    w_sh_down: NhDenseW,
}

enum NhLayerW {
    Mamba2 { i_norm: usize, m: MambaW },
    Attention { i_norm: usize, a: AttnW },
    DenseMlp { i_norm: usize, f: DenseMlpW },
    Moe { i_norm: usize, m: MoeW },
}

enum NhMtpFfn {
    Dense(DenseMlpW),
    Moe(MoeW),
}

struct NhMtpW {
    i_enorm: usize,
    i_hnorm: usize,
    w_eh_proj: NhDenseW,
    attn: Option<(usize, AttnW)>, // i_attn_norm + AttnW (kv_slot = cfg.n_attn_layers)
    i_post_norm: usize,
    ffn: NhMtpFfn,
    i_sh_norm: usize,
    w_head: NhDenseW, // nextn.shared_head.output or trunk output
}

/// Template step for prefill / `eval_logits_batch` (runtime-bound grid sizes + Mamba bank/mode).
#[derive(Clone)]
enum PfStep {
    Mm { pi: usize, m: u32, k: u32, bm: u32, bn: u32, bar: bool },
    Op { pi: usize, push: [u32; 8], gx: u32, gy_is_n: bool, gy_mul: u32, bar: bool },
    MambaConv { pi: usize, m_idx: u32, d_inner: u32, d_xbc: u32, d_in: u32, n_mamba: u32 },
    MambaScan { pi: usize, pi_ssd: Option<usize>, m_idx: u32, d_inner: u32, a1: u32, a2: u32, n_mamba: u32, gx: u32, gy: u32 },
    KvWrite { pi: usize, kv_slot: u32, n_kv: u32, hd: u32 },
    Attn { pi: usize, kv_slot: u32, n_head: u32, n_kv: u32, scale: f32 },
    MoeSort { pi: usize, ne: u32, k_exp: u32 },
    MoeMm { pi: usize, m: u32, k: u32, k_exp: u32, bar: bool },
    MoeCombine { pi: usize, cols: u32, k_exp: u32, has_aux: bool },
}

#[derive(Clone)]
enum NhItem {
    Dispatch(usize, Vec<u8>, u32, u32, bool),
    Copy(usize, u64, usize, u64, u64),
}

struct MambaPrefixCkpt {
    tokens: Vec<u32>,
    i_conv_copy: usize,
    i_ssm_copy: usize,
}

struct MtpKvPrefill {
    pi_concat: usize,
    pi_eh: usize,
    eh_m: u32,
    eh_k: u32,
    pi_norm: usize,
    pi_k: usize,
    k_m: u32,
    k_k: u32,
    pi_v: usize,
    v_m: u32,
    v_k: u32,
    pi_kvw: usize,
    kv_slot: u32,
}

/// Complete GPU runtime for Nemotron 3 / 3.5 Hybrid (`nemotron_h` & `nemotron_h_moe`).
pub struct NemotronHGpu {
    pub cfg: NemotronHConfig,
    ctx: u32,
    keep: Vec<Buf>,
    pipes: Vec<Pipe>,
    emb_canon: Canonical,
    emb_bytes: Vec<u8>,
    emb_row_bytes: usize,
    has_mtp: bool,

    // Persistent states (trunk Mamba-2 ring-bank + causal KV for attn + optional MTP attn)
    i_conv_state: usize,
    i_ssm_state: usize,
    i_kv_cache: usize,
    kv_slot_bytes: usize,
    conv_bank_bytes: usize,
    ssm_bank_bytes: usize,
    n_banks: usize,
    m_max: usize,
    cur_bank: u32,
    n_cap: usize,

    // Shared scratch & I/O buffers
    i_frame: usize,
    i_h: usize,
    i_logits: usize,
    i_argmax: usize,

    // Decode M=1..=m_max command buffers [m - 1][bank] + MTP commands
    cmd_m: Vec<Vec<RecordedCmd>>,
    cmd_mtp: Vec<RecordedCmd>,
    cmd_mtp_rec: Option<RecordedCmd>,
    i_mtp_emb: usize,
    i_mtp_logits: usize,
    i_mtp_argmax: usize,
    mtp_draft_vocab: usize,
    prediction_tokens: Option<Vec<u32>>,

    // Unified prefill / `eval_logits_batch` pipeline steps + staging buffers
    pf_steps: Vec<PfStep>,
    i_pf_h: usize,
    i_pf_sub: usize,
    i_pf_big0: usize,
    i_pf_gather: usize,
    i_pf_segs: usize,       // [max_segs, 8] for attention
    i_pf_mamba_segs: usize, // [max_segs, 2] for Mamba2
    i_pf_kv_pos: usize,     // [1 + n_cap] for KV_WRITE
    // Output head standalone (after trunk prefill / eval_logits_batch)
    pi_pf_out_norm: usize,
    pi_pf_out_head: usize,

    // Prefix cache checkpoints (`prime_prefix` with `allow_exact = true`)
    prefix_slots: Vec<MambaPrefixCkpt>,
    next_prefix_evict: usize,
    batch_ckpt: Option<MambaPrefixCkpt>,

    // Host state tracking
    pub tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    mtp_kv_len: usize,
    pub last_prefix_hit: usize,
    last_prefix_report: prefix_cache::PrefixReport,
    mtp_kv_prefill: Option<MtpKvPrefill>,
    last_mtp_accepted: usize,
    last_mtp_drafted: usize,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

fn upload_f32_or_panic_row(g: &Gguf, name: &str, bufs: &mut Vec<Buf>, gpu: &Gpu) -> Result<usize> {
    upload_f32(bufs, gpu, &dequant_gguf_f32(g, name)?)
}

/// Dense/shared/Mamba/attention prefill GEMM tile. RDNA Wave32 WMMA uses a wider 128x128 tile so
/// each weight block is read once per 128 prompt tokens instead of once per 64.
fn mm_tile(gpu: &Gpu) -> (u32, u32) {
    if gpu.coopmat.f16_m == 16 { (128, 128) } else { (64, 64) }
}

fn meta_word(m_idx: u32, src_bank: u32, dst_mode: u32, ring_save: u32, n_banks: u32, n_mamba: u32) -> u32 {
    (m_idx & 0xFF)
        | ((src_bank & 3) << 8)
        | ((dst_mode & 7) << 10)
        | ((ring_save & 1) << 13)
        | (u32::from(n_banks == 4) << 14)
        | (n_mamba << 15)
}

/// Quantize rows `[0 .. draft_vocab)` of `tensor_name` into a compact `Q4_0` GPU draft LM head.
/// Keeps target trunk verification 100% lossless (`w_out_head`) while shrinking MTP LM-head DRAM reads ~8x.
fn build_q4_0_shortlist_head(
    gpu: &Gpu,
    head_g: &Gguf,
    keep: &mut Vec<Buf>,
    tensor_name: &str,
    draft_vocab: usize,
    e: usize,
) -> Result<NhDenseW> {
    let t = head_g
        .tensors
        .iter()
        .find(|t| t.name == tensor_name)
        .with_context(|| format!("missing GGUF tensor {tensor_name}"))?;
    let row_canon = Canonical::from_ggml(t.ty.context("unknown mtp head type")?)
        .context("unmapped mtp head type")?;
    let row_bytes = (e / row_canon.block_elems() as usize) * row_canon.block_bytes() as usize;
    let raw = head_g.tensor_bytes(tensor_name)?;
    anyhow::ensure!(raw.len() >= draft_vocab * row_bytes, "truncated {tensor_name}");

    let nb = e / 32;
    let mut codes = vec![0u8; draft_vocab * nb * 16];
    let mut params = vec![0u8; draft_vocab * nb * 2];
    let n_threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8)
        .max(1);
    let rows_per_chunk = draft_vocab.div_ceil(n_threads).max(1);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut p_rem = params.as_mut_slice();
        let mut r_start = 0usize;
        while r_start < draft_vocab {
            let r_cnt = (draft_vocab - r_start).min(rows_per_chunk);
            let (c_chunk, c_rest) = c_rem.split_at_mut(r_cnt * nb * 16);
            let (p_chunk, p_rest) = p_rem.split_at_mut(r_cnt * nb * 2);
            c_rem = c_rest;
            p_rem = p_rest;
            let raw_slice = &raw[r_start * row_bytes..(r_start + r_cnt) * row_bytes];
            scope.spawn(move || {
                let mut fbuf = vec![0.0f32; e];
                for r in 0..r_cnt {
                    dequant_row(row_canon, &raw_slice[r * row_bytes..(r + 1) * row_bytes], &mut fbuf);
                    let c_row = &mut c_chunk[r * nb * 16..(r + 1) * nb * 16];
                    let p_row = &mut p_chunk[r * nb * 2..(r + 1) * nb * 2];
                    for b in 0..nb {
                        let w = &fbuf[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        let mut v_max = 0.0f32;
                        for &x in w {
                            let ax = x.abs();
                            if ax > amax {
                                amax = ax;
                                v_max = x;
                            }
                        }
                        let d = v_max / -8.0f32;
                        let inv_d = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
                        p_row[b * 2..b * 2 + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                        for j in 0..16 {
                            let q0 = ((w[j] * inv_d + 8.5f32).floor() as i32).clamp(0, 15) as u8;
                            let q1 = ((w[j + 16] * inv_d + 8.5f32).floor() as i32).clamp(0, 15) as u8;
                            c_row[b * 16 + j] = q0 | (q1 << 4);
                        }
                    }
                }
            });
            r_start += r_cnt;
        }
    });

    let c_buf = gpu.alloc(codes.len().next_multiple_of(4).max(4) as u64)?;
    gpu.write_buf(&c_buf, &codes)?;
    keep.push(c_buf);
    let ci = keep.len() - 1;

    let p_aligned = params.len().next_multiple_of(4).max(4);
    if p_aligned > params.len() {
        params.resize(p_aligned, 0);
    }
    let p_buf = gpu.alloc(p_aligned as u64)?;
    gpu.write_buf(&p_buf, &params)?;
    keep.push(p_buf);
    let pi = keep.len() - 1;

    let i_ws = upload_f32(keep, gpu, &[1.0f32])?;
    Ok(NhDenseW {
        ci,
        pi,
        i_ws,
        canon: Canonical::Q4_0,
        k: e as u32,
        rows: draft_vocab as u32,
    })
}

impl NemotronHGpu {
    pub fn new(
        trunk_g: &Gguf,
        cfg: &NemotronHConfig,
        trunk_sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        mtp_g_sc: Option<(&Gguf, &Sidecar)>,
    ) -> Result<Self> {
        Self::new_with_mtp_vocab(trunk_g, cfg, trunk_sc, gpu, ctx, mtp_g_sc, None)
    }

    /// Like [`Self::new`], with an explicit MTP draft LM-head vocabulary size
    /// (`None` reads `NEMOTRON_MTP_VOCAB`; `Some(n)` with `n <= vocab` builds a compact Q4_0
    /// shortlist head over the first `n` rows; `0` selects the full-precision head).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_mtp_vocab(
        trunk_g: &Gguf,
        cfg: &NemotronHConfig,
        trunk_sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        mtp_g_sc: Option<(&Gguf, &Sidecar)>,
        mtp_vocab_override: Option<usize>,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let qd = cfg.q_dim() as usize;
        let kvd = cfg.kv_dim() as usize;
        let d_inner = cfg.ssm_d_inner as usize;
        let d_state = cfg.ssm_d_state as usize;
        let n_grp = cfg.ssm_n_group as usize;
        let d_xbc = cfg.ssm_xbc_dim() as usize;
        let d_in = cfg.ssm_in_proj_dim() as usize;
        let n_mamba = cfg.n_mamba_layers as usize;
        let n_attn = cfg.n_attn_layers as usize;
        let n_exp = cfg.n_expert.max(1) as usize;
        let k_exp = cfg.k_exp.max(1) as usize;
        let n_ff_dense = cfg.n_ff_dense as usize;
        let n_ff_exp = cfg.n_ff_exp as usize;
        let n_ff_sh = cfg.n_ff_sh as usize;
        let moe_inp = cfg.moe_inp_dim() as usize;
        let vocab = cfg.vocab_size as usize;
        let eps = cfg.rms_eps;
        let ctx = ctx.max(16);
        let has_20gb = gpu.device_local_heap_bytes() >= (20u64 << 30);
        let max_pf_cap = if has_20gb { 2048usize } else { 512usize };
        let n_cap = max_pf_cap.min(ctx as usize).max(16);
        let n_banks: usize = if has_20gb { 4 } else { 2 };
        let m_max = n_banks;
        if std::env::var("NT_DEBUG").ok().as_deref() == Some("1") {
            eprintln!(
                "NT_PLAN: heap={:.2} GiB has_20gb={has_20gb} max_pf_cap={max_pf_cap} n_cap={n_cap} banks={n_banks} m_max={m_max}",
                gpu.device_local_heap_bytes() as f64 / (1u64 << 30) as f64
            );
        }

        // Embeddings (host mmap/bytes copy for O(1) slice embed_token)
        let emb_t = trunk_g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let emb_canon =
            Canonical::from_ggml(emb_t.ty.context("unknown emb type")?).context("unmapped emb")?;
        let emb_row_bytes =
            (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = trunk_g.tensor_bytes("token_embd.weight")?.to_vec();

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 16)?;
        let i_zero_id = upload_u32(&mut keep, gpu, &[0u32; 8])?;
        let i_one_f32 = upload_f32(&mut keep, gpu, &[1.0f32; 32])?;
        let i_tab = upload_u32(&mut keep, gpu, &tables_u32())?;
        let mut dense_dedup = vec![i_dummy; m_max + 1];
        for m in 1..=m_max {
            let mut tbl = vec![1u32, 0u32, m as u32];
            tbl.extend(0u32..m as u32);
            dense_dedup[m] = upload_u32(&mut keep, gpu, &tbl)?;
        }
        let qctx = NhQuantCtx {
            i_dummy,
            i_zero_id,
            i_one_f32,
            i_tab,
            i_dense_dedup: &dense_dedup,
        };

        // ---- Upload trunk layers ----
        let mut trunk_layers = Vec::with_capacity(cfg.n_trunk_layers as usize);
        let mut m_counter = 0u32;
        let mut a_counter = 0u32;
        let mut max_proj_out = d_in.max(qd).max(n_ff_dense).max(n_ff_sh).max(vocab).max(e);

        let upload_moe = |keep: &mut Vec<Buf>,
                          src_g: &Gguf,
                          src_sc: &Sidecar,
                          il: u32|
         -> Result<MoeW> {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let w_router = NhDenseW::upload(gpu, src_g, src_sc, keep, i_dummy, &pfx("ffn_gate_inp.weight"), false)?;
            let bias_name = pfx("exp_probs_b.bias");
            let has_bias = src_g.tensors.iter().any(|t| t.name == bias_name);
            let i_exp_bias = if has_bias {
                upload_f32_or_panic_row(src_g, &bias_name, keep, gpu)?
            } else {
                i_dummy
            };
            let ld_name = pfx("ffn_latent_down.weight");
            let lu_name = pfx("ffn_latent_up.weight");
            let (lat_down, lat_up) = if src_sc.tensor(&ld_name).is_some() {
                (
                    Some(NhDenseW::upload(gpu, src_g, src_sc, keep, i_dummy, &ld_name, true)?),
                    Some(NhDenseW::upload(gpu, src_g, src_sc, keep, i_dummy, &lu_name, true)?),
                )
            } else {
                (None, None)
            };
            let w_up_exps = NhExpsW::upload(gpu, src_g, src_sc, keep, i_dummy, &pfx("ffn_up_exps.weight"), n_exp)?;
            let w_down_exps = NhExpsW::upload(gpu, src_g, src_sc, keep, i_dummy, &pfx("ffn_down_exps.weight"), n_exp)?;
            let w_sh_up = NhDenseW::upload(gpu, src_g, src_sc, keep, i_dummy, &pfx("ffn_up_shexp.weight"), true)?;
            let w_sh_down = NhDenseW::upload(gpu, src_g, src_sc, keep, i_dummy, &pfx("ffn_down_shexp.weight"), true)?;
            Ok(MoeW {
                w_router,
                i_exp_bias,
                has_bias,
                lat_down,
                lat_up,
                w_up_exps,
                w_down_exps,
                w_sh_up,
                w_sh_down,
            })
        };

        for (il_us, &kind) in cfg.layers.iter().enumerate() {
            let il = il_us as u32;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_norm = upload_f32_or_panic_row(trunk_g, &pfx("attn_norm.weight"), &mut keep, gpu)?;
            match kind {
                NemotronHLayerKind::Mamba2 => {
                    let w_in = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ssm_in.weight"), true)?;
                    let i_conv_w = upload_f32_or_panic_row(trunk_g, &pfx("ssm_conv1d.weight"), &mut keep, gpu)?;
                    let i_conv_b = upload_f32_or_panic_row(trunk_g, &pfx("ssm_conv1d.bias"), &mut keep, gpu)?;
                    let mut ssm_p = dequant_gguf_f32(trunk_g, &pfx("ssm_dt.bias"))?;
                    ssm_p.extend(dequant_gguf_f32(trunk_g, &pfx("ssm_a"))?);
                    ssm_p.extend(dequant_gguf_f32(trunk_g, &pfx("ssm_d"))?);
                    let i_ssm_params = upload_f32(&mut keep, gpu, &ssm_p)?;
                    let i_ssm_norm = upload_f32_or_panic_row(trunk_g, &pfx("ssm_norm.weight"), &mut keep, gpu)?;
                    let w_out = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ssm_out.weight"), true)?;
                    let m_idx = m_counter;
                    m_counter += 1;
                    trunk_layers.push(NhLayerW::Mamba2 {
                        i_norm,
                        m: MambaW { m_idx, w_in, i_conv_w, i_conv_b, i_ssm_params, i_ssm_norm, w_out },
                    });
                }
                NemotronHLayerKind::Attention => {
                    let w_q = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_q.weight"), true)?;
                    let w_k = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_k.weight"), true)?;
                    let w_v = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_v.weight"), true)?;
                    let w_o = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_output.weight"), true)?;
                    let kv_slot = a_counter;
                    a_counter += 1;
                    trunk_layers.push(NhLayerW::Attention {
                        i_norm,
                        a: AttnW { kv_slot, w_q, w_k, w_v, w_o },
                    });
                }
                NemotronHLayerKind::DenseMlp => {
                    let w_up = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ffn_up.weight"), true)?;
                    let w_down = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ffn_down.weight"), true)?;
                    trunk_layers.push(NhLayerW::DenseMlp {
                        i_norm,
                        f: DenseMlpW { w_up, w_down },
                    });
                }
                NemotronHLayerKind::Moe => {
                    let m = upload_moe(&mut keep, trunk_g, trunk_sc, il)?;
                    trunk_layers.push(NhLayerW::Moe { i_norm, m });
                }
            }
        }

        let i_out_norm = upload_f32_or_panic_row(trunk_g, "output_norm.weight", &mut keep, gpu)?;
        let out_name = if trunk_sc.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let w_out_head = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, out_name, true)?;

        // ---- Optional MTP (`nextn`) weights ----
        let mut mtp_head_src: Option<(&Gguf, String)> = None;
        let mtp_w: Option<NhMtpW> = if let Some((mg, msc)) = mtp_g_sc {
            let il = mg
                .tensors
                .iter()
                .find_map(|t| {
                    t.name
                        .strip_prefix("blk.")
                        .and_then(|s| s.strip_suffix(".nextn.eh_proj.weight"))
                        .and_then(|n| n.parse::<u32>().ok())
                })
                .context("missing nextn.eh_proj.weight in external MTP GGUF")?;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_enorm = upload_f32_or_panic_row(mg, &pfx("nextn.enorm.weight"), &mut keep, gpu)?;
            let i_hnorm = upload_f32_or_panic_row(mg, &pfx("nextn.hnorm.weight"), &mut keep, gpu)?;
            let w_eh_proj = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("nextn.eh_proj.weight"), true)?;
            let attn = if msc.tensor(&pfx("attn_q.weight")).is_some() {
                let ian = upload_f32_or_panic_row(mg, &pfx("attn_norm.weight"), &mut keep, gpu)?;
                let w_q = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("attn_q.weight"), true)?;
                let w_k = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("attn_k.weight"), true)?;
                let w_v = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("attn_v.weight"), true)?;
                let w_o = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("attn_output.weight"), true)?;
                Some((ian, AttnW { kv_slot: n_attn as u32, w_q, w_k, w_v, w_o }))
            } else {
                None
            };
            let post_name = if mg.tensors.iter().any(|t| t.name == pfx("post_attention_norm.weight")) {
                pfx("post_attention_norm.weight")
            } else {
                pfx("ffn_norm.weight")
            };
            let i_post_norm = upload_f32_or_panic_row(mg, &post_name, &mut keep, gpu)?;
            let ffn = if msc.tensor(&pfx("ffn_up_exps.weight")).is_some() {
                NhMtpFfn::Moe(upload_moe(&mut keep, mg, msc, il)?)
            } else {
                let wu = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("ffn_up.weight"), true)?;
                let wd = NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("ffn_down.weight"), true)?;
                NhMtpFfn::Dense(DenseMlpW { w_up: wu, w_down: wd })
            };
            let i_sh_norm = upload_f32_or_panic_row(mg, &pfx("nextn.shared_head_norm.weight"), &mut keep, gpu)?;
            let head_cand = pfx("nextn.shared_head.output.weight");
            let w_head = if msc.tensor(&head_cand).is_some() {
                mtp_head_src = Some((mg, head_cand.clone()));
                NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &head_cand, true)?
            } else if msc.tensor("output.weight").is_some() {
                mtp_head_src = Some((mg, "output.weight".to_string()));
                NhDenseW::upload(gpu, mg, msc, &mut keep, i_dummy, "output.weight", true)?
            } else {
                mtp_head_src = Some((trunk_g, out_name.to_string()));
                NhDenseW { ci: w_out_head.ci, pi: w_out_head.pi, i_ws: w_out_head.i_ws, canon: w_out_head.canon, k: w_out_head.k, rows: w_out_head.rows }
            };
            Some(NhMtpW { i_enorm, i_hnorm, w_eh_proj, attn, i_post_norm, ffn, i_sh_norm, w_head })
        } else if cfg.has_inline_mtp {
            let il = cfg.mtp_layer_idx.context("missing inline mtp_layer_idx")?;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_enorm = upload_f32_or_panic_row(trunk_g, &pfx("nextn.enorm.weight"), &mut keep, gpu)?;
            let i_hnorm = upload_f32_or_panic_row(trunk_g, &pfx("nextn.hnorm.weight"), &mut keep, gpu)?;
            let w_eh_proj = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("nextn.eh_proj.weight"), true)?;
            let attn = if trunk_sc.tensor(&pfx("attn_q.weight")).is_some() {
                let ian = upload_f32_or_panic_row(trunk_g, &pfx("attn_norm.weight"), &mut keep, gpu)?;
                let w_q = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_q.weight"), true)?;
                let w_k = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_k.weight"), true)?;
                let w_v = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_v.weight"), true)?;
                let w_o = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("attn_output.weight"), true)?;
                Some((ian, AttnW { kv_slot: n_attn as u32, w_q, w_k, w_v, w_o }))
            } else {
                None
            };
            let post_name = if trunk_g.tensors.iter().any(|t| t.name == pfx("post_attention_norm.weight")) {
                pfx("post_attention_norm.weight")
            } else {
                pfx("ffn_norm.weight")
            };
            let i_post_norm = upload_f32_or_panic_row(trunk_g, &post_name, &mut keep, gpu)?;
            let ffn = if trunk_sc.tensor(&pfx("ffn_up_exps.weight")).is_some() {
                NhMtpFfn::Moe(upload_moe(&mut keep, trunk_g, trunk_sc, il)?)
            } else {
                let wu = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ffn_up.weight"), true)?;
                let wd = NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &pfx("ffn_down.weight"), true)?;
                NhMtpFfn::Dense(DenseMlpW { w_up: wu, w_down: wd })
            };
            let i_sh_norm = upload_f32_or_panic_row(trunk_g, &pfx("nextn.shared_head_norm.weight"), &mut keep, gpu)?;
            let head_cand = pfx("nextn.shared_head.output.weight");
            let w_head = if trunk_sc.tensor(&head_cand).is_some() {
                mtp_head_src = Some((trunk_g, head_cand.clone()));
                NhDenseW::upload(gpu, trunk_g, trunk_sc, &mut keep, i_dummy, &head_cand, true)?
            } else {
                mtp_head_src = Some((trunk_g, out_name.to_string()));
                NhDenseW { ci: w_out_head.ci, pi: w_out_head.pi, i_ws: w_out_head.i_ws, canon: w_out_head.canon, k: w_out_head.k, rows: w_out_head.rows }
            };
            Some(NhMtpW { i_enorm, i_hnorm, w_eh_proj, attn, i_post_norm, ffn, i_sh_norm, w_head })
        } else {
            None
        };
        let has_mtp = mtp_w.is_some();
        let req_mtp_vocab = mtp_vocab_override.unwrap_or_else(|| {
            std::env::var("NEMOTRON_MTP_VOCAB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        });
        let (mtp_draft_head_opt, mtp_draft_vocab) = if has_mtp
            && req_mtp_vocab > 0
            && vocab >= 65_536
            && req_mtp_vocab <= vocab
            && e % 32 == 0
        {
            if let Some((hg, ref hname)) = mtp_head_src {
                let compact = build_q4_0_shortlist_head(gpu, hg, &mut keep, hname, req_mtp_vocab, e)?;
                (Some(compact), req_mtp_vocab)
            } else {
                (None, vocab)
            }
        } else {
            (None, vocab)
        };
        let n_kv_slots = (n_attn + usize::from(has_mtp)) as u32;

        // ---- Persistent GPU State Buffers ----
        let conv_bank_elems = n_mamba * 3 * d_xbc.max(1);
        let conv_bank_bytes = conv_bank_elems.max(1) * 4;
        let i_conv_state = alloc_f32(&mut keep, gpu, n_banks * conv_bank_elems.max(1))?;

        let ssm_bank_elems = n_mamba * d_inner.max(1) * d_state.max(1);
        let ssm_bank_bytes = ssm_bank_elems.max(1) * 4;
        let i_ssm_state = alloc_f32(&mut keep, gpu, n_banks * ssm_bank_elems.max(1))?;

        let kv_u32_elems = (n_kv_slots as usize).max(1) * (ctx as usize) * 2 * nkv.max(1) * (hd / 2).max(1);
        let i_kv_cache = alloc_u32(&mut keep, gpu, kv_u32_elems)?;

        // Prefix checkpoint buffers (2 slots + 1 batch slot when n_mamba > 0)
        let mut prefix_slots = Vec::new();
        if n_mamba > 0 {
            for _ in 0..2 {
                prefix_slots.push(MambaPrefixCkpt {
                    tokens: Vec::new(),
                    i_conv_copy: alloc_bytes(&mut keep, gpu, conv_bank_bytes as u64)?,
                    i_ssm_copy: alloc_bytes(&mut keep, gpu, ssm_bank_bytes as u64)?,
                });
            }
        }
        let batch_ckpt = if n_mamba > 0 {
            Some(MambaPrefixCkpt {
                tokens: Vec::new(),
                i_conv_copy: alloc_bytes(&mut keep, gpu, conv_bank_bytes as u64)?,
                i_ssm_copy: alloc_bytes(&mut keep, gpu, ssm_bank_bytes as u64)?,
            })
        } else {
            None
        };

        // ---- Shared Decode Buffers (`M <= m_max`) ----
        max_proj_out = max_proj_out.max(n_ff_exp.max(1) * k_exp).max(2 * e);
        let max_q8_dim = e.max(d_inner).max(n_ff_dense).max(n_ff_exp).max(qd).max(moe_inp).max(2 * e);
        let i_frame = alloc_u32(&mut keep, gpu, 8)?;
        let i_tok_emb = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_h = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_xn_f32 = alloc_f32(&mut keep, gpu, m_max * e)?;
        let _i_xn_f16 = alloc_u32(&mut keep, gpu, m_max * (e / 2))?;
        let i_xn_q8 = alloc_u32(&mut keep, gpu, m_max * (e / 4))?;
        let i_xn_sa = alloc_f32(&mut keep, gpu, m_max * (e / 32))?;
        let i_q8_rep = alloc_u32(&mut keep, gpu, m_max * k_exp * (max_q8_dim / 4).max(1))?;
        let i_sa_rep = alloc_f32(&mut keep, gpu, m_max * k_exp * (max_q8_dim / 32).max(1))?;
        let i_sub = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_zxbc = alloc_f32(&mut keep, gpu, m_max * d_in.max(1))?;
        let i_xbc_conv = alloc_f32(&mut keep, gpu, m_max * d_xbc.max(1))?;
        let i_ssm_y = alloc_f32(&mut keep, gpu, m_max * d_inner.max(1))?;
        let _i_ssm_f16 = alloc_u32(&mut keep, gpu, m_max * (d_inner.max(2) / 2))?;
        let i_ssm_q8 = alloc_u32(&mut keep, gpu, m_max * (d_inner.max(4) / 4))?;
        let i_ssm_sa = alloc_f32(&mut keep, gpu, m_max * (d_inner.max(32) / 32))?;
        let i_q = alloc_f32(&mut keep, gpu, m_max * qd.max(1))?;
        let i_k = alloc_f32(&mut keep, gpu, m_max * kvd.max(1))?;
        let i_v = alloc_f32(&mut keep, gpu, m_max * kvd.max(1))?;
        let i_attn_out = alloc_f32(&mut keep, gpu, m_max * qd.max(1))?;
        let i_attn_q8 = alloc_u32(&mut keep, gpu, m_max * (qd.max(4) / 4))?;
        let i_attn_sa = alloc_f32(&mut keep, gpu, m_max * (qd.max(32) / 32))?;
        let i_attn_part_o = alloc_f32(&mut keep, gpu, 16 * m_max * qd.max(1))?;
        let i_attn_part_ml = alloc_f32(&mut keep, gpu, 16 * m_max * nh.max(1) * 2)?;
        let i_up = alloc_f32(&mut keep, gpu, m_max * n_ff_dense.max(n_ff_exp * k_exp).max(1))?;
        let i_act_q8 = alloc_u32(&mut keep, gpu, m_max * k_exp * (n_ff_dense.max(n_ff_exp).max(4) / 4))?;
        let i_act_sa = alloc_f32(&mut keep, gpu, m_max * k_exp * (n_ff_dense.max(n_ff_exp).max(32) / 32))?;
        let i_router = alloc_f32(&mut keep, gpu, m_max * n_exp)?;
        let i_exp_ids = alloc_u32(&mut keep, gpu, m_max * k_exp)?;
        let i_exp_rw = alloc_f32(&mut keep, gpu, m_max * k_exp)?;
        let i_moe_dedup = alloc_u32(&mut keep, gpu, 1 + m_max * k_exp * (2 + m_max))?;
        let i_sh_up = alloc_f32(&mut keep, gpu, m_max * n_ff_sh.max(1))?;
        let i_sh_q8 = alloc_u32(&mut keep, gpu, m_max * (n_ff_sh.max(4) / 4))?;
        let i_sh_sa = alloc_f32(&mut keep, gpu, m_max * (n_ff_sh.max(32) / 32))?;
        let i_sh_out = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_moe_down = alloc_f32(&mut keep, gpu, m_max * k_exp * moe_inp.max(e))?;
        let i_lat_f32 = alloc_f32(&mut keep, gpu, m_max * moe_inp.max(e))?;
        let i_lat_q8 = alloc_u32(&mut keep, gpu, m_max * (moe_inp.max(4) / 4))?;
        let i_lat_sa = alloc_f32(&mut keep, gpu, m_max * (moe_inp.max(32) / 32))?;
        let i_moe_sum = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_logits = keep.len();
        keep.push(gpu.alloc_readback(((m_max * vocab).max(1) * 4) as u64)?);
        let i_argmax = alloc_u32(&mut keep, gpu, m_max)?;
        // MTP scratch buffers (M <= m_max attention catch-up + M=1 last-token FFN/draft head)
        let i_mtp_emb = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_mtp_eh_f16 = alloc_u32(&mut keep, gpu, m_max * e)?;
        let i_mtp_eh_q8 = alloc_u32(&mut keep, gpu, m_max * (2 * e / 4))?;
        let i_mtp_eh_sa = alloc_f32(&mut keep, gpu, m_max * (2 * e / 32))?;
        let i_mtp_cur = alloc_f32(&mut keep, gpu, m_max * e)?;
        let i_mtp_logits = alloc_f32(&mut keep, gpu, mtp_draft_vocab)?;
        let i_mtp_argmax = alloc_u32(&mut keep, gpu, 4)?;
        let d_idx = i_dummy;

        // ---- Helper to compile a single MoE FFN block for decode (M=1..=m_max) ----
        let append_moe_decode = |steps: &mut Vec<NhItem>,
                                 pipes: &mut Vec<Pipe>,
                                 moe: &MoeW,
                                 m: u32,
                                 in_f32: usize,
                                 in_q8: usize,
                                 in_sa: usize,
                                 out_f32: usize|
         -> Result<()> {
            let d = &keep[d_idx];
            // 1) Router + optional Latent down (concurrent) -> Sigmoid/TopK + pack_lat (concurrent)
            let (prt, pushrt, grtx, grty) = moe.w_router.pipe_decode(
                gpu, &keep, pipes, m, in_f32, in_q8, in_sa, i_router, qctx,
            )?;
            steps.push(NhItem::Dispatch(prt, pushrt, grtx, grty, true));
            let (exp_q8, exp_sa, exp_k) = if let Some(ref ld) = moe.lat_down {
                let (pld, pushld, gldx, gldy) = ld.pipe_decode(
                    gpu, &keep, pipes, m, in_f32, in_q8, in_sa, i_lat_f32, qctx,
                )?;
                steps.push(NhItem::Dispatch(pld, pushld, gldx, gldy, false));
                (i_lat_q8, i_lat_sa, moe_inp)
            } else {
                (in_q8, in_sa, e)
            };

            let p_top = push_pipe(
                pipes,
                pipe_nh_op(
                    gpu,
                    NH_OP_ROUTER_SIGMOID_TOPK,
                    [&keep[i_router], &keep[moe.i_exp_bias], &keep[i_exp_ids], &keep[i_exp_rw], d, d, d, d],
                )?,
            );
            steps.push(NhItem::Dispatch(
                p_top,
                bytemuck::bytes_of(&nh_op_push(
                    NH_OP_ROUTER_SIGMOID_TOPK,
                    n_exp as u32,
                    k_exp as u32,
                    u32::from(moe.has_bias),
                    u32::from(cfg.expert_weights_norm),
                    0,
                    cfg.expert_weights_scale,
                    0.0,
                )).to_vec(),
                1,
                m,
                true,
            ));

            if moe.lat_down.is_some() {
                let p_pk = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_PACK_OR_ADD,
                        [&keep[i_lat_f32], d, d, &keep[i_lat_q8], &keep[i_lat_sa], d, d, d],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_pk,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, moe_inp as u32, 0, 0, 1, 0, 0.0, 0.0)).to_vec(),
                    1,
                    m,
                    false,
                ));
            }

            // 2) Up Experts (M=1 direct OR M>1 dedup+replicated) + Shared expert up (concurrent)
            let (up_q8, up_sa, ids_buf, rw_buf) = if m > 1 {
                let p_dd = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_MOE_DEDUP_M,
                        [
                            &keep[i_exp_ids], &keep[i_moe_dedup], &keep[exp_q8], &keep[exp_sa],
                            &keep[i_q8_rep], &keep[i_sa_rep], d, d,
                        ],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_dd,
                    bytemuck::bytes_of(&nh_op_push(
                        NH_OP_MOE_DEDUP_M,
                        m,
                        k_exp as u32,
                        (exp_k / 4) as u32,
                        (exp_k / 32) as u32,
                        0,
                        0.0,
                        0.0,
                    )).to_vec(),
                    1,
                    1,
                    true,
                ));
                (i_q8_rep, i_sa_rep, i_moe_dedup, i_one_f32)
            } else {
                (exp_q8, exp_sa, i_exp_ids, i_exp_rw)
            };

            let (peu, pusheu, geux, geuy) = moe.w_up_exps.pipe_decode_m(
                gpu, &keep, pipes, m, up_q8, up_sa, ids_buf, rw_buf, i_up, false, k_exp as u32, qctx,
            )?;
            steps.push(NhItem::Dispatch(peu, pusheu, geux, geuy, true));

            let (pshu, pushshu, gshux, gshuy) = moe.w_sh_up.pipe_decode(
                gpu, &keep, pipes, m, in_f32, in_q8, in_sa, i_sh_up, qctx,
            )?;
            steps.push(NhItem::Dispatch(pshu, pushshu, gshux, gshuy, false));

            // 3) ReLU² + Q8 for shared expert AND routed experts (concurrent)
            let p_rsh = push_pipe(
                pipes,
                pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_sh_up], d, &keep[i_sh_q8], &keep[i_sh_sa], d, d, d, d])?,
            );
            steps.push(NhItem::Dispatch(
                p_rsh,
                bytemuck::bytes_of(&nh_op_push(NH_OP_RELU2_ACT, n_ff_sh as u32, 0, 1, 0, 0, 0.0, 0.0)).to_vec(),
                ((n_ff_sh / 32) as u32).div_ceil(8),
                m,
                true,
            ));

            let p_rexp = push_pipe(
                pipes,
                pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_up], d, &keep[i_act_q8], &keep[i_act_sa], d, d, d, d])?,
            );
            steps.push(NhItem::Dispatch(
                p_rexp,
                bytemuck::bytes_of(&nh_op_push(NH_OP_RELU2_ACT, n_ff_exp as u32, 0, 1, 0, 0, 0.0, 0.0)).to_vec(),
                ((n_ff_exp / 32) as u32).div_ceil(8),
                m * k_exp as u32,
                false,
            ));

            // 4) Shared Down & Routed Down (concurrent)
            let (pshd, pushshd, gshdx, gshdy) = moe.w_sh_down.pipe_decode(
                gpu, &keep, pipes, m, d_idx, i_sh_q8, i_sh_sa, i_sh_out, qctx,
            )?;
            steps.push(NhItem::Dispatch(pshd, pushshd, gshdx, gshdy, true));

            let dn_ids = if m > 1 { i_moe_dedup } else { i_exp_ids };
            let (ped, pushed, gedx, gedy) = moe.w_down_exps.pipe_decode_m(
                gpu, &keep, pipes, m, i_act_q8, i_act_sa, dn_ids, i_exp_rw, i_moe_down, true, k_exp as u32, qctx,
            )?;
            steps.push(NhItem::Dispatch(ped, pushed, gedx, gedy, false));

            // 5) Combine `k_exp` routed outputs (plus optional `lat_up` + shared out) -> `out_f32`
            if let Some(ref lu) = moe.lat_up {
                let p_c0 = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_MOE_COMBINE_ADD, [&keep[i_moe_down], d, &keep[i_lat_f32], d, d, d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_c0,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_MOE_COMBINE_ADD, moe_inp as u32, k_exp as u32, 0, 0, 0, 0.0, 0.0)).to_vec(),
                    (moe_inp as u32).div_ceil(256),
                    m,
                    true,
                ));
                let p_pk = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_lat_f32], d, d, &keep[i_lat_q8], &keep[i_lat_sa], d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_pk,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, moe_inp as u32, 0, 0, 1, 0, 0.0, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
                let (plu, pushlu, glux, gluy) = lu.pipe_decode(
                    gpu, &keep, pipes, m, i_lat_f32, i_lat_q8, i_lat_sa, i_moe_sum, qctx,
                )?;
                steps.push(NhItem::Dispatch(plu, pushlu, glux, gluy, true));
                let p_add = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_moe_sum], &keep[i_sh_out], &keep[out_f32], d, d, d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_add,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, e as u32, 1, 0, 0, 0, 0.0, 0.0)).to_vec(),
                    (e as u32).div_ceil(256),
                    m,
                    true,
                ));
            } else {
                let p_c = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_MOE_COMBINE_ADD, [&keep[i_moe_down], &keep[i_sh_out], &keep[out_f32], d, d, d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_c,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_MOE_COMBINE_ADD, e as u32, k_exp as u32, 1, 0, 0, 0.0, 0.0)).to_vec(),
                    (e as u32).div_ceil(256),
                    m,
                    true,
                ));
            }
            Ok(())
        };

        // ---- Record Decode Commands for `m in 1..=m_max`, `src_bank in 0..n_banks` ----
        let build_trunk_decode = |m: u32, src_bank: u32, pipes: &mut Vec<Pipe>| -> Result<RecordedCmd> {
            let d = &keep[d_idx];
            let mut steps: Vec<NhItem> = Vec::new();
            let (dst_mode, ring_save) = if m > 1 {
                ((src_bank + m - 1) & (n_banks as u32 - 1), 1u32)
            } else {
                (src_bank, 0u32)
            };

            let first_norm = match &trunk_layers[0] {
                NhLayerW::Mamba2 { i_norm, .. }
                | NhLayerW::Attention { i_norm, .. }
                | NhLayerW::DenseMlp { i_norm, .. }
                | NhLayerW::Moe { i_norm, .. } => *i_norm,
            };
            let p_n0 = push_pipe(
                pipes,
                pipe_nh_op(
                    gpu,
                    NH_OP_RMSNORM_Q8,
                    [&keep[i_h], &keep[first_norm], &keep[i_xn_f32], &keep[i_xn_q8], &keep[i_xn_sa], d, d, d],
                )?,
            );
            steps.push(NhItem::Dispatch(
                p_n0,
                bytemuck::bytes_of(&nh_op_push(NH_OP_RMSNORM_Q8, e as u32, 1, 0, 0, 0, eps, 0.0)).to_vec(),
                1,
                m,
                true,
            ));

            for (il, lyr) in trunk_layers.iter().enumerate() {
                match lyr {
                    NhLayerW::Mamba2 { m: mw, .. } => {
                        let (pin, pushin, ginx, giny) = mw.w_in.pipe_decode(
                            gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_zxbc, qctx,
                        )?;
                        steps.push(NhItem::Dispatch(pin, pushin, ginx, giny, true));
                        let meta = meta_word(mw.m_idx, src_bank, dst_mode, ring_save, n_banks as u32, n_mamba as u32);
                        let p_cv = push_pipe(
                            pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_MAMBA2_CONV_SILU,
                                [&keep[i_zxbc], &keep[mw.i_conv_w], &keep[mw.i_conv_b], &keep[i_conv_state], &keep[i_xbc_conv], d, d, d],
                            )?,
                        );
                        steps.push(NhItem::Dispatch(
                            p_cv,
                            bytemuck::bytes_of(&nh_op_push(
                                NH_OP_MAMBA2_CONV_SILU,
                                d_inner as u32,
                                d_xbc as u32,
                                d_in as u32,
                                m,
                                meta,
                                0.0,
                                0.0,
                            )).to_vec(),
                            (d_xbc as u32).div_ceil(256),
                            1,
                            true,
                        ));
                        let p_ssm = push_pipe(
                            pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_MAMBA2_SSM_SCAN,
                                [&keep[i_zxbc], &keep[i_xbc_conv], &keep[mw.i_ssm_params], &keep[i_ssm_state], &keep[i_ssm_y], d, d, d],
                            )?,
                        );
                        let a1 = cfg.ssm_n_head | (cfg.ssm_head_dim << 16);
                        let a2 = cfg.ssm_d_state | (cfg.ssm_n_group << 16);
                        steps.push(NhItem::Dispatch(
                            p_ssm,
                            bytemuck::bytes_of(&nh_op_push(NH_OP_MAMBA2_SSM_SCAN, d_inner as u32, a1, a2, m, meta, 0.0, 0.0)).to_vec(),
                            cfg.ssm_n_head,
                            cfg.ssm_head_dim.div_ceil(8),
                            true,
                        ));
                        let p_gn = push_pipe(
                            pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_GROUPED_RMSNORM,
                                [&keep[i_ssm_y], &keep[mw.i_ssm_norm], d, &keep[i_ssm_q8], &keep[i_ssm_sa], d, d, d],
                            )?,
                        );
                        steps.push(NhItem::Dispatch(
                            p_gn,
                            bytemuck::bytes_of(&nh_op_push(NH_OP_GROUPED_RMSNORM, d_inner as u32, n_grp as u32, 0, 1, 0, eps, 0.0)).to_vec(),
                            n_grp as u32,
                            m,
                            true,
                        ));
                        let (pout, pushout, goutx, gouty) = mw.w_out.pipe_decode(
                            gpu, &keep, pipes, m, d_idx, i_ssm_q8, i_ssm_sa, i_sub, qctx,
                        )?;
                        steps.push(NhItem::Dispatch(pout, pushout, goutx, gouty, true));
                    }
                    NhLayerW::Attention { a: aw, .. } => {
                        let (pq, pushq, gqx, gqy) = aw.w_q.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_q, qctx)?;
                        let (pk, pushk, gkx, gky) = aw.w_k.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_k, qctx)?;
                        let (pv, pushv, gvx, gvy) = aw.w_v.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_v, qctx)?;
                        steps.push(NhItem::Dispatch(pq, pushq, gqx, gqy, true));
                        steps.push(NhItem::Dispatch(pk, pushk, gkx, gky, false));
                        steps.push(NhItem::Dispatch(pv, pushv, gvx, gvy, false));

                        let p_kvw = push_pipe(
                            pipes,
                            pipe_nh_op(gpu, NH_OP_KV_WRITE, [&keep[i_k], &keep[i_v], &keep[i_kv_cache], &keep[i_frame], d, d, d, d])?,
                        );
                        steps.push(NhItem::Dispatch(
                            p_kvw,
                            bytemuck::bytes_of(&nh_op_push(NH_OP_KV_WRITE, aw.kv_slot, ctx, nkv as u32, hd as u32, 0, 0.0, 0.0)).to_vec(),
                            nkv as u32,
                            m,
                            true,
                        ));

                        let split_k = 8u32;
                        let p_a0 = push_pipe(
                            pipes,
                            pipe_nh_attn(gpu, hd as u32, 0, [&keep[i_q], &keep[i_kv_cache], &keep[i_attn_part_o], &keep[i_attn_part_ml], &keep[i_frame]])?,
                        );
                        let p_a1 = push_pipe(
                            pipes,
                            pipe_nh_attn(gpu, hd as u32, 1, [&keep[i_attn_part_o], &keep[i_attn_part_ml], &keep[i_attn_out], d, d])?,
                        );
                        let pc_attn = PcNhAttn {
                            layer_slot: aw.kv_slot,
                            kv_len: ctx,
                            n_head: nh as u32,
                            n_kv: nkv as u32,
                            n_segs_or_m: m,
                            split_k,
                            scale: cfg.attn_scale,
                        };
                        let pc_bytes = bytemuck::bytes_of(&pc_attn).to_vec();
                        steps.push(NhItem::Dispatch(p_a0, pc_bytes.clone(), split_k, nkv as u32, true));
                        steps.push(NhItem::Dispatch(p_a1, pc_bytes, nh as u32, m, true));
                        let p_pk = push_pipe(
                            pipes,
                            pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_attn_out], d, d, &keep[i_attn_q8], &keep[i_attn_sa], d, d, d])?,
                        );
                        steps.push(NhItem::Dispatch(
                            p_pk,
                            bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, qd as u32, 0, 0, 1, 0, 0.0, 0.0)).to_vec(),
                            1,
                            m,
                            true,
                        ));
                        let (po, pusho, gox, goy) = aw.w_o.pipe_decode(gpu, &keep, pipes, m, d_idx, i_attn_q8, i_attn_sa, i_sub, qctx)?;
                        steps.push(NhItem::Dispatch(po, pusho, gox, goy, true));
                    }
                    NhLayerW::DenseMlp { f: df, .. } => {
                        let (pu, pushu, gux, guy) = df.w_up.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_up, qctx)?;
                        steps.push(NhItem::Dispatch(pu, pushu, gux, guy, true));
                        let p_r = push_pipe(
                            pipes,
                            pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_up], d, &keep[i_act_q8], &keep[i_act_sa], d, d, d, d])?,
                        );
                        steps.push(NhItem::Dispatch(
                            p_r,
                            bytemuck::bytes_of(&nh_op_push(NH_OP_RELU2_ACT, n_ff_dense as u32, 0, 1, 0, 0, 0.0, 0.0)).to_vec(),
                            ((n_ff_dense / 32) as u32).div_ceil(8),
                            m,
                            true,
                        ));
                        let (pdn, pushdn, gdx, gdy) = df.w_down.pipe_decode(gpu, &keep, pipes, m, d_idx, i_act_q8, i_act_sa, i_sub, qctx)?;
                        steps.push(NhItem::Dispatch(pdn, pushdn, gdx, gdy, true));
                    }
                    NhLayerW::Moe { m: mw, .. } => {
                        append_moe_decode(&mut steps, pipes, mw, m, i_xn_f32, i_xn_q8, i_xn_sa, i_sub)?;
                    }
                }

                let next_norm = if il + 1 < trunk_layers.len() {
                    match &trunk_layers[il + 1] {
                        NhLayerW::Mamba2 { i_norm, .. }
                        | NhLayerW::Attention { i_norm, .. }
                        | NhLayerW::DenseMlp { i_norm, .. }
                        | NhLayerW::Moe { i_norm, .. } => *i_norm,
                    }
                } else {
                    i_out_norm
                };
                let p_rn = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_RES_ADD_RMSNORM_Q8,
                        [&keep[i_h], &keep[i_sub], &keep[next_norm], &keep[i_xn_f32], &keep[i_xn_q8], &keep[i_xn_sa], d, d],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_rn,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_RES_ADD_RMSNORM_Q8, e as u32, 1, 0, 0, 0, eps, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
            }

            let (plm, pushlm, glmx, glmy) = w_out_head.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_logits, qctx)?;
            steps.push(NhItem::Dispatch(plm, pushlm, glmx, glmy, true));
            let p_am = push_pipe(
                pipes,
                pipe_nh_op(gpu, NH_OP_ARGMAX_ROWS, [&keep[i_logits], &keep[i_argmax], d, d, d, d, d, d])?,
            );
            steps.push(NhItem::Dispatch(
                p_am,
                bytemuck::bytes_of(&nh_op_push(NH_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0)).to_vec(),
                1,
                m,
                true,
            ));

            // Fix 3D dispatch (`gz = m`) on any `NH_OP_ATTN` OP=0 (`split_k` is `gx == 8 && gy == nkv` with `PcNhAttn` size 28)!
            let mut items: Vec<Item> = Vec::with_capacity(steps.len());
            for st in &steps {
                match st {
                    NhItem::Dispatch(pi, push, gx, gy, bar) => {
                        if push.len() == 28 && *gx == 8 && *gy == nkv as u32 && m > 1 {
                            items.push(Item::Dispatch3(&pipes[*pi], push, *gx, *gy, m, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    NhItem::Copy(s, so, dst_b, doff, sz) => {
                        items.push(Item::Copy(&keep[*s], *so, &keep[*dst_b], *doff, *sz));
                    }
                }
            }
            gpu.record_items(&items)
        };

        let mut cmd_m = Vec::with_capacity(m_max);
        for m in 1..=m_max {
            let mut by_bank = Vec::with_capacity(n_banks);
            for b in 0..n_banks {
                by_bank.push(build_trunk_decode(m as u32, b as u32, &mut pipes)?);
            }
            cmd_m.push(by_bank);
        }

        // ---- Optional MTP Decode Command (`m=1..=m_max` catch-up + `m=1` recursive step) ----
        // `m > 1` updates KV cache for all `m` tokens, copies row `m - 1 -> row 0`,
        // and runs FFN / LayerNorm / draft head at `m = 1` ONLY!
        let build_mtp_cmd = |mtp: &NhMtpW, draft_head: &NhDenseW, m: u32, read_from_mtp_cur: bool, pipes: &mut Vec<Pipe>| -> Result<RecordedCmd> {
            let d = &keep[d_idx];
            let mut steps: Vec<NhItem> = Vec::new();
            let h_src = if read_from_mtp_cur { i_mtp_cur } else { i_h };
            let p_eh = push_pipe(
                pipes,
                pipe_nh_op(
                    gpu,
                    NH_OP_MTP_EH_CONCAT,
                    [
                        &keep[i_mtp_emb], &keep[h_src], &keep[mtp.i_enorm], &keep[mtp.i_hnorm],
                        &keep[i_mtp_eh_f16], &keep[i_mtp_eh_q8], &keep[i_mtp_eh_sa], d,
                    ],
                )?,
            );
            steps.push(NhItem::Dispatch(
                p_eh,
                bytemuck::bytes_of(&nh_op_push(NH_OP_MTP_EH_CONCAT, e as u32, 0, 1, 0, 0, eps, 0.0)).to_vec(),
                1,
                m,
                true,
            ));
            let (peh, pusheh, gehx, gehy) = mtp.w_eh_proj.pipe_decode(
                gpu, &keep, pipes, m, d_idx, i_mtp_eh_q8, i_mtp_eh_sa, i_mtp_cur, qctx,
            )?;
            steps.push(NhItem::Dispatch(peh, pusheh, gehx, gehy, true));

            if let Some((i_an, ref aw)) = mtp.attn {
                let p_n1 = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_RMSNORM_Q8,
                        [&keep[i_mtp_cur], &keep[i_an], &keep[i_xn_f32], &keep[i_xn_q8], &keep[i_xn_sa], d, d, d],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_n1,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_RMSNORM_Q8, e as u32, 1, 0, 0, 0, eps, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
                let (pq, pushq, gqx, gqy) = aw.w_q.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_q, qctx)?;
                let (pk, pushk, gkx, gky) = aw.w_k.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_k, qctx)?;
                let (pv, pushv, gvx, gvy) = aw.w_v.pipe_decode(gpu, &keep, pipes, m, i_xn_f32, i_xn_q8, i_xn_sa, i_v, qctx)?;
                steps.push(NhItem::Dispatch(pq, pushq, gqx, gqy, true));
                steps.push(NhItem::Dispatch(pk, pushk, gkx, gky, false));
                steps.push(NhItem::Dispatch(pv, pushv, gvx, gvy, false));

                let p_kvw = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_KV_WRITE, [&keep[i_k], &keep[i_v], &keep[i_kv_cache], &keep[i_frame], d, d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_kvw,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_KV_WRITE, aw.kv_slot, ctx, nkv as u32, hd as u32, 0, 0.0, 0.0)).to_vec(),
                    nkv as u32,
                    m,
                    true,
                ));
                let split_k = 8u32;
                let p_a0 = push_pipe(
                    pipes,
                    pipe_nh_attn(gpu, hd as u32, 0, [&keep[i_q], &keep[i_kv_cache], &keep[i_attn_part_o], &keep[i_attn_part_ml], &keep[i_frame]])?,
                );
                let p_a1 = push_pipe(
                    pipes,
                    pipe_nh_attn(gpu, hd as u32, 1, [&keep[i_attn_part_o], &keep[i_attn_part_ml], &keep[i_attn_out], d, d])?,
                );
                let pc_attn = PcNhAttn {
                    layer_slot: aw.kv_slot,
                    kv_len: ctx,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    n_segs_or_m: m,
                    split_k,
                    scale: cfg.attn_scale,
                };
                let pc_bytes = bytemuck::bytes_of(&pc_attn).to_vec();
                steps.push(NhItem::Dispatch(p_a0, pc_bytes.clone(), split_k, nkv as u32, true));
                steps.push(NhItem::Dispatch(p_a1, pc_bytes, nh as u32, m, true));
                let p_pk = push_pipe(
                    pipes,
                    pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_attn_out], d, d, &keep[i_attn_q8], &keep[i_attn_sa], d, d, d])?,
                );
                steps.push(NhItem::Dispatch(
                    p_pk,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, qd as u32, 0, 0, 1, 0, 0.0, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
                let (po, pusho, gox, goy) = aw.w_o.pipe_decode(gpu, &keep, pipes, m, d_idx, i_attn_q8, i_attn_sa, i_sub, qctx)?;
                steps.push(NhItem::Dispatch(po, pusho, gox, goy, true));

                let p_rn = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_RES_ADD_RMSNORM_Q8,
                        [&keep[i_mtp_cur], &keep[i_sub], &keep[mtp.i_post_norm], &keep[i_xn_f32], &keep[i_xn_q8], &keep[i_xn_sa], d, d],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_rn,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_RES_ADD_RMSNORM_Q8, e as u32, 1, 0, 0, 0, eps, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
            } else {
                let p_n1 = push_pipe(
                    pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_RMSNORM_Q8,
                        [&keep[i_mtp_cur], &keep[mtp.i_post_norm], &keep[i_xn_f32], &keep[i_xn_q8], &keep[i_xn_sa], d, d, d],
                    )?,
                );
                steps.push(NhItem::Dispatch(
                    p_n1,
                    bytemuck::bytes_of(&nh_op_push(NH_OP_RMSNORM_Q8, e as u32, 1, 0, 0, 0, eps, 0.0)).to_vec(),
                    1,
                    m,
                    true,
                ));
            }

            if m > 1 {
                let last = (m - 1) as u64;
                steps.push(NhItem::Copy(i_mtp_cur, last * (e as u64) * 4, i_mtp_cur, 0, (e as u64) * 4));
                steps.push(NhItem::Copy(i_xn_f32, last * (e as u64) * 4, i_xn_f32, 0, (e as u64) * 4));
                steps.push(NhItem::Copy(i_xn_q8, last * (e as u64), i_xn_q8, 0, e as u64));
                steps.push(NhItem::Copy(i_xn_sa, last * ((e / 32) as u64) * 4, i_xn_sa, 0, ((e / 32) as u64) * 4));
            }

            match &mtp.ffn {
                NhMtpFfn::Dense(df) => {
                    let (pu, pushu, gux, guy) = df.w_up.pipe_decode(gpu, &keep, pipes, 1, i_xn_f32, i_xn_q8, i_xn_sa, i_up, qctx)?;
                    steps.push(NhItem::Dispatch(pu, pushu, gux, guy, true));
                    let p_r = push_pipe(
                        pipes,
                        pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_up], d, &keep[i_act_q8], &keep[i_act_sa], d, d, d, d])?,
                    );
                    steps.push(NhItem::Dispatch(
                        p_r,
                        bytemuck::bytes_of(&nh_op_push(NH_OP_RELU2_ACT, n_ff_dense as u32, 0, 1, 0, 0, 0.0, 0.0)).to_vec(),
                        ((n_ff_dense / 32) as u32).div_ceil(8),
                        1,
                        true,
                    ));
                    let (pdn, pushdn, gdx, gdy) = df.w_down.pipe_decode(gpu, &keep, pipes, 1, d_idx, i_act_q8, i_act_sa, i_sub, qctx)?;
                    steps.push(NhItem::Dispatch(pdn, pushdn, gdx, gdy, true));
                }
                NhMtpFfn::Moe(mw) => {
                    append_moe_decode(&mut steps, pipes, mw, 1, i_xn_f32, i_xn_q8, i_xn_sa, i_sub)?;
                }
            }

            let p_add = push_pipe(
                pipes,
                pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_mtp_cur], &keep[i_sub], &keep[i_mtp_cur], d, d, d, d, d])?,
            );
            steps.push(NhItem::Dispatch(
                p_add,
                bytemuck::bytes_of(&nh_op_push(NH_OP_PACK_OR_ADD, e as u32, 1, 0, 0, 0, 0.0, 0.0)).to_vec(),
                (e as u32).div_ceil(256),
                1,
                true,
            ));

            // CRITICAL: mean-subtracted LayerNorm (`shared_head_norm`), NOT RMSNorm!
            let p_ln = push_pipe(
                pipes,
                pipe_nh_op(
                    gpu,
                    NH_OP_LAYERNORM,
                    [&keep[i_mtp_cur], &keep[mtp.i_sh_norm], d, &keep[i_xn_q8], &keep[i_xn_sa], &keep[i_xn_f32], d, d],
                )?,
            );
            steps.push(NhItem::Dispatch(
                p_ln,
                bytemuck::bytes_of(&nh_op_push(NH_OP_LAYERNORM, e as u32, 0b110, 0, 0, 0, cfg.layer_norm_eps, 0.0)).to_vec(),
                1,
                1,
                true,
            ));

            let (ph, pushh, ghx, ghy) = draft_head.pipe_decode(gpu, &keep, pipes, 1, i_xn_f32, i_xn_q8, i_xn_sa, i_mtp_logits, qctx)?;
            steps.push(NhItem::Dispatch(ph, pushh, ghx, ghy, true));
            let p_am = push_pipe(
                pipes,
                pipe_nh_op(gpu, NH_OP_ARGMAX_ROWS, [&keep[i_mtp_logits], &keep[i_mtp_argmax], d, d, d, d, d, d])?,
            );
            steps.push(NhItem::Dispatch(
                p_am,
                bytemuck::bytes_of(&nh_op_push(NH_OP_ARGMAX_ROWS, mtp_draft_vocab as u32, 0, 0, 0, 0, 0.0, 0.0)).to_vec(),
                1,
                1,
                true,
            ));

            let mut items: Vec<Item> = Vec::with_capacity(steps.len());
            for st in &steps {
                match st {
                    NhItem::Dispatch(pi, push, gx, gy, bar) => {
                        if push.len() == 28 && *gx == 8 && *gy == nkv as u32 && m > 1 {
                            items.push(Item::Dispatch3(&pipes[*pi], push, *gx, *gy, m, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    NhItem::Copy(s, so, dst_b, doff, sz) => {
                        items.push(Item::Copy(&keep[*s], *so, &keep[*dst_b], *doff, *sz));
                    }
                }
            }
            gpu.record_items(&items)
        };

        let (cmd_mtp, cmd_mtp_rec) = if let Some(ref mtp) = mtp_w {
            let draft_head = mtp_draft_head_opt.as_ref().unwrap_or(&mtp.w_head);
            let mut cmds = Vec::with_capacity(m_max);
            for m in 1..=m_max {
                cmds.push(build_mtp_cmd(mtp, draft_head, m as u32, false, &mut pipes)?);
            }
            let rec = build_mtp_cmd(mtp, draft_head, 1, true, &mut pipes)?;
            (cmds, Some(rec))
        } else {
            (Vec::new(), None)
        };

        // ---- Prefill & Segmented `eval_logits_batch` Buffers + Template Steps ----
        let i_pf_h = alloc_f32(&mut keep, gpu, n_cap * e)?;
        let i_pf_xn_f16 = alloc_u32(&mut keep, gpu, n_cap * (e / 2).max(1))?;
        let i_pf_qkv = alloc_f32(&mut keep, gpu, n_cap * d_in.max(qd).max(e).max(1))?;
        let i_pf_k = alloc_f32(&mut keep, gpu, n_cap * kvd.max(1))?;
        let i_pf_v = alloc_f32(&mut keep, gpu, n_cap * kvd.max(1))?;
        let i_pf_sub = alloc_f32(&mut keep, gpu, n_cap * e)?;
        let i_pf_ssm_y = alloc_f32(&mut keep, gpu, n_cap * d_inner.max(1))?;
        let big_elems = n_cap * d_xbc.max(d_inner).max(n_ff_dense).max(qd).max(e).max(vocab).max(1);
        let i_pf_big0 = alloc_f32(&mut keep, gpu, big_elems)?;
        let i_pf_big1 = alloc_u32(&mut keep, gpu, n_cap * (n_ff_dense.max(d_inner).max(qd).max(n_ff_sh) / 2).max(1))?;
        let i_pf_sh_f16 = alloc_u32(&mut keep, gpu, n_cap * (n_ff_sh / 2).max(1))?;
        let i_pf_sh_out = alloc_f32(&mut keep, gpu, n_cap * e)?;
        let i_pf_moe_mid = alloc_u32(&mut keep, gpu, n_cap * k_exp * (n_ff_exp / 2).max(1))?;
        let i_pf_moe_down = alloc_f32(&mut keep, gpu, n_cap * k_exp * moe_inp.max(e))?;
        let i_pf_router = alloc_f32(&mut keep, gpu, n_cap * n_exp)?;
        let i_pf_exp_ids = alloc_u32(&mut keep, gpu, n_cap * k_exp)?;
        let i_pf_exp_rw = alloc_f32(&mut keep, gpu, n_cap * k_exp)?;
        let i_pf_sslots = alloc_u32(&mut keep, gpu, n_cap * k_exp)?;
        let i_pf_inv = alloc_u32(&mut keep, gpu, n_cap * k_exp)?;
        let i_pf_gather = alloc_u32(&mut keep, gpu, n_cap)?;
        let i_pf_ttab = alloc_u32(&mut keep, gpu, 1 + (n_cap * k_exp + n_exp) * 3)?;
        let i_pf_lat_f32 = alloc_f32(&mut keep, gpu, n_cap * moe_inp.max(e))?;
        let i_pf_lat_f16 = alloc_u32(&mut keep, gpu, n_cap * (moe_inp.max(e) / 2).max(1))?;
        let i_pf_segs = alloc_u32(&mut keep, gpu, n_cap * 8)?;
        let i_pf_mamba_segs = alloc_u32(&mut keep, gpu, n_cap * 2)?;
        let i_pf_kv_pos = alloc_u32(&mut keep, gpu, 1 + n_cap)?;
        let i_mtp_pf_h_all = alloc_f32(&mut keep, gpu, if has_mtp { n_cap * e } else { 4 })?;

        let (mm_bm, mm_bn) = mm_tile(gpu);
        let mut pf_steps: Vec<PfStep> = Vec::new();
        {
            let d = &keep[d_idx];
            let first_norm = match &trunk_layers[0] {
                NhLayerW::Mamba2 { i_norm, .. }
                | NhLayerW::Attention { i_norm, .. }
                | NhLayerW::DenseMlp { i_norm, .. }
                | NhLayerW::Moe { i_norm, .. } => *i_norm,
            };
            let p_n0 = push_pipe(
                &mut pipes,
                pipe_nh_op(
                    gpu,
                    NH_OP_RMSNORM_F16,
                    [&keep[i_pf_h], &keep[first_norm], &keep[i_pf_xn_f16], d, d, d, d, d],
                )?,
            );
            pf_steps.push(PfStep::Op {
                pi: p_n0,
                push: nh_op_push(NH_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                gy_mul: 1,
                bar: true,
            });

            for (il, lyr) in trunk_layers.iter().enumerate() {
                match lyr {
                    NhLayerW::Mamba2 { m: mw, .. } => {
                        let (pin, m_r, k_r) = mw.w_in.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_qkv], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pin, m: m_r, k: k_r, bm: mm_bm, bn: mm_bn, bar: true });

                        let p_cv = push_pipe(
                            &mut pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_MAMBA2_CONV_SILU,
                                [&keep[i_pf_qkv], &keep[mw.i_conv_w], &keep[mw.i_conv_b], &keep[i_conv_state], &keep[i_pf_big0], &keep[i_pf_mamba_segs], d, d],
                            )?,
                        );
                        pf_steps.push(PfStep::MambaConv {
                            pi: p_cv,
                            m_idx: mw.m_idx,
                            d_inner: d_inner as u32,
                            d_xbc: d_xbc as u32,
                            d_in: d_in as u32,
                            n_mamba: n_mamba as u32,
                        });

                        let p_ssm = push_pipe(
                            &mut pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_MAMBA2_SSM_SCAN,
                                [&keep[i_pf_qkv], &keep[i_pf_big0], &keep[mw.i_ssm_params], &keep[i_ssm_state], &keep[i_pf_ssm_y], &keep[i_pf_mamba_segs], d, d],
                            )?,
                        );
                        let pi_ssd = if cfg!(target_os = "macos")
                            && cfg.ssm_head_dim == 64
                            && cfg.ssm_d_state == 128
                        {
                            Some(push_pipe(
                                &mut pipes,
                                pipe_nh_ssd_chunk(
                                    gpu,
                                    [&keep[i_pf_qkv], &keep[i_pf_big0], &keep[mw.i_ssm_params], &keep[i_ssm_state], &keep[i_pf_ssm_y], &keep[i_pf_mamba_segs]],
                                )?,
                            ))
                        } else {
                            None
                        };
                        let a1 = cfg.ssm_n_head | (cfg.ssm_head_dim << 16);
                        let a2 = cfg.ssm_d_state | (cfg.ssm_n_group << 16);
                        pf_steps.push(PfStep::MambaScan {
                            pi: p_ssm,
                            pi_ssd,
                            m_idx: mw.m_idx,
                            d_inner: d_inner as u32,
                            a1,
                            a2,
                            n_mamba: n_mamba as u32,
                            gx: cfg.ssm_n_head,
                            gy: cfg.ssm_head_dim.div_ceil(8),
                        });

                        let p_gn = push_pipe(
                            &mut pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_GROUPED_RMSNORM,
                                [&keep[i_pf_ssm_y], &keep[mw.i_ssm_norm], &keep[i_pf_big1], d, d, d, d, d],
                            )?,
                        );
                        pf_steps.push(PfStep::Op {
                            pi: p_gn,
                            push: nh_op_push(NH_OP_GROUPED_RMSNORM, d_inner as u32, n_grp as u32, 1, 0, 0, eps, 0.0),
                            gx: n_grp as u32,
                            gy_is_n: true,
                            gy_mul: 1,
                            bar: true,
                        });

                        let (pout, m_r, k_r) = mw.w_out.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_big1], &keep[i_pf_sub], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pout, m: m_r, k: k_r, bm: mm_bm, bn: mm_bn, bar: true });
                    }
                    NhLayerW::Attention { a: aw, .. } => {
                        let (pq, mq, kq) = aw.w_q.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_qkv], false, i_tab)?;
                        let (pk, mk, kk) = aw.w_k.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_k], false, i_tab)?;
                        let (pv, mv, kv) = aw.w_v.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_v], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pq, m: mq, k: kq, bm: mm_bm, bn: mm_bn, bar: true });
                        pf_steps.push(PfStep::Mm { pi: pk, m: mk, k: kk, bm: mm_bm, bn: mm_bn, bar: false });
                        pf_steps.push(PfStep::Mm { pi: pv, m: mv, k: kv, bm: mm_bm, bn: mm_bn, bar: false });

                        let p_kvw = push_pipe(
                            &mut pipes,
                            pipe_nh_op(gpu, NH_OP_KV_WRITE, [&keep[i_pf_k], &keep[i_pf_v], &keep[i_kv_cache], &keep[i_pf_kv_pos], d, d, d, d])?,
                        );
                        pf_steps.push(PfStep::KvWrite { pi: p_kvw, kv_slot: aw.kv_slot, n_kv: nkv as u32, hd: hd as u32 });

                        let p_fa = push_pipe(
                            &mut pipes,
                            pipe_nh_attn(gpu, hd as u32, 2, [&keep[i_pf_qkv], &keep[i_kv_cache], &keep[i_pf_big1], &keep[i_pf_segs], d])?,
                        );
                        pf_steps.push(PfStep::Attn {
                            pi: p_fa,
                            kv_slot: aw.kv_slot,
                            n_head: nh as u32,
                            n_kv: nkv as u32,
                            scale: cfg.attn_scale,
                        });

                        let (po, mo, ko) = aw.w_o.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_big1], &keep[i_pf_sub], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: po, m: mo, k: ko, bm: mm_bm, bn: mm_bn, bar: true });
                    }
                    NhLayerW::DenseMlp { f: df, .. } => {
                        let (pu, mu, ku) = df.w_up.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_big0], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pu, m: mu, k: ku, bm: mm_bm, bn: mm_bn, bar: true });
                        let p_r = push_pipe(
                            &mut pipes,
                            pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_pf_big0], &keep[i_pf_big1], d, d, d, d, d, d])?,
                        );
                        pf_steps.push(PfStep::Op {
                            pi: p_r,
                            push: nh_op_push(NH_OP_RELU2_ACT, n_ff_dense as u32, 1, 0, 0, 0, 0.0, 0.0),
                            gx: ((n_ff_dense / 2) as u32).div_ceil(256),
                            gy_is_n: true,
                            gy_mul: 1,
                            bar: true,
                        });
                        let (pdn, mdn, kdn) = df.w_down.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_big1], &keep[i_pf_sub], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pdn, m: mdn, k: kdn, bm: mm_bm, bn: mm_bn, bar: true });
                    }
                    NhLayerW::Moe { m: mw, .. } => {
                        let (prt, mrt, krt) = mw.w_router.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_router], false, i_tab)?;
                        let (pshu, mshu, kshu) = mw.w_sh_up.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_big0], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: prt, m: mrt, k: krt, bm: mm_bm, bn: mm_bn, bar: true });
                        pf_steps.push(PfStep::Mm { pi: pshu, m: mshu, k: kshu, bm: mm_bm, bn: mm_bn, bar: false });

                        let mut exp_x_f16 = i_pf_xn_f16;
                        if let Some(ref ld) = mw.lat_down {
                            let (pld, mld, kld) = ld.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_lat_f16], true, i_tab)?;
                            pf_steps.push(PfStep::Mm { pi: pld, m: mld, k: kld, bm: mm_bm, bn: mm_bn, bar: false });
                            exp_x_f16 = i_pf_lat_f16;
                        }
                        let p_top = push_pipe(
                            &mut pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_ROUTER_SIGMOID_TOPK,
                                [&keep[i_pf_router], &keep[mw.i_exp_bias], &keep[i_pf_exp_ids], &keep[i_pf_exp_rw], d, d, d, d],
                            )?,
                        );
                        pf_steps.push(PfStep::Op {
                            pi: p_top,
                            push: nh_op_push(
                                NH_OP_ROUTER_SIGMOID_TOPK,
                                n_exp as u32,
                                k_exp as u32,
                                u32::from(mw.has_bias),
                                u32::from(cfg.expert_weights_norm),
                                0,
                                cfg.expert_weights_scale,
                                0.0,
                            ),
                            gx: 1,
                            gy_is_n: true,
                            gy_mul: 1,
                            bar: true,
                        });

                        let p_rsh = push_pipe(
                            &mut pipes,
                            pipe_nh_op(gpu, NH_OP_RELU2_ACT, [&keep[i_pf_big0], &keep[i_pf_sh_f16], d, d, d, d, d, d])?,
                        );
                        pf_steps.push(PfStep::Op {
                            pi: p_rsh,
                            push: nh_op_push(NH_OP_RELU2_ACT, n_ff_sh as u32, 1, 0, 0, 0, 0.0, 0.0),
                            gx: ((n_ff_sh / 2) as u32).div_ceil(256),
                            gy_is_n: true,
                            gy_mul: 1,
                            bar: false,
                        });

                        let p_sort = push_pipe(
                            &mut pipes,
                            pipe_nh_op(
                                gpu,
                                NH_OP_MOE_SORT_TILES,
                                [&keep[i_pf_exp_ids], &keep[i_pf_sslots], &keep[i_pf_inv], &keep[i_pf_ttab], d, d, d, d],
                            )?,
                        );
                        pf_steps.push(PfStep::MoeSort { pi: p_sort, ne: n_exp as u32, k_exp: k_exp as u32 });

                        let (pshd, mshd, kshd) = mw.w_sh_down.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_sh_f16], &keep[i_pf_sh_out], false, i_tab)?;
                        pf_steps.push(PfStep::Mm { pi: pshd, m: mshd, k: kshd, bm: mm_bm, bn: mm_bn, bar: true });

                        let pu_mm = mw.w_up_exps.pipe_moe_mm_locked(
                            gpu,
                            &keep,
                            &mut pipes,
                            0,
                            true,
                            &keep[exp_x_f16],
                            &keep[i_pf_sslots],
                            &keep[i_pf_ttab],
                            d,
                            &keep[i_pf_moe_mid],
                            i_tab,
                        )?;
                        pf_steps.push(PfStep::MoeMm {
                            pi: pu_mm,
                            m: n_ff_exp as u32,
                            k: moe_inp as u32,
                            k_exp: k_exp as u32,
                            bar: false,
                        });

                        let pd_mm = mw.w_down_exps.pipe_moe_mm_locked(
                            gpu,
                            &keep,
                            &mut pipes,
                            1,
                            false,
                            &keep[i_pf_moe_mid],
                            &keep[i_pf_sslots],
                            &keep[i_pf_ttab],
                            &keep[i_pf_exp_rw],
                            &keep[i_pf_moe_down],
                            i_tab,
                        )?;
                        pf_steps.push(PfStep::MoeMm {
                            pi: pd_mm,
                            m: moe_inp as u32,
                            k: n_ff_exp as u32,
                            k_exp: k_exp as u32,
                            bar: true,
                        });

                        if let Some(ref lu) = mw.lat_up {
                            let p_c0 = push_pipe(
                                &mut pipes,
                                pipe_nh_op(
                                    gpu,
                                    NH_OP_MOE_COMBINE_ADD,
                                    [&keep[i_pf_moe_down], d, &keep[i_pf_lat_f32], &keep[i_pf_inv], d, d, d, d],
                                )?,
                            );
                            pf_steps.push(PfStep::MoeCombine {
                                pi: p_c0,
                                cols: moe_inp as u32,
                                k_exp: k_exp as u32,
                                has_aux: false,
                            });
                            let p_pk = push_pipe(
                                &mut pipes,
                                pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_pf_lat_f32], &keep[i_pf_lat_f16], d, d, d, d, d, d])?,
                            );
                            pf_steps.push(PfStep::Op {
                                pi: p_pk,
                                push: nh_op_push(NH_OP_PACK_OR_ADD, moe_inp as u32, 0, 1, 0, 0, 0.0, 0.0),
                                gx: 1,
                                gy_is_n: true,
                                gy_mul: 1,
                                bar: true,
                            });
                            let (plu, mlu, klu) = lu.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_lat_f16], &keep[i_pf_big0], false, i_tab)?;
                            pf_steps.push(PfStep::Mm { pi: plu, m: mlu, k: klu, bm: mm_bm, bn: mm_bn, bar: true });
                            let p_add = push_pipe(
                                &mut pipes,
                                pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_pf_big0], &keep[i_pf_sh_out], &keep[i_pf_sub], d, d, d, d, d])?,
                            );
                            pf_steps.push(PfStep::Op {
                                pi: p_add,
                                push: nh_op_push(NH_OP_PACK_OR_ADD, e as u32, 1, 0, 0, 0, 0.0, 0.0),
                                gx: (e as u32).div_ceil(256),
                                gy_is_n: true,
                                gy_mul: 1,
                                bar: true,
                            });
                        } else {
                            let p_c = push_pipe(
                                &mut pipes,
                                pipe_nh_op(
                                    gpu,
                                    NH_OP_MOE_COMBINE_ADD,
                                    [&keep[i_pf_moe_down], &keep[i_pf_sh_out], &keep[i_pf_sub], &keep[i_pf_inv], d, d, d, d],
                                )?,
                            );
                            pf_steps.push(PfStep::MoeCombine {
                                pi: p_c,
                                cols: e as u32,
                                k_exp: k_exp as u32,
                                has_aux: true,
                            });
                        }
                    }
                }

                if il + 1 < trunk_layers.len() {
                    let next_norm = match &trunk_layers[il + 1] {
                        NhLayerW::Mamba2 { i_norm, .. }
                        | NhLayerW::Attention { i_norm, .. }
                        | NhLayerW::DenseMlp { i_norm, .. }
                        | NhLayerW::Moe { i_norm, .. } => *i_norm,
                    };
                    let p_rn = push_pipe(
                        &mut pipes,
                        pipe_nh_op(
                            gpu,
                            NH_OP_RES_ADD_RMSNORM_F16,
                            [&keep[i_pf_h], &keep[i_pf_sub], &keep[next_norm], &keep[i_pf_xn_f16], d, d, d, d],
                        )?,
                    );
                    pf_steps.push(PfStep::Op {
                        pi: p_rn,
                        push: nh_op_push(NH_OP_RES_ADD_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0),
                        gx: 1,
                        gy_is_n: true,
                        gy_mul: 1,
                        bar: true,
                    });
                } else {
                    let p_add = push_pipe(
                        &mut pipes,
                        pipe_nh_op(gpu, NH_OP_PACK_OR_ADD, [&keep[i_pf_h], &keep[i_pf_sub], &keep[i_pf_h], d, d, d, d, d])?,
                    );
                    pf_steps.push(PfStep::Op {
                        pi: p_add,
                        push: nh_op_push(NH_OP_PACK_OR_ADD, e as u32, 1, 0, 0, 0, 0.0, 0.0),
                        gx: (e as u32).div_ceil(256),
                        gy_is_n: true,
                        gy_mul: 1,
                        bar: true,
                    });
                }
            }
        }

        let _ = (max_proj_out, i_pf_sh_f16, i_pf_sh_out, i_tok_emb, n_kv_slots, i_mtp_pf_h_all);
        let pi_pf_out_norm = push_pipe(
            &mut pipes,
            pipe_nh_op(
                gpu,
                NH_OP_RMSNORM_F16,
                [&keep[i_pf_h], &keep[i_out_norm], &keep[i_pf_xn_f16], &keep[i_pf_gather], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy]],
            )?,
        );
        let (pi_pf_out_head, _, _) = w_out_head.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_big0], false, i_tab)?;
        let _pi_pf_argmax = push_pipe(
            &mut pipes,
            pipe_nh_op(
                gpu,
                NH_OP_ARGMAX_ROWS,
                [&keep[i_pf_big0], &keep[i_argmax], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy]],
            )?,
        );

        let mtp_kv_prefill = if let Some(ref mtp) = mtp_w {
            if let Some((i_an, ref aw)) = mtp.attn {
                let d = &keep[i_dummy];
                let pi_concat = push_pipe(
                    &mut pipes,
                    pipe_nh_op(
                        gpu,
                        NH_OP_MTP_EH_CONCAT,
                        [&keep[i_pf_sub], &keep[i_pf_h], &keep[mtp.i_enorm], &keep[mtp.i_hnorm], &keep[i_pf_big0], d, d, d],
                    )?,
                );
                let (pi_eh, eh_m, eh_k) = mtp.w_eh_proj.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_big0], &keep[i_pf_qkv], false, i_tab)?;
                let pi_norm = push_pipe(
                    &mut pipes,
                    pipe_nh_op(gpu, NH_OP_RMSNORM_F16, [&keep[i_pf_qkv], &keep[i_an], &keep[i_pf_xn_f16], d, d, d, d, d])?,
                );
                let (pi_k, k_m, k_k) = aw.w_k.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_k], false, i_tab)?;
                let (pi_v, v_m, v_k) = aw.w_v.pipe_mm_locked(gpu, &keep, &mut pipes, &keep[i_pf_xn_f16], &keep[i_pf_v], false, i_tab)?;
                let pi_kvw = push_pipe(
                    &mut pipes,
                    pipe_nh_op(gpu, NH_OP_KV_WRITE, [&keep[i_pf_k], &keep[i_pf_v], &keep[i_kv_cache], &keep[i_pf_kv_pos], d, d, d, d])?,
                );
                Some(MtpKvPrefill {
                    pi_concat,
                    pi_eh,
                    eh_m,
                    eh_k,
                    pi_norm,
                    pi_k,
                    k_m,
                    k_k,
                    pi_v,
                    v_m,
                    v_k,
                    pi_kvw,
                    kv_slot: aw.kv_slot,
                })
            } else {
                None
            }
        } else {
            None
        };

        let mut rt = Self {
            cfg: cfg.clone(),
            ctx,
            keep,
            pipes,
            emb_canon,
            emb_bytes,
            emb_row_bytes,
            has_mtp,
            i_conv_state,
            i_ssm_state,
            i_kv_cache,
            kv_slot_bytes: 2 * nkv.max(1) * (hd / 2).max(1) * 4,
            conv_bank_bytes,
            ssm_bank_bytes,
            n_banks,
            m_max,
            cur_bank: 0,
            n_cap,
            i_frame,
            i_h,
            i_logits,
            i_argmax,
            cmd_m,
            cmd_mtp,
            cmd_mtp_rec,
            i_mtp_emb,
            i_mtp_logits,
            i_mtp_argmax,
            mtp_draft_vocab,
            prediction_tokens: None,
            pf_steps,
            i_pf_h,
            i_pf_sub,
            i_pf_big0,
            i_pf_gather,
            i_pf_segs,
            i_pf_mamba_segs,
            i_pf_kv_pos,
            pi_pf_out_norm,
            pi_pf_out_head,
            prefix_slots,
            next_prefix_evict: 0,
            batch_ckpt,
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            mtp_kv_len: 0,
            last_prefix_hit: 0,
            last_prefix_report: prefix_cache::PrefixReport::default(),
            mtp_kv_prefill,
            last_mtp_accepted: 0,
            last_mtp_drafted: 0,
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), nh_kv_snapshot_ident(&trunk_g.path))),
        };
        // A first prefill or step can read recycled Mamba banks before any prefix lookup.
        rt.reset_state(gpu)?;
        Ok(rt)
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, nh_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"NHKS");
        const VERSION: u32 = 1;
        let mut w = Vec::with_capacity(8 * 12);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.cfg.n_attn_layers as u64,
            self.cfg.n_mamba_layers as u64,
            self.has_mtp as u64,
            self.kv_slot_bytes as u64,
            self.conv_bank_bytes as u64,
            self.ssm_bank_bytes as u64,
        ]) {
            put(v);
        }
        w
    }

    /// Persist live Mamba-2 state, trunk + MTP attention KV, and populated Mamba prefix
    /// checkpoints atomically to `<path>`.
    pub fn save_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let kv_len = self.gpu_kv_tokens.len();
        let hist_len = if self.tok_hist.len() <= kv_len
            && self.gpu_kv_tokens[..self.tok_hist.len()] == self.tok_hist[..]
        {
            self.tok_hist.len()
        } else {
            0
        };
        let populated_slots: Vec<usize> = self
            .prefix_slots
            .iter()
            .enumerate()
            .filter(|(_, ps)| {
                ps.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN
                    && ps.tokens.len() <= kv_len
                    && self.gpu_kv_tokens[..ps.tokens.len()] == ps.tokens[..]
            })
            .map(|(i, _)| i)
            .collect();
        if kv_len < prefix_cache::MIN_ANCHOR_LEN
            || (hist_len < prefix_cache::MIN_ANCHOR_LEN && populated_slots.is_empty())
        {
            eprintln!("NemotronH: kv snapshot skipped: no reusable prefix state is populated");
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let n_attn = self.cfg.n_attn_layers as u64;
        let has_mamba = self.cfg.n_mamba_layers > 0;
        let mtp_len = if self.has_mtp { self.mtp_kv_len.min(kv_len) } else { 0 };
        let kv_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
        let kv_layer_bytes = kv_len as u64 * self.kv_slot_bytes as u64;
        let mtp_layer_bytes = mtp_len as u64 * self.kv_slot_bytes as u64;
        let conv_bytes = if has_mamba { self.conv_bank_bytes as u64 } else { 0 };
        let ssm_bytes = if has_mamba { self.ssm_bank_bytes as u64 } else { 0 };
        let stage_bytes = kv_layer_bytes.max(conv_bytes).max(ssm_bytes).max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident))?;
        for v in [kv_len as u64, hist_len as u64, mtp_len as u64] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(bytemuck::cast_slice(&self.gpu_kv_tokens[..kv_len]))?;
        out.write_all(bytemuck::cast_slice(&self.tok_hist[..hist_len]))?;

        if has_mamba {
            let s_conv = self.cur_bank as u64 * conv_bytes;
            let s_ssm = self.cur_bank as u64 * ssm_bytes;
            gpu.run_items(&[Item::Copy(&self.keep[self.i_conv_state], s_conv, &stage, 0, conv_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..conv_bytes as usize])?;
            out.write_all(&buf[..conv_bytes as usize])?;

            gpu.run_items(&[Item::Copy(&self.keep[self.i_ssm_state], s_ssm, &stage, 0, ssm_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..ssm_bytes as usize])?;
            out.write_all(&buf[..ssm_bytes as usize])?;
        }

        for l in 0..n_attn {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_cache], l * kv_stride, &stage, 0, kv_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..kv_layer_bytes as usize])?;
            out.write_all(&buf[..kv_layer_bytes as usize])?;
        }
        if self.has_mtp && mtp_len > 0 {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_cache], n_attn * kv_stride, &stage, 0, mtp_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..mtp_layer_bytes as usize])?;
            out.write_all(&buf[..mtp_layer_bytes as usize])?;
        }

        out.write_all(&(populated_slots.len() as u64).to_le_bytes())?;
        for &si in &populated_slots {
            let ps = &self.prefix_slots[si];
            out.write_all(&(ps.tokens.len() as u64).to_le_bytes())?;
            out.write_all(bytemuck::cast_slice(&ps.tokens))?;
            gpu.run_items(&[Item::Copy(&self.keep[ps.i_conv_copy], 0, &stage, 0, conv_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..conv_bytes as usize])?;
            out.write_all(&buf[..conv_bytes as usize])?;

            gpu.run_items(&[Item::Copy(&self.keep[ps.i_ssm_copy], 0, &stage, 0, ssm_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..ssm_bytes as usize])?;
            out.write_all(&buf[..ssm_bytes as usize])?;
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "NemotronH: wrote kv snapshot {} ({kv_len} tokens, {} slots, mtp={mtp_len}, {:.1} MiB) in {:.1} ms",
            path.display(),
            populated_slots.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a Mamba-2 + KV + prefix-checkpoint snapshot saved by the previous process.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident);
        let res = (|| -> Result<(usize, usize, usize)> {
            let mut pos = 0usize;
            let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
                let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
                *pos += n;
                Ok(s)
            };
            ensure!(
                take(&mut pos, header.len())? == header.as_slice(),
                "written for a different model, context, MTP or KV geometry"
            );
            let read_u64 = |pos: &mut usize| -> Result<u64> {
                Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
            };
            let kv_len = read_u64(&mut pos)? as usize;
            let hist_len = read_u64(&mut pos)? as usize;
            let mtp_len = read_u64(&mut pos)? as usize;
            ensure!(
                kv_len >= prefix_cache::MIN_ANCHOR_LEN
                    && kv_len <= self.ctx as usize
                    && hist_len <= kv_len
                    && mtp_len <= kv_len
                    && (self.has_mtp || mtp_len == 0),
                "invalid bounds kv_len={kv_len} hist_len={hist_len} mtp_len={mtp_len} (ctx {})",
                self.ctx
            );
            let gpu_kv_tokens: Vec<u32> = take(&mut pos, kv_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let tok_hist: Vec<u32> = take(&mut pos, hist_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let has_mamba = self.cfg.n_mamba_layers > 0;
            let (conv_live, ssm_live) = if has_mamba {
                (take(&mut pos, self.conv_bank_bytes)?, take(&mut pos, self.ssm_bank_bytes)?)
            } else {
                (&[][..], &[][..])
            };
            let n_attn = self.cfg.n_attn_layers as usize;
            let kv_layer_bytes = kv_len * self.kv_slot_bytes;
            let mut kv_slices = Vec::with_capacity(n_attn);
            for _ in 0..n_attn {
                kv_slices.push(take(&mut pos, kv_layer_bytes)?);
            }
            let mtp_slice = if self.has_mtp && mtp_len > 0 {
                Some(take(&mut pos, mtp_len * self.kv_slot_bytes)?)
            } else {
                None
            };
            let n_saved = read_u64(&mut pos)? as usize;
            ensure!(n_saved <= self.prefix_slots.len(), "{n_saved} slots");
            let mut parsed: Vec<(Vec<u32>, &[u8], &[u8])> = Vec::with_capacity(n_saved);
            for _ in 0..n_saved {
                let s_len = read_u64(&mut pos)? as usize;
                ensure!(
                    s_len >= prefix_cache::MIN_ANCHOR_LEN && s_len <= kv_len,
                    "slot len {s_len} > {kv_len}"
                );
                let tokens: Vec<u32> = take(&mut pos, s_len * 4)?
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let conv = take(&mut pos, self.conv_bank_bytes)?;
                let ssm = take(&mut pos, self.ssm_bank_bytes)?;
                parsed.push((tokens, conv, ssm));
            }
            ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

            if has_mamba {
                gpu.write_buf_at(&self.keep[self.i_conv_state], 0, conv_live)?;
                gpu.write_buf_at(&self.keep[self.i_ssm_state], 0, ssm_live)?;
            }
            let kv_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
            for (l, data) in kv_slices.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_cache], l as u64 * kv_stride, data)?;
            }
            if let Some(data) = mtp_slice {
                gpu.write_buf_at(&self.keep[self.i_kv_cache], n_attn as u64 * kv_stride, data)?;
            }
            for ps in &mut self.prefix_slots {
                ps.tokens.clear();
            }
            for (i, (tokens, conv, ssm)) in parsed.into_iter().enumerate() {
                let i_cc = self.prefix_slots[i].i_conv_copy;
                let i_sc = self.prefix_slots[i].i_ssm_copy;
                gpu.write_buf(&self.keep[i_cc], conv)?;
                gpu.write_buf(&self.keep[i_sc], ssm)?;
                self.prefix_slots[i].tokens = tokens;
            }
            if let Some(ref mut ck) = self.batch_ckpt {
                ck.tokens.clear();
            }
            self.gpu_kv_tokens = gpu_kv_tokens;
            self.tok_hist = tok_hist;
            self.mtp_kv_len = mtp_len;
            self.cur_bank = 0;
            self.last_prefix_hit = 0;
            self.next_prefix_evict = if self.prefix_slots.is_empty() { 0 } else { n_saved % self.prefix_slots.len() };
            Ok((kv_len, n_saved, mtp_len))
        })();

        match res {
            Ok((kv_len, n_saved, mtp_len)) => {
                eprintln!(
                    "NemotronH: restored kv snapshot {} ({kv_len} tokens, {n_saved} slots, mtp={mtp_len}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / (1u64 << 20) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("NemotronH: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    pub(crate) fn embed_token(&self, tok: u32, out: &mut [f32]) {
        let row = &self.emb_bytes[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        dequant_row(self.emb_canon, row, out);
    }

    pub fn has_mtp(&self) -> bool {
        self.has_mtp
    }

    pub fn last_mtp_stats(&self) -> (usize, usize) {
        (self.last_mtp_accepted, self.last_mtp_drafted)
    }

    pub fn set_prediction_tokens(&mut self, toks: Option<Vec<u32>>) {
        self.prediction_tokens = toks;
    }

    pub fn last_prefix_report(&self) -> prefix_cache::PrefixReport {
        self.last_prefix_report.clone()
    }

    /// Tokens of `ids` that the next `generate_stream` would reuse from the live state or
    /// saved prefix checkpoints (CPU-only; changes nothing).
    pub fn reusable_prefix_len(&self, ids: &[u32], require_mtp_kv: bool) -> usize {
        let max_len = ids.len().saturating_sub(1);
        if max_len == 0 {
            return 0;
        }
        if !self.tok_hist.is_empty()
            && self.tok_hist.len() <= max_len
            && ids.starts_with(&self.tok_hist)
            && self.gpu_kv_tokens.len() >= self.tok_hist.len()
            && self.gpu_kv_tokens[..self.tok_hist.len()] == self.tok_hist[..]
            && (!require_mtp_kv || self.mtp_kv_len >= self.tok_hist.len())
        {
            return self.tok_hist.len();
        }
        self.prefix_slots
            .iter()
            .filter(|ps| {
                let l = ps.tokens.len();
                l > 0
                    && l <= max_len
                    && ps.tokens == ids[..l]
                    && self.gpu_kv_tokens.len() >= l
                    && self.gpu_kv_tokens[..l] == ids[..l]
                    && (!require_mtp_kv || self.mtp_kv_len >= l)
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0)
    }

    fn set_prefix_report(&mut self, prompt: &[u32], restored: usize) {
        let entries: Vec<&[u32]> = std::iter::once(self.tok_hist.as_slice())
            .chain(self.prefix_slots.iter().map(|ps| ps.tokens.as_slice()))
            .collect();
        self.last_prefix_report = prefix_cache::build_simple_report(prompt, restored, entries, false, false, false);
    }

    pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()> {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.last_prefix_hit = 0;
        self.cur_bank = 0;
        // Only bank 0 is read before being written after a reset: prefill starts from cur_bank = 0
        // and every multi-token verify round writes each ring bank before any later read.
        let conv_bytes = self.conv_bank_bytes as u64;
        let ssm_bytes = self.ssm_bank_bytes as u64;
        gpu.run_items(
            &[
                Item::Fill(&self.keep[self.i_conv_state], 0, conv_bytes, 0, false),
                Item::Fill(&self.keep[self.i_ssm_state], 0, ssm_bytes, 0, true),
            ],
            1,
        )?;
        Ok(())
    }

    fn restore_ckpt(&mut self, gpu: &Gpu, ckpt: &MambaPrefixCkpt) -> Result<()> {
        if self.cfg.n_mamba_layers == 0 {
            return Ok(());
        }
        self.cur_bank = 0;
        let _ = gpu.run_items(
            &[
                Item::Copy(&self.keep[ckpt.i_conv_copy], 0, &self.keep[self.i_conv_state], 0, self.conv_bank_bytes as u64),
                Item::Copy(&self.keep[ckpt.i_ssm_copy], 0, &self.keep[self.i_ssm_state], 0, self.ssm_bank_bytes as u64),
            ],
            1,
        )?;
        Ok(())
    }

    /// Prime the GPU-resident prefix cache (`allow_exact = true` for `eval_logits_batch`).
    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32], allow_exact: bool) -> Result<usize> {
        if prefix.is_empty() || prefix.len() > self.ctx as usize {
            self.set_prefix_report(prefix, 0);
            self.reset_state(gpu)?;
            return Ok(0);
        }
        let target_len = if allow_exact { prefix.len() } else { prefix.len().saturating_sub(1) };
        if self.tok_hist.len() == target_len
            && self.tok_hist == prefix[..target_len]
            && self.gpu_kv_tokens.len() >= target_len
            && self.gpu_kv_tokens[..target_len] == prefix[..target_len]
        {
            self.set_prefix_report(prefix, target_len);
            if let Some(ref mut ck) = self.batch_ckpt {
                ck.tokens.clear();
                ck.tokens.extend_from_slice(&prefix[..target_len]);
                let s_conv = self.cur_bank as u64 * self.conv_bank_bytes as u64;
                let s_ssm = self.cur_bank as u64 * self.ssm_bank_bytes as u64;
                if self.cfg.n_mamba_layers > 0 {
                    gpu.run_items(
                        &[
                            Item::Copy(&self.keep[self.i_conv_state], s_conv, &self.keep[ck.i_conv_copy], 0, self.conv_bank_bytes as u64),
                            Item::Copy(&self.keep[self.i_ssm_state], s_ssm, &self.keep[ck.i_ssm_copy], 0, self.ssm_bank_bytes as u64),
                        ],
                        1,
                    )?;
                }
            }
            self.last_prefix_hit = target_len;
            return Ok(target_len);
        }
        // Check saved prefix checkpoints (exact or strict prefix)
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l > 0
                && l <= target_len
                && ps.tokens == prefix[..l]
                && self.gpu_kv_tokens.len() >= l
                && self.gpu_kv_tokens[..l] == prefix[..l]
                && l > best_len
            {
                best_len = l;
                best_idx = Some(i);
            }
        }
        let mut start = 0usize;
        if let Some(si) = best_idx {
            let i_cc = self.prefix_slots[si].i_conv_copy;
            let i_sc = self.prefix_slots[si].i_ssm_copy;
            self.set_prefix_report(prefix, best_len);
            if self.cfg.n_mamba_layers > 0 {
                self.cur_bank = 0;
                gpu.run_items(
                    &[
                        Item::Copy(&self.keep[i_cc], 0, &self.keep[self.i_conv_state], 0, self.conv_bank_bytes as u64),
                        Item::Copy(&self.keep[i_sc], 0, &self.keep[self.i_ssm_state], 0, self.ssm_bank_bytes as u64),
                    ],
                    1,
                )?;
            }
            self.tok_hist.clear();
            self.tok_hist.extend_from_slice(&prefix[..best_len]);
            self.gpu_kv_tokens.truncate(best_len);
            start = best_len;
        } else {
            self.set_prefix_report(prefix, 0);
            self.reset_state(gpu)?;
        }

        if start < target_len {
            let _ = self.prefill_range(gpu, &prefix[start..target_len], start as u32, false)?;
            self.tok_hist.extend_from_slice(&prefix[start..target_len]);
            self.gpu_kv_tokens.extend_from_slice(&prefix[start..target_len]);
        }
        if target_len >= 16 && !self.prefix_slots.is_empty() {
            let si = self
                .prefix_slots
                .iter()
                .position(|s| s.tokens == prefix[..target_len])
                .unwrap_or_else(|| {
                    let s = self.next_prefix_evict % self.prefix_slots.len();
                    self.next_prefix_evict = (s + 1) % self.prefix_slots.len();
                    s
                });
            let i_cc = self.prefix_slots[si].i_conv_copy;
            let i_sc = self.prefix_slots[si].i_ssm_copy;
            if self.cfg.n_mamba_layers > 0 {
                let s_conv = self.cur_bank as u64 * self.conv_bank_bytes as u64;
                let s_ssm = self.cur_bank as u64 * self.ssm_bank_bytes as u64;
                gpu.run_items(
                    &[
                        Item::Copy(&self.keep[self.i_conv_state], s_conv, &self.keep[i_cc], 0, self.conv_bank_bytes as u64),
                        Item::Copy(&self.keep[self.i_ssm_state], s_ssm, &self.keep[i_sc], 0, self.ssm_bank_bytes as u64),
                    ],
                    1,
                )?;
            }
            self.prefix_slots[si].tokens.clear();
            self.prefix_slots[si].tokens.extend_from_slice(&prefix[..target_len]);
        }
        if let Some(ref mut ck) = self.batch_ckpt {
            ck.tokens.clear();
            ck.tokens.extend_from_slice(&prefix[..target_len]);
            if self.cfg.n_mamba_layers > 0 {
                let s_conv = self.cur_bank as u64 * self.conv_bank_bytes as u64;
                let s_ssm = self.cur_bank as u64 * self.ssm_bank_bytes as u64;
                gpu.run_items(
                    &[
                        Item::Copy(&self.keep[self.i_conv_state], s_conv, &self.keep[ck.i_conv_copy], 0, self.conv_bank_bytes as u64),
                        Item::Copy(&self.keep[self.i_ssm_state], s_ssm, &self.keep[ck.i_ssm_copy], 0, self.ssm_bank_bytes as u64),
                    ],
                    1,
                )?;
            }
        }
        self.last_prefix_hit = target_len;
        Ok(target_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pf_graph(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        h_override: Option<&[f32]>,
        segs: &[[u32; 8]],
        mamba_segs: &[[u32; 2]],
        kv_pos: &[u32],
        src_bank: u32,
        dst_mode: u32,
        readonly_mamba: bool,
        gather_indices: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let e = self.cfg.n_embd as usize;
        let vocab = self.cfg.vocab_size as usize;
        let n = match h_override {
            Some(h) => h.len() / e,
            None => tokens.len(),
        };
        anyhow::ensure!(n > 0 && n <= self.n_cap, "run_pf_graph n={n} exceeds n_cap={}", self.n_cap);
        let mut h_in = vec![0.0f32; n * e];
        if let Some(h) = h_override {
            anyhow::ensure!(h.len() == n * e, "embedding override length {} != {n}*{e}", h.len());
            h_in.copy_from_slice(h);
        } else {
            for (i, &tok) in tokens.iter().enumerate() {
                self.embed_token(tok, &mut h_in[i * e..(i + 1) * e]);
            }
        }
        gpu.write_buf(&self.keep[self.i_pf_h], bytemuck::cast_slice(&h_in))?;
        gpu.write_buf(&self.keep[self.i_pf_segs], bytemuck::cast_slice(segs))?;
        gpu.write_buf(&self.keep[self.i_pf_mamba_segs], bytemuck::cast_slice(mamba_segs))?;
        gpu.write_buf(&self.keep[self.i_pf_kv_pos], bytemuck::cast_slice(kv_pos))?;

        let max_seg_len = segs.iter().map(|s| s[1] - s[0]).max().unwrap_or(1);
        let max_mamba_seg_len = mamba_segs.iter().map(|s| s[1].saturating_sub(s[0])).max().unwrap_or(1);
        let n_segs = segs.len() as u32;
        let multi_seg = readonly_mamba && n_segs > 1;
        let mamba_n_arg = if multi_seg { 0u32 } else { n as u32 };
        let mamba_gy = if multi_seg { n_segs } else { 1u32 };
        let eff_dst = if readonly_mamba { 4 } else { dst_mode };

        enum OwItem {
            D2(usize, Vec<u8>, u32, u32, bool),
            D3(usize, Vec<u8>, u32, u32, u32, bool),
        }
        let mut ow_items: Vec<OwItem> = Vec::with_capacity(self.pf_steps.len() + 4);
        let q_br = if cfg!(target_os = "macos") { 32u32 } else { 16u32 };
        for st in &self.pf_steps {
            match st {
                PfStep::Mm { pi, m, k, bm, bn, bar } => {
                    let pc = PcQ4Mm { m: *m, n: n as u32, k: *k, hc: 1, split_k: 1 };
                    ow_items.push(OwItem::D2(
                        *pi,
                        bytemuck::bytes_of(&pc).to_vec(),
                        m.div_ceil(*bm),
                        (n as u32).div_ceil(*bn),
                        *bar,
                    ));
                }
                PfStep::Op { pi, push, gx, gy_is_n, gy_mul, bar } => {
                    let gy = if *gy_is_n { (n as u32) * (*gy_mul) } else { *gy_mul };
                    ow_items.push(OwItem::D2(*pi, bytemuck::cast_slice(push).to_vec(), *gx, gy, *bar));
                }
                PfStep::MambaConv { pi, m_idx, d_inner, d_xbc, d_in, n_mamba } => {
                    let meta = meta_word(*m_idx, src_bank, eff_dst, 0, self.n_banks as u32, *n_mamba);
                    let push = nh_op_push(NH_OP_MAMBA2_CONV_SILU, *d_inner, *d_xbc, *d_in, mamba_n_arg, meta, 0.0, 0.0);
                    ow_items.push(OwItem::D3(
                        *pi,
                        bytemuck::cast_slice(&push).to_vec(),
                        d_xbc.div_ceil(256),
                        mamba_gy,
                        max_mamba_seg_len.div_ceil(32),
                        true,
                    ));
                }
                PfStep::MambaScan { pi, pi_ssd, m_idx, d_inner, a1, a2, n_mamba, gx, gy } => {
                    let meta = meta_word(*m_idx, src_bank, eff_dst, 0, self.n_banks as u32, *n_mamba);
                    let push = nh_op_push(NH_OP_MAMBA2_SSM_SCAN, *d_inner, *a1, *a2, mamba_n_arg, meta, 0.0, 0.0);
                    let (use_pi, use_gx, use_gy) = if let Some(pssd) = *pi_ssd {
                        (pssd, self.cfg.ssm_n_head, 1u32)
                    } else {
                        (*pi, *gx, *gy)
                    };
                    ow_items.push(OwItem::D3(use_pi, bytemuck::cast_slice(&push).to_vec(), use_gx, use_gy, mamba_gy, true));
                }
                PfStep::KvWrite { pi, kv_slot, n_kv, hd } => {
                    let push = nh_op_push(NH_OP_KV_WRITE, *kv_slot, self.ctx, *n_kv, *hd, 1, 0.0, 0.0);
                    ow_items.push(OwItem::D2(*pi, bytemuck::cast_slice(&push).to_vec(), *n_kv, n as u32, true));
                }
                PfStep::Attn { pi, kv_slot, n_head, n_kv, scale } => {
                    let pc = PcNhAttn {
                        layer_slot: *kv_slot,
                        kv_len: self.ctx,
                        n_head: *n_head,
                        n_kv: *n_kv,
                        n_segs_or_m: n_segs,
                        split_k: 1,
                        scale: *scale,
                    };
                    ow_items.push(OwItem::D3(
                        *pi,
                        bytemuck::bytes_of(&pc).to_vec(),
                        max_seg_len.div_ceil(q_br),
                        *n_head,
                        n_segs,
                        true,
                    ));
                }
                PfStep::MoeSort { pi, ne, k_exp } => {
                    let push = nh_op_push(NH_OP_MOE_SORT_TILES, (n as u32) * (*k_exp), *ne, NH_MOE_BN, 0, 0, 0.0, 0.0);
                    ow_items.push(OwItem::D2(*pi, bytemuck::cast_slice(&push).to_vec(), 1, 1, true));
                }
                PfStep::MoeMm { pi, m, k, k_exp, bar } => {
                    let pc = PcNhMoeMm { m: *m, k: *k, k_exp: *k_exp };
                    let max_tiles = ((n as u32) * (*k_exp)) / NH_MOE_BN + self.cfg.n_expert.max(1);
                    ow_items.push(OwItem::D2(*pi, bytemuck::bytes_of(&pc).to_vec(), m.div_ceil(NH_MOE_BM), max_tiles, *bar));
                }
                PfStep::MoeCombine { pi, cols, k_exp, has_aux } => {
                    let push = nh_op_push(NH_OP_MOE_COMBINE_ADD, *cols, *k_exp, u32::from(*has_aux), 1, 0, 0.0, 0.0);
                    ow_items.push(OwItem::D2(*pi, bytemuck::cast_slice(&push).to_vec(), cols.div_ceil(256), n as u32, true));
                }
            }
        }

        // Gather final rows for logits!
        let q = gather_indices.len();
        gpu.write_buf(&self.keep[self.i_pf_gather], bytemuck::cast_slice(gather_indices))?;
        let push_hn = nh_op_push(NH_OP_RMSNORM_F16, e as u32, 1, 0, 0, 0, self.cfg.rms_eps, 0.0);
        ow_items.push(OwItem::D2(self.pi_pf_out_norm, bytemuck::cast_slice(&push_hn).to_vec(), 1, q as u32, true));
        let (mm_bm, mm_bn) = mm_tile(gpu);
        let pc_head = PcQ4Mm { m: vocab as u32, n: q as u32, k: e as u32, hc: 1, split_k: 1 };
        ow_items.push(OwItem::D2(
            self.pi_pf_out_head,
            bytemuck::bytes_of(&pc_head).to_vec(),
            (vocab as u32).div_ceil(mm_bm),
            (q as u32).div_ceil(mm_bn),
            true,
        ));
        let items: Vec<Item> = ow_items
            .iter()
            .map(|o| match o {
                OwItem::D2(pi, p, gx, gy, b) => Item::Dispatch2(&self.pipes[*pi], p, *gx, *gy, *b),
                OwItem::D3(pi, p, gx, gy, gz, b) => Item::Dispatch3(&self.pipes[*pi], p, *gx, *gy, *gz, *b),
            })
            .collect();
        // Long prefills exceed AMD's 2 s compute lockup timeout (amdgpu default) and Intel Xe's
        // 5 s job timeout. Split them into watchdog-sized submissions: a host round trip between
        // small batches costs negligible time next to the prefill itself.
        #[cfg(target_os = "linux")]
        if n > 256 && matches!(gpu.props.vendor_id, 0x8086 | 0x1002) {
            let batch = (64 * 1024 / n.max(1)).clamp(16, 64);
            gpu.submit_chain(&gpu.record_chain(&items, batch)?)?;
        } else {
            gpu.run_items(&items, 1)?;
        }
        #[cfg(not(target_os = "linux"))]
        gpu.run_items(&items, 1)?;

        let mut all_logits = vec![0.0f32; q * vocab];
        gpu.read_buf_at(&self.keep[self.i_pf_big0], 0, bytemuck::cast_slice_mut(&mut all_logits))?;
        let out = (0..q)
            .map(|qi| all_logits[qi * vocab..(qi + 1) * vocab].to_vec())
            .collect();
        Ok(out)
    }

    /// Prefill a slice `[pos0 .. pos0 + tokens.len())` mutating persistent Mamba-2 & KV state,
    /// optionally populating MTP attention KV cache from `mtp_next_tokens` (`len <= tokens.len()`) in the same trunk sweep,
    /// and returning last-token logits (if `want_logits`).
    pub fn prefill_range_with_mtp_kv(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        mtp_next_tokens: Option<&[u32]>,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut last_logits = None;
        let mut off = 0usize;
        let e = self.cfg.n_embd as usize;
        let nkv = self.cfg.n_kv;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.n_cap);
            let slice = &tokens[off..off + chunk];
            let p0 = pos0 + off as u32;
            let seg = [[0u32, chunk as u32, 0u32, p0, p0, p0 + chunk as u32, p0, 0u32]];
            let mseg = [[0u32, chunk as u32]];
            let mut kv_pos = Vec::with_capacity(1 + chunk);
            kv_pos.push(0u32);
            for i in 0..chunk {
                kv_pos.push(p0 + i as u32);
            }
            let gather = [(chunk - 1) as u32];
            let src_b = self.cur_bank;
            let dst_b = src_b ^ 1;
            let logits = self.run_pf_graph(
                gpu,
                slice,
                None,
                &seg,
                &mseg,
                &kv_pos,
                src_b,
                dst_b,
                false,
                &gather,
            )?;
            self.cur_bank = dst_b;
            if off + chunk == tokens.len() && want_logits {
                last_logits = logits.into_iter().next();
            }
            if let (Some(mtp_all), Some(mkv)) = (mtp_next_tokens, &self.mtp_kv_prefill) {
                let m_n = mtp_all.len().saturating_sub(off).min(chunk);
                if m_n > 0 {
                    let mtp_slice = &mtp_all[off..off + m_n];
                    let mut emb = vec![0.0f32; m_n * e];
                    for (i, &t) in mtp_slice.iter().enumerate() {
                        self.embed_token(t, &mut emb[i * e..(i + 1) * e]);
                    }
                    gpu.write_buf(&self.keep[self.i_pf_sub], bytemuck::cast_slice(&emb))?;
                    let mn_u32 = m_n as u32;
                    let push_cat = nh_op_push(NH_OP_MTP_EH_CONCAT, e as u32, 1, 0, 0, 0, eps, 0.0);
                    let pc_eh = PcQ4Mm { m: mkv.eh_m, n: mn_u32, k: mkv.eh_k, hc: 1, split_k: 1 };
                    let push_n = nh_op_push(NH_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0);
                    let pc_k = PcQ4Mm { m: mkv.k_m, n: mn_u32, k: mkv.k_k, hc: 1, split_k: 1 };
                    let pc_v = PcQ4Mm { m: mkv.v_m, n: mn_u32, k: mkv.v_k, hc: 1, split_k: 1 };
                    let push_kvw = nh_op_push(NH_OP_KV_WRITE, mkv.kv_slot, self.ctx, nkv, hd, 1, 0.0, 0.0);
                    let (mm_bm, mm_bn) = mm_tile(gpu);
                    let grid_n = mn_u32.div_ceil(mm_bn);
                    let _ = gpu.run_items(
                        &[
                            Item::Dispatch2(&self.pipes[mkv.pi_concat], bytemuck::bytes_of(&push_cat), 1, mn_u32, false),
                            Item::Dispatch2(&self.pipes[mkv.pi_eh], bytemuck::bytes_of(&pc_eh), mkv.eh_m.div_ceil(mm_bm), grid_n, true),
                            Item::Dispatch2(&self.pipes[mkv.pi_norm], bytemuck::bytes_of(&push_n), 1, mn_u32, true),
                            Item::Dispatch2(&self.pipes[mkv.pi_k], bytemuck::bytes_of(&pc_k), mkv.k_m.div_ceil(mm_bm), grid_n, true),
                            Item::Dispatch2(&self.pipes[mkv.pi_v], bytemuck::bytes_of(&pc_v), mkv.v_m.div_ceil(mm_bm), grid_n, false),
                            Item::Dispatch2(&self.pipes[mkv.pi_kvw], bytemuck::bytes_of(&push_kvw), nkv, mn_u32, true),
                        ],
                        1,
                    )?;
                    self.mtp_kv_len = (p0 as usize) + m_n;
                }
            }
            // Copy final trunk hidden state `pf_h[chunk - 1]` into `i_h` so downstream `step` / `mtp` sees it!
            if off + chunk == tokens.len() {
                gpu.run_items(
                    &[Item::Copy(
                        &self.keep[self.i_pf_h],
                        ((chunk - 1) * e * 4) as u64,
                        &self.keep[self.i_h],
                        0,
                        (e * 4) as u64,
                    )],
                    1,
                )?;
            }
            off += chunk;
        }
        Ok(last_logits)
    }

    /// Prefill raw F32 hidden states `[embeds.len() / n_embd, n_embd]` at `pos0` (bypassing token
    /// embedding lookup, used to splice PEE audio embeddings into a transcribe prompt), mutating
    /// persistent Mamba-2 & KV state and returning last-row logits when `want_logits`.
    pub(crate) fn prefill_embeddings(
        &mut self,
        gpu: &Gpu,
        embeds: &[f32],
        mtp_next_embeds: Option<&[f32]>,
        pos0: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let e = self.cfg.n_embd as usize;
        anyhow::ensure!(e > 0 && embeds.len() % e == 0, "embedding buffer length {} is not a multiple of {e}", embeds.len());
        let n_total = embeds.len() / e;
        anyhow::ensure!(n_total > 0, "empty embedding prompt");
        anyhow::ensure!(
            pos0 as usize + n_total <= self.ctx as usize,
            "prompt length {} exceeds context limit {}",
            pos0 as usize + n_total,
            self.ctx
        );
        if let Some(m) = mtp_next_embeds {
            anyhow::ensure!(
                m.len() % e == 0 && m.len() / e <= n_total,
                "MTP next-embedding buffer length {} invalid for {n_total} prompt rows",
                m.len()
            );
        }
        let mut last_logits = None;
        let mut off = 0usize;
        while off < n_total {
            let chunk = (n_total - off).min(self.n_cap);
            let p0 = pos0 + off as u32;
            let seg = [[0u32, chunk as u32, 0u32, p0, p0, p0 + chunk as u32, p0, 0u32]];
            let mseg = [[0u32, chunk as u32]];
            let mut kv_pos = Vec::with_capacity(1 + chunk);
            kv_pos.push(0u32);
            for i in 0..chunk {
                kv_pos.push(p0 + i as u32);
            }
            let gather = [(chunk - 1) as u32];
            let src_b = self.cur_bank;
            let dst_b = src_b ^ 1;
            let logits = self.run_pf_graph(
                gpu,
                &[],
                Some(&embeds[off * e..(off + chunk) * e]),
                &seg,
                &mseg,
                &kv_pos,
                src_b,
                dst_b,
                false,
                &gather,
            )?;
            self.cur_bank = dst_b;
            if let Some(mtp_all) = mtp_next_embeds {
                let m_n = (mtp_all.len() / e).saturating_sub(off).min(chunk);
                if m_n > 0 {
                    let slice = &mtp_all[off * e..(off + m_n) * e];
                    let p0 = pos0 + off as u32;
                    self.run_mtp_kv_prefill_chunk(gpu, p0, m_n, slice)?;
                }
            }
            if off + chunk == n_total {
                if want_logits {
                    last_logits = logits.into_iter().next();
                }
                gpu.run_items(
                    &[Item::Copy(
                        &self.keep[self.i_pf_h],
                        ((chunk - 1) * e * 4) as u64,
                        &self.keep[self.i_h],
                        0,
                        (e * 4) as u64,
                    )],
                    1,
                )?;
            }
            off += chunk;
        }
        Ok(last_logits)
    }

    /// Prefill a slice `[pos0 .. pos0 + tokens.len())` mutating persistent Mamba-2 & KV state, returning last-token logits (if `want_logits`).
    pub fn prefill_range(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.prefill_range_with_mtp_kv(gpu, tokens, pos0, None, want_logits)
    }

    /// Evaluate `ids` in one prefix-cached trunk forward pass, returning `(final_step_logits, cached_prefix_tokens)`.
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        anyhow::ensure!(!ids.is_empty(), "empty prompt");
        anyhow::ensure!(
            ids.len() <= self.ctx as usize,
            "prompt length {} exceeds context limit {}",
            ids.len(),
            self.ctx
        );
        let hit = self.prime_prefix(gpu, ids, false)?;
        let logits = self
            .prefill_range(gpu, &ids[hit..], hit as u32, true)?
            .context("prefill missing logits")?;
        self.tok_hist.extend_from_slice(&ids[hit..]);
        self.gpu_kv_tokens.extend_from_slice(&ids[hit..]);
        Ok((logits, hit))
    }

    pub(crate) fn step_argmax(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<u32> {
        anyhow::ensure!(pos < self.ctx, "pos {pos} >= ctx {}", self.ctx);
        let e = self.cfg.n_embd as usize;
        let mut emb = vec![0.0f32; e];
        self.embed_token(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&emb))?;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[pos]))?;

        let _ = gpu.submit_recorded(&self.cmd_m[0][self.cur_bank as usize])?;
        if self.tok_hist.len() == pos as usize {
            self.tok_hist.push(tok);
            self.gpu_kv_tokens.push(tok);
        }
        let mut am = [0u32; 1];
        gpu.read_buf_at(&self.keep[self.i_argmax], 0, bytemuck::cast_slice_mut(&mut am))?;
        Ok(am[0])
    }

    /// Single-token autoregressive decode step at `pos`. Returns `(next_tok, logits)`.
    pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>)> {
        let next = self.step_argmax(gpu, tok, pos)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        gpu.read_buf_at(&self.keep[self.i_logits], 0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok((next, logits))
    }

    /// Batched `M <= m_max` speculative verify at `pos` (`toks = [cur_tok, drafts..]`),
    /// storing ring-bank states so ANY acceptance count `a` commits in O(1) zero-copy!
    fn step_m_verify(&self, gpu: &Gpu, toks: &[u32], pos: u32) -> Result<Vec<u32>> {
        let m = toks.len();
        anyhow::ensure!((1..=self.m_max).contains(&m), "verify m={m} out of 1..={}", self.m_max);
        let e = self.cfg.n_embd as usize;
        let mut emb = vec![0.0f32; m * e];
        for (i, &t) in toks.iter().enumerate() {
            self.embed_token(t, &mut emb[i * e..(i + 1) * e]);
        }
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&emb))?;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[pos]))?;
        let _ = gpu.submit_recorded(&self.cmd_m[m - 1][self.cur_bank as usize])?;
        let mut am = vec![0u32; m];
        gpu.read_buf_at(&self.keep[self.i_argmax], 0, bytemuck::cast_slice_mut(&mut am))?;
        Ok(am)
    }

    /// Run `M = toks.len()` (`1..=m_max`) MTP KV catch-up at `pos` pairing `toks` with `i_h[0..m*e]`,
    /// returning the next draft token from row `m - 1` (leaving post-MTP hidden state in `i_mtp_cur[0..e]`).
    fn step_mtp_catchup(&mut self, gpu: &Gpu, toks: &[u32], pos: u32) -> Result<u32> {
        let m = toks.len();
        anyhow::ensure!((1..=self.m_max).contains(&m), "mtp catchup m={m} out of 1..={}", self.m_max);
        let e = self.cfg.n_embd as usize;
        let mut emb = vec![0.0f32; m * e];
        for (i, &t) in toks.iter().enumerate() {
            self.embed_token(t, &mut emb[i * e..(i + 1) * e]);
        }
        gpu.write_buf(&self.keep[self.i_mtp_emb], bytemuck::cast_slice(&emb))?;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[pos]))?;
        let cmd = self.cmd_mtp.get(m - 1).context("no MTP loaded")?;
        let _ = gpu.submit_recorded(cmd)?;
        let mut am = [0u32; 1];
        gpu.read_buf_at(&self.keep[self.i_mtp_argmax], 0, bytemuck::cast_slice_mut(&mut am))?;
        self.mtp_kv_len = (pos as usize) + m;
        Ok(am[0])
    }

    /// Recursive `M=1` MTP draft step chaining from `i_mtp_cur[0..e]` at `mtp_pos`, updating MTP KV cache.
    fn step_mtp_rec(&mut self, gpu: &Gpu, tok: u32, mtp_pos: u32) -> Result<u32> {
        let e = self.cfg.n_embd as usize;
        let mut emb = vec![0.0f32; e];
        self.embed_token(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_mtp_emb], bytemuck::cast_slice(&emb))?;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[mtp_pos]))?;
        let cmd = self.cmd_mtp_rec.as_ref().context("no MTP loaded")?;
        let _ = gpu.submit_recorded(cmd)?;
        let mut am = [0u32; 1];
        gpu.read_buf_at(&self.keep[self.i_mtp_argmax], 0, bytemuck::cast_slice_mut(&mut am))?;
        self.mtp_kv_len = (mtp_pos + 1) as usize;
        Ok(am[0])
    }

    /// Read current MTP logits after a single `step_mtp_catchup` (used for CPU-vs-GPU MTP parity testing).
    pub fn read_mtp_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        anyhow::ensure!(self.has_mtp, "MTP not loaded");
        let mut out = vec![0.0f32; self.mtp_draft_vocab];
        gpu.read_buf_at(&self.keep[self.i_mtp_logits], 0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Evaluate prompt + MTP step on single-token or multi-token prompt (aligns with `NemotronHCpu::eval_with_mtp` for `prompt.len() == 1`, or multi-token step-by-step for exact MTP KV history).
    pub fn eval_mtp_after_prompt(&mut self, gpu: &Gpu, prompt: &[u32], next_tok: u32) -> Result<Vec<f32>> {
        anyhow::ensure!(self.has_mtp, "MTP not loaded");
        anyhow::ensure!(!prompt.is_empty(), "empty prompt");
        self.reset_state(gpu)?;
        let n = prompt.len();
        for pos in 0..n {
            let _ = self.step(gpu, prompt[pos], pos as u32)?;
            let mtp_tok = if pos + 1 < n { prompt[pos + 1] } else { next_tok };
            let _ = self.step_mtp_catchup(gpu, &[mtp_tok], pos as u32)?;
        }
        self.read_mtp_logits(gpu)
    }

    fn restore_cached_prefix_only(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        require_mtp_kv: bool,
    ) -> Result<usize> {
        let max_len = ids.len().saturating_sub(1);
        if max_len == 0 {
            self.set_prefix_report(ids, 0);
            self.reset_state(gpu)?;
            self.last_prefix_hit = 0;
            return Ok(0);
        }
        if !self.tok_hist.is_empty()
            && self.tok_hist.len() <= max_len
            && ids.starts_with(&self.tok_hist)
            && self.gpu_kv_tokens.len() >= self.tok_hist.len()
            && self.gpu_kv_tokens[..self.tok_hist.len()] == self.tok_hist[..]
            && (!require_mtp_kv || self.mtp_kv_len >= self.tok_hist.len())
        {
            let l = self.tok_hist.len();
            self.set_prefix_report(ids, l);
            self.last_prefix_hit = l;
            return Ok(l);
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l > 0
                && l <= max_len
                && ps.tokens == ids[..l]
                && self.gpu_kv_tokens.len() >= l
                && self.gpu_kv_tokens[..l] == ids[..l]
                && (!require_mtp_kv || self.mtp_kv_len >= l)
                && l > best_len
            {
                best_len = l;
                best_idx = Some(i);
            }
        }
        if let Some(si) = best_idx {
            self.set_prefix_report(ids, best_len);
            if self.cfg.n_mamba_layers > 0 {
                self.cur_bank = 0;
                let i_cc = self.prefix_slots[si].i_conv_copy;
                let i_sc = self.prefix_slots[si].i_ssm_copy;
                gpu.run_items(
                    &[
                        Item::Copy(&self.keep[i_cc], 0, &self.keep[self.i_conv_state], 0, self.conv_bank_bytes as u64),
                        Item::Copy(&self.keep[i_sc], 0, &self.keep[self.i_ssm_state], 0, self.ssm_bank_bytes as u64),
                    ],
                    1,
                )?;
            }
            self.tok_hist.clear();
            self.tok_hist.extend_from_slice(&ids[..best_len]);
            self.gpu_kv_tokens.truncate(best_len);
            self.last_prefix_hit = best_len;
            return Ok(best_len);
        }
        self.set_prefix_report(ids, 0);
        self.reset_state(gpu)?;
        self.last_prefix_hit = 0;
        Ok(0)
    }

    /// Fill MTP KV for one prefill chunk using materialized F32 embeddings `next_embeds`
    /// (`m_n * e`, the input embedding of the token/audio feature after each chunk row).
    fn run_mtp_kv_prefill_chunk(
        &mut self,
        gpu: &Gpu,
        p0: u32,
        m_n: usize,
        next_embeds: &[f32],
    ) -> Result<()> {
        let Some(mkv) = &self.mtp_kv_prefill else { return Ok(()) };
        let e = self.cfg.n_embd as usize;
        let nkv = self.cfg.n_kv;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        anyhow::ensure!(next_embeds.len() == m_n * e, "MTP next-embedding slice {} != {m_n}*{e}", next_embeds.len());
        gpu.write_buf(&self.keep[self.i_pf_sub], bytemuck::cast_slice(next_embeds))?;
        let mn_u32 = m_n as u32;
        let push_cat = nh_op_push(NH_OP_MTP_EH_CONCAT, e as u32, 1, 0, 0, 0, eps, 0.0);
        let pc_eh = PcQ4Mm { m: mkv.eh_m, n: mn_u32, k: mkv.eh_k, hc: 1, split_k: 1 };
        let push_n = nh_op_push(NH_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0);
        let pc_k = PcQ4Mm { m: mkv.k_m, n: mn_u32, k: mkv.k_k, hc: 1, split_k: 1 };
        let pc_v = PcQ4Mm { m: mkv.v_m, n: mn_u32, k: mkv.v_k, hc: 1, split_k: 1 };
        let push_kvw = nh_op_push(NH_OP_KV_WRITE, mkv.kv_slot, self.ctx, nkv, hd, 1, 0.0, 0.0);
        let (mm_bm, mm_bn) = mm_tile(gpu);
        let grid_n = mn_u32.div_ceil(mm_bn);
        let pi_concat = mkv.pi_concat;
        let pi_eh = mkv.pi_eh;
        let pi_norm = mkv.pi_norm;
        let pi_k = mkv.pi_k;
        let pi_v = mkv.pi_v;
        let pi_kvw = mkv.pi_kvw;
        let eh_gx = mkv.eh_m.div_ceil(mm_bm);
        let k_gx = mkv.k_m.div_ceil(mm_bm);
        let _ = gpu.run_items(
            &[
                Item::Dispatch2(&self.pipes[pi_concat], bytemuck::bytes_of(&push_cat), 1, mn_u32, false),
                Item::Dispatch2(&self.pipes[pi_eh], bytemuck::bytes_of(&pc_eh), eh_gx, grid_n, true),
                Item::Dispatch2(&self.pipes[pi_norm], bytemuck::bytes_of(&push_n), 1, mn_u32, true),
                Item::Dispatch2(&self.pipes[pi_k], bytemuck::bytes_of(&pc_k), k_gx, grid_n, true),
                Item::Dispatch2(&self.pipes[pi_v], bytemuck::bytes_of(&pc_v), k_gx, grid_n, false),
                Item::Dispatch2(&self.pipes[pi_kvw], bytemuck::bytes_of(&push_kvw), nkv, mn_u32, true),
            ],
            1,
        )?;
        self.mtp_kv_len = (p0 as usize) + m_n;
        Ok(())
    }

    /// Build up to `n_draft` MTP drafts after a catch-up batch processed at `pos_base`
    /// (`next_pos = pos_base + catchup.len()`), stopping when fewer than two output slots remain.
    #[allow(clippy::too_many_arguments)]
    fn draft_mtp_after(
        &mut self,
        gpu: &Gpu,
        catchup: &[u32],
        pos_base: u32,
        next_pos: u32,
        n_draft: usize,
        remaining: usize,
    ) -> Result<Vec<u32>> {
        let mut drafts = Vec::with_capacity(n_draft.min(self.m_max.saturating_sub(1)));
        if remaining < 2 || next_pos + 1 >= self.ctx {
            return Ok(drafts);
        }
        let d0 = self.step_mtp_catchup(gpu, catchup, pos_base)?;
        drafts.push(d0);
        for r in 1..n_draft {
            if drafts.len() >= self.m_max - 1
                || next_pos + (r as u32) + 1 >= self.ctx
                || remaining <= 1 + drafts.len()
            {
                break;
            }
            let prev_d = *drafts.last().unwrap();
            let dr = self.step_mtp_rec(gpu, prev_d, next_pos + (r as u32) - 1)?;
            drafts.push(dr);
        }
        Ok(drafts)
    }

    /// Greedy decode continuing from an already-prefilled state (`i_h` holds the last prompt
    /// hidden state, `first_logits` are the last prompt row's logits). Stops at `eos` (not
    /// emitted) or after `max_new` tokens. With `use_mtp`, drafts with the inline MTP block and
    /// verifies with the lossless `step_m_verify` batched trunk path.
    pub(crate) fn greedy_decode_from_prefill(
        &mut self,
        gpu: &Gpu,
        first_logits: &[f32],
        prompt_len: usize,
        eos: u32,
        max_new: usize,
        use_mtp: bool,
    ) -> Result<(Vec<u32>, usize, usize)> {
        self.last_mtp_accepted = 0;
        self.last_mtp_drafted = 0;
        let mut out = Vec::with_capacity(max_new.min(256));
        if max_new == 0 || prompt_len >= self.ctx as usize {
            return Ok((out, 0, 0));
        }
        let mut cur = argmax(first_logits);
        if cur == eos {
            return Ok((out, 0, 0));
        }
        out.push(cur);
        if out.len() >= max_new {
            return Ok((out, 0, 0));
        }
        let mtp_active = use_mtp && self.has_mtp;
        let n_mtp_draft = std::env::var("NEMOTRON_MTP_DRAFT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| self.m_max.saturating_sub(1).max(1))
            .clamp(1, self.m_max.saturating_sub(1).max(1));
        let mut pos = prompt_len as u32;
        let mut mtp_drafts = if mtp_active {
            self.draft_mtp_after(gpu, &[cur], pos - 1, pos, n_mtp_draft, max_new - out.len())?
        } else {
            Vec::new()
        };
        while out.len() < max_new && pos < self.ctx {
            let rem_emit = max_new - out.len();
            let rem_ctx = (self.ctx - pos) as usize;
            let max_draft = (self.m_max - 1).min(rem_emit.saturating_sub(1)).min(rem_ctx.saturating_sub(1));
            if mtp_active && max_draft > 0 && !mtp_drafts.is_empty() {
                let k = mtp_drafts.len().min(max_draft);
                let drafts = mtp_drafts[..k].to_vec();
                let mut batch = Vec::with_capacity(k + 1);
                batch.push(cur);
                batch.extend_from_slice(&drafts);
                let old_pos = pos;
                let ver = self.step_m_verify(gpu, &batch, old_pos)?;
                let mut a = 0usize;
                while a < k && ver[a] == drafts[a] {
                    a += 1;
                }
                let bonus = ver[a];
                self.last_mtp_drafted += k;
                self.last_mtp_accepted += a;
                self.cur_bank = (self.cur_bank + a as u32) % (self.n_banks as u32);
                let mut stopped = false;
                for &t in &drafts[..a] {
                    if t == eos {
                        stopped = true;
                        break;
                    }
                    out.push(t);
                    if out.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    if bonus == eos {
                        stopped = true;
                    } else if out.len() < max_new {
                        out.push(bonus);
                    } else {
                        stopped = true;
                    }
                }
                pos = old_pos + 1 + a as u32;
                cur = bonus;
                if stopped || pos >= self.ctx {
                    break;
                }
                mtp_drafts.clear();
                let mut catchup = Vec::with_capacity(a + 1);
                catchup.extend_from_slice(&drafts[..a]);
                catchup.push(bonus);
                mtp_drafts = self.draft_mtp_after(
                    gpu,
                    &catchup,
                    old_pos,
                    pos,
                    n_mtp_draft,
                    max_new - out.len(),
                )?;
                continue;
            }
            let next = self.step_argmax(gpu, cur, pos)?;
            if next == eos {
                break;
            }
            out.push(next);
            cur = next;
            pos += 1;
        }
        Ok((out, self.last_mtp_accepted, self.last_mtp_drafted))
    }

    /// Streaming prefix-cached text generation (`use_mtp` uses batched MTP KV prefill + `M=2` speculative verify when greedy).
    /// Returns `(generated_tokens, cached_prefix_tokens)`.
    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max_new: usize,
        use_mtp: bool,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        anyhow::ensure!(!ids.is_empty(), "empty prompt");
        anyhow::ensure!(
            ids.len() <= self.ctx as usize,
            "prompt length {} exceeds context limit {}",
            ids.len(),
            self.ctx
        );
        self.last_mtp_accepted = 0;
        self.last_mtp_drafted = 0;
        if max_new == 0 {
            return Ok((0, 0));
        }

        let mut mtp_drafts: Vec<u32> = Vec::new();
        let greedy = sample.map(|(sc, _)| sc.is_greedy_plain()).unwrap_or(true);
        let mtp_active = greedy && use_mtp && self.has_mtp;
        let burst_enabled = greedy
            && use_mtp
            && self.m_max >= 2
            && std::env::var("NEMOTRON_BURST")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
        let n_mtp_draft = std::env::var("NEMOTRON_MTP_DRAFT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, self.m_max.saturating_sub(1).max(1));

        let cached = self.restore_cached_prefix_only(gpu, ids, mtp_active)?;

        let suffix = &ids[cached..];
        let mtp_next = if mtp_active && suffix.len() > 1 {
            Some(&suffix[1..])
        } else {
            None
        };
        let logits = self
            .prefill_range_with_mtp_kv(gpu, suffix, cached as u32, mtp_next, true)?
            .context("prefill missing logits")?;
        self.tok_hist.extend_from_slice(suffix);
        self.gpu_kv_tokens.extend_from_slice(suffix);

        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let mut cur_tok = match (sample, rng.as_mut()) {
            (Some((cfg, _)), Some(r)) if !cfg.is_greedy_plain() => sample_penalized(&logits, cfg, r, &presence),
            _ => argmax(&logits),
        };
        presence.record(cur_tok);
        let mut emitted = 1usize;
        if !sink(cur_tok) || emitted >= max_new || ids.len() >= self.ctx as usize {
            return Ok((emitted, cached));
        }

        let mut burst = if burst_enabled {
            Some(ShadowBurstDrafter::new(ids, self.prediction_tokens.as_deref(), &[]))
        } else {
            None
        };
        let mut gov = SpecGovernor::new();

        let mut pos = ids.len() as u32;
        if mtp_active && pos + 1 < self.ctx && max_new - emitted >= 2 {
            let d0 = self.step_mtp_catchup(gpu, &[cur_tok], pos - 1)?;
            mtp_drafts.push(d0);
            for r in 1..n_mtp_draft {
                if mtp_drafts.len() >= self.m_max - 1
                    || pos + (r as u32) + 1 >= self.ctx
                    || emitted + 1 + mtp_drafts.len() >= max_new
                {
                    break;
                }
                let prev_d = *mtp_drafts.last().unwrap();
                let dr = self.step_mtp_rec(gpu, prev_d, pos + (r as u32) - 1)?;
                mtp_drafts.push(dr);
            }
        }

        while emitted < max_new && pos < self.ctx {
            let rem_emit = max_new - emitted;
            let rem_ctx = (self.ctx - pos) as usize;
            let max_draft = (self.m_max - 1).min(rem_emit.saturating_sub(1)).min(rem_ctx.saturating_sub(1));

            let mut used_drafts: Option<(Vec<u32>, Option<crate::burst_draft::BurstProposal>)> = None;
            if max_draft > 0 {
                if let Some(ref mut b) = burst {
                    if let Some(prop) = b.propose(cur_tok, max_draft) {
                        if gov.allow_spec(&prop)
                            && (!mtp_active
                                || prop.tokens.len() > mtp_drafts.len().min(max_draft)
                                || (prop.tokens.len() == max_draft
                                    && (prop.locked_cursor || prop.match_len >= 6)))
                        {
                            used_drafts = Some((prop.tokens.clone(), Some(prop)));
                        }
                    }
                }
                if used_drafts.is_none() && mtp_active && !mtp_drafts.is_empty() {
                    let take = mtp_drafts.len().min(max_draft);
                    used_drafts = Some((mtp_drafts[..take].to_vec(), None));
                }
            }

            if let Some((drafts, burst_prop)) = used_drafts {
                let t_step = std::time::Instant::now();
                let k = drafts.len();
                let mut batch = Vec::with_capacity(1 + k);
                batch.push(cur_tok);
                batch.extend_from_slice(&drafts);
                let old_pos = pos;
                let ver = self.step_m_verify(gpu, &batch, old_pos)?;

                let mut a = 0usize;
                while a < k && ver[a] == drafts[a] {
                    a += 1;
                }
                let bonus = ver[a];

                if burst_prop.is_none() {
                    self.last_mtp_drafted += k;
                    self.last_mtp_accepted += a;
                }
                self.cur_bank = (self.cur_bank + a as u32) % (self.n_banks as u32);
                self.tok_hist.extend_from_slice(&batch[..=a]);
                self.gpu_kv_tokens.extend_from_slice(&batch[..=a]);
                if let Some(ref mut b) = burst {
                    b.push_committed(&batch[..=a]);
                    if let Some(ref prop) = burst_prop {
                        b.record_outcome(prop, a, bonus);
                    }
                }

                let mut stopped = false;
                for &t_acc in &drafts[..a] {
                    emitted += 1;
                    if !sink(t_acc) || emitted >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    cur_tok = bonus;
                    emitted += 1;
                    if !sink(cur_tok) || emitted >= max_new {
                        stopped = true;
                    }
                }
                pos = old_pos + 1 + (a as u32);
                if stopped || pos >= self.ctx {
                    if let Some(prop) = burst_prop {
                        let _ = prop;
                        gov.record_spec_step(t_step.elapsed().as_secs_f64() * 1e3, 1 + a);
                    }
                    break;
                }

                mtp_drafts.clear();
                if mtp_active && pos + 1 < self.ctx && max_new - emitted >= 2 {
                    let mut catchup = Vec::with_capacity(1 + a);
                    catchup.extend_from_slice(&drafts[..a]);
                    catchup.push(bonus);
                    let d0 = self.step_mtp_catchup(gpu, &catchup, old_pos)?;
                    mtp_drafts.push(d0);
                    for r in 1..n_mtp_draft {
                        if mtp_drafts.len() >= self.m_max - 1
                            || pos + (r as u32) + 1 >= self.ctx
                            || emitted + 1 + mtp_drafts.len() >= max_new
                        {
                            break;
                        }
                        let prev_d = *mtp_drafts.last().unwrap();
                        let dr = self.step_mtp_rec(gpu, prev_d, pos + (r as u32) - 1)?;
                        mtp_drafts.push(dr);
                    }
                }
                if burst_prop.is_some() {
                    gov.record_spec_step(t_step.elapsed().as_secs_f64() * 1e3, 1 + a);
                }
                continue;
            }

            let t_step = std::time::Instant::now();
            let next_t = match (sample, rng.as_mut()) {
                (Some((cfg, _)), Some(r)) if !cfg.is_greedy_plain() => {
                    let (_, logits) = self.step(gpu, cur_tok, pos)?;
                    sample_penalized(&logits, cfg, r, &presence)
                }
                _ => self.step_argmax(gpu, cur_tok, pos)?,
            };
            if burst.is_some() {
                gov.record_plain_step(t_step.elapsed().as_secs_f64() * 1e3);
            }
            if let Some(ref mut b) = burst {
                b.push_committed(&[cur_tok]);
            }
            cur_tok = next_t;
            presence.record(cur_tok);
            emitted += 1;
            if !sink(cur_tok) {
                break;
            }
            pos += 1;
        }
        Ok((emitted, cached))
    }

    /// Greedy generation with optional MTP speculative decoding (`use_mtp`). Returns `(generated_tokens, mtp_accepted, mtp_drafted)`.
    pub fn generate_greedy(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        max_new: usize,
        use_mtp: bool,
    ) -> Result<(Vec<u32>, usize, usize)> {
        self.reset_state(gpu)?;
        let mut out = Vec::with_capacity(max_new);
        let _ = self.generate_stream(gpu, prompt, max_new, use_mtp, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((out, self.last_mtp_accepted, self.last_mtp_drafted))
    }

    fn eval_logits_seq(&mut self, gpu: &Gpu, prefix: &[u32], suffixes: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(suffixes.len());
        let p_len = prefix.len();
        if p_len == 0 {
            for suf in suffixes {
                self.reset_state(gpu)?;
                let l = if suf.is_empty() {
                    vec![0.0f32; self.cfg.vocab_size as usize]
                } else {
                    self.prefill_range(gpu, suf, 0, true)?.context("missing logits")?
                };
                results.push(l);
            }
            return Ok(results);
        }

        // Prime prefix once (if it fits), else run full concatenated prompt cleanly per suffix
        if p_len <= self.ctx as usize {
            let _ = self.prime_prefix(gpu, prefix, true)?;
            for suf in suffixes {
                if let Some(ref ck) = self.batch_ckpt.take() {
                    self.restore_ckpt(gpu, ck)?;
                    self.batch_ckpt = Some(MambaPrefixCkpt {
                        tokens: ck.tokens.clone(),
                        i_conv_copy: ck.i_conv_copy,
                        i_ssm_copy: ck.i_ssm_copy,
                    });
                }
                self.tok_hist.truncate(p_len);
                self.gpu_kv_tokens.truncate(p_len);
                if suf.is_empty() {
                    let tail_logits = self.step(gpu, prefix[p_len - 1], (p_len - 1) as u32)?.1;
                    // Re-restore cleanly after stepping tail
                    if let Some(ref ck) = self.batch_ckpt.take() {
                        self.restore_ckpt(gpu, ck)?;
                        self.batch_ckpt = Some(MambaPrefixCkpt {
                            tokens: ck.tokens.clone(),
                            i_conv_copy: ck.i_conv_copy,
                            i_ssm_copy: ck.i_ssm_copy,
                        });
                    }
                    self.tok_hist.truncate(p_len);
                    self.gpu_kv_tokens.truncate(p_len);
                    results.push(tail_logits);
                } else {
                    let l = self.prefill_range(gpu, suf, p_len as u32, true)?.context("missing logits")?;
                    self.tok_hist.truncate(p_len);
                    self.gpu_kv_tokens.truncate(p_len);
                    results.push(l);
                }
            }
            if let Some(ref ck) = self.batch_ckpt.take() {
                self.restore_ckpt(gpu, ck)?;
                self.batch_ckpt = Some(MambaPrefixCkpt {
                    tokens: ck.tokens.clone(),
                    i_conv_copy: ck.i_conv_copy,
                    i_ssm_copy: ck.i_ssm_copy,
                });
            }
        }
        Ok(results)
    }

    /// Evaluate all candidate `suffixes` against a shared `prefix` in a single read-only segmented
    /// GPU forward pass (reusing cached prefix state + KV cache with disjoint suffix slots,
    /// `dst_mode = 2` read-only Mamba-2 scan, locked `(64,64)` dense / `BN=32` MoE tiles -> `BAT = 100.0`).
    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let p_len = prefix.len();
        let max_suf = suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
        if suffixes.len() <= 1
            || p_len == 0
            || suffixes.iter().any(|s| s.is_empty())
            || p_len + max_suf > self.ctx as usize
        {
            let total_tok: usize = p_len + suffixes.iter().map(|s| s.len()).sum::<usize>();
            let res = self.eval_logits_seq(gpu, prefix, suffixes)?;
            return Ok((res, total_tok));
        }

        let primed = self.prime_prefix(gpu, prefix, true)?;
        let room = (self.ctx as usize).saturating_sub(primed).min(self.n_cap).min(1024);
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); suffixes.len()];
        let mut total_prompt_tokens = 0usize;

        let mut cur_s = 0usize;
        while cur_s < suffixes.len() {
            if suffixes[cur_s].len() > room {
                let single = self.eval_logits_seq(gpu, prefix, &[suffixes[cur_s]])?;
                results[cur_s] = single.into_iter().next().unwrap();
                total_prompt_tokens += suffixes[cur_s].len();
                cur_s += 1;
                continue;
            }
            let mut end_s = cur_s;
            let mut batch_tok_cnt = 0usize;
            while end_s < suffixes.len() && batch_tok_cnt + suffixes[end_s].len() <= room {
                batch_tok_cnt += suffixes[end_s].len();
                end_s += 1;
            }

            let mut cat_toks = Vec::with_capacity(batch_tok_cnt);
            let mut segs: Vec<[u32; 8]> = Vec::with_capacity(end_s - cur_s);
            let mut mamba_segs: Vec<[u32; 2]> = Vec::with_capacity(end_s - cur_s);
            let mut kv_pos = Vec::with_capacity(1 + batch_tok_cnt);
            kv_pos.push(0u32);
            let mut gather_idx = Vec::with_capacity(end_s - cur_s);

            for s_idx in cur_s..end_s {
                let suf = suffixes[s_idx];
                let q_start = cat_toks.len() as u32;
                let q_end = q_start + suf.len() as u32;
                let ks1_beg = primed as u32 + q_start;
                let ks1_end = primed as u32 + q_end;
                for &t in suf {
                    cat_toks.push(t);
                }
                for off in 0..suf.len() as u32 {
                    kv_pos.push(ks1_beg + off);
                }
                segs.push([q_start, q_end, 0u32, primed as u32, ks1_beg, ks1_end, ks1_beg, 0u32]);
                mamba_segs.push([q_start, q_end]);
                gather_idx.push(q_end - 1);
            }

            // Always read prefix Mamba state from `self.cur_bank` with `dst_mode = 4` (READ-ONLY!).
            let bank = self.cur_bank;
            let batch_out = self.run_pf_graph(
                gpu,
                &cat_toks,
                None,
                &segs,
                &mamba_segs,
                &kv_pos,
                bank,
                4,
                true,
                &gather_idx,
            )?;
            for (i, v) in batch_out.into_iter().enumerate() {
                results[cur_s + i] = v;
            }
            total_prompt_tokens += batch_tok_cnt;
            cur_s = end_s;
        }

        // Prefix state (`cur_bank`, `conv_state`, `ssm_state`, `tok_hist`, `gpu_kv_tokens[..primed]`) was never mutated by `dst_mode = 2`!
        let _ = find_tensor;
        Ok((results, total_prompt_tokens))
    }
}
