//! Apple Silicon Metal & Linux Vulkan forward-pass engine for Perplexity `pplx-decider-v4`
//! (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B).
//!
//! Architecture:
//! - Quantized `.qsc` sidecar dense matmuls:
//!   - M5+ (`Apple10+` NAX): `pipe_q4_mm_prefill_nax_opt` (`32×32` Metal 4 NAX tiles) + `Q8_0`/`Q4_0`
//!     hardware `int8 × int8 -> int32` NAX (`qwen4_prefill_int8_nax`) for `N >= 256`
//!   - M1–M4 / Vulkan: `pipe_q4_mm_acc` (`64×64` for `N <= 512`, `64×128` for `N > 512`)
//! - Causal Gated DeltaNet: `pipe_q4_pf_gdn_conv_nax` + `pipe_q4_gdn_nax_fast` on M5+ NAX,
//!   `PF_OP_GDN_CONV_SILU` + `qwen4_gdn_chunk` elsewhere; ONE transient `(gdn_state, gdn_conv)` scratch pair
//! - Non-causal bidirectional output-gated full attention (`ND_OP_Q35_Q_NORM_MROPE_F16`,
//!   `ND_OP_Q35_KV_NORM_MROPE_F16`, `nemotron_decision_attn` at `HD = 256`, `ND_OP_Q35_ATTN_GATE_F16`)
//! - Unioned lifetime-disjoint workspace arenas, `prune_last` final-layer readout pruning,
//!   `RecordedCmd` caching, zero persistent KV cache.

use crate::decider_b256;
use crate::flint::read_weight_scale_scalar;
use crate::nemotron_decision::DecisionSegment;
use crate::pplx_decider::{PackedPplxBatch, PplxDeciderConfig};
use crate::pplx_locate::{
    gdn_hf_from_gguf, permute_col_blocks_f32, permute_rows_f32, read_st_f32, LocateConfig, SpanHead,
};
use crate::qwen35::Qwen35Ffn;
use crate::safetensors::Safetensors;
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use half::f16;
use kernels::inkling::{pipe_gemm_decider_i8_128, pipe_gemm_kq, PcGemm};
use kernels::nemotron_decision::{
    attn_br_for_hd, nd_op_push, pipe_nd_attn, pipe_nd_op, pipe_pplx_lora_b_add, PcLoraBAdd,
    PcNdAttn, ND_OP_GATHER_NORM_F16, ND_OP_GATHER_PAIR_U32, ND_OP_Q35_ATTN_GATE_F16, ND_OP_QUANT_Q8_128,
    ND_OP_Q35_KV_NORM_MROPE_F16, ND_OP_Q35_Q_NORM_MROPE_F16, ND_OP_RES_ADD_RMSNORM_F16,
    ND_OP_RMSNORM_F16, ND_OP_SWIGLU_F16,
};
use kernels::qwen4::{
    canonical_mm_fmt, gdn_nax_scratch, mm_prefill_int8_nax_supported, mm_prefill_nax_supported,
    pipe_q4_gdn_chunk_opt, pipe_q4_gdn_nax_fast, pipe_q4_mm_acc, pipe_q4_mm_acc_grid, pipe_q4_mm_prefill_nax_opt,
    pipe_q4_op, pipe_q4_pf_gdn_conv_nax, pipe_q4_pf_int8_matmul, pipe_q4_pf_int8_quant_x,
    pipe_q4_pf_int8_repack_q4_0, pipe_q4_pf_int8_repack_q4_1, pipe_q4_pf_int8_repack_q8,
    pipe_q4_pf_op, prefill_nax_ok, q4_op_push, verify_nax_ok, PcQ4GdnChunk, PcQ4Mm, PcQ4PfInt8,
    GDN_NAX_BLOCK, PF_CONV_NAX_CHANNELS, PF_CONV_NAX_TOKENS, PF_OP_F32_TO_F16,
    PF_OP_GDN_CONV_SILU, PF_OP_GDN_NORM_GATE_F16, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS,
    Q4_GDN_CHUNK_GY, Q4_OP_GDN_QK_NORM_GB,
};
use kernels::tables_u32;
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

const MAX_SEGS: usize = 512;
const PF_INT8_MIN_N: usize = 128;
const PF_INT8_KGRP: u32 = 256;
const REC_CACHE_CAP: usize = 16;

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
    /// On M5+ NAX, Q8_0 / Q4_0 weights are pre-packed ONCE at load into `(i_w_i8, i_w_sc, kgrp)`
    /// so inference pays ZERO repack dispatches!
    prepacked_i8: Option<(usize, usize, u32)>,
    canon: Canonical,
    k: u32,
    rows: u32,
    /// RDNA per-128-block int8 weights; `ci`/`pi` hold the repacked codes and scales.
    b256: bool,
}

#[derive(Clone, Copy)]
struct Int8NaxMm {
    pi_repack: Option<usize>,
    pi_quant_x: Option<usize>,
    pi_matmul: usize,
    tn: u32,
    kgrp: u32,
}

#[derive(Clone, Copy)]
struct MmPipes {
    pi_n8: Option<(usize, u32, u32)>,
    pi_n16: Option<(usize, u32, u32)>,
    pi_sm: usize,
    bm_sm: u32,
    bn_sm: u32,
    pi_lg: usize,
    bm_lg: u32,
    bn_lg: u32,
    int8: Option<Int8NaxMm>,
    /// `qwen4_mm` SWAP_GRID: dispatch as `(token tiles, row tiles)` so one weight tile's token
    /// tiles reuse it from L2 (bit-identical output; `LUNATIC_DECIDER_SWAP=0` opts out).
    swap: bool,
    /// Int8 cooperative-matrix GEMM (`gemm_kq_xmx` on Xe, `gemm_kq_wmma` on RDNA, Q8 activations).
    kq_i8: Option<KqI8Mm>,
    /// RDNA per-128-block int8 GEMM (`gemm_decider_i8_128`).
    b256: Option<KqI8Mm>,
}

impl MmPipes {
    fn has_i8(&self) -> bool {
        self.kq_i8.is_some() || self.b256.is_some()
    }
}

#[derive(Clone, Copy)]
struct KqI8Mm {
    pi: usize,
    /// F32→F16 pack pipe when the consumer wants packed F16 output (GDN `qkv_gate` / `gate`).
    pack: Option<usize>,
}

fn decider_swap(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos")
        && (gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3)
        && std::env::var("LUNATIC_DECIDER_SWAP").map(|v| v != "0").unwrap_or(true)
}

/// Int8 cooperative-matrix dense-GEMM path (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS weights, per-32-block Q8
/// activations) on Intel Xe (`gemm_kq_xmx`) and AMD RDNA 3/3.5 (`gemm_kq_wmma`).
/// `LUNATIC_DECIDER_INT8=0` opts out; macOS stays on its NAX/`qwen4_mm` path.
fn decider_int8(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos")
        && (gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3)
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true)
}

fn int8_kq_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Q8 | Canonical::Iq4Xs)
}

impl DenseW {
    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
        use_b256: bool,
    ) -> Result<Self> {
        if use_b256 {
            if let Some(w) = decider_b256::try_upload(gpu, g, name, keep)? {
                let i_ws = upload_f32(keep, gpu, &[1.0])?;
                return Ok(Self {
                    ci: w.codes,
                    pi: w.scales,
                    i_ws,
                    prepacked_i8: None,
                    canon: w.canon,
                    k: w.k,
                    rows: w.rows,
                    b256: true,
                });
            }
        }
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        let prepacked_i8 = if matches!(canon, Canonical::Q8 | Canonical::Q4_0)
            && mm_prefill_int8_nax_supported(gpu, canon, 0, rows, k, PF_INT8_KGRP)
        {
            let kgrp = PF_INT8_KGRP;
            let n_grp = k / kgrp;
            let i_wi8 = alloc_bytes(keep, gpu, (rows as u64) * (k as u64))?;
            let i_wsc = alloc_f32(keep, gpu, (rows * n_grp) as usize)?;
            let p_rep = if canon == Canonical::Q4_0 {
                pipe_q4_pf_int8_repack_q4_0(gpu, kgrp, &keep[ci], &keep[pi], &keep[i_wi8], &keep[i_wsc], &keep[i_dummy])?
            } else {
                pipe_q4_pf_int8_repack_q8(gpu, kgrp, &keep[ci], &keep[pi], &keep[i_wi8], &keep[i_wsc], &keep[i_dummy])?
            };
            let pc = PcQ4PfInt8 { m: rows, n: 1, k, pad: 0 };
            let pc_b = bytemuck::bytes_of(&pc).to_vec();
            gpu.run_items(&[Item::Dispatch3(&p_rep, &pc_b, (rows * n_grp).div_ceil(4), 1, 1, true)], 1)?;
            Some((i_wi8, i_wsc, kgrp))
        } else {
            None
        };
        Ok(Self { ci, pi, i_ws, prepacked_i8, canon, k, rows, b256: false })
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
            prepacked_i8: None,
            canon: Canonical::F16,
            k: e,
            rows: 2 * nv,
            b256: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_pipes(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        i_tab: usize,
        i_dummy: usize,
        pipes: &mut Vec<Pipe>,
        x_buf: &Buf,
        y_buf: &Buf,
        out_f16: bool,
        int8_bufs: Option<(&Buf, &Buf, &Buf, &Buf)>,
        reuse_x_i8: bool,
        x_q8: Option<(&Buf, &Buf)>,
        tmp_f32: Option<&Buf>,
    ) -> Result<MmPipes> {
        let om = if out_f16 { 1u32 } else { 0u32 };
        let aux = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else {
            &keep[i_tab]
        };
        let dummy = &keep[i_dummy];

        if self.b256 {
            let Some((xq8, xsa)) = x_q8 else {
                bail!("b256 GEMM requires quantized activations");
            };
            let dst = if out_f16 {
                tmp_f32.context("b256 F16 output requires F32 scratch")?
            } else {
                y_buf
            };
            pipes.push(pipe_gemm_decider_i8_128(
                gpu,
                &keep[self.ci],
                &keep[self.pi],
                xq8,
                xsa,
                dst,
            )?);
            let pi = pipes.len() - 1;
            let pack = if out_f16 {
                pipes.push(pipe_q4_pf_op(
                    gpu, PF_OP_F32_TO_F16, dst, y_buf, dummy, dummy, dummy, dummy,
                )?);
                Some(pipes.len() - 1)
            } else {
                None
            };
            return Ok(MmPipes {
                pi_n8: None,
                pi_n16: None,
                pi_sm: 0,
                bm_sm: 64,
                bn_sm: 64,
                pi_lg: 0,
                bm_lg: 64,
                bn_lg: 64,
                int8: None,
                swap: false,
                kq_i8: None,
                b256: Some(KqI8Mm { pi, pack }),
            });
        }

        // Int8 cooperative-matrix GEMM (`gemm_kq_xmx` on Xe, `gemm_kq_wmma` on RDNA, Q8
        // activations; token-tile-major on Xe, row-major on RDNA): faster than F16 `qwen4_mm` on
        // the decision shapes. F32
        // output is written directly when `out_f16` is false; otherwise into `tmp_f32` and packed
        // to F16 by `PF_OP_F32_TO_F16`.
        let kq_i8 = if decider_int8(gpu) && int8_kq_canon(self.canon) && self.k % 256 == 0 {
            if let Some((xq8, xsa)) = x_q8 {
                let dst = if out_f16 { tmp_f32.unwrap_or(y_buf) } else { y_buf };
                if !out_f16 || tmp_f32.is_some() {
                    pipes.push(pipe_gemm_kq(gpu, self.canon, &keep[self.ci], &keep[self.pi], xq8, xsa, dst)?);
                    let pi = pipes.len() - 1;
                    let pack = if out_f16 {
                        pipes.push(pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, dst, y_buf, dummy, dummy, dummy, dummy)?);
                        Some(pipes.len() - 1)
                    } else {
                        None
                    };
                    Some(KqI8Mm { pi, pack })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional M5+ INT8xINT8->INT32 NAX path (kgrp = 256):
        // - Q8_0 / Q4_0: pre-packed ONCE at load -> ZERO repack dispatches per request!
        // - Q4_1: repacked into shared transient (w_i8, w_sc) so 27B stays ~16 GiB while hitting INT8 NAX!
        let int8 = if let Some((tmp_wi8, tmp_wsc, x_i8, x_sc)) = int8_bufs {
            let kgrp = PF_INT8_KGRP;
            if mm_prefill_int8_nax_supported(gpu, self.canon, om, self.rows, self.k, kgrp) {
                let tn = if self.rows >= 128 && self.rows % 128 == 0 { 128u32 } else { 64u32 };
                let (w_i8_buf, w_sc_buf, pi_repack) = if let Some((i_wi8, i_wsc, _)) = self.prepacked_i8 {
                    (&keep[i_wi8], &keep[i_wsc], None)
                } else {
                    let p_rep = match self.canon {
                        Canonical::Q4_0 => pipe_q4_pf_int8_repack_q4_0(gpu, kgrp, &keep[self.ci], &keep[self.pi], tmp_wi8, tmp_wsc, dummy)?,
                        Canonical::Q4_1 => pipe_q4_pf_int8_repack_q4_1(gpu, kgrp, &keep[self.ci], &keep[self.pi], tmp_wi8, tmp_wsc, dummy)?,
                        _ => pipe_q4_pf_int8_repack_q8(gpu, kgrp, &keep[self.ci], &keep[self.pi], tmp_wi8, tmp_wsc, dummy)?,
                    };
                    pipes.push(p_rep);
                    (tmp_wi8, tmp_wsc, Some(pipes.len() - 1))
                };
                let pi_quant_x = if reuse_x_i8 {
                    None
                } else {
                    let pqx = pipe_q4_pf_int8_quant_x(gpu, kgrp, x_buf, x_i8, x_sc, dummy)?;
                    pipes.push(pqx);
                    Some(pipes.len() - 1)
                };
                let p_mm = pipe_q4_pf_int8_matmul(gpu, tn, out_f16, kgrp, w_i8_buf, w_sc_buf, x_i8, x_sc, y_buf)?;
                pipes.push(p_mm);
                let pi_matmul = pipes.len() - 1;
                Some(Int8NaxMm { pi_repack, pi_quant_x, pi_matmul, tn, kgrp })
            } else {
                None
            }
        } else {
            None
        };

        // Narrow-N tiles on macOS (`32×8` for `N <= 8`, `32×16` for `9..=16`) accelerate final-layer
        // `prune_last` matmuls (where `n_readouts` is 1..16) by ~2-4× vs `64×64`!
        let (pi_n8, pi_n16) = if cfg!(target_os = "macos") {
            let fmt = canonical_mm_fmt(self.canon);
            let p8 = pipe_q4_mm_acc(
                gpu, fmt, true, om, 32, 8, false, &keep[self.ci], &keep[self.pi], x_buf, y_buf, aux, dummy,
            )?;
            pipes.push(p8);
            let i8 = pipes.len() - 1;
            let p16 = pipe_q4_mm_acc(
                gpu, fmt, true, om, 32, 16, false, &keep[self.ci], &keep[self.pi], x_buf, y_buf, aux, dummy,
            )?;
            pipes.push(p16);
            let i16 = pipes.len() - 1;
            (Some((i8, 32, 8)), Some((i16, 32, 16)))
        } else {
            (None, None)
        };

        // M5+ Metal 4 NAX F16-activation matmul (`qwen4_prefill_nax.metal`) for all supported quants.
        if mm_prefill_nax_supported(gpu, self.canon, om, self.rows, self.k, 1) {
            let sgs = if om == 0 && self.rows > PREFILL_NAX_ROWS && self.rows <= 288 && self.k >= 2048 {
                self.rows.div_ceil(32)
            } else {
                PREFILL_NAX_ROWS / 32
            };
            let p = pipe_q4_mm_prefill_nax_opt(
                gpu, self.canon, om, sgs, false, &keep[self.ci], &keep[self.pi], x_buf, y_buf, aux, dummy,
            )?;
            pipes.push(p);
            let pi = pipes.len() - 1;
            let (bm, bn) = (sgs * 32, PREFILL_NAX_TOKENS);
            return Ok(MmPipes { pi_n8, pi_n16, pi_sm: pi, bm_sm: bm, bn_sm: bn, pi_lg: pi, bm_lg: bm, bn_lg: bn, int8, swap: false, kq_i8, b256: None });
        }

        // M1–M4 Metal 4 keeps 64×64 (WG=128) for ALL N so `USE_DIRECT_MPP` stays active on long/vision prompts;
        // Linux Vulkan uses 64×128 for N > 512.
        let fmt = canonical_mm_fmt(self.canon);
        let swap = decider_swap(gpu);
        let p_sm = pipe_q4_mm_acc_grid(
            gpu, fmt, true, om, 64, 64, false, swap, &keep[self.ci], &keep[self.pi], x_buf, y_buf, aux, dummy,
        )?;
        pipes.push(p_sm);
        let pi_sm = pipes.len() - 1;
        if cfg!(target_os = "macos") {
            Ok(MmPipes { pi_n8, pi_n16, pi_sm, bm_sm: 64, bn_sm: 64, pi_lg: pi_sm, bm_lg: 64, bn_lg: 64, int8, swap: false, kq_i8, b256: None })
        } else {
            let p_lg = pipe_q4_mm_acc_grid(
                gpu, fmt, true, om, 64, 128, false, swap, &keep[self.ci], &keep[self.pi], x_buf, y_buf, aux, dummy,
            )?;
            pipes.push(p_lg);
            let pi_lg = pipes.len() - 1;
            Ok(MmPipes { pi_n8, pi_n16, pi_sm, bm_sm: 64, bn_sm: 64, pi_lg, bm_lg: 64, bn_lg: 128, int8, swap, kq_i8, b256: None })
        }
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

enum GdnScanPipes {
    Chunk { p_ctx: usize, p_seg: usize },
    Nax { p_solve_ctx: usize, p_scan_ctx: usize, p_solve_seg: usize, p_scan_seg: usize },
}

enum LayerPipes {
    Gdn {
        p_an: usize,
        p_qkv: MmPipes,
        p_z: Option<MmPipes>,
        p_ba: MmPipes,
        conv_nax: bool,
        p_conv_ctx: usize,
        p_conv_seg: usize,
        p_gb: usize,
        gdn_scan: GdnScanPipes,
        p_ng: usize,
        p_out: MmPipes,
        p_pn: usize,
        p_ff_g: MmPipes,
        p_ff_u: MmPipes,
        p_ff_d: MmPipes,
    },
    Attn {
        p_an: usize,
        p_q: MmPipes,
        p_k: MmPipes,
        p_v: MmPipes,
        p_q_prep: usize,
        p_q_prep_last: usize,
        p_kv_prep: usize,
        p_attn: usize,
        p_attn_last: usize,
        p_agate: usize,
        p_out: MmPipes,
        p_pn: usize,
        p_ff_g: MmPipes,
        p_ff_u: MmPipes,
        p_ff_d: MmPipes,
    },
}

#[derive(Clone, PartialEq, Eq)]
struct RecKey {
    eff_n: usize,
    n_readouts: usize,
    prune_last: bool,
    isolated: bool,
    gdn_ctx_len: usize,
    n_gdn_segs: u32,
    max_gdn_seg: u32,
    n_attn_segs: u32,
    max_seg_q: u32,
}

#[allow(dead_code)]
struct Workspace {
    cap_n: usize,
    cap_q: usize,
    bufs: Vec<Buf>,
    i_h: usize,
    i_xn_f16: usize,
    i_sub: usize,
    // Lifetime-disjoint shared per-token scratch arenas:
    // GDN: a0=qkv_f16, a1=qkv_silu_f16/gdn_norm_f16, a2=gdn_out_f32, a3=z_f16, s0=ba, s1=gb
    // Attn: a0=q_full/attn_f16, a1=q_f16/attn_gated_f16, a2=gate_f16, a3=k_f16, a4=v_f16, s0=k_in, s1=v_in
    // MLP: a0=ff_gate, a1=ff_up, a2=ff_mid_f16
    i_a0: usize,
    i_a1: usize,
    i_a2: usize,
    i_a3: usize,
    i_a4: usize,
    i_s0: usize,
    i_s1: usize,
    // Transient 1-layer GDN state/conv + optional M5+ NAX block scratch
    i_gdn_state: usize,
    i_gdn_conv: usize,
    i_fr_ctx: usize,
    i_fr_seg: usize,
    // Full-attention metadata + last-layer pruned readout metadata
    i_mrope_pos: usize,
    i_mrope_last: usize,
    i_seg_table: usize,
    i_seg_table_last: usize,
    i_readout_pos: usize,
    i_prune_pos: usize,
    i_out_f16: usize,
    i_out_f32: usize,
    // Pipelines bound to these workspace buffers
    pipes: Vec<Pipe>,
    layers: Vec<LayerPipes>,
    p_swiglu: usize,
    p_gather_pair: usize,
    p_final_add: usize,
    p_gather_norm: usize,
    /// Int8 cooperative-matrix activation quantize pipes (`VIT_OP_QUANT_Q8` /
    /// `ND_OP_QUANT_Q8_128`): [xn, a1, a2].
    q8_pipes: Option<[usize; 3]>,
    /// RDNA per-128-block int8 fast path active (`gemm_decider_i8_128`).
    use_b256: bool,
    // 16-entry LRU cache of recorded command buffers for repeated / bucketed shapes
    rec_cache: Vec<(RecKey, RecordedCmd)>,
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
    ws_gen: u64,
    te_canon: Canonical,
    te_row_bytes: usize,
    te_vocab: usize,
    use_nax_summary: bool,
    use_b256: bool,
}

impl PplxDeciderGpu {
    pub fn new(
        g: &Gguf,
        cfg: &PplxDeciderConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::new_with_b256(g, cfg, sc, gpu, max_ctx, true)
    }

    pub fn new_with_b256(
        g: &Gguf,
        cfg: &PplxDeciderConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        max_ctx: usize,
        allow_b256: bool,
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

        let use_b256 = allow_b256 && decider_int8(gpu) && decider_b256::enabled(gpu, g) && decider_b256::all_eligible(g);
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
                    (DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_qkv_gate.weight"), use_b256)?, None)
                } else {
                    (
                        DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_qkv.weight"), use_b256)?,
                        Some(DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_gate.weight"), use_b256)?),
                    )
                };
                let w_ba = if sc.tensor(&pfx("ssm_beta_alpha.weight")).is_some() {
                    DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ssm_beta_alpha.weight"), use_b256)?
                } else {
                    DenseW::upload_concat_ba_f16(
                        gpu, g, &mut keep, i_dummy, &pfx("ssm_beta.weight"), &pfx("ssm_alpha.weight"), e, nv,
                    )?
                };
                let i_ssm_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?;
                let i_ssm_dt = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?)?;
                let i_ssm_a = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_a"))?)?;
                let i_ssm_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ssm_out.weight"), use_b256)?;
                MixerW::Gdn { w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out }
            } else {
                let w_q = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_q.weight"), use_b256)?;
                let w_k = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_k.weight"), use_b256)?;
                let w_v = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_v.weight"), use_b256)?;
                let i_q_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?)?;
                let i_k_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_output.weight"), use_b256)?;
                MixerW::Attn { w_q, w_k, w_v, i_q_norm, i_k_norm, w_out }
            };
            let w_gate = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_gate.weight"), use_b256)?;
            let w_up = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_up.weight"), use_b256)?;
            let w_down = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_down.weight"), use_b256)?;
            layers.push(LayerW { i_attn_norm, i_post_norm, mixer, w_gate, w_up, w_down });
        }

        let use_nax_summary = prefill_nax_ok(gpu);
        Ok(Self {
            cfg: cfg.clone(),
            max_ctx: max_ctx.max(1),
            keep,
            i_dummy,
            i_tab,
            i_out_norm,
            layers,
            ws: None,
            ws_gen: 0,
            te_canon,
            te_row_bytes,
            te_vocab,
            use_nax_summary,
            use_b256,
        })
    }

    /// True once the current workspace was built with the int8 activation buffers (`gemm_kq_xmx`
    /// on Xe / `gemm_kq_wmma` on RDNA path active).
    pub fn int8_gemm_active(&self) -> bool {
        self.ws.as_ref().is_some_and(|w| w.q8_pipes.is_some())
    }

    pub fn backend_summary(&self) -> &'static str {
        if cfg!(target_os = "macos") {
            if self.use_nax_summary {
                "metal (pplx-decider-v4/nax)"
            } else {
                "metal (pplx-decider-v4)"
            }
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
        let nk = q.n_group as usize;
        let nv = q.dt_rank as usize;
        let vd = q.d_inner as usize;
        let cd = q.conv_dim() as usize;

        let mut bufs = Vec::new();
        let i_h = alloc_f32(&mut bufs, gpu, cap_n * e)?;
        let i_xn_f16 = alloc_u32(&mut bufs, gpu, cap_n * (e / 2))?;
        let i_sub = alloc_f32(&mut bufs, gpu, cap_n * e)?;

        // Unioned lifetime-disjoint per-token scratch arenas (cuts workspace ~2x vs 18 separate bufs).
        let a0_bytes = cap_n
            * ((cd + vd) * 2)
                .max(nh * 2 * hd * 4)
                .max(n_ff * 4)
                .max(nh * hd * 2);
        let a1_bytes = cap_n * (cd * 2).max(vd * 2).max(nh * hd * 2).max(n_ff * 4);
        let a2_bytes = cap_n * (vd * 4).max(nh * hd * 2).max(n_ff * 2);
        let a3_bytes = cap_n * (vd * 2).max(nkv * hd * 2);
        let a4_bytes = cap_n * (nkv * hd * 2);
        let s0_bytes = cap_n * (2 * nv * 4).max(nkv * hd * 4);
        let s1_bytes = cap_n * (2 * nv * 4).max(nkv * hd * 4);

        let i_a0 = alloc_bytes(&mut bufs, gpu, a0_bytes as u64)?;
        let i_a1 = alloc_bytes(&mut bufs, gpu, a1_bytes as u64)?;
        let i_a2 = alloc_bytes(&mut bufs, gpu, a2_bytes as u64)?;
        let i_a3 = alloc_bytes(&mut bufs, gpu, a3_bytes as u64)?;
        let i_a4 = alloc_bytes(&mut bufs, gpu, a4_bytes as u64)?;
        let i_s0 = alloc_bytes(&mut bufs, gpu, s0_bytes as u64)?;
        let i_s1 = alloc_bytes(&mut bufs, gpu, s1_bytes as u64)?;

        // Only ONE layer's worth of transient GDN state/conv scratch (reused layer by layer).
        let i_gdn_state = alloc_f32(&mut bufs, gpu, nv * ds * ds)?;
        let i_gdn_conv = alloc_f32(&mut bufs, gpu, 3 * cd)?;
        let i_fr_ctx = alloc_u32(&mut bufs, gpu, 16)?;
        let i_fr_seg = alloc_u32(&mut bufs, gpu, 8 + MAX_SEGS * 4)?;

        // Optional M5+ NAX GDN block scratch (`keys`, `solutions`).
        let use_gdn_nax = verify_nax_ok(gpu) && nk > 0 && nv >= nk && nv % nk == 0;
        let gdn_nax_bufs = if use_gdn_nax {
            let max_blks = cap_n.div_ceil(GDN_NAX_BLOCK) + MAX_SEGS;
            let (kb, sb) = gdn_nax_scratch(nk, nv, max_blks);
            let ik = alloc_bytes(&mut bufs, gpu, kb)?;
            let is = alloc_bytes(&mut bufs, gpu, sb)?;
            Some((ik, is))
        } else {
            None
        };

        // Optional M5+ INT8xINT8->INT32 NAX scratch (only allocated when >=1 projection uses INT8 NAX on M5+).
        let mut max_tmp_w_bytes = 0usize;
        let mut max_tmp_w_sc = 0usize;
        let mut max_i8_k = 0usize;
        if prefill_nax_ok(gpu) {
            let mut consider = |w: &DenseW, om: u32| {
                if mm_prefill_int8_nax_supported(gpu, w.canon, om, w.rows, w.k, PF_INT8_KGRP) {
                    max_i8_k = max_i8_k.max(w.k as usize);
                    if w.prepacked_i8.is_none() {
                        max_tmp_w_bytes = max_tmp_w_bytes.max(w.rows as usize * w.k as usize);
                        max_tmp_w_sc = max_tmp_w_sc.max((w.rows * (w.k / PF_INT8_KGRP)) as usize);
                    }
                }
            };
            for lw in &self.layers {
                match &lw.mixer {
                    MixerW::Gdn { w_qkv, w_gate, w_ba, w_out, .. } => {
                        consider(w_qkv, 1);
                        if let Some(wg) = w_gate { consider(wg, 1); }
                        consider(w_ba, 0);
                        consider(w_out, 0);
                    }
                    MixerW::Attn { w_q, w_k, w_v, w_out, .. } => {
                        consider(w_q, 0);
                        consider(w_k, 0);
                        consider(w_v, 0);
                        consider(w_out, 0);
                    }
                }
                consider(&lw.w_gate, 0);
                consider(&lw.w_up, 0);
                consider(&lw.w_down, 0);
            }
        }
        let int8_idx = if max_i8_k > 0 {
            let i_wi8 = alloc_bytes(&mut bufs, gpu, max_tmp_w_bytes.max(64) as u64)?;
            let i_wsc = alloc_f32(&mut bufs, gpu, max_tmp_w_sc.max(16))?;
            let i_xi8 = alloc_bytes(&mut bufs, gpu, (cap_n * max_i8_k) as u64)?;
            let i_xsc = alloc_f32(&mut bufs, gpu, cap_n * (max_i8_k / PF_INT8_KGRP as usize).max(1))?;
            Some((i_wi8, i_wsc, i_xi8, i_xsc))
        } else {
            None
        };

        // Int8 XMX / RDNA WMMA: per-32-block Q8 activations for the three dense-GEMM inputs
        // (normed hidden xn, attention/GDN output a1, SwiGLU mid a2) + an F32 scratch for the
        // two packed-F16-output GDN projections (qkv_gate / gate).
        let use_i8 = decider_int8(gpu);
        let use_b256 = self.use_b256;
        let a1_k = vd.max(nh * hd);
        let i_q8_xn = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * e) as u64 } else { 4 })?;
        let i_sa_xn = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (e / 32).max(1) } else { 1 })?;
        let i_q8_a1 = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * a1_k) as u64 } else { 4 })?;
        let i_sa_a1 = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (a1_k / 32).max(1) } else { 1 })?;
        let i_q8_a2 = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * n_ff) as u64 } else { 4 })?;
        let i_sa_a2 = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (n_ff / 32).max(1) } else { 1 })?;
        let f16_out_max = if use_i8 {
            self.layers
                .iter()
                .map(|lw| match &lw.mixer {
                    MixerW::Gdn { w_qkv, w_gate, .. } => {
                        w_qkv.rows.max(w_gate.as_ref().map_or(0, |w| w.rows))
                    }
                    MixerW::Attn { .. } => 0,
                })
                .max()
                .unwrap_or(0) as usize
        } else {
            1
        };
        let i_mm_f32 = alloc_f32(&mut bufs, gpu, cap_n * f16_out_max.max(1))?;

        let i_mrope_pos = alloc_u32(&mut bufs, gpu, cap_n * 3)?;
        let i_mrope_last = alloc_u32(&mut bufs, gpu, cap_q * 3)?;
        let i_seg_table = alloc_u32(&mut bufs, gpu, MAX_SEGS * 8)?;
        let i_seg_table_last = alloc_u32(&mut bufs, gpu, cap_q * 8)?;
        let i_readout_pos = alloc_u32(&mut bufs, gpu, cap_q)?;
        let i_prune_pos = alloc_u32(&mut bufs, gpu, cap_q)?;
        let i_out_f16 = alloc_u32(&mut bufs, gpu, cap_q * (e / 2))?;
        let i_out_f32 = alloc_f32(&mut bufs, gpu, cap_q * e)?;

        let dummy = &self.keep[self.i_dummy];
        let int8_refs = int8_idx.map(|(a, b, c, d)| (&bufs[a], &bufs[b], &bufs[c], &bufs[d]));
        let q_xn = use_i8.then(|| (&bufs[i_q8_xn], &bufs[i_sa_xn]));
        let q_a1 = use_i8.then(|| (&bufs[i_q8_a1], &bufs[i_sa_a1]));
        let q_a2 = use_i8.then(|| (&bufs[i_q8_a2], &bufs[i_sa_a2]));
        let tmp_mm = use_i8.then(|| &bufs[i_mm_f32]);
        let mut pipes = Vec::new();
        let q8_pipes = if use_i8 {
            let mk = |pipes: &mut Vec<Pipe>, f16: &Buf, q8: &Buf, sa: &Buf| -> Result<usize> {
                if use_b256 {
                    pipes.push(pipe_nd_op(
                        gpu, ND_OP_QUANT_Q8_128, f16, q8, sa, dummy, dummy, dummy, dummy, dummy,
                    )?);
                } else {
                    pipes.push(pipe_vit_op(
                        gpu, VIT_OP_QUANT_Q8, f16, q8, sa, dummy, dummy, dummy, dummy, dummy,
                    )?);
                }
                Ok(pipes.len() - 1)
            };
            Some([
                mk(&mut pipes, &bufs[i_xn_f16], &bufs[i_q8_xn], &bufs[i_sa_xn])?,
                mk(&mut pipes, &bufs[i_a1], &bufs[i_q8_a1], &bufs[i_sa_a1])?,
                mk(&mut pipes, &bufs[i_a2], &bufs[i_q8_a2], &bufs[i_sa_a2])?,
            ])
        } else {
            None
        };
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
            let p_ff_g = lw.w_gate.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_a0], false, int8_refs, false, q_xn, None)?;
            let p_ff_u = lw.w_up.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_a1], false, int8_refs, p_ff_g.int8.is_some(), q_xn, None)?;
            let p_ff_d = lw.w_down.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_a2], &bufs[i_sub], false, int8_refs, false, q_a2, None)?;

            match &lw.mixer {
                MixerW::Gdn { w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                    let p_qkv = w_qkv.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_a0], true, int8_refs, false, q_xn, tmp_mm)?;
                    let mut x_i8_ready = p_qkv.int8.is_some();
                    let p_z = match w_gate {
                        Some(wg) => {
                            let pz = wg.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_a3], true, int8_refs, x_i8_ready, q_xn, tmp_mm)?;
                            x_i8_ready |= pz.int8.is_some();
                            Some(pz)
                        }
                        None => None,
                    };
                    let p_ba = w_ba.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_s0], false, int8_refs, x_i8_ready, q_xn, None)?;

                    let qkv_stride = if w_gate.is_none() { cd + vd } else { cd };
                    let conv_nax = gpu.has_nax() && cd % 4 == 0 && qkv_stride % 4 == 0;
                    let (p_conv_ctx, p_conv_seg) = if conv_nax {
                        let p0 = pipe_q4_pf_gdn_conv_nax(gpu, &bufs[i_a0], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_a1], &bufs[i_fr_ctx])?;
                        pipes.push(p0);
                        let c0 = pipes.len() - 1;
                        let p1 = pipe_q4_pf_gdn_conv_nax(gpu, &bufs[i_a0], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_a1], &bufs[i_fr_seg])?;
                        pipes.push(p1);
                        (c0, pipes.len() - 1)
                    } else {
                        let p0 = pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_a0], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_a1], dummy, &bufs[i_fr_ctx])?;
                        pipes.push(p0);
                        let c0 = pipes.len() - 1;
                        let p1 = pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_a0], &self.keep[*i_ssm_conv], &bufs[i_gdn_conv], &bufs[i_a1], dummy, &bufs[i_fr_seg])?;
                        pipes.push(p1);
                        (c0, pipes.len() - 1)
                    };

                    let p = pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, 1, &bufs[i_a1], &bufs[i_s0], &self.keep[*i_ssm_dt], &self.keep[*i_ssm_a], &bufs[i_s1], dummy)?;
                    pipes.push(p);
                    let p_gb = pipes.len() - 1;

                    let gdn_scan = if let Some((ik, is)) = gdn_nax_bufs {
                        let hpk = (nv / nk) as u32;
                        let (sc0, sn0) = pipe_q4_gdn_nax_fast(gpu, false, hpk, Q4_GDN_CHUNK_GY, &bufs[i_a1], &bufs[i_s1], &bufs[ik], &bufs[is], &bufs[i_gdn_state], &bufs[i_a2], &bufs[i_fr_ctx])?;
                        pipes.push(sc0);
                        let p_solve_ctx = pipes.len() - 1;
                        pipes.push(sn0);
                        let p_scan_ctx = pipes.len() - 1;
                        let (sc1, sn1) = pipe_q4_gdn_nax_fast(gpu, false, hpk, Q4_GDN_CHUNK_GY, &bufs[i_a1], &bufs[i_s1], &bufs[ik], &bufs[is], &bufs[i_gdn_state], &bufs[i_a2], &bufs[i_fr_seg])?;
                        pipes.push(sc1);
                        let p_solve_seg = pipes.len() - 1;
                        pipes.push(sn1);
                        let p_scan_seg = pipes.len() - 1;
                        GdnScanPipes::Nax { p_solve_ctx, p_scan_ctx, p_solve_seg, p_scan_seg }
                    } else {
                        let p0 = pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_a1], &bufs[i_s1], &bufs[i_gdn_state], &bufs[i_a2], &bufs[i_fr_ctx])?;
                        pipes.push(p0);
                        let g0 = pipes.len() - 1;
                        let p1 = pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_a1], &bufs[i_s1], &bufs[i_gdn_state], &bufs[i_a2], &bufs[i_fr_seg])?;
                        pipes.push(p1);
                        GdnScanPipes::Chunk { p_ctx: g0, p_seg: pipes.len() - 1 }
                    };

                    let z_buf = if w_gate.is_some() { &bufs[i_a3] } else { &bufs[i_a0] };
                    let p = pipe_q4_pf_op(gpu, PF_OP_GDN_NORM_GATE_F16, &bufs[i_a2], z_buf, &self.keep[*i_ssm_norm], &bufs[i_a1], dummy, dummy)?;
                    pipes.push(p);
                    let p_ng = pipes.len() - 1;

                    let p_out = w_out.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_a1], &bufs[i_sub], false, int8_refs, false, q_a1, None)?;
                    layer_pipes.push(LayerPipes::Gdn {
                        p_an, p_qkv, p_z, p_ba, conv_nax, p_conv_ctx, p_conv_seg, p_gb, gdn_scan, p_ng, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d,
                    });
                }
                MixerW::Attn { w_q, w_k, w_v, i_q_norm, i_k_norm, w_out } => {
                    let is_last = il + 1 == self.layers.len();
                    // On the final layer (`prune_last`), K/V run before Q on full N while Q runs later on compacted `n_readouts`.
                    let p_q = w_q.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_a0], false, int8_refs, false, q_xn, None)?;
                    let p_k = w_k.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_s0], false, int8_refs, !is_last && p_q.int8.is_some(), q_xn, None)?;
                    let p_v = w_v.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_xn_f16], &bufs[i_s1], false, int8_refs, (!is_last && p_q.int8.is_some()) || p_k.int8.is_some(), q_xn, None)?;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_Q_NORM_MROPE_F16, &bufs[i_a0], &self.keep[*i_q_norm], &bufs[i_mrope_pos],
                        &bufs[i_a1], &bufs[i_a2], dummy, dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_q_prep = pipes.len() - 1;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_Q_NORM_MROPE_F16, &bufs[i_a0], &self.keep[*i_q_norm], &bufs[i_mrope_last],
                        &bufs[i_a1], &bufs[i_a2], dummy, dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_q_prep_last = pipes.len() - 1;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_KV_NORM_MROPE_F16, &bufs[i_s0], &bufs[i_s1], &self.keep[*i_k_norm],
                        &bufs[i_mrope_pos], &bufs[i_a3], &bufs[i_a4], dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_kv_prep = pipes.len() - 1;

                    let p = pipe_nd_attn(
                        gpu, q.head_dim, &bufs[i_a1], &bufs[i_a3], &bufs[i_a4],
                        &bufs[i_a0], &bufs[i_seg_table],
                    )?;
                    pipes.push(p);
                    let p_attn = pipes.len() - 1;

                    let p = pipe_nd_attn(
                        gpu, q.head_dim, &bufs[i_a1], &bufs[i_a3], &bufs[i_a4],
                        &bufs[i_a0], &bufs[i_seg_table_last],
                    )?;
                    pipes.push(p);
                    let p_attn_last = pipes.len() - 1;

                    let p = pipe_nd_op(
                        gpu, ND_OP_Q35_ATTN_GATE_F16, &bufs[i_a0], &bufs[i_a2], &bufs[i_a1],
                        dummy, dummy, dummy, dummy, dummy,
                    )?;
                    pipes.push(p);
                    let p_agate = pipes.len() - 1;

                    let p_out = w_out.build_pipes(gpu, &self.keep, self.i_tab, self.i_dummy, &mut pipes, &bufs[i_a1], &bufs[i_sub], false, int8_refs, false, q_a1, None)?;
                    layer_pipes.push(LayerPipes::Attn {
                        p_an, p_q, p_k, p_v, p_q_prep, p_q_prep_last, p_kv_prep, p_attn, p_attn_last, p_agate, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d,
                    });
                }
            }
        }

        let p_swiglu = {
            let p = pipe_nd_op(
                gpu, ND_OP_SWIGLU_F16, &bufs[i_a0], &bufs[i_a1], &bufs[i_a2],
                dummy, dummy, dummy, dummy, dummy,
            )?;
            pipes.push(p);
            pipes.len() - 1
        };
        let p_gather_pair = {
            let p = pipe_nd_op(
                gpu, ND_OP_GATHER_PAIR_U32, &bufs[i_h], &bufs[i_out_f32], &bufs[i_xn_f16],
                &bufs[i_out_f16], &bufs[i_prune_pos], dummy, dummy, dummy,
            )?;
            pipes.push(p);
            pipes.len() - 1
        };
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

        self.ws_gen = self.ws_gen.wrapping_add(1);
        self.ws = Some(Workspace {
            cap_n,
            cap_q,
            bufs,
            i_h,
            i_xn_f16,
            i_sub,
            i_a0,
            i_a1,
            i_a2,
            i_a3,
            i_a4,
            i_s0,
            i_s1,
            i_gdn_state,
            i_gdn_conv,
            i_fr_ctx,
            i_fr_seg,
            i_mrope_pos,
            i_mrope_last,
            i_seg_table,
            i_seg_table_last,
            i_readout_pos,
            i_prune_pos,
            i_out_f16,
            i_out_f32,
            pipes,
            layers: layer_pipes,
            p_swiglu,
            p_gather_pair,
            p_final_add,
            p_gather_norm,
            q8_pipes,
            use_b256,
            rec_cache: Vec::new(),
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

        // 64-token dummy-segment length bucketing on M5+ NAX (<= 512 tok): pad short variable-length
        // prompts up to the next 64-token bucket with one isolated dummy segment (zero readouts ->
        // 0.000000 bit-exact) so random-length HTTP streams hit cached RecordedCmds & N>=128 INT8 NAX.
        // Skipped on M1–M4 (compute-bound, where padding extra dummy tokens adds wall time).
        let bucket_n = if self.use_nax_summary
            && !batch.isolated
            && n_tok < 512
            && n_tok % 64 != 0
            && n_tok.next_multiple_of(64) <= self.max_ctx
            && batch.attn_segments.len() + 1 <= MAX_SEGS
            && batch.gdn_seg_starts.len() + 1 <= MAX_SEGS
        {
            n_tok.next_multiple_of(64)
        } else {
            n_tok
        };
        let has_pad = bucket_n > n_tok;
        self.ensure_workspace(gpu, bucket_n, n_readouts)?;
        let ws = self.ws.as_mut().unwrap();

        let last_is_attn = matches!(ws.layers.last(), Some(LayerPipes::Attn { .. }));
        let prune_last = last_is_attn && n_readouts < bucket_n;

        if has_pad {
            let mut pad_emb = vec![0.0f32; bucket_n * e];
            pad_emb[..embeds_f32.len()].copy_from_slice(embeds_f32);
            gpu.write_buf(&ws.bufs[ws.i_h], bytemuck::cast_slice(&pad_emb))?;
        } else {
            gpu.write_buf(&ws.bufs[ws.i_h], bytemuck::cast_slice(embeds_f32))?;
        }
        let mut mrope_flat: Vec<u32> = Vec::with_capacity(bucket_n * 3);
        for p in &batch.mrope_pos {
            mrope_flat.extend_from_slice(p);
        }
        if has_pad {
            mrope_flat.resize(bucket_n * 3, 0);
        }
        gpu.write_buf(&ws.bufs[ws.i_mrope_pos], bytemuck::cast_slice(&mrope_flat))?;

        let mut attn_segs = batch.attn_segments.clone();
        if has_pad {
            attn_segs.push(DecisionSegment::new(
                n_tok as u32,
                bucket_n as u32,
                n_tok as u32,
                bucket_n as u32,
                0,
                0,
            ));
        }
        gpu.write_buf(&ws.bufs[ws.i_seg_table], bytemuck::cast_slice(&attn_segs))?;

        if prune_last {
            let compacted: Vec<u32> = (0..n_readouts as u32).collect();
            gpu.write_buf(&ws.bufs[ws.i_readout_pos], bytemuck::cast_slice(&compacted))?;
            gpu.write_buf(&ws.bufs[ws.i_prune_pos], bytemuck::cast_slice(&batch.readout_positions))?;
            let mut mrope_last = Vec::with_capacity(n_readouts * 3);
            let mut segs_last = Vec::with_capacity(n_readouts);
            for (ri, &rpos) in batch.readout_positions.iter().enumerate() {
                mrope_last.extend_from_slice(&batch.mrope_pos[rpos as usize]);
                let owner = batch
                    .attn_segments
                    .iter()
                    .find(|s| rpos >= s.q_start && rpos < s.q_end)
                    .copied()
                    .unwrap_or_else(|| DecisionSegment::new(0, 1, 0, n_tok as u32, 0, 0));
                segs_last.push(DecisionSegment::new(
                    ri as u32,
                    (ri + 1) as u32,
                    owner.k0_start,
                    owner.k0_end,
                    owner.k1_start,
                    owner.k1_end,
                ));
            }
            gpu.write_buf(&ws.bufs[ws.i_mrope_last], bytemuck::cast_slice(&mrope_last))?;
            gpu.write_buf(&ws.bufs[ws.i_seg_table_last], bytemuck::cast_slice(&segs_last))?;
        } else {
            gpu.write_buf(&ws.bufs[ws.i_readout_pos], bytemuck::cast_slice(&batch.readout_positions))?;
        }

        // Build GDN context & segmented frame descriptors (including `seg[3]` cumulative 4-tok groups for NAX).
        let n_gdn_segs = (batch.gdn_seg_starts.len() + usize::from(has_pad)) as u32;
        if batch.isolated && batch.gdn_ctx_len > 0 {
            let fr_ctx: [u32; 8] = [0, 0, 1, batch.gdn_ctx_len as u32, 0, 0, 0, 0];
            gpu.write_buf(&ws.bufs[ws.i_fr_ctx], bytemuck::cast_slice(&fr_ctx))?;
        }
        let mut fr_seg = vec![0u32; 8 + (n_gdn_segs as usize) * 4];
        fr_seg[0] = 0;
        fr_seg[1] = 0;
        fr_seg[2] = 1;
        fr_seg[3] = 0x4000_0000u32 | (bucket_n as u32);
        fr_seg[5] = n_gdn_segs;
        fr_seg[6] = 8;
        fr_seg[7] = 0;
        let mut max_gdn_seg = 0u32;
        let mut cum_g4 = 0u32;
        for i in 0..batch.gdn_seg_starts.len() {
            let s = batch.gdn_seg_starts[i];
            let end = if i + 1 < batch.gdn_seg_starts.len() {
                batch.gdn_seg_starts[i + 1]
            } else {
                n_tok
            };
            let slen = (end - s) as u32;
            max_gdn_seg = max_gdn_seg.max(slen);
            fr_seg[8 + i * 4] = s as u32;
            fr_seg[8 + i * 4 + 1] = slen;
            fr_seg[8 + i * 4 + 3] = cum_g4;
            cum_g4 += slen.div_ceil(4);
        }
        if has_pad {
            let i = batch.gdn_seg_starts.len();
            let slen = (bucket_n - n_tok) as u32;
            max_gdn_seg = max_gdn_seg.max(slen);
            fr_seg[8 + i * 4] = n_tok as u32;
            fr_seg[8 + i * 4 + 1] = slen;
            fr_seg[8 + i * 4 + 3] = cum_g4;
        }
        gpu.write_buf(&ws.bufs[ws.i_fr_seg], bytemuck::cast_slice(&fr_seg))?;

        let max_seg_q = attn_segs
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start))
            .max()
            .unwrap_or(1);

        let key = RecKey {
            eff_n: bucket_n,
            n_readouts,
            prune_last,
            isolated: batch.isolated,
            gdn_ctx_len: batch.gdn_ctx_len,
            n_gdn_segs,
            max_gdn_seg,
            n_attn_segs: attn_segs.len() as u32,
            max_seg_q,
        };

        let can_record = cfg!(target_os = "macos");
        if can_record {
            if let Some(pos) = ws.rec_cache.iter().position(|(k, _)| k == &key) {
                let entry = ws.rec_cache.remove(pos);
                gpu.submit_recorded(&entry.1)?;
                ws.rec_cache.push(entry);
                return Self::read_and_project_readouts(gpu, &ws.bufs[ws.i_out_f32], n_readouts, e, n_codes, readout_weights_f32);
            }
        }

        let n32 = bucket_n as u32;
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
        let state_bytes = (nv as u64) * (ds as u64) * (ds as u64) * 4;
        let conv_bytes = 3 * (cd as u64) * 4;

        enum Step {
            Dispatch(usize, Vec<u8>, u32, u32, u32, bool),
            FillZero(usize, u64, bool),
            Copy(usize, u64, usize, u64, u64),
        }
        let mut steps: Vec<Step> = Vec::with_capacity(self.layers.len() * 20 + 8);
        let qp = ws.q8_pipes;
        let q8_b256 = ws.use_b256;
        let push_q8 = |steps: &mut Vec<Step>, pi: usize, k: u32, n: u32, bar: bool| {
            if q8_b256 {
                let nb = (k / 128) as usize;
                let gx = (n as usize * nb * 2).div_ceil(256) as u32;
                steps.push(Step::Dispatch(
                    pi,
                    nd_op_push(ND_OP_QUANT_Q8_128, k, n, 0, 0, 0, 0.0, 0.0),
                    gx, 1, 1, bar,
                ));
            } else {
                steps.push(Step::Dispatch(
                    pi,
                    q4_op_push(VIT_OP_QUANT_Q8, k, 0, 0, 0, 0, 0.0, 0.0),
                    1, n, 1, bar,
                ));
            }
        };
        // `gemm_kq_wmma` on RDNA has its own GRP=2 row swizzle and is slightly faster row-major;
        // Intel XMX `gemm_kq_xmx` wants token-tile-major beyond one tile.
        let kq_swap = gpu.coop_mat_i8_xmx;
        let push_mm = |steps: &mut Vec<Step>, p: MmPipes, m: u32, n_eff: u32, k: u32, bar: bool| {
            if let Some(x) = p.b256 {
                let pc = PcGemm { n_rows: m, n_blocks: k / 128, n_tok: n_eff, pad: 0 };
                let (nr, nt) = (m.div_ceil(64), n_eff.div_ceil(128));
                let mbar = bar || x.pack.is_some();
                steps.push(Step::Dispatch(x.pi, bytemuck::bytes_of(&pc).to_vec(), nr, nt, 1, mbar));
                if let Some(pk) = x.pack {
                    let pairs = n_eff * (m / 2);
                    steps.push(Step::Dispatch(
                        pk,
                        q4_op_push(PF_OP_F32_TO_F16, pairs, 0, 0, 0, 0, 0.0, 0.0),
                        pairs.div_ceil(256), 1, 1, true,
                    ));
                }
                return;
            }
            if let Some(x) = p.kq_i8 {
                if n_eff >= 64 {
                    let swap = n_eff > 64 && kq_swap;
                    let pc = PcGemm { n_rows: m, n_blocks: k / 256, n_tok: n_eff, pad: u32::from(swap) };
                    let (nr, nt) = (m.div_ceil(64), n_eff.div_ceil(64));
                    let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
                    // The F32 pack shares `tmp_mm` with any later packed-out projection.
                    let mbar = bar || x.pack.is_some();
                    steps.push(Step::Dispatch(x.pi, bytemuck::bytes_of(&pc).to_vec(), gx, gy, 1, mbar));
                    if let Some(pk) = x.pack {
                        let pairs = n_eff * (m / 2);
                        steps.push(Step::Dispatch(
                            pk,
                            q4_op_push(PF_OP_F32_TO_F16, pairs, 0, 0, 0, 0, 0.0, 0.0),
                            pairs.div_ceil(256), 1, 1, true,
                        ));
                    }
                    return;
                }
            }
            if let Some(i8) = p.int8 {
                if n_eff as usize >= PF_INT8_MIN_N {
                    let grp_sz = if i8.kgrp == 0 { k } else { i8.kgrp };
                    let n_grp = k / grp_sz;
                    let pc = PcQ4PfInt8 { m, n: n_eff, k, pad: 0 };
                    let pc_b = bytemuck::bytes_of(&pc).to_vec();
                    // Wait for prior matmul before overwriting shared tmp_wi8/x_i8 scratch.
                    let mut next_bar = bar || i8.pi_repack.is_some() || i8.pi_quant_x.is_some();
                    if let Some(prep) = i8.pi_repack {
                        steps.push(Step::Dispatch(prep, pc_b.clone(), (m * n_grp).div_ceil(4), 1, 1, next_bar));
                        next_bar = false;
                    }
                    if let Some(pqx) = i8.pi_quant_x {
                        steps.push(Step::Dispatch(pqx, pc_b.clone(), (n_eff * n_grp).div_ceil(4), 1, 1, next_bar));
                    }
                    let matmul_bar = i8.pi_repack.is_some() || i8.pi_quant_x.is_some() || bar;
                    steps.push(Step::Dispatch(i8.pi_matmul, pc_b, m.div_ceil(i8.tn), n_eff.div_ceil(64), 1, matmul_bar));
                    return;
                }
            }
            let (pi, bm, bn) = if n_eff <= 8 {
                p.pi_n8.unwrap_or((p.pi_sm, p.bm_sm, p.bn_sm))
            } else if n_eff <= 16 {
                p.pi_n16.unwrap_or((p.pi_sm, p.bm_sm, p.bn_sm))
            } else if n_eff > 512 {
                (p.pi_lg, p.bm_lg, p.bn_lg)
            } else {
                (p.pi_sm, p.bm_sm, p.bn_sm)
            };
            let pc = PcQ4Mm { m, n: n_eff, k, split_k: 1, hc: 1 };
            let (gx, gy) = if p.swap { (n_eff.div_ceil(bn), m.div_ceil(bm)) } else { (m.div_ceil(bm), n_eff.div_ceil(bn)) };
            steps.push(Step::Dispatch(pi, bytemuck::bytes_of(&pc).to_vec(), gx, gy, 1, bar));
        };

        let p_norm_first = nd_op_push(ND_OP_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_res_norm = nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_swiglu_push = nd_op_push(ND_OP_SWIGLU_F16, n_ff, 0, 0, 0, 0, 0.0, 0.0);
        let last_il = ws.layers.len() - 1;

        for (il, lp) in ws.layers.iter().enumerate() {
            let an_push = if il == 0 { p_norm_first.clone() } else { p_res_norm.clone() };
            match lp {
                LayerPipes::Gdn {
                    p_an, p_qkv, p_z, p_ba, conv_nax, p_conv_ctx, p_conv_seg, p_gb, gdn_scan, p_ng, p_out,
                    p_pn, p_ff_g, p_ff_u, p_ff_d,
                } => {
                    steps.push(Step::Dispatch(*p_an, an_push, 1, n32, 1, il > 0));
                    if let Some(qpi) = qp {
                        if p_qkv.has_i8()
                            || p_z.as_ref().is_some_and(|p| p.has_i8())
                            || p_ba.has_i8()
                        {
                            push_q8(&mut steps, qpi[0], e32, n32, true);
                        }
                    }
                    let fused_qz = p_z.is_none();
                    let qkv_stride = if fused_qz { cd + vd } else { cd };
                    push_mm(&mut steps, *p_qkv, qkv_stride, n32, e32, true);
                    if let Some(pz) = p_z {
                        push_mm(&mut steps, *pz, vd, n32, e32, false);
                    }
                    push_mm(&mut steps, *p_ba, 2 * nv, n32, e32, false);

                    steps.push(Step::FillZero(ws.i_gdn_conv, conv_bytes, true));
                    steps.push(Step::FillZero(ws.i_gdn_state, state_bytes, false));

                    let conv_gx = if *conv_nax { cd.div_ceil(PF_CONV_NAX_CHANNELS) } else { cd.div_ceil(256) };
                    if batch.isolated && batch.gdn_ctx_len > 0 {
                        let gy = if *conv_nax { (batch.gdn_ctx_len as u32).div_ceil(PF_CONV_NAX_TOKENS) } else { 1 };
                        steps.push(Step::Dispatch(
                            *p_conv_ctx,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, batch.gdn_ctx_len as u32, 0.0, 0.0),
                            conv_gx, gy, 1, true,
                        ));
                    }
                    if n_gdn_segs > 0 {
                        let gy = if *conv_nax { max_gdn_seg.div_ceil(PF_CONV_NAX_TOKENS) } else { 1 };
                        steps.push(Step::Dispatch(
                            *p_conv_seg,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, 0, 0.0, 0.0),
                            conv_gx, gy, n_gdn_segs, true,
                        ));
                    }

                    steps.push(Step::Dispatch(
                        *p_gb,
                        q4_op_push(Q4_OP_GDN_QK_NORM_GB, 0, ds, nv, cd, 0, eps, 0.0),
                        1, n32, 1, true,
                    ));

                    match *gdn_scan {
                        GdnScanPipes::Chunk { p_ctx, p_seg } => {
                            if batch.isolated && batch.gdn_ctx_len > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: batch.gdn_ctx_len as u32 };
                                steps.push(Step::Dispatch(p_ctx, bytemuck::bytes_of(&pc).to_vec(), nv, Q4_GDN_CHUNK_GY, 1, true));
                            }
                            if n_gdn_segs > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                steps.push(Step::Dispatch(p_seg, bytemuck::bytes_of(&pc).to_vec(), nv, Q4_GDN_CHUNK_GY, n_gdn_segs, true));
                            }
                        }
                        GdnScanPipes::Nax { p_solve_ctx, p_scan_ctx, p_solve_seg, p_scan_seg } => {
                            if batch.isolated && batch.gdn_ctx_len > 0 {
                                let cn = batch.gdn_ctx_len as u32;
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: cn };
                                let pc_b = bytemuck::bytes_of(&pc).to_vec();
                                steps.push(Step::Dispatch(p_solve_ctx, pc_b.clone(), nk, cn.div_ceil(GDN_NAX_BLOCK as u32), 1, true));
                                steps.push(Step::Dispatch(p_scan_ctx, pc_b, nv, Q4_GDN_CHUNK_GY, 1, true));
                            }
                            if n_gdn_segs > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                let pc_b = bytemuck::bytes_of(&pc).to_vec();
                                steps.push(Step::Dispatch(p_solve_seg, pc_b.clone(), nk, max_gdn_seg.div_ceil(GDN_NAX_BLOCK as u32), n_gdn_segs, true));
                                steps.push(Step::Dispatch(p_scan_seg, pc_b, nv, Q4_GDN_CHUNK_GY, n_gdn_segs, true));
                            }
                        }
                    }

                    let (z_off, z_stride) = if fused_qz { (cd, cd + vd) } else { (0, vd) };
                    steps.push(Step::Dispatch(
                        *p_ng,
                        q4_op_push(PF_OP_GDN_NORM_GATE_F16, ds, nv, z_off, z_stride, 1, eps, 0.0),
                        nv, n32, 1, true,
                    ));
                    if let Some(qpi) = qp {
                        if p_out.has_i8() {
                            push_q8(&mut steps, qpi[1], vd, n32, true);
                        }
                    }
                    push_mm(&mut steps, *p_out, e32, n32, vd, true);

                    steps.push(Step::Dispatch(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                    if let Some(qpi) = qp {
                        if p_ff_g.has_i8() || p_ff_u.has_i8() {
                            push_q8(&mut steps, qpi[0], e32, n32, true);
                        }
                    }
                    push_mm(&mut steps, *p_ff_g, n_ff, n32, e32, true);
                    push_mm(&mut steps, *p_ff_u, n_ff, n32, e32, false);
                    steps.push(Step::Dispatch(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                    if let Some(qpi) = qp {
                        if p_ff_d.has_i8() {
                            push_q8(&mut steps, qpi[2], n_ff, n32, true);
                        }
                    }
                    push_mm(&mut steps, *p_ff_d, e32, n32, n_ff, true);
                }
                LayerPipes::Attn {
                    p_an, p_q, p_k, p_v, p_q_prep, p_q_prep_last, p_kv_prep, p_attn, p_attn_last, p_agate, p_out,
                    p_pn, p_ff_g, p_ff_u, p_ff_d,
                } => {
                    steps.push(Step::Dispatch(*p_an, an_push, 1, n32, 1, il > 0));
                    if let Some(qpi) = qp {
                        if p_q.has_i8() || p_k.has_i8() || p_v.has_i8() {
                            push_q8(&mut steps, qpi[0], e32, n32, true);
                        }
                    }
                    if il == last_il && prune_last {
                        // Full last-layer readout pruning: K/V over all N tokens; Q, attention, O, and MLP over ONLY `n_readouts`!
                        let nq = n_readouts as u32;
                        push_mm(&mut steps, *p_k, nkv * hd, n32, e32, true);
                        push_mm(&mut steps, *p_v, nkv * hd, n32, e32, false);
                        steps.push(Step::Dispatch(
                            *p_kv_prep,
                            nd_op_push(ND_OP_Q35_KV_NORM_MROPE_F16, nkv, hd, q.rope_dims, packed_sec, n32, eps, q.rope_base),
                            nkv, n32, 1, true,
                        ));
                        // Position-independent GPU gather into idle `i_out_f32`/`i_out_f16`, then fixed-offset Copy back to 0..nq!
                        steps.push(Step::Dispatch(
                            ws.p_gather_pair,
                            nd_op_push(ND_OP_GATHER_PAIR_U32, e32, e32 / 2, 0, 0, 0, 0.0, 0.0),
                            e32.div_ceil(256), nq, 1, false,
                        ));
                        steps.push(Step::Copy(ws.i_out_f32, 0, ws.i_h, 0, (n_readouts * e * 4) as u64));
                        steps.push(Step::Copy(ws.i_out_f16, 0, ws.i_xn_f16, 0, (n_readouts * e * 2) as u64));
                        if let Some(qpi) = qp {
                            if (nq >= 64 || q8_b256) && p_q.has_i8() {
                                push_q8(&mut steps, qpi[0], e32, nq, true);
                            }
                        }
                        push_mm(&mut steps, *p_q, 2 * nh * hd, nq, e32, true);
                        steps.push(Step::Dispatch(
                            *p_q_prep_last,
                            nd_op_push(ND_OP_Q35_Q_NORM_MROPE_F16, nh, hd, q.rope_dims, packed_sec, nq, eps, q.rope_base),
                            nh, nq, 1, true,
                        ));
                        let pc_attn = PcNdAttn {
                            n_head: nh,
                            n_kv: nkv,
                            n_segs: nq,
                            pad: 0,
                            scale: attn_scale,
                        };
                        steps.push(Step::Dispatch(
                            *p_attn_last,
                            bytemuck::bytes_of(&pc_attn).to_vec(),
                            1, nh, nq, true,
                        ));
                        let total_pairs = nq * nh * (hd / 2);
                        steps.push(Step::Dispatch(
                            *p_agate,
                            nd_op_push(ND_OP_Q35_ATTN_GATE_F16, total_pairs, 0, 0, 0, 0, 0.0, 0.0),
                            total_pairs.div_ceil(256), 1, 1, true,
                        ));
                        if let Some(qpi) = qp {
                            if (nq >= 64 || q8_b256) && p_out.has_i8() {
                                push_q8(&mut steps, qpi[1], nh * hd, nq, true);
                            }
                        }
                        push_mm(&mut steps, *p_out, e32, nq, nh * hd, true);
                        steps.push(Step::Dispatch(*p_pn, p_res_norm.clone(), 1, nq, 1, true));
                        if let Some(qpi) = qp {
                            if (nq >= 64 || q8_b256) && (p_ff_g.has_i8() || p_ff_u.has_i8()) {
                                push_q8(&mut steps, qpi[0], e32, nq, true);
                            }
                        }
                        push_mm(&mut steps, *p_ff_g, n_ff, nq, e32, true);
                        push_mm(&mut steps, *p_ff_u, n_ff, nq, e32, false);
                        steps.push(Step::Dispatch(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), nq, 1, true));
                        if let Some(qpi) = qp {
                            if (nq >= 64 || q8_b256) && p_ff_d.has_i8() {
                                push_q8(&mut steps, qpi[2], n_ff, nq, true);
                            }
                        }
                        push_mm(&mut steps, *p_ff_d, e32, nq, n_ff, true);
                    } else {
                        push_mm(&mut steps, *p_q, 2 * nh * hd, n32, e32, true);
                        push_mm(&mut steps, *p_k, nkv * hd, n32, e32, false);
                        push_mm(&mut steps, *p_v, nkv * hd, n32, e32, false);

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
                            n_segs: attn_segs.len() as u32,
                            pad: 0,
                            scale: attn_scale,
                        };
                        steps.push(Step::Dispatch(
                            *p_attn,
                            bytemuck::bytes_of(&pc_attn).to_vec(),
                            max_seg_q.div_ceil(br), nh, attn_segs.len() as u32, true,
                        ));

                        let total_pairs = n32 * nh * (hd / 2);
                        steps.push(Step::Dispatch(
                            *p_agate,
                            nd_op_push(ND_OP_Q35_ATTN_GATE_F16, total_pairs, 0, 0, 0, 0, 0.0, 0.0),
                            total_pairs.div_ceil(256), 1, 1, true,
                        ));
                        if let Some(qpi) = qp {
                            if p_out.has_i8() {
                                push_q8(&mut steps, qpi[1], nh * hd, n32, true);
                            }
                        }
                        push_mm(&mut steps, *p_out, e32, n32, nh * hd, true);

                        steps.push(Step::Dispatch(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                        if let Some(qpi) = qp {
                            if p_ff_g.has_i8() || p_ff_u.has_i8() {
                                push_q8(&mut steps, qpi[0], e32, n32, true);
                            }
                        }
                        push_mm(&mut steps, *p_ff_g, n_ff, n32, e32, true);
                        push_mm(&mut steps, *p_ff_u, n_ff, n32, e32, false);
                        steps.push(Step::Dispatch(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                        if let Some(qpi) = qp {
                            if p_ff_d.has_i8() {
                                push_q8(&mut steps, qpi[2], n_ff, n32, true);
                            }
                        }
                        push_mm(&mut steps, *p_ff_d, e32, n32, n_ff, true);
                    }
                }
            }
        }

        let final_n = if prune_last { n_readouts as u32 } else { n32 };
        steps.push(Step::Dispatch(ws.p_final_add, p_res_norm, 1, final_n, 1, true));
        steps.push(Step::Dispatch(
            ws.p_gather_norm,
            nd_op_push(ND_OP_GATHER_NORM_F16, e32, 0, 0, 0, 0, eps, 0.0),
            1, n_readouts as u32, 1, true,
        ));

        let items: Vec<Item> = steps
            .iter()
            .map(|st| match st {
                Step::Dispatch(pi, push, gx, gy, gz, bar) => {
                    Item::Dispatch3(&ws.pipes[*pi], push, *gx, *gy, *gz, *bar)
                }
                Step::FillZero(bi, sz, bar) => Item::Fill(&ws.bufs[*bi], 0, *sz, 0, *bar),
                Step::Copy(sb, soff, db, doff, sz) => {
                    Item::Copy(&ws.bufs[*sb], *soff, &ws.bufs[*db], *doff, *sz)
                }
            })
            .collect();

        if can_record {
            let cmd = gpu.record_items(&items)?;
            gpu.submit_recorded(&cmd)?;
            if ws.rec_cache.len() >= REC_CACHE_CAP {
                ws.rec_cache.remove(0);
            }
            ws.rec_cache.push((key, cmd));
        } else {
            // Split into watchdog-sized submissions so one compute submission stays under
            // amdgpu's 2 s ring timeout and Intel Xe's 5 s job timeout.
            let batch = (32 * 1024 / bucket_n.max(1)).clamp(16, 128);
            gpu.submit_chain(&gpu.record_chain(&items, batch)?)?;
        }

        Self::read_and_project_readouts(gpu, &ws.bufs[ws.i_out_f32], n_readouts, e, n_codes, readout_weights_f32)
    }

    /// Evaluate packed Locate sequence `[batch.n_tokens(), n_embd]` with `adapter` LoRA enabled
    /// and return `[gather_positions.len() * n_embd]` F32 post-`output_norm` hidden states.
    pub fn eval_locate_hidden(
        &mut self,
        gpu: &Gpu,
        adapter: &mut LocateAdapterGpu,
        embeds_f32: &[f32],
        batch: &PackedPplxBatch,
        gather_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let e = self.cfg.qwen35.n_embd as usize;
        let n_tok = batch.n_tokens();
        let n_gather = gather_positions.len();
        if n_tok == 0 || n_gather == 0 {
            return Ok(Vec::new());
        }
        if n_tok > self.max_ctx {
            bail!("pplx-decider locate sequence length {n_tok} exceeds --ctx {}", self.max_ctx);
        }
        if self.use_b256 {
            bail!("locate adapter requires the F16 path; restart with LUNATIC_DECIDER_B256=0");
        }
        ensure!(embeds_f32.len() == n_tok * e, "embeds_f32 len mismatch");
        ensure!(
            batch.attn_segments.len() <= MAX_SEGS && batch.gdn_seg_starts.len() <= MAX_SEGS,
            "too many segments for PplxDeciderGpu (max {MAX_SEGS})"
        );
        ensure!(
            adapter.layers.len() == self.layers.len(),
            "locate adapter layer count {} != trunk {}",
            adapter.layers.len(),
            self.layers.len()
        );

        // On M5+ NAX (`use_nax_summary`), pad short Locate prompts (< 512 tok) to the next 64-token
        // bucket via an isolated dummy segment (invisible to both context and real questions ->
        // 0.000000 exact) so variable-length HTTP requests hit cached RecordedCmds & N>=128 INT8 NAX.
        let bucket_n = if self.use_nax_summary
            && n_tok < 512
            && n_tok % 64 != 0
            && n_tok.next_multiple_of(64) <= self.max_ctx
            && batch.attn_segments.len() + 1 <= MAX_SEGS
            && batch.gdn_seg_starts.len() + 1 <= MAX_SEGS
        {
            n_tok.next_multiple_of(64)
        } else {
            n_tok
        };
        let has_pad = bucket_n > n_tok;

        self.ensure_workspace(gpu, bucket_n, n_gather)?;
        let q = &self.cfg.qwen35;
        let ws = self.ws.as_mut().unwrap();
        adapter.ensure_ws(
            gpu,
            self.ws_gen,
            bucket_n,
            ws,
            &self.layers,
            &self.keep[self.i_dummy],
            &self.keep[self.i_tab],
        )?;
        let lws = adapter.ws.as_mut().unwrap();

        if has_pad {
            let mut pad_emb = vec![0.0f32; bucket_n * e];
            pad_emb[..embeds_f32.len()].copy_from_slice(embeds_f32);
            gpu.write_buf(&ws.bufs[ws.i_h], bytemuck::cast_slice(&pad_emb))?;
        } else {
            gpu.write_buf(&ws.bufs[ws.i_h], bytemuck::cast_slice(embeds_f32))?;
        }
        let mut mrope_flat: Vec<u32> = Vec::with_capacity(bucket_n * 3);
        for p in &batch.mrope_pos {
            mrope_flat.extend_from_slice(p);
        }
        if has_pad {
            mrope_flat.resize(bucket_n * 3, 0);
        }
        gpu.write_buf(&ws.bufs[ws.i_mrope_pos], bytemuck::cast_slice(&mrope_flat))?;

        let mut attn_segs = batch.attn_segments.clone();
        if has_pad {
            attn_segs.push(DecisionSegment::new(
                n_tok as u32,
                bucket_n as u32,
                n_tok as u32,
                bucket_n as u32,
                0,
                0,
            ));
        }
        gpu.write_buf(&ws.bufs[ws.i_seg_table], bytemuck::cast_slice(&attn_segs))?;
        gpu.write_buf(&ws.bufs[ws.i_readout_pos], bytemuck::cast_slice(gather_positions))?;

        let n_gdn_segs = (batch.gdn_seg_starts.len() + usize::from(has_pad)) as u32;
        if batch.isolated && batch.gdn_ctx_len > 0 {
            let fr_ctx: [u32; 8] = [0, 0, 1, batch.gdn_ctx_len as u32, 0, 0, 0, 0];
            gpu.write_buf(&ws.bufs[ws.i_fr_ctx], bytemuck::cast_slice(&fr_ctx))?;
        }
        let mut fr_seg = vec![0u32; 8 + (n_gdn_segs as usize) * 4];
        fr_seg[0] = 0;
        fr_seg[1] = 0;
        fr_seg[2] = 1;
        fr_seg[3] = 0x4000_0000u32 | (bucket_n as u32);
        fr_seg[5] = n_gdn_segs;
        fr_seg[6] = 8;
        fr_seg[7] = 0;
        let mut max_gdn_seg = 0u32;
        let mut cum_g4 = 0u32;
        for i in 0..batch.gdn_seg_starts.len() {
            let s = batch.gdn_seg_starts[i];
            let end = if i + 1 < batch.gdn_seg_starts.len() { batch.gdn_seg_starts[i + 1] } else { n_tok };
            let slen = (end - s) as u32;
            max_gdn_seg = max_gdn_seg.max(slen);
            fr_seg[8 + i * 4] = s as u32;
            fr_seg[8 + i * 4 + 1] = slen;
            fr_seg[8 + i * 4 + 3] = cum_g4;
            cum_g4 += slen.div_ceil(4);
        }
        if has_pad {
            let idx = batch.gdn_seg_starts.len();
            let slen = (bucket_n - n_tok) as u32;
            max_gdn_seg = max_gdn_seg.max(slen);
            fr_seg[8 + idx * 4] = n_tok as u32;
            fr_seg[8 + idx * 4 + 1] = slen;
            fr_seg[8 + idx * 4 + 3] = cum_g4;
        }
        gpu.write_buf(&ws.bufs[ws.i_fr_seg], bytemuck::cast_slice(&fr_seg))?;

        let max_seg_q = attn_segs
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start))
            .max()
            .unwrap_or(1);

        let br = attn_br_for_hd(q.head_dim);
        let rec_key = LocateRecKey {
            n_tok: bucket_n,
            n_gather,
            isolated: batch.isolated,
            gdn_ctx_blks: if batch.gdn_ctx_len > 0 { (batch.gdn_ctx_len as u32).div_ceil(GDN_NAX_BLOCK as u32) } else { 0 },
            n_gdn_segs,
            max_gdn_seg_blks: max_gdn_seg.div_ceil(GDN_NAX_BLOCK as u32),
            n_attn_segs: attn_segs.len() as u32,
            max_seg_q_tiles: max_seg_q.div_ceil(br),
        };
        let can_record = cfg!(target_os = "macos");
        if can_record {
            if let Some(pos) = lws.rec_cache.iter().position(|(k, _)| *k == rec_key) {
                let entry = lws.rec_cache.remove(pos);
                gpu.submit_recorded(&entry.1)?;
                lws.rec_cache.push(entry);
                let mut h_raw = vec![0u8; n_gather * e * 4];
                gpu.read_buf(&ws.bufs[ws.i_out_f32], &mut h_raw)?;
                return Ok(bytemuck::cast_slice(&h_raw).to_vec());
            }
        }

        let n32 = bucket_n as u32;
        let e32 = e as u32;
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
        let state_bytes = (nv as u64) * (ds as u64) * (ds as u64) * 4;
        let conv_bytes = 3 * (cd as u64) * 4;
        let rpad = adapter.rank_pad;

        enum LStep {
            WsPipe(usize, Vec<u8>, u32, u32, u32, bool),
            LocPipe(usize, Vec<u8>, u32, u32, u32, bool),
            FillZero(usize, u64, bool),
        }
        let mut steps: Vec<LStep> = Vec::with_capacity(self.layers.len() * 28 + 8);
        let push_mm = |steps: &mut Vec<LStep>, p: MmPipes, m: u32, n_eff: u32, k: u32, bar: bool| {
            if let Some(i8) = p.int8 {
                if n_eff as usize >= PF_INT8_MIN_N {
                    let grp_sz = if i8.kgrp == 0 { k } else { i8.kgrp };
                    let n_grp = k / grp_sz;
                    let pc = PcQ4PfInt8 { m, n: n_eff, k, pad: 0 };
                    let pc_b = bytemuck::bytes_of(&pc).to_vec();
                    // Wait for prior matmul before overwriting shared tmp_wi8/x_i8 scratch.
                    let mut next_bar = bar || i8.pi_repack.is_some() || i8.pi_quant_x.is_some();
                    if let Some(prep) = i8.pi_repack {
                        steps.push(LStep::WsPipe(prep, pc_b.clone(), (m * n_grp).div_ceil(4), 1, 1, next_bar));
                        next_bar = false;
                    }
                    if let Some(pqx) = i8.pi_quant_x {
                        steps.push(LStep::WsPipe(pqx, pc_b.clone(), (n_eff * n_grp).div_ceil(4), 1, 1, next_bar));
                    }
                    let matmul_bar = i8.pi_repack.is_some() || i8.pi_quant_x.is_some() || bar;
                    steps.push(LStep::WsPipe(i8.pi_matmul, pc_b, m.div_ceil(i8.tn), n_eff.div_ceil(64), 1, matmul_bar));
                    return;
                }
            }
            let (pi, bm, bn) = if n_eff <= 8 {
                p.pi_n8.unwrap_or((p.pi_sm, p.bm_sm, p.bn_sm))
            } else if n_eff <= 16 {
                p.pi_n16.unwrap_or((p.pi_sm, p.bm_sm, p.bn_sm))
            } else if n_eff > 512 {
                (p.pi_lg, p.bm_lg, p.bn_lg)
            } else {
                (p.pi_sm, p.bm_sm, p.bn_sm)
            };
            let pc = PcQ4Mm { m, n: n_eff, k, split_k: 1, hc: 1 };
            let (gx, gy) = if p.swap { (n_eff.div_ceil(bn), m.div_ceil(bm)) } else { (m.div_ceil(bm), n_eff.div_ceil(bn)) };
            steps.push(LStep::WsPipe(pi, bytemuck::bytes_of(&pc).to_vec(), gx, gy, 1, bar));
        };
        let push_lora_a = |steps: &mut Vec<LStep>, ap: LoraAPipes, m: u32, k: u32, bar: bool| {
            let (pi, bm, bn) = if n32 <= 8 {
                ap.pi_n8.unwrap_or((ap.pi, ap.bm, ap.bn))
            } else if n32 <= 16 {
                ap.pi_n16.unwrap_or((ap.pi, ap.bm, ap.bn))
            } else {
                (ap.pi, ap.bm, ap.bn)
            };
            let pc = PcQ4Mm { m, n: n32, k, split_k: 1, hc: 1 };
            steps.push(LStep::LocPipe(pi, bytemuck::bytes_of(&pc).to_vec(), m.div_ceil(bm), n32.div_ceil(bn), 1, bar));
        };
        let push_lora_b = |steps: &mut Vec<LStep>,
                           bp: LoraBPipes,
                           out_dim: u32,
                           x_stride: u32,
                           x_col_off: u32,
                           y_stride: u32,
                           y_col_off: u32,
                           bar: bool| {
            let pc = PcLoraBAdd {
                m: out_dim,
                n: n32,
                k: rpad,
                x_stride,
                x_col_off,
                y_stride,
                y_col_off,
                pad: 0,
            };
            steps.push(LStep::LocPipe(
                bp.pi,
                bytemuck::bytes_of(&pc).to_vec(),
                out_dim.div_ceil(bp.bm),
                n32.div_ceil(bp.bn),
                1,
                bar,
            ));
        };

        let p_norm_first = nd_op_push(ND_OP_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_res_norm = nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, e32, 0, 0, 0, 0, eps, 0.0);
        let p_swiglu_push = nd_op_push(ND_OP_SWIGLU_F16, n_ff, 0, 0, 0, 0, 0.0, 0.0);

        for (il, (lp, loc_lp)) in ws.layers.iter().zip(lws.layers.iter()).enumerate() {
            let an_push = if il == 0 { p_norm_first.clone() } else { p_res_norm.clone() };
            match (lp, loc_lp) {
                (
                    LayerPipes::Gdn {
                        p_an, p_qkv, p_z, p_ba, conv_nax, p_conv_ctx, p_conv_seg, p_gb, gdn_scan, p_ng, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d,
                    },
                    LocateLayerPipes::Gdn { a_in, b_qkv, b_z, b_b, b_a, a_out, b_out, a_gu, b_ff_g, b_ff_u, a_down, b_ff_d },
                ) => {
                    steps.push(LStep::WsPipe(*p_an, an_push, 1, n32, 1, il > 0));
                    let fused_qz = p_z.is_none();
                    let qkv_stride = if fused_qz { cd + vd } else { cd };
                    // Wave 1 (concurrent): base projections + stacked A_in (`[4*rpad, e]`)
                    push_mm(&mut steps, *p_qkv, qkv_stride, n32, e32, true);
                    if let Some(pz) = p_z {
                        push_mm(&mut steps, *pz, vd, n32, e32, false);
                    }
                    push_mm(&mut steps, *p_ba, 2 * nv, n32, e32, false);
                    push_lora_a(&mut steps, *a_in, 4 * rpad, e32, false);
                    // Wave 2 (concurrent): fused B_add into disjoint output slices
                    push_lora_b(&mut steps, *b_qkv, cd, 4 * rpad, 0, qkv_stride, 0, true);
                    if fused_qz {
                        push_lora_b(&mut steps, *b_z, vd, 4 * rpad, rpad, qkv_stride, cd, false);
                    } else {
                        push_lora_b(&mut steps, *b_z, vd, 4 * rpad, rpad, vd, 0, false);
                    }
                    push_lora_b(&mut steps, *b_b, nv, 4 * rpad, 2 * rpad, 2 * nv, 0, false);
                    push_lora_b(&mut steps, *b_a, nv, 4 * rpad, 3 * rpad, 2 * nv, nv, false);

                    steps.push(LStep::FillZero(ws.i_gdn_conv, conv_bytes, true));
                    steps.push(LStep::FillZero(ws.i_gdn_state, state_bytes, false));

                    let conv_gx = if *conv_nax { cd.div_ceil(PF_CONV_NAX_CHANNELS) } else { cd.div_ceil(256) };
                    if batch.isolated && batch.gdn_ctx_len > 0 {
                        let gy = if *conv_nax { (batch.gdn_ctx_len as u32).div_ceil(PF_CONV_NAX_TOKENS) } else { 1 };
                        steps.push(LStep::WsPipe(
                            *p_conv_ctx,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, 0, 0.0, 0.0),
                            conv_gx, gy, 1, true,
                        ));
                    }
                    if n_gdn_segs > 0 {
                        let gy = if *conv_nax { max_gdn_seg.div_ceil(PF_CONV_NAX_TOKENS) } else { 1 };
                        steps.push(LStep::WsPipe(
                            *p_conv_seg,
                            q4_op_push(PF_OP_GDN_CONV_SILU, cd, 0, qkv_stride, 3 * cd, 0, 0.0, 0.0),
                            conv_gx, gy, n_gdn_segs, true,
                        ));
                    }

                    steps.push(LStep::WsPipe(
                        *p_gb,
                        q4_op_push(Q4_OP_GDN_QK_NORM_GB, 0, ds, nv, cd, 0, eps, 0.0),
                        1, n32, 1, true,
                    ));

                    match *gdn_scan {
                        GdnScanPipes::Chunk { p_ctx, p_seg } => {
                            if batch.isolated && batch.gdn_ctx_len > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                steps.push(LStep::WsPipe(p_ctx, bytemuck::bytes_of(&pc).to_vec(), nv, Q4_GDN_CHUNK_GY, 1, true));
                            }
                            if n_gdn_segs > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                steps.push(LStep::WsPipe(p_seg, bytemuck::bytes_of(&pc).to_vec(), nv, Q4_GDN_CHUNK_GY, n_gdn_segs, true));
                            }
                        }
                        GdnScanPipes::Nax { p_solve_ctx, p_scan_ctx, p_solve_seg, p_scan_seg } => {
                            if batch.isolated && batch.gdn_ctx_len > 0 {
                                let cn = batch.gdn_ctx_len as u32;
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                let pc_b = bytemuck::bytes_of(&pc).to_vec();
                                steps.push(LStep::WsPipe(p_solve_ctx, pc_b.clone(), nk, cn.div_ceil(GDN_NAX_BLOCK as u32), 1, true));
                                steps.push(LStep::WsPipe(p_scan_ctx, pc_b, nv, Q4_GDN_CHUNK_GY, 1, true));
                            }
                            if n_gdn_segs > 0 {
                                let pc = PcQ4GdnChunk { block: 0, n_v_heads: nv, n_k_heads: nk, conv_dim: cd, snap_stride: 0, n_tokens: 0 };
                                let pc_b = bytemuck::bytes_of(&pc).to_vec();
                                steps.push(LStep::WsPipe(p_solve_seg, pc_b.clone(), nk, max_gdn_seg.div_ceil(GDN_NAX_BLOCK as u32), n_gdn_segs, true));
                                steps.push(LStep::WsPipe(p_scan_seg, pc_b, nv, Q4_GDN_CHUNK_GY, n_gdn_segs, true));
                            }
                        }
                    }

                    let (z_off, z_stride) = if fused_qz { (cd, cd + vd) } else { (0, vd) };
                    steps.push(LStep::WsPipe(
                        *p_ng,
                        q4_op_push(PF_OP_GDN_NORM_GATE_F16, ds, nv, z_off, z_stride, 1, eps, 0.0),
                        nv, n32, 1, true,
                    ));
                    // Output projection + LoRA (concurrent wave 1 -> fused B_add)
                    push_mm(&mut steps, *p_out, e32, n32, vd, true);
                    push_lora_a(&mut steps, *a_out, rpad, vd, false);
                    push_lora_b(&mut steps, *b_out, e32, rpad, 0, e32, 0, true);

                    // FFN gate+up + stacked A_gu (concurrent wave 1 -> concurrent B_add wave 2)
                    steps.push(LStep::WsPipe(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                    push_mm(&mut steps, *p_ff_g, n_ff, n32, e32, true);
                    push_mm(&mut steps, *p_ff_u, n_ff, n32, e32, false);
                    push_lora_a(&mut steps, *a_gu, 2 * rpad, e32, false);
                    push_lora_b(&mut steps, *b_ff_g, n_ff, 2 * rpad, 0, n_ff, 0, true);
                    push_lora_b(&mut steps, *b_ff_u, n_ff, 2 * rpad, rpad, n_ff, 0, false);

                    steps.push(LStep::WsPipe(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                    push_mm(&mut steps, *p_ff_d, e32, n32, n_ff, true);
                    push_lora_a(&mut steps, *a_down, rpad, n_ff, false);
                    push_lora_b(&mut steps, *b_ff_d, e32, rpad, 0, e32, 0, true);
                }
                (
                    LayerPipes::Attn {
                        p_an, p_q, p_k, p_v, p_q_prep, p_kv_prep, p_attn, p_agate, p_out,
                        p_pn, p_ff_g, p_ff_u, p_ff_d, ..
                    },
                    LocateLayerPipes::Attn { a_in, b_q, b_k, b_v, a_out, b_o, a_gu, b_ff_g, b_ff_u, a_down, b_ff_d },
                ) => {
                    steps.push(LStep::WsPipe(*p_an, an_push, 1, n32, 1, il > 0));
                    // Wave 1 (concurrent): base Q/K/V + stacked A_qkv (`[3*rpad, e]`)
                    push_mm(&mut steps, *p_q, 2 * nh * hd, n32, e32, true);
                    push_mm(&mut steps, *p_k, nkv * hd, n32, e32, false);
                    push_mm(&mut steps, *p_v, nkv * hd, n32, e32, false);
                    push_lora_a(&mut steps, *a_in, 3 * rpad, e32, false);
                    // Wave 2 (concurrent): fused B_add into disjoint i_a0 / i_s0 / i_s1
                    push_lora_b(&mut steps, *b_q, 2 * nh * hd, 3 * rpad, 0, 2 * nh * hd, 0, true);
                    push_lora_b(&mut steps, *b_k, nkv * hd, 3 * rpad, rpad, nkv * hd, 0, false);
                    push_lora_b(&mut steps, *b_v, nkv * hd, 3 * rpad, 2 * rpad, nkv * hd, 0, false);

                    steps.push(LStep::WsPipe(
                        *p_q_prep,
                        nd_op_push(ND_OP_Q35_Q_NORM_MROPE_F16, nh, hd, q.rope_dims, packed_sec, n32, eps, q.rope_base),
                        nh, n32, 1, true,
                    ));
                    steps.push(LStep::WsPipe(
                        *p_kv_prep,
                        nd_op_push(ND_OP_Q35_KV_NORM_MROPE_F16, nkv, hd, q.rope_dims, packed_sec, n32, eps, q.rope_base),
                        nkv, n32, 1, false,
                    ));

                    let pc_attn = PcNdAttn {
                        n_head: nh,
                        n_kv: nkv,
                        n_segs: attn_segs.len() as u32,
                        pad: 0,
                        scale: attn_scale,
                    };
                    steps.push(LStep::WsPipe(
                        *p_attn,
                        bytemuck::bytes_of(&pc_attn).to_vec(),
                        max_seg_q.div_ceil(br), nh, attn_segs.len() as u32, true,
                    ));

                    let total_pairs = n32 * nh * (hd / 2);
                    steps.push(LStep::WsPipe(
                        *p_agate,
                        nd_op_push(ND_OP_Q35_ATTN_GATE_F16, total_pairs, 0, 0, 0, 0, 0.0, 0.0),
                        total_pairs.div_ceil(256), 1, 1, true,
                    ));
                    push_mm(&mut steps, *p_out, e32, n32, nh * hd, true);
                    push_lora_a(&mut steps, *a_out, rpad, nh * hd, false);
                    push_lora_b(&mut steps, *b_o, e32, rpad, 0, e32, 0, true);

                    steps.push(LStep::WsPipe(*p_pn, p_res_norm.clone(), 1, n32, 1, true));
                    push_mm(&mut steps, *p_ff_g, n_ff, n32, e32, true);
                    push_mm(&mut steps, *p_ff_u, n_ff, n32, e32, false);
                    push_lora_a(&mut steps, *a_gu, 2 * rpad, e32, false);
                    push_lora_b(&mut steps, *b_ff_g, n_ff, 2 * rpad, 0, n_ff, 0, true);
                    push_lora_b(&mut steps, *b_ff_u, n_ff, 2 * rpad, rpad, n_ff, 0, false);
                    steps.push(LStep::WsPipe(ws.p_swiglu, p_swiglu_push.clone(), (n_ff / 2).div_ceil(256), n32, 1, true));
                    push_mm(&mut steps, *p_ff_d, e32, n32, n_ff, true);
                    push_lora_a(&mut steps, *a_down, rpad, n_ff, false);
                    push_lora_b(&mut steps, *b_ff_d, e32, rpad, 0, e32, 0, true);
                }
                _ => bail!("locate adapter layer {il} mixer type mismatch with trunk"),
            }
        }

        steps.push(LStep::WsPipe(ws.p_final_add, p_res_norm, 1, n32, 1, true));
        steps.push(LStep::WsPipe(
            ws.p_gather_norm,
            nd_op_push(ND_OP_GATHER_NORM_F16, e32, 0, 0, 0, 0, eps, 0.0),
            1, n_gather as u32, 1, true,
        ));

        let items: Vec<Item> = steps
            .iter()
            .map(|st| match st {
                LStep::WsPipe(pi, push, gx, gy, gz, bar) => {
                    Item::Dispatch3(&ws.pipes[*pi], push, *gx, *gy, *gz, *bar)
                }
                LStep::LocPipe(pi, push, gx, gy, gz, bar) => {
                    Item::Dispatch3(&lws.pipes[*pi], push, *gx, *gy, *gz, *bar)
                }
                LStep::FillZero(bi, sz, bar) => Item::Fill(&ws.bufs[*bi], 0, *sz, 0, *bar),
            })
            .collect();

        if can_record {
            let cmd = gpu.record_items(&items)?;
            gpu.submit_recorded(&cmd)?;
            if lws.rec_cache.len() >= LOCATE_REC_CACHE_CAP {
                lws.rec_cache.remove(0);
            }
            lws.rec_cache.push((rec_key, cmd));
        } else {
            // Split into watchdog-sized submissions (amdgpu 2 s / Intel Xe 5 s timeouts).
            let batch = (32 * 1024 / bucket_n.max(1)).clamp(16, 128);
            gpu.submit_chain(&gpu.record_chain(&items, batch)?)?;
        }

        let mut h_raw = vec![0u8; n_gather * e * 4];
        gpu.read_buf(&ws.bufs[ws.i_out_f32], &mut h_raw)?;
        let out: Vec<f32> = bytemuck::cast_slice(&h_raw).to_vec();
        Ok(out)
    }

    fn read_and_project_readouts(
        gpu: &Gpu,
        out_f32_buf: &Buf,
        n_readouts: usize,
        e: usize,
        n_codes: usize,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let mut h_raw = vec![0u8; n_readouts * e * 4];
        gpu.read_buf(out_f32_buf, &mut h_raw)?;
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

const LOCATE_REC_CACHE_CAP: usize = 8;

#[derive(Clone, PartialEq, Eq)]
struct LocateRecKey {
    n_tok: usize,
    n_gather: usize,
    isolated: bool,
    gdn_ctx_blks: u32,
    n_gdn_segs: u32,
    max_gdn_seg_blks: u32,
    n_attn_segs: u32,
    max_seg_q_tiles: u32,
}

#[derive(Clone, Copy)]
struct LoraABuf {
    idx: usize,
    rows: u32,
    k: u32,
}

enum LocateLayerBufs {
    Gdn {
        a_in: LoraABuf,   // stacked [A_qkv; A_z; A_b; A_a] ([4*rpad, e])
        ib_qkv: usize,
        ib_z: usize,
        ib_b: usize,
        ib_a: usize,
        a_out: LoraABuf,  // A_out ([rpad, vd])
        ib_out: usize,
        a_gu: LoraABuf,   // stacked [A_gate; A_up] ([2*rpad, e])
        ib_ff_g: usize,
        ib_ff_u: usize,
        a_down: LoraABuf, // A_down ([rpad, n_ff])
        ib_ff_d: usize,
    },
    Attn {
        a_in: LoraABuf,   // stacked [A_q; A_k; A_v] ([3*rpad, e])
        ib_q: usize,
        ib_k: usize,
        ib_v: usize,
        a_out: LoraABuf,  // A_o ([rpad, nh*hd])
        ib_o: usize,
        a_gu: LoraABuf,   // stacked [A_gate; A_up] ([2*rpad, e])
        ib_ff_g: usize,
        ib_ff_u: usize,
        a_down: LoraABuf, // A_down ([rpad, n_ff])
        ib_ff_d: usize,
    },
}

#[derive(Clone, Copy)]
struct LoraAPipes {
    pi_n8: Option<(usize, u32, u32)>,
    pi_n16: Option<(usize, u32, u32)>,
    pi: usize,
    bm: u32,
    bn: u32,
}

#[derive(Clone, Copy)]
struct LoraBPipes {
    pi: usize,
    bm: u32,
    bn: u32,
}

enum LocateLayerPipes {
    Gdn {
        a_in: LoraAPipes,
        b_qkv: LoraBPipes,
        b_z: LoraBPipes,
        b_b: LoraBPipes,
        b_a: LoraBPipes,
        a_out: LoraAPipes,
        b_out: LoraBPipes,
        a_gu: LoraAPipes,
        b_ff_g: LoraBPipes,
        b_ff_u: LoraBPipes,
        a_down: LoraAPipes,
        b_ff_d: LoraBPipes,
    },
    Attn {
        a_in: LoraAPipes,
        b_q: LoraBPipes,
        b_k: LoraBPipes,
        b_v: LoraBPipes,
        a_out: LoraAPipes,
        b_o: LoraBPipes,
        a_gu: LoraAPipes,
        b_ff_g: LoraBPipes,
        b_ff_u: LoraBPipes,
        a_down: LoraAPipes,
        b_ff_d: LoraBPipes,
    },
}

struct LocateWs {
    ws_gen: u64,
    cap_n: usize,
    _tmp_f16: Buf,
    pipes: Vec<Pipe>,
    layers: Vec<LocateLayerPipes>,
    rec_cache: Vec<(LocateRecKey, RecordedCmd)>,
}

/// Lazily loaded GPU Locate LoRA adapter (`locate-span/`): stacked F16 `lora_a` weights +
/// pre-scaled F16 `lora_b` weights (for fused `pplx_lora_b_add` accumulate) +
/// `language_model.embed_tokens.locate` marker vector + CPU `SpanHead` v3.
pub struct LocateAdapterGpu {
    pub cfg: LocateConfig,
    pub head: SpanHead,
    pub marker_embed_f32: Vec<f32>,
    rank_pad: u32,
    bufs: Vec<Buf>,
    layers: Vec<LocateLayerBufs>,
    ws: Option<LocateWs>,
}

impl LocateAdapterGpu {
    pub fn load(dir: &std::path::Path, trunk_cfg: &PplxDeciderConfig, gpu: &Gpu) -> Result<Self> {
        let cfg = LocateConfig::from_dir(dir)?;
        let q = &trunk_cfg.qwen35;
        let e = q.n_embd as usize;
        let n_ff = match q.ffn {
            Qwen35Ffn::Dense { n_ff } => n_ff as usize,
            _ => bail!("pplx-decider-v4 locate requires dense FFN"),
        };
        let ds = q.d_state as usize;
        let nk = q.n_group as usize;
        let nv = q.dt_rank as usize;
        let kd = q.key_dim() as usize;
        let vd = q.d_inner as usize;
        let cd = q.conv_dim() as usize;
        let nh = q.head_count as usize;
        let nkv = q.head_count_kv as usize;
        let hd = q.head_dim as usize;

        let head = SpanHead::from_safetensors(&dir.join("head.safetensors"), e, cfg.width, cfg.max_span)?;
        let st = Safetensors::open_file(&dir.join("adapter.safetensors"))?;
        let (ms, marker_embed_f32) = read_st_f32(&st, "language_model.embed_tokens.locate")?;
        ensure!(ms == [e], "embed_tokens.locate shape {ms:?} != [{e}]");

        let rank = cfg.rank;
        let rank_pad = rank.next_multiple_of(32);
        let scale = cfg.scale();

        let v_head_map: Vec<usize> = (0..nv).map(|hv| gdn_hf_from_gguf(hv, nk, nv)).collect();
        let qkv_row_map: Vec<usize> = (0..2 * kd)
            .chain(v_head_map.iter().flat_map(|&src_hv| (0..ds).map(move |j| 2 * kd + src_hv * ds + j)))
            .collect();
        let z_row_map: Vec<usize> = v_head_map
            .iter()
            .flat_map(|&src_hv| (0..ds).map(move |j| src_hv * ds + j))
            .collect();

        let mut bufs: Vec<Buf> = Vec::new();
        let upload_f16 = |bufs: &mut Vec<Buf>, vals: &[f32]| -> Result<usize> {
            let bits: Vec<u16> = vals.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let raw: &[u8] = bytemuck::cast_slice(&bits);
            let idx = alloc_bytes(bufs, gpu, raw.len() as u64)?;
            gpu.write_buf(&bufs[idx], raw)?;
            Ok(idx)
        };
        let read_a_padded = |base: &str, in_dim: usize, a_col_block_map: Option<&[usize]>| -> Result<Vec<f32>> {
            let (as_, mut la) = read_st_f32(&st, &format!("language_model.{base}.lora_a"))?;
            ensure!(as_ == [rank, in_dim], "{base}.lora_a shape {as_:?} != [{rank}, {in_dim}]");
            if let Some(cmap) = a_col_block_map {
                la = permute_col_blocks_f32(&la, rank, nv, ds, cmap);
            }
            if rank_pad > rank {
                let mut p = vec![0.0f32; rank_pad * in_dim];
                p[..rank * in_dim].copy_from_slice(&la);
                Ok(p)
            } else {
                Ok(la)
            }
        };
        let load_b_scaled = |bufs: &mut Vec<Buf>, base: &str, out_dim: usize, b_row_map: Option<&[usize]>| -> Result<usize> {
            let (bs_, mut lb) = read_st_f32(&st, &format!("language_model.{base}.lora_b"))?;
            ensure!(bs_ == [out_dim, rank], "{base}.lora_b shape {bs_:?} != [{out_dim}, {rank}]");
            if let Some(rmap) = b_row_map {
                lb = permute_rows_f32(&lb, rank, rmap);
            }
            if scale != 1.0 {
                for v in &mut lb {
                    *v *= scale;
                }
            }
            let lb_pad = if rank_pad > rank {
                let mut p = vec![0.0f32; out_dim * rank_pad];
                for r in 0..out_dim {
                    p[r * rank_pad..r * rank_pad + rank].copy_from_slice(&lb[r * rank..(r + 1) * rank]);
                }
                p
            } else {
                lb
            };
            upload_f16(bufs, &lb_pad)
        };

        let mut layers = Vec::with_capacity(q.n_layer() as usize);
        for il in 0..q.n_layer() as usize {
            // Stack FFN gate + up lora_a into [2*rank_pad, e]
            let mut a_gu_v = read_a_padded(&format!("layers.{il}.mlp.gate_proj"), e, None)?;
            a_gu_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.mlp.up_proj"), e, None)?);
            let a_gu = LoraABuf { idx: upload_f16(&mut bufs, &a_gu_v)?, rows: (2 * rank_pad) as u32, k: e as u32 };
            let ib_ff_g = load_b_scaled(&mut bufs, &format!("layers.{il}.mlp.gate_proj"), n_ff, None)?;
            let ib_ff_u = load_b_scaled(&mut bufs, &format!("layers.{il}.mlp.up_proj"), n_ff, None)?;
            let a_down_v = read_a_padded(&format!("layers.{il}.mlp.down_proj"), n_ff, None)?;
            let a_down = LoraABuf { idx: upload_f16(&mut bufs, &a_down_v)?, rows: rank_pad as u32, k: n_ff as u32 };
            let ib_ff_d = load_b_scaled(&mut bufs, &format!("layers.{il}.mlp.down_proj"), e, None)?;

            if q.is_recr[il] {
                // Stack GDN qkv + z + b + a lora_a into [4*rank_pad, e]
                let mut a_in_v = read_a_padded(&format!("layers.{il}.linear_attn.in_proj_qkv"), e, None)?;
                a_in_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.linear_attn.in_proj_z"), e, None)?);
                a_in_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.linear_attn.in_proj_b"), e, None)?);
                a_in_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.linear_attn.in_proj_a"), e, None)?);
                let a_in = LoraABuf { idx: upload_f16(&mut bufs, &a_in_v)?, rows: (4 * rank_pad) as u32, k: e as u32 };
                let ib_qkv = load_b_scaled(&mut bufs, &format!("layers.{il}.linear_attn.in_proj_qkv"), cd, Some(&qkv_row_map))?;
                let ib_z = load_b_scaled(&mut bufs, &format!("layers.{il}.linear_attn.in_proj_z"), vd, Some(&z_row_map))?;
                let ib_b = load_b_scaled(&mut bufs, &format!("layers.{il}.linear_attn.in_proj_b"), nv, Some(&v_head_map))?;
                let ib_a = load_b_scaled(&mut bufs, &format!("layers.{il}.linear_attn.in_proj_a"), nv, Some(&v_head_map))?;
                let a_out_v = read_a_padded(&format!("layers.{il}.linear_attn.out_proj"), vd, Some(&v_head_map))?;
                let a_out = LoraABuf { idx: upload_f16(&mut bufs, &a_out_v)?, rows: rank_pad as u32, k: vd as u32 };
                let ib_out = load_b_scaled(&mut bufs, &format!("layers.{il}.linear_attn.out_proj"), e, None)?;
                layers.push(LocateLayerBufs::Gdn {
                    a_in, ib_qkv, ib_z, ib_b, ib_a, a_out, ib_out, a_gu, ib_ff_g, ib_ff_u, a_down, ib_ff_d,
                });
            } else {
                // Stack Attn q + k + v lora_a into [3*rank_pad, e]
                let mut a_in_v = read_a_padded(&format!("layers.{il}.self_attn.q_proj"), e, None)?;
                a_in_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.self_attn.k_proj"), e, None)?);
                a_in_v.extend_from_slice(&read_a_padded(&format!("layers.{il}.self_attn.v_proj"), e, None)?);
                let a_in = LoraABuf { idx: upload_f16(&mut bufs, &a_in_v)?, rows: (3 * rank_pad) as u32, k: e as u32 };
                let ib_q = load_b_scaled(&mut bufs, &format!("layers.{il}.self_attn.q_proj"), 2 * nh * hd, None)?;
                let ib_k = load_b_scaled(&mut bufs, &format!("layers.{il}.self_attn.k_proj"), nkv * hd, None)?;
                let ib_v = load_b_scaled(&mut bufs, &format!("layers.{il}.self_attn.v_proj"), nkv * hd, None)?;
                let a_out_v = read_a_padded(&format!("layers.{il}.self_attn.o_proj"), nh * hd, None)?;
                let a_out = LoraABuf { idx: upload_f16(&mut bufs, &a_out_v)?, rows: rank_pad as u32, k: (nh * hd) as u32 };
                let ib_o = load_b_scaled(&mut bufs, &format!("layers.{il}.self_attn.o_proj"), e, None)?;
                layers.push(LocateLayerBufs::Attn {
                    a_in, ib_q, ib_k, ib_v, a_out, ib_o, a_gu, ib_ff_g, ib_ff_u, a_down, ib_ff_d,
                });
            }
        }

        Ok(Self {
            cfg,
            head,
            marker_embed_f32,
            rank_pad: rank_pad as u32,
            bufs,
            layers,
            ws: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_ws(
        &mut self,
        gpu: &Gpu,
        ws_gen: u64,
        need_n: usize,
        ws: &Workspace,
        trunk_layers: &[LayerW],
        dummy: &Buf,
        tab: &Buf,
    ) -> Result<()> {
        let cap_n = need_n.max(64).next_multiple_of(64);
        if let Some(lws) = &self.ws {
            if lws.ws_gen == ws_gen && lws.cap_n >= cap_n {
                return Ok(());
            }
        }

        // Single packed F16 intermediate for stacked A projections (max 4 * rank_pad columns).
        let tmp_f16 = gpu.alloc((cap_n * (4 * self.rank_pad as usize) * 2).max(64) as u64)?;

        let fmt = canonical_mm_fmt(Canonical::F16);
        let mut pipes = Vec::new();
        let bufs = &self.bufs;

        let build_a = |pipes: &mut Vec<Pipe>, ab: LoraABuf, x_buf: &Buf| -> Result<LoraAPipes> {
            let w = &bufs[ab.idx];
            let (pi_n8, pi_n16) = if cfg!(target_os = "macos") {
                let p8 = pipe_q4_mm_acc(gpu, fmt, true, 1, 32, 8, false, w, dummy, x_buf, &tmp_f16, tab, dummy)?;
                pipes.push(p8);
                let i8 = pipes.len() - 1;
                let p16 = pipe_q4_mm_acc(gpu, fmt, true, 1, 32, 16, false, w, dummy, x_buf, &tmp_f16, tab, dummy)?;
                pipes.push(p16);
                (Some((i8, 32, 8)), Some((pipes.len() - 1, 32, 16)))
            } else {
                (None, None)
            };
            if mm_prefill_nax_supported(gpu, Canonical::F16, 1, ab.rows, ab.k, 1) {
                let sgs = (ab.rows / 32).clamp(1, PREFILL_NAX_ROWS / 32);
                let p = pipe_q4_mm_prefill_nax_opt(gpu, Canonical::F16, 1, sgs, false, w, dummy, x_buf, &tmp_f16, tab, dummy)?;
                pipes.push(p);
                return Ok(LoraAPipes { pi_n8, pi_n16, pi: pipes.len() - 1, bm: sgs * 32, bn: PREFILL_NAX_TOKENS });
            }
            let p = pipe_q4_mm_acc(gpu, fmt, true, 1, 64, 64, false, w, dummy, x_buf, &tmp_f16, tab, dummy)?;
            pipes.push(p);
            Ok(LoraAPipes { pi_n8, pi_n16, pi: pipes.len() - 1, bm: 64, bn: 64 })
        };

        let build_b = |pipes: &mut Vec<Pipe>, ib: usize, out_f16: bool, y_buf: &Buf| -> Result<LoraBPipes> {
            let w = &bufs[ib];
            let (p, bm, bn) = pipe_pplx_lora_b_add(gpu, out_f16, 32, 32, w, &tmp_f16, y_buf)?;
            pipes.push(p);
            Ok(LoraBPipes { pi: pipes.len() - 1, bm, bn })
        };

        let mut layer_pipes = Vec::with_capacity(self.layers.len());
        for (lb, tw) in self.layers.iter().zip(trunk_layers.iter()) {
            match (lb, &tw.mixer) {
                (
                    LocateLayerBufs::Gdn { a_in, ib_qkv, ib_z, ib_b, ib_a, a_out, ib_out, a_gu, ib_ff_g, ib_ff_u, a_down, ib_ff_d },
                    MixerW::Gdn { w_gate, .. },
                ) => {
                    let z_buf = if w_gate.is_some() { &ws.bufs[ws.i_a3] } else { &ws.bufs[ws.i_a0] };
                    layer_pipes.push(LocateLayerPipes::Gdn {
                        a_in: build_a(&mut pipes, *a_in, &ws.bufs[ws.i_xn_f16])?,
                        b_qkv: build_b(&mut pipes, *ib_qkv, true, &ws.bufs[ws.i_a0])?,
                        b_z: build_b(&mut pipes, *ib_z, true, z_buf)?,
                        b_b: build_b(&mut pipes, *ib_b, false, &ws.bufs[ws.i_s0])?,
                        b_a: build_b(&mut pipes, *ib_a, false, &ws.bufs[ws.i_s0])?,
                        a_out: build_a(&mut pipes, *a_out, &ws.bufs[ws.i_a1])?,
                        b_out: build_b(&mut pipes, *ib_out, false, &ws.bufs[ws.i_sub])?,
                        a_gu: build_a(&mut pipes, *a_gu, &ws.bufs[ws.i_xn_f16])?,
                        b_ff_g: build_b(&mut pipes, *ib_ff_g, false, &ws.bufs[ws.i_a0])?,
                        b_ff_u: build_b(&mut pipes, *ib_ff_u, false, &ws.bufs[ws.i_a1])?,
                        a_down: build_a(&mut pipes, *a_down, &ws.bufs[ws.i_a2])?,
                        b_ff_d: build_b(&mut pipes, *ib_ff_d, false, &ws.bufs[ws.i_sub])?,
                    });
                }
                (
                    LocateLayerBufs::Attn { a_in, ib_q, ib_k, ib_v, a_out, ib_o, a_gu, ib_ff_g, ib_ff_u, a_down, ib_ff_d },
                    MixerW::Attn { .. },
                ) => {
                    layer_pipes.push(LocateLayerPipes::Attn {
                        a_in: build_a(&mut pipes, *a_in, &ws.bufs[ws.i_xn_f16])?,
                        b_q: build_b(&mut pipes, *ib_q, false, &ws.bufs[ws.i_a0])?,
                        b_k: build_b(&mut pipes, *ib_k, false, &ws.bufs[ws.i_s0])?,
                        b_v: build_b(&mut pipes, *ib_v, false, &ws.bufs[ws.i_s1])?,
                        a_out: build_a(&mut pipes, *a_out, &ws.bufs[ws.i_a1])?,
                        b_o: build_b(&mut pipes, *ib_o, false, &ws.bufs[ws.i_sub])?,
                        a_gu: build_a(&mut pipes, *a_gu, &ws.bufs[ws.i_xn_f16])?,
                        b_ff_g: build_b(&mut pipes, *ib_ff_g, false, &ws.bufs[ws.i_a0])?,
                        b_ff_u: build_b(&mut pipes, *ib_ff_u, false, &ws.bufs[ws.i_a1])?,
                        a_down: build_a(&mut pipes, *a_down, &ws.bufs[ws.i_a2])?,
                        b_ff_d: build_b(&mut pipes, *ib_ff_d, false, &ws.bufs[ws.i_sub])?,
                    });
                }
                _ => bail!("locate adapter mixer mismatch with trunk"),
            }
        }

        self.ws = Some(LocateWs {
            ws_gen,
            cap_n,
            _tmp_f16: tmp_f16,
            pipes,
            layers: layer_pipes,
            rec_cache: Vec::new(),
        });
        Ok(())
    }
}
