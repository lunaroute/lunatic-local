//! Unified Vulkan (Intel Xe2/Xe3 XMX and AMD RDNA Wave32) GPU engine for Qwen 3.5 & Qwen 3.6
//! (`qwen35` dense 0.8B–27B and `qwen35moe` MoE 35B-A3B / 122B-A10B, plus Qwen 3.8-27B).
//!
//! Features:
//! - Static pre-recorded `M=1` / `M=2` decode graphs with Split-K dynamic-GQA XMX attention
//!   (`4:1`, `6:1`, `8:1`, `16:1`), `Q8_0` KV cache, and zero-copy circular GDN state slots.
//! - Batched XMX / Wave32 cooperative matrix prefill (`qwen35_prefill.rs`, `PF_CHUNK <= 2048`) with
//!   chunkwise Gated DeltaNet, causal FA2, grouped MoE (split or fused `gate_up`),
//!   and 0-VRAM `gemv.comp` fallback for rare Unsloth Dynamic quantizations.
//! - GPU-resident multi-turn prefix caching (4 slots) for fast multi-turn chat & `/v1/decisions`.
//! - Optional native 1-layer MTP (`nextn_layers == 1`), tied word embeddings (`0.8B–4B`),
//!   and full `qwen3vl` Vision (`mmproj`) + 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`).

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::cell::Cell;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::qwen35::{Qwen35Config, Qwen35Ffn};
use crate::qwen35_prefill::Qwen35Prefill;
use crate::sample::{sample as sample_logits, Rng, SampleCfg};
use crate::suffix::{suffix_enabled, SuffixDrafter};

const N_PREFIX_SLOTS: usize = 4;

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4).next_multiple_of(4))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn alloc_f32(keep: &mut Vec<Buf>, gpu: &Gpu, elems: usize) -> Result<usize> {
    alloc_bytes(keep, gpu, (elems.max(1) * 4) as u64)
}

// Both Metal and Vulkan write four full F32 rows to binding 2 even when
// downstream verification consumes only the quantized outputs.
fn check_burst_norm_output(bytes: u64, n_embd: u32) -> Result<()> {
    let required = 4 * u64::from(n_embd) * std::mem::size_of::<f32>() as u64;
    if bytes < required {
        bail!("Qwen3.5/3.6 burst RMSNorm output has {bytes} bytes, needs {required}");
    }
    Ok(())
}

#[test]
fn burst_norm_rejects_dummy_and_short_outputs() {
    assert!(check_burst_norm_output(64, 2048).is_err());
    assert!(check_burst_norm_output(32768 - 4, 2048).is_err());
    assert!(check_burst_norm_output(32768, 2048).is_ok());
}

#[test]
#[ignore = "requires QWEN35_TEST_MODEL and matching QWEN35_TEST_DFLASH"]
fn dflash_partial_commit_matches_prefill() -> Result<()> {
    use std::path::PathBuf;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let draft = PathBuf::from(std::env::var("QWEN35_TEST_DFLASH")?);
    let g = Gguf::open(&path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let mut model = Qwen35Gpu::with_dflash(&g, &cfg, &sc, &gpu, 2048, &draft)?;
    model.reset_state(&gpu)?;
    model.run_pf_slice(&gpu, &[248045, 846, 198], 0, false)?;
    model.backup_ver_state(&gpu, false)?;
    let burst = [2427, 494, 220, 16, 310, 220, 18, 15];
    let state_width = if matches!(std::env::var("QWEN35_GDN_F32").as_deref(), Ok("1" | "true")) { 4 } else { 2 };
    for n in [8, 1, 3, 7] {
        model.restore_ver_state(&gpu, false)?;
        model.run_pf_slice(&gpu, &burst, 3, false)?;
        model.restore_ver_state(&gpu, false)?;
        model.prefill.as_ref().unwrap().replay_accepted(&gpu, 3, 0, 1, n)?;
        let read = |index, bytes| -> Result<Vec<u8>> {
            let mut buf = vec![0; bytes];
            gpu.read_buf(&model.keep[index], &mut buf)?;
            Ok(buf)
        };
        let state = read(model.i_gdn_state, model.gdn_state_bytes)?;
        let conv = read(model.i_gdn_conv, model.gdn_conv_bytes)?;
        model.restore_ver_state(&gpu, false)?;
        model.run_pf_slice(&gpu, &burst[..n], 3, false)?;
        for (name, a, b, width) in [
            ("conv", conv, read(model.i_gdn_conv, model.gdn_conv_bytes)?, 4),
            ("GDN", state, read(model.i_gdn_state, model.gdn_state_bytes)?, state_width),
        ] {
            let value = |x: &[u8]| if width == 4 { f32::from_le_bytes(x.try_into().unwrap()) }
                else { half::f16::from_le_bytes(x.try_into().unwrap()).to_f32() };
            let mut diff = 0.0f64;
            let mut norm = 0.0f64;
            for (x, y) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
                diff += (value(x) as f64 - value(y) as f64).powi(2);
                norm += (value(y) as f64).powi(2);
            }
            let rel = (diff / norm).sqrt();
            // Identical tile shapes should be exact. Cutting a causal tile
            // changes FP16 reduction order in later layers.
            assert!(rel < 0.002 && (n != burst.len() || a == b), "{name} prefix {n}: relative error {rel}");
        }
    }
    Ok(())
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let idx = alloc_f32(keep, gpu, data.len())?;
    gpu.write_buf(&keep[idx], bytemuck::cast_slice(data))?;
    Ok(idx)
}

fn upload_u32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u32]) -> Result<usize> {
    let idx = alloc_bytes(keep, gpu, (data.len().max(1) * 4) as u64)?;
    gpu.write_buf(&keep[idx], bytemuck::cast_slice(data))?;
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
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let canon = Canonical::from_ggml(ty).with_context(|| format!("non-canonical ty for {name}"))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

/// Build a compact draft-only Q4_K LM head for lossless MTP proposals on Qwen3.5/3.6:
/// takes the first `max_rows - n_special` frequency-ordered BPE rows PLUS the trailing special
/// tokens (`248,044..vocab` when `vocab >= 248,320`) so control tokens (`<|im_end|>`, `<think>`,
/// `</think>`) stay draftable. Target verification still uses the full untied/tied `w_lm_head` -> 100% lossless!
fn upload_mtp_lm_head_q4k(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    weight_name: &str,
    max_rows: u32,
) -> Result<(DenseW, Vec<u32>)> {
    let t = g.tensors.iter().find(|t| t.name == weight_name).with_context(|| format!("missing {weight_name}"))?;
    let k = t.dims[0] as usize;
    let total_rows = t.dims[1] as usize;
    let rows = (max_rows as usize).min(total_rows);
    let canon = Canonical::from_ggml(t.ty.context("unknown lm_head type")?).context("unmapped lm_head type")?;
    let src_row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src_all = g.tensor_bytes(weight_name)?;

    // Build ID shortlist: pin Qwen3.5/3.6 special token tail [248044..total_rows) when truncated!
    let mut id_map = Vec::with_capacity(rows);
    if rows < total_rows && total_rows >= 248_044 {
        let n_spec = total_rows - 248_044;
        let n_base = rows.saturating_sub(n_spec);
        for id in 0..n_base {
            id_map.push(id as u32);
        }
        for id in 248_044..total_rows {
            if id_map.len() < rows {
                id_map.push(id as u32);
            }
        }
    } else {
        for id in 0..rows {
            id_map.push(id as u32);
        }
    }

    let n_blk = k / 256;
    let c_row_bytes = n_blk * 128;
    let p_row_bytes = n_blk * 16;
    let mut codes = vec![0u8; rows * c_row_bytes];
    let mut params = vec![0u8; rows * p_row_bytes];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_rows = rows.div_ceil(n_threads);
    let id_map_ref = id_map.as_slice();
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows { break; }
            let r_cnt = chunk_rows.min(rows - r0);
            let (c_chunk, c_tail) = c_rest.split_at_mut(r_cnt * c_row_bytes);
            let (p_chunk, p_tail) = p_rest.split_at_mut(r_cnt * p_row_bytes);
            c_rest = c_tail;
            p_rest = p_tail;
            s.spawn(move || {
                let mut fbuf = vec![0.0f32; k];
                let mut sc_f = [0.0f32; 8];
                let mut mn_f = [0.0f32; 8];
                let mut sc_u = [0u8; 8];
                let mut mn_u = [0u8; 8];
                let mut qbuf = [0u8; 256];
                for rl in 0..r_cnt {
                    let row = id_map_ref[r0 + rl] as usize;
                    dequant_row(canon, &src_all[row * src_row_bytes..(row + 1) * src_row_bytes], &mut fbuf);
                    let cd_row = &mut c_chunk[rl * c_row_bytes..(rl + 1) * c_row_bytes];
                    let pr_row = &mut p_chunk[rl * p_row_bytes..(rl + 1) * p_row_bytes];
                    for b in 0..n_blk {
                        let xb = &fbuf[b * 256..(b + 1) * 256];
                        let mut max_sc = 0.0f32;
                        let mut max_mn = 0.0f32;
                        for j in 0..8 {
                            let mut lo = 0.0f32;
                            let mut hi = 0.0f32;
                            for &v in &xb[j * 32..(j + 1) * 32] {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                            let mn = -lo;
                            let sc = (hi - lo) * (1.0 / 15.0);
                            sc_f[j] = sc;
                            mn_f[j] = mn;
                            max_sc = max_sc.max(sc);
                            max_mn = max_mn.max(mn);
                        }
                        let d_h = half::f16::from_f32(max_sc * (1.0 / 63.0));
                        let dm_h = half::f16::from_f32(max_mn * (1.0 / 63.0));
                        let d_eff = d_h.to_f32();
                        let dm_eff = dm_h.to_f32();
                        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
                        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
                        for j in 0..8 {
                            sc_u[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
                            mn_u[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
                            let ds = d_eff * sc_u[j] as f32;
                            let dm = dm_eff * mn_u[j] as f32;
                            let inv_ds = if ds > 0.0 { 1.0 / ds } else { 0.0 };
                            for l in 0..32 {
                                qbuf[j * 32 + l] = ((xb[j * 32 + l] + dm) * inv_ds).round().clamp(0.0, 15.0) as u8;
                            }
                        }
                        let pr = &mut pr_row[b * 16..(b + 1) * 16];
                        pr[0..2].copy_from_slice(&d_h.to_le_bytes());
                        pr[2..4].copy_from_slice(&dm_h.to_le_bytes());
                        for j in 0..4 {
                            pr[4 + j] = sc_u[j] | ((sc_u[j + 4] >> 4) << 6);
                            pr[8 + j] = mn_u[j] | ((mn_u[j + 4] >> 4) << 6);
                            pr[12 + j] = (sc_u[j + 4] & 0x0F) | ((mn_u[j + 4] & 0x0F) << 4);
                        }
                        let cd = &mut cd_row[b * 128..(b + 1) * 128];
                        for pair in 0..4 {
                            let lo_b = (2 * pair) * 32;
                            let hi_b = (2 * pair + 1) * 32;
                            for l in 0..32 {
                                cd[pair * 32 + l] = qbuf[lo_b + l] | (qbuf[hi_b + l] << 4);
                            }
                        }
                    }
                }
            });
        }
    });

    let cb = gpu.alloc(codes.len() as u64)?;
    gpu.write_buf(&cb, &codes)?;
    keep.push(cb);
    let ci = keep.len() - 1;
    let pb = gpu.alloc(params.len() as u64)?;
    gpu.write_buf(&pb, &params)?;
    keep.push(pb);
    let pi = keep.len() - 1;
    Ok((DenseW { ci, pi, canon: Canonical::Q4K, k: k as u32, rows: rows as u32 }, id_map))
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
        .with_context(|| format!("missing sidecar tensor {name}"))?
        .clone();
    let ci = if e.codes_len > 0 {
        let b = gpu.alloc(e.codes_len.next_multiple_of(4))?;
        gpu.write_buf(&b, sc.codes(&e))?;
        keep.push(b);
        keep.len() - 1
    } else {
        i_dummy
    };
    let pi = if e.params_len > 0 {
        let b = gpu.alloc(e.params_len.next_multiple_of(4))?;
        gpu.write_buf(&b, sc.params(&e))?;
        keep.push(b);
        keep.len() - 1
    } else {
        i_dummy
    };
    sc.advise_dontneed(&e);
    Ok((ci, pi, e.canonical, e.dims))
}

/// Concatenate `[e, nv]` `ssm_beta` + `[e, nv]` `ssm_alpha` -> `[e, 2*nv]` F16 into one `DenseW`.
fn upload_concat_ba_f16(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    beta_name: &str,
    alpha_name: &str,
    e: u32,
    nv: u32,
) -> Result<DenseW> {
    let beta = dequant_gguf_f32(g, beta_name)?;
    let alpha = dequant_gguf_f32(g, alpha_name)?;
    let mut f16_u16 = Vec::with_capacity((2 * nv * e) as usize);
    for &v in beta.iter().chain(alpha.iter()) {
        f16_u16.push(half::f16::from_f32(v).to_bits());
    }
    let bytes = bytemuck::cast_slice(&f16_u16);
    let ci = alloc_bytes(keep, gpu, bytes.len() as u64)?;
    gpu.write_buf(&keep[ci], bytes)?;
    Ok(DenseW {
        ci,
        pi: i_dummy,
        canon: Canonical::F16,
        k: e,
        rows: 2 * nv,
    })
}

fn misc_fmt(c: Canonical) -> Result<u32> {
    canonical_misc_fmt(c).ok_or_else(|| anyhow::anyhow!("unsupported Qwen3.5/3.6 expert quant {c:?}"))
}

#[derive(Clone, Copy)]
struct Q35DecAux {
    i_dummy: usize,
    i_tab: usize,
    i_zero_ids: usize,
    i_ones_rw: usize,
    i_ones_ws: usize,
}

#[derive(Clone)]
pub(crate) struct DenseW {
    pub ci: usize,
    pub pi: usize,
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
}

impl DenseW {
    fn upload(gpu: &Gpu, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        Ok(Self { ci, pi, canon, k, rows })
    }

    /// Build a decode GEMV step supporting ALL 23 canonical GGML formats (fast dp4a `L4T`/`IQ3`/`KQ`/`Q8`/`id_misc`/`nvfp4_id`
    /// for both `M=1` and batched `M > 1`).
    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        aux: Q35DecAux,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        let i_dummy = aux.i_dummy;
        let i_tab = aux.i_tab;
        match self.canon {
            Canonical::Q8 => {
                let one_row = self.rows <= 512 && self.k >= 2048;
                let p = pipe_q8_m_opt(gpu, m, one_row, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let p = if m == 1 {
                    let (fmt, cb, pb) = match self.canon {
                        Canonical::Q3K => (3, 96, 14),
                        Canonical::Q4K => (5, 128, 16),
                        Canonical::Q5K => (6, 160, 16),
                        _ => (7, 192, 18),
                    };
                    gpu.new_pipe(
                        kernels::KQ_SPV,
                        &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]],
                        8,
                        256,
                        &[(0, fmt), (1, cb), (2, pb)],
                    )?
                } else {
                    pipe_kq_contig_m(gpu, self.canon, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                };
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Iq4Xs if m == 1 && self.k % 256 == 0 => {
                let p = gpu.new_pipe(
                    kernels::L4T_SPV,
                    &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]],
                    8,
                    256,
                    &[],
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Iq3Xxs | Canonical::Iq3S if m == 1 && self.k % 256 == 0 => {
                let (fmt, cb, pb) = if self.canon == Canonical::Iq3Xxs { (18, 96, 2) } else { (19, 64, 46) };
                let p = gpu.new_pipe(
                    kernels::IQ3_SPV,
                    &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out], &keep[i_tab]],
                    8,
                    256,
                    &[(0, fmt), (1, cb), (2, pb)],
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Bf16 | Canonical::F16 => {
                let d = &keep[i_dummy];
                let one_row = self.rows <= 256 && self.k >= 1024;
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::F32 => {
                let d = &keep[i_dummy];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, 0, one_row as u32, self.k, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::Nvfp4 => {
                let p = pipe_nvfp4_id_m(
                    gpu,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[aux.i_zero_ids],
                    &keep[aux.i_ones_ws],
                    &keep[aux.i_ones_rw],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: self.k / 4,
                    sa_stride: self.k / 32,
                    apply_rw: 1,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m))
            }
            other if canonical_misc_fmt(other).is_some() => {
                let fmt = canonical_misc_fmt(other).unwrap();
                let nb = self.k / other.block_elems() as u32;
                let p = pipe_id_misc_m_tab(
                    gpu,
                    fmt,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[aux.i_zero_ids],
                    &keep[aux.i_ones_rw],
                    &keep[out],
                    &keep[i_tab],
                )?;
                let pc = PcIdMisc {
                    n_rows: self.rows,
                    n_blocks: nb,
                    act_stride_u32: self.k / 4,
                    sa_stride: self.k / 32,
                    apply_rw: 1,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m))
            }
            other => {
                let (p, push, gx) = kernels::gemv_generic_pipe(
                    gpu,
                    other,
                    self.rows,
                    self.k,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[x_f32],
                    &keep[out],
                    &keep[i_dummy],
                    &keep[i_dummy],
                    &keep[i_tab],
                )?;
                Ok((push_pipe(pipes, p), push, gx, m))
            }
        }
    }
}

pub(crate) struct ExpsW {
    pub ci: usize,
    pub pi: usize,
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
}

impl ExpsW {
    fn upload(gpu: &Gpu, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims[1] as u32;
        if canon == Canonical::F32 {
            // Repack rare F32 MoE experts to BF16 so both decode `gemv_id_misc` and prefill `qwen4_moe_mm` work natively!
            let e = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
            let raw = sc.codes(e);
            let mut bf = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let bits = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
                bf.extend_from_slice(&bits.to_le_bytes());
            }
            let b = gpu.alloc(bf.len().max(4) as u64)?;
            gpu.write_buf(&b, &bf)?;
            keep[ci] = b;
            return Ok(Self { ci, pi: i_dummy, canon: Canonical::Bf16, k, rows });
        }
        Ok(Self { ci, pi, canon, k, rows })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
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
        apply_rw: u32,
        k_exp: u32,
        aux: Q35DecAux,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        if self.canon == Canonical::Nvfp4 {
            let p = pipe_nvfp4_id_m(
                gpu,
                m,
                &keep[self.ci],
                &keep[self.pi],
                &keep[q8],
                &keep[sa],
                &keep[ids_or_dedup],
                &keep[aux.i_ones_ws],
                &keep[rw],
                &keep[out],
            )?;
            let pc = PcNvfp4Id {
                n_rows: self.rows,
                n_blocks64: self.k / 64,
                act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
                sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
                apply_rw,
            };
            return Ok((
                push_pipe(pipes, p),
                bytemuck::bytes_of(&pc).to_vec(),
                self.rows.div_ceil(8),
                m * k_exp,
            ));
        }
        let fmt = misc_fmt(self.canon)?;
        let nb = if matches!(self.canon, Canonical::Bf16 | Canonical::F16) {
            self.k / 32
        } else {
            self.k / self.canon.block_elems() as u32
        };
        let p = pipe_id_misc_m_tab(
            gpu,
            fmt,
            m,
            &keep[self.ci],
            &keep[self.pi],
            &keep[q8],
            &keep[sa],
            &keep[ids_or_dedup],
            &keep[rw],
            &keep[out],
            &keep[aux.i_tab],
        )?;
        let pc = PcIdMisc {
            n_rows: self.rows,
            n_blocks: nb,
            act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
            sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
            apply_rw,
        };
        Ok((
            push_pipe(pipes, p),
            bytemuck::bytes_of(&pc).to_vec(),
            self.rows.div_ceil(8),
            m * k_exp,
        ))
    }
}

pub(crate) enum Q35MixerW {
    Gdn {
        gdn_idx: u32,
        w_qkv: DenseW,
        w_gate: DenseW,
        w_ba: DenseW,
        i_ssm_conv: usize,
        i_ssm_dt: usize,
        i_ssm_a: usize,
        i_ssm_norm: usize,
        w_out: DenseW,
    },
    Attn {
        attn_idx: u32,
        w_q: DenseW,
        w_k: DenseW,
        w_v: DenseW,
        i_qk_norms: usize,
        w_out: DenseW,
    },
}

pub(crate) struct Q35ShExpW {
    pub i_gate_inp: usize,
    pub w_gate: DenseW,
    pub w_up: DenseW,
    pub w_down: DenseW,
}

pub(crate) enum Q35FfnW {
    Dense {
        w_gate: DenseW,
        w_up: DenseW,
        w_down: DenseW,
    },
    Moe {
        w_router: DenseW,
        w_gate_exps: Option<ExpsW>,
        w_up_exps: Option<ExpsW>,
        w_gate_up_exps: Option<ExpsW>,
        w_down_exps: ExpsW,
        shexp: Option<Q35ShExpW>,
    },
}

pub(crate) struct Q35BlockW {
    pub i_attn_norm: usize,
    pub mixer: Q35MixerW,
    pub i_post_norm: usize,
    pub ffn: Q35FfnW,
}

pub(crate) struct Q35MtpW {
    pub kv_layer: u32,
    pub i_enorm_hnorm: usize,
    pub w_eh_proj: DenseW,
    pub i_attn_norm: usize,
    pub w_q: DenseW,
    pub w_k: DenseW,
    pub w_v: DenseW,
    pub i_qk_norms: usize,
    pub w_out: DenseW,
    pub i_post_norm: usize,
    pub ffn: Q35FfnW,
    pub i_shared_head_norm: usize,
}

struct Q35Step(usize, Vec<u8>, u32, u32, bool);

struct PrefixSlot {
    tokens: Vec<u32>,
    has_mtp_h: bool,
    i_gdn_state: usize,
    i_gdn_conv: usize,
    i_mtp_h: usize,
}

pub struct Qwen35Gpu {
    pub cfg: Qwen35Config,
    pub ctx: u32,
    pub batch_m: usize,
    pub has_mtp: bool,
    pub kv_q8: bool,
    pub last_prefix_hit: usize,
    keep: Vec<Buf>,
    #[allow(dead_code)]
    pipes: Vec<Pipe>,
    cmd_m1: RecordedCmd,
    cmd_m2: Option<RecordedCmd>,
    cmd_out_head: RecordedCmd,
    cmd_lm_full_m1: Option<RecordedCmd>,
    cmd_ver_m4: Option<RecordedCmd>,
    i_ver_h4: usize,
    i_ver_am4: usize,
    i_ver_gdn_state: usize,
    i_ver_gdn_conv: usize,
    i_ver_mtp_h: usize,
    cmd_mtp_draft: Option<RecordedCmd>,
    cmd_mtp_kv_only: Option<RecordedCmd>,
    mtp_id_map: Option<Vec<u32>>,
    prediction_tokens: Option<Vec<u32>>,
    shadow_views: Vec<Vec<u32>>,
    dflash: Option<WaveDraft>,
    prefill: Option<Qwen35Prefill>,
    // Decode buffer handles
    i_frame: usize,
    i_h: usize,
    i_h_norm: usize,
    i_gdn_state: usize,
    gdn_state_bytes: usize,
    i_gdn_conv: usize,
    gdn_conv_bytes: usize,
    live_slot: usize,
    n_state_slots: usize,
    i_logits: usize,
    i_argmax: usize,
    // MTP decode buffers
    i_mtp_tok_emb: usize,
    i_mtp_h_in: usize,
    i_mtp_frame: usize,
    i_mtp_argmax: usize,
    // Prefix cache
    prefix_slots: Vec<PrefixSlot>,
    next_prefix_evict: usize,
    gpu_kv_tokens: Vec<u32>,
    gpu_mtp_kv_tokens: Vec<u32>,
    // Host-side embedding lookup
    emb_bytes: Vec<u8>,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    tok_hist: Vec<u32>,
    mrope_delta: Cell<i32>,
}

struct WaveDraft {
    runner: crate::dflash_gpu::DFlashGpu,
    // Keep the mmap alive for imported weight buffers.
    _sc: Sidecar,
}

impl Qwen35Gpu {
    /// Keep engine selection and prefill construction on the same device contract.
    pub fn supports_prefill(gpu: &Gpu) -> bool {
        let cm = &gpu.coopmat;
        let wave32 = gpu.has_ssc && gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32
            && (cm.f16_m, cm.f16_n, cm.f16_k) == (16, 16, 16);
        cm.supported && (cm.f16_m == 8 || wave32)
    }

    pub fn new(
        g: &Gguf,
        cfg: &Qwen35Config,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::build(g, cfg, sc, gpu, ctx, batch_m, load_mtp, false)
    }

    pub fn with_dflash(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, path: &std::path::Path) -> Result<Self> {
        let mut model = Self::build(g, cfg, sc, gpu, ctx, 1, false, true)?;
        model.load_dflash(gpu, g, sc, path)?;
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32,
        batch_m: usize, load_mtp: bool, dflash: bool) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hd = cfg.head_dim as usize;
        let ds = cfg.d_state as usize;
        let nv = cfg.dt_rank as usize;
        let nk = cfg.n_group as usize;
        let conv_dim = cfg.conv_dim() as usize;
        let val_dim = cfg.val_dim() as usize;
        let vocab = cfg.vocab_size as usize;
        let eps = cfg.rms_eps;
        let gqa = nh / nkv;
        let q_blks = gqa.div_ceil(8);
        let n_layer = cfg.n_layer() as usize;
        let n_gdn = cfg.n_gdn() as usize;
        let n_attn = cfg.n_attn() as usize;

        let (is_moe, n_ff_dense, n_exp, k_exp, n_ff_exp, n_ff_sh, ew_scale, fused_gu) = match cfg.ffn {
            Qwen35Ffn::Dense { n_ff } => (false, n_ff as usize, 1usize, 1usize, 0usize, 0usize, 1.0f32, false),
            Qwen35Ffn::Moe { n_expert, n_expert_used, n_ff_exp, n_ff_shexp, expert_weights_scale, fused_gate_up } => {
                (true, 0, n_expert as usize, n_expert_used as usize, n_ff_exp as usize, n_ff_shexp as usize, expert_weights_scale, fused_gate_up)
            }
        };

        let has_mtp = load_mtp
            && cfg.has_mtp_block()
            && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some();
        let m_cap = if has_mtp { batch_m.clamp(2, 4) } else { 1 };
        // Auto Q8_0 KV for long ctx / MoE / large dense models (override with LUNATIC_KV_F16=1)
        let force_f16_kv = std::env::var("LUNATIC_KV_F16").ok().as_deref() == Some("1");
        let kv_q8 = !force_f16_kv && (ctx > 8192 || is_moe || e >= 4096);

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 16)?;
        let i_tab = upload_u32(&mut keep, gpu, &kernels::tables_u32())?;
        let i_ones = upload_f32(&mut keep, gpu, &vec![1.0f32; m_cap])?;
        let i_zero_ids = upload_u32(&mut keep, gpu, &vec![0u32; m_cap.max(16)])?;
        let i_ones_rw = upload_f32(&mut keep, gpu, &vec![1.0f32; m_cap.max(16)])?;
        let i_ones_ws = upload_f32(&mut keep, gpu, &vec![1.0f32; n_exp.max(1)])?;
        let dec_aux = Q35DecAux { i_dummy, i_tab, i_zero_ids, i_ones_rw, i_ones_ws };

        // Host embedding table
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd.weight")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("emb ty")?).context("emb canon")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = g.tensor_bytes("token_embd.weight")?.to_vec();

        // Helper: load one FFN block (trunk or MTP)
        let load_ffn = |keep: &mut Vec<Buf>, pfx: &dyn Fn(&str) -> String| -> Result<Q35FfnW> {
            if !is_moe {
                Ok(Q35FfnW::Dense {
                    w_gate: DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_gate.weight"))?,
                    w_up: DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_up.weight"))?,
                    w_down: DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_down.weight"))?,
                })
            } else {
                let w_router = DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_gate_inp.weight"))?;
                let (w_gate_exps, w_up_exps, w_gate_up_exps) = if fused_gu {
                    (None, None, Some(ExpsW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_gate_up_exps.weight"))?))
                } else {
                    (
                        Some(ExpsW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_gate_exps.weight"))?),
                        Some(ExpsW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_up_exps.weight"))?),
                        None,
                    )
                };
                let w_down_exps = ExpsW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_down_exps.weight"))?;
                let shexp = if sc.tensor(&pfx("ffn_up_shexp.weight")).is_some() {
                    let i_gate_inp = upload_f32(keep, gpu, &dequant_gguf_f32(g, &pfx("ffn_gate_inp_shexp.weight"))?)?;
                    let w_gate = DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_gate_shexp.weight"))?;
                    let w_up = DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_up_shexp.weight"))?;
                    let w_down = DenseW::upload(gpu, sc, keep, i_dummy, &pfx("ffn_down_shexp.weight"))?;
                    Some(Q35ShExpW { i_gate_inp, w_gate, w_up, w_down })
                } else {
                    None
                };
                Ok(Q35FfnW::Moe {
                    w_router,
                    w_gate_exps,
                    w_up_exps,
                    w_gate_up_exps,
                    w_down_exps,
                    shexp,
                })
            }
        };

        // Upload all trunk blocks
        let mut blocks: Vec<Q35BlockW> = Vec::with_capacity(n_layer);
        let mut gdn_i = 0u32;
        let mut attn_i = 0u32;
        for il in 0..n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let i_post_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let mixer = if cfg.is_recr[il] {
                let gi = gdn_i;
                gdn_i += 1;
                let w_qkv = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_qkv.weight"))?;
                let w_gate = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_gate.weight"))?;
                let w_ba = upload_concat_ba_f16(gpu, g, &mut keep, i_dummy, &pfx("ssm_beta.weight"), &pfx("ssm_alpha.weight"), e as u32, nv as u32)?;
                let i_ssm_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?;
                let i_ssm_dt = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?)?;
                let i_ssm_a = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_a"))?)?;
                let i_ssm_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("ssm_out.weight"))?;
                Q35MixerW::Gdn { gdn_idx: gi, w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out }
            } else {
                let ai = attn_i;
                attn_i += 1;
                let w_q = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_q.weight"))?;
                let w_k = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_k.weight"))?;
                let w_v = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_v.weight"))?;
                let mut qkn = dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?;
                qkn.extend(dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?);
                let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
                let w_out = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_output.weight"))?;
                Q35MixerW::Attn { attn_idx: ai, w_q, w_k, w_v, i_qk_norms, w_out }
            };
            let ffn = load_ffn(&mut keep, &pfx)?;
            blocks.push(Q35BlockW { i_attn_norm, mixer, i_post_norm, ffn });
        }

        let i_output_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let (w_lm_head, q6kp_lo2_u32) = {
            let name = cfg.output_weight_name();
            let ent = sc.tensor(name).with_context(|| format!("missing {name} in sidecar"))?;
            let use_q6kp = ent.canonical == Canonical::Q6K
                && vocab >= 16_384
                && e % 256 == 0
                && std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1");
            if use_q6kp {
                let (planar, lo2_off_u32) = repack_q6k_to_q6kp_cpu(sc.codes(ent), vocab, e);
                let cb = gpu.alloc(planar.len() as u64)?;
                gpu.write_buf(&cb, &planar)?;
                keep.push(cb);
                let ci = keep.len() - 1;
                let pb = kernels::upload_sidecar_stream(gpu, sc, ent.params_off, sc.params(ent))?;
                keep.push(pb);
                let pi = keep.len() - 1;
                sc.advise_dontneed(ent);
                (DenseW { ci, pi, canon: Canonical::Q6K, k: e as u32, rows: vocab as u32 }, Some(lo2_off_u32))
            } else {
                (DenseW::upload(gpu, sc, &mut keep, i_dummy, name)?, None)
            }
        };
        // Draft-only compact Q4_K LM head for MTP proposals (~65K rows + pinned special tokens -> 5.5x faster draft!).
        let mtp_vocab: u32 = std::env::var("QWEN35_MTP_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536)
            .min(vocab as u32);
        let (w_mtp_output, mtp_id_map) = if has_mtp && mtp_vocab > 0 && (e % 256 == 0) {
            let (dw, map) = upload_mtp_lm_head_q4k(gpu, g, &mut keep, cfg.output_weight_name(), mtp_vocab)?;
            (Some(dw), Some(map))
        } else {
            (None, None)
        };

        // Optional MTP (`blk.{n_layer}`) weights
        let mtp_w: Option<Q35MtpW> = if has_mtp {
            let pfx = |s: &str| format!("blk.{n_layer}.{s}");
            let mut eh_norms = dequant_gguf_f32(g, &pfx("nextn.enorm.weight"))?;
            eh_norms.extend(dequant_gguf_f32(g, &pfx("nextn.hnorm.weight"))?);
            let i_enorm_hnorm = upload_f32(&mut keep, gpu, &eh_norms)?;
            let w_eh_proj = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("nextn.eh_proj.weight"))?;
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let w_q = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_q.weight"))?;
            let w_k = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_k.weight"))?;
            let w_v = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_v.weight"))?;
            let mut qkn = dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?;
            qkn.extend(dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?);
            let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
            let w_out = DenseW::upload(gpu, sc, &mut keep, i_dummy, &pfx("attn_output.weight"))?;
            let i_post_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let ffn = load_ffn(&mut keep, &pfx)?;
            let i_shared_head_norm = if g.tensors.iter().any(|t| t.name == pfx("nextn.shared_head_norm.weight")) {
                upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("nextn.shared_head_norm.weight"))?)?
            } else {
                i_output_norm
            };
            Some(Q35MtpW {
                kv_layer: n_attn as u32,
                i_enorm_hnorm,
                w_eh_proj,
                i_attn_norm,
                w_q,
                w_k,
                w_v,
                i_qk_norms,
                w_out,
                i_post_norm,
                ffn,
                i_shared_head_norm,
            })
        } else {
            None
        };

        // Persistent recurrent + KV state buffers (`gdn_f16` halves GDN state bandwidth & VRAM, matching Qwen4!)
        let gdn_f16 = !matches!(std::env::var("QWEN35_GDN_F32").ok().as_deref(), Some("1" | "true"));
        let n_state_slots = if has_mtp { m_cap + 1 } else { 1 };
        let gdn_state_elems = n_gdn * nv * ds * ds;
        let gdn_state_bytes = gdn_state_elems * if gdn_f16 { 2 } else { 4 };
        let gdn_snap_stride = (gdn_state_elems as u32) | if gdn_f16 { 0x8000_0000 } else { 0 };
        let i_gdn_state = alloc_bytes(&mut keep, gpu, (n_state_slots * gdn_state_bytes) as u64)?;
        let gdn_conv_elems = n_gdn * conv_dim * (cfg.conv_kernel as usize - 1);
        let gdn_conv_bytes = gdn_conv_elems * 4;
        let i_gdn_conv = alloc_f32(&mut keep, gpu, n_state_slots * gdn_conv_elems)?;

        let total_kv_layers = n_attn + usize::from(has_mtp);
        let head_u32 = if kv_q8 { 68usize } else { hd / 2 };
        let kv_elems_u32 = total_kv_layers * ctx as usize * 2 * nkv * head_u32;
        let i_kv_cache = alloc_f32(&mut keep, gpu, kv_elems_u32)?;

        // GPU-resident prefix checkpoint slots (4 slots)
        let mut prefix_slots = Vec::with_capacity(N_PREFIX_SLOTS);
        for _ in 0..N_PREFIX_SLOTS {
            let ps_gdn = alloc_bytes(&mut keep, gpu, gdn_state_bytes as u64)?;
            let ps_conv = alloc_f32(&mut keep, gpu, gdn_conv_elems)?;
            let ps_mtp = alloc_f32(&mut keep, gpu, e)?;
            prefix_slots.push(PrefixSlot {
                tokens: Vec::new(),
                has_mtp_h: false,
                i_gdn_state: ps_gdn,
                i_gdn_conv: ps_conv,
                i_mtp_h: ps_mtp,
            });
        }

        // Decode scratch buffers
        let i_frame = alloc_f32(&mut keep, gpu, 8)?;
        let i_h = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_h_norm = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_cur = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_cur_q8 = alloc_bytes(&mut keep, gpu, (m_cap * e) as u64)?;
        let i_cur_sa = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_sub = alloc_f32(&mut keep, gpu, m_cap * e)?;

        // GDN / Attn scratch
        let i_qkv = alloc_f32(&mut keep, gpu, m_cap * conv_dim)?;
        let i_z = alloc_f32(&mut keep, gpu, m_cap * val_dim)?;
        let i_qkv_silu = alloc_f32(&mut keep, gpu, m_cap * conv_dim)?;
        let i_ba = alloc_f32(&mut keep, gpu, m_cap * 2 * nv)?;
        let i_gb = alloc_f32(&mut keep, gpu, m_cap * 2 * nv)?;
        let i_gdn_out = alloc_f32(&mut keep, gpu, m_cap * val_dim)?;
        let i_gdn_q8 = alloc_bytes(&mut keep, gpu, (m_cap * val_dim) as u64)?;
        let i_gdn_sa = alloc_f32(&mut keep, gpu, m_cap * (val_dim / 32))?;

        let i_q_full = alloc_f32(&mut keep, gpu, m_cap * nh * 2 * hd)?;
        let i_k_in = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_v_in = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_q_buf = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_gate_buf = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let split_k = if use_qsa_wave32(gpu) { 32 } else { 8 };
        let i_part_o = alloc_f32(&mut keep, gpu, m_cap * split_k as usize * nh * hd)?;
        let i_part_ml = alloc_f32(&mut keep, gpu, m_cap * split_k as usize * nh * 2)?;
        let i_attn_q8 = alloc_bytes(&mut keep, gpu, (m_cap * nh * hd) as u64)?;
        let i_attn_sa = alloc_f32(&mut keep, gpu, m_cap * nh * (hd / 32))?;

        // Dense / MoE FFN decode scratch
        let i_ff_gate = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp * if fused_gu { 2 } else { 1 }))?;
        let i_ff_up = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp))?;
        let i_ff_q8 = alloc_bytes(&mut keep, gpu, (m_cap * n_ff_dense.max(k_exp * n_ff_exp)) as u64)?;
        let i_ff_sa = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp) / 32)?;
        let i_router = alloc_f32(&mut keep, gpu, m_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let i_exp_rw = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let i_exp_dedup = alloc_f32(&mut keep, gpu, 1 + m_cap * k_exp * (2 + m_cap))?;
        let i_exp_down = alloc_f32(&mut keep, gpu, m_cap * k_exp * e)?;
        let i_sh_gate = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(1))?;
        let i_sh_up = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(1))?;
        let i_sh_q8 = alloc_bytes(&mut keep, gpu, (m_cap * n_ff_sh.max(32)) as u64)?;
        let i_sh_sa = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(32) / 32)?;
        let i_sh_down = alloc_f32(&mut keep, gpu, m_cap * e)?;

        let i_logits = alloc_f32(&mut keep, gpu, m_cap * vocab)?;
        let am_rows = if dflash { 4 } else { m_cap };
        let i_am_vals = alloc_f32(&mut keep, gpu, am_rows * 64)?;
        let i_am_idxs = alloc_f32(&mut keep, gpu, am_rows * 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, m_cap)?;
        // Tiny Q6KP scratch buffers (~1.0 MiB for M=1..2)
        let i_q6kp_xm = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { m_cap * (e / 16) * 4 } else { 4 })?;
        let i_q6kp_up = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { m_cap * vocab } else { 4 })?;
        let i_q6kp_met = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { 2100 } else { 4 })?;
        // Optional Q6KP M=4 burst-verification scratch & backup state (for lossless SuffixDrafter wide verify W<=16!)
        // Large dense targets only pay for a recurrent snapshot when explicitly drafted.
        let can_burst_ver = (q6kp_lo2_u32.is_some() && gpu.coopmat.supported && (is_moe || e < 4096))
            || (dflash && use_qsa_wave32(gpu) && matches!(w_lm_head.canon, Canonical::Q5K | Canonical::Q6K));
        let i_ver_h4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * e } else { 4 })?;
        let i_ver_hn4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * e } else { 4 })?;
        let i_ver_q8_4 = alloc_bytes(&mut keep, gpu, if can_burst_ver { (4 * e) as u64 } else { 4 })?;
        let i_ver_sa_4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * (e / 32) } else { 4 })?;
        let i_ver_xm4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * (e / 16) * 4 } else { 4 })?;
        let i_ver_up4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * vocab } else { 4 })?;
        let i_ver_met4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 2200 } else { 4 })?;
        let i_ver_am4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 } else { 4 })?;
        let i_ver_gdn_state = alloc_bytes(&mut keep, gpu, if can_burst_ver { gdn_state_bytes as u64 } else { 16 })?;
        let i_ver_gdn_conv = alloc_f32(&mut keep, gpu, if can_burst_ver { gdn_conv_elems } else { 4 })?;
        let i_ver_mtp_h = alloc_f32(&mut keep, gpu, if can_burst_ver && has_mtp { e } else { 4 })?;
        if can_burst_ver {
            gpu.write_buf(&keep[i_ver_h4], &vec![0u8; 4 * e * 4])?;
        }

        // MTP scratch buffers
        let i_mtp_tok_emb = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_h_in = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_eh_f32 = alloc_f32(&mut keep, gpu, 2 * e)?;
        let i_mtp_eh_q8 = alloc_bytes(&mut keep, gpu, (2 * e) as u64)?;
        let i_mtp_eh_sa = alloc_f32(&mut keep, gpu, 2 * e / 32)?;
        let i_mtp_h = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_frame = alloc_f32(&mut keep, gpu, 8)?;
        let i_mtp_argmax = alloc_f32(&mut keep, gpu, 1)?;

        // Helper: append one FFN decode block (`Dense` or `Moe`)
        let append_ffn_dec = |steps: &mut Vec<Q35Step>,
                              pipes: &mut Vec<Pipe>,
                              m: u32,
                              ffn: &Q35FfnW,
                              h_buf: usize|
         -> Result<()> {
            let d = &keep[i_dummy];
            match ffn {
                Q35FfnW::Dense { w_gate, w_up, w_down } => {
                    let (pg, pug, gxg, gyg) = w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ff_gate, dec_aux)?;
                    let (pu, puu, gxu, gyu) = w_up.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ff_up, dec_aux)?;
                    steps.push(Q35Step(pg, pug, gxg, gyg, true));
                    steps.push(Q35Step(pu, puu, gxu, gyu, false));

                    let p_sw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], &keep[i_ff_up], &keep[i_ff_gate], &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                    steps.push(Q35Step(p_sw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_dense as u32, (n_ff_dense / 32) as u32, 0, 1, 0, 0.0, 0.0), (n_ff_dense as u32).div_ceil(256), m, true));

                    let (pd, pud, gxd, gyd) = w_down.pipe_m(gpu, &keep, pipes, m, i_ff_gate, i_ff_q8, i_ff_sa, i_sub, dec_aux)?;
                    steps.push(Q35Step(pd, pud, gxd, gyd, true));
                }
                Q35FfnW::Moe { w_router, w_gate_exps, w_up_exps, w_gate_up_exps, w_down_exps, shexp } => {
                    let (pr, pur, gxr, gyr) = w_router.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_router, dec_aux)?;
                    steps.push(Q35Step(pr, pur, gxr, gyr, true));
                    if let Some(sh) = shexp {
                        let (psg, pusg, gxsg, gysg) = sh.w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_gate, dec_aux)?;
                        let (psu, pusu, gxsu, gysu) = sh.w_up.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_up, dec_aux)?;
                        steps.push(Q35Step(psg, pusg, gxsg, gysg, false));
                        steps.push(Q35Step(psu, pusu, gxsu, gysu, false));
                    }

                    let fuse_dedup = u32::from(m > 1);
                    let p_top = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, m, &keep[i_router], d, d, &keep[i_exp_ids], &keep[i_exp_rw], &keep[i_exp_dedup])?);
                    steps.push(Q35Step(p_top, q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, fuse_dedup, 0, 0, ew_scale, 0.0), 1, if fuse_dedup != 0 { 1 } else { m }, true));

                    if shexp.is_some() {
                        let p_shsw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_sh_gate], &keep[i_sh_up], &keep[i_sh_gate], &keep[i_sh_q8], &keep[i_sh_sa], d)?);
                        steps.push(Q35Step(p_shsw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, 0, 1, 0, 0.0, 0.0), (n_ff_sh as u32).div_ceil(256), m, false));
                    }

                    let ids_idx = if m > 1 { i_exp_dedup } else { i_exp_ids };
                    if let Some(gu) = w_gate_up_exps {
                        let (pgu, pugu, gxgu, gygu) = gu.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_gate, 0, k_exp as u32, dec_aux)?;
                        steps.push(Q35Step(pgu, pugu, gxgu, gygu, true));
                        let p_esw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], d, d, &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                        steps.push(Q35Step(p_esw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_exp as u32, (n_ff_exp / 32) as u32, 1, 0, 0, 0.0, 0.0), (n_ff_exp as u32).div_ceil(256), m * k_exp as u32, true));
                    } else {
                        let ge = w_gate_exps.as_ref().unwrap();
                        let ue = w_up_exps.as_ref().unwrap();
                        let (pge, puge, gxge, gyge) = ge.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_gate, 0, k_exp as u32, dec_aux)?;
                        let (pue, puue, gxue, gyue) = ue.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_up, 0, k_exp as u32, dec_aux)?;
                        steps.push(Q35Step(pge, puge, gxge, gyge, true));
                        steps.push(Q35Step(pue, puue, gxue, gyue, false));
                        let p_esw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], &keep[i_ff_up], d, &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                        steps.push(Q35Step(p_esw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_exp as u32, (n_ff_exp / 32) as u32, 0, 0, 0, 0.0, 0.0), (n_ff_exp as u32).div_ceil(256), m * k_exp as u32, true));
                    }

                    if let Some(sh) = shexp {
                        let (psd, pusd, gxsd, gysd) = sh.w_down.pipe_m(gpu, &keep, pipes, m, i_sh_gate, i_sh_q8, i_sh_sa, i_sh_down, dec_aux)?;
                        steps.push(Q35Step(psd, pusd, gxsd, gysd, false));
                    }
                    let (pde, pude, gxde, gyde) = w_down_exps.pipe_m(gpu, &keep, pipes, m, i_ff_q8, i_ff_sa, ids_idx, i_exp_rw, i_exp_down, 1, k_exp as u32, dec_aux)?;
                    steps.push(Q35Step(pde, pude, gxde, gyde, true));

                    let sh_gw = shexp.as_ref().map(|s| &keep[s.i_gate_inp]).unwrap_or(d);
                    let sh_dn = if shexp.is_some() { &keep[i_sh_down] } else { d };
                    let p_cmb = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_MOE_SHEXP_COMBINE, m, &keep[i_exp_down], sh_dn, &keep[i_cur], sh_gw, &keep[i_ones], &keep[h_buf])?);
                    steps.push(Q35Step(p_cmb, q4_op_push(Q4_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, 1, 0, 0, 0.0, 0.0), 1, m, true));
                }
            }
            Ok(())
        };

        // Helper: append one full-attention mixer decode block (used by trunk attn AND MTP!)
        let append_attn_dec = |steps: &mut Vec<Q35Step>,
                               pipes: &mut Vec<Pipe>,
                               m: u32,
                               kv_layer: u32,
                               w_q: &DenseW,
                               w_k: &DenseW,
                               w_v: &DenseW,
                               i_qk_norms: usize,
                               w_out: &DenseW,
                               frame_buf: usize|
         -> Result<()> {
            let (pq, puq, gxq, gyq) = w_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_q_full, dec_aux)?;
            let (pk, puk, gxk, gyk) = w_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_k_in, dec_aux)?;
            let (pv, puv, gxv, gyv) = w_v.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_v_in, dec_aux)?;
            steps.push(Q35Step(pq, puq, gxq, gyq, true));
            steps.push(Q35Step(pk, puk, gxk, gyk, false));
            steps.push(Q35Step(pv, puv, gxv, gyv, false));

            let p_prep = push_pipe(
                pipes,
                pipe_q4_qsa_kv(gpu, QSA_OP_PREP, m, kv_q8, &keep[i_q_full], &keep[i_k_in], &keep[i_v_in], &keep[i_qk_norms], &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[frame_buf])?,
            );
            let pc_prep = PcQ4Qsa {
                op: QSA_OP_PREP,
                layer: kv_layer,
                ctx,
                n_head: nh as u32,
                n_kv: nkv as u32,
                hd: hd as u32,
                n_rot: cfg.rope_dims,
                top_blk: 0x7FFF_FFFF,
                f0: eps,
                f1: cfg.rope_base,
            };
            steps.push(Q35Step(p_prep, bytemuck::bytes_of(&pc_prep).to_vec(), (nh + nkv) as u32, m, true));

            if hd == 256 && ((gpu.coopmat.supported && gpu.coopmat.f16_m == 8) || use_qsa_wave32(gpu)) {
                let p_sk0 = push_pipe(
                    pipes,
                    pipe_q4_qsa_dec_xmx(gpu, 0, kv_q8, &keep[i_q_buf], &keep[i_kv_cache], &keep[i_dummy], &keep[i_part_o], &keep[i_part_ml], &keep[frame_buf])?,
                );
                let p_sk1 = push_pipe(
                    pipes,
                    pipe_q4_qsa_dec_xmx(gpu, 1, kv_q8, &keep[i_gate_buf], &keep[i_part_o], &keep[i_part_ml], &keep[i_attn_q8], &keep[i_attn_sa], &keep[frame_buf])?,
                );
                let pc_xmx = PcQ4QsaDecXmx {
                    layer: kv_layer,
                    ctx,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    top_blk: 0x7FFF_FFFF,
                    split_k,
                    scale: (hd as f32).sqrt().recip(),
                };
                steps.push(Q35Step(p_sk0, bytemuck::bytes_of(&pc_xmx).to_vec(), split_k, m * (nkv * q_blks) as u32, true));
                steps.push(Q35Step(p_sk1, bytemuck::bytes_of(&pc_xmx).to_vec(), nh as u32, m, true));
            } else {
                let p_fb = push_pipe(
                    pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_ATTN_GATE_Q, m, kv_q8, &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[i_dummy], &keep[i_dummy], &keep[frame_buf], &keep[i_attn_q8], &keep[i_attn_sa])?,
                );
                let pc_fb = PcQ4Qsa {
                    op: QSA_OP_ATTN_GATE_Q,
                    layer: kv_layer,
                    ctx,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    hd: hd as u32,
                    n_rot: cfg.rope_dims,
                    top_blk: 0x7FFF_FFFF,
                    f0: (hd as f32).sqrt().recip(),
                    f1: cfg.rope_base,
                };
                steps.push(Q35Step(p_fb, bytemuck::bytes_of(&pc_fb).to_vec(), nh as u32, m, true));
            }

            let (po, puo, gxo, gyo) = w_out.pipe_m(gpu, &keep, pipes, m, i_gate_buf, i_attn_q8, i_attn_sa, i_sub, dec_aux)?;
            steps.push(Q35Step(po, puo, gxo, gyo, true));
            Ok(())
        };

        // Helper: append LM head + argmax (uses bit-exact screened Q6KP when repacked, else GEMV + 2-stage argmax!)
        let append_lm_argmax = |steps: &mut Vec<Q35Step>, pipes: &mut Vec<Pipe>, m: u32, x_f32: usize, dst_argmax: usize| -> Result<()> {
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, am) = (
                    &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[dst_argmax],
                );
                let pxm  = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, am)?);
                let pscr = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, m, c, p, q8, sa, xm, up, met, am)?);
                let psed = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, m, c, p, q8, sa, xm, up, met, am)?);
                let pres = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, m, c, p, q8, sa, xm, up, met, am)?);
                let pfin = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, m, c, p, q8, sa, xm, up, met, am)?);
                steps.push(Q35Step(pxm,  pcb.clone(), m,   1, true));
                steps.push(Q35Step(pscr, pcb.clone(), 128, 1, true));
                steps.push(Q35Step(psed, pcb.clone(), m,   1, true));
                steps.push(Q35Step(pres, pcb.clone(), 64,  m, true));
                steps.push(Q35Step(pfin, pcb,         m,   1, true));
            } else {
                let (plm, pulm, gxlm, gylm) = w_lm_head.pipe_m(gpu, &keep, pipes, m, x_f32, i_cur_q8, i_cur_sa, i_logits, dec_aux)?;
                steps.push(Q35Step(plm, pulm, gxlm, gylm, true));
                let d = &keep[i_dummy];
                let p_am1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                let p_am2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[dst_argmax], d)?);
                steps.push(Q35Step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, m, true));
                steps.push(Q35Step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, m, true));
            }
            Ok(())
        };

        // Helper: build full trunk decode schedule for batch `m`
        let build_trunk_steps = |pipes: &mut Vec<Pipe>, m: u32| -> Result<Vec<Q35Step>> {
            let mut steps: Vec<Q35Step> = Vec::with_capacity(n_layer * 18 + 8);
            let d = &keep[i_dummy];
            for (il, blk) in blocks.iter().enumerate() {
                let add_prev = il > 0 && !is_moe;
                let p_an = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[blk.i_attn_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
                steps.push(Q35Step(p_an, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(add_prev), 0, 0, 0, eps, 0.0), 1, m, il > 0));

                match &blk.mixer {
                    Q35MixerW::Gdn { gdn_idx, w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                        let (pqkv, puqkv, gxqkv, gyqkv) = w_qkv.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_qkv, dec_aux)?;
                        let (pz, puz, gxz, gyz) = w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_z, dec_aux)?;
                        let (pba, puba, gxba, gyba) = w_ba.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ba, dec_aux)?;
                        steps.push(Q35Step(pqkv, puqkv, gxqkv, gyqkv, true));
                        steps.push(Q35Step(pz, puz, gxz, gyz, false));
                        steps.push(Q35Step(pba, puba, gxba, gyba, false));

                        let layer_conv_off = *gdn_idx * (conv_dim * 3) as u32;
                        let p_cs = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_CONV_SILU, m, &keep[i_qkv], &keep[*i_ssm_conv], &keep[i_gdn_conv], &keep[i_qkv_silu], d, &keep[i_frame])?);
                        steps.push(Q35Step(p_cs, q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, conv_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0), (conv_dim as u32).div_ceil(256), 1, true));

                        let p_qk = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, m, &keep[i_qkv_silu], &keep[i_ba], &keep[*i_ssm_dt], &keep[*i_ssm_a], &keep[i_gb], d)?);
                        steps.push(Q35Step(p_qk, q4_op_push(Q4_OP_GDN_QK_NORM_GB, nk as u32, ds as u32, nv as u32, conv_dim as u32, 0, eps, 0.0), (2 * nk + 1) as u32, m, true));

                        let p_gdn = push_pipe(pipes, pipe_q4_gdn(gpu, m, &keep[i_qkv_silu], &keep[i_gb], &keep[i_gdn_state], &keep[i_gdn_out], &keep[i_frame])?);
                        let pc_gdn = PcQ4Gdn { block: *gdn_idx, n_v_heads: nv as u32, n_k_heads: nk as u32, s_v: ds as u32, conv_dim: conv_dim as u32, snap_stride: gdn_snap_stride };
                        steps.push(Q35Step(p_gdn, bytemuck::bytes_of(&pc_gdn).to_vec(), nv as u32, 4, true));

                        // Gated RMSNorm with silu(z) + f32 mirror into `i_gdn_out` (`a4 = 3`, `a2 = 0`, `a3 = val_dim`!)
                        let p_ng = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_NORM_GATE_Q, m, &keep[i_gdn_out], &keep[i_z], &keep[*i_ssm_norm], &keep[i_gdn_q8], &keep[i_gdn_sa], &keep[i_gdn_out])?);
                        steps.push(Q35Step(p_ng, q4_op_push(Q4_OP_GDN_NORM_GATE_Q, ds as u32, nv as u32, 0, val_dim as u32, 3, eps, 0.0), nv as u32, m, true));

                        let (po, puo, gxo, gyo) = w_out.pipe_m(gpu, &keep, pipes, m, i_gdn_out, i_gdn_q8, i_gdn_sa, i_sub, dec_aux)?;
                        steps.push(Q35Step(po, puo, gxo, gyo, true));
                    }
                    Q35MixerW::Attn { attn_idx, w_q, w_k, w_v, i_qk_norms, w_out } => {
                        append_attn_dec(&mut steps, pipes, m, *attn_idx, w_q, w_k, w_v, *i_qk_norms, w_out, i_frame)?;
                    }
                }

                // Fused mixer residual add + post-attention RMSNorm
                let p_pn = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[blk.i_post_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
                steps.push(Q35Step(p_pn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, 0, 0, eps, 0.0), 1, m, true));

                append_ffn_dec(&mut steps, pipes, m, &blk.ffn, i_h)?;
            }

            // Final dense residual add + output_norm -> `i_h_norm` (f32, also feeds MTP!) + Q8 -> LM head + exact argmax
            let p_on = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[i_output_norm], &keep[i_h_norm], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            steps.push(Q35Step(p_on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(!is_moe), 0, 0, 0, eps, 0.0), 1, m, true));

            append_lm_argmax(&mut steps, pipes, m, i_h_norm, i_argmax)?;
            Ok(steps)
        };

        let record_with_hidden = |steps: &[Q35Step], pipes: &[Pipe], row: Option<u64>| -> Result<RecordedCmd> {
            let mut items: Vec<Item> = steps
                .iter()
                .map(|Q35Step(pi, push, gx, gy, bar)| Item::Dispatch3(&pipes[*pi], push, *gx, *gy, 1, *bar))
                .collect();
            if let Some(row) = row {
                let bytes = (e * 4) as u64;
                items.push(Item::Copy(&keep[i_h_norm], row * bytes, &keep[i_mtp_h_in], 0, bytes));
            }
            gpu.record_items(&items)
        };
        let record = |steps: &[Q35Step], pipes: &[Pipe]| record_with_hidden(steps, pipes, None);

        let steps_m1 = build_trunk_steps(&mut pipes, 1)?;
        let cmd_m1 = record(&steps_m1, &pipes)?;

        let cmd_m2 = if has_mtp {
            let steps_m2 = build_trunk_steps(&mut pipes, 2)?;
            // Both acceptance paths consume row zero next (draft or KV catch-up).
            Some(record_with_hidden(&steps_m2, &pipes, Some(0))?)
        } else {
            None
        };

        // Standalone output head command buffer (runs after batched XMX prefill, which already wrote `i_h`!)
        let cmd_out_head = {
            let mut st = Vec::new();
            let d = &keep[i_dummy];
            let p_on = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_h], &keep[i_output_norm], &keep[i_h_norm], &keep[i_cur_q8], &keep[i_cur_sa], d)?);
            st.push(Q35Step(p_on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, false));
            append_lm_argmax(&mut st, &mut pipes, 1, i_h_norm, i_argmax)?;
            record(&st, &pipes)?
        };

        // Full-logits Q6KP command buffer (only submitted by step_logits / eval_logits / temp > 0!)
        let cmd_lm_full_m1 = if let Some(lo2_u32) = q6kp_lo2_u32 {
            let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
            let pcb = bytemuck::bytes_of(&pc).to_vec();
            let (c, p, q8, sa, xm, up, met, lg) = (
                &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
            );
            let pxm = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 1, c, p, q8, sa, xm, up, met, lg)?);
            let pfl = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 1, c, p, q8, sa, xm, up, met, lg)?);
            let st = [
                Q35Step(pxm, pcb.clone(), 1, 1, false),
                Q35Step(pfl, pcb, (vocab as u32).div_ceil(4), 1, true),
            ];
            Some(record(&st, &pipes)?)
        } else {
            None
        };

        // Optional Q6KP M=4 burst-verification command buffer (for lossless SuffixDrafter wide verify W<=16!)
        let cmd_ver_m4 = if let (true, Some(lo2_u32)) = (can_burst_ver, q6kp_lo2_u32) {
            let d = &keep[i_dummy];
            let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
            let pcb = bytemuck::bytes_of(&pc).to_vec();
            let norm_out = &keep[i_ver_hn4];
            check_burst_norm_output(norm_out.size, pc.k)?;
            let p_on4 = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 4, &keep[i_ver_h4], &keep[i_output_norm], norm_out, &keep[i_ver_q8_4], &keep[i_ver_sa_4], d)?);
            let (c, p, q8, sa, xm, up, met, am) = (
                &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_ver_q8_4], &keep[i_ver_sa_4],
                &keep[i_ver_xm4], &keep[i_ver_up4], &keep[i_ver_met4], &keep[i_ver_am4],
            );
            let pxm  = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 4, c, p, q8, sa, xm, up, met, am)?);
            let pscr = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, 4, c, p, q8, sa, xm, up, met, am)?);
            let psed = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, 4, c, p, q8, sa, xm, up, met, am)?);
            let pres = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, 4, c, p, q8, sa, xm, up, met, am)?);
            let pfin = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, 4, c, p, q8, sa, xm, up, met, am)?);
            let st = [
                Q35Step(p_on4, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 4, false),
                Q35Step(pxm,  pcb.clone(), 4,   1, true),
                Q35Step(pscr, pcb.clone(), 128, 1, true),
                Q35Step(psed, pcb.clone(), 4,   1, true),
                Q35Step(pres, pcb.clone(), 64,  4, true),
                Q35Step(pfin, pcb,         4,   1, true),
            ];
            Some(record(&st, &pipes)?)
        } else if can_burst_ver {
            // Q5_K heads (e.g. 27B) have no planar Q6KP representation. Score all
            // four rows with the same quantized GEMV and argmax as plain decode.
            let d = &keep[i_dummy];
            let norm = &keep[i_ver_hn4];
            check_burst_norm_output(norm.size, e as u32)?;
            let on = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 4, &keep[i_ver_h4], &keep[i_output_norm], norm, &keep[i_ver_q8_4], &keep[i_ver_sa_4], d)?);
            let (lm, push, gx, gy) = w_lm_head.pipe_m(gpu, &keep, &mut pipes, 4, i_ver_hn4, i_ver_q8_4, i_ver_sa_4, i_ver_up4, dec_aux)?;
            let am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_ver_up4], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
            let am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_ver_am4], d)?);
            Some(record(&[
                Q35Step(on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 4, false),
                Q35Step(lm, push, gx, gy, true),
                Q35Step(am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, 4, true),
                Q35Step(am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 4, true),
            ], &pipes)?)
        } else {
            None
        };

        // Optional MTP 1-token draft AND ultra-fast KV-only catch-up command buffers!
        let (cmd_mtp_draft, cmd_mtp_kv_only) = if let Some(ref m) = mtp_w {
            let mut st = Vec::new();
            let d = &keep[i_dummy];
            let p_prep = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_MTP_PREP_Q, 1, &keep[i_mtp_tok_emb], &keep[i_mtp_h_in], &keep[m.i_enorm_hnorm], &keep[i_mtp_eh_q8], &keep[i_mtp_eh_sa], &keep[i_mtp_eh_f32])?);
            st.push(Q35Step(p_prep, q4_op_push(Q4_OP_MTP_PREP_Q, e as u32, 1, 1, 0, 0, eps, 0.0), 1, 1, false));
            let (peh, pueh, gxeh, gyeh) = m.w_eh_proj.pipe_m(gpu, &keep, &mut pipes, 1, i_mtp_eh_f32, i_mtp_eh_q8, i_mtp_eh_sa, i_mtp_h, dec_aux)?;
            st.push(Q35Step(peh, pueh, gxeh, gyeh, true));

            let p_an = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_attn_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], d)?);
            st.push(Q35Step(p_an, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, true));

            // Record KV-only catch-up prefix (eh_proj + attn_norm + K/V + QSA_OP_PREP -> skips attention, FFN & LM head!)
            let kv_only_cmd = {
                let mut kst = Vec::with_capacity(st.len() + 4);
                for Q35Step(pi, push, gx, gy, bar) in &st {
                    kst.push(Q35Step(*pi, push.clone(), *gx, *gy, *bar));
                }
                // QSA_PREP with zero query heads normalizes and appends K/V only.
                let (pk, puk, gxk, gyk) = m.w_k.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_k_in, dec_aux)?;
                let (pv, puv, gxv, gyv) = m.w_v.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_v_in, dec_aux)?;
                kst.push(Q35Step(pk, puk, gxk, gyk, true));
                kst.push(Q35Step(pv, puv, gxv, gyv, false));
                let p_qprep = push_pipe(
                    &mut pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &keep[i_q_full], &keep[i_k_in], &keep[i_v_in], &keep[m.i_qk_norms], &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[i_mtp_frame])?,
                );
                let pc_qprep = PcQ4Qsa { op: QSA_OP_PREP, layer: m.kv_layer, ctx, n_head: 0, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: 0x7FFF_FFFF, f0: eps, f1: cfg.rope_base };
                kst.push(Q35Step(p_qprep, bytemuck::bytes_of(&pc_qprep).to_vec(), nkv as u32, 1, true));
                // Accepted pair: stage the second hidden row for the next draft.
                // Serial warm-up replaces this with the M=1 result before reuse.
                record_with_hidden(&kst, &pipes, Some(1))?
            };

            append_attn_dec(&mut st, &mut pipes, 1, m.kv_layer, &m.w_q, &m.w_k, &m.w_v, m.i_qk_norms, &m.w_out, i_mtp_frame)?;

            let p_pn = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_post_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            st.push(Q35Step(p_pn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, 0, 0, eps, 0.0), 1, 1, true));
            append_ffn_dec(&mut st, &mut pipes, 1, &m.ffn, i_mtp_h)?;

            let p_sn = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_shared_head_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            st.push(Q35Step(p_sn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(!is_moe), 0, 0, 0, eps, 0.0), 1, 1, true));

            if let Some(ref mh) = w_mtp_output {
                let d_vocab = mh.rows;
                let (plm, pulm, gxlm, gylm) = mh.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_logits, dec_aux)?;
                st.push(Q35Step(plm, pulm, gxlm, gylm, true));
                let p_am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                let p_am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_mtp_argmax], d)?);
                st.push(Q35Step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, d_vocab, 0, d_vocab, 0, 0, 0.0, 0.0), 64, 1, true));
                st.push(Q35Step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
            } else {
                append_lm_argmax(&mut st, &mut pipes, 1, i_cur, i_mtp_argmax)?;
            }
            (Some(record(&st, &pipes)?), Some(kv_only_cmd))
        } else {
            (None, None)
        };

        // Bound submission time on large dense models, particularly on integrated GPUs.
        let pf_cap = if !is_moe && e >= 4096 {
            if gpu.coopmat.f16_m == 8 { 128 } else { 256 }
        } else { 1024 };
        let prefill = if Self::supports_prefill(gpu) && hd == 256 && ds == 128 {
            Some(Qwen35Prefill::new(
                cfg,
                gpu,
                &keep,
                &blocks,
                mtp_w.as_ref(),
                i_output_norm,
                i_dummy,
                i_tab,
                i_gdn_state,
                i_gdn_conv,
                i_kv_cache,
                i_h,
                i_h_norm,
                i_mtp_h_in,
                gdn_snap_stride,
                gdn_conv_elems,
                ctx,
                kv_q8,
                pf_cap,
            )?)
        } else {
            None
        };

        g.advise_dontneed();

        let mut this = Self {
            cfg: cfg.clone(),
            ctx,
            batch_m: m_cap,
            has_mtp,
            kv_q8,
            last_prefix_hit: 0,
            keep,
            pipes,
            cmd_m1,
            cmd_m2,
            cmd_out_head,
            cmd_lm_full_m1,
            cmd_ver_m4,
            i_ver_h4,
            i_ver_am4,
            i_ver_gdn_state,
            i_ver_gdn_conv,
            i_ver_mtp_h,
            cmd_mtp_draft,
            cmd_mtp_kv_only,
            mtp_id_map,
            prediction_tokens: None,
            shadow_views: Vec::new(),
            dflash: None,
            prefill,
            i_frame,
            i_h,
            i_h_norm,
            i_gdn_state,
            gdn_state_bytes,
            i_gdn_conv,
            gdn_conv_bytes,
            live_slot: 0,
            n_state_slots,
            i_logits,
            i_argmax,
            i_mtp_tok_emb,
            i_mtp_h_in,
            i_mtp_frame,
            i_mtp_argmax,
            prefix_slots,
            next_prefix_evict: 0,
            gpu_kv_tokens: Vec::new(),
            gpu_mtp_kv_tokens: Vec::new(),
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            tok_hist: Vec::new(),
            mrope_delta: Cell::new(0),
        };
        this.reset_state(gpu)?;
        Ok(this)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn load_dflash(&mut self, gpu: &Gpu, g: &Gguf, sc: &Sidecar, path: &std::path::Path) -> Result<()> {
        anyhow::ensure!(gpu.coopmat.f16_m == 16 && !self.cfg.is_moe() && !self.has_mtp
            && self.cmd_ver_m4.is_some() && self.dflash.is_none(),
            "Wave32 DFlash requires a dense Qwen3.x target with Q5_K or Q6_K burst verification");
        let draft = Gguf::open(path)?;
        let cfg = crate::dflash_gpu::DFlashConfig::from_gguf(&draft)?;
        let cache = path.with_extension("qsc");
        if Sidecar::open(&cache).map_or(true, |s| s.needs_rebuild(&draft) || s.header().align < 4096) {
            sidecar::build(&draft, &cache, 4096)?;
        }
        let dsc = Sidecar::open(&cache)?;
        let pf = self.prefill.as_mut().context("DFlash requires batched prefill")?;
        let cap = pf.chunk_cap();
        let taps = pf.init_taps(gpu, &cfg.target_layers)?;
        let runner = crate::dflash_gpu::DFlashGpu::build(None, self.ctx as usize, self.cfg.n_embd as usize,
            self.cfg.vocab_size as usize, taps, g, sc, &draft, &dsc, gpu, cap)?;
        self.dflash = Some(WaveDraft { runner, _sc: dsc });
        Ok(())
    }

    /// Greedy linear verification. Draft KV is regenerated from committed target
    /// features, never from rejected rows or from a text-only prefix checkpoint.
    pub fn generate_stream_dflash(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32], max_new: usize,
        n_draft: usize, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize> {
        if ids.is_empty() || max_new == 0 { return Ok(0); }
        anyhow::ensure!(ids.len() <= self.ctx as usize, "prompt exceeds DFlash context");
        let max_new = max_new.min(self.ctx as usize - ids.len());
        if max_new == 0 { return Ok(0); }
        self.reset_state(gpu)?;
        let df = &self.dflash.as_ref().context("missing DFlash runner")?.runner;
        let width = df.cfg.block_size.min(n_draft.saturating_add(1));
        let mut pos = 0u32;
        for chunk in ids.chunks(df.max_inject) {
            self.run_pf_slice(gpu, chunk, pos, false)?;
            df.inject(gpu, pos, chunk.len())?;
            pos += chunk.len() as u32;
        }
        self.tok_hist.extend_from_slice(ids);
        self.record_kv_written(0, ids, false);
        gpu.submit_recorded(&self.cmd_out_head)?;
        let mut first = [0u32];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut first))?;
        let mut pending = first[0];
        let mut emitted = 0;
        let mut rounds = 0;
        let mut committed = 0;
        let mut drafting = true;
        let profile = std::env::var_os("LUNATIC_SPEC_PROFILE").is_some();
        loop {
            emitted += 1;
            if !sink(pending) || emitted == max_new { return Ok(emitted); }
            let n = width.min(max_new - emitted + 1);
            if !drafting || n < 2 {
                pending = self.step(gpu, pending, pos)?.0;
                pos += 1;
                continue;
            }
            let df = &self.dflash.as_ref().unwrap().runner;
            let start = profile.then(std::time::Instant::now);
            let (proposal, _) = df.propose(gpu, g, pending, pos, n)?;
            let verify = profile.then(std::time::Instant::now);
            let mut burst = vec![pending];
            burst.extend(proposal.top1);
            let (accepted, bonus) = self.verify_and_commit_burst(gpu, &burst, pos, false)?;
            if let (Some(start), Some(verify)) = (start, verify) {
                eprintln!("spec dflash proposed={} accepted={accepted} draft_us={} verify_commit_us={}",
                    burst.len() - 1, (verify - start).as_micros(), verify.elapsed().as_micros());
            }
            for &token in &burst[1..1 + accepted] {
                emitted += 1;
                if !sink(token) || emitted == max_new { return Ok(emitted); }
            }
            // Even with state-only replay, verification and draft injection
            // can outweigh serial decode on low-acceptance continuations.
            rounds += 1;
            committed += accepted + 1;
            drafting = rounds < 2 || committed >= rounds * width.min(6);
            if drafting && emitted + 1 < max_new {
                self.dflash.as_ref().unwrap().runner.inject(gpu, pos, accepted + 1)?;
            }
            pos += accepted as u32 + 1;
            pending = bonus;
        }
    }

    pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_gdn_state], &vec![0u8; self.n_state_slots * self.gdn_state_bytes])?;
        gpu.write_buf(&self.keep[self.i_gdn_conv], &vec![0u8; self.n_state_slots * self.gdn_conv_bytes])?;
        gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.n_embd as usize * 4])?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.last_prefix_hit = 0;
        self.mrope_delta.set(0);
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.has_mtp_h = false;
        }
        Ok(())
    }

    fn clear_live_state(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_gdn_state], &vec![0u8; self.gdn_state_bytes])?;
        gpu.write_buf(&self.keep[self.i_gdn_conv], &vec![0u8; self.gdn_conv_bytes])?;
        gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.n_embd as usize * 4])?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.mrope_delta.set(0);
        Ok(())
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32], with_mtp: bool) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        } else {
            self.gpu_kv_tokens.clear();
        }
        if with_mtp {
            if self.gpu_mtp_kv_tokens.len() > pos0 {
                self.gpu_mtp_kv_tokens.truncate(pos0);
            }
            if self.gpu_mtp_kv_tokens.len() == pos0 {
                self.gpu_mtp_kv_tokens.extend_from_slice(toks);
            } else {
                self.gpu_mtp_kv_tokens.clear();
            }
        }
    }

    fn save_prefix_ckpt(&mut self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        if self.tok_hist.len() < 16 || self.gpu_kv_tokens.len() < self.tok_hist.len() {
            return Ok(());
        }
        let slot_idx = if let Some(idx) = self.prefix_slots.iter().position(|s| s.tokens == self.tok_hist) {
            idx
        } else if let Some(idx) = self.prefix_slots.iter().position(|s| s.tokens.is_empty()) {
            idx
        } else {
            let idx = self.next_prefix_evict % self.prefix_slots.len();
            self.next_prefix_evict += 1;
            idx
        };
        let ps = &mut self.prefix_slots[slot_idx];
        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let e_bytes = (self.cfg.n_embd as usize * 4) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[self.i_gdn_state], gdn_off, &self.keep[ps.i_gdn_state], 0, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[self.i_gdn_conv], conv_off, &self.keep[ps.i_gdn_conv], 0, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &self.keep[ps.i_mtp_h], 0, e_bytes));
        }
        gpu.run_items(&items, 1)?;
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        ps.has_mtp_h = with_mtp && self.has_mtp;
        Ok(())
    }

    pub fn restore_prefix_or_reset(&mut self, gpu: &Gpu, prompt: &[u32], with_mtp: bool) -> Result<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || l >= prompt.len() {
                continue;
            }
            if with_mtp && self.has_mtp && !ps.has_mtp_h {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..] {
                continue;
            }
            if with_mtp && self.has_mtp && (self.gpu_mtp_kv_tokens.len() < l || self.gpu_mtp_kv_tokens[..l] != ps.tokens[..]) {
                continue;
            }
            if prompt[..l] == ps.tokens[..] && best.map(|(_, bl)| l > bl).unwrap_or(true) {
                best = Some((i, l));
            }
        }
        let Some((idx, l)) = best else {
            self.clear_live_state(gpu)?;
            self.gpu_kv_tokens.clear();
            self.gpu_mtp_kv_tokens.clear();
            self.last_prefix_hit = 0;
            return Ok(0);
        };
        let ps = &self.prefix_slots[idx];
        let e_bytes = (self.cfg.n_embd as usize * 4) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[ps.i_gdn_state], 0, &self.keep[self.i_gdn_state], 0, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[ps.i_gdn_conv], 0, &self.keep[self.i_gdn_conv], 0, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[ps.i_mtp_h], 0, &self.keep[self.i_mtp_h_in], 0, e_bytes));
        }
        gpu.run_items(&items, 1)?;
        self.live_slot = 0;
        self.mrope_delta.set(0);
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        if with_mtp && self.has_mtp {
            self.gpu_mtp_kv_tokens.truncate(l);
        } else {
            self.gpu_mtp_kv_tokens.clear();
        }
        self.last_prefix_hit = l;
        Ok(l)
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) {
        let off = tok as usize * self.emb_row_bytes;
        dequant_row(self.emb_canon, &self.emb_bytes[off..off + self.emb_row_bytes], out);
    }

    fn write_inputs_m(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let mut h_in = vec![0.0f32; tokens.len() * e];
        for (mi, &tok) in tokens.iter().enumerate() {
            self.embed_token(tok, &mut h_in[mi * e..(mi + 1) * e]);
        }
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&h_in))?;
        let delta = self.mrope_delta.get();
        let frame = if delta != 0 {
            let rpos = (pos0 as i32 - delta).max(0) as u32;
            [pos0, self.live_slot as u32, self.n_state_slots as u32, 0x8000_0000u32, 1u32, rpos, 0u32, 0u32]
        } else {
            [pos0, self.live_slot as u32, self.n_state_slots as u32, 0u32, 0u32, 0u32, 0u32, 0u32]
        };
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        Ok(())
    }

    pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)> {
        if pos >= self.ctx {
            bail!("pos {pos} exceeds ctx {}", self.ctx);
        }
        self.write_inputs_m(gpu, &[tok], pos)?;
        let secs = gpu.submit_recorded(&self.cmd_m1)?;
        let mut out_tok = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_tok))?;
        if self.tok_hist.len() <= pos as usize {
            self.tok_hist.resize(pos as usize + 1, 0);
        }
        self.tok_hist[pos as usize] = tok;
        self.record_kv_written(pos as usize, &[tok], false);
        Ok((out_tok[0], secs))
    }

    fn read_full_logits(&self, gpu: &Gpu, dst: &mut [f32]) -> Result<()> {
        if let Some(ref cmd) = self.cmd_lm_full_m1 {
            let _ = gpu.submit_recorded(cmd)?;
        }
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(dst))
    }

    pub fn step_logits(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>, f64)> {
        let (arg, secs) = self.step(gpu, tok, pos)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((arg, logits, secs))
    }

    fn prefill_fast(&mut self, gpu: &Gpu, tokens: &[u32], with_mtp: bool) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd as usize;
        let mut pos = self.tok_hist.len();
        if pos + tokens.len() > self.ctx as usize {
            bail!("prompt length {} exceeds ctx {}", pos + tokens.len(), self.ctx);
        }
        let chunk_cap = self.prefill.as_ref().unwrap().chunk_cap();
        let mut off = 0usize;
        let mut total_secs = 0.0;
        while off < tokens.len() {
            let chunk_n = (tokens.len() - off).min(chunk_cap);
            let slice = &tokens[off..off + chunk_n];
            let mut embs = vec![0.0f32; chunk_n * e];
            for (mi, &tok) in slice.iter().enumerate() {
                self.embed_token(tok, &mut embs[mi * e..(mi + 1) * e]);
            }
            {
                let pf = self.prefill.as_ref().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&embs))?;
                if with_mtp && self.has_mtp {
                    gpu.write_buf(pf.buf(pf.i_pf_tok_emb), bytemuck::cast_slice(&embs))?;
                }
                let frame = [pos as u32, self.live_slot as u32, self.n_state_slots as u32, chunk_n as u32, 0, 0, 0, 0];
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                total_secs += pf.run_chunk(gpu, pos, chunk_n, with_mtp && self.has_mtp)?;
            }
            self.tok_hist.extend_from_slice(slice);
            self.record_kv_written(pos, slice, with_mtp && self.has_mtp);
            pos += chunk_n;
            off += chunk_n;
        }
        total_secs += gpu.submit_recorded(&self.cmd_out_head)?;
        let mut pred = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
        Ok((pred[0], total_secs))
    }

    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset(gpu, prefix, false)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let pos0 = self.tok_hist.len() as u32;
            if self.prefill.is_some() && suffix.len() >= 8 {
                let _ = self.prefill_fast(gpu, suffix, false)?;
            } else {
                for (i, &tok) in suffix.iter().enumerate() {
                    let _ = self.step(gpu, tok, pos0 + i as u32)?;
                }
            }
            let _ = self.save_prefix_ckpt(gpu, false);
        }
        Ok(hit)
    }

    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let hit = self.restore_prefix_or_reset(gpu, ids, false)?;
        let suffix = &ids[hit..];
        let pos0 = self.tok_hist.len() as u32;
        if self.prefill.is_some() && suffix.len() >= 8 {
            let _ = self.prefill_fast(gpu, suffix, false)?;
        } else {
            for (i, &tok) in suffix.iter().enumerate() {
                let _ = self.step(gpu, tok, pos0 + i as u32)?;
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((logits, hit))
    }

    /// Attach optional OpenAI `"prediction"` tokens (`BurstEdit`) for the next generation call.
    pub fn set_prediction_tokens(&mut self, pred: Option<&[u32]>) {
        self.prediction_tokens = pred.filter(|p| !p.is_empty()).map(|p| p.to_vec());
    }

    /// Attach re-tokenized shadow views (JSON-escaped / diff-prefixed) for the next generation call.
    pub fn set_shadow_views(&mut self, views: Vec<Vec<u32>>) {
        self.shadow_views = views;
    }

    fn backup_ver_state(&self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[self.i_gdn_state], gdn_off, &self.keep[self.i_ver_gdn_state], 0, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[self.i_gdn_conv], conv_off, &self.keep[self.i_ver_gdn_conv], 0, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &self.keep[self.i_ver_mtp_h], 0, (self.cfg.n_embd as usize * 4) as u64));
        }
        let _ = gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn restore_ver_state(&self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[self.i_ver_gdn_state], 0, &self.keep[self.i_gdn_state], gdn_off, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[self.i_ver_gdn_conv], 0, &self.keep[self.i_gdn_conv], conv_off, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[self.i_ver_mtp_h], 0, &self.keep[self.i_mtp_h_in], 0, (self.cfg.n_embd as usize * 4) as u64));
        }
        let _ = gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn run_pf_slice(&self, gpu: &Gpu, toks: &[u32], pos: u32, with_mtp: bool) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let w = toks.len();
        let mut embs = vec![0.0f32; w * e];
        for (mi, &tok) in toks.iter().enumerate() {
            self.embed_token(tok, &mut embs[mi * e..(mi + 1) * e]);
        }
        let pf = self.prefill.as_ref().unwrap();
        gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&embs))?;
        if with_mtp && self.has_mtp {
            gpu.write_buf(pf.buf(pf.i_pf_tok_emb), bytemuck::cast_slice(&embs))?;
        }
        let frame = [pos, self.live_slot as u32, self.n_state_slots as u32, w as u32, 0, 0, 0, 0];
        gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
        let _ = pf.run_chunk(gpu, pos as usize, w, with_mtp && self.has_mtp)?;
        Ok(())
    }

    /// Verify a burst of `W` (`<= 16`) tokens in one batched prefill pass + `ceil(W/4)` bit-exact Q6KP M=4 argmax sweeps,
    /// returning `(n_accepted_drafts, bonus_tok)` with exact committed state (`0 ms` rollback on full accept!).
    fn verify_and_commit_burst(&mut self, gpu: &Gpu, burst: &[u32], pos: u32, with_mtp: bool) -> Result<(usize, u32)> {
        let e = self.cfg.n_embd as usize;
        let row_bytes = (e * 4) as u64;
        let w = burst.len();
        self.backup_ver_state(gpu, with_mtp)?;
        self.run_pf_slice(gpu, burst, pos, with_mtp)?;

        // Score all `w` rows with bit-exact Q6KP (BATCH_M = 4) directly from `pf.i_pf_h`!
        let mut ver_toks = vec![0u32; w];
        let mut am4 = [0u32; 4];
        let cmd_v4 = self.cmd_ver_m4.as_ref().unwrap();
        let mut c0 = 0usize;
        while c0 < w {
            let cnt = (w - c0).min(4);
            {
                let pf = self.prefill.as_ref().unwrap();
                let _ = gpu.run_items(
                    &[Item::Copy(pf.buf(pf.i_pf_h), c0 as u64 * row_bytes, &self.keep[self.i_ver_h4], 0, cnt as u64 * row_bytes)],
                    1,
                )?;
            }
            let _ = gpu.submit_recorded(cmd_v4)?;
            gpu.read_buf(&self.keep[self.i_ver_am4], bytemuck::cast_slice_mut(&mut am4))?;
            ver_toks[c0..c0 + cnt].copy_from_slice(&am4[..cnt]);
            c0 += cnt;
        }

        let mut n_acc = 0usize;
        while n_acc + 1 < w && ver_toks[n_acc] == burst[n_acc + 1] {
            n_acc += 1;
        }
        let bonus = ver_toks[n_acc];
        let commit_n = n_acc + 1;

        if commit_n < w {
            // Only the accepted prefix may advance recurrent state.
            self.restore_ver_state(gpu, with_mtp)?;
            if self.dflash.is_some() && w <= 16 {
                let start = std::env::var_os("LUNATIC_SPEC_PROFILE").map(|_| std::time::Instant::now());
                self.prefill.as_ref().unwrap().replay_accepted(gpu, pos, self.live_slot, self.n_state_slots, commit_n)?;
                if let Some(start) = start {
                    eprintln!("spec dflash replay_us={}", start.elapsed().as_micros());
                }
            } else if commit_n >= 3 {
                self.run_pf_slice(gpu, &burst[..commit_n], pos, with_mtp)?;
            } else {
                let mut emb_tmp = vec![0.0f32; e];
                for (k, &tok) in burst[..commit_n].iter().enumerate() {
                    let cur_p = pos + k as u32;
                    if with_mtp && self.has_mtp {
                        self.embed_token(tok, &mut emb_tmp);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
                        let mf = [cur_p, 0, 1, 0, 0, 0, 0, 0];
                        gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
                        let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                    }
                    let _ = self.step(gpu, tok, cur_p)?;
                    if with_mtp && self.has_mtp {
                        let _ = gpu.run_items(&[Item::Copy(&self.keep[self.i_h_norm], 0, &self.keep[self.i_mtp_h_in], 0, row_bytes)], 1)?;
                    }
                }
            }
        }
        self.tok_hist.truncate(pos as usize);
        self.tok_hist.extend_from_slice(&burst[..commit_n]);
        self.record_kv_written(pos as usize, &burst[..commit_n], with_mtp && self.has_mtp);
        Ok((n_acc, bonus))
    }

    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        suffix: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        if suffix.is_empty() || max_new == 0 {
            return Ok(0);
        }
        let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };
        let pos0 = self.tok_hist.len() as u32;
        let mut next_tok = if self.prefill.is_some() && suffix.len() >= 8 {
            let (p, _) = self.prefill_fast(gpu, suffix, false)?;
            p
        } else {
            let mut p = 0u32;
            for (i, &tok) in suffix.iter().enumerate() {
                let (arg, _) = self.step(gpu, tok, pos0 + i as u32)?;
                p = arg;
            }
            p
        };
        let _ = self.save_prefix_ckpt(gpu, false);
        if !greedy {
            let (sc, _) = sample.unwrap();
            self.read_full_logits(gpu, &mut logits_buf)?;
            next_tok = sample_logits(&logits_buf, sc, rng.as_mut().unwrap());
        }
        let mut pos = self.tok_hist.len() as u32;
        let mut emitted = 0usize;
        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        let use_suffix = greedy && self.prefill.is_some() && self.cmd_ver_m4.is_some() && suffix_enabled();
        if use_suffix {
            let mut drafter = SuffixDrafter::new(&self.tok_hist)
                .with_prediction(pred_tokens.as_deref())
                .with_shadow_views(&shadow_views);
            while emitted < max_new {
                emitted += 1;
                if !sink(next_tok) || emitted >= max_new || pos >= self.ctx {
                    break;
                }
                let rem = (max_new - emitted).min((self.ctx - pos) as usize).min(16);
                let (burst, confident) = if rem >= 5 { drafter.propose(next_tok, rem) } else { (Vec::new(), false) };
                if confident && burst.len() >= 5 {
                    let (n_acc, bonus) = self.verify_and_commit_burst(gpu, &burst, pos, false)?;
                    drafter.on_verified(n_acc, bonus);
                    let mut stopped = false;
                    for &t in &burst[1..=n_acc] {
                        drafter.push(next_tok);
                        pos += 1;
                        next_tok = t;
                        emitted += 1;
                        if !sink(next_tok) || emitted >= max_new || pos >= self.ctx {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    drafter.push(next_tok);
                    pos += 1;
                    next_tok = bonus;
                } else {
                    let (arg, _) = self.step(gpu, next_tok, pos)?;
                    drafter.push(next_tok);
                    next_tok = arg;
                    pos += 1;
                }
            }
            return Ok(emitted);
        }
        for i in 0..max_new {
            emitted += 1;
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                break;
            }
            let (arg, _) = self.step(gpu, next_tok, pos)?;
            next_tok = if greedy {
                arg
            } else {
                let (sc, _) = sample.unwrap();
                self.read_full_logits(gpu, &mut logits_buf)?;
                sample_logits(&logits_buf, sc, rng.as_mut().unwrap())
            };
            pos += 1;
        }
        Ok(emitted)
    }

    /// Greedy streaming generation with native 1-layer MTP (`n_draft = 1`, `M = 2` verification,
    /// zero-copy circular GDN state rollback) + confidence-gated SuffixDrafter wide bursts (`W <= 16`).
    pub fn generate_stream_mtp(
        &mut self,
        gpu: &Gpu,
        suffix: &[u32],
        max_new: usize,
        _n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        if !self.has_mtp || self.cmd_m2.is_none() || self.cmd_mtp_draft.is_none() {
            return self.generate_stream(gpu, suffix, max_new, None, sink);
        }
        if suffix.is_empty() || max_new == 0 {
            return Ok(0);
        }
        let e = self.cfg.n_embd as usize;
        let e_bytes = (e * 4) as u64;
        let pos0 = self.tok_hist.len() as u32;
        let mut next_tok = if self.prefill.is_some() && suffix.len() >= 8 {
            let (p, _) = self.prefill_fast(gpu, suffix, true)?;
            p
        } else {
            let mut p = 0u32;
            for (i, &tok) in suffix.iter().enumerate() {
                let cur_pos = pos0 + i as u32;
                let mut emb = vec![0.0f32; e];
                self.embed_token(tok, &mut emb);
                gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb))?;
                let mf = [cur_pos, 0, 1, 0, 0, 0, 0, 0];
                gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
                let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                let (arg, _) = self.step(gpu, tok, cur_pos)?;
                gpu.run_items(&[Item::Copy(&self.keep[self.i_h_norm], 0, &self.keep[self.i_mtp_h_in], 0, e_bytes)], 1)?;
                p = arg;
            }
            self.gpu_mtp_kv_tokens = self.tok_hist.clone();
            p
        };
        let _ = self.save_prefix_ckpt(gpu, true);

        let mut pos = self.tok_hist.len() as u32;
        let mut emitted = 0usize;
        let mut emb_tmp = vec![0.0f32; e];
        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        let use_suffix = self.prefill.is_some() && self.cmd_ver_m4.is_some() && suffix_enabled();
        let mut drafter = if use_suffix {
            Some(
                SuffixDrafter::new(&self.tok_hist)
                    .with_prediction(pred_tokens.as_deref())
                    .with_shadow_views(&shadow_views),
            )
        } else {
            None
        };

        let profile = std::env::var_os("LUNATIC_SPEC_PROFILE").is_some();
        while emitted < max_new && pos < self.ctx {
            emitted += 1;
            if !sink(next_tok) || emitted >= max_new || pos + 1 >= self.ctx {
                break;
            }
            // 0. If SuffixDrafter has a high-confidence burst (W = 5..=16), verify via XMX prefill + Q6KP!
            if let Some(ref mut dr) = drafter {
                let rem = (max_new - emitted).min((self.ctx - pos) as usize).min(16);
                let (burst, confident) = if rem >= 5 { dr.propose(next_tok, rem) } else { (Vec::new(), false) };
                if confident && burst.len() >= 5 {
                    let (n_acc, bonus) = self.verify_and_commit_burst(gpu, &burst, pos, true)?;
                    dr.on_verified(n_acc, bonus);
                    let mut stopped = false;
                    for &t in &burst[1..=n_acc] {
                        dr.push(next_tok);
                        pos += 1;
                        next_tok = t;
                        emitted += 1;
                        if !sink(next_tok) || emitted >= max_new || pos >= self.ctx {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    dr.push(next_tok);
                    pos += 1;
                    next_tok = bonus;
                    continue;
                }
            }

            let start = profile.then(std::time::Instant::now);
            // 1. Draft `d0` using MTP on `(next_tok, h_norm[pos - 1])` at MTP KV slot `pos`!
            self.embed_token(next_tok, &mut emb_tmp);
            gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
            let mf = [pos, 0, 1, 0, 0, 0, 0, 0];
            gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
            let _ = gpu.submit_recorded(self.cmd_mtp_draft.as_ref().unwrap())?;
            let mut d0 = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_mtp_argmax], bytemuck::cast_slice_mut(&mut d0))?;
            let draft_tok = self.mtp_id_map.as_ref().map(|m| m[d0[0] as usize]).unwrap_or(d0[0]);

            let verify = profile.then(std::time::Instant::now);
            // 2. Verify `[next_tok, draft_tok]` in ONE M=2 pass!
            self.write_inputs_m(gpu, &[next_tok, draft_tok], pos)?;
            let _ = gpu.submit_recorded(self.cmd_m2.as_ref().unwrap())?;
            let mut ver = [0u32; 2];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut ver))?;

            if let (Some(start), Some(verify)) = (start, verify) {
                eprintln!("spec mtp proposed=1 accepted={} draft_us={} verify_us={}",
                    u32::from(ver[0] == draft_tok), (verify - start).as_micros(), verify.elapsed().as_micros());
            }
            if ver[0] == draft_tok {
                self.live_slot = (self.live_slot + 2) % self.n_state_slots;
                self.tok_hist.push(next_tok);
                self.tok_hist.push(draft_tok);
                self.record_kv_written(pos as usize, &[next_tok, draft_tok], false);
                self.embed_token(draft_tok, &mut emb_tmp);
                gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
                let mf1 = [pos + 1, 0, 1, 0, 0, 0, 0, 0];
                gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf1))?;
                let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                if let Some(ref mut dr) = drafter {
                    dr.push(next_tok);
                    dr.push(draft_tok);
                }
                pos += 2;
                emitted += 1;
                if !sink(draft_tok) || emitted >= max_new {
                    break;
                }
                next_tok = ver[1];
            } else {
                self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                self.tok_hist.push(next_tok);
                self.record_kv_written(pos as usize, &[next_tok], false);
                if let Some(ref mut dr) = drafter {
                    dr.push(next_tok);
                }
                pos += 1;
                next_tok = ver[0];
            }
        }
        Ok(emitted)
    }

    // ---- Multimodal Vision (`qwen3vl` mmproj + 3D interleaved M-RoPE `[11, 11, 10, 0]`) ----

    fn prefill_fast_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(u32, usize)> {
        let e = self.cfg.n_embd as usize;
        let mut all_embs: Vec<f32> = Vec::new();
        let mut all_mrope: Vec<(u32, u32, u32)> = Vec::new();
        let mut rpos = 0u32;
        let mut emb_tmp = vec![0.0f32; e];
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        self.embed_token(tok, &mut emb_tmp);
                        all_embs.extend_from_slice(&emb_tmp);
                        all_mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * e {
                        bail!("qwen35 image embd dim mismatch: {} vs {}*{e}", img.embds.len(), img.n_tokens);
                    }
                    all_embs.extend_from_slice(&img.embds);
                    let base = rpos;
                    for i in 0..img.n_tokens {
                        let iy = (i / img.nx) as u32;
                        let ix = (i % img.nx) as u32;
                        all_mrope.push((base, base + iy, base + ix));
                    }
                    rpos += img.nx.max(img.ny) as u32;
                }
            }
        }
        let total = all_mrope.len();
        if total == 0 {
            bail!("empty multimodal prompt");
        }
        if total > self.ctx as usize {
            bail!("multimodal prompt len {total} exceeds ctx {}", self.ctx);
        }
        if self.prefill.is_none() {
            bail!("Qwen35Gpu multimodal prefill requires XMX or Wave32 cooperative matrix prefill");
        }
        self.reset_state(gpu)?;
        let chunk_cap = self.prefill.as_ref().unwrap().chunk_cap();

        let mut pos = 0usize;
        while pos < total {
            let chunk_n = (total - pos).min(chunk_cap);
            let mut frame = vec![0u32; 8 + chunk_n * 3];
            frame[0] = pos as u32;
            frame[1] = self.live_slot as u32;
            frame[2] = self.n_state_slots as u32;
            frame[3] = (chunk_n as u32) | 0x8000_0000u32;
            frame[4] = 2u32; // per-token 3D M-RoPE table at frame[8..]
            for mi in 0..chunk_n {
                let (pt, py, px) = all_mrope[pos + mi];
                frame[8 + mi * 3] = pt;
                frame[8 + mi * 3 + 1] = py;
                frame[8 + mi * 3 + 2] = px;
            }
            {
                let pf = self.prefill.as_ref().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&all_embs[pos * e..(pos + chunk_n) * e]))?;
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                let _ = pf.run_chunk(gpu, pos, chunk_n, false)?;
            }
            pos += chunk_n;
        }
        self.tok_hist.resize(total, 0);
        self.mrope_delta.set(total as i32 - rpos as i32);
        let _ = gpu.submit_recorded(&self.cmd_out_head)?;
        let mut pred = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
        Ok((pred[0], total))
    }

    pub fn eval_logits_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        let (_, _) = self.prefill_fast_mm(gpu, segs)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((logits, 0))
    }

    pub fn generate_stream_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };
        let (mut next_tok, total) = self.prefill_fast_mm(gpu, segs)?;
        if !greedy {
            let (sc, _) = sample.unwrap();
            self.read_full_logits(gpu, &mut logits_buf)?;
            next_tok = sample_logits(&logits_buf, sc, rng.as_mut().unwrap());
        }
        let mut pos = total as u32;
        let mut emitted = 0usize;
        for i in 0..max_new {
            emitted += 1;
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                break;
            }
            let (arg, _) = self.step(gpu, next_tok, pos)?;
            next_tok = if greedy {
                arg
            } else {
                let (sc, _) = sample.unwrap();
                self.read_full_logits(gpu, &mut logits_buf)?;
                sample_logits(&logits_buf, sc, rng.as_mut().unwrap())
            };
            pos += 1;
        }
        Ok(emitted)
    }
}
