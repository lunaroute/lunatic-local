//! Native Vulkan (`AMD RDNA 3/3.5/4 Wave32 WMMA` & `Intel Arc Xe2/Xe3 XMX`) compute engine
//! for Tencent **Hy-MT3-1.8B** (`hunyuan-dense`, 32 all-attention layers, `d=2048`, `ffn=6144`,
//! `nh=16`, `nkv=4`, `hd=128`, packed Q without gate, tied `120,818`-row `token_embd` LM head).
//!
//! Architecture & silicon optimizations:
//! - **Pre-recorded static `M=1` decode (`RecordedCmd`)**: zero per-token Vulkan command recording
//!   or heap allocations; fused cross-layer `FL_OP_RES_ADD_RMSNORM_Q`, 2-heads/WG
//!   `FL_OP_QK_NORM_ROPE_KV`, `hunyuan_attn` GQA-4 split-K (`4` Q heads share `1` KV row read)
//!   with fused Wave32 `Q8_0` merge-quantization, and **`Q6KP` bit-plane screened LM head**
//!   (`0` extra VRAM, `100%` bit-exact greedy argmax while skipping `lo2` on ~99.98% of rows).
//! - **Wave32 `16x16x16` WMMA / Xe XMX batched prefill (`HY_PF_CHUNK = 512`)**: `qwen4_mm`
//!   locked `(128, 128)` / `(64, 64)` tiles + `flint_attn_wmma` `OP 2` Causal FlashAttention-2.
//! - **Read-only segmented `eval_logits_batch`** (`/v1/decisions` & `/v1/systemone`) preserving
//!   locked WMMA tile shapes (`BAT = 100.0`, `0.000000` order-invariance delta).
//! - **Zero-copy shared-KV prompt prefix reuse** across consecutive translations, plus opt-in
//!   **`LUNATIC_HY_BATCH=2..16` concurrent multi-row translation batching** (`translate_batch`)
//!   with shared instruction prefix prefill, packed WMMA prompt groups, and `(64, 16)` WMMA
//!   lockstep decode with independent row retirement.

use crate::burst_draft::ShadowBurstDrafter;
use crate::config::Config;
use crate::flint::read_weight_scale_scalar;
use crate::sample::{self, Rng, SampleCfg};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::flint::*;
use kernels::hunyuan::*;
use kernels::inkling::*;
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use std::io::Write as _;
use std::path::{Path, PathBuf};

fn hy_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}
use sidecar::Sidecar;
use std::collections::HashMap;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

pub const HY_PF_CHUNK: usize = 512;
pub const HY_MAX_BATCH: usize = 16;
const HY_MAX_SEGS: usize = 256;
const HY_SPLIT_K: u32 = 8;

struct HyStep(usize, Vec<u8>, u32, u32, u32, bool);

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
    let b = gpu.alloc(bytes.max(16))?;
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

fn upload_u32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let canon = Canonical::from_ggml(t.ty.context("ggml ty")?).context("canon")?;
    let mut out = vec![0.0f32; n];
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

struct HyDenseW {
    ci: usize,
    pi: usize,
    i_ws: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl HyDenseW {
    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("no tensor {name} in sidecar"))?;
        if e.canonical == Canonical::F32 {
            let vals = dequant_gguf_f32(g, name)?;
            let f16v: Vec<u16> = vals.into_iter().map(|v| half::f16::from_f32(v).to_bits()).collect();
            let bytes: &[u8] = bytemuck::cast_slice(&f16v);
            let cb = gpu.alloc((bytes.len() as u64).next_multiple_of(4).max(4))?;
            gpu.write_buf(&cb, bytes)?;
            keep.push(cb);
            let ci = keep.len() - 1;
            let i_ws = upload_f32(keep, gpu, &[1.0])?;
            return Ok(Self {
                ci,
                pi: i_dummy,
                i_ws,
                canon: Canonical::F16,
                k: e.dims[0] as u32,
                rows: e.dims.get(1).copied().unwrap_or(1) as u32,
            });
        }
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        Ok(Self {
            ci,
            pi,
            i_ws,
            canon,
            k: dims[0] as u32,
            rows: dims.get(1).copied().unwrap_or(1) as u32,
        })
    }

    fn needs_f32_act(&self) -> bool {
        matches!(self.canon, Canonical::F16 | Canonical::Bf16 | Canonical::F32)
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_decode(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        i_zero_id: usize,
        i_one_f32: usize,
        i_dummy: usize,
        i_tab: usize,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        match self.canon {
            Canonical::Nvfp4 => {
                let use_swar = self.k <= 2048;
                let two_rows = gpu.coopmat.f16_m == 16 && self.rows >= 65536;
                let p = pipe_nvfp4_id_m_opt(
                    gpu,
                    1,
                    use_swar,
                    two_rows,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[i_zero_id],
                    &keep[self.i_ws],
                    &keep[i_one_f32],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: 0,
                    sa_stride: 0,
                    apply_rw: 0,
                };
                let rows_per_wg = if two_rows { 16 } else { 8 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(rows_per_wg), 1))
            }
            Canonical::Q8 => {
                let one_row = self.rows <= 512 && self.k >= 2048;
                let p = pipe_q8_m_opt(gpu, 1, one_row, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                let p = pipe_kq_single(gpu, self.canon, self.k, [&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]])?;
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::F16 | Canonical::Bf16 if x_f32 != i_dummy => {
                let d = &keep[i_dummy];
                let one_row = self.rows <= 256 && self.k >= 1024;
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, 1, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            other if canonical_misc_fmt(other).is_some() || other == Canonical::F32 => {
                let fmt = canonical_misc_fmt(other).unwrap_or(MISC_F32);
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let p = pipe_id_misc_m_tab(
                    gpu,
                    fmt,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[i_zero_id],
                    &keep[i_one_f32],
                    &keep[out],
                    &keep[i_tab],
                )?;
                let pc = PcIdMisc { n_rows: self.rows, n_blocks: nb, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            other => bail!("HyDenseW::pipe_decode unsupported quant {other:?}"),
        }
    }

    fn mm_fmt(&self) -> u32 {
        canonical_mm_fmt(self.canon)
    }

    fn can_int8_gemm(&self) -> bool {
        match self.canon {
            Canonical::Q8 => self.k % 32 == 0,
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => self.k % 256 == 0,
            _ => false,
        }
    }

    fn int8_n_blocks(&self) -> u32 {
        if self.canon == Canonical::Q8 { self.k / 32 } else { self.k / 256 }
    }

    /// `Q8_0` prefill weights take the Intel XMX `gemm_kq_xmx` FORMAT 0 path (bit-identical to
    /// dp4a `gemm_q8`, 2.5-3.3x on kernel A/B); other backends keep `gemm_q8`.
    fn use_xmx_gemm(&self, gpu: &Gpu) -> bool {
        self.canon == Canonical::Q8
            && gpu.coop_mat_i8_xmx
            && std::env::var("LUNATIC_HY_Q8_XMX").map(|v| v != "0").unwrap_or(true)
    }

    fn pipe_int8_gemm(&self, gpu: &Gpu, keep: &[Buf], q8: &Buf, sa: &Buf, out: &Buf) -> Result<Pipe> {
        if self.canon == Canonical::Q8 && !self.use_xmx_gemm(gpu) {
            pipe_gemm_q8(gpu, &keep[self.ci], &keep[self.pi], q8, sa, out)
        } else {
            pipe_gemm_kq(gpu, self.canon, &keep[self.ci], &keep[self.pi], q8, sa, out)
        }
    }

    /// 128-token Intel XMX tile of the prefill GEMM.
    fn pipe_int8_gemm_t128(&self, gpu: &Gpu, keep: &[Buf], q8: &Buf, sa: &Buf, out: &Buf) -> Result<Option<Pipe>> {
        if self.canon == Canonical::Q8 && !self.use_xmx_gemm(gpu) {
            return Ok(None);
        }
        kernels::inkling::pipe_gemm_kq_xmx_t128(gpu, self.canon, &keep[self.ci], &keep[self.pi], q8, sa, out)
    }

    /// `PcGemm.n_blocks` for the prefill pipe: `gemm_q8` uses `k / 32`, `gemm_kq_xmx` `k / 256`.
    fn prefill_n_blocks(&self, gpu: &Gpu) -> u32 {
        if self.use_xmx_gemm(gpu) { self.k / 256 } else { self.int8_n_blocks() }
    }
}

struct HyLayerW {
    w_q: HyDenseW,
    w_k: HyDenseW,
    w_v: HyDenseW,
    w_o: HyDenseW,
    w_gate: HyDenseW,
    w_up: HyDenseW,
    w_down: HyDenseW,
    i_attn_norm: usize,
    i_ffn_norm: usize,
    i_qk_norms: usize,
}

enum HyPfStep {
    /// FP16 WMMA (`qwen4_mm`): used as universal 23-format fallback and for `w_o` after `flint_attn_wmma` `OP 2`.
    MmF16 { pi: usize, pi_b16: usize, m: u32, k: u32, bm: u32, bn: u32, bar: bool },
    /// INT8 WMMA (`gemm_q8_wmma` / `gemm_kq_wmma`, `BN=64 x BM=64`, `s8xs8->s32`) for prefill,
    /// plus weight/buf metadata to compile zero-SLM `M = B` `gemv_{q8,kq}` pipes for `B = 1..16` decode.
    MmI8 { pi: usize, pi128: usize, canon: Canonical, xmx_q8: bool, ci: usize, wpi: usize, q8_b: usize, sa_b: usize, out_b: usize, rows: u32, n_blocks: u32, bar: bool },
    /// `w_o`: `pi_f16` after `flint_attn_wmma` `OP 2` (F16 `i_med0`), `pi_i8` after `hunyuan_attn` `OUT_MODE=0` (Q8 `i_pf_q8`).
    WoDual { pi_f16: usize, bm: u32, bn: u32, pi_i8: usize, pi128: usize, canon: Canonical, xmx_q8: bool, ci: usize, wpi: usize, q8_b: usize, sa_b: usize, out_b: usize, rows: u32, k: u32, n_blocks: u32, bar: bool },
    QkRope { pi_std: usize, pi_reloc: usize, layer: u32, bar: bool },
    Attn { pi_fa: usize, pi_packed: usize, pi_b_p0: usize, pi_b_p1: usize, layer: u32, bar: bool },
    Op { pi: usize, push: Vec<u8>, gx: u32, gy_is_n: bool, bar: bool },
}

struct HyPrefill {
    bufs: Vec<Buf>,
    pipes: Vec<Pipe>,
    steps: Vec<HyPfStep>,
    p_copy_last: usize,
    i_pf_h: usize,
    i_pf_frame: usize,
    n_cap: usize,
    ctx: u32,
    n_embd: u32,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    eps: f32,
    rope_base: f32,
    attn_bq: u32,
    /// Intel XMX prefill levers: 128-token tile above 64 tokens and the token-tile-major grid.
    pf_t128: bool,
    pf_swap: bool,
    cached_n: Option<usize>,
    cached_cmd: Option<RecordedCmd>,
    batch_cmds: HashMap<(usize, u32), RecordedCmd>,
}

impl HyPrefill {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu: &Gpu,
        cfg: &Config,
        keep: &[Buf],
        layers: &[HyLayerW],
        i_out_norm: usize,
        i_kv_pool: usize,
        i_no_sinks: usize,
        i_h_m1: usize,
        i_tab: usize,
        i_dummy: usize,
        ctx: u32,
        n_cap: usize,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let n_ff = cfg.n_ff as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hd = cfg.head_dim as usize;
        let eps = cfg.rms_eps;
        let is_rdna3 = gpu.coopmat.f16_m == 16;
        let use_int8_mm = std::env::var("LUNATIC_HY_FP16_MM").ok().as_deref() != Some("1")
            && layers.iter().all(|l| {
                [&l.w_q, &l.w_k, &l.w_v, &l.w_o, &l.w_gate, &l.w_up, &l.w_down]
                    .into_iter()
                    .all(|w| w.can_int8_gemm())
            });

        // Pad token dimension to a 64-row tile multiple for `gemm_{q8,kq}_wmma`.
        let n_pad = n_cap.next_multiple_of(64);
        let mut bufs: Vec<Buf> = Vec::with_capacity(20);
        let mut pipes: Vec<Pipe> = Vec::with_capacity(512);
        let i_pf_h = alloc_f32(&mut bufs, gpu, n_pad * e)?;
        let i_pf_sub = alloc_f32(&mut bufs, gpu, n_pad * e)?;
        let i_pf_xn_f16 = alloc_f32(&mut bufs, gpu, n_pad * (e / 2))?;
        let i_pf_q8 = alloc_f32(&mut bufs, gpu, n_pad * (e / 4))?;
        let i_pf_sa = alloc_f32(&mut bufs, gpu, n_pad * (e / 32))?;
        let i_pf_mid_q8 = alloc_f32(&mut bufs, gpu, n_pad * (n_ff / 4))?;
        let i_pf_mid_sa = alloc_f32(&mut bufs, gpu, n_pad * (n_ff / 32))?;
        let i_pf_q = alloc_f32(&mut bufs, gpu, n_pad * nh * hd)?;
        let i_pf_k = alloc_f32(&mut bufs, gpu, n_pad * nkv * hd)?;
        let i_pf_v = alloc_f32(&mut bufs, gpu, n_pad * nkv * hd)?;
        let i_big0 = alloc_f32(&mut bufs, gpu, n_pad * n_ff)?;
        let i_big1 = alloc_f32(&mut bufs, gpu, n_pad * n_ff)?;
        let i_med0 = alloc_f32(&mut bufs, gpu, n_pad * (n_ff.max(nh * hd) / 2))?;
        let i_b_part_o = alloc_f32(&mut bufs, gpu, HY_MAX_BATCH * HY_SPLIT_K as usize * nh * hd)?;
        let i_b_part_ml = alloc_f32(&mut bufs, gpu, HY_MAX_BATCH * HY_SPLIT_K as usize * nh * 2)?;
        let i_pf_frame = alloc_f32(&mut bufs, gpu, 16 + n_cap * 2 + HY_MAX_SEGS * 4)?;

        let d = &keep[i_dummy];
        let mut steps = Vec::with_capacity(layers.len() * 11 + 2);
        let pf_t128 = std::env::var("LUNATIC_HY_PF_T128").map(|v| v != "0").unwrap_or(true);
        let pf_swap = std::env::var("LUNATIC_HY_PF_SWAP").map(|v| v != "0").unwrap_or(true);

        let make_f16_mm = |pipes: &mut Vec<Pipe>, w: &HyDenseW, x_buf: &Buf, y_buf: &Buf, bm: u32, bn: u32| -> Result<(usize, usize)> {
            let fmt = w.mm_fmt();
            let ws_buf = if w.canon == Canonical::Nvfp4 { &keep[w.i_ws] } else { &keep[i_tab] };
            let f16_acc = matches!(w.canon, Canonical::Nvfp4 | Canonical::F16);
            let pi = push_pipe(
                pipes,
                pipe_q4_mm_acc(gpu, fmt, true, 0, bm, bn, f16_acc, &keep[w.ci], &keep[w.pi], x_buf, y_buf, ws_buf, d)?,
            );
            let pi_b16 = if is_rdna3 {
                push_pipe(
                    pipes,
                    pipe_q4_mm_acc(gpu, fmt, true, 0, 64, 16, false, &keep[w.ci], &keep[w.pi], x_buf, y_buf, ws_buf, d)?,
                )
            } else {
                pi
            };
            Ok((pi, pi_b16))
        };

        if use_int8_mm {
            // Layer 0 pre-norm -> Q8 (`i_pf_q8`, `i_pf_sa`)
            let p = push_pipe(
                &mut pipes,
                pipe_flint_op(gpu, FL_OP_RMSNORM_Q, false, &bufs[i_pf_h], &keep[layers[0].i_attn_norm], d, d, &bufs[i_pf_q8], &bufs[i_pf_sa], d, d)?,
            );
            steps.push(HyPfStep::Op {
                pi: p,
                push: q4_op_push(FL_OP_RMSNORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: false,
            });

            for (il, lyr) in layers.iter().enumerate() {
                for (w, out_i, bar) in [(&lyr.w_q, i_pf_q, true), (&lyr.w_k, i_pf_k, false), (&lyr.w_v, i_pf_v, false)] {
                    let pi = push_pipe(&mut pipes, w.pipe_int8_gemm(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[out_i])?);
                    let pi128 = match w.pipe_int8_gemm_t128(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[out_i])? {
                        Some(p) => push_pipe(&mut pipes, p),
                        None => pi,
                    };
                    steps.push(HyPfStep::MmI8 { pi, pi128, canon: w.canon, xmx_q8: w.use_xmx_gemm(gpu), ci: w.ci, wpi: w.pi, q8_b: i_pf_q8, sa_b: i_pf_sa, out_b: out_i, rows: w.rows, n_blocks: w.prefill_n_blocks(gpu), bar });
                }

                let pi_std = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_QK_NORM_ROPE_KV, false, &bufs[i_pf_q], &bufs[i_pf_k], &bufs[i_pf_v], &keep[lyr.i_qk_norms], &keep[i_kv_pool], &bufs[i_pf_frame], d, d)?,
                );
                let pi_reloc = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_QK_ROPE_KV_SLOTS, 0, &[&bufs[i_pf_q], &bufs[i_pf_k], &bufs[i_pf_v], &keep[lyr.i_qk_norms], &keep[i_kv_pool], &bufs[i_pf_frame]])?,
                );
                steps.push(HyPfStep::QkRope { pi_std, pi_reloc, layer: il as u32, bar: true });

                let pi_fa = push_pipe(
                    &mut pipes,
                    pipe_flint_attn(gpu, 2, false, &bufs[i_pf_q], &keep[i_kv_pool], &keep[i_no_sinks], &bufs[i_med0], &bufs[i_pf_frame])?,
                );
                // `OUT_MODE = 0` writes Q8_0 directly into `i_pf_q8` + `i_pf_sa` for INT8-WMMA `w_o`!
                let pi_packed = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_PACKED_PREFILL, 0, &[&bufs[i_pf_q], &keep[i_kv_pool], &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[i_pf_frame], d])?,
                );
                let pi_b_p0 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_PART, 0, &[&bufs[i_pf_q], &keep[i_kv_pool], &bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_pf_frame], d])?,
                );
                let pi_b_p1 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_MERGE, 0, &[&bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_pf_q8], &bufs[i_pf_sa], d, d])?,
                );
                steps.push(HyPfStep::Attn { pi_fa, pi_packed, pi_b_p0, pi_b_p1, layer: il as u32, bar: true });

                let (pi_f16, _) = make_f16_mm(&mut pipes, &lyr.w_o, &bufs[i_med0], &bufs[i_pf_sub], 128, 128)?;
                let pi_i8 = push_pipe(&mut pipes, lyr.w_o.pipe_int8_gemm(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[i_pf_sub])?);
                let pi128 = match lyr.w_o.pipe_int8_gemm_t128(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[i_pf_sub])? {
                    Some(p) => push_pipe(&mut pipes, p),
                    None => pi_i8,
                };
                steps.push(HyPfStep::WoDual {
                    pi_f16,
                    bm: 128,
                    bn: 128,
                    pi_i8,
                    pi128,
                    canon: lyr.w_o.canon,
                    xmx_q8: lyr.w_o.use_xmx_gemm(gpu),
                    ci: lyr.w_o.ci,
                    wpi: lyr.w_o.pi,
                    q8_b: i_pf_q8,
                    sa_b: i_pf_sa,
                    out_b: i_pf_sub,
                    rows: lyr.w_o.rows,
                    k: lyr.w_o.k,
                    n_blocks: lyr.w_o.prefill_n_blocks(gpu),
                    bar: true,
                });

                let p_rn = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &bufs[i_pf_h], &bufs[i_pf_sub], &keep[lyr.i_ffn_norm], d, &bufs[i_pf_q8], &bufs[i_pf_sa], d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_rn,
                    push: q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0),
                    gx: 1,
                    gy_is_n: true,
                    bar: true,
                });

                for (w, out_i, bar) in [(&lyr.w_gate, i_big0, true), (&lyr.w_up, i_big1, false)] {
                    let pi = push_pipe(&mut pipes, w.pipe_int8_gemm(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[out_i])?);
                    let pi128 = match w.pipe_int8_gemm_t128(gpu, keep, &bufs[i_pf_q8], &bufs[i_pf_sa], &bufs[out_i])? {
                        Some(p) => push_pipe(&mut pipes, p),
                        None => pi,
                    };
                    steps.push(HyPfStep::MmI8 { pi, pi128, canon: w.canon, xmx_q8: w.use_xmx_gemm(gpu), ci: w.ci, wpi: w.pi, q8_b: i_pf_q8, sa_b: i_pf_sa, out_b: out_i, rows: w.rows, n_blocks: w.prefill_n_blocks(gpu), bar });
                }

                let p_sw = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_SWIGLU_Q, false, &bufs[i_big0], &bufs[i_big1], d, d, &bufs[i_pf_mid_q8], &bufs[i_pf_mid_sa], d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_sw,
                    push: q4_op_push(FL_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 0, 0, 0.0, 0.0),
                    gx: ((n_ff / 32) as u32).div_ceil(8),
                    gy_is_n: true,
                    bar: true,
                });

                let pi_dn = push_pipe(&mut pipes, lyr.w_down.pipe_int8_gemm(gpu, keep, &bufs[i_pf_mid_q8], &bufs[i_pf_mid_sa], &bufs[i_pf_sub])?);
                let pi_dn128 = match lyr.w_down.pipe_int8_gemm_t128(gpu, keep, &bufs[i_pf_mid_q8], &bufs[i_pf_mid_sa], &bufs[i_pf_sub])? {
                    Some(p) => push_pipe(&mut pipes, p),
                    None => pi_dn,
                };
                steps.push(HyPfStep::MmI8 { pi: pi_dn, pi128: pi_dn128, canon: lyr.w_down.canon, xmx_q8: lyr.w_down.use_xmx_gemm(gpu), ci: lyr.w_down.ci, wpi: lyr.w_down.pi, q8_b: i_pf_mid_q8, sa_b: i_pf_mid_sa, out_b: i_pf_sub, rows: lyr.w_down.rows, n_blocks: lyr.w_down.prefill_n_blocks(gpu), bar: true });

                let next_norm = if il + 1 < layers.len() { &keep[layers[il + 1].i_attn_norm] } else { &keep[i_out_norm] };
                let p_r2 = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &bufs[i_pf_h], &bufs[i_pf_sub], next_norm, d, &bufs[i_pf_q8], &bufs[i_pf_sa], d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_r2,
                    push: q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0),
                    gx: 1,
                    gy_is_n: true,
                    bar: true,
                });
            }
        } else {
            // Universal 23-format FP16 WMMA / XMX fallback (`qwen4_mm`)
            let p = push_pipe(
                &mut pipes,
                pipe_flint_op(gpu, FL_OP_RMSNORM_F16, false, &bufs[i_pf_h], &keep[layers[0].i_attn_norm], &bufs[i_pf_xn_f16], d, d, d, d, d)?,
            );
            steps.push(HyPfStep::Op {
                pi: p,
                push: q4_op_push(FL_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: false,
            });

            for (il, lyr) in layers.iter().enumerate() {
                for (w, out_i, bm, bn, bar) in [(&lyr.w_q, i_pf_q, 128, 128, true), (&lyr.w_k, i_pf_k, 64, 64, false), (&lyr.w_v, i_pf_v, 64, 64, false)] {
                    let (pi, pi_b16) = make_f16_mm(&mut pipes, w, &bufs[i_pf_xn_f16], &bufs[out_i], bm, bn)?;
                    steps.push(HyPfStep::MmF16 { pi, pi_b16, m: w.rows, k: w.k, bm, bn, bar });
                }

                let pi_std = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_QK_NORM_ROPE_KV, false, &bufs[i_pf_q], &bufs[i_pf_k], &bufs[i_pf_v], &keep[lyr.i_qk_norms], &keep[i_kv_pool], &bufs[i_pf_frame], d, d)?,
                );
                let pi_reloc = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_QK_ROPE_KV_SLOTS, 0, &[&bufs[i_pf_q], &bufs[i_pf_k], &bufs[i_pf_v], &keep[lyr.i_qk_norms], &keep[i_kv_pool], &bufs[i_pf_frame]])?,
                );
                steps.push(HyPfStep::QkRope { pi_std, pi_reloc, layer: il as u32, bar: true });

                let pi_fa = push_pipe(
                    &mut pipes,
                    pipe_flint_attn(gpu, 2, false, &bufs[i_pf_q], &keep[i_kv_pool], &keep[i_no_sinks], &bufs[i_med0], &bufs[i_pf_frame])?,
                );
                let pi_packed = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_PACKED_PREFILL, 1, &[&bufs[i_pf_q], &keep[i_kv_pool], &bufs[i_med0], d, &bufs[i_pf_frame], d])?,
                );
                let pi_b_p0 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_PART, 0, &[&bufs[i_pf_q], &keep[i_kv_pool], &bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_pf_frame], d])?,
                );
                let pi_b_p1 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_MERGE, 1, &[&bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_med0], d, d, d])?,
                );
                steps.push(HyPfStep::Attn { pi_fa, pi_packed, pi_b_p0, pi_b_p1, layer: il as u32, bar: true });

                let (pi, pi_b16) = make_f16_mm(&mut pipes, &lyr.w_o, &bufs[i_med0], &bufs[i_pf_sub], 128, 128)?;
                steps.push(HyPfStep::MmF16 { pi, pi_b16, m: lyr.w_o.rows, k: lyr.w_o.k, bm: 128, bn: 128, bar: true });

                let p_rn = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_F16, false, &bufs[i_pf_h], &bufs[i_pf_sub], &keep[lyr.i_ffn_norm], &bufs[i_pf_xn_f16], d, d, d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_rn,
                    push: q4_op_push(FL_OP_RES_ADD_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0),
                    gx: 1,
                    gy_is_n: true,
                    bar: true,
                });

                for (w, out_i, bar) in [(&lyr.w_gate, i_big0, true), (&lyr.w_up, i_big1, false)] {
                    let (pi, pi_b16) = make_f16_mm(&mut pipes, w, &bufs[i_pf_xn_f16], &bufs[out_i], 128, 128)?;
                    steps.push(HyPfStep::MmF16 { pi, pi_b16, m: w.rows, k: w.k, bm: 128, bn: 128, bar });
                }

                let p_sw = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_SWIGLU_F16, false, &bufs[i_big0], &bufs[i_big1], &bufs[i_med0], d, d, d, d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_sw,
                    push: q4_op_push(FL_OP_SWIGLU_F16, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0),
                    gx: ((n_ff / 2) as u32).div_ceil(256),
                    gy_is_n: true,
                    bar: true,
                });

                let (pi, pi_b16) = make_f16_mm(&mut pipes, &lyr.w_down, &bufs[i_med0], &bufs[i_pf_sub], 128, 128)?;
                steps.push(HyPfStep::MmF16 { pi, pi_b16, m: lyr.w_down.rows, k: lyr.w_down.k, bm: 128, bn: 128, bar: true });

                let next_norm = if il + 1 < layers.len() { &keep[layers[il + 1].i_attn_norm] } else { &keep[i_out_norm] };
                let p_r2 = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_F16, false, &bufs[i_pf_h], &bufs[i_pf_sub], next_norm, &bufs[i_pf_xn_f16], d, d, d, d)?,
                );
                steps.push(HyPfStep::Op {
                    pi: p_r2,
                    push: q4_op_push(FL_OP_RES_ADD_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0),
                    gx: 1,
                    gy_is_n: true,
                    bar: true,
                });
            }
        }

        let p_copy_last = push_pipe(
            &mut pipes,
            pipe_flint_op(gpu, FL_OP_COPY_LAST, false, &bufs[i_pf_h], &keep[i_h_m1], d, d, d, d, d, d)?,
        );
        let attn_bq = if gpu.coopmat.f16_m == 16 || (gpu.coopmat.f16_m != 8 && gpu.subgroup.0 >= 32) {
            64u32
        } else {
            32u32
        };

        Ok(Self {
            bufs,
            pipes,
            steps,
            p_copy_last,
            i_pf_h,
            i_pf_frame,
            n_cap,
            ctx,
            n_embd: e as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            eps,
            rope_base: cfg.rope_base,
            attn_bq,
            pf_t128,
            pf_swap,
            cached_n: None,
            cached_cmd: None,
            batch_cmds: HashMap::new(),
        })
    }

    fn build_std_dispatches(&self, n: usize, seg_opt: Option<(u32, u32)>, copy_last: bool) -> (Vec<Vec<u8>>, Vec<(usize, u32, u32, u32, bool)>) {
        let n32 = n as u32;
        let scale = 1.0 / (self.hd as f32).sqrt();
        let mut pushes = Vec::with_capacity(self.steps.len() + 1);
        let mut meta = Vec::with_capacity(self.steps.len() + 1);
        for st in &self.steps {
            match st {
                HyPfStep::MmF16 { pi, m, k, bm, bn, bar, .. } => {
                    let pc = PcQ4Mm { m: *m, n: n32, k: *k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((*pi, m.div_ceil(*bm), n32.div_ceil(*bn), 1, *bar));
                }
                HyPfStep::MmI8 { pi, pi128, canon, xmx_q8, rows, n_blocks, bar, .. } => {
                    // Token-tile-major grid (K-quant pipes + XMX Q8 only; dp4a `gemm_q8` ignores
                    // `pad`) keeps a 64-row weight tile in L2 across its token tiles; the
                    // 128-token XMX tile above 64 tokens halves the weight loads per output.
                    let use128 = self.pf_t128 && n32 > 64 && pi128 != pi;
                    let swap = self.pf_swap && n32 > 64 && (*canon != Canonical::Q8 || *xmx_q8);
                    let nt = n32.div_ceil(if use128 { 128 } else { 64 });
                    let nr = rows.div_ceil(64);
                    let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
                    let pc = PcGemm { n_rows: *rows, n_blocks: *n_blocks, n_tok: n32, pad: u32::from(swap) };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((if use128 { *pi128 } else { *pi }, gx, gy, 1, *bar));
                }
                HyPfStep::WoDual { pi_f16, bm, bn, rows, k, bar, .. } => {
                    // `flint_attn_wmma` `OP 2` outputs packed F16 in `i_med0`.
                    let pc = PcQ4Mm { m: *rows, n: n32, k: *k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((*pi_f16, rows.div_ceil(*bm), n32.div_ceil(*bn), 1, *bar));
                }
                HyPfStep::QkRope { pi_std, layer, bar, .. } => {
                    pushes.push(q4_op_push(FL_OP_QK_NORM_ROPE_KV, *layer, self.ctx, self.n_head, self.n_kv, 1, self.eps, self.rope_base));
                    meta.push((*pi_std, (self.n_head + self.n_kv).div_ceil(2), n32, 1, *bar));
                }
                HyPfStep::Attn { pi_fa, layer, bar, .. } => {
                    let (split_k, gx, gz) = if let Some((n_segs, max_seg_len)) = seg_opt {
                        (0u32, max_seg_len.div_ceil(self.attn_bq), n_segs)
                    } else {
                        (n32, n32.div_ceil(self.attn_bq), 1u32)
                    };
                    let pc = PcFlintAttn {
                        layer: *layer,
                        kv_len: self.ctx,
                        n_head: self.n_head,
                        n_kv: self.n_kv,
                        n_swa: 0,
                        split_k,
                        scale,
                    };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((*pi_fa, gx, self.n_head, gz, *bar));
                }
                HyPfStep::Op { pi, push, gx, gy_is_n, bar } => {
                    pushes.push(push.clone());
                    meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, 1, *bar));
                }
            }
        }
        if copy_last && seg_opt.is_none() {
            pushes.push(q4_op_push(FL_OP_COPY_LAST, self.n_embd, n32 - 1, 0, 0, 0, 0.0, 0.0));
            meta.push((self.p_copy_last, self.n_embd.div_ceil(256), 1, 1, true));
        }
        (pushes, meta)
    }

    fn run_chunk(&mut self, gpu: &Gpu, pos0: u32, n: usize) -> Result<f64> {
        let frame = [pos0, 0u32, 0u32, n as u32, 32u32, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.bufs[self.i_pf_frame], bytemuck::cast_slice(&frame))?;
        if self.cached_n != Some(n) {
            let (pushes, meta) = self.build_std_dispatches(n, None, true);
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.cached_cmd = Some(gpu.record_items(&items)?);
            self.cached_n = Some(n);
        }
        gpu.submit_recorded(self.cached_cmd.as_ref().unwrap())
    }

    fn run_segmented(&mut self, gpu: &Gpu, sub_n: usize, n_segs: u32, max_seg_len: u32, frame: &[u32]) -> Result<f64> {
        self.cached_n = None;
        gpu.write_buf(&self.bufs[self.i_pf_frame], bytemuck::cast_slice(frame))?;
        let (pushes, meta) = self.build_std_dispatches(sub_n, Some((n_segs, max_seg_len)), false);
        let items: Vec<Item> = meta
            .iter()
            .zip(pushes.iter())
            .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
            .collect();
        gpu.run_items(&items, 1)
    }

    /// Packed multi-prompt relocated prefill (`translate_batch`): `pairs` has `(base_b, logical_pos)` for each packed token.
    fn run_relocated_prefill(&mut self, gpu: &Gpu, pairs: &[[u32; 2]], shared: u32) -> Result<f64> {
        self.cached_n = None;
        let n = pairs.len();
        let n32 = n as u32;
        gpu.write_buf(&self.bufs[self.i_pf_frame], bytemuck::cast_slice(pairs))?;
        let scale = 1.0 / (self.hd as f32).sqrt();
        let mut pushes = Vec::with_capacity(self.steps.len());
        let mut meta = Vec::with_capacity(self.steps.len());
        for st in &self.steps {
            match st {
                HyPfStep::MmF16 { pi, m, k, bm, bn, bar, .. } => {
                    let pc = PcQ4Mm { m: *m, n: n32, k: *k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((*pi, m.div_ceil(*bm), n32.div_ceil(*bn), 1, *bar));
                }
                HyPfStep::MmI8 { pi, pi128, canon, xmx_q8, rows, n_blocks, bar, .. }
                | HyPfStep::WoDual { pi_i8: pi, pi128, canon, xmx_q8, rows, n_blocks, bar, .. } => {
                    let use128 = self.pf_t128 && n32 > 64 && pi128 != pi;
                    let swap = self.pf_swap && n32 > 64 && (*canon != Canonical::Q8 || *xmx_q8);
                    let nt = n32.div_ceil(if use128 { 128 } else { 64 });
                    let nr = rows.div_ceil(64);
                    let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
                    let pc = PcGemm { n_rows: *rows, n_blocks: *n_blocks, n_tok: n32, pad: u32::from(swap) };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((if use128 { *pi128 } else { *pi }, gx, gy, 1, *bar));
                }
                HyPfStep::QkRope { pi_reloc, layer, bar, .. } => {
                    pushes.push(hy_attn_push(*layer, self.ctx, self.n_head, self.n_kv, 1, shared, self.eps, self.rope_base));
                    meta.push((*pi_reloc, (self.n_head + self.n_kv).div_ceil(2), n32, 1, *bar));
                }
                HyPfStep::Attn { pi_packed, layer, bar, .. } => {
                    pushes.push(hy_attn_push(*layer, self.ctx, self.n_head, self.n_kv, HY_SPLIT_K, shared, scale, 0.0));
                    meta.push((*pi_packed, n32, self.n_kv, 1, *bar));
                }
                HyPfStep::Op { pi, push, gx, gy_is_n, bar } => {
                    pushes.push(push.clone());
                    meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, 1, *bar));
                }
            }
        }
        let items: Vec<Item> = meta
            .iter()
            .zip(pushes.iter())
            .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
            .collect();
        gpu.run_items(&items, 1)
    }

    /// Lockstep `B = 1..16` translation decode step: zero-SLM `M = B` coalesced `gemv_{q8,kq}` sweeps + split-K GQA-4 attention.
    fn run_batch_rows(&mut self, gpu: &Gpu, keep: &[Buf], slots: &[[u32; 2]], shared: u32) -> Result<f64> {
        let b = slots.len();
        let b32 = b as u32;
        gpu.write_buf(&self.bufs[self.i_pf_frame], bytemuck::cast_slice(slots))?;
        let key = (b, shared);
        if !self.batch_cmds.contains_key(&key) {
            let scale = 1.0 / (self.hd as f32).sqrt();
            let mut pushes = Vec::with_capacity(self.steps.len() + 32);
            let mut meta = Vec::with_capacity(self.steps.len() + 32);
            for idx in 0..self.steps.len() {
                match self.steps[idx] {
                    HyPfStep::MmF16 { pi_b16, m, k, bar, .. } => {
                        let pc = PcQ4Mm { m, n: b32, k, split_k: 1, hc: 1 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((pi_b16, m.div_ceil(64), b32.div_ceil(16), 1, bar));
                    }
                    HyPfStep::MmI8 { pi, canon, xmx_q8, ci, wpi, q8_b, sa_b, out_b, rows, n_blocks, bar, .. }
                    | HyPfStep::WoDual { pi_i8: pi, canon, xmx_q8, ci, wpi, q8_b, sa_b, out_b, rows, n_blocks, bar, .. } => {
                        if canon == Canonical::Q8 {
                            // Prefill stored `k / 256` when the weight runs XMX; the Q8 GEMVs want `k / 32`.
                            let n_blocks = if xmx_q8 { n_blocks * 8 } else { n_blocks };
                            let one_row = rows <= 512 && n_blocks >= 64 && b32 <= 16;
                            let p = push_pipe(&mut self.pipes, pipe_q8_m_opt(gpu, b32, one_row, &keep[ci], &keep[wpi], &self.bufs[q8_b], &self.bufs[sa_b], &self.bufs[out_b])?);
                            let pc = PcQ8 { n_rows: rows, n_blocks, mode: 0 };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p, if one_row { rows } else { rows.div_ceil(8) }, 1, 1, bar));
                        } else if matches!(canon, Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K) {
                            let p = push_pipe(&mut self.pipes, pipe_kq_contig_m(gpu, canon, b32, &keep[ci], &keep[wpi], &self.bufs[q8_b], &self.bufs[sa_b], &self.bufs[out_b])?);
                            let pc = kernels::PcL4t { n_rows: rows, n_blocks };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p, rows.div_ceil(8), 1, 1, bar));
                        } else {
                            let pc = PcGemm { n_rows: rows, n_blocks, n_tok: b32, pad: 0 };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((pi, rows.div_ceil(64), b32.div_ceil(64), 1, bar));
                        }
                    }
                    HyPfStep::QkRope { pi_reloc, layer, bar, .. } => {
                        pushes.push(hy_attn_push(layer, self.ctx, self.n_head, self.n_kv, 1, shared, self.eps, self.rope_base));
                        meta.push((pi_reloc, (self.n_head + self.n_kv).div_ceil(2), b32, 1, bar));
                    }
                    HyPfStep::Attn { pi_b_p0, pi_b_p1, layer, bar, .. } => {
                        let p0 = hy_attn_push(layer, self.ctx, self.n_head, self.n_kv, HY_SPLIT_K, shared, scale, 0.0);
                        pushes.push(p0.clone());
                        meta.push((pi_b_p0, HY_SPLIT_K, self.n_kv, b32, bar));
                        pushes.push(p0);
                        meta.push((pi_b_p1, self.n_head, b32, 1, true));
                    }
                    HyPfStep::Op { pi, ref push, gx, gy_is_n, bar } => {
                        pushes.push(push.clone());
                        meta.push((pi, gx, if gy_is_n { b32 } else { 1 }, 1, bar));
                    }
                }
            }
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.batch_cmds.insert(key, gpu.record_items(&items)?);
        }
        gpu.submit_recorded(self.batch_cmds.get(&key).unwrap())
    }
}

pub struct HunyuanGpu {
    pub cfg: Config,
    pub ctx: u32,
    pub vocab: usize,
    keep: Vec<Buf>,
    _pipes: Vec<Pipe>,
    cmd_m1_greedy: RecordedCmd,
    cmd_m1_logits: RecordedCmd,
    cmd_head_greedy_m1: RecordedCmd,
    cmd_head_greedy_m4: RecordedCmd,
    cmd_head_logits_m1: RecordedCmd,
    prefill: Option<HyPrefill>,
    i_h: usize,
    i_kv_pool: usize,
    kv_slot_bytes: usize,
    i_head_in4: usize,
    i_logits: usize,
    i_argmax: usize,
    i_frame: usize,
    host_emb: Vec<f32>,
    host_pf_emb: Vec<f32>,
    host_logits: Vec<f32>,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    /// Prompt tokens whose KV rows `[0..live_tokens.len())` are intact in `i_kv_pool`,
    /// plus optional cached final-token logits when `live_logits_len == live_tokens.len()`.
    live_tokens: Vec<u32>,
    live_exact_logits: Option<(usize, Vec<f32>)>,
    live_exact_greedy: Option<(usize, u32)>,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

impl HunyuanGpu {
    pub fn new(g: &Gguf, cfg: &Config, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        ensure!(cfg.hunyuan, "HunyuanGpu requires Config::hy_mt3");
        ensure!(ctx >= 2 && ctx <= cfg.ctx_len, "Hy-MT3 context {ctx} must be in 2..={}", cfg.ctx_len);
        ensure!(gpu.subgroup.2 >= 32, "Hy-MT3 Vulkan requires maxSubgroupSize >= 32 (got {:?})", gpu.subgroup);
        let e = cfg.n_embd as usize;
        let n_ff = cfg.n_ff as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hd = cfg.head_dim as usize;
        let n_layer = cfg.n_layer() as usize;
        let eps = cfg.rms_eps;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        let emb_t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd.weight")?;
        let vocab = emb_t.dims[1] as usize;
        let emb_canon = Canonical::from_ggml(emb_t.ty.context("emb ty")?).context("emb canon")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;

        let mut keep: Vec<Buf> = Vec::with_capacity(512);
        let mut pipes: Vec<Pipe> = Vec::with_capacity(512);
        let i_dummy = upload_u32(&mut keep, gpu, &[0, 0, 0, 0])?;
        let i_zero_id = upload_u32(&mut keep, gpu, &[0])?;
        let i_one_f32 = upload_f32(&mut keep, gpu, &[1.0])?;
        let i_tab = upload_u32(&mut keep, gpu, &kernels::tables_u32())?;
        let i_no_sinks = upload_f32(&mut keep, gpu, &vec![-1e10f32; nh])?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let w_q = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.attn_q.weight"))?;
            let w_k = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.attn_k.weight"))?;
            let w_v = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.attn_v.weight"))?;
            let w_o = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.attn_output.weight"))?;
            let w_gate = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.ffn_gate.weight"))?;
            let w_up = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.ffn_up.weight"))?;
            let w_down = HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, &format!("blk.{il}.ffn_down.weight"))?;
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{il}.attn_norm.weight"))?)?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &cfg.ffn_norm(il as u32))?)?;
            let mut qk = dequant_gguf_f32(g, &format!("blk.{il}.attn_q_norm.weight"))?;
            qk.extend_from_slice(&dequant_gguf_f32(g, &format!("blk.{il}.attn_k_norm.weight"))?);
            let i_qk_norms = upload_f32(&mut keep, gpu, &qk)?;
            layers.push(HyLayerW { w_q, w_k, w_v, w_o, w_gate, w_up, w_down, i_attn_norm, i_ffn_norm, i_qk_norms });
        }

        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let out_name = if sc.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let (w_out, q6kp_lo2_u32) = {
            let ent = sc.tensor(out_name).with_context(|| format!("missing {out_name}"))?;
            let use_q6kp = ent.canonical == Canonical::Q6K
                && e % 256 == 0
                && gpu.subgroup.1 <= 32
                && gpu.subgroup.2 >= 32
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
                let i_ws = upload_f32(&mut keep, gpu, &[1.0])?;
                sc.advise_dontneed(ent);
                (
                    HyDenseW { ci, pi, i_ws, canon: Canonical::Q6K, k: e as u32, rows: vocab as u32 },
                    Some(lo2_off_u32),
                )
            } else {
                (HyDenseW::upload(gpu, g, sc, &mut keep, i_dummy, out_name)?, None)
            }
        };

        // Unified packed-F16 KV pool `[32, ctx, 2 * n_kv * 64 u32]`
        let slot_stride_u32 = (2 * nkv * (hd / 2)) as u64;
        let kv_bytes = (n_layer as u64) * (ctx as u64) * slot_stride_u32 * 4;
        let i_kv_pool = alloc_bytes(&mut keep, gpu, kv_bytes)?;

        // M=1 / M=4 output-head & decode scratch buffers
        let i_h = alloc_f32(&mut keep, gpu, e)?;
        let i_head_in4 = alloc_f32(&mut keep, gpu, 4 * e)?;
        let i_sub = alloc_f32(&mut keep, gpu, e)?;
        let i_cur = alloc_f32(&mut keep, gpu, 4 * e)?;
        let i_q8 = alloc_f32(&mut keep, gpu, 4 * (e / 4))?;
        let i_sa = alloc_f32(&mut keep, gpu, 4 * (e / 32))?;
        let i_q = alloc_f32(&mut keep, gpu, nh * hd)?;
        let i_k = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_v = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_part_o = alloc_f32(&mut keep, gpu, HY_SPLIT_K as usize * nh * hd)?;
        let i_part_ml = alloc_f32(&mut keep, gpu, HY_SPLIT_K as usize * nh * 2)?;
        let i_gate = alloc_f32(&mut keep, gpu, n_ff)?;
        let i_up = alloc_f32(&mut keep, gpu, n_ff)?;
        let i_mid_f32 = alloc_f32(&mut keep, gpu, n_ff)?;
        let i_mid_q8 = alloc_f32(&mut keep, gpu, n_ff / 4)?;
        let i_mid_sa = alloc_f32(&mut keep, gpu, n_ff / 32)?;
        // Sampling reads one full row; the greedy batch head still needs four.
        let i_logits = keep.len();
        keep.push(gpu.alloc_readback(((4 * vocab).max(1) * 4) as u64)?);
        let i_argmax = alloc_f32(&mut keep, gpu, 16)?;
        let i_frame = alloc_f32(&mut keep, gpu, 16)?;
        let i_q6kp_xm = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { 4 * (e / 16) * 4 } else { 4 })?;
        let i_q6kp_up = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { 4 * vocab } else { 4 })?;
        let i_q6kp_met = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { 2100 } else { 4 })?;

        let record = |steps: &[HyStep], pipes: &[Pipe]| -> Result<RecordedCmd> {
            let items: Vec<Item> = steps
                .iter()
                .map(|HyStep(pi, push, gx, gy, gz, bar)| Item::Dispatch3(&pipes[*pi], push, *gx, *gy, *gz, *bar))
                .collect();
            gpu.record_items(&items)
        };

        let append_lm_greedy = |steps: &mut Vec<HyStep>, pipes: &mut Vec<Pipe>, m: u32| -> Result<()> {
            let d = &keep[i_dummy];
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, am) = (
                    &keep[w_out.ci], &keep[w_out.pi], &keep[i_q8], &keep[i_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_argmax],
                );
                let pxm = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, am)?);
                let pscr = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, m, c, p, q8, sa, xm, up, met, am)?);
                let psed = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, m, c, p, q8, sa, xm, up, met, am)?);
                let pres = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, m, c, p, q8, sa, xm, up, met, am)?);
                let pfin = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, m, c, p, q8, sa, xm, up, met, am)?);
                steps.push(HyStep(pxm, pcb.clone(), m, 1, 1, true));
                steps.push(HyStep(pscr, pcb.clone(), 128, 1, 1, true));
                steps.push(HyStep(psed, pcb.clone(), m, 1, 1, true));
                steps.push(HyStep(pres, pcb.clone(), 64, m, 1, true));
                steps.push(HyStep(pfin, pcb, m, 1, 1, true));
            } else if m == 1 {
                let (plm, pulm, gxlm, gylm) = w_out.pipe_decode(
                    gpu, &keep, pipes, i_cur, i_q8, i_sa, i_logits, i_zero_id, i_one_f32, i_dummy, i_tab,
                )?;
                steps.push(HyStep(plm, pulm, gxlm, gylm, 1, true));
                let pam = push_pipe(pipes, pipe_flint_op(gpu, FL_OP_ARGMAX_ROWS, false, &keep[i_logits], d, d, &keep[i_argmax], d, d, d, d)?);
                steps.push(HyStep(pam, q4_op_push(FL_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1, 1, true));
            } else {
                // Non-Q6KP M=4 head (e.g. Q8_0 checkpoint): batched `gemv_q8` (`M=4`) or `qwen4_mm` + `FL_OP_ARGMAX_ROWS`.
                if w_out.canon == Canonical::Q8 {
                    let p = push_pipe(pipes, pipe_q8_m_opt(gpu, m, false, &keep[w_out.ci], &keep[w_out.pi], &keep[i_q8], &keep[i_sa], &keep[i_logits])?);
                    let pc = PcQ8 { n_rows: vocab as u32, n_blocks: (e / 32) as u32, mode: 0 };
                    steps.push(HyStep(p, bytemuck::bytes_of(&pc).to_vec(), (vocab as u32).div_ceil(8), 1, 1, true));
                } else {
                    let ws_buf = if w_out.canon == Canonical::Nvfp4 { &keep[w_out.i_ws] } else { &keep[i_tab] };
                    let p_f16 = push_pipe(pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_F16, false, &keep[i_head_in4], &keep[i_out_norm], &keep[i_cur], d, d, d, d, d)?);
                    steps.push(HyStep(p_f16, q4_op_push(FL_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0), 1, m, 1, true));
                    let p_mm = push_pipe(pipes, pipe_q4_mm_acc(gpu, w_out.mm_fmt(), true, 0, 64, 16, false, &keep[w_out.ci], &keep[w_out.pi], &keep[i_cur], &keep[i_logits], ws_buf, d)?);
                    let pc = PcQ4Mm { m: vocab as u32, n: m, k: e as u32, split_k: 1, hc: 1 };
                    steps.push(HyStep(p_mm, bytemuck::bytes_of(&pc).to_vec(), (vocab as u32).div_ceil(64), 1, 1, true));
                }
                let pam = push_pipe(pipes, pipe_flint_op(gpu, FL_OP_ARGMAX_ROWS, false, &keep[i_logits], d, d, &keep[i_argmax], d, d, d, d)?);
                steps.push(HyStep(pam, q4_op_push(FL_OP_ARGMAX_ROWS, vocab as u32, 0, 0, 0, 0, 0.0, 0.0), 1, m, 1, true));
            }
            Ok(())
        };

        let append_lm_logits_m1 = |steps: &mut Vec<HyStep>, pipes: &mut Vec<Pipe>| -> Result<()> {
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, lg) = (
                    &keep[w_out.ci], &keep[w_out.pi], &keep[i_q8], &keep[i_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
                );
                let pxm = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 1, c, p, q8, sa, xm, up, met, lg)?);
                let pfl = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 1, c, p, q8, sa, xm, up, met, lg)?);
                steps.push(HyStep(pxm, pcb.clone(), 1, 1, 1, true));
                steps.push(HyStep(pfl, pcb, (vocab as u32).div_ceil(4), 1, 1, true));
            } else {
                let (plm, pulm, gxlm, gylm) = w_out.pipe_decode(
                    gpu, &keep, pipes, i_cur, i_q8, i_sa, i_logits, i_zero_id, i_one_f32, i_dummy, i_tab,
                )?;
                steps.push(HyStep(plm, pulm, gxlm, gylm, 1, true));
            }
            Ok(())
        };

        // Build M=1 trunk schedule (shared prefix of cmd_m1_greedy and cmd_m1_logits)
        let mut trunk_steps: Vec<HyStep> = Vec::with_capacity(n_layer * 12 + 8);
        {
            let d = &keep[i_dummy];
            let wf0 = u32::from(layers[0].w_q.needs_f32_act() || layers[0].w_k.needs_f32_act() || layers[0].w_v.needs_f32_act());
            let p0 = push_pipe(
                &mut pipes,
                pipe_flint_op(gpu, FL_OP_RMSNORM_Q, false, &keep[i_h], &keep[layers[0].i_attn_norm], d, &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?,
            );
            trunk_steps.push(HyStep(p0, q4_op_push(FL_OP_RMSNORM_Q, e as u32, wf0, 0, 0, 0, eps, 0.0), 1, 1, 1, false));

            for (il, lyr) in layers.iter().enumerate() {
                let (pq, puq, gxq, gyq) = lyr.w_q.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_q, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                let (pk, puk, gxk, gyk) = lyr.w_k.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_k, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                let (pv, puv, gxv, gyv) = lyr.w_v.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_v, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                trunk_steps.push(HyStep(pq, puq, gxq, gyq, 1, true));
                trunk_steps.push(HyStep(pk, puk, gxk, gyk, 1, false));
                trunk_steps.push(HyStep(pv, puv, gxv, gyv, 1, false));

                let p_qkr = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_QK_NORM_ROPE_KV, false, &keep[i_q], &keep[i_k], &keep[i_v], &keep[lyr.i_qk_norms], &keep[i_kv_pool], &keep[i_frame], d, d)?,
                );
                trunk_steps.push(HyStep(
                    p_qkr,
                    q4_op_push(FL_OP_QK_NORM_ROPE_KV, il as u32, ctx, nh as u32, nkv as u32, 1, eps, cfg.rope_base),
                    ((nh + nkv) as u32).div_ceil(2),
                    1,
                    1,
                    true,
                ));

                let p_a0 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_PART, 0, &[&keep[i_q], &keep[i_kv_pool], &keep[i_part_o], &keep[i_part_ml], &keep[i_frame], d])?,
                );
                let wf_o = u32::from(lyr.w_o.needs_f32_act());
                let p_a1 = push_pipe(
                    &mut pipes,
                    pipe_hy_attn(gpu, HY_ATTN_OP_SPLIT_MERGE, 0, &[&keep[i_part_o], &keep[i_part_ml], &keep[i_q8], &keep[i_sa], &keep[i_cur], d])?,
                );
                trunk_steps.push(HyStep(
                    p_a0,
                    hy_attn_push(il as u32, ctx, nh as u32, nkv as u32, HY_SPLIT_K, 0xFFFF_FFFF, attn_scale, 0.0),
                    HY_SPLIT_K,
                    nkv as u32,
                    1,
                    true,
                ));
                trunk_steps.push(HyStep(
                    p_a1,
                    hy_attn_push(il as u32, ctx, nh as u32, nkv as u32, HY_SPLIT_K, wf_o, attn_scale, 0.0),
                    nh as u32,
                    1,
                    1,
                    true,
                ));

                let (po, puo, gxo, gyo) = lyr.w_o.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_sub, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                trunk_steps.push(HyStep(po, puo, gxo, gyo, 1, true));

                let wf_ffn = u32::from(lyr.w_gate.needs_f32_act() || lyr.w_up.needs_f32_act());
                let p_fn = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &keep[i_h], &keep[i_sub], &keep[lyr.i_ffn_norm], &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?,
                );
                trunk_steps.push(HyStep(p_fn, q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, wf_ffn, 0, 0, 0, eps, 0.0), 1, 1, 1, true));

                let (pg, pug, gxg, gyg) = lyr.w_gate.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_gate, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                let (pu, puu, gxu, gyu) = lyr.w_up.pipe_decode(gpu, &keep, &mut pipes, i_cur, i_q8, i_sa, i_up, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                trunk_steps.push(HyStep(pg, pug, gxg, gyg, 1, true));
                trunk_steps.push(HyStep(pu, puu, gxu, gyu, 1, false));

                let p_sw = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_SWIGLU_Q, false, &keep[i_gate], &keep[i_up], d, d, &keep[i_mid_q8], &keep[i_mid_sa], d, d)?,
                );
                trunk_steps.push(HyStep(
                    p_sw,
                    q4_op_push(FL_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 0, 0, 0.0, 0.0),
                    ((n_ff / 32) as u32).div_ceil(8),
                    1,
                    1,
                    true,
                ));
                if lyr.w_down.needs_f32_act() {
                    let p_swf = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, 1, &keep[i_gate], &keep[i_up], &keep[i_mid_f32], &keep[i_mid_q8], &keep[i_mid_sa], d)?);
                    trunk_steps.pop();
                    trunk_steps.push(HyStep(p_swf, q4_op_push(Q4_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 1, 0, 0.0, 0.0), (n_ff as u32).div_ceil(256), 1, 1, true));
                }

                let (pd, pud, gxd, gyd) = lyr.w_down.pipe_decode(gpu, &keep, &mut pipes, i_mid_f32, i_mid_q8, i_mid_sa, i_sub, i_zero_id, i_one_f32, i_dummy, i_tab)?;
                trunk_steps.push(HyStep(pd, pud, gxd, gyd, 1, true));

                let next_norm = if il + 1 < n_layer { layers[il + 1].i_attn_norm } else { i_out_norm };
                let wf_next = if il + 1 < n_layer {
                    u32::from(layers[il + 1].w_q.needs_f32_act() || layers[il + 1].w_k.needs_f32_act() || layers[il + 1].w_v.needs_f32_act())
                } else {
                    u32::from(w_out.needs_f32_act())
                };
                let p_rn = push_pipe(
                    &mut pipes,
                    pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &keep[i_h], &keep[i_sub], &keep[next_norm], &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?,
                );
                trunk_steps.push(HyStep(p_rn, q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, wf_next, 0, 0, 0, eps, 0.0), 1, 1, 1, true));
            }
        }

        let cmd_m1_greedy = {
            let mut st: Vec<HyStep> = trunk_steps
                .iter()
                .map(|HyStep(pi, p, x, y, z, b)| HyStep(*pi, p.clone(), *x, *y, *z, *b))
                .collect();
            append_lm_greedy(&mut st, &mut pipes, 1)?;
            record(&st, &pipes)?
        };
        let cmd_m1_logits = {
            let mut st = trunk_steps;
            append_lm_logits_m1(&mut st, &mut pipes)?;
            record(&st, &pipes)?
        };

        // Standalone output-head commands (consume `i_h` for M=1 or `i_head_in4` for M=4)
        let wf_out = u32::from(w_out.needs_f32_act());
        let cmd_head_greedy_m1 = {
            let d = &keep[i_dummy];
            let mut st = Vec::with_capacity(8);
            let pn = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_Q, false, &keep[i_h], &keep[i_out_norm], d, &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?);
            st.push(HyStep(pn, q4_op_push(FL_OP_RMSNORM_Q, e as u32, wf_out, 0, 0, 0, eps, 0.0), 1, 1, 1, false));
            append_lm_greedy(&mut st, &mut pipes, 1)?;
            record(&st, &pipes)?
        };
        let cmd_head_greedy_m4 = {
            let d = &keep[i_dummy];
            let mut st = Vec::with_capacity(8);
            let pn = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_Q, false, &keep[i_head_in4], &keep[i_out_norm], d, &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?);
            st.push(HyStep(pn, q4_op_push(FL_OP_RMSNORM_Q, e as u32, wf_out, 0, 0, 0, eps, 0.0), 1, 4, 1, false));
            append_lm_greedy(&mut st, &mut pipes, 4)?;
            record(&st, &pipes)?
        };
        let cmd_head_logits_m1 = {
            let d = &keep[i_dummy];
            let mut st = Vec::with_capacity(4);
            let pn = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_Q, false, &keep[i_h], &keep[i_out_norm], d, &keep[i_cur], &keep[i_q8], &keep[i_sa], d, d)?);
            st.push(HyStep(pn, q4_op_push(FL_OP_RMSNORM_Q, e as u32, wf_out, 0, 0, 0, eps, 0.0), 1, 1, 1, false));
            append_lm_logits_m1(&mut st, &mut pipes)?;
            record(&st, &pipes)?
        };

        let n_cap = HY_PF_CHUNK.min(ctx as usize).max(HY_MAX_BATCH);
        let prefill = if gpu.coopmat.supported {
            Some(HyPrefill::new(
                gpu, cfg, &keep, &layers, i_out_norm, i_kv_pool, i_no_sinks, i_h, i_tab, i_dummy, ctx, n_cap,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            ctx,
            vocab,
            keep,
            _pipes: pipes,
            cmd_m1_greedy,
            cmd_m1_logits,
            cmd_head_greedy_m1,
            cmd_head_greedy_m4,
            cmd_head_logits_m1,
            prefill,
            i_h,
            i_kv_pool,
            kv_slot_bytes: (slot_stride_u32 * 4) as usize,
            i_head_in4,
            i_logits,
            i_argmax,
            i_frame,
            host_emb: vec![0.0f32; e],
            host_pf_emb: vec![0.0f32; n_cap * e],
            host_logits: vec![0.0f32; vocab],
            emb_canon,
            emb_row_bytes,
            live_tokens: Vec::new(),
            live_exact_logits: None,
            live_exact_greedy: None,
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), hy_kv_snapshot_ident(&g.path))),
        })
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, hy_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"HYKS");
        const VERSION: u32 = 1;
        let mut w = Vec::with_capacity(8 * 10);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.cfg.n_layer() as u64,
            self.cfg.head_count_kv as u64,
            self.cfg.head_dim as u64,
            self.kv_slot_bytes as u64,
        ]) {
            put(v);
        }
        w
    }

    /// Persist live KV `[0..live_tokens.len())` atomically to `<path>`.
    pub fn save_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let kv_len = self.live_tokens.len();
        if kv_len < prefix_cache::MIN_ANCHOR_LEN {
            eprintln!("Hy-MT3: kv snapshot skipped: live prefix ({kv_len} tokens) below minimum");
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let n_layer = self.cfg.n_layer() as u64;
        let layer_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
        let layer_bytes = kv_len as u64 * self.kv_slot_bytes as u64;
        let stage_bytes = layer_bytes.max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident))?;
        out.write_all(&(kv_len as u64).to_le_bytes())?;
        out.write_all(bytemuck::cast_slice(&self.live_tokens[..kv_len]))?;
        for l in 0..n_layer {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_pool], l * layer_stride, &stage, 0, layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..layer_bytes as usize])?;
            out.write_all(&buf[..layer_bytes as usize])?;
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Hy-MT3: wrote kv snapshot {} ({kv_len} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a live KV snapshot saved by the previous process.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident);
        let res = (|| -> Result<usize> {
            let mut pos = 0usize;
            let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
                let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
                *pos += n;
                Ok(s)
            };
            ensure!(
                take(&mut pos, header.len())? == header.as_slice(),
                "written for a different model, context or KV geometry"
            );
            let kv_len = u64::from_le_bytes(take(&mut pos, 8)?.try_into()?) as usize;
            ensure!(
                kv_len >= prefix_cache::MIN_ANCHOR_LEN && kv_len <= self.ctx as usize,
                "invalid kv_len={kv_len} (ctx {})",
                self.ctx
            );
            let live_tokens: Vec<u32> = take(&mut pos, kv_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let n_layer = self.cfg.n_layer() as usize;
            let layer_bytes = kv_len * self.kv_slot_bytes;
            let mut layer_slices = Vec::with_capacity(n_layer);
            for _ in 0..n_layer {
                layer_slices.push(take(&mut pos, layer_bytes)?);
            }
            ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

            let layer_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
            for (l, data) in layer_slices.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_pool], l as u64 * layer_stride, data)?;
            }
            self.live_tokens = live_tokens;
            self.live_exact_logits = None;
            self.live_exact_greedy = None;
            Ok(kv_len)
        })();

        match res {
            Ok(kv_len) => {
                eprintln!(
                    "Hy-MT3: restored kv snapshot {} ({kv_len} tokens, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / (1u64 << 20) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Hy-MT3: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    pub fn invalidate_cache(&mut self) {
        self.live_tokens.clear();
        self.live_exact_logits = None;
        self.live_exact_greedy = None;
    }

    pub fn uncached_tokens(&self, ids: &[u32]) -> usize {
        if let Some((n, _)) = &self.live_exact_logits {
            if *n == ids.len() && self.live_tokens.len() >= ids.len() && &self.live_tokens[..ids.len()] == ids {
                return 0;
            }
        }
        let shared = self.live_tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
        ids.len().saturating_sub(shared.min(ids.len().saturating_sub(1)))
    }

    fn embed_host(&mut self, emb_bytes: &[u8], tok: u32) -> Result<()> {
        let tid = tok as usize;
        ensure!(tid < self.vocab, "token id {tid} >= vocab {}", self.vocab);
        let off = tid * self.emb_row_bytes;
        dequant_row(self.emb_canon, &emb_bytes[off..off + self.emb_row_bytes], &mut self.host_emb);
        Ok(())
    }

    fn write_m1_frame(&self, gpu: &Gpu, pos: u32) -> Result<()> {
        let frame = [pos, 0u32, 0u32, 0u32, 32u32, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))
    }

    fn step_m1_greedy_raw(&mut self, gpu: &Gpu, emb_bytes: &[u8], tok: u32, pos: u32) -> Result<u32> {
        self.embed_host(emb_bytes, tok)?;
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&self.host_emb))?;
        self.write_m1_frame(gpu, pos)?;
        gpu.submit_recorded(&self.cmd_m1_greedy)?;
        let mut out = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out[0])
    }

    fn step_m1_logits_raw(&mut self, gpu: &Gpu, emb_bytes: &[u8], tok: u32, pos: u32) -> Result<Vec<f32>> {
        self.embed_host(emb_bytes, tok)?;
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&self.host_emb))?;
        self.write_m1_frame(gpu, pos)?;
        gpu.submit_recorded(&self.cmd_m1_logits)?;
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut self.host_logits))?;
        Ok(self.host_logits.clone())
    }

    /// Pure token-by-token `M = 1` evaluation from cold state (parity oracle for WMMA prefill).
    pub fn eval_logits_m1_serial(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() <= self.ctx as usize, "prompt length {} exceeds context {}", ids.len(), self.ctx);
        self.invalidate_cache();
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;
        let last = ids.len() - 1;
        for (i, &t) in ids[..last].iter().enumerate() {
            let _ = self.step_m1_greedy_raw(gpu, emb_bytes, t, i as u32)?;
        }
        let logits = self.step_m1_logits_raw(gpu, emb_bytes, ids[last], last as u32)?;
        self.live_tokens.extend_from_slice(ids);
        let greedy = sample::argmax(&logits);
        self.live_exact_logits = Some((ids.len(), logits.clone()));
        self.live_exact_greedy = Some((ids.len(), greedy));
        Ok(logits)
    }

    /// Prefill `ids[start..]` into KV starting at `start` (leaves `i_h` holding the final token's hidden state).
    fn prefill_suffix(&mut self, gpu: &Gpu, emb_bytes: &[u8], ids: &[u32], start: usize, want_logits: bool) -> Result<(Option<Vec<f32>>, u32)> {
        let e = self.cfg.n_embd as usize;
        let tail = &ids[start..];
        ensure!(!tail.is_empty(), "empty prefill suffix");

        // Invalidate before writing so an error mid-prefill never leaves a stale prefix record.
        self.live_tokens.truncate(start);
        self.live_exact_logits = None;
        self.live_exact_greedy = None;

        // For greedy chat (`!want_logits`), a 1-token tail runs faster through the static M=1
        // decode graph; for `eval_logits` (`want_logits`), keep the exact same FP16 WMMA path
        // as `eval_logits_batch` so Q=1 and Q>=2 decisions stay batch-invariant (`BAT = 100.0`).
        if (tail.len() == 1 && !want_logits) || self.prefill.is_none() {
            let mut pos = start as u32;
            for &t in &tail[..tail.len() - 1] {
                let _ = self.step_m1_greedy_raw(gpu, emb_bytes, t, pos)?;
                pos += 1;
            }
            let last_t = *tail.last().unwrap();
            let res = if want_logits {
                let l = self.step_m1_logits_raw(gpu, emb_bytes, last_t, pos)?;
                let g = sample::argmax(&l);
                (Some(l), g)
            } else {
                let g = self.step_m1_greedy_raw(gpu, emb_bytes, last_t, pos)?;
                (None, g)
            };
            self.live_tokens.extend_from_slice(tail);
            if let Some(ref l) = res.0 {
                self.live_exact_logits = Some((ids.len(), l.clone()));
            }
            self.live_exact_greedy = Some((ids.len(), res.1));
            return Ok(res);
        }

        let n_cap = self.prefill.as_ref().unwrap().n_cap;
        let mut cur = start;
        while cur < ids.len() {
            let end = (cur + n_cap).min(ids.len());
            let chunk = &ids[cur..end];
            for (ti, &tok) in chunk.iter().enumerate() {
                let tid = tok as usize;
                ensure!(tid < self.vocab, "token id {tid} >= vocab {}", self.vocab);
                let off = tid * self.emb_row_bytes;
                dequant_row(self.emb_canon, &emb_bytes[off..off + self.emb_row_bytes], &mut self.host_pf_emb[ti * e..(ti + 1) * e]);
            }
            let pf = self.prefill.as_mut().unwrap();
            gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..chunk.len() * e]))?;
            pf.run_chunk(gpu, cur as u32, chunk.len())?;
            cur = end;
        }

        let res = if want_logits {
            gpu.submit_recorded(&self.cmd_head_logits_m1)?;
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut self.host_logits))?;
            let l = self.host_logits.clone();
            let g = sample::argmax(&l);
            (Some(l), g)
        } else {
            gpu.submit_recorded(&self.cmd_head_greedy_m1)?;
            let mut out = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
            (None, out[0])
        };

        self.live_tokens.extend_from_slice(tail);
        if let Some(ref l) = res.0 {
            self.live_exact_logits = Some((ids.len(), l.clone()));
        }
        self.live_exact_greedy = Some((ids.len(), res.1));
        Ok(res)
    }

    pub fn prime_prefix(&mut self, gpu: &Gpu, g: &Gguf, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        ensure!(prefix.len() <= self.ctx as usize, "prefix length {} exceeds context {}", prefix.len(), self.ctx);
        let shared = self.live_tokens.iter().zip(prefix).take_while(|(a, b)| a == b).count();
        if shared == prefix.len() {
            return Ok(shared);
        }
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;
        let _ = self.prefill_suffix(gpu, emb_bytes, prefix, shared, false)?;
        Ok(shared)
    }

    pub fn eval_logits(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() <= self.ctx as usize, "prompt length {} exceeds context {}", ids.len(), self.ctx);
        if let Some((n, ref logits)) = self.live_exact_logits {
            if n == ids.len() && self.live_tokens.len() >= ids.len() && &self.live_tokens[..ids.len()] == ids {
                return Ok((logits.clone(), ids.len()));
            }
        }
        let shared = self.live_tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let start = shared.min(ids.len() - 1);
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;
        let (logits, _) = self.prefill_suffix(gpu, emb_bytes, ids, start, true)?;
        Ok((logits.unwrap(), start))
    }

    /// Read-only segmented multi-question evaluation (`/v1/decisions` & `/v1/systemone`).
    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        for s in suffixes {
            if prefix.len() + s.len() > self.ctx as usize {
                bail!("prefix + suffix length {} exceeds context {}", prefix.len() + s.len(), self.ctx);
            }
        }
        if prefix.is_empty() || self.prefill.is_none() {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut first_hit = 0usize;
            for (i, s) in suffixes.iter().enumerate() {
                let mut full = Vec::with_capacity(prefix.len() + s.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(s);
                let (l, h) = self.eval_logits(gpu, g, &full)?;
                if i == 0 {
                    first_hit = h;
                }
                out.push(l);
            }
            return Ok((out, first_hit));
        }

        let prefix_hit = self.prime_prefix(gpu, g, prefix)?;
        let pos0 = prefix.len();
        let n_cap = self.prefill.as_ref().unwrap().n_cap;
        let eff_cap = n_cap.min(self.ctx as usize - pos0);

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        let mut cur_sub: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        for (i, suf) in suffixes.iter().enumerate() {
            if suf.len() > eff_cap {
                seq_indices.push(i);
                continue;
            }
            if (!cur_sub.is_empty() && cur_toks + suf.len() > eff_cap) || cur_sub.len() >= HY_MAX_SEGS {
                batches.push(std::mem::take(&mut cur_sub));
                cur_toks = 0;
            }
            cur_sub.push(i);
            cur_toks += suf.len();
        }
        if !cur_sub.is_empty() {
            batches.push(cur_sub);
        }

        let e = self.cfg.n_embd as usize;
        let row_bytes = (e * 4) as u64;
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;

        // Prefix `[0..pos0)` remains read-only; suffix KV slots `[pos0..)` are scratch.
        self.live_tokens.truncate(pos0);
        self.live_exact_logits = None;
        self.live_exact_greedy = None;

        for batch in batches {
            let n_segs = batch.len();
            let sub_n: usize = batch.iter().map(|&i| suffixes[i].len()).sum();
            let mut max_seg_len = 0u32;
            let mut frame = vec![0u32; 8 + sub_n + n_segs * 4];
            frame[0] = pos0 as u32;
            frame[1] = 0;
            frame[2] = 0;
            frame[3] = (sub_n as u32) | 0x4000_0000;
            frame[4] = 32;
            frame[5] = n_segs as u32;
            frame[6] = (8 + sub_n) as u32;
            frame[7] = 0;

            let mut cur_off = 0usize;
            let mut end_tok_of = Vec::with_capacity(n_segs);
            for (si, &orig_idx) in batch.iter().enumerate() {
                let suf = suffixes[orig_idx];
                max_seg_len = max_seg_len.max(suf.len() as u32);
                let stab = 8 + sub_n + si * 4;
                frame[stab] = cur_off as u32;
                frame[stab + 1] = suf.len() as u32;
                for (lt, &tok) in suf.iter().enumerate() {
                    let tid = tok as usize;
                    ensure!(tid < self.vocab, "token id {tid} >= vocab {}", self.vocab);
                    let off = tid * self.emb_row_bytes;
                    let t_idx = cur_off + lt;
                    dequant_row(self.emb_canon, &emb_bytes[off..off + self.emb_row_bytes], &mut self.host_pf_emb[t_idx * e..(t_idx + 1) * e]);
                    frame[8 + t_idx] = (pos0 + lt) as u32;
                }
                cur_off += suf.len();
                end_tok_of.push(cur_off - 1);
            }

            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..sub_n * e]))?;
                pf.run_segmented(gpu, sub_n, n_segs as u32, max_seg_len, &frame)?;
            }

            for (&orig_idx, &end_tok) in batch.iter().zip(end_tok_of.iter()) {
                let pf_h = &self.prefill.as_ref().unwrap().bufs[self.prefill.as_ref().unwrap().i_pf_h];
                let copy = [Item::Copy(pf_h, (end_tok as u64) * row_bytes, &self.keep[self.i_h], 0, row_bytes)];
                gpu.run_items(&copy, 1)?;
                gpu.submit_recorded(&self.cmd_head_logits_m1)?;
                gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut self.host_logits))?;
                results[orig_idx] = Some(self.host_logits.clone());
            }
        }

        for i in seq_indices {
            let mut full = Vec::with_capacity(pos0 + suffixes[i].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[i]);
            let (l, _) = self.eval_logits(gpu, g, &full)?;
            results[i] = Some(l);
        }

        Ok((results.into_iter().map(|r| r.unwrap()).collect(), prefix_hit))
    }

    /// Score `rows` hidden vectors from `pf_h[tok_indices]` in batches of `<= 4` via `cmd_head_greedy_m4` / `m1`.
    fn score_pf_rows_greedy(&self, gpu: &Gpu, tok_indices: &[usize]) -> Result<Vec<u32>> {
        let e = self.cfg.n_embd as usize;
        let row_bytes = (e * 4) as u64;
        let pf = self.prefill.as_ref().expect("prefill");
        let pf_h = &pf.bufs[pf.i_pf_h];
        let mut out = Vec::with_capacity(tok_indices.len());
        let mut off = 0usize;
        while off < tok_indices.len() {
            let rem = tok_indices.len() - off;
            if rem == 1 {
                let copy = [Item::Copy(pf_h, (tok_indices[off] as u64) * row_bytes, &self.keep[self.i_h], 0, row_bytes)];
                gpu.run_items(&copy, 1)?;
                gpu.submit_recorded(&self.cmd_head_greedy_m1)?;
                let mut tok = [0u32; 1];
                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok))?;
                out.push(tok[0]);
                off += 1;
            } else {
                let cnt = rem.min(4);
                let mut copies = Vec::with_capacity(4);
                for m in 0..4 {
                    let src_tok = tok_indices[off + m.min(cnt - 1)];
                    copies.push(Item::Copy(pf_h, (src_tok as u64) * row_bytes, &self.keep[self.i_head_in4], (m as u64) * row_bytes, row_bytes));
                }
                gpu.run_items(&copies, 1)?;
                gpu.submit_recorded(&self.cmd_head_greedy_m4)?;
                let mut toks = [0u32; 4];
                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut toks))?;
                out.extend_from_slice(&toks[..cnt]);
                off += cnt;
            }
        }
        Ok(out)
    }

    /// Concurrent greedy translation batch (`1..=16` rows sharing `--ctx`, optional shared instruction prefix).
    pub fn translate_batch(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        requests: &[(&[u32], usize)],
        mut emit: impl FnMut(usize, u32) -> bool,
    ) -> Result<()> {
        ensure!((1..=HY_MAX_BATCH).contains(&requests.len()), "invalid translation batch");
        ensure!(self.prefill.is_some(), "batched translation requires cooperative matrix prefill");
        let mut used = 0usize;
        let mut bases = Vec::with_capacity(requests.len());
        for &(prompt, limit) in requests {
            ensure!(!prompt.is_empty() && limit > 0 && prompt.iter().all(|&t| (t as usize) < self.vocab), "invalid translation prompt or limit");
            bases.push(used as u32);
            used = used.saturating_add(prompt.len()).saturating_add(limit);
            ensure!(used <= self.ctx as usize, "translation batch exceeds context");
        }
        self.invalidate_cache();

        let n_cap = self.prefill.as_ref().unwrap().n_cap;
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;
        let e = self.cfg.n_embd as usize;

        let reference = requests[0].0;
        let mut shared = reference.len() - 1;
        for &(prompt, _) in &requests[1..] {
            shared = shared.min(prompt.len() - 1);
            shared = reference[..shared].iter().zip(prompt).take_while(|(a, b)| a == b).count();
        }
        if shared < 16 || requests.len() < 3 || requests.iter().any(|(p, _)| p.len() - shared > n_cap) {
            shared = 0;
        }
        if shared > 0 {
            let _ = self.prefill_suffix(gpu, emb_bytes, &reference[..shared], 0, false)?;
            self.invalidate_cache();
        }

        let prompts: Vec<&[u32]> = requests.iter().map(|&(p, _)| &p[shared..]).collect();
        let mut active = Vec::new();
        let mut tokens = Vec::new();
        let mut slots: Vec<[u32; 2]> = Vec::new();

        let mut start = 0usize;
        while start < prompts.len() {
            let mut end = start + 1;
            let mut total = prompts[start].len();
            while end < prompts.len() && total + prompts[end].len() <= n_cap {
                total += prompts[end].len();
                end += 1;
            }

            let first: Vec<u32> = if shared == 0 && end == start + 1 && prompts[start].len() > n_cap {
                // Long relocated prompt (`> n_cap`): chunked relocated prefill at `bases[start]`.
                let row_p = prompts[start];
                let base_b = bases[start];
                let mut off = 0usize;
                let mut last_len = 0usize;
                while off < row_p.len() {
                    let c_end = (off + n_cap).min(row_p.len());
                    let ch = &row_p[off..c_end];
                    let mut pairs = Vec::with_capacity(ch.len());
                    for (lt, &tok) in ch.iter().enumerate() {
                        let b_off = (tok as usize) * self.emb_row_bytes;
                        dequant_row(self.emb_canon, &emb_bytes[b_off..b_off + self.emb_row_bytes], &mut self.host_pf_emb[lt * e..(lt + 1) * e]);
                        pairs.push([base_b, (off + lt) as u32]);
                    }
                    let pf = self.prefill.as_mut().unwrap();
                    gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..ch.len() * e]))?;
                    pf.run_relocated_prefill(gpu, &pairs, 0)?;
                    last_len = ch.len();
                    off = c_end;
                }
                self.score_pf_rows_greedy(gpu, &[last_len - 1])?
            } else {
                let mut pairs = Vec::with_capacity(total);
                let mut ends = Vec::with_capacity(end - start);
                let mut cur = 0usize;
                for r in start..end {
                    let suf = prompts[r];
                    let base_b = bases[r];
                    for (lt, &tok) in suf.iter().enumerate() {
                        let b_off = (tok as usize) * self.emb_row_bytes;
                        let idx = cur + lt;
                        dequant_row(self.emb_canon, &emb_bytes[b_off..b_off + self.emb_row_bytes], &mut self.host_pf_emb[idx * e..(idx + 1) * e]);
                        pairs.push([base_b, (shared + lt) as u32]);
                    }
                    cur += suf.len();
                    ends.push(cur - 1);
                }
                {
                    let pf = self.prefill.as_mut().unwrap();
                    gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..total * e]))?;
                    pf.run_relocated_prefill(gpu, &pairs, shared as u32)?;
                }
                self.score_pf_rows_greedy(gpu, &ends)?
            };

            for (i, token) in (start..end).zip(first) {
                if emit(i, token) && requests[i].1 > 1 {
                    active.push(i);
                    tokens.push(token);
                    slots.push([bases[i], requests[i].0.len() as u32]);
                }
            }
            start = end;
        }

        let mut generated = 1usize;
        while !active.is_empty() {
            let b = tokens.len();
            for (bi, &tok) in tokens.iter().enumerate() {
                let b_off = (tok as usize) * self.emb_row_bytes;
                dequant_row(self.emb_canon, &emb_bytes[b_off..b_off + self.emb_row_bytes], &mut self.host_pf_emb[bi * e..(bi + 1) * e]);
            }
            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..b * e]))?;
                pf.run_batch_rows(gpu, &self.keep, &slots, shared as u32)?;
            }
            let row_indices: Vec<usize> = (0..b).collect();
            let next = self.score_pf_rows_greedy(gpu, &row_indices)?;
            generated += 1;
            let mut keep_rows = 0usize;
            for (row, token) in next.into_iter().enumerate() {
                let i = active[row];
                if emit(i, token) && generated < requests[i].1 {
                    active[keep_rows] = i;
                    tokens[keep_rows] = token;
                    slots[keep_rows] = [bases[i], slots[row][1] + 1];
                    keep_rows += 1;
                }
            }
            active.truncate(keep_rows);
            tokens.truncate(keep_rows);
            slots.truncate(keep_rows);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        if max_new == 0 {
            return Ok((0, 0));
        }
        let ctx_cap = self.ctx as usize;
        ensure!(ids.len() < ctx_cap, "prompt length {} exceeds context capacity {ctx_cap}", ids.len());

        let (scfg, seed) = match sample {
            Some((c, s)) => (c.clone(), s),
            None => (SampleCfg::greedy(), 1),
        };
        let greedy = scfg.is_greedy_plain();
        let mut rng = Rng::new(seed);
        let mut presence = sample::PresencePenalty::new(scfg.presence_penalty, self.vocab);
        let emb_bytes = g.tensor_bytes("token_embd.weight")?;

        // 1. Exact prompt cache hit, shared prefix reuse, or cold WMMA prefill
        let (mut pending, cached_tokens) = if greedy
            && self.live_exact_greedy.is_some_and(|(n, _)| n == ids.len())
            && self.live_tokens.len() >= ids.len()
            && &self.live_tokens[..ids.len()] == ids
        {
            self.live_tokens.truncate(ids.len());
            (self.live_exact_greedy.unwrap().1, ids.len())
        } else if !greedy
            && self.live_exact_logits.as_ref().is_some_and(|(n, _)| *n == ids.len())
            && self.live_tokens.len() >= ids.len()
            && &self.live_tokens[..ids.len()] == ids
        {
            self.live_tokens.truncate(ids.len());
            let l = &self.live_exact_logits.as_ref().unwrap().1;
            (sample::sample_penalized(l, &scfg, &mut rng, &presence), ids.len())
        } else {
            let shared = self.live_tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
            let start = shared.min(ids.len() - 1);
            let (logits_opt, greedy_tok) = self.prefill_suffix(gpu, emb_bytes, ids, start, !greedy)?;
            let first = if greedy {
                greedy_tok
            } else {
                sample::sample_penalized(logits_opt.as_ref().unwrap(), &scfg, &mut rng, &presence)
            };
            (first, start)
        };

        let mut pos = ids.len() as u32;
        let mut emitted = 0usize;

        // Optional explicit `"prediction"` (`BurstEdit`) speculative burst verification (`M <= 8`, zero rollback cost!)
        let mut burst = if greedy && prediction_tokens.is_some() && self.prefill.is_some() {
            Some(ShadowBurstDrafter::new(ids, prediction_tokens, shadow_views))
        } else {
            None
        };

        while emitted < max_new && (pos as usize) < ctx_cap {
            if let Some(ref mut bd) = burst {
                let rem = (max_new - emitted).min(ctx_cap - pos as usize);
                if rem >= 3 {
                    if let Some(prop) = bd.propose(pending, (rem - 1).min(7)) {
                        let d = prop.tokens.len().min(rem - 1).min(7);
                        if d >= 2 {
                            let e = self.cfg.n_embd as usize;
                            let mut batch = Vec::with_capacity(1 + d);
                            batch.push(pending);
                            batch.extend_from_slice(&prop.tokens[..d]);
                            for (bi, &tok) in batch.iter().enumerate() {
                                let b_off = (tok as usize) * self.emb_row_bytes;
                                dequant_row(self.emb_canon, &emb_bytes[b_off..b_off + self.emb_row_bytes], &mut self.host_pf_emb[bi * e..(bi + 1) * e]);
                            }
                            {
                                let pf = self.prefill.as_mut().unwrap();
                                gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&self.host_pf_emb[..batch.len() * e]))?;
                                pf.run_chunk(gpu, pos, batch.len())?;
                            }
                            let indices: Vec<usize> = (0..batch.len()).collect();
                            let preds = self.score_pf_rows_greedy(gpu, &indices)?;
                            let mut accepted = 0usize;
                            let mut halted = false;
                            emitted += 1;
                            if !sink(pending) || emitted >= max_new {
                                self.live_tokens.push(pending);
                                break;
                            }
                            self.live_tokens.push(pending);
                            bd.push_committed(&[pending]);
                            for j in 0..d {
                                if batch[1 + j] == preds[j] {
                                    accepted += 1;
                                    emitted += 1;
                                    self.live_tokens.push(batch[1 + j]);
                                    bd.push_committed(&[batch[1 + j]]);
                                    if !sink(batch[1 + j]) || emitted >= max_new {
                                        halted = true;
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            bd.record_outcome(&prop, accepted, preds[accepted]);
                            if halted {
                                break;
                            }
                            pos += (1 + accepted) as u32;
                            pending = preds[accepted];
                            continue;
                        }
                    }
                }
            }

            emitted += 1;
            let keep_going = sink(pending);
            if !keep_going || emitted >= max_new || (pos as usize) >= ctx_cap {
                break;
            }
            if let Some(ref mut bd) = burst {
                bd.push_committed(&[pending]);
            }
            if greedy {
                let next = self.step_m1_greedy_raw(gpu, emb_bytes, pending, pos)?;
                self.live_tokens.push(pending);
                pending = next;
            } else {
                presence.record(pending);
                let logits = self.step_m1_logits_raw(gpu, emb_bytes, pending, pos)?;
                self.live_tokens.push(pending);
                pending = sample::sample_penalized(&logits, &scfg, &mut rng, &presence);
            }
            pos += 1;
        }

        // Preserve exact prompt prefix cache (`live_tokens[..ids.len()]` + prompt logits/greedy)
        // AND keep any appended assistant tokens in `live_tokens` so multi-turn follow-ups reuse them too!
        Ok((emitted, cached_tokens))
    }
}
