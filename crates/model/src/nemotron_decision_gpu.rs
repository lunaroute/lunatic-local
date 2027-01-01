//! GPU forward-pass engine for NVIDIA Nemotron 3.5 Decision 8B (`mistral3` bidirectional Ministral-3).
//!
//! Uses quantized `.qsc` sidecar matmuls (`qwen4_mm` with F32 accumulation), YaRN RoPE +
//! Llama-4 per-position query temperature scaling (`nemotron_decision_ops`), and arbitrary
//! multi-segment bidirectional FlashAttention-2 (`nemotron_decision_attn`).

use crate::flint::read_weight_scale_scalar;
use crate::moe_stream::HostEmbTable;
use crate::nemotron_decision::{yarn_inv_freqs, DecisionSegment, NemotronDecisionConfig};
use anyhow::{bail, Context, Result};
use gguf::Gguf;
use kernels::inkling::{pipe_gemm_kq, PcGemm};
use kernels::nemotron_decision::{
    attn_br, nd_op_push, pipe_nd_attn, pipe_nd_op, PcNdAttn, ND_OP_GATHER_NORM_F16,
    ND_OP_RES_ADD_RMSNORM_F16, ND_OP_RMSNORM_F16, ND_OP_ROPE_QK_F16, ND_OP_SWIGLU_F16,
};
use kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_acc_grid, q4_op_push, PcQ4Mm};
use kernels::tables_u32;
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::ops::Range;
use vk::{Buf, Gpu, Item, Pipe, RecordedChain};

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

fn projection_windows(
    mut streams: Vec<(u64, u64)>,
    page: u64,
    limit: u64,
    file_len: u64,
) -> Vec<Range<u64>> {
    streams.sort_unstable_by_key(|&(off, _)| off);
    let mut windows: Vec<Range<u64>> = Vec::new();
    for (off, len) in streams {
        let start = off / page * page;
        let end = (off + len.next_multiple_of(4)).next_multiple_of(page).min(file_len);
        if let Some(last) = windows.last_mut() {
            let joined_end = last.end.max(end);
            // Include at most one page of padding to avoid one parent per tensor.
            if start <= last.end.saturating_add(page) && joined_end - last.start <= limit {
                last.end = joined_end;
                continue;
            }
        }
        windows.push(start..end);
    }
    windows
}

struct ProjectionSidecar<'a> {
    sc: &'a Sidecar,
    windows: Vec<Range<u64>>,
}

impl<'a> ProjectionSidecar<'a> {
    fn new(gpu: &Gpu, sc: &'a Sidecar, layers: u32) -> Self {
        let windows = if cfg!(target_os = "macos") {
            let streams = sc.tensors().iter().filter(|e| {
                let Some((layer, suffix)) = e.name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
                    return false;
                };
                layer.parse::<u32>().is_ok_and(|n| n < layers)
                    && matches!(suffix, "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                        | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight")
            }).flat_map(|e| [(e.codes_off, e.codes_len), (e.params_off, e.params_len)])
                .filter(|&(_, len)| len != 0).collect();
            let page = gpu.min_import_align();
            let limit = gpu.max_mem_alloc_size.min(4_u64 << 30) / page * page;
            projection_windows(streams, page, limit, sc.raw_bytes().len() as u64)
        } else {
            Vec::new()
        };
        Self { sc, windows }
    }

    fn upload(&self, gpu: &Gpu, off: u64, bytes: &[u8]) -> Result<Buf> {
        if let Some(r) = self.windows.iter().find(|r| r.start <= off && off + bytes.len() as u64 <= r.end) {
            kernels::upload_sidecar_stream_window(gpu, self.sc, r.clone(), off, bytes)
        } else {
            kernels::upload_sidecar_stream(gpu, self.sc, off, bytes)
        }
    }
}

#[cfg(test)]
#[test]
fn projection_imports_cover_streams_without_covering_host_tables() {
    let streams = vec![(832, 32), (64, 80), (896, 32), (144, 96), (256, 128), (802, 14)];
    let windows = projection_windows(streams.clone(), 16, 192, 928);
    assert_eq!(windows, [64..240, 256..384, 800..864, 896..928]);
    for (off, len) in streams {
        assert!(windows.iter().any(|w| w.start <= off && w.end >= off + len.next_multiple_of(4)));
    }
}

/// Intel Xe int8 XMX dense-GEMM path (`gemm_kq_xmx` t64 with per-32-block Q8 activations,
/// `LUNATIC_DECIDER_INT8=0` opts out). The tile is fixed at 64x64 for every batch size and each
/// output's k-loop is independent of `n_tok`, so Q=1 and Q=N keep the exact batch invariance.
fn decider_int8(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos")
        && gpu.coop_mat_i8_xmx
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true)
}

fn int8_xmx_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Q8 | Canonical::Iq4Xs)
}

struct NdMmPipe {
    pi: usize,
    bm: u32,
    bn: u32,
    swap: bool,
    i8: bool,
}

struct NdDenseW {
    ci: usize,
    pi: usize,
    i_ws: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl NdDenseW {
    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        weights: &ProjectionSidecar<'_>,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
    ) -> Result<Self> {
        let sc = weights.sc;
        let entry = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
        let ci = keep.len();
        keep.push(weights.upload(gpu, entry.codes_off, sc.codes(entry))?);
        let pi = if entry.params_len > 0 {
            let i = keep.len();
            keep.push(weights.upload(gpu, entry.params_off, sc.params(entry))?);
            i
        } else {
            i_dummy
        };
        sc.advise_dontneed(entry);
        let k = entry.dims[0] as u32;
        let rows = entry.dims.get(1).copied().unwrap_or(1) as u32;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        Ok(Self { ci, pi, i_ws, canon: entry.canonical, k, rows })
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
        x_q8: Option<(&Buf, &Buf)>,
    ) -> Result<NdMmPipe> {
        let swap = !cfg!(target_os = "macos")
            && gpu.coop_mat_i8_xmx
            && std::env::var("LUNATIC_DECIDER_SWAP").map(|v| v != "0").unwrap_or(true);
        if decider_int8(gpu) && int8_xmx_canon(self.canon) && self.k % 256 == 0 {
            if let Some((xq8, xsa)) = x_q8 {
                let p = pipe_gemm_kq(gpu, self.canon, &keep[self.ci], &keep[self.pi], xq8, xsa, y_buf)?;
                pipes.push(p);
                return Ok(NdMmPipe { pi: pipes.len() - 1, bm: 64, bn: 64, swap, i8: true });
            }
        }
        let fmt = canonical_mm_fmt(self.canon);
        let aux = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else {
            &keep[i_tab]
        };
        let dummy = &keep[i_dummy];
        // Lock a single consistent (64x64) tile across all batch sizes so Q=1 and Q=N
        // share identical FP16 accumulation trees (0.000000 JevBench BAT invariance). Intel Xe
        // may dispatch the grid token-tile-major (`SWAP_GRID`), which only reorders workgroups
        // and keeps each output's accumulation tree unchanged.
        let (bm, bn) = (64u32, 64u32);
        let p = pipe_q4_mm_acc_grid(
            gpu, fmt, true, 0, bm, bn, false, swap, &keep[self.ci], &keep[self.pi], x_buf, y_buf,
            aux, dummy,
        )?;
        pipes.push(p);
        Ok(NdMmPipe { pi: pipes.len() - 1, bm, bn, swap, i8: false })
    }
}

struct NdLayerW {
    i_attn_norm: usize,
    i_ffn_norm: usize,
    w_q: NdDenseW,
    w_k: NdDenseW,
    w_v: NdDenseW,
    w_o: NdDenseW,
    w_gate: NdDenseW,
    w_up: NdDenseW,
    w_down: NdDenseW,
}

enum OpTemplate {
    Mm {
        pi: usize,
        bm: u32,
        bn: u32,
        m: u32,
        k: u32,
        bar: bool,
        swap: bool,
        i8: bool,
    },
    /// Per-32-block Q8 activation quantization (`VIT_OP_QUANT_Q8`) for the int8 XMX GEMMs.
    Quant {
        pi: usize,
        k: u32,
        bar: bool,
    },
    Op {
        pi: usize,
        push: Vec<u8>,
        gx: u32,
        gy_mode: GyMode,
        bar: bool,
    },
    Attn {
        pi: usize,
        bar: bool,
    },
}

#[derive(Clone, Copy)]
enum GyMode {
    Tokens,
    Readouts,
}

struct NdWorkspace {
    cap_n: usize,
    cap_segs: usize,
    cap_b: usize,
    bufs: Vec<Buf>,
    i_h: usize,
    i_pos: usize,
    i_segs: usize,
    i_ro_pos: usize,
    i_ro_f32: usize,
    pipes: Vec<Pipe>,
    steps: Vec<OpTemplate>,
    cached_key: Option<(u32, u32, u32, u32)>,
    /// Chained (watchdog-sized) submissions rather than one giant command buffer: a single queue
    /// submit longer than the Xe job watchdog (~5 s on the power_saving iGPU) resets the device
    /// (a 1,628-token state takes ~6.4 s, a 2,228-token state ~11.4 s).
    cached_cmd: Option<RecordedChain>,
}

impl NdWorkspace {
    fn build(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        keep: &[Buf],
        layers: &[NdLayerW],
        i_dummy: usize,
        i_tab: usize,
        i_inv_freq: usize,
        i_out_norm: usize,
        yarn_attn_factor: f32,
        cap_n: usize,
        cap_segs: usize,
        cap_b: usize,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let qd = cfg.q_dim() as usize;
        let kvd = cfg.kv_dim() as usize;
        let ff = cfg.n_ff as usize;

        let mut bufs = Vec::with_capacity(20);
        let i_h = alloc_f32(&mut bufs, gpu, cap_n * e)?;
        let i_sub = alloc_f32(&mut bufs, gpu, cap_n * e)?;
        let i_xn = alloc_u32(&mut bufs, gpu, cap_n * (e / 2))?;
        let i_q32 = alloc_f32(&mut bufs, gpu, cap_n * qd)?;
        let i_k32 = alloc_f32(&mut bufs, gpu, cap_n * kvd)?;
        let i_v32 = alloc_f32(&mut bufs, gpu, cap_n * kvd)?;
        let i_q16 = alloc_u32(&mut bufs, gpu, cap_n * (qd / 2))?;
        let i_k16 = alloc_u32(&mut bufs, gpu, cap_n * (kvd / 2))?;
        let i_v16 = alloc_u32(&mut bufs, gpu, cap_n * (kvd / 2))?;
        let i_attn16 = alloc_u32(&mut bufs, gpu, cap_n * (qd / 2))?;
        let i_ff0 = alloc_f32(&mut bufs, gpu, cap_n * ff)?;
        let i_ff1 = alloc_f32(&mut bufs, gpu, cap_n * ff)?;
        let i_ff16 = alloc_u32(&mut bufs, gpu, cap_n * (ff / 2))?;
        let i_pos = alloc_u32(&mut bufs, gpu, cap_n)?;
        let i_segs = alloc_bytes(&mut bufs, gpu, (cap_segs * std::mem::size_of::<DecisionSegment>()) as u64)?;
        let i_ro_pos = alloc_u32(&mut bufs, gpu, cap_b)?;
        let i_ro_f16 = alloc_u32(&mut bufs, gpu, cap_b * (e / 2))?;
        let i_ro_f32 = alloc_f32(&mut bufs, gpu, cap_b * e)?;
        let use_i8 = decider_int8(gpu);
        let i_q8_xn = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * e) as u64 } else { 4 })?;
        let i_sa_xn = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (e / 32).max(1) } else { 1 })?;
        let i_q8_at = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * qd) as u64 } else { 4 })?;
        let i_sa_at = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (qd / 32).max(1) } else { 1 })?;
        let i_q8_ff = alloc_bytes(&mut bufs, gpu, if use_i8 { (cap_n * ff) as u64 } else { 4 })?;
        let i_sa_ff = alloc_f32(&mut bufs, gpu, if use_i8 { cap_n * (ff / 32).max(1) } else { 1 })?;

        let mut pipes = Vec::with_capacity(layers.len() * 20 + 8);
        let mut steps = Vec::with_capacity(layers.len() * 14 + 4);
        let d = &keep[i_dummy];
        let nh = cfg.n_head;
        let nkv = cfg.n_kv;
        let hd = cfg.head_dim;
        let rope_pairs = cfg.rope_dims / 2;

        // Initial layer 0 RMSNorm
        {
            let p = pipe_nd_op(
                gpu,
                ND_OP_RMSNORM_F16,
                &bufs[i_h],
                &keep[layers[0].i_attn_norm],
                &bufs[i_xn],
                d,
                d,
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Tokens,
                bar: false,
            });
        }

        let q_xn = use_i8.then(|| (&bufs[i_q8_xn], &bufs[i_sa_xn]));
        let q_at = use_i8.then(|| (&bufs[i_q8_at], &bufs[i_sa_at]));
        let q_ff = use_i8.then(|| (&bufs[i_q8_ff], &bufs[i_sa_ff]));
        let (mut p_q_xn, mut p_q_at, mut p_q_ff) = (0usize, 0usize, 0usize);
        if use_i8 {
            pipes.push(pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &bufs[i_xn], &bufs[i_q8_xn], &bufs[i_sa_xn], d, d, d, d, d)?);
            p_q_xn = pipes.len() - 1;
            pipes.push(pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &bufs[i_attn16], &bufs[i_q8_at], &bufs[i_sa_at], d, d, d, d, d)?);
            p_q_at = pipes.len() - 1;
            pipes.push(pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &bufs[i_ff16], &bufs[i_q8_ff], &bufs[i_sa_ff], d, d, d, d, d)?);
            p_q_ff = pipes.len() - 1;
        }

        for (il, lyr) in layers.iter().enumerate() {
            let pq = lyr.w_q.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_xn], &bufs[i_q32], q_xn)?;
            let pk = lyr.w_k.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_xn], &bufs[i_k32], q_xn)?;
            let pv = lyr.w_v.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_xn], &bufs[i_v32], q_xn)?;
            if pq.i8 || pk.i8 || pv.i8 {
                steps.push(OpTemplate::Quant { pi: p_q_xn, k: cfg.n_embd, bar: true });
            }
            for (r, w, bar) in [(&pq, &lyr.w_q, true), (&pk, &lyr.w_k, false), (&pv, &lyr.w_v, false)] {
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: w.rows, k: w.k, bar, swap: r.swap, i8: r.i8 });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_ROPE_QK_F16,
                    &bufs[i_q32],
                    &bufs[i_k32],
                    &bufs[i_v32],
                    &bufs[i_q16],
                    &bufs[i_k16],
                    &bufs[i_v16],
                    &bufs[i_pos],
                    &keep[i_inv_freq],
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(
                        ND_OP_ROPE_QK_F16,
                        nh,
                        nkv,
                        hd,
                        rope_pairs,
                        cfg.rope_orig_ctx,
                        cfg.attn_temp_scale,
                        yarn_attn_factor,
                    ),
                    gx: nh + 2 * nkv,
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            {
                let p = pipe_nd_attn(
                    gpu,
                    hd,
                    &bufs[i_q16],
                    &bufs[i_k16],
                    &bufs[i_v16],
                    &bufs[i_attn16],
                    &bufs[i_segs],
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Attn {
                    pi: pipes.len() - 1,
                    bar: true,
                });
            }

            {
                let r = lyr.w_o.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_attn16], &bufs[i_sub], q_at)?;
                if r.i8 {
                    steps.push(OpTemplate::Quant { pi: p_q_at, k: cfg.q_dim(), bar: true });
                }
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: lyr.w_o.rows, k: lyr.w_o.k, bar: true, swap: r.swap, i8: r.i8 });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_RES_ADD_RMSNORM_F16,
                    &bufs[i_h],
                    &bufs[i_sub],
                    &keep[lyr.i_ffn_norm],
                    &bufs[i_xn],
                    d,
                    d,
                    d,
                    d,
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                    gx: 1,
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            {
                let pg = lyr.w_gate.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_xn], &bufs[i_ff0], q_xn)?;
                let pu = lyr.w_up.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_xn], &bufs[i_ff1], q_xn)?;
                if pg.i8 || pu.i8 {
                    steps.push(OpTemplate::Quant { pi: p_q_xn, k: cfg.n_embd, bar: true });
                }
                steps.push(OpTemplate::Mm { pi: pg.pi, bm: pg.bm, bn: pg.bn, m: lyr.w_gate.rows, k: lyr.w_gate.k, bar: true, swap: pg.swap, i8: pg.i8 });
                steps.push(OpTemplate::Mm { pi: pu.pi, bm: pu.bm, bn: pu.bn, m: lyr.w_up.rows, k: lyr.w_up.k, bar: false, swap: pu.swap, i8: pu.i8 });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_SWIGLU_F16,
                    &bufs[i_ff0],
                    &bufs[i_ff1],
                    &bufs[i_ff16],
                    d,
                    d,
                    d,
                    d,
                    d,
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(ND_OP_SWIGLU_F16, cfg.n_ff, 0, 0, 0, 0, 0.0, 0.0),
                    gx: (cfg.n_ff / 2).div_ceil(256),
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            {
                let r = lyr.w_down.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_ff16], &bufs[i_sub], q_ff)?;
                if r.i8 {
                    steps.push(OpTemplate::Quant { pi: p_q_ff, k: cfg.n_ff, bar: true });
                }
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: lyr.w_down.rows, k: lyr.w_down.k, bar: true, swap: r.swap, i8: r.i8 });
            }

            let next_norm = if il + 1 < layers.len() {
                &keep[layers[il + 1].i_attn_norm]
            } else {
                &keep[i_out_norm]
            };
            let p = pipe_nd_op(
                gpu,
                ND_OP_RES_ADD_RMSNORM_F16,
                &bufs[i_h],
                &bufs[i_sub],
                next_norm,
                &bufs[i_xn],
                d,
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Tokens,
                bar: true,
            });
        }

        // Gather & RMSNorm final hidden states at readout positions into `[B, n_embd] f32`.
        {
            let p = pipe_nd_op(
                gpu,
                ND_OP_GATHER_NORM_F16,
                &bufs[i_h],
                &keep[i_out_norm],
                &bufs[i_ro_pos],
                &bufs[i_ro_f16],
                &bufs[i_ro_f32],
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_GATHER_NORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Readouts,
                bar: true,
            });
        }

        Ok(Self {
            cap_n,
            cap_segs,
            cap_b,
            bufs,
            i_h,
            i_pos,
            i_segs,
            i_ro_pos,
            i_ro_f32,
            pipes,
            steps,
            cached_key: None,
            cached_cmd: None,
        })
    }

    fn submit(
        &mut self,
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        n_tok: u32,
        max_q_tiles: u32,
        n_segs: u32,
        n_ro: u32,
    ) -> Result<()> {
        let key = (n_tok, max_q_tiles, n_segs, n_ro);
        if self.cached_key != Some(key) {
            let mut pushes = Vec::with_capacity(self.steps.len());
            let mut meta = Vec::with_capacity(self.steps.len());
            let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();

            for st in &self.steps {
                match st {
                    OpTemplate::Mm { pi, bm, bn, m, k, bar, swap, i8 } => {
                        if *i8 {
                            let pc = PcGemm {
                                n_rows: *m,
                                n_blocks: *k / 256,
                                n_tok,
                                pad: u32::from(*swap),
                            };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        } else {
                            let pc = PcQ4Mm {
                                m: *m,
                                n: n_tok,
                                k: *k,
                                split_k: 1,
                                hc: 1,
                            };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        }
                        let (gx, gy) = if *swap { (n_tok.div_ceil(*bn), m.div_ceil(*bm)) } else { (m.div_ceil(*bm), n_tok.div_ceil(*bn)) };
                        meta.push((*pi, gx, gy, 1u32, *bar));
                    }
                    OpTemplate::Quant { pi, k, bar } => {
                        pushes.push(q4_op_push(VIT_OP_QUANT_Q8, *k, 0, 0, 0, 0, 0.0, 0.0));
                        meta.push((*pi, 1u32, n_tok, 1u32, *bar));
                    }
                    OpTemplate::Op {
                        pi,
                        push,
                        gx,
                        gy_mode,
                        bar,
                    } => {
                        pushes.push(push.clone());
                        let gy = match gy_mode {
                            GyMode::Tokens => n_tok,
                            GyMode::Readouts => n_ro,
                        };
                        meta.push((*pi, *gx, gy, 1u32, *bar));
                    }
                    OpTemplate::Attn { pi, bar } => {
                        let pc = PcNdAttn {
                            n_head: cfg.n_head,
                            n_kv: cfg.n_kv,
                            n_segs,
                            pad: 0,
                            scale: attn_scale,
                        };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((*pi, max_q_tiles.max(1), cfg.n_head, n_segs, *bar));
                    }
                }
            }

            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.cached_cmd = Some(gpu.record_chain(&items, 32)?);
            self.cached_key = Some(key);
        }

        let _ = gpu.submit_chain(self.cached_cmd.as_ref().unwrap())?;
        Ok(())
    }
}

/// GPU inference engine for `Nemotron-3.5-Decision-8B`.
pub struct NemotronDecisionGpu {
    pub cfg: NemotronDecisionConfig,
    keep: Vec<Buf>,
    layers: Vec<NdLayerW>,
    i_dummy: usize,
    i_tab: usize,
    i_inv_freq: usize,
    i_out_norm: usize,
    yarn_attn_factor: f32,
    emb_bytes: HostEmbTable,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    emb_scale: f32,
    ws: NdWorkspace,
}

pub use crate::nemotron_decision::read_decision_output_rows;

impl NemotronDecisionGpu {
    pub fn new(g: &Gguf, cfg: &NemotronDecisionConfig, sc: &Sidecar, gpu: &Gpu) -> Result<Self> {
        let mut keep = Vec::with_capacity(cfg.n_layer as usize * 16 + 16);
        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;
        let tab_u32 = tables_u32();
        let b_tab = gpu.alloc((tab_u32.len() * 4) as u64)?;
        gpu.write_buf(&b_tab, bytemuck::cast_slice(&tab_u32))?;
        keep.push(b_tab);
        let i_tab = keep.len() - 1;

        let (inv_freqs, yarn_attn_factor) = yarn_inv_freqs(cfg);
        let i_inv_freq = upload_f32(&mut keep, gpu, &inv_freqs)?;

        let out_norm_f32 = dequant_gguf_f32(g, "output_norm.weight")?;
        let i_out_norm = upload_f32(&mut keep, gpu, &out_norm_f32)?;

        let emb_t = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let emb_canon =
            Canonical::from_ggml(emb_t.ty.context("unknown token_embd type")?).context("unmapped token_embd type")?;
        let n_embd = cfg.n_embd as usize;
        let emb_row_bytes = (n_embd / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = HostEmbTable::load(g, "token_embd.weight", true)?;
        let emb_scale = read_weight_scale_scalar(g, "token_embd.weight")?;

        let weights = ProjectionSidecar::new(gpu, sc, cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let attn_norm = dequant_gguf_f32(g, &format!("blk.{il}.attn_norm.weight"))?;
            let ffn_norm = dequant_gguf_f32(g, &format!("blk.{il}.ffn_norm.weight"))?;
            let i_attn_norm = upload_f32(&mut keep, gpu, &attn_norm)?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &ffn_norm)?;
            layers.push(NdLayerW {
                i_attn_norm,
                i_ffn_norm,
                w_q: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_q.weight"))?,
                w_k: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_k.weight"))?,
                w_v: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_v.weight"))?,
                w_o: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_output.weight"))?,
                w_gate: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_gate.weight"))?,
                w_up: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_up.weight"))?,
                w_down: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_down.weight"))?,
            });
        }

        let cap_n = if cfg.n_layer <= 4 {
            256usize
        } else {
            (cfg.ctx_len as usize).min(2048).max(64)
        };
        let cap_segs = 32usize;
        let cap_b = 32usize;
        let ws = NdWorkspace::build(
            gpu,
            cfg,
            &keep,
            &layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            cap_n,
            cap_segs,
            cap_b,
        )?;

        Ok(Self {
            cfg: cfg.clone(),
            keep,
            layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            emb_scale,
            ws,
        })
    }

    /// Run bidirectional transformer forward pass on GPU and return RMS-normalized
    /// hidden states `[readout_positions.len(), n_embd]` in F32.
    pub fn eval_readout_hidden(
        &mut self,
        gpu: &Gpu,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let n_tok = input_ids.len();
        let n_segs = segments.len();
        let n_ro = readout_positions.len();
        anyhow::ensure!(n_tok > 0, "input_ids must not be empty");
        anyhow::ensure!(position_ids.len() == n_tok, "position_ids length mismatch");
        anyhow::ensure!(n_segs > 0, "segments must not be empty");
        anyhow::ensure!(n_ro > 0, "readout_positions must not be empty");

        if n_tok > self.ws.cap_n || n_segs > self.ws.cap_segs || n_ro > self.ws.cap_b {
            let new_n = n_tok.next_power_of_two().max(self.ws.cap_n);
            let new_segs = n_segs.next_power_of_two().max(self.ws.cap_segs);
            let new_b = n_ro.next_power_of_two().max(self.ws.cap_b);
            self.ws = NdWorkspace::build(
                gpu,
                &self.cfg,
                &self.keep,
                &self.layers,
                self.i_dummy,
                self.i_tab,
                self.i_inv_freq,
                self.i_out_norm,
                self.yarn_attn_factor,
                new_n,
                new_segs,
                new_b,
            )?;
        }

        let n_embd = self.cfg.n_embd as usize;
        // Dequantize into a bounded host chunk and upload it straight into the existing F32 GPU
        // activation buffer; avoid an n_tok * n_embd host allocation (512 MiB at 32K tokens).
        const EMBED_UPLOAD_CHUNK: usize = 256;
        let emb = self.emb_bytes.as_bytes();
        let mut h_chunk = vec![0.0f32; EMBED_UPLOAD_CHUNK.min(n_tok) * n_embd];
        for (chunk_idx, ids) in input_ids.chunks(EMBED_UPLOAD_CHUNK).enumerate() {
            let dst = &mut h_chunk[..ids.len() * n_embd];
            for (i, &tid) in ids.iter().enumerate() {
                let r = tid as usize;
                if (r + 1) * self.emb_row_bytes > emb.len() {
                    bail!("input_id {tid} out of vocabulary bounds");
                }
                let row = &mut dst[i * n_embd..(i + 1) * n_embd];
                dequant_row(
                    self.emb_canon,
                    &emb[r * self.emb_row_bytes..(r + 1) * self.emb_row_bytes],
                    row,
                );
                if self.emb_scale != 1.0 {
                    for v in row.iter_mut() {
                        *v *= self.emb_scale;
                    }
                }
            }
            let byte_off = (chunk_idx * EMBED_UPLOAD_CHUNK * n_embd * std::mem::size_of::<f32>()) as u64;
            gpu.write_buf_at(&self.ws.bufs[self.ws.i_h], byte_off, bytemuck::cast_slice(dst))?;
        }

        gpu.write_buf(&self.ws.bufs[self.ws.i_pos], bytemuck::cast_slice(position_ids))?;
        gpu.write_buf(&self.ws.bufs[self.ws.i_segs], bytemuck::cast_slice(segments))?;
        gpu.write_buf(&self.ws.bufs[self.ws.i_ro_pos], bytemuck::cast_slice(readout_positions))?;

        let br = attn_br();
        let max_q_tiles = segments
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start).div_ceil(br))
            .max()
            .unwrap_or(1)
            .max(1);

        self.ws
            .submit(gpu, &self.cfg, n_tok as u32, max_q_tiles, n_segs as u32, n_ro as u32)?;

        let mut ro_f32 = vec![0.0f32; n_ro * n_embd];
        gpu.read_buf(&self.ws.bufs[self.ws.i_ro_f32], bytemuck::cast_slice_mut(&mut ro_f32))?;
        Ok(ro_f32)
    }

    /// Evaluate logits against a preloaded F32 candidate weight matrix `[n_cand, n_embd]`.
    pub fn eval_readout_candidate_logits(
        &mut self,
        gpu: &Gpu,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
        candidate_weights_f32: &[f32],
        n_cand: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let n_embd = self.cfg.n_embd as usize;
        anyhow::ensure!(
            candidate_weights_f32.len() == n_cand * n_embd,
            "candidate_weights_f32 length mismatch"
        );
        let hidden = self.eval_readout_hidden(gpu, input_ids, position_ids, segments, readout_positions)?;
        let n_ro = readout_positions.len();
        let mut out = Vec::with_capacity(n_ro);
        for b in 0..n_ro {
            let x = &hidden[b * n_embd..(b + 1) * n_embd];
            let mut logits = Vec::with_capacity(n_cand);
            for c in 0..n_cand {
                let w = &candidate_weights_f32[c * n_embd..(c + 1) * n_embd];
                let mut acc = 0.0f32;
                for k in 0..n_embd {
                    acc += x[k] * w[k];
                }
                logits.push(acc);
            }
            out.push(logits);
        }
        Ok(out)
    }

    /// Full-vocabulary F32 logit evaluation (used by parity tests).
    pub fn eval_readout_full_logits(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let n_vocab = self.cfg.vocab_size as usize;
        let all_ids: Vec<u32> = (0..n_vocab as u32).collect();
        let weights = read_decision_output_rows(g, &self.cfg, &all_ids)?;
        self.eval_readout_candidate_logits(
            gpu,
            input_ids,
            position_ids,
            segments,
            readout_positions,
            &weights,
            n_vocab,
        )
    }
}
