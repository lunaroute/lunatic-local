//! Full GPU decode graph for Inkling 2 Mini (`inkling2_loop`).
//!
//! Architecture:
//! - 24 physical layers uploaded ONCE from the faithful `.qsc` sidecar (~14.2 GiB),
//!   reused across 48 logical visits (prelude 0..6, 3-pass core 6..18, epilogue 18..24).
//! - 40 SWA f16-KV ring slots (fixed 160 MiB) + 8 full-attn f16-KV slots (64 MiB @ ctx 2048).
//! - All matvecs via dp4a (`gemv_q8`, `gemv_kq`, `gemv_nvfp4_id` with folded scales +
//!   routing weights, `gemv_id_misc` for the 8 non-NVFP4 expert tensors) + fast F32 matvec.
//! - All Inkling-2 chains fused in `ink_ops` + on-the-fly relative-bias zero-sink `ink_attn`.
//! - Single Vulkan submission per token, zero CPU splits.

use crate::dspark_gpu::DsparkGpu;
use crate::inkling::InklingConfig;
use crate::sample::{sample as sample_logits, Rng, SampleCfg};

#[derive(Debug, Default, Clone, Copy)]
pub struct SpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub inject_secs: f64,
    pub verify_secs: f64,
}
use anyhow::{anyhow, bail, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::collections::HashMap;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

/// Static step: (pipe_idx, push_bytes, gx, gy, barrier_before)
struct InkStep(usize, Vec<u8>, u32, u32, bool);

pub struct InklingGpu {
    pub cfg: InklingConfig,
    pub ctx: u32,
    pub batch_m: usize,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    steps: Vec<InkStep>,
    steps_batch: Option<Vec<InkStep>>,
    /// Pre-recorded reusable Vulkan command buffers (M=1 and M=batch_m, zero per-token recording!)
    cmd_elided: RecordedCmd,
    cmd_full: RecordedCmd,
    cmd_batch: Option<RecordedCmd>,
    /// Pre-recorded 1-copy command buffers committing conv_snap[0..batch_m] -> live conv_state (~36 us)
    cmd_commit_conv: Vec<RecordedCmd>,
    // key buffer indices in `keep`
    i_cur: usize,
    i_frame: usize, // [pos0: u32, tau(pos0): f32, tau(pos0+1): f32, ...] (16 u32s)
    i_taps: usize,  // [m_cap][4][n_embd] f32 target taps at visits [5, 23, 41, 48]
    i_conv_state: usize,
    conv_state_bytes: usize,
    i_k_swa: usize,
    i_v_swa: usize,
    i_k_full: usize,
    i_v_full: usize,
    i_logits: usize,
    i_argmax: usize,
    p_softcap: usize,
    lm_head_ci: usize,
    lm_head_pi: usize,
    lm_head_canon: Canonical,
    emb_row_bytes: usize,
    emb_canon: Canonical,
    /// Resident copy of `token_embd.weight` (~469 MB) so per-token lookups never hit SSD page faults
    emb_bytes: Vec<u8>,
    emb_norm_w: Vec<f32>,
    pub elide_barriers: bool,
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

/// Upload sidecar tensor (codes + params) once into `keep` (sharing `i_dummy` when params_len == 0).
fn upload_sidecar_tensor(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<(usize, usize, Canonical, Vec<u64>)> {
    let e = sc.tensor(name).with_context(|| format!("no tensor {name} in sidecar"))?;
    let c_len = e.codes_len.next_multiple_of(4);
    let cb = gpu.alloc(c_len.max(4))?;
    let codes = sc.codes(e);
    if codes.len() as u64 == c_len {
        gpu.write_buf(&cb, codes)?;
    } else {
        let mut padded = vec![0u8; c_len as usize];
        padded[..codes.len()].copy_from_slice(codes);
        gpu.write_buf(&cb, &padded)?;
    }
    keep.push(cb);
    let ci = keep.len() - 1;

    let pi = if e.params_len > 0 {
        let p_len = e.params_len.next_multiple_of(4);
        let pb = gpu.alloc(p_len)?;
        let params = sc.params(e);
        if params.len() as u64 == p_len {
            gpu.write_buf(&pb, params)?;
        } else {
            let mut padded = vec![0u8; p_len as usize];
            padded[..params.len()].copy_from_slice(params);
            gpu.write_buf(&pb, &padded)?;
        }
        keep.push(pb);
        keep.len() - 1
    } else {
        i_dummy
    };

    Ok((ci, pi, e.canonical, e.dims.clone()))
}

struct DenseW {
    ci: usize,
    pi: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl DenseW {
    /// Build a matvec pipe for batch size `m` reading `(q8, sa)` (or `x_f32` for F32) -> contiguous `[m][rows]` in `out`.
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
        x_off: u32,
        x_stride: u32,
        q8_mode: u32,
    ) -> Result<(usize, Vec<u8>, u32)> {
        match self.canon {
            Canonical::Q8 => {
                let p = pipe_q8_m(gpu, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: q8_mode };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let p = if m == 1 {
                    let (fmt, cb, pb) = match self.canon {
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
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::F32 => {
                let d = &keep[self.pi];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, x_off, one_row as u32, x_stride, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx))
            }
            other => bail!("unsupported dense weight format {other:?} in InklingGpu"),
        }
    }
}

struct PhysLayer {
    is_swa: bool,
    // norms & queries & clips & conv weights (f32 bufs in `keep`)
    i_res_q: Option<usize>,
    /// Packed [attn_res_query | attn_norm] for non-loop SWA fused DEPTH_MIX_NORM_Q
    i_res_q_norm: Option<usize>,
    i_ffn_res_q: usize,
    /// Packed [ffn_res_query | ffn_norm] for non-loop FFN fused DEPTH_MIX_NORM_Q
    i_ffn_res_q_norm: usize,
    i_attn_norm: Option<usize>,
    i_q_norm: Option<usize>,
    i_k_norm: Option<usize>,
    i_v_norm: Option<usize>,
    i_ffn_norm: usize,
    i_q_clip: usize,
    i_r_clip: usize,
    i_rel_bias: usize,
    i_k_conv: usize,
    i_v_conv: usize,
    i_attn_post_conv: usize,
    i_ffn_post_conv: usize,
    i_exp_bias: Option<usize>,
    // dense projections
    wq: DenseW,
    wk: DenseW,
    wv: DenseW,
    wo: DenseW,
    wgate: DenseW,
    wrel: DenseW,
    wsink: DenseW,
    wk_conv_proj: Option<DenseW>,
    wv_conv_proj: Option<DenseW>,
    wrouter: DenseW,
    // MoE expert weights (ci, pi, canon, optional scale buf)
    gu_exps: (usize, usize, Canonical, Option<usize>),
    dn_exps: (usize, usize, Canonical, Option<usize>),
    // loop weights (only for core_start..core_end)
    loop_msg_q: Option<usize>,
    loop_down: Option<[DenseW; 4]>,
    loop_gain: Option<[usize; 4]>,
    loop_forget: Option<[usize; 4]>,
}

impl InklingGpu {
    pub fn new(g: &Gguf, cfg: &InklingConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::new_with_batch(g, cfg, sc, gpu, ctx, 4)
    }

    pub fn new_with_batch(
        g: &Gguf,
        cfg: &InklingConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
    ) -> Result<Self> {
        let m_cap = batch_m.max(1);
        if m_cap > 4 {
            bail!("InklingGpu supports batch_m <= 4 (n_draft <= 3), got {batch_m}");
        }
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_rel = cfg.n_relative;
        let n_ff = cfg.n_ff_exp;
        let n_exp = cfg.n_expert;
        let k_exp = cfg.n_expert_used;
        let ctx_pow2 = ctx.max(64).next_power_of_two();
        let swa_ring = cfg.n_swa.next_power_of_two() as u32;
        if hd != 128 || n_rel != 16 || cfg.n_conv != 4 || cfg.gate_rank != 64 || k_exp != 8 {
            bail!(
                "InklingGpu specializes hd=128, n_rel=16, n_conv=4, gate_rank=64, k_exp=8; got {hd}/{n_rel}/{}/{}/{k_exp}",
                cfg.n_conv, cfg.gate_rank
            );
        }

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_dummy = alloc_f32(&mut keep, gpu, 4)?;
        let i_frame = alloc_f32(&mut keep, gpu, 16)?; // [pos0: u32, tau(pos0)..tau(pos0+7)]
        // Scratch / activation planes sized for m_cap (only ~21 MB total at m_cap=4!)
        let i_cur = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_ffn_inp = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_prelude = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_bank_out = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_blocks = alloc_f32(&mut keep, gpu, m_cap * 6 * e)?; // per tok: 0..3 = blocks, 4 = saved bank
        let i_mix_out = alloc_f32(&mut keep, gpu, m_cap * 3 * e)?; // Q, K, V inputs
        let i_ctrl_out = alloc_f32(&mut keep, gpu, m_cap * 3 * e)?; // Q, K, V post-loop-ctrl outputs
        let i_msg_out = alloc_f32(&mut keep, gpu, m_cap * 4 * e)?; // Q, K, V, FFN loop messages
        let i_ctrl_in = alloc_f32(&mut keep, gpu, m_cap * 4 * 2 * e)?; // [0..6*E] attn ctrls 0..2, [6*E..8*E] ffn ctrl 3
        let i_ctrl_h0 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h1 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h2 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h = [i_ctrl_h0, i_ctrl_h1, i_ctrl_h2];
        let i_ffn_mix = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_taps = alloc_f32(&mut keep, gpu, m_cap * 4 * e)?; // [m][4][E] target taps [5, 23, 41, 48]

        // Normed f32 + Q8/SA planes (up to 3 distinct attn inputs: 0=Q, 1=K, 2=V)
        let i_x0 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_x1 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_x2 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_q8_0 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_0 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_q8_1 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_1 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_q8_2 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_2 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;

        let i_q = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_k_raw = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_v_raw = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let _i_k = alloc_f32(&mut keep, gpu, 4)?;
        let _i_v = alloc_f32(&mut keep, gpu, 4)?;
        let i_r = alloc_f32(&mut keep, gpu, m_cap * nh * n_rel)?;
        let i_sinks = alloc_f32(&mut keep, gpu, m_cap * nh)?;
        let i_k_dyn = alloc_f32(&mut keep, gpu, m_cap * nkv * 4)?;
        let i_v_dyn = alloc_f32(&mut keep, gpu, m_cap * nkv * 4)?;
        let i_gate = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_attn_out = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_q8_attn = alloc_f32(&mut keep, gpu, m_cap * (nh * hd) / 4)?;
        let i_sa_attn = alloc_f32(&mut keep, gpu, m_cap * (nh * hd) / 32)?;
        let i_wo_out = alloc_f32(&mut keep, gpu, m_cap * e)?;

        // MoE scratch + static-grid deduplication table
        let i_router = alloc_f32(&mut keep, gpu, m_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, m_cap * k_exp)?; // u32
        let i_exp_w = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let i_dedup = alloc_f32(&mut keep, gpu, 1 + m_cap * k_exp * (2 + m_cap))?;
        let i_gu_out = alloc_f32(&mut keep, gpu, m_cap * k_exp * 2 * n_ff)?;
        let i_q8_mid = alloc_f32(&mut keep, gpu, m_cap * k_exp * (n_ff / 4))?;
        let i_sa_mid = alloc_f32(&mut keep, gpu, m_cap * k_exp * (n_ff / 32))?;
        let i_dn_out = alloc_f32(&mut keep, gpu, m_cap * k_exp * e)?;

        // Output scratch
        let i_logits = alloc_f32(&mut keep, gpu, m_cap * cfg.vocab_padded)?;
        let i_am_val = alloc_f32(&mut keep, gpu, m_cap * 64)?;
        let i_am_idx = alloc_f32(&mut keep, gpu, m_cap * 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, m_cap)?;

        // Conv state across all 48 slots: slot 0 = live state (3.71 MB), slots 1..=batch_m = rollback snapshots
        let kv_dim = nkv * hd;
        let slot_conv_floats = (kv_dim + kv_dim + e + e) * 3;
        let conv_state_floats = cfg.n_slots() * slot_conv_floats;
        let conv_planes = if batch_m > 1 { 1 + batch_m } else { 1 };
        let i_conv_state = alloc_f32(&mut keep, gpu, conv_planes * conv_state_floats)?;
        let conv_state_bytes = conv_state_floats * 4;
        gpu.write_buf(&keep[i_conv_state], &vec![0u8; conv_state_bytes])?;

        // KV caches (f16 packed pairs = u32): separate SWA ring pool and full-attn pool
        let sched = cfg.schedule();
        let mut swa_slot_idx: HashMap<usize, usize> = HashMap::new();
        let mut full_slot_idx: HashMap<usize, usize> = HashMap::new();
        for &(slot, phys, _) in &sched {
            if cfg.is_swa[phys] {
                let idx = swa_slot_idx.len();
                swa_slot_idx.insert(slot, idx);
            } else {
                let idx = full_slot_idx.len();
                full_slot_idx.insert(slot, idx);
            }
        }
        let kvw2 = (kv_dim / 2) as u64; // u32s per token
        let swa_u32s = swa_slot_idx.len() as u64 * swa_ring as u64 * kvw2;
        let full_u32s = full_slot_idx.len() as u64 * ctx_pow2 as u64 * kvw2;
        let i_k_swa = alloc_f32(&mut keep, gpu, swa_u32s.max(1) as usize)?;
        let i_v_swa = alloc_f32(&mut keep, gpu, swa_u32s.max(1) as usize)?;
        let i_k_full = alloc_f32(&mut keep, gpu, full_u32s.max(1) as usize)?;
        let i_v_full = alloc_f32(&mut keep, gpu, full_u32s.max(1) as usize)?;

        // ---- Upload the 24 physical layers ONCE ----
        let load_dense = |keep: &mut Vec<Buf>, name: &str| -> Result<DenseW> {
            let e_sc = sc.tensor(name).with_context(|| format!("missing {name}"))?;
            if e_sc.canonical == Canonical::Bf16 {
                // Lossless bf16 -> f32 for the tiny 24/32-row projections (4.8 MB total)
                let v = dequant_gguf_f32(g, name)?;
                let ci = upload_f32(keep, gpu, &v)?;
                return Ok(DenseW {
                    ci,
                    pi: i_dummy,
                    canon: Canonical::F32,
                    k: e_sc.dims[0] as u32,
                    rows: e_sc.dims[1] as u32,
                });
            }
            let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
            Ok(DenseW { ci, pi, canon, k: dims[0] as u32, rows: dims[1] as u32 })
        };

        let mut phys_layers: Vec<PhysLayer> = Vec::with_capacity(cfg.n_phys);
        for ip in 0..cfg.n_phys {
            let is_swa = cfg.is_swa[ip];
            let res_q_vec = if ip > 0 {
                Some(dequant_gguf_f32(g, &format!("blk.{ip}.attn_res_query.weight"))?)
            } else {
                None
            };
            let i_res_q = res_q_vec.as_ref().map(|v| upload_f32(&mut keep, gpu, v)).transpose()?;
            let ffn_res_q_vec = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_res_query.weight"))?;
            let i_ffn_res_q = upload_f32(&mut keep, gpu, &ffn_res_q_vec)?;
            let (i_attn_norm, i_q_norm, i_k_norm, i_v_norm, i_res_q_norm) = if is_swa {
                let an_vec = dequant_gguf_f32(g, &format!("blk.{ip}.attn_norm.weight"))?;
                let i_an = upload_f32(&mut keep, gpu, &an_vec)?;
                let i_rqn = if let Some(ref rq) = res_q_vec {
                    let mut packed = rq.clone();
                    packed.extend_from_slice(&an_vec);
                    Some(upload_f32(&mut keep, gpu, &packed)?)
                } else {
                    None
                };
                (Some(i_an), None, None, None, i_rqn)
            } else {
                (
                    None,
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_q_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_k_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_v_inp_norm.weight"))?)?),
                    None,
                )
            };
            let ffn_norm_vec = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_norm.weight"))?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &ffn_norm_vec)?;
            let mut ffn_rqn = ffn_res_q_vec;
            ffn_rqn.extend_from_slice(&ffn_norm_vec);
            let i_ffn_res_q_norm = upload_f32(&mut keep, gpu, &ffn_rqn)?;
            let i_q_clip = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_q_clip.weight"))?)?;
            let i_r_clip = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_rel_clip.weight"))?)?;
            let i_rel_bias = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_rel_bias.weight"))?)?;
            let i_k_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_k_conv.weight"))?)?;
            let i_v_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_v_conv.weight"))?)?;
            let i_attn_post_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_post_conv.weight"))?)?;
            let i_ffn_post_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.ffn_post_conv.weight"))?)?;
            let i_exp_bias = dequant_gguf_f32(g, &format!("blk.{ip}.exp_probs_b.bias"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;

            let wq = load_dense(&mut keep, &format!("blk.{ip}.attn_q.weight"))?;
            let wk = load_dense(&mut keep, &format!("blk.{ip}.attn_k.weight"))?;
            let wv = load_dense(&mut keep, &format!("blk.{ip}.attn_v.weight"))?;
            let wo = load_dense(&mut keep, &format!("blk.{ip}.attn_output.weight"))?;
            let wgate = load_dense(&mut keep, &format!("blk.{ip}.attn_gate.weight"))?;
            let wrel = load_dense(&mut keep, &format!("blk.{ip}.attn_rel.weight"))?;
            let wsink = load_dense(&mut keep, &format!("blk.{ip}.attn_sink_proj.weight"))?;
            let (wk_conv_proj, wv_conv_proj) = if !is_swa {
                (
                    Some(load_dense(&mut keep, &format!("blk.{ip}.attn_k_conv_proj.weight"))?),
                    Some(load_dense(&mut keep, &format!("blk.{ip}.attn_v_conv_proj.weight"))?),
                )
            } else {
                (None, None)
            };
            let wrouter = load_dense(&mut keep, &format!("blk.{ip}.ffn_gate_inp.weight"))?;

            let (gu_ci, gu_pi, gu_c, _) = upload_sidecar_tensor(gpu, sc, &mut keep, i_dummy, &format!("blk.{ip}.ffn_gate_up_exps.weight"))?;
            let gu_sc = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_gate_up_exps.scale"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;
            let (dn_ci, dn_pi, dn_c, _) = upload_sidecar_tensor(gpu, sc, &mut keep, i_dummy, &format!("blk.{ip}.ffn_down_exps.weight"))?;
            let dn_sc = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_down_exps.scale"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;

            let (loop_msg_q, loop_down, loop_gain, loop_forget) = if ip >= cfg.core_start && ip < cfg.core_end {
                let mq = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_msg_query.weight"))?)?;
                let names = ["q", "k", "v", "ffn"];
                let mut downs = Vec::with_capacity(4);
                let mut gains = [0usize; 4];
                let mut forgets = [0usize; 4];
                for (c, cname) in names.iter().enumerate() {
                    downs.push(load_dense(&mut keep, &format!("blk.{ip}.loop_{cname}_ctrl_down.weight"))?);
                    gains[c] = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"))?)?;
                    forgets[c] = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"))?)?;
                }
                let downs: [DenseW; 4] = downs.try_into().ok().unwrap();
                (Some(mq), Some(downs), Some(gains), Some(forgets))
            } else {
                (None, None, None, None)
            };

            phys_layers.push(PhysLayer {
                is_swa, i_res_q, i_res_q_norm, i_ffn_res_q, i_ffn_res_q_norm, i_attn_norm, i_q_norm, i_k_norm, i_v_norm,
                i_ffn_norm, i_q_clip, i_r_clip, i_rel_bias, i_k_conv, i_v_conv,
                i_attn_post_conv, i_ffn_post_conv, i_exp_bias,
                wq, wk, wv, wo, wgate, wrel, wsink, wk_conv_proj, wv_conv_proj, wrouter,
                gu_exps: (gu_ci, gu_pi, gu_c, gu_sc),
                dn_exps: (dn_ci, dn_pi, dn_c, dn_sc),
                loop_msg_q, loop_down, loop_gain, loop_forget,
            });
        }

        // Output head weights (packed [output_res_query | output_norm] for fused DEPTH_MIX_NORM_Q!)
        let mut out_rqn = dequant_gguf_f32(g, "output_res_query.weight")?;
        out_rqn.extend_from_slice(&dequant_gguf_f32(g, "output_norm.weight")?);
        let i_out_rq_norm = upload_f32(&mut keep, gpu, &out_rqn)?;
        let w_output = load_dense(&mut keep, "output.weight")?;

        // ---- Shared reusable pipes ----
        let p_push_cur_to_blocks = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_PUSH_NORM, &keep[i_cur], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_prelude = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_prelude], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_bank_out = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_bank_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_prelude_to_cur = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_prelude], &keep[i_cur], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_blocks = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_blocks], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_taps = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_taps], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_situ_q = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SITU_QUANT, &keep[i_gu_out], &keep[i_dummy], &keep[i_dummy], &keep[i_q8_mid], &keep[i_sa_mid], &keep[i_dummy])?);
        let p_softcap = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_val], &keep[i_dummy], &keep[i_am_idx], &keep[i_dummy], &keep[i_dummy])?);
        let p_am_red = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_val], &keep[i_dummy], &keep[i_dummy], &keep[i_am_idx], &keep[i_argmax], &keep[i_dummy])?);

        // ---- Build static 48-visit schedule for batch size m (reused for m=1 AND m=batch_m!) ----
        let eps = cfg.rms_eps;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let sc_stat = 1.0 / 5.0f32.sqrt();
        let sc_dyn = 1.0 / 9.0f32.sqrt();

        let misc_fmt = |c: Canonical| -> Result<u32> {
            Ok(match c {
                Canonical::Q5_0 => MISC_Q5_0,
                Canonical::Iq4Nl => MISC_IQ4_NL,
                Canonical::Iq4Xs => MISC_IQ4_XS,
                Canonical::Q4K => MISC_Q4_K,
                Canonical::Q5K => MISC_Q5_K,
                _ => bail!("unexpected non-NVFP4 expert format {c:?}"),
            })
        };

        let mut build_schedule = |m: u32, pipes: &mut Vec<Pipe>| -> Result<Vec<InkStep>> {
            const TAP_VISITS: [usize; 4] = [5, 23, 41, 48];
            let mut steps: Vec<InkStep> = Vec::with_capacity(1600);
            let snap_stride = if m > 1 { conv_state_floats as u32 } else { 0 };
            let p_dedup = if m > 1 {
                Some(push_pipe(pipes, pipe_ink_op_m(gpu, OP_ROUTER_DEDUP, m, &keep[i_exp_ids], &keep[i_dedup], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?))
            } else {
                None
            };

            let mut prev_pass: Option<usize> = None;
            let mut entered_loop = false;
            let mut n_blocks_cur: u32 = 0;

            for (visit, &(slot, ip, pass_opt)) in sched.iter().enumerate() {
                // Prelude -> Loop pass 0 boundary: save prelude
                if !entered_loop && ip == cfg.core_start {
                    entered_loop = true;
                    steps.push(InkStep(
                        p_copy_cur_to_prelude,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                }
                // Start of loop pass 1 or 2: save bank (blocks[2] -> blocks[4]), save cur -> bank_out, restore prelude -> cur
                if pass_opt.is_some() && pass_opt != prev_pass {
                    steps.push(InkStep(
                        p_copy_blocks,
                        ink_op_push(OP_COPY_F32, e as u32, (2 * e) as u32, (4 * e) as u32, (6 * e) as u32, (6 * e) as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                    steps.push(InkStep(
                        p_copy_cur_to_bank_out,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        false,
                    ));
                    steps.push(InkStep(
                        p_copy_prelude_to_cur,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                    n_blocks_cur = 1; // reset to prelude_blocks ([b0])
                }
                prev_pass = pass_opt;

                // Capture DSpark target feature taps at visits [5, 23, 41]
                if let Some(ti) = TAP_VISITS.iter().position(|&v| v == visit) {
                    steps.push(InkStep(
                        p_copy_cur_to_taps,
                        ink_op_push(OP_COPY_F32, e as u32, 0, (ti * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                }

                let pl = &phys_layers[ip];
                let has_loop = pass_opt.is_some();
                let starts_block = ip % cfg.attn_res_block_size == 0;
                let push_slot = if starts_block { n_blocks_cur } else { 99 };

                // A. If loop pass > 0: compute 4 cross-pass messages from bank (blocks[4]) + bank_out
                //    AND fuse OP_LOOP_PRE mode 1: write RMS-normalized msg_out[0..4] -> ctrl_in[(q*2+1)*E]!
                if has_loop {
                    let mq = pl.loop_msg_q.unwrap();
                    let p_msg = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_bank_out], &keep[mq], &keep[i_msg_out], &keep[i_dummy], &keep[i_ctrl_in])?);
                    steps.push(InkStep(p_msg, ink_op_push(OP_DEPTH_MIX, e as u32, 1, 4, 99, 1, 1e-6, inv_sqrt_e), 4, m, true));
                }

                // B+C+D. Attention depth mix + optional loop ctrl + RMSNorm + Q8 quantize
                let three_inputs = !pl.is_swa || has_loop;
                let (in_x1, in_q8_1, in_sa_1, in_x2, in_q8_2, in_sa_2) = if !three_inputs && pl.i_res_q_norm.is_some() {
                    let rqn = pl.i_res_q_norm.unwrap();
                    let p_mnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_cur], &keep[rqn], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
                    steps.push(InkStep(p_mnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, push_slot, e as u32, eps, inv_sqrt_e), 1, m, true));
                    if starts_block { n_blocks_cur += 1; }
                    (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
                } else {
                    let (attn_in_buf, attn_in_stride) = if let Some(rq) = pl.i_res_q {
                        let n_q: u32 = if pl.is_swa { 1 } else { 3 };
                        let pre_mode: u32 = if !has_loop { 0 } else if pl.is_swa { 2 } else { 3 };
                        let p_mix = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_cur], &keep[rq], &keep[i_mix_out], &keep[i_blocks], &keep[i_ctrl_in])?);
                        steps.push(InkStep(p_mix, ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, push_slot, pre_mode, 1e-6, inv_sqrt_e), n_q, m, !has_loop));
                        if starts_block { n_blocks_cur += 1; }
                        (i_mix_out, n_q * e as u32)
                    } else {
                        steps.push(InkStep(p_push_cur_to_blocks, ink_op_push(OP_PUSH_NORM, e as u32, 0, 0, 0, 0, 1e-6, 0.0), 1, m, true));
                        n_blocks_cur = 1;
                        (i_cur, e as u32)
                    };

                    let (attn_in_buf, attn_in_stride) = if has_loop {
                        let downs = pl.loop_down.as_ref().unwrap();
                        let gains = pl.loop_gain.unwrap();
                        let forgets = pl.loop_forget.unwrap();
                        let cur_slots: u32 = if pl.is_swa { 1 } else { 3 };
                        let up_strides: u32 = cur_slots | (3u32 << 16);
                        for j in 0..3usize {
                            let x_off = (j * 2 * e) as u32;
                            let (pd, pushd, gd) = downs[j].pipe_m(gpu, &keep, pipes, m, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h[j], x_off, (8 * e) as u32, 0)?;
                            steps.push(InkStep(pd, pushd, gd, 1, j == 0));
                        }
                        for j in 0..3usize {
                            let c_off = if pl.is_swa { 0 } else { (j * e) as u32 };
                            let m_off = (j * e) as u32;
                            let d_off = (j * e) as u32;
                            let p_up = push_pipe(pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, m, &keep[gains[j]], &keep[forgets[j]], &keep[i_ctrl_h[j]], &keep[i_mix_out], &keep[i_msg_out], &keep[i_ctrl_out])?);
                            steps.push(InkStep(p_up, ink_op_push(OP_LOOP_CTRL_UP, e as u32, c_off, m_off, d_off, up_strides, 0.0, 0.0), (e as u32).div_ceil(16), 1, j == 0));
                        }
                        (i_ctrl_out, (3 * e) as u32)
                    } else {
                        (attn_in_buf, attn_in_stride)
                    };

                    if !three_inputs {
                        let nw = pl.i_attn_norm.unwrap();
                        let pn = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nw], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                        steps.push(InkStep(pn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0), 1, m, true));
                        (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
                    } else {
                        let (nq, nk, nv) = if pl.is_swa {
                            let nw = pl.i_attn_norm.unwrap();
                            (nw, nw, nw)
                        } else {
                            (pl.i_q_norm.unwrap(), pl.i_k_norm.unwrap(), pl.i_v_norm.unwrap())
                        };
                        let pn0 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nq], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                        let pn1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nk], &keep[i_x1], &keep[i_q8_1], &keep[i_sa_1], &keep[i_dummy])?);
                        let pn2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nv], &keep[i_x2], &keep[i_q8_2], &keep[i_sa_2], &keep[i_dummy])?);
                        steps.push(InkStep(pn0, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0), 1, m, true));
                        steps.push(InkStep(pn1, ink_op_push(OP_RMS_NORM_W_QUANT, e as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), 1, m, false));
                        steps.push(InkStep(pn2, ink_op_push(OP_RMS_NORM_W_QUANT, (2 * e) as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), 1, m, false));
                        (i_x1, i_q8_1, i_sa_1, i_x2, i_q8_2, i_sa_2)
                    }
                };

                // E. All attention input projections grouped by pipeline
                let (pq, pushq, gq) = pl.wq.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_q, 0, e as u32, 0)?;
                let (pk, pushk, gk) = pl.wk.pipe_m(gpu, &keep, pipes, m, in_x1, in_q8_1, in_sa_1, i_k_raw, 0, e as u32, 0)?;
                let (pv, pushv, gv) = pl.wv.pipe_m(gpu, &keep, pipes, m, in_x2, in_q8_2, in_sa_2, i_v_raw, 0, e as u32, 0)?;
                let (pr, pushr, gr) = pl.wrel.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_r, 0, e as u32, 0)?;
                let (pg, pushg, gg) = pl.wgate.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_gate, 0, e as u32, 0)?;
                let (ps, pushs, gs) = pl.wsink.pipe_m(gpu, &keep, pipes, m, i_x0, i_dummy, i_dummy, i_sinks, 0, e as u32, 0)?;
                steps.push(InkStep(pq, pushq, gq, 1, true));
                steps.push(InkStep(pk, pushk, gk, 1, false));
                steps.push(InkStep(pv, pushv, gv, 1, false));
                steps.push(InkStep(pr, pushr, gr, 1, false));
                steps.push(InkStep(pg, pushg, gg, 1, false));
                steps.push(InkStep(ps, pushs, gs, 1, false));
                if !pl.is_swa {
                    let (pkd, pushkd, gkd) = pl.wk_conv_proj.as_ref().unwrap().pipe_m(gpu, &keep, pipes, m, in_x1, i_dummy, i_dummy, i_k_dyn, 0, e as u32, 0)?;
                    let (pvd, pushvd, gvd) = pl.wv_conv_proj.as_ref().unwrap().pipe_m(gpu, &keep, pipes, m, in_x2, i_dummy, i_dummy, i_v_dyn, 0, e as u32, 0)?;
                    steps.push(InkStep(pkd, pushkd, gkd, 1, false));
                    steps.push(InkStep(pvd, pushvd, gvd, 1, false));
                }

                // F+G. Fused K/V conv (+ rollback snapshots when m>1) + K clip + V norm + f16 KV append
                let slot_conv_base = (slot * slot_conv_floats) as u32;
                let k_st_off = slot_conv_base;
                let v_st_off = slot_conv_base + (kv_dim * 3) as u32;
                let attn_st_off = v_st_off + (kv_dim * 3) as u32;
                let ffn_st_off = attn_st_off + (e * 3) as u32;

                let (i_kc, i_vc, ring_mask, window, slot_base) = if pl.is_swa {
                    let sidx = swa_slot_idx[&slot];
                    (i_k_swa, i_v_swa, swa_ring - 1, cfg.n_swa as u32, (sidx as u64 * swa_ring as u64 * kvw2) as u32)
                } else {
                    let sidx = full_slot_idx[&slot];
                    (i_k_full, i_v_full, ctx_pow2 - 1, u32::MAX, (sidx as u64 * ctx_pow2 as u64 * kvw2) as u32)
                };

                let p_kvp = push_pipe(
                    pipes,
                    pipe_ink_kv_prep_m(
                        gpu,
                        m,
                        &keep[i_k_raw],
                        &keep[i_v_raw],
                        &keep[pl.i_k_conv],
                        &keep[pl.i_v_conv],
                        &keep[i_k_dyn],
                        &keep[i_v_dyn],
                        &keep[i_conv_state],
                        &keep[i_kc],
                        &keep[i_vc],
                        &keep[i_frame],
                    )?,
                );
                let pc_kvp = PcInkKvPrep {
                    k_st_off,
                    v_st_off,
                    has_dyn: (!pl.is_swa) as u32,
                    ring_mask,
                    slot_base,
                    n_kv: nkv as u32,
                    conv_sc: if pl.is_swa { sc_stat } else { sc_dyn },
                    qk_clip: cfg.qk_clip,
                    eps,
                    snap_stride,
                };
                steps.push(InkStep(p_kvp, bytemuck::bytes_of(&pc_kvp).to_vec(), (2 * nkv) as u32, 1, true));

                let p_clip_q = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &keep[i_q], &keep[pl.i_q_clip], &keep[i_q], &keep[i_dummy], &keep[i_dummy], &keep[i_frame])?);
                let p_clip_r = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &keep[i_r], &keep[pl.i_r_clip], &keep[i_r], &keep[i_dummy], &keep[i_dummy], &keep[i_frame])?);
                let use_tau = (!pl.is_swa) as u32;
                steps.push(InkStep(p_clip_q, ink_op_push(OP_L2_CLIP, hd as u32, 1, use_tau, 0, 0, cfg.qk_clip, 1.0), nh as u32, m, false));
                steps.push(InkStep(p_clip_r, ink_op_push(OP_L2_CLIP, n_rel as u32, 1, use_tau, 0, 0, cfg.relative_clip, 1.0), nh as u32, m, false));

                let p_att = push_pipe(
                    pipes,
                    pipe_ink_attn_spec(
                        gpu,
                        2,
                        &keep[i_q],
                        &keep[i_r],
                        &keep[i_kc],
                        &keep[i_vc],
                        &keep[pl.i_rel_bias],
                        &keep[i_sinks],
                        &keep[i_attn_out],
                        &keep[i_frame],
                        &keep[i_gate],
                        &keep[i_q8_attn],
                        &keep[i_sa_attn],
                    )?,
                );
                let extent = if pl.is_swa { cfg.n_swa } else { cfg.n_relative_extent } as u32;
                let pc_att = PcInkAttn { op: 2, use_frame: 1, pos: 0, ring_mask, window, extent, slot_base, n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale };
                steps.push(InkStep(p_att, bytemuck::bytes_of(&pc_att).to_vec(), nh as u32, m, true));

                // H. wo -> attn_post_conv (+ optional outer res -> ffn_inp)
                let (pwo, pushwo, gwo) = pl.wo.pipe_m(gpu, &keep, pipes, m, i_dummy, i_q8_attn, i_sa_attn, i_wo_out, 0, 0, 0)?;
                steps.push(InkStep(pwo, pushwo, gwo, 1, true));
                let p_ac = push_pipe(pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, m, &keep[i_wo_out], &keep[pl.i_attn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_cur], &keep[i_ffn_inp])?);
                let ac_flags = if starts_block { 0u32 } else { 2u32 };
                steps.push(InkStep(p_ac, ink_op_push(OP_SHORT_CONV, e as u32, attn_st_off, 0, ac_flags, snap_stride, sc_stat, 0.0), (e as u32).div_ceil(256), 1, true));

                // I. FFN depth mix + optional loop control (ctrl 3 = FFN) + RMSNorm + quantize
                if !has_loop {
                    let p_fmnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_ffn_inp], &keep[pl.i_ffn_res_q_norm], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
                    steps.push(InkStep(p_fmnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, 99, e as u32, eps, inv_sqrt_e), 1, m, true));
                } else {
                    let p_fmix = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_ffn_inp], &keep[pl.i_ffn_res_q], &keep[i_ffn_mix], &keep[i_dummy], &keep[i_ctrl_in])?);
                    steps.push(InkStep(p_fmix, ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, 99, 4, 1e-6, inv_sqrt_e), 1, m, true));
                    let downs = pl.loop_down.as_ref().unwrap();
                    let gains = pl.loop_gain.unwrap();
                    let forgets = pl.loop_forget.unwrap();
                    let m_off = (3 * e) as u32;
                    let (pd, pushd, gd) = downs[3].pipe_m(gpu, &keep, pipes, m, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h[0], (6 * e) as u32, (8 * e) as u32, 0)?;
                    steps.push(InkStep(pd, pushd, gd, 1, true));
                    let p_up = push_pipe(pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, m, &keep[gains[3]], &keep[forgets[3]], &keep[i_ctrl_h[0]], &keep[i_ffn_mix], &keep[i_msg_out], &keep[i_ffn_mix])?);
                    steps.push(InkStep(p_up, ink_op_push(OP_LOOP_CTRL_UP, e as u32, 0, m_off, 0, 1 | (1u32 << 16), 0.0, 0.0), (e as u32).div_ceil(16), 1, true));
                    let p_fn = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[i_ffn_mix], &keep[pl.i_ffn_norm], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                    steps.push(InkStep(p_fn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, e as u32, 0, eps, 0.0), 1, m, true));
                }

                // J. Router matvec + top-8 select (+ static-grid OP_ROUTER_DEDUP when m > 1!)
                let (prt, pushrt, grt) = pl.wrouter.pipe_m(gpu, &keep, pipes, m, i_x0, i_dummy, i_dummy, i_router, 0, e as u32, 0)?;
                steps.push(InkStep(prt, pushrt, grt, 1, true));
                let b_eb = pl.i_exp_bias.unwrap_or(i_dummy);
                let p_top8 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ROUTER_TOP8, &keep[i_router], &keep[b_eb], &keep[i_dummy], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_dummy])?);
                steps.push(InkStep(p_top8, ink_op_push(OP_ROUTER_TOP8, n_exp as u32, pl.i_exp_bias.is_some() as u32, k_exp as u32, 0, 0, cfg.expert_weights_scale, 0.0), 1, m, true));
                if let Some(pd) = p_dedup {
                    steps.push(InkStep(pd, ink_op_push(OP_ROUTER_DEDUP, m * k_exp as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
                }

                // K. Experts: gate_up -> fused SiTU+quant -> down -> fused sum8+short_conv+add -> cur
                let total_slots = m * k_exp as u32;
                let (gu_ci, gu_pi, gu_c, gu_sc) = pl.gu_exps;
                if gu_c == Canonical::Nvfp4 {
                    let ws = gu_sc.context("NVFP4 gate_up missing .scale")?;
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let p_gu = push_pipe(pipes, pipe_nvfp4_id_m(gpu, m, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[id_buf], &keep[ws], &keep[i_exp_w], &keep[i_gu_out])?);
                    let pc = PcNvfp4Id {
                        n_rows: (2 * n_ff) as u32,
                        n_blocks64: (e / 64) as u32,
                        act_stride_u32: if m > 1 { (e / 4) as u32 } else { 0 },
                        sa_stride: if m > 1 { (e / 32) as u32 } else { 0 },
                        apply_rw: 0,
                    };
                    steps.push(InkStep(p_gu, bytemuck::bytes_of(&pc).to_vec(), ((2 * n_ff) as u32).div_ceil(8), total_slots, true));
                } else {
                    let fmt = misc_fmt(gu_c)?;
                    let nb = (e / gu_c.block_elems() as usize) as u32;
                    let p_gu = push_pipe(pipes, pipe_id_misc(gpu, fmt, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_gu_out])?);
                    let pc = PcIdMisc {
                        n_rows: (2 * n_ff) as u32,
                        n_blocks: nb,
                        act_stride_u32: if m > 1 { (e / 4) as u32 } else { 0 },
                        sa_stride: if m > 1 { (e / 32) as u32 } else { 0 },
                        apply_rw: 0,
                    };
                    steps.push(InkStep(p_gu, bytemuck::bytes_of(&pc).to_vec(), ((2 * n_ff) as u32).div_ceil(8), total_slots, true));
                }

                let n_grp = (n_ff / 32) as u32;
                steps.push(InkStep(
                    p_situ_q,
                    ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, 0, 0, 0, cfg.situ_beta, cfg.situ_linear_beta),
                    n_grp.div_ceil(8),
                    total_slots,
                    true,
                ));

                let (dn_ci, dn_pi, dn_c, dn_sc) = pl.dn_exps;
                if dn_c == Canonical::Nvfp4 {
                    let ws = dn_sc.context("NVFP4 down missing .scale")?;
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let p_dn = push_pipe(pipes, pipe_nvfp4_id_m(gpu, m, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[id_buf], &keep[ws], &keep[i_exp_w], &keep[i_dn_out])?);
                    let pc = PcNvfp4Id { n_rows: e as u32, n_blocks64: (n_ff / 64) as u32, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                    steps.push(InkStep(p_dn, bytemuck::bytes_of(&pc).to_vec(), (e as u32).div_ceil(8), total_slots, true));
                } else {
                    let fmt = misc_fmt(dn_c)?;
                    let nb = (n_ff / dn_c.block_elems() as usize) as u32;
                    let p_dn = push_pipe(pipes, pipe_id_misc(gpu, fmt, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_dn_out])?);
                    let pc = PcIdMisc { n_rows: e as u32, n_blocks: nb, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                    steps.push(InkStep(p_dn, bytemuck::bytes_of(&pc).to_vec(), (e as u32).div_ceil(8), total_slots, true));
                }

                // Fused sum8_experts + ffn_post_conv (+ rollback snapshots when m>1) + residual add (ffn_inp) -> cur
                let p_fc = push_pipe(pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, m, &keep[i_dn_out], &keep[pl.i_ffn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_ffn_inp], &keep[i_cur])?);
                steps.push(InkStep(
                    p_fc,
                    ink_op_push(OP_SHORT_CONV, e as u32, ffn_st_off, 0, 2 | 4, snap_stride, sc_stat, 0.0),
                    (e as u32).div_ceil(256),
                    1,
                    true,
                ));
            }

            // Capture final DSpark target tap (visit 48 = cur immediately before output head)
            steps.push(InkStep(
                p_copy_cur_to_taps,
                ink_op_push(OP_COPY_F32, e as u32, 0, (3 * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
                (e as u32).div_ceil(256),
                m,
                true,
            ));

            // ---- Output head: fused DEPTH_MIX_NORM_Q -> lm_head -> 2-stage argmax ----
            let p_omnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_cur], &keep[i_out_rq_norm], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
            steps.push(InkStep(p_omnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, 99, e as u32, eps, inv_sqrt_e), 1, m, true));
            let (plm, pushlm, glm) = w_output.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_logits, 0, e as u32, 0)?;
            steps.push(InkStep(plm, pushlm, glm, 1, true));
            steps.push(InkStep(
                p_softcap,
                ink_op_push(OP_SOFTCAP_ARGMAX, cfg.vocab_unpadded as u32, 0, cfg.vocab_padded as u32, 0, 0, cfg.final_logit_softcap, 0.0),
                64,
                m,
                true,
            ));
            steps.push(InkStep(
                p_am_red,
                ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0),
                1,
                m,
                true,
            ));
            Ok(steps)
        };

        let steps = build_schedule(1, &mut pipes)?;
        let steps_batch = if batch_m > 1 { Some(build_schedule(batch_m as u32, &mut pipes)?) } else { None };

        // Pre-record static reusable command buffers ONCE
        let items_elided: Vec<Item> = steps
            .iter()
            .map(|InkStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar))
            .collect();
        let cmd_elided = gpu.record_items(&items_elided)?;
        let items_full: Vec<Item> = steps
            .iter()
            .map(|InkStep(pi, push, gx, gy, _)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, true))
            .collect();
        let cmd_full = gpu.record_items(&items_full)?;
        let cmd_batch = if let Some(ref sb) = steps_batch {
            let items_b: Vec<Item> = sb
                .iter()
                .map(|InkStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar))
                .collect();
            Some(gpu.record_items(&items_b)?)
        } else {
            None
        };
        let mut cmd_commit_conv = Vec::new();
        if batch_m > 1 {
            for k in 1..=batch_m {
                let off = (k * conv_state_bytes) as u64;
                cmd_commit_conv.push(gpu.record_items(&[Item::Copy(
                    &keep[i_conv_state],
                    off,
                    &keep[i_conv_state],
                    0,
                    conv_state_bytes as u64,
                )])?);
            }
        }

        // Host embedding bytes pinned in RAM (~469 MB, prevents 2 ms SSD page faults per token!)
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = g.tensor_bytes("token_embd.weight")?.to_vec();
        let emb_norm_w = dequant_gguf_f32(g, "token_embd_norm.weight")?;

        Ok(Self {
            cfg: cfg.clone(),
            ctx: ctx_pow2,
            batch_m,
            pipes,
            keep,
            steps,
            steps_batch,
            cmd_elided,
            cmd_full,
            cmd_batch,
            cmd_commit_conv,
            i_cur,
            i_frame,
            i_taps,
            i_conv_state,
            conv_state_bytes,
            i_k_swa,
            i_v_swa,
            i_k_full,
            i_v_full,
            i_logits,
            i_argmax,
            p_softcap,
            lm_head_ci: w_output.ci,
            lm_head_pi: w_output.pi,
            lm_head_canon: w_output.canon,
            emb_row_bytes,
            emb_canon,
            emb_bytes,
            emb_norm_w,
            elide_barriers: true,
        })
    }

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    /// Profile isolated execution of each kernel category (pre-recorded, 4x avg).
    pub fn profile_categories(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<()> {
        self.profile_steps(gpu, g, tok, pos, &self.steps, "M=1")
    }

    pub fn profile_batch_categories(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<()> {
        if let Some(ref sb) = self.steps_batch {
            self.profile_steps(gpu, g, tok, pos, sb, &format!("M={}", self.batch_m))
        } else {
            Ok(())
        }
    }

    fn profile_steps(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32, steps: &[InkStep], label: &str) -> Result<()> {
        let mut base = 0.0f64;
        for _ in 0..6 {
            let s = if label == "M=1" {
                self.step(gpu, g, tok, pos)?.1
            } else {
                self.step_batch(gpu, &vec![tok; self.batch_m], pos)?.1
            };
            base += s;
        }
        base /= 6.0;
        let mut cats: std::collections::BTreeMap<&'static str, Vec<Item>> = Default::default();
        for InkStep(pi, push, gx, gy, bar) in steps {
            let b = !self.elide_barriers || *bar;
            let tag = if push.len() == 40 {
                if self.pipes[*pi].n_bufs == 10 {
                    "kv_prep_app"
                } else {
                    let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    if op == 0 { "attn_append" } else { "attn_attend_q" }
                }
            } else if push.len() == 20 {
                let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                if self.pipes[*pi].n_bufs == 8 {
                    if apply_rw == 0 { "nvfp4_gate_up" } else { "nvfp4_down" }
                } else if apply_rw == 0 { "misc_exps_gu" } else { "misc_exps_dn" }
            } else if push.len() == 12 {
                "q8_attn"
            } else if push.len() == 8 {
                if *gx > 10000 { "kq_lm_head" } else { "kq_attn" }
            } else if push.len() == 32 {
                let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                match op {
                    OP_RMS_NORM_W_QUANT => "op_rmsnorm_q",
                    OP_DEPTH_MIX | OP_DEPTH_MIX_NORM_Q => "op_depth_mix",
                    OP_LOOP_PRE => "op_loop_pre",
                    OP_GEMV_F32 => "op_gemv_f32",
                    OP_LOOP_CTRL_UP => "op_loop_up",
                    OP_SHORT_CONV => "op_short_conv",
                    OP_L2_CLIP | OP_HEAD_RMS_UNIT => "op_clip_norm",
                    OP_SIGMOID_MUL_QUANT => "op_sig_mul_q",
                    OP_ROUTER_TOP8 => "op_router",
                    OP_SITU_QUANT => "op_situ_q",
                    OP_PUSH_NORM | OP_COPY_F32 => "op_copy_push",
                    OP_SOFTCAP_ARGMAX | OP_ARGMAX_REDUCE => "op_argmax",
                    _ => "op_other",
                }
            } else {
                "other"
            };
            cats.entry(tag).or_default().push(Item::Dispatch2(&self.pipes[*pi], push, *gx, *gy, b));
        }

        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, items) in &cats {
            let n = items.len();
            let rec = gpu.record_items(items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..4 { sum += gpu.submit_recorded(&rec)?; }
            rows.push((sum / 4.0 * 1000.0, n, *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!("=== Per-category isolated GPU time ({label}, base full step = {:.2} ms, sum = {:.2} ms) ===", base * 1000.0, sum_ms);
        for (ms, cnt, name) in rows {
            println!("  {:16}: {:6.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", name, ms, 100.0 * ms / sum_ms, cnt, ms * 1000.0 / cnt as f64);
        }
        Ok(())
    }

    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_conv_state], &vec![0u8; self.conv_state_bytes])?;
        Ok(())
    }

    /// Raw un-normed embedding lookup from resident pinned `token_embd.weight` (shared with DSpark).
    pub fn embed_token_raw(&self, tok: u32, out: &mut [f32]) {
        let row_slice = &self.emb_bytes[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        dequant_row(self.emb_canon, row_slice, out);
    }

    /// Normed embedding lookup for Inkling (`rms_norm(tok_embd[tok]) * token_embd_norm`).
    pub fn embed_token_f32(&self, tok: u32, out: &mut [f32]) {
        let e = self.cfg.n_embd;
        self.embed_token_raw(tok, out);
        let ss: f32 = out.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / e as f32 + self.cfg.rms_eps).sqrt();
        for (v, &w) in out.iter_mut().zip(&self.emb_norm_w) {
            *v = *v * sc * w;
        }
    }

    /// GPU buffer `[m_cap][4][n_embd]` f32 containing target taps `[5, 23, 41, 48]` from the last `step` / `step_batch`.
    pub fn taps_buf(&self) -> &Buf {
        &self.keep[self.i_taps]
    }

    /// Shared GPU `output.weight` (`lm_head`) codes/params buffers + canonical format (borrowed by DSpark).
    pub fn lm_head_bufs(&self) -> (&Buf, &Buf, Canonical) {
        (&self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], self.lm_head_canon)
    }

    /// Run one decode step for `tok` at `pos` via the pre-recorded command buffer.
    /// Zero per-token Vulkan recording, zero heap allocations on the dispatch path.
    pub fn step(&self, gpu: &Gpu, _g: &Gguf, tok: u32, pos: u32) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd;
        let mut emb = vec![0.0f32; e];
        self.embed_token_f32(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;
        let frame = [pos, self.cfg.tau(pos as usize).to_bits(), 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        let cmd = if self.elide_barriers { &self.cmd_elided } else { &self.cmd_full };
        let secs = gpu.submit_recorded(cmd)?;
        let mut tok_out = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok_out))?;
        Ok((tok_out[0], secs))
    }

    /// Run a batched `M`-token forward pass (`tokens.len() == self.batch_m`) at positions `pos0..pos0+M`.
    /// Does NOT overwrite live `conv_state` — caller MUST call `commit_conv(gpu, n_accepted)` afterwards!
    pub fn step_batch(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        let m = self.batch_m;
        if tokens.len() != m {
            bail!("step_batch expected {} tokens, got {}", m, tokens.len());
        }
        let cmd = self.cmd_batch.as_ref().context("InklingGpu built without batch_m > 1")?;
        let e = self.cfg.n_embd;
        let mut emb = vec![0.0f32; m * e];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed_token_f32(tok, &mut emb[i * e..(i + 1) * e]);
        }
        gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;
        let mut frame = [0u32; 16];
        frame[0] = pos0;
        for i in 0..m {
            frame[1 + i] = self.cfg.tau(pos0 as usize + i).to_bits();
        }
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        let secs = gpu.submit_recorded(cmd)?;
        let mut out = vec![0u32; m];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok((out, secs))
    }

    /// Commit post-token-(n_accepted-1) conv state snapshot to live `conv_state` (`1 <= n_accepted <= batch_m`, ~36 us).
    pub fn commit_conv(&self, gpu: &Gpu, n_accepted: usize) -> Result<()> {
        if n_accepted == 0 || n_accepted > self.cmd_commit_conv.len() {
            bail!("commit_conv n_accepted={n_accepted} out of 1..={}", self.cmd_commit_conv.len());
        }
        let _ = gpu.submit_recorded(&self.cmd_commit_conv[n_accepted - 1])?;
        Ok(())
    }

    /// Read softcapped logits `[0..vocab_unpadded]` for slot `slot` (`0` after `step()`, `0..batch_m` after `step_batch()`).
    pub fn read_softcapped_logits_slot(&self, gpu: &Gpu, slot: usize) -> Result<Vec<f32>> {
        let mut all = vec![0.0f32; (slot + 1) * self.cfg.vocab_padded];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut all))?;
        let mut logits = all[slot * self.cfg.vocab_padded..slot * self.cfg.vocab_padded + self.cfg.vocab_unpadded].to_vec();
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Read softcapped logits `[0..vocab_unpadded]` after `step()` (for temperature/top-p sampling).
    pub fn read_softcapped_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        self.read_softcapped_logits_slot(gpu, 0)
    }

    /// Streaming generation (batched prefill + decode) matching `GpuDecode`'s sink interface for `crates/serve`.
    pub fn generate_stream(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Ok(Vec::new());
        }
        let mut rng = Rng::new(sample.map(|(_, s)| s).unwrap_or(1));
        let mut next = 0u32;
        let mut pos = 0usize;
        let mut last_slot = 0usize;
        if self.batch_m > 1 {
            while pos + self.batch_m <= prompt.len() {
                let (preds, _) = self.step_batch(gpu, &prompt[pos..pos + self.batch_m], pos as u32)?;
                self.commit_conv(gpu, self.batch_m)?;
                next = preds[self.batch_m - 1];
                last_slot = self.batch_m - 1;
                pos += self.batch_m;
            }
        }
        while pos < prompt.len() {
            let (tok, _) = self.step(gpu, g, prompt[pos], pos as u32)?;
            next = tok;
            last_slot = 0;
            pos += 1;
        }
        if let Some((sc, _)) = sample {
            if sc.temp > 0.0 {
                let logits = self.read_softcapped_logits_slot(gpu, last_slot)?;
                next = sample_logits(&logits, sc, &mut rng);
            }
        }
        let mut out = Vec::with_capacity(max_new);
        let mut pos = prompt.len() as u32;
        for _ in 0..max_new {
            out.push(next);
            if !sink(next) {
                break;
            }
            if out.len() == max_new || pos + 1 >= self.ctx {
                break;
            }
            let (tok, _) = self.step(gpu, g, next, pos)?;
            next = if let Some((sc, _)) = sample {
                if sc.temp > 0.0 {
                    let logits = self.read_softcapped_logits(gpu)?;
                    sample_logits(&logits, sc, &mut rng)
                } else {
                    tok
                }
            } else {
                tok
            };
            pos += 1;
        }
        let _ = (&self.i_k_swa, &self.i_v_swa, &self.i_k_full, &self.i_v_full, &self.p_softcap);
        Ok(out)
    }

    /// Lossless greedy speculative streaming generation with DSpark + batched prefill.
    /// Guarantees bit-identical output to greedy `generate_stream` including `max_new`,
    /// `max_ctx`, and mid-block EOS/disconnect boundaries.
    pub fn generate_stream_spec(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        draft: &mut DsparkGpu,
        prompt: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats)> {
        let mut stats = SpecStats::default();
        if prompt.is_empty() || max_new == 0 {
            return Ok((Vec::new(), stats));
        }
        let n_draft = draft.n_draft;
        let verify_m = n_draft + 1;

        // 1. Batched prefill + inject taps into DSpark KV/f_rnn
        let mut pos = 0usize;
        let mut anchor = 0u32;
        if self.batch_m > 1 {
            while pos + self.batch_m <= prompt.len() {
                let (preds, s) = self.step_batch(gpu, &prompt[pos..pos + self.batch_m], pos as u32)?;
                self.commit_conv(gpu, self.batch_m)?;
                stats.prefill_secs += s;
                stats.inject_secs += draft.inject(gpu, pos as u32, self.batch_m)?;
                anchor = preds[self.batch_m - 1];
                pos += self.batch_m;
            }
        }
        while pos < prompt.len() {
            let (tok, s) = self.step(gpu, g, prompt[pos], pos as u32)?;
            stats.prefill_secs += s;
            stats.inject_secs += draft.inject(gpu, pos as u32, 1)?;
            anchor = tok;
            pos += 1;
        }

        // 2. Emit anchor token (first generated token from prompt's last position)
        let mut out = Vec::with_capacity(max_new);
        out.push(anchor);
        if !sink(anchor) || out.len() == max_new || pos + 1 >= self.ctx as usize {
            return Ok((out, stats));
        }

        // 3. Speculative loop (falls back cleanly to M=1 when remaining tokens <= 1, near ctx end, or anchor >= draft vocab)
        let mut batch = Vec::with_capacity(verify_m);
        while out.len() < max_new && pos + 1 < self.ctx as usize {
            let rem_toks = max_new - out.len();
            let rem_ctx = self.ctx as usize - pos;
            if self.batch_m != verify_m
                || rem_toks <= 1
                || rem_ctx <= verify_m
                || (anchor as usize) >= draft.cfg.vocab_unpadded
            {
                let (tok, s) = self.step(gpu, g, anchor, pos as u32)?;
                stats.verify_secs += s;
                stats.inject_secs += draft.inject(gpu, pos as u32, 1)?;
                out.push(tok);
                if !sink(tok) {
                    break;
                }
                anchor = tok;
                pos += 1;
                continue;
            }

            let (drafts, ds) = draft.draft(gpu, self, anchor, pos)?;
            stats.draft_secs += ds;
            stats.drafted += n_draft;
            stats.rounds += 1;

            batch.clear();
            batch.push(anchor);
            batch.extend_from_slice(&drafts);
            let (preds, vs) = self.step_batch(gpu, &batch, pos as u32)?;
            stats.verify_secs += vs;

            let mut n_acc = 0usize;
            for i in 0..n_draft {
                if preds[i] == drafts[i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            stats.accepted += n_acc;
            let n_commit = n_acc + 1;
            self.commit_conv(gpu, n_commit)?;
            stats.inject_secs += draft.inject(gpu, pos as u32, n_commit)?;

            let mut stopped = false;
            for &d in &drafts[..n_acc] {
                if out.len() >= max_new {
                    stopped = true;
                    break;
                }
                out.push(d);
                if !sink(d) {
                    stopped = true;
                    break;
                }
            }
            if stopped || out.len() >= max_new {
                break;
            }
            let bonus = preds[n_acc];
            out.push(bonus);
            if !sink(bonus) {
                break;
            }
            anchor = bonus;
            pos += n_commit;
        }
        Ok((out, stats))
    }
}
