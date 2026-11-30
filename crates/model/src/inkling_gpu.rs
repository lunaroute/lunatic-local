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

use crate::inkling::InklingConfig;
use crate::sample::{sample as sample_logits, Rng, SampleCfg};
use anyhow::{anyhow, bail, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::collections::HashMap;
use vk::{Buf, Gpu, Item, Pipe};

enum InkStep {
    /// Static push, (pipe_idx, push_bytes, gx, gy, barrier_before)
    Fixed(usize, Vec<u8>, u32, u32, bool),
    /// Dynamic L2_CLIP on full-attn Q or R (needs tau(pos)): (pipe_idx, hd, has_scale, threshold, gx, barrier_before)
    DynClipTau(usize, u32, u32, f32, u32, bool),
    /// Dynamic KV append/attend (needs pos): (pipe_idx, op, ring_mask, window, extent, slot_base, n_kv, gqa_rep, kq_scale, gx, barrier_before)
    DynAttn(usize, u32, u32, u32, u32, u32, u32, u32, f32, u32, bool),
}

pub struct InklingGpu {
    pub cfg: InklingConfig,
    pub ctx: u32,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    steps: Vec<InkStep>,
    // key buffer indices in `keep`
    i_cur: usize,
    i_conv_state: usize,
    conv_state_bytes: usize,
    i_k_swa: usize,
    i_v_swa: usize,
    i_k_full: usize,
    i_v_full: usize,
    i_logits: usize,
    i_argmax: usize,
    /// Softcap-in-place + argmax pipe (used when caller needs true logits for sampling)
    p_softcap: usize,
    /// token_embd.weight row size on host GGUF mmap
    emb_row_bytes: usize,
    emb_canon: Canonical,
    emb_norm_w: Vec<f32>,
    /// toggle barrier elision between disjoint dispatches (default: enabled)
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
    /// Build a matvec pipe reading `(q8, sa)` (or `x_f32` for F32/BF16-as-F32) -> `out`.
    /// For `mode == 1` on Q8_0, fuses `out[r] *= sigmoid(acc)` (unused for KQ).
    fn pipe(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        x_off: u32,
        q8_mode: u32,
    ) -> Result<(usize, Vec<u8>, u32)> {
        match self.canon {
            Canonical::Q8 => {
                let p = pipe_q8(gpu, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: q8_mode };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let (fmt, cb, pb) = match self.canon {
                    Canonical::Q4K => (5, 128, 16),
                    Canonical::Q5K => (6, 160, 16),
                    _ => (7, 192, 18),
                };
                let p = gpu.new_pipe(
                    kernels::KQ_SPV,
                    &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]],
                    8,
                    256,
                    &[(0, fmt), (1, cb), (2, pb)],
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8)))
            }
            Canonical::F32 => {
                let d = &keep[self.pi]; // dummy
                let p = pipe_ink_op(gpu, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, x_off, 0, 0, 0.0, 0.0);
                Ok((push_pipe(pipes, p), push, self.rows.div_ceil(8)))
            }
            other => bail!("unsupported dense weight format {other:?} in InklingGpu"),
        }
    }
}

struct PhysLayer {
    is_swa: bool,
    // norms & queries & clips & conv weights (f32 bufs in `keep`)
    i_res_q: Option<usize>,
    i_ffn_res_q: usize,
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
        // Scratch / activation planes (all tiny, ~2 MB total!)
        let i_cur = alloc_f32(&mut keep, gpu, e)?;
        let i_ffn_inp = alloc_f32(&mut keep, gpu, e)?;
        let i_prelude = alloc_f32(&mut keep, gpu, e)?;
        let i_bank_out = alloc_f32(&mut keep, gpu, e)?;
        let i_blocks = alloc_f32(&mut keep, gpu, 6 * e)?; // 0..3 = blocks, 4 = saved bank
        let i_mix_out = alloc_f32(&mut keep, gpu, 3 * e)?; // Q, K, V inputs
        let i_msg_out = alloc_f32(&mut keep, gpu, 4 * e)?; // Q, K, V, FFN loop messages
        let i_ctrl_in = alloc_f32(&mut keep, gpu, 2 * e)?;
        let i_ctrl_h = alloc_f32(&mut keep, gpu, cfg.gate_rank)?;
        let i_ffn_mix = alloc_f32(&mut keep, gpu, e)?;

        // Normed f32 + Q8/SA planes (up to 3 distinct attn inputs: 0=Q, 1=K, 2=V)
        let i_x0 = alloc_f32(&mut keep, gpu, e)?;
        let i_x1 = alloc_f32(&mut keep, gpu, e)?;
        let i_x2 = alloc_f32(&mut keep, gpu, e)?;
        let i_q8_0 = alloc_f32(&mut keep, gpu, e / 4)?;
        let i_sa_0 = alloc_f32(&mut keep, gpu, e / 32)?;
        let i_q8_1 = alloc_f32(&mut keep, gpu, e / 4)?;
        let i_sa_1 = alloc_f32(&mut keep, gpu, e / 32)?;
        let i_q8_2 = alloc_f32(&mut keep, gpu, e / 4)?;
        let i_sa_2 = alloc_f32(&mut keep, gpu, e / 32)?;

        let i_q = alloc_f32(&mut keep, gpu, nh * hd)?;
        let i_k_raw = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_v_raw = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_k = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_v = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_r = alloc_f32(&mut keep, gpu, nh * n_rel)?;
        let i_sinks = alloc_f32(&mut keep, gpu, nh)?;
        let i_k_dyn = alloc_f32(&mut keep, gpu, nkv * 4)?;
        let i_v_dyn = alloc_f32(&mut keep, gpu, nkv * 4)?;
        let i_gate = alloc_f32(&mut keep, gpu, nh * hd)?;
        let i_attn_out = alloc_f32(&mut keep, gpu, nh * hd)?;
        let i_q8_attn = alloc_f32(&mut keep, gpu, (nh * hd) / 4)?;
        let i_sa_attn = alloc_f32(&mut keep, gpu, (nh * hd) / 32)?;
        let i_wo_out = alloc_f32(&mut keep, gpu, e)?;

        // MoE scratch
        let i_router = alloc_f32(&mut keep, gpu, n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, k_exp)?; // u32
        let i_exp_w = alloc_f32(&mut keep, gpu, k_exp)?;
        let i_gu_out = alloc_f32(&mut keep, gpu, k_exp * 2 * n_ff)?;
        let i_q8_mid = alloc_f32(&mut keep, gpu, k_exp * (n_ff / 4))?;
        let i_sa_mid = alloc_f32(&mut keep, gpu, k_exp * (n_ff / 32))?;
        let i_dn_out = alloc_f32(&mut keep, gpu, k_exp * e)?;

        // Output scratch
        let i_logits = alloc_f32(&mut keep, gpu, cfg.vocab_padded)?;
        let i_argmax = alloc_f32(&mut keep, gpu, 1)?;

        // Conv state across all 48 slots: per slot = k(1024*3) + v(1024*3) + attn(2304*3) + ffn(2304*3)
        let kv_dim = nkv * hd;
        let slot_conv_floats = (kv_dim + kv_dim + e + e) * 3;
        let conv_state_floats = cfg.n_slots() * slot_conv_floats;
        let i_conv_state = alloc_f32(&mut keep, gpu, conv_state_floats)?;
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
            let i_res_q = if ip > 0 {
                Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_res_query.weight"))?)?)
            } else {
                None
            };
            let i_ffn_res_q = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.ffn_res_query.weight"))?)?;
            let (i_attn_norm, i_q_norm, i_k_norm, i_v_norm) = if is_swa {
                (
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_norm.weight"))?)?),
                    None, None, None,
                )
            } else {
                (
                    None,
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_q_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_k_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_v_inp_norm.weight"))?)?),
                )
            };
            let i_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.ffn_norm.weight"))?)?;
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
                is_swa, i_res_q, i_ffn_res_q, i_attn_norm, i_q_norm, i_k_norm, i_v_norm,
                i_ffn_norm, i_q_clip, i_r_clip, i_rel_bias, i_k_conv, i_v_conv,
                i_attn_post_conv, i_ffn_post_conv, i_exp_bias,
                wq, wk, wv, wo, wgate, wrel, wsink, wk_conv_proj, wv_conv_proj, wrouter,
                gu_exps: (gu_ci, gu_pi, gu_c, gu_sc),
                dn_exps: (dn_ci, dn_pi, dn_c, dn_sc),
                loop_msg_q, loop_down, loop_gain, loop_forget,
            });
        }

        // Output head weights
        let i_out_res_q = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_res_query.weight")?)?;
        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let w_output = load_dense(&mut keep, "output.weight")?;

        // ---- Shared reusable pipes ----
        let p_push_cur_to_blocks = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_cur], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_prelude = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_cur], &keep[i_prelude], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_bank_out = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_cur], &keep[i_bank_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_prelude_to_cur = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_prelude], &keep[i_cur], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_blocks = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_blocks], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_loop_pre_mix = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_mix_out], &keep[i_msg_out], &keep[i_ctrl_in], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_loop_pre_ffn = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_ffn_mix], &keep[i_msg_out], &keep[i_ctrl_in], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_clip_k = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_k], &keep[i_dummy], &keep[i_k], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_norm_v = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_v], &keep[i_dummy], &keep[i_v], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_sig_mul_q = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_attn_out], &keep[i_gate], &keep[i_dummy], &keep[i_q8_attn], &keep[i_sa_attn], &keep[i_dummy])?);
        let p_situ_q = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_gu_out], &keep[i_dummy], &keep[i_dummy], &keep[i_q8_mid], &keep[i_sa_mid], &keep[i_dummy])?);
        let p_app_swa = push_pipe(&mut pipes, pipe_ink_attn(gpu, &keep[i_k], &keep[i_v], &keep[i_k_swa], &keep[i_v_swa], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_app_full = push_pipe(&mut pipes, pipe_ink_attn(gpu, &keep[i_k], &keep[i_v], &keep[i_k_full], &keep[i_v_full], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_softcap = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_logits], &keep[i_dummy], &keep[i_dummy], &keep[i_argmax], &keep[i_dummy], &keep[i_dummy])?);

        // ---- Build static 48-visit schedule ----
        let mut steps: Vec<InkStep> = Vec::with_capacity(1600);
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

        let mut prev_pass: Option<usize> = None;
        let mut entered_loop = false;
        let mut n_blocks_cur: u32 = 0;

        for &(slot, ip, pass_opt) in &sched {
            // Prelude -> Loop pass 0 boundary: save prelude
            if !entered_loop && ip == cfg.core_start {
                entered_loop = true;
                steps.push(InkStep::Fixed(
                    p_copy_cur_to_prelude,
                    ink_op_push(OP_COPY_F32, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                    (e as u32).div_ceil(256),
                    1,
                    true,
                ));
            }
            // Start of loop pass 1 or 2: save bank (blocks[2] -> blocks[4]), save cur -> bank_out, restore prelude -> cur
            if pass_opt.is_some() && pass_opt != prev_pass {
                steps.push(InkStep::Fixed(
                    p_copy_blocks,
                    ink_op_push(OP_COPY_F32, e as u32, (2 * e) as u32, (4 * e) as u32, 0, 0, 0.0, 0.0),
                    (e as u32).div_ceil(256),
                    1,
                    true,
                ));
                steps.push(InkStep::Fixed(
                    p_copy_cur_to_bank_out,
                    ink_op_push(OP_COPY_F32, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                    (e as u32).div_ceil(256),
                    1,
                    false,
                ));
                steps.push(InkStep::Fixed(
                    p_copy_prelude_to_cur,
                    ink_op_push(OP_COPY_F32, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                    (e as u32).div_ceil(256),
                    1,
                    true,
                ));
                n_blocks_cur = 1; // reset to prelude_blocks ([b0])
            }
            prev_pass = pass_opt;

            let pl = &phys_layers[ip];
            let has_loop = pass_opt.is_some();
            let starts_block = ip % cfg.attn_res_block_size == 0;
            let push_slot = if starts_block { n_blocks_cur } else { 99 };

            // A. If loop pass > 0: compute 4 cross-pass messages from bank (blocks[4]) + bank_out
            if has_loop {
                let mq = pl.loop_msg_q.unwrap();
                let p_msg = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_blocks], &keep[i_bank_out], &keep[mq], &keep[i_msg_out], &keep[i_dummy], &keep[i_dummy])?);
                steps.push(InkStep::Fixed(
                    p_msg,
                    ink_op_push(OP_DEPTH_MIX, e as u32, 1, 4, 99, 0, 1e-6, inv_sqrt_e),
                    4,
                    1,
                    true,
                ));
            }

            // B. Attention input depth mix (and free push of norm(cur) into blocks[push_slot] on block starts!)
            let attn_in_buf = if let Some(rq) = pl.i_res_q {
                let n_q: u32 = if pl.is_swa { 1 } else { 3 };
                let p_mix = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_blocks], &keep[i_cur], &keep[rq], &keep[i_mix_out], &keep[i_blocks], &keep[i_dummy])?);
                steps.push(InkStep::Fixed(
                    p_mix,
                    ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, push_slot, 0, 1e-6, inv_sqrt_e),
                    n_q,
                    1,
                    !has_loop, // independent of msg mix!
                ));
                if starts_block { n_blocks_cur += 1; }
                i_mix_out
            } else {
                // ip == 0: push norm(cur) -> blocks[0], no mix
                steps.push(InkStep::Fixed(
                    p_push_cur_to_blocks,
                    ink_op_push(OP_PUSH_NORM, e as u32, 0, 0, 0, 0, 1e-6, 0.0),
                    1,
                    1,
                    true,
                ));
                n_blocks_cur = 1;
                i_cur
            };

            // C. Optional loop control on Q, K, V inputs (slots 0, 1, 2 of i_mix_out)
            if has_loop {
                let downs = pl.loop_down.as_ref().unwrap();
                let gains = pl.loop_gain.unwrap();
                let forgets = pl.loop_forget.unwrap();
                for j in 0..3usize {
                    let cur_off = if pl.is_swa { 0 } else { (j * e) as u32 };
                    let msg_off = (j * e) as u32;
                    let dst_off = (j * e) as u32;
                    // For SWA pass > 0, mix_out only filled slot 0 — write j=2,1,0 in reverse
                    // so slot 0 isn't overwritten before j=1,2 read it!
                    let jj = if pl.is_swa { 2 - j } else { j };
                    let c_off = if pl.is_swa { 0 } else { (jj * e) as u32 };
                    let m_off = (jj * e) as u32;
                    let d_off = (jj * e) as u32;
                    let _ = (cur_off, msg_off, dst_off);

                    steps.push(InkStep::Fixed(
                        p_loop_pre_mix,
                        ink_op_push(OP_LOOP_PRE, c_off, m_off, e as u32, 0, 0, 1e-6, 0.0),
                        2,
                        1,
                        true,
                    ));
                    let (pd, pushd, gd) = downs[jj].pipe(gpu, &keep, &mut pipes, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h, 0, 0)?;
                    steps.push(InkStep::Fixed(pd, pushd, gd, 1, true));
                    let p_up = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[gains[jj]], &keep[forgets[jj]], &keep[i_ctrl_h], &keep[i_mix_out], &keep[i_msg_out], &keep[i_mix_out])?);
                    steps.push(InkStep::Fixed(
                        p_up,
                        ink_op_push(OP_LOOP_CTRL_UP, e as u32, c_off, m_off, d_off, 0, 0.0, 0.0),
                        (e as u32).div_ceil(8),
                        1,
                        true,
                    ));
                }
            }

            // D. Input RMSNorm + Q8 quantize (1 input for SWA non-loop; 3 distinct for full-attn or loop)
            let three_inputs = !pl.is_swa || has_loop;
            let (in_x1, in_q8_1, in_sa_1, in_x2, in_q8_2, in_sa_2) = if !three_inputs {
                let nw = pl.i_attn_norm.unwrap();
                let pn = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[attn_in_buf], &keep[nw], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                steps.push(InkStep::Fixed(pn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, 0, 0, eps, 0.0), 1, 1, true));
                (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
            } else {
                let (nq, nk, nv) = if pl.is_swa {
                    let nw = pl.i_attn_norm.unwrap();
                    (nw, nw, nw)
                } else {
                    (pl.i_q_norm.unwrap(), pl.i_k_norm.unwrap(), pl.i_v_norm.unwrap())
                };
                let pn0 = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[attn_in_buf], &keep[nq], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                let pn1 = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[attn_in_buf], &keep[nk], &keep[i_x1], &keep[i_q8_1], &keep[i_sa_1], &keep[i_dummy])?);
                let pn2 = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[attn_in_buf], &keep[nv], &keep[i_x2], &keep[i_q8_2], &keep[i_sa_2], &keep[i_dummy])?);
                steps.push(InkStep::Fixed(pn0, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, 0, 0, eps, 0.0), 1, 1, true));
                steps.push(InkStep::Fixed(pn1, ink_op_push(OP_RMS_NORM_W_QUANT, e as u32, e as u32, if pl.is_swa { 0 } else { 1 }, 0, 0, eps, 0.0), 1, 1, false));
                steps.push(InkStep::Fixed(pn2, ink_op_push(OP_RMS_NORM_W_QUANT, (2 * e) as u32, e as u32, if pl.is_swa { 0 } else { 1 }, 0, 0, eps, 0.0), 1, 1, false));
                (i_x1, i_q8_1, i_sa_1, i_x2, i_q8_2, i_sa_2)
            };

            // E. All attention input projections (disjoint outputs -> single barrier before first, none between!)
            let (pq, pushq, gq) = pl.wq.pipe(gpu, &keep, &mut pipes, i_x0, i_q8_0, i_sa_0, i_q, 0, 0)?;
            let (pk, pushk, gk) = pl.wk.pipe(gpu, &keep, &mut pipes, in_x1, in_q8_1, in_sa_1, i_k_raw, 0, 0)?;
            let (pv, pushv, gv) = pl.wv.pipe(gpu, &keep, &mut pipes, in_x2, in_q8_2, in_sa_2, i_v_raw, 0, 0)?;
            let (pr, pushr, gr) = pl.wrel.pipe(gpu, &keep, &mut pipes, i_x0, i_q8_0, i_sa_0, i_r, 0, 0)?;
            let (ps, pushs, gs) = pl.wsink.pipe(gpu, &keep, &mut pipes, i_x0, i_dummy, i_dummy, i_sinks, 0, 0)?;
            let (pg, pushg, gg) = pl.wgate.pipe(gpu, &keep, &mut pipes, i_x0, i_q8_0, i_sa_0, i_gate, 0, 0)?;
            steps.push(InkStep::Fixed(pq, pushq, gq, 1, true));
            steps.push(InkStep::Fixed(pk, pushk, gk, 1, false));
            steps.push(InkStep::Fixed(pv, pushv, gv, 1, false));
            steps.push(InkStep::Fixed(pr, pushr, gr, 1, false));
            steps.push(InkStep::Fixed(ps, pushs, gs, 1, false));
            steps.push(InkStep::Fixed(pg, pushg, gg, 1, false));
            if !pl.is_swa {
                let (pkd, pushkd, gkd) = pl.wk_conv_proj.as_ref().unwrap().pipe(gpu, &keep, &mut pipes, in_x1, i_dummy, i_dummy, i_k_dyn, 0, 0)?;
                let (pvd, pushvd, gvd) = pl.wv_conv_proj.as_ref().unwrap().pipe(gpu, &keep, &mut pipes, in_x2, i_dummy, i_dummy, i_v_dyn, 0, 0)?;
                steps.push(InkStep::Fixed(pkd, pushkd, gkd, 1, false));
                steps.push(InkStep::Fixed(pvd, pushvd, gvd, 1, false));
            }

            // F. K/V short conv + Q/R L2 clip (Q/R clip is independent of K/V conv!)
            let slot_conv_base = (slot * slot_conv_floats) as u32;
            let k_st_off = slot_conv_base;
            let v_st_off = slot_conv_base + (kv_dim * 3) as u32;
            let attn_st_off = v_st_off + (kv_dim * 3) as u32;
            let ffn_st_off = attn_st_off + (e * 3) as u32;

            let p_kc = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_k_raw], &keep[pl.i_k_conv], &keep[i_k_dyn], &keep[i_conv_state], &keep[i_dummy], &keep[i_k])?);
            let p_vc = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_v_raw], &keep[pl.i_v_conv], &keep[i_v_dyn], &keep[i_conv_state], &keep[i_dummy], &keep[i_v])?);
            let kv_flags = if pl.is_swa { 0u32 } else { 1u32 };
            let kv_sc = if pl.is_swa { sc_stat } else { sc_dyn };
            steps.push(InkStep::Fixed(p_kc, ink_op_push(OP_SHORT_CONV, kv_dim as u32, k_st_off, 7, kv_flags, 0, kv_sc, 0.0), (kv_dim as u32).div_ceil(256), 1, true));
            steps.push(InkStep::Fixed(p_vc, ink_op_push(OP_SHORT_CONV, kv_dim as u32, v_st_off, 7, kv_flags, 0, kv_sc, 0.0), (kv_dim as u32).div_ceil(256), 1, false));

            let p_clip_q = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_q], &keep[pl.i_q_clip], &keep[i_q], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
            let p_clip_r = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_r], &keep[pl.i_r_clip], &keep[i_r], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
            if pl.is_swa {
                steps.push(InkStep::Fixed(p_clip_q, ink_op_push(OP_L2_CLIP, hd as u32, 1, 0, 0, 0, cfg.qk_clip, 1.0), nh as u32, 1, false));
                steps.push(InkStep::Fixed(p_clip_r, ink_op_push(OP_L2_CLIP, n_rel as u32, 1, 0, 0, 0, cfg.relative_clip, 1.0), nh as u32, 1, false));
            } else {
                steps.push(InkStep::DynClipTau(p_clip_q, hd as u32, 1, cfg.qk_clip, nh as u32, false));
                steps.push(InkStep::DynClipTau(p_clip_r, n_rel as u32, 1, cfg.relative_clip, nh as u32, false));
            }

            // K clip + V unit RMSNorm (depend on K/V conv)
            steps.push(InkStep::Fixed(p_clip_k, ink_op_push(OP_L2_CLIP, hd as u32, 0, 0, 0, 0, cfg.qk_clip, 1.0), nkv as u32, 1, true));
            steps.push(InkStep::Fixed(p_norm_v, ink_op_push(OP_HEAD_RMS_UNIT, hd as u32, 0, 0, 0, 0, eps, 0.0), nkv as u32, 1, false));

            // G. KV append + on-the-fly relative-bias zero-sink attend
            let (p_app, i_kc, i_vc, ring_mask, window, slot_base) = if pl.is_swa {
                let sidx = swa_slot_idx[&slot];
                (p_app_swa, i_k_swa, i_v_swa, swa_ring - 1, cfg.n_swa as u32, (sidx as u64 * swa_ring as u64 * kvw2) as u32)
            } else {
                let sidx = full_slot_idx[&slot];
                (p_app_full, i_k_full, i_v_full, ctx_pow2 - 1, u32::MAX, (sidx as u64 * ctx_pow2 as u64 * kvw2) as u32)
            };
            let p_att = push_pipe(&mut pipes, pipe_ink_attn(gpu, &keep[i_q], &keep[i_r], &keep[i_kc], &keep[i_vc], &keep[pl.i_rel_bias], &keep[i_sinks], &keep[i_attn_out])?);
            let extent = if pl.is_swa { cfg.n_swa } else { cfg.n_relative_extent } as u32;
            steps.push(InkStep::DynAttn(p_app, 0, ring_mask, window, extent, slot_base, nkv as u32, (nh / nkv) as u32, kq_scale, (kvw2 as u32).div_ceil(256), true));
            steps.push(InkStep::DynAttn(p_att, 1, ring_mask, window, extent, slot_base, nkv as u32, (nh / nkv) as u32, kq_scale, nh as u32, true));

            // H. Fused sigmoid(gate) * attn_out + quantize -> wo -> attn_post_conv (+ optional outer res -> ffn_inp)
            steps.push(InkStep::Fixed(
                p_sig_mul_q,
                ink_op_push(OP_SIGMOID_MUL_QUANT, ((nh * hd) / 32) as u32, 0, 0, 0, 0, 0.0, 0.0),
                (((nh * hd) / 32) as u32).div_ceil(8),
                1,
                true,
            ));
            let (pwo, pushwo, gwo) = pl.wo.pipe(gpu, &keep, &mut pipes, i_dummy, i_q8_attn, i_sa_attn, i_wo_out, 0, 0)?;
            steps.push(InkStep::Fixed(pwo, pushwo, gwo, 1, true));
            let p_ac = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_wo_out], &keep[pl.i_attn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_cur], &keep[i_ffn_inp])?);
            let ac_flags = if starts_block { 0u32 } else { 2u32 }; // bit 1 = add inp_sa (still in i_cur!)
            steps.push(InkStep::Fixed(p_ac, ink_op_push(OP_SHORT_CONV, e as u32, attn_st_off, 0, ac_flags, 0, sc_stat, 0.0), (e as u32).div_ceil(256), 1, true));

            // I. FFN depth mix + optional loop control (ctrl 3 = FFN) + RMSNorm + quantize
            let p_fmix = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_blocks], &keep[i_ffn_inp], &keep[pl.i_ffn_res_q], &keep[i_ffn_mix], &keep[i_dummy], &keep[i_dummy])?);
            steps.push(InkStep::Fixed(
                p_fmix,
                ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, 99, 0, 1e-6, inv_sqrt_e),
                1,
                1,
                true,
            ));
            if has_loop {
                let downs = pl.loop_down.as_ref().unwrap();
                let gains = pl.loop_gain.unwrap();
                let forgets = pl.loop_forget.unwrap();
                let m_off = (3 * e) as u32;
                steps.push(InkStep::Fixed(p_loop_pre_ffn, ink_op_push(OP_LOOP_PRE, 0, m_off, e as u32, 0, 0, 1e-6, 0.0), 2, 1, true));
                let (pd, pushd, gd) = downs[3].pipe(gpu, &keep, &mut pipes, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h, 0, 0)?;
                steps.push(InkStep::Fixed(pd, pushd, gd, 1, true));
                let p_up = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[gains[3]], &keep[forgets[3]], &keep[i_ctrl_h], &keep[i_ffn_mix], &keep[i_msg_out], &keep[i_ffn_mix])?);
                steps.push(InkStep::Fixed(p_up, ink_op_push(OP_LOOP_CTRL_UP, e as u32, 0, m_off, 0, 0, 0.0, 0.0), (e as u32).div_ceil(8), 1, true));
            }
            let p_fn = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_ffn_mix], &keep[pl.i_ffn_norm], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
            steps.push(InkStep::Fixed(p_fn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, 0, 0, eps, 0.0), 1, 1, true));

            // J. Router matvec + top-8 select
            let (prt, pushrt, grt) = pl.wrouter.pipe(gpu, &keep, &mut pipes, i_x0, i_dummy, i_dummy, i_router, 0, 0)?;
            steps.push(InkStep::Fixed(prt, pushrt, grt, 1, true));
            let b_eb = pl.i_exp_bias.unwrap_or(i_dummy);
            let p_top8 = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_router], &keep[b_eb], &keep[i_dummy], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_dummy])?);
            steps.push(InkStep::Fixed(
                p_top8,
                ink_op_push(OP_ROUTER_TOP8, n_exp as u32, pl.i_exp_bias.is_some() as u32, k_exp as u32, 0, 0, cfg.expert_weights_scale, 0.0),
                1,
                1,
                true,
            ));

            // K. Experts: gate_up -> fused SiTU+quant -> down (with folded scale + routing weight!) -> fused sum8+short_conv+add -> cur
            let (gu_ci, gu_pi, gu_c, gu_sc) = pl.gu_exps;
            if gu_c == Canonical::Nvfp4 {
                let ws = gu_sc.context("NVFP4 gate_up missing .scale")?;
                let p_gu = push_pipe(&mut pipes, pipe_nvfp4_id(gpu, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[i_exp_ids], &keep[ws], &keep[i_exp_w], &keep[i_gu_out])?);
                let pc = PcNvfp4Id { n_rows: (2 * n_ff) as u32, n_blocks64: (e / 64) as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
                steps.push(InkStep::Fixed(p_gu, bytemuck::bytes_of(&pc).to_vec(), ((2 * n_ff) as u32).div_ceil(8), k_exp as u32, true));
            } else {
                let fmt = misc_fmt(gu_c)?;
                let nb = (e / gu_c.block_elems() as usize) as u32;
                let p_gu = push_pipe(&mut pipes, pipe_id_misc(gpu, fmt, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_gu_out])?);
                let pc = PcIdMisc { n_rows: (2 * n_ff) as u32, n_blocks: nb, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
                steps.push(InkStep::Fixed(p_gu, bytemuck::bytes_of(&pc).to_vec(), ((2 * n_ff) as u32).div_ceil(8), k_exp as u32, true));
            }

            let n_grp = (n_ff / 32) as u32;
            steps.push(InkStep::Fixed(
                p_situ_q,
                ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, 0, 0, 0, cfg.situ_beta, cfg.situ_linear_beta),
                n_grp.div_ceil(8),
                k_exp as u32,
                true,
            ));

            let (dn_ci, dn_pi, dn_c, dn_sc) = pl.dn_exps;
            if dn_c == Canonical::Nvfp4 {
                let ws = dn_sc.context("NVFP4 down missing .scale")?;
                let p_dn = push_pipe(&mut pipes, pipe_nvfp4_id(gpu, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[i_exp_ids], &keep[ws], &keep[i_exp_w], &keep[i_dn_out])?);
                let pc = PcNvfp4Id { n_rows: e as u32, n_blocks64: (n_ff / 64) as u32, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                steps.push(InkStep::Fixed(p_dn, bytemuck::bytes_of(&pc).to_vec(), (e as u32).div_ceil(8), k_exp as u32, true));
            } else {
                let fmt = misc_fmt(dn_c)?;
                let nb = (n_ff / dn_c.block_elems() as usize) as u32;
                let p_dn = push_pipe(&mut pipes, pipe_id_misc(gpu, fmt, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_dn_out])?);
                let pc = PcIdMisc { n_rows: e as u32, n_blocks: nb, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                steps.push(InkStep::Fixed(p_dn, bytemuck::bytes_of(&pc).to_vec(), (e as u32).div_ceil(8), k_exp as u32, true));
            }

            // Fused sum8_experts + ffn_post_conv + residual add (ffn_inp) -> cur
            let p_fc = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_dn_out], &keep[pl.i_ffn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_ffn_inp], &keep[i_cur])?);
            steps.push(InkStep::Fixed(
                p_fc,
                ink_op_push(OP_SHORT_CONV, e as u32, ffn_st_off, 0, 2 | 4, 0, sc_stat, 0.0),
                (e as u32).div_ceil(256),
                1,
                true,
            ));
        }

        // ---- Output head: depth_mix -> output_norm + quant -> lm_head -> argmax ----
        let p_omix = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_blocks], &keep[i_cur], &keep[i_out_res_q], &keep[i_ffn_mix], &keep[i_dummy], &keep[i_dummy])?);
        steps.push(InkStep::Fixed(p_omix, ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, 99, 0, 1e-6, inv_sqrt_e), 1, 1, true));
        let p_on = push_pipe(&mut pipes, pipe_ink_op(gpu, &keep[i_ffn_mix], &keep[i_out_norm], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
        steps.push(InkStep::Fixed(p_on, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 0, 0, 0, eps, 0.0), 1, 1, true));
        let (plm, pushlm, glm) = w_output.pipe(gpu, &keep, &mut pipes, i_x0, i_q8_0, i_sa_0, i_logits, 0, 0)?;
        steps.push(InkStep::Fixed(plm, pushlm, glm, 1, true));
        // Greedy argmax (tanh softcap is strictly monotonic so argmax is identical; softcap runs on demand for sampling)
        steps.push(InkStep::Fixed(
            p_softcap,
            ink_op_push(OP_SOFTCAP_ARGMAX, cfg.vocab_unpadded as u32, 0, 0, 0, 0, cfg.final_logit_softcap, 0.0),
            1,
            1,
            true,
        ));

        // Host embedding metadata
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_norm_w = dequant_gguf_f32(g, "token_embd_norm.weight")?;

        Ok(Self {
            cfg: cfg.clone(),
            ctx: ctx_pow2,
            pipes,
            keep,
            steps,
            i_cur,
            i_conv_state,
            conv_state_bytes,
            i_k_swa,
            i_v_swa,
            i_k_full,
            i_v_full,
            i_logits,
            i_argmax,
            p_softcap,
            emb_row_bytes,
            emb_canon,
            emb_norm_w,
            elide_barriers: true,
        })
    }

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    /// Profile by kernel kind: time full graph minus each category (or per-category isolated sweep)
    /// using Vulkan timestamp-free masked runs — fast, zero-overhead insight into where ms go.
    pub fn profile_categories(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<()> {
        // Measure baseline full step (avg of 6 runs at same pos — read-only approx after first)
        let mut base = 0.0f64;
        for _ in 0..6 {
            let (_, s) = self.step(gpu, g, tok, pos)?;
            base += s;
        }
        base /= 6.0;
        // Classify every step by push/pipe signature via step tags!
        // Measure isolated execution of each category by submitting only steps in that category (4x avg).
        let tau = self.cfg.tau(pos as usize);
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for s in &self.steps {
            match s {
                InkStep::DynClipTau(_, hd, has_sc, thr, _, _) => {
                    dyn_pushes.push(ink_op_push(OP_L2_CLIP, *hd, *has_sc, 0, 0, 0, *thr, tau));
                }
                InkStep::DynAttn(_, op, ring_mask, window, extent, slot_base, n_kv, gqa_rep, kq_scale, _, _) => {
                    let pc = PcInkAttn {
                        op: *op, pos, ring_mask: *ring_mask, window: *window, extent: *extent,
                        slot_base: *slot_base, n_kv: *n_kv, gqa_rep: *gqa_rep, kq_scale: *kq_scale,
                    };
                    dyn_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                }
                InkStep::Fixed(..) => {}
            }
        }
        // Group steps by (push_len, gx, gy, op_tag)
        let mut cats: std::collections::BTreeMap<&'static str, Vec<Item>> = Default::default();
        let mut di = 0usize;
        for s in &self.steps {
            let (tag, item) = match s {
                InkStep::Fixed(pi, push, gx, gy, bar) => {
                    let b = !self.elide_barriers || *bar;
                    let tag = if push.len() == 20 {
                        let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                        let n_blk = u32::from_le_bytes(push[4..8].try_into().unwrap());
                        if self.pipes[*pi].n_bufs == 8 {
                            if apply_rw == 0 { "nvfp4_gate_up" } else { "nvfp4_down" }
                        } else if n_blk > 0 {
                            if apply_rw == 0 { "misc_exps_gu" } else { "misc_exps_dn" }
                        } else { "misc_exps" }
                    } else if push.len() == 12 {
                        "q8_attn"
                    } else if push.len() == 8 {
                        if *gx > 10000 { "kq_lm_head" } else { "kq_attn" }
                    } else if push.len() == 32 {
                        let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                        match op {
                            OP_RMS_NORM_W_QUANT => "op_rmsnorm_q",
                            OP_DEPTH_MIX => "op_depth_mix",
                            OP_LOOP_PRE => "op_loop_pre",
                            OP_GEMV_F32 => "op_gemv_f32",
                            OP_LOOP_CTRL_UP => "op_loop_up",
                            OP_SHORT_CONV => "op_short_conv",
                            OP_L2_CLIP | OP_HEAD_RMS_UNIT => "op_clip_norm",
                            OP_SIGMOID_MUL_QUANT => "op_sig_mul_q",
                            OP_ROUTER_TOP8 => "op_router",
                            OP_SITU_QUANT => "op_situ_q",
                            OP_PUSH_NORM | OP_COPY_F32 => "op_copy_push",
                            OP_SOFTCAP_ARGMAX => "op_argmax",
                            _ => "op_other",
                        }
                    } else {
                        "other"
                    };
                    (tag, Item::Dispatch2(&self.pipes[*pi], push, *gx, *gy, b))
                }
                InkStep::DynClipTau(pi, _, _, _, gx, bar) => {
                    let it = Item::Dispatch2(&self.pipes[*pi], &dyn_pushes[di], *gx, 1, !self.elide_barriers || *bar);
                    di += 1;
                    ("op_clip_norm", it)
                }
                InkStep::DynAttn(pi, op, _, _, _, _, _, _, _, gx, bar) => {
                    let it = Item::Dispatch2(&self.pipes[*pi], &dyn_pushes[di], *gx, 1, !self.elide_barriers || *bar);
                    di += 1;
                    (if *op == 0 { "attn_append" } else { "attn_attend" }, it)
                }
            };
            cats.entry(tag).or_default().push(item);
        }

        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, items) in &cats {
            let n = items.len();
            // warm 1, measure 4
            let _ = gpu.run_items(items, 1)?;
            let t = gpu.run_items(items, 4)?;
            rows.push((t * 1000.0, n, *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!("=== Per-category isolated GPU time (base full step = {:.2} ms, sum = {:.2} ms) ===", base * 1000.0, sum_ms);
        for (ms, cnt, name) in rows {
            println!("  {:16s}: {:6.2} ms ({:4.1}%) | {:4d} dispatches ({:6.1} us/ea)", name, ms, 100.0 * ms / sum_ms, cnt, ms * 1000.0 / cnt as f64);
        }
        Ok(())
    }

    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_conv_state], &vec![0u8; self.conv_state_bytes])?;
        Ok(())
    }

    /// Debug: run only the first `max_steps` dispatches (when Some) and read `i_cur` / `i_logits`
    pub fn step_limited(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32, max_steps: Option<usize>) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd;
        let raw = g.tensor_bytes("token_embd.weight")?;
        let row_slice = &raw[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        let mut emb = vec![0.0f32; e];
        dequant_row(self.emb_canon, row_slice, &mut emb);
        let ss: f32 = emb.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / e as f32 + self.cfg.rms_eps).sqrt();
        for (v, &w) in emb.iter_mut().zip(&self.emb_norm_w) {
            *v = *v * sc * w;
        }
        gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;

        let tau = self.cfg.tau(pos as usize);
        let limit = max_steps.unwrap_or(self.steps.len());
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for s in self.steps.iter().take(limit) {
            match s {
                InkStep::DynClipTau(_, hd, has_sc, thr, _, _) => {
                    dyn_pushes.push(ink_op_push(OP_L2_CLIP, *hd, *has_sc, 0, 0, 0, *thr, tau));
                }
                InkStep::DynAttn(_, op, ring_mask, window, extent, slot_base, n_kv, gqa_rep, kq_scale, _, _) => {
                    let pc = PcInkAttn {
                        op: *op, pos, ring_mask: *ring_mask, window: *window, extent: *extent,
                        slot_base: *slot_base, n_kv: *n_kv, gqa_rep: *gqa_rep, kq_scale: *kq_scale,
                    };
                    dyn_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                }
                InkStep::Fixed(..) => {}
            }
        }
        let mut di = 0usize;
        let mut items: Vec<Item> = Vec::with_capacity(limit);
        for s in self.steps.iter().take(limit) {
            match s {
                InkStep::Fixed(pi, push, gx, gy, bar) => {
                    items.push(Item::Dispatch2(&self.pipes[*pi], push, *gx, *gy, !self.elide_barriers || *bar));
                }
                InkStep::DynClipTau(pi, _, _, _, gx, bar) => {
                    items.push(Item::Dispatch2(&self.pipes[*pi], &dyn_pushes[di], *gx, 1, !self.elide_barriers || *bar));
                    di += 1;
                }
                InkStep::DynAttn(pi, _, _, _, _, _, _, _, _, gx, bar) => {
                    items.push(Item::Dispatch2(&self.pipes[*pi], &dyn_pushes[di], *gx, 1, !self.elide_barriers || *bar));
                    di += 1;
                }
            }
        }
        let secs = gpu.run_items(&items, 1)?;
        let mut tok_out = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok_out))?;
        Ok((tok_out[0], secs))
    }

    pub fn read_cur(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut v = vec![0.0f32; self.cfg.n_embd];
        gpu.read_buf(&self.keep[self.i_cur], bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    /// Run one decode step for `tok` at `pos`. Returns `(greedy_next_tok, gpu_seconds)`.
    pub fn step(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<(u32, f64)> {
        self.step_limited(gpu, g, tok, pos, None)
    }

    /// Read softcapped logits `[0..vocab_unpadded]` after `step()` (for temperature/top-p sampling).
    pub fn read_softcapped_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut logits = vec![0.0f32; self.cfg.vocab_unpadded];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Streaming generation (prefill + decode) matching `GpuDecode`'s sink interface for `crates/serve`.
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
        for (i, &t) in prompt.iter().enumerate() {
            let (tok, _) = self.step(gpu, g, t, i as u32)?;
            next = tok;
        }
        if let Some((sc, _)) = sample {
            if sc.temp > 0.0 {
                let logits = self.read_softcapped_logits(gpu)?;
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
}
