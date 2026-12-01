//! GPU 3-layer DSpark drafter + Markov RNN head for Inkling 2 Mini.
//!
//! Footprint: ~390 MiB GPU (3 Q8_0 layers + BF16 joint_proj/markov_w2 + 24 MiB f16 KV @ ctx 2048)
//! + 102 MiB pinned host `markov_w1.weight`. Borrows target `token_embd`, `output.weight`, and
//! `taps_buf` (`[m][4][2304]`) with zero extra copies.
use crate::dspark::DsparkConfig;
use crate::inkling_gpu::InklingGpu;
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use quant::{dequant_row, Canonical};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

struct DsStep(usize, Vec<u8>, u32, u32, bool);

pub struct DsparkGpu {
    pub cfg: DsparkConfig,
    pub n_draft: usize,
    pub max_inject: usize,
    _pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    /// Pre-recorded inject command buffers for n_tok = 1..=max_inject
    cmd_inject: Vec<RecordedCmd>,
    /// Pre-recorded 3-layer block diffusion + output_norm + shared target lm_head (on mask slots 1..=n_draft)
    cmd_draft_body: RecordedCmd,
    /// Pre-recorded Markov RNN + fused BF16 markov_w2 argmax per draft slot (0..n_draft)
    cmd_markov: Vec<RecordedCmd>,
    // key buffers in `keep`
    i_frame: usize,    // [pos0: u32, ...]
    i_hidden: usize,   // [block_len][E] f32 input block
    i_state_w1: usize, // [state(256), w1_prev(256)] f32
    i_tok_out: usize,  // [1] u32 argmax output per Markov slot
    // host-pinned tables (zero GTT cost!)
    markov_w1_bytes: Vec<u8>, // [vocab_unpadded][markov_rank * 2] BF16 (102 MB)
    tok_norm_w: Vec<f32>,
    mask_embd: Vec<f32>,      // [block_size - 1][E]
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

fn upload_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u8]) -> Result<usize> {
    let len = (data.len().max(4) as u64).next_multiple_of(4);
    let b = gpu.alloc(len)?;
    if data.len() as u64 == len {
        gpu.write_buf(&b, data)?;
    } else {
        let mut pad = vec![0u8; len as usize];
        pad[..data.len()].copy_from_slice(data);
        gpu.write_buf(&b, &pad)?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

/// Split a GGUF Q8_0 matrix `[k, rows]` (34 B/block = 2 B f16 scale + 32 B int8) into
/// sidecar-compatible `(codes, params)` GPU buffers so `gemv_q8.comp` runs directly at ~100 GB/s!
fn upload_q8_matrix(keep: &mut Vec<Buf>, gpu: &Gpu, g: &Gguf, name: &str) -> Result<(usize, usize, u32, u32)> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    ensure!(canon == Canonical::Q8, "expected Q8_0 for {name}, got {canon:?}");
    let k = t.dims[0] as u32;
    let rows = t.dims[1] as u32;
    let raw = g.tensor_bytes(name)?;
    let n_blk = (k as usize / 32) * rows as usize;
    let mut codes = Vec::with_capacity(n_blk * 32);
    let mut params = Vec::with_capacity(n_blk * 2);
    for blk in raw.chunks_exact(34) {
        params.extend_from_slice(&blk[0..2]);
        codes.extend_from_slice(&blk[2..34]);
    }
    let ci = upload_bytes(keep, gpu, &codes)?;
    let pi = upload_bytes(keep, gpu, &params)?;
    Ok((ci, pi, k, rows))
}

struct DsLayerW {
    ctx_mix: usize,
    ctx_norm: usize,
    k_ctx_norm: usize,
    k_ctx: (usize, usize, u32, u32),
    v_ctx: (usize, usize, u32, u32),
    attn_norm: usize,
    q_norm: usize,
    k_norm: usize,
    wq: (usize, usize, u32, u32),
    wk: (usize, usize, u32, u32),
    wv: (usize, usize, u32, u32),
    wo: (usize, usize, u32, u32),
    ffn_norm: usize,
    fg: (usize, usize, u32, u32),
    fu: (usize, usize, u32, u32),
    fd: (usize, usize, u32, u32),
}

impl DsparkGpu {
    pub fn new(
        g_dft: &Gguf,
        cfg: &DsparkConfig,
        target: &InklingGpu,
        gpu: &Gpu,
        ctx: u32,
        n_draft: usize,
    ) -> Result<Self> {
        ensure!(n_draft >= 1 && n_draft <= 3 && n_draft < cfg.block_size, "n_draft must be in 1..=3");
        ensure!(cfg.head_dim == 128 && cfg.n_embd == 2304 && cfg.markov_rank == 256, "unexpected DSpark dims");
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_ff = cfg.n_ff;
        let rank = cfg.markov_rank;
        let block_len = n_draft + 1;
        let max_inject = target.batch_m.max(1);
        let m_scratch = block_len.max(max_inject);
        let ctx_pow2 = ctx.max(64).next_power_of_two();
        let ring_mask = ctx_pow2 - 1;
        let kvw2 = (nkv * hd) / 2; // 512 u32s per KV row

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_dummy = alloc_f32(&mut keep, gpu, 4)?;
        let i_frame = alloc_f32(&mut keep, gpu, 4)?;

        // Activations & scratch (~7 MB total)
        let i_hidden = alloc_f32(&mut keep, gpu, block_len * e)?;
        let i_hidden_norm = alloc_f32(&mut keep, gpu, block_len * e)?;
        let i_q8 = alloc_f32(&mut keep, gpu, m_scratch * (e / 4))?;
        let i_sa = alloc_f32(&mut keep, gpu, m_scratch * (e / 32))?;
        let i_q = alloc_f32(&mut keep, gpu, block_len * nh * hd)?;
        let i_k = alloc_f32(&mut keep, gpu, m_scratch * nkv * hd)?;
        let i_v = alloc_f32(&mut keep, gpu, m_scratch * nkv * hd)?;
        let i_q8_attn = alloc_f32(&mut keep, gpu, block_len * (nh * hd) / 4)?;
        let i_sa_attn = alloc_f32(&mut keep, gpu, block_len * (nh * hd) / 32)?;
        let i_wo = alloc_f32(&mut keep, gpu, block_len * e)?;
        let i_fg = alloc_f32(&mut keep, gpu, block_len * n_ff)?;
        let i_fu = alloc_f32(&mut keep, gpu, block_len * n_ff)?;
        let i_q8_ff = alloc_f32(&mut keep, gpu, block_len * (n_ff / 4))?;
        let i_sa_ff = alloc_f32(&mut keep, gpu, block_len * (n_ff / 32))?;
        let i_fd = alloc_f32(&mut keep, gpu, block_len * e)?;

        // 3-layer f16 Draft KV cache (24 MiB @ ctx 2048) + 16-slot f_rnn ring (144 KB)
        let kv_total_u32 = cfg.n_layer * ctx_pow2 as usize * kvw2;
        let i_k_cache = alloc_f32(&mut keep, gpu, kv_total_u32)?;
        let i_v_cache = alloc_f32(&mut keep, gpu, kv_total_u32)?;
        let i_f_rnn = alloc_f32(&mut keep, gpu, 16 * e)?;

        // Base logits for mask slots 1..=n_draft (`n_draft * vocab_padded * 4 B` ~ 2.4 MB) + Markov scratch
        let vocab_padded = target.cfg.vocab_padded;
        let i_base_logits = alloc_f32(&mut keep, gpu, n_draft * vocab_padded)?;
        let i_state_w1 = alloc_f32(&mut keep, gpu, 2 * rank)?;
        let i_joint_out = alloc_f32(&mut keep, gpu, 3 * rank)?;
        let i_markov = alloc_f32(&mut keep, gpu, rank)?;
        let i_am_val = alloc_f32(&mut keep, gpu, 256)?;
        let i_am_idx = alloc_f32(&mut keep, gpu, 256)?;
        let i_tok_out = alloc_f32(&mut keep, gpu, 1)?;

        // Upload DSpark weights (~389 MB GPU)
        let i_m_ctx_mix = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_ctx_mix.weight")?)?;
        let i_m_ctx_norm = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_ctx_norm.weight")?)?;
        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "output_norm.weight")?)?;
        let i_joint_w = upload_bytes(&mut keep, gpu, g_dft.tensor_bytes("joint_proj.weight")?)?;
        let i_joint_b = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "joint_proj.bias")?)?;
        let i_w2_w = upload_bytes(&mut keep, gpu, g_dft.tensor_bytes("markov_w2.weight")?)?;
        let i_w2_b = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_w2.bias")?)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(DsLayerW {
                ctx_mix: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.ctx_mix.weight"))?)?,
                ctx_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.ctx_norm.weight"))?)?,
                k_ctx_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.attn_k_ctx_norm.weight"))?)?,
                k_ctx: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_k_ctx.weight"))?,
                v_ctx: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_v_ctx.weight"))?,
                attn_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.attn_norm.weight"))?)?,
                q_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.attn_q_norm.weight"))?)?,
                k_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.attn_k_norm.weight"))?)?,
                wq: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_q.weight"))?,
                wk: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_k.weight"))?,
                wv: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_v.weight"))?,
                wo: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.attn_output.weight"))?,
                ffn_norm: upload_f32(&mut keep, gpu, &dequant_f32(g_dft, &format!("blk.{il}.ffn_norm.weight"))?)?,
                fg: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.ffn_gate.weight"))?,
                fu: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.ffn_up.weight"))?,
                fd: upload_q8_matrix(&mut keep, gpu, g_dft, &format!("blk.{il}.ffn_down.weight"))?,
            });
        }

        let eps = cfg.rms_eps;
        let rope_base = cfg.rope_freq_base;
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let taps_buf = target.taps_buf();

        // ---- 1. Pre-record inject command buffers for n_tok = 1..=max_inject ----
        let p_frnn = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_CTX_MIX_NORM_Q,
            taps_buf, &keep[i_m_ctx_mix], &keep[i_m_ctx_norm], &keep[i_dummy], &keep[i_dummy],
            &keep[i_f_rnn], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let mut cmd_inject = Vec::with_capacity(max_inject);
        for n_tok in 1..=max_inject {
            let m = n_tok as u32;
            let mut steps = Vec::new();
            steps.push(DsStep(p_frnn, dspark_op_push(e as u32, 0, 0, 0, 0, 0, eps, 0.0), 1, m, true));
            for (il, lw) in layers.iter().enumerate() {
                let p_mix = push_pipe(&mut pipes, pipe_dspark_op(
                    gpu, DS_CTX_MIX_NORM_Q,
                    taps_buf, &keep[lw.ctx_mix], &keep[lw.ctx_norm], &keep[i_q8], &keep[i_sa],
                    &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
                )?);
                steps.push(DsStep(p_mix, dspark_op_push(e as u32, 1, 0, 0, 0, 0, eps, 0.0), 1, m, true));
                let pk = push_pipe(&mut pipes, pipe_q8_m(gpu, m, &keep[lw.k_ctx.0], &keep[lw.k_ctx.1], &keep[i_q8], &keep[i_sa], &keep[i_k])?);
                let pv = push_pipe(&mut pipes, pipe_q8_m(gpu, m, &keep[lw.v_ctx.0], &keep[lw.v_ctx.1], &keep[i_q8], &keep[i_sa], &keep[i_v])?);
                let pck = PcQ8 { n_rows: lw.k_ctx.3, n_blocks: lw.k_ctx.2 / 32, mode: 0 };
                let pcv = PcQ8 { n_rows: lw.v_ctx.3, n_blocks: lw.v_ctx.2 / 32, mode: 0 };
                steps.push(DsStep(pk, bytemuck::bytes_of(&pck).to_vec(), lw.k_ctx.3.div_ceil(8), 1, true));
                steps.push(DsStep(pv, bytemuck::bytes_of(&pcv).to_vec(), lw.v_ctx.3.div_ceil(8), 1, false));
                let p_inj = push_pipe(&mut pipes, pipe_dspark_op(
                    gpu, DS_KV_INJECT_ROPE,
                    &keep[i_k], &keep[i_v], &keep[lw.k_ctx_norm], &keep[i_k_cache], &keep[i_v_cache],
                    &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
                )?);
                let slot_base = (il * ctx_pow2 as usize * kvw2) as u32;
                steps.push(DsStep(p_inj, dspark_op_push(ring_mask, slot_base, nkv as u32, 0, 0, 0, eps, rope_base), nkv as u32, m, true));
            }
            let items: Vec<Item> = steps.iter().map(|DsStep(pi, p, gx, gy, b)| Item::Dispatch2(&pipes[*pi], p, *gx, *gy, *b)).collect();
            cmd_inject.push(gpu.record_items(&items)?);
        }

        // ---- 2. Pre-record 3-layer draft body + output_norm + target lm_head (on mask slots 1..=n_draft) ----
        let bm = block_len as u32;
        let mut dsteps = Vec::new();
        let p_swiglu = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_SWIGLU_Q,
            &keep[i_fg], &keep[i_fu], &keep[i_dummy], &keep[i_q8_ff], &keep[i_sa_ff],
            &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let p_res_add = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_RES_ADD,
            &keep[i_hidden], &keep[i_fd], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy],
            &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);

        for (il, lw) in layers.iter().enumerate() {
            // RMSNorm -> Q8
            let p_an = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_RMS_NORM_Q,
                &keep[i_hidden], &keep[lw.attn_norm], &keep[i_dummy], &keep[i_q8], &keep[i_sa],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_an, dspark_op_push(e as u32, 0, 0, 0, 0, 0, eps, 0.0), 1, bm, true));
            // Q, K, V projections (batched M = block_len, 0 barrier between!)
            let pq = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.wq.0], &keep[lw.wq.1], &keep[i_q8], &keep[i_sa], &keep[i_q])?);
            let pk = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.wk.0], &keep[lw.wk.1], &keep[i_q8], &keep[i_sa], &keep[i_k])?);
            let pv = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.wv.0], &keep[lw.wv.1], &keep[i_q8], &keep[i_sa], &keep[i_v])?);
            dsteps.push(DsStep(pq, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wq.3, n_blocks: lw.wq.2 / 32, mode: 0 }).to_vec(), lw.wq.3.div_ceil(8), 1, true));
            dsteps.push(DsStep(pk, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wk.3, n_blocks: lw.wk.2 / 32, mode: 0 }).to_vec(), lw.wk.3.div_ceil(8), 1, false));
            dsteps.push(DsStep(pv, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wv.3, n_blocks: lw.wv.2 / 32, mode: 0 }).to_vec(), lw.wv.3.div_ceil(8), 1, false));
            // Q/K per-head RMSNorm + NeoX RoPE
            let p_qkr = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_QK_NORM_ROPE,
                &keep[i_q], &keep[i_k], &keep[lw.q_norm], &keep[lw.k_norm], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_qkr, dspark_op_push(nh as u32, nkv as u32, 0, 0, 0, 0, eps, rope_base), (nh + nkv) as u32, bm, true));
            // Non-causal block + injected context KV attention -> fused Q8 quant!
            let p_att = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_BLOCK_ATTN_Q,
                &keep[i_q], &keep[i_k], &keep[i_k_cache], &keep[i_v_cache], &keep[i_v],
                &keep[i_dummy], &keep[i_q8_attn], &keep[i_sa_attn], &keep[i_frame],
            )?);
            let slot_base = (il * ctx_pow2 as usize * kvw2) as u32;
            let window = if cfg.is_swa[il] && cfg.n_swa > 0 { cfg.n_swa as u32 } else { u32::MAX };
            dsteps.push(DsStep(
                p_att,
                dspark_op_push(ring_mask, window, slot_base, nkv as u32, (nh / nkv) as u32, bm, kq_scale, 0.0),
                nh as u32,
                bm,
                true,
            ));
            // wo -> fused res_add + ffn_norm + Q8 -> ffn_gate + ffn_up -> fused SwiGLU+Q8 -> ffn_down -> res_add
            let pwo = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.wo.0], &keep[lw.wo.1], &keep[i_q8_attn], &keep[i_sa_attn], &keep[i_wo])?);
            dsteps.push(DsStep(pwo, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wo.3, n_blocks: lw.wo.2 / 32, mode: 0 }).to_vec(), lw.wo.3.div_ceil(8), 1, true));
            let p_fn = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_RES_ADD_NORM_Q,
                &keep[i_hidden], &keep[i_wo], &keep[lw.ffn_norm], &keep[i_q8], &keep[i_sa],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_fn, dspark_op_push(e as u32, 0, 0, 0, 0, 0, eps, 0.0), 1, bm, true));
            let pfg = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.fg.0], &keep[lw.fg.1], &keep[i_q8], &keep[i_sa], &keep[i_fg])?);
            let pfu = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.fu.0], &keep[lw.fu.1], &keep[i_q8], &keep[i_sa], &keep[i_fu])?);
            dsteps.push(DsStep(pfg, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fg.3, n_blocks: lw.fg.2 / 32, mode: 0 }).to_vec(), lw.fg.3.div_ceil(8), 1, true));
            dsteps.push(DsStep(pfu, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fu.3, n_blocks: lw.fu.2 / 32, mode: 0 }).to_vec(), lw.fu.3.div_ceil(8), 1, false));
            let n_grp_ff = (n_ff / 32) as u32;
            dsteps.push(DsStep(p_swiglu, dspark_op_push(n_ff as u32, n_grp_ff, 0, 0, 0, 0, 0.0, 0.0), n_grp_ff.div_ceil(8), bm, true));
            let pfd = push_pipe(&mut pipes, pipe_q8_m(gpu, bm, &keep[lw.fd.0], &keep[lw.fd.1], &keep[i_q8_ff], &keep[i_sa_ff], &keep[i_fd])?);
            dsteps.push(DsStep(pfd, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fd.3, n_blocks: lw.fd.2 / 32, mode: 0 }).to_vec(), lw.fd.3.div_ceil(8), 1, true));
            dsteps.push(DsStep(p_res_add, dspark_op_push(e as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (e as u32).div_ceil(256), bm, true));
        }

        // Final output_norm on mask slots 1..=n_draft -> writes hidden_norm[1..=n_draft] AND (q8[0..n_draft], sa[0..n_draft])
        let p_on = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_RMS_NORM_Q,
            &keep[i_hidden], &keep[i_out_norm], &keep[i_hidden_norm], &keep[i_q8], &keep[i_sa],
            &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        dsteps.push(DsStep(p_on, dspark_op_push(e as u32, 1, 1, 0, 0, 0, eps, 0.0), 1, n_draft as u32, true));

        // Shared target lm_head on the n_draft mask slots (M = n_draft, single weight sweep!)
        let (lm_c, lm_p, lm_canon) = target.lm_head_bufs();
        let p_lm = push_pipe(&mut pipes, match lm_canon {
            Canonical::Q8 => pipe_q8_m(gpu, n_draft as u32, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_base_logits])?,
            Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                pipe_kq_contig_m(gpu, lm_canon, n_draft as u32, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_base_logits])?
            }
            other => bail!("unsupported target lm_head format {other:?} for DSpark"),
        });
        let lm_push = match lm_canon {
            Canonical::Q8 => bytemuck::bytes_of(&PcQ8 { n_rows: vocab_padded as u32, n_blocks: (e / 32) as u32, mode: 0 }).to_vec(),
            _ => bytemuck::bytes_of(&kernels::PcL4t { n_rows: vocab_padded as u32, n_blocks: (e / 256) as u32 }).to_vec(),
        };
        dsteps.push(DsStep(p_lm, lm_push, (vocab_padded as u32).div_ceil(8), 1, true));

        let ditems: Vec<Item> = dsteps.iter().map(|DsStep(pi, p, gx, gy, b)| Item::Dispatch2(&pipes[*pi], p, *gx, *gy, *b)).collect();
        let cmd_draft_body = gpu.record_items(&ditems)?;

        // ---- 3. Pre-record Markov RNN + fused BF16 markov_w2 argmax per draft slot (1..=n_draft) ----
        let p_joint = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_JOINT,
            &keep[i_joint_w], &keep[i_joint_b], &keep[i_state_w1], &keep[i_hidden_norm], &keep[i_f_rnn],
            &keep[i_joint_out], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let p_supd = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_STATE_UPD,
            &keep[i_joint_out], &keep[i_dummy], &keep[i_state_w1], &keep[i_dummy], &keep[i_dummy],
            &keep[i_markov], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let p_w2am = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_W2_ARGMAX,
            &keep[i_w2_w], &keep[i_w2_b], &keep[i_markov], &keep[i_base_logits], &keep[i_am_val],
            &keep[i_am_idx], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let p_red = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_ARGMAX_REDUCE256,
            &keep[i_tok_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_am_val],
            &keep[i_am_idx], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);

        let mut cmd_markov = Vec::with_capacity(n_draft);
        for slot in 1..=n_draft {
            let p0 = dspark_op_push((3 * rank) as u32, slot as u32, e as u32, rank as u32, 0, 0, 0.0, 0.0);
            let p1 = dspark_op_push(rank as u32, 0, 0, 0, 0, 0, 0.0, 0.0);
            let p2 = dspark_op_push(cfg.vocab_unpadded as u32, ((slot - 1) * vocab_padded) as u32, 0, 0, 0, 0, 0.0, 0.0);
            let p3 = dspark_op_push(256, 0, 0, 0, 0, 0, 0.0, 0.0);
            let items = [
                Item::Dispatch2(&pipes[p_joint], &p0, ((3 * rank) as u32).div_ceil(8), 1, true),
                Item::Dispatch2(&pipes[p_supd], &p1, 1, 1, true),
                Item::Dispatch2(&pipes[p_w2am], &p2, 256, 1, true),
                Item::Dispatch2(&pipes[p_red], &p3, 1, 1, true),
            ];
            cmd_markov.push(gpu.record_items(&items)?);
        }

        // Pinned host lookup tables (zero GTT usage!)
        let markov_w1_bytes = g_dft.tensor_bytes("markov_w1.weight")?.to_vec();
        let tok_norm_w = dequant_f32(g_dft, "token_embd_norm.weight")?;
        let mask_embd = dequant_f32(g_dft, "mask_embd.weight")?;

        Ok(Self {
            cfg: cfg.clone(),
            n_draft,
            max_inject,
            _pipes: pipes,
            keep,
            cmd_inject,
            cmd_draft_body,
            cmd_markov,
            i_frame,
            i_hidden,
            i_state_w1,
            i_tok_out,
            markov_w1_bytes,
            tok_norm_w,
            mask_embd,
        })
    }

    pub fn reset(&mut self, _gpu: &Gpu) -> Result<()> {
        Ok(())
    }

    /// Inject `n_tok` (`1..=max_inject`) committed target taps from `target.taps_buf()` at positions `pos0..pos0+n_tok`.
    pub fn inject(&mut self, gpu: &Gpu, pos0: u32, n_tok: usize) -> Result<f64> {
        ensure!(n_tok >= 1 && n_tok <= self.max_inject, "inject n_tok={n_tok} out of 1..={}", self.max_inject);
        let frame = [pos0, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        gpu.submit_recorded(&self.cmd_inject[n_tok - 1])
    }

    /// Run one parallel 3-layer DSpark draft + chained Markov RNN head, returning `n_draft` token IDs.
    pub fn draft(
        &mut self,
        gpu: &Gpu,
        target: &InklingGpu,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<(Vec<u32>, f64)> {
        ensure!(anchor_pos > 0, "anchor_pos must be > 0 (need injected context at anchor_pos-1)");
        let e = self.cfg.n_embd;
        let rank = self.cfg.markov_rank;
        let block_len = self.n_draft + 1;

        // 1. Build input block: [rms_norm(tok_embd[anchor], tok_norm_w), mask_embd[0..n_draft]]
        let mut inp = vec![0.0f32; block_len * e];
        target.embed_token_raw(anchor_tok, &mut inp[..e]);
        let ss: f32 = inp[..e].iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / e as f32 + self.cfg.rms_eps).sqrt();
        for (v, &w) in inp[..e].iter_mut().zip(&self.tok_norm_w) {
            *v = *v * sc * w;
        }
        inp[e..].copy_from_slice(&self.mask_embd[..self.n_draft * e]);
        gpu.write_buf(&self.keep[self.i_hidden], bytemuck::cast_slice(&inp))?;
        let frame = [anchor_pos as u32, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        // 2. Run 3-layer block diffusion + output_norm + shared target lm_head
        let mut secs = gpu.submit_recorded(&self.cmd_draft_body)?;

        // 3. Zero Markov RNN state[0..256], then chain n_draft Markov steps
        let zero_st = vec![0.0f32; rank];
        gpu.write_buf_at(&self.keep[self.i_state_w1], 0, bytemuck::cast_slice(&zero_st))?;

        let mut prev = anchor_tok;
        let mut w1_row = vec![0.0f32; rank];
        let mut drafts = Vec::with_capacity(self.n_draft);
        for slot in 0..self.n_draft {
            crate::dspark::read_markov_w1_row(
                &self.markov_w1_bytes,
                rank,
                self.cfg.vocab_unpadded,
                prev,
                &mut w1_row,
            )?;
            gpu.write_buf_at(&self.keep[self.i_state_w1], (rank * 4) as u64, bytemuck::cast_slice(&w1_row))?;
            secs += gpu.submit_recorded(&self.cmd_markov[slot])?;
            let mut tok_out = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_tok_out], bytemuck::cast_slice_mut(&mut tok_out))?;
            prev = tok_out[0];
            drafts.push(prev);
        }

        Ok((drafts, secs))
    }
}
