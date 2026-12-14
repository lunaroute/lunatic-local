//! GPU 3-layer DSpark drafter + Markov RNN head for Inkling 2 Mini.
//!
//! Footprint: ~390 MiB GPU (3 Q8_0 layers + BF16 joint_proj/markov_w2 + 24 MiB f16 KV @ ctx 2048)
//! + 102 MiB GPU or pinned host `markov_w1.weight`. Borrows target `token_embd`, `output.weight`, and
//! `taps_buf` (`[m][4][2304]`) with zero extra copies.
use crate::dspark::DsparkConfig;
use crate::inkling_gpu::InklingGpu;
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use quant::{dequant_row, Canonical};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

struct DsStep(usize, Vec<u8>, u32, u32, bool);

struct DsChunkInject {
    t_cap: usize,
    taps_handle: u64,
    _bufs: Vec<Buf>,
    p_frnn: Pipe,
    layers: Vec<(Pipe, Pipe, Pipe, Pipe)>, // (mix_q8, gemm_k, gemm_v, kv_inj_rope)
}

/// `LUNATIC_Q8_TWO_ROWS` (default ON): draft Q8_0 GEMVs process two rows per warp (M=4).
fn dspark_q8_two_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LUNATIC_Q8_TWO_ROWS").map(|v| v != "0").unwrap_or(true))
}

/// Opaque draft-side prefix snapshot (per-layer KV rows `[0, p)`, `f_rnn`, Markov `state_w1`).
/// Stored inside the Inkling prefix cache entry; restored via [`DsparkGpu::restore_prefix`].
pub struct DraftPrefixSnapshot {
    pub k_rows: Vec<Vec<u8>>,
    pub v_rows: Vec<Vec<u8>>,
    pub f_rnn: Vec<u8>,
    pub state_w1: Vec<u8>,
}

pub struct DsparkGpu {
    pub cfg: DsparkConfig,
    pub n_draft: usize,
    pub max_inject: usize,
    ctx_pow2: u32,
    ring_mask: u32,
    _pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    layers: Vec<DsLayerW>,
    chunk_inj: Option<DsChunkInject>,
    /// Pre-recorded inject command buffers for n_tok = 1..=max_inject
    cmd_inject: Vec<RecordedCmd>,
    /// Pre-recorded 3-layer block diffusion + output_norm + shared target lm_head (on mask slots 1..=n_draft)
    cmd_draft_body: RecordedCmd,
    /// Pre-recorded fused body + Markov slot 0 (1 submit for adaptive early-stop or n_draft=1!)
    cmd_draft_plus_m0: Option<RecordedCmd>,
    /// Pre-recorded fused body + all n_draft Markov slots (1 submit for fixed-depth drafting!)
    cmd_draft_all: Option<RecordedCmd>,
    /// Pre-recorded Markov RNN + fused BF16 markov_w2 argmax per draft slot (0..n_draft)
    cmd_markov: Vec<RecordedCmd>,
    use_gpu_w1: bool,
    // key buffers in `keep`
    i_dummy: usize,
    i_frame: usize,    // [pos0: u32, anchor_tok: u32, ...]
    i_hidden: usize,   // [block_len][E] f32 input block
    i_k_cache: usize,
    i_v_cache: usize,
    i_f_rnn: usize,
    i_m_ctx_mix: usize,
    i_m_ctx_norm: usize,
    i_state_w1: usize, // [state(256), w1_prev(256)] f32
    i_tok_out: usize,  // [cur_tok, cur_p_bits, slot_tok[0..8], slot_p_bits[0..8]] u32[20]
    // host-pinned tables (zero GTT cost on small-VRAM GPUs)
    markov_w1_bytes: Vec<u8>, // [vocab_unpadded][markov_rank * 2] BF16 (102 MB; empty if GPU-resident)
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
        ensure!(n_draft >= 1 && n_draft < cfg.block_size, "n_draft must be in 1..{}", cfg.block_size);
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
        let i_am_cap = alloc_f32(&mut keep, gpu, 256)?;
        let i_am_lsum = alloc_f32(&mut keep, gpu, 256)?;
        let i_tok_out = alloc_f32(&mut keep, gpu, 20)?;

        // Upload DSpark weights (~389 MB GPU + optional 102 MB markov_w1 on >= 18 GiB VRAM GPUs)
        let i_m_ctx_mix = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_ctx_mix.weight")?)?;
        let i_m_ctx_norm = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_ctx_norm.weight")?)?;
        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "output_norm.weight")?)?;
        let i_joint_w = upload_bytes(&mut keep, gpu, g_dft.tensor_bytes("joint_proj.weight")?)?;
        let i_joint_b = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "joint_proj.bias")?)?;
        let i_w2_w = upload_bytes(&mut keep, gpu, g_dft.tensor_bytes("markov_w2.weight")?)?;
        let i_w2_b = upload_f32(&mut keep, gpu, &dequant_f32(g_dft, "markov_w2.bias")?)?;
        let use_gpu_w1 = gpu.device_local_heap_bytes() >= (18u64 << 30);
        let (i_w1_gpu, markov_w1_bytes) = if use_gpu_w1 {
            (upload_bytes(&mut keep, gpu, g_dft.tensor_bytes("markov_w1.weight")?)?, Vec::new())
        } else {
            (i_dummy, g_dft.tensor_bytes("markov_w1.weight")?.to_vec())
        };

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
            let p_an = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_RMS_NORM_Q,
                &keep[i_hidden], &keep[lw.attn_norm], &keep[i_dummy], &keep[i_q8], &keep[i_sa],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_an, dspark_op_push(e as u32, 0, 0, 0, 0, 0, eps, 0.0), 1, bm, true));
            let pq = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.wq.0], &keep[lw.wq.1], &keep[i_q8], &keep[i_sa], &keep[i_q])?);
            let pk = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.wk.0], &keep[lw.wk.1], &keep[i_q8], &keep[i_sa], &keep[i_k])?);
            let pv = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.wv.0], &keep[lw.wv.1], &keep[i_q8], &keep[i_sa], &keep[i_v])?);
            dsteps.push(DsStep(pq, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wq.3, n_blocks: lw.wq.2 / 32, mode: 0 }).to_vec(), lw.wq.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, true));
            dsteps.push(DsStep(pk, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wk.3, n_blocks: lw.wk.2 / 32, mode: 0 }).to_vec(), lw.wk.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, false));
            dsteps.push(DsStep(pv, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wv.3, n_blocks: lw.wv.2 / 32, mode: 0 }).to_vec(), lw.wv.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, false));
            let p_qkr = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_QK_NORM_ROPE,
                &keep[i_q], &keep[i_k], &keep[lw.q_norm], &keep[lw.k_norm], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_qkr, dspark_op_push(nh as u32, nkv as u32, 0, 0, 0, 0, eps, rope_base), (nh + nkv) as u32, bm, true));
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
            let pwo = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.wo.0], &keep[lw.wo.1], &keep[i_q8_attn], &keep[i_sa_attn], &keep[i_wo])?);
            dsteps.push(DsStep(pwo, bytemuck::bytes_of(&PcQ8 { n_rows: lw.wo.3, n_blocks: lw.wo.2 / 32, mode: 0 }).to_vec(), lw.wo.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, true));
            let p_fn = push_pipe(&mut pipes, pipe_dspark_op(
                gpu, DS_RES_ADD_NORM_Q,
                &keep[i_hidden], &keep[i_wo], &keep[lw.ffn_norm], &keep[i_q8], &keep[i_sa],
                &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
            )?);
            dsteps.push(DsStep(p_fn, dspark_op_push(e as u32, 0, 0, 0, 0, 0, eps, 0.0), 1, bm, true));
            let pfg = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.fg.0], &keep[lw.fg.1], &keep[i_q8], &keep[i_sa], &keep[i_fg])?);
            let pfu = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.fu.0], &keep[lw.fu.1], &keep[i_q8], &keep[i_sa], &keep[i_fu])?);
            dsteps.push(DsStep(pfg, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fg.3, n_blocks: lw.fg.2 / 32, mode: 0 }).to_vec(), lw.fg.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, true));
            dsteps.push(DsStep(pfu, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fu.3, n_blocks: lw.fu.2 / 32, mode: 0 }).to_vec(), lw.fu.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, false));
            let n_grp_ff = (n_ff / 32) as u32;
            dsteps.push(DsStep(p_swiglu, dspark_op_push(n_ff as u32, n_grp_ff, 0, 0, 0, 0, 0.0, 0.0), n_grp_ff.div_ceil(8), bm, true));
            let pfd = push_pipe(&mut pipes, pipe_q8_m_rows(gpu, bm, dspark_q8_two_rows(), &keep[lw.fd.0], &keep[lw.fd.1], &keep[i_q8_ff], &keep[i_sa_ff], &keep[i_fd])?);
            dsteps.push(DsStep(pfd, bytemuck::bytes_of(&PcQ8 { n_rows: lw.fd.3, n_blocks: lw.fd.2 / 32, mode: 0 }).to_vec(), lw.fd.3.div_ceil(if dspark_q8_two_rows() { 16 } else { 8 }), 1, true));
            dsteps.push(DsStep(p_res_add, dspark_op_push(e as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (e as u32).div_ceil(256), bm, true));
        }

        let p_on = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_RMS_NORM_Q,
            &keep[i_hidden], &keep[i_out_norm], &keep[i_hidden_norm], &keep[i_q8], &keep[i_sa],
            &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        dsteps.push(DsStep(p_on, dspark_op_push(e as u32, 1, 1, 0, 0, 0, eps, 0.0), 1, n_draft as u32, true));

        let (lm_c, lm_p, lm_canon) = target.lm_head_bufs();
        let (p_lm, lm_push, lm_gx, lm_gy) = match lm_canon {
            Canonical::Q8 => (
                push_pipe(&mut pipes, pipe_q8_m(gpu, n_draft as u32, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_base_logits])?),
                bytemuck::bytes_of(&PcQ8 { n_rows: vocab_padded as u32, n_blocks: (e / 32) as u32, mode: 0 }).to_vec(),
                (vocab_padded as u32).div_ceil(8),
                1u32,
            ),
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => (
                push_pipe(&mut pipes, pipe_kq_contig_m(gpu, lm_canon, n_draft as u32, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_base_logits])?),
                bytemuck::bytes_of(&kernels::PcL4t { n_rows: vocab_padded as u32, n_blocks: (e / 256) as u32 }).to_vec(),
                (vocab_padded as u32).div_ceil(8),
                1u32,
            ),
            Canonical::F32 => {
                let d = &keep[i_dummy];
                let p = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_GEMV_F32, n_draft as u32, lm_c, &keep[i_hidden_norm], &keep[i_base_logits], d, d, d)?);
                let push = ink_op_push(OP_GEMV_F32, vocab_padded as u32, e as u32, 0, 0, e as u32, 0.0, 0.0);
                (p, push, (vocab_padded as u32).div_ceil(8), 1u32)
            }
            Canonical::Nvfp4 => {
                let i_zids = upload_bytes(&mut keep, gpu, bytemuck::cast_slice(&vec![0u32; n_draft.max(1)]))?;
                let i_orw = upload_f32(&mut keep, gpu, &vec![1.0f32; n_draft.max(1)])?;
                let i_ows = upload_f32(&mut keep, gpu, &[1.0f32])?;
                let p = push_pipe(&mut pipes, pipe_nvfp4_id_m(gpu, 1, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_zids], &keep[i_ows], &keep[i_orw], &keep[i_base_logits])?);
                let pc = PcNvfp4Id {
                    n_rows: vocab_padded as u32,
                    n_blocks64: (e / 64) as u32,
                    act_stride_u32: (e / 4) as u32,
                    sa_stride: (e / 32) as u32,
                    apply_rw: 1,
                };
                (p, bytemuck::bytes_of(&pc).to_vec(), (vocab_padded as u32).div_ceil(8), n_draft as u32)
            }
            other if kernels::qwen4::canonical_misc_fmt(other).is_some() => {
                let fmt = kernels::qwen4::canonical_misc_fmt(other).unwrap();
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16) {
                    (e / 32) as u32
                } else {
                    (e / other.block_elems() as usize) as u32
                };
                let i_zids = upload_bytes(&mut keep, gpu, bytemuck::cast_slice(&vec![0u32; n_draft.max(1)]))?;
                let i_orw = upload_f32(&mut keep, gpu, &vec![1.0f32; n_draft.max(1)])?;
                let i_tab = upload_bytes(&mut keep, gpu, bytemuck::cast_slice(&kernels::tables_u32()))?;
                let p = push_pipe(&mut pipes, pipe_id_misc_m_tab(gpu, fmt, 1, lm_c, lm_p, &keep[i_q8], &keep[i_sa], &keep[i_zids], &keep[i_orw], &keep[i_base_logits], &keep[i_tab])?);
                let pc = PcIdMisc {
                    n_rows: vocab_padded as u32,
                    n_blocks: nb,
                    act_stride_u32: (e / 4) as u32,
                    sa_stride: (e / 32) as u32,
                    apply_rw: 1,
                };
                (p, bytemuck::bytes_of(&pc).to_vec(), (vocab_padded as u32).div_ceil(8), n_draft as u32)
            }
            other => bail!("unsupported target lm_head format {other:?} for DSpark"),
        };
        dsteps.push(DsStep(p_lm, lm_push, lm_gx, lm_gy, true));

        let ditems: Vec<Item> = dsteps.iter().map(|DsStep(pi, p, gx, gy, b)| Item::Dispatch2(&pipes[*pi], p, *gx, *gy, *b)).collect();
        let cmd_draft_body = gpu.record_items(&ditems)?;

        // ---- 3. Pre-record Markov RNN + fused BF16 markov_w2 argmax per draft slot (1..=n_draft) ----
        let p_joint = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_JOINT,
            &keep[i_joint_w], &keep[i_joint_b], &keep[i_state_w1], &keep[i_hidden_norm], &keep[i_f_rnn],
            &keep[i_joint_out], &keep[i_w1_gpu], &keep[i_tok_out], &keep[i_frame],
        )?);
        let p_supd = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_STATE_UPD,
            &keep[i_joint_out], &keep[i_dummy], &keep[i_state_w1], &keep[i_dummy], &keep[i_dummy],
            &keep[i_markov], &keep[i_dummy], &keep[i_dummy], &keep[i_frame],
        )?);
        let p_w2am = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_MARKOV_W2_ARGMAX,
            &keep[i_w2_w], &keep[i_w2_b], &keep[i_markov], &keep[i_base_logits], &keep[i_am_val],
            &keep[i_am_idx], &keep[i_am_cap], &keep[i_am_lsum], &keep[i_frame],
        )?);
        let p_red = push_pipe(&mut pipes, pipe_dspark_op(
            gpu, DS_ARGMAX_REDUCE256,
            &keep[i_tok_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_am_val],
            &keep[i_am_idx], &keep[i_am_cap], &keep[i_am_lsum], &keep[i_frame],
        )?);

        let gpu_w1_flag = if use_gpu_w1 { 1u32 } else { 0u32 };
        let softcap = cfg.softcap;
        let mut markov_pushes: Vec<[Vec<u8>; 4]> = Vec::with_capacity(n_draft);
        let mut cmd_markov = Vec::with_capacity(n_draft);
        for slot in 1..=n_draft {
            let p0 = dspark_op_push(
                (3 * rank) as u32,
                slot as u32,
                e as u32,
                rank as u32,
                gpu_w1_flag,
                cfg.vocab_unpadded as u32,
                0.0,
                0.0,
            );
            let p1 = dspark_op_push(rank as u32, if use_gpu_w1 { slot as u32 } else { 0 }, 0, 0, 0, 0, 0.0, 0.0);
            let p2 = dspark_op_push(
                cfg.vocab_unpadded as u32,
                ((slot - 1) * vocab_padded) as u32,
                0,
                0,
                0,
                0,
                softcap,
                0.0,
            );
            let p3 = dspark_op_push(256, (slot - 1) as u32, 0, 0, 0, 0, 0.0, 0.0);
            let items = [
                Item::Dispatch2(&pipes[p_joint], &p0, ((3 * rank) as u32).div_ceil(8), 1, true),
                Item::Dispatch2(&pipes[p_supd], &p1, 1, 1, true),
                Item::Dispatch2(&pipes[p_w2am], &p2, 256, 1, true),
                Item::Dispatch2(&pipes[p_red], &p3, 1, 1, true),
            ];
            cmd_markov.push(gpu.record_items(&items)?);
            markov_pushes.push([p0, p1, p2, p3]);
        }

        let (cmd_draft_plus_m0, cmd_draft_all) = if use_gpu_w1 {
            let mut m0_items: Vec<Item> = dsteps
                .iter()
                .map(|DsStep(pi, p, gx, gy, b)| Item::Dispatch2(&pipes[*pi], p, *gx, *gy, *b))
                .collect();
            let mp0 = &markov_pushes[0];
            m0_items.push(Item::Dispatch2(&pipes[p_joint], &mp0[0], ((3 * rank) as u32).div_ceil(8), 1, true));
            m0_items.push(Item::Dispatch2(&pipes[p_supd], &mp0[1], 1, 1, true));
            m0_items.push(Item::Dispatch2(&pipes[p_w2am], &mp0[2], 256, 1, true));
            m0_items.push(Item::Dispatch2(&pipes[p_red], &mp0[3], 1, 1, true));
            let c_m0 = gpu.record_items(&m0_items)?;

            let mut all_items = m0_items;
            for mp in &markov_pushes[1..] {
                all_items.push(Item::Dispatch2(&pipes[p_joint], &mp[0], ((3 * rank) as u32).div_ceil(8), 1, true));
                all_items.push(Item::Dispatch2(&pipes[p_supd], &mp[1], 1, 1, true));
                all_items.push(Item::Dispatch2(&pipes[p_w2am], &mp[2], 256, 1, true));
                all_items.push(Item::Dispatch2(&pipes[p_red], &mp[3], 1, 1, true));
            }
            let c_all = gpu.record_items(&all_items)?;
            (Some(c_m0), Some(c_all))
        } else {
            (None, None)
        };

        let tok_norm_w = dequant_f32(g_dft, "token_embd_norm.weight")?;
        let mask_embd = dequant_f32(g_dft, "mask_embd.weight")?;

        Ok(Self {
            cfg: cfg.clone(),
            n_draft,
            max_inject,
            ctx_pow2,
            ring_mask,
            _pipes: pipes,
            keep,
            layers,
            chunk_inj: None,
            cmd_inject,
            cmd_draft_body,
            cmd_draft_plus_m0,
            cmd_draft_all,
            cmd_markov,
            use_gpu_w1,
            i_dummy,
            i_frame,
            i_hidden,
            i_k_cache,
            i_v_cache,
            i_f_rnn,
            i_m_ctx_mix,
            i_m_ctx_norm,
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

    /// Snapshot the draft state written by tap injection for positions `[0, p)`:
    /// per-layer KV rows, the 16-slot `f_rnn` ring, and the Markov `state_w1`.
    /// Used by the Inkling prefix cache; `p` must not exceed `ctx_pow2`.
    pub fn snapshot_prefix(&self, gpu: &Gpu, p: usize) -> Result<DraftPrefixSnapshot> {
        anyhow::ensure!(p <= self.ctx_pow2 as usize, "draft prefix snapshot p={p} exceeds ctx_pow2={}", self.ctx_pow2);
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kvw2 = ((nkv * hd) / 2) as u64;
        let row_bytes = (kvw2 * 4) as usize;
        let layer_stride = self.ctx_pow2 as u64 * kvw2 * 4;
        let mut k_rows = Vec::with_capacity(self.layers.len());
        let mut v_rows = Vec::with_capacity(self.layers.len());
        for il in 0..self.layers.len() {
            let off = il as u64 * layer_stride;
            let mut kb = vec![0u8; p * row_bytes];
            let mut vb = vec![0u8; p * row_bytes];
            if p > 0 {
                gpu.read_buf_at(&self.keep[self.i_k_cache], off, &mut kb)?;
                gpu.read_buf_at(&self.keep[self.i_v_cache], off, &mut vb)?;
            }
            k_rows.push(kb);
            v_rows.push(vb);
        }
        let mut f_rnn = vec![0u8; 16 * self.cfg.n_embd * 4];
        gpu.read_buf(&self.keep[self.i_f_rnn], &mut f_rnn)?;
        let mut state_w1 = vec![0u8; 2 * self.cfg.markov_rank * 4];
        gpu.read_buf(&self.keep[self.i_state_w1], &mut state_w1)?;
        Ok(DraftPrefixSnapshot { k_rows, v_rows, f_rnn, state_w1 })
    }

    /// Restore a draft snapshot taken at position `p` (see [`DsparkGpu::snapshot_prefix`]).
    pub fn restore_prefix(&self, gpu: &Gpu, p: usize, snap: &DraftPrefixSnapshot) -> Result<()> {
        anyhow::ensure!(snap.k_rows.len() == self.layers.len() && snap.v_rows.len() == self.layers.len(),
            "draft prefix snapshot layer count mismatch");
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kvw2 = ((nkv * hd) / 2) as u64;
        let row_bytes = (kvw2 * 4) as usize;
        let layer_stride = self.ctx_pow2 as u64 * kvw2 * 4;
        for (il, (kb, vb)) in snap.k_rows.iter().zip(&snap.v_rows).enumerate() {
            anyhow::ensure!(kb.len() == p * row_bytes && vb.len() == p * row_bytes,
                "draft prefix snapshot row bytes mismatch at layer {il}");
            let off = il as u64 * layer_stride;
            gpu.write_buf_at(&self.keep[self.i_k_cache], off, kb)?;
            gpu.write_buf_at(&self.keep[self.i_v_cache], off, vb)?;
        }
        gpu.write_buf(&self.keep[self.i_f_rnn], &snap.f_rnn)?;
        gpu.write_buf(&self.keep[self.i_state_w1], &snap.state_w1)?;
        Ok(())
    }

    /// Inject `n_tok` (`1..=max_inject`) committed target taps from `target.taps_buf()` at positions `pos0..pos0+n_tok`.
    pub fn inject(&mut self, gpu: &Gpu, pos0: u32, n_tok: usize) -> Result<f64> {
        ensure!(n_tok >= 1 && n_tok <= self.max_inject, "inject n_tok={n_tok} out of 1..={}", self.max_inject);
        let frame = [pos0, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        gpu.submit_recorded(&self.cmd_inject[n_tok - 1])
    }

    /// Fast chunked tap injection from an arbitrary `[n_tok][4][E]` taps buffer (e.g. `InklingGpu`'s prefill taps)
    /// using tiled `gemm_q8` (~2.5 ms for 256 tokens!).
    pub fn inject_from_taps(&mut self, gpu: &Gpu, taps_buf: &Buf, pos0: u32, n_tok: usize) -> Result<f64> {
        if n_tok == 0 {
            return Ok(0.0);
        }
        let e = self.cfg.n_embd;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kvw2 = (nkv * hd) / 2;
        let eps = self.cfg.rms_eps;
        let rope_base = self.cfg.rope_freq_base;
        let taps_handle = taps_buf.raw_handle();

        let need_rebuild = match &self.chunk_inj {
            Some(ci) => ci.t_cap < n_tok || ci.taps_handle != taps_handle,
            None => true,
        };
        if need_rebuild {
            let t_cap = n_tok.max(256);
            let mut bufs: Vec<Buf> = Vec::new();
            let i_q8 = alloc_f32(&mut bufs, gpu, t_cap * (e / 4))?;
            let i_sa = alloc_f32(&mut bufs, gpu, t_cap * (e / 32))?;
            let i_k = alloc_f32(&mut bufs, gpu, t_cap * nkv * hd)?;
            let i_v = alloc_f32(&mut bufs, gpu, t_cap * nkv * hd)?;
            let dummy = &self.keep[self.i_dummy];
            let p_frnn = pipe_dspark_op(
                gpu, DS_CTX_MIX_NORM_Q,
                taps_buf, &self.keep[self.i_m_ctx_mix], &self.keep[self.i_m_ctx_norm], dummy, dummy,
                &self.keep[self.i_f_rnn], dummy, dummy, &self.keep[self.i_frame],
            )?;
            let mut layer_pipes = Vec::with_capacity(self.layers.len());
            for lw in &self.layers {
                let p_mix = pipe_dspark_op(
                    gpu, DS_CTX_MIX_NORM_Q,
                    taps_buf, &self.keep[lw.ctx_mix], &self.keep[lw.ctx_norm], &bufs[i_q8], &bufs[i_sa],
                    dummy, dummy, dummy, &self.keep[self.i_frame],
                )?;
                let pk = pipe_gemm_q8(gpu, &self.keep[lw.k_ctx.0], &self.keep[lw.k_ctx.1], &bufs[i_q8], &bufs[i_sa], &bufs[i_k])?;
                let pv = pipe_gemm_q8(gpu, &self.keep[lw.v_ctx.0], &self.keep[lw.v_ctx.1], &bufs[i_q8], &bufs[i_sa], &bufs[i_v])?;
                let p_inj = pipe_dspark_op(
                    gpu, DS_KV_INJECT_ROPE,
                    &bufs[i_k], &bufs[i_v], &self.keep[lw.k_ctx_norm], &self.keep[self.i_k_cache], &self.keep[self.i_v_cache],
                    dummy, dummy, dummy, &self.keep[self.i_frame],
                )?;
                layer_pipes.push((p_mix, pk, pv, p_inj));
            }
            self.chunk_inj = Some(DsChunkInject {
                t_cap,
                taps_handle,
                _bufs: bufs,
                p_frnn,
                layers: layer_pipes,
            });
        }

        let ci = self.chunk_inj.as_ref().unwrap();
        let frame = [pos0, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        let m = n_tok as u32;
        let gy_64 = m.div_ceil(64);
        let f_cnt = n_tok.min(16) as u32;
        let f_off = (n_tok - f_cnt as usize) as u32;
        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(1 + self.layers.len() * 4);
        pushes.push(dspark_op_push(e as u32, 0, f_off, 0, 0, 0, eps, 0.0));
        for (il, lw) in self.layers.iter().enumerate() {
            pushes.push(dspark_op_push(e as u32, 1, 0, 0, 0, 0, eps, 0.0));
            pushes.push(bytemuck::bytes_of(&PcGemm { n_rows: lw.k_ctx.3, n_blocks: lw.k_ctx.2 / 32, n_tok: m, pad: 0 }).to_vec());
            pushes.push(bytemuck::bytes_of(&PcGemm { n_rows: lw.v_ctx.3, n_blocks: lw.v_ctx.2 / 32, n_tok: m, pad: 0 }).to_vec());
            let slot_base = (il * self.ctx_pow2 as usize * kvw2) as u32;
            pushes.push(dspark_op_push(self.ring_mask, slot_base, nkv as u32, 0, 0, 0, eps, rope_base));
        }

        let mut items: Vec<Item> = Vec::with_capacity(pushes.len());
        let tn_q8 = gemm_q8_tile_n(gpu);
        items.push(Item::Dispatch2(&ci.p_frnn, &pushes[0], 1, f_cnt, true));
        for (il, ((p_mix, pk, pv, p_inj), lw)) in ci.layers.iter().zip(&self.layers).enumerate() {
            let b = 1 + il * 4;
            items.push(Item::Dispatch2(p_mix, &pushes[b], 1, m, true));
            items.push(Item::Dispatch2(pk, &pushes[b + 1], lw.k_ctx.3.div_ceil(tn_q8), gy_64, true));
            items.push(Item::Dispatch2(pv, &pushes[b + 2], lw.v_ctx.3.div_ceil(tn_q8), gy_64, false));
            items.push(Item::Dispatch2(p_inj, &pushes[b + 3], nkv as u32, m, true));
        }
        gpu.run_items(&items, 1)
    }

    fn upload_draft_input(
        &self,
        gpu: &Gpu,
        target: &InklingGpu,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<()> {
        let e = self.cfg.n_embd;
        let block_len = self.n_draft + 1;
        let mut inp = vec![0.0f32; block_len * e];
        target.embed_token_raw(anchor_tok, &mut inp[..e]);
        let ss: f32 = inp[..e].iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / e as f32 + self.cfg.rms_eps).sqrt();
        for (v, &w) in inp[..e].iter_mut().zip(&self.tok_norm_w) {
            *v = *v * sc * w;
        }
        inp[e..].copy_from_slice(&self.mask_embd[..self.n_draft * e]);
        gpu.write_buf(&self.keep[self.i_hidden], bytemuck::cast_slice(&inp))?;
        let frame = [anchor_pos as u32, anchor_tok, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        Ok(())
    }

    /// Run one parallel 3-layer DSpark draft + chained Markov RNN head, returning `n_draft` token IDs.
    pub fn draft(
        &mut self,
        gpu: &Gpu,
        target: &InklingGpu,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<(Vec<u32>, f64)> {
        let (drafts, _probs, secs) = self.draft_with_probs(gpu, target, anchor_tok, anchor_pos)?;
        Ok((drafts, secs))
    }

    /// Run full `n_draft` draft steps (single Vulkan submit when `markov_w1` is GPU-resident),
    /// returning both token IDs and exact softcapped top-1 softmax probabilities `p[0..n_draft]`.
    pub fn draft_with_probs(
        &mut self,
        gpu: &Gpu,
        target: &InklingGpu,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, f64)> {
        ensure!(anchor_pos > 0, "anchor_pos must be > 0 (need injected context at anchor_pos-1)");
        self.upload_draft_input(gpu, target, anchor_tok, anchor_pos)?;

        if let Some(ref cmd_all) = self.cmd_draft_all {
            let secs = gpu.submit_recorded(cmd_all)?;
            let mut out = [0u32; 20];
            gpu.read_buf(&self.keep[self.i_tok_out], bytemuck::cast_slice_mut(&mut out))?;
            let drafts = out[2..2 + self.n_draft].to_vec();
            let probs = out[10..10 + self.n_draft].iter().map(|&b| f32::from_bits(b)).collect();
            return Ok((drafts, probs, secs));
        }

        let rank = self.cfg.markov_rank;
        let mut secs = gpu.submit_recorded(&self.cmd_draft_body)?;
        let zero_st = vec![0.0f32; rank];
        gpu.write_buf_at(&self.keep[self.i_state_w1], 0, bytemuck::cast_slice(&zero_st))?;

        let mut prev = anchor_tok;
        let mut w1_row = vec![0.0f32; rank];
        let mut drafts = Vec::with_capacity(self.n_draft);
        let mut probs = Vec::with_capacity(self.n_draft);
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
            let mut tok_out = [0u32; 2];
            gpu.read_buf(&self.keep[self.i_tok_out], bytemuck::cast_slice_mut(&mut tok_out))?;
            prev = tok_out[0];
            drafts.push(prev);
            probs.push(f32::from_bits(tok_out[1]));
        }
        Ok((drafts, probs, secs))
    }

    /// Confidence-gated adaptive drafting: fuses body + Markov slot 0 in 1 Vulkan submit, then
    /// stops early whenever cumulative draft probability `prod(p_k)` falls below break-even,
    /// avoiding both wasted Markov sweeps AND wasted `M > k+1` MoE expert loads!
    pub fn draft_adaptive(
        &mut self,
        gpu: &Gpu,
        target: &InklingGpu,
        anchor_tok: u32,
        anchor_pos: usize,
        p_keep: &[f32],
        p_cont: &[f32],
    ) -> Result<(Vec<u32>, Vec<f32>, f64)> {
        ensure!(anchor_pos > 0, "anchor_pos must be > 0 (need injected context at anchor_pos-1)");
        if !self.use_gpu_w1 {
            let (mut drafts, mut probs, secs) = self.draft_with_probs(gpu, target, anchor_tok, anchor_pos)?;
            let mut keep_n = 0usize;
            let mut cum = 1.0f32;
            for (i, &p) in probs.iter().enumerate() {
                cum *= p;
                if cum < *p_keep.get(i).unwrap_or(&0.0) {
                    break;
                }
                keep_n = i + 1;
            }
            drafts.truncate(keep_n);
            probs.truncate(keep_n);
            return Ok((drafts, probs, secs));
        }

        self.upload_draft_input(gpu, target, anchor_tok, anchor_pos)?;
        let mut secs = gpu.submit_recorded(self.cmd_draft_plus_m0.as_ref().unwrap())?;
        let mut out = [0u32; 2];
        gpu.read_buf(&self.keep[self.i_tok_out], bytemuck::cast_slice_mut(&mut out))?;
        let tok0 = out[0];
        let p0 = f32::from_bits(out[1]);
        let mut cum = p0;
        if cum < *p_keep.first().unwrap_or(&0.0) {
            return Ok((Vec::new(), Vec::new(), secs));
        }

        let mut drafts = Vec::with_capacity(self.n_draft);
        let mut probs = Vec::with_capacity(self.n_draft);
        drafts.push(tok0);
        probs.push(p0);

        for slot in 1..self.n_draft {
            if cum < *p_cont.get(slot - 1).unwrap_or(&0.0) {
                break;
            }
            secs += gpu.submit_recorded(&self.cmd_markov[slot])?;
            gpu.read_buf(&self.keep[self.i_tok_out], bytemuck::cast_slice_mut(&mut out))?;
            let tk = out[0];
            let pk = f32::from_bits(out[1]);
            cum *= pk;
            if cum < *p_keep.get(slot).unwrap_or(&0.0) {
                break;
            }
            drafts.push(tk);
            probs.push(pk);
        }
        Ok((drafts, probs, secs))
    }
}
