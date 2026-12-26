//! XMX Cooperative Matrix (`VK_KHR_cooperative_matrix`) batched prefill engine for Qwen4 (`qwen4exp`).
//!
//! Shares all already-uploaded GPU weight buffers and KV/GDN/PLE state buffers with `Qwen4Gpu`,
//! allocating only ~102 MiB of prefill scratch for chunks up to `PF_CHUNK = 512` tokens.

use crate::moe_stream::{ModelMoeStreamer, PrefillMoeSource};
use crate::qwen4::Qwen4Config;
use crate::qwen4_gpu::{BlockW, DenseW, ExpsW, MixerW, MtpW};
use anyhow::Result;
use kernels::qwen4::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

pub const PF_CHUNK: usize = 2048;
pub const IDX_RAW_RING: usize = 4096;
pub(crate) const PF_MAX_SEGS: usize = 256;
const PF_SPLIT_K: u32 = 4;
const PF_MOE_BN_TINY: u32 = 16;
const PF_MOE_BN_SMALL: u32 = 32;
const PF_MOE_BN_LARGE: u32 = 64;
const PF_MOE_64_THRESH: usize = 768;

/// Effective prefill chunk buffer capacity (`PF_CHUNK = 2048` default; `4096` on macOS UMA with
/// >= 3 GiB working-set headroom; `QWEN4_PF_NCAP=64..=4096` overrides).
#[allow(dead_code)]
pub fn pf_ncap() -> usize {
    std::env::var("QWEN4_PF_NCAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| (64..=IDX_RAW_RING).contains(&v))
        .unwrap_or(PF_CHUNK)
}

pub fn pf_ncap_for(gpu: &Gpu, sc_bytes: u64, is_moe_streaming: bool) -> usize {
    if let Some(v) = std::env::var("QWEN4_PF_NCAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| (64..=IDX_RAW_RING).contains(&v))
    {
        return v;
    }
    if cfg!(target_os = "macos")
        && !is_moe_streaming
        && gpu.device_local_heap_bytes() >= sc_bytes.saturating_add(3072 << 20)
    {
        IDX_RAW_RING
    } else {
        PF_CHUNK
    }
}

/// Cap a prefill chunk starting at `pos` so `PF_OP_IDX_K_POOL` Pass 0 never wraps the `4096`-slot
/// `i_idx_raw` ring onto unpooled `(pos & 3)` tail tokens before Pass 1 pools block `pos >> 2`.
/// At `QWEN4_PF_NCAP=4096` and `pos % 4 != 0`, chunk 0 runs `4096 - (pos & 3)` (`4093..=4095`),
/// aligning all subsequent chunks to `pos % 4 == 0` (`4096`).
pub fn safe_idx_ring_chunk(pos: usize, want: usize) -> usize {
    want.min(IDX_RAW_RING - (pos & 3))
}

/// Grouped-MoE tile width (tokens per expert tile) for an `n`-token prefill chunk.
/// `QWEN4_MOE_BN=16|32|64` overrides it for tuning (16 only where the BN=16 pipelines exist: macOS).
fn moe_bn_for(n: usize) -> u32 {
    let forced = std::env::var("QWEN4_MOE_BN").ok().and_then(|s| s.parse::<u32>().ok());
    match forced {
        Some(bn @ (PF_MOE_BN_SMALL | PF_MOE_BN_LARGE)) => return bn,
        Some(PF_MOE_BN_TINY) if cfg!(target_os = "macos") => return PF_MOE_BN_TINY,
        _ => {}
    }
    // Metal: BN=64 (`USE_SG1_MPP` 2x weight reuse!) for large chunks > 768, BN=32 uniformly for <= 768!
    if n > PF_MOE_64_THRESH {
        PF_MOE_BN_LARGE
    } else {
        PF_MOE_BN_SMALL
    }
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

fn mm_fmt(c: Canonical) -> Result<u32> {
    Ok(canonical_mm_fmt(c))
}

fn moe_fmt(c: Canonical) -> Result<u32> {
    Ok(canonical_moe_fmt(c))
}

/// Dynamic prefill dispatch descriptor (resolved for actual chunk size `n` at submit time).
enum PfStep {
    /// CoopMat dense GEMM: optional wider tile `(pi_lg, bm_lg, bn_lg)` when `n > 512`;
    /// `adaptive_sk` uses `PF_SPLIT_K` for `n <= 512` and `1` for `n > 512`.
    Mm { pi: usize, pi_lg: usize, m: u32, k: u32, bm: u32, bn: u32, bm_lg: u32, bn_lg: u32, sk: u32, adaptive_sk: bool, hc: u32, n_mult: u32, bar: bool },
    /// Grouped MoE CoopMat: `pipes_by_src[0 = SlotPool, 1 = StagePing, 2 = StagePong] = (pi16, pi32, pi64)`.
    Moe {
        layer_idx: usize,
        pipes_by_src: [(usize, usize, usize); 3],
        m: u32,
        k: u32,
        k_exp: u32,
        bm: u32,
        bar: bool,
    },
    /// Chunkwise GDN: (pipe, gdn_idx, bar)
    Gdn { pi: usize, gdn_idx: u32, bar: bool },
    /// CoopMat QSA FlashAttention-2 (dense `BR=32` when `pos0+n <= 2050`; O(1)-in-L GQA-8 Gather Sparse XMX past 2050).
    QsaFa {
        pi_dense: usize,
        pi_sparse: usize,
        pi_iq_mm: usize,
        pi_iq_mm_lg: usize,
        iq_m: u32,
        iq_k: u32,
        pi_iq_prep: usize,
        pi_idx_sc: usize,
        pi_idx_top: usize,
        pi_idx_union: usize,
        qsa_idx: u32,
        bar: bool,
    },
    /// Fixed push with gy = n (or 1): (pipe, push, gx, gy_is_n, bar)
    Op { pi: usize, push: Vec<u8>, gx: u32, gy_is_n: bool, bar: bool },
    /// HC_LO_SILU_F16: needs N in push a4 and adaptive split_k in push a3
    HcLo { pi: usize, lr: u32, stride: u32, hc: u32, inv_hc: f32, bar: bool },
    /// MOE_SORT_TILES: needs total_slots = n * k_exp in push a0 and adaptive bn in push a2
    MoeSort { pi: usize, k_exp: u32, n_exp: u32, inv_off: u32, bar: bool },
    /// MOE_GATHER_X_F16: gathers `[n, k]` FP16 into `[n * k_exp + 32, k]` FP16 when `moe_bn == 32`
    MoeGatherX { pi: usize, k_exp: u32, k: u32, bar: bool },
    /// IDX_K_POOL pass 0 (gx=n) or pass 1 (gx=(n+3)/4 + 1)
    IdxPool { pi: usize, layer: u32, pass: u32, bar: bool },
    /// F32->F16 pack: total_pairs = n * k / 2
    F32ToF16 { pi: usize, k: u32, bar: bool },
    /// Copy last token (n - 1) res_hc -> dst
    CopyLast { pi: usize, hc_dim: u32, bar: bool },
}

pub(crate) struct Qwen4Prefill {
    pipes: Vec<Pipe>,
    bufs: Vec<Buf>,
    trunk_steps: Vec<PfStep>,
    mtp_steps: Option<Vec<PfStep>>,
    // Cached pre-recorded command buffer keyed by (n, do_mtp, sparse_pool_bucket, mode, seg_key)
    cached_n: usize,
    cached_mtp: bool,
    cached_mode: u8, // 0=full, 1=skip_last_tail, 2=verify_all_rows, 3=segmented_ro
    cached_sparse_key: u32,
    cached_seg_key: (u32, u32, u32, u32), // (n_segs, max_seg_len, max_seg_pcount, max_seg_grp); all 0 when non-segmented
    allow_sparse: bool,
    cached_cmd: Option<RecordedCmd>,
    last_layer_kv_done_idx: Option<usize>,
    i_res_hc_m1: usize,
    i_ttab: usize,
    // Indices into `bufs`
    pub i_pf_res_hc: usize,
    pub i_pf_tok_emb: usize,
    pub i_pf_ple_emb: usize,
    pub i_pf_frame: usize,
    // Shared config params for dynamic push building
    ctx: u32,
    n_cap: usize,
    chunk_override: Option<usize>,
    big0_bytes: usize,
    n_expert: u32,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    n_v_heads: u32,
    n_k_heads: u32,
    conv_dim: u32,
    gdn_state_elems: u32,
    idx_h: u32,
    idx_hd: u32,
    top_blk: u32,
    rope_dims: u32,
    rms_eps: f32,
    rope_base: f32,
}

impl Qwen4Prefill {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: &Qwen4Config,
        gpu: &Gpu,
        keep: &[Buf],
        blocks: &[BlockW],
        mtp_w: Option<&MtpW>,
        ctx: u32,
        kv_q8: bool,
        i_dummy: usize,
        i_res_hc_m1: usize,
        i_mtp_h_in: usize,
        i_gdn_state: usize,
        gdn_state_elems: usize,
        i_gdn_conv: usize,
        gdn_conv_elems: usize,
        i_ple_conv: usize,
        ple_conv_elems: usize,
        i_kv_cache: usize,
        i_idx_raw: usize,
        i_idx_pool: usize,
        gdn_f16: bool,
        n_cap_target: usize,
        df2_taps: Option<(&Buf, &[usize])>,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let hc = cfg.hc_mult as usize;
        let hc_dim = cfg.hc_dim() as usize;
        let hc_lr = cfg.hc_low_rank as usize;
        let eps = cfg.rms_eps;
        let inv_hc = 1.0f32 / hc as f32;
        let k_exp = cfg.n_expert_used as usize;
        let n_exp = cfg.n_expert as usize;
        let n_ff = cfg.n_ff_exp as usize;
        let n_ff_sh = cfg.n_ff_shexp as usize;
        let hd = cfg.head_dim as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let idx_h = cfg.idx_n_head as usize;
        let idx_hd = cfg.idx_head_dim as usize;
        let top_blk = (cfg.idx_top_k / cfg.idx_kpool) as usize;
        let conv_dim = cfg.conv_dim() as usize;
        let val_dim = cfg.value_dim() as usize;
        let qkvz_dim = conv_dim + val_dim;
        let nv = cfg.dt_rank as usize;
        let nk = cfg.n_group as usize;
        let d_state = cfg.d_state as usize;
        // QWEN4_PF_NCAP raises the chunk buffer size above PF_CHUNK (tuning; scratch grows linearly).
        // Bound the duration of each recorded graph on integrated RDNA GPUs.
        let wave32 = use_qsa_wave32(gpu);
        let allow_sparse = gpu.coopmat.f16_m == 8 || (wave32 && nh == nkv * 8 && hd == 256
            && idx_h == 4 && idx_hd == 128 && top_blk == 512);
        let cap = if wave32 { n_cap_target.min(512) } else { n_cap_target };
        let n_cap = (ctx as usize).min(cap).max(64);

        let mut bufs: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        // Core prefill buffers (~420 MiB at n_cap=2048; unioned scratch!)
        // i_pf_frame holds [pos0, live_slot, n_state_slots, chunk_n | flags, mrope_mode, n_segs, seg_table_off, _,
        //                   (t,y,x)*n_cap, (seg_off, seg_len, seg_pbase, seg_gbase)*PF_MAX_SEGS]!
        let i_pf_frame = alloc_f32(&mut bufs, gpu, 8 + n_cap * 3 + PF_MAX_SEGS * 4)?;
        let i_pf_res_hc = alloc_f32(&mut bufs, gpu, n_cap * hc_dim)?;
        let i_pf_tok_emb = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_pf_ple_emb = alloc_f32(&mut bufs, gpu, n_cap * cfg.ple_emb_dim().max(1) as usize)?;
        let i_pf_xn_f16 = alloc_bytes(&mut bufs, gpu, ((n_cap + 64) * hc_dim * 2) as u64)?;
        // Adaptive split-K: sk=4 when n<=512 (<= 2048 rows), sk=1 when n>512 (<= n_cap rows)
        let i_pf_lo_part = alloc_f32(&mut bufs, gpu, n_cap.max(PF_SPLIT_K as usize * 512) * (hc_lr + hc))?;
        let i_pf_lo_f16 = alloc_bytes(&mut bufs, gpu, ((n_cap + 64) * hc_lr * 2) as u64)?;
        // Packed [inject_w (0..n_cap*hc) | inv_slots (inv_off..inv_off+n_cap*k_exp)]
        let inv_off = (n_cap * hc) as u32;
        let i_pf_inj_inv = alloc_f32(&mut bufs, gpu, n_cap * hc + n_cap * k_exp)?;
        let i_pf_cur_f32 = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_pf_cur_f16 = alloc_bytes(&mut bufs, gpu, ((n_cap + 64) * e * 2) as u64)?;

        // Unioned large scratch buffers (reused across PLE / GDN / QSA / MoE / MTP)
        let big0_elems = (n_cap * qkvz_dim.max(hc_dim)).max((n_cap * k_exp + 64) * e.div_ceil(2));
        let big0_bytes = big0_elems * 4;
        let i_big0 = alloc_f32(&mut bufs, gpu, big0_elems)?;
        let i_big1 = alloc_f32(&mut bufs, gpu, n_cap * conv_dim.max(hc_dim))?;
        let i_big2 = alloc_f32(&mut bufs, gpu, n_cap * hc_dim.max((k_exp * n_ff).div_ceil(2)))?;
        let i_med0 = alloc_bytes(
            &mut bufs,
            gpu,
            ((n_cap * k_exp + 64) * n_ff * 2)
                .max((n_cap + 64) * (nh * hd).max(val_dim).max(cfg.ple_emb_dim() as usize) * 2) as u64,
        )?;
        let i_attn_out = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_k_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(2 * n_ff_sh))?;
        let i_v_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(n_ff_sh))?;
        let i_sh_mid_f16 = alloc_bytes(&mut bufs, gpu, ((n_cap + 64) * n_ff_sh * 2) as u64)?;
        let i_ba = alloc_f32(&mut bufs, gpu, n_cap * 2 * nv)?;
        let i_gb = alloc_f32(&mut bufs, gpu, n_cap * 2 * nv)?;
        let i_idx_k = alloc_f32(&mut bufs, gpu, n_cap * idx_hd)?;
        let i_idx_q = alloc_f32(&mut bufs, gpu, n_cap * idx_h * idx_hd)?;
        let i_idx_q_f16 = alloc_bytes(&mut bufs, gpu, (n_cap * idx_h * idx_hd * 2) as u64)?;
        let i_sel_blk = alloc_f32(&mut bufs, gpu, n_cap * top_blk)?; // 4 MiB fixed even at 1M ctx!
        let i_union_blks = alloc_f32(&mut bufs, gpu, n_cap.div_ceil(4) * 2049)?; // 4 MiB for 4-query union!
        let i_router = alloc_f32(&mut bufs, gpu, n_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let i_exp_rw = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let i_sslots = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let min_bn = if cfg!(target_os = "macos") { PF_MOE_BN_TINY as usize } else { PF_MOE_BN_SMALL as usize };
        let max_tiles_cap = n_exp + (n_cap * k_exp) / min_bn + 1;
        let i_ttab = alloc_f32(&mut bufs, gpu, 1 + max_tiles_cap * 3)?;
        let i_pf_tab = {
            let tab = kernels::tables_u32();
            let b = gpu.alloc((tab.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&tab))?;
            bufs.push(b);
            bufs.len() - 1
        };

        let dummy = &keep[i_dummy];

        // Helper: add CoopMat dense GEMM step (optional wider tile for n > 512!)
        let add_mm = |steps: &mut Vec<PfStep>,
                      pipes: &mut Vec<Pipe>,
                      w: &DenseW,
                      x_buf: &Buf,
                      y_buf: &Buf,
                      x_f16: bool,
                      out_mode: u32,
                      bm: u32,
                      bn: u32,
                      bm_lg: u32,
                      bn_lg: u32,
                      sk: u32,
                      adaptive_sk: bool,
                      hc_arg: u32,
                      n_mult: u32,
                      aux_in: &Buf,
                      aux_out: &Buf,
                      bar: bool|
         -> Result<()> {
            let (bm, bn, bm_lg, bn_lg) = if cfg!(target_os = "macos") {
                (bm.min(64), bn.min(64), bm_lg.min(64), bn_lg.min(64))
            } else {
                (bm, bn, bm_lg, bn_lg)
            };
            let fmt = mm_fmt(w.canon)?;
            let eff_m = if out_mode == 2 { w.rows / hc_arg } else { w.rows };
            let eff_aux_in = if out_mode == 2 { aux_in } else { &bufs[i_pf_tab] };
            let p = pipe_q4_mm(gpu, fmt, x_f16, out_mode, bm, bn, &keep[w.ci], &keep[w.pi], x_buf, y_buf, eff_aux_in, aux_out)?;
            let pi = push_pipe(pipes, p);
            let pi_lg = if bm_lg != bm || bn_lg != bn {
                let pl = pipe_q4_mm(gpu, fmt, x_f16, out_mode, bm_lg, bn_lg, &keep[w.ci], &keep[w.pi], x_buf, y_buf, eff_aux_in, aux_out)?;
                push_pipe(pipes, pl)
            } else {
                pi
            };
            steps.push(PfStep::Mm { pi, pi_lg, m: eff_m, k: w.k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc: hc_arg, n_mult, bar });
            Ok(())
        };

        // Helper: append HC pre-mix (`skip_norm` skips PF_OP_HC_NORM_F16 when fused into preceding COMBINE!)
        let append_hc = |steps: &mut Vec<PfStep>,
                         pipes: &mut Vec<Pipe>,
                         src_res: &Buf,
                         w_norm: usize,
                         w_down: &DenseW,
                         w_up: &DenseW,
                         has_inject: bool,
                         skip_norm: bool,
                         first_bar: bool|
         -> Result<()> {
            if !skip_norm {
                let p_n = push_pipe(
                    pipes,
                    pipe_q4_pf_op(gpu, PF_OP_HC_NORM_F16, src_res, &keep[w_norm], &bufs[i_pf_xn_f16], dummy, dummy, dummy)?,
                );
                steps.push(PfStep::Op {
                    pi: p_n,
                    push: q4_op_push(PF_OP_HC_NORM_F16, e as u32, hc as u32, 0, 0, 0, eps, 0.0),
                    gx: hc as u32,
                    gy_is_n: true,
                    bar: first_bar,
                });
            }
            add_mm(
                steps, pipes, w_down, &bufs[i_pf_xn_f16], &bufs[i_pf_lo_part],
                true, 0, 32, 64, 64, 128, PF_SPLIT_K, true, 1, 1, dummy, dummy, true,
            )?;
            let p_lo = push_pipe(
                pipes,
                pipe_q4_pf_op(gpu, PF_OP_HC_LO_SILU_F16, &bufs[i_pf_lo_part], &bufs[i_pf_inj_inv], &bufs[i_pf_lo_f16], dummy, dummy, dummy)?,
            );
            steps.push(PfStep::HcLo {
                pi: p_lo,
                lr: hc_lr as u32,
                stride: w_down.rows,
                hc: if has_inject { hc as u32 } else { 0 },
                inv_hc,
                bar: true,
            });
            // Fused HC_UP_MIX: 64x64 for n<=512, 64x256 (WG=512, 4x Q6_K reuse!) for n>512!
            add_mm(
                steps, pipes, w_up, &bufs[i_pf_lo_f16], &bufs[i_pf_cur_f32],
                true, 2, 64, 64, 64, 256, 1, false, hc as u32, 1, &bufs[i_pf_xn_f16], &bufs[i_pf_cur_f16], true,
            )?;
            Ok(())
        };

        // ---- Build 40-layer trunk prefill schedule ----
        let mut trunk_steps = Vec::new();
        let mut last_layer_kv_done_idx: Option<usize> = None;
        for (il, blk) in blocks.iter().enumerate() {
            let mut next_bar = il > 0;
            let is_last_block = il + 1 == blocks.len();
            let tap_pos = df2_taps.and_then(|(_, tls)| tls.iter().position(|&tl| tl == il));

            // Optional Layer-1 PLE
            if let Some(ref ple) = blk.ple {
                let p_pack = push_pipe(
                    pipes_ref(&mut pipes),
                    pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, &bufs[i_pf_ple_emb], &bufs[i_med0], dummy, dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::F32ToF16 { pi: p_pack, k: cfg.ple_emb_dim(), bar: next_bar });
                // ple_key (8192x2048 BF16 -> big0), ple_value (2048x2048 BF16 -> attn_out)
                add_mm(&mut trunk_steps, &mut pipes, &ple.w_key, &bufs[i_med0], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                add_mm(&mut trunk_steps, &mut pipes, &ple.w_val, &bufs[i_med0], &bufs[i_attn_out], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, false)?;
                let p_pg = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_PLE_GATE_NORM, 1, &bufs[i_big0], &bufs[i_pf_res_hc], &bufs[i_attn_out], &keep[ple.i_norms_cat], &bufs[i_big1], &bufs[i_big2])?,
                );
                trunk_steps.push(PfStep::Op {
                    pi: p_pg,
                    push: q4_op_push(Q4_OP_PLE_GATE_NORM, e as u32, hc as u32, 0, 0, 0, eps, 0.0),
                    gx: hc as u32,
                    gy_is_n: true,
                    bar: true,
                });
                let p_pc = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_op(gpu, PF_OP_PLE_CONV_ADD, &bufs[i_big2], &keep[ple.i_conv_w], &keep[i_ple_conv], &bufs[i_big1], &bufs[i_pf_res_hc], &bufs[i_pf_frame])?,
                );
                trunk_steps.push(PfStep::Op {
                    pi: p_pc,
                    push: q4_op_push(PF_OP_PLE_CONV_ADD, hc_dim as u32, ple_conv_elems as u32, 0, 0, 0, 0.0, 0.0),
                    gx: (hc_dim as u32).div_ceil(256),
                    gy_is_n: false,
                    bar: true,
                });
                next_bar = true;
            }

            // HC Pre-Mix (Attn) — norm already computed by previous layer's fused MOE_SHEXP_COMBINE whenever il > 0 && ple.is_none()!
            let skip_attn_norm = il > 0 && blk.ple.is_none();
            append_hc(&mut trunk_steps, &mut pipes, &bufs[i_pf_res_hc], blk.i_hc_attn_norm, &blk.w_hc_attn_down, &blk.w_hc_attn_up, true, skip_attn_norm, next_bar)?;

            // Optional DFlash2 hidden tap (`pf_cur_f16 [N, e]` -> `taps_f16 [N, n_taps * e]`)
            if let (Some((taps_buf, tls)), Some(ti)) = (df2_taps, tap_pos) {
                let p_tap = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, 1, &bufs[i_pf_cur_f16], taps_buf, dummy, dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::Op {
                    pi: p_tap,
                    push: q4_op_push(
                        Q4_OP_PACK_TAP_F16,
                        e as u32,
                        (tls.len() * e) as u32,
                        (ti * e) as u32,
                        1,
                        0,
                        0.0,
                        0.0,
                    ),
                    gx: ((e / 2) as u32).div_ceil(256),
                    gy_is_n: true,
                    bar: true,
                });
            }

            // Token mixer
            match &blk.mixer {
                MixerW::Gdn { gdn_idx, w_qkvz, w_ba, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                    // Output packed F16 qkvz (OUT_MODE=1: 48 MB instead of 96 MB!) & F16 qkv_silu (32 MB vs 64 MB!)
                    add_mm(&mut trunk_steps, &mut pipes, w_qkvz, &bufs[i_pf_cur_f16], &bufs[i_big0], true, 1, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                    add_mm(&mut trunk_steps, &mut pipes, w_ba, &bufs[i_pf_cur_f16], &bufs[i_ba], true, 0, 32, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;

                    let layer_conv_off = (*gdn_idx as usize * conv_dim * (cfg.conv_kernel as usize - 1)) as u32;
                    let p_cs = push_pipe(
                        &mut pipes,
                        pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_big0], &keep[*i_conv_w], &keep[i_gdn_conv], &bufs[i_big1], dummy, &bufs[i_pf_frame])?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_cs,
                        push: q4_op_push(PF_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, qkvz_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0),
                        gx: (conv_dim as u32).div_ceil(256),
                        gy_is_n: false,
                        bar: true,
                    });

                    // Q/K L2-norm is fused inside qwen4_gdn_chunk.comp -> a0=0, gx=1 computes ONLY g & beta (runs in parallel with GDN_CONV_SILU!)
                    let p_qk = push_pipe(
                        &mut pipes,
                        pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, 1, &bufs[i_big1], &bufs[i_ba], &keep[*i_ssm_dt], &keep[*i_ssm_a], &bufs[i_gb], dummy)?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_qk,
                        push: q4_op_push(Q4_OP_GDN_QK_NORM_GB, 0, d_state as u32, nv as u32, conv_dim as u32, 0, eps, 0.0),
                        gx: 1,
                        gy_is_n: true,
                        bar: false,
                    });

                    let p_gdn = push_pipe(
                        &mut pipes,
                        pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_big1], &bufs[i_gb], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?,
                    );
                    trunk_steps.push(PfStep::Gdn { pi: p_gdn, gdn_idx: *gdn_idx, bar: true });

                    let p_ng = push_pipe(
                        &mut pipes,
                        pipe_q4_pf_op(gpu, PF_OP_GDN_NORM_GATE_F16, &bufs[i_big2], &bufs[i_big0], &keep[*i_ssm_norm], &bufs[i_med0], dummy, dummy)?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_ng,
                        push: q4_op_push(PF_OP_GDN_NORM_GATE_F16, d_state as u32, nv as u32, conv_dim as u32, qkvz_dim as u32, 0, eps, 0.0),
                        gx: nv as u32,
                        gy_is_n: true,
                        bar: true,
                    });

                    add_mm(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0], &bufs[i_attn_out], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                }
                MixerW::Qsa { qsa_idx, w_q, w_k, w_v, i_qk_norms, w_idx_q, w_idx_k, i_idx_norms, w_out } => {
                    if is_last_block && tap_pos.is_none() {
                        // On the final trunk QSA layer, emit K/V/idx_k + KV/indexer append FIRST so middle
                        // prefill chunks can stop right at `last_layer_kv_done_idx`, skipping unread `w_q`,
                        // `QsaFa`, `w_out`, `HC_COMBINE_NORM`, `FFN_HC`, and 256-expert MoE bit-identically!
                        add_mm(&mut trunk_steps, &mut pipes, w_k, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, true)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_v, &bufs[i_pf_cur_f16], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                        let p_prep_kv = push_pipe(
                            &mut pipes,
                            pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
                        );
                        let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: *qsa_idx, ctx, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: top_blk as u32, f0: eps, f1: cfg.rope_base };
                        trunk_steps.push(PfStep::Op {
                            pi: p_prep_kv,
                            push: bytemuck::bytes_of(&pc_prep).to_vec(),
                            gx: (nh + nkv) as u32,
                            gy_is_n: true,
                            bar: true,
                        });
                        let p_idxp = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_IDX_K_POOL, &bufs[i_idx_k], &keep[*i_idx_norms], &keep[i_idx_raw], &keep[i_idx_pool], &bufs[i_pf_frame], dummy)?,
                        );
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 0, bar: false });
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 1, bar: true });
                        last_layer_kv_done_idx = Some(trunk_steps.len());

                        // Full-chunk tail (only runs on prompt-ending / verify chunks): compute Q + QSA_PREP(Q) -> FA2!
                        add_mm(&mut trunk_steps, &mut pipes, w_q, &bufs[i_pf_cur_f16], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                        trunk_steps.push(PfStep::Op {
                            pi: p_prep_kv,
                            push: bytemuck::bytes_of(&pc_prep).to_vec(),
                            gx: nh as u32,
                            gy_is_n: true,
                            bar: true,
                        });
                    } else {
                        // Q, K, V, idx_k all read pf_cur_f16 in parallel!
                        add_mm(&mut trunk_steps, &mut pipes, w_q, &bufs[i_pf_cur_f16], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_k, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_v, &bufs[i_pf_cur_f16], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;

                        // QSA_OP_PREP -> q_buf (big1) + gate_buf (big2) + append F16/Q8_0 K/V to kv_cache
                        let p_prep = push_pipe(
                            &mut pipes,
                            pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
                        );
                        let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: *qsa_idx, ctx, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: top_blk as u32, f0: eps, f1: cfg.rope_base };
                        trunk_steps.push(PfStep::Op {
                            pi: p_prep,
                            push: bytemuck::bytes_of(&pc_prep).to_vec(),
                            gx: (nh + nkv) as u32,
                            gy_is_n: true,
                            bar: true,
                        });

                        // Populate indexer raw (4096-ring) + pooled K cache
                        let p_idxp = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_IDX_K_POOL, &bufs[i_idx_k], &keep[*i_idx_norms], &keep[i_idx_raw], &keep[i_idx_pool], &bufs[i_pf_frame], dummy)?,
                        );
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 0, bar: false });
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 1, bar: true });
                    }

                    // Dense FA2 (pos0+n <= 2050) + 4-Query Union Gather Sparse XMX FA2 (pos0+n > 2050)!
                    // Note: OP 2 writes `union_blks [ceil(N/4), 2049 u32]` (~4 MiB) right into dead `i_big0`!
                    let pi_dense = push_pipe(
                        &mut pipes,
                        pipe_q4_qsa_fa_opt(gpu, kv_q8, false, &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_med0], &bufs[i_pf_frame], dummy, dummy)?,
                    );
                    let (pi_sparse, pi_iq_mm, pi_iq_mm_lg, pi_iq_prep, pi_idx_sc, pi_idx_top, pi_idx_union) = if allow_sparse {
                        let pi_sparse = push_pipe(
                            &mut pipes,
                            pipe_q4_qsa_fa_sparse(gpu, kv_q8, &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_med0], &bufs[i_pf_frame], &bufs[i_union_blks])?,
                        );
                        let iq_fmt = mm_fmt(w_idx_q.canon)?;
                        let pi_iq_mm = push_pipe(&mut pipes, pipe_q4_mm(gpu, iq_fmt, true, 0, 64, 64, &keep[w_idx_q.ci], &keep[w_idx_q.pi], &bufs[i_pf_cur_f16], &bufs[i_idx_q], dummy, dummy)?);
                        let pi_iq_mm_lg = push_pipe(&mut pipes, pipe_q4_mm(gpu, iq_fmt, true, 0, 64, 128, &keep[w_idx_q.ci], &keep[w_idx_q.pi], &bufs[i_pf_cur_f16], &bufs[i_idx_q], dummy, dummy)?);
                        let pi_iq_prep = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_IDX_Q_PREP_F16, &bufs[i_idx_q], &keep[*i_idx_norms], &bufs[i_idx_q_f16], &bufs[i_pf_frame], dummy, dummy)?,
                        );
                        let pi_idx_sc    = push_pipe(&mut pipes, pipe_q4_qsa_idx(gpu, 0, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_big0], &bufs[i_sel_blk], &bufs[i_pf_frame])?);
                        let pi_idx_top   = push_pipe(&mut pipes, pipe_q4_qsa_idx(gpu, 1, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_big0], &bufs[i_sel_blk], &bufs[i_pf_frame])?);
                        let pi_idx_union = push_pipe(&mut pipes, pipe_q4_qsa_idx(gpu, 2, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_union_blks], &bufs[i_sel_blk], &bufs[i_pf_frame])?);
                        (pi_sparse, pi_iq_mm, pi_iq_mm_lg, pi_iq_prep, pi_idx_sc, pi_idx_top, pi_idx_union)
                    } else {
                        (pi_dense, pi_dense, pi_dense, pi_dense, pi_dense, pi_dense, pi_dense)
                    };
                    trunk_steps.push(PfStep::QsaFa {
                        pi_dense,
                        pi_sparse,
                        pi_iq_mm,
                        pi_iq_mm_lg,
                        iq_m: w_idx_q.rows,
                        iq_k: w_idx_q.k,
                        pi_iq_prep,
                        pi_idx_sc,
                        pi_idx_top,
                        pi_idx_union,
                        qsa_idx: *qsa_idx,
                        bar: true,
                    });

                    add_mm(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0], &bufs[i_attn_out], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, true)?;
                }
            }

            // Fused HC Combine (Attn -> pf_res_hc) + FFN HC_NORM_F16 -> xn_f16 (1x res_hc read instead of 3x!)
            let p_cn = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_HC_COMBINE_NORM_F16, &bufs[i_pf_res_hc], &bufs[i_attn_out], &bufs[i_pf_inj_inv], &keep[blk.i_hc_ffn_norm], &bufs[i_pf_xn_f16], dummy)?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_cn,
                push: q4_op_push(PF_OP_HC_COMBINE_NORM_F16, e as u32, hc as u32, 0, 0, 0, eps, 0.0),
                gx: hc as u32,
                gy_is_n: true,
                bar: true,
            });

            // HC Pre-Mix (FFN) — norm already computed by fused COMBINE_NORM_F16 above!
            append_hc(&mut trunk_steps, &mut pipes, &bufs[i_pf_res_hc], blk.i_hc_ffn_norm, &blk.w_hc_ffn_down, &blk.w_hc_ffn_up, true, true, true)?;

            // Router + Shared-Expert Gate/Up in parallel (all read pf_cur_f16!)
            add_mm(&mut trunk_steps, &mut pipes, &blk.w_router, &bufs[i_pf_cur_f16], &bufs[i_router], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, true)?;
            let swiglu_a2 = if let Some(ref w_gu) = blk.w_sh_gate_up {
                add_mm(&mut trunk_steps, &mut pipes, w_gu, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 1, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                2u32
            } else {
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_gate, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_up, &bufs[i_pf_cur_f16], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                0u32
            };

            // Router Top-8 Softmax + Shared-Expert SwiGLU->F16 in parallel
            let p_top = push_pipe(
                &mut pipes,
                pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, 1, &bufs[i_router], dummy, dummy, &bufs[i_exp_ids], &bufs[i_exp_rw], dummy)?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_top,
                push: q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, 0, 0, 0, cfg.expert_weights_scale, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
            let p_shsw = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_SWIGLU_F16, &bufs[i_k_in], &bufs[i_v_in], &bufs[i_sh_mid_f16], dummy, dummy, dummy)?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_shsw,
                push: q4_op_push(PF_OP_SWIGLU_F16, n_ff_sh as u32, 0, swiglu_a2, 0, 0, 0.0, 0.0),
                gx: ((n_ff_sh / 2) as u32).div_ceil(256),
                gy_is_n: true,
                bar: false,
            });

            // 256-expert counting sort + adaptive BN=32/64 tile table (+ inv_slots in i_pf_inj_inv[inv_off..])
            let p_sort = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_MOE_SORT_TILES, &bufs[i_exp_ids], &bufs[i_sslots], &bufs[i_pf_inj_inv], &bufs[i_ttab], dummy, dummy)?,
            );
            trunk_steps.push(PfStep::MoeSort {
                pi: p_sort,
                k_exp: k_exp as u32,
                n_exp: n_exp as u32,
                inv_off,
                bar: true,
            });
            add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_down, &bufs[i_sh_mid_f16], &bufs[i_attn_out], true, 0, 64, 64, 64, 256, 1, false, 1, 1, dummy, dummy, false)?;

            // Grouped MoE CoopMat: zero-spill BM=128 BK=32 BN=16|32|64 gate -> up*SiLU(gate) -> down*rw!
            let pf_tab = &bufs[i_pf_tab];
            let mk_moe_pipes = |pipes: &mut Vec<Pipe>,
                                mode_m: u32,
                                w: &ExpsW,
                                x_b: &Buf,
                                aux_b: &Buf,
                                out_b: &Buf|
             -> Result<[(usize, usize, usize); 3]> {
                let fmt = moe_fmt(w.canon)?;
                let build_one = |pipes: &mut Vec<Pipe>, ci: usize, pi: usize| -> Result<(usize, usize, usize)> {
                    let p32 = if w.exp_c_bytes == 0 {
                        push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                    } else {
                        push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                    };
                    let p64 = if w.exp_c_bytes == 0 {
                        push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                    } else {
                        push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                    };
                    let p16 = if cfg!(target_os = "macos") {
                        if w.exp_c_bytes == 0 {
                            push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_TINY, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                        } else {
                            push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_TINY, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, pf_tab)?)
                        }
                    } else {
                        p32
                    };
                    Ok((p16, p32, p64))
                };
                let pool_p = build_one(pipes, w.ci, w.pi)?;
                if w.exp_c_bytes == 0 {
                    Ok([pool_p, pool_p, pool_p])
                } else {
                    let st0 = build_one(pipes, w.stage_ci[0], w.stage_pi[0])?;
                    let st1 = if w.stage_ci[1] == w.stage_ci[0] && w.stage_pi[1] == w.stage_pi[0] {
                        st0
                    } else {
                        build_one(pipes, w.stage_ci[1], w.stage_pi[1])?
                    };
                    Ok([pool_p, st0, st1])
                }
            };
            let can_fuse_gu = cfg!(target_os = "macos")
                && gpu.has_mpp_matmul()
                && blk.w_gate_exps.canon == blk.w_up_exps.canon
                && blk.w_gate_exps.canon != Canonical::Nvfp4
                && blk.w_gate_exps.exp_c_bytes == blk.w_up_exps.exp_c_bytes
                && blk.w_gate_exps.exp_p_bytes == blk.w_up_exps.exp_p_bytes
                && blk.w_gate_exps.pinned_params == blk.w_up_exps.pinned_params
                && !matches!(std::env::var("LUNATIC_NO_FUSED_MOE_GU").ok().as_deref(), Some("1" | "true"));
            if can_fuse_gu {
                let p_gx = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_op(gpu, PF_OP_MOE_GATHER_X_F16, &bufs[i_pf_cur_f16], &bufs[i_sslots], &bufs[i_big0], dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::MoeGatherX {
                    pi: p_gx,
                    k_exp: k_exp as u32,
                    k: e as u32,
                    bar: true,
                });
                let fmt = moe_fmt(blk.w_gate_exps.canon)?;
                let wg = &blk.w_gate_exps;
                let wu = &blk.w_up_exps;
                let build_gu = |pipes: &mut Vec<Pipe>, gci: usize, gpi: usize, uci: usize, upi: usize| -> Result<(usize, usize, usize)> {
                    let p32 = push_pipe(pipes, pipe_q4_moe_gate_up_strided(gpu, fmt, PF_MOE_BN_SMALL, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], &keep[uci], &keep[upi], &bufs[i_big0], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_med0], pf_tab)?);
                    let p64 = push_pipe(pipes, pipe_q4_moe_gate_up_strided(gpu, fmt, PF_MOE_BN_LARGE, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], &keep[uci], &keep[upi], &bufs[i_big0], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_med0], pf_tab)?);
                    let p16 = push_pipe(pipes, pipe_q4_moe_gate_up_strided(gpu, fmt, PF_MOE_BN_TINY, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], &keep[uci], &keep[upi], &bufs[i_pf_cur_f16], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_med0], pf_tab)?);
                    Ok((p16, p32, p64))
                };
                let pool_gu = build_gu(&mut pipes, wg.ci, wg.pi, wu.ci, wu.pi)?;
                let pgu = if wg.exp_c_bytes == 0 {
                    [pool_gu, pool_gu, pool_gu]
                } else {
                    let st0 = build_gu(&mut pipes, wg.stage_ci[0], wg.stage_pi[0], wu.stage_ci[0], wu.stage_pi[0])?;
                    let st1 = if wg.stage_ci[1] == wg.stage_ci[0]
                        && wg.stage_pi[1] == wg.stage_pi[0]
                        && wu.stage_ci[1] == wu.stage_ci[0]
                        && wu.stage_pi[1] == wu.stage_pi[0]
                    {
                        st0
                    } else {
                        build_gu(&mut pipes, wg.stage_ci[1], wg.stage_pi[1], wu.stage_ci[1], wu.stage_pi[1])?
                    };
                    [pool_gu, st0, st1]
                };
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pgu, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: 64, bar: true });
            } else {
                let pg = mk_moe_pipes(&mut pipes, 0, &blk.w_gate_exps, &bufs[i_pf_cur_f16], dummy, &bufs[i_big2])?;
                let pu = mk_moe_pipes(&mut pipes, 1, &blk.w_up_exps, &bufs[i_pf_cur_f16], &bufs[i_big2], &bufs[i_med0])?;
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pg, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: 128, bar: true });
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pu, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: 128, bar: true });
            }
            let pd = mk_moe_pipes(&mut pipes, 2, &blk.w_down_exps, &bufs[i_med0], &bufs[i_exp_rw], &bufs[i_big0])?;
            trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pd, m: e as u32, k: n_ff as u32, k_exp: k_exp as u32, bm: 128, bar: true });

            // Fused MoE gather-sum + shared-expert gate + HC combine (+ next layer Attn HC_NORM_F16 when no PLE intervenes!)
            let fuse_next = il + 1 < blocks.len() && blocks[il + 1].ple.is_none();
            let b_next_norm = if fuse_next { &keep[blocks[il + 1].i_hc_attn_norm] } else { dummy };
            let p_msc = push_pipe(
                &mut pipes,
                pipe_q4_pf_op8(
                    gpu,
                    PF_OP_MOE_SHEXP_COMBINE,
                    &bufs[i_big0],
                    &bufs[i_attn_out],
                    &bufs[i_pf_cur_f32],
                    &keep[blk.i_shexp_gate_w],
                    &bufs[i_pf_inj_inv],
                    &bufs[i_pf_res_hc],
                    b_next_norm,
                    &bufs[i_pf_xn_f16],
                )?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_msc,
                push: q4_op_push(PF_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, hc as u32, inv_off, u32::from(fuse_next), eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
        }

        // Copy last token's trunk res_hc -> i_res_hc_m1 (so M=1 output head runs on last token only!)
        let p_cp_out = push_pipe(
            &mut pipes,
            pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_res_hc], &keep[i_res_hc_m1], dummy, dummy, dummy, dummy)?,
        );
        trunk_steps.push(PfStep::CopyLast { pi: p_cp_out, hc_dim: hc_dim as u32, bar: true });

        // ---- Optional batched CoopMat MTP KV-only catchup schedule ----
        let mtp_steps = if let Some(mw) = mtp_w {
            let mut ms = Vec::new();
            // 1. PF_OP_MTP_PREP_F16: pair pf_tok_emb[t] with (t==0 ? i_mtp_h_in : pf_res_hc[t-1]) -> big1 [4*N, 2*e] f16
            let p_mp = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_MTP_PREP_F16, &bufs[i_pf_tok_emb], &bufs[i_pf_res_hc], &keep[i_mtp_h_in], &keep[mw.i_enorm_hnorm], &bufs[i_big1], dummy)?,
            );
            ms.push(PfStep::Op {
                pi: p_mp,
                push: q4_op_push(PF_OP_MTP_PREP_F16, e as u32, hc as u32, 0, 0, 0, eps, 0.0),
                gx: hc as u32,
                gy_is_n: true,
                bar: true,
            });
            // 2. eh_proj (Q5_K [2048, 4096]) over 4*N tokens -> big0 [N, 4, 2048] f32!
            add_mm(&mut ms, &mut pipes, &mw.w_eh_proj, &bufs[i_big1], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, hc as u32, dummy, dummy, true)?;
            // 3. Copy last token's trunk res_hc -> i_mtp_h_in (for next chunk or draft step 0!)
            let p_cp_h = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_res_hc], &keep[i_mtp_h_in], dummy, dummy, dummy, dummy)?,
            );
            ms.push(PfStep::CopyLast { pi: p_cp_h, hc_dim: hc_dim as u32, bar: false });
            // 4. MTP HC pre-mix (no inject) on big0 -> pf_cur_f16
            append_hc(&mut ms, &mut pipes, &bufs[i_big0], mw.block.i_hc_attn_norm, &mw.block.w_hc_attn_down, &mw.block.w_hc_attn_up, false, false, true)?;
            // 5. MTP QSA K/V/idx_k -> QSA_OP_PREP + IDX_K_POOL
            if let MixerW::Qsa { qsa_idx, w_k, w_v, i_qk_norms, w_idx_k, i_idx_norms, .. } = &mw.block.mixer {
                add_mm(&mut ms, &mut pipes, w_k, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, true)?;
                add_mm(&mut ms, &mut pipes, w_v, &bufs[i_pf_cur_f16], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                add_mm(&mut ms, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, false)?;
                let p_prep = push_pipe(
                    &mut pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
                );
                let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: *qsa_idx, ctx, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: (cfg.idx_top_k / cfg.idx_kpool), f0: eps, f1: cfg.rope_base };
                ms.push(PfStep::Op {
                    pi: p_prep,
                    push: bytemuck::bytes_of(&pc_prep).to_vec(),
                    gx: (nh + nkv) as u32,
                    gy_is_n: true,
                    bar: true,
                });
                let p_idxp = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_op(gpu, PF_OP_IDX_K_POOL, &bufs[i_idx_k], &keep[*i_idx_norms], &keep[i_idx_raw], &keep[i_idx_pool], &bufs[i_pf_frame], dummy)?,
                );
                ms.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 0, bar: false });
                ms.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 1, bar: true });
            }
            Some(ms)
        } else {
            None
        };

        Ok(Self {
            pipes,
            bufs,
            trunk_steps,
            mtp_steps,
            cached_n: 0,
            cached_mtp: false,
            cached_mode: 0,
            cached_sparse_key: 0,
            cached_seg_key: (0, 0, 0, 0),
            allow_sparse,
            cached_cmd: None,
            last_layer_kv_done_idx,
            i_res_hc_m1,
            i_ttab,
            i_pf_res_hc,
            i_pf_tok_emb,
            i_pf_ple_emb,
            i_pf_frame,
            ctx,
            n_cap,
            chunk_override: None,
            big0_bytes,
            n_expert: n_exp as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            n_v_heads: nv as u32,
            n_k_heads: nk as u32,
            conv_dim: conv_dim as u32,
            gdn_state_elems: (gdn_state_elems as u32) | if gdn_f16 { 0x8000_0000 } else { 0 },
            idx_h: idx_h as u32,
            idx_hd: idx_hd as u32,
            top_blk: top_blk as u32,
            rope_dims: cfg.rope_dims,
            rms_eps: eps,
            rope_base: cfg.rope_base,
        })
    }

    pub(crate) fn buf(&self, idx: usize) -> &Buf {
        &self.bufs[idx]
    }

    pub(crate) fn set_chunk_override(&mut self, cap: Option<usize>) {
        self.chunk_override = cap.map(|v| v.max(8));
    }

    pub(crate) fn chunk_cap(&self) -> usize {
        if let Some(ov) = self.chunk_override {
            return ov.min(self.n_cap);
        }
        for var in ["QWEN4_PF_CHUNK", "LUNATIC_PREFILL_CHUNK"] {
            if let Some(ov) = std::env::var(var)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 8)
            {
                return ov.min(self.n_cap);
            }
        }
        self.n_cap
    }

    pub(crate) fn can_skip_last_tail(&self) -> bool {
        self.last_layer_kv_done_idx.is_some()
    }

    pub(crate) fn n_cap(&self) -> usize {
        self.n_cap
    }

    pub(crate) fn seg_table_off(&self) -> usize {
        8 + self.n_cap * 3
    }

    pub(crate) fn sparse_q_sub(&self) -> usize {
        let max_pool_even = ((self.ctx / 4).max(1) as usize).next_multiple_of(2);
        self.big0_bytes / (max_pool_even * 2)
    }

    pub(crate) fn max_union_groups(&self) -> usize {
        self.n_cap.div_ceil(4)
    }

    /// `QsaFaSparse` workgroups along the head axis: one per 8 query heads of each KV head.
    fn sparse_head_groups(&self) -> u32 {
        self.n_kv * (self.n_head / self.n_kv).div_ceil(8)
    }

    pub(crate) fn allow_sparse(&self) -> bool {
        self.allow_sparse
    }

    pub(crate) fn top_blk(&self) -> usize {
        self.top_blk as usize
    }

    pub(crate) fn run_chunk(&mut self, gpu: &Gpu, pos0: usize, n: usize, with_mtp: bool) -> Result<f64> {
        self.run_chunk_mode_stream(gpu, None, None, pos0, n, with_mtp, 0)
    }

    pub(crate) fn run_chunk_stream(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
    ) -> Result<f64> {
        self.run_chunk_mode_stream(gpu, Some(keep), streamer, pos0, n, with_mtp, 0)
    }

    /// Record (with 1-entry cache) and submit a read-only segmented multi-question prefill batch.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn run_chunk_segmented(
        &mut self,
        gpu: &Gpu,
        pos0: usize,
        n: usize,
        n_segs: usize,
        max_seg_len: usize,
        max_seg_pcount: usize,
        max_seg_grp: usize,
    ) -> Result<f64> {
        self.run_chunk_inner(
            gpu,
            None,
            None,
            pos0,
            n,
            false,
            3,
            (n_segs as u32, max_seg_len as u32, max_seg_pcount as u32, max_seg_grp as u32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chunk_segmented_stream(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        n_segs: usize,
        max_seg_len: usize,
        max_seg_pcount: usize,
        max_seg_grp: usize,
    ) -> Result<f64> {
        self.run_chunk_inner(
            gpu,
            Some(keep),
            streamer,
            pos0,
            n,
            false,
            3,
            (n_segs as u32, max_seg_len as u32, max_seg_pcount as u32, max_seg_grp as u32),
        )
    }

    #[allow(dead_code)]
    pub(crate) fn run_chunk_mode(
        &mut self,
        gpu: &Gpu,
        keep_opt: Option<&[Buf]>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
        mode: u8,
    ) -> Result<f64> {
        self.run_chunk_inner(gpu, keep_opt, None, pos0, n, with_mtp, mode, (0, 0, 0, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chunk_mode_stream(
        &mut self,
        gpu: &Gpu,
        keep_opt: Option<&[Buf]>,
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
        mode: u8,
    ) -> Result<f64> {
        self.run_chunk_inner(gpu, keep_opt, streamer, pos0, n, with_mtp, mode, (0, 0, 0, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_inner(
        &mut self,
        gpu: &Gpu,
        keep_opt: Option<&[Buf]>,
        streamer_opt: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
        mode: u8,
        seg_key: (u32, u32, u32, u32),
    ) -> Result<f64> {
        let is_seg = seg_key.0 > 0;
        let do_mtp = !is_seg && with_mtp && self.mtp_steps.is_some();
        let eff_mode = if is_seg {
            3
        } else if mode == 1 && !do_mtp && self.last_layer_kv_done_idx.is_some() {
            1
        } else if mode == 2 && keep_opt.is_some() {
            2
        } else {
            0
        };
        let eff_log_span = if is_seg { seg_key.1 as usize } else { n };
        let use_sparse = self.allow_sparse && (pos0 + eff_log_span) > (self.top_blk as usize * 4 + 2);
        let max_valid_pool = ((pos0 + eff_log_span) / 4) as u32;
        let sparse_key = if use_sparse { max_valid_pool.div_ceil(32) } else { 0 };

        if let Some(streamer) = streamer_opt {
            let keep = keep_opt.expect("streaming prefill requires keep slice");
            let (n_segs, max_seg_len, max_seg_pcount, max_seg_grp) = seg_key;
            let n32 = n as u32;
            let moe_bn = moe_bn_for(n);
            let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
            let hc_sk = if n <= 512 { PF_SPLIT_K } else { 1u32 };
            let max_pool = self.ctx / 4;
            let q_sub_raw = (self.big0_bytes / (max_pool as usize * 2)).min(n).max(32);
            let q_sub = ((q_sub_raw / 32).max(1) * 32).min(n) as u32;
            let n_qblks = n32.div_ceil(32);
            let idx_sc = 1.0 / (self.idx_hd as f32).sqrt();

            let trunk_slice = match eff_mode {
                1 => &self.trunk_steps[..self.last_layer_kv_done_idx.unwrap()],
                2 | 3 => &self.trunk_steps[..self.trunk_steps.len() - 1],
                _ => &self.trunk_steps[..],
            };
            let mut stream_steps: Vec<&PfStep> = trunk_slice.iter().collect();
            if do_mtp && eff_mode == 0 {
                if let Some(ms) = &self.mtp_steps {
                    stream_steps.extend(ms.iter());
                }
            }

            let mut total_secs = 0.0f64;
            let mut cur_pushes: Vec<Vec<u8>> = Vec::with_capacity(64);
            let mut cur_meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(64);

            let flush_segment = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>| -> Result<f64> {
                if meta.is_empty() {
                    return Ok(0.0);
                }
                let items: Vec<Item> = meta
                    .iter()
                    .zip(pushes.iter())
                    .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                    .collect();
                // SAFETY: retire before releasing any graph resources.
                let dt = gpu.wait_cmd(unsafe { gpu.run_items_async(&items)? })?;
                pushes.clear();
                meta.clear();
                Ok(dt)
            };

            let mut idx = 0usize;
            while idx < stream_steps.len() {
                match stream_steps[idx] {
                    PfStep::Moe { layer_idx, .. } => {
                        let cur_il = *layer_idx;
                        let mut end = idx + 1;
                        while end < stream_steps.len() {
                            if matches!(stream_steps[end], PfStep::Moe { layer_idx: l2, .. } if *l2 == cur_il) {
                                end += 1;
                            } else {
                                break;
                            }
                        }
                        total_secs += flush_segment(&mut cur_pushes, &mut cur_meta)?;
                        let moe_slice = &stream_steps[idx..end];
                        total_secs += streamer.run_prefill_layer_pipelined(
                            gpu,
                            keep,
                            &self.bufs[self.i_ttab],
                            cur_il,
                            n,
                            |g, src, n_active_tiles| {
                                let src_idx = match src {
                                    PrefillMoeSource::SlotPool => 0,
                                    PrefillMoeSource::Stage(0) => 1,
                                    PrefillMoeSource::Stage(_) => 2,
                                };
                                let mut moe_pushes: Vec<Vec<u8>> = Vec::with_capacity(moe_slice.len());
                                let mut moe_meta: Vec<(usize, u32, u32, bool)> = Vec::with_capacity(moe_slice.len());
                                for mst in moe_slice {
                                    if let PfStep::Moe { pipes_by_src, m, k, k_exp, bm, bar, .. } = *mst {
                                        let (pi16, pi32, pi64) = pipes_by_src[src_idx];
                                        let pi = if use_bn64 { pi64 } else if use_bn16 { pi16 } else { pi32 };
                                        let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                                        moe_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                                        moe_meta.push((pi, m.div_ceil(*bm), n_active_tiles.max(1), *bar));
                                    }
                                }
                                let items: Vec<Item> = moe_meta
                                    .iter()
                                    .zip(moe_pushes.iter())
                                    .map(|(&(pi, gx, gy, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, 1, bar))
                                    .collect();
                                // SAFETY: the streamer retires this ticket before returning or reusing its stage.
                                unsafe { g.run_items_async(&items) }
                            },
                        )?;
                        idx = end;
                        continue;
                    }
                    st => match st {
                        PfStep::Moe { .. } => unreachable!(),
                        PfStep::Mm { pi, pi_lg, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                        let n_eff = n32 * *n_mult;
                        let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
                        let use_lg = n > 512;
                        let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                        let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                    }
                    PfStep::Gdn { pi, gdn_idx, bar } => {
                        let pc = PcQ4GdnChunk {
                            block: *gdn_idx,
                            n_v_heads: self.n_v_heads,
                            n_k_heads: self.n_k_heads,
                            conv_dim: self.conv_dim,
                            snap_stride: self.gdn_state_elems,
                            n_tokens: if is_seg { 0 } else { n32 },
                        };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((*pi, self.n_v_heads, kernels::Q4_GDN_CHUNK_GY, if is_seg { n_segs } else { 1 }, *bar));
                    }
                    PfStep::QsaFa { pi_dense, pi_sparse, pi_iq_mm, pi_iq_mm_lg, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                        if !use_sparse {
                            let pc = PcQ4QsaFa {
                                layer: *qsa_idx,
                                ctx: self.ctx,
                                n_head: self.n_head,
                                n_kv: self.n_kv,
                                n_tokens: if is_seg { 0 } else { n32 },
                                scale: 1.0 / (self.hd as f32).sqrt(),
                                mask_stride: 0,
                                tmask_stride: 0,
                            };
                            let gx = if is_seg { max_seg_len.div_ceil(32) } else { n_qblks };
                            let gz = if is_seg { n_segs } else { 1 };
                            cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            cur_meta.push((*pi_dense, gx, self.n_head, gz, *bar));
                        } else {
                            let (p_iq, bm_iq, bn_iq) = if n > 512 { (*pi_iq_mm_lg, 64u32, 128u32) } else { (*pi_iq_mm, 64u32, 64u32) };
                            let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                            cur_pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                            cur_meta.push((p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, *bar));
                            cur_pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                            cur_meta.push((*pi_iq_prep, self.idx_h, n32, 1, true));
                            if is_seg {
                                let sub_pool = ((pos0 as u32 + max_seg_len) / 4).min(max_pool);
                                let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                cur_meta.push((*pi_idx_sc, max_seg_len.div_ceil(32), sub_pool.div_ceil(32).max(1), n_segs, true));
                                cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                cur_meta.push((*pi_idx_top, max_seg_len, 1, n_segs, true));
                                let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                cur_meta.push((*pi_idx_union, max_seg_grp, 1, n_segs, true));
                                let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: 0, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                                cur_pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                cur_meta.push((*pi_sparse, max_seg_grp, self.sparse_head_groups(), n_segs, true));
                            } else {
                                let mut q_off = 0u32;
                                while q_off < n32 {
                                    let q_cnt = q_sub.min(n32 - q_off);
                                    let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                                    let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                                    cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    cur_meta.push((*pi_idx_sc, q_cnt.div_ceil(32), sub_pool.div_ceil(32).max(1), 1, true));
                                    cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    cur_meta.push((*pi_idx_top, q_cnt, 1, 1, true));
                                    q_off += q_cnt;
                                }
                                let n_grp = n32.div_ceil(4);
                                let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                cur_meta.push((*pi_idx_union, n_grp, 1, 1, true));
                                let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                                cur_pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                cur_meta.push((*pi_sparse, n_grp, self.sparse_head_groups(), 1, true));
                            }
                        }
                    }
                    PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                        cur_pushes.push(push.clone());
                        let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                        cur_meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                    }
                    PfStep::HcLo { pi, lr, stride, hc, inv_hc, bar } => {
                        cur_pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                        cur_meta.push((*pi, 1, n32, 1, *bar));
                    }
                    PfStep::MoeSort { pi, k_exp, n_exp, inv_off, bar } => {
                        cur_pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, moe_bn, *inv_off, 0, 0.0, 0.0));
                        cur_meta.push((*pi, 1, 1, 1, *bar));
                    }
                    PfStep::MoeGatherX { pi, k_exp, k, bar } => {
                        if !use_bn16 {
                            let c4 = k / 8;
                            cur_pushes.push(q4_op_push(PF_OP_MOE_GATHER_X_F16, n32 * *k_exp, *k_exp, c4, 0, 0, 0.0, 0.0));
                            cur_meta.push((*pi, c4.div_ceil(256), n32 * *k_exp + 64, 1, *bar));
                        }
                    }
                    PfStep::IdxPool { pi, layer, pass, bar } => {
                        if is_seg {
                            if use_sparse && *pass == 1 && max_seg_pcount > 0 {
                                cur_pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                                cur_meta.push((*pi, max_seg_pcount, 1, n_segs, *bar));
                            }
                        } else {
                            cur_pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                            let gx = if *pass == 0 { n32 } else { n32.div_ceil(4) + 1 };
                            cur_meta.push((*pi, gx, 1, 1, *bar));
                        }
                    }
                    PfStep::F32ToF16 { pi, k, bar } => {
                        let pairs = (n32 * *k) / 2;
                        cur_pushes.push(q4_op_push(PF_OP_F32_TO_F16, pairs, 0, 0, 0, 0, 0.0, 0.0));
                        cur_meta.push((*pi, pairs.div_ceil(256), 1, 1, *bar));
                    }
                    PfStep::CopyLast { pi, hc_dim, bar } => {
                        cur_pushes.push(q4_op_push(PF_OP_COPY_LAST_RES, *hc_dim, n32 - 1, 0, 0, 0, 0.0, 0.0));
                        cur_meta.push((*pi, hc_dim.div_ceil(256), 1, 1, *bar));
                    }
                    },
                }
                idx += 1;
            }
            let mut tail_items: Vec<Item> = cur_meta
                .iter()
                .zip(cur_pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            if eff_mode == 2 {
                let copy_bytes = match self.trunk_steps.last() {
                    Some(PfStep::CopyLast { hc_dim, .. }) => (n as u64) * (*hc_dim as u64) * 4,
                    _ => 0,
                };
                if copy_bytes > 0 {
                    tail_items.push(Item::Copy(&self.bufs[self.i_pf_res_hc], 0, &keep[self.i_res_hc_m1], 0, copy_bytes));
                }
            }
            if !tail_items.is_empty() {
                total_secs += gpu.wait_cmd(unsafe { gpu.run_items_async(&tail_items)? })?;
            }
            streamer.drain_stage_inflight()?;
            return Ok(total_secs);
        }

        if self.cached_cmd.is_none()
            || self.cached_n != n
            || self.cached_mtp != do_mtp
            || self.cached_mode != eff_mode
            || self.cached_sparse_key != sparse_key
            || self.cached_seg_key != seg_key
        {
            let (n_segs, max_seg_len, max_seg_pcount, max_seg_grp) = seg_key;
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.trunk_steps.len() + 96);
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(self.trunk_steps.len() + 96);
            let n32 = n as u32;
            let moe_bn = moe_bn_for(n);
            let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
            let hc_sk = if n <= 512 { PF_SPLIT_K } else { 1u32 };
            let max_pool = self.ctx / 4;
            let q_sub_raw = (self.big0_bytes / (max_pool as usize * 2)).min(n).max(32);
            let q_sub = ((q_sub_raw / 32).max(1) * 32).min(n) as u32;
            let n_qblks = n32.div_ceil(32);
            let idx_sc = 1.0 / (self.idx_hd as f32).sqrt();
            let push_list = |list: &[PfStep], pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>| {
                for st in list {
                    match st {
                        PfStep::Mm { pi, pi_lg, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                            let n_eff = n32 * *n_mult;
                            let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
                            let use_lg = n > 512;
                            let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                            let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                        }
                        PfStep::Moe { pipes_by_src, m, k, k_exp, bm, bar, .. } => {
                            let (pi16, pi32, pi64) = pipes_by_src[0];
                            let pi = if use_bn64 { pi64 } else if use_bn16 { pi16 } else { pi32 };
                            let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                            let max_tiles = (self.n_expert + (n32 * *k_exp) / moe_bn + 1).min(n32 * *k_exp);
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((pi, m.div_ceil(*bm), max_tiles, 1, *bar));
                        }
                        PfStep::Gdn { pi, gdn_idx, bar } => {
                            let pc = PcQ4GdnChunk {
                                block: *gdn_idx,
                                n_v_heads: self.n_v_heads,
                                n_k_heads: self.n_k_heads,
                                conv_dim: self.conv_dim,
                                snap_stride: self.gdn_state_elems,
                                n_tokens: if is_seg { 0 } else { n32 },
                            };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((*pi, self.n_v_heads, kernels::Q4_GDN_CHUNK_GY, if is_seg { n_segs } else { 1 }, *bar));
                        }
                        PfStep::QsaFa { pi_dense, pi_sparse, pi_iq_mm, pi_iq_mm_lg, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                            if !use_sparse {
                                let pc = PcQ4QsaFa {
                                    layer: *qsa_idx,
                                    ctx: self.ctx,
                                    n_head: self.n_head,
                                    n_kv: self.n_kv,
                                    n_tokens: if is_seg { 0 } else { n32 },
                                    scale: 1.0 / (self.hd as f32).sqrt(),
                                    mask_stride: 0,
                                    tmask_stride: 0,
                                };
                                let gx = if is_seg { max_seg_len.div_ceil(32) } else { n_qblks };
                                let gz = if is_seg { n_segs } else { 1 };
                                pushes.push(bytemuck::bytes_of(&pc).to_vec());
                                meta.push((*pi_dense, gx, self.n_head, gz, *bar));
                            } else {
                                let (p_iq, bm_iq, bn_iq) = if n > 512 { (*pi_iq_mm_lg, 64u32, 128u32) } else { (*pi_iq_mm, 64u32, 64u32) };
                                let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                                pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                                meta.push((p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, *bar));

                                pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                                meta.push((*pi_iq_prep, self.idx_h, n32, 1, true));

                                if is_seg {
                                    let sub_pool = ((pos0 as u32 + max_seg_len) / 4).min(max_pool);
                                    let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                    pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    meta.push((*pi_idx_sc, max_seg_len.div_ceil(32), sub_pool.div_ceil(32).max(1), n_segs, true));
                                    pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    meta.push((*pi_idx_top, max_seg_len, 1, n_segs, true));

                                    let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                    pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                    meta.push((*pi_idx_union, max_seg_grp, 1, n_segs, true));

                                    let pc_sp = PcQ4QsaFaSparse {
                                        layer: *qsa_idx,
                                        ctx: self.ctx,
                                        n_head: self.n_head,
                                        n_kv: self.n_kv,
                                        n_tokens: 0,
                                        top_blk: self.top_blk,
                                        scale: 1.0 / (self.hd as f32).sqrt(),
                                    };
                                    pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                    meta.push((*pi_sparse, max_seg_grp, self.sparse_head_groups(), n_segs, true));
                                } else {
                                    let mut q_off = 0u32;
                                    while q_off < n32 {
                                        let q_cnt = q_sub.min(n32 - q_off);
                                        let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                                        let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                                        pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                        meta.push((*pi_idx_sc, q_cnt.div_ceil(32), sub_pool.div_ceil(32).max(1), 1, true));
                                        pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                        meta.push((*pi_idx_top, q_cnt, 1, 1, true));
                                        q_off += q_cnt;
                                    }

                                    // 4-Query SLM Hash Union: merges sel[4*g..4*g+4] -> i_big0 [ceil(N/4), 2049 u32]!
                                    let n_grp = n32.div_ceil(4);
                                    let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                    pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                    meta.push((*pi_idx_union, n_grp, 1, 1, true));

                                    // 4-Query Union (32 Q-rows!) Gather Sparse XMX FlashAttention-2!
                                    let pc_sp = PcQ4QsaFaSparse {
                                        layer: *qsa_idx,
                                        ctx: self.ctx,
                                        n_head: self.n_head,
                                        n_kv: self.n_kv,
                                        n_tokens: n32,
                                        top_blk: self.top_blk,
                                        scale: 1.0 / (self.hd as f32).sqrt(),
                                    };
                                    pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                    meta.push((*pi_sparse, n_grp, self.sparse_head_groups(), 1, true));
                                }
                            }
                        }
                        PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                            pushes.push(push.clone());
                            let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                            meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                        }
                        PfStep::HcLo { pi, lr, stride, hc, inv_hc, bar } => {
                            pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                            meta.push((*pi, 1, n32, 1, *bar));
                        }
                        PfStep::MoeSort { pi, k_exp, n_exp, inv_off, bar } => {
                            pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, moe_bn, *inv_off, 0, 0.0, 0.0));
                            meta.push((*pi, 1, 1, 1, *bar));
                        }
                        PfStep::MoeGatherX { pi, k_exp, k, bar } => {
                            if !use_bn16 {
                                let c4 = k / 8;
                                pushes.push(q4_op_push(PF_OP_MOE_GATHER_X_F16, n32 * *k_exp, *k_exp, c4, 0, 0, 0.0, 0.0));
                                meta.push((*pi, c4.div_ceil(256), n32 * *k_exp + 64, 1, *bar));
                            }
                        }
                        PfStep::IdxPool { pi, layer, pass, bar } => {
                            if is_seg {
                                // Segmented batch only populates sparse pooled blocks (no i_idx_raw writes!).
                                if use_sparse && *pass == 1 && max_seg_pcount > 0 {
                                    pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                                    meta.push((*pi, max_seg_pcount, 1, n_segs, *bar));
                                }
                            } else {
                                pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                                let gx = if *pass == 0 { n32 } else { n32.div_ceil(4) + 1 };
                                meta.push((*pi, gx, 1, 1, *bar));
                            }
                        }
                        PfStep::F32ToF16 { pi, k, bar } => {
                            let pairs = (n32 * *k) / 2;
                            pushes.push(q4_op_push(PF_OP_F32_TO_F16, pairs, 0, 0, 0, 0, 0.0, 0.0));
                            meta.push((*pi, pairs.div_ceil(256), 1, 1, *bar));
                        }
                        PfStep::CopyLast { pi, hc_dim, bar } => {
                            pushes.push(q4_op_push(PF_OP_COPY_LAST_RES, *hc_dim, n32 - 1, 0, 0, 0, 0.0, 0.0));
                            meta.push((*pi, hc_dim.div_ceil(256), 1, 1, *bar));
                        }
                    }
                }
            };
            let trunk_slice = match eff_mode {
                1 => &self.trunk_steps[..self.last_layer_kv_done_idx.unwrap()],
                2 | 3 => &self.trunk_steps[..self.trunk_steps.len() - 1], // omit CopyLast; append full n-row Copy (mode 2) or read i_pf_res_hc directly (mode 3)!
                _ => &self.trunk_steps[..],
            };
            push_list(trunk_slice, &mut pushes, &mut meta);
            if do_mtp && eff_mode == 0 {
                if let Some(ref ms) = self.mtp_steps {
                    push_list(ms, &mut pushes, &mut meta);
                }
            }
            let mut items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            if eff_mode == 2 {
                if let Some(keep) = keep_opt {
                    let hc_dim_bytes = (n * 4 * 4 * (self.conv_dim as usize).max(1)) as u64;
                    let _ = hc_dim_bytes;
                    let copy_bytes = match self.trunk_steps.last() {
                        Some(PfStep::CopyLast { hc_dim, .. }) => (n as u64) * (*hc_dim as u64) * 4,
                        _ => 0,
                    };
                    if copy_bytes > 0 {
                        items.push(Item::Copy(&self.bufs[self.i_pf_res_hc], 0, &keep[self.i_res_hc_m1], 0, copy_bytes));
                    }
                }
            }
            self.cached_cmd = Some(gpu.record_items(&items)?);
            self.cached_n = n;
            self.cached_mtp = do_mtp;
            self.cached_mode = eff_mode;
            self.cached_sparse_key = sparse_key;
            self.cached_seg_key = seg_key;
        }
        gpu.submit_recorded(self.cached_cmd.as_ref().unwrap())
    }

    /// Profile per-category isolated GPU timings on `n` tokens starting at `pos0`.
    pub(crate) fn profile_categories_at(&mut self, gpu: &Gpu, pos0: usize, n: usize) -> Result<()> {
        let _ = self.run_chunk(gpu, pos0, n, false)?;
        let base = self.run_chunk(gpu, pos0, n, false)?;
        let n32 = n as u32;
        let moe_bn = moe_bn_for(n);
        let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
        let hc_sk = if n <= 512 { PF_SPLIT_K } else { 1u32 };
        let use_sparse = self.allow_sparse && (pos0 + n) > (self.top_blk as usize * 4 + 2);
        let max_pool = self.ctx / 4;
        let q_sub_raw = (self.big0_bytes / (max_pool as usize * 2)).min(n).max(32);
        let q_sub = ((q_sub_raw / 32).max(1) * 32).min(n) as u32;
        let idx_sc = 1.0 / (self.idx_hd as f32).sqrt();
        let mut pushes: Vec<Vec<u8>> = Vec::new();
        let mut tagged: Vec<(&'static str, usize, u32, u32, u32, bool)> = Vec::new();
        for st in &self.trunk_steps {
            match st {
                PfStep::Mm { pi, pi_lg, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                    let n_eff = n32 * *n_mult;
                    let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
                    let use_lg = n > 512;
                    let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                    let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let tag = if *hc > 1 {
                        "mm_hc_up_fused"
                    } else if *adaptive_sk {
                        "mm_hc_down"
                    } else if *m == 12288 {
                        "mm_qkv_gate_q5k"
                    } else if *m == 8192 && *k == 2048 {
                        "mm_attn_q_ple"
                    } else if *m == 2048 && *k == 4096 {
                        "mm_out_q8"
                    } else {
                        "mm_small"
                    };
                    tagged.push((tag, p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                }
                PfStep::Moe { pipes_by_src, m, k, k_exp, bm, bar, .. } => {
                    let (pi16, pi32, pi64) = pipes_by_src[0];
                    let pi = if use_bn64 { pi64 } else if use_bn16 { pi16 } else { pi32 };
                    let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                    let max_tiles = (self.n_expert + (n32 * *k_exp) / moe_bn + 1).min(n32 * *k_exp);
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let tag = if *m < *k { "moe_gate_up" } else { "moe_down" };
                    tagged.push((tag, pi, m.div_ceil(*bm), max_tiles, 1, *bar));
                }
                PfStep::Gdn { pi, gdn_idx, bar } => {
                    let pc = PcQ4GdnChunk { block: *gdn_idx, n_v_heads: self.n_v_heads, n_k_heads: self.n_k_heads, conv_dim: self.conv_dim, snap_stride: self.gdn_state_elems, n_tokens: n32 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    tagged.push(("gdn_chunk_cm", *pi, self.n_v_heads, kernels::Q4_GDN_CHUNK_GY, 1, *bar));
                }
                PfStep::QsaFa { pi_dense, pi_sparse, pi_iq_mm, pi_iq_mm_lg, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                    if !use_sparse {
                        let pc = PcQ4QsaFa { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, scale: 1.0 / (self.hd as f32).sqrt(), mask_stride: 0, tmask_stride: 0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        tagged.push(("qsa_fa2_cm", *pi_dense, n32.div_ceil(32), self.n_head, 1, *bar));
                    } else {
                        let (p_iq, bm_iq, bn_iq) = if n > 512 { (*pi_iq_mm_lg, 64u32, 128u32) } else { (*pi_iq_mm, 64u32, 64u32) };
                        let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                        pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                        tagged.push(("qsa_idx_q_mm", p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, false));
                        pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                        tagged.push(("qsa_idx_q_prep", *pi_iq_prep, self.idx_h, n32, 1, true));
                        let mut q_off = 0u32;
                        while q_off < n32 {
                            let q_cnt = q_sub.min(n32 - q_off);
                            let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                            let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                            pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                            tagged.push(("qsa_idx_score", *pi_idx_sc, q_cnt.div_ceil(32), sub_pool.div_ceil(32).max(1), 1, true));
                            pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                            tagged.push(("qsa_idx_topk", *pi_idx_top, q_cnt, 1, 1, true));
                            q_off += q_cnt;
                        }
                        let n_grp = n32.div_ceil(4);
                        let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                        pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                        tagged.push(("qsa_idx_union", *pi_idx_union, n_grp, 1, 1, true));
                        let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                        pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                        tagged.push(("qsa_fa_sparse", *pi_sparse, n_grp, self.sparse_head_groups(), 1, true));
                    }
                }
                PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                    pushes.push(push.clone());
                    let tag = if push.len() == 40 {
                        "qsa_prep"
                    } else {
                        let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                        match op {
                            PF_OP_HC_NORM_F16 | PF_OP_HC_COMBINE_NORM_F16 => "hc_ops",
                            PF_OP_GDN_CONV_SILU | Q4_OP_GDN_QK_NORM_GB | PF_OP_GDN_NORM_GATE_F16 => "gdn_ops",
                            PF_OP_MOE_SHEXP_COMBINE => "moe_combine",
                            _ => "other_ops",
                        }
                    };
                    tagged.push((tag, *pi, *gx, if *gy_is_n { n32 } else { 1 }, 1, *bar));
                }
                PfStep::HcLo { pi, lr, stride, hc, inv_hc, bar } => {
                    pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                    tagged.push(("hc_ops", *pi, 1, n32, 1, *bar));
                }
                PfStep::MoeSort { pi, k_exp, n_exp, inv_off, bar } => {
                    pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, moe_bn, *inv_off, 0, 0.0, 0.0));
                    tagged.push(("moe_sort", *pi, 1, 1, 1, *bar));
                }
                PfStep::MoeGatherX { pi, k_exp, k, bar } => {
                    if !use_bn16 {
                        let c4 = k / 8;
                        pushes.push(q4_op_push(PF_OP_MOE_GATHER_X_F16, n32 * *k_exp, *k_exp, c4, 0, 0, 0.0, 0.0));
                        tagged.push(("moe_gather_x", *pi, c4.div_ceil(256), n32 * *k_exp + 64, 1, *bar));
                    }
                }
                PfStep::IdxPool { pi, layer, pass, bar } => {
                    pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                    let gx = if *pass == 0 { n32 } else { n32.div_ceil(4) + 1 };
                    tagged.push(("qsa_idx_pool", *pi, gx, 1, 1, *bar));
                }
                PfStep::F32ToF16 { pi, k, bar } => {
                    let pairs = (n32 * *k) / 2;
                    pushes.push(q4_op_push(PF_OP_F32_TO_F16, pairs, 0, 0, 0, 0, 0.0, 0.0));
                    tagged.push(("other_ops", *pi, pairs.div_ceil(256), 1, 1, *bar));
                }
                PfStep::CopyLast { pi, hc_dim, bar } => {
                    pushes.push(q4_op_push(PF_OP_COPY_LAST_RES, *hc_dim, n32 - 1, 0, 0, 0, 0.0, 0.0));
                    tagged.push(("other_ops", *pi, hc_dim.div_ceil(256), 1, 1, *bar));
                }
            }
        }
        let mut cats: std::collections::BTreeMap<&'static str, Vec<usize>> = Default::default();
        for (idx, &(tag, ..)) in tagged.iter().enumerate() {
            cats.entry(tag).or_default().push(idx);
        }
        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, idxs) in &cats {
            let items: Vec<Item> = idxs
                .iter()
                .map(|&i| {
                    let (_, pi, gx, gy, gz, bar) = tagged[i];
                    Item::Dispatch3(&self.pipes[pi], &pushes[i], gx, gy, gz, bar)
                })
                .collect();
            let rec = gpu.record_items(&items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..3 { sum += gpu.submit_recorded(&rec)?; }
            rows.push((sum / 3.0 * 1000.0, idxs.len(), *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!(
            "=== Qwen4 Prefill per-category GPU time (pp{n}: full={:.2} ms [{:.1} t/s], sum={:.2} ms) ===",
            base * 1000.0,
            n as f64 / base,
            sum_ms
        );
        for (ms, cnt, name) in rows {
            println!("  {:16}: {:6.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", name, ms, 100.0 * ms / sum_ms, cnt, ms * 1000.0 / cnt as f64);
        }
        Ok(())
    }
}

fn pipes_ref(p: &mut Vec<Pipe>) -> &mut Vec<Pipe> { p }

#[cfg(test)]
mod moe_bn_tests {
    use super::*;

    #[test]
    fn default_moe_tile_width_follows_chunk_size() {
        if std::env::var("QWEN4_MOE_BN").is_ok() {
            return; // an explicit override is in force
        }
        // BN=32 for chunks <= 768, BN=64 (`USE_SG1_MPP` 2x weight reuse on Metal) above it.
        // `QWEN4_MOE_BN=16` still selects BN=16 on macOS.
        assert_eq!(moe_bn_for(64), PF_MOE_BN_SMALL);
        assert_eq!(moe_bn_for(768), PF_MOE_BN_SMALL);
        assert_eq!(moe_bn_for(769), PF_MOE_BN_LARGE);
        assert_eq!(moe_bn_for(2048), PF_MOE_BN_LARGE);
        assert_eq!(moe_bn_for(4096), PF_MOE_BN_LARGE);
    }

    #[test]
    fn idx_raw_ring_guard_prevents_unaligned_4096_wrap_and_realigns() {
        assert_eq!(safe_idx_ring_chunk(0, 2048), 2048);
        assert_eq!(safe_idx_ring_chunk(33_001, 2048), 2048);
        assert_eq!(safe_idx_ring_chunk(0, 4096), 4096);
        for rem_mod in 1..=3 {
            let pos0 = 33_000 + rem_mod;
            let c0 = safe_idx_ring_chunk(pos0, 4096);
            assert_eq!(c0, 4096 - rem_mod);
            assert_eq!((pos0 + c0) & 3, 0, "chunk 0 must realign subsequent chunks to 4-token boundary");
            assert_eq!(safe_idx_ring_chunk(pos0 + c0, 4096), 4096);
        }
    }
}
