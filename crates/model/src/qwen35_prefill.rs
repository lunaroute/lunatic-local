//! Batched XMX / Wave32 cooperative matrix prefill for Qwen 3.5, 3.6 & 3.8
//! (`qwen35` dense and `qwen35moe` MoE) on Vulkan (`PF_CHUNK <= 2048`).
//!
//! Uses Xe2/Xe3 8x16x16 XMX or RDNA 16x16x16 WMMA for dense projections (`qwen4_mm.comp`); on
//! Intel Xe dense weights in Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS run the int8 8x16x32 XMX `gemm_kq_xmx`
//! (`gemm_kq_q6k_xmx`) with per-32-block Q8 activations (`LUNATIC_DENSE_Q8=0` opts out),
//! chunkwise parallel Gated DeltaNet (`qwen4_gdn_chunk.comp`), causal FlashAttention-2
//! (`qwen4_qsa_fa.comp`, dense `SPARSE=0`, F16 or Q8_0 KV), and grouped MoE (`qwen4_moe_mm.comp`),
//! with a zero-VRAM `gemv.comp` (`gl_WorkGroupID.y = n`) fallback for rare Unsloth Dynamic
//! quantizations (`IQ3_S`, `IQ3_XXS`, `IQ2_*`, `Q3_K`, `Q2_K`, `IQ4_NL`).

use anyhow::Result;
use kernels::inkling::{pipe_gemm_kq, pipe_gemm_kq_xmx_t128, PcGemm};
use kernels::qwen4::*;
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe};

use crate::moe_stream::{ModelMoeStreamer, PrefillMoeSource};
use crate::qwen35::{Qwen35Config, Qwen35Ffn};
use crate::qwen35_gpu::{DenseW, ExpsW, Q35BlockW, Q35FfnW, Q35MixerW, Q35MtpW};

const PF_MOE_BN_TINY: u32 = 16;
const PF_MOE_BN_SMALL: u32 = 32;
const PF_MOE_BN_LARGE: u32 = 64;
pub(crate) const PF_MAX_SEGS: usize = 256;

fn mm_fmt(c: Canonical) -> Option<u32> {
    Some(canonical_mm_fmt(c))
}

/// Quantizations the Intel Xe int8 XMX prefill GEMM (`gemm_kq_xmx` / `gemm_kq_q6k_xmx`) accepts.
fn q8_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Q8 | Canonical::Iq4Xs)
}

fn moe_fmt(c: Canonical) -> Result<u32> {
    Ok(canonical_moe_fmt(c))
}

fn alloc_bytes(bufs: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4).next_multiple_of(4))?;
    bufs.push(b);
    Ok(bufs.len() - 1)
}

fn alloc_f32(bufs: &mut Vec<Buf>, gpu: &Gpu, elems: usize) -> Result<usize> {
    alloc_bytes(bufs, gpu, (elems.max(1) * 4) as u64)
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

enum PfStep {
    Mm {
        pi_sm: usize,
        pi_lg: usize,
        pi_wide: Option<usize>,
        m: u32,
        k: u32,
        bm_sm: u32,
        bn_sm: u32,
        bm_lg: u32,
        bn_lg: u32,
        bar: bool,
    },
    /// Intel Xe int8 XMX dense GEMM (`gemm_kq_xmx` / `gemm_kq_q6k_xmx`): Q8 activations,
    /// F32 `[n][m]` output, `t64` / `t128` token tile and token-tile-major grid above 64 tokens.
    MmI8 {
        pi64: usize,
        pi128: usize,
        m: u32,
        k: u32,
        bar: bool,
    },
    /// Exotic UD quant fallback via batched `gemv.comp` (gy = n tokens, 0 extra VRAM!)
    GemvFallback {
        pi: usize,
        push: Vec<u8>,
        gx: u32,
        bar: bool,
    },
    Op {
        pi: usize,
        push: Vec<u8>,
        gx: u32,
        gy_is_n: bool,
        bar: bool,
    },
    OpScaled {
        pi: usize,
        push: Vec<u8>,
        gx: u32,
        n_mult: u32,
        bar: bool,
    },
    PairsOp {
        pi: usize,
        per_tok_pairs: u32,
        unpack_f16: u32,
        bar: bool,
    },
    Gdn {
        pi: usize,
        gdn_idx: u32,
        bar: bool,
    },
    Fa {
        pi: usize,
        nax_pi: Option<usize>,
        attn_idx: u32,
        bar: bool,
    },
    MoeSort {
        pi: usize,
        k_exp: u32,
        n_exp: u32,
        inv_off: u32,
        bar: bool,
    },
    MoeMm {
        layer_idx: usize,
        pipes_by_src: [(usize, usize, usize); 3],
        m: u32,
        k: u32,
        k_exp: u32,
        bar: bool,
    },
    CopyLast {
        pi: usize,
        dim: u32,
        bar: bool,
    },
}

#[derive(Clone, Copy, PartialEq)]
struct GraphKey {
    rows: usize,
    with_mtp: bool,
    replay: bool,
    batch: usize,
}

pub(crate) struct Qwen35Prefill {
    // Position, M-RoPE and live state slot come from the mutable frame, not
    // push constants. Keep one common graph per workload, bounded per engine.
    graphs: std::cell::RefCell<[Option<(GraphKey, vk::RecordedChain)>; 3]>,
    cfg: Qwen35Config,
    ctx: u32,
    n_cap: usize,
    chunk_override: Option<usize>,
    gdn_snap_stride: u32,
    large_tile_threshold: usize,
    layer_inputs: Vec<usize>,
    // Convolution, decay/beta and GDN pipeline indices in execution order.
    recurrent_ops: Vec<[usize; 3]>,
    replay_inputs: Option<usize>,
    tap_rows: Option<(usize, u64)>,
    kv: (usize, u64),
    i_big0: usize,
    i_ba: usize,
    i_ttab: usize,
    bufs: Vec<Buf>,
    pipes: Vec<Pipe>,
    trunk_steps: Vec<PfStep>,
    mtp_steps: Vec<PfStep>,
    /// Intel Xe: dense `qwen4_mm` prefill GEMMs dispatch with the token tiles fastest (SWAP_GRID,
    /// grid `(token tiles, row tiles)`) so one weight block stays in L2 across its N tiles.
    swap_mm: bool,
    pub i_pf_frame: usize,
    pub i_pf_h: usize,
    pub i_pf_tok_emb: usize,
}

impl Qwen35Prefill {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Qwen35Config,
        gpu: &Gpu,
        keep: &[Buf],
        blocks: &[Q35BlockW],
        mtp: Option<&Q35MtpW>,
        i_output_norm: usize,
        i_dummy: usize,
        i_tab: usize,
        i_gdn_state: usize,
        i_gdn_conv: usize,
        i_kv_cache: usize,
        i_dec_h: usize,
        i_dec_h_norm: usize,
        i_mtp_h_in: usize,
        gdn_snap_stride: u32,
        gdn_conv_elems: usize,
        ctx: u32,
        kv_q8: bool,
        n_cap: usize,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hd = cfg.head_dim as usize;
        let ds = cfg.d_state as usize;
        let nv = cfg.dt_rank as usize;
        let nk = cfg.n_group as usize;
        let conv_dim = cfg.conv_dim() as usize;
        let val_dim = cfg.val_dim() as usize;
        let eps = cfg.rms_eps;

        let (is_moe, n_ff_dense, n_exp, k_exp, n_ff_exp, n_ff_sh, fused_gu) = match cfg.ffn {
            Qwen35Ffn::Dense { n_ff } => (false, n_ff as usize, 1usize, 1usize, 0usize, 0usize, false),
            Qwen35Ffn::Moe { n_expert, n_expert_used, n_ff_exp, n_ff_shexp, fused_gate_up, .. } => {
                (true, 0, n_expert as usize, n_expert_used as usize, n_ff_exp as usize, n_ff_shexp as usize, fused_gate_up)
            }
        };

        let qsa_nax = cfg!(target_os = "macos")
            && std::env::var("LUNATIC_QSA_NAX").as_deref() == Ok("1")
            && !kv_q8
            && hd == 256
            && gpu.apple_family() >= 10;
        let mut bufs: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let dummy = &keep[i_dummy];
        let tab = &keep[i_tab];
        // Intel Xe int8 XMX dense prefill: Q8 activations + `gemm_kq_xmx` instead of F16 `qwen4_mm`
        // (kernel A/B on the dense Qwen3.5/3.8 shapes 1.1-2.6x; `LUNATIC_DENSE_Q8=0` opts out).
        let xe_q8 = !cfg!(target_os = "macos")
            && gpu.coop_mat_i8_xmx
            && std::env::var("LUNATIC_DENSE_Q8").map(|v| v != "0").unwrap_or(true);

        // Frame: [pos0, live_slot, n_state_slots, chunk_n | flags, mrope_flag, n_segs, seg_table_off, _,
        //         (t,y,x)*n_cap, (seg_off, seg_len, 0, 0)*PF_MAX_SEGS]
        let i_pf_frame = alloc_f32(&mut bufs, gpu, 8 + n_cap * 3 + PF_MAX_SEGS * 4)?;
        let i_pf_h = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_pf_h_norm = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_pf_tok_emb = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_cur_f16 = alloc_bytes(&mut bufs, gpu, (n_cap * e.max(2 * e) * 2) as u64)?;
        let i_cur_f32 = alloc_f32(&mut bufs, gpu, n_cap * e)?;

        // Unioned large scratch buffers across GDN / Attn / Dense-FFN / MoE!
        let big0_elems = n_cap * (conv_dim.max(nh * 2 * hd).max(n_ff_dense).max(k_exp * e).max(if is_moe && fused_gu { k_exp * n_ff_exp } else { 0 }));
        let i_big0 = alloc_f32(&mut bufs, gpu, big0_elems)?;
        let big1_elems = n_cap * (conv_dim.max(nh * hd).max(n_ff_dense).max(val_dim));
        let i_big1 = alloc_f32(&mut bufs, gpu, big1_elems)?;
        let big2_elems = n_cap * (val_dim.max(nh * hd).max(k_exp * n_ff_exp * if fused_gu { 2 } else { 1 }));
        let i_big2 = alloc_f32(&mut bufs, gpu, big2_elems)?;
        let med0_f16_elems = n_cap * val_dim.max(nh * hd).max(n_ff_dense).max(k_exp * n_ff_exp);
        let i_med0_f16 = alloc_bytes(&mut bufs, gpu, (med0_f16_elems * 2) as u64)?;
        // Optional F32 unpack scratch for exotic-quant `ssm_out` / `attn_output` / `ffn_down`
        let i_med0_f32 = alloc_f32(&mut bufs, gpu, n_cap * val_dim.max(nh * hd).max(n_ff_dense))?;
        let med0_max = val_dim.max(nh * hd).max(n_ff_dense).max(k_exp * n_ff_exp);
        let i_cur_q8 = alloc_bytes(&mut bufs, gpu, if xe_q8 { (n_cap * e.max(4)) as u64 } else { 4 })?;
        let i_cur_sa = alloc_f32(&mut bufs, gpu, if xe_q8 { n_cap * (e / 32).max(1) } else { 1 })?;
        let i_med_q8 = alloc_bytes(&mut bufs, gpu, if xe_q8 { (n_cap * med0_max.max(4)) as u64 } else { 4 })?;
        let i_med_sa = alloc_f32(&mut bufs, gpu, if xe_q8 { n_cap * (med0_max / 32).max(1) } else { 1 })?;
        let i_sub_out = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_z_f16 = alloc_bytes(&mut bufs, gpu, (n_cap * val_dim * 2) as u64)?;
        let i_k_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(2 * n_ff_sh))?;
        let i_v_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(n_ff_sh))?;
        let i_ba = alloc_f32(&mut bufs, gpu, n_cap * 2 * nv)?;
        let i_gb = alloc_f32(&mut bufs, gpu, n_cap * 2 * nv)?;

        // MoE scratch buffers (tiny when dense!)
        let inv_off = n_cap as u32;
        let i_inj_inv = alloc_f32(&mut bufs, gpu, if is_moe { n_cap + n_cap * k_exp } else { 4 })?;
        if is_moe {
            // Fill `inject_w[0..n_cap] = 1.0` once so PF_OP_MOE_SHEXP_COMBINE(hc=1) adds unscaled residual!
            let ones = vec![1.0f32; n_cap];
            gpu.write_buf(&bufs[i_inj_inv], bytemuck::cast_slice(&ones))?;
        }
        let i_sh_mid_f16 = alloc_bytes(&mut bufs, gpu, (if is_moe { n_cap * n_ff_sh * 2 } else { 4 }) as u64)?;
        let i_router = alloc_f32(&mut bufs, gpu, if is_moe { n_cap * n_exp } else { 4 })?;
        let i_exp_ids = alloc_f32(&mut bufs, gpu, if is_moe { n_cap * k_exp } else { 4 })?;
        let i_exp_rw = alloc_f32(&mut bufs, gpu, if is_moe { n_cap * k_exp } else { 4 })?;
        let i_sslots = alloc_f32(&mut bufs, gpu, if is_moe { n_cap * k_exp } else { 4 })?;
        let min_bn = if cfg!(target_os = "macos") { PF_MOE_BN_TINY as usize } else { PF_MOE_BN_SMALL as usize };
        let max_tiles_cap = if is_moe { n_exp + (n_cap * k_exp) / min_bn + 1 } else { 1 };
        let i_ttab = alloc_f32(&mut bufs, gpu, 1 + max_tiles_cap * 3)?;

        let i_ones_ws = {
            let ones = vec![1.0f32; n_exp.max(1)];
            let b = gpu.alloc((ones.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&ones))?;
            bufs.push(b);
            bufs.len() - 1
        };

        // Helper: add a dense projection using native XMX CoopMat (`qwen4_mm`) OR 0-VRAM `gemv.comp` fallback!
        let swap_mm = !cfg!(target_os = "macos")
            && gpu.coop_mat_i8_xmx
            && std::env::var("LUNATIC_PREFILL_SWAP").map(|v| v != "0").unwrap_or(true);
        let q_cur: Option<(&Buf, &Buf)> = xe_q8.then(|| (&bufs[i_cur_q8], &bufs[i_cur_sa]));
        let q_med: Option<(&Buf, &Buf)> = xe_q8.then(|| (&bufs[i_med_q8], &bufs[i_med_sa]));
        // Quantize an F16 activation buffer to per-32-block int8 (`VIT_OP_QUANT_Q8`: the layout
        // `gemm_kq_xmx` consumes: int8 codes + f32 block scales).
        let mut add_q8 = |steps: &mut Vec<PfStep>,
                          pipes: &mut Vec<Pipe>,
                          f16_idx: usize,
                          q8_idx: usize,
                          sa_idx: usize,
                          k: usize|
         -> Result<()> {
            let pi = push_pipe(
                pipes,
                pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &bufs[f16_idx], &bufs[q8_idx], &bufs[sa_idx], dummy, dummy, dummy, dummy, dummy)?,
            );
            steps.push(PfStep::Op {
                pi,
                push: q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
            Ok(())
        };
        let add_dense = |steps: &mut Vec<PfStep>,
                         pipes: &mut Vec<Pipe>,
                         w: &DenseW,
                         x_f16_buf: &Buf,
                         x_f32_buf: &Buf,
                         x_q8: Option<(&Buf, &Buf)>,
                         x_needs_unpack: bool,
                         y_buf: &Buf,
                         y_tmp_f32: &Buf,
                         out_f16: bool,
                         bm_sm: u32,
                         bn_sm: u32,
                         bm_lg: u32,
                         bn_lg: u32,
                         bar: bool|
         -> Result<()> {
            let int8_ok = xe_q8
                && w.k % 256 == 0
                && x_q8.is_some()
                && q8_canon(w.canon);
            if int8_ok {
                let (qi, si) = x_q8.unwrap();
                // `gemm_kq_xmx` writes F32 only: when the consumer wants packed F16, write F32 into
                // the temp buffer and pack with `PF_OP_F32_TO_F16` (same as the gemv fallback).
                let dst = if out_f16 { y_tmp_f32 } else { y_buf };
                let p64 = push_pipe(pipes, pipe_gemm_kq(gpu, w.canon, &keep[w.ci], &keep[w.pi], qi, si, dst)?);
                let p128 = match pipe_gemm_kq_xmx_t128(gpu, w.canon, &keep[w.ci], &keep[w.pi], qi, si, dst)? {
                    Some(p) => push_pipe(pipes, p),
                    None => p64,
                };
                steps.push(PfStep::MmI8 { pi64: p64, pi128: p128, m: w.rows, k: w.k, bar });
                if out_f16 {
                    let p_pk = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, y_tmp_f32, y_buf, dummy, dummy, dummy, dummy)?);
                    steps.push(PfStep::PairsOp { pi: p_pk, per_tok_pairs: w.rows / 2, unpack_f16: 0, bar: true });
                }
                return Ok(());
            }
            if let Some(fmt) = mm_fmt(w.canon) {
                let (bm_sm, bn_sm, bm_lg, bn_lg) = if cfg!(target_os = "macos") {
                    (bm_sm.min(64), bn_sm.min(64), bm_lg.min(64), bn_lg.min(64))
                } else if gpu.coopmat.f16_m == 16 {
                    // Avoid computing 128 columns for a short prompt or a 5..16-token burst.
                    (64, 64, bm_lg, bn_lg)
                } else {
                    (bm_sm, bn_sm, bm_lg, bn_lg)
                };
                let om = if out_f16 { 1 } else { 0 };
                let aux_in = if w.canon == Canonical::Nvfp4 {
                    match w.ws {
                        Some(ws) => &keep[ws],
                        None => &bufs[i_ones_ws],
                    }
                } else {
                    tab
                };
                let p_sm = push_pipe(pipes, pipe_q4_mm_acc_grid(gpu, fmt, true, om, bm_sm, bn_sm, false, swap_mm, &keep[w.ci], &keep[w.pi], x_f16_buf, y_buf, aux_in, dummy)?);
                let p_lg = if bm_lg != bm_sm || bn_lg != bn_sm {
                    push_pipe(pipes, pipe_q4_mm_acc_grid(gpu, fmt, true, om, bm_lg, bn_lg, false, swap_mm, &keep[w.ci], &keep[w.pi], x_f16_buf, y_buf, aux_in, dummy)?)
                } else {
                    p_sm
                };
                // Large dense projections amortize the weight unpack over 256
                // queries. Keep the 128-column path for short prompts and tails.
                let pi_wide = if use_qsa_wave32(gpu) && !is_moe && e >= 4096 && bm_lg == 128 && bn_lg == 128 {
                    Some(push_pipe(pipes, pipe_q4_mm(gpu, fmt, true, om, 128, 256, &keep[w.ci], &keep[w.pi], x_f16_buf, y_buf, aux_in, dummy)?))
                } else { None };
                steps.push(PfStep::Mm { pi_sm: p_sm, pi_lg: p_lg, pi_wide, m: w.rows, k: w.k, bm_sm, bn_sm, bm_lg, bn_lg, bar });
            } else {
                // Rare Unsloth Dynamic quant (`IQ3_S`, `IQ3_XXS`, `IQ2_*`, `Q3_K`, `Q2_K`, `IQ4_NL`): 0-VRAM `gemv.comp` fallback!
                let mut cur_bar = bar;
                if x_needs_unpack {
                    let p_up = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, x_f16_buf, x_f32_buf, dummy, dummy, dummy, dummy)?);
                    steps.push(PfStep::PairsOp { pi: p_up, per_tok_pairs: w.k / 2, unpack_f16: 1, bar: cur_bar });
                    cur_bar = true;
                }
                let dst = if out_f16 { y_tmp_f32 } else { y_buf };
                let (p_gv, push_gv, gx) = kernels::gemv_generic_pipe(
                    gpu, w.canon, w.rows, w.k, &keep[w.ci], &keep[w.pi], x_f32_buf, dst, dummy, dummy, tab,
                )?;
                let pi = push_pipe(pipes, p_gv);
                steps.push(PfStep::GemvFallback { pi, push: push_gv, gx, bar: cur_bar });
                if out_f16 {
                    let p_pk = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, y_tmp_f32, y_buf, dummy, dummy, dummy, dummy)?);
                    steps.push(PfStep::PairsOp { pi: p_pk, per_tok_pairs: w.rows / 2, unpack_f16: 0, bar: true });
                }
            }
            Ok(())
        };

        // Helper: append one full block (mixer + FFN) into `steps`
        let append_ffn = |steps: &mut Vec<PfStep>,
                          pipes: &mut Vec<Pipe>,
                          layer_idx: usize,
                          ffn_w: &Q35FfnW,
                          h_buf: &Buf|
         -> Result<()> {
            match ffn_w {
                Q35FfnW::Dense { w_gate, w_up, w_down } => {
                    add_dense(steps, pipes, w_gate, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_big0], &bufs[i_big0], false, 128, 128, 128, 128, true)?;
                    add_dense(steps, pipes, w_up, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_big1], &bufs[i_big1], false, 128, 128, 128, 128, false)?;
                    let p_sw = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_SWIGLU_F16, &bufs[i_big0], &bufs[i_big1], &bufs[i_med0_f16], dummy, dummy, dummy)?);
                    steps.push(PfStep::Op {
                        pi: p_sw,
                        push: q4_op_push(PF_OP_SWIGLU_F16, n_ff_dense as u32, 0, 0, 0, 0, 0.0, 0.0),
                        gx: ((n_ff_dense / 2) as u32).div_ceil(256),
                        gy_is_n: true,
                        bar: true,
                    });
                    if xe_q8 && q8_canon(w_down.canon) {
                        add_q8(steps, pipes, i_med0_f16, i_med_q8, i_med_sa, n_ff_dense)?;
                    }
                    add_dense(steps, pipes, w_down, &bufs[i_med0_f16], &bufs[i_med0_f32], q_med, true, &bufs[i_sub_out], &bufs[i_sub_out], false, 128, 128, 128, 128, true)?;
                }
                Q35FfnW::Moe {
                    w_router,
                    w_gate_exps,
                    w_up_exps,
                    w_gate_up_exps,
                    w_down_exps,
                    shexp,
                } => {
                    let ew_scale = match cfg.ffn {
                        Qwen35Ffn::Moe { expert_weights_scale, .. } => expert_weights_scale,
                        _ => 1.0,
                    };
                    add_dense(steps, pipes, w_router, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_router], &bufs[i_router], false, 64, 64, 64, 128, true)?;
                    if let Some(sh) = shexp {
                        if let Some(ref w_gu) = sh.w_gate_up {
                            add_dense(steps, pipes, w_gu, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_k_in], &bufs[i_k_in], false, 64, 64, 64, 128, false)?;
                        } else {
                            add_dense(steps, pipes, &sh.w_gate, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_k_in], &bufs[i_k_in], false, 64, 64, 64, 128, false)?;
                            add_dense(steps, pipes, &sh.w_up, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_v_in], &bufs[i_v_in], false, 64, 64, 64, 128, false)?;
                        }
                    }
                    let p_top = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, 1, &bufs[i_router], dummy, dummy, &bufs[i_exp_ids], &bufs[i_exp_rw], dummy)?);
                    steps.push(PfStep::Op {
                        pi: p_top,
                        push: q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, 0, 0, 0, ew_scale, 0.0),
                        gx: 1,
                        gy_is_n: true,
                        bar: true,
                    });
                    if let Some(sh) = shexp {
                        let fused_sh = sh.w_gate_up.is_some();
                        let up_b = if fused_sh { dummy } else { &bufs[i_v_in] };
                        let p_shsw = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_SWIGLU_F16, &bufs[i_k_in], up_b, &bufs[i_sh_mid_f16], dummy, dummy, dummy)?);
                        steps.push(PfStep::Op {
                            pi: p_shsw,
                            push: q4_op_push(PF_OP_SWIGLU_F16, n_ff_sh as u32, 0, if fused_sh { 1 } else { 0 }, 0, 0, 0.0, 0.0),
                            gx: ((n_ff_sh / 2) as u32).div_ceil(256),
                            gy_is_n: true,
                            bar: false,
                        });
                    }
                    let p_sort = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_MOE_SORT_TILES, &bufs[i_exp_ids], &bufs[i_sslots], &bufs[i_inj_inv], &bufs[i_ttab], dummy, dummy)?);
                    steps.push(PfStep::MoeSort { pi: p_sort, k_exp: k_exp as u32, n_exp: n_exp as u32, inv_off, bar: true });
                    if let Some(sh) = shexp {
                        add_dense(steps, pipes, &sh.w_down, &bufs[i_sh_mid_f16], &bufs[i_med0_f32], None, true, &bufs[i_sub_out], &bufs[i_sub_out], false, 64, 64, 64, 128, false)?;
                    }

                    // Grouped MoE XMX/Metal CoopMat: 3 tiers on Metal (`BN = 16 / 32 / 64`), 2 tiers on Vulkan (`BN = 32 / 64`)!
                    let mk_moe = |pipes: &mut Vec<Pipe>,
                                  mode_m: u32,
                                  w: &ExpsW,
                                  x_b: &Buf,
                                  aux_b: &Buf,
                                  out_b: &Buf|
                     -> Result<[(usize, usize, usize); 3]> {
                        let fmt = moe_fmt(w.canon)?;
                        let ws_b = if w.canon == Canonical::Nvfp4 {
                            w.ws.map(|i| &keep[i]).unwrap_or(&bufs[i_ones_ws])
                        } else {
                            tab
                        };
                        let build_one = |pipes: &mut Vec<Pipe>, ci: usize, pi: usize| -> Result<(usize, usize, usize)> {
                            let p32 = if w.exp_c_bytes == 0 {
                                push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                            } else {
                                push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                            };
                            let p16 = if cfg!(target_os = "macos") {
                                if w.exp_c_bytes == 0 {
                                    push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_TINY, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                                } else {
                                    push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_TINY, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                                }
                            } else {
                                p32
                            };
                            let p64 = if w.exp_c_bytes == 0 {
                                push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                            } else {
                                push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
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
                    if let Some(gu) = w_gate_up_exps {
                        let pgu = mk_moe(pipes, 0, gu, &bufs[i_cur_f16], dummy, &bufs[i_big2])?;
                        steps.push(PfStep::MoeMm { layer_idx, pipes_by_src: pgu, m: 2 * n_ff_exp as u32, k: e as u32, k_exp: k_exp as u32, bar: true });
                        let p_sw = push_pipe(pipes, pipe_q4_pf_op(gpu, PF_OP_SWIGLU_F16, &bufs[i_big2], dummy, &bufs[i_med0_f16], dummy, dummy, dummy)?);
                        // Metal `qwen4_moe_mm` always uses BF16 intermediates for `MODE=2`; Vulkan uses BF16 for NVFP4 `down`.
                        let bf16_mid = u32::from(cfg!(target_os = "macos") || w_down_exps.canon == Canonical::Nvfp4);
                        steps.push(PfStep::OpScaled {
                            pi: p_sw,
                            push: q4_op_push(PF_OP_SWIGLU_F16, n_ff_exp as u32, 0, 2, bf16_mid, 0, 0.0, 0.0),
                            gx: ((n_ff_exp / 2) as u32).div_ceil(256),
                            n_mult: k_exp as u32,
                            bar: true,
                        });
                    } else {
                        let ge = w_gate_exps.as_ref().unwrap();
                        let ue = w_up_exps.as_ref().unwrap();
                        if !cfg!(target_os = "macos") {
                            anyhow::ensure!(
                                (ue.canon == Canonical::Nvfp4) == (w_down_exps.canon == Canonical::Nvfp4),
                                "layer {layer_idx}: mixed NVFP4/non-NVFP4 ffn_up_exps ({:?}) and ffn_down_exps ({:?}) is not supported in Vulkan prefill",
                                ue.canon,
                                w_down_exps.canon
                            );
                        }
                        let pg = mk_moe(pipes, 0, ge, &bufs[i_cur_f16], dummy, &bufs[i_big2])?;
                        let pu = mk_moe(pipes, 1, ue, &bufs[i_cur_f16], &bufs[i_big2], &bufs[i_med0_f16])?;
                        steps.push(PfStep::MoeMm { layer_idx, pipes_by_src: pg, m: n_ff_exp as u32, k: e as u32, k_exp: k_exp as u32, bar: true });
                        steps.push(PfStep::MoeMm { layer_idx, pipes_by_src: pu, m: n_ff_exp as u32, k: e as u32, k_exp: k_exp as u32, bar: true });
                    }
                    let pd = mk_moe(pipes, 2, w_down_exps, &bufs[i_med0_f16], &bufs[i_exp_rw], &bufs[i_big0])?;
                    steps.push(PfStep::MoeMm { layer_idx, pipes_by_src: pd, m: e as u32, k: n_ff_exp as u32, k_exp: k_exp as u32, bar: true });

                    // Combine routed MoE + sigmoid-gated shared expert directly onto `h_buf` (hc=1)!
                    let sh_gate_w = shexp.as_ref().map(|s| &keep[s.i_gate_inp]).unwrap_or(dummy);
                    let sh_down_b = if shexp.is_some() { &bufs[i_sub_out] } else { dummy };
                    let p_cmb = push_pipe(
                        pipes,
                        pipe_q4_pf_op(gpu, PF_OP_MOE_SHEXP_COMBINE, &bufs[i_big0], sh_down_b, &bufs[i_cur_f32], sh_gate_w, &bufs[i_inj_inv], h_buf)?,
                    );
                    steps.push(PfStep::Op {
                        pi: p_cmb,
                        push: q4_op_push(PF_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, 1, inv_off, 0, 0.0, 0.0),
                        gx: 1,
                        gy_is_n: true,
                        bar: true,
                    });
                }
            }
            Ok(())
        };

        // ---- Build trunk steps ----
        let mut trunk_steps: Vec<PfStep> = Vec::with_capacity(blocks.len() * 14 + 4);
        let mut layer_inputs = Vec::with_capacity(blocks.len());
        let mut recurrent_ops = Vec::new();
        for (il, blk) in blocks.iter().enumerate() {
            // 1. Attention RMSNorm (fuses previous dense block's FFN residual add when il > 0 && !is_moe!)
            let add_prev = il > 0 && !is_moe;
            let mix_q8 = xe_q8
                && match &blk.mixer {
                    Q35MixerW::Gdn { w_qkv, w_gate, w_ba, .. } => {
                        q8_canon(w_qkv.canon) || q8_canon(w_gate.canon) || q8_canon(w_ba.canon)
                    }
                    Q35MixerW::Attn { w_q, w_k, w_v, .. } => {
                        q8_canon(w_q.canon) || q8_canon(w_k.canon) || q8_canon(w_v.canon)
                    }
                };
            let mixer_needs_f32 = match &blk.mixer {
                Q35MixerW::Gdn { w_qkv, w_gate, w_ba, .. } => {
                    mm_fmt(w_qkv.canon).is_none() || mm_fmt(w_gate.canon).is_none() || mm_fmt(w_ba.canon).is_none()
                }
                Q35MixerW::Attn { w_q, w_k, w_v, .. } => {
                    mm_fmt(w_q.canon).is_none() || mm_fmt(w_k.canon).is_none() || mm_fmt(w_v.canon).is_none()
                }
            };
            let p_an = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &bufs[i_pf_h], &bufs[i_sub_out], &keep[blk.i_attn_norm], &bufs[i_cur_f16], &bufs[i_cur_f32], dummy)?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_an,
                push: q4_op_push(PF_OP_RMS_NORM_F16, e as u32, u32::from(add_prev), u32::from(mixer_needs_f32), 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: il > 0,
            });
            if mix_q8 {
                add_q8(&mut trunk_steps, &mut pipes, i_cur_f16, i_cur_q8, i_cur_sa, e)?;
            }

            // The fused residual add is complete: i_pf_h now holds layer il's raw input.
            layer_inputs.push(trunk_steps.len());

            // 2. Mixer (GDN or Full Attention) -> writes `i_sub_out [N, E]`
            match &blk.mixer {
                Q35MixerW::Gdn { gdn_idx, w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                    add_dense(&mut trunk_steps, &mut pipes, w_qkv, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_big0], &bufs[i_big1], true, 128, 128, 128, 128, true)?;
                    add_dense(&mut trunk_steps, &mut pipes, w_gate, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_z_f16], &bufs[i_big2], true, 128, 128, 128, 128, false)?;
                    add_dense(&mut trunk_steps, &mut pipes, w_ba, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_ba], &bufs[i_ba], false, 64, 64, 64, 128, false)?;

                    let layer_conv_off = *gdn_idx * (conv_dim * 3) as u32;
                    let p_cs = push_pipe(
                        &mut pipes,
                        pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_big0], &keep[*i_ssm_conv], &keep[i_gdn_conv], &bufs[i_big1], dummy, &bufs[i_pf_frame])?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_cs,
                        push: q4_op_push(PF_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, conv_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0),
                        gx: (conv_dim as u32).div_ceil(256),
                        gy_is_n: false,
                        bar: true,
                    });

                    // Compute g & beta (Q/K L2-norm is fused inside qwen4_gdn_chunk!)
                    let p_gb = push_pipe(
                        &mut pipes,
                        pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, 1, &bufs[i_big1], &bufs[i_ba], &keep[*i_ssm_dt], &keep[*i_ssm_a], &bufs[i_gb], dummy)?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_gb,
                        push: q4_op_push(Q4_OP_GDN_QK_NORM_GB, 0, ds as u32, nv as u32, conv_dim as u32, 0, eps, 0.0),
                        gx: 1,
                        gy_is_n: true,
                        bar: false,
                    });

                    let p_gdn = push_pipe(
                        &mut pipes,
                        pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_big1], &bufs[i_gb], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?,
                    );
                    recurrent_ops.push([p_cs, p_gb, p_gdn]);
                    trunk_steps.push(PfStep::Gdn { pi: p_gdn, gdn_idx: *gdn_idx, bar: true });

                    // Gated RMSNorm with silu(z) (`a4 = 1`, `a2 = 0`, `a3 = val_dim`!)
                    let p_ng = push_pipe(
                        &mut pipes,
                        pipe_q4_pf_op(gpu, PF_OP_GDN_NORM_GATE_F16, &bufs[i_big2], &bufs[i_z_f16], &keep[*i_ssm_norm], &bufs[i_med0_f16], dummy, dummy)?,
                    );
                    trunk_steps.push(PfStep::Op {
                        pi: p_ng,
                        push: q4_op_push(PF_OP_GDN_NORM_GATE_F16, ds as u32, nv as u32, 0, val_dim as u32, 1, eps, 0.0),
                        gx: nv as u32,
                        gy_is_n: true,
                        bar: true,
                    });
                    if xe_q8 && q8_canon(w_out.canon) {
                        add_q8(&mut trunk_steps, &mut pipes, i_med0_f16, i_med_q8, i_med_sa, val_dim)?;
                    }

                    add_dense(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0_f16], &bufs[i_med0_f32], q_med, true, &bufs[i_sub_out], &bufs[i_sub_out], false, 128, 128, 128, 128, true)?;
                }
                Q35MixerW::Attn { attn_idx, w_q, w_k, w_v, i_qk_norms, w_out } => {
                    add_dense(&mut trunk_steps, &mut pipes, w_q, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_big0], &bufs[i_big0], false, 128, 128, 128, 128, true)?;
                    add_dense(&mut trunk_steps, &mut pipes, w_k, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_k_in], &bufs[i_k_in], false, 64, 64, 64, 128, false)?;
                    add_dense(&mut trunk_steps, &mut pipes, w_v, &bufs[i_cur_f16], &bufs[i_cur_f32], q_cur, false, &bufs[i_v_in], &bufs[i_v_in], false, 64, 64, 64, 128, false)?;

                    let p_prep = push_pipe(
                        &mut pipes,
                        pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
                    );
                    let pc_prep = PcQ4Qsa {
                        op: QSA_OP_PREP,
                        layer: *attn_idx,
                        ctx,
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        hd: hd as u32,
                        n_rot: cfg.rope_dims,
                        top_blk: 0x7FFF_FFFF,
                        f0: eps,
                        f1: cfg.rope_base,
                    };
                    trunk_steps.push(PfStep::Op {
                        pi: p_prep,
                        push: bytemuck::bytes_of(&pc_prep).to_vec(),
                        gx: (nh + nkv) as u32,
                        gy_is_n: true,
                        bar: true,
                    });

                    let p_fa = push_pipe(
                        &mut pipes,
                        pipe_q4_qsa_fa_opt(gpu, kv_q8, false, &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_med0_f16], &bufs[i_pf_frame], dummy, dummy)?,
                    );
                    let nax_pi = if qsa_nax {
                        Some(push_pipe(
                            &mut pipes,
                            pipe_q4_qsa_fa_nax(gpu, &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_med0_f16], &bufs[i_pf_frame])?,
                        ))
                    } else {
                        None
                    };
                    trunk_steps.push(PfStep::Fa { pi: p_fa, nax_pi, attn_idx: *attn_idx, bar: true });
                    if xe_q8 && q8_canon(w_out.canon) {
                        add_q8(&mut trunk_steps, &mut pipes, i_med0_f16, i_med_q8, i_med_sa, nh * hd)?;
                    }

                    add_dense(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0_f16], &bufs[i_med0_f32], q_med, true, &bufs[i_sub_out], &bufs[i_sub_out], false, 128, 128, 128, 128, true)?;
                }
            }

            // 3. Fused Mixer Residual Add + Post-Attention RMSNorm (write F32 too for MoE shexp_gate or exotic FFN!)
            let ffn_needs_f32 = match &blk.ffn {
                Q35FfnW::Dense { w_gate, w_up, .. } => mm_fmt(w_gate.canon).is_none() || mm_fmt(w_up.canon).is_none(),
                Q35FfnW::Moe { .. } => true, // PF_OP_MOE_SHEXP_COMBINE reads cur_f32 for sigmoid(dot(cur, shexp_gate_w))!
            };
            let p_pn = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &bufs[i_pf_h], &bufs[i_sub_out], &keep[blk.i_post_norm], &bufs[i_cur_f16], &bufs[i_cur_f32], dummy)?,
            );
            trunk_steps.push(PfStep::Op {
                pi: p_pn,
                push: q4_op_push(PF_OP_RMS_NORM_F16, e as u32, 1, u32::from(ffn_needs_f32), 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
            let ffn_post_q8 = xe_q8
                && match &blk.ffn {
                    Q35FfnW::Dense { w_gate, w_up, .. } => q8_canon(w_gate.canon) || q8_canon(w_up.canon),
                    Q35FfnW::Moe { w_router, shexp, .. } => {
                        q8_canon(w_router.canon)
                            || shexp.as_ref().is_some_and(|sh| {
                                sh.w_gate_up.as_ref().map_or(
                                    q8_canon(sh.w_gate.canon) || q8_canon(sh.w_up.canon),
                                    |w| q8_canon(w.canon),
                                )
                            })
                    }
                };
            if ffn_post_q8 {
                add_q8(&mut trunk_steps, &mut pipes, i_cur_f16, i_cur_q8, i_cur_sa, e)?;
            }

            // 4. FFN (Dense SwiGLU or MoE + Shared Expert)
            append_ffn(&mut trunk_steps, &mut pipes, il, &blk.ffn, &bufs[i_pf_h])?;
        }

        // Final dense FFN residual add + output_norm (for MTP seed `i_pf_h_norm` & copying last token to decode!)
        let add_last_dense = !is_moe;
        let p_final_add_norm = push_pipe(
            &mut pipes,
            pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &bufs[i_pf_h], &bufs[i_sub_out], &keep[i_output_norm], &bufs[i_cur_f16], &bufs[i_pf_h_norm], dummy)?,
        );
        trunk_steps.push(PfStep::Op {
            pi: p_final_add_norm,
            push: q4_op_push(PF_OP_RMS_NORM_F16, e as u32, u32::from(add_last_dense), 1, 0, 0, eps, 0.0),
            gx: 1,
            gy_is_n: true,
            bar: true,
        });

        // Copy final token's `h` -> `i_dec_h` and `h_norm` -> `i_dec_h_norm` for trunk out_head + MTP seed!
        let p_cp_h = push_pipe(&mut pipes, pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_h], &keep[i_dec_h], dummy, dummy, dummy, dummy)?);
        trunk_steps.push(PfStep::CopyLast { pi: p_cp_h, dim: e as u32, bar: true });
        let p_cp_hn = push_pipe(&mut pipes, pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_h_norm], &keep[i_dec_h_norm], dummy, dummy, dummy, dummy)?);
        trunk_steps.push(PfStep::CopyLast { pi: p_cp_hn, dim: e as u32, bar: false });

        // ---- Optional batched MTP KV warm-up steps (populates MTP KV slots pos0..pos0+N-1) ----
        let mut mtp_steps: Vec<PfStep> = Vec::new();
        if let Some(m) = mtp {
            // Pair tok_emb[tok] with prev_h_norm = (tok==0) ? i_mtp_h_in : i_pf_h_norm[tok-1] -> eh_f16 [N, 2*e]
            let p_prep = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_MTP_PREP_F16, &bufs[i_pf_tok_emb], &bufs[i_pf_h_norm], &keep[i_mtp_h_in], &keep[m.i_enorm_hnorm], &bufs[i_cur_f16], dummy)?,
            );
            mtp_steps.push(PfStep::Op {
                pi: p_prep,
                push: q4_op_push(PF_OP_MTP_PREP_F16, e as u32, 1, 0, 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
            add_dense(&mut mtp_steps, &mut pipes, &m.w_eh_proj, &bufs[i_cur_f16], &bufs[i_med0_f32], None, true, &bufs[i_sub_out], &bufs[i_sub_out], false, 128, 128, 128, 128, true)?;
            // Norm `i_sub_out` (`eh_proj` out) -> `i_cur_f16` (only need K/V append for MTP KV warm-up!)
            let mtp_kv_needs_f32 = mm_fmt(m.w_k.canon).is_none() || mm_fmt(m.w_v.canon).is_none();
            let p_man = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &bufs[i_sub_out], dummy, &keep[m.i_attn_norm], &bufs[i_cur_f16], &bufs[i_cur_f32], dummy)?,
            );
            mtp_steps.push(PfStep::Op {
                pi: p_man,
                push: q4_op_push(PF_OP_RMS_NORM_F16, e as u32, 0, u32::from(mtp_kv_needs_f32), 0, 0, eps, 0.0),
                gx: 1,
                gy_is_n: true,
                bar: true,
            });
            add_dense(&mut mtp_steps, &mut pipes, &m.w_q, &bufs[i_cur_f16], &bufs[i_cur_f32], None, false, &bufs[i_big0], &bufs[i_big0], false, 128, 128, 128, 128, true)?;
            add_dense(&mut mtp_steps, &mut pipes, &m.w_k, &bufs[i_cur_f16], &bufs[i_cur_f32], None, false, &bufs[i_k_in], &bufs[i_k_in], false, 64, 64, 64, 128, false)?;
            add_dense(&mut mtp_steps, &mut pipes, &m.w_v, &bufs[i_cur_f16], &bufs[i_cur_f32], None, false, &bufs[i_v_in], &bufs[i_v_in], false, 64, 64, 64, 128, false)?;
            let p_qprep = push_pipe(
                &mut pipes,
                pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[m.i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
            );
            let pc_qprep = PcQ4Qsa {
                op: QSA_OP_PREP,
                layer: m.kv_layer,
                ctx,
                n_head: nh as u32,
                n_kv: nkv as u32,
                hd: hd as u32,
                n_rot: cfg.rope_dims,
                top_blk: 0x7FFF_FFFF,
                f0: eps,
                f1: cfg.rope_base,
            };
            mtp_steps.push(PfStep::Op {
                pi: p_qprep,
                push: bytemuck::bytes_of(&pc_qprep).to_vec(),
                gx: (nh + nkv) as u32,
                gy_is_n: true,
                bar: true,
            });
            // Save final token's post-norm h -> i_mtp_h_in for next chunk / decode draft!
            let p_cp_m = push_pipe(&mut pipes, pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_h_norm], &keep[i_mtp_h_in], dummy, dummy, dummy, dummy)?);
            mtp_steps.push(PfStep::CopyLast { pi: p_cp_m, dim: e as u32, bar: false });
        }

        let _ = nk;
        Ok(Self {
            graphs: Default::default(),
            cfg: cfg.clone(),
            ctx,
            n_cap,
            chunk_override: None,
            gdn_snap_stride,
            large_tile_threshold: if gpu.coopmat.f16_m == 16 { 65 } else { 256 },
            bufs,
            pipes,
            trunk_steps,
            layer_inputs,
            recurrent_ops,
            replay_inputs: None,
            tap_rows: None,
            kv: (i_kv_cache, 2 * nkv as u64 * if kv_q8 { 68 * 4 } else { 256 * 2 }),
            i_big0,
            i_ba,
            i_ttab,
            mtp_steps,
            swap_mm,
            i_pf_frame,
            i_pf_h,
            i_pf_tok_emb,
        })
    }

    pub fn enable_fast_replay(&mut self, gpu: &Gpu) -> Result<()> {
        if self.replay_inputs.is_none() && !self.recurrent_ops.is_empty() {
            self.graphs.get_mut().fill_with(|| None);
            let row = self.cfg.conv_dim() * 2 + self.cfg.dt_rank * 2 * 4;
            self.replay_inputs = Some(alloc_bytes(
                &mut self.bufs,
                gpu,
                self.recurrent_ops.len() as u64 * 16 * row as u64,
            )?);
        }
        Ok(())
    }

    pub fn has_fast_replay(&self) -> bool {
        self.replay_inputs.is_some()
    }

    pub fn init_taps(&mut self, gpu: &Gpu, layers: &[usize]) -> Result<&Buf> {
        self.graphs.get_mut().fill_with(|| None);
        anyhow::ensure!(!layers.is_empty() && layers.len() <= self.layer_inputs.len()
            && layers.iter().all(|&l| l < self.layer_inputs.len()), "invalid DFlash target layers");
        let e = self.cfg.n_embd;
        let stride = e * layers.len() as u32;
        // Keep only the input projections needed to commit up to 16 accepted
        // rows. Attention KV and DFlash taps are already valid for that prefix.
        self.enable_fast_replay(gpu)?;
        let idx = alloc_bytes(&mut self.bufs, gpu, self.n_cap as u64 * stride as u64 * 2)?;
        let h = &self.bufs[self.i_pf_h];
        self.tap_rows = Some((idx, stride as u64 * 2));
        let taps = &self.bufs[idx];
        let pi = push_pipe(&mut self.pipes, pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, 1, h, taps, h, h, h, h)?);
        // Insert in reverse execution order, preserving the GGUF feature-column order.
        let mut slots: Vec<_> = layers.iter().enumerate().collect();
        slots.sort_by_key(|&(_, &l)| std::cmp::Reverse(l));
        for (col, &layer) in slots {
            self.trunk_steps.insert(self.layer_inputs[layer], PfStep::Op {
                pi, push: q4_op_push(Q4_OP_PACK_TAP_F16, e, stride, col as u32 * e, 0, 0, 0.0, 0.0),
                gx: e.div_ceil(512), gy_is_n: true, bar: true,
            });
        }
        Ok(taps)
    }

    pub fn tap_buf_and_stride(&self) -> Option<(&Buf, u64)> {
        self.tap_rows.map(|(idx, stride)| (&self.bufs[idx], stride))
    }

    pub fn chunk_cap(&self) -> usize {
        self.chunk_override.map(|c| c.clamp(8, self.n_cap)).unwrap_or(self.n_cap)
    }

    pub fn n_cap(&self) -> usize {
        self.n_cap
    }

    pub fn seg_table_off(&self) -> usize {
        8 + self.n_cap * 3
    }

    pub fn set_chunk_override(&mut self, cap: Option<usize>) {
        self.chunk_override = cap;
    }

    pub fn buf(&self, idx: usize) -> &Buf {
        &self.bufs[idx]
    }

    #[allow(dead_code)]
    pub fn run_chunk(&self, gpu: &Gpu, pos0: usize, n: usize, with_mtp: bool) -> Result<f64> {
        self.execute(gpu, None, None, pos0, n, with_mtp, false, None)
    }

    pub fn run_chunk_stream(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
    ) -> Result<f64> {
        self.execute(gpu, Some(keep), streamer, pos0, n, with_mtp, false, None)
    }

    /// Move selected alternate rows into the rejected main suffix. All copies
    /// are disjoint: the planner limits the side to the main suffix length.
    pub fn compact_branch(&self, gpu: &Gpu, keep: &[Buf], pos: u32, fork: usize, side: usize, count: usize) -> Result<()> {
        anyhow::ensure!(fork + count <= side && side + count <= 16 && count != 0, "invalid branch copy");
        let mut items = Vec::new();
        let mut copy = |buf, base, bytes| {
            items.push(Item::Copy(buf, base + side as u64 * bytes, buf, base + fork as u64 * bytes, count as u64 * bytes));
        };
        let (kv, bytes) = self.kv;
        for layer in 0..self.cfg.n_attn() as u64 {
            copy(&keep[kv], (layer * self.ctx as u64 + pos as u64) * bytes, bytes);
        }
        let (taps, stride) = self.tap_rows.unwrap();
        copy(self.buf(taps), 0, stride);
        let saved = self.buf(self.replay_inputs.unwrap());
        let qkv = self.cfg.conv_dim() as u64 * 2;
        let ba = self.cfg.dt_rank as u64 * 8;
        for layer in 0..self.recurrent_ops.len() as u64 {
            let base = layer * 16 * (qkv + ba);
            copy(saved, base, qkv);
            copy(saved, base + 16 * qkv, ba);
        }
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    pub fn replay_accepted(&self, gpu: &Gpu, pos: u32, slot: usize, slots: usize, n: usize) -> Result<()> {
        anyhow::ensure!(self.replay_inputs.is_some() && (1..=16).contains(&n), "invalid DFlash replay length");
        let frame = [pos, slot as u32, slots as u32, n as u32, 0, 0, 0, 0];
        gpu.write_buf(self.buf(self.i_pf_frame), bytemuck::cast_slice(&frame))?;
        self.execute(gpu, None, None, pos as usize, n, false, true, None)?;
        Ok(())
    }

    /// Submit a read-only segmented multi-question prefill batch sharing `[0..pos0)` without mutating
    /// recurrent/conv/prefix KV state. Caller copies per-segment final hidden rows from `i_pf_h`.
    #[allow(dead_code)]
    pub fn run_chunk_segmented(
        &self,
        gpu: &Gpu,
        pos0: usize,
        n: usize,
        n_segs: usize,
        max_seg_len: usize,
    ) -> Result<f64> {
        self.execute(gpu, None, None, pos0, n, false, false, Some((n_segs as u32, max_seg_len as u32)))
    }

    pub fn run_chunk_segmented_stream(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        n_segs: usize,
        max_seg_len: usize,
    ) -> Result<f64> {
        self.execute(gpu, Some(keep), streamer, pos0, n, false, false, Some((n_segs as u32, max_seg_len as u32)))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        gpu: &Gpu,
        keep_opt: Option<&[Buf]>,
        streamer_opt: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
        replay: bool,
        seg_opt: Option<(u32, u32)>,
    ) -> Result<f64> {
        let is_seg = seg_opt.is_some();
        let (n_segs, max_seg_len) = seg_opt.unwrap_or((1, 0));
        // Bound long-context FA work per submission to avoid ring timeouts.
        let work = (pos0 + n) * n;
        let batch = if gpu.coopmat.f16_m != 16 { usize::MAX }
            else if work > 32 << 20 { 32 }
            else if self.cfg.n_embd >= 4096 || n > 512 || work > 8 << 20 { 128 }
            else { usize::MAX };
        let can_graph = !is_seg
            && (streamer_opt.is_none() || replay)
            && (cfg!(target_os = "macos") || use_qsa_wave32(gpu));
        let graph = if can_graph {
            let slot = if replay { 2 } else if n <= 16 { 1 } else { 0 };
            let key = GraphKey { rows: n, with_mtp, replay, batch };
            if let Some((cached, chain)) = &self.graphs.borrow()[slot] {
                if *cached == key { return gpu.submit_chain(chain); }
            }
            Some((slot, key))
        } else { None };
        let n32 = n as u32;
        let use_lg = n >= self.large_tile_threshold;
        let bn_moe = if !is_seg && cfg!(target_os = "macos") && n <= 64 {
            PF_MOE_BN_TINY
        } else if n >= 512 {
            PF_MOE_BN_LARGE
        } else {
            PF_MOE_BN_SMALL
        };
        let steps_iter = self
            .trunk_steps
            .iter()
            .filter(|st| !is_seg || !matches!(st, PfStep::CopyLast { .. }))
            .chain(if !is_seg && with_mtp { self.mtp_steps.iter() } else { [].iter() });
        let cap = self.trunk_steps.len() + if !is_seg && with_mtp { self.mtp_steps.len() } else { 0 };
        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(cap);
        let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(cap);

        let nh = self.cfg.head_count;
        let nkv = self.cfg.head_count_kv;
        let nv = self.cfg.dt_rank;
        let nk = self.cfg.n_group;
        let conv_dim = self.cfg.conv_dim();
        let attn_scale = (self.cfg.head_dim as f32).sqrt().recip();

        if let Some(streamer) = streamer_opt.filter(|_| !replay) {
            let keep = keep_opt.expect("streaming Qwen35Prefill requires keep slice");
            let mut total_secs = 0.0f64;
            let mut cur_pushes: Vec<Vec<u8>> = Vec::with_capacity(64);
            let mut cur_meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(64);
            let mut layer = 0usize;

            let mut flush_seg = |pushes: &mut Vec<Vec<u8>>,
                                 meta: &mut Vec<(usize, u32, u32, u32, bool)>|
             -> Result<f64> {
                if meta.is_empty() {
                    return Ok(0.0);
                }
                let mut items = Vec::with_capacity(meta.len() + 4);
                for (&(pi, gx, gy, gz, bar), push) in meta.iter().zip(pushes.iter()) {
                    if let Some(saved) = self.replay_inputs.filter(|_| !is_seg && n <= 16) {
                        let ops = self.recurrent_ops.get(layer);
                        if ops.is_some_and(|ids| pi == ids[0]) {
                            let qkv = conv_dim as u64 * 2;
                            let ba = nv as u64 * 8;
                            let base = layer as u64 * 16 * (qkv + ba);
                            for (src, off, bytes) in [(self.i_big0, base, qkv), (self.i_ba, base + 16 * qkv, ba)] {
                                items.push(Item::Copy(self.buf(src), 0, self.buf(saved), off, n as u64 * bytes));
                            }
                        }
                        if ops.is_some_and(|ids| pi == ids[2]) {
                            layer += 1;
                        }
                    }
                    items.push(Item::Dispatch3(&self.pipes[pi], push, gx, gy, gz, bar));
                }
                let dt = items
                    .chunks(batch)
                    // SAFETY: retire each chunk before releasing any graph resources.
                    .try_fold(0.0, |acc, chunk| Ok::<f64, anyhow::Error>(acc + gpu.wait_cmd(unsafe { gpu.run_items_async(chunk)? })?))?;
                pushes.clear();
                meta.clear();
                Ok(dt)
            };

            let steps_vec: Vec<&PfStep> = steps_iter.collect();
            let mut idx = 0usize;
            while idx < steps_vec.len() {
                match steps_vec[idx] {
                    PfStep::MoeMm { layer_idx, .. } => {
                        let cur_il = *layer_idx;
                        let mut end = idx + 1;
                        while end < steps_vec.len() {
                            if matches!(steps_vec[end], PfStep::MoeMm { layer_idx: l2, .. } if *l2 == cur_il) {
                                end += 1;
                            } else {
                                break;
                            }
                        }
                        total_secs += flush_seg(&mut cur_pushes, &mut cur_meta)?;
                        let moe_slice = &steps_vec[idx..end];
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
                                    if let PfStep::MoeMm { pipes_by_src, m, k, k_exp, bar, .. } = mst {
                                        let (pi_tiny, pi_sm, pi_lg) = pipes_by_src[src_idx];
                                        let pi = if bn_moe == PF_MOE_BN_LARGE {
                                            pi_lg
                                        } else if bn_moe == PF_MOE_BN_TINY {
                                            pi_tiny
                                        } else {
                                            pi_sm
                                        };
                                        let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                                        moe_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                                        moe_meta.push((pi, m.div_ceil(128), n_active_tiles.max(1), *bar));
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
                        PfStep::MoeMm { .. } => unreachable!(),
                        PfStep::Mm { pi_sm, pi_lg, pi_wide, m, k, bm_sm, bn_sm, bm_lg, bn_lg, bar } => {
                        let (pi, bm, bn) = if let Some(pi) = pi_wide.filter(|_| n > 128) {
                            (pi, 128, 256)
                        } else if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi_sm, *bm_sm, *bn_sm) };
                        let pc = PcQ4Mm { m: *m, n: n32, k: *k, split_k: 1, hc: 1 };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        let (gx, gy) = if self.swap_mm { (n32.div_ceil(bn), m.div_ceil(bm)) } else { (m.div_ceil(bm), n32.div_ceil(bn)) };
                        cur_meta.push((pi, gx, gy, 1, *bar));
                    }
                    PfStep::MmI8 { pi64, pi128, m, k, bar } => {
                        let use128 = n32 > 64 && pi128 != pi64;
                        let tile = if use128 { 128u32 } else { 64u32 };
                        let swap = self.swap_mm && n32 > 64;
                        let nt = n32.div_ceil(tile);
                        let nr = m.div_ceil(64);
                        let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
                        let pc = PcGemm { n_rows: *m, n_blocks: *k / 256, n_tok: n32, pad: u32::from(swap) };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((if use128 { *pi128 } else { *pi64 }, gx, gy, 1, *bar));
                    }
                    PfStep::GemvFallback { pi, push, gx, bar } => {
                        cur_pushes.push(push.clone());
                        cur_meta.push((*pi, *gx, n32, 1, *bar));
                    }
                    PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                        cur_pushes.push(push.clone());
                        let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                        cur_meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                    }
                    PfStep::OpScaled { pi, push, gx, n_mult, bar } => {
                        cur_pushes.push(push.clone());
                        cur_meta.push((*pi, *gx, n32 * *n_mult, 1, *bar));
                    }
                    PfStep::PairsOp { pi, per_tok_pairs, unpack_f16, bar } => {
                        let pairs = n32 * *per_tok_pairs;
                        cur_pushes.push(q4_op_push(PF_OP_F32_TO_F16, pairs, *unpack_f16, 0, 0, 0, 0.0, 0.0));
                        cur_meta.push((*pi, pairs.div_ceil(256), 1, 1, *bar));
                    }
                    PfStep::Gdn { pi, gdn_idx, bar } => {
                        let pc = PcQ4GdnChunk {
                            block: *gdn_idx,
                            n_v_heads: nv,
                            n_k_heads: nk,
                            conv_dim,
                            snap_stride: self.gdn_snap_stride,
                            n_tokens: if is_seg { 0 } else { n32 },
                        };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((*pi, nv, 2, if is_seg { n_segs } else { 1 }, *bar));
                    }
                    PfStep::Fa { pi, nax_pi, attn_idx, bar } => {
                        let pc = PcQ4QsaFa {
                            layer: *attn_idx,
                            ctx: self.ctx,
                            n_head: nh,
                            n_kv: nkv,
                            n_tokens: if is_seg { 0 } else { n32 },
                            scale: attn_scale,
                            mask_stride: 0,
                            tmask_stride: 0,
                        };
                        let use_nax = !is_seg && nax_pi.is_some();
                        let gx = if is_seg {
                            max_seg_len.div_ceil(32)
                        } else if use_nax {
                            n32.div_ceil(16)
                        } else {
                            n32.div_ceil(32)
                        };
                        let gz = if is_seg { n_segs } else { 1 };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((if use_nax { nax_pi.unwrap() } else { *pi }, gx, nh, gz, *bar));
                    }
                    PfStep::MoeSort { pi, k_exp, n_exp, inv_off, bar } => {
                        cur_pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, bn_moe, *inv_off, 0, 0.0, 0.0));
                        cur_meta.push((*pi, 1, 1, 1, *bar));
                    }
                    PfStep::CopyLast { pi, dim, bar } => {
                        cur_pushes.push(q4_op_push(PF_OP_COPY_LAST_RES, *dim, n32 - 1, 0, 0, 0, 0.0, 0.0));
                        cur_meta.push((*pi, dim.div_ceil(256), 1, 1, *bar));
                    }
                    },
                }
                idx += 1;
            }
            total_secs += flush_seg(&mut cur_pushes, &mut cur_meta)?;
            streamer.drain_stage_inflight()?;
            return Ok(total_secs);
        }

        for st in steps_iter {
            match st {
                PfStep::Mm { pi_sm, pi_lg, pi_wide, m, k, bm_sm, bn_sm, bm_lg, bn_lg, bar } => {
                    let (pi, bm, bn) = if let Some(pi) = pi_wide.filter(|_| n > 128) {
                        (pi, 128, 256)
                    } else if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi_sm, *bm_sm, *bn_sm) };
                    let pc = PcQ4Mm { m: *m, n: n32, k: *k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let (gx, gy) = if self.swap_mm { (n32.div_ceil(bn), m.div_ceil(bm)) } else { (m.div_ceil(bm), n32.div_ceil(bn)) };
                    meta.push((pi, gx, gy, 1, *bar));
                }
                PfStep::MmI8 { pi64, pi128, m, k, bar } => {
                    let use128 = n32 > 64 && pi128 != pi64;
                    let tile = if use128 { 128u32 } else { 64u32 };
                    let swap = self.swap_mm && n32 > 64;
                    let nt = n32.div_ceil(tile);
                    let nr = m.div_ceil(64);
                    let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
                    let pc = PcGemm { n_rows: *m, n_blocks: *k / 256, n_tok: n32, pad: u32::from(swap) };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((if use128 { *pi128 } else { *pi64 }, gx, gy, 1, *bar));
                }
                PfStep::GemvFallback { pi, push, gx, bar } => {
                    pushes.push(push.clone());
                    meta.push((*pi, *gx, n32, 1, *bar));
                }
                PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                    pushes.push(push.clone());
                    let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                    meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                }
                PfStep::OpScaled { pi, push, gx, n_mult, bar } => {
                    pushes.push(push.clone());
                    meta.push((*pi, *gx, n32 * *n_mult, 1, *bar));
                }
                PfStep::PairsOp { pi, per_tok_pairs, unpack_f16, bar } => {
                    let pairs = n32 * *per_tok_pairs;
                    pushes.push(q4_op_push(PF_OP_F32_TO_F16, pairs, *unpack_f16, 0, 0, 0, 0.0, 0.0));
                    meta.push((*pi, pairs.div_ceil(256), 1, 1, *bar));
                }
                PfStep::Gdn { pi, gdn_idx, bar } => {
                    let pc = PcQ4GdnChunk {
                        block: *gdn_idx,
                        n_v_heads: nv,
                        n_k_heads: nk,
                        conv_dim,
                        snap_stride: self.gdn_snap_stride,
                        n_tokens: if is_seg { 0 } else { n32 },
                    };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((*pi, nv, 2, if is_seg { n_segs } else { 1 }, *bar));
                }
                PfStep::Fa { pi, nax_pi, attn_idx, bar } => {
                    let pc = PcQ4QsaFa {
                        layer: *attn_idx,
                        ctx: self.ctx,
                        n_head: nh,
                        n_kv: nkv,
                        n_tokens: if is_seg { 0 } else { n32 },
                        scale: attn_scale,
                        mask_stride: 0,
                        tmask_stride: 0,
                    };
                    let use_nax = !is_seg && nax_pi.is_some();
                    let gx = if is_seg {
                        max_seg_len.div_ceil(32)
                    } else if use_nax {
                        n32.div_ceil(16)
                    } else {
                        n32.div_ceil(32)
                    };
                    let gz = if is_seg { n_segs } else { 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((if use_nax { nax_pi.unwrap() } else { *pi }, gx, nh, gz, *bar));
                }
                PfStep::MoeSort { pi, k_exp, n_exp, inv_off, bar } => {
                    pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, bn_moe, *inv_off, 0, 0.0, 0.0));
                    meta.push((*pi, 1, 1, 1, *bar));
                }
                PfStep::MoeMm { pipes_by_src, m, k, k_exp, bar, .. } => {
                    let (pi_tiny, pi_sm, pi_lg) = pipes_by_src[0];
                    let pi = if bn_moe == PF_MOE_BN_LARGE {
                        pi_lg
                    } else if bn_moe == PF_MOE_BN_TINY {
                        pi_tiny
                    } else {
                        pi_sm
                    };
                    let n_exp = match self.cfg.ffn {
                        Qwen35Ffn::Moe { n_expert, .. } => n_expert,
                        _ => 1,
                    };
                    let max_tiles = n_exp + (n32 * *k_exp) / bn_moe + 1;
                    let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((pi, m.div_ceil(128), max_tiles, 1, *bar));
                }
                PfStep::CopyLast { pi, dim, bar } => {
                    pushes.push(q4_op_push(PF_OP_COPY_LAST_RES, *dim, n32 - 1, 0, 0, 0, 0.0, 0.0));
                    meta.push((*pi, dim.div_ceil(256), 1, 1, *bar));
                }
            }
        }

        let mut items = Vec::with_capacity(meta.len());
        let mut layer = 0;
        for (&(pi, gx, gy, gz, bar), push) in meta.iter().zip(&pushes) {
            if let Some(saved) = self.replay_inputs.filter(|_| !is_seg && n <= 16) {
                let ops = self.recurrent_ops.get(layer);
                if replay && !ops.is_some_and(|ids| ids.contains(&pi)) { continue; }
                if ops.is_some_and(|ids| pi == ids[0]) {
                    // QKV is packed FP16, beta/alpha FP32. Capture before the
                    // convolution reuses scratch. Replaying copies only the prefix.
                    let qkv = conv_dim as u64 * 2;
                    let ba = nv as u64 * 8;
                    let base = layer as u64 * 16 * (qkv + ba);
                    for (src, off, bytes) in [(self.i_big0, base, qkv), (self.i_ba, base + 16*qkv, ba)] {
                        let len = n as u64 * bytes;
                        items.push(if replay {
                            Item::Copy(self.buf(saved), off, self.buf(src), 0, len)
                        } else {
                            Item::Copy(self.buf(src), 0, self.buf(saved), off, len)
                        });
                    }
                }
                if ops.is_some_and(|ids| pi == ids[2]) { layer += 1; }
            }
            items.push(Item::Dispatch3(&self.pipes[pi], push, gx, gy, gz, bar));
        }
        if let Some((slot, key)) = graph {
            let chain = gpu.record_chain(&items, batch)?;
            let secs = gpu.submit_chain(&chain)?;
            self.graphs.borrow_mut()[slot] = Some((key, chain));
            return Ok(secs);
        }
        items.chunks(batch).try_fold(0.0, |secs, chunk| Ok(secs + gpu.run_items(chunk, 1)?))
    }
}
