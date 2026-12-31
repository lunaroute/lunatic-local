//! The steps of a Qwen4 target pass that read or write one conversation's own state, apart from the work that is the
//! same for every token row. A pass over one conversation records them inline; a pass over several (`qwen4_lanes`)
//! records the common work once and these once per conversation, on views of the shared row buffers.

use super::*;

/// The conversation's state, then the buffers of the pass from the conversation's first row on.
#[derive(Clone)]
pub(super) struct StateBufs<'a> {
    pub frame: &'a Buf,
    pub gdn_state: &'a Buf,
    pub gdn_conv: &'a Buf,
    pub ple_conv: &'a Buf,
    pub kv: &'a Buf,
    pub idx_raw: &'a Buf,
    pub idx_pool: &'a Buf,
    /// Token rows per layer in `kv`, and four times those in `idx_pool`.
    pub kv_rows: u32,

    pub res_hc: &'a Buf,
    pub ple_normed: &'a Buf,
    pub ple_gated: &'a Buf,
    /// By recurrent layer.
    pub qkvz: Vec<&'a Buf>,
    pub ba: Vec<&'a Buf>,
    pub qkv_silu: &'a Buf,
    pub gb: &'a Buf,
    pub delta_out: &'a Buf,
    pub attn_q8: &'a Buf,
    pub attn_sa: &'a Buf,
    pub q_gate: &'a Buf,
    pub k_in: &'a Buf,
    pub v_in: &'a Buf,
    pub q_buf: &'a Buf,
    pub gate_buf: &'a Buf,
    pub idx_q: &'a Buf,
    pub idx_k: &'a Buf,
    pub idx_scores: &'a Buf,
    pub idx_sel: &'a Buf,
    pub part_o: &'a Buf,
    pub part_ml: &'a Buf,
    pub dummy: &'a Buf,
}

/// Shapes and choices that all of these steps share.
#[derive(Clone)]
pub(super) struct StateShape {
    pub hc_dim: u32,
    pub ple_conv_elems: u32,
    pub conv_dim: u32,
    pub conv_hist: u32,
    pub qkvz_dim: u32,
    pub gdn_conv_elems: u32,
    pub nk: u32,
    pub nv: u32,
    pub d_state: u32,
    pub gdn_snap_stride: u32,
    /// Verify passes leave the recurrent state alone, and a replay commits it.
    pub replay_f16: bool,
    pub nh: u32,
    pub nkv: u32,
    pub hd: u32,
    pub idx_h: u32,
    pub idx_hd: u32,
    pub top_blk: u32,
    pub qsa_dec_sk: u32,
    pub kv_fmt: Qwen4KvFmt,
    pub n_rot: u32,
    pub rope_base: f32,
    pub eps: f32,
    /// `qctx.exact`: no kernel that rounds otherwise than M=1.
    pub exact: bool,
    /// True when `n_conc_slots > 0`: stateful ops must use the multislot kernels, not read-only NAX verify.
    pub multislot: bool,
}

impl StateShape {
    fn nax(&self, gpu: &Gpu, m: u32) -> bool {
        !self.multislot && (2..=16).contains(&m) && !self.exact && kernels::qwen4::verify_nax_ok(gpu)
    }

    pub(super) fn fuse_conv_qk(&self, gpu: &Gpu, m: u32) -> bool {
        !self.multislot
            && !self.exact
            && (1..=16).contains(&m)
            && self.d_state == 128
            && self.conv_hist == 3
            && self.nv <= 128
            && self.conv_dim == (2 * self.nk + self.nv) * 128
            && kernels::qwen4::verify_nax_ok(gpu)
    }

    fn qsa(&self, op: u32, layer: u32, rows: u32) -> PcQ4Qsa {
        PcQ4Qsa {
            op,
            layer,
            ctx: rows,
            n_head: self.idx_h,
            n_kv: 1,
            hd: self.idx_hd,
            n_rot: self.n_rot,
            top_blk: self.top_blk,
            f0: self.eps,
            f1: self.rope_base,
        }
    }
}

/// The PLE layer's causal convolution, added to the residual streams.
pub(super) fn ple_conv_step(steps: &mut Vec<Q4Step>, pipes: &mut Vec<Pipe>, gpu: &Gpu, s: &StateShape, m: u32, b: &StateBufs, conv_w: &Buf, bar: bool) -> Result<()> {
    let p = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_PLE_CONV_ADD, m, b.ple_normed, conv_w, b.ple_conv, b.ple_gated, b.res_hc, b.frame)?);
    steps.push(q4_step(p, q4_op_push(Q4_OP_PLE_CONV_ADD, s.hc_dim, s.ple_conv_elems, 0, 0, 0, 0.0, 0.0), s.hc_dim.div_ceil(256), 1, bar));
    Ok(())
}

/// A recurrent layer between its input and output projections: convolution, norms, delta rule, gate.
/// `replay` commits the state of verified tokens instead, and so needs no output.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_state_steps(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    b: &StateBufs,
    gdn_idx: u32,
    [conv_w, ssm_dt, ssm_a, ssm_norm]: [&Buf; 4],
    replay: bool,
    wht128: bool,
) -> Result<()> {
    let (qkvz, ba) = (b.qkvz[gdn_idx as usize], b.ba[gdn_idx as usize]);
    let layer_conv_off = gdn_idx * s.conv_dim * s.conv_hist;
    if s.fuse_conv_qk(gpu, m) {
        let p_fused = push_pipe(
            pipes,
            kernels::qwen4::pipe_q4_gdn_conv_qk_gb_verify(
                gpu,
                m,
                qkvz,
                conv_w,
                b.gdn_conv,
                b.qkv_silu,
                ba,
                ssm_dt,
                ssm_a,
                b.gb,
                b.frame,
            )?,
        );
        let pc = kernels::qwen4::PcQ4GdnConvQk {
            conv_dim: s.conv_dim,
            layer_conv_off,
            qkvz_dim: s.qkvz_dim,
            gdn_conv_elems: s.gdn_conv_elems,
            nk: s.nk,
            nv: s.nv,
            flags: u32::from(replay),
            eps: s.eps,
        };
        steps.push(q4_step(p_fused, bytemuck::bytes_of(&pc).to_vec(), 2 * s.nk + s.nv + 1, 1, true));
    } else {
        let p_cs = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_CONV_SILU, m, qkvz, conv_w, b.gdn_conv, b.qkv_silu, b.dummy, b.frame)?);
        steps.push(q4_step(
            p_cs,
            q4_op_push(Q4_OP_GDN_CONV_SILU, s.conv_dim, layer_conv_off, s.qkvz_dim, s.gdn_conv_elems, 0, 0.0, 0.0),
            s.conv_dim.div_ceil(256),
            1,
            true,
        ));

        let last = if replay { b.frame } else { b.dummy };
        let p_qk = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, m, b.qkv_silu, ba, ssm_dt, ssm_a, b.gb, last)?);
        steps.push(q4_step(
            p_qk,
            q4_op_push(Q4_OP_GDN_QK_NORM_GB, s.nk, s.d_state, s.nv, s.conv_dim, replay as u32, s.eps, 0.0),
            2 * s.nk + 1,
            m,
            true,
        ));
    }

    // Verify passes only read the state when a replay commits it afterwards. The fused kernel does not
    // round the state to F16 after each token as M=1 decode does, so two tokens, where every other
    // kernel agrees with M=1 to FP32 rounding, keep the one that does.
    if s.nax(gpu, m) && m > 2 && s.replay_f16 && s.d_state == 128 && !replay {
        let p = kernels::qwen4::pipe_q4_gdn_verify_nax_opt(gpu, m, wht128, b.qkv_silu, b.gb, b.gdn_state, b.frame, qkvz, ssm_norm, b.attn_q8, b.attn_sa)?;
        let pc = kernels::qwen4::PcQ4GdnVerify {
            block: gdn_idx,
            n_v_heads: s.nv,
            n_k_heads: s.nk,
            z_stride: s.qkvz_dim,
            conv_dim: s.conv_dim,
            snap_stride: s.gdn_snap_stride,
            eps: s.eps,
        };
        steps.push(q4_step(push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), s.nv, 1, true));
        return Ok(());
    }
    let p_dr = push_pipe(pipes, pipe_q4_gdn(gpu, m, b.qkv_silu, b.gb, b.gdn_state, b.delta_out, b.frame)?);
    let pc = PcQ4Gdn {
        block: gdn_idx,
        n_v_heads: s.nv,
        n_k_heads: s.nk,
        s_v: s.d_state,
        conv_dim: s.conv_dim,
        snap_stride: s.gdn_snap_stride,
    };
    steps.push(q4_step(p_dr, bytemuck::bytes_of(&pc).to_vec(), s.nv, 4, true));
    if !replay {
        let p_ng = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_NORM_GATE_Q, m, b.delta_out, qkvz, ssm_norm, b.attn_q8, b.attn_sa, b.dummy)?);
        steps.push(q4_step(
            p_ng,
            q4_op_push(Q4_OP_GDN_NORM_GATE_Q, s.d_state, s.nv, s.conv_dim, s.qkvz_dim, if wht128 { 4 } else { 0 }, s.eps, 0.0),
            s.nv,
            m,
            true,
        ));
    }
    Ok(())
}

/// Wave-split replay helpers so `cmd_replay_ssm` can run all GDN layers in parallel across 1 barrier
/// (2 barriers without `SPEC_0 == 10` fusion, instead of ~102 serial barriers) using per-layer `qkv_silu` / `gb` views.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_replay_conv_qk_step(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    b: &StateBufs,
    gdn_idx: u32,
    conv_w: &Buf,
    ssm_dt: &Buf,
    ssm_a: &Buf,
    qkv_silu: &Buf,
    gb: &Buf,
    bar: bool,
) -> Result<()> {
    let (qkvz, ba) = (b.qkvz[gdn_idx as usize], b.ba[gdn_idx as usize]);
    let layer_conv_off = gdn_idx * s.conv_dim * s.conv_hist;
    let p_fused = push_pipe(
        pipes,
        kernels::qwen4::pipe_q4_gdn_conv_qk_gb_verify(
            gpu,
            m,
            qkvz,
            conv_w,
            b.gdn_conv,
            qkv_silu,
            ba,
            ssm_dt,
            ssm_a,
            gb,
            b.frame,
        )?,
    );
    let pc = kernels::qwen4::PcQ4GdnConvQk {
        conv_dim: s.conv_dim,
        layer_conv_off,
        qkvz_dim: s.qkvz_dim,
        gdn_conv_elems: s.gdn_conv_elems,
        nk: s.nk,
        nv: s.nv,
        flags: 1,
        eps: s.eps,
    };
    steps.push(q4_step(p_fused, bytemuck::bytes_of(&pc).to_vec(), 2 * s.nk + s.nv + 1, 1, bar));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_replay_conv_step(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    b: &StateBufs,
    gdn_idx: u32,
    conv_w: &Buf,
    qkv_silu: &Buf,
    bar: bool,
) -> Result<()> {
    let qkvz = b.qkvz[gdn_idx as usize];
    let p_cs = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_CONV_SILU, m, qkvz, conv_w, b.gdn_conv, qkv_silu, b.dummy, b.frame)?);
    let layer_conv_off = gdn_idx * s.conv_dim * s.conv_hist;
    steps.push(q4_step(
        p_cs,
        q4_op_push(Q4_OP_GDN_CONV_SILU, s.conv_dim, layer_conv_off, s.qkvz_dim, s.gdn_conv_elems, 0, 0.0, 0.0),
        s.conv_dim.div_ceil(256),
        1,
        bar,
    ));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_replay_qk_step(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    m_grid: u32,
    b: &StateBufs,
    gdn_idx: u32,
    ssm_dt: &Buf,
    ssm_a: &Buf,
    qkv_silu: &Buf,
    gb: &Buf,
    bar: bool,
) -> Result<()> {
    let ba = b.ba[gdn_idx as usize];
    let p_qk = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, m, qkv_silu, ba, ssm_dt, ssm_a, gb, b.frame)?);
    steps.push(q4_step(
        p_qk,
        q4_op_push(Q4_OP_GDN_QK_NORM_GB, s.nk, s.d_state, s.nv, s.conv_dim, 1, s.eps, 0.0),
        2 * s.nk + 1,
        m_grid,
        bar,
    ));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_replay_delta_step(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    b: &StateBufs,
    gdn_idx: u32,
    qkv_silu: &Buf,
    gb: &Buf,
    bar: bool,
) -> Result<()> {
    let p_dr = push_pipe(
        pipes,
        kernels::qwen4::pipe_q4_gdn_state_only(gpu, m, qkv_silu, gb, b.gdn_state, b.delta_out, b.frame)?,
    );
    let pc = PcQ4Gdn {
        block: gdn_idx,
        n_v_heads: s.nv,
        n_k_heads: s.nk,
        s_v: s.d_state,
        conv_dim: s.conv_dim,
        snap_stride: s.gdn_snap_stride,
    };
    steps.push(q4_step(p_dr, bytemuck::bytes_of(&pc).to_vec(), s.nv, 4, bar));
    Ok(())
}

/// Add the verified tokens' index keys to the ring and the pool.
pub(super) fn idx_commit_step(steps: &mut Vec<Q4Step>, pipes: &mut Vec<Pipe>, gpu: &Gpu, s: &StateShape, m: u32, b: &StateBufs, qsa_idx: u32, idx_norms: &Buf, bar: bool) -> Result<()> {
    let d = b.dummy;
    let p = push_pipe(pipes, pipe_q4_qsa(gpu, QSA_OP_IDX_PREP, m, b.idx_q, b.idx_k, idx_norms, b.idx_raw, b.idx_pool, d, d, b.frame)?);
    let pc = PcQ4Qsa { n_head: 0, ..s.qsa(QSA_OP_IDX_PREP, qsa_idx, b.kv_rows) };
    steps.push(q4_step(p, bytemuck::bytes_of(&pc).to_vec(), 1, 1, bar));
    Ok(())
}

/// An attention layer between its input and output projections: norms and rotation, cache rows, the choice of blocks
/// (`need_idx_q`: the context may exceed what attention reads whole), attention and gate. `kv_done`: the keys and values
/// of these tokens are in the caches already.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_state_steps(
    steps: &mut Vec<Q4Step>,
    pipes: &mut Vec<Pipe>,
    gpu: &Gpu,
    s: &StateShape,
    m: u32,
    b: &StateBufs,
    qsa_idx: u32,
    qk_norms: &Buf,
    idx_norms: &Buf,
    need_idx_q: bool,
    kv_done: bool,
    wht128: bool,
) -> Result<()> {
    let d = b.dummy;
    let bytes = |pc: &PcQ4Qsa| bytemuck::bytes_of(pc).to_vec();
    let rows = b.kv_rows;
    let p_prep = push_pipe(pipes, pipe_q4_qsa_kv(gpu, QSA_OP_PREP, m, s.kv_fmt, b.q_gate, b.k_in, b.v_in, qk_norms, b.q_buf, b.gate_buf, b.kv, b.frame)?);
    let main = |op: u32| PcQ4Qsa { n_head: s.nh, n_kv: s.nkv, hd: s.hd, ..s.qsa(op, qsa_idx, rows) };
    steps.push(q4_step(p_prep, bytes(&main(QSA_OP_PREP)), if kv_done { s.nh } else { s.nh + s.nkv }, m, true));
    let eff_idx_h = if need_idx_q { s.idx_h } else { 0 };
    let gx_ip = if kv_done { eff_idx_h } else { eff_idx_h + 1 };
    if gx_ip > 0 {
        let p_ip = push_pipe(pipes, pipe_q4_qsa(gpu, QSA_OP_IDX_PREP, m, b.idx_q, b.idx_k, idx_norms, b.idx_raw, b.idx_pool, d, d, b.frame)?);
        let pc = PcQ4Qsa { n_head: eff_idx_h, ..s.qsa(QSA_OP_IDX_PREP, qsa_idx, rows) };
        steps.push(q4_step(p_ip, bytes(&pc), gx_ip, m, false));
    }

    // Sparse indexer score (batched across M in 1 warp -> 1x idx_pool read!) + 3-pass zero-skip radix top-512!
    if need_idx_q {
        let nax = s.nax(gpu, m) && s.idx_h == 4 && s.idx_hd == 128;
        let p_is = if nax {
            kernels::qwen4::pipe_q4_idx_score_verify_nax(gpu, m, b.idx_q, b.idx_pool, b.idx_scores, b.frame)?
        } else {
            pipe_q4_qsa(gpu, QSA_OP_IDX_SCORE, m, b.idx_q, b.idx_pool, b.idx_scores, d, d, d, d, b.frame)?
        };
        let p_is = push_pipe(pipes, p_is);
        let pc_is = PcQ4Qsa { f0: 0.0, f1: 1.0 / (s.idx_hd as f32).sqrt(), ..s.qsa(QSA_OP_IDX_SCORE, qsa_idx, rows) };
        let p_it = push_pipe(pipes, pipe_q4_qsa(gpu, QSA_OP_IDX_TOPK, m, b.idx_scores, b.idx_sel, d, d, d, d, d, b.frame)?);
        let pc_it = PcQ4Qsa { f0: 0.0, f1: 0.0, ..s.qsa(QSA_OP_IDX_TOPK, qsa_idx, rows) };
        steps.push(q4_step(p_is, bytes(&pc_is), (rows / 4).div_ceil(if nax { 32 } else { 8 }), 1, true));
        steps.push(q4_step(p_it, bytes(&pc_it), 1, m, true));
    }

    // Split-K (SK=8) GQA-8 XMX Decode Attention (8x less KV reads + 32x fewer barriers!) + Reduce/Gate/Quant!
    // Under `QWEN4_EXACT_VERIFY=1` (`s.exact`), fall back to `QSA_OP_ATTN_GATE_Q` which skips non-ancestor tree slots
    // in sequential order and matches M=1 reduction order bit-for-bit.
    if !s.exact && ((gpu.coopmat.supported && gpu.coopmat.f16_m == 8) || (s.hd == 256 && use_qsa_wave32(gpu))) {
        let p_dec0 = if s.nax(gpu, m) && s.nh == 8 * s.nkv && s.hd == 256 {
            kernels::qwen4::pipe_q4_qsa_dec_nax_m(gpu, m, s.kv_fmt, b.q_buf, b.kv, b.idx_sel, b.part_o, b.part_ml, b.frame)?
        } else {
            pipe_q4_qsa_dec_xmx(gpu, 0, s.kv_fmt, b.q_buf, b.kv, b.idx_sel, b.part_o, b.part_ml, b.frame)?
        };
        let p_dec0 = push_pipe(pipes, p_dec0);
        let p_dec1 = push_pipe(pipes, pipe_q4_qsa_dec_xmx(gpu, if wht128 { 2 } else { 1 }, s.kv_fmt, b.gate_buf, b.part_o, b.part_ml, b.attn_q8, b.attn_sa, b.frame)?);
        let pc = PcQ4QsaDecXmx {
            layer: qsa_idx,
            ctx: rows,
            n_head: s.nh,
            n_kv: s.nkv,
            top_blk: s.top_blk,
            split_k: s.qsa_dec_sk,
            scale: 1.0 / (s.hd as f32).sqrt(),
        };
        let q_blks = (s.nh / s.nkv).div_ceil(8);
        steps.push(q4_step(p_dec0, bytemuck::bytes_of(&pc).to_vec(), s.qsa_dec_sk, m * s.nkv * q_blks, true));
        steps.push(q4_step(p_dec1, bytemuck::bytes_of(&pc).to_vec(), s.nh, m, true));
    } else {
        let gate_op = if wht128 { kernels::qwen4::QSA_OP_ATTN_GATE_WHT_Q } else { QSA_OP_ATTN_GATE_Q };
        let p_att = push_pipe(pipes, pipe_q4_qsa_kv(gpu, gate_op, m, s.kv_fmt, b.q_buf, b.gate_buf, b.kv, b.idx_sel, d, b.frame, b.attn_q8, b.attn_sa)?);
        let pc = PcQ4Qsa { f0: 1.0 / (s.hd as f32).sqrt(), f1: 0.0, ..main(gate_op) };
        steps.push(q4_step(p_att, bytes(&pc), s.nh, m, true));
    }
    Ok(())
}
