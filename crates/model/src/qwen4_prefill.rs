//! XMX Cooperative Matrix (`VK_KHR_cooperative_matrix`) batched prefill engine for Qwen4 (`qwen4exp`).
//!
//! Shares all already-uploaded GPU weight buffers and KV/GDN/PLE state buffers with `Qwen4Gpu`,
//! allocating only ~102 MiB of prefill scratch for chunks up to `PF_CHUNK = 512` tokens.

use crate::moe_stream::{ModelMoeStreamer, PrefillMoeSource};
use crate::qwen4::Qwen4Config;
use crate::qwen4_gpu::{BlockW, DenseW, ExpsW, MixerW, MtpW};
use anyhow::{ensure, Result};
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
/// Minimum prefill chunk tokens to use M5+ 2-pass INT8 NAX dense GEMM (below this, weight repack outweighs speedup).
const PF_INT8_MIN_N: usize = 256;

/// M5+ INT8 NAX dense prefill group sizes `(kgrp_norm, kgrp_gate)`: `0` = per-row full-K, `256`/`512` = K-group.
/// `LUNATIC_PF_INT8=0` disables; `256`/`512`/`mix` select group sizes.
fn pf_int8_kgrps(gpu: &Gpu) -> Option<(u32, u32)> {
    if !prefill_nax_ok(gpu) {
        return None;
    }
    match std::env::var("LUNATIC_PF_INT8").ok().as_deref() {
        Some("0" | "false" | "off") => None,
        Some("256") => Some((256, 256)),
        Some("512") => Some((512, 512)),
        Some("mix" | "hybrid") => Some((0, 256)),
        _ => Some((0, 0)),
    }
}

/// M5+ INT8 NAX hyper-connection (`hc_down` + `hc_up`) K-group size for `hc_down`:
/// `None` disables HC INT8; `Some(0)` = full-K, `Some(2048)` = per-stream, `Some(512)` = 512-group.
/// `LUNATIC_PF_INT8_HC=0|off` disables; `512` / `2048` / `1` override.
fn pf_int8_hc_kgrp(gpu: &Gpu) -> Option<u32> {
    if pf_int8_kgrps(gpu).is_none() {
        return None;
    }
    match std::env::var("LUNATIC_PF_INT8_HC").ok().as_deref() {
        Some("0" | "false" | "off") => None,
        Some("512") => Some(512),
        Some("2048") => Some(2048),
        _ => Some(0),
    }
}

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

/// M5+ 2-pass INT8xINT8->INT32 NAX dense GEMM pipelines attached to an eligible `PfStep::Mm`.
struct Int8Mm {
    pi_repack: usize,
    pi_quant_x: Option<usize>,
    pi_matmul: usize,
    /// Optional companion HC inject-only pipeline (dispatched with `bar = false` alongside `M = lr` main tile).
    pi_inj: Option<usize>,
    tm: u32,
    tn: u32,
    kgrp: u32,
    repack_m: u32,
    matmul_m: u32,
    pad: u32,
    min_n: usize,
    repack_bar: bool,
}

/// M5+ INT8 NAX MoE dispatch parameters attached to an eligible `PfStep::Moe`.
#[derive(Clone, Copy)]
struct Int8Moe {
    pi_quant: Option<usize>,
    pi_moe: usize,
    is_gu: bool,
    q_bar: bool,
}

/// Metal-only pipelines targeting contiguous multi-lane recurrent state buffers for 1-pass segmented cold-lane admission.
#[cfg(target_os = "macos")]
struct LaneWritePipes {
    /// `(trunk_step_idx, pipe_idx)` for each `PF_OP_PLE_CONV_ADD` step.
    ple_conv: Vec<(usize, usize)>,
    /// `gdn_idx -> pipe_idx` for `qwen4_pf_ops_nax` `SPEC_0 == 2` bound to `gdn_conv_all`.
    gdn_conv: Vec<usize>,
    /// `gdn_idx -> pipe_idx` for `qwen4_gdn_nax` `SPEC_0 == 1` bound to `gdn_state_all`.
    gdn_scan: Vec<usize>,
    gdn_state_stride_elems: u32,
    gdn_conv_stride_elems: u32,
    ple_conv_stride_elems: u32,
}

/// Dynamic prefill dispatch descriptor (resolved for actual chunk size `n` at submit time).
enum PfStep {
    /// CoopMat dense GEMM: optional wider tile `(pi_lg, bm_lg, bn_lg)` when `n > 512`;
    /// `adaptive_sk` uses `PF_SPLIT_K` for `n <= 512` and `1` for `n > 512`.
    Mm { pi: usize, pi_lg: usize, int8: Option<Int8Mm>, m: u32, k: u32, bm: u32, bn: u32, bm_lg: u32, bn_lg: u32, sk: u32, adaptive_sk: bool, hc: u32, n_mult: u32, bar: bool },
    /// Grouped MoE CoopMat: `pipes_by_src[0 = SlotPool, 1 = StagePing, 2 = StagePong] = (pi16, pi32, pi64)`.
    /// Optional `int8_moe` uses M5+ INT8 NAX when `!is_seg && n >= 512`.
    Moe {
        layer_idx: usize,
        pipes_by_src: [(usize, usize, usize); 3],
        int8_moe: Option<Int8Moe>,
        m: u32,
        k: u32,
        k_exp: u32,
        bm: u32,
        bar: bool,
    },
    /// Chunkwise GDN: (pipe, optional FP16-out pipe for `!is_seg && n >= PF_INT8_MIN_N`, gdn_idx, bar);
    /// with `solve`, the block solve that precedes the scan on M5+.
    Gdn { pi: usize, pi_f16: Option<usize>, solve: bool, gdn_idx: u32, bar: bool },
    /// CoopMat QSA FlashAttention-2 (dense `BR=32` when `pos0+n <= 2050`; O(1)-in-L GQA-8 Gather Sparse XMX past 2050).
    QsaFa {
        pi_dense: usize,
        pi_sparse: usize,
        /// On M5+ stages the queries for `pi_sparse` and `pi_dense`, which then take the same push constants and grid. But for
        /// the last layer it also prepares them, the gates, the keys and the values.
        pi_stage: Option<usize>,
        /// Optional M5+ 1-scale blocked INT8 QSA attention `(pi_repack, pi_sparse_1s, pi_dense_1s)` using dead `i_big0`.
        pi_qsa_1s: Option<(usize, usize, usize)>,
        pi_iq_mm: usize,
        pi_iq_mm_lg: usize,
        iq_nax: bool,
        iq_m: u32,
        iq_k: u32,
        pi_iq_prep: usize,
        pi_idx_sc: usize,
        /// Optional M5+ INT8 block indexer `(pi_code, pi_score)` using scratch aliased inside dead `i_med0`.
        pi_idx_i8: Option<(usize, usize)>,
        pi_idx_top: usize,
        pi_idx_union: usize,
        qsa_idx: u32,
        bar: bool,
    },
    /// GDN_CONV_SILU on M5+, in blocks of tokens
    GdnConv { pi: usize, gdn_idx: u32, push: Vec<u8>, gx: u32, bar: bool },
    /// Fixed push with gy = n (or 1): (pipe, push, gx, gy_is_n, bar)
    Op { pi: usize, push: Vec<u8>, gx: u32, gy_is_n: bool, bar: bool },
    /// Same as `Op`, switching to `pi_i8` (with `gx_i8`) when `!is_seg && n >= min_n`.
    OpI8 { pi: usize, pi_i8: usize, push: Vec<u8>, gx: u32, gx_i8: u32, gy_is_n: bool, min_n: usize, bar: bool },
    /// HC_LO_SILU_F16: needs N in push a4 and adaptive split_k in push a3 (skipped when fused into INT8 hc_down)
    HcLo { pi: usize, lr: u32, stride: u32, hc: u32, inv_hc: f32, fused_int8: bool, bar: bool },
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
    cached_mode: u8, // 0=full, 1=skip_last_tail, 2=verify_all_rows, 3=segmented_ro, 4=last_token_ffn_only
    cached_sparse_key: u32,
    cached_seg_key: (u32, u32, u32, u32), // (n_segs, max_seg_len, max_seg_pcount, max_seg_grp); all 0 when non-segmented
    allow_sparse: bool,
    qsa_nax: bool,
    gdn_scan_gy: u32,
    cached_cmd: Option<RecordedCmd>,
    ple_step_idx: Option<usize>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    cached_ple_cut: usize,
    last_layer_kv_done_idx: Option<usize>,
    last_layer_ffn_idx: Option<usize>,
    last_layer_res_bf16: bool,
    i_res_hc_m1: usize,
    i_ttab: usize,
    i_attn_out: usize,
    i_pf_inj_inv: usize,
    // Indices into `bufs`
    pub i_pf_res_hc: usize,
    pub i_pf_tok_emb: usize,
    pub i_pf_ple_emb: usize,
    pub i_pf_frame: usize,
    i_big2: usize,
    #[cfg(target_os = "macos")]
    i_big0: usize,
    #[cfg(target_os = "macos")]
    i_big1: usize,
    #[cfg(target_os = "macos")]
    i_gb: usize,
    #[cfg(target_os = "macos")]
    gdn_scratch: Option<(usize, usize)>,
    #[cfg(target_os = "macos")]
    gdn_f16: bool,
    #[cfg(target_os = "macos")]
    gdn_fast: bool,
    #[cfg(target_os = "macos")]
    ple_conv_steps: Vec<(usize, usize)>,
    #[cfg(target_os = "macos")]
    gdn_conv_w: Vec<(u32, usize)>,
    #[cfg(target_os = "macos")]
    lane_write: Option<LaneWritePipes>,
    // Shared config params for dynamic push building
    ctx: u32,
    n_cap: usize,
    chunk_override: Option<usize>,
    big0_bytes: usize,
    n_expert: u32,
    e: usize,
    hc: usize,
    hc_dim: usize,
    sub_elem_bytes: usize,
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
        kv_fmt: Qwen4KvFmt,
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
        // Attention keeps its queries and gates in big0, then each alone in big1 and big2.
        let big0_elems = (n_cap * qkvz_dim.max(hc_dim).max(2 * nh * hd)).max((n_cap * k_exp + 64) * e.div_ceil(2));
        let big0_bytes = big0_elems * 4;
        let i_big0 = alloc_f32(&mut bufs, gpu, big0_elems)?;
        // The M5+ GDN kernels keep their scratch behind the FP16 qkv in big1 and behind the FP32 output in big2, which
        // have room for it but in small chunks: a read-only batch (at most 512 tokens) starts a block per segment.
        let gdn_nax = d_state == 128 && nv % nk == 0 && verify_nax_ok(gpu);
        let gdn_fast = gdn_nax
            && !matches!(std::env::var("LUNATIC_GDN_FAST").ok().as_deref(), Some("0" | "false" | "off"));
        let gdn_out_f16 = gdn_fast
            && !matches!(std::env::var("LUNATIC_GDN_OUT_F16").ok().as_deref(), Some("0" | "false" | "off"));
        let gdn_scan_gy = if gdn_fast { 4u32 } else { kernels::Q4_GDN_CHUNK_GY };
        let (seg_tokens, segs) = (n_cap.min(512), n_cap.min(PF_MAX_SEGS));
        let (gdn_keys, gdn_sols) = if gdn_nax {
            gdn_nax_scratch(nk, nv, n_cap.div_ceil(GDN_NAX_BLOCK).max((seg_tokens + 15 * segs) / 16 + 1))
        } else {
            (0, 0)
        };
        let (gdn_keys_off, gdn_sols_off) = ((n_cap * conv_dim * 2) as u64, (n_cap * val_dim * 4) as u64);
        // The same for the sparse attention's staged queries, behind the FP32 ones in big1.
        let qsa_nax = allow_sparse && nh == nkv * 8 && hd == 256 && idx_h == 4 && idx_hd == 128 && qsa_nax_ok(gpu);
        let (qsa_q_off, qsa_q) = ((n_cap * nh * hd * 4) as u64, if qsa_nax { qsa_nax_scratch(nkv, n_cap.div_ceil(4)) } else { 0 });
        let i_big1 = alloc_bytes(&mut bufs, gpu, ((n_cap * conv_dim.max(hc_dim).max(nh * hd) * 4) as u64).max(gdn_keys_off + gdn_keys).max(qsa_q_off + qsa_q))?;
        let i_big2 = alloc_bytes(&mut bufs, gpu, ((n_cap * hc_dim.max((k_exp * n_ff).div_ceil(2)).max(nh * hd) * 4) as u64).max(gdn_sols_off + gdn_sols))?;
        let gdn_scratch = if gdn_nax {
            // In `bufs`, as the pipelines need the views to live on.
            let views = [gpu.subview(&bufs[i_big1], gdn_keys_off, gdn_keys)?, gpu.subview(&bufs[i_big2], gdn_sols_off, gdn_sols)?];
            bufs.extend(views);
            Some((bufs.len() - 2, bufs.len() - 1))
        } else {
            None
        };
        let i_qsa_q = if qsa_nax {
            let view = gpu.subview(&bufs[i_big1], qsa_q_off, qsa_q)?;
            bufs.push(view);
            Some(bufs.len() - 1)
        } else {
            None
        };
        let i_med0 = alloc_bytes(
            &mut bufs,
            gpu,
            ((n_cap * k_exp + 64) * n_ff * 2)
                .max((n_cap + 64) * (nh * hd).max(val_dim).max(cfg.ple_emb_dim() as usize) * 2) as u64,
        )?;
        // Optional M5+ INT8 block indexer scratch `(codes, scales)` aliased inside dead `i_med0` (0 B extra VRAM!).
        let idx_i8_scratch: Option<(usize, usize)> = if qsa_nax
            && qsa_nax_int8_ok(gpu)
            && !matches!(std::env::var("LUNATIC_IDX_INT8").ok().as_deref(), Some("0" | "false" | "off"))
        {
            let k_pad = ((ctx / 4) as usize).next_multiple_of(32);
            let q_pad = n_cap.next_multiple_of(16) * idx_h;
            let sz_codes = (((k_pad + q_pad) * idx_hd) as u64).next_multiple_of(256);
            let sz_scales = (((k_pad + q_pad) * 4) as u64).next_multiple_of(256);
            if bufs[i_med0].size >= sz_codes + sz_scales {
                let v0 = gpu.subview(&bufs[i_med0], 0, sz_codes)?;
                let v1 = gpu.subview(&bufs[i_med0], sz_codes, sz_scales)?;
                bufs.extend([v0, v1]);
                let n = bufs.len();
                Some((n - 2, n - 1))
            } else {
                None
            }
        } else {
            None
        };
        let use_idx_bitmap = cfg!(target_os = "macos")
            && (ctx / 4) <= 57_344
            && !matches!(std::env::var("LUNATIC_IDX_BITMAP").ok().as_deref(), Some("0" | "false" | "off"));
        let allow_moe_reuse_x = !matches!(std::env::var("LUNATIC_MOE_REUSE_X").ok().as_deref(), Some("0" | "false" | "off"));
        let use_qsa_1scale = qsa_nax
            && matches!(kv_fmt, Qwen4KvFmt::Q8 | Qwen4KvFmt::Nvfp4)
            && qsa_nax_int8_ok(gpu)
            && !matches!(std::env::var("LUNATIC_QSA_INT8").ok().as_deref(), Some("0" | "false" | "off"));
        // On M5+ the feed-forward half adds the mixer's output (`i_attn_out`, F16 there) to the streams along with its own,
        // so its shared expert's output and its injection weights go elsewhere.
        let ops_nax = gpu.has_nax() && e == 2048 && hc == 4 && k_exp == 8;
        let sub_mode = u32::from(ops_nax); // F16 or FP32
        let i_attn_out = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_sh_out = if ops_nax { i_big1 } else { i_attn_out };
        let i_ffn_inj = if ops_nax { alloc_f32(&mut bufs, gpu, n_cap * hc + n_cap * k_exp)? } else { i_pf_inj_inv };
        let i_k_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(2 * n_ff_sh))?;
        let i_v_in = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(n_ff_sh))?;
        let i_sh_mid_f16 = alloc_bytes(&mut bufs, gpu, ((n_cap + 64) * n_ff_sh * 2) as u64)?;
        let any_pf_cur_wht = blocks.iter().any(|b| {
            let mix_wht = match &b.mixer {
                MixerW::Gdn { w_qkvz, .. } => w_qkvz.wht128,
                MixerW::Qsa { w_q, w_k, w_v, .. } => w_q.wht128 || w_k.wht128 || w_v.wht128,
            };
            let sh_wht = b.w_sh_gate_up.as_ref().map_or(b.w_sh_gate.wht128 || b.w_sh_up.wht128, |w| w.wht128);
            mix_wht || sh_wht
        });
        let i_pf_cur_wht_f16 = if any_pf_cur_wht {
            alloc_bytes(&mut bufs, gpu, (n_cap * e * 2) as u64)?
        } else {
            i_pf_cur_f16
        };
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
        let i_ones_ws = {
            let ones = vec![1.0f32; n_exp.max(1)];
            let b = gpu.alloc((ones.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&ones))?;
            bufs.push(b);
            bufs.len() - 1
        };

        // Optional M5+ INT8 NAX dense prefill scratch (only allocated on Apple10+ when eligible Q8_0 projections exist).
        let int8_kgrps = pf_int8_kgrps(gpu);
        let int8_hc_kgrp = pf_int8_hc_kgrp(gpu);
        let gdn_out_bytes = ((n_cap * val_dim * 4) as u64).next_multiple_of(256);
        let mut int8_disjoint_from_gdn_out = false;
        let int8_scratch: Option<(usize, usize, usize, usize)> = if let Some((kn, kg)) = int8_kgrps {
            let mut max_w_elems = 0usize;
            let mut max_w_sc = 0usize;
            let mut max_k = 0usize;
            let mut max_x_sc = 0usize;
            let mut consider = |w: &DenseW, kgrp: u32, min_rows: u32| {
                if w.rows >= min_rows && mm_prefill_int8_nax_supported(gpu, w.canon, 0, w.rows, w.k, kgrp) {
                    let n_grp = if kgrp == 0 { 1 } else { (w.k / kgrp) as usize };
                    max_w_elems = max_w_elems.max(w.rows as usize * w.k as usize);
                    max_w_sc = max_w_sc.max(w.rows as usize * n_grp);
                    max_k = max_k.max(w.k as usize);
                    max_x_sc = max_x_sc.max(n_cap * n_grp);
                }
            };
            for blk in blocks {
                if let Some(khc) = int8_hc_kgrp {
                    consider(&blk.w_hc_attn_down, khc, 64);
                    consider(&blk.w_hc_ffn_down, khc, 64);
                    consider(&blk.w_hc_attn_up, 0, 64);
                    consider(&blk.w_hc_ffn_up, 0, 64);
                }
                match &blk.mixer {
                    MixerW::Gdn { w_qkvz, w_ba, w_out, .. } => {
                        consider(w_qkvz, kn, 1024);
                        consider(w_ba, kn, 64);
                        consider(w_out, kg, 1024);
                    }
                    MixerW::Qsa { w_q, w_k, w_v, w_out, .. } => {
                        consider(w_q, kn, 1024);
                        consider(w_k, kn, 64);
                        consider(w_v, kn, 64);
                        consider(w_out, kg, 1024);
                    }
                }
                if let Some(ref w_gu) = blk.w_sh_gate_up {
                    consider(w_gu, kn, 1024);
                }
                consider(&blk.w_sh_down, kg, 1024);
            }
            if max_w_elems > 0 {
                // Alias INT8 scratch inside `i_big2` (128 MiB at n_cap=4096) so INT8 dense prefill adds 0 B extra VRAM!
                // Place it past `gdn_out` (`[0..64 MiB)`) when it fits (`64 + 56.5 = 120.5 <= 128 MiB`), enabling
                // fused `gdn_norm_gate_i8_nax` to read `gdn_out` and write `x_i8` directly in one pass!
                let sz_wi8 = (max_w_elems as u64).max(4).next_multiple_of(256);
                let sz_wsc = ((max_w_sc * 4) as u64).max(4).next_multiple_of(256);
                let sz_xi8 = ((n_cap * max_k) as u64).max(4).next_multiple_of(256);
                let sz_xsc = ((max_x_sc * 4) as u64).max(4).next_multiple_of(256);
                let need_total = sz_wi8 + sz_wsc + sz_xi8 + sz_xsc;
                if bufs[i_big2].size >= gdn_out_bytes + need_total {
                    int8_disjoint_from_gdn_out = true;
                    let base = gdn_out_bytes;
                    let v0 = gpu.subview(&bufs[i_big2], base, sz_wi8)?;
                    let v1 = gpu.subview(&bufs[i_big2], base + sz_wi8, sz_wsc)?;
                    let v2 = gpu.subview(&bufs[i_big2], base + sz_wi8 + sz_wsc, sz_xi8)?;
                    let v3 = gpu.subview(&bufs[i_big2], base + sz_wi8 + sz_wsc + sz_xi8, sz_xsc)?;
                    bufs.extend([v0, v1, v2, v3]);
                    let n = bufs.len();
                    Some((n - 4, n - 3, n - 2, n - 1))
                } else if bufs[i_big2].size >= need_total {
                    let v0 = gpu.subview(&bufs[i_big2], 0, sz_wi8)?;
                    let v1 = gpu.subview(&bufs[i_big2], sz_wi8, sz_wsc)?;
                    let v2 = gpu.subview(&bufs[i_big2], sz_wi8 + sz_wsc, sz_xi8)?;
                    let v3 = gpu.subview(&bufs[i_big2], sz_wi8 + sz_wsc + sz_xi8, sz_xsc)?;
                    bufs.extend([v0, v1, v2, v3]);
                    let n = bufs.len();
                    Some((n - 4, n - 3, n - 2, n - 1))
                } else {
                    int8_disjoint_from_gdn_out = true;
                    let i_wi8 = alloc_bytes(&mut bufs, gpu, sz_wi8)?;
                    let i_wsc = alloc_f32(&mut bufs, gpu, max_w_sc)?;
                    let i_xi8 = alloc_bytes(&mut bufs, gpu, sz_xi8)?;
                    let i_xsc = alloc_f32(&mut bufs, gpu, max_x_sc)?;
                    Some((i_wi8, i_wsc, i_xi8, i_xsc))
                }
            } else {
                None
            }
        } else {
            None
        };
        let kgrp_norm = int8_kgrps.map(|(kn, _)| kn);
        let kgrp_gate = int8_kgrps.map(|(_, kg)| kg);

        // Optional M5+ register-fed INT8 MoE scratch aliased at offset 0 of `i_big2` (100% dead during MoE; 0 B extra VRAM!).
        // `LUNATIC_MOE_INT8`: 0=off, 1=gate_up, 2=down, 3=both (default 3 on Apple10+ when INT8 prefill is enabled).
        let moe_int8_mask: u32 = if int8_kgrps.is_some() {
            match std::env::var("LUNATIC_MOE_INT8").ok().as_deref() {
                Some("0" | "false" | "off") => 0,
                Some("1") => 1,
                Some("2") => 2,
                _ => 3,
            }
        } else {
            0
        };
        let mut moe_i8_disjoint_from_int8 = false;
        let moe_i8_scratch: Option<(usize, usize)> = if moe_int8_mask != 0 && e % 256 == 0 && n_ff % 256 == 0 {
            let sz_mxi8 = ((((n_cap * k_exp + 64) * n_ff).max(n_cap * e)) as u64).next_multiple_of(256);
            let sz_mxsc = ((((n_cap * k_exp + 64) * (n_ff / 256)).max(n_cap * (e / 256)) * 4) as u64).next_multiple_of(256);
            if bufs[i_big2].size >= sz_mxi8 + sz_mxsc {
                moe_i8_disjoint_from_int8 = int8_disjoint_from_gdn_out && (sz_mxi8 + sz_mxsc <= gdn_out_bytes);
                let v0 = gpu.subview(&bufs[i_big2], 0, sz_mxi8)?;
                let v1 = gpu.subview(&bufs[i_big2], sz_mxi8, sz_mxsc)?;
                bufs.extend([v0, v1]);
                let n = bufs.len();
                Some((n - 2, n - 1))
            } else {
                None
            }
        } else {
            None
        };

        let dummy = &keep[i_dummy];

        // Whether `store_norms` in `qwen4_pf_ops_nax` can emit `(xn_i8, xn_sc)` directly in registers for `hc_down`:
        // When `LUNATIC_HC_XN_I8` is enabled (default ON for `kgrp=0`), `store_norms` (`SPEC_4=2`) skips writing the
        // 64 MiB FP16 `i_pf_xn_f16` completely, writing ONLY 32 MiB `(i_xn_i8, i_xn_sc)` aliased inside `i_pf_xn_f16`
        // (0 B extra VRAM!), which both `hc_down` and INT8 `hc_up_mix` (`SPEC_2=2`) read directly (~7.5 GB/chunk saved!).
        let hc_norm_quant_mode: u32 = if ops_nax && int8_scratch.is_some() {
            match int8_hc_kgrp {
                Some(0) => 1,
                Some(2048) => 2048,
                _ => 0,
            }
        } else {
            0
        };
        let xn_i8_only: Option<(usize, usize)> = if hc_norm_quant_mode == 1
            && qsa_nax_int8_ok(gpu)
            && !matches!(std::env::var("LUNATIC_HC_XN_I8").ok().as_deref(), Some("0" | "false" | "off"))
        {
            let sz_i8 = ((n_cap * hc_dim) as u64).next_multiple_of(256);
            let sz_sc = ((n_cap * 4) as u64).next_multiple_of(256);
            if bufs[i_pf_xn_f16].size >= sz_i8 + sz_sc {
                let v0 = gpu.subview(&bufs[i_pf_xn_f16], 0, sz_i8)?;
                let v1 = gpu.subview(&bufs[i_pf_xn_f16], sz_i8, sz_sc)?;
                bufs.extend([v0, v1]);
                let n = bufs.len();
                Some((n - 2, n - 1))
            } else {
                None
            }
        } else {
            None
        };
        let hc_store_mode: u32 = if xn_i8_only.is_some() { 2 } else { hc_norm_quant_mode };
        let hc_reuse_supported = |w_down: &DenseW, w_up: &DenseW| -> bool {
            hc_norm_quant_mode != 0
                && int8_hc_kgrp.is_some_and(|khc| mm_prefill_int8_nax_supported(gpu, w_down.canon, 0, w_down.rows, w_down.k, khc))
                && (xn_i8_only.is_none() || mm_prefill_int8_nax_supported(gpu, w_up.canon, 2, w_up.rows / hc as u32, w_up.k, 0))
        };

        // Helper: add CoopMat dense GEMM step (optional wider tile for n > 512, optional M5+ INT8 NAX).
        // `reuse_x`: skip `quant_x` when an immediately preceding INT8 step already quantized `x_buf` with the same `kgrp`.
        // `hc_lo_out`: `Some((out_lo_f16, out_inj, lr, hc_mult, has_inject))` fuses `PF_OP_HC_LO_SILU_F16` into INT8 `hc_down`.
        // `xn_override`: when `reuse_x && hc_lo_out.is_some()`, `Some((i_xn_i8, i_xn_sc))` reads `hc_down`'s input from `i_xn_i8`;
        //                when `out_mode == 2`, `Some((i_xn_i8, i_xn_sc))` reads INT8 `xn` directly in `hc_up_mix` (`SPEC_2=2`)!
        let add_mm_ext = |steps: &mut Vec<PfStep>,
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
                          int8_kgrp: Option<u32>,
                          reuse_x: bool,
                          hc_lo_out: Option<(&Buf, &Buf, u32, u32, bool)>,
                          xn_override: Option<(usize, usize)>,
                          bar: bool|
         -> Result<bool> {
            let (bm, bn, bm_lg, bn_lg) = if cfg!(target_os = "macos") {
                (bm.min(64), bn.min(64), bm_lg.min(64), bn_lg.min(64))
            } else {
                (bm, bn, bm_lg, bn_lg)
            };
            let fmt = mm_fmt(w.canon)?;
            let eff_m = if out_mode == 2 { w.rows / hc_arg } else { w.rows };
            if out_mode == 2 {
                anyhow::ensure!(
                    w.canon != Canonical::Nvfp4 || w.ws.is_none(),
                    "NVFP4 hc_up with non-unit .scale is not supported in fused out_mode=2 prefill"
                );
            }
            let eff_aux_in = if out_mode == 2 {
                aux_in
            } else if w.canon == Canonical::Nvfp4 {
                w.ws.map(|i| &keep[i]).unwrap_or(&bufs[i_ones_ws])
            } else {
                &bufs[i_pf_tab]
            };
            let parts = if adaptive_sk { PF_SPLIT_K } else { sk };
            let allow_int8 = x_f16 && n_mult == 1 && (sk == 1 || adaptive_sk);
            let int8 = if let (Some(kgrp), Some((i_wi8, i_wsc, i_xi8, i_xsc))) = (int8_kgrp, int8_scratch) {
                if allow_int8 && mm_prefill_int8_nax_supported(gpu, w.canon, out_mode, eff_m, w.k, kgrp) {
                    let (tm, tn) = if out_mode == 2 {
                        (32, 128)
                    } else if eff_m < 128 {
                        (64, 64)
                    } else if hc_lo_out.is_some() || kgrp == 0 {
                        (64, 128)
                    } else {
                        (64, 64)
                    };
                    let pi_repack = push_pipe(
                        pipes,
                        if w.canon == Canonical::Q4_0 {
                            pipe_q4_pf_int8_repack_q4_0(gpu, kgrp, &keep[w.ci], &keep[w.pi], &bufs[i_wi8], &bufs[i_wsc], dummy)?
                        } else {
                            pipe_q4_pf_int8_repack_q8(gpu, kgrp, &keep[w.ci], &keep[w.pi], &bufs[i_wi8], &bufs[i_wsc], dummy)?
                        },
                    );
                    let (eff_xi8, eff_xsc) = if reuse_x && hc_lo_out.is_some() {
                        xn_override.unwrap_or((i_xi8, i_xsc))
                    } else {
                        (i_xi8, i_xsc)
                    };
                    let pi_quant_x = if reuse_x {
                        None
                    } else {
                        Some(push_pipe(
                            pipes,
                            pipe_q4_pf_int8_quant_x(gpu, kgrp, x_buf, &bufs[i_xi8], &bufs[i_xsc], dummy)?,
                        ))
                    };
                    let (pi_matmul, pi_inj, matmul_m, pad, min_n) = if let Some((lo_f16, inj_f32, lr, hc_m, has_inj)) = hc_lo_out {
                        let pm = push_pipe(
                            pipes,
                            pipe_q4_pf_int8_matmul_hc_lo(gpu, tn, kgrp, &bufs[i_wi8], &bufs[i_wsc], &bufs[eff_xi8], &bufs[eff_xsc], lo_f16, inj_f32)?,
                        );
                        if has_inj && lr % tn == 0 && lr + hc_m >= 16 {
                            let pi_i = push_pipe(
                                pipes,
                                pipe_q4_pf_int8_matmul_hc_inj(gpu, 16, kgrp, &bufs[i_wi8], &bufs[i_wsc], &bufs[eff_xi8], &bufs[eff_xsc], inj_f32)?,
                            );
                            (pm, Some(pi_i), lr, lr | (hc_m << 16) | (1u32 << 24), 513)
                        } else {
                            (pm, None, eff_m, lr | (hc_m << 16) | (u32::from(has_inj) << 24), 513)
                        }
                    } else if out_mode == 2 {
                        let skip_f32 = ops_nax;
                        let k_fixed = if w.k == 256 { 256 } else { 0 };
                        let pm_pipe = if let (true, Some((ixn_i8, ixn_sc))) = (skip_f32, xn_override) {
                            pipe_q4_pf_int8_hc_up_mix_i8(gpu, k_fixed, &bufs[i_wi8], &bufs[i_wsc], &bufs[i_xi8], &bufs[i_xsc], &bufs[ixn_i8], &bufs[ixn_sc], aux_out)?
                        } else {
                            pipe_q4_pf_int8_hc_up_mix(gpu, skip_f32, k_fixed, &bufs[i_wi8], &bufs[i_wsc], &bufs[i_xi8], &bufs[i_xsc], aux_in, aux_out, y_buf)?
                        };
                        let pm = push_pipe(pipes, pm_pipe);
                        (pm, None, eff_m, hc_arg, 513)
                    } else {
                        let pm = push_pipe(
                            pipes,
                            pipe_q4_pf_int8_matmul(gpu, tn, out_mode == 1, kgrp, &bufs[i_wi8], &bufs[i_wsc], &bufs[i_xi8], &bufs[i_xsc], y_buf)?,
                        );
                        (pm, None, eff_m, 0, PF_INT8_MIN_N)
                    };
                    // When `reuse_x` is fed by a preceding elementwise norm/gate pass (`hc_lo_out` or `gdn_norm_gate_i8`),
                    // `repack_q8` writes disjoint `i_wi8` and overlaps (`bar = false`) with that norm pass!
                    let repack_bar = if reuse_x && (hc_lo_out.is_some() || (out_mode == sub_mode && w.k == val_dim as u32)) { false } else { bar || reuse_x };
                    Some(Int8Mm { pi_repack, pi_quant_x, pi_matmul, pi_inj, tm, tn, kgrp, repack_m: w.rows, matmul_m, pad, min_n, repack_bar })
                } else {
                    None
                }
            } else {
                None
            };
            let used_int8 = int8.is_some();
            if x_f16 && mm_prefill_nax_supported(gpu, w.canon, out_mode, eff_m, w.k, parts) {
                // For narrow wide-K projections like `hc_down [260, 8192]` or `router [256, 2048]`, pack all rows into 1 TG
                // so the F16 activation is read once instead of 2-3x!
                let sgs = if out_mode == 0 && eff_m > PREFILL_NAX_ROWS && eff_m <= 288 && w.k >= 2048 {
                    eff_m.div_ceil(32)
                } else {
                    PREFILL_NAX_ROWS / 32
                };
                let skip_f32_out = out_mode == 2 && ops_nax;
                let pi = push_pipe(
                    pipes,
                    pipe_q4_mm_prefill_nax_opt(gpu, w.canon, out_mode, sgs, skip_f32_out, &keep[w.ci], &keep[w.pi], x_buf, y_buf, eff_aux_in, aux_out)?,
                );
                let (bm, bn) = (sgs * 32, PREFILL_NAX_TOKENS);
                steps.push(PfStep::Mm { pi, pi_lg: pi, int8, m: eff_m, k: w.k, bm, bn, bm_lg: bm, bn_lg: bn, sk, adaptive_sk, hc: hc_arg, n_mult, bar });
                return Ok(used_int8);
            }
            let p = pipe_q4_mm(gpu, fmt, x_f16, out_mode, bm, bn, &keep[w.ci], &keep[w.pi], x_buf, y_buf, eff_aux_in, aux_out)?;
            let pi = push_pipe(pipes, p);
            let pi_lg = if bm_lg != bm || bn_lg != bn {
                let pl = pipe_q4_mm(gpu, fmt, x_f16, out_mode, bm_lg, bn_lg, &keep[w.ci], &keep[w.pi], x_buf, y_buf, eff_aux_in, aux_out)?;
                push_pipe(pipes, pl)
            } else {
                pi
            };
            steps.push(PfStep::Mm { pi, pi_lg, int8, m: eff_m, k: w.k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc: hc_arg, n_mult, bar });
            Ok(used_int8)
        };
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
                      int8_kgrp: Option<u32>,
                      bar: bool|
         -> Result<bool> {
            add_mm_ext(steps, pipes, w, x_buf, y_buf, x_f16, out_mode, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc_arg, n_mult, aux_in, aux_out, int8_kgrp, false, None, None, bar)
        };

        // Helper: append HC pre-mix (`skip_norm` skips PF_OP_HC_NORM_F16 when fused into preceding COMBINE!)
        let append_hc = |steps: &mut Vec<PfStep>,
                         pipes: &mut Vec<Pipe>,
                         src_res: &Buf,
                         w_norm: usize,
                         w_down: &DenseW,
                         w_up: &DenseW,
                         has_inject: bool,
                         i_inj: usize,
                         skip_norm: bool,
                         reuse_xn_i8: bool,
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
            let xn_ov = if reuse_xn_i8 { xn_i8_only } else { None };
            let hc_down_int8 = add_mm_ext(
                steps, pipes, w_down, &bufs[i_pf_xn_f16], &bufs[i_pf_lo_part],
                true, 0, 32, 64, 64, 128, PF_SPLIT_K, true, 1, 1, dummy, dummy, int8_hc_kgrp, reuse_xn_i8,
                Some((&bufs[i_pf_lo_f16], &bufs[i_inj], hc_lr as u32, hc as u32, has_inject)), xn_ov, true,
            )?;
            let p_lo = push_pipe(
                pipes,
                pipe_q4_pf_op(gpu, PF_OP_HC_LO_SILU_F16, &bufs[i_pf_lo_part], &bufs[i_inj], &bufs[i_pf_lo_f16], dummy, dummy, dummy)?,
            );
            steps.push(PfStep::HcLo {
                pi: p_lo,
                lr: hc_lr as u32,
                stride: w_down.rows,
                hc: if has_inject { hc as u32 } else { 0 },
                inv_hc,
                fused_int8: hc_down_int8,
                bar: true,
            });
            // Fused HC_UP_MIX: execution_simdgroup INT8 NAX (32x32) when HC INT8 is enabled, FP16 NAX otherwise.
            add_mm_ext(
                steps, pipes, w_up, &bufs[i_pf_lo_f16], &bufs[i_pf_cur_f32],
                true, 2, 64, 64, 64, 256, 1, false, hc as u32, 1, &bufs[i_pf_xn_f16], &bufs[i_pf_cur_f16], int8_hc_kgrp.map(|_| 0u32), false, None, xn_ov, true,
            )?;
            Ok(())
        };

        // ---- Build 40-layer trunk prefill schedule ----
        let mut trunk_steps = Vec::new();
        #[cfg(target_os = "macos")]
        let mut ple_conv_steps: Vec<(usize, usize)> = Vec::new();
        #[cfg(target_os = "macos")]
        let mut gdn_conv_w: Vec<(u32, usize)> = Vec::new();
        let mut ple_step_idx: Option<usize> = None;
        let mut last_layer_kv_done_idx: Option<usize> = None;
        let mut last_layer_ffn_idx: Option<usize> = None;
        let mut last_layer_res_bf16 = false;
        let allow_bf16_res = ops_nax && !matches!(std::env::var("LUNATIC_PF_BF16_RES").ok().as_deref(), Some("0" | "false" | "off"));
        let mut streams_bf16 = false;
        for (il, blk) in blocks.iter().enumerate() {
            let mut next_bar = il > 0;
            let is_last_block = il + 1 == blocks.len();
            let tap_pos = df2_taps.and_then(|(_, tls)| tls.iter().position(|&tl| tl == il));

            // Optional Layer-1 PLE
            if let Some(ref ple) = blk.ple {
                ple_step_idx.get_or_insert(trunk_steps.len());
                let p_pack = push_pipe(
                    pipes_ref(&mut pipes),
                    pipe_q4_pf_op(gpu, PF_OP_F32_TO_F16, &bufs[i_pf_ple_emb], &bufs[i_med0], dummy, dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::F32ToF16 { pi: p_pack, k: cfg.ple_emb_dim(), bar: next_bar });
                // ple_key (8192x2048 BF16 -> big0), ple_value (2048x2048 BF16 -> attn_out)
                add_mm(&mut trunk_steps, &mut pipes, &ple.w_key, &bufs[i_med0], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, None, true)?;
                add_mm(&mut trunk_steps, &mut pipes, &ple.w_val, &bufs[i_med0], &bufs[i_attn_out], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, None, false)?;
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
                #[cfg(target_os = "macos")]
                ple_conv_steps.push((trunk_steps.len(), ple.i_conv_w));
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
            let reuse_attn_xn_i8 = skip_attn_norm && hc_reuse_supported(&blk.w_hc_attn_down, &blk.w_hc_attn_up);
            append_hc(&mut trunk_steps, &mut pipes, &bufs[i_pf_res_hc], blk.i_hc_attn_norm, &blk.w_hc_attn_down, &blk.w_hc_attn_up, true, i_pf_inj_inv, skip_attn_norm, reuse_attn_xn_i8, next_bar)?;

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
                    let qkvz_x = if w_qkvz.wht128 {
                        let p_wht = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_pf_cur_f16], &bufs[i_pf_cur_wht_f16], dummy, dummy, dummy, dummy)?,
                        );
                        trunk_steps.push(PfStep::Op {
                            pi: p_wht,
                            push: q4_op_push(PF_OP_WHT128_F16, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                            gx: ((e / 128) as u32).div_ceil(8),
                            gy_is_n: true,
                            bar: true,
                        });
                        i_pf_cur_wht_f16
                    } else {
                        i_pf_cur_f16
                    };
                    let qkvz_i8 = add_mm(&mut trunk_steps, &mut pipes, w_qkvz, &bufs[qkvz_x], &bufs[i_big0], true, 1, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, kgrp_norm, true)?;
                    let ba_reuse = qkvz_i8 && !w_qkvz.wht128;
                    add_mm_ext(&mut trunk_steps, &mut pipes, w_ba, &bufs[i_pf_cur_f16], &bufs[i_ba], true, 0, 32, 64, 64, 128, 1, false, 1, 1, dummy, dummy, if ba_reuse { kgrp_norm } else { None }, ba_reuse, None, None, false)?;

                    let layer_conv_off = (*gdn_idx as usize * conv_dim * (cfg.conv_kernel as usize - 1)) as u32;
                    let push = q4_op_push(PF_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, qkvz_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0);
                    if gpu.has_nax() && conv_dim % 4 == 0 && qkvz_dim % 4 == 0 {
                        let pi = push_pipe(&mut pipes, pipe_q4_pf_gdn_conv_nax(gpu, &bufs[i_big0], &keep[*i_conv_w], &keep[i_gdn_conv], &bufs[i_big1], &bufs[i_pf_frame])?);
                        #[cfg(target_os = "macos")]
                        gdn_conv_w.push((*gdn_idx, *i_conv_w));
                        trunk_steps.push(PfStep::GdnConv { pi, gdn_idx: *gdn_idx, push, gx: (conv_dim as u32).div_ceil(PF_CONV_NAX_CHANNELS), bar: true });
                    } else {
                        let p_cs = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_GDN_CONV_SILU, &bufs[i_big0], &keep[*i_conv_w], &keep[i_gdn_conv], &bufs[i_big1], dummy, &bufs[i_pf_frame])?,
                        );
                        trunk_steps.push(PfStep::Op { pi: p_cs, push, gx: (conv_dim as u32).div_ceil(256), gy_is_n: false, bar: true });
                    }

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

                    let fuse_gdn_ng_i8 = !w_out.wht128
                        && ops_nax
                        && int8_disjoint_from_gdn_out
                        && d_state == 128
                        && nv == 32
                        && kgrp_gate == Some(0)
                        && mm_prefill_int8_nax_supported(gpu, w_out.canon, sub_mode, w_out.rows, w_out.k, 0);
                    let use_gdn_f16 = gdn_out_f16 && fuse_gdn_ng_i8 && int8_scratch.is_some();

                    let (scan, pi_scan_f16) = if let Some((i_keys, i_sols)) = gdn_scratch {
                        let (solve, scan) = if gdn_fast {
                            pipe_q4_gdn_nax_fast(gpu, gdn_f16, (nv / nk) as u32, gdn_scan_gy, &bufs[i_big1], &bufs[i_gb], &bufs[i_keys], &bufs[i_sols], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?
                        } else {
                            pipe_q4_gdn_nax(gpu, gdn_f16, (nv / nk) as u32, &bufs[i_big1], &bufs[i_gb], &bufs[i_keys], &bufs[i_sols], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?
                        };
                        trunk_steps.push(PfStep::Gdn { pi: push_pipe(&mut pipes, solve), pi_f16: None, solve: true, gdn_idx: *gdn_idx, bar: true });
                        let sf16 = if use_gdn_f16 {
                            Some(push_pipe(
                                &mut pipes,
                                pipe_q4_gdn_nax_fast_scan_f16(gpu, gdn_f16, (nv / nk) as u32, gdn_scan_gy, &bufs[i_big1], &bufs[i_gb], &bufs[i_keys], &bufs[i_sols], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?,
                            ))
                        } else {
                            None
                        };
                        (scan, sf16)
                    } else {
                        (pipe_q4_gdn_chunk_opt(gpu, true, &bufs[i_big1], &bufs[i_gb], &keep[i_gdn_state], &bufs[i_big2], &bufs[i_pf_frame])?, None)
                    };
                    trunk_steps.push(PfStep::Gdn { pi: push_pipe(&mut pipes, scan), pi_f16: pi_scan_f16, solve: false, gdn_idx: *gdn_idx, bar: true });

                    let p_ng = push_pipe(
                        &mut pipes,
                        pipe_q4_pf_op(gpu, PF_OP_GDN_NORM_GATE_F16, &bufs[i_big2], &bufs[i_big0], &keep[*i_ssm_norm], &bufs[i_med0], dummy, dummy)?,
                    );
                    let push_ng = q4_op_push(PF_OP_GDN_NORM_GATE_F16, d_state as u32, nv as u32, conv_dim as u32, qkvz_dim as u32, 0, eps, 0.0);
                    if let (true, Some((_, _, i_xi8, i_xsc))) = (fuse_gdn_ng_i8, int8_scratch) {
                        let p_ng_i8_pipe = if use_gdn_f16 {
                            pipe_q4_pf_gdn_norm_gate_i8_nax_f16(gpu, &bufs[i_big2], &bufs[i_big0], &keep[*i_ssm_norm], &bufs[i_xi8], &bufs[i_xsc])?
                        } else {
                            pipe_q4_pf_gdn_norm_gate_i8_nax(gpu, &bufs[i_big2], &bufs[i_big0], &keep[*i_ssm_norm], &bufs[i_xi8], &bufs[i_xsc])?
                        };
                        let p_ng_i8 = push_pipe(&mut pipes, p_ng_i8_pipe);
                        trunk_steps.push(PfStep::OpI8 {
                            pi: p_ng,
                            pi_i8: p_ng_i8,
                            push: push_ng,
                            gx: nv as u32,
                            gx_i8: 1,
                            gy_is_n: true,
                            min_n: PF_INT8_MIN_N,
                            bar: true,
                        });
                    } else {
                        trunk_steps.push(PfStep::Op {
                            pi: p_ng,
                            push: push_ng,
                            gx: nv as u32,
                            gy_is_n: true,
                            bar: true,
                        });
                        if w_out.wht128 {
                            let p_wht = push_pipe(
                                &mut pipes,
                                pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_med0], &bufs[i_med0], dummy, dummy, dummy, dummy)?,
                            );
                            trunk_steps.push(PfStep::Op {
                                pi: p_wht,
                                push: q4_op_push(PF_OP_WHT128_F16, val_dim as u32, 0, 0, 0, 0, 0.0, 0.0),
                                gx: ((val_dim / 128) as u32).div_ceil(8),
                                gy_is_n: true,
                                bar: true,
                            });
                        }
                    }

                    // When `fuse_gdn_ng_i8` is active, `repack_q8(w_out)` writes disjoint `i_wi8` and runs in parallel (`bar = false`)!
                    add_mm_ext(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0], &bufs[i_attn_out], true, sub_mode, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, kgrp_gate, fuse_gdn_ng_i8, None, None, true)?;
                }
                MixerW::Qsa { qsa_idx, w_q, w_k, w_v, i_qk_norms, w_idx_q, w_idx_k, i_idx_norms, w_out } => {
                    // On M5+ the attention's staging step prepares queries, keys and values itself, from F16 projections (the
                    // queries' in big1: the indexer's scores overwrite big0). The last layer needs its keys sooner.
                    let prep_nax = i_qsa_q.is_some() && cfg.rope_dims == 64 && !(is_last_block && tap_pos.is_none());
                    let qkv_mode = u32::from(prep_nax);
                    if w_q.wht128 || w_k.wht128 || w_v.wht128 {
                        let p_wht = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_pf_cur_f16], &bufs[i_pf_cur_wht_f16], dummy, dummy, dummy, dummy)?,
                        );
                        trunk_steps.push(PfStep::Op {
                            pi: p_wht,
                            push: q4_op_push(PF_OP_WHT128_F16, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                            gx: ((e / 128) as u32).div_ceil(8),
                            gy_is_n: true,
                            bar: true,
                        });
                    }
                    let q_x = if w_q.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                    let k_x = if w_k.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                    let v_x = if w_v.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                    if is_last_block && tap_pos.is_none() {
                        // On the final trunk QSA layer, emit K/V/idx_k + KV/indexer append FIRST so middle
                        // prefill chunks can stop right at `last_layer_kv_done_idx`, skipping unread `w_q`,
                        // `QsaFa`, `w_out`, `HC_COMBINE_NORM`, `FFN_HC`, and 256-expert MoE bit-identically!
                        let k_i8 = add_mm(&mut trunk_steps, &mut pipes, w_k, &bufs[k_x], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, kgrp_norm, true)?;
                        let v_reuse = k_i8 && w_k.wht128 == w_v.wht128;
                        add_mm_ext(&mut trunk_steps, &mut pipes, w_v, &bufs[v_x], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, if v_reuse { kgrp_norm } else { None }, v_reuse, None, None, false)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, false)?;
                        let p_prep_kv = push_pipe(
                            &mut pipes,
                            pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_fmt, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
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
                        add_mm(&mut trunk_steps, &mut pipes, w_q, &bufs[q_x], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, kgrp_norm, true)?;
                        trunk_steps.push(PfStep::Op {
                            pi: p_prep_kv,
                            push: bytemuck::bytes_of(&pc_prep).to_vec(),
                            gx: nh as u32,
                            gy_is_n: true,
                            bar: true,
                        });
                    } else {
                        // Q, K, V, idx_k all read pf_cur_f16 (or pf_cur_wht_f16); K and V reuse Q's INT8 quantized x_i8 when formats match!
                        let q_i8 = add_mm(&mut trunk_steps, &mut pipes, w_q, &bufs[q_x], &bufs[if prep_nax { i_big1 } else { i_big0 }], true, qkv_mode, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, kgrp_norm, true)?;
                        let k_reuse = q_i8 && w_q.wht128 == w_k.wht128;
                        let v_reuse = q_i8 && w_q.wht128 == w_v.wht128;
                        add_mm_ext(&mut trunk_steps, &mut pipes, w_k, &bufs[k_x], &bufs[i_k_in], true, qkv_mode, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, if k_reuse { kgrp_norm } else { None }, k_reuse, None, None, false)?;
                        add_mm_ext(&mut trunk_steps, &mut pipes, w_v, &bufs[v_x], &bufs[i_v_in], true, qkv_mode, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, if v_reuse { kgrp_norm } else { None }, v_reuse, None, None, false)?;
                        add_mm(&mut trunk_steps, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, false)?;

                        // QSA_OP_PREP -> q_buf (big1) + gate_buf (big2) + append F16/Q8_0 K/V to kv_cache
                        if !prep_nax {
                            let p_prep = push_pipe(
                                &mut pipes,
                                pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_fmt, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
                            );
                            let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: *qsa_idx, ctx, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: top_blk as u32, f0: eps, f1: cfg.rope_base };
                            trunk_steps.push(PfStep::Op {
                                pi: p_prep,
                                push: bytemuck::bytes_of(&pc_prep).to_vec(),
                                gx: (nh + nkv) as u32,
                                gy_is_n: true,
                                bar: true,
                            });
                        }

                        // Populate indexer raw (4096-ring) + pooled K cache
                        let p_idxp = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_IDX_K_POOL, &bufs[i_idx_k], &keep[*i_idx_norms], &keep[i_idx_raw], &keep[i_idx_pool], &bufs[i_pf_frame], dummy)?,
                        );
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 0, bar: prep_nax });
                        trunk_steps.push(PfStep::IdxPool { pi: p_idxp, layer: *qsa_idx, pass: 1, bar: true });
                    }

                    // Dense FA2 (pos0+n <= 2050) + 4-Query Union Gather Sparse XMX FA2 (pos0+n > 2050)!
                    // Note: OP 2 writes `union_blks [ceil(N/4), 2049 u32]` (~4 MiB) right into dead `i_big0`!
                    let (q, gate, kv, out, fr, lists) = (&bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_med0], &bufs[i_pf_frame], &bufs[i_union_blks]);
                    let nax = i_qsa_q.map(|i| pipe_q4_qsa_prefill_nax(gpu, kv_fmt, q, gate, kv, out, fr, lists, &bufs[i])).transpose()?;
                    let (p_stage, p_sparse, p_dense) = match nax {
                        Some([_, sparse, dense]) if prep_nax => {
                            let stage = pipe_q4_qsa_prep_nax(gpu, kv_fmt, eps, cfg.rope_base, q, &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_qsa_q.unwrap()], gate, kv, fr)?;
                            (Some(stage), Some(sparse), dense)
                        }
                        Some([stage, sparse, dense]) => (Some(stage), Some(sparse), dense),
                        None => (None, None, pipe_q4_qsa_fa_opt(gpu, kv_fmt, false, q, gate, kv, out, fr, dummy, dummy)?),
                    };
                    let pi_stage = p_stage.map(|p| push_pipe(&mut pipes, p));
                    let pi_dense = push_pipe(&mut pipes, p_dense);
                    let (pi_sparse, pi_iq_mm, pi_iq_mm_lg, iq_nax, pi_iq_prep, pi_idx_sc, pi_idx_i8, pi_idx_top, pi_idx_union) = if allow_sparse {
                        let p_sparse = match p_sparse {
                            Some(p) => p,
                            None => pipe_q4_qsa_fa_sparse(gpu, kv_fmt, q, gate, kv, out, fr, lists)?,
                        };
                        let pi_sparse = push_pipe(&mut pipes, p_sparse);
                        let (pi_iq_mm, pi_iq_mm_lg, iq_nax) = if mm_prefill_nax_supported(gpu, w_idx_q.canon, 0, w_idx_q.rows, w_idx_q.k, 1) {
                            let p = push_pipe(
                                &mut pipes,
                                pipe_q4_mm_prefill_nax_opt(gpu, w_idx_q.canon, 0, PREFILL_NAX_ROWS / 32, false, &keep[w_idx_q.ci], &keep[w_idx_q.pi], &bufs[i_pf_cur_f16], &bufs[i_idx_q], &bufs[i_pf_tab], dummy)?,
                            );
                            (p, p, true)
                        } else {
                            let iq_fmt = mm_fmt(w_idx_q.canon)?;
                            let iq_aux = if w_idx_q.canon == Canonical::Nvfp4 {
                                w_idx_q.ws.map(|i| &keep[i]).unwrap_or(&bufs[i_ones_ws])
                            } else {
                                &bufs[i_pf_tab]
                            };
                            let p0 = push_pipe(&mut pipes, pipe_q4_mm(gpu, iq_fmt, true, 0, 64, 64, &keep[w_idx_q.ci], &keep[w_idx_q.pi], &bufs[i_pf_cur_f16], &bufs[i_idx_q], iq_aux, dummy)?);
                            let p1 = push_pipe(&mut pipes, pipe_q4_mm(gpu, iq_fmt, true, 0, 64, 128, &keep[w_idx_q.ci], &keep[w_idx_q.pi], &bufs[i_pf_cur_f16], &bufs[i_idx_q], iq_aux, dummy)?);
                            (p0, p1, false)
                        };
                        let pi_iq_prep = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_IDX_Q_PREP_F16, &bufs[i_idx_q], &keep[*i_idx_norms], &bufs[i_idx_q_f16], &bufs[i_pf_frame], dummy, dummy)?,
                        );
                        let p_idx_sc = if qsa_nax {
                            pipe_q4_qsa_idx_nax(gpu, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_big0], &bufs[i_pf_frame])?
                        } else {
                            pipe_q4_qsa_idx(gpu, 0, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_big0], &bufs[i_sel_blk], &bufs[i_pf_frame])?
                        };
                        let pi_idx_sc    = push_pipe(&mut pipes, p_idx_sc);
                        let pi_idx_i8 = if let Some((i_ic, i_is)) = idx_i8_scratch {
                            let [pc_p, ps_p] = pipe_q4_qsa_idx_i8_nax(gpu, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_ic], &bufs[i_is], &bufs[i_big0], &bufs[i_pf_frame])?;
                            Some((push_pipe(&mut pipes, pc_p), push_pipe(&mut pipes, ps_p)))
                        } else {
                            None
                        };
                        let pi_idx_top   = push_pipe(&mut pipes, pipe_q4_qsa_idx(gpu, 1, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_big0], &bufs[i_sel_blk], &bufs[i_pf_frame])?);
                        let union_op = if use_idx_bitmap { 3 } else { 2 };
                        let pi_idx_union = push_pipe(&mut pipes, pipe_q4_qsa_idx(gpu, union_op, &bufs[i_idx_q_f16], &keep[i_idx_pool], &bufs[i_union_blks], &bufs[i_sel_blk], &bufs[i_pf_frame])?);
                        (pi_sparse, pi_iq_mm, pi_iq_mm_lg, iq_nax, pi_iq_prep, pi_idx_sc, pi_idx_i8, pi_idx_top, pi_idx_union)
                    } else {
                        (pi_dense, pi_dense, pi_dense, false, pi_dense, pi_dense, None, pi_dense, pi_dense)
                    };
                    let pi_qsa_1s = if use_qsa_1scale {
                        if let Some(i_st) = i_qsa_q {
                            let [p_rep, p_sp1, p_dn1] = pipe_q4_qsa_prefill_1scale_nax(
                                gpu, kv_fmt, &bufs[i_big0], gate, kv, out, fr, lists, &bufs[i_st],
                            )?;
                            Some((push_pipe(&mut pipes, p_rep), push_pipe(&mut pipes, p_sp1), push_pipe(&mut pipes, p_dn1)))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    trunk_steps.push(PfStep::QsaFa {
                        pi_dense,
                        pi_sparse,
                        pi_stage,
                        pi_qsa_1s,
                        pi_iq_mm,
                        pi_iq_mm_lg,
                        iq_nax,
                        iq_m: w_idx_q.rows,
                        iq_k: w_idx_q.k,
                        pi_iq_prep,
                        pi_idx_sc,
                        pi_idx_i8,
                        pi_idx_top,
                        pi_idx_union,
                        qsa_idx: *qsa_idx,
                        bar: true,
                    });

                    if w_out.wht128 {
                        let p_wht = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_med0], &bufs[i_med0], dummy, dummy, dummy, dummy)?,
                        );
                        trunk_steps.push(PfStep::Op {
                            pi: p_wht,
                            push: q4_op_push(PF_OP_WHT128_F16, (nh * hd) as u32, 0, 0, 0, 0, 0.0, 0.0),
                            gx: (((nh * hd) / 128) as u32).div_ceil(8),
                            gy_is_n: true,
                            bar: true,
                        });
                    }
                    add_mm(&mut trunk_steps, &mut pipes, w_out, &bufs[i_med0], &bufs[i_attn_out], true, sub_mode, 128, 256, 128, 256, 1, false, 1, 1, dummy, dummy, kgrp_gate, true)?;
                }
            }

            if is_last_block {
                last_layer_ffn_idx = Some(trunk_steps.len());
                last_layer_res_bf16 = streams_bf16;
            }

            // Fused HC Combine (Attn -> pf_res_hc) + FFN HC_NORM_F16 -> xn_f16 (1x res_hc read instead of 3x!); on M5+ the
            // sum only goes into the norms here, and into pf_res_hc with the FFN's.
            let (b0, b1, b2, b3, b4) = (&bufs[i_pf_res_hc], &bufs[i_attn_out], &bufs[i_pf_inj_inv], &keep[blk.i_hc_ffn_norm], &bufs[i_pf_xn_f16]);
            let p_cn = if ops_nax { pipe_q4_pf_mixer_norm_nax(gpu, streams_bf16, b0, b1, b2, b3, b4)? } else { pipe_q4_pf_op(gpu, PF_OP_HC_COMBINE_NORM_F16, b0, b1, b2, b3, b4, dummy)? };
            let ffn_reuse_xn_i8 = hc_reuse_supported(&blk.w_hc_ffn_down, &blk.w_hc_ffn_up);
            let push_cn = q4_op_push(PF_OP_HC_COMBINE_NORM_F16, e as u32, hc as u32, 0, 0, 0, eps, 0.0);
            if let (true, Some((_, _, i_xi8, i_xsc))) = (ffn_reuse_xn_i8, int8_scratch) {
                let (dst_i8, dst_sc) = xn_i8_only.unwrap_or((i_xi8, i_xsc));
                let p_cn_i8 = pipe_q4_pf_mixer_norm_nax_i8(gpu, streams_bf16, hc_store_mode, b0, b1, b2, b3, b4, &bufs[dst_i8], &bufs[dst_sc])?;
                trunk_steps.push(PfStep::OpI8 {
                    pi: push_pipe(&mut pipes, p_cn),
                    pi_i8: push_pipe(&mut pipes, p_cn_i8),
                    push: push_cn,
                    gx: 1,
                    gx_i8: 1,
                    gy_is_n: true,
                    min_n: 513,
                    bar: true,
                });
            } else {
                trunk_steps.push(PfStep::Op {
                    pi: push_pipe(&mut pipes, p_cn),
                    push: push_cn,
                    gx: if ops_nax { 1 } else { hc as u32 },
                    gy_is_n: true,
                    bar: true,
                });
            }

            // HC Pre-Mix (FFN) — norm already computed by fused COMBINE_NORM_F16 above!
            append_hc(&mut trunk_steps, &mut pipes, &bufs[i_pf_res_hc], blk.i_hc_ffn_norm, &blk.w_hc_ffn_down, &blk.w_hc_ffn_up, true, i_ffn_inj, true, ffn_reuse_xn_i8, true)?;

            // Router + Shared-Expert Gate/Up in parallel (all read pf_cur_f16!)
            let sh_in_wht = blk.w_sh_gate_up.as_ref().map_or(blk.w_sh_gate.wht128 || blk.w_sh_up.wht128, |w| w.wht128);
            add_mm(&mut trunk_steps, &mut pipes, &blk.w_router, &bufs[i_pf_cur_f16], &bufs[i_router], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, true)?;
            if sh_in_wht {
                let p_wht = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_pf_cur_f16], &bufs[i_pf_cur_wht_f16], dummy, dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::Op {
                    pi: p_wht,
                    push: q4_op_push(PF_OP_WHT128_F16, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                    gx: ((e / 128) as u32).div_ceil(8),
                    gy_is_n: true,
                    bar: false, // parallel with w_router!
                });
            }
            let (swiglu_a2, sh_gu_i8) = if let Some(ref w_gu) = blk.w_sh_gate_up {
                let sx = if w_gu.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                let used = add_mm(&mut trunk_steps, &mut pipes, w_gu, &bufs[sx], &bufs[i_k_in], true, 1, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, kgrp_norm, sh_in_wht)?;
                (2u32, used && !w_gu.wht128)
            } else {
                let gx = if blk.w_sh_gate.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                let ux = if blk.w_sh_up.wht128 { i_pf_cur_wht_f16 } else { i_pf_cur_f16 };
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_gate, &bufs[gx], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, sh_in_wht)?;
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_up, &bufs[ux], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, false)?;
                (0u32, false)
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
                pipe_q4_pf_op(gpu, PF_OP_MOE_SORT_TILES, &bufs[i_exp_ids], &bufs[i_sslots], &bufs[i_ffn_inj], &bufs[i_ttab], dummy, dummy)?,
            );
            trunk_steps.push(PfStep::MoeSort {
                pi: p_sort,
                k_exp: k_exp as u32,
                n_exp: n_exp as u32,
                inv_off,
                bar: true,
            });
            if blk.w_sh_down.wht128 {
                let p_wht = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_op(gpu, PF_OP_WHT128_F16, &bufs[i_sh_mid_f16], &bufs[i_sh_mid_f16], dummy, dummy, dummy, dummy)?,
                );
                trunk_steps.push(PfStep::Op {
                    pi: p_wht,
                    push: q4_op_push(PF_OP_WHT128_F16, n_ff_sh as u32, 0, 0, 0, 0, 0.0, 0.0),
                    gx: ((n_ff_sh / 128) as u32).div_ceil(8),
                    gy_is_n: true,
                    bar: false, // parallel with PF_OP_MOE_SORT_TILES!
                });
            }
            let can_fuse_gu = cfg!(target_os = "macos")
                && blk.w_gate_exps.canon == blk.w_up_exps.canon
                && blk.w_gate_exps.canon != Canonical::Nvfp4
                && blk.w_gate_exps.exp_c_bytes == blk.w_up_exps.exp_c_bytes
                && blk.w_gate_exps.exp_p_bytes == blk.w_up_exps.exp_p_bytes
                && blk.w_gate_exps.pinned_params == blk.w_up_exps.pinned_params
                && !matches!(std::env::var("LUNATIC_NO_FUSED_MOE_GU").ok().as_deref(), Some("1" | "true"));
            // When `w_sh_gate_up` already quantized `pf_cur_f16` (kgrp=0) into `int8_scratch`'s `(i_xi8, i_xsc)`,
            // defer `w_sh_down` to right after `moe_gate_up` so `moe_gate_up` reuses `(i_xi8, i_xsc)` directly
            // (eliminating 40 `quant_x` dispatches AND overlapping `moe_down`'s `quant_bf16_256` with `w_sh_down`!).
            let gu_fmt_check = moe_fmt(blk.w_gate_exps.canon)?;
            let reuse_sh_xi8 = allow_moe_reuse_x
                && can_fuse_gu
                && sh_gu_i8
                && int8_disjoint_from_gdn_out
                && kgrp_norm == Some(0)
                && int8_scratch.is_some()
                && moe_i8_scratch.is_some()
                && (moe_int8_mask & 1) != 0
                && blk.w_gate_exps.exp_c_bytes == 0
                && moe_prefill_nax_supported(gpu, gu_fmt_check, blk.w_gate_exps.rows, blk.w_gate_exps.k)
                && matches!(gu_fmt_check, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K);
            if !reuse_sh_xi8 {
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_down, &bufs[i_sh_mid_f16], &bufs[i_sh_out], true, sub_mode, 64, 64, 64, 256, 1, false, 1, 1, dummy, dummy, kgrp_gate, blk.w_sh_down.wht128)?;
            }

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
                let ws_b = if w.canon == Canonical::Nvfp4 {
                    w.ws.map(|i| &keep[i]).unwrap_or(&bufs[i_ones_ws])
                } else {
                    pf_tab
                };
                let nax = mode_m == 2 && moe_prefill_nax_supported(gpu, fmt, w.rows, w.k);
                let build_one = |pipes: &mut Vec<Pipe>, ci: usize, pi: usize| -> Result<(usize, usize, usize)> {
                    if nax {
                        let p = push_pipe(pipes, pipe_q4_moe_prefill_nax(gpu, false, fmt, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, aux_b, out_b)?);
                        return Ok((p, p, p));
                    }
                    let p32 = if w.exp_c_bytes == 0 {
                        push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                    } else {
                        push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_SMALL, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                    };
                    let p64 = if w.exp_c_bytes == 0 {
                        push_pipe(pipes, pipe_q4_moe_mm_ws(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
                    } else {
                        push_pipe(pipes, pipe_q4_moe_mm_strided(gpu, mode_m, fmt, PF_MOE_BN_LARGE, true, false, w.exp_c_bytes, w.exp_p_bytes, w.pinned_params, &keep[ci], &keep[pi], x_b, &bufs[i_sslots], &bufs[i_ttab], aux_b, out_b, ws_b)?)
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
            if can_fuse_gu {
                let fmt = moe_fmt(blk.w_gate_exps.canon)?;
                let nax = moe_prefill_nax_supported(gpu, fmt, blk.w_gate_exps.rows, blk.w_gate_exps.k);
                // Without Metal 4 (macOS 15) these tiles index activations by token, like the 16-token one and `nax`.
                let gather = !nax && moe_gate_up_reads_gathered(gpu, fmt, PF_MOE_BN_SMALL);
                debug_assert!(nax || gather == moe_gate_up_reads_gathered(gpu, fmt, PF_MOE_BN_LARGE));
                let x_gu = &bufs[if gather { i_big0 } else { i_pf_cur_f16 }];
                if gather {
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
                }
                let wg = &blk.w_gate_exps;
                let wu = &blk.w_up_exps;
                let build_gu = |pipes: &mut Vec<Pipe>, gci: usize, gpi: usize, uci: usize, upi: usize| -> Result<(usize, usize, usize)> {
                    if nax {
                        let p = push_pipe(pipes, pipe_q4_moe_prefill_nax(gpu, true, fmt, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], x_gu, &bufs[i_sslots], &bufs[i_ttab], &keep[uci], &keep[upi], &bufs[i_med0])?);
                        return Ok((p, p, p));
                    }
                    let p32 = push_pipe(pipes, pipe_q4_moe_gate_up_strided(gpu, fmt, PF_MOE_BN_SMALL, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], &keep[uci], &keep[upi], x_gu, &bufs[i_sslots], &bufs[i_ttab], &bufs[i_med0], pf_tab)?);
                    let p64 = push_pipe(pipes, pipe_q4_moe_gate_up_strided(gpu, fmt, PF_MOE_BN_LARGE, wg.exp_c_bytes, wg.exp_p_bytes, wg.pinned_params, &keep[gci], &keep[gpi], &keep[uci], &keep[upi], x_gu, &bufs[i_sslots], &bufs[i_ttab], &bufs[i_med0], pf_tab)?);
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
                let int8_gu = if let Some((i_mxi8, i_mxsc)) = moe_i8_scratch {
                    if (moe_int8_mask & 1) != 0
                        && nax
                        && wg.exp_c_bytes == 0
                        && matches!(fmt, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K)
                    {
                        let (i_gx, i_gsc, pq, q_bar) = if reuse_sh_xi8 {
                            let (_, _, i_xi8, i_xsc) = int8_scratch.unwrap();
                            (i_xi8, i_xsc, None, true)
                        } else {
                            let pq = push_pipe(&mut pipes, pipe_q4_pf_int8_quant_x(gpu, 0, &bufs[i_pf_cur_f16], &bufs[i_mxi8], &bufs[i_mxsc], dummy)?);
                            (i_mxi8, i_mxsc, Some(pq), !moe_i8_disjoint_from_int8)
                        };
                        let pm = push_pipe(
                            &mut pipes,
                            pipe_q4_pf_int8_moe(gpu, true, fmt, &keep[wg.ci], &keep[wg.pi], &bufs[i_gx], &bufs[i_gsc], &bufs[i_sslots], &bufs[i_ttab], &keep[wu.ci], &keep[wu.pi], &bufs[i_med0])?,
                        );
                        Some(Int8Moe { pi_quant: pq, pi_moe: pm, is_gu: true, q_bar })
                    } else {
                        None
                    }
                } else {
                    None
                };
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pgu, int8_moe: int8_gu, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: if nax { PREFILL_NAX_GATE_UP_ROWS } else { 64 }, bar: true });
            } else {
                if !cfg!(target_os = "macos") {
                    anyhow::ensure!(
                        (blk.w_up_exps.canon == Canonical::Nvfp4) == (blk.w_down_exps.canon == Canonical::Nvfp4),
                        "layer {il}: mixed NVFP4/non-NVFP4 ffn_up_exps ({:?}) and ffn_down_exps ({:?}) is not supported in Vulkan prefill",
                        blk.w_up_exps.canon,
                        blk.w_down_exps.canon
                    );
                }
                let pg = mk_moe_pipes(&mut pipes, 0, &blk.w_gate_exps, &bufs[i_pf_cur_f16], dummy, &bufs[i_big2])?;
                let pu = mk_moe_pipes(&mut pipes, 1, &blk.w_up_exps, &bufs[i_pf_cur_f16], &bufs[i_big2], &bufs[i_med0])?;
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pg, int8_moe: None, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: 128, bar: true });
                trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pu, int8_moe: None, m: n_ff as u32, k: e as u32, k_exp: k_exp as u32, bm: 128, bar: true });
            }
            if reuse_sh_xi8 {
                add_mm(&mut trunk_steps, &mut pipes, &blk.w_sh_down, &bufs[i_sh_mid_f16], &bufs[i_sh_out], true, sub_mode, 64, 64, 64, 256, 1, false, 1, 1, dummy, dummy, kgrp_gate, true)?;
            }
            let pd = mk_moe_pipes(&mut pipes, 2, &blk.w_down_exps, &bufs[i_med0], &bufs[i_exp_rw], &bufs[i_big0])?;
            let down_fmt = moe_fmt(blk.w_down_exps.canon)?;
            let nax = moe_prefill_nax_supported(gpu, down_fmt, blk.w_down_exps.rows, blk.w_down_exps.k);
            let int8_down = if let Some((i_mxi8, i_mxsc)) = moe_i8_scratch {
                if (moe_int8_mask & 2) != 0
                    && nax
                    && blk.w_down_exps.exp_c_bytes == 0
                    && matches!(down_fmt, Q4_MOE_IQ4XS | Q4_MOE_Q4K | Q4_MOE_Q5K | Q4_MOE_Q6K)
                {
                    let pq = push_pipe(&mut pipes, pipe_q4_pf_int8_quant_bf16_256(gpu, &bufs[i_med0], &bufs[i_mxi8], &bufs[i_mxsc], dummy)?);
                    let pm = push_pipe(&mut pipes, pipe_q4_pf_int8_moe(gpu, false, down_fmt, &keep[blk.w_down_exps.ci], &keep[blk.w_down_exps.pi], &bufs[i_mxi8], &bufs[i_mxsc], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_exp_rw], &bufs[i_exp_rw], &bufs[i_big0])?);
                    Some(Int8Moe { pi_quant: Some(pq), pi_moe: pm, is_gu: false, q_bar: moe_down_quant_bar(reuse_sh_xi8, moe_i8_disjoint_from_int8) })
                } else {
                    None
                }
            } else {
                None
            };
            trunk_steps.push(PfStep::Moe { layer_idx: il, pipes_by_src: pd, int8_moe: int8_down, m: e as u32, k: n_ff as u32, k_exp: k_exp as u32, bm: if nax { PREFILL_NAX_DOWN_ROWS } else { 128 }, bar: true });

            // Fused MoE gather-sum + shared-expert gate + HC combine (+ next layer Attn HC_NORM_F16 when no PLE intervenes!)
            let fuse_next = il + 1 < blocks.len() && blocks[il + 1].ple.is_none();
            let out_bf16 = allow_bf16_res && fuse_next;
            let b_next_norm = if fuse_next { &keep[blocks[il + 1].i_hc_attn_norm] } else { dummy };
            let (b_moe, b_sh, b_gate, b_inj, b_res, b_xn) = (&bufs[i_big0], &bufs[i_sh_out], &keep[blk.i_shexp_gate_w], &bufs[i_ffn_inj], &bufs[i_pf_res_hc], &bufs[i_pf_xn_f16]);
            let msc_bufs = [b_moe, b_sh, &bufs[i_pf_cur_f16], b_gate, b_inj, b_res, b_next_norm, b_xn, &bufs[i_attn_out], &bufs[i_pf_inj_inv]];
            let p_msc = if ops_nax {
                pipe_q4_pf_moe_combine_nax(gpu, streams_bf16, out_bf16, &msc_bufs)?
            } else {
                pipe_q4_pf_op8(gpu, PF_OP_MOE_SHEXP_COMBINE, b_moe, b_sh, &bufs[i_pf_cur_f32], b_gate, b_inj, b_res, b_next_norm, b_xn)?
            };
            let next_attn_reuse_xn_i8 = fuse_next
                && hc_reuse_supported(&blocks[il + 1].w_hc_attn_down, &blocks[il + 1].w_hc_attn_up);
            let push_msc = q4_op_push(PF_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, hc as u32, inv_off, u32::from(fuse_next), eps, 0.0);
            let p_msc = push_pipe(&mut pipes, p_msc);
            if let (true, Some((_, _, i_xi8, i_xsc))) = (next_attn_reuse_xn_i8, int8_scratch) {
                let (dst_i8, dst_sc) = xn_i8_only.unwrap_or((i_xi8, i_xsc));
                let p_msc_i8 = push_pipe(
                    &mut pipes,
                    pipe_q4_pf_moe_combine_nax_i8(gpu, streams_bf16, out_bf16, hc_store_mode, &msc_bufs, &bufs[dst_i8], &bufs[dst_sc])?,
                );
                trunk_steps.push(PfStep::OpI8 {
                    pi: p_msc,
                    pi_i8: p_msc_i8,
                    push: push_msc,
                    gx: 1,
                    gx_i8: 1,
                    gy_is_n: true,
                    min_n: 513,
                    bar: true,
                });
            } else {
                trunk_steps.push(PfStep::Op {
                    pi: p_msc,
                    push: push_msc,
                    gx: 1,
                    gy_is_n: true,
                    bar: true,
                });
            }
            streams_bf16 = out_bf16;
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
            add_mm(&mut ms, &mut pipes, &mw.w_eh_proj, &bufs[i_big1], &bufs[i_big0], true, 0, 128, 256, 128, 256, 1, false, 1, hc as u32, dummy, dummy, None, true)?;
            // 3. Copy last token's trunk res_hc -> i_mtp_h_in (for next chunk or draft step 0!)
            let p_cp_h = push_pipe(
                &mut pipes,
                pipe_q4_pf_op(gpu, PF_OP_COPY_LAST_RES, &bufs[i_pf_res_hc], &keep[i_mtp_h_in], dummy, dummy, dummy, dummy)?,
            );
            ms.push(PfStep::CopyLast { pi: p_cp_h, hc_dim: hc_dim as u32, bar: false });
            // 4. MTP HC pre-mix (no inject) on big0 -> pf_cur_f16
            append_hc(&mut ms, &mut pipes, &bufs[i_big0], mw.block.i_hc_attn_norm, &mw.block.w_hc_attn_down, &mw.block.w_hc_attn_up, false, i_pf_inj_inv, false, false, true)?;
            // 5. MTP QSA K/V/idx_k -> QSA_OP_PREP + IDX_K_POOL
            if let MixerW::Qsa { qsa_idx, w_k, w_v, i_qk_norms, w_idx_k, i_idx_norms, .. } = &mw.block.mixer {
                add_mm(&mut ms, &mut pipes, w_k, &bufs[i_pf_cur_f16], &bufs[i_k_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, true)?;
                add_mm(&mut ms, &mut pipes, w_v, &bufs[i_pf_cur_f16], &bufs[i_v_in], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, false)?;
                add_mm(&mut ms, &mut pipes, w_idx_k, &bufs[i_pf_cur_f16], &bufs[i_idx_k], true, 0, 64, 64, 64, 128, 1, false, 1, 1, dummy, dummy, None, false)?;
                let p_prep = push_pipe(
                    &mut pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_fmt, &bufs[i_big0], &bufs[i_k_in], &bufs[i_v_in], &keep[*i_qk_norms], &bufs[i_big1], &bufs[i_big2], &keep[i_kv_cache], &bufs[i_pf_frame])?,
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
            qsa_nax,
            gdn_scan_gy,
            cached_cmd: None,
            ple_step_idx,
            cached_ple_cut: 0,
            last_layer_kv_done_idx,
            last_layer_ffn_idx,
            last_layer_res_bf16,
            i_res_hc_m1,
            i_ttab,
            i_attn_out,
            i_pf_inj_inv,
            i_pf_res_hc,
            i_pf_tok_emb,
            i_pf_ple_emb,
            i_pf_frame,
            i_big2,
            #[cfg(target_os = "macos")]
            i_big0,
            #[cfg(target_os = "macos")]
            i_big1,
            #[cfg(target_os = "macos")]
            i_gb,
            #[cfg(target_os = "macos")]
            gdn_scratch,
            #[cfg(target_os = "macos")]
            gdn_f16,
            #[cfg(target_os = "macos")]
            gdn_fast,
            #[cfg(target_os = "macos")]
            ple_conv_steps,
            #[cfg(target_os = "macos")]
            gdn_conv_w,
            #[cfg(target_os = "macos")]
            lane_write: None,
            ctx,
            n_cap,
            chunk_override: None,
            big0_bytes,
            n_expert: n_exp as u32,
            e,
            hc,
            hc_dim,
            sub_elem_bytes: if ops_nax { 2 } else { 4 },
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

    /// Grid of a `PfStep::Gdn` for segments (or a chunk) of at most `n` tokens.
    fn gdn_grid(&self, solve: bool, n: u32) -> (u32, u32) {
        if solve { (self.n_k_heads, n.div_ceil(GDN_NAX_BLOCK as u32)) } else { (self.n_v_heads, self.gdn_scan_gy) }
    }

    /// Grid of the indexer's scores of `n` tokens against `pool` blocks.
    fn idx_score_grid(&self, n: u32, pool: u32) -> (u32, u32) {
        if self.qsa_nax {
            let gy_lg = std::env::var("LUNATIC_IDX_GY").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(8);
            (n.div_ceil(16), if n > 512 { gy_lg } else { 32 })
        } else {
            (n.div_ceil(32), pool.div_ceil(32).max(1))
        }
    }

    pub(crate) fn buf(&self, idx: usize) -> &Buf {
        &self.bufs[idx]
    }

    pub(crate) fn big2_buf(&self) -> &Buf {
        &self.bufs[self.i_big2]
    }

    pub(crate) fn set_chunk_override(&mut self, cap: Option<usize>) {
        self.chunk_override = cap.map(|v| v.max(8));
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn chunk_override(&self) -> Option<usize> {
        self.chunk_override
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

    pub(crate) fn can_skip_last_ffn(&self) -> bool {
        self.last_layer_ffn_idx.is_some()
    }

    pub(crate) fn has_ple_cut(&self) -> bool {
        self.ple_step_idx.is_some_and(|i| i > 0)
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
            None,
            None,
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
            None,
            None,
        )
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_lane_state_bufs(
        &mut self,
        gpu: &Gpu,
        keep: &[Buf],
        gdn_state_all: &Buf,
        gdn_state_stride_elems: u32,
        gdn_conv_all: &Buf,
        gdn_conv_stride_elems: u32,
        ple_conv_all: &Buf,
        ple_conv_stride_elems: u32,
    ) -> Result<()> {
        let Some((i_keys, i_sols)) = self.gdn_scratch else {
            return Ok(());
        };
        if !gpu.has_nax() || self.gdn_conv_w.is_empty() {
            return Ok(());
        }
        let n_gdn = self.gdn_conv_w.len();
        let mut ple_conv = Vec::with_capacity(self.ple_conv_steps.len());
        for &(step_idx, i_conv_w) in &self.ple_conv_steps {
            let p = push_pipe(
                &mut self.pipes,
                pipe_q4_pf_ple_conv_nax(
                    gpu,
                    &self.bufs[self.i_big2],
                    &keep[i_conv_w],
                    ple_conv_all,
                    &self.bufs[self.i_big1],
                    &self.bufs[self.i_pf_res_hc],
                    &self.bufs[self.i_pf_frame],
                )?,
            );
            ple_conv.push((step_idx, p));
        }
        let mut gdn_conv = vec![0usize; n_gdn];
        for &(gdn_idx, i_conv_w) in &self.gdn_conv_w {
            let p = push_pipe(
                &mut self.pipes,
                pipe_q4_pf_gdn_conv_nax(
                    gpu,
                    &self.bufs[self.i_big0],
                    &keep[i_conv_w],
                    gdn_conv_all,
                    &self.bufs[self.i_big1],
                    &self.bufs[self.i_pf_frame],
                )?,
            );
            gdn_conv[gdn_idx as usize] = p;
        }
        let hpk = self.n_v_heads / self.n_k_heads;
        let scan_pipe = if self.gdn_fast {
            pipe_q4_gdn_nax_fast(
                gpu,
                self.gdn_f16,
                hpk,
                self.gdn_scan_gy,
                &self.bufs[self.i_big1],
                &self.bufs[self.i_gb],
                &self.bufs[i_keys],
                &self.bufs[i_sols],
                gdn_state_all,
                &self.bufs[self.i_big2],
                &self.bufs[self.i_pf_frame],
            )?
            .1
        } else {
            pipe_q4_gdn_nax(
                gpu,
                self.gdn_f16,
                hpk,
                &self.bufs[self.i_big1],
                &self.bufs[self.i_gb],
                &self.bufs[i_keys],
                &self.bufs[i_sols],
                gdn_state_all,
                &self.bufs[self.i_big2],
                &self.bufs[self.i_pf_frame],
            )?
            .1
        };
        let pi_scan = push_pipe(&mut self.pipes, scan_pipe);
        let gdn_scan = vec![pi_scan; n_gdn];
        let snap_stride = gdn_state_stride_elems | if self.gdn_f16 { 0x8000_0000 } else { 0 };
        self.lane_write = Some(LaneWritePipes {
            ple_conv,
            gdn_conv,
            gdn_scan,
            gdn_state_stride_elems: snap_stride,
            gdn_conv_stride_elems,
            ple_conv_stride_elems,
        });
        if self.cached_mode == 5 {
            self.cached_cmd = None;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn has_lane_write(&self) -> bool {
        self.lane_write.is_some()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn clear_lane_write(&mut self) {
        self.lane_write = None;
        if self.cached_mode == 5 {
            self.cached_cmd = None;
        }
    }

    /// Record (with 1-entry cache) and submit a 1-pass segmented cold-lane prefill that writes each segment's
    /// final recurrent states directly into its assigned lane's backing buffers (`frame[7] & 0x8000_0000 != 0`),
    /// optionally overlapping `prepare_ple` with Layer-0 GPU execution via `submit_runs_gated`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chunk_segmented_lane_admit(
        &mut self,
        gpu: &Gpu,
        n: usize,
        n_segs: usize,
        max_seg_len: usize,
        max_seg_pcount: usize,
        max_seg_grp: usize,
        prepare_ple: Option<&mut dyn FnMut(&Buf) -> Result<()>>,
    ) -> Result<f64> {
        ensure!(self.lane_write.is_some(), "lane_write pipelines not attached");
        self.run_chunk_inner(
            gpu,
            None,
            None,
            0,
            n,
            false,
            5,
            (n_segs as u32, max_seg_len as u32, max_seg_pcount as u32, max_seg_grp as u32),
            None,
            prepare_ple,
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
        self.run_chunk_inner(gpu, keep_opt, None, pos0, n, with_mtp, mode, (0, 0, 0, 0), None, None)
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
        self.run_chunk_inner(gpu, keep_opt, streamer, pos0, n, with_mtp, mode, (0, 0, 0, 0), None, None)
    }

    /// Like [`Self::run_chunk_mode_stream`], chaining an optional `tail_cmd` (e.g., final HC + LM head)
    /// into the same Metal command buffer on macOS and optionally overlapping `prepare_ple` (writing
    /// `i_pf_ple_emb` for Layer 1) with asynchronous Layer-0 GPU execution.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chunk_mode_stream_with_tail_and_ple(
        &mut self,
        gpu: &Gpu,
        keep_opt: Option<&[Buf]>,
        streamer: Option<&mut ModelMoeStreamer>,
        pos0: usize,
        n: usize,
        with_mtp: bool,
        mode: u8,
        tail_cmd: Option<&RecordedCmd>,
        prepare_ple: Option<&mut dyn FnMut(&Buf) -> Result<()>>,
    ) -> Result<f64> {
        self.run_chunk_inner(gpu, keep_opt, streamer, pos0, n, with_mtp, mode, (0, 0, 0, 0), tail_cmd, prepare_ple)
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
        tail_cmd: Option<&RecordedCmd>,
        prepare_ple: Option<&mut dyn FnMut(&Buf) -> Result<()>>,
    ) -> Result<f64> {
        let is_seg = seg_key.0 > 0;
        let do_mtp = !is_seg && with_mtp && self.mtp_steps.is_some();
        let eff_mode = if is_seg {
            if mode == 5 { 5 } else { 3 }
        } else if mode == 1 && !do_mtp && self.last_layer_kv_done_idx.is_some() {
            1
        } else if mode == 4 && streamer_opt.is_none() && !do_mtp && n > 1 && self.last_layer_ffn_idx.is_some() {
            4
        } else if mode == 2 && keep_opt.is_some() {
            2
        } else {
            0
        };
        let eff_log_span = if is_seg { seg_key.1 as usize } else { n };
        let use_sparse = self.allow_sparse && (pos0 + eff_log_span) > (self.top_blk as usize * 4 + 2);
        let max_valid_pool = ((pos0 + eff_log_span + 3) / 4) as u32;
        let sparse_key = max_valid_pool.div_ceil(32) | ((use_sparse as u32) << 31);

        if let Some(streamer) = streamer_opt {
            if let Some(prep) = prepare_ple {
                prep(&self.bufs[self.i_pf_ple_emb])?;
            }
            let keep = keep_opt.expect("streaming prefill requires keep slice");
            let (n_segs, max_seg_len, max_seg_pcount, max_seg_grp) = seg_key;
            let n32 = n as u32;
            let moe_bn = moe_bn_for(n);
            let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
            let hc_sk = if n <= 512 { PF_SPLIT_K } else { 1u32 };
            let max_pool = self.ctx / 4;
            let q_sub_cap = (self.big0_bytes / (max_pool as usize * 2)).max(32);
            let q_sub = ((q_sub_cap / 32).max(1) * 32).min(n) as u32;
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
                        PfStep::Mm { pi, pi_lg, int8, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                        let n_eff = n32 * *n_mult;
                        let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
                        if let Some(i8) = int8 {
                            if !is_seg && n_eff as usize >= i8.min_n && eff_sk == 1 && *n_mult == 1 {
                                let grp_sz = if i8.kgrp == 0 { *k } else { i8.kgrp };
                                let n_grp = *k / grp_sz;
                                let pc_repack = PcQ4PfInt8 { m: i8.repack_m, n: n_eff, k: *k, pad: i8.pad };
                                cur_pushes.push(bytemuck::bytes_of(&pc_repack).to_vec());
                                cur_meta.push((i8.pi_repack, (i8.repack_m * n_grp).div_ceil(4), 1, 1, i8.repack_bar));
                                let pc_mm = PcQ4PfInt8 { m: i8.matmul_m, n: n_eff, k: *k, pad: i8.pad };
                                let pc_mm_b = bytemuck::bytes_of(&pc_mm).to_vec();
                                if let Some(pqx) = i8.pi_quant_x {
                                    cur_pushes.push(pc_mm_b.clone());
                                    cur_meta.push((pqx, (n_eff * n_grp).div_ceil(4), 1, 1, false));
                                }
                                if let Some(pi_inj) = i8.pi_inj {
                                    cur_pushes.push(pc_mm_b.clone());
                                    cur_meta.push((i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                                    cur_pushes.push(pc_mm_b);
                                    cur_meta.push((pi_inj, 1, n_eff.div_ceil(64), 1, false));
                                } else {
                                    cur_pushes.push(pc_mm_b);
                                    cur_meta.push((i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                                }
                                idx += 1;
                                continue;
                            }
                        }
                        let use_lg = n > 512;
                        let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                        let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        cur_meta.push((p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                    }
                    PfStep::Gdn { pi, pi_f16, solve, gdn_idx, bar } => {
                        let pc = PcQ4GdnChunk {
                            block: *gdn_idx,
                            n_v_heads: self.n_v_heads,
                            n_k_heads: self.n_k_heads,
                            conv_dim: self.conv_dim,
                            snap_stride: self.gdn_state_elems,
                            n_tokens: if is_seg { 0 } else { n32 },
                        };
                        cur_pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        let (gx, gy) = self.gdn_grid(*solve, if is_seg { max_seg_len } else { n32 });
                        let sel_pi = if !is_seg && n >= PF_INT8_MIN_N { pi_f16.unwrap_or(*pi) } else { *pi };
                        cur_meta.push((sel_pi, gx, gy, if is_seg { n_segs } else { 1 }, *bar));
                    }
                    PfStep::GdnConv { pi, push, gx, bar, .. } => {
                        cur_pushes.push(push.clone());
                        cur_meta.push((*pi, *gx, if is_seg { max_seg_len } else { n32 }.div_ceil(PF_CONV_NAX_TOKENS), if is_seg { n_segs } else { 1 }, *bar));
                    }
                    PfStep::QsaFa { pi_dense, pi_sparse, pi_stage, pi_qsa_1s, pi_iq_mm, pi_iq_mm_lg, iq_nax, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_i8, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                        let total_toks = (pos0 + n).min(self.ctx as usize);
                        let n_blks_1s = total_toks.div_ceil(4);
                        let use_1s = pi_qsa_1s.filter(|_| {
                            !is_seg
                                && n >= 256
                                && (self.n_kv as usize) * n_blks_1s * 2080 <= self.big0_bytes
                        });
                        if let (false, Some(stage)) = (use_sparse, *pi_stage) {
                            let pc = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: if is_seg { 0 } else { n32 }, top_blk: 0, scale: 1.0 / (self.hd as f32).sqrt() };
                            let pc_b = bytemuck::bytes_of(&pc).to_vec();
                            if let Some((pi_rep, _, pi_dn1)) = use_1s {
                                let n_grp = n32.div_ceil(4);
                                cur_pushes.push(pc_b.clone());
                                cur_meta.push((stage, n_grp, self.n_kv, 1, *bar));
                                cur_pushes.push(pc_b.clone());
                                cur_meta.push((pi_rep, n_blks_1s as u32, self.n_kv, 2, true));
                                cur_pushes.push(pc_b);
                                cur_meta.push((pi_dn1, n_grp * self.n_kv, 1, 1, true));
                            } else {
                                for (pi, bar) in [(stage, *bar), (*pi_dense, true)] {
                                    cur_pushes.push(pc_b.clone());
                                    cur_meta.push((pi, if is_seg { max_seg_grp } else { n32.div_ceil(4) }, self.n_kv, if is_seg { n_segs } else { 1 }, bar));
                                }
                            }
                        } else if !use_sparse {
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
                            let (p_iq, bm_iq, bn_iq) = if *iq_nax {
                                (*pi_iq_mm, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS)
                            } else if n > 512 {
                                (*pi_iq_mm_lg, 64u32, 128u32)
                            } else {
                                (*pi_iq_mm, 64u32, 64u32)
                            };
                            let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                            cur_pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                            cur_meta.push((p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, *bar));
                            cur_pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                            cur_meta.push((*pi_iq_prep, self.idx_h, n32, 1, true));
                            if is_seg {
                                let sub_pool = ((pos0 as u32 + max_seg_len) / 4).min(max_pool);
                                let (gx, gy) = self.idx_score_grid(max_seg_len, sub_pool);
                                let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                cur_meta.push((*pi_idx_sc, gx, gy, n_segs, true));
                                cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                cur_meta.push((*pi_idx_top, max_seg_len, 1, n_segs, true));
                                let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                cur_meta.push((*pi_idx_union, max_seg_grp, 1, n_segs, true));
                                let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: 0, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                                let sp_gy = if pi_stage.is_some() { self.n_kv } else { self.sparse_head_groups() };
                                for (pi, bar) in pi_stage.map(|p| (p, false)).into_iter().chain([(*pi_sparse, true)]) {
                                    cur_pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                    cur_meta.push((pi, max_seg_grp, sp_gy, n_segs, bar));
                                }
                            } else {
                                let use_idx_i8 = pi_idx_i8.filter(|_| n >= 256);
                                if let Some((pi_code, _)) = use_idx_i8 {
                                    let blocks_all = ((pos0 as u32 + n32) / 4).min(max_pool);
                                    let entries = blocks_all.next_multiple_of(32) + n32.next_multiple_of(16) * self.idx_h;
                                    let pc_code = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                    cur_pushes.push(bytemuck::bytes_of(&pc_code).to_vec());
                                    cur_meta.push((pi_code, entries.div_ceil(8), 1, 1, true));
                                }
                                let mut q_off = 0u32;
                                while q_off < n32 {
                                    let q_cnt = q_sub.min(n32 - q_off);
                                    let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                                    let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                                    cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    if let Some((_, pi_sc_i8)) = use_idx_i8 {
                                        let gy_i8 = if q_cnt > 1024 { 8 } else { 4 };
                                        cur_meta.push((pi_sc_i8, q_cnt.div_ceil(64), gy_i8, 1, true));
                                    } else {
                                        let (gx, gy) = self.idx_score_grid(q_cnt, sub_pool);
                                        cur_meta.push((*pi_idx_sc, gx, gy, 1, true));
                                    }
                                    cur_pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    cur_meta.push((*pi_idx_top, q_cnt, 1, 1, true));
                                    q_off += q_cnt;
                                }
                                let n_grp = n32.div_ceil(4);
                                let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                cur_pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                cur_meta.push((*pi_idx_union, n_grp, 1, 1, true));
                                let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                                let pc_sp_b = bytemuck::bytes_of(&pc_sp).to_vec();
                                if let (Some(stage), Some((pi_rep, pi_sp1, _))) = (*pi_stage, use_1s) {
                                    cur_pushes.push(pc_sp_b.clone());
                                    cur_meta.push((stage, n_grp, self.n_kv, 1, false));
                                    cur_pushes.push(pc_sp_b.clone());
                                    cur_meta.push((pi_rep, n_blks_1s as u32, self.n_kv, 2, true));
                                    cur_pushes.push(pc_sp_b);
                                    cur_meta.push((pi_sp1, n_grp * self.n_kv, 1, 1, true));
                                } else {
                                    let sp_gy = if pi_stage.is_some() { self.n_kv } else { self.sparse_head_groups() };
                                    for (pi, bar) in pi_stage.map(|p| (p, false)).into_iter().chain([(*pi_sparse, true)]) {
                                        cur_pushes.push(pc_sp_b.clone());
                                        cur_meta.push((pi, n_grp, sp_gy, 1, bar));
                                    }
                                }
                            }
                        }
                    }
                    PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                        cur_pushes.push(push.clone());
                        let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                        cur_meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                    }
                    PfStep::OpI8 { pi, pi_i8, push, gx, gx_i8, gy_is_n, min_n, bar } => {
                        cur_pushes.push(push.clone());
                        let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                        let use_i8 = !is_seg && n >= *min_n;
                        cur_meta.push((if use_i8 { *pi_i8 } else { *pi }, if use_i8 { *gx_i8 } else { *gx }, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                    }
                    PfStep::HcLo { pi, lr, stride, hc, inv_hc, fused_int8, bar } => {
                        if !(*fused_int8 && !is_seg && n > 512) {
                            cur_pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                            cur_meta.push((*pi, 1, n32, 1, *bar));
                        }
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
            if let Some(tail) = tail_cmd {
                total_secs += gpu.submit_recorded(tail)?;
            }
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
            let seg_lane_write = eff_mode == 5;
            let max_pool = self.ctx / 4;
            let idx_sc = 1.0 / (self.idx_hd as f32).sqrt();
            let ple_step_idx = self.ple_step_idx;
            let mut ple_cut = 0usize;
            let push_list = |list: &[PfStep], n_step: usize, track_ple: bool, ple_cut_out: &mut usize, pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>| {
                let n32 = n_step as u32;
                let moe_bn = moe_bn_for(n_step);
                let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
                let hc_sk = if n_step <= 512 { PF_SPLIT_K } else { 1u32 };
                let q_sub_cap = (self.big0_bytes / (max_pool as usize * 2)).max(32);
                let q_sub = ((q_sub_cap / 32).max(1) * 32).min(n_step) as u32;
                let n_qblks = n32.div_ceil(32);
                for (step_idx, st) in list.iter().enumerate() {
                    if track_ple && ple_step_idx == Some(step_idx) {
                        *ple_cut_out = meta.len();
                    }
                    match st {
                        PfStep::Mm { pi, pi_lg, int8, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                            let n_eff = n32 * *n_mult;
                            let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
                            if let Some(i8) = int8 {
                                if !is_seg && n_eff as usize >= i8.min_n && eff_sk == 1 && *n_mult == 1 {
                                    let grp_sz = if i8.kgrp == 0 { *k } else { i8.kgrp };
                                    let n_grp = *k / grp_sz;
                                    let pc_repack = PcQ4PfInt8 { m: i8.repack_m, n: n_eff, k: *k, pad: i8.pad };
                                    pushes.push(bytemuck::bytes_of(&pc_repack).to_vec());
                                    meta.push((i8.pi_repack, (i8.repack_m * n_grp).div_ceil(4), 1, 1, i8.repack_bar));
                                    let pc_mm = PcQ4PfInt8 { m: i8.matmul_m, n: n_eff, k: *k, pad: i8.pad };
                                    let pc_mm_b = bytemuck::bytes_of(&pc_mm).to_vec();
                                    if let Some(pqx) = i8.pi_quant_x {
                                        pushes.push(pc_mm_b.clone());
                                        meta.push((pqx, (n_eff * n_grp).div_ceil(4), 1, 1, false));
                                    }
                                    if let Some(pi_inj) = i8.pi_inj {
                                        pushes.push(pc_mm_b.clone());
                                        meta.push((i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                                        pushes.push(pc_mm_b);
                                        meta.push((pi_inj, 1, n_eff.div_ceil(64), 1, false));
                                    } else {
                                        pushes.push(pc_mm_b);
                                        meta.push((i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                                    }
                                    continue;
                                }
                            }
                            let use_lg = n_step > 512;
                            let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                            let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                        }
                        PfStep::Moe { pipes_by_src, int8_moe, m, k, k_exp, bm, bar, .. } => {
                            let max_tiles = (self.n_expert + (n32 * *k_exp) / moe_bn + 1).min(n32 * *k_exp);
                            if let Some(im) = *int8_moe {
                                if !is_seg && n_step >= 512 {
                                    if let Some(pq) = im.pi_quant {
                                        let q_rows = if im.is_gu { n32 } else { n32 * *k_exp };
                                        let pc_q = PcQ4PfInt8 { m: *m, n: q_rows, k: *k, pad: 0 };
                                        pushes.push(bytemuck::bytes_of(&pc_q).to_vec());
                                        meta.push((pq, q_rows.div_ceil(4), 1, 1, im.q_bar && *bar));
                                    }
                                    let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                                    meta.push((im.pi_moe, m.div_ceil(*bm), max_tiles, 1, if im.pi_quant.is_some() { true } else { *bar }));
                                    continue;
                                }
                            }
                            let (pi16, pi32, pi64) = pipes_by_src[0];
                            let pi = if use_bn64 { pi64 } else if use_bn16 { pi16 } else { pi32 };
                            let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((pi, m.div_ceil(*bm), max_tiles, 1, *bar));
                        }
                        PfStep::Gdn { pi, pi_f16, solve, gdn_idx, bar } => {
                            let mut snap_stride = self.gdn_state_elems;
                            let mut sel_pi = if !is_seg && n_step >= PF_INT8_MIN_N { pi_f16.unwrap_or(*pi) } else { *pi };
                            #[cfg(target_os = "macos")]
                            if seg_lane_write && !*solve {
                                if let Some(ref lw) = self.lane_write {
                                    sel_pi = lw.gdn_scan[*gdn_idx as usize];
                                    snap_stride = lw.gdn_state_stride_elems;
                                }
                            }
                            let pc = PcQ4GdnChunk {
                                block: *gdn_idx,
                                n_v_heads: self.n_v_heads,
                                n_k_heads: self.n_k_heads,
                                conv_dim: self.conv_dim,
                                snap_stride,
                                n_tokens: if is_seg { 0 } else { n32 },
                            };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            let (gx, gy) = self.gdn_grid(*solve, if is_seg { max_seg_len } else { n32 });
                            meta.push((sel_pi, gx, gy, if is_seg { n_segs } else { 1 }, *bar));
                        }
                        PfStep::GdnConv { pi, gdn_idx, push, gx, bar } => {
                            let mut sel_pi = *pi;
                            let mut p = push.clone();
                            #[cfg(target_os = "macos")]
                            if seg_lane_write {
                                if let Some(ref lw) = self.lane_write {
                                    sel_pi = lw.gdn_conv[*gdn_idx as usize];
                                    p[16..20].copy_from_slice(&lw.gdn_conv_stride_elems.to_le_bytes());
                                }
                            }
                            let _ = gdn_idx;
                            pushes.push(p);
                            meta.push((sel_pi, *gx, if is_seg { max_seg_len } else { n32 }.div_ceil(PF_CONV_NAX_TOKENS), if is_seg { n_segs } else { 1 }, *bar));
                        }
                        PfStep::QsaFa { pi_dense, pi_sparse, pi_stage, pi_qsa_1s, pi_iq_mm, pi_iq_mm_lg, iq_nax, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_i8, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                            let total_toks = (pos0 + n_step).min(self.ctx as usize);
                            let n_blks_1s = total_toks.div_ceil(4);
                            let repack_gx = (n_blks_1s as u32).next_multiple_of(32);
                            let use_1s = pi_qsa_1s.filter(|_| {
                                !is_seg
                                    && n_step >= 256
                                    && (self.n_kv as usize) * (repack_gx as usize) * 2080 <= self.big0_bytes
                            });
                            if let (false, Some(stage)) = (use_sparse, *pi_stage) {
                                let pc = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: if is_seg { 0 } else { n32 }, top_blk: 0, scale: 1.0 / (self.hd as f32).sqrt() };
                                let pc_b = bytemuck::bytes_of(&pc).to_vec();
                                if let Some((pi_rep, _, pi_dn1)) = use_1s {
                                    let n_grp = n32.div_ceil(4);
                                    pushes.push(pc_b.clone());
                                    meta.push((stage, n_grp, self.n_kv, 1, *bar));
                                    pushes.push(pc_b.clone());
                                    meta.push((pi_rep, repack_gx, self.n_kv, 2, true));
                                    pushes.push(pc_b);
                                    meta.push((pi_dn1, n_grp * self.n_kv, 1, 1, true));
                                } else {
                                    for (pi, bar) in [(stage, *bar), (*pi_dense, true)] {
                                        pushes.push(pc_b.clone());
                                        meta.push((pi, if is_seg { max_seg_grp } else { n32.div_ceil(4) }, self.n_kv, if is_seg { n_segs } else { 1 }, bar));
                                    }
                                }
                            } else if !use_sparse {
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
                                let (p_iq, bm_iq, bn_iq) = if *iq_nax {
                                    (*pi_iq_mm, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS)
                                } else if n_step > 512 {
                                    (*pi_iq_mm_lg, 64u32, 128u32)
                                } else {
                                    (*pi_iq_mm, 64u32, 64u32)
                                };
                                let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                                pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                                meta.push((p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, *bar));

                                pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                                meta.push((*pi_iq_prep, self.idx_h, n32, 1, true));

                                if is_seg {
                                    let sub_pool = ((pos0 as u32 + max_seg_len) / 4).min(max_pool);
                                    let (gx, gy) = self.idx_score_grid(max_seg_len, sub_pool);
                                    let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: max_seg_len, top_blk: self.top_blk, scale: idx_sc };
                                    pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                    meta.push((*pi_idx_sc, gx, gy, n_segs, true));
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
                                    let sp_gy = if pi_stage.is_some() { self.n_kv } else { self.sparse_head_groups() };
                                    for (pi, bar) in pi_stage.map(|p| (p, false)).into_iter().chain([(*pi_sparse, true)]) {
                                        pushes.push(bytemuck::bytes_of(&pc_sp).to_vec());
                                        meta.push((pi, max_seg_grp, sp_gy, n_segs, bar));
                                    }
                                } else {
                                    let use_idx_i8 = pi_idx_i8.filter(|_| n_step >= 256);
                                    if let Some((pi_code, _)) = use_idx_i8 {
                                        let entries = idx_i8_code_entries_cached(pos0, n32, max_pool, self.idx_h);
                                        let pc_code = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                        pushes.push(bytemuck::bytes_of(&pc_code).to_vec());
                                        meta.push((pi_code, entries.div_ceil(8), 1, 1, true));
                                    }
                                    let mut q_off = 0u32;
                                    while q_off < n32 {
                                        let q_cnt = q_sub.min(n32 - q_off);
                                        let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                                        let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                                        pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                        if let Some((_, pi_sc_i8)) = use_idx_i8 {
                                            let gy_i8 = if q_cnt > 1024 { 8 } else { 4 };
                                            meta.push((pi_sc_i8, q_cnt.div_ceil(64), gy_i8, 1, true));
                                        } else {
                                            let (gx, gy) = self.idx_score_grid(q_cnt, sub_pool);
                                            meta.push((*pi_idx_sc, gx, gy, 1, true));
                                        }
                                        pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                                        meta.push((*pi_idx_top, q_cnt, 1, 1, true));
                                        q_off += q_cnt;
                                    }

                                    // 4-Query SLM Hash Union: merges sel[4*g..4*g+4] -> i_union_blks [ceil(N/4), 2049 u32]!
                                    let n_grp = n32.div_ceil(4);
                                    let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                                    pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                                    meta.push((*pi_idx_union, n_grp, 1, 1, true));

                                    // 4-Query Union (32 Q-rows!) Gather Sparse FlashAttention-2!
                                    let pc_sp = PcQ4QsaFaSparse {
                                        layer: *qsa_idx,
                                        ctx: self.ctx,
                                        n_head: self.n_head,
                                        n_kv: self.n_kv,
                                        n_tokens: n32,
                                        top_blk: self.top_blk,
                                        scale: 1.0 / (self.hd as f32).sqrt(),
                                    };
                                    let pc_sp_b = bytemuck::bytes_of(&pc_sp).to_vec();
                                    if let (Some(stage), Some((pi_rep, pi_sp1, _))) = (*pi_stage, use_1s) {
                                        pushes.push(pc_sp_b.clone());
                                        meta.push((stage, n_grp, self.n_kv, 1, false));
                                        pushes.push(pc_sp_b.clone());
                                        meta.push((pi_rep, repack_gx, self.n_kv, 2, true));
                                        pushes.push(pc_sp_b);
                                        meta.push((pi_sp1, n_grp * self.n_kv, 1, 1, true));
                                    } else {
                                        let sp_gy = if pi_stage.is_some() { self.n_kv } else { self.sparse_head_groups() };
                                        for (pi, bar) in pi_stage.map(|p| (p, false)).into_iter().chain([(*pi_sparse, true)]) {
                                            pushes.push(pc_sp_b.clone());
                                            meta.push((pi, n_grp, sp_gy, 1, bar));
                                        }
                                    }
                                }
                            }
                        }
                        PfStep::Op { pi, push, gx, gy_is_n, bar } => {
                            let mut sel_pi = *pi;
                            let mut p = push.clone();
                            #[cfg(target_os = "macos")]
                            if seg_lane_write {
                                if let Some(ref lw) = self.lane_write {
                                    if let Some(&(_, lp)) = lw.ple_conv.iter().find(|&&(si, _)| si == step_idx) {
                                        sel_pi = lp;
                                        p[8..12].copy_from_slice(&lw.ple_conv_stride_elems.to_le_bytes());
                                    }
                                }
                            }
                            pushes.push(p);
                            let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                            meta.push((sel_pi, *gx, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                        }
                        PfStep::OpI8 { pi, pi_i8, push, gx, gx_i8, gy_is_n, min_n, bar } => {
                            pushes.push(push.clone());
                            let gz = if is_seg && !*gy_is_n { n_segs } else { 1 };
                            let use_i8 = !is_seg && n_step >= *min_n;
                            meta.push((if use_i8 { *pi_i8 } else { *pi }, if use_i8 { *gx_i8 } else { *gx }, if *gy_is_n { n32 } else { 1 }, gz, *bar));
                        }
                        PfStep::HcLo { pi, lr, stride, hc, inv_hc, fused_int8, bar } => {
                            if !(*fused_int8 && !is_seg && n_step > 512) {
                                pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                                meta.push((*pi, 1, n32, 1, *bar));
                            }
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
                                if seg_lane_write {
                                    if *pass == 0 {
                                        pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                                        meta.push((*pi, n32, 1, 1, *bar));
                                    } else if *pass == 1 && max_seg_pcount > 0 {
                                        pushes.push(q4_op_push(PF_OP_IDX_K_POOL, *layer, self.ctx, self.idx_hd, self.rope_dims, *pass, self.rms_eps, self.rope_base));
                                        meta.push((*pi, max_seg_pcount, 1, n_segs, *bar));
                                    }
                                } else if use_sparse && *pass == 1 && max_seg_pcount > 0 {
                                    // Read-only segmented batch only populates sparse pooled blocks (no i_idx_raw writes!).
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
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.trunk_steps.len() + 192);
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(self.trunk_steps.len() + 192);
            let mut pushes_post: Vec<Vec<u8>> = Vec::new();
            let mut meta_post: Vec<(usize, u32, u32, u32, bool)> = Vec::new();
            if eff_mode == 4 {
                let ffn_idx = self.last_layer_ffn_idx.unwrap();
                push_list(&self.trunk_steps[..ffn_idx], n, true, &mut ple_cut, &mut pushes, &mut meta);
                push_list(&self.trunk_steps[ffn_idx..], 1, false, &mut ple_cut, &mut pushes_post, &mut meta_post);
            } else {
                let trunk_slice = match eff_mode {
                    1 => &self.trunk_steps[..self.last_layer_kv_done_idx.unwrap()],
                    2 | 3 | 5 => &self.trunk_steps[..self.trunk_steps.len() - 1], // omit CopyLast; append full n-row Copy (mode 2) or read i_pf_res_hc directly (modes 3/5)!
                    _ => &self.trunk_steps[..],
                };
                push_list(trunk_slice, n, true, &mut ple_cut, &mut pushes, &mut meta);
                if do_mtp && eff_mode == 0 {
                    if let Some(ref ms) = self.mtp_steps {
                        push_list(ms, n, false, &mut ple_cut, &mut pushes, &mut meta);
                    }
                }
            }
            let mut items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            if eff_mode == 4 {
                // Copy last token (n - 1) -> row 0 for layer-39 FFN inputs, then run final FFN + CopyLast at n = 1!
                let res_stride = (self.hc_dim * 4) as u64;
                let res_copy = if self.last_layer_res_bf16 { (self.hc_dim * 2) as u64 } else { res_stride };
                let attn_row = (self.e * self.sub_elem_bytes) as u64;
                let inj_row = (self.hc * 4) as u64;
                let last = (n - 1) as u64;
                items.push(Item::Copy(&self.bufs[self.i_pf_res_hc], last * res_stride, &self.bufs[self.i_pf_res_hc], 0, res_copy));
                items.push(Item::Copy(&self.bufs[self.i_attn_out], last * attn_row, &self.bufs[self.i_attn_out], 0, attn_row));
                items.push(Item::Copy(&self.bufs[self.i_pf_inj_inv], last * inj_row, &self.bufs[self.i_pf_inj_inv], 0, inj_row));
                items.extend(
                    meta_post
                        .iter()
                        .zip(pushes_post.iter())
                        .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar)),
                );
            }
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
            self.cached_ple_cut = ple_cut;
            self.cached_n = n;
            self.cached_mtp = do_mtp;
            self.cached_mode = eff_mode;
            self.cached_sparse_key = sparse_key;
            self.cached_seg_key = seg_key;
        }
        let pf_cmd = self.cached_cmd.as_ref().unwrap();
        #[cfg(target_os = "macos")]
        if let Some(prep) = prepare_ple {
            let cut = self.cached_ple_cut as u32;
            if cut > 0 && cut < pf_cmd.n_steps() {
                let pre = [vk::Run { cmd: pf_cmd, first: 0, count: cut, barrier: false }];
                let rest = pf_cmd.n_steps() - cut;
                let mut post = Vec::with_capacity(2);
                post.push(vk::Run { cmd: pf_cmd, first: cut, count: rest, barrier: false });
                if let Some(tail) = tail_cmd {
                    post.push(vk::Run { cmd: tail, first: 0, count: tail.n_steps(), barrier: true });
                }
                let ple_buf = &self.bufs[self.i_pf_ple_emb];
                return gpu.submit_runs_gated(&pre, &post, || prep(ple_buf));
            }
            prep(&self.bufs[self.i_pf_ple_emb])?;
        }
        #[cfg(not(target_os = "macos"))]
        if let Some(prep) = prepare_ple {
            prep(&self.bufs[self.i_pf_ple_emb])?;
        }
        #[cfg(target_os = "macos")]
        if let Some(tail) = tail_cmd {
            return gpu.submit_runs(&[
                vk::Run { cmd: pf_cmd, first: 0, count: pf_cmd.n_steps(), barrier: false },
                vk::Run { cmd: tail, first: 0, count: tail.n_steps(), barrier: true },
            ]);
        }
        let mut secs = gpu.submit_recorded(pf_cmd)?;
        if let Some(tail) = tail_cmd {
            secs += gpu.submit_recorded(tail)?;
        }
        Ok(secs)
    }

    /// Profile per-category isolated GPU timings on `n` tokens starting at `pos0`.
    pub(crate) fn profile_categories_at(&mut self, gpu: &Gpu, pos0: usize, n: usize, only: &[&str]) -> Result<()> {
        let _ = self.run_chunk(gpu, pos0, n, false)?;
        let base = self.run_chunk(gpu, pos0, n, false)?;
        let n32 = n as u32;
        let moe_bn = moe_bn_for(n);
        let (use_bn16, use_bn64) = (moe_bn == PF_MOE_BN_TINY, moe_bn == PF_MOE_BN_LARGE);
        let hc_sk = if n <= 512 { PF_SPLIT_K } else { 1u32 };
        let use_sparse = self.allow_sparse && (pos0 + n) > (self.top_blk as usize * 4 + 2);
        let max_pool = self.ctx / 4;
        let q_sub_cap = (self.big0_bytes / (max_pool as usize * 2)).max(32);
        let q_sub = ((q_sub_cap / 32).max(1) * 32).min(n) as u32;
        let idx_sc = 1.0 / (self.idx_hd as f32).sqrt();
        let mut pushes: Vec<Vec<u8>> = Vec::new();
        let mut tagged: Vec<(&'static str, usize, u32, u32, u32, bool)> = Vec::new();
        for st in &self.trunk_steps {
            match st {
                PfStep::Mm { pi, pi_lg, int8, m, k, bm, bn, bm_lg, bn_lg, sk, adaptive_sk, hc, n_mult, bar } => {
                    let n_eff = n32 * *n_mult;
                    let eff_sk = if *adaptive_sk { hc_sk } else { *sk };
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
                    if let Some(i8) = int8 {
                        if n_eff as usize >= i8.min_n && eff_sk == 1 && *n_mult == 1 {
                            let grp_sz = if i8.kgrp == 0 { *k } else { i8.kgrp };
                            let n_grp = *k / grp_sz;
                            let pc_repack = PcQ4PfInt8 { m: i8.repack_m, n: n_eff, k: *k, pad: i8.pad };
                            pushes.push(bytemuck::bytes_of(&pc_repack).to_vec());
                            tagged.push((tag, i8.pi_repack, (i8.repack_m * n_grp).div_ceil(4), 1, 1, i8.repack_bar));
                            let pc_mm = PcQ4PfInt8 { m: i8.matmul_m, n: n_eff, k: *k, pad: i8.pad };
                            let pc_mm_b = bytemuck::bytes_of(&pc_mm).to_vec();
                            if let Some(pqx) = i8.pi_quant_x {
                                pushes.push(pc_mm_b.clone());
                                tagged.push((tag, pqx, (n_eff * n_grp).div_ceil(4), 1, 1, false));
                            }
                            if let Some(pi_inj) = i8.pi_inj {
                                pushes.push(pc_mm_b.clone());
                                tagged.push((tag, i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                                pushes.push(pc_mm_b);
                                tagged.push((tag, pi_inj, 1, n_eff.div_ceil(64), 1, false));
                            } else {
                                pushes.push(pc_mm_b);
                                tagged.push((tag, i8.pi_matmul, i8.matmul_m.div_ceil(i8.tn), n_eff.div_ceil(i8.tm), 1, true));
                            }
                            continue;
                        }
                    }
                    let use_lg = n > 512;
                    let (p_sel, eff_bm, eff_bn) = if use_lg { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                    let pc = PcQ4Mm { m: *m, n: n_eff, k: *k, split_k: eff_sk, hc: *hc };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    tagged.push((tag, p_sel, m.div_ceil(eff_bm), n_eff.div_ceil(eff_bn), eff_sk, *bar));
                }
                PfStep::Moe { pipes_by_src, int8_moe, m, k, k_exp, bm, bar, .. } => {
                    let max_tiles = (self.n_expert + (n32 * *k_exp) / moe_bn + 1).min(n32 * *k_exp);
                    let tag = if *m < *k { "moe_gate_up" } else { "moe_down" };
                    if let Some(im) = *int8_moe {
                        if n >= 512 {
                            if let Some(pq) = im.pi_quant {
                                let q_rows = if im.is_gu { n32 } else { n32 * *k_exp };
                                let pc_q = PcQ4PfInt8 { m: *m, n: q_rows, k: *k, pad: 0 };
                                pushes.push(bytemuck::bytes_of(&pc_q).to_vec());
                                tagged.push((tag, pq, q_rows.div_ceil(4), 1, 1, im.q_bar && *bar));
                            }
                            let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            tagged.push((tag, im.pi_moe, m.div_ceil(*bm), max_tiles, 1, if im.pi_quant.is_some() { true } else { *bar }));
                            continue;
                        }
                    }
                    let (pi16, pi32, pi64) = pipes_by_src[0];
                    let pi = if use_bn64 { pi64 } else if use_bn16 { pi16 } else { pi32 };
                    let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    tagged.push((tag, pi, m.div_ceil(*bm), max_tiles, 1, *bar));
                }
                PfStep::Gdn { pi, pi_f16, solve, gdn_idx, bar } => {
                    let pc = PcQ4GdnChunk { block: *gdn_idx, n_v_heads: self.n_v_heads, n_k_heads: self.n_k_heads, conv_dim: self.conv_dim, snap_stride: self.gdn_state_elems, n_tokens: n32 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let (gx, gy) = self.gdn_grid(*solve, n32);
                    let sel_pi = if n >= PF_INT8_MIN_N { pi_f16.unwrap_or(*pi) } else { *pi };
                    tagged.push(("gdn_chunk_cm", sel_pi, gx, gy, 1, *bar));
                }
                PfStep::GdnConv { pi, push, gx, bar, .. } => {
                    pushes.push(push.clone());
                    tagged.push(("gdn_ops", *pi, *gx, n32.div_ceil(PF_CONV_NAX_TOKENS), 1, *bar));
                }
                PfStep::QsaFa { pi_dense, pi_sparse, pi_stage, pi_qsa_1s, pi_iq_mm, pi_iq_mm_lg, iq_nax, iq_m, iq_k, pi_iq_prep, pi_idx_sc, pi_idx_i8, pi_idx_top, pi_idx_union, qsa_idx, bar } => {
                    let total_toks = (pos0 + n).min(self.ctx as usize);
                    let n_blks_1s = total_toks.div_ceil(4);
                    let use_1s = pi_qsa_1s.filter(|_| {
                        n >= 256 && (self.n_kv as usize) * n_blks_1s * 2080 <= self.big0_bytes
                    });
                    if let (false, Some(stage)) = (use_sparse, *pi_stage) {
                        let pc = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, top_blk: 0, scale: 1.0 / (self.hd as f32).sqrt() };
                        let pc_b = bytemuck::bytes_of(&pc).to_vec();
                        if let Some((pi_rep, _, pi_dn1)) = use_1s {
                            let n_grp = n32.div_ceil(4);
                            pushes.push(pc_b.clone());
                            tagged.push(("qsa_prep", stage, n_grp, self.n_kv, 1, *bar));
                            pushes.push(pc_b.clone());
                            tagged.push(("qsa_fa2_cm", pi_rep, n_blks_1s as u32, self.n_kv, 2, true));
                            pushes.push(pc_b);
                            tagged.push(("qsa_fa2_cm", pi_dn1, n_grp * self.n_kv, 1, 1, true));
                        } else {
                            for (pi, bar) in [(stage, *bar), (*pi_dense, true)] {
                                pushes.push(pc_b.clone());
                                tagged.push((if pi == stage { "qsa_prep" } else { "qsa_fa2_cm" }, pi, n32.div_ceil(4), self.n_kv, 1, bar));
                            }
                        }
                    } else if !use_sparse {
                        let pc = PcQ4QsaFa { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, scale: 1.0 / (self.hd as f32).sqrt(), mask_stride: 0, tmask_stride: 0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        tagged.push(("qsa_fa2_cm", *pi_dense, n32.div_ceil(32), self.n_head, 1, *bar));
                    } else {
                        let (p_iq, bm_iq, bn_iq) = if *iq_nax {
                            (*pi_iq_mm, PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS)
                        } else if n > 512 {
                            (*pi_iq_mm_lg, 64u32, 128u32)
                        } else {
                            (*pi_iq_mm, 64u32, 64u32)
                        };
                        let pc_iq = PcQ4Mm { m: *iq_m, n: n32, k: *iq_k, split_k: 1, hc: 1 };
                        pushes.push(bytemuck::bytes_of(&pc_iq).to_vec());
                        tagged.push(("qsa_idx_q_mm", p_iq, iq_m.div_ceil(bm_iq), n32.div_ceil(bn_iq), 1, false));
                        pushes.push(q4_op_push(PF_OP_IDX_Q_PREP_F16, self.idx_h, self.idx_hd, self.rope_dims, 0, 0, self.rms_eps, self.rope_base));
                        tagged.push(("qsa_idx_q_prep", *pi_iq_prep, self.idx_h, n32, 1, true));
                        let use_idx_i8 = pi_idx_i8.filter(|_| n >= 256);
                        if let Some((pi_code, _)) = use_idx_i8 {
                            let blocks_all = ((pos0 as u32 + n32) / 4).min(max_pool);
                            let entries = blocks_all.next_multiple_of(32) + n32.next_multiple_of(16) * self.idx_h;
                            let pc_code = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                            pushes.push(bytemuck::bytes_of(&pc_code).to_vec());
                            tagged.push(("qsa_idx_score", pi_code, entries.div_ceil(8), 1, 1, true));
                        }
                        let mut q_off = 0u32;
                        while q_off < n32 {
                            let q_cnt = q_sub.min(n32 - q_off);
                            let sub_pool = ((pos0 as u32 + q_off + q_cnt) / 4).min(max_pool);
                            let pc_idx = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off, q_cnt, top_blk: self.top_blk, scale: idx_sc };
                            pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                            if let Some((_, pi_sc_i8)) = use_idx_i8 {
                                let gy_i8 = if q_cnt > 1024 { 8 } else { 4 };
                                tagged.push(("qsa_idx_score", pi_sc_i8, q_cnt.div_ceil(64), gy_i8, 1, true));
                            } else {
                                let (gx, gy) = self.idx_score_grid(q_cnt, sub_pool);
                                tagged.push(("qsa_idx_score", *pi_idx_sc, gx, gy, 1, true));
                            }
                            pushes.push(bytemuck::bytes_of(&pc_idx).to_vec());
                            tagged.push(("qsa_idx_topk", *pi_idx_top, q_cnt, 1, 1, true));
                            q_off += q_cnt;
                        }
                        let n_grp = n32.div_ceil(4);
                        let pc_u = PcQ4QsaIdx { layer: *qsa_idx, max_pool, q_off: 0, q_cnt: n32, top_blk: self.top_blk, scale: idx_sc };
                        pushes.push(bytemuck::bytes_of(&pc_u).to_vec());
                        tagged.push(("qsa_idx_union", *pi_idx_union, n_grp, 1, 1, true));
                        let pc_sp = PcQ4QsaFaSparse { layer: *qsa_idx, ctx: self.ctx, n_head: self.n_head, n_kv: self.n_kv, n_tokens: n32, top_blk: self.top_blk, scale: 1.0 / (self.hd as f32).sqrt() };
                        let pc_sp_b = bytemuck::bytes_of(&pc_sp).to_vec();
                        if let (Some(stage), Some((pi_rep, pi_sp1, _))) = (*pi_stage, use_1s) {
                            pushes.push(pc_sp_b.clone());
                            tagged.push(("qsa_prep", stage, n_grp, self.n_kv, 1, true));
                            pushes.push(pc_sp_b.clone());
                            tagged.push(("qsa_fa_sparse", pi_rep, n_blks_1s as u32, self.n_kv, 2, true));
                            pushes.push(pc_sp_b);
                            tagged.push(("qsa_fa_sparse", pi_sp1, n_grp * self.n_kv, 1, 1, true));
                        } else {
                            let sp_gy = if pi_stage.is_some() { self.n_kv } else { self.sparse_head_groups() };
                            for &pi in pi_stage.iter().chain([pi_sparse]) {
                                pushes.push(pc_sp_b.clone());
                                // A barrier before the staging too: here it follows the attention of the layer before.
                                tagged.push((if Some(pi) == *pi_stage { "qsa_prep" } else { "qsa_fa_sparse" }, pi, n_grp, sp_gy, 1, true));
                            }
                        }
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
                PfStep::OpI8 { pi, pi_i8, push, gx, gx_i8, gy_is_n, min_n, bar } => {
                    pushes.push(push.clone());
                    let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    let tag = match op {
                        PF_OP_HC_NORM_F16 | PF_OP_HC_COMBINE_NORM_F16 => "hc_ops",
                        PF_OP_GDN_NORM_GATE_F16 => "gdn_ops",
                        PF_OP_MOE_SHEXP_COMBINE => "moe_combine",
                        _ => "other_ops",
                    };
                    let use_i8 = n >= *min_n;
                    tagged.push((tag, if use_i8 { *pi_i8 } else { *pi }, if use_i8 { *gx_i8 } else { *gx }, if *gy_is_n { n32 } else { 1 }, 1, *bar));
                }
                PfStep::HcLo { pi, lr, stride, hc, inv_hc, fused_int8, bar } => {
                    if !(*fused_int8 && n > 512) {
                        pushes.push(q4_op_push(PF_OP_HC_LO_SILU_F16, *lr, *stride, *hc, hc_sk, n32, *inv_hc, 0.0));
                        tagged.push(("hc_ops", *pi, 1, n32, 1, *bar));
                    }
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
            if !only.is_empty() && !only.iter().any(|o| tag.contains(o)) {
                continue;
            }
            cats.entry(tag).or_default().push(idx);
        }
        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        ensure!(!cats.is_empty(), "no prefill category matches {only:?}");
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
            "=== Qwen4 Prefill per-category GPU time (pp{n} at {pos0}: full={:.2} ms [{:.1} t/s], sum={:.2} ms) ===",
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

fn idx_i8_code_entries_cached(pos0: usize, n32: u32, max_pool: u32, idx_h: u32) -> u32 {
    // Match `sparse_key`'s ceiling `max_valid_pool = (pos0 + n + 3) / 4` so every `(pos0, n)` sharing
    // the cached `RecordedCmd` dispatches enough threadgroups for `SPEC_0 == 8`'s runtime `k_end`.
    let blocks_all = ((pos0 as u32 + n32 + 3) / 4).min(max_pool);
    blocks_all.next_multiple_of(32) + n32.next_multiple_of(16) * idx_h
}

fn moe_down_quant_bar(reuse_sh_xi8: bool, moe_i8_disjoint_from_int8: bool) -> bool {
    !(reuse_sh_xi8 && moe_i8_disjoint_from_int8)
}

#[cfg(test)]
mod moe_bn_tests {
    use super::*;

    #[test]
    fn idx_i8_cached_code_grid_covers_entire_sparse_key_bucket() {
        let (n, max_pool, idx_h) = (512u32, 4096u32, 4u32);
        let key_of = |pos: usize| (((pos + n as usize + 3) / 4) as u32).div_ceil(32);
        for pos_rec in 2048usize..2180 {
            let k_rec = key_of(pos_rec);
            let dispatched = idx_i8_code_entries_cached(pos_rec, n, max_pool, idx_h).div_ceil(8) * 8;
            for pos_run in 2048usize..2180 {
                if key_of(pos_run) != k_rec {
                    continue;
                }
                let blocks_run = ((pos_run as u32 + n) / 4).min(max_pool);
                let need = blocks_run.next_multiple_of(32) + n.next_multiple_of(16) * idx_h;
                assert!(
                    dispatched >= need,
                    "cached SPEC_0=8 grid under-dispatched: recorded at pos0={pos_rec} ({dispatched} entries) < needed at pos0={pos_run} ({need} entries, same sparse_key={k_rec})"
                );
            }
        }
    }

    #[test]
    fn moe_down_quant_bar_guards_ibig2_overlap() {
        assert!(moe_down_quant_bar(false, false));
        assert!(moe_down_quant_bar(false, true));
        assert!(moe_down_quant_bar(true, false), "must barrier before moe_down quant when moe_i8 overlaps int8_scratch in i_big2");
        assert!(!moe_down_quant_bar(true, true));
    }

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
