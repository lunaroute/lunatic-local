//! Native Apple Silicon Metal 4 / Metal 3 inference engine for
//! `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano / ML5).
//!
//! Features:
//!   - 40 folded hybrid blocks (`32` 3-Householder `GDP` + `8` `DSA` `fp8_ds_mla` Sparse-MQA,
//!     `4` Dense `ClampedReLU2` FFNs + `28` `512`-expert `MXFP4` Latent `ShortcutMoE`s)
//!   - Metal 4 `RecordedCmd` capture for `M = 1` decode, `M = 2..=4` MTP verify, and `MTP` draft
//!   - Depth-3 `MTP` (`mtp_layers.0`) adaptive speculative decoding with zero-recompute rollback
//!   - 16-slot GPU-resident `NemoPrefixRing` with lineage-tracked DSA KV reuse & `[/THINK]` snapback
//!   - `NemoSuffixTable` for OpenAI `"prediction"` burst drafting (and opt-in `LUNATIC_CTX_BURST=1`)
//!   - Reproducible position-seeded `T > 0` sampling (`top_k`, `top_p`, `min_p`)
//!   - M5 NAX PR #78/#80 compliant `USE_MPP` matrix kernels with automatic `USE_MPP=0` fallback

pub mod prefix;
pub mod weights;

#[cfg(test)]
mod tests;

use crate::moe_stream::{DecodeM1Plan, MoeStreamStats, PrefillMoeSource};
use crate::nemochonk_config::{discover_nemochonk_mtp_gguf, NemoChonkConfig, NemoMixerKind};
use crate::sample;
use anyhow::{Context, ensure, Result};
use half::bf16;
use kernels::inkling::{
    pipe_id_misc_m_tab_rows, pipe_id_misc_m_tab_strided, pipe_kq_contig_m, PcIdMisc, PcQ8,
    MISC_F32,
};
use kernels::qwen4::{
    canonical_misc_fmt, canonical_mm_fmt, canonical_moe_fmt, pipe_q4_mm_acc,
    pipe_q4_moe_mm_strided, pipe_q8_m_opt_rows, PcQ4Mm, PcQ4MoeMm,
};
use prefix::{alloc_zeroed, GdpStateSlot, NemoPrefixRing, NemoSuffixTable};
use quant::Canonical;
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};
use weights::{
    LinearWeight, NemoChonkWeightsMetal, NemoDsaMetal, NemoFfnMetal, NemoLatentMoEMetal,
    NemoMixerMetal, NemoRoutedExpertsMetal, NemoWideConnMetal, QscSubLinear,
};

const MSL: &str = include_str!("../nemochonk.metal");
const MAX_SPEC_W: usize = 4;
const DSA_SCORE_STRIP_M: usize = 128;
const ARGMAX_PARTS: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct NemoChonkMetalOpts {
    pub fp8_weights: bool,
    pub kv_fp8: bool,
    pub load_mtp: bool,
    pub use_recorded: bool,
}

impl Default for NemoChonkMetalOpts {
    fn default() -> Self {
        Self {
            fp8_weights: true,
            kv_fp8: true,
            load_mtp: true,
            use_recorded: std::env::var("LUNATIC_NEMOCHONK_NO_RECORD").as_deref() != Ok("1"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NemoSpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub cached_tokens: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub verify_secs: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct NemoSampleCfg {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub rep_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for NemoSampleCfg {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            rep_penalty: 1.0,
            presence_penalty: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NcFrame {
    pub base_pos: i32,
    pub num_tokens: i32,
    pub tok_slot: i32,
    pub save_ckpts: i32,
    pub topk: i32,
    pub max_seq_kv: i32,
    pub num_splits: i32,
    pub pad0: i32,
}

pub fn env_use_mpp(gpu: &Gpu) -> i32 {
    match std::env::var("LUNATIC_NEMOCHONK_MPP").as_deref() {
        Ok("0") => 0,
        Ok("1") => i32::from(gpu.has_metal4()),
        _ => i32::from(gpu.has_metal4() && gpu.has_nax()),
    }
}

pub fn compile_op(gpu: &Gpu, op: u32, bufs: &[&Buf], push_size: u32, local_size: u32) -> Result<Pipe> {
    compile_op_mpp(gpu, op, bufs, push_size, local_size, env_use_mpp(gpu))
}

pub fn compile_op_mpp(
    gpu: &Gpu,
    op: u32,
    bufs: &[&Buf],
    push_size: u32,
    local_size: u32,
    mpp_req: i32,
) -> Result<Pipe> {
    let build = |m: i32| -> Result<Pipe> {
        let src = format!("#define OP {op}\n#define USE_MPP {m}\n{MSL}");
        gpu.native_pipe(&src, bufs, push_size, local_size)
    };
    if mpp_req > 0 && matches!(op, 10 | 12) {
        match build(mpp_req) {
            Ok(p) => Ok(p),
            Err(e) => {
                eprintln!("[nemochonk] MPP op {op} compile failed ({e}); falling back to USE_MPP=0");
                build(0)
            }
        }
    } else {
        build(0)
    }
}

pub fn compile_op_mpp_strict(
    gpu: &Gpu,
    op: u32,
    bufs: &[&Buf],
    push_size: u32,
    local_size: u32,
    mpp_req: i32,
) -> Result<Pipe> {
    let m = if mpp_req > 0 && matches!(op, 10 | 12) { mpp_req } else { 0 };
    let strict = i32::from(m > 0);
    let src = format!("#define OP {op}\n#define USE_MPP {m}\n#define NC_STRICT_MPP {strict}\n{MSL}");
    gpu.native_pipe(&src, bufs, push_size, local_size)
}

#[derive(Debug, Clone, Copy)]
pub struct NemoBudgetBytes {
    pub weights: u64,
    pub kv: u64,
    pub state: u64,
    pub fixed: u64,
}

impl NemoBudgetBytes {
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.kv)
            .saturating_add(self.state)
            .saturating_add(self.fixed)
    }
}

/// Validates all checkpoint dimensions against fixed Metal shader storage limits.
pub fn validate_metal_config(cfg: &NemoChonkConfig) -> Result<()> {
    ensure!(cfg.n_kv_heads == 1, "NemoChonk Metal requires n_kv_heads == 1 (got {})", cfg.n_kv_heads);
    ensure!((1..=16).contains(&cfg.n_heads), "NemoChonk Metal requires 1 <= n_heads <= 16 (got {})", cfg.n_heads);
    ensure!(
        cfg.head_dim > 0 && cfg.head_dim <= 256 && cfg.head_dim.is_multiple_of(32),
        "NemoChonk Metal requires head_dim <= 256 and divisible by 32 (got {})",
        cfg.head_dim
    );
    ensure!(cfg.dsa_n_heads <= 4, "NemoChonk Metal requires dsa_n_heads <= 4 (got {})", cfg.dsa_n_heads);
    ensure!(
        cfg.dsa_head_dim > 0 && cfg.dsa_head_dim <= 128 && cfg.dsa_head_dim.is_multiple_of(4),
        "NemoChonk Metal requires 0 < dsa_head_dim <= 128 and divisible by 4 (got {})",
        cfg.dsa_head_dim
    );
    ensure!(cfg.dim > 0 && cfg.dim.is_multiple_of(32), "NemoChonk Metal requires dim divisible by 32 (got {})", cfg.dim);
    ensure!(cfg.num_residuals == 3, "NemoChonk Metal requires num_residuals == 3 (got {})", cfg.num_residuals);
    ensure!(
        cfg.moe_num_experts >= 1 && cfg.moe_num_experts <= 512,
        "NemoChonk Metal requires 1 <= moe_num_experts <= 512 (got {})",
        cfg.moe_num_experts
    );
    ensure!(
        cfg.moe_top_k >= 1 && cfg.moe_top_k <= cfg.moe_num_experts.min(16),
        "NemoChonk Metal requires 1 <= moe_top_k <= min(num_experts, 16) (got {})",
        cfg.moe_top_k
    );
    ensure!(
        cfg.moe_latent_dim > 0 && cfg.moe_latent_dim.is_multiple_of(32),
        "NemoChonk Metal requires moe_latent_dim divisible by 32 (got {})",
        cfg.moe_latent_dim
    );
    ensure!(
        cfg.moe_expert_hidden_dim > 0 && cfg.moe_expert_hidden_dim.is_multiple_of(32),
        "NemoChonk Metal requires moe_expert_hidden_dim divisible by 32 (got {})",
        cfg.moe_expert_hidden_dim
    );
    if cfg.num_gdp_blocks() > 0 {
        ensure!(cfg.gdp_qk_head_dim == 128, "NemoChonk Metal requires gdp_qk_head_dim == 128 (got {})", cfg.gdp_qk_head_dim);
        ensure!(cfg.gdp_v_head_dim == 64, "NemoChonk Metal requires gdp_v_head_dim == 64 (got {})", cfg.gdp_v_head_dim);
        ensure!(cfg.gdp_num_householder == 3, "NemoChonk Metal requires gdp_num_householder == 3 (got {})", cfg.gdp_num_householder);
        ensure!(cfg.gdp_conv_kernel == 4, "NemoChonk Metal requires gdp_conv_kernel == 4 (got {})", cfg.gdp_conv_kernel);
    }
    // The FP8 DSA KV layout is Mistral's 528-byte (`2*256 + 16`) row format. Require the
    // matching head width whenever the config asks for FP8 KV rather than silently using it
    // for a different layout.
    if cfg.dsa_fp8_kv_cache || (cfg.mtp_n_layers > 0 && cfg.mtp_fp8_kv_cache) {
        ensure!(
            cfg.head_dim == 256,
            "NemoChonk Metal FP8 DSA KV cache requires head_dim == 256 (got {})",
            cfg.head_dim
        );
    }
    ensure!(
        cfg.dsa_fp8_indexer,
        "NemoChonk Metal requires dsa.fp8_indexer == true"
    );
    ensure!(
        cfg.moe_latent_rms_norm,
        "NemoChonk Metal requires moe.expert_latent_rms_norm == true"
    );
    if cfg.mtp_n_layers > 0 {
        ensure!(
            cfg.mtp_n_layers == 1,
            "NemoChonk Metal supports exactly 1 MTP layer (got {})",
            cfg.mtp_n_layers
        );
        ensure!(
            cfg.mtp_is_moe,
            "NemoChonk Metal only supports MoE MTP (got mtp.is_moe == false)"
        );
    }
    Ok(())
}

/// Estimates complete Metal working-set bytes (weights, trunk+MTP KV, GDP state,
/// checkpoints, prefix ring, score strip, and scratch) with checked arithmetic.
pub fn estimate_metal_budget_bytes(
    cfg: &NemoChonkConfig,
    max_ctx: usize,
    chunk_size: usize,
    opts: NemoChonkMetalOpts,
) -> Result<NemoBudgetBytes> {
    let eff_ctx = max_ctx.max(1).min(cfg.max_position_embeddings) as u64;
    let eff_chunk = chunk_size.max(1).min(max_ctx.max(1)).min(1024) as u64;
    let max_batch = eff_chunk.max(MAX_SPEC_W as u64);
    let strip_m = max_batch.min(DSA_SCORE_STRIP_M as u64);
    let lin_b = |elems: usize| -> Result<u64> {
        let e = elems as u64;
        if opts.fp8_weights {
            e.checked_add(e / 32).ok_or_else(|| anyhow::anyhow!("budget overflow"))
        } else {
            e.checked_mul(2).ok_or_else(|| anyhow::anyhow!("budget overflow"))
        }
    };
    let cmul = |a: u64, b: u64| a.checked_mul(b).ok_or_else(|| anyhow::anyhow!("budget overflow"));
    let cadd = |a: u64, b: u64| a.checked_add(b).ok_or_else(|| anyhow::anyhow!("budget overflow"));

    let load_mtp = opts.load_mtp && cfg.mtp_n_layers > 0;
    let moe_blocks = cfg
        .blocks
        .iter()
        .filter(|b| b.ffn == crate::nemochonk_config::NemoFfnKind::LatentMoE)
        .count()
        + usize::from(load_mtp && cfg.mtp_is_moe);
    let dense_blocks = cfg
        .blocks
        .iter()
        .filter(|b| b.ffn == crate::nemochonk_config::NemoFfnKind::Dense)
        .count();

    let emb = cadd(cmul(cfg.vocab_size as u64, (cfg.dim * 2) as u64)?, lin_b(cfg.vocab_size * cfg.dim)?)?;
    let moe_per = {
        let e = cfg.moe_num_experts as u64;
        let lat = cfg.moe_latent_dim as u64;
        let hid = cfg.moe_expert_hidden_dim as u64;
        let experts = cmul(
            e,
            cadd(
                cmul(hid, lat / 2 + lat / 32)?,
                cmul(lat, hid / 2 + hid / 32)?,
            )?,
        )?;
        let gd = cmul((cfg.moe_num_experts + cfg.moe_latent_dim) as u64, (cfg.dim * 2) as u64)?;
        let up = lin_b(cfg.moe_latent_dim * cfg.dim)?;
        let sh = cmul(2, lin_b(cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts * cfg.dim)?)?;
        cadd(cadd(experts, gd)?, cadd(up, sh)?)?
    };
    let dense_per = cmul(2, lin_b(cfg.hidden_dim * cfg.dim)?)?;
    let gdp_per = cadd(
        lin_b((cfg.gdp_conv_dim() + cfg.gdp_o_dim() + cfg.gdp_v_heads * (1 + cfg.gdp_num_householder)) * cfg.dim)?,
        lin_b(cfg.dim * cfg.gdp_o_dim())?,
    )?;
    let dsa_per = cadd(
        lin_b(((cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim + cfg.n_heads * cfg.head_dim + cfg.dsa_n_heads * cfg.dsa_head_dim) * cfg.dim)?,
        cmul((cfg.dsa_head_dim + cfg.dsa_n_heads) as u64, (cfg.dim * 2) as u64)?,
    )?;
    let mtp_fuse = if load_mtp { lin_b(cfg.dim * cfg.dim * 2)? } else { 0 };
    let n_dsa_w = cfg.num_dsa_blocks() + usize::from(load_mtp) * cfg.mtp_n_layers;
    let weights = [
        emb,
        cmul(moe_blocks as u64, moe_per)?,
        cmul(dense_blocks as u64, dense_per)?,
        cmul(cfg.num_gdp_blocks() as u64, gdp_per)?,
        cmul(n_dsa_w as u64, dsa_per)?,
        mtp_fuse,
    ]
    .into_iter()
    .try_fold(0u64, cadd)?;

    let idx_row = (cfg.dsa_head_dim + 4) as u64;
    let trunk_fp8 = cfg.dsa_fp8_kv_cache && opts.kv_fp8;
    let trunk_kv_row = if trunk_fp8 { (2 * cfg.head_dim + 16) as u64 } else { (2 * cfg.head_dim * 2) as u64 };
    let mtp_kv_row = if cfg.mtp_fp8_kv_cache && opts.kv_fp8 {
        (2 * cfg.head_dim + 16) as u64
    } else {
        (2 * cfg.head_dim * 2) as u64
    };
    let trunk_kv = cmul(cmul(cfg.num_dsa_blocks() as u64, eff_ctx)?, cadd(trunk_kv_row, idx_row)?)?;
    let mtp_kv = if load_mtp {
        cmul(cmul(cfg.mtp_n_layers as u64, eff_ctx)?, cadd(mtp_kv_row, idx_row)?)?
    } else {
        0
    };
    let kv = cadd(trunk_kv, mtp_kv)?;

    let gdp_one = cadd(
        cmul(cfg.gdp_v_heads as u64, (cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4) as u64)?,
        cmul(cfg.gdp_conv_dim() as u64, ((cfg.gdp_conv_kernel - 1) * 2) as u64)?,
    )?;
    let state = cmul(cfg.num_gdp_blocks() as u64, gdp_one)?;
    let n_ring_slots = if cfg.blocks.len() <= 8 { 4u64 } else { 16u64 };
    let ckpts = cmul(state, MAX_SPEC_W.saturating_sub(1) as u64)?;
    let ring = cmul(state, n_ring_slots)?;
    let align16 = |sz: u64| -> Result<u64> {
        let base = sz.max(16);
        base.checked_add(15).map(|v| v & !15).ok_or_else(|| anyhow::anyhow!("budget overflow"))
    };
    let topk_cap = cfg.dsa_topk.max(cfg.mtp_dsa_topk).min(max_ctx.max(1)) as u64;
    let sh_hid = cmul(cfg.moe_expert_hidden_dim as u64, cfg.moe_num_shared_experts as u64)?;
    let dense_h_max = (cfg.hidden_dim as u64).max(sh_hid);
    let qkv_stride = cmul((cfg.n_heads + 2 * cfg.n_kv_heads) as u64, cfg.head_dim as u64)?;
    let gdp_proj_stride = (cfg.gdp_conv_dim()
        + cfg.gdp_o_dim()
        + cfg.gdp_v_heads
        + cfg.gdp_v_heads * cfg.gdp_num_householder) as u64;
    let max_splits = if max_ctx >= 512 { 8u64 } else { 1u64 };
    let dim_u = cfg.dim as u64;
    let score_strip = align16(cmul(cmul(strip_m, eff_ctx)?, 2)?)?;
    let logits_buf = align16(cmul(cmul(MAX_SPEC_W as u64, cfg.vocab_size as u64)?, 4)?)?;
    let moe_scratch = cadd(
        align16(cmul(cmul(max_batch, cfg.moe_top_k as u64)?, (cfg.moe_expert_hidden_dim * 4) as u64)?)?,
        align16(cmul(cmul(max_batch, cfg.moe_top_k as u64)?, (cfg.moe_latent_dim * 4) as u64)?)?,
    )?;
    // Exact per-batch workspace bytes matching `Workspace` allocations in `open_with_gpu`.
    let per_tok_bytes = [
        4u64,
        cmul(cfg.num_residuals as u64, cmul(dim_u, 2)?)?,
        cmul(dim_u, 2)? * 7,
        cmul(gdp_proj_stride, 2)?,
        cmul(cfg.gdp_conv_dim() as u64, 2)?,
        cmul(cfg.gdp_v_heads as u64, 4 * 128 * 4)?,
        cmul(cfg.gdp_v_heads as u64, 4 * 4)?,
        cmul(cfg.gdp_o_dim() as u64, 6)?,
        cmul(qkv_stride, 2)?,
        cmul(dim_u, 2)?,
        cmul(cfg.dsa_n_heads as u64, cmul(cfg.dsa_head_dim as u64, 3)?)?,
        cmul((cfg.dsa_head_dim + cfg.dsa_n_heads) as u64, 2)?,
        cmul(cfg.dsa_n_heads as u64, 4)?,
        cmul(topk_cap, 4)?,
        cmul(cmul(cfg.n_heads as u64, cfg.head_dim as u64)?, 2)?,
        cmul(dense_h_max, 2)?,
        cmul((cfg.moe_num_experts + cfg.moe_latent_dim) as u64, 2)?,
        cmul(cfg.moe_latent_dim as u64, 6)?,
        cmul(cfg.moe_top_k as u64, 20)?, // ids + wts + sorted + tile_map (8B)
        cmul(dim_u, 8)?, // mtp_cat (4B) + mtp_res (2B) + mtp_step_h (2B)
    ]
    .into_iter()
    .try_fold(0u64, cadd)?;
    let ws_batch = cmul(max_batch, per_tok_bytes)?;
    let split_scratch = cadd(
        align16(cmul(cmul(MAX_SPEC_W as u64, cfg.n_heads as u64)?, cmul(max_splits, (cfg.head_dim * 4) as u64)?)?)?,
        align16(cmul(cmul(MAX_SPEC_W as u64, cfg.n_heads as u64)?, cmul(max_splits, 8)?)?)?,
    )?;
    let fixed_misc = cadd(
        align16(cmul(cfg.moe_num_experts as u64 + 1, 4)?)?,
        align16(cmul(cfg.moe_num_experts as u64, 8)?)?,
    )?;
    let mtp_prev_h = align16(cmul(dim_u, 2)?)?;
    let fixed = [ckpts, ring, score_strip, logits_buf, moe_scratch, ws_batch, split_scratch, fixed_misc, mtp_prev_h, 16u64 << 20]
        .into_iter()
        .try_fold(0u64, cadd)?;

    Ok(NemoBudgetBytes { weights, kv, state, fixed })
}

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b).max(1) as u32
}

#[inline]
fn bytes_of<T: bytemuck::Pod>(v: &T) -> &[u8] {
    bytemuck::bytes_of(v)
}

#[inline]
fn linear_op_gemv(w: &LinearWeight) -> u32 {
    match w {
        LinearWeight::Mxfp8 { .. } => 9,
        LinearWeight::Bf16(_) => 11,
        LinearWeight::Qsc { .. } => unreachable!(),
    }
}

#[inline]
fn linear_op_gemm(w: &LinearWeight) -> u32 {
    match w {
        LinearWeight::Mxfp8 { .. } => 10,
        LinearWeight::Bf16(_) => 12,
        LinearWeight::Qsc { .. } => unreachable!(),
    }
}

fn build_linear_pipe(
    gpu: &Gpu,
    is_gemm: bool,
    frame: &Buf,
    x: &Buf,
    w: &LinearWeight,
    out_bf16: &Buf,
    out_f32: &Buf,
) -> Result<Pipe> {
    let op = if is_gemm { linear_op_gemm(w) } else { linear_op_gemv(w) };
    match w {
        LinearWeight::Mxfp8 { codes, scales } => {
            let local = if is_gemm { 256 } else { 128 };
            compile_op(gpu, op, &[frame, x, codes, scales, out_bf16, out_f32], 16, local)
        }
        LinearWeight::Bf16(wb) => {
            compile_op(gpu, op, &[frame, x, wb, out_bf16, out_f32], 16, 128)
        }
        LinearWeight::Qsc { .. } => unreachable!(),
    }
}

#[derive(Clone, Copy)]
struct QscBuildCtx<'a> {
    keep: &'a [Buf],
    dummy_idx: usize,
    tab_idx: usize,
    zero_id_idx: usize,
    ones_rw_idx: usize,
}

struct QscDecodeStep {
    pipe: Pipe,
    pc: Vec<u8>,
    gx: u32,
    is_mm_3d: bool,
}

struct QscPrefillStep {
    pipe: Pipe,
    rows: u32,
    cols: u32,
}

struct QscPartPipes {
    decode_m: [QscDecodeStep; MAX_SPEC_W],
    prefill: QscPrefillStep,
    cast_bf16: Option<(Pipe, [u8; 16], u32)>,
}

enum LinearPipes {
    Native {
        gemv: Pipe,
        gemm: Pipe,
        out_dim: usize,
        is_mxfp8: bool,
        pc: [u8; 16],
    },
    Qsc {
        prep_dec: Pipe,
        prep_dec_pc: [u8; 16],
        prep_pf: Pipe,
        prep_pf_pc: [u8; 16],
        in_dim: usize,
        parts: Vec<QscPartPipes>,
    },
}

fn build_qsc_decode_step(
    gpu: &Gpu,
    ws: &Workspace,
    qctx: QscBuildCtx<'_>,
    sub: &QscSubLinear,
    out_f32: &Buf,
    m: u32,
) -> Result<QscDecodeStep> {
    let codes = &qctx.keep[sub.codes_idx];
    let params = &qctx.keep[sub.params_idx];
    let rows = sub.rows as u32;
    let k = sub.cols as u32;
    match sub.canon {
        Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
            let pipe = pipe_kq_contig_m(gpu, sub.canon, m, codes, params, &ws.qsc_q8, &ws.qsc_sa, out_f32)?;
            let pc = kernels::PcL4t {
                n_rows: rows,
                n_blocks: k / 256,
            };
            Ok(QscDecodeStep {
                pipe,
                pc: bytemuck::bytes_of(&pc).to_vec(),
                gx: rows.div_ceil(8),
                is_mm_3d: false,
            })
        }
        Canonical::Q8 => {
            let one_row = rows <= 512 && k >= 2048;
            let two_rows = cfg!(target_os = "macos") && !one_row && rows >= 512;
            let pipe = pipe_q8_m_opt_rows(gpu, m, one_row, two_rows, codes, params, &ws.qsc_q8, &ws.qsc_sa, out_f32)?;
            let pc = PcQ8 {
                n_rows: rows,
                n_blocks: k / 32,
                mode: 0,
            };
            let gx = if one_row {
                rows
            } else if two_rows {
                rows.div_ceil(16)
            } else {
                rows.div_ceil(8)
            };
            Ok(QscDecodeStep {
                pipe,
                pc: bytemuck::bytes_of(&pc).to_vec(),
                gx,
                is_mm_3d: false,
            })
        }
        Canonical::F32 if m == 1 => {
            let (pipe, pc, gx) = kernels::gemv_generic_pipe(
                gpu,
                Canonical::F32,
                rows,
                k,
                codes,
                params,
                &ws.qsc_x_f32,
                out_f32,
                &qctx.keep[qctx.dummy_idx],
                &qctx.keep[qctx.dummy_idx],
                &qctx.keep[qctx.tab_idx],
            )?;
            Ok(QscDecodeStep {
                pipe,
                pc,
                gx,
                is_mm_3d: false,
            })
        }
        Canonical::F32 => {
            let pipe = pipe_q4_mm_acc(
                gpu,
                canonical_mm_fmt(Canonical::F32),
                false,
                0,
                64,
                64,
                false,
                codes,
                params,
                &ws.qsc_x_f32,
                out_f32,
                &qctx.keep[qctx.tab_idx],
                &qctx.keep[qctx.dummy_idx],
            )?;
            let pc = PcQ4Mm {
                m: rows,
                n: m,
                k,
                split_k: 1,
                hc: 1,
            };
            Ok(QscDecodeStep {
                pipe,
                pc: bytemuck::bytes_of(&pc).to_vec(),
                gx: rows.div_ceil(64),
                is_mm_3d: true,
            })
        }
        other => {
            let fmt = canonical_misc_fmt(other).unwrap_or(MISC_F32);
            let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                k / 32
            } else {
                k / (other.block_elems() as u32)
            };
            let two_rows = cfg!(target_os = "macos")
                && rows >= 128
                && matches!(
                    other,
                    Canonical::Iq4Xs
                        | Canonical::Iq2S
                        | Canonical::Iq2Xs
                        | Canonical::Iq2Xxs
                        | Canonical::Iq1S
                        | Canonical::Iq1M
                );
            let gx = if two_rows { rows.div_ceil(16) } else { rows.div_ceil(8) };
            let ids_buf = if m == 1 {
                &qctx.keep[qctx.zero_id_idx]
            } else {
                &ws.qsc_dense_dedup[m as usize]
            };
            let pipe = pipe_id_misc_m_tab_rows(
                gpu,
                fmt,
                m,
                two_rows,
                codes,
                params,
                &ws.qsc_q8,
                &ws.qsc_sa,
                ids_buf,
                &qctx.keep[qctx.ones_rw_idx],
                out_f32,
                &qctx.keep[qctx.tab_idx],
            )?;
            let pc = PcIdMisc {
                n_rows: rows,
                n_blocks: nb,
                act_stride_u32: if m > 1 { k / 4 } else { 0 },
                sa_stride: if m > 1 { k / 32 } else { 0 },
                apply_rw: u32::from(m > 1),
            };
            Ok(QscDecodeStep {
                pipe,
                pc: bytemuck::bytes_of(&pc).to_vec(),
                gx,
                is_mm_3d: false,
            })
        }
    }
}

impl LinearPipes {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu: &Gpu,
        frame: &Buf,
        x: &Buf,
        w: &LinearWeight,
        out_bf16: &Buf,
        out_f32: &Buf,
        out_dim: usize,
        in_dim: usize,
        out_is_f32: bool,
        ws: &Workspace,
        qctx_opt: Option<QscBuildCtx<'_>>,
    ) -> Result<Self> {
        match w {
            LinearWeight::Bf16(_) | LinearWeight::Mxfp8 { .. } => {
                let arr: [i32; 4] = [
                    out_dim as i32,
                    in_dim as i32,
                    i32::from(out_is_f32),
                    0i32,
                ];
                let pc: [u8; 16] = *bytemuck::bytes_of(&arr).first_chunk::<16>().unwrap();
                Ok(Self::Native {
                    gemv: build_linear_pipe(gpu, false, frame, x, w, out_bf16, out_f32)?,
                    gemm: build_linear_pipe(gpu, true, frame, x, w, out_bf16, out_f32)?,
                    out_dim,
                    is_mxfp8: matches!(w, LinearWeight::Mxfp8 { .. }),
                    pc,
                })
            }
            LinearWeight::Qsc { parts, total_rows, cols } => {
                ensure!(*total_rows == out_dim && *cols == in_dim, "Qsc LinearWeight dims mismatch");
                let qctx = qctx_opt.context("missing QscBuildCtx for LinearWeight::Qsc")?;
                let any_f32 = parts.iter().any(|p| p.canon == Canonical::F32);
                let any_q8 = parts.iter().any(|p| p.canon != Canonical::F32);
                let dec_flags = (if any_f32 { 2u32 } else { 0u32 }) | (if any_q8 { 4u32 } else { 0u32 });
                let pf_flags = 8u32 | (if any_f32 { 2u32 } else { 0u32 });
                let prep_dec = compile_op(
                    gpu,
                    31,
                    &[frame, x, &ws.qsc_x_f32, &ws.qsc_q8, &ws.qsc_sa, &ws.qsc_x_f16],
                    16,
                    128,
                )?;
                let prep_dec_pc: [u8; 16] = *bytemuck::bytes_of(&[
                    in_dim as i32,
                    dec_flags as i32,
                    1i32,
                    0i32,
                ])
                .first_chunk::<16>()
                .unwrap();
                let prep_pf = compile_op(
                    gpu,
                    31,
                    &[frame, x, &ws.qsc_x_f32, &ws.qsc_q8, &ws.qsc_sa, &ws.qsc_x_f16],
                    16,
                    128,
                )?;
                let prep_pf_pc: [u8; 16] = *bytemuck::bytes_of(&[
                    in_dim as i32,
                    pf_flags as i32,
                    1i32,
                    0i32,
                ])
                .first_chunk::<16>()
                .unwrap();

                let mut built_parts = Vec::with_capacity(parts.len());
                for sub in parts {
                    let target_f32 = if out_is_f32 { out_f32 } else { &ws.qsc_out_f32 };
                    let d1 = build_qsc_decode_step(gpu, ws, qctx, sub, target_f32, 1)?;
                    let d2 = build_qsc_decode_step(gpu, ws, qctx, sub, target_f32, 2)?;
                    let d3 = build_qsc_decode_step(gpu, ws, qctx, sub, target_f32, 3)?;
                    let d4 = build_qsc_decode_step(gpu, ws, qctx, sub, target_f32, 4)?;
                    let mm_fmt = canonical_mm_fmt(sub.canon);
                    let use_x_f16 = sub.canon != Canonical::F32;
                    let x_buf = if use_x_f16 { &ws.qsc_x_f16 } else { &ws.qsc_x_f32 };
                    let pipe = pipe_q4_mm_acc(
                        gpu,
                        mm_fmt,
                        use_x_f16,
                        0,
                        64,
                        64,
                        false,
                        &qctx.keep[sub.codes_idx],
                        &qctx.keep[sub.params_idx],
                        x_buf,
                        target_f32,
                        &qctx.keep[qctx.tab_idx],
                        &qctx.keep[qctx.dummy_idx],
                    )?;
                    let prefill = QscPrefillStep {
                        pipe,
                        rows: sub.rows as u32,
                        cols: sub.cols as u32,
                    };
                    let cast_bf16 = if out_is_f32 {
                        None
                    } else {
                        let cp = compile_op(gpu, 32, &[frame, &ws.qsc_out_f32, out_bf16], 16, 256)?;
                        let cpc: [u8; 16] = *bytemuck::bytes_of(&[
                            sub.rows as i32,
                            out_dim as i32,
                            sub.col_off as i32,
                            0i32,
                        ])
                        .first_chunk::<16>()
                        .unwrap();
                        Some((cp, cpc, ceil_div(sub.rows, 256)))
                    };
                    built_parts.push(QscPartPipes {
                        decode_m: [d1, d2, d3, d4],
                        prefill,
                        cast_bf16,
                    });
                }

                Ok(Self::Qsc {
                    prep_dec,
                    prep_dec_pc,
                    prep_pf,
                    prep_pf_pc,
                    in_dim,
                    parts: built_parts,
                })
            }
        }
    }
}

struct DsaCacheSlot {
    kv_cache: Buf,
    idx_cache: Buf,
    fp8_kv: bool,
}

struct GdpPipes {
    pre_read: Pipe,
    pre_pc: [u8; 32],
    w_proj: LinearPipes,
    conv: Pipe,
    conv_pc: [u8; 16],
    prep: Pipe,
    prep_pc: [u8; 16],
    recur: Pipe,
    recur_pc: [u8; 16],
    gated_norm: Pipe,
    gated_pc: [u8; 16],
    wo: LinearPipes,
}

struct DsaPipes {
    pre_read: Pipe,
    pre_pc: [u8; 32],
    wqkv: LinearPipes,
    q_in_ln: Pipe,
    q_in_ln_pc: [u8; 16],
    iq: LinearPipes,
    ikw: LinearPipes,
    kv_write: Pipe,
    kv_write_pc: [u8; 32],
    idx_scores: Pipe,
    idx_scores_tiled: Option<Pipe>,
    idx_scores_pc: [u8; 16],
    idx_strip_pcs: [[u8; 16]; 8],
    topk: Pipe,
    topk_pc: [u8; 16],
    topk_strip_pcs: [[u8; 16]; 8],
    mqa: Pipe,
    mqa_pc: [u8; 16],
    mqa_merge: Pipe,
    mqa_merge_pc: [u8; 16],
    wo: LinearPipes,
    seed_syn: Pipe,
    seed_syn_pc: [u8; 16],
}

struct DensePipes {
    pre_read: Pipe,
    pre_pc: [u8; 32],
    w1: LinearPipes,
    relu2: Pipe,
    relu2_pc: [u8; 16],
    w2: LinearPipes,
}

enum MoERoutedPipes {
    Native {
        w1_dec: Pipe,
        w1_dec_pc: [u8; 32],
        w2_dec: Pipe,
        w2_dec_pc: [u8; 32],
        pack_uniq: Pipe,
        pack_pc: [u8; 16],
        w1_dedup: Pipe,
        w1_dedup_pc: [u8; 32],
        w2_dedup: Pipe,
        w2_dedup_pc: [u8; 32],
        build_tiles: Pipe,
        tiles_pc: [u8; 16],
        w1_grp: Pipe,
        w1_grp_pc: [u8; 32],
        w2_grp: Pipe,
        w2_grp_pc: [u8; 32],
        reduce_norm: Pipe,
        reduce_pc: [u8; 16],
    },
    Qsc {
        moe_ord: Option<usize>,
        prep_z_dec: Pipe,
        prep_z_dec_pc: [u8; 16],
        prep_z_pf: Pipe,
        prep_z_pf_pc: [u8; 16],
        dedup_m: Pipe,
        dedup_m_pc: [u8; 16],
        sort_tiles: Pipe,
        sort_tiles_pc: [u8; 16],
        up_m: [Pipe; MAX_SPEC_W],
        up_m_pc: [[u8; 20]; MAX_SPEC_W],
        up_m_gx: [u32; MAX_SPEC_W],
        relu2_dec: Pipe,
        relu2_dec_pc: [u8; 16],
        down_m: [Pipe; MAX_SPEC_W],
        down_m_pc: [[u8; 20]; MAX_SPEC_W],
        down_m_gx: [u32; MAX_SPEC_W],
        up_pf_pool: Pipe,
        up_pf_stage: [Pipe; 2],
        relu2_pf: Pipe,
        relu2_pf_pc: [u8; 16],
        down_pf_pool: Pipe,
        down_pf_stage: [Pipe; 2],
        reduce_dec: Pipe,
        reduce_dec_pc: [u8; 16],
        reduce_pf: Pipe,
        reduce_pf_pc: [u8; 16],
    },
}

struct MoEPipes {
    pre_read: Pipe,
    pre_pc: [u8; 32],
    gate_down: LinearPipes,
    router: Pipe,
    router_pc: [u8; 16],
    routed: MoERoutedPipes,
    routed_up: LinearPipes,
    shared_w1: LinearPipes,
    shared_relu2: Pipe,
    shared_relu2_pc: [u8; 16],
    shared_w2: LinearPipes,
}

enum MixerPipes {
    Gdp(Box<GdpPipes>),
    Dsa(Box<DsaPipes>),
}

enum FfnPipes {
    None,
    Dense(Box<DensePipes>),
    MoE(Box<MoEPipes>),
}

struct BlockPipes {
    mixer: MixerPipes,
    ffn: FfnPipes,
}

struct MtpPipes {
    fuse_cat: Pipe,
    fuse_cat_pc: [u8; 16],
    mtp_lin: LinearPipes,
    add_norm_attn: Pipe,
    add_norm_attn_pc: [u8; 16],
    add_norm_shortcut: Option<Pipe>,
    add_norm_shortcut_pc: [u8; 16],
    dsa: Box<DsaPipes>,
    add_norm_ffn: Pipe,
    add_norm_ffn_pc: [u8; 16],
    moe: Box<MoEPipes>,
    final_add_norm: Pipe,
    final_add_norm_pc: [u8; 16],
}

struct Workspace {
    frame: Buf,          // NcFrame (32 B)
    frame_mtp: Buf,      // NcFrame (32 B) for MTP draft / refresh
    tok_ids: Buf,        // i32 [max_batch]
    streams: Buf,        // bf16 [max_batch, 3, dim]
    x_mixer: Buf,        // bf16 [max_batch, dim]
    x_shortcut: Buf,     // bf16 [max_batch, dim]
    x_ffn: Buf,          // bf16 [max_batch, dim]
    mixer_out: Buf,      // bf16 [max_batch, dim]
    routed_out: Buf,     // bf16 [max_batch, dim]
    shared_out: Buf,     // bf16 [max_batch, dim]
    normed_out: Buf,     // bf16 [max_batch, dim]
    dummy_f32: Buf,      // 16 B dummy sink for unused output bindings
    dummy_bf16: Buf,     // 16 B dummy sink
    // GDP
    gdp_proj: Buf,
    gdp_qkv_conv: Buf,
    gdp_prep_qk: Buf,
    gdp_prep_gb: Buf,
    gdp_o_raw: Buf,
    gdp_o: Buf,
    // DSA
    dsa_qkv: Buf,
    dsa_q_in: Buf,
    dsa_iq_bf16: Buf,
    dsa_ikw_bf16: Buf,
    dsa_iq_fp8: Buf,
    dsa_iw_scaled: Buf,
    dsa_scores_u16: Buf, // u16 [DSA_SCORE_STRIP_M, max_ctx]
    dsa_topk: Buf,       // i32 [max_batch, topk]
    dsa_split_acc: Buf,  // f32 [MAX_SPEC_W, n_heads, max_splits, head_dim]
    dsa_split_lse: Buf,  // f32 [MAX_SPEC_W, n_heads, max_splits, 2]
    dsa_attn_out: Buf,
    // Dense / Shared FFN
    dense_h1: Buf,
    // Latent MoE
    moe_gate_down: Buf,
    moe_z: Buf,
    moe_top_ids: Buf,
    moe_top_wts: Buf,
    moe_inter: Buf,
    moe_partials: Buf,
    moe_lat_norm: Buf,
    moe_offsets: Buf,
    moe_sorted: Buf,
    moe_tiles: Buf,
    moe_ntiles: Buf,
    moe_uniq_eids: Buf,
    moe_uniq_cnts: Buf,
    moe_uniq_pairs: Buf,
    moe_nuniq: Buf,
    // MTP
    mtp_cat: Buf,
    mtp_res: Buf,
    mtp_prev_h: Buf,
    mtp_step_h: Buf,
    // Logits & GPU argmax
    logits_f32: Buf,     // f32 [MAX_SPEC_W, vocab_size]
    argmax_val: Buf,     // f32 [ARGMAX_PARTS]
    argmax_idx: Buf,     // u32 [ARGMAX_PARTS]
    out_toks: Buf,       // u32 [MAX_SPEC_W * 2]
    // GGUF `.qsc` & streaming scratch (16B dummies when `!weights.is_gguf`)
    host_emb_bf16: Buf,
    qsc_x_f32: Buf,
    qsc_q8: Buf,
    qsc_sa: Buf,
    qsc_x_f16: Buf,
    qsc_out_f32: Buf,
    qsc_dense_dedup: [Buf; MAX_SPEC_W + 1],
    moe_z_q8: Buf,
    moe_z_sa: Buf,
    moe_z_f16: Buf,
    moe_z_q8_rep: Buf,
    moe_z_sa_rep: Buf,
    moe_z_f32_rep: Buf,
    moe_dedup: Buf,
    moe_inter_q8: Buf,
    moe_inter_sa: Buf,
    moe_inter_f16: Buf,
    moe_inter_bf16: Buf,
    moe_ttab: Buf,
    moe_inv_slots: Buf,
}

struct StreamRecordedM1 {
    n_moe: usize,
    prolog_to_moe0: RecordedCmd,
    bridge_allhit: Vec<RecordedCmd>,     // len = n_moe - 1 (moe_ord -> moe_ord + 1)
    bridge_post_miss: Vec<RecordedCmd>,  // len = n_moe - 1
    phase_c_hit: Vec<RecordedCmd>,       // len = n_moe
    phase_c_nohit: Vec<RecordedCmd>,     // len = n_moe
    miss_up_relu: Vec<RecordedCmd>,      // len = n_moe
    tail_allhit_argmax: RecordedCmd,
    tail_allhit_noargmax: RecordedCmd,
    tail_post_miss_argmax: RecordedCmd,
    tail_post_miss_noargmax: RecordedCmd,
}

struct StreamRecordedSet {
    short: StreamRecordedM1,
    long: StreamRecordedM1,
}

struct RecordedSet {
    step_m1_short: RecordedCmd,
    step_m1_long: RecordedCmd,
    verify_short: Vec<RecordedCmd>, // index 0->m=2, 1->m=3, 2->m=4
    verify_long: Vec<RecordedCmd>,
    mtp_d1_short: Option<RecordedCmd>,
    mtp_d1_long: Option<RecordedCmd>,
}

pub struct NemoChonkMetal {
    cfg: NemoChonkConfig,
    gpu: Gpu,
    _owned_sidecars: Vec<sidecar::Sidecar>,
    _owned_ggufs: Vec<gguf::Gguf>,
    weights: NemoChonkWeightsMetal,
    ws: Workspace,
    i_moe_top_ids: usize,
    i_moe_top_wts: usize,
    i_moe_dedup: usize,
    gdp_slots: Vec<GdpStateSlot>,
    _dsa_slots: Vec<DsaCacheSlot>,
    _mtp_dsa_slot: Option<DsaCacheSlot>,
    prefix_ring: NemoPrefixRing,
    suffix: NemoSuffixTable,
    // Static compiled pipelines
    embed_pipe: Pipe,
    embed_pc: [u8; 16],
    final_read_pipe: Pipe,
    final_read_pc: [u8; 32],
    lm_head_pipe: LinearPipes,
    mtp_lm_head_pipe: LinearPipes,
    argmax1_pipe: Pipe,
    argmax1_pc: [u8; 16],
    argmax1_row_pcs: [[u8; 16]; MAX_SPEC_W],
    argmax2_pipe: Pipe,
    argmax2_pc: [u8; 16],
    argmax2_row_pcs: [[u8; 16]; MAX_SPEC_W],
    argmax1_mtp_pipe: Pipe,
    argmax2_mtp_pipe: Pipe,
    blocks: Vec<BlockPipes>,
    mtp: Option<MtpPipes>,
    recorded: Option<RecordedSet>,
    stream_recorded: Option<StreamRecordedSet>,
    // Runtime state
    max_ctx: usize,
    chunk_size: usize,
    max_splits: usize,
    pos: usize,
    mtp_pos: usize,
    active_tokens: Vec<u32>,
    last_hit: usize,
    last_stats: NemoSpecStats,
    fixed_mtp_depth: Option<usize>,
    adaptive_mtp: bool,
    kv_fp8: bool,
    fp8_weights: bool,
    use_recorded: bool,
    profile: bool,
    pub total_alloc_bytes: u64,
}

fn wide_pc(dim: usize, n_res: usize, flags: u32, max_forget: f32, eps: f32) -> [u8; 32] {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct P2 {
        dim: i32,
        num_residuals: i32,
        flags: u32,
        max_forget: f32,
        eps: f32,
        p0: i32,
        p1: i32,
        p2: i32,
    }
    let p = P2 {
        dim: dim as i32,
        num_residuals: n_res as i32,
        flags,
        max_forget,
        eps,
        p0: 0,
        p1: 0,
        p2: 0,
    };
    *bytemuck::bytes_of(&p).first_chunk::<32>().unwrap()
}

#[allow(clippy::too_many_arguments)]
fn make_dsa_pipes(
    gpu: &Gpu,
    cfg: &NemoChonkConfig,
    ws: &Workspace,
    frame: &Buf,
    dsa: &NemoDsaMetal,
    cache: &DsaCacheSlot,
    pre_read: Pipe,
    pre_pc: [u8; 32],
    x_in: &Buf,
    out_buf: &Buf,
    qctx: Option<QscBuildCtx<'_>>,
) -> Result<DsaPipes> {
    let qkv_dim = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim;
    let wqkv = LinearPipes::new(gpu, frame, x_in, &dsa.wqkv, &ws.dsa_qkv, &ws.dummy_f32, qkv_dim, cfg.dim, false, ws, qctx)?;
    let q_in_ln = compile_op(
        gpu,
        4,
        &[frame, x_in, &dsa.q_input_norm_w, &dsa.q_input_norm_b, &ws.dsa_q_in],
        16,
        256,
    )?;
    let q_in_ln_pc: [u8; 16] = *bytemuck::bytes_of(&[
        cfg.dim as i32,
        cfg.dsa_norm_eps.to_bits() as i32,
        0i32,
        0i32,
    ])
    .first_chunk::<16>()
    .unwrap();
    let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
    let iq = LinearPipes::new(
        gpu,
        frame,
        &ws.dsa_q_in,
        &dsa.indexer_wq_b,
        &ws.dsa_iq_bf16,
        &ws.dummy_f32,
        iq_dim,
        cfg.dim,
        false,
        ws,
        qctx,
    )?;
    let ikw_dim = cfg.dsa_head_dim + cfg.dsa_n_heads;
    let ikw = LinearPipes::new(
        gpu,
        frame,
        x_in,
        &dsa.indexer_wk_weights,
        &ws.dsa_ikw_bf16,
        &ws.dummy_f32,
        ikw_dim,
        cfg.dim,
        false,
        ws,
        qctx,
    )?;
    let kv_write = compile_op(
        gpu,
        17,
        &[
            frame,
            &ws.dsa_qkv,
            &ws.dsa_iq_bf16,
            &ws.dsa_ikw_bf16,
            &dsa.indexer_k_norm_w,
            &dsa.indexer_k_norm_b,
            &cache.kv_cache,
            &cache.idx_cache,
            &ws.dsa_iq_fp8,
            &ws.dsa_iw_scaled,
        ],
        32,
        256,
    )?;
    let kv_write_pc: [u8; 32] = *bytemuck::bytes_of(&[
        cfg.n_heads as i32,
        cfg.head_dim as i32,
        cfg.dsa_n_heads as i32,
        cfg.dsa_head_dim as i32,
        i32::from(cache.fp8_kv),
        cfg.dsa_norm_eps.to_bits() as i32,
        0i32,
        0i32,
    ])
    .first_chunk::<32>()
    .unwrap();
    let idx_scores = compile_op(
        gpu,
        18,
        &[
            frame,
            &ws.dsa_iq_fp8,
            &ws.dsa_iw_scaled,
            &cache.idx_cache,
            &ws.dsa_scores_u16,
        ],
        16,
        128,
    )?;
    let idx_scores_tiled = if cfg.dsa_n_heads == 4 && cfg.dsa_head_dim == 128 {
        Some(compile_op(
            gpu,
            30,
            &[
                frame,
                &ws.dsa_iq_fp8,
                &ws.dsa_iw_scaled,
                &cache.idx_cache,
                &ws.dsa_scores_u16,
            ],
            16,
            128,
        )?)
    } else {
        None
    };
    let idx_scores_pc: [u8; 16] = *bytemuck::bytes_of(&[
        cfg.dsa_n_heads as i32,
        cfg.dsa_head_dim as i32,
        0i32,
        0i32,
    ])
    .first_chunk::<16>()
    .unwrap();
    let idx_strip_pcs: [[u8; 16]; 8] = std::array::from_fn(|s| {
        *bytemuck::bytes_of(&[
            cfg.dsa_n_heads as i32,
            cfg.dsa_head_dim as i32,
            (s * DSA_SCORE_STRIP_M) as i32,
            DSA_SCORE_STRIP_M as i32,
        ])
        .first_chunk::<16>()
        .unwrap()
    });
    let topk = compile_op(gpu, 19, &[frame, &ws.dsa_scores_u16, &ws.dsa_topk], 16, 256)?;
    let topk_pc: [u8; 16] = [0u8; 16];
    let topk_strip_pcs: [[u8; 16]; 8] = std::array::from_fn(|s| {
        *bytemuck::bytes_of(&[
            (s * DSA_SCORE_STRIP_M) as i32,
            DSA_SCORE_STRIP_M as i32,
            0i32,
            0i32,
        ])
        .first_chunk::<16>()
        .unwrap()
    });
    let mqa = compile_op(
        gpu,
        20,
        &[
            frame,
            &ws.dsa_qkv,
            &cache.kv_cache,
            &ws.dsa_topk,
            &ws.dsa_attn_out,
            &ws.dsa_split_acc,
            &ws.dsa_split_lse,
        ],
        16,
        128,
    )?;
    let mqa_pc: [u8; 16] = *bytemuck::bytes_of(&[
        cfg.n_heads as i32,
        cfg.head_dim as i32,
        i32::from(cache.fp8_kv),
        0i32,
    ])
    .first_chunk::<16>()
    .unwrap();
    let mqa_merge = compile_op(
        gpu,
        21,
        &[frame, &ws.dsa_split_acc, &ws.dsa_split_lse, &ws.dsa_attn_out],
        16,
        128,
    )?;
    let mqa_merge_pc: [u8; 16] = *bytemuck::bytes_of(&[
        cfg.n_heads as i32,
        cfg.head_dim as i32,
        0i32,
        0i32,
    ])
    .first_chunk::<16>()
    .unwrap();
    let wo = LinearPipes::new(
        gpu,
        frame,
        &ws.dsa_attn_out,
        &dsa.wo,
        out_buf,
        &ws.dummy_f32,
        cfg.dim,
        cfg.n_heads * cfg.head_dim,
        false,
        ws,
        qctx,
    )?;
    let seed_syn = compile_op(gpu, 29, &[frame, &cache.kv_cache, &cache.idx_cache], 16, 128)?;
    let seed_syn_pc: [u8; 16] = *bytemuck::bytes_of(&[
        cfg.head_dim as i32,
        cfg.dsa_head_dim as i32,
        i32::from(cache.fp8_kv),
        0i32,
    ])
    .first_chunk::<16>()
    .unwrap();
    Ok(DsaPipes {
        pre_read,
        pre_pc,
        wqkv,
        q_in_ln,
        q_in_ln_pc,
        iq,
        ikw,
        kv_write,
        kv_write_pc,
        idx_scores,
        idx_scores_tiled,
        idx_scores_pc,
        idx_strip_pcs,
        topk,
        topk_pc,
        topk_strip_pcs,
        mqa,
        mqa_pc,
        mqa_merge,
        mqa_merge_pc,
        wo,
        seed_syn,
        seed_syn_pc,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_moe_pipes(
    gpu: &Gpu,
    cfg: &NemoChonkConfig,
    ws: &Workspace,
    frame: &Buf,
    moe: &NemoLatentMoEMetal,
    pre_read: Pipe,
    pre_pc: [u8; 32],
    x_sc: &Buf,
    x_sh: &Buf,
    qctx_opt: Option<QscBuildCtx<'_>>,
) -> Result<MoEPipes> {
    let e = cfg.moe_num_experts;
    let lat = cfg.moe_latent_dim;
    let hid = cfg.moe_expert_hidden_dim;
    let k = cfg.moe_top_k;
    let sh_hid = hid * cfg.moe_num_shared_experts;

    let gate_down = LinearPipes::new(
        gpu,
        frame,
        x_sc,
        &moe.gate_and_down,
        &ws.moe_gate_down,
        &ws.dummy_f32,
        e + lat,
        cfg.dim,
        false,
        ws,
        qctx_opt,
    )?;
    let router = compile_op(
        gpu,
        22,
        &[
            frame,
            &ws.moe_gate_down,
            &moe.router_biases,
            &ws.moe_z,
            &ws.moe_top_ids,
            &ws.moe_top_wts,
        ],
        16,
        256,
    )?;
    let router_pc: [u8; 16] = *bytemuck::bytes_of(&[
        e as i32,
        lat as i32,
        k as i32,
        cfg.moe_routed_scale.to_bits() as i32,
    ])
    .first_chunk::<16>()
    .unwrap();

    let routed = match &moe.experts {
        NemoRoutedExpertsMetal::NativeMxfp4 { w1, w1_scale, w2, w2_scale } => {
            let w1_dec = compile_op(
                gpu,
                23,
                &[frame, &ws.moe_z, w1, w1_scale, &ws.moe_top_ids, &ws.moe_inter],
                32,
                128,
            )?;
            let w1_dec_pc: [u8; 32] = *bytemuck::bytes_of(&[
                k as i32,
                hid as i32,
                lat as i32,
                1i32,
                cfg.clamp_scale.to_bits() as i32,
                0,
                0,
                0,
            ])
            .first_chunk::<32>()
            .unwrap();
            let w2_dec = compile_op(
                gpu,
                23,
                &[frame, &ws.moe_inter, w2, w2_scale, &ws.moe_top_ids, &ws.moe_partials],
                32,
                128,
            )?;
            let w2_dec_pc: [u8; 32] = *bytemuck::bytes_of(&[
                k as i32,
                lat as i32,
                hid as i32,
                0i32,
                0,
                0,
                0,
                0,
            ])
            .first_chunk::<32>()
            .unwrap();
            let pack_uniq = compile_op(
                gpu,
                24,
                &[frame, &ws.moe_top_ids, &ws.moe_uniq_eids, &ws.moe_uniq_cnts, &ws.moe_uniq_pairs, &ws.moe_nuniq],
                16,
                32,
            )?;
            let pack_pc: [u8; 16] = *bytemuck::bytes_of(&[k as i32, 0, 0, 0]).first_chunk::<16>().unwrap();
            let w1_dedup = compile_op(
                gpu,
                25,
                &[frame, &ws.moe_z, w1, w1_scale, &ws.moe_uniq_eids, &ws.moe_uniq_cnts, &ws.moe_uniq_pairs, &ws.moe_nuniq, &ws.moe_inter],
                32,
                128,
            )?;
            let w2_dedup = compile_op(
                gpu,
                25,
                &[frame, &ws.moe_inter, w2, w2_scale, &ws.moe_uniq_eids, &ws.moe_uniq_cnts, &ws.moe_uniq_pairs, &ws.moe_nuniq, &ws.moe_partials],
                32,
                128,
            )?;
            let build_tiles = compile_op(
                gpu,
                28,
                &[frame, &ws.moe_top_ids, &ws.moe_offsets, &ws.moe_sorted, &ws.moe_tiles, &ws.moe_ntiles],
                16,
                256,
            )?;
            let tiles_pc: [u8; 16] = *bytemuck::bytes_of(&[e as i32, k as i32, 0, 0]).first_chunk::<16>().unwrap();
            let w1_grp = compile_op(
                gpu,
                26,
                &[frame, &ws.moe_z, w1, w1_scale, &ws.moe_sorted, &ws.moe_offsets, &ws.moe_tiles, &ws.moe_ntiles, &ws.moe_inter],
                32,
                128,
            )?;
            let w2_grp = compile_op(
                gpu,
                26,
                &[frame, &ws.moe_inter, w2, w2_scale, &ws.moe_sorted, &ws.moe_offsets, &ws.moe_tiles, &ws.moe_ntiles, &ws.moe_partials],
                32,
                128,
            )?;
            let reduce_norm = compile_op(
                gpu,
                27,
                &[frame, &ws.moe_partials, &ws.moe_top_wts, &moe.routed_expert_norm_w, &ws.moe_lat_norm],
                16,
                128,
            )?;
            let reduce_pc: [u8; 16] = *bytemuck::bytes_of(&[
                k as i32,
                lat as i32,
                cfg.norm_eps.to_bits() as i32,
                0,
            ])
            .first_chunk::<16>()
            .unwrap();
            MoERoutedPipes::Native {
                w1_dec,
                w1_dec_pc,
                w2_dec,
                w2_dec_pc,
                pack_uniq,
                pack_pc,
                w1_dedup,
                w1_dedup_pc: w1_dec_pc,
                w2_dedup,
                w2_dedup_pc: w2_dec_pc,
                build_tiles,
                tiles_pc,
                w1_grp,
                w1_grp_pc: w1_dec_pc,
                w2_grp,
                w2_grp_pc: w2_dec_pc,
                reduce_norm,
                reduce_pc,
            }
        }
        NemoRoutedExpertsMetal::Qsc { moe_ord, up, down } => {
            let qctx = qctx_opt.context("missing QscBuildCtx for Qsc MoE experts")?;
            let prep_z_dec = compile_op(
                gpu,
                31,
                &[frame, &ws.moe_z, &ws.dummy_f32, &ws.moe_z_q8, &ws.moe_z_sa, &ws.moe_z_f16],
                16,
                128,
            )?;
            let prep_z_dec_pc: [u8; 16] = *bytemuck::bytes_of(&[lat as i32, (1u32 | 4u32) as i32, 1i32, 0]).first_chunk::<16>().unwrap();
            let prep_z_pf = compile_op(
                gpu,
                31,
                &[frame, &ws.moe_z, &ws.dummy_f32, &ws.moe_z_q8, &ws.moe_z_sa, &ws.moe_z_f16],
                16,
                128,
            )?;
            let prep_z_pf_pc: [u8; 16] = *bytemuck::bytes_of(&[lat as i32, (1u32 | 8u32) as i32, 1i32, 0]).first_chunk::<16>().unwrap();

            let dedup_m = compile_op(
                gpu,
                34,
                &[
                    frame,
                    &ws.moe_top_ids,
                    &ws.moe_dedup,
                    &ws.moe_z_q8,
                    &ws.moe_z_sa,
                    &ws.moe_z,
                    &ws.moe_z_q8_rep,
                    &ws.moe_z_sa_rep,
                    &ws.moe_z_f32_rep,
                ],
                16,
                256,
            )?;
            let dedup_m_pc: [u8; 16] = *bytemuck::bytes_of(&[k as i32, e as i32, lat as i32, 0i32]).first_chunk::<16>().unwrap();

            let sort_tiles = compile_op(
                gpu,
                34,
                &[
                    frame,
                    &ws.moe_top_ids,
                    &ws.moe_ttab,
                    &ws.moe_sorted,
                    &ws.moe_inv_slots,
                    &ws.dummy_f32,
                    &ws.dummy_f32,
                    &ws.dummy_f32,
                    &ws.dummy_f32,
                ],
                16,
                256,
            )?;
            let sort_tiles_pc: [u8; 16] = *bytemuck::bytes_of(&[k as i32, e as i32, 32i32, -1i32]).first_chunk::<16>().unwrap();

            let build_exp_m = |proj: &crate::moe_stream::StreamProjBinding,
                               m: u32,
                               is_down: bool|
             -> Result<(Pipe, [u8; 20], u32)> {
                let fmt = canonical_misc_fmt(proj.canon).unwrap_or(MISC_F32);
                let nb = if matches!(proj.canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    proj.k / 32
                } else {
                    proj.k / (proj.canon.block_elems() as u32)
                };
                let two_rows = cfg!(target_os = "macos")
                    && proj.rows >= 128
                    && matches!(
                        proj.canon,
                        Canonical::Iq4Xs
                            | Canonical::Q4K
                            | Canonical::Q5K
                            | Canonical::Q6K
                            | Canonical::Iq2S
                            | Canonical::Iq2Xs
                            | Canonical::Iq2Xxs
                            | Canonical::Iq1S
                            | Canonical::Iq1M
                    );
                let gx = if two_rows { proj.rows.div_ceil(16) } else { proj.rows.div_ceil(8) };
                let apply_rw = u32::from(is_down || m > 1);
                let (q8_b, sa_b, rw_b, out_b) = if is_down {
                    (&ws.moe_inter_q8, &ws.moe_inter_sa, &ws.moe_top_wts, &ws.moe_partials)
                } else if m == 1 {
                    (&ws.moe_z_q8, &ws.moe_z_sa, &qctx.keep[qctx.ones_rw_idx], &ws.moe_inter)
                } else {
                    (&ws.moe_z_q8_rep, &ws.moe_z_sa_rep, &qctx.keep[qctx.ones_rw_idx], &ws.moe_inter)
                };
                let ids_b = if m == 1 { &ws.moe_top_ids } else { &ws.moe_dedup };
                let pipe = pipe_id_misc_m_tab_strided(
                    gpu,
                    fmt,
                    m,
                    two_rows,
                    proj.exp_c_bytes,
                    proj.exp_p_bytes,
                    proj.pinned_params,
                    &qctx.keep[proj.pool_ci],
                    &qctx.keep[proj.pool_pi],
                    q8_b,
                    sa_b,
                    ids_b,
                    rw_b,
                    out_b,
                    &qctx.keep[qctx.tab_idx],
                )?;
                let pc = PcIdMisc {
                    n_rows: proj.rows,
                    n_blocks: nb,
                    act_stride_u32: if apply_rw != 0 { proj.k / 4 } else { 0 },
                    sa_stride: if apply_rw != 0 { proj.k / 32 } else { 0 },
                    apply_rw,
                };
                let pc_arr: [u8; 20] = *bytemuck::bytes_of(&pc).first_chunk::<20>().unwrap();
                Ok((pipe, pc_arr, gx))
            };

            let (u1, u1_pc, u1_gx) = build_exp_m(up, 1, false)?;
            let (u2, u2_pc, u2_gx) = build_exp_m(up, 2, false)?;
            let (u3, u3_pc, u3_gx) = build_exp_m(up, 3, false)?;
            let (u4, u4_pc, u4_gx) = build_exp_m(up, 4, false)?;
            let (d1, d1_pc, d1_gx) = build_exp_m(down, 1, true)?;
            let (d2, d2_pc, d2_gx) = build_exp_m(down, 2, true)?;
            let (d3, d3_pc, d3_gx) = build_exp_m(down, 3, true)?;
            let (d4, d4_pc, d4_gx) = build_exp_m(down, 4, true)?;

            let relu2_dec = compile_op(
                gpu,
                33,
                &[frame, &ws.moe_inter, &ws.moe_inter_q8, &ws.moe_inter_sa, &ws.moe_ttab, &ws.dummy_bf16],
                16,
                128,
            )?;
            let relu2_dec_pc: [u8; 16] = *bytemuck::bytes_of(&[
                hid as i32,
                k as i32,
                0i32,
                cfg.clamp_scale.to_bits() as i32,
            ])
            .first_chunk::<16>()
            .unwrap();

            let build_pf_mm = |proj: &crate::moe_stream::StreamProjBinding,
                               ci: usize,
                               pi: usize,
                               is_down: bool|
             -> Result<Pipe> {
                let fmt = canonical_moe_fmt(proj.canon);
                pipe_q4_moe_mm_strided(
                    gpu,
                    if is_down { 2 } else { 0 },
                    fmt,
                    32,
                    !is_down,
                    false,
                    proj.exp_c_bytes,
                    proj.exp_p_bytes,
                    proj.pinned_params,
                    &qctx.keep[ci],
                    &qctx.keep[pi],
                    if is_down { &ws.moe_inter_bf16 } else { &ws.moe_z_f16 },
                    &ws.moe_sorted,
                    &ws.moe_ttab,
                    if is_down { &ws.moe_top_wts } else { &ws.dummy_f32 },
                    if is_down { &ws.moe_partials } else { &ws.moe_inter_f16 },
                    &qctx.keep[qctx.tab_idx],
                )
            };

            let up_pf_pool = build_pf_mm(up, up.pool_ci, up.pool_pi, false)?;
            let up_pf_stage = [
                build_pf_mm(up, up.stage_ci[0], up.stage_pi[0], false)?,
                build_pf_mm(up, up.stage_ci[1], up.stage_pi[1], false)?,
            ];
            let relu2_pf = compile_op(
                gpu,
                33,
                &[frame, &ws.moe_inter_f16, &ws.dummy_f32, &ws.dummy_f32, &ws.moe_ttab, &ws.moe_inter_bf16],
                16,
                128,
            )?;
            let relu2_pf_pc: [u8; 16] = *bytemuck::bytes_of(&[
                hid as i32,
                k as i32,
                1i32,
                cfg.clamp_scale.to_bits() as i32,
            ])
            .first_chunk::<16>()
            .unwrap();
            let down_pf_pool = build_pf_mm(down, down.pool_ci, down.pool_pi, true)?;
            let down_pf_stage = [
                build_pf_mm(down, down.stage_ci[0], down.stage_pi[0], true)?,
                build_pf_mm(down, down.stage_ci[1], down.stage_pi[1], true)?,
            ];

            let reduce_dec = compile_op(
                gpu,
                35,
                &[frame, &ws.moe_partials, &ws.moe_inv_slots, &moe.routed_expert_norm_w, &ws.moe_lat_norm],
                16,
                128,
            )?;
            let reduce_dec_pc: [u8; 16] = *bytemuck::bytes_of(&[
                k as i32,
                lat as i32,
                0i32,
                cfg.norm_eps.to_bits() as i32,
            ])
            .first_chunk::<16>()
            .unwrap();
            let reduce_pf = compile_op(
                gpu,
                35,
                &[frame, &ws.moe_partials, &ws.moe_inv_slots, &moe.routed_expert_norm_w, &ws.moe_lat_norm],
                16,
                128,
            )?;
            let reduce_pf_pc: [u8; 16] = *bytemuck::bytes_of(&[
                k as i32,
                lat as i32,
                1i32,
                cfg.norm_eps.to_bits() as i32,
            ])
            .first_chunk::<16>()
            .unwrap();

            MoERoutedPipes::Qsc {
                moe_ord: *moe_ord,
                prep_z_dec,
                prep_z_dec_pc,
                prep_z_pf,
                prep_z_pf_pc,
                dedup_m,
                dedup_m_pc,
                sort_tiles,
                sort_tiles_pc,
                up_m: [u1, u2, u3, u4],
                up_m_pc: [u1_pc, u2_pc, u3_pc, u4_pc],
                up_m_gx: [u1_gx, u2_gx, u3_gx, u4_gx],
                relu2_dec,
                relu2_dec_pc,
                down_m: [d1, d2, d3, d4],
                down_m_pc: [d1_pc, d2_pc, d3_pc, d4_pc],
                down_m_gx: [d1_gx, d2_gx, d3_gx, d4_gx],
                up_pf_pool,
                up_pf_stage,
                relu2_pf,
                relu2_pf_pc,
                down_pf_pool,
                down_pf_stage,
                reduce_dec,
                reduce_dec_pc,
                reduce_pf,
                reduce_pf_pc,
            }
        }
    };

    let routed_up = LinearPipes::new(
        gpu,
        frame,
        &ws.moe_lat_norm,
        &moe.routed_expert_up_proj,
        &ws.routed_out,
        &ws.dummy_f32,
        cfg.dim,
        lat,
        false,
        ws,
        qctx_opt,
    )?;
    let shared_w1 = LinearPipes::new(
        gpu,
        frame,
        x_sh,
        &moe.shared_w1,
        &ws.dense_h1,
        &ws.dummy_f32,
        sh_hid,
        cfg.dim,
        false,
        ws,
        qctx_opt,
    )?;
    let shared_relu2 = compile_op(gpu, 3, &[frame, &ws.dense_h1, &ws.dense_h1], 16, 256)?;
    let shared_relu2_pc: [u8; 16] = *bytemuck::bytes_of(&[
        sh_hid as i32,
        cfg.clamp_scale.to_bits() as i32,
        0,
        0,
    ])
    .first_chunk::<16>()
    .unwrap();
    let shared_w2 = LinearPipes::new(
        gpu,
        frame,
        &ws.dense_h1,
        &moe.shared_w2,
        &ws.shared_out,
        &ws.dummy_f32,
        cfg.dim,
        sh_hid,
        false,
        ws,
        qctx_opt,
    )?;

    Ok(MoEPipes {
        pre_read,
        pre_pc,
        gate_down,
        router,
        router_pc,
        routed,
        routed_up,
        shared_w1,
        shared_relu2,
        shared_relu2_pc,
        shared_w2,
    })
}



#[derive(Clone, Copy)]
struct PendingWrite {
    has_update: bool,
    has_extra: bool,
}

impl NemoChonkMetal {
    pub fn open(path: &Path, max_ctx: usize, chunk_size: usize, opts: NemoChonkMetalOpts) -> Result<Self> {
        let gpu = Gpu::new()?;
        Self::open_with_gpu(gpu, path, max_ctx, chunk_size, opts)
    }

    pub fn open_with_gpu(
        gpu: Gpu,
        path: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: NemoChonkMetalOpts,
    ) -> Result<Self> {
        if !path.is_dir() {
            let g = gguf::Gguf::open(path)?;
            ensure!(
                NemoChonkConfig::is_nemochonk_gguf(&g),
                "{} is not a NemoChonk GGUF (arch={:?})",
                path.display(),
                g.meta.get_str("general.architecture")
            );
            let cfg_peek = NemoChonkConfig::from_gguf(&g)?;
            let eff_ctx = max_ctx.max(1).min(cfg_peek.max_position_embeddings);
            let probe_chunk = if chunk_size == 0 {
                crate::nemochonk_config::default_metal_chunk(true)
            } else {
                chunk_size
            };
            let eff_chunk = probe_chunk.max(1).min(eff_ctx).min(1024);
            let kv_reserve = estimate_gguf_non_weight_reserve(&cfg_peek, eff_ctx, eff_chunk, opts.kv_fp8, true);
            let want_stream = crate::moe_stream::should_stream_moe_gguf(
                &g,
                gpu.device_local_heap_bytes(),
                kv_reserve,
            );
            let sc = if want_stream {
                crate::moe_stream::open_or_build_moe_sidecar(
                    &g,
                    16_384,
                    gpu.device_local_heap_bytes(),
                )?
            } else {
                crate::weight_image::open(&g, &gpu, 16_384, kv_reserve)?
            };
            let auto_mtp = if opts.load_mtp && !want_stream {
                discover_nemochonk_mtp_gguf(path)
            } else {
                None
            };
            return Self::open_gguf_owned(gpu, g, sc, auto_mtp.as_deref(), max_ctx, chunk_size, opts);
        }

        let cfg = NemoChonkConfig::from_dir(path)?;
        validate_metal_config(&cfg)?;
        let max_ctx = max_ctx.max(1).min(cfg.max_position_embeddings);
        let chunk_size = if chunk_size == 0 {
            crate::nemochonk_config::default_metal_chunk(false)
        } else {
            chunk_size
        }
        .max(1)
        .min(max_ctx)
        .min(1024);

        // Pre-load full budget check (weights + trunk/MTP KV + checkpoints + ring + strip + scratch)
        let heap_budget = gpu.device_local_heap_bytes();
        let est = estimate_metal_budget_bytes(&cfg, max_ctx, chunk_size, opts)?;
        ensure!(
            heap_budget == 0 || est.total() < heap_budget,
            "NemoChonk estimate ({:.2} GiB: {:.2} weights + {:.2} KV + {:.2} state + {:.2} fixed/scratch) exceeds Metal working set ({:.2} GiB); lower --ctx, use a NemoChonk GGUF quantization for NVMe expert streaming, or use a >= 96 GiB Apple Silicon Mac",
            est.total() as f64 / 1073741824.0,
            est.weights as f64 / 1073741824.0,
            est.kv as f64 / 1073741824.0,
            est.state as f64 / 1073741824.0,
            est.fixed as f64 / 1073741824.0,
            heap_budget as f64 / 1073741824.0,
        );

        let weights = NemoChonkWeightsMetal::load(&gpu, path, &cfg, opts.fp8_weights, opts.load_mtp)?;
        Self::build_from_weights(gpu, cfg, weights, Vec::new(), Vec::new(), max_ctx, chunk_size, opts)
    }

    pub fn open_gguf_with_sidecar(
        gpu: Gpu,
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        draft_path: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: NemoChonkMetalOpts,
    ) -> Result<Self> {
        let mut cfg = NemoChonkConfig::from_gguf(g)?;
        validate_metal_config(&cfg)?;
        let max_ctx = max_ctx.max(1).min(cfg.max_position_embeddings);
        let is_streaming = !sc.bundles().is_empty();
        let chunk_size = if chunk_size == 0 {
            crate::nemochonk_config::default_metal_chunk(is_streaming)
        } else {
            chunk_size
        }
        .max(1)
        .min(max_ctx)
        .min(1024);
        let kv_reserve = estimate_gguf_non_weight_reserve(&cfg, max_ctx, chunk_size, opts.kv_fp8, is_streaming);

        let mut owned_sidecars = Vec::new();
        let mut owned_ggufs = Vec::new();
        if opts.load_mtp && !is_streaming && cfg.mtp_n_layers == 0 {
            let eff_mtp = draft_path
                .map(|p| p.to_path_buf())
                .or_else(|| discover_nemochonk_mtp_gguf(&g.path));
            if let Some(mp) = eff_mtp {
                if let Ok(mg) = gguf::Gguf::open(&mp) {
                    if NemoChonkConfig::is_nemochonk_gguf(&mg) {
                        let msc = crate::weight_image::open(&mg, &gpu, 16_384, sc.working_set())?;
                        let n_trunk = cfg.blocks.len();
                        if msc.tensor(&format!("blk.{n_trunk}.nextn.eh_proj.weight")).is_some() {
                            cfg.mtp_n_layers = 1;
                            cfg.mtp_depth = 3;
                            cfg.mtp_megatron_norm = true;
                            cfg.mtp_is_moe = true;
                            cfg.mtp_shortcut_moe = mg
                                .tensors
                                .iter()
                                .any(|t| t.name == format!("blk.{n_trunk}.ffn_pre_exp_norm.weight"));
                            cfg.mtp_dsa_topk = cfg.dsa_topk;
                            cfg.mtp_fp8_kv_cache = false;
                            owned_ggufs.push(mg);
                            owned_sidecars.push(msc);
                        }
                    }
                }
            }
        }
        let mtp_ref = if !owned_ggufs.is_empty() && !owned_sidecars.is_empty() {
            Some((&owned_ggufs[0], &owned_sidecars[0]))
        } else {
            None
        };
        let weights = NemoChonkWeightsMetal::load_gguf(
            &gpu,
            g,
            sc,
            mtp_ref,
            &cfg,
            opts.load_mtp,
            is_streaming,
            kv_reserve,
        )?;
        Self::build_from_weights(gpu, cfg, weights, owned_sidecars, owned_ggufs, max_ctx, chunk_size, opts)
    }

    fn open_gguf_owned(
        gpu: Gpu,
        g: gguf::Gguf,
        sc: sidecar::Sidecar,
        draft_path: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: NemoChonkMetalOpts,
    ) -> Result<Self> {
        let mut eng = Self::open_gguf_with_sidecar(gpu, &g, &sc, draft_path, max_ctx, chunk_size, opts)?;
        eng._owned_ggufs.push(g);
        eng._owned_sidecars.push(sc);
        Ok(eng)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_weights(
        gpu: Gpu,
        cfg: NemoChonkConfig,
        mut weights: NemoChonkWeightsMetal,
        owned_sidecars: Vec<sidecar::Sidecar>,
        owned_ggufs: Vec<gguf::Gguf>,
        max_ctx: usize,
        chunk_size: usize,
        opts: NemoChonkMetalOpts,
    ) -> Result<Self> {
        let max_batch = chunk_size.max(MAX_SPEC_W);
        let max_splits = if max_ctx >= 512 { 8 } else { 1 };
        let mut total_alloc = weights.total_bytes;
        let is_gguf = weights.is_gguf;
        let is_streaming = weights.moe_streamer.is_some();

        let mut az = |sz: usize| -> Result<Buf> {
            let s = (sz.max(16) as u64 + 15) & !15;
            total_alloc += s;
            alloc_zeroed(&gpu, s)
        };

        let dim = cfg.dim;
        let topk_cap = cfg.dsa_topk.max(cfg.mtp_dsa_topk).min(max_ctx);
        let strip_m = max_batch.min(DSA_SCORE_STRIP_M);
        let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
        let dense_h_max = cfg.hidden_dim.max(sh_hid);
        let qkv_stride = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim;
        let gdp_proj_stride = cfg.gdp_conv_dim()
            + cfg.gdp_o_dim()
            + cfg.gdp_v_heads
            + cfg.gdp_v_heads * cfg.gdp_num_householder;
        let gdp_conv_dim = cfg.gdp_conv_dim();
        let gdp_o_dim = cfg.gdp_o_dim();

        let max_qsc_in = if is_gguf {
            dim.max(dense_h_max)
                .max(gdp_o_dim)
                .max(cfg.n_heads * cfg.head_dim)
                .max(cfg.moe_latent_dim)
                .max(if weights.mtp.is_some() { dim * 2 } else { dim })
        } else {
            32
        };
        let max_qsc_sub_rows = if is_gguf {
            dim.max(dense_h_max)
                .max(cfg.gdp_q_dim())
                .max(cfg.gdp_k_dim())
                .max(cfg.gdp_v_dim())
                .max(cfg.n_heads * cfg.head_dim)
                .max(cfg.moe_num_experts)
        } else {
            32
        };

        let mut make_dense_dedup = |m: usize| -> Result<Buf> {
            if !is_gguf || m == 0 {
                return az(16);
            }
            let mut v = vec![1u32, 0u32, m as u32];
            for s in 0..m {
                v.push(s as u32);
            }
            let b = az(v.len() * 4)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&v))?;
            Ok(b)
        };
        let qsc_dense_dedup = [
            make_dense_dedup(0)?,
            make_dense_dedup(1)?,
            make_dense_dedup(2)?,
            make_dense_dedup(3)?,
            make_dense_dedup(4)?,
        ];

        let ws = Workspace {
            frame: az(std::mem::size_of::<NcFrame>())?,
            frame_mtp: az(std::mem::size_of::<NcFrame>())?,
            tok_ids: az(max_batch * 4)?,
            streams: az(max_batch * cfg.num_residuals * dim * 2)?,
            x_mixer: az(max_batch * dim * 2)?,
            x_shortcut: az(max_batch * dim * 2)?,
            x_ffn: az(max_batch * dim * 2)?,
            mixer_out: az(max_batch * dim * 2)?,
            routed_out: az(max_batch * dim * 2)?,
            shared_out: az(max_batch * dim * 2)?,
            normed_out: az(max_batch * dim * 2)?,
            dummy_f32: az(16)?,
            dummy_bf16: az(16)?,
            gdp_proj: az(max_batch * gdp_proj_stride * 2)?,
            gdp_qkv_conv: az(max_batch * gdp_conv_dim * 2)?,
            gdp_prep_qk: az(max_batch * cfg.gdp_v_heads * 4 * 128 * 4)?,
            gdp_prep_gb: az(max_batch * cfg.gdp_v_heads * 4 * 4)?,
            gdp_o_raw: az(max_batch * gdp_o_dim * 4)?,
            gdp_o: az(max_batch * gdp_o_dim * 2)?,
            dsa_qkv: az(max_batch * qkv_stride * 2)?,
            dsa_q_in: az(max_batch * dim * 2)?,
            dsa_iq_bf16: az(max_batch * cfg.dsa_n_heads * cfg.dsa_head_dim * 2)?,
            dsa_ikw_bf16: az(max_batch * (cfg.dsa_head_dim + cfg.dsa_n_heads) * 2)?,
            dsa_iq_fp8: az(max_batch * cfg.dsa_n_heads * cfg.dsa_head_dim)?,
            dsa_iw_scaled: az(max_batch * cfg.dsa_n_heads * 4)?,
            dsa_scores_u16: az(strip_m * max_ctx * 2)?,
            dsa_topk: az(max_batch * topk_cap * 4)?,
            dsa_split_acc: az(MAX_SPEC_W * cfg.n_heads * max_splits * cfg.head_dim * 4)?,
            dsa_split_lse: az(MAX_SPEC_W * cfg.n_heads * max_splits * 2 * 4)?,
            dsa_attn_out: az(max_batch * cfg.n_heads * cfg.head_dim * 2)?,
            dense_h1: az(max_batch * dense_h_max * 2)?,
            moe_gate_down: az(max_batch * (cfg.moe_num_experts + cfg.moe_latent_dim) * 2)?,
            moe_z: az(max_batch * cfg.moe_latent_dim * 4)?,
            moe_top_ids: az(max_batch * cfg.moe_top_k * 4)?,
            moe_top_wts: az(max_batch * cfg.moe_top_k * 4)?,
            moe_inter: az(if is_gguf {
                MAX_SPEC_W * cfg.moe_top_k * cfg.moe_expert_hidden_dim * 4
            } else {
                max_batch * cfg.moe_top_k * cfg.moe_expert_hidden_dim * 4
            })?,
            moe_partials: az(max_batch * cfg.moe_top_k * cfg.moe_latent_dim * 4)?,
            moe_lat_norm: az(max_batch * cfg.moe_latent_dim * 2)?,
            moe_offsets: az(if is_gguf { 16 } else { (cfg.moe_num_experts + 1) * 4 })?,
            moe_sorted: az(max_batch * cfg.moe_top_k * 4)?,
            moe_tiles: az(if is_gguf { 16 } else { (max_batch * cfg.moe_top_k + cfg.moe_num_experts) * 8 })?,
            moe_ntiles: az(16)?,
            moe_uniq_eids: az(64 * 4)?,
            moe_uniq_cnts: az(64 * 4)?,
            moe_uniq_pairs: az(64 * 4 * 4)?,
            moe_nuniq: az(16)?,
            mtp_cat: az(if weights.mtp.is_some() { max_batch * dim * 2 * 2 } else { 16 })?,
            mtp_res: az(if weights.mtp.is_some() { max_batch * dim * 2 } else { 16 })?,
            mtp_prev_h: az(dim * 2)?,
            mtp_step_h: az(if weights.mtp.is_some() { max_batch * dim * 2 } else { 16 })?,
            logits_f32: az(MAX_SPEC_W * cfg.vocab_size * 4)?,
            argmax_val: az(ARGMAX_PARTS * 4)?,
            argmax_idx: az(ARGMAX_PARTS * 4)?,
            out_toks: az(MAX_SPEC_W * 2 * 4)?,
            host_emb_bf16: az(if weights.host_emb.is_some() { max_batch * dim * 2 } else { 16 })?,
            qsc_x_f32: az(if is_gguf { max_batch * max_qsc_in * 4 } else { 16 })?,
            qsc_q8: az(if is_gguf { MAX_SPEC_W * max_qsc_in } else { 16 })?,
            qsc_sa: az(if is_gguf { MAX_SPEC_W * (max_qsc_in / 32) * 4 } else { 16 })?,
            qsc_x_f16: az(if is_gguf { max_batch * max_qsc_in * 2 } else { 16 })?,
            qsc_out_f32: az(if is_gguf { max_batch * max_qsc_sub_rows * 4 } else { 16 })?,
            qsc_dense_dedup,
            moe_z_q8: az(if is_gguf { MAX_SPEC_W * cfg.moe_latent_dim } else { 16 })?,
            moe_z_sa: az(if is_gguf { MAX_SPEC_W * (cfg.moe_latent_dim / 32) * 4 } else { 16 })?,
            moe_z_f16: az(if is_gguf { max_batch * cfg.moe_latent_dim * 2 } else { 16 })?,
            moe_z_q8_rep: az(if is_gguf { MAX_SPEC_W * cfg.moe_top_k * cfg.moe_latent_dim } else { 16 })?,
            moe_z_sa_rep: az(if is_gguf { MAX_SPEC_W * cfg.moe_top_k * (cfg.moe_latent_dim / 32) * 4 } else { 16 })?,
            moe_z_f32_rep: az(if is_gguf { MAX_SPEC_W * cfg.moe_top_k * cfg.moe_latent_dim * 4 } else { 16 })?,
            moe_dedup: az(if is_gguf { (1 + MAX_SPEC_W * cfg.moe_top_k * (2 + MAX_SPEC_W)) * 4 } else { 16 })?,
            moe_inter_q8: az(if is_gguf { MAX_SPEC_W * cfg.moe_top_k * cfg.moe_expert_hidden_dim } else { 16 })?,
            moe_inter_sa: az(if is_gguf { MAX_SPEC_W * cfg.moe_top_k * (cfg.moe_expert_hidden_dim / 32) * 4 } else { 16 })?,
            moe_inter_f16: az(if is_gguf { max_batch * cfg.moe_top_k * cfg.moe_expert_hidden_dim * 2 } else { 16 })?,
            moe_inter_bf16: az(if is_gguf { max_batch * cfg.moe_top_k * cfg.moe_expert_hidden_dim * 2 } else { 16 })?,
            moe_ttab: az(if is_gguf { (1 + 3 * (max_batch * cfg.moe_top_k + cfg.moe_num_experts)) * 4 } else { 16 })?,
            moe_inv_slots: az(if is_gguf { max_batch * cfg.moe_top_k * 4 } else { 16 })?,
        };

        let mut gdp_slots = Vec::new();
        let mut dsa_slots = Vec::new();
        let gdp_state_bytes = cfg.gdp_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4;
        let gdp_conv_bytes = gdp_conv_dim * (cfg.gdp_conv_kernel - 1) * 2;
        let use_trunk_fp8_kv = cfg.dsa_fp8_kv_cache && opts.kv_fp8;
        let kv_row_bytes = if use_trunk_fp8_kv { 2 * cfg.head_dim + 16 } else { 2 * cfg.head_dim * 2 };
        let idx_row_bytes = cfg.dsa_head_dim + 4;

        for blk in &weights.blocks {
            match blk.spec.mixer {
                NemoMixerKind::Gdp => {
                    let s_len = (gdp_state_bytes.max(16) as u64 + 15) & !15;
                    let c_len = (gdp_conv_bytes.max(16) as u64 + 15) & !15;
                    gdp_slots.push(GdpStateSlot {
                        state: alloc_zeroed(&gpu, s_len)?,
                        conv_state: alloc_zeroed(&gpu, c_len)?,
                        state_ckpts: alloc_zeroed(&gpu, s_len * (MAX_SPEC_W as u64 - 1))?,
                        conv_ckpts: alloc_zeroed(&gpu, c_len * (MAX_SPEC_W as u64 - 1))?,
                        state_len: s_len,
                        conv_len: c_len,
                    });
                    total_alloc += s_len * MAX_SPEC_W as u64 + c_len * MAX_SPEC_W as u64;
                }
                NemoMixerKind::Dsa { .. } => {
                    let kv_sz = ((max_ctx * kv_row_bytes).max(16) as u64 + 15) & !15;
                    let idx_sz = ((max_ctx * idx_row_bytes).max(16) as u64 + 15) & !15;
                    dsa_slots.push(DsaCacheSlot {
                        kv_cache: alloc_zeroed(&gpu, kv_sz)?,
                        idx_cache: alloc_zeroed(&gpu, idx_sz)?,
                        fp8_kv: use_trunk_fp8_kv,
                    });
                    total_alloc += kv_sz + idx_sz;
                }
            }
        }

        let mtp_dsa_slot = if weights.mtp.is_some() {
            let m_fp8 = cfg.mtp_fp8_kv_cache && opts.kv_fp8;
            let m_kv_row = if m_fp8 { 2 * cfg.head_dim + 16 } else { 2 * cfg.head_dim * 2 };
            let kv_sz = ((max_ctx * m_kv_row).max(16) as u64 + 15) & !15;
            let idx_sz = ((max_ctx * idx_row_bytes).max(16) as u64 + 15) & !15;
            total_alloc += kv_sz + idx_sz;
            Some(DsaCacheSlot {
                kv_cache: alloc_zeroed(&gpu, kv_sz)?,
                idx_cache: alloc_zeroed(&gpu, idx_sz)?,
                fp8_kv: m_fp8,
            })
        } else {
            None
        };

        let n_ring_slots = if cfg.blocks.len() <= 8 || is_streaming { 4 } else { 16 };
        let prefix_ring = NemoPrefixRing::alloc(&gpu, &cfg, &gdp_slots, n_ring_slots)?;
        let ring_last_h_bytes = (cfg.dim * 2).max(16) as u64;
        for s in &prefix_ring.slots {
            for g in &gdp_slots {
                total_alloc += g.state_len + g.conv_len;
            }
            total_alloc += ring_last_h_bytes;
            let _ = s;
        }

        let qctx_opt = if is_gguf {
            Some(QscBuildCtx {
                keep: &weights.qsc_keep,
                dummy_idx: weights.qsc_dummy_idx,
                tab_idx: weights.qsc_tab_idx,
                zero_id_idx: weights.qsc_zero_id_idx,
                ones_rw_idx: weights.qsc_ones_rw_idx,
            })
        } else {
            None
        };
        let wide_pre_act = if is_gguf { 16u32 } else { 0u32 };
        let gdp_u_major = i32::from(is_gguf);
        let emb_buf = if weights.host_emb.is_some() {
            &ws.host_emb_bf16
        } else {
            &weights.tok_embeddings
        };
        let emb_vocab_arg = if weights.host_emb.is_some() { 0i32 } else { cfg.vocab_size as i32 };

        // Compile static pipelines
        let embed_pipe = compile_op(
            &gpu,
            1,
            &[&ws.frame, &ws.tok_ids, emb_buf, &ws.streams],
            16,
            256,
        )?;
        let embed_pc: [u8; 16] = *bytemuck::bytes_of(&[
            dim as i32,
            cfg.num_residuals as i32,
            emb_vocab_arg,
            0i32,
        ])
        .first_chunk::<16>()
        .unwrap();

        let last_ffn_is_moe = matches!(weights.blocks.last().map(|b| &b.ffn), Some(NemoFfnMetal::LatentMoE { .. }));
        let last_ffn_is_dense = matches!(weights.blocks.last().map(|b| &b.ffn), Some(NemoFfnMetal::Dense { .. }));
        let final_upd = if last_ffn_is_moe || last_ffn_is_dense {
            &ws.routed_out
        } else {
            &ws.mixer_out
        };
        let final_flags = 1u32 | (if last_ffn_is_moe { 2u32 } else { 0u32 }) | 4u32 | wide_pre_act;
        let last_conn = match weights.blocks.last().map(|b| &b.ffn) {
            Some(NemoFfnMetal::Dense { conn, .. }) | Some(NemoFfnMetal::LatentMoE { conn, .. }) => conn,
            _ => &weights.blocks.last().unwrap().attn_conn,
        };
        let final_read_pipe = compile_op(
            &gpu,
            2,
            &[
                &ws.frame,
                &ws.streams,
                final_upd,
                &ws.shared_out,
                &last_conn.write_logit,
                &last_conn.retention_logit,
                &weights.final_read_logit,
                &weights.final_norm_w,
                &ws.normed_out,
                &weights.final_read_logit,
                &weights.final_norm_w,
                &ws.dummy_bf16,
            ],
            32,
            256,
        )?;
        let final_read_pc = wide_pc(dim, cfg.num_residuals, final_flags, cfg.max_forget, cfg.norm_eps);

        let lm_head_pipe = LinearPipes::new(
            &gpu,
            &ws.frame,
            &ws.normed_out,
            &weights.lm_head,
            &ws.dummy_bf16,
            &ws.logits_f32,
            cfg.vocab_size,
            dim,
            true,
            &ws,
            qctx_opt,
        )?;
        let mtp_lm_head_pipe = LinearPipes::new(
            &gpu,
            &ws.frame_mtp,
            &ws.mtp_step_h,
            &weights.lm_head,
            &ws.dummy_bf16,
            &ws.logits_f32,
            cfg.vocab_size,
            dim,
            true,
            &ws,
            qctx_opt,
        )?;
        let argmax1_pipe = compile_op(
            &gpu,
            7,
            &[&ws.frame, &ws.logits_f32, &ws.argmax_val, &ws.argmax_idx],
            16,
            256,
        )?;
        let argmax1_pc: [u8; 16] = *bytemuck::bytes_of(&[cfg.vocab_size as i32, 0i32, 0i32, 0i32])
            .first_chunk::<16>()
            .unwrap();
        let argmax1_row_pcs: [[u8; 16]; MAX_SPEC_W] = std::array::from_fn(|r| {
            *bytemuck::bytes_of(&[cfg.vocab_size as i32, r as i32, 0i32, 0i32])
                .first_chunk::<16>()
                .unwrap()
        });
        let argmax2_pipe = compile_op(
            &gpu,
            8,
            &[&ws.argmax_val, &ws.argmax_idx, &ws.out_toks],
            16,
            256,
        )?;
        let argmax2_pc: [u8; 16] = *bytemuck::bytes_of(&[ARGMAX_PARTS as i32, 0i32, 0i32, 0i32])
            .first_chunk::<16>()
            .unwrap();
        let argmax2_row_pcs: [[u8; 16]; MAX_SPEC_W] = std::array::from_fn(|r| {
            *bytemuck::bytes_of(&[ARGMAX_PARTS as i32, r as i32, 0i32, 0i32])
                .first_chunk::<16>()
                .unwrap()
        });
        let argmax1_mtp_pipe = compile_op(
            &gpu,
            7,
            &[&ws.frame_mtp, &ws.logits_f32, &ws.argmax_val, &ws.argmax_idx],
            16,
            256,
        )?;
        let argmax2_mtp_pipe = compile_op(
            &gpu,
            8,
            &[&ws.argmax_val, &ws.argmax_idx, &ws.out_toks],
            16,
            256,
        )?;

        // Build per-block pipelines
        let mut block_pipes = Vec::with_capacity(weights.blocks.len());
        let mut gdp_i = 0usize;
        let mut dsa_i = 0usize;
        let mut prev_conn: Option<&NemoWideConnMetal> = None;
        let mut prev_upd = PendingWrite { has_update: false, has_extra: false };
        let mut prev_is_mixer = false;

        for blk in &weights.blocks {
            let moe_sc_logit = if cfg.moe_shortcut {
                match &blk.ffn {
                    NemoFfnMetal::LatentMoE { moe, .. } => moe.shortcut_read_logit.as_ref(),
                    _ => None,
                }
            } else {
                None
            };
            let moe_sc_norm = if cfg.moe_shortcut {
                match &blk.ffn {
                    NemoFfnMetal::LatentMoE { moe, .. } => Some(&moe.shortcut_pre_norm_w),
                    _ => None,
                }
            } else {
                None
            };
            let has_o2 = moe_sc_logit.is_some();
            let flags = u32::from(prev_upd.has_update)
                | (u32::from(prev_upd.has_extra) << 1)
                | 4u32
                | (u32::from(has_o2) << 3)
                | wide_pre_act;
            let upd_buf = if prev_is_mixer { &ws.mixer_out } else { &ws.routed_out };
            let wc = prev_conn.unwrap_or(&blk.attn_conn);
            let pre_read = compile_op(
                &gpu,
                2,
                &[
                    &ws.frame,
                    &ws.streams,
                    upd_buf,
                    &ws.shared_out,
                    &wc.write_logit,
                    &wc.retention_logit,
                    &blk.attn_conn.read_logit,
                    &blk.attn_norm_w,
                    &ws.x_mixer,
                    moe_sc_logit.unwrap_or(&blk.attn_conn.read_logit),
                    moe_sc_norm.unwrap_or(&blk.attn_norm_w),
                    if has_o2 { &ws.x_shortcut } else { &ws.dummy_bf16 },
                ],
                32,
                256,
            )?;
            let pre_pc = wide_pc(dim, cfg.num_residuals, flags, cfg.max_forget, cfg.norm_eps);

            let mixer_p = match &blk.mixer {
                NemoMixerMetal::Gdp(g) => {
                    let gs = &gdp_slots[gdp_i];
                    let w_proj = LinearPipes::new(
                        &gpu,
                        &ws.frame,
                        &ws.x_mixer,
                        &g.w_proj_all,
                        &ws.gdp_proj,
                        &ws.dummy_f32,
                        gdp_proj_stride,
                        dim,
                        false,
                        &ws,
                        qctx_opt,
                    )?;
                    let conv = compile_op(
                        &gpu,
                        13,
                        &[&ws.frame, &ws.gdp_proj, &g.conv_w, &gs.conv_state, &ws.gdp_qkv_conv, &gs.conv_ckpts],
                        16,
                        256,
                    )?;
                    let conv_pc: [u8; 16] = *bytemuck::bytes_of(&[
                        gdp_conv_dim as i32,
                        gdp_proj_stride as i32,
                        0,
                        0,
                    ])
                    .first_chunk::<16>()
                    .unwrap();
                    let prep = compile_op(
                        &gpu,
                        14,
                        &[
                            &ws.frame,
                            &ws.gdp_qkv_conv,
                            &ws.gdp_proj,
                            &g.a_log,
                            &g.dt_bias,
                            &ws.gdp_prep_qk,
                            &ws.gdp_prep_gb,
                        ],
                        16,
                        128,
                    )?;
                    let prep_pc: [u8; 16] = *bytemuck::bytes_of(&[
                        cfg.gdp_v_heads as i32,
                        gdp_proj_stride as i32,
                        gdp_u_major,
                        cfg.gdp_decay_min.to_bits() as i32,
                    ])
                    .first_chunk::<16>()
                    .unwrap();
                    let recur = compile_op(
                        &gpu,
                        15,
                        &[
                            &ws.frame,
                            &ws.gdp_qkv_conv,
                            &ws.gdp_proj,
                            &ws.gdp_prep_qk,
                            &ws.gdp_prep_gb,
                            &gs.state,
                            &ws.gdp_o_raw,
                            &gs.state_ckpts,
                        ],
                        16,
                        32,
                    )?;
                    let recur_pc: [u8; 16] = *bytemuck::bytes_of(&[
                        cfg.gdp_v_heads as i32,
                        gdp_proj_stride as i32,
                        gdp_u_major,
                        0i32,
                    ])
                    .first_chunk::<16>()
                    .unwrap();
                    let gated_norm = compile_op(
                        &gpu,
                        16,
                        &[&ws.frame, &ws.gdp_o_raw, &g.o_norm_w, &ws.gdp_o],
                        16,
                        256,
                    )?;
                    let gated_pc: [u8; 16] = *bytemuck::bytes_of(&[
                        cfg.gdp_v_heads as i32,
                        cfg.norm_eps.to_bits() as i32,
                        0,
                        0,
                    ])
                    .first_chunk::<16>()
                    .unwrap();
                    let wo = LinearPipes::new(
                        &gpu,
                        &ws.frame,
                        &ws.gdp_o,
                        &g.wo,
                        &ws.mixer_out,
                        &ws.dummy_f32,
                        dim,
                        gdp_o_dim,
                        false,
                        &ws,
                        qctx_opt,
                    )?;
                    gdp_i += 1;
                    MixerPipes::Gdp(Box::new(GdpPipes {
                        pre_read,
                        pre_pc,
                        w_proj,
                        conv,
                        conv_pc,
                        prep,
                        prep_pc,
                        recur,
                        recur_pc,
                        gated_norm,
                        gated_pc,
                        wo,
                    }))
                }
                NemoMixerMetal::Dsa(d) => {
                    let ds = &dsa_slots[dsa_i];
                    let dp = make_dsa_pipes(&gpu, &cfg, &ws, &ws.frame, d, ds, pre_read, pre_pc, &ws.x_mixer, &ws.mixer_out, qctx_opt)?;
                    dsa_i += 1;
                    MixerPipes::Dsa(Box::new(dp))
                }
            };

            let ffn_p = match &blk.ffn {
                NemoFfnMetal::None => {
                    prev_conn = Some(&blk.attn_conn);
                    prev_upd = PendingWrite { has_update: true, has_extra: false };
                    prev_is_mixer = true;
                    FfnPipes::None
                }
                NemoFfnMetal::Dense { norm_w, conn, mlp } => {
                    let f_pre = compile_op(
                        &gpu,
                        2,
                        &[
                            &ws.frame,
                            &ws.streams,
                            &ws.mixer_out,
                            &ws.dummy_bf16,
                            &blk.attn_conn.write_logit,
                            &blk.attn_conn.retention_logit,
                            &conn.read_logit,
                            norm_w,
                            &ws.x_ffn,
                            &conn.read_logit,
                            norm_w,
                            &ws.dummy_bf16,
                        ],
                        32,
                        256,
                    )?;
                    let f_pc = wide_pc(dim, cfg.num_residuals, 1u32 | 4u32 | wide_pre_act, cfg.max_forget, cfg.norm_eps);
                    let w1 = LinearPipes::new(
                        &gpu,
                        &ws.frame,
                        &ws.x_ffn,
                        &mlp.w1,
                        &ws.dense_h1,
                        &ws.dummy_f32,
                        cfg.hidden_dim,
                        dim,
                        false,
                        &ws,
                        qctx_opt,
                    )?;
                    let relu2 = compile_op(&gpu, 3, &[&ws.frame, &ws.dense_h1, &ws.dense_h1], 16, 256)?;
                    let relu2_pc: [u8; 16] = *bytemuck::bytes_of(&[
                        cfg.hidden_dim as i32,
                        cfg.clamp_scale.to_bits() as i32,
                        0,
                        0,
                    ])
                    .first_chunk::<16>()
                    .unwrap();
                    let w2 = LinearPipes::new(
                        &gpu,
                        &ws.frame,
                        &ws.dense_h1,
                        &mlp.w2,
                        &ws.routed_out,
                        &ws.dummy_f32,
                        dim,
                        cfg.hidden_dim,
                        false,
                        &ws,
                        qctx_opt,
                    )?;
                    prev_conn = Some(conn);
                    prev_upd = PendingWrite { has_update: true, has_extra: false };
                    prev_is_mixer = false;
                    FfnPipes::Dense(Box::new(DensePipes { pre_read: f_pre, pre_pc: f_pc, w1, relu2, relu2_pc, w2 }))
                }
                NemoFfnMetal::LatentMoE { norm_w, conn, moe } => {
                    let f_pre = compile_op(
                        &gpu,
                        2,
                        &[
                            &ws.frame,
                            &ws.streams,
                            &ws.mixer_out,
                            &ws.dummy_bf16,
                            &blk.attn_conn.write_logit,
                            &blk.attn_conn.retention_logit,
                            &conn.read_logit,
                            norm_w,
                            &ws.x_ffn,
                            &conn.read_logit,
                            norm_w,
                            &ws.dummy_bf16,
                        ],
                        32,
                        256,
                    )?;
                    let f_pc = wide_pc(dim, cfg.num_residuals, 1u32 | 4u32 | wide_pre_act, cfg.max_forget, cfg.norm_eps);
                    let x_sc_buf = if cfg.moe_shortcut { &ws.x_shortcut } else { &ws.x_ffn };
                    let mp = make_moe_pipes(&gpu, &cfg, &ws, &ws.frame, moe, f_pre, f_pc, x_sc_buf, &ws.x_ffn, qctx_opt)?;
                    prev_conn = Some(conn);
                    prev_upd = PendingWrite { has_update: true, has_extra: true };
                    prev_is_mixer = false;
                    FfnPipes::MoE(Box::new(mp))
                }
            };

            block_pipes.push(BlockPipes { mixer: mixer_p, ffn: ffn_p });
        }

        // Build MTP pipelines if present
        let mtp_pipes = if let (Some(mtp), Some(mcache)) = (&weights.mtp, &mtp_dsa_slot) {
            let fuse_cat = compile_op(
                &gpu,
                5,
                &[
                    &ws.frame_mtp,
                    &ws.tok_ids,
                    emb_buf,
                    &ws.normed_out,
                    &mtp.norm_e_w,
                    &mtp.norm_h_w,
                    &ws.mtp_cat,
                ],
                16,
                256,
            )?;
            let fuse_cat_pc: [u8; 16] = *bytemuck::bytes_of(&[
                dim as i32,
                cfg.norm_eps.to_bits() as i32,
                emb_vocab_arg,
                0,
            ])
            .first_chunk::<16>()
            .unwrap();
            let mtp_lin = LinearPipes::new(
                &gpu,
                &ws.frame_mtp,
                &ws.mtp_cat,
                &mtp.mtp_linear,
                &ws.mtp_res,
                &ws.dummy_f32,
                dim,
                dim * 2,
                false,
                &ws,
                qctx_opt,
            )?;
            let add_norm_attn = compile_op(
                &gpu,
                6,
                &[&ws.frame_mtp, &ws.mtp_res, &ws.dummy_bf16, &ws.dummy_bf16, &mtp.attn_norm_w, &ws.x_mixer],
                16,
                256,
            )?;
            let add_norm_attn_pc: [u8; 16] = *bytemuck::bytes_of(&[
                dim as i32,
                0i32,
                cfg.norm_eps.to_bits() as i32,
                0,
            ])
            .first_chunk::<16>()
            .unwrap();
            let add_norm_ffn = compile_op(
                &gpu,
                6,
                &[&ws.frame_mtp, &ws.mtp_res, &ws.mixer_out, &ws.dummy_bf16, &mtp.ffn_norm_w, &ws.x_ffn],
                16,
                256,
            )?;
            let add_norm_ffn_pc: [u8; 16] = *bytemuck::bytes_of(&[
                dim as i32,
                1i32,
                cfg.norm_eps.to_bits() as i32,
                0,
            ])
            .first_chunk::<16>()
            .unwrap();
            let final_add_norm = compile_op(
                &gpu,
                6,
                &[&ws.frame_mtp, &ws.mtp_res, &ws.routed_out, &ws.shared_out, &mtp.final_norm_w, &ws.mtp_step_h],
                16,
                256,
            )?;
            let final_add_norm_pc: [u8; 16] = *bytemuck::bytes_of(&[
                dim as i32,
                3i32,
                cfg.norm_eps.to_bits() as i32,
                0,
            ])
            .first_chunk::<16>()
            .unwrap();

            let add_norm_shortcut = if cfg.mtp_shortcut_moe {
                Some(compile_op(
                    &gpu,
                    6,
                    &[&ws.frame_mtp, &ws.mtp_res, &ws.dummy_bf16, &ws.dummy_bf16, &mtp.moe.shortcut_pre_norm_w, &ws.x_shortcut],
                    16,
                    256,
                )?)
            } else {
                None
            };
            let add_norm_shortcut_pc = add_norm_attn_pc;

            let dummy_pre_dsa = compile_op(
                &gpu,
                6,
                &[&ws.frame_mtp, &ws.mtp_res, &ws.dummy_bf16, &ws.dummy_bf16, &mtp.dsa.q_input_norm_w, &ws.dummy_bf16],
                16,
                256,
            )?;
            let mtp_ws_frame_dsa = make_dsa_pipes(
                &gpu,
                &cfg,
                &ws,
                &ws.frame_mtp,
                &mtp.dsa,
                mcache,
                dummy_pre_dsa,
                [0u8; 32],
                &ws.x_mixer,
                &ws.mixer_out,
                qctx_opt,
            )?;
            let dummy_pre_moe = compile_op(
                &gpu,
                6,
                &[&ws.frame_mtp, &ws.mtp_res, &ws.dummy_bf16, &ws.dummy_bf16, &mtp.moe.shortcut_pre_norm_w, &ws.dummy_bf16],
                16,
                256,
            )?;
            let x_sc_buf = if cfg.mtp_shortcut_moe { &ws.x_shortcut } else { &ws.x_ffn };
            let mtp_moe = make_moe_pipes(
                &gpu,
                &cfg,
                &ws,
                &ws.frame_mtp,
                &mtp.moe,
                dummy_pre_moe,
                [0u8; 32],
                x_sc_buf,
                &ws.x_ffn,
                qctx_opt,
            )?;
            Some(MtpPipes {
                fuse_cat,
                fuse_cat_pc,
                mtp_lin,
                add_norm_attn,
                add_norm_attn_pc,
                add_norm_shortcut,
                add_norm_shortcut_pc,
                dsa: Box::new(mtp_ws_frame_dsa),
                add_norm_ffn,
                add_norm_ffn_pc,
                moe: Box::new(mtp_moe),
                final_add_norm,
                final_add_norm_pc,
            })
        } else {
            None
        };

        let profile = std::env::var("LUNATIC_NEMOCHONK_PROFILE").as_deref() == Ok("1");
        let can_record_stream = is_streaming && cfg.moe_shortcut && opts.use_recorded && gpu.has_metal4();
        let use_recorded = opts.use_recorded && gpu.has_metal4() && !is_streaming;

        let (i_moe_top_ids, i_moe_top_wts, i_moe_dedup) = if is_streaming {
            weights.qsc_keep.push(gpu.subview(&ws.moe_top_ids, 0, ws.moe_top_ids.size)?);
            let id_i = weights.qsc_keep.len() - 1;
            weights.qsc_keep.push(gpu.subview(&ws.moe_top_wts, 0, ws.moe_top_wts.size)?);
            let wt_i = weights.qsc_keep.len() - 1;
            weights.qsc_keep.push(gpu.subview(&ws.moe_dedup, 0, ws.moe_dedup.size)?);
            let dd_i = weights.qsc_keep.len() - 1;
            (id_i, wt_i, dd_i)
        } else {
            (0, 0, 0)
        };

        let mut eng = Self {
            cfg,
            gpu,
            _owned_sidecars: owned_sidecars,
            _owned_ggufs: owned_ggufs,
            weights,
            ws,
            i_moe_top_ids,
            i_moe_top_wts,
            i_moe_dedup,
            gdp_slots,
            _dsa_slots: dsa_slots,
            _mtp_dsa_slot: mtp_dsa_slot,
            prefix_ring,
            suffix: NemoSuffixTable::new(),
            embed_pipe,
            embed_pc,
            final_read_pipe,
            final_read_pc,
            lm_head_pipe,
            mtp_lm_head_pipe,
            argmax1_pipe,
            argmax1_pc,
            argmax1_row_pcs,
            argmax2_pipe,
            argmax2_pc,
            argmax2_row_pcs,
            argmax1_mtp_pipe,
            argmax2_mtp_pipe,
            blocks: block_pipes,
            mtp: mtp_pipes,
            recorded: None,
            stream_recorded: None,
            max_ctx,
            chunk_size,
            max_splits,
            pos: 0,
            mtp_pos: 0,
            active_tokens: Vec::new(),
            last_hit: 0,
            last_stats: NemoSpecStats::default(),
            fixed_mtp_depth: None,
            adaptive_mtp: true,
            kv_fp8: use_trunk_fp8_kv,
            fp8_weights: opts.fp8_weights,
            use_recorded,
            profile,
            total_alloc_bytes: total_alloc,
        };

        if eng.use_recorded {
            eng.capture_recorded_cmds()?;
        } else if can_record_stream {
            eng.capture_stream_recorded_cmds()?;
        }
        Ok(eng)
    }

    fn capture_stream_recorded_m1<'a>(&'a self, num_splits: usize) -> Result<StreamRecordedM1> {
        let m = 1usize;
        let topk = self.cfg.dsa_topk.min(self.max_ctx);
        let eff_kv = self.max_ctx;
        let gdp_conv_dim = self.cfg.gdp_conv_dim();
        let h_gdp = self.cfg.gdp_v_heads;
        let k_exp = self.cfg.moe_top_k;
        let hid = self.cfg.moe_expert_hidden_dim;
        let lat = self.cfg.moe_latent_dim;
        let sh_hid = hid * self.cfg.moe_num_shared_experts;
        let gy = k_exp as u32;

        let moe_blk_indices: Vec<usize> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(bi, blk)| match &blk.ffn {
                FfnPipes::MoE(mp) => match mp.routed {
                    MoERoutedPipes::Qsc { moe_ord: Some(_), .. } => Some(bi),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let n_moe = moe_blk_indices.len();
        ensure!(n_moe > 0, "capture_stream_recorded_m1 requires >= 1 streamed MoE block");

        let push_non_moe_range = |b_start: usize, b_end: usize, ops: &mut Vec<StagedOp<'a>>| {
            for bi in b_start..b_end {
                let blk = &self.blocks[bi];
                let (pre_pipe, pre_pc) = match &blk.mixer {
                    MixerPipes::Gdp(g) => (&g.pre_read, &g.pre_pc),
                    MixerPipes::Dsa(d) => (&d.pre_read, &d.pre_pc),
                };
                push_d1(ops, pre_pipe, pre_pc, 1);
                push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                if let FfnPipes::Dense(df) = &blk.ffn {
                    push_d1(ops, &df.pre_read, &df.pre_pc, 1);
                    push_lin(&df.w1, m, ops);
                    push_d1(ops, &df.relu2, &df.relu2_pc, ceil_div(self.cfg.hidden_dim, 256));
                    push_lin(&df.w2, m, ops);
                }
            }
        };

        let push_phase_a = |bi: usize, ops: &mut Vec<StagedOp<'a>>| {
            let blk = &self.blocks[bi];
            let (pre_pipe, pre_pc) = match &blk.mixer {
                MixerPipes::Gdp(g) => (&g.pre_read, &g.pre_pc),
                MixerPipes::Dsa(d) => (&d.pre_read, &d.pre_pc),
            };
            let FfnPipes::MoE(mp) = &blk.ffn else { unreachable!() };
            let MoERoutedPipes::Qsc { ref prep_z_dec, ref prep_z_dec_pc, .. } = mp.routed else { unreachable!() };
            push_d1(ops, pre_pipe, pre_pc, 1);
            push_lin(&mp.gate_down, m, ops);
            push_d1(ops, &mp.router, &mp.router_pc, 1);
            push_d2(ops, prep_z_dec, prep_z_dec_pc, ceil_div(lat, 128), 1, true);
        };

        let push_allhit_body = |bi: usize, ops: &mut Vec<StagedOp<'a>>| {
            let blk = &self.blocks[bi];
            let FfnPipes::MoE(mp) = &blk.ffn else { unreachable!() };
            let MoERoutedPipes::Qsc {
                ref up_m,
                ref up_m_pc,
                ref up_m_gx,
                ref relu2_dec,
                ref relu2_dec_pc,
                ref down_m,
                ref down_m_pc,
                ref down_m_gx,
                ref reduce_dec,
                ref reduce_dec_pc,
                ..
            } = mp.routed
            else {
                unreachable!()
            };
            push_d2(ops, &up_m[0], &up_m_pc[0], up_m_gx[0], gy, true);
            push_d2(ops, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
            push_d2(ops, &down_m[0], &down_m_pc[0], down_m_gx[0], gy, true);
            push_d1(ops, reduce_dec, reduce_dec_pc, 1);
            push_lin(&mp.routed_up, m, ops);
            push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
            push_d1(ops, &mp.pre_read, &mp.pre_pc, 1);
            push_lin(&mp.shared_w1, m, ops);
            push_d1(ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(sh_hid, 256));
            push_lin(&mp.shared_w2, m, ops);
        };

        let push_post_miss_down = |bi: usize, ops: &mut Vec<StagedOp<'a>>| {
            let blk = &self.blocks[bi];
            let FfnPipes::MoE(mp) = &blk.ffn else { unreachable!() };
            let MoERoutedPipes::Qsc {
                ref down_m,
                ref down_m_pc,
                ref down_m_gx,
                ref reduce_dec,
                ref reduce_dec_pc,
                ..
            } = mp.routed
            else {
                unreachable!()
            };
            push_d2(ops, &down_m[0], &down_m_pc[0], down_m_gx[0], gy, true);
            push_d1(ops, reduce_dec, reduce_dec_pc, 1);
            push_lin(&mp.routed_up, m, ops);
        };

        let rec = |ops: &[StagedOp<'a>]| -> Result<RecordedCmd> {
            self.gpu.record_items(&staged_to_items(ops))
        };

        let mut ops = Vec::with_capacity(64);
        push_d1(&mut ops, &self.embed_pipe, &self.embed_pc, 1);
        push_non_moe_range(0, moe_blk_indices[0], &mut ops);
        push_phase_a(moe_blk_indices[0], &mut ops);
        let prolog_to_moe0 = rec(&ops)?;

        let mut bridge_allhit = Vec::with_capacity(n_moe.saturating_sub(1));
        let mut bridge_post_miss = Vec::with_capacity(n_moe.saturating_sub(1));
        let mut phase_c_hit = Vec::with_capacity(n_moe);
        let mut phase_c_nohit = Vec::with_capacity(n_moe);
        let mut miss_up_relu = Vec::with_capacity(n_moe);

        for ord in 0..n_moe {
            let bi = moe_blk_indices[ord];
            let blk = &self.blocks[bi];
            let FfnPipes::MoE(mp) = &blk.ffn else { unreachable!() };
            let MoERoutedPipes::Qsc {
                ref up_m,
                ref up_m_pc,
                ref up_m_gx,
                ref relu2_dec,
                ref relu2_dec_pc,
                ..
            } = mp.routed
            else {
                unreachable!()
            };

            ops.clear();
            push_d2(&mut ops, &up_m[0], &up_m_pc[0], up_m_gx[0], gy, true);
            push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, &mut ops);
            push_d1(&mut ops, &mp.pre_read, &mp.pre_pc, 1);
            push_lin(&mp.shared_w1, m, &mut ops);
            push_d1(&mut ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(sh_hid, 256));
            push_lin(&mp.shared_w2, m, &mut ops);
            phase_c_hit.push(rec(&ops)?);

            ops.clear();
            push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, &mut ops);
            push_d1(&mut ops, &mp.pre_read, &mp.pre_pc, 1);
            push_lin(&mp.shared_w1, m, &mut ops);
            push_d1(&mut ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(sh_hid, 256));
            push_lin(&mp.shared_w2, m, &mut ops);
            phase_c_nohit.push(rec(&ops)?);

            ops.clear();
            push_d2(&mut ops, &up_m[0], &up_m_pc[0], up_m_gx[0], gy, true);
            push_d2(&mut ops, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
            miss_up_relu.push(rec(&ops)?);

            if ord + 1 < n_moe {
                let next_bi = moe_blk_indices[ord + 1];
                ops.clear();
                push_allhit_body(bi, &mut ops);
                push_non_moe_range(bi + 1, next_bi, &mut ops);
                push_phase_a(next_bi, &mut ops);
                bridge_allhit.push(rec(&ops)?);

                ops.clear();
                push_post_miss_down(bi, &mut ops);
                push_non_moe_range(bi + 1, next_bi, &mut ops);
                push_phase_a(next_bi, &mut ops);
                bridge_post_miss.push(rec(&ops)?);
            }
        }

        let last_bi = moe_blk_indices[n_moe - 1];
        let build_tail = |is_allhit: bool, with_argmax: bool, ops: &mut Vec<StagedOp<'a>>| -> Result<RecordedCmd> {
            ops.clear();
            if is_allhit {
                push_allhit_body(last_bi, ops);
            } else {
                push_post_miss_down(last_bi, ops);
            }
            push_non_moe_range(last_bi + 1, self.blocks.len(), ops);
            push_d1(ops, &self.final_read_pipe, &self.final_read_pc, 1);
            push_lin(&self.lm_head_pipe, m, ops);
            if with_argmax {
                push_d1(ops, &self.argmax1_pipe, &self.argmax1_row_pcs[0], ARGMAX_PARTS as u32);
                push_d1(ops, &self.argmax2_pipe, &self.argmax2_row_pcs[0], 1);
            }
            rec(ops)
        };
        let tail_allhit_argmax = build_tail(true, true, &mut ops)?;
        let tail_allhit_noargmax = build_tail(true, false, &mut ops)?;
        let tail_post_miss_argmax = build_tail(false, true, &mut ops)?;
        let tail_post_miss_noargmax = build_tail(false, false, &mut ops)?;

        Ok(StreamRecordedM1 {
            n_moe,
            prolog_to_moe0,
            bridge_allhit,
            bridge_post_miss,
            phase_c_hit,
            phase_c_nohit,
            miss_up_relu,
            tail_allhit_argmax,
            tail_allhit_noargmax,
            tail_post_miss_argmax,
            tail_post_miss_noargmax,
        })
    }

    fn capture_stream_recorded_cmds(&mut self) -> Result<()> {
        let short = self.capture_stream_recorded_m1(1)?;
        let long = self.capture_stream_recorded_m1(self.max_splits)?;
        self.stream_recorded = Some(StreamRecordedSet { short, long });
        Ok(())
    }

    fn capture_recorded_cmds(&mut self) -> Result<()> {
        let make_trunk_cmd = |m: usize, num_splits: usize, with_argmax: bool, save_ckpts: bool| -> Result<RecordedCmd> {
            let mut ops = Vec::with_capacity(self.blocks.len() * 18 + 12);
            self.collect_trunk_ops(m, num_splits, true, with_argmax, save_ckpts, self.max_ctx, &mut ops);
            let items = staged_to_items(&ops);
            self.gpu.record_items(&items)
        };
        let step_m1_short = make_trunk_cmd(1, 1, true, false)?;
        let step_m1_long = make_trunk_cmd(1, self.max_splits, true, false)?;
        let mut verify_short = Vec::with_capacity(MAX_SPEC_W - 1);
        let mut verify_long = Vec::with_capacity(MAX_SPEC_W - 1);
        for m in 2..=MAX_SPEC_W {
            verify_short.push(make_trunk_cmd(m, 1, true, true)?);
            verify_long.push(make_trunk_cmd(m, self.max_splits, true, true)?);
        }
        let (mtp_d1_short, mtp_d1_long) = if self.mtp.is_some() {
            let mut o_s = Vec::new();
            self.collect_mtp_ops(1, 1, true, &mut o_s);
            let s = self.gpu.record_items(&staged_to_items(&o_s))?;
            let mut o_l = Vec::new();
            self.collect_mtp_ops(1, self.max_splits, true, &mut o_l);
            let l = self.gpu.record_items(&staged_to_items(&o_l))?;
            (Some(s), Some(l))
        } else {
            (None, None)
        };
        self.recorded = Some(RecordedSet {
            step_m1_short,
            step_m1_long,
            verify_short,
            verify_long,
            mtp_d1_short,
            mtp_d1_long,
        });
        Ok(())
    }

    fn collect_trunk_ops<'a>(
        &'a self,
        m: usize,
        num_splits: usize,
        with_lm_head: bool,
        with_argmax: bool,
        _save_ckpts: bool,
        eff_kv: usize,
        ops: &mut Vec<StagedOp<'a>>,
    ) {
        let topk = self.cfg.dsa_topk.min(self.max_ctx);
        let gdp_conv_dim = self.cfg.gdp_conv_dim();
        let h_gdp = self.cfg.gdp_v_heads;

        push_d1(ops, &self.embed_pipe, &self.embed_pc, m as u32);

        for blk in &self.blocks {
            match &blk.mixer {
                MixerPipes::Gdp(g) => {
                    push_d1(ops, &g.pre_read, &g.pre_pc, m as u32);
                    push_lin(&g.w_proj, m, ops);
                    push_d1(ops, &g.conv, &g.conv_pc, ceil_div(gdp_conv_dim, 256));
                    push_d2(ops, &g.prep, &g.prep_pc, h_gdp as u32, m as u32, true);
                    push_d2(ops, &g.recur, &g.recur_pc, h_gdp as u32, 8, true);
                    push_d1(ops, &g.gated_norm, &g.gated_pc, m as u32);
                    push_lin(&g.wo, m, ops);
                }
                MixerPipes::Dsa(d) => {
                    push_d1(ops, &d.pre_read, &d.pre_pc, m as u32);
                    push_dsa(d, eff_kv, topk, m, num_splits, ops);
                }
            }
            match &blk.ffn {
                FfnPipes::None => {}
                FfnPipes::Dense(df) => {
                    push_d1(ops, &df.pre_read, &df.pre_pc, m as u32);
                    push_lin(&df.w1, m, ops);
                    push_d1(ops, &df.relu2, &df.relu2_pc, ceil_div(m * self.cfg.hidden_dim, 256));
                    push_lin(&df.w2, m, ops);
                }
                FfnPipes::MoE(mp) => {
                    push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                    push_moe(mp, &self.cfg, m, ops);
                }
            }
        }

        push_d1(ops, &self.final_read_pipe, &self.final_read_pc, m as u32);
        if with_lm_head {
            push_lin(&self.lm_head_pipe, m, ops);
            if with_argmax {
                let rows = m.min(MAX_SPEC_W);
                for r in 0..rows {
                    push_d1(ops, &self.argmax1_pipe, &self.argmax1_row_pcs[r], ARGMAX_PARTS as u32);
                    push_d1(ops, &self.argmax2_pipe, &self.argmax2_row_pcs[r], 1);
                }
            }
        }
    }

    fn collect_mtp_ops<'a>(
        &'a self,
        m: usize,
        num_splits: usize,
        with_argmax: bool,
        ops: &mut Vec<StagedOp<'a>>,
    ) {
        let Some(mp) = &self.mtp else { return; };
        let topk = self.cfg.mtp_dsa_topk.min(self.max_ctx);
        push_d1(ops, &mp.fuse_cat, &mp.fuse_cat_pc, m as u32);
        push_lin(&mp.mtp_lin, m, ops);
        push_d1(ops, &mp.add_norm_attn, &mp.add_norm_attn_pc, m as u32);
        if let Some(sc_p) = &mp.add_norm_shortcut {
            push_d1(ops, sc_p, &mp.add_norm_shortcut_pc, m as u32);
        }
        push_dsa(&mp.dsa, self.max_ctx, topk, m, num_splits, ops);
        push_d1(ops, &mp.add_norm_ffn, &mp.add_norm_ffn_pc, m as u32);
        push_moe(&mp.moe, &self.cfg, m, ops);
        push_d1(ops, &mp.final_add_norm, &mp.final_add_norm_pc, m as u32);
        if with_argmax {
            push_lin(&self.mtp_lm_head_pipe, m, ops);
            push_d1(ops, &self.argmax1_mtp_pipe, &self.argmax1_pc, ARGMAX_PARTS as u32);
            push_d1(ops, &self.argmax2_mtp_pipe, &self.argmax2_pc, 1);
        }
    }

    fn write_frame(&self, base_pos: usize, num_tokens: usize, tok_slot: usize, save_ckpts: bool, num_splits: usize) -> Result<()> {
        let f = NcFrame {
            base_pos: base_pos as i32,
            num_tokens: num_tokens as i32,
            tok_slot: tok_slot as i32,
            save_ckpts: i32::from(save_ckpts),
            topk: self.cfg.dsa_topk.min(self.max_ctx) as i32,
            max_seq_kv: self.max_ctx as i32,
            num_splits: num_splits as i32,
            pad0: 0,
        };
        self.gpu.write_buf(&self.ws.frame, bytes_of(&f))
    }

    fn write_frame_mtp(&self, base_pos: usize, num_tokens: usize, tok_slot: usize, num_splits: usize) -> Result<()> {
        let f = NcFrame {
            base_pos: base_pos as i32,
            num_tokens: num_tokens as i32,
            tok_slot: tok_slot as i32,
            save_ckpts: 0,
            topk: self.cfg.mtp_dsa_topk.min(self.max_ctx) as i32,
            max_seq_kv: self.max_ctx as i32,
            num_splits: num_splits as i32,
            pad0: 0,
        };
        self.gpu.write_buf(&self.ws.frame_mtp, bytes_of(&f))
    }

    // ========================================================================
    // Public Metadata & State Management API
    // ========================================================================

    pub fn cfg(&self) -> &NemoChonkConfig { &self.cfg }
    pub fn device_name(&self) -> String { self.gpu.device_name() }
    pub fn weights_bytes(&self) -> u64 { self.weights.total_bytes }
    pub fn has_draft(&self) -> bool { self.weights.mtp.is_some() }
    pub fn kv_fp8(&self) -> bool { self.kv_fp8 }
    pub fn chunk_size(&self) -> usize { self.chunk_size }
    pub fn num_slots(&self) -> usize { 1 }
    pub fn slot_ctx_cap(&self) -> usize { self.max_ctx }
    pub fn trained_ctx_len(&self) -> usize { self.cfg.max_position_embeddings }
    pub fn last_prefix_hit(&self) -> usize { self.last_hit }
    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        if self.active_tokens.len() == self.pos
            && self.pos > 0
            && self.pos <= prompt.len()
            && self.active_tokens[..] == prompt[..self.pos]
            && self.prefix_ring.dsa_lineage.len() >= self.pos
            && self.prefix_ring.dsa_lineage[..self.pos] == prompt[..self.pos]
        {
            self.pos
        } else if let Some(slot_idx) = self.prefix_ring.peek_best_match(prompt) {
            self.prefix_ring.slots[slot_idx].tokens.len()
        } else {
            0
        }
    }
    pub fn last_prefix_report(&self, prompt_tokens: usize) -> prefix_cache::PrefixReport {
        let restored = self.last_hit.min(prompt_tokens);
        let reason = if prompt_tokens > 0 && restored == prompt_tokens {
            prefix_cache::MissReason::ExactHit
        } else if restored > 0 {
            prefix_cache::MissReason::PrefixHit
        } else if self.prefix_ring.slots.iter().all(|s| s.tokens.is_empty()) {
            prefix_cache::MissReason::ColdEmpty
        } else {
            prefix_cache::MissReason::DivergedEarly
        };
        prefix_cache::PrefixReport {
            prompt_tokens,
            restored_tokens: restored,
            best_lcp_tokens: restored,
            reason,
            ..Default::default()
        }
    }
    pub fn last_spec_stats(&self) -> NemoSpecStats { self.last_stats }
    pub fn set_mtp_depth(&mut self, depth: Option<usize>) {
        self.adaptive_mtp = depth.is_none();
        self.fixed_mtp_depth = depth.map(|d| d.min(self.cfg.mtp_depth));
    }
    pub fn backend_summary(&self) -> String {
        let rt = if self.gpu.has_metal4() { "metal4" } else { "metal3" };
        let spec = if self.has_draft() { "mtp-d3" } else { "plain" };
        let kv = if self.kv_fp8 { "fp8_ds_mla" } else { "bf16" };
        let wt = if self.weights.is_gguf {
            if let Some(st) = self.moe_stream_stats() {
                return format!(
                    "{rt} nemochonk ({}) {spec}+moe-stream({}/{} slots), kv={kv}, w=gguf-qsc",
                    self.gpu.device_name(),
                    st.resident_slots,
                    st.total_slots
                );
            }
            "gguf-qsc"
        } else if self.fp8_weights {
            "mxfp4+mxfp8"
        } else {
            "mxfp4+bf16"
        };
        format!("{rt} nemochonk ({}) {spec}, kv={kv}, w={wt}", self.gpu.device_name())
    }

    pub fn moe_stream_stats(&self) -> Option<MoeStreamStats> {
        self.weights.moe_streamer.as_ref().map(|ms| ms.stats())
    }

    pub fn flush_moe_profile(&mut self) -> Result<bool> {
        match self.weights.moe_streamer.as_mut() {
            Some(ms) => ms.flush_profile(),
            None => Ok(false),
        }
    }

    fn write_tokens(&self, toks_i32: &[i32]) -> Result<()> {
        self.gpu.write_buf(&self.ws.tok_ids, bytemuck::cast_slice(toks_i32))?;
        if let Some(ref he) = self.weights.host_emb {
            let n = toks_i32.len();
            let dim = he.dim;
            let raw = he.table.as_bytes();
            let mut out_bf16 = vec![0u16; n * dim];
            if n >= 8 {
                let n_th = std::thread::available_parallelism()
                    .map_or(4, |p| p.get())
                    .min(n)
                    .min(8);
                let per = n.div_ceil(n_th);
                std::thread::scope(|sc| {
                    let mut rest = out_bf16.as_mut_slice();
                    for ti in 0..n_th {
                        let r0 = ti * per;
                        if r0 >= n {
                            break;
                        }
                        let r1 = (r0 + per).min(n);
                        let (chunk_out, tail) = rest.split_at_mut((r1 - r0) * dim);
                        rest = tail;
                        let sub_toks = &toks_i32[r0..r1];
                        sc.spawn(move || {
                            let mut f32_row = vec![0.0f32; dim];
                            for (i, &t_raw) in sub_toks.iter().enumerate() {
                                let tid = if t_raw >= 0 && (t_raw as usize) < he.vocab_size {
                                    t_raw as usize
                                } else {
                                    0
                                };
                                let src = &raw[tid * he.row_bytes..(tid + 1) * he.row_bytes];
                                quant::dequant_row(he.canon, src, &mut f32_row);
                                let dst = &mut chunk_out[i * dim..(i + 1) * dim];
                                for c in 0..dim {
                                    dst[c] = bf16::from_f32(f32_row[c]).to_bits();
                                }
                            }
                        });
                    }
                });
            } else {
                let mut f32_row = vec![0.0f32; dim];
                for (i, &t_raw) in toks_i32.iter().enumerate() {
                    let tid = if t_raw >= 0 && (t_raw as usize) < he.vocab_size {
                        t_raw as usize
                    } else {
                        0
                    };
                    let src = &raw[tid * he.row_bytes..(tid + 1) * he.row_bytes];
                    quant::dequant_row(he.canon, src, &mut f32_row);
                    let dst = &mut out_bf16[i * dim..(i + 1) * dim];
                    for c in 0..dim {
                        dst[c] = bf16::from_f32(f32_row[c]).to_bits();
                    }
                }
            }
            self.gpu.write_buf(&self.ws.host_emb_bf16, bytemuck::cast_slice(&out_bf16))?;
        }
        Ok(())
    }

    pub fn clear_prefix_cache(&mut self) {
        self.prefix_ring.clear();
        self.suffix.clear();
        self.active_tokens.clear();
        self.pos = 0;
        self.mtp_pos = 0;
        self.last_hit = 0;
    }

    pub fn reset(&mut self) -> Result<()> {
        let mut items = Vec::with_capacity(self.gdp_slots.len() * 2);
        for g in &self.gdp_slots {
            items.push(Item::Fill(&g.state, 0, g.state_len, 0, false));
            items.push(Item::Fill(&g.conv_state, 0, g.conv_len, 0, false));
        }
        if !items.is_empty() {
            self.gpu.run_items(&items, 1)?;
        }
        self.pos = 0;
        self.mtp_pos = 0;
        self.active_tokens.clear();
        self.last_hit = 0;
        self.suffix.clear();
        self.prefix_ring.dsa_lineage.clear();
        Ok(())
    }

    pub fn reset_seq_slot(&mut self, _slot: usize) -> Result<()> {
        self.reset()
    }

    fn save_prefix_slot(&mut self, tokens: &[u32], mtp_ready_pos: usize, pinned: bool) -> Result<()> {
        let Some(idx) = self.prefix_ring.pick_victim(tokens) else {
            return Ok(());
        };
        let mut items = Vec::with_capacity(self.gdp_slots.len() * 2 + 1);
        let slot = &self.prefix_ring.slots[idx];
        for (i, g) in self.gdp_slots.iter().enumerate() {
            items.push(Item::Copy(&g.state, 0, &slot.gdp_states[i], 0, g.state_len));
            items.push(Item::Copy(&g.conv_state, 0, &slot.gdp_convs[i], 0, g.conv_len));
        }
        let dim_bytes = (self.cfg.dim * 2) as u64;
        items.push(Item::Copy(&self.ws.normed_out, 0, &slot.last_normed_h, 0, dim_bytes));
        self.gpu.run_items(&items, 1)?;
        self.prefix_ring.clock += 1;
        let stamp = self.prefix_ring.clock;
        let slot = &mut self.prefix_ring.slots[idx];
        slot.tokens.clear();
        slot.tokens.extend_from_slice(tokens);
        slot.mtp_ready_pos = mtp_ready_pos;
        slot.pinned = pinned;
        slot.stamp = stamp;
        Ok(())
    }

    fn save_prefix_slot_at_spec_ckpt(&mut self, len: usize, ckpt_idx: usize, n_adv: usize) -> Result<()> {
        let tokens = self.active_tokens[..len].to_vec();
        let Some(idx) = self.prefix_ring.pick_victim(&tokens) else {
            return Ok(());
        };
        let mut items = Vec::with_capacity(self.gdp_slots.len() * 2 + 1);
        let slot = &self.prefix_ring.slots[idx];
        for (i, g) in self.gdp_slots.iter().enumerate() {
            if ckpt_idx + 1 < n_adv {
                items.push(Item::Copy(&g.state_ckpts, ckpt_idx as u64 * g.state_len, &slot.gdp_states[i], 0, g.state_len));
                items.push(Item::Copy(&g.conv_ckpts, ckpt_idx as u64 * g.conv_len, &slot.gdp_convs[i], 0, g.conv_len));
            } else {
                items.push(Item::Copy(&g.state, 0, &slot.gdp_states[i], 0, g.state_len));
                items.push(Item::Copy(&g.conv_state, 0, &slot.gdp_convs[i], 0, g.conv_len));
            }
        }
        let dim_bytes = (self.cfg.dim * 2) as u64;
        items.push(Item::Copy(&self.ws.normed_out, ckpt_idx as u64 * dim_bytes, &slot.last_normed_h, 0, dim_bytes));
        self.gpu.run_items(&items, 1)?;
        self.prefix_ring.clock += 1;
        let stamp = self.prefix_ring.clock;
        let slot = &mut self.prefix_ring.slots[idx];
        slot.tokens = tokens;
        slot.mtp_ready_pos = len.saturating_sub(1);
        slot.pinned = false;
        slot.stamp = stamp;
        Ok(())
    }

    fn restore_prefix_slot(&mut self, idx: usize) -> Result<()> {
        let slot = &self.prefix_ring.slots[idx];
        let mut items = Vec::with_capacity(self.gdp_slots.len() * 2 + 1);
        for (i, g) in self.gdp_slots.iter().enumerate() {
            items.push(Item::Copy(&slot.gdp_states[i], 0, &g.state, 0, g.state_len));
            items.push(Item::Copy(&slot.gdp_convs[i], 0, &g.conv_state, 0, g.conv_len));
        }
        let dim_bytes = (self.cfg.dim * 2) as u64;
        items.push(Item::Copy(&slot.last_normed_h, 0, &self.ws.normed_out, 0, dim_bytes));
        items.push(Item::Copy(&slot.last_normed_h, 0, &self.ws.mtp_prev_h, 0, dim_bytes));
        self.gpu.run_items(&items, 1)?;
        self.pos = slot.tokens.len();
        self.mtp_pos = slot.mtp_ready_pos;
        self.active_tokens.clear();
        self.active_tokens.extend_from_slice(&slot.tokens);
        Ok(())
    }

    fn rollback_gdp_to_ckpt(&self, ckpt_idx: usize) -> Result<()> {
        let mut items = Vec::with_capacity(self.gdp_slots.len() * 2);
        for g in &self.gdp_slots {
            items.push(Item::Copy(&g.state_ckpts, ckpt_idx as u64 * g.state_len, &g.state, 0, g.state_len));
            items.push(Item::Copy(&g.conv_ckpts, ckpt_idx as u64 * g.conv_len, &g.conv_state, 0, g.conv_len));
        }
        if !items.is_empty() {
            self.gpu.run_items(&items, 1)?;
        }
        Ok(())
    }

    fn read_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        let off = (row * self.cfg.vocab_size * 4) as u64;
        self.gpu.read_buf_at(&self.ws.logits_f32, off, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn run_trunk_forward(
        &mut self,
        m: usize,
        base_pos: usize,
        with_lm_head: bool,
        with_argmax: bool,
        save_ckpts: bool,
    ) -> Result<()> {
        ensure!(base_pos + m <= self.max_ctx, "trunk forward {base_pos}+{m} exceeds max_ctx {}", self.max_ctx);
        debug_assert!(!with_lm_head || m <= MAX_SPEC_W);
        let num_splits = if m <= MAX_SPEC_W && base_pos >= 512 && self.max_splits > 1 { self.max_splits } else { 1 };
        self.write_frame(base_pos, m, 0, save_ckpts, num_splits)?;
        if self.weights.moe_streamer.is_some() {
            return self.run_trunk_forward_streaming(m, base_pos, num_splits, with_lm_head, with_argmax);
        }
        if self.use_recorded && with_lm_head && !self.profile {
            if let Some(rec) = &self.recorded {
                if m == 1 && with_argmax {
                    let cmd = if num_splits > 1 { &rec.step_m1_long } else { &rec.step_m1_short };
                    self.gpu.submit_recorded(cmd)?;
                    return Ok(());
                } else if (2..=MAX_SPEC_W).contains(&m) && save_ckpts {
                    let cmd = if num_splits > 1 { &rec.verify_long[m - 2] } else { &rec.verify_short[m - 2] };
                    self.gpu.submit_recorded(cmd)?;
                    return Ok(());
                }
            }
        }
        if self.profile {
            return self.run_trunk_profiled(m, num_splits, with_lm_head, with_argmax);
        }
        let mut ops = Vec::with_capacity(self.blocks.len() * 18 + 12);
        let eff_kv = if m > MAX_SPEC_W { (base_pos + m).min(self.max_ctx) } else { self.max_ctx };
        self.collect_trunk_ops(m, num_splits, with_lm_head, with_argmax, save_ckpts, eff_kv, &mut ops);
        let items = staged_to_items(&ops);
        self.gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Overlapped Shortcut-MoE NVMe streaming forward pass:
    /// - Exploits Mistral 5 Nano's `Shortcut-MoE` (`x_shortcut` comes directly from pre-mixer streams!)
    ///   to compute the 100% exact top-10 routed experts at the start of each MoE block and overlap
    ///   `[Ready Cache-Hit Experts + Entire GDP/DSA Mixer + Shared Expert]` on the GPU in parallel with
    ///   NVMe `F_NOCACHE` / `MTLIOCommandQueue` DMA of any missed experts!
    fn run_trunk_forward_streaming(
        &mut self,
        m: usize,
        base_pos: usize,
        num_splits: usize,
        with_lm_head: bool,
        with_argmax: bool,
    ) -> Result<()> {
        let topk = self.cfg.dsa_topk.min(self.max_ctx);
        let eff_kv = if m > MAX_SPEC_W { (base_pos + m).min(self.max_ctx) } else { self.max_ctx };
        let gdp_conv_dim = self.cfg.gdp_conv_dim();
        let h_gdp = self.cfg.gdp_v_heads;
        let k_exp = self.cfg.moe_top_k;
        let hid = self.cfg.moe_expert_hidden_dim;
        let lat = self.cfg.moe_latent_dim;
        let sh_hid = hid * self.cfg.moe_num_shared_experts;

        let gpu = &self.gpu;
        let ws = &self.ws;
        let cfg = &self.cfg;
        let blocks = &self.blocks;
        let i_top_ids = self.i_moe_top_ids;
        let i_top_wts = self.i_moe_top_wts;
        let i_dedup = self.i_moe_dedup;
        let NemoChonkWeightsMetal {
            ref mut moe_streamer,
            ref qsc_keep,
            ..
        } = self.weights;
        let ms = moe_streamer.as_mut().expect("moe_streamer checked Some");
        let keep_for_ms: &[Buf] = qsc_keep;

        // Fast pre-recorded Metal 4 bridge graph for `M = 1` decode!
        if m == 1 && with_lm_head && !self.profile {
            if let Some(ref srec) = self.stream_recorded {
                let rec = if num_splits > 1 { &srec.long } else { &srec.short };
                gpu.submit_recorded(&rec.prolog_to_moe0)?;
                for ord in 0..rec.n_moe {
                    let plan = ms.prepare_decode_m1_pipelined(gpu, keep_for_ms, ord, i_top_ids, i_top_wts, k_exp)?;
                    match plan {
                        DecodeM1Plan::AllHit { .. } => {
                            if ord + 1 < rec.n_moe {
                                gpu.submit_recorded(&rec.bridge_allhit[ord])?;
                            } else {
                                gpu.submit_recorded(if with_argmax {
                                    &rec.tail_allhit_argmax
                                } else {
                                    &rec.tail_allhit_noargmax
                                })?;
                            }
                        }
                        DecodeM1Plan::SplitHitMiss {
                            class_idx,
                            has_any_hit,
                            miss_ids,
                            pending_slots,
                            ..
                        } => {
                            let mut saved_hit_words = [0u32; 16];
                            let n_w = miss_ids.len();
                            gpu.read_buf_at(&ws.moe_top_ids, 0, bytemuck::cast_slice_mut(&mut saved_hit_words[..n_w]))?;
                            let tk_c = gpu.submit_recorded_async(if has_any_hit {
                                &rec.phase_c_hit[ord]
                            } else {
                                &rec.phase_c_nohit[ord]
                            })?;
                            let _ = gpu.wait_cmd(tk_c)?;
                            let all_ready = ms.wait_slots_gate_up_ready(class_idx, &pending_slots)?;
                            gpu.write_buf_at(&ws.moe_top_ids, 0, bytemuck::cast_slice(&miss_ids))?;
                            let tk_up = gpu.submit_recorded_async(&rec.miss_up_relu[ord])?;
                            if !all_ready {
                                ms.wait_slots_all_ready(class_idx, &pending_slots)?;
                            }
                            let _ = gpu.wait_cmd(tk_up)?;
                            for j in 0..n_w {
                                if saved_hit_words[j] == 0xFFFF_FFFF {
                                    saved_hit_words[j] = miss_ids[j];
                                }
                            }
                            gpu.write_buf_at(&ws.moe_top_ids, 0, bytemuck::cast_slice(&saved_hit_words[..n_w]))?;
                            if ord + 1 < rec.n_moe {
                                gpu.submit_recorded(&rec.bridge_post_miss[ord])?;
                            } else {
                                gpu.submit_recorded(if with_argmax {
                                    &rec.tail_post_miss_argmax
                                } else {
                                    &rec.tail_post_miss_noargmax
                                })?;
                            }
                        }
                    }
                }
                return Ok(());
            }
        }

        let mut ops: Vec<StagedOp<'_>> = Vec::with_capacity(64);
        push_mixer_body_fn(
            m,
            gdp_conv_dim,
            h_gdp,
            eff_kv,
            topk,
            num_splits,
            &mut ops,
            blocks,
            cfg,
            gpu,
            ws,
            ms,
            keep_for_ms,
            i_top_ids,
            i_top_wts,
            i_dedup,
            lat,
            hid,
            sh_hid,
            k_exp,
            &self.embed_pipe,
            &self.embed_pc,
        )?;

        push_d1(&mut ops, &self.final_read_pipe, &self.final_read_pc, m as u32);
        if with_lm_head {
            push_lin(&self.lm_head_pipe, m, &mut ops);
            if with_argmax {
                let rows = m.min(MAX_SPEC_W);
                for r in 0..rows {
                    push_d1(&mut ops, &self.argmax1_pipe, &self.argmax1_row_pcs[r], ARGMAX_PARTS as u32);
                    push_d1(&mut ops, &self.argmax2_pipe, &self.argmax2_row_pcs[r], 1);
                }
            }
        }
        gpu.run_items(&staged_to_items(&ops), 1)?;
        Ok(())
    }

    fn run_trunk_profiled(
        &self,
        m: usize,
        num_splits: usize,
        with_lm_head: bool,
        with_argmax: bool,
    ) -> Result<()> {
        let mut ops = Vec::with_capacity(self.blocks.len() * 18 + 12);
        self.collect_trunk_ops(m, num_splits, with_lm_head, with_argmax, false, self.max_ctx, &mut ops);
        let t0 = Instant::now();
        self.gpu.run_items(&staged_to_items(&ops), 1)?;
        let tot = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("[PROFILE m={m} spl={num_splits}] tot={tot:.2}ms ({} dispatches)", ops.len());
        Ok(())
    }

    fn run_mtp_forward(&self, m: usize, base_pos: usize, tok_slot: usize, with_argmax: bool) -> Result<()> {
        ensure!(base_pos + m <= self.max_ctx, "mtp forward {base_pos}+{m} exceeds max_ctx {}", self.max_ctx);
        let num_splits = if m <= MAX_SPEC_W && base_pos >= 512 && self.max_splits > 1 { self.max_splits } else { 1 };
        self.write_frame_mtp(base_pos, m, tok_slot, num_splits)?;
        if self.use_recorded && m == 1 && with_argmax && tok_slot == 0 {
            if let Some(rec) = &self.recorded {
                let cmd = if num_splits > 1 { rec.mtp_d1_long.as_ref() } else { rec.mtp_d1_short.as_ref() };
                if let Some(c) = cmd {
                    self.gpu.submit_recorded(c)?;
                    return Ok(());
                }
            }
        }
        let mut ops = Vec::with_capacity(48);
        self.collect_mtp_ops(m, num_splits, with_argmax, &mut ops);
        self.gpu.run_items(&staged_to_items(&ops), 1)?;
        Ok(())
    }

    fn run_lm_head_single(&self, row_in_normed: usize) -> Result<Vec<f32>> {
        let dim_bytes = (self.cfg.dim * 2) as u64;
        if row_in_normed > 0 {
            self.gpu.run_items(
                &[Item::Copy(&self.ws.normed_out, row_in_normed as u64 * dim_bytes, &self.ws.normed_out, 0, dim_bytes)],
                1,
            )?;
        }
        self.write_frame(self.pos, 1, 0, false, 1)?;
        let mut ops = Vec::with_capacity(4);
        push_lin(&self.lm_head_pipe, 1, &mut ops);
        self.gpu.run_items(&staged_to_items(&ops), 1)?;
        self.read_logits_row(0)
    }

    fn sample_from_logits(
        &self,
        logits: &[f32],
        pos: usize,
        sample_cfg: Option<(&NemoSampleCfg, u64)>,
        seen: &[u32],
    ) -> u32 {
        self.sample_from_logits_with_presence(logits, pos, sample_cfg, seen, &sample::PresencePenalty::default())
    }

    fn sample_from_logits_with_presence(
        &self,
        logits: &[f32],
        pos: usize,
        sample_cfg: Option<(&NemoSampleCfg, u64)>,
        seen: &[u32],
        presence: &sample::PresencePenalty,
    ) -> u32 {
        match sample_cfg {
            None => greedy_argmax(logits),
            Some((cfg, _seed)) if cfg.temp <= 0.0 && cfg.presence_penalty == 0.0 => greedy_argmax(logits),
            Some((cfg, seed)) => {
                let s_seed = seed.wrapping_add((pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = sample::Rng::new(s_seed);
                let sc = sample::SampleCfg {
                    temp: cfg.temp,
                    top_k: cfg.top_k as u32,
                    top_p: cfg.top_p,
                    min_p: cfg.min_p,
                    presence_penalty: cfg.presence_penalty,
                };
                if cfg.rep_penalty > 1.0 && !seen.is_empty() {
                    let mut buf = logits.to_vec();
                    let inv = 1.0 / cfg.rep_penalty;
                    for &t in seen {
                        if let Some(v) = buf.get_mut(t as usize) {
                            if *v > 0.0 { *v *= inv; } else { *v *= cfg.rep_penalty; }
                        }
                    }
                    sample::sample_penalized(&buf, &sc, &mut rng, presence)
                } else {
                    sample::sample_penalized(logits, &sc, &mut rng, presence)
                }
            }
        }
    }

    fn prefill_internal(&mut self, prompt: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() <= self.max_ctx, "prompt len {} exceeds max_ctx {}", prompt.len(), self.max_ctx);

        let hit_len = if self.active_tokens.len() == self.pos
            && self.pos > 0
            && self.pos <= prompt.len()
            && self.active_tokens[..] == prompt[..self.pos]
            && self.prefix_ring.dsa_lineage.len() >= self.pos
            && self.prefix_ring.dsa_lineage[..self.pos] == prompt[..self.pos]
        {
            self.pos
        } else if let Some(slot_idx) = self.prefix_ring.best_match(prompt) {
            self.restore_prefix_slot(slot_idx)?;
            self.pos
        } else {
            self.reset()?;
            0
        };
        self.last_hit = hit_len;

        if hit_len == prompt.len() {
            let logits = if want_logits {
                Some(self.run_lm_head_single(0)?)
            } else {
                None
            };
            return Ok(logits);
        }

        let rem = &prompt[hit_len..];
        let pre_think_split = if rem.len() > 2 && rem.ends_with(&[34, 35]) {
            Some(rem.len() - 2)
        } else {
            None
        };
        self.prefix_ring.will_overwrite_from(hit_len, rem);
        let dim_bytes = (self.cfg.dim * 2) as u64;
        let mut cursor = 0usize;
        while cursor < rem.len() {
            let mut n = (rem.len() - cursor).min(self.chunk_size);
            if let Some(split_at) = pre_think_split {
                if cursor < split_at && cursor + n > split_at {
                    n = split_at - cursor;
                }
            }
            let is_last = cursor + n == rem.len();
            let toks_i32: Vec<i32> = rem[cursor..cursor + n].iter().map(|&t| t as i32).collect();

            // Bridge MTP KV across chunk boundaries using `mtp_prev_h` (`h(pos - 1)`).
            if self.mtp.is_some() && self.pos > 0 && self.mtp_pos + 1 == self.pos {
                self.write_tokens(&toks_i32[..1])?;
                self.gpu.run_items(
                    &[Item::Copy(&self.ws.mtp_prev_h, 0, &self.ws.normed_out, 0, dim_bytes)],
                    1,
                )?;
                self.run_mtp_forward(1, self.pos - 1, 0, false)?;
                self.mtp_pos = self.pos;
            }

            self.write_tokens(&toks_i32)?;
            self.run_trunk_forward(n, self.pos, false, false, false)?;

            // Teacher-force MTP KV for positions `[pos .. pos + n - 1)`.
            if self.mtp.is_some() && n >= 2 {
                self.run_mtp_forward(n - 1, self.pos, 1, false)?;
                self.mtp_pos = self.pos + n - 1;
            }
            // Carry last token's trunk hidden state for next chunk / MTP depth-1 draft.
            self.gpu.run_items(
                &[Item::Copy(&self.ws.normed_out, (n - 1) as u64 * dim_bytes, &self.ws.mtp_prev_h, 0, dim_bytes)],
                1,
            )?;

            self.pos += n;
            self.active_tokens.extend_from_slice(&rem[cursor..cursor + n]);

            if pre_think_split == Some(cursor + n) {
                if n > 1 {
                    self.gpu.run_items(
                        &[Item::Copy(&self.ws.normed_out, (n - 1) as u64 * dim_bytes, &self.ws.normed_out, 0, dim_bytes)],
                        1,
                    )?;
                }
                self.save_prefix_slot(&self.active_tokens.clone(), self.mtp_pos, false)?;
            }

            if is_last {
                if n > 1 {
                    self.gpu.run_items(
                        &[Item::Copy(&self.ws.normed_out, (n - 1) as u64 * dim_bytes, &self.ws.normed_out, 0, dim_bytes)],
                        1,
                    )?;
                }
                if want_logits {
                    let logits = self.run_lm_head_single(0)?;
                    self.save_prefix_slot(&self.active_tokens.clone(), self.mtp_pos, false)?;
                    return Ok(Some(logits));
                }
            }
            cursor += n;
        }
        Ok(None)
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        ensure!(
            prefix.len() <= self.max_ctx,
            "prefix length {} exceeds max_ctx {}",
            prefix.len(),
            self.max_ctx
        );
        self.prefix_ring.unpin_all();
        self.prefill_internal(prefix, false)?;
        // Invariant: `prefill_internal` leaves the final trunk hidden state in row 0.
        self.save_prefix_slot(prefix, self.mtp_pos, true)?;
        Ok(prefix.len())
    }

    pub fn eval_logits(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.prefill_internal(prompt, true)?
            .ok_or_else(|| anyhow::anyhow!("eval_logits returned no logits"))
    }

    /// Evaluates next-token logits for a batch of prompts independently (AGENTS.md §5 invariants).
    pub fn eval_logits_batch(&mut self, prompts: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            out.push(self.eval_logits(p)?);
        }
        Ok(out)
    }

    fn draft_mtp_tokens(&mut self, cur_tok: u32, depth: usize) -> Result<Vec<u32>> {
        if self.mtp.is_none() || depth == 0 || self.pos == 0 {
            return Ok(Vec::new());
        }
        let dim_bytes = (self.cfg.dim * 2) as u64;
        // Depth-1: run MTP on `(cur_tok, mtp_prev_h)` at `self.pos - 1`.
        let tid = [cur_tok as i32];
        self.write_tokens(&tid)?;
        self.gpu.run_items(
            &[Item::Copy(&self.ws.mtp_prev_h, 0, &self.ws.normed_out, 0, dim_bytes)],
            1,
        )?;
        self.run_mtp_forward(1, self.pos - 1, 0, true)?;
        let mut drafts = Vec::with_capacity(depth);
        let mut tok = 0u32;
        self.gpu.read_buf_at(&self.ws.out_toks, 0, bytemuck::bytes_of_mut(&mut tok))?;
        drafts.push(tok);
        self.mtp_pos = self.pos;

        for d in 1..depth {
            let tid = [tok as i32];
            self.write_tokens(&tid)?;
            self.gpu.run_items(
                &[Item::Copy(&self.ws.mtp_step_h, 0, &self.ws.normed_out, 0, dim_bytes)],
                1,
            )?;
            self.run_mtp_forward(1, self.pos - 1 + d, 0, true)?;
            self.gpu.read_buf_at(&self.ws.out_toks, 0, bytemuck::bytes_of_mut(&mut tok))?;
            drafts.push(tok);
        }
        // Restore trunk `normed_out[0]` from `mtp_prev_h`.
        self.gpu.run_items(
            &[Item::Copy(&self.ws.mtp_prev_h, 0, &self.ws.normed_out, 0, dim_bytes)],
            1,
        )?;
        Ok(drafts)
    }

    fn step_m1(
        &mut self,
        cur_tok: u32,
        sample_cfg: Option<(&NemoSampleCfg, u64)>,
        presence: &sample::PresencePenalty,
    ) -> Result<u32> {
        let dim_bytes = (self.cfg.dim * 2) as u64;
        let tid = [cur_tok as i32];
        self.write_tokens(&tid)?;
        if self.mtp.is_some() && self.pos > 0 && self.mtp_pos + 1 == self.pos {
            self.gpu.run_items(
                &[Item::Copy(&self.ws.mtp_prev_h, 0, &self.ws.normed_out, 0, dim_bytes)],
                1,
            )?;
            self.run_mtp_forward(1, self.pos - 1, 0, false)?;
            self.mtp_pos = self.pos;
        }
        let greedy = sample_cfg.is_none_or(|(s, _)| s.temp <= 0.0 && s.presence_penalty == 0.0);
        self.run_trunk_forward(1, self.pos, true, greedy, false)?;
        let next = if greedy {
            let mut tok = 0u32;
            self.gpu.read_buf_at(&self.ws.out_toks, 0, bytemuck::bytes_of_mut(&mut tok))?;
            tok
        } else {
            let logits = self.read_logits_row(0)?;
            let use_rep = sample_cfg.is_some_and(|(c, _)| c.rep_penalty > 1.0);
            if use_rep {
                let mut seen = Vec::with_capacity(self.active_tokens.len() + 1);
                seen.extend_from_slice(&self.active_tokens);
                seen.push(cur_tok);
                self.sample_from_logits_with_presence(&logits, self.pos + 1, sample_cfg, &seen, presence)
            } else {
                self.sample_from_logits_with_presence(&logits, self.pos + 1, sample_cfg, &[], presence)
            }
        };
        if self.mtp.is_some() {
            self.gpu.run_items(
                &[Item::Copy(&self.ws.normed_out, 0, &self.ws.mtp_prev_h, 0, dim_bytes)],
                1,
            )?;
        }
        self.pos += 1;
        Ok(next)
    }

    fn verify_spec_batch(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        used_mtp: bool,
        sample_cfg: Option<(&NemoSampleCfg, u64)>,
    ) -> Result<(Vec<u32>, usize)> {
        let dim_bytes = (self.cfg.dim * 2) as u64;
        let w = 1 + drafts.len();
        let start_pos = self.pos;
        let mut batch = [0i32; MAX_SPEC_W];
        batch[0] = cur_tok as i32;
        for (i, &d) in drafts.iter().enumerate() {
            batch[1 + i] = d as i32;
        }
        self.write_tokens(&batch[..w])?;
        if self.mtp.is_some() && !used_mtp && start_pos > 0 && self.mtp_pos + 1 == start_pos {
            self.gpu.run_items(
                &[Item::Copy(&self.ws.mtp_prev_h, 0, &self.ws.normed_out, 0, dim_bytes)],
                1,
            )?;
            self.run_mtp_forward(1, start_pos - 1, 0, false)?;
            self.mtp_pos = start_pos;
        }
        let greedy = sample_cfg.is_none_or(|(s, _)| s.temp <= 0.0);
        self.run_trunk_forward(w, start_pos, true, greedy, true)?;

        let mut committed = Vec::with_capacity(w);
        let mut n_acc = 0usize;
        if greedy {
            let mut gpu_toks = [0u32; MAX_SPEC_W];
            self.gpu.read_buf_at(&self.ws.out_toks, 0, bytemuck::cast_slice_mut(&mut gpu_toks[..w]))?;
            for i in 0..w {
                let target_tok = gpu_toks[i];
                committed.push(target_tok);
                if i < drafts.len() && target_tok == drafts[i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
        } else {
            let use_rep = sample_cfg.is_some_and(|(c, _)| c.rep_penalty > 1.0);
            let mut rolling_seen = if use_rep {
                let mut v = Vec::with_capacity(self.active_tokens.len() + w);
                v.extend_from_slice(&self.active_tokens);
                v.push(cur_tok);
                v
            } else {
                Vec::new()
            };
            for i in 0..w {
                let logits = self.read_logits_row(i)?;
                let seen_slice = if use_rep { &rolling_seen[..] } else { &[][..] };
                let target_tok = self.sample_from_logits(&logits, start_pos + 1 + i, sample_cfg, seen_slice);
                committed.push(target_tok);
                if i < drafts.len() && target_tok == drafts[i] {
                    if use_rep {
                        rolling_seen.push(target_tok);
                    }
                    n_acc += 1;
                } else {
                    break;
                }
            }
        }
        if let Some(ref mut ms) = self.weights.moe_streamer {
            ms.commit_verified_tokens(1 + n_acc);
        }
        if n_acc < drafts.len() {
            self.rollback_gdp_to_ckpt(n_acc)?;
        }
        // Teacher-force MTP KV for all accepted draft positions `[start_pos .. start_pos + n_acc)`
        // using the exact trunk hidden states still live in `ws.normed_out[0..n_acc]`!
        if self.mtp.is_some() && n_acc > 0 && self.mtp_pos == start_pos {
            self.run_mtp_forward(n_acc, start_pos, 1, false)?;
            self.mtp_pos = start_pos + n_acc;
        }
        // Keep `mtp_prev_h` holding the last verified token's hidden state.
        // Leave `ws.normed_out[0..=n_acc]` intact until caller finishes any
        // `save_prefix_slot_at_spec_ckpt` reads.
        if self.mtp.is_some() {
            self.gpu.run_items(
                &[Item::Copy(&self.ws.normed_out, n_acc as u64 * dim_bytes, &self.ws.mtp_prev_h, 0, dim_bytes)],
                1,
            )?;
        }
        self.pos = start_pos + 1 + n_acc;
        Ok((committed, n_acc))
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&NemoSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<NemoSpecStats> {
        self.chat_stream_with_prediction(prompt, max_new, sample, None, sink)
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&NemoSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<NemoSpecStats> {
        let mut stats = NemoSpecStats::default();
        if max_new == 0 {
            self.last_stats = stats;
            return Ok(stats);
        }

        let has_pp = sample.is_some_and(|(c, _)| c.presence_penalty != 0.0 && c.presence_penalty.is_finite());
        let mut presence = sample::PresencePenalty::new(
            sample.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size,
        );
        let t_pf = Instant::now();
        let logits0 = self.prefill_internal(prompt, true)?.unwrap();
        let tok0 = self.sample_from_logits_with_presence(&logits0, self.pos, sample, &self.active_tokens, &presence);
        presence.record(tok0);
        stats.prefill_secs = t_pf.elapsed().as_secs_f64();
        stats.cached_tokens = self.last_hit;

        let use_mtp = self.weights.mtp.is_some() && !has_pp;
        let has_pred = !has_pp && prediction_tokens.is_some_and(|p| !p.is_empty());
        let greedy = sample.is_none_or(|(c, _)| c.temp <= 0.0 && c.presence_penalty == 0.0);
        let allow_ctx_burst = greedy && std::env::var("LUNATIC_CTX_BURST").as_deref() == Ok("1");
        if has_pred || allow_ctx_burst {
            if let Some(pred) = prediction_tokens {
                self.suffix.ingest(pred);
            }
            self.suffix.ingest(prompt);
        }

        if !sink(tok0) || max_new <= 1 {
            self.last_stats = stats;
            return Ok(stats);
        }

        let mut emitted = 1usize;
        let mut cur_tok = tok0;
        let mut ctx_burst_cooldown = 0usize;
        let mut ema_acc: f32 = 0.5;
        let mut cur_mtp_depth: usize = self
            .fixed_mtp_depth
            .unwrap_or(if self.adaptive_mtp && self.cfg.moe_num_experts >= 128 { 1 } else { self.cfg.mtp_depth });
        let mut last_mtp_ok = use_mtp && self.pos > 0 && self.mtp_pos + 1 == self.pos;

        while emitted < max_new && self.pos < self.max_ctx {
            let mut max_draft = (max_new - emitted)
                .saturating_sub(1)
                .min((self.max_ctx - self.pos).saturating_sub(1))
                .min(MAX_SPEC_W - 1);
            if self.max_splits > 1 && self.pos < 512 && self.pos + 1 + max_draft > 512 {
                max_draft = (511 - self.pos).min(max_draft);
            }
            if max_draft > 0 && ((use_mtp && last_mtp_ok) || has_pred || allow_ctx_burst) {
                let t_d = Instant::now();
                let mut from_ctx_burst = false;
                let mut drafts = if has_pred {
                    self.suffix.propose(cur_tok, max_draft)
                } else if allow_ctx_burst && ctx_burst_cooldown == 0 {
                    let v = self.suffix.propose_5gram(cur_tok, max_draft);
                    from_ctx_burst = !v.is_empty();
                    v
                } else {
                    ctx_burst_cooldown = ctx_burst_cooldown.saturating_sub(1);
                    Vec::new()
                };
                let used_mtp = if drafts.is_empty() && use_mtp && last_mtp_ok {
                    let eff_d = max_draft.min(cur_mtp_depth);
                    drafts = self.draft_mtp_tokens(cur_tok, eff_d)?;
                    true
                } else {
                    false
                };
                stats.draft_secs += t_d.elapsed().as_secs_f64();

                if !drafts.is_empty() {
                    stats.drafted += drafts.len();
                    stats.rounds += 1;
                    let start_pos = self.pos;
                    let mut step_toks = Vec::with_capacity(1 + drafts.len());
                    step_toks.push(cur_tok);
                    step_toks.extend_from_slice(&drafts);
                    self.prefix_ring.will_overwrite_from(start_pos, &step_toks);

                    let t_v = Instant::now();
                    let (committed, n_acc) = self.verify_spec_batch(cur_tok, &drafts, used_mtp, sample)?;
                    stats.verify_secs += t_v.elapsed().as_secs_f64();
                    stats.accepted += n_acc;

                    let prev_active_len = self.active_tokens.len();
                    self.prefix_ring.dsa_lineage.truncate(start_pos);
                    self.prefix_ring.dsa_lineage.push(cur_tok);
                    self.prefix_ring.dsa_lineage.extend_from_slice(&committed[..n_acc]);
                    self.active_tokens.push(cur_tok);
                    self.active_tokens.extend_from_slice(&committed[..n_acc]);

                    let n_adv = 1 + n_acc;
                    for ck in 0..n_adv {
                        if self.active_tokens[prev_active_len + ck] == 35 {
                            self.save_prefix_slot_at_spec_ckpt(prev_active_len + ck + 1, ck, n_adv)?;
                        }
                    }
                    if n_acc > 0 {
                        let dim_bytes = (self.cfg.dim * 2) as u64;
                        self.gpu.run_items(
                            &[Item::Copy(&self.ws.normed_out, n_acc as u64 * dim_bytes, &self.ws.normed_out, 0, dim_bytes)],
                            1,
                        )?;
                    }

                    if from_ctx_burst && n_acc == 0 {
                        ctx_burst_cooldown = 6;
                    }
                    if used_mtp && self.adaptive_mtp && self.cfg.moe_num_experts >= 128 {
                        // On 512-expert MoEs, each extra draft token costs ~10.7-11.6 ms/rnd
                        // (draft pass + unique expert reads in verify), so only promote when
                        // acceptance clearly pays for the extra bandwidth.
                        ema_acc = 0.8 * ema_acc + 0.2 * (n_acc as f32);
                        if cur_mtp_depth == 1 && ema_acc >= 0.80 {
                            cur_mtp_depth = 2.min(self.cfg.mtp_depth);
                        } else if cur_mtp_depth == 2 && ema_acc >= 1.80 {
                            cur_mtp_depth = 3.min(self.cfg.mtp_depth);
                        } else if cur_mtp_depth == 3 && ema_acc < 1.60 {
                            cur_mtp_depth = 2;
                        } else if cur_mtp_depth == 2 && ema_acc < 0.70 {
                            cur_mtp_depth = 1;
                        }
                    }

                    if has_pred || allow_ctx_burst {
                        self.suffix.ingest(&[cur_tok]);
                        if n_acc > 0 {
                            self.suffix.ingest(&committed[..n_acc]);
                        }
                    }
                    last_mtp_ok = true;

                    let mut stop = false;
                    for &tok in &committed {
                        cur_tok = tok;
                        emitted += 1;
                        if !sink(tok) || emitted >= max_new {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                    continue;
                }
            }

            let start_pos = self.pos;
            self.prefix_ring.will_overwrite_from(start_pos, &[cur_tok]);
            let t_v = Instant::now();
            let next = self.step_m1(cur_tok, sample, &presence)?;
            presence.record(next);
            stats.verify_secs += t_v.elapsed().as_secs_f64();
            self.active_tokens.push(cur_tok);
            if cur_tok == 35 {
                let p_len = self.active_tokens.len();
                self.save_prefix_slot_at_spec_ckpt(p_len, 0, 1)?;
            }
            if has_pred || allow_ctx_burst {
                self.suffix.ingest(&[cur_tok]);
            }
            last_mtp_ok = true;
            cur_tok = next;
            emitted += 1;
            if !sink(next) {
                break;
            }
        }

        self.save_prefix_slot(&self.active_tokens.clone(), self.mtp_pos, false)?;
        self.last_stats = stats;
        Ok(stats)
    }

    pub fn seed_synthetic_active_context(&mut self, active_len: usize, seed_tok: u32) -> Result<Vec<u32>> {
        ensure!(active_len > 0 && active_len <= self.max_ctx, "active_len out of range");
        self.clear_prefix_cache();
        self.reset()?;
        self.write_frame(0, active_len, 0, false, 1)?;
        self.write_frame_mtp(0, active_len, 0, 1)?;
        let dim_bytes = (self.cfg.dim * 2) as u64;
        let mut items = Vec::with_capacity(self.blocks.len() + 3);
        items.push(Item::Fill(&self.ws.mtp_prev_h, 0, dim_bytes, 0, false));
        items.push(Item::Fill(&self.ws.normed_out, 0, dim_bytes, 0, false));
        for blk in &self.blocks {
            if let MixerPipes::Dsa(d) = &blk.mixer {
                items.push(Item::Dispatch(&d.seed_syn, &d.seed_syn_pc, active_len as u32));
            }
        }
        if let Some(mp) = &self.mtp {
            items.push(Item::Dispatch(&mp.dsa.seed_syn, &mp.dsa.seed_syn_pc, active_len as u32));
        }
        self.gpu.run_items(&items, 1)?;
        let toks = vec![seed_tok; active_len];
        self.pos = active_len;
        self.mtp_pos = active_len.saturating_sub(1);
        self.active_tokens = toks.clone();
        self.prefix_ring.dsa_lineage = toks.clone();
        Ok(toks)
    }
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[derive(Clone, Copy)]
enum StagedGrid {
    D1(u32),
    D2(u32, u32, bool),
    D3(u32, u32, u32, bool),
}

struct StagedOp<'a> {
    pipe: &'a Pipe,
    pc: [u8; 32],
    pc_len: u8,
    grid: StagedGrid,
}

#[inline]
fn make_staged<'a>(pipe: &'a Pipe, pc_slice: &[u8], grid: StagedGrid) -> StagedOp<'a> {
    let mut pc = [0u8; 32];
    let len = pc_slice.len().min(32);
    pc[..len].copy_from_slice(&pc_slice[..len]);
    StagedOp {
        pipe,
        pc,
        pc_len: len as u8,
        grid,
    }
}

#[inline]
fn push_d1<'a>(out: &mut Vec<StagedOp<'a>>, pipe: &'a Pipe, pc: &[u8], gx: u32) {
    out.push(make_staged(pipe, pc, StagedGrid::D1(gx)));
}

#[inline]
fn push_d2<'a>(out: &mut Vec<StagedOp<'a>>, pipe: &'a Pipe, pc: &[u8], gx: u32, gy: u32, bar: bool) {
    out.push(make_staged(pipe, pc, StagedGrid::D2(gx, gy, bar)));
}

#[inline]
fn push_d3<'a>(out: &mut Vec<StagedOp<'a>>, pipe: &'a Pipe, pc: &[u8], gx: u32, gy: u32, gz: u32, bar: bool) {
    out.push(make_staged(pipe, pc, StagedGrid::D3(gx, gy, gz, bar)));
}

fn staged_to_items<'a>(ops: &'a [StagedOp<'a>]) -> Vec<Item<'a>> {
    ops.iter()
        .map(|op| {
            let p = &op.pc[..op.pc_len as usize];
            match op.grid {
                StagedGrid::D1(gx) => Item::Dispatch(op.pipe, p, gx),
                StagedGrid::D2(gx, gy, bar) => Item::Dispatch2(op.pipe, p, gx, gy, bar),
                StagedGrid::D3(gx, gy, gz, bar) => Item::Dispatch3(op.pipe, p, gx, gy, gz, bar),
            }
        })
        .collect()
}

fn push_mixer_only<'a>(
    mixer: &'a MixerPipes,
    m: usize,
    gdp_conv_dim: usize,
    h_gdp: usize,
    eff_kv: usize,
    topk: usize,
    num_splits: usize,
    ops: &mut Vec<StagedOp<'a>>,
) {
    match mixer {
        MixerPipes::Gdp(g) => {
            push_lin(&g.w_proj, m, ops);
            push_d1(ops, &g.conv, &g.conv_pc, ceil_div(gdp_conv_dim, 256));
            push_d2(ops, &g.prep, &g.prep_pc, h_gdp as u32, m as u32, true);
            push_d2(ops, &g.recur, &g.recur_pc, h_gdp as u32, 8, true);
            push_d1(ops, &g.gated_norm, &g.gated_pc, m as u32);
            push_lin(&g.wo, m, ops);
        }
        MixerPipes::Dsa(d) => {
            push_dsa(d, eff_kv, topk, m, num_splits, ops);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_mixer_body_fn<'a>(
    m: usize,
    gdp_conv_dim: usize,
    h_gdp: usize,
    eff_kv: usize,
    topk: usize,
    num_splits: usize,
    ops: &mut Vec<StagedOp<'a>>,
    blocks: &'a [BlockPipes],
    cfg: &NemoChonkConfig,
    gpu: &Gpu,
    ws: &Workspace,
    ms: &mut crate::moe_stream::ModelMoeStreamer,
    keep_for_ms: &[Buf],
    i_top_ids: usize,
    i_top_wts: usize,
    i_dedup: usize,
    lat: usize,
    hid: usize,
    sh_hid: usize,
    k_exp: usize,
    embed_pipe: &'a Pipe,
    embed_pc: &'a [u8; 16],
) -> Result<()> {
    push_d1(ops, embed_pipe, embed_pc, m as u32);

    for blk in blocks {
        let (pre_pipe, pre_pc) = match &blk.mixer {
            MixerPipes::Gdp(g) => (&g.pre_read, &g.pre_pc),
            MixerPipes::Dsa(d) => (&d.pre_read, &d.pre_pc),
        };

        match &blk.ffn {
            FfnPipes::None => {
                push_d1(ops, pre_pipe, pre_pc, m as u32);
                push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
            }
            FfnPipes::Dense(df) => {
                push_d1(ops, pre_pipe, pre_pc, m as u32);
                push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                push_d1(ops, &df.pre_read, &df.pre_pc, m as u32);
                push_lin(&df.w1, m, ops);
                push_d1(ops, &df.relu2, &df.relu2_pc, ceil_div(m * cfg.hidden_dim, 256));
                push_lin(&df.w2, m, ops);
            }
            FfnPipes::MoE(mp) => {
                let MoERoutedPipes::Qsc {
                    moe_ord: Some(moe_ord),
                    ref prep_z_dec,
                    ref prep_z_dec_pc,
                    ref prep_z_pf,
                    ref prep_z_pf_pc,
                    ref dedup_m,
                    ref dedup_m_pc,
                    ref sort_tiles,
                    ref sort_tiles_pc,
                    ref up_m,
                    ref up_m_pc,
                    ref up_m_gx,
                    ref relu2_dec,
                    ref relu2_dec_pc,
                    ref down_m,
                    ref down_m_pc,
                    ref down_m_gx,
                    ref up_pf_pool,
                    ref up_pf_stage,
                    ref relu2_pf,
                    ref relu2_pf_pc,
                    ref down_pf_pool,
                    ref down_pf_stage,
                    ref reduce_dec,
                    ref reduce_dec_pc,
                    ref reduce_pf,
                    ref reduce_pf_pc,
                } = mp.routed
                else {
                    push_d1(ops, pre_pipe, pre_pc, m as u32);
                    push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                    push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                    push_moe(mp, cfg, m, ops);
                    continue;
                };

                if cfg.moe_shortcut && m <= MAX_SPEC_W {
                    push_d1(ops, pre_pipe, pre_pc, m as u32);
                    push_lin(&mp.gate_down, m, ops);
                    push_d1(ops, &mp.router, &mp.router_pc, m as u32);
                    push_d2(ops, prep_z_dec, prep_z_dec_pc, ceil_div(lat, 128), m as u32, true);
                    if m > 1 {
                        push_d1(ops, dedup_m, dedup_m_pc, 1);
                    }
                    gpu.run_items(&staged_to_items(ops), 1)?;
                    ops.clear();

                    let plan = if m == 1 {
                        ms.prepare_decode_m1_pipelined(gpu, keep_for_ms, moe_ord, i_top_ids, i_top_wts, k_exp)?
                    } else {
                        ms.prepare_verify_dedup_pipelined(gpu, keep_for_ms, moe_ord, i_dedup, i_top_ids, i_top_wts, m, k_exp)?
                    };
                    let gy = (m * k_exp) as u32;
                    let mi = m - 1;

                    match plan {
                        DecodeM1Plan::AllHit { .. } => {
                            push_d2(ops, &up_m[mi], &up_m_pc[mi], up_m_gx[mi], gy, true);
                            push_d2(ops, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
                            push_d2(ops, &down_m[mi], &down_m_pc[mi], down_m_gx[mi], gy, true);
                            push_d1(ops, reduce_dec, reduce_dec_pc, m as u32);
                            push_lin(&mp.routed_up, m, ops);
                            push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                            push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                            push_lin(&mp.shared_w1, m, ops);
                            push_d1(ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(m * sh_hid, 256));
                            push_lin(&mp.shared_w2, m, ops);
                        }
                        DecodeM1Plan::SplitHitMiss {
                            class_idx,
                            has_any_hit,
                            miss_ids,
                            pending_slots,
                            ..
                        } => {
                            let mut saved_hit_words = vec![0u32; miss_ids.len()];
                            let id_target = if m == 1 { &ws.moe_top_ids } else { &ws.moe_dedup };
                            gpu.read_buf_at(id_target, 0, bytemuck::cast_slice_mut(&mut saved_hit_words))?;

                            if has_any_hit {
                                push_d2(ops, &up_m[mi], &up_m_pc[mi], up_m_gx[mi], gy, true);
                            }
                            push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                            push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                            push_lin(&mp.shared_w1, m, ops);
                            push_d1(ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(m * sh_hid, 256));
                            push_lin(&mp.shared_w2, m, ops);
                            let phase_c_tk = gpu.run_items_async(&staged_to_items(ops))?;
                            ops.clear();

                            let _ = gpu.wait_cmd(phase_c_tk)?;
                            let all_ready = ms.wait_slots_gate_up_ready(class_idx, &pending_slots)?;

                            gpu.write_buf_at(id_target, 0, bytemuck::cast_slice(&miss_ids))?;
                            push_d2(ops, &up_m[mi], &up_m_pc[mi], up_m_gx[mi], gy, true);
                            push_d2(ops, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
                            let up_tk = gpu.run_items_async(&staged_to_items(ops))?;
                            ops.clear();
                            if !all_ready {
                                ms.wait_slots_all_ready(class_idx, &pending_slots)?;
                            }
                            let _ = gpu.wait_cmd(up_tk)?;

                            if m == 1 {
                                for j in 0..miss_ids.len() {
                                    if saved_hit_words[j] == 0xFFFF_FFFF {
                                        saved_hit_words[j] = miss_ids[j];
                                    }
                                }
                            } else {
                                let stride = 2 + m;
                                let n_u = saved_hit_words.first().copied().unwrap_or(0) as usize;
                                for u in 0..n_u {
                                    let idx = 1 + u * stride;
                                    if idx < saved_hit_words.len() && saved_hit_words[idx] == 0xFFFF_FFFF {
                                        saved_hit_words[idx] = miss_ids[idx];
                                    }
                                }
                            }
                            gpu.write_buf_at(id_target, 0, bytemuck::cast_slice(&saved_hit_words))?;
                            push_d2(ops, &down_m[mi], &down_m_pc[mi], down_m_gx[mi], gy, true);
                            push_d1(ops, reduce_dec, reduce_dec_pc, m as u32);
                            push_lin(&mp.routed_up, m, ops);
                        }
                    }
                } else if m <= MAX_SPEC_W {
                    push_d1(ops, pre_pipe, pre_pc, m as u32);
                    push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                    push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                    push_lin(&mp.gate_down, m, ops);
                    push_d1(ops, &mp.router, &mp.router_pc, m as u32);
                    push_d2(ops, prep_z_dec, prep_z_dec_pc, ceil_div(lat, 128), m as u32, true);
                    if m > 1 {
                        push_d1(ops, dedup_m, dedup_m_pc, 1);
                    }
                    gpu.run_items(&staged_to_items(ops), 1)?;
                    ops.clear();

                    if m == 1 {
                        ms.resolve_decode_m1(gpu, keep_for_ms, moe_ord, i_top_ids, i_top_wts, k_exp)?;
                    } else {
                        ms.resolve_verify_dedup(gpu, keep_for_ms, moe_ord, i_dedup, i_top_ids, i_top_wts, m, k_exp)?;
                    }
                    let gy = (m * k_exp) as u32;
                    let mi = m - 1;
                    push_d2(ops, &up_m[mi], &up_m_pc[mi], up_m_gx[mi], gy, true);
                    push_d2(ops, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
                    push_d2(ops, &down_m[mi], &down_m_pc[mi], down_m_gx[mi], gy, true);
                    push_d1(ops, reduce_dec, reduce_dec_pc, m as u32);
                    push_lin(&mp.routed_up, m, ops);
                    push_lin(&mp.shared_w1, m, ops);
                    push_d1(ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(m * sh_hid, 256));
                    push_lin(&mp.shared_w2, m, ops);
                } else {
                    push_d1(ops, pre_pipe, pre_pc, m as u32);
                    push_mixer_only(&blk.mixer, m, gdp_conv_dim, h_gdp, eff_kv, topk, num_splits, ops);
                    push_d1(ops, &mp.pre_read, &mp.pre_pc, m as u32);
                    push_lin(&mp.shared_w1, m, ops);
                    push_d1(ops, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(m * sh_hid, 256));
                    push_lin(&mp.shared_w2, m, ops);
                    push_lin(&mp.gate_down, m, ops);
                    push_d1(ops, &mp.router, &mp.router_pc, m as u32);
                    push_d2(ops, prep_z_pf, prep_z_pf_pc, ceil_div(lat, 128), m as u32, true);
                    push_d1(ops, sort_tiles, sort_tiles_pc, 1);
                    gpu.run_items(&staged_to_items(ops), 1)?;
                    ops.clear();

                    let pc_up = PcQ4MoeMm {
                        m: hid as u32,
                        k: lat as u32,
                        k_exp: k_exp as u32,
                    };
                    let pc_dn = PcQ4MoeMm {
                        m: lat as u32,
                        k: hid as u32,
                        k_exp: k_exp as u32,
                    };
                    let up_gx = ceil_div(hid, 128);
                    let dn_gx = ceil_div(lat, 128);
                    let _ = ms.run_prefill_layer_pipelined(
                        gpu,
                        keep_for_ms,
                        &ws.moe_ttab,
                        moe_ord,
                        m,
                        |g_dev, src, n_active_tiles| {
                            let (up_p, dn_p) = match src {
                                PrefillMoeSource::SlotPool => (up_pf_pool, down_pf_pool),
                                PrefillMoeSource::Stage(s) => (&up_pf_stage[s], &down_pf_stage[s]),
                            };
                            let gy = n_active_tiles.max(1);
                            let sub_items = [
                                Item::Dispatch3(up_p, bytemuck::bytes_of(&pc_up), up_gx, gy, 1, true),
                                Item::Dispatch2(relu2_pf, relu2_pf_pc, up_gx, gy, true),
                                Item::Dispatch3(dn_p, bytemuck::bytes_of(&pc_dn), dn_gx, gy, 1, true),
                            ];
                            g_dev.run_items_async(&sub_items)
                        },
                    )?;
                    push_d1(ops, reduce_pf, reduce_pf_pc, m as u32);
                    push_lin(&mp.routed_up, m, ops);
                }
            }
        }
    }
    Ok(())
}

pub fn estimate_gguf_non_weight_reserve(
    cfg: &NemoChonkConfig,
    max_ctx: usize,
    chunk_size: usize,
    kv_fp8: bool,
    is_streaming: bool,
) -> u64 {
    let eff_ctx = max_ctx.max(1).min(cfg.max_position_embeddings) as u64;
    let max_batch = (chunk_size.max(1).min(max_ctx.max(1)).min(1024).max(MAX_SPEC_W)) as u64;
    let trunk_fp8 = cfg.dsa_fp8_kv_cache && kv_fp8;
    let kv_row = if trunk_fp8 { (2 * cfg.head_dim + 16) as u64 } else { (2 * cfg.head_dim * 2) as u64 };
    let idx_row = (cfg.dsa_head_dim + 4) as u64;
    let kv_bytes = (cfg.num_dsa_blocks() as u64) * eff_ctx * (kv_row + idx_row);
    let gdp_one = (cfg.gdp_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4
        + cfg.gdp_conv_dim() * (cfg.gdp_conv_kernel - 1) * 2) as u64;
    let n_ring = if cfg.blocks.len() <= 8 || is_streaming { 4u64 } else { 16u64 };
    let state_bytes = (cfg.num_gdp_blocks() as u64) * gdp_one * ((MAX_SPEC_W as u64) + n_ring);
    let ws_est = max_batch * 384_000 + (eff_ctx * 256) + (cfg.vocab_size as u64 * 16) + (128u64 << 20);
    kv_bytes.saturating_add(state_bytes).saturating_add(ws_est)
}

#[inline]
fn push_lin<'a>(lp: &'a LinearPipes, m: usize, out: &mut Vec<StagedOp<'a>>) {
    match lp {
        LinearPipes::Native {
            gemv,
            gemm,
            out_dim,
            is_mxfp8,
            pc,
        } => {
            if m <= 4 {
                push_d1(out, gemv, pc, ceil_div(*out_dim, 8));
            } else if *is_mxfp8 {
                push_d2(out, gemm, pc, ceil_div(*out_dim, 64), ceil_div(m, 64), true);
            } else {
                push_d2(out, gemm, pc, ceil_div(*out_dim, 32), ceil_div(m, 32), true);
            }
        }
        LinearPipes::Qsc {
            prep_dec,
            prep_dec_pc,
            prep_pf,
            prep_pf_pc,
            in_dim,
            parts,
        } => {
            if m <= MAX_SPEC_W {
                push_d2(out, prep_dec, prep_dec_pc, ceil_div(*in_dim, 128), m as u32, true);
                let idx = (m - 1).min(MAX_SPEC_W - 1);
                for part in parts {
                    let step = &part.decode_m[idx];
                    if step.is_mm_3d {
                        push_d3(out, &step.pipe, &step.pc, step.gx, 1, 1, true);
                    } else {
                        push_d1(out, &step.pipe, &step.pc, step.gx);
                    }
                    if let Some((ref cp, ref cpc, cgx)) = part.cast_bf16 {
                        push_d2(out, cp, cpc, cgx, m as u32, true);
                    }
                }
            } else {
                push_d2(out, prep_pf, prep_pf_pc, ceil_div(*in_dim, 128), m as u32, true);
                for part in parts {
                    let QscPrefillStep { pipe, rows, cols } = &part.prefill;
                    let pc = PcQ4Mm {
                        m: *rows,
                        n: m as u32,
                        k: *cols,
                        split_k: 1,
                        hc: 1,
                    };
                    push_d3(
                        out,
                        pipe,
                        bytemuck::bytes_of(&pc),
                        rows.div_ceil(64),
                        (m as u32).div_ceil(64),
                        1,
                        true,
                    );
                    if let Some((ref cp, ref cpc, cgx)) = part.cast_bf16 {
                        push_d2(out, cp, cpc, cgx, m as u32, true);
                    }
                }
            }
        }
    }
}

#[inline]
fn push_dsa<'a>(d: &'a DsaPipes, max_ctx: usize, topk: usize, m: usize, num_splits: usize, out: &mut Vec<StagedOp<'a>>) {
    push_lin(&d.wqkv, m, out);
    push_d1(out, &d.q_in_ln, &d.q_in_ln_pc, m as u32);
    push_lin(&d.iq, m, out);
    push_lin(&d.ikw, m, out);
    push_d1(out, &d.kv_write, &d.kv_write_pc, m as u32);
    if m <= DSA_SCORE_STRIP_M {
        if m >= 16 {
            if let Some(tiled) = &d.idx_scores_tiled {
                push_d2(out, tiled, &d.idx_scores_pc, ceil_div(max_ctx, 32), ceil_div(m, 32), true);
            } else {
                push_d2(out, &d.idx_scores, &d.idx_scores_pc, ceil_div(max_ctx, 128), m as u32, true);
            }
        } else {
            push_d2(out, &d.idx_scores, &d.idx_scores_pc, ceil_div(max_ctx, 128), m as u32, true);
        }
        push_d1(out, &d.topk, &d.topk_pc, m as u32);
    } else {
        for (s_idx, m_off) in (0..m).step_by(DSA_SCORE_STRIP_M).enumerate() {
            let m_cur = (m - m_off).min(DSA_SCORE_STRIP_M) as u32;
            if m_cur >= 16 {
                if let Some(tiled) = &d.idx_scores_tiled {
                    push_d2(out, tiled, &d.idx_strip_pcs[s_idx], ceil_div(max_ctx, 32), ceil_div(m_cur as usize, 32), true);
                } else {
                    push_d2(out, &d.idx_scores, &d.idx_strip_pcs[s_idx], ceil_div(max_ctx, 128), m_cur, true);
                }
            } else {
                push_d2(out, &d.idx_scores, &d.idx_strip_pcs[s_idx], ceil_div(max_ctx, 128), m_cur, true);
            }
            push_d1(out, &d.topk, &d.topk_strip_pcs[s_idx], m_cur);
        }
    }
    let _ = topk;
    push_d3(out, &d.mqa, &d.mqa_pc, 1, m as u32, num_splits as u32, true);
    if num_splits > 1 {
        push_d2(out, &d.mqa_merge, &d.mqa_merge_pc, 16, m as u32, true);
    }
    push_lin(&d.wo, m, out);
}

#[inline]
fn push_moe<'a>(mp: &'a MoEPipes, cfg: &NemoChonkConfig, m: usize, out: &mut Vec<StagedOp<'a>>) {
    let k = cfg.moe_top_k;
    let hid = cfg.moe_expert_hidden_dim;
    let lat = cfg.moe_latent_dim;
    let sh_hid = hid * cfg.moe_num_shared_experts;

    push_lin(&mp.gate_down, m, out);
    push_d1(out, &mp.router, &mp.router_pc, m as u32);
    match &mp.routed {
        MoERoutedPipes::Native {
            w1_dec,
            w1_dec_pc,
            w2_dec,
            w2_dec_pc,
            pack_uniq,
            pack_pc,
            w1_dedup,
            w1_dedup_pc,
            w2_dedup,
            w2_dedup_pc,
            build_tiles,
            tiles_pc,
            w1_grp,
            w1_grp_pc,
            w2_grp,
            w2_grp_pc,
            reduce_norm,
            reduce_pc,
        } => {
            if m == 1 {
                push_d2(out, w1_dec, w1_dec_pc, ceil_div(hid, 32), k as u32, true);
                push_d2(out, w2_dec, w2_dec_pc, ceil_div(lat, 32), k as u32, true);
            } else if m <= 4 {
                let cap = (m * k).min(64) as u32;
                push_d1(out, pack_uniq, pack_pc, 1);
                push_d2(out, w1_dedup, w1_dedup_pc, ceil_div(hid, 32), cap, true);
                push_d2(out, w2_dedup, w2_dedup_pc, ceil_div(lat, 32), cap, true);
            } else {
                let max_tiles = (m * k).min(cfg.moe_num_experts + (m * k) / 16) as u32;
                push_d1(out, build_tiles, tiles_pc, 1);
                push_d2(out, w1_grp, w1_grp_pc, ceil_div(hid, 64), max_tiles, true);
                push_d2(out, w2_grp, w2_grp_pc, ceil_div(lat, 64), max_tiles, true);
            }
            push_d1(out, reduce_norm, reduce_pc, m as u32);
        }
        MoERoutedPipes::Qsc {
            prep_z_dec,
            prep_z_dec_pc,
            prep_z_pf,
            prep_z_pf_pc,
            dedup_m,
            dedup_m_pc,
            sort_tiles,
            sort_tiles_pc,
            up_m,
            up_m_pc,
            up_m_gx,
            relu2_dec,
            relu2_dec_pc,
            down_m,
            down_m_pc,
            down_m_gx,
            up_pf_pool,
            relu2_pf,
            relu2_pf_pc,
            down_pf_pool,
            reduce_dec,
            reduce_dec_pc,
            reduce_pf,
            reduce_pf_pc,
            ..
        } => {
            if m <= MAX_SPEC_W {
                push_d2(out, prep_z_dec, prep_z_dec_pc, ceil_div(lat, 128), m as u32, true);
                if m > 1 {
                    push_d1(out, dedup_m, dedup_m_pc, 1);
                }
                let gy = (m * k) as u32;
                let mi = m - 1;
                push_d2(out, &up_m[mi], &up_m_pc[mi], up_m_gx[mi], gy, true);
                push_d2(out, relu2_dec, relu2_dec_pc, ceil_div(hid, 128), gy, true);
                push_d2(out, &down_m[mi], &down_m_pc[mi], down_m_gx[mi], gy, true);
                push_d1(out, reduce_dec, reduce_dec_pc, m as u32);
            } else {
                push_d2(out, prep_z_pf, prep_z_pf_pc, ceil_div(lat, 128), m as u32, true);
                push_d1(out, sort_tiles, sort_tiles_pc, 1);
                let max_tiles = ((m * k) + cfg.moe_num_experts) as u32;
                let pc_up = PcQ4MoeMm {
                    m: hid as u32,
                    k: lat as u32,
                    k_exp: k as u32,
                };
                let pc_dn = PcQ4MoeMm {
                    m: lat as u32,
                    k: hid as u32,
                    k_exp: k as u32,
                };
                let up_gx = ceil_div(hid, 128);
                let dn_gx = ceil_div(lat, 128);
                push_d3(out, up_pf_pool, bytemuck::bytes_of(&pc_up), up_gx, max_tiles, 1, true);
                push_d2(out, relu2_pf, relu2_pf_pc, up_gx, max_tiles, true);
                push_d3(out, down_pf_pool, bytemuck::bytes_of(&pc_dn), dn_gx, max_tiles, 1, true);
                push_d1(out, reduce_pf, reduce_pf_pc, m as u32);
            }
        }
    }
    push_lin(&mp.routed_up, m, out);
    push_lin(&mp.shared_w1, m, out);
    push_d1(out, &mp.shared_relu2, &mp.shared_relu2_pc, ceil_div(m * sh_hid, 256));
    push_lin(&mp.shared_w2, m, out);
}
