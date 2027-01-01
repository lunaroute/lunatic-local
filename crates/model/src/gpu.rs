//! GPU-only decode uses one submission per token (CPU splits add fences), chaining every matvec,
//! elementwise op, deltarule, and attention dispatch through shared role
//! buffers. The token's ops are sequential, so one buffer per role serves
//! all 65 blocks. Every allocation is kept alive in `keep` — `Buf` has Drop
//! and a freed buffer leaves dangling descriptors.
use crate::cpu::dequant_full;
use crate::{BlockKind, Config};
use crate::cpu_lane;
use crate::sample;
use anyhow::{Context, Result};
use gguf::Gguf;
use kernels::elementwise::{self, Elem};
use kernels::{attn_pipe, delta_pipe, AttnPush, DeltaPush};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Pipe};
use std::collections::HashMap;

#[derive(Clone)]
pub(crate) enum Step {
    Fixed(usize, Vec<u8>, u32),
    FixedNoBar(usize, Vec<u8>, u32),
    /// End the submission and complete this CPU wave before consuming its rows.
    CpuWave(usize),
    /// (pipe index, groups, which dynamic push, token offset for pos)
    Dyn(usize, u32, Dyn, u32),
    /// capture block `blk`'s post-token-`level` SSM slice (level 0/1)
    CopySsm(usize, u32),
    /// capture block `blk`'s post-token-`level` conv window (level 0/1)
    CopyConv(usize, u32),
}

#[derive(Clone, Copy)]
pub(crate) enum Dyn {
    RopeQ,
    RopeK,
    Append,
    Attend,
}

pub struct GpuDecode {
    // Drop first: join workers before any mapped graph buffers are released.
    lane: Option<cpu_lane::CpuLane>,
    pub(crate) cfg: Config,
    /// B=3 verify schedule sharing this graph's weights and trunk state
    pub v: Verify,
    /// Fast M=8 zero-blit verify & prefill schedule on Metal 4
    pub v8: Option<Verify>,
    /// MTP draft block (eh_proj + blk.64 attn + shared head)
    pub mtp: MtpDraft,
    pub(crate) pipes: Vec<Pipe>,
    pub(crate) steps: Vec<Step>,
    pub(crate) i_h: usize,        // residual stream (host writes the embedding row here)
    pub(crate) i_argmax: usize,   // [1]
    i_pos_buf: usize,             // [4] u32 dynamic position buffer for pre-recorded Metal 4 `cmd_m1`
    cmd_m1: Option<vk::RecordedCmd>,
    pub(crate) keep: Vec<Buf>,    // every buffer: weights, states, scratch, KV, h, out
    pub(crate) kv_idx: Vec<(usize, usize)>,
    pub(crate) i_ssm: usize,
    pub(crate) i_conv_state: usize,
    pub(crate) gdn_f16: bool,
    reset_idx: Vec<(usize, usize)>, // (keep index, BYTES) of per-sequence state
    matvec_pipes: Vec<usize>,
    /// pipe index of `matvecs[i]`
    matvec_pipe_of: Vec<usize>,
    /// non-elementwise pipe index -> reserved op class id (avoids collisions with elementwise op ids)
    pipe_op_override: std::collections::HashMap<usize, u32>,
    pub(crate) matvecs: Vec<kernels::MatvecMeta>, // keeps matvec buffers alive
    pub(crate) scale: f32,
    pub(crate) vocab: u32,
    pub(crate) ctx: u32,
    /// debug: run only the first N dispatches (None = full pass)
    pub debug_max_steps: Option<usize>,
    /// debug: time only the matvec dispatches (garbage output, valid timing)
    pub debug_only_matvecs: bool,
    /// debug: omit every non-matvec dispatch whose first push word (elementwise
    /// op id; `u32::MAX` for the dynamic rope/KV/attend pushes) is listed here.
    /// Ablation timing only: the remaining graph runs on stale activations.
    pub debug_skip_ops: Vec<u32>,
    /// debug: put the buffer barrier before every dispatch, including between
    /// consecutive matvecs. Timing only: prices the drain bubble at a barrier.
    pub debug_force_barriers: bool,
    lane_plan: Vec<std::sync::Arc<cpu_lane::Wave>>,
    /// (out keep-idx, wave parity) -> staging keep-idx (CPU-written rows)
    staging_of: std::collections::HashMap<(usize, usize), usize>,
    pub(crate) role_idx: std::collections::HashMap<&'static str, (usize, usize)>, // (keep idx, floats)
}

/// Reserved op class IDs for non-elementwise dispatches in `step_table` / `debug_skip_ops`,
/// kept disjoint from `kernels::elementwise::*` op IDs.
/// Positions whose K and V the fused decode attention (256-wide heads) loads per lane ahead
/// of the online-softmax updates, on Metal. Off by default; `LUNATIC_ATTN_STAGE=4` or `=8`
/// enables it (the two values measured; the value sizes arrays in the shader), anything
/// else keeps the plain loop.
fn attend_stage() -> u32 {
    stage_from_text(std::env::var("LUNATIC_ATTN_STAGE").ok().as_deref())
}

/// The variable's text: a measured batch size, or anything else for the plain loop.
fn stage_from_text(text: Option<&str>) -> u32 {
    stage_from(text.and_then(|v| v.parse::<u32>().ok()))
}

/// The measured batch sizes only; any other value means the plain loop.
fn stage_from(requested: Option<u32>) -> u32 {
    match requested {
        Some(4) => 4,
        Some(8) => 8,
        _ => 0,
    }
}
pub const OP_DELTA: u32 = 1000;
pub const OP_ATTEND_FUSED: u32 = 1001;
pub const OP_ARGMAX_STAGE1: u32 = 1002;
pub const OP_ARGMAX_STAGE2: u32 = 1003;
pub const OP_CONSUME: u32 = 1004;
pub const OP_DYN: u32 = u32::MAX;

/// First push word of an elementwise dispatch: the elementwise op id. A dynamic
/// (rope / KV append / attend) push has no word in the step list and reads as `OP_DYN`.
fn push_op(push: &[u8]) -> u32 {
    match push.get(..4) {
        Some(w) => u32::from_le_bytes([w[0], w[1], w[2], w[3]]),
        None => OP_DYN,
    }
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

/// Append the wave's consume steps: one GPU-side copy per participating
/// tensor, staging[split..rows) -> out[split..rows). The CPU writes the
/// staging; a GPU store makes the rows visible to all later GPU
/// consumers (the CPU's own writes cannot invalidate the GPU's L2).
#[allow(clippy::too_many_arguments)]
fn lane_consumes(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    pipes: &mut Vec<Pipe>,
    flags_i: usize,
    staging_of: &mut std::collections::HashMap<(usize, usize), usize>,
    consume_pi_of: &mut std::collections::HashMap<(usize, usize), usize>,
    specs: &[(&str, usize, usize, usize)],
    share: f32,
    wave_no: u32,
    steps: &mut Vec<Step>,
) -> anyhow::Result<()> {
    let parity = (wave_no as usize) & 1;
    for (name, _q8, _sa, outi) in specs {
        let e = match sc.tensor(name) {
            Some(e) => e,
            None => continue,
        };
        if e.canonical != quant::Canonical::Iq4Xs {
            continue;
        }
        let rows = e.rows as u32;
        let split = ((rows as f32) * (1.0 - share)) as u32 & !7u32;
        if split >= rows {
            continue;
        }
        let key = (*outi, parity);
        let stg = if let Some(&s) = staging_of.get(&key) {
            s
        } else {
            let b = gpu.alloc(rows as u64 * 4)?;
            keep.push(b);
            let s = keep.len() - 1;
            staging_of.insert(key, s);
            s
        };
        let pi = if let Some(&p) = consume_pi_of.get(&key) {
            p
        } else {
            let p = push_pipe(pipes, vk::consume_pipe(gpu, &keep[flags_i], &keep[stg], &keep[*outi])?);
            consume_pi_of.insert(key, p);
            p
        };
        steps.push(Step::Fixed(pi, vk::flag_push(5, split, rows), 1));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_matvec<const HY_MT3: bool, const TWO_ROWS: bool, const ONE_ROW: bool>(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &[Buf],
    pipes: &mut Vec<Pipe>,
    mv_idx: &mut HashMap<String, usize>,
    metas: &mut Vec<kernels::MatvecMeta>,
    name: &str,
    x: usize,
    xq: usize,
    xsa: usize,
    out: usize,
) -> Result<()> {
    let plan = kernels::Resident::plan(sc, name)?;
    let (pipe, meta) = kernels::matvec_with_metal_tiles_opts(
        gpu, sc, &plan, &keep[x], &keep[xq], &keep[xsa], &keep[out], HY_MT3, TWO_ROWS, ONE_ROW,
    )?;
    mv_idx.insert(name.to_string(), push_pipe(pipes, pipe));
    metas.push(meta);
    Ok(())
}

impl GpuDecode {
    pub fn new(g: &Gguf, cfg: &Config, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        let share = std::env::var("QWEN_CPU_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        Self::with_cpu_share(g, cfg, sc, gpu, ctx, if cfg.hunyuan { 0.0 } else { share })
    }

    pub fn has_cpu_lane(&self) -> bool { self.lane.is_some() }

    pub fn with_cpu_share(g: &Gguf, cfg: &Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, share: f32) -> Result<Self> {
        anyhow::ensure!((0.0..=1.0).contains(&share), "invalid CPU share");
        
        let e = cfg.n_embd as usize;
        let ffn = cfg.n_ff as usize;
        let inner = cfg.value_dim() as usize;
        let cd = cfg.conv_dim() as usize;
        let kd = cfg.key_dim() as usize;
        let hd = cfg.head_dim as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hv = cfg.dt_rank as usize;
        let sk = cfg.d_state as usize;
        let n_gdn = (0..cfg.block_count).filter(|i| cfg.block_kind(*i) == BlockKind::Gdn).count();
        let vocab = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("token_embd")?
            .dims[1] as u32;

        let mut keep: Vec<Buf> = Vec::new();
        fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
            let b = gpu.alloc(bytes)?;
            keep.push(b);
            Ok(keep.len() - 1)
        }

        fn alloc(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
            let b = gpu.alloc((n.max(1) * 4) as u64)?;
            keep.push(b);
            Ok(keep.len() - 1)
        }
        // per-role int8-quantized activations: the QUANT op packs A into
        // OUT (4 int8/u32) and writes per-32 scales into V.
        let q8_xn = alloc(&mut keep, gpu, e / 4 + 4)?;
        let sa_xn = alloc(&mut keep, gpu, e / 32 + 4)?;
        let q8_gdn = alloc(&mut keep, gpu, inner / 4 + 4)?;
        let sa_gdn = alloc(&mut keep, gpu, inner / 32 + 4)?;
        let q8_hnorm = alloc(&mut keep, gpu, e / 4 + 4)?;
        let sa_hnorm = alloc(&mut keep, gpu, e / 32 + 4)?;
        let q8_ffnmid = alloc(&mut keep, gpu, ffn / 4 + 4)?;
        let sa_ffnmid = alloc(&mut keep, gpu, ffn / 32 + 4)?;
        let q8_attn = alloc(&mut keep, gpu, nh * hd / 4 + 4)?;
        let sa_attn = alloc(&mut keep, gpu, nh * hd / 32 + 4)?;
        macro_rules! b {
            ($i:expr_2021) => {
                &keep[$i as usize]
            };
        }

        let i_h = alloc(&mut keep, gpu, e)?;
        let i_xn = alloc(&mut keep, gpu, e)?;
        let i_hnorm = alloc(&mut keep, gpu, e)?;
        let i_y = alloc(&mut keep, gpu, e)?;
        let i_dummy = alloc(&mut keep, gpu, 4)?;
        gpu.write_buf(&keep[i_dummy], &[0u8; 16])?;
        let i_qkv = alloc(&mut keep, gpu, cd)?;
        let i_conv = alloc(&mut keep, gpu, cd)?;
        let i_z = alloc(&mut keep, gpu, inner)?;
        let i_gdn = alloc(&mut keep, gpu, inner)?;
        let i_beta = alloc(&mut keep, gpu, hv)?;
        let i_alpha = alloc(&mut keep, gpu, hv)?;
        let i_gb = alloc(&mut keep, gpu, 2 * hv)?;
        let i_qfull = alloc(&mut keep, gpu, 2 * nh * hd)?;
        let i_qg = alloc(&mut keep, gpu, 2 * nh * hd)?;
        let i_k = alloc(&mut keep, gpu, nkv * hd)?;
        let i_v = alloc(&mut keep, gpu, nkv * hd)?;
        let i_attn = alloc(&mut keep, gpu, nh * hd)?;
        let i_gatef = alloc(&mut keep, gpu, ffn)?;
        let i_upf = alloc(&mut keep, gpu, ffn)?;
        let i_logits = alloc(&mut keep, gpu, vocab as usize)?;
        let i_argmax = alloc(&mut keep, gpu, 1)?;
        let i_scores = alloc(&mut keep, gpu, nh * ctx as usize)?;
        let gdn_f16 = cfg!(target_os = "macos")
            && sk == 128
            && std::env::var("LUNATIC_GDN_F32").ok().as_deref() != Some("1");
        let ssm_elems = n_gdn * hv * sk * sk;
        let ssm_f32_words = if gdn_f16 { ssm_elems.div_ceil(2) } else { ssm_elems };
        let i_ssm = alloc(&mut keep, gpu, ssm_f32_words)?;
        let i_conv_state = alloc(&mut keep, gpu, n_gdn * 3 * cd)?;
        let mut role_idx = std::collections::HashMap::new();
        {
            macro_rules! role {
                ($n:expr_2021, $i:expr_2021, $l:expr_2021) => {
                    role_idx.insert($n, ($i, $l));
                };
            }
            role!("h", i_h, e);
            role!("xn", i_xn, e);
            role!("hnorm", i_hnorm, e);
            role!("y", i_y, e);
            role!("gatef", i_gatef, ffn);
            role!("qkv", i_qkv, cd);
            role!("z", i_z, inner);
            role!("gdn", i_gdn, inner);
            role!("gb", i_gb, 2 * hv);
            role!("conv", i_conv, cd);
            role!("qfull", i_qfull, 2 * nh * hd);
            role!("qg", i_qg, 2 * nh * hd);
            role!("k", i_k, nkv * hd);
            role!("v", i_v, nkv * hd);
            role!("attn", i_attn, nh * hd);
            role!("logits", i_logits, vocab as usize);
            role!("ssm", i_ssm, ssm_f32_words);
            role!("q8_xn_dbg", q8_xn, e / 4);
            role!("sa_xn_dbg", sa_xn, e / 32);
            role!("conv_state", i_conv_state, n_gdn * 3 * cd);
        }
        // per-sequence state to zero between requests, in BYTES (KV is f16)
        let mut reset_idx: Vec<(usize, usize)> = vec![
            (i_ssm, ssm_f32_words * 4),
            (i_conv_state, n_gdn * 3 * cd * 4),
        ];
        let i_pos_buf = {
            let b = gpu.alloc(16)?;
            keep.push(b);
            keep.len() - 1
        };
        let i_am_vals = {
            let b = gpu.alloc(64 * 4)?;
            keep.push(b);
            keep.len() - 1
        };
        let i_am_idxs = {
            let b = gpu.alloc(64 * 4)?;
            keep.push(b);
            keep.len() - 1
        };


        let mut pipes: Vec<Pipe> = Vec::new();
        let mut matvecs: Vec<kernels::MatvecMeta> = Vec::new();
        let mut mv_idx: HashMap<String, usize> = Vec::with_capacity(0).into_iter().collect();

        // per-block elementwise pipes
        let mut rms_idx = HashMap::new();
        let mut post_idx = HashMap::new();
        let mut ab_idx = HashMap::new();
        let mut conv_idx = HashMap::new();
        let mut gated_idx = HashMap::new();
        let mut qnorm_idx = HashMap::new();
        let mut knorm_idx = HashMap::new();
        let mut attn_prep_idx = HashMap::new();
        let mut attend_fused_idx = HashMap::new();
        let allow_2row = cfg!(target_os = "macos") && share == 0.0;
        // One row per simdgroup in the K-quant matvec pays only where it was paired-measured:
        // an M1, an M2 Ultra and an M5 Ultra, each with a hidden size up to 2560 (Qwen3.5-0.8B
        // and 4B: M2 Ultra -8.4 and -5.4 percent, M1 -2.1 and -3.6, M5 Ultra -2.9 and -5.2
        // percent). An M2 Air measured slower with one row, an M4 Max was within noise, and the
        // 9B (hidden size 4096) was slower on an M5 Ultra. Every other GPU keeps two rows.
        let one_row = allow_2row
            && !cfg.hunyuan
            && cfg.n_embd <= 2560
            && matches!(gpu.device_name().as_str(), "Apple M1" | "Apple M2 Ultra" | "Apple M5 Ultra");
        let add_matvec = match (cfg.hunyuan, allow_2row, one_row) {
            (true, _, _) => add_matvec::<true, true, false>,
            (false, true, true) => add_matvec::<false, true, true>,
            (false, true, false) => add_matvec::<false, true, false>,
            (false, false, _) => add_matvec::<false, false, false>,
        };
        let mut conv_ab_idx = HashMap::new();
        let mut append_idx = HashMap::new();
        let mut attend_idx = HashMap::new();
        let mut gdn_seen = 0usize;
        let mut kv_idx: Vec<(usize, usize)> = Vec::new();


        // Read once per graph: the staged loop of the fused decode attention (Metal, 256-wide heads).
        let attn_stage = if cfg!(target_os = "macos") { attend_stage() } else { 0 };
        for il in 0..cfg.n_layer() {
            // rms norm pipe: A=h, W=attn_norm, O=xn
            let w = dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?;
            let wi = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = if cfg!(target_os = "macos") {
                Elem::new_ext(gpu, b!(i_h), b!(q8_xn), b!(wi), b!(sa_xn), b!(i_xn), b!(i_y), b!(i_pos_buf))?.pipe
            } else {
                Elem::new(gpu, b!(i_h), b!(q8_xn), b!(wi), b!(sa_xn), b!(i_xn))?.pipe
            };
            rms_idx.insert(il, push_pipe(&mut pipes, p));
            // post norm: A=h, W=post_attention_norm, O=h_normed
            let w = dequant_full(g, &cfg.ffn_norm(il))?;
            let wi2 = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = if cfg!(target_os = "macos") {
                Elem::new_ext(gpu, b!(i_h), b!(q8_hnorm), b!(wi2), b!(sa_hnorm), b!(i_hnorm), b!(i_y), b!(i_pos_buf))?.pipe
            } else {
                Elem::new(gpu, b!(i_h), b!(q8_hnorm), b!(wi2), b!(sa_hnorm), b!(i_hnorm))?.pipe
            };
            post_idx.insert(il, push_pipe(&mut pipes, p));

            match cfg.block_kind(il) {
                BlockKind::Gdn => {
                    let blk = gdn_seen;
                    gdn_seen += 1;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_qkv.weight"), i_xn, q8_xn, sa_xn, i_qkv)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_gate.weight"), i_xn, q8_xn, sa_xn, i_z)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ssm_beta.weight"), i_xn, q8_xn, sa_xn, i_beta)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ssm_alpha.weight"), i_xn, q8_xn, sa_xn, i_alpha)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ssm_out.weight"), i_gdn, q8_gdn, sa_gdn, i_y)?;
                    // ALPHA_BETA: A=alpha, B=beta, W=dt_bias, V=a, O=gb
                    let dtb = dequant_full(g, &format!("blk.{il}.ssm_dt.bias"))?;
                    let av = dequant_full(g, &format!("blk.{il}.ssm_a"))?;
                    let (iw, iv) = {
                        let w1 = gpu.alloc(dtb.len() as u64 * 4)?;
                        gpu.write_buf(&w1, bytemuck::cast_slice(&dtb))?;
                        keep.push(w1);
                        let w2 = gpu.alloc(av.len() as u64 * 4)?;
                        gpu.write_buf(&w2, bytemuck::cast_slice(&av))?;
                        keep.push(w2);
                        (keep.len() - 2, keep.len() - 1)
                    };
                    let p = Elem::new(gpu, b!(i_alpha), b!(i_beta), b!(iw), b!(iv), b!(i_gb))?.pipe;
                    ab_idx.insert(il, push_pipe(&mut pipes, p));
                    // CONV: A=qkv, B=conv_state, W=conv1d, O=conv_out (+ fused CONV_AB on macOS!)
                    let w = dequant_full(g, &format!("blk.{il}.ssm_conv1d.weight"))?;
                    let iw_conv = {
                        let wb = gpu.alloc(w.len() as u64 * 4)?;
                        gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                        keep.push(wb);
                        keep.len() - 1
                    };
                    let p = Elem::new(gpu, b!(i_qkv), b!(i_conv_state), b!(iw_conv), b!(i_dummy), b!(i_conv))?.pipe;
                    conv_idx.insert(il, push_pipe(&mut pipes, p));
                    if cfg!(target_os = "macos") {
                        let mut dtb_ssa = Vec::with_capacity(dtb.len() + av.len());
                        dtb_ssa.extend_from_slice(&dtb);
                        dtb_ssa.extend_from_slice(&av);
                        let i_ds = {
                            let wb = gpu.alloc(dtb_ssa.len() as u64 * 4)?;
                            gpu.write_buf(&wb, bytemuck::cast_slice(&dtb_ssa))?;
                            keep.push(wb);
                            keep.len() - 1
                        };
                        let p_cab = Elem::new_ext8(
                            gpu,
                            b!(i_qkv),
                            b!(i_conv_state),
                            b!(iw_conv),
                            b!(i_ds),
                            b!(i_conv),
                            b!(i_alpha),
                            b!(i_beta),
                            b!(i_gb),
                        )?
                        .pipe;
                        conv_ab_idx.insert(il, push_pipe(&mut pipes, p_cab));
                    }
                    let _ = blk;
                    // GATED_NORM: A=gdn_attn, B=z, W=ssm_norm (in place)
                    let w = dequant_full(g, &format!("blk.{il}.ssm_norm.weight"))?;
                    let iw = {
                        let wb = gpu.alloc(w.len() as u64 * 4)?;
                        gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                        keep.push(wb);
                        keep.len() - 1
                    };
                    let p = Elem::new(gpu, b!(i_gdn), b!(i_z), b!(iw), b!(sa_gdn), b!(q8_gdn))?.pipe;
                    gated_idx.insert(il, push_pipe(&mut pipes, p));
                }
                BlockKind::Attn => {
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_q.weight"), i_xn, q8_xn, sa_xn, i_qfull)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_k.weight"), i_xn, q8_xn, sa_xn, i_k)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_v.weight"), i_xn, q8_xn, sa_xn, i_v)?;
                    add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.attn_output.weight"), i_attn, q8_attn, sa_attn, i_y)?;
                    let qn = dequant_full(g, &format!("blk.{il}.attn_q_norm.weight"))?;
                    let kn = dequant_full(g, &format!("blk.{il}.attn_k_norm.weight"))?;
                    let (iqw, ikw) = {
                        let w1 = gpu.alloc(qn.len() as u64 * 4)?;
                        gpu.write_buf(&w1, bytemuck::cast_slice(&qn))?;
                        keep.push(w1);
                        let w2 = gpu.alloc(kn.len() as u64 * 4)?;
                        gpu.write_buf(&w2, bytemuck::cast_slice(&kn))?;
                        keep.push(w2);
                        (keep.len() - 2, keep.len() - 1)
                    };
                    let p = Elem::new(gpu, b!(i_qg), b!(i_y), b!(iqw), b!(i_dummy), b!(i_argmax))?.pipe;
                    qnorm_idx.insert(il, push_pipe(&mut pipes, p));
                    let p = Elem::new(gpu, b!(i_k), b!(i_y), b!(ikw), b!(i_dummy), b!(i_argmax))?.pipe;
                    knorm_idx.insert(il, push_pipe(&mut pipes, p));
                    // KV caches
                    let ikv = alloc_bytes(&mut keep, gpu, (ctx as usize * nkv * hd * 2) as u64)?;
                    let ivv = alloc_bytes(&mut keep, gpu, (ctx as usize * nkv * hd * 2) as u64)?;
                    kv_idx.push((ikv, ivv));
                    reset_idx.push((ikv, ctx as usize * nkv * hd * 2));
                    reset_idx.push((ivv, ctx as usize * nkv * hd * 2));
                    let pa = if cfg!(target_os = "macos") {
                        kernels::attn_pipe_pos(gpu, b!(i_k), b!(i_v), b!(ikv), b!(ivv), b!(i_argmax), b!(i_scores), b!(i_pos_buf))?
                    } else {
                        attn_pipe(gpu, b!(i_k), b!(i_v), b!(ikv), b!(ivv), b!(i_argmax), b!(i_scores))?
                    };
                    let pe = if cfg!(target_os = "macos") {
                        kernels::attn_pipe_pos(gpu, b!(i_qg), b!(i_v), b!(ikv), b!(ivv), b!(i_attn), b!(i_scores), b!(i_pos_buf))?
                    } else {
                        attn_pipe(gpu, b!(i_qg), b!(i_v), b!(ikv), b!(ivv), b!(i_attn), b!(i_scores))?
                    };
                    append_idx.insert(il, push_pipe(&mut pipes, pa));
                    attend_idx.insert(il, push_pipe(&mut pipes, pe));
                    if cfg!(target_os = "macos") {
                        let mut qkw = Vec::with_capacity(qn.len() + kn.len());
                        qkw.extend_from_slice(&qn);
                        qkw.extend_from_slice(&kn);
                        let iqkw = {
                            let wb = gpu.alloc(qkw.len() as u64 * 4)?;
                            gpu.write_buf(&wb, bytemuck::cast_slice(&qkw))?;
                            keep.push(wb);
                            keep.len() - 1
                        };
                        let p_prep = Elem::new_ext8(
                            gpu,
                            b!(i_qfull),
                            b!(i_v),
                            b!(iqkw),
                            b!(ikv),
                            b!(i_qg),
                            b!(i_k),
                            b!(i_pos_buf),
                            b!(ivv),
                        )?
                        .pipe;
                        attn_prep_idx.insert(il, push_pipe(&mut pipes, p_prep));
                        // Specialize the 128-wide decode pipeline so Metal can eliminate
                        // the matrix prefill scratch and gated attention branches.
                        // Stage eight KV rows per SIMD group without changing reduction order.
                        let specs = [(0, cfg.head_dim), (1, 6), (2, 8)];
                        let staged = [(0u32, cfg.head_dim), (1, 3), (2, attn_stage)];
                        let p_af = gpu.new_pipe(kernels::ATTN_SPV, &[
                            b!(i_qg), b!(i_attn), b!(ikv), b!(ivv), b!(q8_attn), b!(sa_attn), b!(i_pos_buf),
                        ], std::mem::size_of::<kernels::AttnPush>() as u32, 256, if cfg.hunyuan {
                            &specs
                        } else if attn_stage > 1 {
                            &staged
                        } else {
                            &[]
                        })?;
                        attend_fused_idx.insert(il, push_pipe(&mut pipes, p_af));
                    }
                }
                BlockKind::Mtp => {}
            }
            // FFN matvecs
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_gate.weight"), i_hnorm, q8_hnorm, sa_hnorm, i_gatef)?;
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_up.weight"), i_hnorm, q8_hnorm, sa_hnorm, i_upf)?;
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_down.weight"), i_gatef, q8_ffnmid, sa_ffnmid, i_y)?;
        }
        // lm head (supports both untied `output.weight` and tied `token_embd.weight`!)
        let out_w_name = if sc.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &out_w_name.to_string(), i_hnorm, q8_hnorm, sa_hnorm, i_logits)?;

        // shared pipes
        let l2 = push_pipe(&mut pipes, Elem::new(gpu, b!(i_conv), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let delta = push_pipe(&mut pipes, delta_pipe(gpu, b!(i_conv), b!(i_conv), b!(i_conv), b!(i_gb), b!(i_ssm), b!(i_gdn))?);
        let unsplit = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qfull), b!(i_y), b!(i_h), b!(i_dummy), b!(i_qg))?.pipe);
        let rope = push_pipe(
            &mut pipes,
            if cfg!(target_os = "macos") {
                Elem::new_ext(gpu, b!(i_qg), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax), b!(i_y), b!(i_pos_buf))?.pipe
            } else {
                Elem::new(gpu, b!(i_qg), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe
            },
        );
        let rope_k = push_pipe(
            &mut pipes,
            if cfg!(target_os = "macos") {
                Elem::new_ext(gpu, b!(i_k), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax), b!(i_y), b!(i_pos_buf))?.pipe
            } else {
                Elem::new(gpu, b!(i_k), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe
            },
        );
        let sigmul = push_pipe(&mut pipes, Elem::new(gpu, b!(i_attn), b!(i_qg), b!(i_h), b!(sa_attn), b!(q8_attn))?.pipe);
        let add = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let silu_mul = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_upf), b!(i_h), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
        let onw = dequant_full(g, "output_norm.weight")?;
        let i_onw = {
            let wb = gpu.alloc(onw.len() as u64 * 4)?;
            gpu.write_buf(&wb, bytemuck::cast_slice(&onw))?;
            keep.push(wb);
            keep.len() - 1
        };
        let out_norm = push_pipe(
            &mut pipes,
            if cfg!(target_os = "macos") {
                Elem::new_ext(gpu, b!(i_h), b!(q8_hnorm), b!(i_onw), b!(sa_hnorm), b!(i_hnorm), b!(i_y), b!(i_pos_buf))?.pipe
            } else {
                Elem::new(gpu, b!(i_h), b!(q8_hnorm), b!(i_onw), b!(sa_hnorm), b!(i_hnorm))?.pipe
            },
        );
        let argmax = push_pipe(&mut pipes, Elem::new(gpu, b!(i_logits), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let p_am1 = push_pipe(
            &mut pipes,
            kernels::inkling::pipe_ink_op_spec(gpu, kernels::inkling::OP_SOFTCAP_ARGMAX, b!(i_logits), b!(i_am_vals), b!(i_dummy), b!(i_am_idxs), b!(i_dummy), b!(i_dummy))?,
        );
        let p_am2 = push_pipe(
            &mut pipes,
            kernels::inkling::pipe_ink_op_spec(gpu, kernels::inkling::OP_ARGMAX_REDUCE, b!(i_am_vals), b!(i_dummy), b!(i_dummy), b!(i_am_idxs), b!(i_argmax), b!(i_dummy))?,
        );

        // QUANT pipes: A=role f32, W=dummy, V=sa, OUT=q8
        let _quant_xn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_xn), b!(i_y), b!(i_h), b!(sa_xn), b!(q8_xn))?.pipe);
        let _quant_gdn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gdn), b!(i_y), b!(i_h), b!(sa_gdn), b!(q8_gdn))?.pipe);
        let _quant_hnorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_hnorm), b!(i_y), b!(i_h), b!(sa_hnorm), b!(q8_hnorm))?.pipe);
        let _quant_ffnmid = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_y), b!(i_h), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);

        // ---- CPU lane (v1: IQ4_XS row-split on the plain graph) ----
        let mut lane: Option<cpu_lane::CpuLane> = None;
        let cpu_on = share > 0.0;
        let part = |name: &str| -> bool {
            cpu_on
                && kernels::Resident::plan(sc, name)
                    .map(|p| p.canonical == quant::Canonical::Iq4Xs)
                    .unwrap_or(false)
        };
        // Each wave shares one quantized input and one scale plane.
        let mut waves: Vec<cpu_lane::Wave> = Vec::new();
        let mut wave_no: u32 = 0;
        // (out keep-idx, wave parity) -> staging keep-idx / consume pipe
        // idx. Parity double-buffering: the GPU's L2 caches the staging
        // lines a consume reads and CPU writes cannot invalidate them
        // (measured) — the next wave would copy the PREVIOUS wave's
        // rows. One block's matvec traffic evicts the L2, so alternating
        // buffers per wave keeps the read lines cold.
        let mut staging_of: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
        let mut consume_pi_of: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
        let mk_wave = |sc: &Sidecar,
                       keep: &[Buf],
                       specs: &[(&str, usize, usize, usize)],
                       w: u32,
                       words: u32,
                       staging: &std::collections::HashMap<(usize, usize), usize>|
         -> Result<cpu_lane::Wave> {
            let mut ts: Vec<cpu_lane::CpuTensor> = Vec::new();
            for (name, q8i, sai, outi) in specs {
                let e = sc.tensor(name).with_context(|| format!("missing CPU lane tensor {name}"))?;
                // v1: only the format the CPU kernel implements
                if e.canonical != quant::Canonical::Iq4Xs {
                    continue;
                }
                let split = ((e.rows as f32) * (1.0 - share)) as u32 & !7u32;
                if split >= e.rows as u32 {
                    continue;
                }
                // The GPU fence precedes every host read. No mid-submit polling.
                let stage = &keep[*staging.get(&(*outi, (w as usize) & 1)).expect("no staging")];
                anyhow::ensure!(keep[*q8i].host_visible && keep[*sai].host_visible && stage.host_visible,
                    "CPU lane needs host-visible buffers for {name}");
                anyhow::ensure!(keep[*q8i].size >= u64::from(words) * 4 && keep[*sai].size >= u64::from(words) / 2
                    && stage.size / 4 >= e.rows && words % 64 == 0 && e.rows > 0 && e.rows <= u32::MAX as u64
                    && e.n_blocks == e.rows * u64::from(words / 64)
                    && e.codes_len == e.n_blocks * 128 && e.params_len == e.n_blocks * 8,
                    "invalid CPU lane dimensions for {name}");
                let t = cpu_lane::CpuTensor {
                    codes: sc.codes(e).as_ptr(),
                    params: sc.params(e).as_ptr(),
                    rows: e.rows as u32,
                    blocks_per_row: (e.n_blocks / e.rows) as u32,
                    act: keep[*q8i].ptr as *const u32,
                    scales: keep[*sai].ptr as *const f32,
                    out: stage.ptr.cast(),
                    split,
                };
                if std::env::var_os("QWEN_LANE_DEBUG").is_some() {
                    eprintln!(
                        "lane tensor {name}: rows={} bpr={} split={} act={:p} sa={:p} out={:p} codes={:p}",
                        t.rows, t.blocks_per_row, t.split, t.act, t.scales, t.out, t.codes
                    );
                }
                ts.push(t);
            }
            anyhow::ensure!(!ts.is_empty(), "CPU wave has no tensors");
            Ok(cpu_lane::Wave { words, tensors: ts })
        };
        let fi = i_dummy; // unused descriptor bindings of the consume shader
        if cpu_on {
            // GPU keeps rows [0, split): patch the plain graph's pushes.
            // The verify/draft graphs build their own pushes from the same
            // metas' weights, untouched — only push bytes live per graph.
            let double = std::env::var_os("QWEN_CPU_DOUBLE").is_some();
            for m in matvecs.iter_mut() {
                // The final vocabulary projection has no matching CPU wave.
                if m.name != out_w_name && part(&m.name) && !double {
                    let e = match sc.tensor(&m.name) { Some(e) => e, None => continue };
                    let split = ((e.rows as f32) * (1.0 - share)) as u32 & !7u32;
                    m.push[0..4].copy_from_slice(&split.to_le_bytes());
                    m.groups = split / 8;
                }
            }
            lane = Some(cpu_lane::CpuLane::spawn(
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16),
                sc.retain_mapping(),
            )?);
        }

        // ---- schedule ----
        let eps = cfg.rms_eps;
        let _rd = cfg.rope_dims;
        let scale = 1.0 / (hd as f32).sqrt();
        let e256 = e.div_ceil(256) as u32;
        let mut steps: Vec<Step> = Vec::new();
        let mut gdn_no = 0usize;
        let push = elementwise::push;

        let fuse_add_norm = cfg!(target_os = "macos") && !cpu_on;
        for il in 0..cfg.n_layer() {
            let norm_op = if fuse_add_norm && il > 0 {
                elementwise::ADD_RMS_NORM_QUANT
            } else {
                elementwise::RMS_NORM_QUANT
            };
            steps.push(Step::Fixed(
                rms_idx[&il], push(norm_op, e as u32, eps, 0.0, 0, 0, 0), 1,
            ));
            match cfg.block_kind(il) {
                BlockKind::Gdn => {
                    let blk = gdn_no;
                    gdn_no += 1;
                    let n_qkv = format!("blk.{il}.attn_qkv.weight");
                    let n_gate = format!("blk.{il}.attn_gate.weight");
                    let n_beta = format!("blk.{il}.ssm_beta.weight");
                    let n_alpha = format!("blk.{il}.ssm_alpha.weight");
                    let xn_specs = [
                        (n_qkv.as_str(), q8_xn, sa_xn, i_qkv),
                        (n_gate.as_str(), q8_xn, sa_xn, i_z),
                        (n_beta.as_str(), q8_xn, sa_xn, i_beta),
                        (n_alpha.as_str(), q8_xn, sa_xn, i_alpha),
                    ];
                    let xn_part = cpu_on && xn_specs.iter().any(|(n, ..)| part(n));
                    for name in [
                        format!("blk.{il}.attn_qkv.weight"),
                        format!("blk.{il}.attn_gate.weight"),
                        format!("blk.{il}.ssm_beta.weight"),
                        format!("blk.{il}.ssm_alpha.weight"),
                    ] {
                        let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                        steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    }
                    if xn_part {
                        steps.push(Step::CpuWave(wave_no as usize));
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &xn_specs, share, wave_no, &mut steps)?;
                        waves.push(mk_wave(sc, &keep, &xn_specs, wave_no, (e / 4) as u32, &staging_of)?);
                        wave_no += 1;
                    }
                    if fuse_add_norm && sk == 128 {
                        steps.push(Step::Fixed(
                            conv_ab_idx[&il],
                            push(elementwise::CONV_AB, cd as u32, 0.0, 0.0, 4, hv as u32, (blk * 3 * cd) as u32),
                            cd.div_ceil(256) as u32,
                        ));
                        steps.push(Step::Fixed(
                            delta,
                            bytemuck::bytes_of(&DeltaPush {
                                block: blk as u32,
                                s_v: (sk as u32) | 0x8000_0000 | if gdn_f16 { 0x2000_0000 } else { 0 },
                                n_k_heads: cfg.n_group | 0x8000_0000,
                                q_base: eps.to_bits(),
                                k_base: kd as u32,
                                v_base: (2 * kd) as u32,
                            })
                            .to_vec(),
                            (hv * 4) as u32,
                        ));
                    } else {
                        steps.push(Step::Fixed(
                            ab_idx[&il],
                            push(elementwise::ALPHA_BETA, 0, 0.0, 0.0, hv as u32, 0, 0),
                            hv.div_ceil(256) as u32,
                        ));
                        steps.push(Step::FixedNoBar(
                            conv_idx[&il],
                            push(elementwise::CONV, cd as u32, 0.0, 0.0, 4, 0, (blk * 3 * cd) as u32),
                            cd.div_ceil(256) as u32,
                        ));
                        steps.push(Step::Fixed(
                            l2, push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, 0),
                            cfg.n_group,
                        ));
                        steps.push(Step::FixedNoBar(
                            l2, push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, kd as u32),
                            cfg.n_group,
                        ));
                        steps.push(Step::Fixed(
                            delta,
                            bytemuck::bytes_of(&DeltaPush {
                                block: blk as u32, s_v: sk as u32, n_k_heads: cfg.n_group,
                                q_base: 0u32, k_base: kd as u32, v_base: (2 * kd) as u32,
                            }).to_vec(),
                            hv as u32,
                        ));
                    }
                    steps.push(Step::Fixed(
                        gated_idx[&il],
                        push(elementwise::GATED_NORM_QUANT, 0, eps, 0.0, hv as u32, sk as u32, 0),
                        hv as u32,
                    ));
                    let name = format!("blk.{il}.ssm_out.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    let gdn_part = cpu_on && part(&name);
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if gdn_part {
                        steps.push(Step::CpuWave(wave_no as usize));
                        let specs = [(name.as_str(), q8_gdn, sa_gdn, i_y)];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        waves.push(mk_wave(sc, &keep, &specs, wave_no, (inner / 4) as u32, &staging_of)?);
                        wave_no += 1;
                    }
                }
                BlockKind::Attn => {
                    let aq = format!("blk.{il}.attn_q.weight");
                    let ak = format!("blk.{il}.attn_k.weight");
                    let av = format!("blk.{il}.attn_v.weight");
                    let axn_part = cpu_on && (part(&aq) || part(&ak) || part(&av));
                    let name = aq.clone();
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if !axn_part {
                        // Launch `attn_k` and `attn_v` in parallel with `attn_q` (same read-only `q8_xn`, disjoint outputs)!
                        for kname in [ak.clone(), av.clone()] {
                            let mi = matvecs.iter().position(|m| m.name == kname).unwrap();
                            steps.push(Step::Fixed(mv_idx[&kname], matvecs[mi].push.clone(), matvecs[mi].groups));
                        }
                    }
                    if axn_part {
                        steps.push(Step::CpuWave(wave_no as usize));
                        let specs = [
                            (aq.as_str(), q8_xn, sa_xn, i_qfull),
                            (ak.as_str(), q8_xn, sa_xn, i_k),
                            (av.as_str(), q8_xn, sa_xn, i_v),
                        ];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        waves.push(mk_wave(sc, &keep, &specs, wave_no, (e / 4) as u32, &staging_of)?);
                        wave_no += 1;
                    }
                    if fuse_add_norm && !axn_part && (hd == 256 || cfg.hunyuan) {
                        steps.push(Step::Fixed(
                            attn_prep_idx[&il],
                            push(
                                elementwise::M1_ATTN_PREP_KV,
                                (hd as u32) | ((nkv as u32) << 16),
                                eps,
                                cfg.rope_base,
                                nh as u32,
                                cfg.rope_dims | ((cfg.hunyuan as u32) << 31),
                                0xFFFF_FFFF,
                            ),
                            (nh + nkv) as u32,
                        ));
                        steps.push(Step::Fixed(
                            attend_fused_idx[&il],
                            bytemuck::bytes_of(&AttnPush {
                                op: if cfg.hunyuan { 6 } else { 3 }, // fused Q8, without / with sigmoid
                                pos: 0xFFFF_FFFF,
                                ctx,
                                n_heads: cfg.head_count,
                                n_kv: cfg.head_count_kv,
                                hd: cfg.head_dim,
                                scale,
                                meta: 0,
                            })
                            .to_vec(),
                            nh as u32,
                        ));
                    } else {
                        steps.push(Step::Fixed(
                            unsplit,
                            push(elementwise::UNSPLIT, (nh * hd) as u32, 0.0, 0.0, 0, hd as u32, 0),
                            (nh * hd).div_ceil(256) as u32,
                        ));
                        if axn_part {
                            steps.push(Step::Fixed(
                                qnorm_idx[&il],
                                push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0),
                                nh as u32,
                            ));
                            steps.push(Step::Dyn(rope, nh as u32, Dyn::RopeQ, 0));
                            for kname in [ak, av] {
                                let mi = matvecs.iter().position(|m| m.name == kname).unwrap();
                                steps.push(Step::Fixed(mv_idx[&kname], matvecs[mi].push.clone(), matvecs[mi].groups));
                            }
                            steps.push(Step::Fixed(
                                knorm_idx[&il],
                                push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                                nkv as u32,
                            ));
                            steps.push(Step::Dyn(rope_k, nkv as u32, Dyn::RopeK, 0));
                        } else {
                            steps.push(Step::FixedNoBar(
                                knorm_idx[&il],
                                push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                                nkv as u32,
                            ));
                            steps.push(Step::Fixed(
                                qnorm_idx[&il],
                                push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0),
                                nh as u32,
                            ));
                            steps.push(Step::Dyn(rope, nh as u32, Dyn::RopeQ, 0));
                            steps.push(Step::Dyn(rope_k, nkv as u32, Dyn::RopeK, 0));
                        }
                        steps.push(Step::Dyn(append_idx[&il], (nkv * hd / 256) as u32, Dyn::Append, 0));
                        steps.push(Step::Dyn(attend_idx[&il], nh as u32, Dyn::Attend, 0));
                        steps.push(Step::Fixed(
                            sigmul,
                            push(elementwise::SIGMUL_QUANT, (nh * hd) as u32, 0.0, 0.0, 0, 0, (nh * hd) as u32),
                            (nh * hd).div_ceil(256) as u32,
                        ));
                    }
                    let name = format!("blk.{il}.attn_output.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    let aout_part = cpu_on && part(&name);
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if aout_part {
                        steps.push(Step::CpuWave(wave_no as usize));
                        let specs = [(name.as_str(), q8_attn, sa_attn, i_y)];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        waves.push(mk_wave(sc, &keep, &specs, wave_no, (nh * hd / 4) as u32, &staging_of)?);
                        wave_no += 1;
                    }
                }
                BlockKind::Mtp => {}
            }
            if fuse_add_norm {
                steps.push(Step::Fixed(
                    post_idx[&il], push(elementwise::ADD_RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1,
                ));
            } else {
                steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
                steps.push(Step::Fixed(
                    post_idx[&il], push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1,
                ));
            }
            let fg = format!("blk.{il}.ffn_gate.weight");
            let fu = format!("blk.{il}.ffn_up.weight");
            let h_part = cpu_on && (part(&fg) || part(&fu));
            for name in [fg.clone(), fu.clone()] {
                let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            }
            if h_part {
                steps.push(Step::CpuWave(wave_no as usize));
                let specs = [
                    (fg.as_str(), q8_hnorm, sa_hnorm, i_gatef),
                    (fu.as_str(), q8_hnorm, sa_hnorm, i_upf),
                ];
                lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                waves.push(mk_wave(sc, &keep, &specs, wave_no, (e / 4) as u32, &staging_of)?);
                wave_no += 1;
            }
            steps.push(Step::Fixed(
                silu_mul, push(elementwise::SILU_MUL_QUANT, ffn as u32, 0.0, 0.0, 0, 0, 0),
                ffn.div_ceil(256) as u32,
            ));
            let name = format!("blk.{il}.ffn_down.weight");
            let mi = matvecs.iter().position(|m| m.name == name).unwrap();
            let fd_part = cpu_on && part(&name);
            steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            if fd_part {
                steps.push(Step::CpuWave(wave_no as usize));
                let specs = [(name.as_str(), q8_ffnmid, sa_ffnmid, i_y)];
                lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                waves.push(mk_wave(sc, &keep, &specs, wave_no, (ffn / 4) as u32, &staging_of)?);
                wave_no += 1;
            }
            if !fuse_add_norm {
                steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
            }
        }
        let final_norm_op = if fuse_add_norm { elementwise::ADD_RMS_NORM_QUANT } else { elementwise::RMS_NORM_QUANT };
        steps.push(Step::Fixed(
            out_norm, push(final_norm_op, e as u32, eps, 0.0, 0, 0, 0), 1,
        ));
        let mi = matvecs.iter().position(|m| m.name == out_w_name).unwrap();
        steps.push(Step::Fixed(
            mv_idx[out_w_name], matvecs[mi].push.clone(), matvecs[mi].groups,
        ));
        if fuse_add_norm {
            let _ = argmax;
            steps.push(Step::Fixed(
                p_am1,
                kernels::inkling::ink_op_push(kernels::inkling::OP_SOFTCAP_ARGMAX, vocab, 0, vocab, 0, 0, 0.0, 0.0),
                64,
            ));
            steps.push(Step::Fixed(
                p_am2,
                kernels::inkling::ink_op_push(kernels::inkling::OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0),
                1,
            ));
        } else {
            let _ = (p_am1, p_am2);
            steps.push(Step::Fixed(
                argmax, push(elementwise::ARGMAX, vocab, 0.0, 0.0, 0, 0, 0), 1,
            ));
        }

        let lane_plan = waves.into_iter().map(std::sync::Arc::new).collect();
        let v = build_verify(g, cfg, sc, gpu, &keep, &matvecs, &kv_idx, i_ssm, i_conv_state, ctx, 3, false)?;
        let v8 = if fuse_add_norm && !cfg.hunyuan {
            Some(build_verify(g, cfg, sc, gpu, &keep, &matvecs, &kv_idx, i_ssm, i_conv_state, ctx, 8, true)?)
        } else {
            None
        };
        let mtp = build_mtp(g, cfg, sc, gpu, &matvecs, ctx)?;

        // Pre-record the entire static Metal 4 command buffer (`cmd_m1`) using `i_pos_buf` for dynamic RoPE/KV pos!
        let matvec_set: std::collections::HashSet<usize> = mv_idx.values().copied().collect();
        let cmd_m1 = if fuse_add_norm {
            let mut rec_pushes: Vec<Vec<u8>> = Vec::new();
            for s in &steps {
                if let Step::Dyn(_, _, which, tok) = s {
                    let sentinel_p1 = -1.0f32 - (*tok as f32);
                    rec_pushes.push(match which {
                        Dyn::RopeQ => elementwise::push(
                            elementwise::ROPE, cfg.head_dim, cfg.rope_base, sentinel_p1,
                            cfg.head_count, cfg.rope_dims, 0,
                        ),
                        Dyn::RopeK => elementwise::push(
                            elementwise::ROPE, cfg.head_dim, cfg.rope_base, sentinel_p1,
                            cfg.head_count_kv, cfg.rope_dims, 0,
                        ),
                        Dyn::Append => bytemuck::bytes_of(&AttnPush {
                            op: 0, pos: 0xFFFF_FFFF, ctx,
                            n_heads: cfg.head_count, n_kv: cfg.head_count_kv,
                            hd: cfg.head_dim, scale, meta: 0,
                        }).to_vec(),
                        Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                            op: 1, pos: 0xFFFF_FFFF, ctx,
                            n_heads: cfg.head_count, n_kv: cfg.head_count_kv,
                            hd: cfg.head_dim, scale, meta: 0,
                        }).to_vec(),
                    });
                }
            }
            let mut rdi = 0usize;
            let mut prev_mv = false;
            let mut prev_rope_q = false;
            let mut rec_items: Vec<vk::Item> = Vec::with_capacity(steps.len());
            for s in &steps {
                match s {
                    Step::Fixed(pi, pushb, groups) => {
                        let is_mv = matvec_set.contains(pi);
                        let bar = !(is_mv && prev_mv);
                        rec_items.push(vk::Item::Dispatch2(&pipes[*pi], pushb, *groups, 1, bar));
                        prev_mv = is_mv;
                        prev_rope_q = false;
                    }
                    Step::FixedNoBar(pi, pushb, groups) => {
                        rec_items.push(vk::Item::Dispatch2(&pipes[*pi], pushb, *groups, 1, false));
                        prev_mv = false;
                        prev_rope_q = false;
                    }
                    Step::Dyn(pi, groups, which, _) => {
                        let bar = !(matches!(which, Dyn::RopeK) && prev_rope_q);
                        rec_items.push(vk::Item::Dispatch2(&pipes[*pi], &rec_pushes[rdi], *groups, 1, bar));
                        rdi += 1;
                        prev_mv = false;
                        prev_rope_q = matches!(which, Dyn::RopeQ);
                    }
                    _ => {
                        prev_mv = false;
                        prev_rope_q = false;
                    }
                }
            }
            Some(gpu.record_items(&rec_items)?)
        } else {
            None
        };

        let mut pipe_op_override = std::collections::HashMap::new();
        pipe_op_override.insert(delta, OP_DELTA);
        pipe_op_override.insert(p_am1, OP_ARGMAX_STAGE1);
        pipe_op_override.insert(p_am2, OP_ARGMAX_STAGE2);
        for &pi in attend_fused_idx.values() {
            pipe_op_override.insert(pi, OP_ATTEND_FUSED);
        }
        for &pi in consume_pi_of.values() {
            pipe_op_override.insert(pi, OP_CONSUME);
        }
        let graph = GpuDecode {
            cfg: cfg.clone(),
            v,
            v8,
            mtp,
            pipes,
            steps,
            i_h,
            i_argmax,
            i_pos_buf,
            cmd_m1,
            reset_idx,
            matvec_pipes: mv_idx.values().copied().collect(),
            matvec_pipe_of: matvecs.iter().map(|m| mv_idx[&m.name]).collect(),
            pipe_op_override,
            keep,
            kv_idx,
            i_ssm,
            i_conv_state,
            gdn_f16,
            matvecs,
            scale,
            vocab,
            ctx,
            debug_max_steps: None,
            debug_only_matvecs: false,
            debug_skip_ops: Vec::new(),
            debug_force_barriers: false,
            lane,
            lane_plan,
            staging_of: staging_of.clone(),
            role_idx,
        };
        Ok(graph)
    }

    /// One token through the graph. Returns (argmax token, seconds).
    pub fn step(&self, gpu: &Gpu, g: &Gguf, token: u32, pos: u32) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd as usize;
        // embedding row into h
        {
            let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
            let bytes = g.tensor_bytes("token_embd.weight")?;
            let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let blocks_per_row = e.div_ceil(be);
            let start = token as usize * blocks_per_row;
            let mut emb = vec![0f32; e];
            for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
                .chunks_exact(bb)
                .take(e.div_ceil(be))
                .enumerate()
            {
                quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
            }
            gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&emb))?;
        }

        if let Some(ref cmd) = self.cmd_m1 {
            if self.debug_max_steps.is_none()
                && !self.debug_only_matvecs
                && self.debug_skip_ops.is_empty()
                && !self.debug_force_barriers
            {
                let pos_arr = [pos, 0u32, 0u32, 0u32];
                gpu.write_buf(&self.keep[self.i_pos_buf], bytemuck::cast_slice(&pos_arr))?;
                let secs = gpu.submit_recorded(cmd)?;
                let mut out_tok = [0u32; 1];
                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_tok))?;
                return Ok((out_tok[0], secs));
            }
        }

        let mut lane_secs = 0.0;
        // Dynamic pushes first (stable addresses for the dispatch list).
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for s in &self.steps {
            if let Step::Dyn(_, _, which, tok) = s {
                let pos = pos + *tok;
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let limit = self.debug_max_steps.unwrap_or(self.steps.len());
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit + 4);
        let mut prev_was_mv = false;
        let skip = |pi: usize, push: &[u8]| {
            !self.debug_skip_ops.is_empty() && self.debug_skip_ops.contains(&self.step_op(pi, push))
        };
        for s in self.steps.iter().take(limit) {
            match s {
                Step::Fixed(pi, push, groups) => {
                    let is_mv = self.is_matvec_pipe(*pi);
                    if self.debug_only_matvecs && !is_mv {
                        continue;
                    }
                    if !is_mv && skip(*pi, push) {
                        continue;
                    }
                    // Consecutive matvecs in `GpuDecode` always read the same activation plane
                    // and write disjoint role buffers (`ffn_gate`+`ffn_up`, `attn_k`+`attn_v`, `ssm_*`),
                    // so omitting the barrier between them eliminates ~100+ wave-drain bubbles/token!
                    let bar = self.debug_force_barriers || !(is_mv && prev_was_mv);
                    items.push(vk::Item::Dispatch2(&self.pipes[*pi], push, *groups, 1, bar));
                    prev_was_mv = is_mv;
                }
                Step::FixedNoBar(pi, push, groups) => {
                    if self.debug_only_matvecs || skip(*pi, push) {
                        continue;
                    }
                    items.push(vk::Item::Dispatch2(
                        &self.pipes[*pi],
                        push,
                        *groups,
                        1,
                        self.debug_force_barriers,
                    ));
                    prev_was_mv = false;
                }
                Step::Dyn(pi, groups, _, _) => {
                    if self.debug_only_matvecs || self.debug_skip_ops.contains(&OP_DYN) {
                        continue;
                    }
                    items.push(vk::Item::Dispatch(&self.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                    prev_was_mv = false;
                }
                Step::CpuWave(idx) => {
                    if self.debug_only_matvecs { continue; }
                    let start = std::time::Instant::now();
                    gpu.run_items(&items, 1)?;
                    items.clear();
                    // The completed submission owns no pending accesses. The graph
                    // retains all planes and weight pages until workers have joined.
                    let lane = self.lane.as_ref().expect("CPU wave without workers");
                    unsafe { lane.run(&self.lane_plan[*idx]) }?;
                    lane_secs += start.elapsed().as_secs_f64();
                    prev_was_mv = false;
                }
                Step::CopySsm(_, _) | Step::CopyConv(_, _) => {}
            }
        }
        let secs = if items.is_empty() { lane_secs } else { lane_secs + gpu.run_items(&items, 1)? };
        let mut tok = vec![0f32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok))?;
        Ok((tok[0] as u32, secs))
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    pub fn set_debug_limit(&mut self, n: usize) {
        self.debug_max_steps = Some(n);
    }

    pub fn v_mark(&self, name: &str) -> Option<usize> {
        self.v.marks.get(name).copied()
    }

    pub fn v_block_ends(&self) -> Vec<usize> {
        self.v.block_ends.clone()
    }

    /// verify schedule length (debug bisection)
    pub fn v_debug_len(&self) -> usize {
        self.v.steps.len()
    }

    pub fn set_v_debug_limit(&mut self, n: usize) {
        self.v.debug_max_steps = Some(n);
    }

    pub fn steps(&self) -> usize {
        self.steps.len()
    }

    /// debug: one row per matvec, in graph order: (tensor name, groups, tensor bytes)
    pub fn matvec_shapes(&self, sc: &Sidecar) -> Vec<(String, u32, u64)> {
        self.matvecs
            .iter()
            .map(|m| {
                let bytes = kernels::Resident::plan(sc, &m.name).map(|p| p.bytes).unwrap_or(0);
                (m.name.clone(), m.groups, bytes)
            })
            .collect()
    }

    /// debug: seconds for one dispatch of matvec `i`, the best of `rounds`
    /// submissions of `iters` back-to-back dispatches. `barrier` puts the buffer
    /// barrier between them, so they drain one by one as in the decode graph.
    pub fn bench_matvec(&self, gpu: &Gpu, i: usize, iters: u32, rounds: u32, barrier: bool) -> Result<f64> {
        let m = self.matvecs.get(i).context("matvec index")?;
        let pipe = &self.pipes[*self.matvec_pipe_of.get(i).context("matvec pipe")?];
        let items: Vec<vk::Item> = (0..iters).map(|_| vk::Item::Dispatch2(pipe, &m.push, m.groups, 1, barrier)).collect();
        let _ = gpu.run_items(&items, 2)?;
        let mut best = f64::MAX;
        for _ in 0..rounds {
            best = best.min(gpu.run_items(&items, 1)?);
        }
        Ok(best / iters as f64)
    }

    fn step_op(&self, pi: usize, push: &[u8]) -> u32 {
        self.pipe_op_override
            .get(&pi)
            .copied()
            .unwrap_or_else(|| push_op(push))
    }

    /// debug: one row per dispatch in token order: (is_matvec, pipe index,
    /// op class id: elementwise op id, `OP_*` for non-elementwise shaders, or
    /// `OP_DYN`, groups). Feeds the per-op ablation arms of `perf_graph --breakdown`.
    pub fn step_table(&self) -> Vec<(bool, usize, u32, u32)> {
        self.steps
            .iter()
            .map(|s| match s {
                Step::Fixed(pi, push, g) | Step::FixedNoBar(pi, push, g) => (
                    self.is_matvec_pipe(*pi),
                    *pi,
                    self.step_op(*pi, push),
                    *g,
                ),
                Step::Dyn(pi, g, _, _) => (false, *pi, OP_DYN, *g),
                Step::CpuWave(_) | Step::CopySsm(..) | Step::CopyConv(..) => (false, usize::MAX, OP_DYN, 0),
            })
            .collect()
    }

    /// The residual stream buffer, for parity debugging.
    pub fn read_h(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd as usize;
        let mut out = vec![0f32; e];
        gpu.read_buf(&self.keep[self.i_h], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Named role buffer readout for debugging ("qg", "attn", "k", ...).
    /// GPU's true (L2) view of a role's buffer range: a shader-side copy
    /// into a fresh probe, then a read of the probe. A direct copy-engine
    /// read of L2-dirty buffers lies (bisect tooling).
    pub fn gpu_view_of_role(&self, gpu: &Gpu, name: &str, lo: u32, hi: u32) -> Result<Vec<f32>> {
        let (i, _n) = *self.role_idx.get(name).ok_or_else(|| anyhow::anyhow!("no role {name}"))?;
        let probe = gpu.alloc((hi - lo) as u64 * 4)?;
        let dummy = gpu.alloc(64)?;
        let pipe = vk::publish_pipe(gpu, &dummy, &self.keep[i], &dummy, &probe, &dummy)?;
        // (probe source is GPU-written: non-volatile binding 1 is right)
        gpu.run_many(&[(&pipe, &vk::flag_push(6, lo, hi), 1)], 1)?;
        let mut v = vec![0f32; (hi - lo) as usize];
        gpu.read_buf(&probe, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    /// debug: the first n steps' kinds (bisect tooling)
    pub fn step_kinds(&self, n: usize) -> Vec<String> {
        self.steps
            .iter()
            .take(n)
            .enumerate()
            .map(|(i, s)| match s {
                Step::Fixed(pi, push, g) | Step::FixedNoBar(pi, push, g) => format!(
                    "{i}: Fixed(pi={pi}, push={:02x?}, g={g})",
                    &push[..push.len().min(12)]
                ),
                Step::CpuWave(idx) => format!("{i}: CpuWave({idx})"),
                Step::Dyn(pi, g, _, _) => format!("{i}: Dyn(pi={pi}, g={g})"),
                Step::CopySsm(..) => format!("{i}: CopySsm"),
                Step::CopyConv(..) => format!("{i}: CopyConv"),
            })
            .collect()
    }

    /// read the CPU lane's staging for a role (debug/bisect only)
    pub fn read_staging_for_role(&self, gpu: &Gpu, name: &str) -> anyhow::Result<Vec<f32>> {
        let (oi, len) = *self
            .role_idx
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no role {name}"))?;
        let stg = *self
            .staging_of
            .get(&(oi, 0))
            .ok_or_else(|| anyhow::anyhow!("no staging for role {name}"))?;
        let mut v = vec![0f32; len];
        gpu.read_buf(&self.keep[stg], bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    pub fn read_role(&self, gpu: &Gpu, name: &str) -> Result<Vec<f32>> {
        let (i, n) = *self.role_idx.get(name).ok_or_else(|| anyhow::anyhow!("no role {name}"))?;
        let mut out = vec![0f32; n];
        gpu.read_buf(&self.keep[i], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Schedule indices where each trunk block finishes (after its second
    /// residual add) — the bisection checkpoints.
    pub fn block_end_indices(&self) -> Vec<usize> {
        let mut v = Vec::new();
        let mut adds = 0usize;
        for (i, s) in self.steps.iter().enumerate() {
            if let Step::Fixed(pi, push, _) = s {
                // ADD op id 3 in the elementwise push's first u32
                if push.first().map(|b| *b as u32) == Some(3) && self.is_elem_add(*pi) {
                    adds += 1;
                    if adds % 2 == 0 {
                        v.push(i + 1);
                    }
                }
            }
        }
        v
    }

    fn is_matvec_pipe(&self, pi: usize) -> bool {
        self.matvec_pipes.contains(&pi)
    }

    fn is_elem_add(&self, _pipe: usize) -> bool {
        true // ADD steps are only emitted via the shared add pipe
    }

    /// Zero all per-sequence state (SSM, conv, KV) between generations.
    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        for (i, nbytes) in &self.reset_idx {
            let zeros = vec![0u8; *nbytes];
            gpu.write_buf(&self.keep[*i], &zeros)?;
        }
        Ok(())
    }
}

// ==================== B=2 verify graph ====================
// Processes two tokens per weight sweep over the SAME trunk state (KV,
// SSM, conv) as the plain graph. Token 0's op chain runs fully before
// token 1's, so attention causality and the SSM/conv evolution match two
// sequential plain steps exactly.


fn wup(gpu: &Gpu, keep: &mut Vec<Buf>, w: &[f32]) -> Result<usize> {
    let wb = gpu.alloc(w.len() as u64 * 4)?;
    gpu.write_buf(&wb, bytemuck::cast_slice(w))?;
    keep.push(wb);
    Ok(keep.len() - 1)
}

/// one batched (M=2) matvec pipe per dp4a tensor; per-token M=1 pipes for
/// the generic f32 formats (weights read twice, ~2% of the model)
#[allow(clippy::too_many_arguments)]
fn add_matvec_b(
    gpu: &Gpu,
    sc: &Sidecar,
    tmatvecs: &[kernels::MatvecMeta],
    keep: &[Buf],
    pipes: &mut Vec<Pipe>,
    bmv: &mut HashMap<String, (usize, Vec<u8>, u32)>,
    i_dummy: usize,
    lanes: usize,
    name: &str,
    x: &[usize],
    q8: usize,
    sa: usize,
    out: &[usize],
) -> Result<()> {
    use kernels::{GEMV_SPV, IQ3_SPV, KQ_SPV, L4T_SPV, Pc, PcL4t};
    use quant::Canonical;
    let plan = kernels::Resident::plan(sc, name)?;
    let meta = tmatvecs
        .iter()
        .find(|m| m.name == name)
        .with_context(|| format!("trunk weights for {name}"))?;
    let (codes, params, tab) = (&meta.keep[0], &meta.keep[1], &meta.keep[2]);
    let k = plan.weights_per_row;
    let dummy = &keep[i_dummy];
    if cfg!(target_os = "macos")
        && (4..=16).contains(&lanes)
        && k % 256 == 0
        && matches!(
            plan.canonical,
            Canonical::Q2K
                | Canonical::Q3K
                | Canonical::Q4K
                | Canonical::Q5K
                | Canonical::Q6K
                | Canonical::Iq4Xs
                | Canonical::Iq2Xxs
                | Canonical::Iq2Xs
                | Canonical::Iq2S
                | Canonical::Iq3Xxs
                | Canonical::Iq3S
        )
    {
        let fmt: u32 = match plan.canonical {
            Canonical::Q2K => 2,
            Canonical::Q3K => 3,
            Canonical::Q4K => 5,
            Canonical::Q5K => 6,
            Canonical::Q6K => 7,
            Canonical::Iq4Xs => 14,
            Canonical::Iq2Xxs => 15,
            Canonical::Iq2Xs => 16,
            Canonical::Iq2S => 17,
            Canonical::Iq3Xxs => 18,
            _ => 19,
        };
        let mut binds: Vec<&Buf> = vec![codes, params, &keep[q8], &keep[sa], &keep[out[0]], tab];
        for m in 1..16 {
            binds.push(if m < out.len() { &keep[out[m]] } else { dummy });
        }
        let p = gpu.new_pipe(
            kernels::inkling::GEMM_KQ_SPV,
            &binds,
            16,
            128,
            &[(0, fmt), (1, plan.cb), (2, plan.pb), (3, 1)],
        )?;
        let pc = kernels::inkling::PcGemm {
            n_rows: plan.rows,
            n_blocks: k / 256,
            n_tok: lanes as u32,
            pad: 0,
        };
        pipes.push(p);
        bmv.insert(
            name.to_string(),
            (
                pipes.len() - 1,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(32),
            ),
        );
    } else if plan.use_kq
        || plan.use_l4t
        || matches!(plan.canonical, Canonical::Iq3Xxs | Canonical::Iq3S)
        || (cfg!(target_os = "macos")
            && matches!(plan.canonical, Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S)
            && k % 256 == 0)
    {
        // M = lanes tokens per sweep (`o0..o7` supported up to M <= 8 on Metal 4!)
        let mspec = lanes as u32;
        if std::env::var_os("QWEN_MV_DEBUG").is_some() {
            eprintln!("add_matvec_b {name}: canonical={:?} mspec={mspec} rows={} k={}", plan.canonical, plan.rows, k);
        }
        let (spv, specs, extra): (&[u8], Vec<(u32, u32)>, Vec<&Buf>) = match plan.canonical {
            Canonical::Iq4Xs => (L4T_SPV, vec![(0, mspec)], vec![dummy]),
            Canonical::Iq2Xxs => (
                IQ3_SPV,
                vec![(0, 15), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![tab, dummy],
            ),
            Canonical::Iq2Xs => (
                IQ3_SPV,
                vec![(0, 16), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![tab, dummy],
            ),
            Canonical::Iq2S => (
                IQ3_SPV,
                vec![(0, 17), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![tab, dummy],
            ),
            Canonical::Iq3Xxs => (
                IQ3_SPV,
                vec![(0, 18), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![tab, dummy],
            ),
            Canonical::Iq3S => (
                IQ3_SPV,
                vec![(0, 19), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![tab, dummy],
            ),
            Canonical::Q3K => (
                KQ_SPV,
                vec![(0, 3), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![dummy],
            ),
            Canonical::Q4K => (
                KQ_SPV,
                vec![(0, 5), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![dummy],
            ),
            Canonical::Q5K => (
                KQ_SPV,
                vec![(0, 6), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![dummy],
            ),
            _ => (
                KQ_SPV,
                vec![(0, 7), (1, plan.cb), (2, plan.pb), (3, mspec)],
                vec![dummy],
            ),
        };
        let n_bind = lanes.max(4);
        // iq3 keeps its grid tables at binding 5, between o0 and o1;
        // unused out slots bind dummies / out[0]
        let binds: Vec<&Buf> = if spv.as_ptr() == IQ3_SPV.as_ptr() {
            let mut v = vec![codes, params, &keep[q8], &keep[sa], &keep[out[0]], extra[0]];
            for m in 1..n_bind {
                v.push(if m < out.len() { &keep[out[m]] } else { extra[1] });
            }
            v
        } else {
            let mut v = vec![codes, params, &keep[q8], &keep[sa]];
            for m in 0..n_bind {
                v.push(if m < out.len() { &keep[out[m]] } else { &keep[out[0]] });
            }
            if n_bind <= 4 {
                v.push(&keep[out[0]]);
            }
            v
        };
        let p = gpu.new_pipe(spv, &binds, 8, 256, &specs)?;
        let pc = PcL4t {
            n_rows: plan.rows,
            n_blocks: (k / 256) as u32,
        };
        pipes.push(p);
        bmv.insert(
            name.to_string(),
            (
                pipes.len() - 1,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            ),
        );
    } else if plan.canonical == Canonical::Nvfp4 && k % 64 == 0 && meta.keep.len() >= 6 {
        let (z_ids, o_rw, o_ws) = (&meta.keep[3], &meta.keep[4], &meta.keep[5]);
        for m in 0..lanes {
            let p = kernels::inkling::pipe_nvfp4_id_m(
                gpu,
                1,
                codes,
                params,
                &keep[q8],
                &keep[sa],
                z_ids,
                o_ws,
                o_rw,
                &keep[out[m]],
            )?;
            let pc = kernels::inkling::PcNvfp4Id {
                n_rows: plan.rows,
                n_blocks64: k / 64,
                act_stride_u32: k / 4,
                sa_stride: k / 32,
                apply_rw: ((m as u32) + 1) << 8,
            };
            pipes.push(p);
            bmv.insert(
                format!("{name}#{m}"),
                (
                    pipes.len() - 1,
                    bytemuck::bytes_of(&pc).to_vec(),
                    plan.rows.div_ceil(8),
                ),
            );
        }
        bmv.insert(name.to_string(), (usize::MAX, vec![], 0));
    } else if (kernels::qwen4::canonical_misc_fmt(plan.canonical).is_some() || plan.canonical == Canonical::F32)
        && k % 32 == 0
    {
        let misc_fmt = kernels::qwen4::canonical_misc_fmt(plan.canonical)
            .unwrap_or(kernels::inkling::MISC_F32);
        let nb = if matches!(plan.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
            k / 32
        } else {
            k / plan.canonical.block_elems() as u32
        };
        // Note: `dummy` holds 0u32 at index 0 (`eid = 0`), and `apply_rw` low byte is 0 (`rwb` unused)!
        for m in 0..lanes {
            let p = kernels::inkling::pipe_id_misc_m_tab(
                gpu,
                misc_fmt,
                1,
                codes,
                params,
                &keep[q8],
                &keep[sa],
                dummy,
                dummy,
                &keep[out[m]],
                tab,
            )?;
            let pc = kernels::inkling::PcIdMisc {
                n_rows: plan.rows,
                n_blocks: nb,
                act_stride_u32: k / 4,
                sa_stride: k / 32,
                apply_rw: ((m as u32) + 1) << 8,
            };
            pipes.push(p);
            bmv.insert(
                format!("{name}#{m}"),
                (
                    pipes.len() - 1,
                    bytemuck::bytes_of(&pc).to_vec(),
                    plan.rows.div_ceil(8),
                ),
            );
        }
        bmv.insert(name.to_string(), (usize::MAX, vec![], 0));
    } else if matches!(plan.canonical, Canonical::F16 | Canonical::Bf16) && k % 4 == 0 {
        let one_row = plan.rows <= 264;
        let is_f16 = plan.canonical == Canonical::F16;
        let groups = if one_row { plan.rows } else { plan.rows.div_ceil(8) };
        let pushb = kernels::qwen4::q4_op_push(
            kernels::qwen4::Q4_OP_GEMV_BF16,
            plan.rows,
            k,
            one_row as u32,
            is_f16 as u32,
            0,
            0.0,
            0.0,
        );
        for m in 0..lanes {
            let p = kernels::qwen4::pipe_q4_op7(
                gpu,
                kernels::qwen4::Q4_OP_GEMV_BF16,
                1,
                codes,
                &keep[x[m]],
                &keep[out[m]],
                params,
                params,
                params,
                params,
            )?;
            pipes.push(p);
            bmv.insert(format!("{name}#{m}"), (pipes.len() - 1, pushb.clone(), groups));
        }
        bmv.insert(name.to_string(), (usize::MAX, vec![], 0));
    } else if cfg!(target_os = "macos") && plan.canonical == Canonical::Q8 && k % 32 == 0 {
        let pushb = elementwise::push(elementwise::GEMV_Q8_ROW, k / 32, 0.0, 0.0, 0, 0, 0);
        for m in 0..lanes {
            let p = Elem::new(gpu, codes, params, &keep[x[m]], dummy, &keep[out[m]])?.pipe;
            pipes.push(p);
            bmv.insert(format!("{name}#{m}"), (pipes.len() - 1, pushb.clone(), plan.rows));
        }
        bmv.insert(name.to_string(), (usize::MAX, vec![], 0));
    } else {
        for m in 0..lanes {
            let p = gpu.new_pipe(
                GEMV_SPV,
                &[
                    codes,
                    params,
                    &keep[x[m]],
                    &keep[out[m]],
                    dummy,
                    dummy,
                    tab,
                ],
                12,
                256,
                &[(0, plan.fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = Pc {
                n_rows: plan.rows,
                blocks_per_row: k / plan.we,
                weights_per_row: k,
            };
            pipes.push(p);
            bmv.insert(
                format!("{name}#{m}"),
                (
                    pipes.len() - 1,
                    bytemuck::bytes_of(&pc).to_vec(),
                    plan.rows.div_ceil(8),
                ),
            );
        }
        bmv.insert(name.to_string(), (usize::MAX, vec![], 0));
    }
    Ok(())
}

pub struct Verify {
    steps: Vec<Step>,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    /// lane count per sweep (3 for MTP verify, 4 for the prefill graph)
    pub lanes: usize,
    role: HashMap<String, Vec<usize>>,
    /// debug: run only the first N steps of the schedule
    pub debug_max_steps: Option<usize>,
    /// step count at each block boundary (h comparable to the plain graph)
    pub block_ends: Vec<usize>,
    /// named schedule positions for parity probes ("blk3.rope0" -> index)
    pub marks: HashMap<String, usize>,
    /// q8/sa buffer indices for the shared batch act planes (debug)
    pub q8_idx: HashMap<String, (usize, usize)>,
    i_h: Vec<usize>,
    i_argmax: Vec<usize>,
    /// trunk keep indices of the mutable shared state
    ssm: usize,
    conv_state: usize,
    /// verify keep indices of the post-token-m snapshots (lanes-1 levels)
    snap_ssm: Vec<usize>,
    snap_conv: Vec<usize>,
    #[allow(dead_code)]
    ssm_len: usize,
    conv_len: usize,
    ssm_blk_bytes: u64,
    conv_blk_bytes: u64,
    pub matvec_pipes: std::collections::HashSet<usize>,
    pub debug_only_matvecs: bool,
    steps_nosnap: Vec<Step>,
    delta_batch_pipe: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn build_verify(
    g: &Gguf,
    cfg: &Config,
    sc: &Sidecar,
    gpu: &Gpu,
    tkeep: &[Buf],
    tmatvecs: &[kernels::MatvecMeta],
    kv_idx: &[(usize, usize)],
    i_ssm: usize,
    i_conv_state: usize,
    ctx: u32,
    lanes: usize,
    fast_v8: bool,
) -> Result<Verify> {
    let l = lanes;
    let e = cfg.n_embd as usize;
    let ffn = cfg.n_ff as usize;
    let inner = cfg.value_dim() as usize;
    let cd = cfg.conv_dim() as usize;
    let kd = cfg.key_dim() as usize;
    let hd = cfg.head_dim as usize;
    let nh = cfg.head_count as usize;
    let nkv = cfg.head_count_kv as usize;
    let hv = cfg.dt_rank as usize;
    let sk = cfg.d_state as usize;
    let n_gdn = (0..cfg.block_count).filter(|i| cfg.block_kind(*i) == BlockKind::Gdn).count();
    let vocab = g
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .context("token_embd")?
        .dims[1] as usize;

    let mut keep: Vec<Buf> = Vec::new();

    fn alloc(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
        let b = gpu.alloc((n.max(1) * 4) as u64)?;
        keep.push(b);
        Ok(keep.len() - 1)
    }
    // per-token roles: index = role_base + m
    let roles: [(&str, usize); 21] = [
        ("h", e), ("xn", e), ("hnorm", e), ("y", e), ("qkv", cd),
        ("conv", cd), ("z", inner), ("gdn", inner), ("beta", hv), ("alpha", hv),
        ("gb", 2 * hv), ("qfull", 2 * nh * hd), ("qg", 2 * nh * hd),
        ("k", nkv * hd), ("v", nkv * hd), ("attn", nh * hd),
        ("gatef", ffn), ("upf", ffn), ("logits", vocab), ("argmax", 1),
        ("scores", nh * ctx as usize),
    ];
    let mut role = HashMap::new();
    for (name, len) in roles {
        let v: Vec<usize> = (0..l).map(|_| alloc(&mut keep, gpu, len).unwrap()).collect();
        role.insert(name.to_string(), v);
    }
    let r = |n: &str, m: usize| role[n][m];
    // shared [lanes][k] quantized activations
    let q8_xn = alloc(&mut keep, gpu, l * e / 4 + 4)?;
    let sa_xn = alloc(&mut keep, gpu, l * e / 32 + 4)?;
    let q8_gdn = alloc(&mut keep, gpu, l * inner / 4 + 4)?;
    let sa_gdn = alloc(&mut keep, gpu, l * inner / 32 + 4)?;
    let q8_hnorm = alloc(&mut keep, gpu, l * e / 4 + 4)?;
    let sa_hnorm = alloc(&mut keep, gpu, l * e / 32 + 4)?;
    let q8_ffnmid = alloc(&mut keep, gpu, l * ffn / 4 + 4)?;
    let sa_ffnmid = alloc(&mut keep, gpu, l * ffn / 32 + 4)?;
    let q8_attn = alloc(&mut keep, gpu, l * nh * hd / 4 + 4)?;
    let sa_attn = alloc(&mut keep, gpu, l * nh * hd / 32 + 4)?;
    let i_dummy = alloc(&mut keep, gpu, 4)?;
    gpu.write_buf(&keep[i_dummy], &[0u8; 16])?;
    let ssm_len = n_gdn * hv * sk * sk;
    let conv_len = n_gdn * 3 * cd;
    // `fast_v8` uses a single pre-step `snap_ssm[0]` (48.3 MB instead of 724 MB!) + compact `conv_hist` & `gb_hist`!
    let n_ssm_snaps = if fast_v8 { 1 } else { l.saturating_sub(1) };
    let snap_ssm: Vec<usize> = (0..n_ssm_snaps).map(|_| alloc(&mut keep, gpu, ssm_len).unwrap()).collect();
    let snap_conv: Vec<usize> = (0..l.saturating_sub(1)).map(|_| alloc(&mut keep, gpu, conv_len).unwrap()).collect();
    let i_conv_hist = if fast_v8 { alloc(&mut keep, gpu, n_gdn * l * cd)? } else { i_dummy };
    let i_gb_hist   = if fast_v8 { alloc(&mut keep, gpu, n_gdn * l * 2 * hv)? } else { i_dummy };
    let i_gdn_all   = if fast_v8 { alloc(&mut keep, gpu, l * inner)? } else { i_dummy };
    macro_rules! b {
        ($i:expr_2021) => {
            &keep[$i as usize]
        };
    }
    let tb = |i: usize| &tkeep[i];

    let mut pipes: Vec<Pipe> = Vec::new();
    let push = elementwise::push;
    let eps = cfg.rms_eps;

    // batched matvec pipe per tensor: shared weights from the trunk, one
    // M=2 sweep, per-token outs. Generic f32 formats get per-token M=1
    // pipes (weights read twice — they are ~2% of the model).
    let mut bmv = HashMap::<String, (usize, Vec<u8>, u32)>::new();
    // per-block pipes
    let mut rms_idx = HashMap::new();
    let mut post_idx = HashMap::new();
    let mut ab_idx = HashMap::new();
    let mut conv_idx = HashMap::new();
    let mut gated_idx = HashMap::new();
    let mut qnorm_idx = HashMap::new();
    let mut knorm_idx = HashMap::new();
    for il in 0..cfg.n_layer() {
        let w = dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?;
        let wi = wup(gpu, &mut keep, &w)?;
        let mut v = vec![0usize; l];
        for m in 0..l {
            let p = Elem::new(gpu, b!(r("h", m)), b!(q8_xn), b!(wi), b!(sa_xn), b!(r("xn", m)))?.pipe;
            v[m] = push_pipe(&mut pipes, p);
        }
        rms_idx.insert(il, v);
        let w = dequant_full(g, &cfg.ffn_norm(il))?;
        let wi = wup(gpu, &mut keep, &w)?;
        let mut v = vec![0usize; l];
        for m in 0..l {
            let p = Elem::new(gpu, b!(r("h", m)), b!(q8_hnorm), b!(wi), b!(sa_hnorm), b!(r("hnorm", m)))?.pipe;
            v[m] = push_pipe(&mut pipes, p);
        }
        post_idx.insert(il, v);
        match cfg.block_kind(il) {
            BlockKind::Gdn => {
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_qkv.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("qkv", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_gate.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("z", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ssm_beta.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("beta", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ssm_alpha.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("alpha", m)).collect::<Vec<_>>().as_slice())?;
                let dtb = dequant_full(g, &format!("blk.{il}.ssm_dt.bias"))?;
                let av = dequant_full(g, &format!("blk.{il}.ssm_a"))?;
                let iw = wup(gpu, &mut keep, &dtb)?;
                let iv = wup(gpu, &mut keep, &av)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let out_gb = if fast_v8 { i_gb_hist } else { r("gb", m) };
                    let p = Elem::new(gpu, b!(r("alpha", m)), b!(r("beta", m)), b!(iw), b!(iv), b!(out_gb))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                ab_idx.insert(il, v);
                let w = dequant_full(g, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let iw = wup(gpu, &mut keep, &w)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let snap_c = if fast_v8 && m + 1 < l { snap_conv[m] } else { i_dummy };
                    let out_c  = if fast_v8 { i_conv_hist } else { r("conv", m) };
                    let p = Elem::new(gpu, b!(r("qkv", m)), tb(i_conv_state), b!(iw), b!(snap_c), b!(out_c))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                conv_idx.insert(il, v);
                let w = dequant_full(g, &format!("blk.{il}.ssm_norm.weight"))?;
                let iw = wup(gpu, &mut keep, &w)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let in_gdn = if fast_v8 { i_gdn_all } else { r("gdn", m) };
                    let p = Elem::new(gpu, b!(in_gdn), b!(r("z", m)), b!(iw), b!(sa_gdn), b!(q8_gdn))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                gated_idx.insert(il, v);
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ssm_out.weight"), (0..l).map(|m| r("gdn", m)).collect::<Vec<_>>().as_slice(), q8_gdn, sa_gdn, (0..l).map(|m| r("y", m)).collect::<Vec<_>>().as_slice())?;
            }
            BlockKind::Attn => {
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_q.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("qfull", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_k.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("k", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_v.weight"), (0..l).map(|m| r("xn", m)).collect::<Vec<_>>().as_slice(), q8_xn, sa_xn, (0..l).map(|m| r("v", m)).collect::<Vec<_>>().as_slice())?;
                add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.attn_output.weight"), (0..l).map(|m| r("attn", m)).collect::<Vec<_>>().as_slice(), q8_attn, sa_attn, (0..l).map(|m| r("y", m)).collect::<Vec<_>>().as_slice())?;
                let qn = dequant_full(g, &format!("blk.{il}.attn_q_norm.weight"))?;
                let kn = dequant_full(g, &format!("blk.{il}.attn_k_norm.weight"))?;
                let iqw = wup(gpu, &mut keep, &qn)?;
                let ikw = wup(gpu, &mut keep, &kn)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let p = Elem::new(gpu, b!(r("qg", m)), b!(i_dummy), b!(iqw), b!(i_dummy), b!(i_dummy))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                qnorm_idx.insert(il, v);
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let p = Elem::new(gpu, b!(r("k", m)), b!(i_dummy), b!(ikw), b!(i_dummy), b!(i_dummy))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                knorm_idx.insert(il, v);
            }
            BlockKind::Mtp => {}
        }
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_gate.weight"), (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("gatef", m)).collect::<Vec<_>>().as_slice())?;
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_up.weight"), (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("upf", m)).collect::<Vec<_>>().as_slice())?;
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_down.weight"), (0..l).map(|m| r("gatef", m)).collect::<Vec<_>>().as_slice(), q8_ffnmid, sa_ffnmid, (0..l).map(|m| r("y", m)).collect::<Vec<_>>().as_slice())?;
    }
    let out_w_name = if sc.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, out_w_name, (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("logits", m)).collect::<Vec<_>>().as_slice())?;

    // shared per-token pipes
    let mut l2_idx = vec![0usize; l];
    let mut delta_idx = vec![0usize; l];
    let mut unsplit_idx = vec![0usize; l];
    let mut rope_idx = vec![0usize; l];
    let mut rope_k_idx = vec![0usize; l];
    let mut sigmul_idx = vec![0usize; l];
    let mut add_idx = vec![0usize; l];
    let mut silu_idx = vec![0usize; l];
    let mut argmax_idx = vec![0usize; l];
    let mut am1_idx = vec![0usize; l];
    let mut am2_idx = vec![0usize; l];
    let mut append_idx = HashMap::new();
    let mut attend_idx = HashMap::new();
    for m in 0..l {
        l2_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("conv", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        let snap_s = if !fast_v8 && m + 1 < l { snap_ssm[m] } else { i_dummy };
        delta_idx[m] = push_pipe(&mut pipes, kernels::delta_pipe_snap(gpu, b!(r("conv", m)), b!(r("conv", m)), b!(r("conv", m)), b!(r("gb", m)), tb(i_ssm), b!(r("gdn", m)), b!(snap_s))?);
        unsplit_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("qfull", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(r("qg", m)))?.pipe);
        rope_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("qg", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        rope_k_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("k", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        sigmul_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("attn", m)), b!(r("qg", m)), b!(i_dummy), b!(sa_attn), b!(q8_attn))?.pipe);
        add_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("h", m)), b!(r("y", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        silu_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("gatef", m)), b!(r("upf", m)), b!(i_dummy), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
        argmax_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("logits", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(r("argmax", m)))?.pipe);
        if fast_v8 {
            let av = alloc(&mut keep, gpu, 64)?;
            let ai = alloc(&mut keep, gpu, 64)?;
            am1_idx[m] = push_pipe(
                &mut pipes,
                kernels::inkling::pipe_ink_op_spec(gpu, kernels::inkling::OP_SOFTCAP_ARGMAX, b!(r("logits", m)), b!(av), b!(i_dummy), b!(ai), b!(i_dummy), b!(i_dummy))?,
            );
            am2_idx[m] = push_pipe(
                &mut pipes,
                kernels::inkling::pipe_ink_op_spec(gpu, kernels::inkling::OP_ARGMAX_REDUCE, b!(av), b!(i_dummy), b!(i_dummy), b!(ai), b!(r("argmax", m)), b!(i_dummy))?,
            );
        }
    }
    let delta_batch_pipe = if fast_v8 && sk == 128 {
        Some(push_pipe(
            &mut pipes,
            kernels::delta_pipe_snap(
                gpu,
                b!(i_conv_hist),
                b!(i_conv_hist),
                b!(i_conv_hist),
                b!(i_gb_hist),
                tb(i_ssm),
                b!(i_gdn_all),
                b!(snap_ssm[0]),
            )?,
        ))
    } else {
        None
    };
    let onw = dequant_full(g, "output_norm.weight")?;
    let i_onw = wup(gpu, &mut keep, &onw)?;
    let mut out_norm_idx = vec![0usize; l];
    for m in 0..l {
        let p = Elem::new(gpu, b!(r("h", m)), b!(q8_hnorm), b!(i_onw), b!(sa_hnorm), b!(r("hnorm", m)))?.pipe;
        out_norm_idx[m] = push_pipe(&mut pipes, p);
    }
    for (bi, (ikv, ivv)) in kv_idx.iter().enumerate() {
        let mut pa = vec![0usize; l];
        let mut pe = vec![0usize; l];
        for m in 0..l {
            pa[m] = push_pipe(&mut pipes, attn_pipe(gpu, b!(r("k", m)), b!(r("v", m)), tb(*ikv), tb(*ivv), b!(i_dummy), b!(r("scores", m)))?);
            pe[m] = push_pipe(&mut pipes, attn_pipe(gpu, b!(r("qg", m)), b!(r("v", m)), tb(*ikv), tb(*ivv), b!(r("attn", m)), b!(r("scores", m)))?);
        }
        append_idx.insert(bi, pa);
        attend_idx.insert(bi, pe);
    }

    // ---- schedule ----
    let scale = 1.0 / (hd as f32).sqrt();
    let e256 = e.div_ceil(256) as u32;
    let mut steps: Vec<Step> = Vec::new();
    let mut marks: HashMap<String, usize> = HashMap::new();
    let mut block_ends: Vec<usize> = Vec::new();
    let mut gdn_no = 0usize;
    let mut attn_no = 0usize;
    let mut matvec_pipes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (pi, _, _) in bmv.values() {
        if *pi != usize::MAX {
            matvec_pipes.insert(*pi);
        }
    }
    let mut steps_nosnap: Vec<Step> = Vec::new();
    let push_lane = |steps: &mut Vec<Step>, m: usize, pi: usize, p: Vec<u8>, g: u32| {
        if fast_v8 && m > 0 {
            steps.push(Step::FixedNoBar(pi, p, g));
        } else {
            steps.push(Step::Fixed(pi, p, g));
        }
    };
    let bstep = |steps: &mut Vec<Step>, name: &str| {
        let (pi, pushb, groups) = &bmv[name];
        if *pi != usize::MAX {
            steps.push(Step::Fixed(*pi, pushb.clone(), *groups));
        } else {
            for m in 0..l {
                let (pi, pushb, groups) = &bmv[&format!("{name}#{m}")];
                steps.push(Step::Fixed(*pi, pushb.clone(), *groups));
            }
        }
    };
    for il in 0..cfg.n_layer() {
        for m in 0..l {
            push_lane(
                &mut steps,
                m,
                rms_idx[&il][m],
                push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
                1,
            );
        }
        match cfg.block_kind(il) {
            BlockKind::Gdn => {
                let blk = gdn_no;
                gdn_no += 1;
                bstep(&mut steps, &format!("blk.{il}.attn_qkv.weight"));
                bstep(&mut steps, &format!("blk.{il}.attn_gate.weight"));
                bstep(&mut steps, &format!("blk.{il}.ssm_beta.weight"));
                bstep(&mut steps, &format!("blk.{il}.ssm_alpha.weight"));
                if fast_v8 {
                    for m in 0..l {
                        let gb_off = ((blk * l + m) * 2 * hv) as u32;
                        push_lane(
                            &mut steps,
                            m,
                            ab_idx[&il][m],
                            push(elementwise::ALPHA_BETA, 0, 0.0, 0.0, hv as u32, gb_off, 0),
                            hv.div_ceil(256) as u32,
                        );
                    }
                    for m in 0..l {
                        let save_m = (m + 1 < l) as u32;
                        let c_off  = ((blk * l + m) * cd) as u32;
                        let conv_a1 = (c_off << 1) | save_m;
                        let conv_push = push(elementwise::CONV, cd as u32, 0.0, 0.0, 4, conv_a1, (blk * 3 * cd) as u32);
                        steps.push(Step::Fixed(conv_idx[&il][m], conv_push, cd.div_ceil(256) as u32));
                    }
                    let dbi = delta_batch_pipe.expect("sk == 128 on Qwen3.5");
                    let eff_nk = cfg.n_group
                        | 0x8000_0000
                        | 0x4000_0000
                        | ((l as u32) << 16)
                        | ((l as u32) << 24);
                    let st_f16_bit = if cfg!(target_os = "macos")
                        && sk == 128
                        && std::env::var("LUNATIC_GDN_F32").ok().as_deref() != Some("1")
                    {
                        0x2000_0000u32
                    } else {
                        0u32
                    };
                    let dpush = bytemuck::bytes_of(&DeltaPush {
                        block: blk as u32,
                        s_v: (sk as u32) | st_f16_bit,
                        n_k_heads: eff_nk,
                        q_base: eps.to_bits(),
                        k_base: kd as u32,
                        v_base: ((2 * kd) as u32) | 0x8000_0000,
                    })
                    .to_vec();
                    steps.push(Step::Fixed(dbi, dpush, hv as u32));
                    for m in 0..l {
                        push_lane(
                            &mut steps,
                            m,
                            gated_idx[&il][m],
                            push(elementwise::GATED_NORM_QUANT, (m * inner) as u32, eps, 0.0, hv as u32, sk as u32, (m * inner) as u32),
                            hv as u32,
                        );
                    }
                } else {
                    for m in 0..l {
                        steps.push(Step::Fixed(
                            ab_idx[&il][m],
                            push(elementwise::ALPHA_BETA, 0, 0.0, 0.0, hv as u32, 0, 0),
                            hv.div_ceil(256) as u32,
                        ));
                        let conv_push = push(elementwise::CONV, cd as u32, 0.0, 0.0, 4, 0, (blk * 3 * cd) as u32);
                        steps.push(Step::Fixed(conv_idx[&il][m], conv_push.clone(), cd.div_ceil(256) as u32));
                        marks.insert(format!("b{il}.conv{m}"), steps.len());
                        if m + 1 < l {
                            steps.push(Step::CopyConv(blk, m as u32));
                        }
                        let l2q = push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, 0);
                        let l2k = push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, kd as u32);
                        steps.push(Step::Fixed(l2_idx[m], l2q, cfg.n_group));
                        steps.push(Step::Fixed(l2_idx[m], l2k, cfg.n_group));
                        let st_f16_bit = if cfg!(target_os = "macos")
                            && sk == 128
                            && std::env::var("LUNATIC_GDN_F32").ok().as_deref() != Some("1")
                        {
                            0x2000_0000u32
                        } else {
                            0u32
                        };
                        let dpush = bytemuck::bytes_of(&DeltaPush {
                            block: blk as u32, s_v: (sk as u32) | st_f16_bit, n_k_heads: cfg.n_group,
                            q_base: 0, k_base: kd as u32, v_base: (2 * kd) as u32,
                        }).to_vec();
                        steps.push(Step::Fixed(delta_idx[m], dpush.clone(), hv as u32));
                        marks.insert(format!("b{il}.delta{m}"), steps.len());
                        if m + 1 < l {
                            steps.push(Step::CopySsm(blk, m as u32));
                        }
                        steps.push(Step::Fixed(
                            gated_idx[&il][m],
                            push(elementwise::GATED_NORM_QUANT, 0, eps, 0.0, hv as u32, sk as u32, (m * inner) as u32),
                            hv as u32,
                        ));
                        marks.insert(format!("b{il}.gated{m}"), steps.len());
                    }
                }
                bstep(&mut steps, &format!("blk.{il}.ssm_out.weight"));
                marks.insert(format!("b{il}.ssmout"), steps.len());
            }
            BlockKind::Attn => {
                let bi = attn_no;
                attn_no += 1;
                bstep(&mut steps, &format!("blk.{il}.attn_q.weight"));
                if fast_v8 {
                    bstep(&mut steps, &format!("blk.{il}.attn_k.weight"));
                    bstep(&mut steps, &format!("blk.{il}.attn_v.weight"));
                    for m in 0..l {
                        push_lane(
                            &mut steps,
                            m,
                            unsplit_idx[m],
                            push(elementwise::UNSPLIT, (nh * hd) as u32, 0.0, 0.0, 0, hd as u32, 0),
                            (nh * hd).div_ceil(256) as u32,
                        );
                    }
                    for m in 0..l {
                        push_lane(
                            &mut steps,
                            m,
                            qnorm_idx[&il][m],
                            push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0),
                            nh as u32,
                        );
                    }
                    for m in 0..l {
                        steps.push(Step::FixedNoBar(
                            knorm_idx[&il][m],
                            push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                            nkv as u32,
                        ));
                    }
                    for m in 0..l {
                        steps.push(Step::Dyn(rope_idx[m], nh as u32, Dyn::RopeQ, m as u32));
                        steps.push(Step::Dyn(rope_k_idx[m], nkv as u32, Dyn::RopeK, m as u32));
                        steps.push(Step::Dyn(append_idx[&bi][m], (nkv * hd / 256) as u32, Dyn::Append, m as u32));
                        steps.push(Step::Dyn(attend_idx[&bi][m], nh as u32, Dyn::Attend, m as u32));
                    }
                    for m in 0..l {
                        push_lane(
                            &mut steps,
                            m,
                            sigmul_idx[m],
                            push(elementwise::SIGMUL_QUANT, (nh * hd) as u32, 0.0, 0.0, (m * nh * hd) as u32, 0, (nh * hd) as u32),
                            (nh * hd).div_ceil(256) as u32,
                        );
                    }
                } else {
                    for m in 0..l {
                        steps.push(Step::Fixed(
                            unsplit_idx[m],
                            push(elementwise::UNSPLIT, (nh * hd) as u32, 0.0, 0.0, 0, hd as u32, 0),
                            (nh * hd).div_ceil(256) as u32,
                        ));
                        steps.push(Step::Fixed(
                            qnorm_idx[&il][m],
                            push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0),
                            nh as u32,
                        ));
                        steps.push(Step::Dyn(rope_idx[m], nh as u32, Dyn::RopeQ, m as u32));
                    }
                    bstep(&mut steps, &format!("blk.{il}.attn_k.weight"));
                    bstep(&mut steps, &format!("blk.{il}.attn_v.weight"));
                    for m in 0..l {
                        steps.push(Step::Fixed(
                            knorm_idx[&il][m],
                            push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                            nkv as u32,
                        ));
                        steps.push(Step::Dyn(rope_k_idx[m], nkv as u32, Dyn::RopeK, m as u32));
                        steps.push(Step::Dyn(append_idx[&bi][m], (nkv * hd / 256) as u32, Dyn::Append, m as u32));
                        steps.push(Step::Dyn(attend_idx[&bi][m], nh as u32, Dyn::Attend, m as u32));
                        steps.push(Step::Fixed(
                            sigmul_idx[m],
                            push(elementwise::SIGMUL_QUANT, (nh * hd) as u32, 0.0, 0.0, (m * nh * hd) as u32, 0, (nh * hd) as u32),
                            (nh * hd).div_ceil(256) as u32,
                        ));
                    }
                }
                bstep(&mut steps, &format!("blk.{il}.attn_output.weight"));
            }
            BlockKind::Mtp => {}
        }
        for m in 0..l {
            push_lane(&mut steps, m, add_idx[m], push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256);
        }
        for m in 0..l {
            push_lane(
                &mut steps,
                m,
                post_idx[&il][m],
                push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
                1,
            );
        }
        marks.insert(format!("b{il}.post1"), steps.len());
        bstep(&mut steps, &format!("blk.{il}.ffn_gate.weight"));
        bstep(&mut steps, &format!("blk.{il}.ffn_up.weight"));
        marks.insert(format!("b{il}.ffnup"), steps.len());
        for m in 0..l {
            push_lane(
                &mut steps,
                m,
                silu_idx[m],
                push(elementwise::SILU_MUL_QUANT, ffn as u32, 0.0, 0.0, (m * ffn) as u32, 0, 0),
                ffn.div_ceil(256) as u32,
            );
            marks.insert(format!("b{il}.silu{m}"), steps.len());
        }
        bstep(&mut steps, &format!("blk.{il}.ffn_down.weight"));
        marks.insert(format!("b{il}.ffndown"), steps.len());
        for m in 0..l {
            push_lane(&mut steps, m, add_idx[m], push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256);
        }
        block_ends.push(steps.len());
        marks.insert(format!("b{il}.end"), steps.len());
    }
    for m in 0..l {
        push_lane(
            &mut steps,
            m,
            out_norm_idx[m],
            push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
            1,
        );
    }
    bstep(&mut steps, out_w_name);
    if fast_v8 {
        for m in 0..l {
            push_lane(
                &mut steps,
                m,
                am1_idx[m],
                kernels::inkling::ink_op_push(kernels::inkling::OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0),
                64,
            );
        }
        for m in 0..l {
            push_lane(
                &mut steps,
                m,
                am2_idx[m],
                kernels::inkling::ink_op_push(kernels::inkling::OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0),
                1,
            );
        }
    } else {
        for m in 0..l {
            steps.push(Step::Fixed(argmax_idx[m], push(elementwise::ARGMAX, vocab as u32, 0.0, 0.0, 0, 0, 0), 1));
        }
    }
    let _ = scale;
    if fast_v8 {
        let conv_pipes: std::collections::HashSet<usize> = conv_idx.values().flat_map(|v| v.iter().copied()).collect();
        let mut delta_pipes: std::collections::HashSet<usize> = delta_idx.iter().copied().collect();
        if let Some(dbi) = delta_batch_pipe {
            delta_pipes.insert(dbi);
        }
        steps_nosnap = steps
            .iter()
            .map(|st| match st {
                Step::Fixed(pi, pb, g) if conv_pipes.contains(pi) => {
                    let mut p2 = pb.clone();
                    if p2.len() >= 24 {
                        let a1 = u32::from_le_bytes([p2[20], p2[21], p2[22], p2[23]]) & !1u32;
                        p2[20..24].copy_from_slice(&a1.to_le_bytes());
                    }
                    Step::Fixed(*pi, p2, *g)
                }
                Step::Fixed(pi, pb, g) if delta_pipes.contains(pi) => {
                    let mut p2 = pb.clone();
                    if p2.len() >= 24 {
                        let vb = u32::from_le_bytes([p2[20], p2[21], p2[22], p2[23]]) & 0x3FFF_FFFF;
                        p2[20..24].copy_from_slice(&vb.to_le_bytes());
                    }
                    Step::Fixed(*pi, p2, *g)
                }
                other => other.clone(),
            })
            .collect();
    }

    let mut q8_idx = HashMap::new();
    q8_idx.insert("xn".to_string(), (q8_xn, sa_xn));
    q8_idx.insert("gdn".to_string(), (q8_gdn, sa_gdn));
    q8_idx.insert("hnorm".to_string(), (q8_hnorm, sa_hnorm));
    q8_idx.insert("ffnmid".to_string(), (q8_ffnmid, sa_ffnmid));
    q8_idx.insert("attn".to_string(), (q8_attn, sa_attn));
    Ok(Verify {
        lanes: l,
        steps,
        pipes,
        keep,
        role: role.clone(),
        debug_max_steps: None,
        block_ends,
        marks,
        q8_idx,
        i_h: (0..l).map(|m| r("h", m)).collect(),
        i_argmax: (0..l).map(|m| r("argmax", m)).collect(),
        ssm: i_ssm,
        conv_state: i_conv_state,
        snap_ssm,
        snap_conv,
        ssm_len,
        conv_len,
        ssm_blk_bytes: (hv
            * sk
            * sk
            * if cfg!(target_os = "macos")
                && sk == 128
                && std::env::var("LUNATIC_GDN_F32").ok().as_deref() != Some("1")
            {
                2
            } else {
                4
            }) as u64,
        conv_blk_bytes: (3 * cd * 4) as u64,
        matvec_pipes,
        debug_only_matvecs: false,
        steps_nosnap,
        delta_batch_pipe,
    })
}

// ==================== MTP draft graph ====================
// The MTP block (blk.64) proposes one token ahead of the trunk:
//   eh_proj @ [RMS(emb, enorm) | RMS(h, hnorm)]  (e_norm FIRST)
//   -> attention block with its own KV (q|gate interleave, q/k head norms,
//      rope at the draft position, sigmoid gate)
//   -> t_h_nextn = RMS(post_ffn, shared_head_norm)  (chains the next pass)
//   -> shared lm head -> argmax
// The draft only affects the ACCEPT RATE; output correctness comes from
// the verify pass, so this graph has no independent oracle.

pub struct MtpDraft {
    pub debug_max_steps: Option<usize>,
    /// pass A: through t_h_nextn (no lm head) — the chain step
    pub(crate) steps_a: Vec<Step>,
    /// pass B: full pass with lm head + argmax
    pub(crate) steps_b: Vec<Step>,
    /// pass C: like B but reads emb slot 2
    pub(crate) steps_c: Vec<Step>,
    pub pipes: Vec<Pipe>,
    pub keep: Vec<Buf>,
    pub i_h: usize,
    pub i_emb: usize,
    pub i_argmax: usize,
    pub i_concat: usize,
    pub q8_concat: usize,
    pub sa_concat: usize,
    /// the draft block's own attention KV (must reset between requests)
    pub i_kv: usize,
    pub i_vv: usize,
    pub kv_floats: usize,
}

fn mtp_wup(gpu: &Gpu, keep: &mut Vec<Buf>, g: &Gguf, name: &str) -> Result<usize> {
    let w = dequant_full(g, name)?;
    let wb = gpu.alloc(w.len() as u64 * 4)?;
    gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
    keep.push(wb);
    Ok(keep.len() - 1)
}

/// One draft matvec pipe. dp4a formats consume the quantized planes; the
/// generic path consumes f32 x. "output.weight" reuses the trunk's GPU
/// buffers (the trunk outlives the draft).
#[allow(clippy::too_many_arguments)]
fn add_draft_mv(
    gpu: &Gpu,
    sc: &Sidecar,
    tmatvecs: &[kernels::MatvecMeta],
    keep: &mut Vec<Buf>,
    pipes: &mut Vec<Pipe>,
    mvmeta: &mut HashMap<String, (usize, Vec<u8>, u32)>,
    i_dummy: usize,
    name: &str,
    xq: usize,
    xs: usize,
    x: usize,
    out: usize,
) -> Result<()> {
    use kernels::{GEMV_SPV, KQ_SPV, L4T_SPV, Pc, PcL4t};
    use quant::Canonical;
    let plan = kernels::Resident::plan(sc, name)?;
    let k = plan.weights_per_row;
    let is_dp4a = plan.use_kq || plan.canonical == Canonical::Iq4Xs;

    let (codes_ref, params_ref, tab_ref): (&Buf, &Buf, &Buf);
    if name == "output.weight" || name == "token_embd.weight" {
        let m: &kernels::MatvecMeta = tmatvecs
            .iter()
            .find(|m| m.name == name)
            .with_context(|| "trunk lm head weights")?;
        codes_ref = &m.keep[0];
        params_ref = &m.keep[1];
        tab_ref = &m.keep[2];
    } else {
        let e2 = sc.tensor(name).unwrap().clone();
        let codes = kernels::upload_sidecar_stream(gpu, sc, e2.codes_off, sc.codes(&e2))?;
        let params = if e2.params_len > 0 {
            kernels::upload_sidecar_stream(gpu, sc, e2.params_off, sc.params(&e2))?
        } else {
            gpu.alloc(4)?
        };
        let tv = kernels::tables_u32();
        let tab = gpu.alloc(tv.len() as u64 * 4)?;
        gpu.write_buf(&tab, bytemuck::cast_slice(&tv))?;
        keep.push(codes);
        keep.push(params);
        keep.push(tab);
        let n = keep.len();
        codes_ref = &keep[n - 3];
        params_ref = &keep[n - 2];
        tab_ref = &keep[n - 1];
    }

    if is_dp4a {
        let fmt = match plan.canonical {
            Canonical::Q4K => 5,
            Canonical::Q5K => 6,
            _ => 7,
        };
        let (spv, specs): (&[u8], Vec<(u32, u32)>) = if plan.canonical == Canonical::Iq4Xs {
            (L4T_SPV, vec![])
        } else {
            (KQ_SPV, vec![(0, fmt), (1, plan.cb), (2, plan.pb)])
        };
        let p = gpu.new_pipe(
            spv,
            &[
                codes_ref,
                params_ref,
                &keep[xq],
                &keep[xs],
                &keep[out],
                &keep[i_dummy],
                &keep[i_dummy],
                &keep[i_dummy],
            ],
            8,
            256,
            &specs,
        )?;
        let pc = PcL4t {
            n_rows: plan.rows,
            n_blocks: (k / 256) as u32,
        };
        pipes.push(p);
        mvmeta.insert(
            name.to_string(),
            (
                pipes.len() - 1,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            ),
        );
    } else {
        let p = gpu.new_pipe(
            GEMV_SPV,
            &[
                codes_ref,
                params_ref,
                &keep[x],
                &keep[out],
                &keep[i_dummy],
                &keep[i_dummy],
                tab_ref,
            ],
            12,
            256,
            &[(0, plan.fmt), (1, plan.cb), (2, plan.pb)],
        )?;
        let pc = Pc {
            n_rows: plan.rows,
            blocks_per_row: k / plan.we,
            weights_per_row: k,
        };
        pipes.push(p);
        mvmeta.insert(
            name.to_string(),
            (
                pipes.len() - 1,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            ),
        );
    }
    Ok(())
}

/// Build the MTP draft graph. The two schedules share pipes; pass A stops
/// at t_h_nextn, pass B adds the lm head + argmax.
fn build_mtp(
    g: &Gguf,
    cfg: &Config,
    sc: &Sidecar,
    gpu: &Gpu,
    tmatvecs: &[kernels::MatvecMeta],
    ctx: u32,
) -> Result<MtpDraft> {
    if cfg.nextn_layers == 0 {
        return Ok(MtpDraft {
            debug_max_steps: None,
            steps_a: Vec::new(),
            steps_b: Vec::new(),
            steps_c: Vec::new(),
            pipes: Vec::new(),
            keep: Vec::new(),
            i_h: 0,
            i_emb: 0,
            i_argmax: 0,
            i_concat: 0,
            q8_concat: 0,
            sa_concat: 0,
            i_kv: 0,
            i_vv: 0,
            kv_floats: 0,
        });
    }
    let il = (cfg.block_count - cfg.nextn_layers) as usize;
    let e = cfg.n_embd as usize;
    let ffn = cfg.n_ff as usize;
    let hd = cfg.head_dim as usize;
    let nh = cfg.head_count as usize;
    let nkv = cfg.head_count_kv as usize;
    let vocab = g
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .context("token_embd")?
        .dims[1] as usize;

    let mut keep: Vec<Buf> = Vec::new();
    fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
        let b = gpu.alloc(bytes)?;
        keep.push(b);
        Ok(keep.len() - 1)
    }

    fn alloc(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
        let b = gpu.alloc((n * 4) as u64)?;
        keep.push(b);
        Ok(keep.len() - 1)
    }
    let i_h = alloc(&mut keep, gpu, e)?;
    let i_emb = alloc(&mut keep, gpu, 3 * e)?; // [3][e] emb plane
    let i_concat = alloc(&mut keep, gpu, 2 * e)?;
    let q8_concat = alloc(&mut keep, gpu, 2 * e / 4 + 4)?;
    let sa_concat = alloc(&mut keep, gpu, 2 * e / 32 + 4)?;
    let i_xn = alloc(&mut keep, gpu, e)?;
    let q8_xn = alloc(&mut keep, gpu, e / 4 + 4)?;
    let sa_xn = alloc(&mut keep, gpu, e / 32 + 4)?;
    let i_qfull = alloc(&mut keep, gpu, 2 * nh * hd)?;
    let i_qg = alloc(&mut keep, gpu, 2 * nh * hd)?;
    let i_k = alloc(&mut keep, gpu, nkv * hd)?;
    let i_v = alloc(&mut keep, gpu, nkv * hd)?;
    let i_attn = alloc(&mut keep, gpu, nh * hd)?;
    let q8_attn = alloc(&mut keep, gpu, nh * hd / 4 + 4)?;
    let sa_attn = alloc(&mut keep, gpu, nh * hd / 32 + 4)?;
    let i_y = alloc(&mut keep, gpu, e)?;
    let i_gatef = alloc(&mut keep, gpu, ffn)?;
    let i_upf = alloc(&mut keep, gpu, ffn)?;
    let q8_ffnmid = alloc(&mut keep, gpu, ffn / 4 + 4)?;
    let sa_ffnmid = alloc(&mut keep, gpu, ffn / 32 + 4)?;
    let q8_head = alloc(&mut keep, gpu, e / 4 + 4)?;
    let sa_head = alloc(&mut keep, gpu, e / 32 + 4)?;
    let i_logits = alloc(&mut keep, gpu, vocab)?;
    let i_argmax = alloc(&mut keep, gpu, 1)?;
    let i_scores = alloc(&mut keep, gpu, nh * ctx as usize)?;
    let i_kv = alloc_bytes(&mut keep, gpu, (ctx as usize * nkv * hd * 2) as u64)?;
    let i_vv = alloc_bytes(&mut keep, gpu, (ctx as usize * nkv * hd * 2) as u64)?;
    let i_dummy = alloc(&mut keep, gpu, 4)?;
    gpu.write_buf(&keep[i_dummy], &[0u8; 16])?;
    macro_rules! b {
        ($i:expr_2021) => {
            &keep[$i as usize]
        };
    }

    let mut pipes: Vec<Pipe> = Vec::new();
    let push = elementwise::push;
    let eps = cfg.rms_eps;

    let w_enorm = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.nextn.enorm.weight"))?;
    let w_hnorm = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.nextn.hnorm.weight"))?;
    let w_anorm = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.attn_norm.weight"))?;
    let w_qn = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.attn_q_norm.weight"))?;
    let w_kn = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.attn_k_norm.weight"))?;
    let w_pnorm = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.post_attention_norm.weight"))?;
    let w_shn = mtp_wup(gpu, &mut keep, g, &format!("blk.{il}.nextn.shared_head_norm.weight"))?;

    let mut mvmeta: HashMap<String, (usize, Vec<u8>, u32)> = HashMap::new();
    for (name, xq, xs, x, out) in [
        (format!("blk.{il}.nextn.eh_proj.weight"), q8_concat, sa_concat, i_concat, i_h),
        (format!("blk.{il}.attn_q.weight"), q8_xn, sa_xn, i_xn, i_qfull),
        (format!("blk.{il}.attn_k.weight"), q8_xn, sa_xn, i_xn, i_k),
        (format!("blk.{il}.attn_v.weight"), q8_xn, sa_xn, i_xn, i_v),
        (format!("blk.{il}.attn_output.weight"), q8_attn, sa_attn, i_attn, i_y),
        (format!("blk.{il}.ffn_gate.weight"), q8_head, sa_head, i_h, i_gatef),
        (format!("blk.{il}.ffn_up.weight"), q8_head, sa_head, i_h, i_upf),
        (format!("blk.{il}.ffn_down.weight"), q8_ffnmid, sa_ffnmid, i_gatef, i_y),
        (if sc.tensor("output.weight").is_some() { "output.weight".to_string() } else { "token_embd.weight".to_string() }, q8_head, sa_head, i_h, i_logits),
    ] {
        add_draft_mv(gpu, sc, tmatvecs, &mut keep, &mut pipes, &mut mvmeta, i_dummy, &name, xq, xs, x, out)?;
    }

    let p_e = push_pipe(&mut pipes, Elem::new(gpu, b!(i_emb), b!(q8_concat), b!(w_enorm), b!(sa_concat), b!(i_concat))?.pipe);
    // passes B and C read emb slots 1 and 2 via the A offset — allows one
    // batched upload for A+B before the d2 readback
    let p_e2 = push_pipe(&mut pipes, Elem::new(gpu, b!(i_emb), b!(q8_concat), b!(w_enorm), b!(sa_concat), b!(i_concat))?.pipe);
    let p_e3 = push_pipe(&mut pipes, Elem::new(gpu, b!(i_emb), b!(q8_concat), b!(w_enorm), b!(sa_concat), b!(i_concat))?.pipe);
    let p_h = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(q8_concat), b!(w_hnorm), b!(sa_concat), b!(i_concat))?.pipe);
    let p_anorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(q8_xn), b!(w_anorm), b!(sa_xn), b!(i_xn))?.pipe);
    let p_unsplit = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qfull), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_qg))?.pipe);
    let p_qnorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qg), b!(i_dummy), b!(w_qn), b!(i_dummy), b!(i_dummy))?.pipe);
    let p_knorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_k), b!(i_dummy), b!(w_kn), b!(i_dummy), b!(i_dummy))?.pipe);
    let p_rope = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qg), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
    let p_ropek = push_pipe(&mut pipes, Elem::new(gpu, b!(i_k), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
    let p_append = push_pipe(&mut pipes, attn_pipe(gpu, b!(i_k), b!(i_v), b!(i_kv), b!(i_vv), b!(i_dummy), b!(i_scores))?);
    let p_attend = push_pipe(&mut pipes, attn_pipe(gpu, b!(i_qg), b!(i_v), b!(i_kv), b!(i_vv), b!(i_attn), b!(i_scores))?);
    let p_sigmul = push_pipe(&mut pipes, Elem::new(gpu, b!(i_attn), b!(i_qg), b!(i_dummy), b!(sa_attn), b!(q8_attn))?.pipe);
    let p_add = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(i_y), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
    let p_pnorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(q8_head), b!(w_pnorm), b!(sa_head), b!(i_h))?.pipe);
    let p_silu = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_upf), b!(i_dummy), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
    let p_shn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(q8_head), b!(w_shn), b!(sa_head), b!(i_h))?.pipe);
    let p_argmax = push_pipe(&mut pipes, Elem::new(gpu, b!(i_logits), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_argmax))?.pipe);

    let mv = |steps: &mut Vec<Step>, name: &str| {
        let (pi, pb, gr) = &mvmeta[name];
        steps.push(Step::Fixed(*pi, pb.clone(), *gr));
    };
    let steps_a = {
        let mut st: Vec<Step> = Vec::new();
        st.push(Step::Fixed(p_e, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1));
        // h_norm: src/O offset e (a1); dbase 0 — the src offset already
        // carries the concat-plane position
        st.push(Step::Fixed(p_h, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, e as u32, 0), 1));
        mv(&mut st, &format!("blk.{il}.nextn.eh_proj.weight"));
        st.push(Step::Fixed(p_anorm, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1));
        mv(&mut st, &format!("blk.{il}.attn_q.weight"));
        st.push(Step::Fixed(p_unsplit, push(elementwise::UNSPLIT, (nh * hd) as u32, 0.0, 0.0, 0, hd as u32, 0), (nh * hd).div_ceil(256) as u32));
        st.push(Step::Fixed(p_qnorm, push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0), nh as u32));
        st.push(Step::Dyn(p_rope, nh as u32, Dyn::RopeQ, 0));
        mv(&mut st, &format!("blk.{il}.attn_k.weight"));
        mv(&mut st, &format!("blk.{il}.attn_v.weight"));
        st.push(Step::Fixed(p_knorm, push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0), nkv as u32));
        st.push(Step::Dyn(p_ropek, nkv as u32, Dyn::RopeK, 0));
        st.push(Step::Dyn(p_append, (nkv * hd / 256) as u32, Dyn::Append, 0));
        st.push(Step::Dyn(p_attend, nh as u32, Dyn::Attend, 0));
        st.push(Step::Fixed(p_sigmul, push(elementwise::SIGMUL_QUANT, (nh * hd) as u32, 0.0, 0.0, 0, 0, (nh * hd) as u32), (nh * hd).div_ceil(256) as u32));
        mv(&mut st, &format!("blk.{il}.attn_output.weight"));
        st.push(Step::Fixed(p_add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e.div_ceil(256) as u32));
        st.push(Step::Fixed(p_pnorm, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1));
        mv(&mut st, &format!("blk.{il}.ffn_gate.weight"));
        mv(&mut st, &format!("blk.{il}.ffn_up.weight"));
        st.push(Step::Fixed(p_silu, push(elementwise::SILU_MUL_QUANT, ffn as u32, 0.0, 0.0, 0, 0, 0), ffn.div_ceil(256) as u32));
        mv(&mut st, &format!("blk.{il}.ffn_down.weight"));
        st.push(Step::Fixed(p_add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e.div_ceil(256) as u32));
        st.push(Step::Fixed(p_shn, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1));
        st
    };
    let mut steps_b = steps_a.clone();
    steps_b[0] = Step::Fixed(p_e2, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, e as u32), 1);
    let out_w_name = if sc.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
    mv(&mut steps_b, out_w_name);
    steps_b.push(Step::Fixed(p_argmax, push(elementwise::ARGMAX, vocab as u32, 0.0, 0.0, 0, 0, 0), 1));
    let mut steps_c = steps_b.clone();
    steps_c[0] = Step::Fixed(p_e3, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, (2 * e) as u32), 1);

    Ok(MtpDraft {
        debug_max_steps: None,
        steps_a,
        steps_b,
        steps_c,
        i_kv,
        i_vv,
        kv_floats: ctx as usize * nkv * hd,
        pipes,
        keep,
        i_h,
        i_emb,
        i_argmax,
        i_concat,
        q8_concat,
        sa_concat,
    })
}

impl GpuDecode {
    /// Two tokens through the B=2 verify graph. `pos` is the position of
    /// tokens[0]; tokens[1] lands at pos+1. Returns both greedy choices.
    pub fn verify_step(&self, gpu: &Gpu, g: &Gguf, tokens: &[u32; 3], pos: u32) -> Result<([u32; 3], f64)> {
        let (v, secs) = self.verify_run(gpu, g, &self.v, tokens, pos)?;
        Ok(([v[0], v[1], v[2]], secs))
    }

    pub fn verify8_step(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        pos: u32,
        save_backup: bool,
    ) -> Result<(Vec<u32>, f64)> {
        let v8 = self.v8.as_ref().context("v8 only enabled on Metal 4")?;
        let sched = if !save_backup && !v8.steps_nosnap.is_empty() {
            &v8.steps_nosnap
        } else {
            &v8.steps
        };
        self.verify_run_steps(gpu, g, v8, sched, tokens, pos)
    }

    pub fn reject8_restore(&self, gpu: &Gpu, accepted_lanes: usize) -> Result<()> {
        let v8 = self.v8.as_ref().context("v8 only enabled on Metal 4")?;
        if accepted_lanes == 0 || accepted_lanes >= v8.lanes {
            return Ok(());
        }
        if let Some(dbi) = v8.delta_batch_pipe {
            let n_gdn = (0..self.cfg.block_count)
                .filter(|i| self.cfg.block_kind(*i) == BlockKind::Gdn)
                .count();
            let kd = self.cfg.key_dim() as u32;
            let hv = self.cfg.dt_rank;
            let sk = self.cfg.d_state;
            let eff_nk = self.cfg.n_group
                | 0x8000_0000
                | 0x4000_0000
                | ((accepted_lanes as u32) << 16)
                | ((v8.lanes as u32) << 24);
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(n_gdn);
            let st_f16_bit = if self.gdn_f16 { 0x2000_0000u32 } else { 0u32 };
            for blk in 0..n_gdn {
                pushes.push(
                    bytemuck::bytes_of(&DeltaPush {
                        block: blk as u32,
                        s_v: sk | st_f16_bit,
                        n_k_heads: eff_nk,
                        q_base: self.cfg.rms_eps.to_bits(),
                        k_base: kd,
                        v_base: (2 * kd) | 0x4000_0000,
                    })
                    .to_vec(),
                );
            }
            let mut items: Vec<vk::Item> = Vec::with_capacity(1 + n_gdn);
            items.push(vk::Item::Copy(
                &v8.keep[v8.snap_conv[accepted_lanes - 1]],
                0,
                &self.keep[v8.conv_state],
                0,
                (v8.conv_len * 4) as u64,
            ));
            for p in &pushes {
                items.push(vk::Item::Dispatch2(&v8.pipes[dbi], p, hv, 1, false));
            }
            let _ = gpu.run_items(&items, 1)?;
            return Ok(());
        }
        self.restore_level(gpu, v8, (accepted_lanes - 1) as u32)
    }

    /// run one sweep of `v` (any lane count) over `tokens` at `pos`
    pub fn verify_run(&self, gpu: &Gpu, g: &Gguf, v: &Verify, tokens: &[u32], pos: u32) -> Result<(Vec<u32>, f64)> {
        self.verify_run_steps(gpu, g, v, &v.steps, tokens, pos)
    }

    fn verify_run_steps(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        v: &Verify,
        sched: &[Step],
        tokens: &[u32],
        pos: u32,
    ) -> Result<(Vec<u32>, f64)> {
        let e = self.cfg.n_embd as usize;
        anyhow::ensure!(tokens.len() == v.lanes, "{} lanes requested, graph has {}", tokens.len(), v.lanes);
        for (m, tok) in tokens.iter().enumerate() {
            let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
            let bytes = g.tensor_bytes("token_embd.weight")?;
            let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let blocks_per_row = e.div_ceil(be);
            let start = *tok as usize * blocks_per_row;
            let mut emb = vec![0f32; e];
            for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
                .chunks_exact(bb)
                .take(e.div_ceil(be))
                .enumerate()
            {
                quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
            }
            gpu.write_buf(&v.keep[v.i_h[m]], bytemuck::cast_slice(&emb))?;
        }

        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for st in sched {
            if let Step::Dyn(_, _, which, tok) = st {
                let pos = pos + tok;
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let limit = v.debug_max_steps.unwrap_or(sched.len());
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit);
        let mut prev_mv = false;
        let mut prev_rope_q = false;
        for st in sched.iter().take(limit) {
            match st {
                Step::Fixed(pi, pushb, groups) => {
                    let is_mv = v.matvec_pipes.contains(pi);
                    if v.debug_only_matvecs && !is_mv {
                        continue;
                    }
                    let bar = !(is_mv && prev_mv);
                    items.push(vk::Item::Dispatch2(&v.pipes[*pi], pushb, *groups, 1, bar));
                    prev_mv = is_mv;
                    prev_rope_q = false;
                }
                Step::FixedNoBar(pi, pushb, groups) => {
                    if v.debug_only_matvecs {
                        continue;
                    }
                    items.push(vk::Item::Dispatch2(&v.pipes[*pi], pushb, *groups, 1, false));
                    prev_mv = false;
                    prev_rope_q = false;
                }
                Step::Dyn(pi, groups, which, _) => {
                    if v.debug_only_matvecs {
                        continue;
                    }
                    let bar = !(matches!(which, Dyn::RopeK) && prev_rope_q);
                    items.push(vk::Item::Dispatch2(&v.pipes[*pi], &dyn_pushes[di], *groups, 1, bar));
                    di += 1;
                    prev_mv = false;
                    prev_rope_q = matches!(which, Dyn::RopeQ);
                }
                Step::CpuWave(..) => {
                    // the plain-graph-only handshake never appears in a
                    // verify schedule; skipping keeps this executor total
                }
                Step::CopySsm(blk, level) => {
                    let off = *blk as u64 * v.ssm_blk_bytes;
                    items.push(vk::Item::Copy(
                        &self.keep[v.ssm], off,
                        &self.v.keep[self.v.snap_ssm[*level as usize]], off,
                        v.ssm_blk_bytes,
                    ));
                }
                Step::CopyConv(blk, level) => {
                    let off = *blk as u64 * v.conv_blk_bytes;
                    items.push(vk::Item::Copy(
                        &self.keep[v.conv_state], off,
                        &self.v.keep[self.v.snap_conv[*level as usize]], off,
                        v.conv_blk_bytes,
                    ));
                }
            }
        }
        let secs = gpu.run_items(&items, 1)?;
        let mut out = Vec::with_capacity(v.lanes);
        let u32_argmax = cfg!(target_os = "macos") && !v.matvec_pipes.is_empty();
        for m in 0..v.lanes {
            if u32_argmax {
                let mut t = [0u32; 1];
                gpu.read_buf(&v.keep[v.i_argmax[m]], bytemuck::cast_slice_mut(&mut t))?;
                out.push(t[0]);
            } else {
                let mut t = [0f32; 1];
                gpu.read_buf(&v.keep[v.i_argmax[m]], bytemuck::cast_slice_mut(&mut t))?;
                out.push(t[0] as u32);
            }
        }
        Ok((out, secs))
    }

    /// read a verify role buffer for token `m` (debug parity probes)
    pub fn read_vrole(&self, gpu: &Gpu, name: &str, m: usize) -> Result<Vec<f32>> {
        self.read_prole(gpu, &self.v, name, m)
    }

    /// role read on an arbitrary verify graph (the M=4 prefill graph)
    pub fn read_prole(&self, gpu: &Gpu, v: &Verify, name: &str, m: usize) -> Result<Vec<f32>> {
        let idx = v.role[name][m];
        let len = if name == "qkv" || name == "conv" {
            self.cfg.conv_dim() as usize
        } else if name == "z" || name == "gdn" {
            self.cfg.value_dim() as usize
        } else if name == "gb" {
            2 * self.cfg.dt_rank as usize
        } else if name == "gatef" || name == "upf" {
            self.cfg.n_ff as usize
        } else if name == "qfull" || name == "qg" {
            2 * self.cfg.head_count as usize * self.cfg.head_dim as usize
        } else if name == "logits" {
            self.vocab() as usize
        } else {
            self.cfg.n_embd as usize
        };
        let mut out = vec![0f32; len];
        gpu.read_buf(&v.keep[idx], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// debug: raw q8 (u32 words, 4 int8 each) and per-32 scales for a role
    pub fn read_vq8(&self, gpu: &Gpu, role: &str, m: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let (qi, si) = self.v.q8_idx[role];
        let per: usize = match role {
            "xn" | "hnorm" => self.cfg.n_embd as usize,
            "gdn" => self.cfg.value_dim() as usize,
            "ffnmid" => self.cfg.n_ff as usize,
            _ => 2 * self.cfg.head_count as usize * self.cfg.head_dim as usize,
        };
        let words = per / 4;
        let mut raw = vec![0f32; 2 * words];
        gpu.read_buf(&self.v.keep[qi], bytemuck::cast_slice_mut(&mut raw))?;
        let q = raw[m * words..(m + 1) * words]
            .iter()
            .map(|f| f.to_bits())
            .collect();
        let mut sa = vec![0f32; 2 * per / 32];
        gpu.read_buf(&self.v.keep[si], bytemuck::cast_slice_mut(&mut sa))?;
        Ok((q, sa[m * per / 32..(m + 1) * per / 32].to_vec()))
    }

    /// restore the post-token-`level` state (reject path): one big copy per
    /// plane; the post buffers mirror the live planes block-for-block
    pub fn reject_restore(&self, gpu: &Gpu, level: u32) -> Result<()> {
        self.restore_level(gpu, &self.v, level)
    }

    /// restore trunk state from `v`'s post-token-`level` snapshot
    fn restore_level(&self, gpu: &Gpu, v: &Verify, level: u32) -> Result<()> {
        let ssm_bytes = self.keep[v.ssm].size.min(v.keep[v.snap_ssm[level as usize]].size);
        gpu.copy(&v.keep[v.snap_ssm[level as usize]], &self.keep[v.ssm], ssm_bytes)?;
        gpu.copy(&v.keep[v.snap_conv[level as usize]], &self.keep[v.conv_state], (v.conv_len * 4) as u64)?;
        Ok(())
    }

    /// One draft pass. `full` = pass B (lm head + argmax); pass A only
    /// advances t_h_nextn (the h buffer) for chaining.


    /// zero the draft's own attention KV (per-request reset; f16 bytes)
    pub fn reset_draft_kv(&self, gpu: &Gpu) -> Result<()> {
        if self.mtp.keep.is_empty() || self.mtp.kv_floats == 0 {
            return Ok(());
        }
        let zeros = vec![0u8; self.mtp.kv_floats * 2];
        gpu.write_buf(&self.mtp.keep[self.mtp.i_kv], &zeros)?;
        gpu.write_buf(&self.mtp.keep[self.mtp.i_vv], &zeros)?;
        Ok(())
    }

    /// pass 0 = A (headless, emb slot 0), 1 = B (head, slot 1), 2 = C (head, slot 2)
    pub fn draft_step(&self, gpu: &Gpu, pass: u8, pos: u32) -> Result<Option<u32>> {
        let steps = match pass {
            0 => &self.mtp.steps_a,
            1 => &self.mtp.steps_b,
            _ => &self.mtp.steps_c,
        };
        let full = pass != 0;
        let limit = self.mtp.debug_max_steps.unwrap_or(steps.len());
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for st in steps.iter().take(limit) {
            if let Step::Dyn(_, _, which, _) = st {
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit);
        for st in steps.iter().take(limit) {
            match st {
                Step::Fixed(pi, pushb, groups) => {
                    items.push(vk::Item::Dispatch(&self.mtp.pipes[*pi], pushb, *groups));
                }
                Step::Dyn(pi, groups, _, _) => {
                    items.push(vk::Item::Dispatch(&self.mtp.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
                _ => {}
            }
        }
        gpu.run_items(&items, 1)?;
        if full {
            let mut t = vec![0f32; 1];
            gpu.read_buf(&self.mtp.keep[self.mtp.i_argmax], bytemuck::cast_slice_mut(&mut t))?;
            Ok(Some(t[0] as u32))
        } else {
            Ok(None)
        }
    }

    pub fn set_mtp_debug_limit(&mut self, n: usize) {
        self.mtp.debug_max_steps = Some(n);
    }

    pub fn read_mtp_buf(&self, gpu: &Gpu, which: &str) -> Result<Vec<f32>> {
        let (idx, len) = match which {
            "concat" => (self.mtp.i_concat, 2 * self.cfg.n_embd as usize),
            "h" => (self.mtp.i_h, self.cfg.n_embd as usize),
            "emb" => (self.mtp.i_emb, self.cfg.n_embd as usize),
            "q8_concat" => (self.mtp.q8_concat, 2 * self.cfg.n_embd as usize / 4),
            "sa_concat" => (self.mtp.sa_concat, 2 * self.cfg.n_embd as usize / 32),
            _ => anyhow::bail!("no mtp buffer {which}"),
        };
        let mut v = vec![0f32; len];
        gpu.read_buf(&self.mtp.keep[idx], bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    pub fn read_mtp_h(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.cfg.n_embd as usize];
        gpu.read_buf(&self.mtp.keep[self.mtp.i_h], bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    /// copy a trunk hidden (plain hnorm or v.hnorm[m]) into the draft's h in
    pub fn mtp_set_h(&self, gpu: &Gpu, src: &Buf) -> Result<()> {
        gpu.copy(src, &self.mtp.keep[self.mtp.i_h], (self.cfg.n_embd * 4) as u64)?;
        Ok(())
    }

    /// dequant embedding rows for tokens[start..] into one host buffer and
    /// upload once into plane slots [start..] — one transfer for the batch
    pub fn mtp_set_emb_batch(&self, gpu: &Gpu, g: &Gguf, tokens: &[u32], start: usize) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let blocks_per_row = e.div_ceil(be);
        let mut rows = vec![0f32; tokens.len() * e];
        for (r, tok) in tokens.iter().enumerate() {
            let start_b = *tok as usize * blocks_per_row;
            for (i, src) in bytes[start_b * bb..(start_b + blocks_per_row) * bb]
                .chunks_exact(bb)
                .take(e.div_ceil(be))
                .enumerate()
            {
                quant::dequant_block(canon, src, &mut rows[r * e + i * be..r * e + (i + 1) * be]);
            }
        }
        gpu.write_buf_at(
            &self.mtp.keep[self.mtp.i_emb],
            (start * e * 4) as u64,
            bytemuck::cast_slice(&rows),
        )?;
        Ok(())
    }

    /// dequant an embedding row into the draft's emb buffer (slot 0)
    pub fn mtp_set_emb(&self, gpu: &Gpu, g: &Gguf, token: u32) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let blocks_per_row = e.div_ceil(be);
        let start = token as usize * blocks_per_row;
        let mut emb = vec![0f32; e];
        for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
            .chunks_exact(bb)
            .take(e.div_ceil(be))
            .enumerate()
        {
            quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
        }
        gpu.write_buf(&self.mtp.keep[self.mtp.i_emb], bytemuck::cast_slice(&emb))?;
        Ok(())
    }

    pub fn trunk_hnorm_buf(&self) -> &Buf {
        &self.keep[self.role_idx["hnorm"].0]
    }

    pub fn v_hnorm_buf(&self, m: usize) -> &Buf {
        let idx = self.v.role["hnorm"][m];
        &self.v.keep[idx]
    }

    /// always-carry MTP loop: every iteration processes [pending, draft]
    /// through the B=2 verify sweep; accept when the chained MTP proposal
    /// matches the trunk's own choice. Returns (tokens, accepted_2x, secs).
    pub fn mtp_generate(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        prompt: &[u32],
        n_gen: usize,
    ) -> Result<(Vec<u32>, usize, usize, f64)> {
        self.mtp_generate_stream(gpu, g, prompt, n_gen, None, &mut |_| true)
    }

    /// MTP generation with optional sampling and a per-token sink.
    ///
    /// Sampling (when `sample` is Some) happens once per iteration at the
    /// accept boundary, from the verify lane's full logits — the output
    /// tokens are drawn from the target's distribution at their exact
    /// positions, but interior accept-group tokens between boundary
    /// samples remain greedy-verified. Full per-token residual sampling
    /// (Leviathan-style stochastic verification) is the follow-up.
    /// The sink sees every emitted token; returning false stops generation.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_generate_stream(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        prompt: &[u32],
        n_gen: usize,
        sample: Option<(&sample::SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, usize, usize, f64)> {
        if sample.is_some_and(|(cfg, _)| cfg.has_presence_penalty()) {
            let t0 = std::time::Instant::now();
            let out = self.generate_stream_mm(
                gpu,
                g,
                &[crate::vision::InputSegment::Text(prompt)],
                n_gen,
                sample,
                sink,
            )?;
            let n = out.len();
            return Ok((out, 0, n, t0.elapsed().as_secs_f64()));
        }
        // batched prefill: prompt chunks of 3 through the B=3 verify graph
        // (one weight sweep per chunk); padded tails roll back via the
        // reject-restore levels. One headless MTP pass per position fills
        // the draft block's own KV.
        let mut pending = 0u32;
        let mut last_tok = *prompt.last().context("empty prompt")?;
        let mut pos = prompt.len() as u32 - 1; // position of last_tok
        let mut ppos = 0usize;
        // h_src: 0 = trunk hnorm, else lane h_src-1; h_prefill says that
        // lane lives in the prefill (M=4) graph rather than the M=3 verify
        let mut h_src: u8 = 0;
        for ch in prompt.chunks(3) {
            cancel::check()?;
            let l = ch.len();
            let trio = [
                ch[0],
                if l > 1 { ch[1] } else { ch[0] },
                if l > 2 { ch[2] } else { ch[l - 1] },
            ];
            let (c, _) = self.verify_run(gpu, g, &self.v, &trio, ppos as u32)?;
            if l < 3 {
                self.restore_level(gpu, &self.v, (l - 1) as u32)?;
            }
            pending = c[l - 1];
            for m in 0..l {
                self.mtp_set_h(gpu, self.v_hnorm_buf(m))?;
                self.mtp_set_emb(gpu, g, trio[m])?;
                let _ = self.draft_step(gpu, 0, (ppos + m) as u32)?;
            }
            ppos += l;
            h_src = l as u8;
        }
        // h_src carries over from the prefill: 0 = plain hnorm,
        // 1..=3 = verify element (h_src - 1)
        let mut out: Vec<u32> = Vec::new();
        let mut accepted = 0usize;
        let mut iterations = 0usize;
        let mut t_draft = 0f64;
        let mut t_verify = 0f64;
        let mut t_reject = 0f64;
        let gen_t0 = std::time::Instant::now();
        while out.len() < n_gen {
            iterations += 1;
            // pass A: chain from (trunk hidden at pos, last committed token)
            let ta = std::time::Instant::now();
            let h = match h_src {
                0 => self.trunk_hnorm_buf(),
                n => self.v_hnorm_buf((n - 1) as usize),
            };
            self.mtp_set_h(gpu, h)?;
            // one transfer for passes A and B (slots 0/1)
            self.mtp_set_emb_batch(gpu, g, &[last_tok, pending], 0)?;
            let _ = self.draft_step(gpu, 0, pos)?;
            // pass B: propose the token after `pending`
            let d2 = self.draft_step(gpu, 1, pos + 1)?.context("draft argmax")?;
            // pass C: chain on (t_hB, emb(d2)), propose the token after d2
            self.mtp_set_emb_batch(gpu, g, &[d2], 2)?;
            let d3 = self.draft_step(gpu, 2, pos + 2)?.context("draft argmax")?;
            t_draft += ta.elapsed().as_secs_f64();
            // verify [pending, d2, d3]
            let tv = std::time::Instant::now();
            let ([l0, l1, l2], _) = self.verify_step(gpu, g, &[pending, d2, d3], pos + 1)?;
            t_verify += tv.elapsed().as_secs_f64();
            if std::env::var_os("QWEN_MTP_DEBUG").is_some() {
                eprintln!("iter {iterations}: pos={pos} pending={pending} d2={d2} d3={d3} l0={l0} l1={l1} l2={l2}");
            }
            let boundary = |lane: usize| -> Result<u32> {
                match sample {
                    None => Ok([l0, l1, l2][lane]),
                    Some((cfg, seed)) => {
                        let logits = self.read_vrole(gpu, "logits", lane)?;
                        let mut rng = sample::Rng::new(seed ^ (pos as u64 + lane as u64).wrapping_mul(0x9E3779B97F4A7C15));
                        Ok(sample::sample(&logits, cfg, &mut rng))
                    }
                }
            };
            if d2 != l0 {
                // commit only pending; state back to post-pending
                out.push(pending);
                if !sink(pending) { break; }
                last_tok = pending;
                pending = boundary(0)?;
                pos += 1;
                let tr = std::time::Instant::now();
                self.reject_restore(gpu, 0)?;
                t_reject += tr.elapsed().as_secs_f64();
                h_src = 1;
            } else if d3 != l1 {
                // commit pending + d2; state back to post-(pending,d2)
                out.push(pending);
                if !sink(pending) { break; }
                if out.len() < n_gen { out.push(d2); if !sink(d2) { break; } }
                accepted += 1;
                last_tok = d2;
                pending = boundary(1)?;
                pos += 2;
                let tr = std::time::Instant::now();
                self.reject_restore(gpu, 1)?;
                t_reject += tr.elapsed().as_secs_f64();
                h_src = 2;
            } else {
                // all three committed: state already advanced 3
                out.push(pending);
                if !sink(pending) { break; }
                if out.len() < n_gen { out.push(d2); if !sink(d2) { break; } }
                if out.len() < n_gen { out.push(d3); if !sink(d3) { break; } }
                accepted += 1;
                last_tok = d3;
                pending = boundary(2)?;
                pos += 3;
                h_src = 3;
            }
        }
        if std::env::var_os("QWEN_MTP_DEBUG").is_some() {
            eprintln!(
                "phases: draft {t_draft:.3}s, verify {t_verify:.3}s, reject {t_reject:.3}s, gen wall {gw:.3}s for {nt} tokens",
                nt = out.len(),
                gw = gen_t0.elapsed().as_secs_f64(),
            );
        }
        let gen_secs = gen_t0.elapsed().as_secs_f64();
        Ok((out, accepted, iterations, gen_secs))
    }

    /// Single-pass evaluation of `ids` returning `(final_step_logits[..vocab_size], cached_tokens=0)`.
    /// Uses 3-token batched `verify_run` chunks (~3x faster than 1-token steps) and reads the final lane's logits.
    pub fn eval_logits(&self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            anyhow::bail!("empty prompt");
        }
        self.reset_state(gpu)?;
        let mut ppos = 0usize;
        let mut last_lane = 0usize;
        for ch in ids.chunks(3) {
            cancel::check()?;
            let l = ch.len();
            let trio = [
                ch[0],
                if l > 1 { ch[1] } else { ch[0] },
                if l > 2 { ch[2] } else { ch[l - 1] },
            ];
            let _ = self.verify_run(gpu, g, &self.v, &trio, ppos as u32)?;
            if l < 3 {
                self.restore_level(gpu, &self.v, (l - 1) as u32)?;
            }
            last_lane = l - 1;
            ppos += l;
        }
        Ok((self.read_vrole(gpu, "logits", last_lane)?, 0))
    }

    fn verify_run_embds_mrope(
        &self,
        gpu: &Gpu,
        v: &Verify,
        embds: &[&[f32]; 3],
        kv_pos0: u32,
        mrope_pos: &[(u32, u32, u32); 3],
    ) -> Result<[u32; 3]> {
        for (m, emb) in embds.iter().enumerate() {
            gpu.write_buf(&v.keep[v.i_h[m]], bytemuck::cast_slice(emb))?;
        }
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for st in &v.steps {
            if let Step::Dyn(_, _, which, tok) = st {
                let kv_pos = kv_pos0 + tok;
                let (pt, py, px) = mrope_pos[*tok as usize];
                let a2_mrope = if py == pt && px == pt {
                    0u32
                } else {
                    0x8000_0000u32 | ((py & 0x7FFF) << 15) | (px & 0x7FFF)
                };
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pt as f32,
                        self.cfg.head_count, self.cfg.rope_dims, a2_mrope,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, self.cfg.head_dim, self.cfg.rope_base, pt as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, a2_mrope,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos: kv_pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos: kv_pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale, meta: 0,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let limit = v.debug_max_steps.unwrap_or(v.steps.len());
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit);
        for st in v.steps.iter().take(limit) {
            match st {
                Step::Fixed(pi, pushb, groups) => items.push(vk::Item::Dispatch(&v.pipes[*pi], pushb, *groups)),
                Step::FixedNoBar(pi, pushb, groups) => items.push(vk::Item::Dispatch2(&v.pipes[*pi], pushb, *groups, 1, false)),
                Step::Dyn(pi, groups, _, _) => {
                    items.push(vk::Item::Dispatch(&v.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
                Step::CpuWave(..) => {}
                Step::CopySsm(blk, level) => {
                    let off = *blk as u64 * v.ssm_blk_bytes;
                    items.push(vk::Item::Copy(
                        &self.keep[v.ssm], off,
                        &self.v.keep[self.v.snap_ssm[*level as usize]], off,
                        v.ssm_blk_bytes,
                    ));
                }
                Step::CopyConv(blk, level) => {
                    let off = *blk as u64 * v.conv_blk_bytes;
                    items.push(vk::Item::Copy(
                        &self.keep[v.conv_state], off,
                        &self.v.keep[self.v.snap_conv[*level as usize]], off,
                        v.conv_blk_bytes,
                    ));
                }
            }
        }
        let _ = gpu.run_items(&items, 1)?;
        let mut out = [0u32; 3];
        for (m, slot) in out.iter_mut().enumerate() {
            let mut t = [0.0f32; 1];
            gpu.read_buf(&v.keep[v.i_argmax[m]], bytemuck::cast_slice_mut(&mut t))?;
            *slot = t[0] as u32;
        }
        Ok(out)
    }

    fn build_mm_embds_mrope(
        &self,
        g: &Gguf,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<Vec<f32>>, Vec<(u32, u32, u32)>, u32)> {
        let e = self.cfg.n_embd as usize;
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let blocks_per_row = e.div_ceil(be);

        let mut embds = Vec::new();
        let mut mrope = Vec::new();
        let mut rpos = 0u32;
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        let start = tok as usize * blocks_per_row;
                        let mut emb = vec![0f32; e];
                        for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
                            .chunks_exact(bb)
                            .take(blocks_per_row)
                            .enumerate()
                        {
                            quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
                        }
                        embds.push(emb);
                        mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * e {
                        anyhow::bail!("qwen35 image embd dim mismatch: {} vs {}*{e}", img.embds.len(), img.n_tokens);
                    }
                    let base = rpos;
                    for i in 0..img.n_tokens {
                        let iy = (i / img.nx) as u32;
                        let ix = (i % img.nx) as u32;
                        embds.push(img.embds[i * e..(i + 1) * e].to_vec());
                        mrope.push((base, base + iy, base + ix));
                    }
                    rpos += img.nx.max(img.ny) as u32;
                }
            }
        }
        Ok((embds, mrope, rpos))
    }

    /// Multimodal single-pass logits evaluation for Qwen3.8-27B (`qwen35`) with 3D interleaved M-RoPE.
    pub fn eval_logits_mm(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        let (embds, mrope, _) = self.build_mm_embds_mrope(g, segs)?;
        if embds.is_empty() {
            anyhow::bail!("empty multimodal prompt");
        }
        self.reset_state(gpu)?;
        let mut kv_pos = 0usize;
        let mut last_lane = 0usize;
        for off in (0..embds.len()).step_by(3) {
            let l = (embds.len() - off).min(3);
            let e_trio = [
                embds[off].as_slice(),
                embds[if l > 1 { off + 1 } else { off }].as_slice(),
                embds[if l > 2 { off + 2 } else { off + l - 1 }].as_slice(),
            ];
            let p_trio = [
                mrope[off],
                mrope[if l > 1 { off + 1 } else { off }],
                mrope[if l > 2 { off + 2 } else { off + l - 1 }],
            ];
            let _ = self.verify_run_embds_mrope(gpu, &self.v, &e_trio, kv_pos as u32, &p_trio)?;
            if l < 3 {
                self.restore_level(gpu, &self.v, (l - 1) as u32)?;
            }
            last_lane = l - 1;
            kv_pos += l;
        }
        Ok((self.read_vrole(gpu, "logits", last_lane)?, 0))
    }

    /// Multimodal streaming generation for Qwen3.8-27B (`qwen35`) with 3D M-RoPE prefill + offset-adjusted decode.
    pub fn generate_stream_mm(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        segs: &[crate::vision::InputSegment<'_>],
        n_gen: usize,
        sample: Option<(&sample::SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let (embds, mrope, mut rope_pos) = self.build_mm_embds_mrope(g, segs)?;
        if embds.is_empty() || n_gen == 0 {
            return Ok(Vec::new());
        }
        self.reset_state(gpu)?;
        let mut kv_pos = 0usize;
        let mut next = 0u32;
        let mut last_lane = 0usize;
        for off in (0..embds.len()).step_by(3) {
            let l = (embds.len() - off).min(3);
            let e_trio = [
                embds[off].as_slice(),
                embds[if l > 1 { off + 1 } else { off }].as_slice(),
                embds[if l > 2 { off + 2 } else { off + l - 1 }].as_slice(),
            ];
            let p_trio = [
                mrope[off],
                mrope[if l > 1 { off + 1 } else { off }],
                mrope[if l > 2 { off + 2 } else { off + l - 1 }],
            ];
            let c = self.verify_run_embds_mrope(gpu, &self.v, &e_trio, kv_pos as u32, &p_trio)?;
            if l < 3 {
                self.restore_level(gpu, &self.v, (l - 1) as u32)?;
            }
            next = c[l - 1];
            last_lane = l - 1;
            kv_pos += l;
        }
        let mut presence = sample::PresencePenalty::from_sample(sample, self.vocab as usize);
        if let Some((cfg, seed)) = sample.filter(|(s, _)| !s.is_greedy_plain()) {
            let logits = self.read_vrole(gpu, "logits", last_lane)?;
            let mut rng = sample::Rng::new(seed);
            next = sample::sample_penalized(&logits, cfg, &mut rng, &presence);
        }

        // Autoregressive 1-token decode using verify lane 0 with explicit `(kv_pos, rope_pos)`!
        let e = self.cfg.n_embd as usize;
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let blocks_per_row = e.div_ceil(be);
        let mut emb = vec![0f32; e];
        let mut out = Vec::with_capacity(n_gen);
        for step_i in 0..n_gen {
            out.push(next);
            presence.record(next);
            if !sink(next) || step_i + 1 >= n_gen || kv_pos >= self.ctx as usize {
                break;
            }
            let start = next as usize * blocks_per_row;
            for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
                .chunks_exact(bb)
                .take(blocks_per_row)
                .enumerate()
            {
                quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
            }
            let e_trio = [emb.as_slice(), emb.as_slice(), emb.as_slice()];
            let p_trio = [(rope_pos, rope_pos, rope_pos); 3];
            let c = self.verify_run_embds_mrope(gpu, &self.v, &e_trio, kv_pos as u32, &p_trio)?;
            self.restore_level(gpu, &self.v, 0)?;
            next = if let Some((cfg, seed)) = sample.filter(|(s, _)| !s.is_greedy_plain()) {
                let logits = self.read_vrole(gpu, "logits", 0)?;
                let mut rng = sample::Rng::new(seed ^ (step_i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
                sample::sample_penalized(&logits, cfg, &mut rng, &presence)
            } else {
                c[0]
            };
            kv_pos += 1;
            rope_pos += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod op_class_tests {

    #[test]
    fn attention_stage_accepts_the_measured_batches_only() {
        assert_eq!(super::stage_from(None), 0);
        assert_eq!(super::stage_from(Some(0)), 0);
        assert_eq!(super::stage_from(Some(1)), 0);
        assert_eq!(super::stage_from(Some(2)), 0);
        assert_eq!(super::stage_from(Some(4)), 4);
        assert_eq!(super::stage_from(Some(8)), 8);
        assert_eq!(super::stage_from(Some(16)), 0);
        assert_eq!(super::stage_from(Some(u32::MAX)), 0);
        assert_eq!(super::stage_from_text(None), 0);
        assert_eq!(super::stage_from_text(Some("")), 0);
        assert_eq!(super::stage_from_text(Some("oops")), 0);
        assert_eq!(super::stage_from_text(Some("-4")), 0);
        assert_eq!(super::stage_from_text(Some("4")), 4);
        assert_eq!(super::stage_from_text(Some("8")), 8);
    }
    use super::*;

    #[test]
    fn reserved_op_classes_are_unique_and_disjoint_from_elementwise() {
        let reserved = [
            OP_DELTA,
            OP_ATTEND_FUSED,
            OP_ARGMAX_STAGE1,
            OP_ARGMAX_STAGE2,
            OP_CONSUME,
            OP_DYN,
        ];
        let mut uniq = std::collections::HashSet::new();
        for op in reserved {
            assert!(uniq.insert(op), "duplicate reserved op id {op}");
            assert!(op > elementwise::PF_PACK_TAP_F16, "reserved op {op} collides with elementwise range");
        }
        assert_eq!(push_op(&[]), OP_DYN);
        assert_eq!(push_op(&elementwise::ADD_RMS_NORM_QUANT.to_le_bytes()), elementwise::ADD_RMS_NORM_QUANT);
    }
}