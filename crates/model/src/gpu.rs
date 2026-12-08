//! The GPU decode graph: one submission per token chaining every matvec,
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
use kernels::{attn_pipe, delta_pipe, matvec_f32, AttnPush, DeltaPush};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Pipe};
use std::collections::HashMap;

#[derive(Clone)]
enum Step {
    Fixed(usize, Vec<u8>, u32),
    /// CPU-lane wait (pi == flag_wait_pi): spin on flags[idx] == seq.
    Flag(u32, u32, u32),
    /// CPU-lane publish: copy-engine the wave's (plane, scales) to the
    /// CPU twins, then checksum the TWIN into flags[idx]. The shader-L2
    /// write-back leaves GPU-written lines invisible to mid-submit CPU
    /// reads (measured); copy-engine transfers land in the LLC directly
    /// (read_role is the proven-fresh path). (plane keep-idx, words,
    /// flag idx, checksum pipe idx)
    Publish(usize, u32, u32, u32),
    /// (pipe index, groups, which dynamic push, token offset for pos)
    Dyn(usize, u32, Dyn, u32),
    /// capture block `blk`'s post-token-`level` SSM slice (level 0/1)
    CopySsm(usize, u32),
    /// capture block `blk`'s post-token-`level` conv window (level 0/1)
    CopyConv(usize, u32),
}

#[derive(Clone, Copy)]
enum Dyn {
    RopeQ,
    RopeK,
    Append,
    Attend,
}

pub struct GpuDecode {
    cfg: Config,
    /// B=3 verify schedule sharing this graph's weights and trunk state
    pub v: Verify,
    /// MTP draft block (eh_proj + blk.64 attn + shared head)
    pub mtp: MtpDraft,
    pipes: Vec<Pipe>,
    steps: Vec<Step>,
    i_h: usize,        // residual stream (host writes the embedding row here)
    i_argmax: usize,   // [1]
    keep: Vec<Buf>,    // every buffer: weights, states, scratch, KV, h, out
    reset_idx: Vec<(usize, usize)>, // (keep index, BYTES) of per-sequence state
    matvec_pipes: Vec<usize>,
    matvecs: Vec<kernels::MatvecMeta>, // keeps matvec buffers alive
    scale: f32,
    vocab: u32,
    ctx: u32,
    /// debug: run only the first N dispatches (None = full pass)
    pub debug_max_steps: Option<usize>,
    /// debug: time only the matvec dispatches (garbage output, valid timing)
    pub debug_only_matvecs: bool,
    /// CPU lane (row-split matvecs): the flag pipes live at the end of
    /// `pipes`; seq is the per-token handshake number
    pub lane: Option<cpu_lane::CpuLane>,
    lane_plan: Option<&'static cpu_lane::LanePlan>,
    cs_pi: Option<[usize; 5]>,
    flag_wait_pi: usize,
    /// act-plane keep-idx -> (sa keep-idx, twin keep-idx, twin sa keep-idx)
    twin_of: std::collections::HashMap<usize, (usize, usize, usize)>,
    /// (out keep-idx, wave parity) -> staging keep-idx (CPU-written rows)
    staging_of: std::collections::HashMap<(usize, usize), usize>,
    seq: std::cell::Cell<u32>,
    role_idx: std::collections::HashMap<&'static str, (usize, usize)>, // (keep idx, floats)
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
#[allow(clippy::too_many_arguments)]
fn add_matvec(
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
    let (pipe, meta) = kernels::matvec_auto(gpu, sc, &plan, &keep[x], &keep[xq], &keep[xsa], &keep[out])?;
    mv_idx.insert(name.to_string(), push_pipe(pipes, pipe));
    metas.push(meta);
    Ok(())
}

impl GpuDecode {
    pub fn new(g: &Gguf, cfg: &Config, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        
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
            let b = gpu.alloc((n * 4) as u64)?;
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
            ($i:expr) => {
                &keep[$i as usize]
            };
        }

        let i_h = alloc(&mut keep, gpu, e)?;
        let i_xn = alloc(&mut keep, gpu, e)?;
        let i_hnorm = alloc(&mut keep, gpu, e)?;
        let i_y = alloc(&mut keep, gpu, e)?;
        let i_dummy = alloc(&mut keep, gpu, 4)?;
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
        let i_ssm = alloc(&mut keep, gpu, n_gdn * hv * sk * sk)?;
        let i_conv_state = alloc(&mut keep, gpu, n_gdn * 3 * cd)?;
        let mut role_idx = std::collections::HashMap::new();
        {
            macro_rules! role {
                ($n:expr, $i:expr, $l:expr) => {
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
            role!("ssm", i_ssm, n_gdn * hv * sk * sk);
            role!("q8_xn_dbg", q8_xn, e / 4);
            role!("sa_xn_dbg", sa_xn, e / 32);
            role!("conv_state", i_conv_state, n_gdn * 3 * cd);
        }
        // per-sequence state to zero between requests, in BYTES (KV is f16)
        let mut reset_idx: Vec<(usize, usize)> = vec![
            (i_ssm, n_gdn * hv * sk * sk * 4),
            (i_conv_state, n_gdn * 3 * cd * 4),
        ];


        let mut pipes: Vec<Pipe> = Vec::new();
        let mut matvecs: Vec<kernels::MatvecMeta> = Vec::new();
        let mut mv_idx: HashMap<String, usize> = HashMap::new(); // into pipes
        let mut add_pipe = |p: Pipe| -> usize {
            pipes.push(p);
            pipes.len() - 1
        };

        // per-block elementwise pipes
        let mut rms_idx = HashMap::new();
        let mut post_idx = HashMap::new();
        let mut ab_idx = HashMap::new();
        let mut conv_idx = HashMap::new();
        let mut gated_idx = HashMap::new();
        let mut qnorm_idx = HashMap::new();
        let mut knorm_idx = HashMap::new();
        let mut append_idx = HashMap::new();
        let mut attend_idx = HashMap::new();
        let mut gdn_seen = 0usize;
        let mut kv_idx: Vec<(usize, usize)> = Vec::new();


        for il in 0..cfg.n_layer() {
            // rms norm pipe: A=h, W=attn_norm, O=xn
            let w = dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?;
            let wi = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = Elem::new(gpu, b!(i_h), b!(q8_xn), b!(wi), b!(sa_xn), b!(i_xn))?.pipe;
            rms_idx.insert(il, push_pipe(&mut pipes, p));
            // post norm: A=h, W=post_attention_norm, O=h_normed
            let w = dequant_full(g, &format!("blk.{il}.post_attention_norm.weight"))?;
            let wi2 = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = Elem::new(gpu, b!(i_h), b!(q8_hnorm), b!(wi2), b!(sa_hnorm), b!(i_hnorm))?.pipe;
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
                    // CONV: A=qkv, B=conv_state, W=conv1d, O=conv_out
                    let w = dequant_full(g, &format!("blk.{il}.ssm_conv1d.weight"))?;
                    let iw = {
                        let wb = gpu.alloc(w.len() as u64 * 4)?;
                        gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                        keep.push(wb);
                        keep.len() - 1
                    };
                    let p = Elem::new(gpu, b!(i_qkv), b!(i_conv_state), b!(iw), b!(i_dummy), b!(i_conv))?.pipe;
                    conv_idx.insert(il, push_pipe(&mut pipes, p));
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
                    let pa = attn_pipe(gpu, b!(i_k), b!(i_v), b!(ikv), b!(ivv), b!(i_argmax), b!(i_scores))?;
                    let pe = attn_pipe(gpu, b!(i_qg), b!(i_v), b!(ikv), b!(ivv), b!(i_attn), b!(i_scores))?;
                    append_idx.insert(il, push_pipe(&mut pipes, pa));
                    attend_idx.insert(il, push_pipe(&mut pipes, pe));
                }
                BlockKind::Mtp => {}
            }
            // FFN matvecs
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_gate.weight"), i_hnorm, q8_hnorm, sa_hnorm, i_gatef)?;
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_up.weight"), i_hnorm, q8_hnorm, sa_hnorm, i_upf)?;
            add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &format!("blk.{il}.ffn_down.weight"), i_gatef, q8_ffnmid, sa_ffnmid, i_y)?;
        }
        // lm head
        add_matvec(gpu, sc, &keep, &mut pipes, &mut mv_idx, &mut matvecs, &"output.weight".to_string(), i_hnorm, q8_hnorm, sa_hnorm, i_logits)?;

        // shared pipes
        let l2 = push_pipe(&mut pipes, Elem::new(gpu, b!(i_conv), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let delta = push_pipe(&mut pipes, delta_pipe(gpu, b!(i_conv), b!(i_conv), b!(i_conv), b!(i_gb), b!(i_ssm), b!(i_gdn))?);
        let unsplit = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qfull), b!(i_y), b!(i_h), b!(i_dummy), b!(i_qg))?.pipe);
        let rope = push_pipe(&mut pipes, Elem::new(gpu, b!(i_qg), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let rope_k = push_pipe(&mut pipes, Elem::new(gpu, b!(i_k), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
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
        let out_norm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(q8_hnorm), b!(i_onw), b!(sa_hnorm), b!(i_hnorm))?.pipe);
        let argmax = push_pipe(&mut pipes, Elem::new(gpu, b!(i_logits), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);

        // QUANT pipes: A=role f32, W=dummy, V=sa, OUT=q8
        let quant_xn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_xn), b!(i_y), b!(i_h), b!(sa_xn), b!(q8_xn))?.pipe);
        let quant_gdn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gdn), b!(i_y), b!(i_h), b!(sa_gdn), b!(q8_gdn))?.pipe);
        let quant_hnorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_hnorm), b!(i_y), b!(i_h), b!(sa_hnorm), b!(q8_hnorm))?.pipe);
        let quant_ffnmid = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_y), b!(i_h), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
        let quant_attn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_attn), b!(i_y), b!(i_h), b!(sa_attn), b!(q8_attn))?.pipe);

        // ---- CPU lane (v1: IQ4_XS row-split on the plain graph) ----
        let share: f32 = std::env::var("QWEN_CPU_SHARE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let mut lane: Option<cpu_lane::CpuLane> = None;
        let mut lane_plan: Option<&'static cpu_lane::LanePlan> = None;
        let mut cs_pi: Option<[usize; 5]> = None;
        let mut flag_wait_pi = 0usize;
        let cpu_on = share > 0.0;
        let part = |name: &str| -> bool {
            cpu_on
                && kernels::Resident::plan(sc, name)
                    .map(|p| p.canonical == quant::Canonical::Iq4Xs)
                    .unwrap_or(false)
        };
        // one wave slot pair; (name, q8 plane, sa plane, out role)
        let mut waves: Vec<cpu_lane::Wave> = Vec::new();
        let mut wave_no: u32 = 0;
        let mut twin_of: std::collections::HashMap<usize, (usize, usize, usize)> =
            std::collections::HashMap::new();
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
                       plane: usize,
                       _sa: usize,
                       words: u32,
                       twins: &std::collections::HashMap<usize, (usize, usize, usize)>,
                       staging: &std::collections::HashMap<(usize, usize), usize>|
         -> Option<cpu_lane::Wave> {
            let mut ts: Vec<cpu_lane::CpuTensor> = Vec::new();
            for (name, q8i, sai, outi) in specs {
                let e = sc.tensor(name)?;
                // v1: only the format the CPU kernel implements
                if e.canonical != quant::Canonical::Iq4Xs {
                    continue;
                }
                let split = ((e.rows as f32) * (1.0 - share)) as u32 & !7u32;
                if split >= e.rows as u32 {
                    continue;
                }
                // the CPU reads the twin (copy-engine published), not the
                // GPU's L2-buffered plane
                let (sa_i, tw_i, tw_sa_i) = *twins.get(q8i).expect("wave plane has no twin");
                let t = cpu_lane::CpuTensor {
                    codes: sc.codes(e).as_ptr(),
                    params: sc.params(e).as_ptr(),
                    rows: e.rows as u32,
                    blocks_per_row: (e.n_blocks / e.rows) as u32,
                    act: keep[tw_i].ptr as *const u32,
                    scales: keep[tw_sa_i].ptr as *const f32,
                    out: keep[*staging.get(&(*outi, (w as usize) & 1)).expect("no staging")].ptr as *mut f32,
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
            if ts.is_empty() {
                return None;
            }
            let (sa_i, tw_i, tw_sa_i) = *twins.get(&plane).expect("wave plane has no twin");
            Some(cpu_lane::Wave {
                input_flag: w * 32,
                done_flag: w * 32 + 16,
                plane: keep[tw_i].ptr as *const u32,
                words,
                scales: keep[tw_sa_i].ptr as *const u32,
                tensors: Box::leak(ts.into_boxed_slice()),
            })
        };
        let mut fi = 0usize;
        if cpu_on {
            // one 64B line per wave: input slots [w*32], done [w*32+16]
            let flags = gpu.alloc(64 * 1024)?;
            gpu.write_buf(&flags, &vec![0u8; 64 * 1024])?;
            keep.push(flags);
            fi = keep.len() - 1;
            let (_sp, wp) = vk::flag_pipes(gpu, &keep[fi])?;
            flag_wait_pi = push_pipe(&mut pipes, wp);
            let mut cs = [0usize; 5]; // xn, gdn, attn, hnorm, ffnmid
            for (k, (plane, sa, pnw, saw)) in [
                (q8_xn, sa_xn, e / 4, e / 32),
                (q8_gdn, sa_gdn, inner / 4, inner / 32),
                (q8_attn, sa_attn, nh * hd / 4, nh * hd / 32),
                (q8_hnorm, sa_hnorm, e / 4, e / 32),
                (q8_ffnmid, sa_ffnmid, ffn / 4, ffn / 32),
            ].into_iter().enumerate() {
                let tw = alloc(&mut keep, gpu, pnw + 4)?;
                let tw_sa = alloc(&mut keep, gpu, saw + 4)?;
                twin_of.insert(plane, (sa, tw, tw_sa));
                cs[k] = push_pipe(
                    &mut pipes,
                    vk::publish_pipe(gpu, &keep[fi], &keep[plane], &keep[sa], &keep[tw], &keep[tw_sa])?,
                );
            }
            cs_pi = Some(cs);
            // one-time L2 flush: stream >> L2 bytes so the first wave's
            // consume doesn't read the previous process's stale staging
            // lines (the L2 survives process death; within a run the
            // per-wave weight traffic evicts everything between
            // same-parity waves).
            let _ = vk::probe_bw(gpu, 512 << 20, 256);
            // GPU keeps rows [0, split): patch the plain graph's pushes.
            // The verify/draft graphs build their own pushes from the same
            // metas' weights, untouched — only push bytes live per graph.
            let double = std::env::var_os("QWEN_CPU_DOUBLE").is_some();
            for m in matvecs.iter_mut() {
                if part(&m.name) && !double {
                    let e = match sc.tensor(&m.name) { Some(e) => e, None => continue };
                    let split = ((e.rows as f32) * (1.0 - share)) as u32 & !7u32;
                    m.push[0..4].copy_from_slice(&split.to_le_bytes());
                    m.groups = split / 8;
                }
            }
            lane = Some(cpu_lane::CpuLane::spawn(
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16),
                keep[fi].ptr as usize,
            ));
        }

        // ---- schedule ----
        let eps = cfg.rms_eps;
        let rd = cfg.rope_dims;
        let scale = 1.0 / (hd as f32).sqrt();
        let e256 = e.div_ceil(256) as u32;
        let mut steps: Vec<Step> = Vec::new();
        let mut gdn_no = 0usize;
        let push = elementwise::push;

        for il in 0..cfg.n_layer() {
            steps.push(Step::Fixed(
                rms_idx[&il], push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1,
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
                    if xn_part {
                        steps.push(Step::Publish(q8_xn, (e / 4) as u32, wave_no * 32, cs_pi.unwrap()[0] as u32));
                    }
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
                        steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &xn_specs, share, wave_no, &mut steps)?;
                        if let Some(w) = mk_wave(sc, &keep, &xn_specs, wave_no, q8_xn, sa_xn, (e / 4) as u32, &twin_of, &staging_of) {
                            waves.push(w);
                            wave_no += 1;
                        } else {
                            unreachable!("participating wave with no tensors")
                        }
                    }
                    steps.push(Step::Fixed(
                        ab_idx[&il],
                        push(elementwise::ALPHA_BETA, 0, 0.0, 0.0, hv as u32, 0, 0),
                        hv.div_ceil(256) as u32,
                    ));
                    steps.push(Step::Fixed(
                        conv_idx[&il],
                        push(elementwise::CONV, cd as u32, 0.0, 0.0, 4, 0, (blk * 3 * cd) as u32),
                        cd.div_ceil(256) as u32,
                    ));
                    steps.push(Step::Fixed(
                        l2, push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, 0),
                        cfg.n_group,
                    ));
                    steps.push(Step::Fixed(
                        l2, push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, kd as u32),
                        cfg.n_group,
                    ));
                    steps.push(Step::Fixed(
                        delta,
                        bytemuck::bytes_of(&DeltaPush {
                            block: blk as u32, s_v: sk as u32, n_k_heads: cfg.n_group,
                            q_base: 0, k_base: kd as u32, v_base: (2 * kd) as u32,
                        }).to_vec(),
                        hv as u32,
                    ));
                    steps.push(Step::Fixed(
                        gated_idx[&il],
                        push(elementwise::GATED_NORM_QUANT, 0, eps, 0.0, hv as u32, sk as u32, 0),
                        hv as u32,
                    ));
                    let name = format!("blk.{il}.ssm_out.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    let gdn_part = cpu_on && part(&name);
                    if gdn_part {
                        steps.push(Step::Publish(q8_gdn, (inner / 4) as u32, wave_no * 32, cs_pi.unwrap()[1] as u32));
                    }
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if gdn_part {
                        steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                        let specs = [(name.as_str(), q8_gdn, sa_gdn, i_y)];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        if let Some(w) = mk_wave(sc, &keep, &specs, wave_no, q8_gdn, sa_gdn, (inner / 4) as u32, &twin_of, &staging_of) {
                            waves.push(w);
                            wave_no += 1;
                        } else {
                            unreachable!()
                        }
                    }
                }
                BlockKind::Attn => {
                    let aq = format!("blk.{il}.attn_q.weight");
                    let ak = format!("blk.{il}.attn_k.weight");
                    let av = format!("blk.{il}.attn_v.weight");
                    let axn_part = cpu_on && (part(&aq) || part(&ak) || part(&av));
                    if axn_part {
                        steps.push(Step::Publish(q8_xn, (e / 4) as u32, wave_no * 32, cs_pi.unwrap()[0] as u32));
                    }
                    let name = aq.clone();
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if axn_part {
                        steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                        let specs = [
                            (aq.as_str(), q8_xn, sa_xn, i_qfull),
                            (ak.as_str(), q8_xn, sa_xn, i_k),
                            (av.as_str(), q8_xn, sa_xn, i_v),
                        ];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        if let Some(w) = mk_wave(sc, &keep, &specs, wave_no, q8_xn, sa_xn, (e / 4) as u32, &twin_of, &staging_of) {
                            waves.push(w);
                            wave_no += 1;
                        } else {
                            unreachable!()
                        }
                    }
                    steps.push(Step::Fixed(
                        unsplit,
                        push(elementwise::UNSPLIT, (nh * hd) as u32, 0.0, 0.0, 0, hd as u32, 0),
                        (nh * hd).div_ceil(256) as u32,
                    ));
                    steps.push(Step::Fixed(
                        qnorm_idx[&il],
                        push(elementwise::HEAD_NORM, 0, eps, 0.0, nh as u32, hd as u32, 0),
                        nh as u32,
                    ));
                    steps.push(Step::Dyn(rope, nh as u32, Dyn::RopeQ, 0));
                    for name in [format!("blk.{il}.attn_k.weight"), format!("blk.{il}.attn_v.weight")] {
                        let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                        steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    }
                    steps.push(Step::Fixed(
                        knorm_idx[&il],
                        push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                        nkv as u32,
                    ));
                    steps.push(Step::Dyn(rope_k, nkv as u32, Dyn::RopeK, 0));
                    steps.push(Step::Dyn(append_idx[&il], (nkv * hd / 256) as u32, Dyn::Append, 0));
                    steps.push(Step::Dyn(attend_idx[&il], nh as u32, Dyn::Attend, 0));
                    steps.push(Step::Fixed(
                        sigmul,
                        push(elementwise::SIGMUL_QUANT, (nh * hd) as u32, 0.0, 0.0, 0, 0, (nh * hd) as u32),
                        (nh * hd).div_ceil(256) as u32,
                    ));
                    let name = format!("blk.{il}.attn_output.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    let aout_part = cpu_on && part(&name);
                    if aout_part {
                        steps.push(Step::Publish(q8_attn, (nh * hd / 4) as u32, wave_no * 32, cs_pi.unwrap()[2] as u32));
                    }
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    if aout_part {
                        steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                        let specs = [(name.as_str(), q8_attn, sa_attn, i_y)];
                        lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                        if let Some(w) = mk_wave(sc, &keep, &specs, wave_no, q8_attn, sa_attn, (nh * hd / 4) as u32, &twin_of, &staging_of) {
                            waves.push(w);
                            wave_no += 1;
                        } else {
                            unreachable!()
                        }
                    }
                }
                BlockKind::Mtp => {}
            }
            steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
            steps.push(Step::Fixed(
                post_idx[&il], push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1,
            ));
            let fg = format!("blk.{il}.ffn_gate.weight");
            let fu = format!("blk.{il}.ffn_up.weight");
            let h_part = cpu_on && (part(&fg) || part(&fu));
            if h_part {
                steps.push(Step::Publish(q8_hnorm, (e / 4) as u32, wave_no * 32, cs_pi.unwrap()[3] as u32));
            }
            for name in [fg.clone(), fu.clone()] {
                let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            }
            if h_part {
                steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                let specs = [
                    (fg.as_str(), q8_hnorm, sa_hnorm, i_gatef),
                    (fu.as_str(), q8_hnorm, sa_hnorm, i_upf),
                ];
                lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                if let Some(w) = mk_wave(sc, &keep, &specs, wave_no, q8_hnorm, sa_hnorm, (e / 4) as u32, &twin_of, &staging_of) {
                    waves.push(w);
                    wave_no += 1;
                } else {
                    unreachable!()
                }
            }
            steps.push(Step::Fixed(
                silu_mul, push(elementwise::SILU_MUL_QUANT, ffn as u32, 0.0, 0.0, 0, 0, 0),
                ffn.div_ceil(256) as u32,
            ));
            let name = format!("blk.{il}.ffn_down.weight");
            let mi = matvecs.iter().position(|m| m.name == name).unwrap();
            let fd_part = cpu_on && part(&name);
            if fd_part {
                steps.push(Step::Publish(q8_ffnmid, (ffn / 4) as u32, wave_no * 32, cs_pi.unwrap()[4] as u32));
            }
            steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            if fd_part {
                steps.push(Step::Flag(flag_wait_pi as u32, wave_no * 32 + 16, 0));
                let specs = [(name.as_str(), q8_ffnmid, sa_ffnmid, i_y)];
                lane_consumes(gpu, sc, &mut keep, &mut pipes, fi, &mut staging_of, &mut consume_pi_of, &specs, share, wave_no, &mut steps)?;
                if let Some(w) = mk_wave(sc, &keep, &specs, wave_no, q8_ffnmid, sa_ffnmid, (ffn / 4) as u32, &twin_of, &staging_of) {
                    waves.push(w);
                    wave_no += 1;
                } else {
                    unreachable!()
                }
            }
            steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
        }
        steps.push(Step::Fixed(
            out_norm, push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0), 1,
        ));
        let mi = matvecs.iter().position(|m| m.name == "output.weight").unwrap();
        steps.push(Step::Fixed(
            mv_idx["output.weight"], matvecs[mi].push.clone(), matvecs[mi].groups,
        ));
        steps.push(Step::Fixed(
            argmax, push(elementwise::ARGMAX, vocab, 0.0, 0.0, 0, 0, 0), 1,
        ));

        if cpu_on {
            lane_plan = Some(Box::leak(Box::new(cpu_lane::LanePlan { seq: 0, waves })));
        }
        let v = build_verify(g, cfg, sc, gpu, &keep, &matvecs, &kv_idx, i_ssm, i_conv_state, ctx, 3)?;
        let mtp = build_mtp(g, cfg, sc, gpu, &matvecs, ctx)?;

        let graph = GpuDecode {
            cfg: cfg.clone(),
            v,
            mtp,
            pipes,
            steps,
            i_h,
            i_argmax,
            reset_idx,
            matvec_pipes: mv_idx.values().copied().collect(),
            keep,
            matvecs,
            scale,
            vocab,
            ctx,
            debug_max_steps: None,
            debug_only_matvecs: false,
            lane,
            lane_plan,
            cs_pi,
            flag_wait_pi,
            twin_of,
            staging_of: staging_of.clone(),
            seq: std::cell::Cell::new(0),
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

        // the lane must see the same seq the schedule's flags will carry
        let seq = self.seq.get() + 1;
        if let (Some(lane), Some(plan)) = (&self.lane, self.lane_plan) {
            lane.arm_seq(seq, plan);
        }
        self.seq.set(seq);
        // dynamic + flag pushes first (stable addresses for the dispatch list)
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        let mut flag_pushes: Vec<Vec<u8>> = Vec::new();
        for s in &self.steps {
            match s {
                Step::Flag(pi, idx, _) if *pi as usize == self.flag_wait_pi => {
                    flag_pushes.push(vk::flag_push(1, *idx, seq));
                }
                Step::Publish(_, words, idx, _) => {
                    flag_pushes.push(vk::flag_push(4, *idx, *words));
                }
                _ => {}
            }
        }
        for s in &self.steps {
            if let Step::Dyn(_, _, which, tok) = s {
                let pos = pos + *tok;
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let mut fi = 0usize;
        let limit = self.debug_max_steps.unwrap_or(self.steps.len());
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit + 4);
        for s in self.steps.iter().take(limit) {
            match s {
                Step::Fixed(pi, push, groups) => {
                    if self.debug_only_matvecs && !self.is_matvec_pipe(*pi) {
                        continue;
                    }
                    items.push(vk::Item::Dispatch(&self.pipes[*pi], push, *groups));
                }
                Step::Dyn(pi, groups, _, _) => {
                    if self.debug_only_matvecs {
                        continue;
                    }
                    items.push(vk::Item::Dispatch(&self.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
                Step::Flag(pi, _idx, _) => {
                    if self.debug_only_matvecs {
                        continue;
                    }
                    items.push(vk::Item::Dispatch(&self.pipes[*pi as usize], &flag_pushes[fi], 1));
                    fi += 1;
                }
                Step::Publish(plane, _words, _idx, cs) => {
                    if self.debug_only_matvecs {
                        continue;
                    }
                    let _ = plane;
                    items.push(vk::Item::Dispatch(&self.pipes[*cs as usize], &flag_pushes[fi], 1));
                    fi += 1;
                }
                Step::CopySsm(_, _) | Step::CopyConv(_, _) => {}
            }
        }
        let secs = gpu.run_items(&items, 1)?;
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
                Step::Fixed(pi, push, g) => format!(
                    "{i}: Fixed(pi={pi}, push={:02x?}, g={g})",
                    &push[..push.len().min(12)]
                ),
                Step::Flag(pi, idx, w) => format!("{i}: Flag(pi={pi}, idx={idx}, w={w})"),
                Step::Publish(p, w, idx, cs) => format!("{i}: Pub(plane={p}, w={w}, idx={idx}, cs={cs})"),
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
    if plan.use_kq
        || plan.canonical == Canonical::Iq4Xs
        || matches!(plan.canonical, Canonical::Iq3Xxs | Canonical::Iq3S)
    {
        // M = lanes tokens per sweep (kernels proven at M <= 4)
        let mspec = lanes as u32;
        if std::env::var_os("QWEN_MV_DEBUG").is_some() {
            eprintln!("add_matvec_b {name}: canonical={:?} mspec={mspec} rows={} k={}", plan.canonical, plan.rows, k);
        }
        let (spv, specs, extra): (&[u8], Vec<(u32, u32)>, Vec<&Buf>) = match plan.canonical {
            Canonical::Iq4Xs => (L4T_SPV, vec![(0, mspec)], vec![dummy]),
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
        // iq3 keeps its grid tables at binding 5, between o0 and o1;
        // unused out slots (lanes < 4) bind dummies
        let binds: Vec<&Buf> = if spv.as_ptr() == IQ3_SPV.as_ptr() {
            let mut v = vec![codes, params, &keep[q8], &keep[sa], &keep[out[0]], extra[0]];
            for m in 1..4 {
                v.push(if m < out.len() { &keep[out[m]] } else { extra[1] });
            }
            v
        } else {
            // A/B: bind exactly like the proven probe shape — real-sized
            // buffer in the dead trailing slot, never the 4-byte dummy
            let mut v = vec![codes, params, &keep[q8], &keep[sa]];
            for m in 0..4 {
                v.push(if m < out.len() { &keep[out[m]] } else { &keep[out[0]] });
            }
            v.push(&keep[out[0]]);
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
    ssm_len: usize,
    conv_len: usize,
    ssm_blk_bytes: u64,
    conv_blk_bytes: u64,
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
    macro_rules! b {
        ($i:expr) => {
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
    let mut kv_no = 0usize;
    for il in 0..cfg.n_layer() {
        let w = dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?;
        let wi = wup(gpu, &mut keep, &w)?;
        let mut v = vec![0usize; l];
        for m in 0..l {
            let p = Elem::new(gpu, b!(r("h", m)), b!(q8_xn), b!(wi), b!(sa_xn), b!(r("xn", m)))?.pipe;
            v[m] = push_pipe(&mut pipes, p);
        }
        rms_idx.insert(il, v);
        let w = dequant_full(g, &format!("blk.{il}.post_attention_norm.weight"))?;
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
                    let p = Elem::new(gpu, b!(r("alpha", m)), b!(r("beta", m)), b!(iw), b!(iv), b!(r("gb", m)))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                ab_idx.insert(il, v);
                let w = dequant_full(g, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let iw = wup(gpu, &mut keep, &w)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let p = Elem::new(gpu, b!(r("qkv", m)), tb(i_conv_state), b!(iw), b!(i_dummy), b!(r("conv", m)))?.pipe;
                    v[m] = push_pipe(&mut pipes, p);
                }
                conv_idx.insert(il, v);
                let w = dequant_full(g, &format!("blk.{il}.ssm_norm.weight"))?;
                let iw = wup(gpu, &mut keep, &w)?;
                let mut v = vec![0usize; l];
                for m in 0..l {
                    let p = Elem::new(gpu, b!(r("gdn", m)), b!(r("z", m)), b!(iw), b!(sa_gdn), b!(q8_gdn))?.pipe;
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
                kv_no += 1;
            }
            BlockKind::Mtp => {}
        }
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_gate.weight"), (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("gatef", m)).collect::<Vec<_>>().as_slice())?;
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_up.weight"), (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("upf", m)).collect::<Vec<_>>().as_slice())?;
        add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, &format!("blk.{il}.ffn_down.weight"), (0..l).map(|m| r("gatef", m)).collect::<Vec<_>>().as_slice(), q8_ffnmid, sa_ffnmid, (0..l).map(|m| r("y", m)).collect::<Vec<_>>().as_slice())?;
    }
    add_matvec_b(gpu, sc, tmatvecs, &keep, &mut pipes, &mut bmv, i_dummy, l, "output.weight", (0..l).map(|m| r("hnorm", m)).collect::<Vec<_>>().as_slice(), q8_hnorm, sa_hnorm, (0..l).map(|m| r("logits", m)).collect::<Vec<_>>().as_slice())?;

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
    let mut append_idx = HashMap::new();
    let mut attend_idx = HashMap::new();
    for m in 0..l {
        l2_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("conv", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        delta_idx[m] = push_pipe(&mut pipes, delta_pipe(gpu, b!(r("conv", m)), b!(r("conv", m)), b!(r("conv", m)), b!(r("gb", m)), tb(i_ssm), b!(r("gdn", m)))?);
        unsplit_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("qfull", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(r("qg", m)))?.pipe);
        rope_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("qg", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        rope_k_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("k", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        sigmul_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("attn", m)), b!(r("qg", m)), b!(i_dummy), b!(sa_attn), b!(q8_attn))?.pipe);
        add_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("h", m)), b!(r("y", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy))?.pipe);
        silu_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("gatef", m)), b!(r("upf", m)), b!(i_dummy), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
        argmax_idx[m] = push_pipe(&mut pipes, Elem::new(gpu, b!(r("logits", m)), b!(i_dummy), b!(i_dummy), b!(i_dummy), b!(r("argmax", m)))?.pipe);
    }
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
            steps.push(Step::Fixed(
                rms_idx[&il][m],
                push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
                1,
            ));
        }
        match cfg.block_kind(il) {
            BlockKind::Gdn => {
                let blk = gdn_no;
                gdn_no += 1;
                bstep(&mut steps, &format!("blk.{il}.attn_qkv.weight"));
                bstep(&mut steps, &format!("blk.{il}.attn_gate.weight"));
                bstep(&mut steps, &format!("blk.{il}.ssm_beta.weight"));
                bstep(&mut steps, &format!("blk.{il}.ssm_alpha.weight"));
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
                        // capture block blk's post-token-m conv window
                        steps.push(Step::CopyConv(blk, m as u32));
                    }
                    let l2q = push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, 0);
                    let l2k = push(elementwise::L2_GROUP, 0, eps, 0.0, cfg.n_group, sk as u32, kd as u32);
                    steps.push(Step::Fixed(l2_idx[m], l2q, cfg.n_group));
                    steps.push(Step::Fixed(l2_idx[m], l2k, cfg.n_group));
                    let dpush = bytemuck::bytes_of(&DeltaPush {
                        block: blk as u32, s_v: sk as u32, n_k_heads: cfg.n_group,
                        q_base: 0, k_base: kd as u32, v_base: (2 * kd) as u32,
                    }).to_vec();
                    steps.push(Step::Fixed(delta_idx[m], dpush.clone(), hv as u32));
                    marks.insert(format!("b{il}.delta{m}"), steps.len());
                    if m + 1 < l {
                        // capture block blk's post-token-m SSM slice
                        steps.push(Step::CopySsm(blk, m as u32));
                    }
                    steps.push(Step::Fixed(
                        gated_idx[&il][m],
                        push(elementwise::GATED_NORM_QUANT, 0, eps, 0.0, hv as u32, sk as u32, (m * inner) as u32),
                        hv as u32,
                    ));
                    marks.insert(format!("b{il}.gated{m}"), steps.len());
                }
                bstep(&mut steps, &format!("blk.{il}.ssm_out.weight"));
                marks.insert(format!("b{il}.ssmout"), steps.len());
            }
            BlockKind::Attn => {
                let bi = attn_no;
                attn_no += 1;
                bstep(&mut steps, &format!("blk.{il}.attn_q.weight"));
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
                bstep(&mut steps, &format!("blk.{il}.attn_output.weight"));
            }
            BlockKind::Mtp => {}
        }
        for m in 0..l {
            steps.push(Step::Fixed(add_idx[m], push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
            steps.push(Step::Fixed(
                post_idx[&il][m],
                push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
                1,
            ));
        }
        marks.insert(format!("b{il}.post1"), steps.len());
        bstep(&mut steps, &format!("blk.{il}.ffn_gate.weight"));
        bstep(&mut steps, &format!("blk.{il}.ffn_up.weight"));
        marks.insert(format!("b{il}.ffnup"), steps.len());
        for m in 0..l {
            steps.push(Step::Fixed(
                silu_idx[m],
                push(elementwise::SILU_MUL_QUANT, ffn as u32, 0.0, 0.0, (m * ffn) as u32, 0, 0),
                ffn.div_ceil(256) as u32,
            ));
            marks.insert(format!("b{il}.silu{m}"), steps.len());
        }
        bstep(&mut steps, &format!("blk.{il}.ffn_down.weight"));
        marks.insert(format!("b{il}.ffndown"), steps.len());
        for m in 0..l {
            steps.push(Step::Fixed(add_idx[m], push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
        }
        block_ends.push(steps.len());
        marks.insert(format!("b{il}.end"), steps.len());
    }
    for m in 0..l {
        steps.push(Step::Fixed(
            out_norm_idx[m],
            push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, (m * e) as u32, 0, 0),
            1,
        ));
    }
    bstep(&mut steps, "output.weight");
    for m in 0..l {
        steps.push(Step::Fixed(argmax_idx[m], push(elementwise::ARGMAX, vocab as u32, 0.0, 0.0, 0, 0, 0), 1));
    }
    let _ = scale;

    let ssm_len = n_gdn * hv * sk * sk;
    let conv_len = n_gdn * 3 * cd;
    // one snapshot level per lane boundary: lanes-1 levels
    let snap_ssm: Vec<usize> = (0..l.saturating_sub(1)).map(|_| alloc(&mut keep, gpu, ssm_len).unwrap()).collect();
    let snap_conv: Vec<usize> = (0..l.saturating_sub(1)).map(|_| alloc(&mut keep, gpu, conv_len).unwrap()).collect();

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
        ssm_blk_bytes: (hv * sk * sk * 4) as u64,
        conv_blk_bytes: (3 * cd * 4) as u64,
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
    pub steps_a: Vec<Step>,
    /// pass B: full pass with lm head + argmax
    pub steps_b: Vec<Step>,
    /// pass C: like B but reads emb slot 2
    pub steps_c: Vec<Step>,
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
    if name == "output.weight" {
        let m: &kernels::MatvecMeta = tmatvecs
            .iter()
            .find(|m| m.name == name)
            .with_context(|| "trunk lm head weights")?;
        codes_ref = &m.keep[0];
        params_ref = &m.keep[1];
        tab_ref = &m.keep[2];
    } else {
        let e2 = sc.tensor(name).unwrap().clone();
        let codes = gpu.alloc(e2.codes_len)?;
        gpu.write_buf(&codes, sc.codes(&e2))?;
        let params = if e2.params_len > 0 {
            let pb = gpu.alloc(e2.params_len)?;
            gpu.write_buf(&pb, sc.params(&e2))?;
            pb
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
    let il = 64;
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
    macro_rules! b {
        ($i:expr) => {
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
        ("output.weight".to_string(), q8_head, sa_head, i_h, i_logits),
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
    mv(&mut steps_b, "output.weight");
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

    /// run one sweep of `v` (any lane count) over `tokens` at `pos`
    pub fn verify_run(&self, gpu: &Gpu, g: &Gguf, v: &Verify, tokens: &[u32], pos: u32) -> Result<(Vec<u32>, f64)> {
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
        for st in &v.steps {
            if let Step::Dyn(_, _, which, tok) = st {
                let pos = pos + tok;
                dyn_pushes.push(match which {
                    Dyn::RopeQ => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                });
            }
        }
        let mut di = 0usize;
        let limit = v.debug_max_steps.unwrap_or(v.steps.len());
        let mut items: Vec<vk::Item> = Vec::with_capacity(limit);
        for st in self.v.steps.iter().take(limit) {
            match st {
                Step::Fixed(pi, pushb, groups) => {
                    items.push(vk::Item::Dispatch(&v.pipes[*pi], pushb, *groups));
                }
                Step::Dyn(pi, groups, _, _) => {
                    items.push(vk::Item::Dispatch(&v.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
                Step::Flag(..) | Step::Publish(..) => {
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
        for m in 0..v.lanes {
            let mut t = vec![0f32; 1];
            gpu.read_buf(&v.keep[v.i_argmax[m]], bytemuck::cast_slice_mut(&mut t))?;
            out.push(t[0] as u32);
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
        gpu.copy(&v.keep[v.snap_ssm[level as usize]], &self.keep[v.ssm], (v.ssm_len * 4) as u64)?;
        gpu.copy(&v.keep[v.snap_conv[level as usize]], &self.keep[v.conv_state], (v.conv_len * 4) as u64)?;
        Ok(())
    }

    /// One draft pass. `full` = pass B (lm head + argmax); pass A only
    /// advances t_h_nextn (the h buffer) for chaining.


    /// zero the draft's own attention KV (per-request reset; f16 bytes)
    pub fn reset_draft_kv(&self, gpu: &Gpu) -> Result<()> {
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
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count, self.cfg.rope_dims, 0,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pos as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, 0,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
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
        let t0 = std::time::Instant::now();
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
                        elementwise::ROPE, 256, self.cfg.rope_base, pt as f32,
                        self.cfg.head_count, self.cfg.rope_dims, a2_mrope,
                    ),
                    Dyn::RopeK => elementwise::push(
                        elementwise::ROPE, 256, self.cfg.rope_base, pt as f32,
                        self.cfg.head_count_kv, self.cfg.rope_dims, a2_mrope,
                    ),
                    Dyn::Append => bytemuck::bytes_of(&AttnPush {
                        op: 0, pos: kv_pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
                    }).to_vec(),
                    Dyn::Attend => bytemuck::bytes_of(&AttnPush {
                        op: 1, pos: kv_pos, ctx: self.ctx,
                        n_heads: self.cfg.head_count, n_kv: self.cfg.head_count_kv,
                        hd: self.cfg.head_dim, scale: self.scale,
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
                Step::Dyn(pi, groups, _, _) => {
                    items.push(vk::Item::Dispatch(&v.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
                Step::Flag(..) | Step::Publish(..) => {}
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
        if let Some((cfg, seed)) = sample.filter(|(s, _)| s.temp > 0.0) {
            let logits = self.read_vrole(gpu, "logits", last_lane)?;
            let mut rng = sample::Rng::new(seed);
            next = sample::sample(&logits, cfg, &mut rng);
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
            next = if let Some((cfg, seed)) = sample.filter(|(s, _)| s.temp > 0.0) {
                let logits = self.read_vrole(gpu, "logits", 0)?;
                let mut rng = sample::Rng::new(seed ^ (step_i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
                sample::sample(&logits, cfg, &mut rng)
            } else {
                c[0]
            };
            kv_pos += 1;
            rope_pos += 1;
        }
        Ok(out)
    }
}