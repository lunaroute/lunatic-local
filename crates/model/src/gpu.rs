//! The GPU decode graph: one submission per token chaining every matvec,
//! elementwise op, deltarule, and attention dispatch through shared role
//! buffers. The token's ops are sequential, so one buffer per role serves
//! all 65 blocks. Every allocation is kept alive in `keep` — `Buf` has Drop
//! and a freed buffer leaves dangling descriptors.
use crate::cpu::dequant_full;
use crate::{BlockKind, Config};
use anyhow::{Context, Result};
use gguf::Gguf;
use kernels::elementwise::{self, Elem};
use kernels::{attn_pipe, delta_pipe, matvec_f32, AttnPush, DeltaPush};
use sidecar::Sidecar;
use vk::{Buf, Gpu, Pipe};
use std::collections::HashMap;

enum Step {
    Fixed(usize, Vec<u8>, u32),
    /// (pipe index, groups, which dynamic push)
    Dyn(usize, u32, Dyn),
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
    pipes: Vec<Pipe>,
    steps: Vec<Step>,
    i_h: usize,        // residual stream (host writes the embedding row here)
    i_argmax: usize,   // [1]
    keep: Vec<Buf>,    // every buffer: weights, states, scratch, KV, h, out
    reset_idx: Vec<(usize, usize)>, // (keep index, floats) of per-sequence state
    matvec_pipes: Vec<usize>,
    matvecs: Vec<kernels::MatvecMeta>, // keeps matvec buffers alive
    scale: f32,
    vocab: u32,
    ctx: u32,
    /// debug: run only the first N dispatches (None = full pass)
    pub debug_max_steps: Option<usize>,
    /// debug: time only the matvec dispatches (garbage output, valid timing)
    pub debug_only_matvecs: bool,
    role_idx: std::collections::HashMap<&'static str, (usize, usize)>, // (keep idx, floats)
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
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
            role!("qfull", i_qfull, 2 * nh * hd);
            role!("qg", i_qg, 2 * nh * hd);
            role!("k", i_k, nkv * hd);
            role!("v", i_v, nkv * hd);
            role!("attn", i_attn, nh * hd);
            role!("logits", i_logits, vocab as usize);
            role!("ssm", i_ssm, n_gdn * hv * sk * sk);
            role!("conv_state", i_conv_state, n_gdn * 3 * cd);
        }
        let mut reset_idx: Vec<(usize, usize)> = vec![
            (i_ssm, n_gdn * hv * sk * sk),
            (i_conv_state, n_gdn * 3 * cd),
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


        for il in 0..cfg.n_layer() {
            // rms norm pipe: A=h, W=attn_norm, O=xn
            let w = dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?;
            let wi = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = Elem::new(gpu, b!(i_h), b!(i_y), b!(wi), b!(i_dummy), b!(i_xn))?.pipe;
            rms_idx.insert(il, push_pipe(&mut pipes, p));
            // post norm: A=h, W=post_attention_norm, O=h_normed
            let w = dequant_full(g, &format!("blk.{il}.post_attention_norm.weight"))?;
            let wi2 = {
                let wb = gpu.alloc(w.len() as u64 * 4)?;
                gpu.write_buf(&wb, bytemuck::cast_slice(&w))?;
                keep.push(wb);
                keep.len() - 1
            };
            let p = Elem::new(gpu, b!(i_h), b!(i_y), b!(wi2), b!(i_dummy), b!(i_hnorm))?.pipe;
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
                    let p = Elem::new(gpu, b!(i_gdn), b!(i_z), b!(iw), b!(i_dummy), b!(i_argmax))?.pipe;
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
                    let ikv = alloc(&mut keep, gpu, ctx as usize * nkv * hd)?;
                    let ivv = alloc(&mut keep, gpu, ctx as usize * nkv * hd)?;
                    reset_idx.push((ikv, ctx as usize * nkv * hd));
                    reset_idx.push((ivv, ctx as usize * nkv * hd));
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
        let sigmul = push_pipe(&mut pipes, Elem::new(gpu, b!(i_attn), b!(i_qg), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let add = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let silu_mul = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_upf), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);
        let onw = dequant_full(g, "output_norm.weight")?;
        let i_onw = {
            let wb = gpu.alloc(onw.len() as u64 * 4)?;
            gpu.write_buf(&wb, bytemuck::cast_slice(&onw))?;
            keep.push(wb);
            keep.len() - 1
        };
        let out_norm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_h), b!(i_y), b!(i_onw), b!(i_dummy), b!(i_hnorm))?.pipe);
        let argmax = push_pipe(&mut pipes, Elem::new(gpu, b!(i_logits), b!(i_y), b!(i_h), b!(i_dummy), b!(i_argmax))?.pipe);

        // QUANT pipes: A=role f32, W=dummy, V=sa, OUT=q8
        let quant_xn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_xn), b!(i_y), b!(i_h), b!(sa_xn), b!(q8_xn))?.pipe);
        let quant_gdn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gdn), b!(i_y), b!(i_h), b!(sa_gdn), b!(q8_gdn))?.pipe);
        let quant_hnorm = push_pipe(&mut pipes, Elem::new(gpu, b!(i_hnorm), b!(i_y), b!(i_h), b!(sa_hnorm), b!(q8_hnorm))?.pipe);
        let quant_ffnmid = push_pipe(&mut pipes, Elem::new(gpu, b!(i_gatef), b!(i_y), b!(i_h), b!(sa_ffnmid), b!(q8_ffnmid))?.pipe);
        let quant_attn = push_pipe(&mut pipes, Elem::new(gpu, b!(i_attn), b!(i_y), b!(i_h), b!(sa_attn), b!(q8_attn))?.pipe);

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
                rms_idx[&il], push(elementwise::RMS_NORM_OUT, e as u32, eps, 0.0, 0, 0, 0), 1,
            ));
            steps.push(Step::Fixed(
                quant_xn, push(elementwise::QUANT, e as u32, 0.0, 0.0, 0, 0, 0),
                elementwise::Elem::groups(elementwise::QUANT, e as u32, 0),
            ));
            match cfg.block_kind(il) {
                BlockKind::Gdn => {
                    let blk = gdn_no;
                    gdn_no += 1;
                    for name in [
                        format!("blk.{il}.attn_qkv.weight"),
                        format!("blk.{il}.attn_gate.weight"),
                        format!("blk.{il}.ssm_beta.weight"),
                        format!("blk.{il}.ssm_alpha.weight"),
                    ] {
                        let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                        steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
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
                        push(elementwise::GATED_NORM, 0, eps, 0.0, hv as u32, sk as u32, 0),
                        hv as u32,
                    ));
                    steps.push(Step::Fixed(
                        quant_gdn, push(elementwise::QUANT, inner as u32, 0.0, 0.0, 0, 0, 0),
                        elementwise::Elem::groups(elementwise::QUANT, inner as u32, 0),
                    ));
                    let name = format!("blk.{il}.ssm_out.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                }
                BlockKind::Attn => {
                    let name = format!("blk.{il}.attn_q.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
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
                    steps.push(Step::Dyn(rope, nh as u32, Dyn::RopeQ));
                    for name in [format!("blk.{il}.attn_k.weight"), format!("blk.{il}.attn_v.weight")] {
                        let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                        steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                    }
                    steps.push(Step::Fixed(
                        knorm_idx[&il],
                        push(elementwise::HEAD_NORM, 0, eps, 0.0, nkv as u32, hd as u32, 0),
                        nkv as u32,
                    ));
                    steps.push(Step::Dyn(rope_k, nkv as u32, Dyn::RopeK));
                    steps.push(Step::Dyn(append_idx[&il], (nkv * hd / 256) as u32, Dyn::Append));
                    steps.push(Step::Dyn(attend_idx[&il], nh as u32, Dyn::Attend));
                    steps.push(Step::Fixed(
                        sigmul,
                        push(elementwise::SIGMUL, (nh * hd) as u32, 0.0, 0.0, 0, 0, (nh * hd) as u32),
                        (nh * hd).div_ceil(256) as u32,
                    ));
                    steps.push(Step::Fixed(
                        quant_attn, push(elementwise::QUANT, (nh * hd) as u32, 0.0, 0.0, 0, 0, 0),
                        elementwise::Elem::groups(elementwise::QUANT, (nh * hd) as u32, 0),
                    ));
                    let name = format!("blk.{il}.attn_output.weight");
                    let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                    steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
                }
                BlockKind::Mtp => {}
            }
            steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
            steps.push(Step::Fixed(
                post_idx[&il], push(elementwise::RMS_NORM_OUT, e as u32, eps, 0.0, 0, 0, 0), 1,
            ));
            steps.push(Step::Fixed(
                quant_hnorm, push(elementwise::QUANT, e as u32, 0.0, 0.0, 0, 0, 0),
                elementwise::Elem::groups(elementwise::QUANT, e as u32, 0),
            ));
            for name in [format!("blk.{il}.ffn_gate.weight"), format!("blk.{il}.ffn_up.weight")] {
                let mi = matvecs.iter().position(|m| m.name == name).unwrap();
                steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            }
            steps.push(Step::Fixed(
                silu_mul, push(elementwise::SILU_MUL, ffn as u32, 0.0, 0.0, 0, 0, 0),
                ffn.div_ceil(256) as u32,
            ));
            steps.push(Step::Fixed(
                quant_ffnmid, push(elementwise::QUANT, ffn as u32, 0.0, 0.0, 0, 0, 0),
                elementwise::Elem::groups(elementwise::QUANT, ffn as u32, 0),
            ));
            let name = format!("blk.{il}.ffn_down.weight");
            let mi = matvecs.iter().position(|m| m.name == name).unwrap();
            steps.push(Step::Fixed(mv_idx[&name], matvecs[mi].push.clone(), matvecs[mi].groups));
            steps.push(Step::Fixed(add, push(elementwise::ADD, e as u32, 0.0, 0.0, 0, 0, 0), e256));
        }
        steps.push(Step::Fixed(
            out_norm, push(elementwise::RMS_NORM_OUT, e as u32, eps, 0.0, 0, 0, 0), 1,
        ));
        steps.push(Step::Fixed(
            quant_hnorm, push(elementwise::QUANT, e as u32, 0.0, 0.0, 0, 0, 0),
            elementwise::Elem::groups(elementwise::QUANT, e as u32, 0),
        ));
        let mi = matvecs.iter().position(|m| m.name == "output.weight").unwrap();
        steps.push(Step::Fixed(
            mv_idx["output.weight"], matvecs[mi].push.clone(), matvecs[mi].groups,
        ));
        steps.push(Step::Fixed(
            argmax, push(elementwise::ARGMAX, vocab, 0.0, 0.0, 0, 0, 0), 1,
        ));

        Ok(GpuDecode {
            cfg: cfg.clone(),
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
            role_idx,
        })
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

        // dynamic pushes first (stable addresses for the dispatch list)
        let mut dyn_pushes: Vec<Vec<u8>> = Vec::new();
        for s in &self.steps {
            if let Step::Dyn(_, _, which) = s {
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
        let limit = self.debug_max_steps.unwrap_or(self.steps.len());
        let mut items: Vec<(&Pipe, &[u8], u32)> = Vec::with_capacity(limit);
        for s in self.steps.iter().take(limit) {
            match s {
                Step::Fixed(pi, push, groups) => {
                    if self.debug_only_matvecs && !self.is_matvec_pipe(*pi) {
                        continue;
                    }
                    items.push((&self.pipes[*pi], push, *groups));
                }
                Step::Dyn(pi, groups, _) => {
                    if self.debug_only_matvecs {
                        continue;
                    }
                    items.push((&self.pipes[*pi], &dyn_pushes[di], *groups));
                    di += 1;
                }
            }
        }
        let secs = gpu.run_many(&items, 1)?;
        let mut tok = vec![0f32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok))?;
        Ok((tok[0] as u32, secs))
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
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
        for (i, n) in &self.reset_idx {
            let zeros = vec![0f32; *n];
            gpu.write_buf(&self.keep[*i], bytemuck::cast_slice(&zeros))?;
        }
        Ok(())
    }
}
