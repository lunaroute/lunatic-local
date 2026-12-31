//! The Caramel-2 Vulkan engine proper (see `caramel_vk/mod.rs` for the pipe helpers).

use super::*;
use crate::caramel::cpu::{batch_patch_budget, inject_or_draw_noise, CaramelRequest, CaramelResult, CaramelStop, CaramelTiming, DecodedTake};
use crate::caramel::model::CaramelModel;
use crate::caramel::tables::FlowSchedule;
use vk::RecordedCmd;
use std::sync::Arc;
use std::time::Instant;
use anyhow::ensure;
use crate::caramel::config::Plan;

const MAX_TAKES: usize = 4;
const MAX_ROWS: usize = 256;
/// Host-rewritable aux slots (u32).
const AUX_STEP: usize = 0;
const AUX_PATCH: usize = 1;
const AUX_LMPOS: usize = 8; // B: LM position per take (RoPE)
const AUX_LMSLOT: usize = 16; // B: cache slot per take (write + attention mask)
const AUX_TEXTPOS: usize = 64; // MAX_ROWS
const AUX_TEXTSLOT: usize = 320; // MAX_ROWS
const AUX_FLOWPOS: usize = 600; // 2*4*11
const AUX_FLOWMAX: usize = 700; // 2*4*11
const AUX_FLOWKV: usize = 800; // 2*4*11
const AUX_ENCPOS: usize = 900; // 4*5
const AUX_ENCMAX: usize = 930; // 4*5
const AUX_ENCKV: usize = 960; // 4*5
const AUX_IDS: usize = 1000; // MAX_ROWS
const AUX_TOTAL: usize = 1300;

/// Bias vectors, in this order, live consecutively in the arena (padded to 8 floats).
const BIAS_NAMES: [(&str, usize); 11] = [
    ("lm_to_dit_proj", 1024),
    ("res_to_dit_proj", 1024),
    ("enc_to_lm_proj", 2048),
    ("fusion_concat_proj", 2048),
    ("stop_proj", 2048),
    ("fsq_layer.in_proj", 512),
    ("fsq_layer.out_proj", 2048),
    ("estimator.in_proj", 1024),
    ("estimator.cond_proj", 1024),
    ("estimator.out_proj", 64),
    ("feat_encoder.in_proj", 1024),
];
const BIAS: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

struct Layer {
    ln1: Pipe,
    q: Pipe,
    k: Pipe,
    v: Pipe,
    o: Pipe,
    ln2: Pipe,
    gate: Pipe,
    up: Pipe,
    down: Pipe,
}

/// Arena layout (float offsets).
#[allow(dead_code)] // kv_flow/kv_enc slots are reserved in the arena layout
struct Layout {
    biases: usize,
    special: usize,
    zeros: usize,
    sched: usize,
    temb: usize,
    noise: usize,
    patches: usize,
    x: usize,
    vel: usize,
    seq: usize,
    kv_flow: usize,
    mu: usize,
    cond: usize,
    xp: usize,
    lm_h: usize,
    res_h: usize,
    stop_h: usize,
    stop_logits: usize,
    feat: usize,
    enc_in: usize,
    kv_enc: usize,
    emb: usize,
    step_x: usize,
    qkv: usize,
    attn_out: usize,
    gate_up: usize,
    fsq_h: usize,
    fusion_in: usize,
    res_x: usize,
    text: usize,
    text_qkv: usize,
    text_attn: usize,
    text_gu: usize,
    text_fusion: usize,
    text_res: usize,
    /// Normed activations for the block currently running (never the residual stream itself).
    normed: usize,
    total: usize,
}

impl Layout {
    fn new() -> Self {
        let (b, cap, r) = (MAX_TAKES, 4096usize, MAX_ROWS);
        let mut o = 0usize;
        let mut a = |n: usize| {
            let s = (o + 3) & !3;
            o = s + n + (n & 1);
            s
        };
        let mut l = Self {
            biases: a(16384),
            special: a(1024),
            zeros: a(r * 2048),
            sched: a(2 * 64),
            temb: a(64 * 1024),
            noise: a(b * cap * 256),
            patches: a(b * cap * 256),
            x: a(b * 256),
            vel: a(2 * b * 11 * 64),
            seq: a(2 * b * 11 * 1024),
            kv_flow: a(2 * b * 11 * 256 * 2),
            mu: a(b * 2 * 1024),
            cond: a(b * 4 * 1024),
            xp: a(b * 4 * 1024),
            lm_h: a(b * 2048),
            res_h: a(b * 2048),
            stop_h: a(b * 2048),
            stop_logits: a(b * 2),
            feat: a(b * 4 * 1024),
            enc_in: a(b * 5 * 1024),
            kv_enc: a(b * 5 * 256 * 2),
            emb: a(b * 2048),
            step_x: a(b * 2048),
            qkv: a(b * 2560),
            attn_out: a(b * 2048),
            gate_up: a(b * 20480),
            fsq_h: a(b * 512),
            fusion_in: a(b * 4096),
            res_x: a(b * 2048),
            text: a(r * 2048),
            text_qkv: a(r * 2560),
            text_attn: a(r * 2048),
            text_gu: a(r * 20480),
            text_fusion: a(r * 4096),
            text_res: a(r * 2048),
            normed: a(r * 4096),
            total: 0,
        };
        l.total = o + 1024;
        l
    }
}

/// A pending dispatch with owned push constants (converted to `Item`s once all params exist).
struct Cmd<'a> {
    pipe: &'a Pipe,
    p: CaramelParams,
    gx: u32,
    gy: u32,
    bar: bool,
}

fn cmd<'a>(items: &mut Vec<Cmd<'a>>, pipe: &'a Pipe, p: CaramelParams, g: u32) {
    items.push(Cmd { pipe, p, gx: g, gy: 1, bar: true });
}

fn cmd2<'a>(items: &mut Vec<Cmd<'a>>, pipe: &'a Pipe, p: CaramelParams, (gx, gy): (u32, u32), bar: bool) {
    items.push(Cmd { pipe, p, gx, gy, bar });
}

fn items_of<'a>(cmds: &'a [Cmd<'a>], ps: &'a [CaramelParams]) -> Vec<Item<'a>> {
    cmds.iter().zip(ps).map(|(c, p)| dispatch2(c.pipe, p, c.gx, c.gy, c.bar)).collect()
}

thread_local! {
    /// Arena offset of the normed-activation scratch for the block being recorded.
    static H_NORMED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn bias_off(lay: &Layout, i: usize) -> usize {
    let mut off = lay.biases;
    for (n, len) in BIAS_NAMES.iter().take(BIAS[i]) {
        off += len + 8;
        let _ = n;
    }
    off
}

/// `out[M][N] = x[M][K] . W^T (+ bias)`; bit 1 accumulates into `out`, bit 2 reads packed bfloat `x`.
/// `xmx` selects the 32x32 cooperative-matrix tile grid (also used for M == 1).
fn lin(xmx: bool, k: usize, n: usize, m: usize, x: usize, xs: usize, out: usize, os: usize, bias: Option<usize>, accum: bool) -> (CaramelParams, (u32, u32)) {
    lin_ex(xmx, k, n, m, x, xs, out, os, bias, accum, false)
}

fn lin_ex(xmx: bool, k: usize, n: usize, m: usize, x: usize, xs: usize, out: usize, os: usize, bias: Option<usize>, accum: bool, x_bf16: bool) -> (CaramelParams, (u32, u32)) {
    let flags = (bias.is_some() as usize) | ((accum as usize) << 1) | ((x_bf16 as usize) << 2);
    let mut p = CaramelParams::new(k, n, m, flags);
    p.n4 = xs as u32;
    p.n5 = os as u32;
    p.o0 = x as u32;
    p.o1 = out as u32;
    p.o2 = bias.unwrap_or(0) as u32;
    (p, linear_grid_xmx(m, k, n, xmx))
}

fn norm(hidden: usize, m: usize, eps: f32, at: usize) -> (CaramelParams, u32) {
    let mut p = CaramelParams::new(hidden, 0, m, 0);
    p.f0 = eps;
    p.o0 = at as u32;
    (p, m as u32)
}

/// Out-of-place RMSNorm `src -> dst` writing `half` (`f16_act = true`) or `float` (`false`).
fn norm_out(hidden: usize, m: usize, eps: f32, src: usize, dst: usize, f16_act: bool) -> (CaramelParams, u32) {
    let mut p = CaramelParams::new(hidden, 0, m, if f16_act { 3 } else { 1 });
    p.f0 = eps;
    p.o0 = src as u32;
    p.o1 = dst as u32;
    (p, m as u32)
}

/// SwiGLU `dst = silu(gate) * up`, writing packed `half` to a disjoint `dst` when `f16_act = true`.
fn swiglu_ex(m: usize, inter: usize, gate_up: usize, dst: usize, f16_act: bool) -> (CaramelParams, u32) {
    let mut p = CaramelParams::new(m, inter, 0, f16_act as usize);
    p.o0 = gate_up as u32;
    p.o1 = (gate_up + m * inter) as u32;
    p.o2 = dst as u32;
    (p, ((m * inter) as u32).div_ceil(256))
}

/// Native Metal engine (Apple Silicon).
#[allow(dead_code)] // fields are kept alive for their Vulkan objects/views
pub struct CaramelVk {
    // NOTE: `gpu` is the last field so every Buf / Pipe / RecordedCmd (which borrow the Vulkan
    // device through `Gpu`) drops before `Gpu::drop` destroys the device.

    /// Recorded (prep, flow step, autoregressive step) commands of the current request.
    rec: Vec<(RecordedCmd, RecordedCmd, RecordedCmd)>,
    rec_tmp: Vec<(RecordedCmd, RecordedCmd, RecordedCmd)>,
    /// Combined per-patch command: prep + noise copy + all (steps - zero) flow steps in one submit.
    rec_flow_all: Option<RecordedCmd>,
    /// Patch cap the recorded commands were built for (per-take stride in `patches`).
    patches_cap: usize,
    weights: Arc<crate::caramel::weights::CaramelWeights>,
    host: CaramelModel,
    vocoder: CaramelVocoderGpu,
    tokenizer: crate::caramel::tokenize::CaramelTokenizer,
    ffmpeg: Option<std::path::PathBuf>,
    ref_vecs: Vec<Vec<f64>>,
    base: Vec<Layer>,
    res: Vec<Layer>,
    enc: Vec<Layer>,
    flow: Vec<Layer>,
    norm_base: Pipe,
    norm_res: Pipe,
    norm_enc: Pipe,
    norm_flow: Pipe,
    rope_lm: Pipe,
    rope_local: Pipe,
    kvwrite_local: Pipe,
    attn_local: Pipe,
    swiglu_p: Pipe,
    silu: Pipe,
    fsq: Pipe,
    flow_update: Pipe,
    seq_build: Pipe,
    concat2rows: Pipe,
    build_rows: Pipe,
    copy: Pipe,
    embed: Pipe,
    lm_to_dit: Pipe,
    res_to_dit: Pipe,
    enc_to_lm: Pipe,
    fusion: Pipe,
    stop_proj: Pipe,
    stop_head: Pipe,
    fsq_in: Pipe,
    fsq_out: Pipe,
    est_in: Pipe,
    est_cond: Pipe,
    est_out: Pipe,
    fe_in: Pipe,
    cache: Option<(Pipe, Pipe)>, // kvwrite, attn bound to the current cache buffers
    lay: Layout,
    act: Buf,
    aux: Buf,
    cos_lm: Buf,
    sin_lm: Buf,
    cos_local: Buf,
    sin_local: Buf,
    kv: Option<(Buf, Buf)>,
    cache_len: usize,
    /// Weight subviews (kept alive for the pipelines that bind them).
    weight_bufs: Vec<Buf>,
    /// Linear runs on the Intel XMX cooperative-matrix kernel (32x32 tile grid for every M).
    xmx: bool,
    gpu: Gpu,
}

impl CaramelVk {
    pub fn load(gpu: Gpu, dir: &Path) -> Result<Self> {
        let weights = Arc::new(crate::caramel::weights::CaramelWeights::open(dir)?);
        let cfg = &weights.cfg;
        let host = CaramelModel::new(Arc::clone(&weights));
        let vocoder = CaramelVocoderGpu::load(&gpu, &weights)?;
        let tokenizer = crate::caramel::tokenize::CaramelTokenizer::from_dir(dir)?;
        let lay = Layout::new();
        let act = alloc_f32(&gpu, lay.total)?;
        let aux = alloc_u32(&gpu, AUX_TOTAL)?;
        let (cos_lm, sin_lm) = upload_rope(&gpu, 8192, cfg)?;
        let (cos, sin) = tables::rope_table(64, 128, cfg.backbone.rope_theta, &cfg.backbone.rope_short_factor)?;
        let (cos_local, sin_local) = (upload_f32(&gpu, &cos)?, upload_f32(&gpu, &sin)?);
        let bufs = std::cell::RefCell::new(Vec::new());
        // Upload the model safetensors data once (all tensors are 64-byte aligned there); every
        // weight is a subview of that buffer.
        let (path, _, _) = weights.file_range("base_lm.embed_tokens.weight")?;
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let xmx = linear_uses_xmx(&gpu);
        let parent = gpu.alloc(bytes.len() as u64)?;
        gpu.write_buf(&parent, &bytes)?;
        drop(bytes);
        bufs.borrow_mut().push(parent);
        let w = |name: &str| -> Result<usize> {
            let (_, off, len) = weights.file_range(name)?;
            let sub = gpu.subview(&bufs.borrow()[0], off, len)?;
            let mut v = bufs.borrow_mut();
            v.push(sub);
            Ok(v.len() - 1)
        };
        let wb = |_i: usize| -> std::cell::Ref<'_, Vec<Buf>> { bufs.borrow() };
        let linear = |name: &str| -> Result<Pipe> {
            let i = w(name)?;
            let b = wb(i);
            compile_op(&gpu, COps::Linear, &[&act, &b[i], &act, &act, &b[i], &act], "")
        };
        let normp = |name: &str| -> Result<Pipe> {
            let i = w(name)?;
            let b = wb(i);
            compile_op(&gpu, COps::Rmsnorm, &[&act, &b[i]], "")
        };
        let layer = |prefix: &str| -> Result<Layer> {
            let ln1 = normp(&format!("{prefix}.input_layernorm.weight"))?;
            let ln2 = normp(&format!("{prefix}.post_attention_layernorm.weight"))?;
            let iq = w(&format!("{prefix}.self_attn.q_proj.weight"))?;
            let ik = w(&format!("{prefix}.self_attn.k_proj.weight"))?;
            let iv = w(&format!("{prefix}.self_attn.v_proj.weight"))?;
            let io = w(&format!("{prefix}.self_attn.o_proj.weight"))?;
            let ig = w(&format!("{prefix}.mlp.gate_proj.weight"))?;
            let iu = w(&format!("{prefix}.mlp.up_proj.weight"))?;
            let id = w(&format!("{prefix}.mlp.down_proj.weight"))?;
            let b = wb(iq);
            Ok(Layer {
                ln1,
                q: compile_op(&gpu, COps::Linear, &[&act, &b[iq], &act, &act, &b[iq], &act], "")?,
                k: compile_op(&gpu, COps::Linear, &[&act, &b[ik], &act, &act, &b[ik], &act], "")?,
                v: compile_op(&gpu, COps::Linear, &[&act, &b[iv], &act, &act, &b[iv], &act], "")?,
                o: compile_op(&gpu, COps::Linear, &[&act, &b[io], &act, &act, &b[io], &act], "")?,
                ln2,
                gate: compile_op(&gpu, COps::Linear, &[&act, &b[ig], &act, &act, &b[ig], &act], "")?,
                up: compile_op(&gpu, COps::Linear, &[&act, &b[iu], &act, &act, &b[iu], &act], "")?,
                down: compile_op(&gpu, COps::Linear, &[&act, &b[id], &act, &act, &b[id], &act], "")?,
            })
        };
        let stack = |prefix: &str, n: usize| -> Result<Vec<Layer>> {
            (0..n).map(|l| layer(&format!("{prefix}.layers.{l}"))).collect()
        };
        // Bias vectors and the encoder's special token into the arena; zero the fusion padding.
        let mut all = vec![0.0f32; 16384];
        for i in 0..BIAS_NAMES.len() {
            let t = weights.tensor(&format!("{}.bias", BIAS_NAMES[i].0))?;
            let bytes = t.as_bf16()?;
            let base = bias_off(&lay, i) - lay.biases;
            for j in 0..t.len() {
                all[base + j] = f32::from_bits((u16::from_le_bytes([bytes[j * 2], bytes[j * 2 + 1]]) as u32) << 16);
            }
        }
        gpu.write_buf_at(&act, (lay.biases * 4) as u64, bytemuck::cast_slice(&all))?;
        let t = weights.tensor("feat_encoder.special_token")?;
        let bytes = t.as_bf16()?;
        let cls: Vec<f32> = (0..t.len()).map(|j| f32::from_bits((u16::from_le_bytes([bytes[j * 2], bytes[j * 2 + 1]]) as u32) << 16)).collect();
        gpu.write_buf_at(&act, (lay.special * 4) as u64, bytemuck::cast_slice(&cls))?;
        gpu.run_items(&[Item::Fill(&act, (lay.zeros * 4) as u64, (MAX_ROWS * 2048 * 4) as u64, 0, true)], 1)?;
        let mut ref_vecs = Vec::new();
        for v in 0..crate::caramel::CARAMEL_VOICES.len() {
            ref_vecs.push(crate::caramel::score::reference_vector(&weights.voice_tensor(v, "vec")?.as_f32()?));
        }
        Ok(Self {
            base: stack("base_lm", cfg.backbone.num_layers)?,
            res: stack("residual_lm", cfg.backbone.residual_layers)?,
            enc: stack("feat_encoder.encoder", cfg.encoder.num_layers)?,
            flow: stack("estimator.decoder", cfg.flow.num_layers)?,
            norm_base: normp("base_lm.norm.weight")?,
            norm_res: normp("residual_lm.norm.weight")?,
            norm_enc: normp("feat_encoder.encoder.norm.weight")?,
            norm_flow: normp("estimator.decoder.norm.weight")?,
            rope_lm: compile_op(&gpu, COps::Rope, &[&act, &cos_lm, &sin_lm, &aux], "")?,
            rope_local: compile_op(&gpu, COps::Rope, &[&act, &cos_local, &sin_local, &aux], "")?,
            kvwrite_local: compile_op(&gpu, COps::KvWrite, &[&act, &act, &act, &aux], "")?,
            attn_local: compile_op(&gpu, COps::Attn, &[&act, &act, &act, &aux], "")?,
            swiglu_p: compile_op(&gpu, COps::Swiglu, &[&act], "")?,
            silu: compile_op(&gpu, COps::Silu, &[&act], "")?,
            fsq: compile_op(&gpu, COps::Fsq, &[&act], "")?,
            flow_update: compile_op(&gpu, COps::FlowUpdate, &[&act, &aux], "")?,
            seq_build: compile_op(&gpu, COps::SeqBuild, &[&act, &aux], "")?,
            concat2rows: compile_op(&gpu, COps::Concat2Rows, &[&act], "")?,
            build_rows: compile_op(&gpu, COps::BuildRows, &[&act], "")?,
            copy: compile_op(&gpu, COps::CopyStrided, &[&act, &aux], "")?,
            embed: {
                let i = w("base_lm.embed_tokens.weight")?;
                let b = wb(i);
                compile_op(&gpu, COps::Embed, &[&act, &b[i], &aux], "")?
            },
            lm_to_dit: linear("lm_to_dit_proj.weight")?,
            res_to_dit: linear("res_to_dit_proj.weight")?,
            enc_to_lm: linear("enc_to_lm_proj.weight")?,
            fusion: linear("fusion_concat_proj.weight")?,
            stop_proj: linear("stop_proj.weight")?,
            stop_head: linear("stop_head.weight")?,
            fsq_in: linear("fsq_layer.in_proj.weight")?,
            fsq_out: linear("fsq_layer.out_proj.weight")?,
            est_in: linear("estimator.in_proj.weight")?,
            est_cond: linear("estimator.cond_proj.weight")?,
            est_out: linear("estimator.out_proj.weight")?,
            fe_in: linear("feat_encoder.in_proj.weight")?,
            gpu, weights, host, vocoder, tokenizer, ffmpeg: crate::caramel::master::find_ffmpeg(), ref_vecs,
            cache: None, lay, act, aux, cos_lm, sin_lm, cos_local, sin_local, kv: None, cache_len: 0,
            rec: Vec::new(),
            rec_tmp: Vec::new(),
            rec_flow_all: None,
            patches_cap: 1,
            weight_bufs: bufs.into_inner(),
            xmx,
        })
    }
}

/// One transformer block over `m` rows with the residual stream at `x` (in place).
#[allow(clippy::too_many_arguments)]
fn block<'a>(
    items: &mut Vec<Cmd<'a>>,
    xmx: bool,
    t: &'a Layer,
    copy_pipe: &'a Pipe,
    swiglu: &'a Pipe,
    eps: f32,
    hidden: usize,
    inter: usize,
    m: usize,
    x: usize,
    qkv: usize,
    attn_out: usize,
    gate_up: usize,
    rope: Option<(&'a Pipe, usize)>,
    kv: Option<(&'a Pipe, usize, usize, usize, usize)>, // pipe, k cache, v cache, slots_aux, per-row cache stride (0 = shared)
    attn: (&'a Pipe, usize, usize, usize, usize, usize), // pipe, k cache, v cache, stride, rows per sequence, max-key aux
) {
    // q is always 16 heads x 128 = 2048 wide (also for the 1024-hidden stacks); k/v are 256 wide.
    const Q_DIM: usize = 2048;
    let (q_off, k_off, v_off) = (qkv, qkv + m * Q_DIM, qkv + m * Q_DIM + m * 256);
    let h = H_NORMED.with(|c| c.get());
    let _ = copy_pipe;
    let (p, g) = norm_out(hidden, m, eps, x, h, false);
    cmd(items, &t.ln1, p, g);
    let (p, g) = lin_ex(xmx, hidden, Q_DIM, m, h, hidden, q_off, Q_DIM, None, false, false);
    cmd2(items, &t.q, p, g, true);
    let (p, g) = lin_ex(xmx, hidden, 256, m, h, hidden, k_off, 256, None, false, false);
    cmd2(items, &t.k, p, g, false);
    let (p, g) = lin_ex(xmx, hidden, 256, m, h, hidden, v_off, 256, None, false, false);
    cmd2(items, &t.v, p, g, false);
    if let Some((pipe, pos_aux)) = rope {
        let p = CaramelParams::new(m, 0, 0, 0).offsets(q_off, k_off, pos_aux, 0, 0);
        cmd(items, pipe, p, (m * 18) as u32);
    }
    if let Some((pipe, cache_off, v_cache_off, slots_aux, cache_stride)) = kv {
        let mut p = CaramelParams::new(0, cache_stride, 1, 0).offsets(k_off, v_off, cache_off, v_cache_off, slots_aux);
        p.n1 = cache_stride as u32;
        cmd(items, pipe, p, m as u32);
    }
    let (pipe, cache_off, v_cache_off, stride, rows_per_seq, max_aux) = attn;
    let p = CaramelParams::new(m, stride, rows_per_seq, 0).offsets(q_off, cache_off, attn_out, v_cache_off, max_aux);
    cmd(items, pipe, p, (m * 8) as u32);
    let (p, g) = lin_ex(xmx, Q_DIM, hidden, m, attn_out, Q_DIM, x, hidden, None, true, false);
    cmd2(items, &t.o, p, g, true);
    let (p, g) = norm_out(hidden, m, eps, x, h, false);
    cmd(items, &t.ln2, p, g);
    let (p, g) = lin_ex(xmx, hidden, inter, m, h, hidden, gate_up, inter, None, false, false);
    cmd2(items, &t.gate, p, g, true);
    let (p, g) = lin_ex(xmx, hidden, inter, m, h, hidden, gate_up + m * inter, inter, None, false, false);
    cmd2(items, &t.up, p, g, false);
    let (p, g) = swiglu_ex(m, inter, gate_up, gate_up, false);
    cmd(items, swiglu, p, g);
    let (p, g) = lin_ex(xmx, inter, hidden, m, gate_up, inter, x, hidden, None, true, false);
    cmd2(items, &t.down, p, g, true);
}

impl CaramelVk {
    pub fn encode(&self, text: &str, tone: &str) -> Result<Vec<u32>> {
        crate::caramel::encode_text(&self.tokenizer, text, tone)
    }

    fn cfg(&self) -> &CaramelConfig {
        &self.weights.cfg
    }

    fn bias(&self, i: usize) -> Option<usize> {
        Some(bias_off(&self.lay, i))
    }

    /// KV caches `[MAX_TAKES][layers][cache_len][256]` (k, v) and the pipes bound to them.
    fn ensure_cache(&mut self, cache_len: usize) -> Result<()> {
        if self.cache_len != cache_len || self.kv.is_none() {
            let layers = self.cfg().backbone.num_layers + self.cfg().backbone.residual_layers;
            let n = MAX_TAKES * layers * cache_len * 256;
            let (kc, vc) = (alloc_f32(&self.gpu, n)?, alloc_f32(&self.gpu, n)?);
            let kvwrite = compile_op(&self.gpu, COps::KvWrite, &[&self.act, &kc, &vc, &self.aux], "")?;
            let attn = compile_op(&self.gpu, COps::Attn, &[&self.act, &kc, &vc, &self.aux, &kc, &vc], "")?;
            self.kv = Some((kc, vc));
            self.cache = Some((kvwrite, attn));
            self.cache_len = cache_len;
        }
        Ok(())
    }

    /// Text prefill for all takes: `lm_h`, `res_h` ([B][2048]) and the voice+text KV caches.
    fn prefill(&mut self, ids: &[u32], voice: usize, b: usize, plan: &crate::caramel::config::Plan) -> Result<()> {
        let (l, c) = (ids.len(), plan.cache_len);
        ensure!(l <= MAX_ROWS, "text of {l} tokens exceeds the {}-token prefill pass", MAX_ROWS);
        let nb = self.cfg().backbone.num_layers;
        let layers = nb + self.cfg().backbone.residual_layers;
        let eps = self.cfg().eps(&self.cfg().backbone);
        let (hidden, inter) = (self.cfg().backbone.hidden_size, self.cfg().backbone.intermediate_size);
        let ref_len = plan.prefix_len - l;
        self.ensure_cache(c)?;
        let (kc, vc) = self.kv.as_ref().unwrap();
        let (kvw, attn) = self.cache.as_ref().unwrap();
        let lay = &self.lay;
        let g = &self.gpu;
        H_NORMED.with(|c| c.set(lay.normed));
        // Voice prefix K/V (BF16, [layers][kv_heads][ref_len][128]) -> take 0's slot-major caches.
        let slot_major = |part: &str| -> Result<Vec<f32>> {
            let t = self.weights.voice_tensor(voice, part)?;
            let bytes = t.as_bf16()?;
            let v: Vec<f32> = (0..t.len()).map(|i| f32::from_bits((u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32) << 16)).collect();
            let (nl, rl) = (t.shape[0], t.shape[3]);
            let mut out = vec![0.0; nl * rl * 256];
            for layer in 0..nl {
                for h in 0..2 {
                    for s in 0..rl {
                        out[layer * rl * 256 + s * 256 + h * 128..layer * rl * 256 + s * 256 + (h + 1) * 128]
                            .copy_from_slice(&v[(layer * 2 + h) * rl * 128 + s * 128..(layer * 2 + h) * rl * 128 + (s + 1) * 128]);
                    }
                }
            }
            Ok(out)
        };
        for (buf, part, base_layer) in [(kc, "bk", 0usize), (vc, "bv", 0), (kc, "rk", nb), (vc, "rv", nb)] {
            let v = slot_major(part)?;
            let n_layers = v.len() / (ref_len * 256);
            for layer in 0..n_layers {
                g.write_buf_at(buf, (((base_layer + layer) * c * 256) * 4) as u64, bytemuck::cast_slice(&v[layer * ref_len * 256..(layer + 1) * ref_len * 256]))?;
            }
        }
        let text_pos: Vec<u32> = (0..l as u32).map(|i| ref_len as u32 + i).collect();
        write_u32_at(g, &self.aux, AUX_TEXTPOS, &text_pos)?;
        write_u32_at(g, &self.aux, AUX_TEXTSLOT, &text_pos)?;
        write_u32_at(g, &self.aux, AUX_IDS, ids)?;
        let mut items: Vec<Cmd<'_>> = Vec::new();
        let p = CaramelParams::new(hidden, 0, l, 0).offsets(lay.text, AUX_IDS, 0, 0, 0);
        cmd(&mut items, &self.embed, p, l as u32);
        let per = c * 256;
        for (li, t) in self.base.iter().enumerate() {
            block(&mut items, self.xmx, t, &self.copy, &self.swiglu_p, eps, hidden, inter, l, lay.text, lay.text_qkv, lay.text_attn, lay.text_gu,
                  Some((&self.rope_lm, AUX_TEXTPOS)), Some((kvw, li * per, li * per, AUX_TEXTSLOT, 0)), (attn, li * per, li * per, 0, 1, AUX_TEXTPOS));
        }
        let (p, gg) = norm(hidden, l, eps, lay.text);
        cmd(&mut items, &self.norm_base, p, gg);
        // Residual LM input: [enc_out_row | zeros] through the fusion projection.
        {
            let mut p = CaramelParams::new(l, 2048, 0, 0).offsets(lay.text, lay.zeros, lay.text_fusion, 0, 0);
            p.n1 = 2048;
            let _ = &mut p;
            let p = CaramelParams::new(l, 2048, 0, 0).offsets(lay.text, lay.zeros, lay.text_fusion, 0, 0);
            cmd(&mut items, &self.concat2rows, p, (l * 2 * 8) as u32);
        }
        let (p, gg) = lin(self.xmx, 4096, 2048, l, lay.text_fusion, 4096, lay.text_res, 2048, self.bias(3), false);
        cmd2(&mut items, &self.fusion, p, gg, true);
        for (li, t) in self.res.iter().enumerate() {
            block(&mut items, self.xmx, t, &self.copy, &self.swiglu_p, eps, hidden, inter, l, lay.text_res, lay.text_qkv, lay.text_attn, lay.text_gu,
                  None, Some((kvw, (nb + li) * per, (nb + li) * per, AUX_TEXTSLOT, 0)), (attn, (nb + li) * per, (nb + li) * per, 0, 1, AUX_TEXTPOS));
        }
        let (p, gg) = norm(hidden, l, eps, lay.text_res);
        cmd(&mut items, &self.norm_res, p, gg);
        let ps: Vec<CaramelParams> = items.iter().map(|c| c.p).collect();
        g.run_items(&items_of(&items, &ps), 1)?;
        // Replicate the caches and the final hidden states to every take.
        let per_take = (layers * c * 256 * 4) as u64;
        let mut copies: Vec<Item<'_>> = Vec::new();
        for b_i in 1..b as u64 {
            copies.push(Item::Copy(kc, 0, kc, b_i * per_take, per_take));
            copies.push(Item::Copy(vc, 0, vc, b_i * per_take, per_take));
        }
        let mut items: Vec<Cmd<'_>> = Vec::new();
        let p = CaramelParams::new(b, 2048, 0, u32::MAX as usize).offsets(lay.lm_h, lay.text + (l - 1) * 2048, 1, 0, 0);
        cmd(&mut items, &self.copy, p, (b * 2048 / 256) as u32);
        let p = CaramelParams::new(b, 2048, 0, u32::MAX as usize).offsets(lay.res_h, lay.text_res + (l - 1) * 2048, 1, 0, 0);
        cmd(&mut items, &self.copy, p, (b * 2048 / 256) as u32);
        let ps: Vec<CaramelParams> = items.iter().map(|c| c.p).collect();
        let mut all = copies;
        all.extend(items_of(&items, &ps));
        g.run_items(&all, 1)?;
        Ok(())
    }

    /// Per-patch command recorded for `b` takes, a patch cap, and flow schedule `(zero..steps)`.
    fn record(&mut self, b: usize, cap: usize, steps: usize, zero: usize) -> Result<()> {
        let lay = &self.lay;
        self.patches_cap = cap.max(1);
        let cfg = self.cfg();
        let (nb, ne, nf, nr) = (cfg.backbone.num_layers, cfg.encoder.num_layers, cfg.flow.num_layers, cfg.backbone.residual_layers);
        let layers = nb + nr;
        let c = self.cache_len;
        let (hidden, inter_b) = (cfg.backbone.hidden_size, cfg.backbone.intermediate_size);
        let (hs, inter_s) = (cfg.encoder.hidden_size, cfg.encoder.intermediate_size);
        let (eps_b, eps_s) = (cfg.eps(&cfg.backbone), cfg.eps(&cfg.encoder));
        let per = c * 256;
        let cache_stride = layers * per;
        H_NORMED.with(|c| c.set(lay.normed));
        let (kvw, attn) = self.cache.as_ref().unwrap();
        // Static aux tables for this b.
        let rows_f = 2 * b * 11;
        write_u32_at(&self.gpu, &self.aux, AUX_FLOWPOS, &(0..rows_f as u32).map(|r| r % 11).collect::<Vec<_>>())?;
        // Attention counts are relative to each sequence's cache block: 11 keys for every flow row, 5 for the encoder.
        write_u32_at(&self.gpu, &self.aux, AUX_FLOWMAX, &vec![10u32; rows_f])?;
        write_u32_at(&self.gpu, &self.aux, AUX_FLOWKV, &(0..rows_f as u32).collect::<Vec<_>>())?;
        let rows_e = b * 5;
        write_u32_at(&self.gpu, &self.aux, AUX_ENCPOS, &(0..rows_e as u32).map(|r| r % 5).collect::<Vec<_>>())?;
        write_u32_at(&self.gpu, &self.aux, AUX_ENCMAX, &vec![4u32; rows_e])?;
        write_u32_at(&self.gpu, &self.aux, AUX_ENCKV, &(0..rows_e as u32).collect::<Vec<_>>())?;
        // Prep: mu and cond for the next patch.
        let mut prep: Vec<Cmd<'_>> = Vec::new();
        let (p, g) = lin(self.xmx, 2048, 1024, b, lay.lm_h, 2048, lay.mu, 2048, self.bias(0), false);
        cmd2(&mut prep, &self.lm_to_dit, p, g, true);
        let (p, g) = lin(self.xmx, 2048, 1024, b, lay.res_h, 2048, lay.mu + 1024, 2048, self.bias(1), false);
        cmd2(&mut prep, &self.res_to_dit, p, g, false);
        let (p, g) = lin(self.xmx, 64, 1024, 4 * b, lay.x, 64, lay.cond, 1024, self.bias(8), false);
        cmd2(&mut prep, &self.est_cond, p, g, false);
        // One flow step.
        let mut flow: Vec<Cmd<'_>> = Vec::new();
        let (p, g) = lin(self.xmx, 64, 1024, 4 * b, lay.x, 64, lay.xp, 1024, self.bias(7), false);
        cmd2(&mut flow, &self.est_in, p, g, true);
        // Sequence rows: 2 branches x 11 tokens per take (rows_f already counts both branches x tokens).
        let p = CaramelParams::new(b, 1024, 0, AUX_STEP).offsets(lay.seq, lay.mu, lay.temb, lay.cond, lay.xp);
        cmd(&mut flow, &self.seq_build, p, rows_f as u32);
        let m = rows_f;
        let flow_k = lay.text_qkv + m * 2048;
        let flow_v = flow_k + m * 256;
        for t in &self.flow {
            // Read K/V directly from qkv (no redundant identity kvwrite_local copy or barrier).
            block(&mut flow, self.xmx, t, &self.copy, &self.swiglu_p, eps_s, hs, inter_s, m, lay.seq, lay.text_qkv, lay.text_attn, lay.text_gu,
                  Some((&self.rope_local, AUX_FLOWPOS)), None,
                  (&self.attn_local, flow_k, flow_v, 11 * 256, 11, AUX_FLOWMAX));
        }
        let (p, g) = norm(hs, m, eps_s, lay.seq);
        cmd(&mut flow, &self.norm_flow, p, g);
        let (p, g) = lin(self.xmx, hs, 64, m, lay.seq, hs, lay.vel, 64, self.bias(9), false);
        cmd2(&mut flow, &self.est_out, p, g, true);
        let p = CaramelParams::new(b, 11 * 64, 0, AUX_STEP).offsets(lay.x, lay.vel, 0, 0, 0);
        let p = {
            let mut q = p;
            q.n4 = lay.sched as u32;
            q.n5 = (7 * 64) as u32;
            q
        };
        cmd(&mut flow, &self.flow_update, p, b as u32);
        // One autoregressive step.
        let mut ar: Vec<Cmd<'_>> = Vec::new();
        let (p, g) = lin(self.xmx, 2048, 2048, b, lay.lm_h, 2048, lay.stop_h, 2048, self.bias(4), false);
        cmd2(&mut ar, &self.stop_proj, p, g, true);
        let (p, g) = elem_count(b * 2048, lay.stop_h);
        cmd(&mut ar, &self.silu, p, g);
        let (p, g) = lin(self.xmx, 2048, 2, b, lay.stop_h, 2048, lay.stop_logits, 2, None, false);
        cmd2(&mut ar, &self.stop_head, p, g, true);
        // Patch encoder.
        let (p, g) = lin(self.xmx, 64, 1024, 4 * b, lay.x, 64, lay.feat, 1024, self.bias(10), false);
        cmd2(&mut ar, &self.fe_in, p, g, false);
        let p = CaramelParams::new(1, 5, b, 1024).offsets(lay.enc_in, 0, lay.special, lay.feat, 0);
        cmd(&mut ar, &self.build_rows, p, (b * 5) as u32);
        let enc_k = lay.text_qkv + rows_e * 2048;
        let enc_v = enc_k + rows_e * 256;
        for t in &self.enc {
            block(&mut ar, self.xmx, t, &self.copy, &self.swiglu_p, eps_s, hs, inter_s, rows_e, lay.enc_in, lay.text_qkv, lay.text_attn, lay.text_gu,
                  Some((&self.rope_local, AUX_ENCPOS)), None,
                  (&self.attn_local, enc_k, enc_v, 5 * 256, 5, AUX_ENCMAX));
        }
        let (p, g) = norm(hs, rows_e, eps_s, lay.enc_in);
        cmd(&mut ar, &self.norm_enc, p, g);
        let (p, g) = lin(self.xmx, hs, 2048, b, lay.enc_in, 5 * hs, lay.emb, 2048, self.bias(2), false);
        cmd2(&mut ar, &self.enc_to_lm, p, g, true);
        let p = CaramelParams::new(b, 2048, 0, u32::MAX as usize).offsets(lay.step_x, lay.emb, 1, 1, 0);
        cmd(&mut ar, &self.copy, p, (b * 2048 / 256) as u32);
        for (li, t) in self.base.iter().enumerate() {
            block(&mut ar, self.xmx, t, &self.copy, &self.swiglu_p, eps_b, hidden, inter_b, b, lay.step_x, lay.qkv, lay.attn_out, lay.gate_up,
                  Some((&self.rope_lm, AUX_LMPOS)), Some((kvw, li * per, li * per, AUX_LMSLOT, cache_stride)), (attn, li * per, li * per, cache_stride, 1, AUX_LMPOS));
        }
        let (p, g) = norm(hidden, b, eps_b, lay.step_x);
        cmd(&mut ar, &self.norm_base, p, g);
        let (p, g) = lin(self.xmx, 2048, 512, b, lay.step_x, 2048, lay.fsq_h, 512, self.bias(5), false);
        cmd2(&mut ar, &self.fsq_in, p, g, true);
        let (p, g) = elem_count(b * 512, lay.fsq_h);
        cmd(&mut ar, &self.fsq, p, g);
        let (p, g) = lin(self.xmx, 512, 2048, b, lay.fsq_h, 512, lay.lm_h, 2048, self.bias(6), false);
        cmd2(&mut ar, &self.fsq_out, p, g, true);
        let p = CaramelParams::new(b, 2048, 0, 0).offsets(lay.lm_h, lay.emb, lay.fusion_in, 0, 0);
        cmd(&mut ar, &self.concat2rows, p, (b * 2 * 8) as u32);
        let (p, g) = lin(self.xmx, 4096, 2048, b, lay.fusion_in, 4096, lay.res_x, 2048, self.bias(3), false);
        cmd2(&mut ar, &self.fusion, p, g, true);
        for (li, t) in self.res.iter().enumerate() {
            block(&mut ar, self.xmx, t, &self.copy, &self.swiglu_p, eps_b, hidden, inter_b, b, lay.res_x, lay.qkv, lay.attn_out, lay.gate_up,
                  None, Some((kvw, (nb + li) * per, (nb + li) * per, AUX_LMSLOT, cache_stride)), (attn, (nb + li) * per, (nb + li) * per, cache_stride, 1, AUX_LMPOS));
        }
        let (p, g) = norm(hidden, b, eps_b, lay.res_x);
        cmd(&mut ar, &self.norm_res, p, g);
        let p = CaramelParams::new(b, 2048, 0, u32::MAX as usize).offsets(lay.res_h, lay.res_x, 1, 1, 0);
        cmd(&mut ar, &self.copy, p, (b * 2048 / 256) as u32);
        // patches[b][patch][256]: per-take stride `cap`, destination row selected by the patch index.
        let p = CaramelParams::new(b, 256, 0, AUX_PATCH + 0x8000_0000).offsets(lay.patches, lay.x, self.patches_cap, 1, 0);
        cmd(&mut ar, &self.copy, p, (b * 256 / 256) as u32);
        let _ = (ne, nf);
        let record = |cmds: &[Cmd<'_>]| -> Result<RecordedCmd> {
            let ps: Vec<CaramelParams> = cmds.iter().map(|c| c.p).collect();
            self.gpu.record_items(&items_of(cmds, &ps))
        };
        // Combine prep + noise copy + all (steps - zero) flow steps into one RecordedCmd so each
        // patch takes 1 flow submit + 1 AR submit instead of 18 per-step CPU/GPU syncs.
        let mut all_flow: Vec<Cmd<'_>> = Vec::with_capacity(prep.len() + 1 + (steps.saturating_sub(zero)) * flow.len());
        for c in &prep {
            all_flow.push(Cmd { pipe: c.pipe, p: c.p, gx: c.gx, gy: c.gy, bar: c.bar });
        }
        let p_nc = CaramelParams::new(b, 256, 0, AUX_PATCH).offsets(lay.x, lay.noise, 1, self.patches_cap, 0);
        cmd(&mut all_flow, &self.copy, p_nc, (b * 256 / 256) as u32);
        let seq_idx = 1usize; // index of SeqBuild inside `flow`
        let upd_idx = flow.len() - 1; // index of FlowUpdate inside `flow`
        for j in zero..steps {
            for (ci, c) in flow.iter().enumerate() {
                let mut cp = c.p;
                if ci == seq_idx || ci == upd_idx {
                    cp.n3 = 0x8000_0000u32 + j as u32;
                }
                all_flow.push(Cmd { pipe: c.pipe, p: cp, gx: c.gx, gy: c.gy, bar: c.bar });
            }
        }
        self.rec_flow_all = Some(record(&all_flow)?);
        self.rec_tmp = vec![(record(&prep)?, record(&flow)?, record(&ar)?)];
        Ok(())
    }

    /// Validate, upload request buffers, prefill, and record kernels.
    fn prepare_takes(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<Plan> {
        anyhow::ensure!((2..=64).contains(&req.steps), "steps must be in 2..=64, got {}", req.steps);
        let cfg = self.cfg().clone();
        let ref_len = self.weights.voice_len(req.voice)?;
        let plan = Plan::for_request(req.text_ids.len(), ref_len, req.max_patches, cfg.max_length)?;
        let (sched, steps) = (FlowSchedule::for_steps(req.steps, &req.schedule)?, req.steps);
        // Schedule and time embeddings into the arena.
        let mut sd = Vec::with_capacity(2 * steps);
        for j in 0..steps {
            sd.push(sched.ws[j]);
            sd.push(sched.dts[j]);
        }
        write_f32_at(&self.gpu, &self.act, self.lay.sched, &sd)?;
        write_f32_at(&self.gpu, &self.act, self.lay.temb, &self.host.time_table(steps, &req.schedule)?.concat())?;
        let mut flat = Vec::with_capacity(b * plan.cap * 256);
        for nk in noise.iter().take(b) {
            anyhow::ensure!(nk.len() >= plan.cap * 256, "noise take too short ({} < {})", nk.len(), plan.cap * 256);
            flat.extend_from_slice(&nk[..plan.cap * 256]);
        }
        write_f32_at(&self.gpu, &self.act, self.lay.noise, &flat)?;
        self.prefill(&req.text_ids, req.voice, b, &plan)?;
        let _ = self.record(b, plan.cap, steps, sched.zero)?;
        self.rec = std::mem::take(&mut self.rec_tmp);
        Ok(plan)
    }

    /// Generate `b` takes; returns each take's patches `[T][256]` and whether it stopped.
    fn run_takes(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<(Vec<(Vec<f32>, bool)>, CaramelTiming)> {
        let t0 = Instant::now();
        let plan = self.prepare_takes(req, b, noise)?;
        let t_prep_end = Instant::now();
        let mut flow_ms = 0.0;
        let mut lm_ms = 0.0;
        let mut finished: Vec<Option<usize>> = vec![None; b];
        let mut i = 0usize;
        let deadline = req.deadline.map(|d| Instant::now() + d);
        self.gpu.run_items(&[Item::Fill(&self.act, (self.lay.x * 4) as u64, (b * 256 * 4) as u64, 0, true)], 1)?;
        while i < plan.cap {
            if req.cancel.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                anyhow::bail!("cancelled");
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                anyhow::bail!("deadline exceeded");
            }
            let pos = plan.prefix_len + i;
            let positions: Vec<u32> = vec![pos as u32; b];
            // Cache slot = position within the take's block; the kernels add the per-take stride.
            let slots: Vec<u32> = vec![pos as u32; b];
            write_u32_at(&self.gpu, &self.aux, AUX_LMPOS, &positions)?;
            write_u32_at(&self.gpu, &self.aux, AUX_LMSLOT, &slots)?;
            write_u32_at(&self.gpu, &self.aux, AUX_PATCH, &[i as u32])?;
            let tf = Instant::now();
            self.gpu.submit_recorded(self.rec_flow_all.as_ref().expect("flow_all recorded"))?;
            flow_ms += tf.elapsed().as_secs_f64() * 1e3;
            let tl = Instant::now();
            self.gpu.submit_recorded(&self.rec[0].2)?;
            lm_ms += tl.elapsed().as_secs_f64() * 1e3;
            let logits = read_f32_at(&self.gpu, &self.act, self.lay.stop_logits, b * 2)?;
            for k in 0..b {
                if i > 2 && logits[k * 2 + 1] > logits[k * 2] && finished[k].is_none() {
                    finished[k] = Some(i + 1);
                }
            }
            i += 1;
            if finished.iter().all(|f| f.is_some()) || i >= batch_patch_budget(&finished, plan.cap, b) {
                break;
            }
        }
        let budget = batch_patch_budget(&finished, plan.cap, b).min(i);
        let mut takes = Vec::with_capacity(b);
        for (k, f) in finished.iter().enumerate() {
            let t = f.unwrap_or(budget);
            let patches = read_f32_at(&self.gpu, &self.act, self.lay.patches + k * plan.cap * 256, t * 256)?;
            takes.push((patches, f.is_some()));
        }
        let timing = CaramelTiming {
            prep_ms: t_prep_end.duration_since(t0).as_secs_f64() * 1e3,
            prefill_ms: t_prep_end.duration_since(t0).as_secs_f64() * 1e3,
            flow_ms,
            lm_ms,
            ..Default::default()
        };
        Ok((takes, timing))
    }

    /// Buffered synthesis: `best_of` takes, scored, the winner vocoded and mastered.
    pub fn generate(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, mut timing, best) = self.generate_inner(req)?;
        let t = Instant::now();
        let pcm = crate::caramel::master::master_audio(&decoded[best].wav, 48_000, crate::caramel::master::TARGET_LUFS, self.ffmpeg.as_deref());
        timing.master_ms = t.elapsed().as_secs_f64() * 1e3;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult { pcm, sample_rate: 48_000, timing, best: (takes.len() > 1).then_some(best), patches, stop: stop_of(&takes[best], patches, req) })
    }

    /// The winner's unmastered vocoder output as `pcm`.
    pub fn generate_unmastered(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, timing, best) = self.generate_inner(req)?;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult { pcm: decoded[best].wav.clone(), sample_rate: 48_000, timing, best: (takes.len() > 1).then_some(best), patches, stop: stop_of(&takes[best], patches, req) })
    }

    fn generate_inner(&mut self, req: &CaramelRequest) -> Result<(Vec<(Vec<f32>, bool)>, Vec<DecodedTake>, CaramelTiming, usize)> {
        let b = req.best_of.clamp(1, MAX_TAKES);
        let ref_len = self.weights.voice_len(req.voice)?;
        let plan = Plan::for_request(req.text_ids.len(), ref_len, req.max_patches, self.cfg().max_length)?;
        let noise = inject_or_draw_noise(req.seed, b, plan.cap, None);
        let (takes, mut timing) = self.run_takes(req, b, &noise)?;
        let t = Instant::now();
        let decoded: Vec<DecodedTake> = takes
            .iter()
            .map(|(p, s)| Ok(DecodedTake { patches: p.clone(), stopped: *s, wav: self.vocoder.decode(&self.gpu, p, false)? }))
            .collect::<Result<_>>()?;
        timing.vocoder_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let cands: Vec<crate::caramel::score::ScoreCandidate> = decoded.iter().map(|d| crate::caramel::score::ScoreCandidate { patches: &d.patches, wav: &d.wav, stopped: d.stopped }).collect();
        let best = crate::caramel::score::score_candidates(&cands, &self.ref_vecs[req.voice], 48_000)?;
        timing.score_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((takes, decoded, timing, best))
    }

    /// True incremental streaming synthesis: one take, unmastered vocoder output emitted in
    /// whole-patch chunks through `on_chunk` as each chunk finishes generating.
    pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &CaramelRequest, mut on_chunk: F) -> Result<CaramelResult> {
        let start = Instant::now();
        let one = CaramelRequest { best_of: 1, steps: if req.steps == 0 { 7 } else { req.steps }, ..req.clone() };
        anyhow::ensure!((2..=64).contains(&one.steps), "steps must be in 2..=64, got {}", one.steps);
        let ref_len = self.weights.voice_len(one.voice)?;
        let plan = Plan::for_request(one.text_ids.len(), ref_len, one.max_patches, self.cfg().max_length)?;
        let deadline = one.deadline.and_then(|d| start.checked_add(d));
        let check_stop = || -> Option<CaramelStop> {
            if one.cancel.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                Some(CaramelStop::Cancelled)
            } else if deadline.is_some_and(|d| Instant::now() >= d) {
                Some(CaramelStop::Deadline)
            } else {
                None
            }
        };
        if let Some(stop) = check_stop() {
            return Ok(CaramelResult { pcm: Vec::new(), sample_rate: 48_000, timing: CaramelTiming::default(), best: None, patches: 0, stop });
        }
        let noise = inject_or_draw_noise(one.seed, 1, plan.cap, None);
        let plan = self.prepare_takes(&one, 1, &noise)?;
        let prep_ms = start.elapsed().as_secs_f64() * 1e3;
        self.vocoder.reset_state(&self.gpu)?;
        self.gpu.run_items(&[Item::Fill(&self.act, (self.lay.x * 4) as u64, (256 * 4) as u64, 0, true)], 1)?;
        let per_chunk = (one.chunk_frames.max(4) / 4).max(1);
        let mut chunk_start = 0usize;
        let mut sent = 0usize;
        let mut flow_ms = 0.0;
        let mut lm_ms = 0.0;
        let mut vocoder_ms = 0.0;
        let mut ttfa_ms = 0.0;
        let mut stop = CaramelStop::MaxPatches;
        for i in 0..plan.cap {
            if let Some(s) = check_stop() {
                stop = s;
                break;
            }
            let pos = (plan.prefix_len + i) as u32;
            write_u32_at(&self.gpu, &self.aux, AUX_LMPOS, &[pos])?;
            write_u32_at(&self.gpu, &self.aux, AUX_LMSLOT, &[pos])?;
            write_u32_at(&self.gpu, &self.aux, AUX_PATCH, &[i as u32])?;
            let tf = Instant::now();
            self.gpu.submit_recorded(self.rec_flow_all.as_ref().expect("flow_all recorded"))?;
            flow_ms += tf.elapsed().as_secs_f64() * 1e3;
            let tl = Instant::now();
            self.gpu.submit_recorded(&self.rec[0].2)?;
            lm_ms += tl.elapsed().as_secs_f64() * 1e3;
            let logits = read_f32_at(&self.gpu, &self.act, self.lay.stop_logits, 2)?;
            let eos = i > 2 && logits[1] > logits[0];
            let pending_patches = (i + 1) - chunk_start;
            let flush = pending_patches >= per_chunk || eos || (i + 1 == plan.cap);
            if flush && pending_patches > 0 {
                if let Some(s) = check_stop() {
                    stop = s;
                    break;
                }
                let patch_slice = read_f32_at(&self.gpu, &self.act, self.lay.patches + chunk_start * 256, pending_patches * 256)?;
                let tv = Instant::now();
                let wav = self.vocoder.decode(&self.gpu, &patch_slice, true)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                if let Some(s) = check_stop() {
                    stop = s;
                    break;
                }
                if ttfa_ms == 0.0 {
                    ttfa_ms = start.elapsed().as_secs_f64() * 1e3;
                }
                sent += pending_patches;
                chunk_start = i + 1;
                if !on_chunk(&wav)? {
                    stop = CaramelStop::ConsumerClosed;
                    break;
                }
            }
            if eos {
                stop = CaramelStop::Eos;
                break;
            }
        }
        Ok(CaramelResult {
            pcm: Vec::new(),
            sample_rate: 48_000,
            timing: CaramelTiming {
                prep_ms,
                prefill_ms: prep_ms,
                flow_ms,
                lm_ms,
                vocoder_ms,
                ttfa_ms,
                ..Default::default()
            },
            best: None,
            patches: sent,
            stop,
        })
    }
}

/// Parity hooks used by the engine tests.
impl CaramelVk {
    #[doc(hidden)]
    pub fn debug_prefill(&mut self, ids: &[u32], voice: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let ref_len = self.weights.voice_len(voice)?;
        let plan = Plan::for_request(ids.len(), ref_len, 0, self.cfg().max_length)?;
        self.prefill(ids, voice, 1, &plan)?;
        Ok((read_f32_at(&self.gpu, &self.act, self.lay.lm_h, 2048)?, read_f32_at(&self.gpu, &self.act, self.lay.res_h, 2048)?))
    }

    #[doc(hidden)]
    pub fn debug_run_takes(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<Vec<(Vec<f32>, bool)>> {
        Ok(self.run_takes(req, b, noise)?.0)
    }
}

fn stop_of(take: &(Vec<f32>, bool), patches: usize, req: &CaramelRequest) -> CaramelStop {
    if take.1 {
        CaramelStop::Eos
    } else if req.max_patches > 0 && patches >= req.max_patches {
        CaramelStop::MaxPatches
    } else {
        CaramelStop::MaxPatches
    }
}

/// SiLU / FSQ elementwise dispatch over `count` elements at `at`.
fn elem_count(count: usize, at: usize) -> (CaramelParams, u32) {
    let mut p = CaramelParams::new(count, 0, 0, 0);
    p.o0 = at as u32;
    p.f0 = 9.0;
    (p, (count as u32).div_ceil(256))
}

impl FlowSchedule {
    fn for_steps(steps: usize, schedule: &str) -> Result<Self> {
        tables::guidance_schedule(steps, schedule)
    }
}

impl CaramelVk {
    /// Runs prep + noise copy + one flow step for the current request and returns (vel rows, x rows).
    #[doc(hidden)]
    pub fn debug_flow_vel(&mut self, b: usize, patch: u32, step: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        // Loop order for the first patch: zero x, prep (cond from x = 0), noise copy, then the flow step.
        self.gpu.run_items(&[Item::Fill(&self.act, (self.lay.x * 4) as u64, (b * 256 * 4) as u64, 0, true)], 1)?;
        self.gpu.submit_recorded(&self.rec[0].0)?;
        write_u32_at(&self.gpu, &self.aux, AUX_PATCH, &[patch as u32])?;
        let p = CaramelParams::new(b, 256, 0, AUX_PATCH).offsets(self.lay.x, self.lay.noise, 1, self.patches_cap, 0);
        let noise_copy = self.gpu.record_items(&[dispatch(&self.copy, &p, b as u32)])?;
        self.gpu.submit_recorded(&noise_copy)?;
        write_u32_at(&self.gpu, &self.aux, AUX_STEP, &[step as u32])?;
        self.gpu.submit_recorded(&self.rec[0].1)?;
        let rows = 2 * b * 11 * 64;
        Ok((read_f32_at(&self.gpu, &self.act, self.lay.vel, rows)?, read_f32_at(&self.gpu, &self.act, self.lay.x, b * 256)?))
    }
}

impl CaramelVk {
    #[doc(hidden)]
    pub fn debug_run_takes_prep_flow(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>], patch: u32, step: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.cfg().clone();
        let ref_len = self.weights.voice_len(req.voice)?;
        let plan = Plan::for_request(req.text_ids.len(), ref_len, req.max_patches, cfg.max_length)?;
        let sched = FlowSchedule::for_steps(req.steps, &req.schedule)?;
        let steps = req.steps;
        anyhow::ensure!((2..=64).contains(&steps), "steps must be in 2..=64, got {steps}");
        anyhow::ensure!(plan.cap <= 4096, "patch cap {} exceeds 4096", plan.cap);
        let mut sd = Vec::new();
        for j in 0..steps { sd.push(sched.ws[j]); sd.push(sched.dts[j]); }
        write_f32_at(&self.gpu, &self.act, self.lay.sched, &sd)?;
        write_f32_at(&self.gpu, &self.act, self.lay.temb, &self.host.time_table(steps, &req.schedule)?.concat())?;
        let mut flat = Vec::with_capacity(b * plan.cap * 256);
        for nk in noise.iter().take(b) {
            anyhow::ensure!(nk.len() >= plan.cap * 256, "noise take too short");
            flat.extend_from_slice(&nk[..plan.cap * 256]);
        }
        write_f32_at(&self.gpu, &self.act, self.lay.noise, &flat)?;
        self.prefill(&req.text_ids, req.voice, b, &plan)?;
        self.record(b, plan.cap, steps, sched.zero)?;
        self.rec = std::mem::take(&mut self.rec_tmp);
        // Positions for the LM step are irrelevant for the flow step; set them anyway.
        let positions: Vec<u32> = vec![plan.prefix_len as u32; b];
        write_u32_at(&self.gpu, &self.aux, AUX_LMPOS, &positions)?;
        self.debug_flow_vel(b, patch, step)
    }
}

impl CaramelVk {
    /// After `debug_flow_vel` setup (prep + noise copy done), rebuild the sequence rows and return them.
    #[doc(hidden)]
    pub fn debug_seq_rows(&mut self, b: usize, step: usize) -> Result<Vec<f32>> {
        write_u32_at(&self.gpu, &self.aux, AUX_STEP, &[step as u32])?;
        let rows_f = 2 * b * 11;
        let (p, (gx, gy)) = lin(self.xmx, 64, 1024, 4 * b, self.lay.x, 64, self.lay.xp, 1024, self.bias(7), false);
        self.gpu.run_items(&[dispatch2(&self.est_in, &p, gx, gy, true)], 1)?;
        let p = CaramelParams::new(b, 1024, 0, AUX_STEP).offsets(self.lay.seq, self.lay.mu, self.lay.temb, self.lay.cond, self.lay.xp);
        self.gpu.run_items(&[dispatch(&self.seq_build, &p, rows_f as u32)], 1)?;
        read_f32_at(&self.gpu, &self.act, self.lay.seq, rows_f * 11 * 1024)
    }
}

impl CaramelVk {
    #[doc(hidden)]
    pub fn debug_prep_copy(&mut self, b: usize, patch: u64) -> Result<()> {
        self.gpu.run_items(&[Item::Fill(&self.act, (self.lay.x * 4) as u64, (b * 256 * 4) as u64, 0, true)], 1)?;
        self.gpu.submit_recorded(&self.rec[0].0)?;
        write_u32_at(&self.gpu, &self.aux, AUX_PATCH, &[patch as u32])?;
        let p = CaramelParams::new(b, 256, 0, AUX_PATCH).offsets(self.lay.x, self.lay.noise, 1, self.patches_cap, 0);
        let noise_copy = self.gpu.record_items(&[dispatch(&self.copy, &p, b as u32)])?;
        self.gpu.submit_recorded(&noise_copy)?;
        Ok(())
    }
    #[doc(hidden)]
    pub fn debug_regions_raw(&self, name: &str) -> Result<Vec<f32>> {
        let (off, len) = match name {
            "mu" => (self.lay.mu, 4 * 2048),
            "noise1" => (self.lay.noise + self.patches_cap * 256, 4), "cond" => (self.lay.cond, 16 * 1024), "xp" => (self.lay.xp, 16 * 1024), "x" => (self.lay.x, 4 * 256),
            _ => anyhow::bail!("unknown {name}"),
        };
        read_f32_at(&self.gpu, &self.act, off, len)
    }
}

impl CaramelVk {
    #[doc(hidden)]
    pub fn debug_cap(&self) -> usize { self.patches_cap }

    #[doc(hidden)]
    pub fn debug_fill_only(&mut self, b: usize) -> Result<Vec<f32>> {
        self.gpu.run_items(&[Item::Fill(&self.act, (self.lay.x * 4) as u64, (b * 256 * 4) as u64, 0, true)], 1)?;
        self.debug_regions_raw("x")
    }
}
