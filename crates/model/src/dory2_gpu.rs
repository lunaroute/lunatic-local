//! Metal engine for NVIDIA Dory 2.0 (see `dory2.rs` for the config and the
//! CPU reference it mirrors step for step).
//!
//! [`Dory2Gpu`] runs the forward pass at 1-4 loops in `per_loop` cache mode:
//! the shared BF16 matrix-vector op for one-token batches (exact f32), the
//! shared batched multiply for longer ones (f16 operands), the shared KV write
//! and attention kernels, and the engine-private kernels of `dory2.metal`.
//!
//! The DeltaProduct ops start from the six projected vectors and produce the
//! vector that feeds the output projection:
//!
//! - OP 1 `conv`: causal depthwise convolution with SiLU, updating the tail.
//! - OP 2 `prep`: L2-normalise key and query heads in place; `exp(g)`, `β`.
//! - OP 3 `recur`: the state recurrence, every token of the chunk in order.
//! - OP 4 `gate_norm`: `o ⊙ silu(z)`, grouped RMSNorm, times `ssm_norm`.
//!
//! Their dimensions travel in [`GdpFrame`]; OP 5-11 (norms, conditioning,
//! activation, residual, loop seam) take [`D2Push`]. Both are push
//! constants, so a recorded command would replay its recorded token count:
//! batches are encoded afresh each time.

use crate::dory2::{
    gdp_dims, tensor_f32, Dory2CondTables, Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Visit, DORY2_ANCHOR_RING,
    DORY2_DEFAULT_CHUNK, L2_EPS,
};
use crate::sample::{argmax, sample as sample_tok, Rng, SampleCfg};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::nemotron_h::{nh_op_push, pipe_nh_attn, pipe_nh_op, PcNhAttn, NH_OP_KV_WRITE};
use kernels::qwen4::{pipe_q4_mm_acc, pipe_q4_op, q4_op_push, PcQ4Mm, Q4_MM_BF16, Q4_OP_GEMV_BF16};
use prefix_cache::{AnchorKind, PrefixReport, PromptHints, MIN_ANCHOR_LEN};
use quant::Canonical;
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe};

const MSL: &str = include_str!("dory2.metal");
/// Threads per threadgroup for every DeltaProduct op.
const LOCAL: u32 = 64;

fn compile_op(gpu: &Gpu, op: u32, bufs: &[&Buf]) -> Result<Pipe> {
    let src = format!("#define OP {op}\n{MSL}");
    gpu.native_pipe(&src, bufs, std::mem::size_of::<GdpFrame>() as u32, LOCAL)
}

/// Dimensions and chunk length for one DeltaProduct dispatch. Matches
/// `struct GdpFrame` in `dory2.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GdpFrame {
    pub num_tokens: u32,
    pub conv_dim: u32,
    pub conv_kernel: u32,
    pub householder: u32,
    pub key_heads: u32,
    pub key_dim: u32,
    pub val_heads: u32,
    pub val_dim: u32,
    pub rms_eps: f32,
    pub l2_eps: f32,
    pub pad0: u32,
    pub pad1: u32,
}

impl GdpFrame {
    pub(crate) fn new(cfg: &Dory2Config, num_tokens: usize) -> Self {
        Self {
            num_tokens: num_tokens as u32,
            conv_dim: cfg.conv_dim() as u32,
            conv_kernel: cfg.gdp_conv_kernel as u32,
            householder: cfg.gdp_householder as u32,
            key_heads: cfg.gdp_key_heads as u32,
            key_dim: cfg.gdp_key_dim as u32,
            val_heads: cfg.gdp_val_heads as u32,
            val_dim: cfg.gdp_val_dim as u32,
            rms_eps: cfg.rms_eps,
            l2_eps: L2_EPS,
            pad0: 0,
            pad1: 0,
        }
    }

    fn total_threads(&self, op: GdpOp) -> u32 {
        let (n, m) = (self.num_tokens, self.householder);
        match op {
            GdpOp::Conv => self.conv_dim,
            GdpOp::Prep => n * ((m + 1) * self.key_heads + self.val_heads + m * self.val_heads),
            GdpOp::Recur => self.val_heads * self.val_dim,
            GdpOp::GateNorm => n * self.key_heads,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GdpOp {
    Conv = 1,
    Prep = 2,
    Recur = 3,
    GateNorm = 4,
}

/// One DeltaProduct op with its buffers bound.
pub(crate) struct Dory2Op {
    pipe: Pipe,
    op: GdpOp,
}

impl Dory2Op {
    /// The dispatch for a chunk described by `frame`.
    pub(crate) fn item<'a>(&'a self, frame: &'a GdpFrame) -> Item<'a> {
        let groups = frame.total_threads(self.op).div_ceil(LOCAL).max(1);
        Item::Dispatch(&self.pipe, bytemuck::bytes_of(frame), groups)
    }
}

/// The DeltaProduct kernels of `dory2.metal`. Pipelines bind their buffers
/// when built, so each method builds one op over the given buffers; `new`
/// compiles every op once so a source error shows at load.
pub(crate) struct Dory2Kernels {
    _private: (),
}

impl Dory2Kernels {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        let dummy = gpu.alloc(16)?;
        for (op, n_bufs) in [(GdpOp::Conv, 6), (GdpOp::Prep, 7), (GdpOp::Recur, 5), (GdpOp::GateNorm, 4)] {
            let bufs: Vec<&Buf> = std::iter::repeat_n(&dummy, n_bufs).collect();
            compile_op(gpu, op as u32, &bufs)?;
        }
        Ok(Self { _private: () })
    }

    fn bind(&self, gpu: &Gpu, op: GdpOp, bufs: &[&Buf]) -> Result<Dory2Op> {
        Ok(Dory2Op { pipe: compile_op(gpu, op as u32, bufs)?, op })
    }

    /// OP 1. Reads `v` (`n × m·val_heads·val_dim`), `k` (`n × m·key_heads·key_dim`),
    /// `q` (`n × key_heads·key_dim`) as the concatenation `v | k | q`
    /// (`conv_dim` channels) and `conv_w` (`[channel][tap]`, last tap on the
    /// current token). `tail` (`(kernel − 1) × conv_dim`, oldest first) holds
    /// the previous pre-convolution vectors and is updated. Writes SiLU'd
    /// channels to `out` (`n × conv_dim`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv(&self, gpu: &Gpu, v: &Buf, k: &Buf, q: &Buf, conv_w: &Buf, tail: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Conv, &[v, k, q, conv_w, tail, out])
    }

    /// OP 2. L2-normalises every key and query head of `conv` (OP 1's
    /// output) in place. From `a` (`n × val_heads`), `b` (`n × m·val_heads`),
    /// `ssm_a` and `dt_bias` (`val_heads`) writes `decay = exp(g)`
    /// (`n × val_heads`) and `beta` (`n × m·val_heads`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prep(
        &self,
        gpu: &Gpu,
        conv: &Buf,
        a: &Buf,
        b: &Buf,
        ssm_a: &Buf,
        dt_bias: &Buf,
        decay: &Buf,
        beta: &Buf,
    ) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Prep, &[conv, a, b, ssm_a, dt_bias, decay, beta])
    }

    /// OP 3. Runs the chunk's tokens in order through `state`
    /// (`val_heads × val_dim × key_dim`, value-major as `Dory2GdpState::s`),
    /// reading OP 2's `conv`, `decay` and `beta`; writes `o`
    /// (`n × val_heads·val_dim`).
    pub(crate) fn recur(&self, gpu: &Gpu, conv: &Buf, decay: &Buf, beta: &Buf, state: &Buf, o: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Recur, &[conv, decay, beta, state, o])
    }

    /// OP 4. `out = rmsnorm_groups(o ⊙ silu(z)) ⊙ norm_w`, `key_heads` groups
    /// per token; `o`, `z`, `out` are `n × val_heads·val_dim`, `norm_w` is
    /// `val_heads·val_dim`.
    pub(crate) fn gate_norm(&self, gpu: &Gpu, o: &Buf, z: &Buf, norm_w: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::GateNorm, &[o, z, norm_w, out])
    }
}

/// One DeltaProduct visit's recurrent state on the GPU, layouts as
/// `Dory2GdpState`: `conv_tail` is `(kernel − 1) × conv_dim` f32 (oldest
/// first), `state` is `val_heads × val_dim × key_dim` f32.
pub(crate) struct GdpStateBufs {
    pub state: Buf,
    pub conv_tail: Buf,
}

impl GdpStateBufs {
    /// Zeroed state for `cfg`.
    pub(crate) fn new(gpu: &Gpu, cfg: &Dory2Config) -> Result<Self> {
        let state_len = cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim * 4;
        let tail_len = cfg.gdp_conv_kernel.saturating_sub(1) * cfg.conv_dim() * 4;
        let alloc_zeroed = |len: usize| -> Result<Buf> {
            let b = gpu.alloc(len.max(16) as u64)?;
            gpu.write_buf(&b, &vec![0u8; len.max(16)])?;
            Ok(b)
        };
        Ok(Self { state: alloc_zeroed(state_len)?, conv_tail: alloc_zeroed(tail_len)? })
    }

    /// The device fills that zero this state, for a command list.
    fn zero_items(&self) -> [Item<'_>; 2] {
        [
            Item::Fill(&self.state, 0, self.state.size, 0, true),
            Item::Fill(&self.conv_tail, 0, self.conv_tail.size, 0, true),
        ]
    }
}

impl GdpStateBufs {
    /// The device copies that make `dst` equal to `self`, for a command list.
    pub(crate) fn copy_items<'a>(&'a self, dst: &'a GdpStateBufs) -> [Item<'a>; 2] {
        [
            Item::Copy(&self.state, 0, &dst.state, 0, self.state.size),
            Item::Copy(&self.conv_tail, 0, &dst.conv_tail, 0, self.conv_tail.size),
        ]
    }
}

// One-buffer-pair snapshots; the engine batches `copy_items` instead, so only
// the kernel tests call these.
#[cfg_attr(not(test), allow(dead_code))]
impl GdpStateBufs {
    fn check_same_shape(&self, other: &GdpStateBufs) -> Result<()> {
        ensure!(
            self.state.size == other.state.size && self.conv_tail.size == other.conv_tail.size,
            "DeltaProduct state buffers differ in size"
        );
        Ok(())
    }

    /// Copy this state into `dst`.
    pub(crate) fn snapshot_into(&self, gpu: &Gpu, dst: &GdpStateBufs) -> Result<()> {
        self.check_same_shape(dst)?;
        gpu.run_items(&self.copy_items(dst), 1)?;
        Ok(())
    }

    /// Overwrite this state with `src`.
    pub(crate) fn restore_from(&self, gpu: &Gpu, src: &GdpStateBufs) -> Result<()> {
        src.snapshot_into(gpu, self)
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Threads per threadgroup for OP 5-11.
const D2_LOCAL: u32 = 256;
const D2_COND: u32 = 1;
const D2_MIX: u32 = 2;
const D2_CLAMP: u32 = 4;
/// The shared batched multiply's tile (Nemotron-H's prefill tile on Apple GPUs).
const MM_TILE: u32 = 64;
/// Key splits of the shared decode attention.
const ATTN_SPLIT_K: u32 = 8;
/// Query rows per threadgroup of the shared prefill attention on Metal.
const ATTN_PF_ROWS: u32 = 32;
const LAST_LOOP_UNSUPPORTED: &str = "last_loop cache mode is not supported yet";

/// Push constants of OP 5-11. Matches `struct D2Push` in `dory2.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct D2Push {
    n: u32,
    d: u32,
    row0: u32,
    flags: u32,
    off0: u32,
    off1: u32,
    off2: u32,
    off3: u32,
    eps: f32,
    prior: f32,
    pad0: u32,
    pad1: u32,
}

impl D2Push {
    fn new(n: usize, d: usize, flags: u32) -> Self {
        Self { n: n as u32, d: d as u32, flags, ..bytemuck::Zeroable::zeroed() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum D2Op {
    RmsNorm = 5,
    ScaleCols = 6,
    Add = 7,
    Relu2 = 8,
    Residual = 9,
    SeamEntry = 10,
    SeamExit = 11,
}

fn d2_pipe(gpu: &Gpu, op: D2Op, bufs: &[&Buf]) -> Result<Pipe> {
    let src = format!("#define OP {}\n{MSL}", op as u32);
    gpu.native_pipe(&src, bufs, std::mem::size_of::<D2Push>() as u32, D2_LOCAL)
        .with_context(|| format!("dory2.metal OP {op:?}"))
}

/// Words the shared KV write and attention kernels can address: they index
/// the KV pool as `(slot * ctx + pos) * n_kv * head_dim` in 32-bit `uint`,
/// counting u32 words (two f16 each; a position's K and V take
/// `n_kv * head_dim` words).
const KV_INDEX_LIMIT: u64 = 1 << 32;

/// Checks that a KV pool of `caches` caches of `ctx` tokens, `n_kv` heads of
/// `head_dim`, stays below the shared kernels' 32-bit index; above it their
/// writes would wrap onto other caches.
pub fn kv_index_fits(caches: usize, ctx: usize, n_kv: usize, head_dim: usize) -> Result<()> {
    let words = caches as u64 * ctx as u64 * n_kv as u64 * head_dim as u64;
    ensure!(
        words < KV_INDEX_LIMIT,
        "KV pool of {caches} caches x {ctx} tokens x {n_kv} x {head_dim} is {words} u32 words; the shared \
         attention kernels index it in 32 bits and address fewer than {KV_INDEX_LIMIT} words. Lower the \
         context length or LUNATIC_DORY_MAX_LOOPS"
    );
    Ok(())
}

/// Engine options. `chunk` is the most tokens per prefill batch; lane
/// buffers are sized for `max_loops` loops at `ctx` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2Opts {
    pub ctx: usize,
    pub loops: usize,
    pub max_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub chunk: usize,
}

impl Dory2Opts {
    /// Reads `LUNATIC_DORY_LOOPS` (default 2), `LUNATIC_DORY_MAX_LOOPS`
    /// (default 4, at most the file's `dory2.num_loops`) and
    /// `LUNATIC_DORY_KV_MODE` (`per_loop`, the default; `last_loop` is not
    /// supported yet) through `lookup`, and validates them.
    pub fn from_lookup(ctx: usize, file_max_loops: usize, lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        ensure!(ctx >= 1, "context length must be at least 1");
        ensure!(file_max_loops >= 1, "the model allows no loops (dory2.num_loops is 0)");
        let num = |key: &str, default: usize| -> Result<usize> {
            match lookup(key) {
                None => Ok(default),
                Some(v) => v.trim().parse::<usize>().with_context(|| format!("{key}={v:?} is not a whole number")),
            }
        };
        let max_loops = num("LUNATIC_DORY_MAX_LOOPS", 4.min(file_max_loops))?;
        ensure!(
            (1..=file_max_loops).contains(&max_loops),
            "LUNATIC_DORY_MAX_LOOPS={max_loops} is outside 1..={file_max_loops} (the model's dory2.num_loops)"
        );
        let loops = num("LUNATIC_DORY_LOOPS", 2.min(max_loops))?;
        ensure!(
            (1..=max_loops).contains(&loops),
            "LUNATIC_DORY_LOOPS={loops} is outside 1..={max_loops} (LUNATIC_DORY_MAX_LOOPS)"
        );
        let mode = lookup("LUNATIC_DORY_KV_MODE");
        let kv_mode = match mode.as_deref().map(str::trim) {
            None | Some("per_loop") => Dory2KvMode::PerLoop,
            Some("last_loop") => bail!("LUNATIC_DORY_KV_MODE=last_loop: {LAST_LOOP_UNSUPPORTED}"),
            Some(other) => bail!("LUNATIC_DORY_KV_MODE={other:?} is not per_loop or last_loop"),
        };
        Ok(Self { ctx, loops, max_loops, kv_mode, chunk: DORY2_DEFAULT_CHUNK.min(ctx) })
    }
}

fn alloc_f32(gpu: &Gpu, len: usize) -> Result<Buf> {
    gpu.alloc((len.max(4) * 4) as u64)
}

fn upload_f32(gpu: &Gpu, v: &[f32]) -> Result<Buf> {
    let b = alloc_f32(gpu, v.len())?;
    if !v.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(v))?;
    }
    Ok(b)
}

/// As ggml's CPU softplus (and `dory2.rs`).
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// A BF16 weight matrix `rows × k` from the sidecar.
struct MatW {
    codes: Buf,
    rows: u32,
    k: u32,
}

impl MatW {
    fn upload(gpu: &Gpu, sc: &Sidecar, name: &str, k: usize, rows: usize) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
        ensure!(
            e.canonical == Canonical::Bf16,
            "tensor {name} is {:?} in the sidecar; the Dory 2 engine runs BF16 weights as stored",
            e.canonical
        );
        ensure!(
            e.dims == [k as u64, rows as u64],
            "tensor {name} has dims {:?}, expected [{k}, {rows}]",
            e.dims
        );
        let codes = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
        sc.advise_dontneed(e);
        Ok(Self { codes, rows: rows as u32, k: k as u32 })
    }
}

/// One multiply, bound to its input and output buffers both ways: the
/// shared matrix-vector op for one-token batches and the shared batched
/// multiply (f32 output) for longer ones.
struct Proj {
    w: MatW,
    gemv: Pipe,
    gemv_push: Vec<u8>,
    gemv_gx: u32,
    mm: Pipe,
}

impl Proj {
    /// `x_dec` / `x_pf` are the decode and prefill inputs (f32, or f16 for
    /// the prefill input when `pf_f16`); `y` is the f32 output.
    fn new(gpu: &Gpu, w: MatW, x_dec: &Buf, x_pf: &Buf, pf_f16: bool, y: &Buf, dummy: &Buf) -> Result<Self> {
        let one_row = w.rows <= 256 && w.k >= 1024;
        let gemv = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, 1, &w.codes, x_dec, y, dummy, dummy, dummy)?;
        let gemv_push = q4_op_push(Q4_OP_GEMV_BF16, w.rows, w.k, one_row as u32, 0, 0, 0.0, 0.0);
        let gemv_gx = if one_row { w.rows } else { w.rows.div_ceil(8) };
        let mm = pipe_q4_mm_acc(gpu, Q4_MM_BF16, pf_f16, 0, MM_TILE, MM_TILE, false, &w.codes, dummy, x_pf, y, dummy, dummy)?;
        Ok(Self { w, gemv, gemv_push, gemv_gx, mm })
    }

    fn simple(gpu: &Gpu, w: MatW, x: &Buf, y: &Buf, dummy: &Buf) -> Result<Self> {
        Self::new(gpu, w, x, x, false, y, dummy)
    }
}

/// Per-batch scratch, sized for `cap` tokens. Token-major.
struct Scratch {
    /// The residual stream every layer visit updates in place.
    x: Buf,
    h_in: Buf,
    /// Loop state `s`.
    s: Buf,
    /// Normalised (and conditioned) layer input.
    y: Buf,
    /// Adapter up-projection output.
    u: Buf,
    /// Mixer output.
    mo: Buf,
    /// `x_loop`, the state-update input (clamped in prefill).
    xl: Buf,
    su: Buf,
    ad: Buf,
    hbuf: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// Prefill attention output, f16.
    att16: Buf,
    /// Decode attention output, f32.
    att32: Buf,
    part_o: Buf,
    part_ml: Buf,
    segs: Buf,
    frame: Buf,
    gq: Buf,
    gk: Buf,
    gv: Buf,
    gz: Buf,
    ga: Buf,
    gb: Buf,
    conv: Buf,
    decay: Buf,
    beta: Buf,
    o: Buf,
    pre: Buf,
    hn: Buf,
    logits: Buf,
}

impl Scratch {
    fn new(gpu: &Gpu, c: &Dory2Config, cap: usize) -> Result<Self> {
        let (d, m) = (c.n_embd, c.gdp_householder);
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let (kd, hv) = (c.gdp_key_heads * c.gdp_key_dim, c.gdp_val_heads);
        let vd = hv * c.gdp_val_dim;
        let f = |len: usize| alloc_f32(gpu, cap * len);
        Ok(Self {
            x: f(d)?,
            h_in: f(d)?,
            s: f(d)?,
            y: f(d)?,
            u: f(d)?,
            mo: f(d)?,
            xl: f(d)?,
            su: f(d)?,
            ad: f(c.adapter_rank)?,
            hbuf: f(c.n_ff)?,
            q: f(qd)?,
            k: f(kvd)?,
            v: f(kvd)?,
            att16: gpu.alloc((cap * qd * 2).max(16) as u64)?,
            att32: alloc_f32(gpu, qd)?,
            part_o: alloc_f32(gpu, ATTN_SPLIT_K as usize * qd)?,
            part_ml: alloc_f32(gpu, ATTN_SPLIT_K as usize * c.n_head * 2)?,
            segs: alloc_f32(gpu, 8)?,
            frame: alloc_f32(gpu, 4)?,
            gq: f(kd)?,
            gk: f(m * kd)?,
            gv: f(m * vd)?,
            gz: f(vd)?,
            ga: f(hv)?,
            gb: f(m * hv)?,
            conv: f(c.conv_dim())?,
            decay: f(hv)?,
            beta: f(m * hv)?,
            o: f(vd)?,
            pre: f(vd)?,
            hn: alloc_f32(gpu, d)?,
            logits: alloc_f32(gpu, c.n_vocab)?,
        })
    }
}

/// Offsets (in floats) of one layer visit's conditioning in the table.
#[derive(Debug, Clone, Copy)]
struct LayerOff {
    gamma: u32,
    beta: u32,
    gate: u32,
    adapter_gate: u32,
}

struct LoopOff {
    entry_gamma: u32,
    entry_beta: u32,
    input_mix: u32,
    exit_gate: u32,
    /// One per recurrent-block layer.
    layers: Vec<LayerOff>,
}

struct CondOffK {
    loops: Vec<LoopOff>,
    /// One per output-block layer.
    output: Vec<LayerOff>,
}

struct GdpG {
    proj: [Proj; 6],
    out: Proj,
    conv_w: Buf,
    _ssm_a: Buf,
    _dt_bias: Buf,
    _norm: Buf,
    prep: Dory2Op,
    gate_norm: Dory2Op,
}

enum MixerG {
    Mlp { up: Proj, down: Proj },
    Attn { q: Proj, k: Proj, v: Proj, o: Proj },
    Gdp(Box<GdpG>),
}

struct LayerG {
    _norm: Buf,
    /// OP 5 over `x` into `y` with this layer's norm weight.
    p_norm: Pipe,
    /// `(down, up)` for conditioned layers.
    adapter: Option<(Proj, Proj)>,
    mixer: MixerG,
}

/// The ops of one DeltaProduct visit, bound to its own state.
struct VisitGdp {
    conv: Dory2Op,
    recur: Dory2Op,
}

enum Cmd<'a> {
    D(&'a Pipe, Vec<u8>, u32, u32, u32),
    Gdp(&'a Dory2Op),
    Copy(&'a Buf, &'a Buf, u64),
}

/// What an anchor holds besides its snapshot.
struct AnchorMeta {
    /// The tokens from position 0 up to the anchor; their KV is in the pool.
    tokens: Vec<u32>,
    /// The system-and-tools anchor; never evicted while pinned.
    pinned: bool,
    /// Last taken or used, for oldest-first eviction.
    tick: u64,
}

/// One ring entry: snapshot storage (one `GdpStateBufs` per DeltaProduct
/// visit, allocated when first needed and grown with the loop count) and the
/// anchor it currently holds, if any.
struct AnchorSlot {
    bufs: Vec<GdpStateBufs>,
    meta: Option<AnchorMeta>,
}

/// How a request starts from the lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reuse {
    /// Nothing reusable: zero the recurrent state, prefill from token 0.
    Cold,
    /// The lane's history is a prefix of the prompt: carry on from its end.
    Live(usize),
    /// Restore ring slot `.0`, whose anchor holds the first `.1` tokens.
    Anchor(usize, usize),
}

impl Reuse {
    fn len(self) -> usize {
        match self {
            Reuse::Cold => 0,
            Reuse::Live(n) | Reuse::Anchor(_, n) => n,
        }
    }
}

/// Generation stops after emitting `</s>` (2) or `<|im_end|>` (11).
const STOP_IDS: [u32; 2] = [2, 11];

/// NVIDIA Dory 2.0 on Metal: one lane of KV caches and DeltaProduct states
/// for the current loop count, sized at load for `max_loops`, plus a ring of
/// prefix anchors.
///
/// An anchor is a snapshot of every DeltaProduct visit's state and conv tail
/// at a token position, with the tokens up to it. Restoring one copies the
/// snapshot back and cuts the history (and so the KV, which is never read at
/// or past the history's end) to that position. The KV below an anchor is
/// the live pool's, so every write at position `p` drops the anchors longer
/// than `p`; every anchor left is therefore a prefix of what the pool holds.
///
/// The ring holds [`DORY2_ANCHOR_RING`] anchors. Storage for each entry is
/// allocated the first time the entry is used, so the worst case, reached
/// once all 8 have been used at `max_loops`, is 8 × `gdp_instances(max_loops)`
/// × (state + conv tail): about 31 MB per anchor at 2 loops and 52 MB at 4 on
/// the shipped model, so 416 MB at 4. `dory2_memory_bytes` counts that worst
/// case.
pub struct Dory2Gpu {
    cfg: Dory2Config,
    opts: Dory2Opts,
    /// Tokens per batch the scratch holds.
    cap: usize,
    loops: usize,
    /// The tokens the lane's state represents, in order; `n_tokens` is its length.
    history: Vec<u32>,
    anchors: Vec<AnchorSlot>,
    tick: u64,
    hints: PromptHints,
    report: PrefixReport,
    schedule: Vec<Dory2Visit>,
    emb_map: std::sync::Arc<memmap2::Mmap>,
    emb_off: usize,
    emb_bf16: bool,
    sc: Scratch,
    _dummy: Buf,
    _tab: Buf,
    cond: Vec<CondOffK>,
    kv_pool: Buf,
    gdp_states: Vec<GdpStateBufs>,
    visit_gdp: Vec<Option<VisitGdp>>,
    kernels: Dory2Kernels,
    layers: Vec<LayerG>,
    state_update: Proj,
    _vecs: Vec<Buf>,
    head: Proj,
    p_scale: Pipe,
    p_add: Pipe,
    p_relu2: Pipe,
    p_resid: Pipe,
    p_entry: Pipe,
    p_exit: Pipe,
    p_head_norm: Pipe,
    p_kvw: Pipe,
    p_attn_pf: Pipe,
    p_attn_d0: Pipe,
    p_attn_d1: Pipe,
}

/// The conditioning table: every vector for every loop count up to
/// `max_loops`, and where each one starts.
fn build_cond_table(cfg: &Dory2Config, tables: &Dory2CondTables, max_loops: usize) -> (Vec<f32>, Vec<CondOffK>) {
    let mut tab: Vec<f32> = Vec::new();
    let mut put = |v: &[f32]| -> u32 {
        let o = tab.len() as u32;
        tab.extend_from_slice(v);
        o
    };
    let mut out = Vec::with_capacity(max_loops);
    for k in 1..=max_loops {
        let ck = tables.for_loops(k);
        let mut layer = |l: &crate::dory2::Dory2LayerCond| LayerOff {
            gamma: put(&l.gamma),
            beta: put(&l.beta),
            gate: put(&l.gate),
            adapter_gate: put(&l.adapter_gate),
        };
        let mut loops = Vec::with_capacity(k);
        for lc in &ck.loops {
            let layers: Vec<LayerOff> = lc.layers.iter().map(&mut layer).collect();
            loops.push(LoopOff { entry_gamma: 0, entry_beta: 0, input_mix: 0, exit_gate: 0, layers });
        }
        let output: Vec<LayerOff> = ck.output.iter().map(&mut layer).collect();
        for (lo, lc) in loops.iter_mut().zip(&ck.loops) {
            lo.entry_gamma = put(&lc.entry_gamma);
            lo.entry_beta = put(&lc.entry_beta);
            lo.input_mix = if cfg.input_mixing { put(&lc.input_mix) } else { 0 };
            lo.exit_gate = put(&lc.exit_gate);
        }
        out.push(CondOffK { loops, output });
    }
    (tab, out)
}

impl Dory2Gpu {
    pub fn new(gpu: &Gpu, g: &Gguf, qsc: &Sidecar, opts: Dory2Opts) -> Result<Self> {
        if opts.kv_mode == Dory2KvMode::LastLoop {
            bail!(LAST_LOOP_UNSUPPORTED);
        }
        let cfg = Dory2Config::from_gguf(g)?;
        ensure!(
            (1..=cfg.max_loops).contains(&opts.max_loops),
            "max_loops {} is outside 1..={} (the model's dory2.num_loops)",
            opts.max_loops,
            cfg.max_loops
        );
        ensure!(
            (1..=opts.max_loops).contains(&opts.loops),
            "loop count {} is outside 1..={} (max_loops)",
            opts.loops,
            opts.max_loops
        );
        ensure!(opts.ctx >= 1 && opts.chunk >= 1, "ctx and chunk must be at least 1");
        ensure!(
            opts.ctx <= cfg.n_ctx_train,
            "context length {} exceeds the model's trained context of {} tokens (dory2.context_length)",
            opts.ctx,
            cfg.n_ctx_train
        );
        kv_index_fits(cfg.attn_caches(opts.max_loops), opts.ctx, cfg.n_head_kv, cfg.head_dim)?;
        ensure!(
            gpu.coopmat.supported,
            "the Dory 2 engine needs simdgroup-matrix support for its prefill multiply (Apple7 or later, LUNATIC_WMMA not 0)"
        );
        let c = &cfg;
        let (d, r) = (c.n_embd, c.adapter_rank);
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let cap = opts.chunk.min(opts.ctx);

        // Token embedding: read on the host from the mapped GGUF.
        let emb = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing tensor token_embd.weight")?;
        let emb_bf16 = match emb.ty {
            Some(gguf::GgufType::Bf16) => true,
            Some(gguf::GgufType::F32) => false,
            other => bail!("token_embd.weight has type {other:?}; the Dory 2 engine reads BF16 or F32"),
        };
        let (shard, emb_off, emb_bytes) = g.tensor_file_location("token_embd.weight")?;
        ensure!(shard == 0, "token_embd.weight is in shard {shard}; the Dory 2 engine reads single-file GGUFs");
        let esz = if emb_bf16 { 2 } else { 4 };
        ensure!(
            emb_bytes as usize == c.n_vocab * d * esz,
            "token_embd.weight has {emb_bytes} bytes, expected {}",
            c.n_vocab * d * esz
        );
        let (emb_map, _) = g.primary_mapping();

        let dummy = gpu.alloc(16)?;
        let sc = Scratch::new(gpu, c, cap)?;
        let kernels = Dory2Kernels::new(gpu)?;

        let tables = Dory2CondTables::build(g, c)?;
        let (tab_v, cond) = build_cond_table(c, &tables, opts.max_loops);
        let tab = upload_f32(gpu, &tab_v)?;

        let kv_bytes = (c.attn_caches(opts.max_loops) * opts.ctx * 2 * kvd * 2).max(16);
        let kv_pool = gpu.alloc(kv_bytes as u64)?;
        let mut gdp_states = Vec::with_capacity(c.gdp_instances(opts.max_loops));
        for _ in 0..c.gdp_instances(opts.max_loops) {
            gdp_states.push(GdpStateBufs::new(gpu, c)?);
        }

        let mat = |name: &str, k: usize, rows: usize| MatW::upload(gpu, qsc, name, k, rows);
        let vec_f32 = |name: &str, len: usize| -> Result<Buf> { upload_f32(gpu, &tensor_f32(g, name, &[len])?) };
        let mut layers = Vec::with_capacity(c.layers.len());
        for (p, &kind) in c.layers.iter().enumerate() {
            let pfx = |s: &str| format!("blk.{p}.{s}");
            let norm = vec_f32(&pfx("attn_norm.weight"), d)?;
            let p_norm = d2_pipe(gpu, D2Op::RmsNorm, &[&sc.x, &norm, &tab, &sc.y])?;
            let adapter = if p >= c.n_input {
                Some((
                    Proj::simple(gpu, mat(&pfx("loop_adapter_down.weight"), d, r)?, &sc.y, &sc.ad, &dummy)?,
                    Proj::simple(gpu, mat(&pfx("loop_adapter_up.weight"), r, d)?, &sc.ad, &sc.u, &dummy)?,
                ))
            } else {
                None
            };
            let mixer = match kind {
                Dory2LayerKind::Mlp => MixerG::Mlp {
                    up: Proj::simple(gpu, mat(&pfx("ffn_up.weight"), d, c.n_ff)?, &sc.y, &sc.hbuf, &dummy)?,
                    down: Proj::simple(gpu, mat(&pfx("ffn_down.weight"), c.n_ff, d)?, &sc.hbuf, &sc.mo, &dummy)?,
                },
                Dory2LayerKind::Attn => MixerG::Attn {
                    q: Proj::simple(gpu, mat(&pfx("attn_q.weight"), d, qd)?, &sc.y, &sc.q, &dummy)?,
                    k: Proj::simple(gpu, mat(&pfx("attn_k.weight"), d, kvd)?, &sc.y, &sc.k, &dummy)?,
                    v: Proj::simple(gpu, mat(&pfx("attn_v.weight"), d, kvd)?, &sc.y, &sc.v, &dummy)?,
                    // Prefill attention writes f16; its multiply reads f16 operands.
                    o: Proj::new(gpu, mat(&pfx("attn_output.weight"), qd, d)?, &sc.att32, &sc.att16, true, &sc.mo, &dummy)?,
                },
                Dory2LayerKind::Gdp => {
                    let dims = gdp_dims(c);
                    let m = |i: usize, out: &Buf, inp: &Buf| -> Result<Proj> {
                        let (sfx, dm) = &dims[i];
                        Proj::simple(gpu, mat(&pfx(sfx), dm[0], dm[1])?, inp, out, &dummy)
                    };
                    let v = |i: usize| -> Result<Buf> {
                        let (sfx, dm) = &dims[i];
                        upload_f32(gpu, &tensor_f32(g, &pfx(sfx), dm)?)
                    };
                    let proj = [
                        m(0, &sc.gq, &sc.y)?,
                        m(1, &sc.gk, &sc.y)?,
                        m(2, &sc.gv, &sc.y)?,
                        m(3, &sc.gz, &sc.y)?,
                        m(4, &sc.ga, &sc.y)?,
                        m(5, &sc.gb, &sc.y)?,
                    ];
                    let (ssm_a, dt_bias, conv_w, gnorm) = (v(6)?, v(7)?, v(8)?, v(9)?);
                    let out = m(10, &sc.mo, &sc.pre)?;
                    let prep = kernels.prep(gpu, &sc.conv, &sc.ga, &sc.gb, &ssm_a, &dt_bias, &sc.decay, &sc.beta)?;
                    let gate_norm = kernels.gate_norm(gpu, &sc.o, &sc.gz, &gnorm, &sc.pre)?;
                    MixerG::Gdp(Box::new(GdpG {
                        proj,
                        out,
                        conv_w,
                        _ssm_a: ssm_a,
                        _dt_bias: dt_bias,
                        _norm: gnorm,
                        prep,
                        gate_norm,
                    }))
                }
            };
            layers.push(LayerG { _norm: norm, p_norm, adapter, mixer });
        }

        let output_norm = vec_f32("output_norm.weight", d)?;
        let entry_norm = vec_f32("loop_entry_norm.weight", d)?;
        let su_bias = vec_f32("state_update.bias", d)?;
        let alpha: Vec<f32> = tensor_f32(g, "state_alpha.weight", &[d])?.into_iter().map(softplus).collect();
        let alpha = upload_f32(gpu, &alpha)?;
        let state_update = Proj::simple(gpu, mat("state_update.weight", d, d)?, &sc.xl, &sc.su, &dummy)?;
        let head = Proj::simple(gpu, mat("output.weight", d, c.n_vocab)?, &sc.hn, &sc.logits, &dummy)?;

        let p_scale = d2_pipe(gpu, D2Op::ScaleCols, &[&sc.ad, &tab])?;
        let p_add = d2_pipe(gpu, D2Op::Add, &[&sc.y, &sc.u])?;
        let p_relu2 = d2_pipe(gpu, D2Op::Relu2, &[&sc.hbuf])?;
        let p_resid = d2_pipe(gpu, D2Op::Residual, &[&sc.x, &sc.mo, &tab])?;
        let p_entry = d2_pipe(gpu, D2Op::SeamEntry, &[&sc.s, &sc.h_in, &entry_norm, &tab, &sc.x, &sc.xl])?;
        let p_exit = d2_pipe(gpu, D2Op::SeamExit, &[&sc.s, &sc.x, &sc.su, &su_bias, &alpha, &tab])?;
        let p_head_norm = d2_pipe(gpu, D2Op::RmsNorm, &[&sc.x, &output_norm, &tab, &sc.hn])?;
        let p_kvw = pipe_nh_op(gpu, NH_OP_KV_WRITE, [&sc.k, &sc.v, &kv_pool, &sc.frame, &dummy, &dummy, &dummy, &dummy])?;
        let hd = c.head_dim as u32;
        let p_attn_pf = pipe_nh_attn(gpu, hd, 2, [&sc.q, &kv_pool, &sc.att16, &sc.segs, &dummy])?;
        let p_attn_d0 = pipe_nh_attn(gpu, hd, 0, [&sc.q, &kv_pool, &sc.part_o, &sc.part_ml, &sc.frame])?;
        let p_attn_d1 = pipe_nh_attn(gpu, hd, 1, [&sc.part_o, &sc.part_ml, &sc.att32, &dummy, &dummy])?;

        let mut e = Self {
            schedule: Vec::new(),
            cfg,
            opts,
            cap,
            loops: opts.loops,
            history: Vec::new(),
            anchors: Vec::new(),
            tick: 0,
            hints: PromptHints::default(),
            report: PrefixReport::default(),
            emb_map,
            emb_off: emb_off as usize,
            emb_bf16,
            sc,
            _dummy: dummy,
            _tab: tab,
            cond,
            kv_pool,
            gdp_states,
            visit_gdp: Vec::new(),
            kernels,
            layers,
            state_update,
            _vecs: vec![output_norm, entry_norm, su_bias, alpha],
            head,
            p_scale,
            p_add,
            p_relu2,
            p_resid,
            p_entry,
            p_exit,
            p_head_norm,
            p_kvw,
            p_attn_pf,
            p_attn_d0,
            p_attn_d1,
        };
        e.bind_schedule(gpu)?;
        e.reset_state(gpu)?;
        Ok(e)
    }

    /// Visit order for the current loop count, and each DeltaProduct visit's
    /// ops bound to its own state (a slot's layer depends on the loop count).
    fn bind_schedule(&mut self, gpu: &Gpu) -> Result<()> {
        self.schedule = self.cfg.schedule(self.loops);
        let mut visit_gdp: Vec<Option<VisitGdp>> = (0..self.gdp_states.len()).map(|_| None).collect();
        for v in &self.schedule {
            if let MixerG::Gdp(w) = &self.layers[v.layer].mixer {
                let st = &self.gdp_states[v.slot];
                let sc = &self.sc;
                visit_gdp[v.slot] = Some(VisitGdp {
                    conv: self.kernels.conv(gpu, &sc.gv, &sc.gk, &sc.gq, &w.conv_w, &st.conv_tail, &sc.conv)?,
                    recur: self.kernels.recur(gpu, &sc.conv, &sc.decay, &sc.beta, &st.state, &sc.o)?,
                });
            }
        }
        self.visit_gdp = visit_gdp;
        Ok(())
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    /// The loop count the engine was opened with.
    pub fn default_loops(&self) -> usize {
        self.opts.loops
    }

    pub fn max_loops(&self) -> usize {
        self.opts.max_loops
    }

    pub fn n_tokens(&self) -> usize {
        self.history.len()
    }

    /// Requests run one at a time on the single lane.
    pub fn num_slots(&self) -> usize {
        1
    }

    /// Switch loop count. A change resets the lane and drops every anchor
    /// (an anchor is valid only at the loop count it was taken at); the same
    /// value is a no-op.
    pub fn set_loops(&mut self, gpu: &Gpu, loops: usize) -> Result<()> {
        ensure!(
            (1..=self.opts.max_loops).contains(&loops),
            "loop count {loops} is outside 1..={} (max_loops)",
            self.opts.max_loops
        );
        if loops == self.loops {
            return Ok(());
        }
        self.drop_anchors_beyond(0);
        self.loops = loops;
        self.bind_schedule(gpu)?;
        self.reset_state(gpu)
    }

    /// Clear every KV cache and DeltaProduct state of the lane, and drop the
    /// anchors (their KV is gone).
    pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()> {
        // Metadata first: if the fill fails, nothing claims the half-zeroed state.
        self.drop_anchors_beyond(0);
        self.history.clear();
        let mut items = vec![Item::Fill(&self.kv_pool, 0, self.kv_pool.size, 0, true)];
        for st in &self.gdp_states {
            items.extend(st.zero_items());
        }
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Structural positions of the next prompt (from the server's renderer);
    /// prefill cuts its batches at them and anchors there.
    pub fn set_prompt_hints(&mut self, hints: PromptHints) {
        self.hints = hints;
    }

    /// What the last `eval_logits`, `generate_stream`, `prime_prefix` or
    /// `eval_logits_batch` reused.
    pub fn last_prefix_report(&self) -> PrefixReport {
        self.report.clone()
    }

    /// Tokens of `ids` that `eval_logits` or `generate_stream` would reuse
    /// now. Changes nothing.
    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        self.plan_reuse(ids, false).len()
    }

    /// Prime the lane with `prefix` (all of it with `allow_exact`, otherwise
    /// all but its last token, so that `eval_logits(prefix)` still has a token
    /// to run) and anchor at its end. Returns the tokens primed.
    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32], allow_exact: bool) -> Result<usize> {
        self.check_request(prefix, 0)?;
        let target = if allow_exact { prefix.len() } else { prefix.len().saturating_sub(1) };
        if target == 0 {
            return Ok(0);
        }
        self.prime(gpu, &prefix[..target])?;
        Ok(target)
    }

    /// Logits after `ids`, reusing the longest anchor or history that is a
    /// strict prefix. Returns `(logits, tokens reused)`.
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        self.check_request(ids, 0)?;
        let start = self.begin(gpu, ids, false)?;
        let logits = self.prefill_from(gpu, ids, start, true, true)?.context("prefill produced no logits")?;
        Ok((logits, start))
    }

    /// Prefill `ids` as `eval_logits` does, then emit up to `max_new` tokens
    /// to `sink`: greedy without `sample` or at temperature 0, otherwise
    /// sampled from `model::sample` seeded with the given seed. Stops after
    /// emitting id 2 or 11, after `max_new` tokens, when `sink` returns
    /// false, or once the lane holds `ctx` tokens (so at most
    /// `ctx - ids.len() + 1` are emitted, as NemotronH does). The last token
    /// emitted is not fed to the lane. Returns `(tokens emitted, tokens
    /// reused)`. A prompt longer than the context is an error before anything
    /// changes; a large `max_new` is not.
    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        self.check_request(ids, 0)?;
        if max_new == 0 {
            return Ok((0, 0));
        }
        let start = self.begin(gpu, ids, false)?;
        let mut logits = self.prefill_from(gpu, ids, start, true, true)?.context("prefill produced no logits")?;
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut emitted = 0usize;
        loop {
            let tok = match (sample, rng.as_mut()) {
                (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => sample_tok(&logits, cfg, r),
                _ => argmax(&logits),
            };
            emitted += 1;
            if !sink(tok) || STOP_IDS.contains(&tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
                break;
            }
            logits = self.step(gpu, tok)?;
        }
        Ok((emitted, start))
    }

    /// Logits after `prefix ++ s` for each suffix `s`: the prefix is primed
    /// once (an exact anchor match is allowed) and each suffix starts from
    /// its anchor, so every suffix takes the same batches wherever it is in
    /// the list. Returns `(logits per suffix, prompt tokens reused)`, where a
    /// suffix after the first reuses the whole prefix.
    pub fn eval_logits_batch(&mut self, gpu: &Gpu, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        let longest = suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
        self.check_request(prefix, longest)?;
        for s in suffixes {
            self.check_vocab(s)?;
        }
        let mut out = Vec::with_capacity(suffixes.len());
        if prefix.is_empty() {
            for s in suffixes {
                self.clear_states(gpu)?;
                out.push(self.prefill_from(gpu, s, 0, false, true)?.context("prefill produced no logits")?);
            }
            return Ok((out, 0));
        }
        let reused = self.prime(gpu, prefix)?;
        let slot = self.anchor_slot_of(prefix).context("primed prefix has no anchor")?;
        for s in suffixes {
            self.restore(gpu, slot)?;
            let ids = [prefix, s].concat();
            out.push(self.prefill_from(gpu, &ids, prefix.len(), false, true)?.context("prefill produced no logits")?);
        }
        Ok((out, reused + (suffixes.len() - 1) * prefix.len()))
    }

    // -- lane bookkeeping ---------------------------------------------------

    fn check_vocab(&self, ids: &[u32]) -> Result<()> {
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.n_vocab) {
            bail!("token id {bad} is outside the vocabulary of {}", self.cfg.n_vocab);
        }
        Ok(())
    }

    /// A request of `ids` that may add `extra` more tokens must fit the
    /// context; checked before anything changes.
    fn check_request(&self, ids: &[u32], extra: usize) -> Result<()> {
        self.check_vocab(ids)?;
        ensure!(
            ids.len() + extra <= self.opts.ctx,
            "prompt of {} tokens plus {extra} more exceeds the context of {}",
            ids.len(),
            self.opts.ctx
        );
        Ok(())
    }

    /// The longest reusable start for `ids`: the history if it is a prefix,
    /// or the longest anchor that is, of at most `ids.len()` tokens with
    /// `allow_exact` and fewer otherwise.
    fn plan_reuse(&self, ids: &[u32], allow_exact: bool) -> Reuse {
        let limit = if allow_exact { ids.len() } else { ids.len().saturating_sub(1) };
        let h = &self.history;
        let live = if h.len() <= limit && ids.starts_with(h) { h.len() } else { 0 };
        let best = self
            .anchors
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.meta.as_ref().map(|m| (i, m.tokens.len(), &m.tokens)))
            .filter(|(_, l, t)| *l <= limit && ids.starts_with(t))
            .max_by_key(|&(_, l, _)| l);
        match best {
            Some((i, l, _)) if l > live => Reuse::Anchor(i, l),
            _ if live > 0 => Reuse::Live(live),
            _ => Reuse::Cold,
        }
    }

    /// Put the lane at the reusable start of `ids` and record the report;
    /// returns its length.
    fn begin(&mut self, gpu: &Gpu, ids: &[u32], allow_exact: bool) -> Result<usize> {
        let plan = self.plan_reuse(ids, allow_exact);
        let entries: Vec<&[u32]> = std::iter::once(self.history.as_slice())
            .chain(self.anchors.iter().filter_map(|a| a.meta.as_ref().map(|m| m.tokens.as_slice())))
            .collect();
        self.report = prefix_cache::build_simple_report(ids, plan.len(), entries, false, false, false);
        match plan {
            Reuse::Cold => self.clear_states(gpu)?,
            Reuse::Live(_) => {}
            Reuse::Anchor(slot, _) => self.restore(gpu, slot)?,
        }
        Ok(plan.len())
    }

    /// Prime the lane with all of `prefix` and make sure an anchor holds it;
    /// returns the tokens reused.
    fn prime(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        let start = self.begin(gpu, prefix, true)?;
        if start < prefix.len() {
            self.prefill_from(gpu, prefix, start, true, false)?;
        }
        let pinned = self.hints.base_end == Some(prefix.len());
        self.take_anchor(gpu, pinned)?;
        Ok(start)
    }

    /// Zero the DeltaProduct states and empty the history; the KV needs no
    /// clearing, as positions at or past the history's end are never read.
    fn clear_states(&mut self, gpu: &Gpu) -> Result<()> {
        // History first: if the fill fails, the next request runs cold again.
        self.history.clear();
        let mut items = Vec::with_capacity(2 * self.gdp_states.len());
        for st in &self.gdp_states {
            items.extend(st.zero_items());
        }
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Drop every anchor longer than `pos` tokens.
    fn drop_anchors_beyond(&mut self, pos: usize) {
        for a in &mut self.anchors {
            if a.meta.as_ref().is_some_and(|m| m.tokens.len() > pos) {
                a.meta = None;
            }
        }
    }

    fn anchor_slot_of(&self, tokens: &[u32]) -> Option<usize> {
        self.anchors.iter().position(|a| a.meta.as_ref().is_some_and(|m| m.tokens == tokens))
    }

    /// Anchor the lane's current history, pinned or not. An anchor of the
    /// same tokens is reused; otherwise a free ring entry, a new one while
    /// the ring is short of [`DORY2_ANCHOR_RING`], or the oldest unpinned.
    /// A new pinned anchor unpins the previous one.
    fn take_anchor(&mut self, gpu: &Gpu, pinned: bool) -> Result<()> {
        if self.history.is_empty() {
            return Ok(());
        }
        self.tick += 1;
        let tick = self.tick;
        if pinned {
            for m in self.anchors.iter_mut().filter_map(|a| a.meta.as_mut()) {
                m.pinned = false;
            }
        }
        if let Some(i) = self.anchor_slot_of(&self.history) {
            let m = self.anchors[i].meta.as_mut().unwrap();
            m.tick = tick;
            m.pinned |= pinned;
            return Ok(());
        }
        let slot = if let Some(i) = self.anchors.iter().position(|a| a.meta.is_none()) {
            i
        } else if self.anchors.len() < DORY2_ANCHOR_RING {
            self.anchors.push(AnchorSlot { bufs: Vec::new(), meta: None });
            self.anchors.len() - 1
        } else {
            self.anchors
                .iter()
                .enumerate()
                .filter(|(_, a)| a.meta.as_ref().is_some_and(|m| !m.pinned))
                .min_by_key(|(_, a)| a.meta.as_ref().unwrap().tick)
                .map(|(i, _)| i)
                .context("every anchor is pinned")?
        };
        // The slot's old anchor goes before its buffers are overwritten, so a
        // failed copy leaves no anchor pointing at a half-written snapshot.
        self.anchors[slot].meta = None;
        let visits = self.cfg.gdp_instances(self.loops);
        while self.anchors[slot].bufs.len() < visits {
            let b = GdpStateBufs::new(gpu, &self.cfg)?;
            self.anchors[slot].bufs.push(b);
        }
        let a = &self.anchors[slot];
        let items: Vec<Item> = self.gdp_states[..visits].iter().zip(&a.bufs).flat_map(|(live, snap)| live.copy_items(snap)).collect();
        gpu.run_items(&items, 1)?;
        self.anchors[slot].meta = Some(AnchorMeta { tokens: self.history.clone(), pinned, tick });
        Ok(())
    }

    /// Copy ring slot `slot`'s snapshot back and cut the history to it.
    fn restore(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        let visits = self.cfg.gdp_instances(self.loops);
        let a = &self.anchors[slot];
        let m = a.meta.as_ref().context("restoring an empty anchor slot")?;
        let items: Vec<Item> = a.bufs[..visits].iter().zip(&self.gdp_states).flat_map(|(snap, live)| snap.copy_items(live)).collect();
        // History first: if the copy fails, the next request runs cold.
        self.history.clear();
        gpu.run_items(&items, 1)?;
        self.history.clone_from(&m.tokens);
        self.tick += 1;
        self.anchors[slot].meta.as_mut().unwrap().tick = self.tick;
        Ok(())
    }

    /// Anchor targets strictly inside `(start, len)`: `base_end` (pinned),
    /// each breakpoint and `pre_gen_end`, as `plan_prefill_anchors` places
    /// them without periodic checkpoints.
    fn anchor_targets(&self, len: usize, start: usize) -> Vec<(usize, AnchorKind)> {
        let mut targets = self.hints.plan_prefill_anchors(len, start, 1, MIN_ANCHOR_LEN, 0);
        if let Some(p) = self.hints.pre_gen_end {
            if p >= MIN_ANCHOR_LEN && p > start && p < len {
                if let Some(t) = targets.iter_mut().find(|(q, _)| *q == p) {
                    t.1 = t.1.max(AnchorKind::PromptEnd);
                } else {
                    targets.push((p, AnchorKind::PromptEnd));
                    targets.sort_unstable_by_key(|&(q, _)| q);
                }
            }
        }
        targets
    }

    /// Prefill `ids[start..]` after a history equal to `ids[..start]`. With
    /// `anchored`, batches are cut at the hint targets and an anchor is taken
    /// at each. Returns the last token's logits if `want_logits`.
    fn prefill_from(&mut self, gpu: &Gpu, ids: &[u32], start: usize, anchored: bool, want_logits: bool) -> Result<Option<Vec<f32>>> {
        debug_assert!(start < ids.len() && self.history[..] == ids[..start]);
        let targets = if anchored { self.anchor_targets(ids.len(), start) } else { Vec::new() };
        let mut at = start;
        for &(p, kind) in &targets {
            self.feed(gpu, &ids[at..p], &[], false)?;
            self.take_anchor(gpu, kind == AnchorKind::PinnedBase)?;
            at = p;
        }
        self.feed(gpu, &ids[at..], &[], want_logits)
    }

    /// Feed `ids` after the tokens already seen, in batches of at most
    /// `chunk`; returns the last token's logits.
    pub fn prefill(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_partitioned(gpu, ids, &[])
    }

    /// As `prefill`, with batches cut at `bounds` (strictly increasing, each
    /// inside `1..ids.len()`); a batch longer than `chunk` is cut further.
    /// A one-token batch takes the exact decode path.
    pub fn prefill_partitioned(&mut self, gpu: &Gpu, ids: &[u32], bounds: &[usize]) -> Result<Vec<f32>> {
        self.feed(gpu, ids, bounds, true)?.context("prefill produced no logits")
    }

    /// As `prefill_partitioned`, returning logits only if `want_logits`.
    fn feed(&mut self, gpu: &Gpu, ids: &[u32], bounds: &[usize], want_logits: bool) -> Result<Option<Vec<f32>>> {
        ensure!(!ids.is_empty(), "prefill needs at least one token");
        let mut prev = 0;
        for &b in bounds {
            ensure!(b > prev && b < ids.len(), "batch bounds {bounds:?} are not strictly increasing inside 1..{}", ids.len());
            prev = b;
        }
        self.check_ids(ids)?;
        let mut cuts = vec![0];
        for &b in bounds.iter().chain(std::iter::once(&ids.len())) {
            let mut at = *cuts.last().unwrap();
            while b - at > self.cap {
                at += self.cap;
                cuts.push(at);
            }
            cuts.push(b);
        }
        let mut last = None;
        for (i, w) in cuts.windows(2).enumerate() {
            let want = want_logits && i + 2 == cuts.len();
            last = self.run_batch(gpu, &ids[w[0]..w[1]], want)?;
        }
        Ok(last)
    }

    /// One token; returns its logits.
    pub fn step(&mut self, gpu: &Gpu, tok: u32) -> Result<Vec<f32>> {
        self.check_ids(&[tok])?;
        self.run_batch(gpu, &[tok], true)?.context("step produced no logits")
    }

    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        self.check_vocab(ids)?;
        ensure!(
            self.history.len() + ids.len() <= self.opts.ctx,
            "{} tokens after {} would exceed the context of {}",
            ids.len(),
            self.history.len(),
            self.opts.ctx
        );
        Ok(())
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut x = vec![0f32; ids.len() * d];
        for (t, &id) in ids.iter().enumerate() {
            let out = &mut x[t * d..(t + 1) * d];
            if self.emb_bf16 {
                let off = self.emb_off + id as usize * d * 2;
                for (o, b) in out.iter_mut().zip(self.emb_map[off..off + d * 2].as_chunks::<2>().0) {
                    *o = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16);
                }
            } else {
                let off = self.emb_off + id as usize * d * 4;
                for (o, b) in out.iter_mut().zip(self.emb_map[off..off + d * 4].as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
        }
        x
    }

    /// Run one batch of `ids` at position `n_tokens`. One token takes the
    /// matrix-vector path; more take the batched multiply and prefill
    /// attention. Returns the last token's logits if `want_logits`. Anchors
    /// longer than `n_tokens` lose their KV here and are dropped; if the
    /// batch fails the history is emptied, as the state no longer matches it.
    fn run_batch(&mut self, gpu: &Gpu, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let n = ids.len();
        ensure!(n >= 1 && n <= self.cap, "batch of {n} tokens is outside 1..={}", self.cap);
        self.drop_anchors_beyond(self.history.len());
        let r = self.run_batch_inner(gpu, ids, want_logits);
        match &r {
            Ok(_) => self.history.extend_from_slice(ids),
            Err(_) => self.history.clear(),
        }
        r
    }

    fn run_batch_inner(&self, gpu: &Gpu, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let n = ids.len();
        let pos0 = self.history.len() as u32;
        gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(ids)))?;
        gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
        if n > 1 {
            // One segment: queries 0..n attend to the cached 0..pos0 and to the batch.
            let seg = [0u32, n as u32, 0, pos0, pos0, pos0 + n as u32, pos0, 0];
            gpu.write_buf(&self.sc.segs, bytemuck::cast_slice(&seg))?;
        }
        let mut cmds = Vec::with_capacity(32 * self.schedule.len());
        self.encode(&mut cmds, n, want_logits);
        let frame = GdpFrame::new(&self.cfg, n);
        let items: Vec<Item> = cmds
            .iter()
            .map(|c| match c {
                Cmd::D(p, push, gx, gy, gz) => Item::Dispatch3(p, push, *gx, *gy, *gz, true),
                Cmd::Gdp(op) => op.item(&frame),
                Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
            })
            .collect();
        gpu.run_items(&items, 1)?;
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.cfg.n_vocab];
        gpu.read_buf_at(&self.sc.logits, 0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(Some(logits))
    }

    fn mat<'a>(&self, cmds: &mut Vec<Cmd<'a>>, p: &'a Proj, n: usize) {
        if n == 1 {
            cmds.push(Cmd::D(&p.gemv, p.gemv_push.clone(), p.gemv_gx, 1, 1));
        } else {
            let pc = PcQ4Mm { m: p.w.rows, n: n as u32, k: p.w.k, split_k: 1, hc: 1 };
            cmds.push(Cmd::D(&p.mm, bytemuck::bytes_of(&pc).to_vec(), p.w.rows.div_ceil(MM_TILE), (n as u32).div_ceil(MM_TILE), 1));
        }
    }

    fn row_op<'a>(cmds: &mut Vec<Cmd<'a>>, p: &'a Pipe, push: D2Push) {
        cmds.push(Cmd::D(p, bytemuck::bytes_of(&push).to_vec(), push.n, 1, 1));
    }

    fn elem_op<'a>(cmds: &mut Vec<Cmd<'a>>, p: &'a Pipe, push: D2Push) {
        let groups = (push.n * push.d).div_ceil(D2_LOCAL);
        cmds.push(Cmd::D(p, bytemuck::bytes_of(&push).to_vec(), groups, 1, 1));
    }

    /// The whole forward for a batch of `n` tokens, in the design doc's order.
    fn encode<'a>(&'a self, cmds: &mut Vec<Cmd<'a>>, n: usize, want_logits: bool) {
        let c = &self.cfg;
        let d = c.n_embd;
        // Outputs feeding the batched multiply are clamped to the f16 range;
        // one-token batches use the f32 matrix-vector op and are not.
        let clamp = if n > 1 { D2_CLAMP } else { 0 };
        let ck = &self.cond[self.loops - 1];
        let mut visits = self.schedule.iter();
        let bytes = (n * d * 4) as u64;

        for _ in 0..c.n_input {
            self.encode_layer(cmds, *visits.next().unwrap(), None, n, clamp);
        }
        cmds.push(Cmd::Copy(&self.sc.x, &self.sc.h_in, bytes));
        cmds.push(Cmd::Copy(&self.sc.x, &self.sc.s, bytes));
        for (k, lo) in ck.loops.iter().enumerate() {
            let mut flags = clamp;
            if k > 0 {
                flags |= D2_COND;
                if c.input_mixing {
                    flags |= D2_MIX;
                }
            }
            let push = D2Push {
                off0: lo.entry_gamma,
                off1: lo.entry_beta,
                off2: lo.input_mix,
                eps: c.rms_eps,
                ..D2Push::new(n, d, flags)
            };
            Self::row_op(cmds, &self.p_entry, push);
            for lc in &lo.layers {
                self.encode_layer(cmds, *visits.next().unwrap(), Some(lc), n, clamp);
            }
            self.mat(cmds, &self.state_update, n);
            let prior = if k == 0 { 1.0 } else { 0.0 };
            Self::elem_op(cmds, &self.p_exit, D2Push { off0: lo.exit_gate, prior, ..D2Push::new(n, d, 0) });
        }
        cmds.push(Cmd::Copy(&self.sc.s, &self.sc.x, bytes));
        for lc in &ck.output {
            self.encode_layer(cmds, *visits.next().unwrap(), Some(lc), n, clamp);
        }
        debug_assert!(visits.next().is_none());
        if want_logits {
            // The last row only, through the exact matrix-vector op.
            let push = D2Push { row0: n as u32 - 1, eps: c.rms_eps, ..D2Push::new(1, d, 0) };
            Self::row_op(cmds, &self.p_head_norm, push);
            self.mat(cmds, &self.head, 1);
        }
    }

    fn encode_layer<'a>(&'a self, cmds: &mut Vec<Cmd<'a>>, visit: Dory2Visit, cond: Option<&LayerOff>, n: usize, clamp: u32) {
        let c = &self.cfg;
        let d = c.n_embd;
        let lw = &self.layers[visit.layer];
        let condf = if cond.is_some() { D2_COND } else { 0 };
        let off = cond.copied().unwrap_or(LayerOff { gamma: 0, beta: 0, gate: 0, adapter_gate: 0 });

        let push = D2Push { off0: off.gamma, off1: off.beta, eps: c.rms_eps, ..D2Push::new(n, d, condf | clamp) };
        Self::row_op(cmds, &lw.p_norm, push);
        if cond.is_some() {
            let (down, up) = lw.adapter.as_ref().expect("conditioned layer without adapter");
            self.mat(cmds, down, n);
            Self::elem_op(cmds, &self.p_scale, D2Push { off0: off.adapter_gate, ..D2Push::new(n, c.adapter_rank, clamp) });
            self.mat(cmds, up, n);
            Self::elem_op(cmds, &self.p_add, D2Push::new(n, d, clamp));
        }
        match &lw.mixer {
            MixerG::Mlp { up, down } => {
                self.mat(cmds, up, n);
                Self::elem_op(cmds, &self.p_relu2, D2Push::new(n, c.n_ff, clamp));
                self.mat(cmds, down, n);
            }
            MixerG::Attn { q, k, v, o } => {
                self.mat(cmds, q, n);
                self.mat(cmds, k, n);
                self.mat(cmds, v, n);
                let (slot, nkv, nh) = (visit.slot as u32, c.n_head_kv as u32, c.n_head as u32);
                let kvw = nh_op_push(NH_OP_KV_WRITE, slot, self.opts.ctx as u32, nkv, c.head_dim as u32, 0, 0.0, 0.0);
                cmds.push(Cmd::D(&self.p_kvw, bytemuck::cast_slice(&kvw).to_vec(), nkv, n as u32, 1));
                let pc = PcNhAttn {
                    layer_slot: slot,
                    kv_len: self.opts.ctx as u32,
                    n_head: nh,
                    n_kv: nkv,
                    n_segs_or_m: 1,
                    split_k: if n == 1 { ATTN_SPLIT_K } else { 1 },
                    scale: 1.0 / (c.head_dim as f32).sqrt(),
                };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                if n == 1 {
                    cmds.push(Cmd::D(&self.p_attn_d0, pcb.clone(), ATTN_SPLIT_K, nkv, 1));
                    cmds.push(Cmd::D(&self.p_attn_d1, pcb, nh, 1, 1));
                } else {
                    cmds.push(Cmd::D(&self.p_attn_pf, pcb, (n as u32).div_ceil(ATTN_PF_ROWS), nh, 1));
                }
                self.mat(cmds, o, n);
            }
            MixerG::Gdp(w) => {
                for p in &w.proj {
                    self.mat(cmds, p, n);
                }
                let vg = self.visit_gdp[visit.slot].as_ref().expect("DeltaProduct visit without bound ops");
                cmds.push(Cmd::Gdp(&vg.conv));
                cmds.push(Cmd::Gdp(&w.prep));
                cmds.push(Cmd::Gdp(&vg.recur));
                cmds.push(Cmd::Gdp(&w.gate_norm));
                self.mat(cmds, &w.out, n);
            }
        }
        Self::elem_op(cmds, &self.p_resid, D2Push { off0: off.gate, ..D2Push::new(n, d, condf) });
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;
    use crate::dory2::{cpu_gdp_mix, cpu_gdp_project, write_toy_dory2_gguf, Dory2ToyOpts, GdpProjF32, GdpWeightsF32};
    use gguf::Gguf;

    fn maybe_gpu() -> Option<Gpu> {
        Gpu::new().ok()
    }

    /// Deterministic uniform values in `[-scale, scale)`.
    struct Rng(u64);
    impl Rng {
        fn f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    fn upload(gpu: &Gpu, v: &[f32]) -> Buf {
        let b = gpu.alloc((v.len() * 4).max(16) as u64).unwrap();
        gpu.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
        b
    }

    fn nan_buf(gpu: &Gpu, n: usize) -> Buf {
        upload(gpu, &vec![f32::NAN; n])
    }

    fn read(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        gpu.read_buf_at(b, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        out
    }

    fn max_abs_diff(what: &str, gpu: &[f32], cpu: &[f32]) -> f32 {
        assert_eq!(gpu.len(), cpu.len(), "{what}: length");
        let mut m = 0f32;
        for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
            assert!(g.is_finite(), "{what}[{i}] = {g} on the GPU (CPU {c})");
            m = m.max((g - c).abs());
        }
        m
    }

    fn toy_cfg_and_weights(dir: &std::path::Path) -> (Dory2Config, GdpWeightsF32) {
        let path = dir.join("toy.gguf");
        let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts { seed: 7, logit_bias: None }).unwrap();
        let g = Gguf::open(&path).unwrap();
        let layer = cfg.layers.iter().position(|&k| k == crate::dory2::Dory2LayerKind::Gdp).unwrap();
        let w = GdpWeightsF32::from_gguf(&g, &cfg, layer).unwrap();
        (cfg, w)
    }

    /// The toy config with the shipped model's DeltaProduct sizes, and random
    /// per-layer vectors (no projection matrices: the ops start after them).
    fn real_cfg_and_weights(toy: &Dory2Config, rng: &mut Rng) -> (Dory2Config, GdpWeightsF32) {
        let mut cfg = toy.clone();
        cfg.gdp_key_heads = 8;
        cfg.gdp_key_dim = 64;
        cfg.gdp_val_heads = 96;
        cfg.gdp_val_dim = 32;
        cfg.gdp_householder = 3;
        cfg.gdp_conv_kernel = 4;
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        let w = GdpWeightsF32 {
            wq: vec![],
            wk: vec![],
            wv: vec![],
            wz: vec![],
            wa: vec![],
            wb: vec![],
            ssm_a: rng.vec(hv, 1.0).into_iter().map(|x| -(x * 1.5).exp()).collect(),
            dt_bias: rng.vec(hv, 1.0),
            conv: rng.vec(cfg.conv_dim() * cfg.gdp_conv_kernel, 0.6),
            norm: rng.vec(vd, 0.5).into_iter().map(|x| 1.0 + x).collect(),
            wout: vec![],
        };
        (cfg, w)
    }

    fn random_proj(cfg: &Dory2Config, rng: &mut Rng) -> GdpProjF32 {
        let m = cfg.gdp_householder;
        let kd = cfg.gdp_key_heads * cfg.gdp_key_dim;
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        GdpProjF32 {
            q: rng.vec(kd, 1.0),
            k: rng.vec(m * kd, 1.0),
            v: rng.vec(m * vd, 1.0),
            z: rng.vec(vd, 2.0),
            a: rng.vec(hv, 2.0),
            b: rng.vec(m * hv, 3.0),
        }
    }

    /// GPU-side buffers for one DeltaProduct layer over a chunk of `n` tokens.
    struct Rig {
        frame: GdpFrame,
        // Kept alive for the bound pipelines.
        _inputs: Vec<Buf>,
        conv: Buf,
        decay: Buf,
        beta: Buf,
        o: Buf,
        out: Buf,
        ops: Vec<Dory2Op>,
    }

    /// Upload `proj` (one entry per token), NaN-fill every output and build
    /// OP 1–4 over `st`.
    fn rig(gpu: &Gpu, k: &Dory2Kernels, cfg: &Dory2Config, w: &GdpWeightsF32, proj: &[GdpProjF32], st: &GdpStateBufs) -> Rig {
        let n = proj.len();
        let cat = |f: fn(&GdpProjF32) -> &Vec<f32>| -> Vec<f32> { proj.iter().flat_map(|p| f(p).iter().copied()).collect() };
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        let m = cfg.gdp_householder;
        let inputs = vec![
            upload(gpu, &cat(|p| &p.v)),
            upload(gpu, &cat(|p| &p.k)),
            upload(gpu, &cat(|p| &p.q)),
            upload(gpu, &w.conv),
            upload(gpu, &cat(|p| &p.a)),
            upload(gpu, &cat(|p| &p.b)),
            upload(gpu, &w.ssm_a),
            upload(gpu, &w.dt_bias),
            upload(gpu, &cat(|p| &p.z)),
            upload(gpu, &w.norm),
        ];
        let conv = nan_buf(gpu, n * cfg.conv_dim());
        let decay = nan_buf(gpu, n * hv);
        let beta = nan_buf(gpu, n * m * hv);
        let o = nan_buf(gpu, n * vd);
        let out = nan_buf(gpu, n * vd);
        let i = &inputs;
        let ops = vec![
            k.conv(gpu, &i[0], &i[1], &i[2], &i[3], &st.conv_tail, &conv).unwrap(),
            k.prep(gpu, &conv, &i[4], &i[5], &i[6], &i[7], &decay, &beta).unwrap(),
            k.recur(gpu, &conv, &decay, &beta, &st.state, &o).unwrap(),
            k.gate_norm(gpu, &o, &i[8], &i[9], &out).unwrap(),
        ];
        Rig { frame: GdpFrame::new(cfg, n), _inputs: inputs, conv, decay, beta, o, out, ops }
    }

    impl Rig {
        fn run(&self, gpu: &Gpu) {
            let items: Vec<Item> = self.ops.iter().map(|op| op.item(&self.frame)).collect();
            gpu.run_items(&items, 1).unwrap();
        }
    }

    fn state_lens(cfg: &Dory2Config) -> (usize, usize) {
        (
            cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim,
            (cfg.gdp_conv_kernel - 1) * cfg.conv_dim(),
        )
    }

    /// Run `proj` through OP 1–4 on the GPU and through `cpu_gdp_mix` token by
    /// token, both from the same random non-zero state; returns the worst
    /// difference over the outputs, the final state and the final tail.
    fn compare(gpu: &Gpu, cfg: &Dory2Config, w: &GdpWeightsF32, proj: &[GdpProjF32], rng: &mut Rng, label: &str) -> f32 {
        let k = Dory2Kernels::new(gpu).unwrap();
        let (s_len, t_len) = state_lens(cfg);
        let mut state = rng.vec(s_len, 0.3);
        let mut tail = rng.vec(t_len, 1.0);
        let st = GdpStateBufs::new(gpu, cfg).unwrap();
        gpu.write_buf(&st.state, bytemuck::cast_slice(&state)).unwrap();
        gpu.write_buf(&st.conv_tail, bytemuck::cast_slice(&tail)).unwrap();
        let r = rig(gpu, &k, cfg, w, proj, &st);
        r.run(gpu);
        let cpu_out: Vec<f32> = proj.iter().flat_map(|p| cpu_gdp_mix(cfg, w, p, &mut tail, &mut state)).collect();
        let n = proj.len();
        let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
        let d_out = max_abs_diff("out", &read(gpu, &r.out, n * vd), &cpu_out);
        let d_state = max_abs_diff("state", &read(gpu, &st.state, s_len), &state);
        let d_tail = max_abs_diff("conv_tail", &read(gpu, &st.conv_tail, t_len), &tail);
        // The scratch outputs of OP 1–3 were all written.
        for (what, b, len) in [
            ("conv", &r.conv, n * cfg.conv_dim()),
            ("decay", &r.decay, n * cfg.gdp_val_heads),
            ("beta", &r.beta, n * cfg.gdp_householder * cfg.gdp_val_heads),
            ("o", &r.o, n * vd),
        ] {
            assert!(read(gpu, b, len).iter().all(|x| x.is_finite()), "{label}: {what} not fully written");
        }
        // Not vacuous: the outputs vary and the state moved.
        assert!(cpu_out.iter().map(|x| x.abs()).fold(0f32, f32::max) > 0.1, "{label}: CPU output is near zero");
        println!("{label}: max abs diff out {d_out:e} state {d_state:e} conv_tail {d_tail:e}");
        d_out.max(d_state).max(d_tail)
    }

    const TOL: f32 = 1e-4;

    #[test]
    fn gdp_ops_match_cpu_toy_shapes() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (cfg, w) = toy_cfg_and_weights(dir.path());
        assert_eq!((cfg.gdp_key_heads, cfg.gdp_key_dim, cfg.gdp_val_heads, cfg.gdp_val_dim), (2, 8, 24, 4));
        let mut rng = Rng(11);
        for n in [1, 7] {
            let proj: Vec<GdpProjF32> = (0..n).map(|_| cpu_gdp_project(&w, &rng.vec(cfg.n_embd, 1.0))).collect();
            let d = compare(&gpu, &cfg, &w, &proj, &mut rng, &format!("toy n={n}"));
            assert!(d <= TOL, "toy n={n}: max abs diff {d}");
        }
    }

    #[test]
    fn gdp_ops_match_cpu_real_shapes() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (toy, _) = toy_cfg_and_weights(dir.path());
        let mut rng = Rng(12);
        let (cfg, w) = real_cfg_and_weights(&toy, &mut rng);
        assert_eq!(cfg.conv_dim(), 11264);
        for n in [1, 7] {
            let proj: Vec<GdpProjF32> = (0..n).map(|_| random_proj(&cfg, &mut rng)).collect();
            let d = compare(&gpu, &cfg, &w, &proj, &mut rng, &format!("real n={n}"));
            assert!(d <= TOL, "real n={n}: max abs diff {d}");
        }
    }

    #[test]
    fn snapshot_restores() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (cfg, w) = toy_cfg_and_weights(dir.path());
        let mut rng = Rng(13);
        let proj: Vec<GdpProjF32> = (0..5).map(|_| cpu_gdp_project(&w, &rng.vec(cfg.n_embd, 1.0))).collect();
        let k = Dory2Kernels::new(&gpu).unwrap();
        let (s_len, t_len) = state_lens(&cfg);
        let live = GdpStateBufs::new(&gpu, &cfg).unwrap();
        let snap = GdpStateBufs::new(&gpu, &cfg).unwrap();
        let head = rig(&gpu, &k, &cfg, &w, &proj[..2], &live);
        let rest = rig(&gpu, &k, &cfg, &w, &proj[2..], &live);
        let read_state = |b: &GdpStateBufs| (read(&gpu, &b.state, s_len), read(&gpu, &b.conv_tail, t_len));

        head.run(&gpu);
        live.snapshot_into(&gpu, &snap).unwrap();
        let after2 = read_state(&live);
        rest.run(&gpu);
        let first = read_state(&live);
        let first_out = read(&gpu, &rest.out, 3 * cfg.gdp_val_heads * cfg.gdp_val_dim);
        assert!(first.0 != after2.0, "tokens 3-5 did not move the state");

        live.restore_from(&gpu, &snap).unwrap();
        assert!(read_state(&live) == after2, "restore did not bring back the token-2 state");
        rest.run(&gpu);
        let second = read_state(&live);
        let second_out = read(&gpu, &rest.out, 3 * cfg.gdp_val_heads * cfg.gdp_val_dim);
        assert!(first.0 == second.0 && first.1 == second.1, "state after the rerun differs");
        assert!(first_out == second_out, "outputs of the rerun differ");

        // And the run agrees with the CPU reference over all five tokens.
        let mut state = vec![0f32; s_len];
        let mut tail = vec![0f32; t_len];
        for p in &proj {
            cpu_gdp_mix(&cfg, &w, p, &mut tail, &mut state);
        }
        let d = max_abs_diff("state", &second.0, &state).max(max_abs_diff("conv_tail", &second.1, &tail));
        println!("snapshot_restores: max abs diff vs CPU after 5 tokens {d:e}");
        assert!(d <= TOL, "snapshot_restores: diff vs CPU {d}");
    }
}
