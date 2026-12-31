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

use crate::burst_draft::{ShadowBurstDrafter, SpecGovernor};
use crate::dory2::{
    dory2_memory_bytes, dory2_memory_bytes_quant, gdp_dims, tensor_f32, Dory2CondTables, Dory2Config, Dory2KvMode,
    Dory2LayerKind, Dory2Quant, Dory2Visit, DORY2_ANCHOR_RING, DORY2_LAST_LOOP_UNSUPPORTED, L2_EPS,
};
pub(crate) use crate::dory2::{build_cond_table, CondOffK, LayerOff};
pub use crate::dory2::{Dory2Opts, DORY2_DEFAULT_CHUNK};
use crate::sample::{
    accept_or_resample_f32, argmax, draw_from_probs, sample as sample_tok, sample_penalized,
    target_distribution, verify_draft_token_f32, PresencePenalty, Rng, SampleCfg,
};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::nemotron_h::{nh_op_push, pipe_nh_attn, pipe_nh_op, PcNhAttn, NH_OP_KV_WRITE};
use prefix_cache::{AnchorKind, PrefixReport, PromptHints, MIN_ANCHOR_LEN};
use quant::Canonical;
use sidecar::Sidecar;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

fn d2_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}

const MSL: &str = include_str!("dory2.metal");

/// Compile one private kernel for `header` (the engine's `#define` lines) over `bufs`: from the MSL source on
/// Metal, from the prebuilt SPIR-V variant of `crates/vk/shaders/dory2.comp` on Vulkan (`local` is the MSL
/// workgroup size; the Vulkan blob carries its own).
#[cfg(target_os = "macos")]
fn dory2_pipe(gpu: &Gpu, header: &str, bufs: &[&Buf], push_size: u32, local: u32) -> Result<Pipe> {
    gpu.native_pipe(&format!("{header}{MSL}"), bufs, push_size, local)
}
#[cfg(not(target_os = "macos"))]
fn dory2_pipe(gpu: &Gpu, header: &str, bufs: &[&Buf], push_size: u32, _local: u32) -> Result<Pipe> {
    kernels::dory2::pipe(gpu, header, bufs, push_size)
}

/// RDNA's 16x16x16 F16 tile runs `DORY2_WMMA`; Intel's 8x16x16 XMX tile runs `DORY2_XMX`.
/// Both honor `DORY2_NO_WMMA=1` (and `DORY2_NO_XMX=1` on Intel) via `active_op13_engine`.
#[cfg(not(target_os = "macos"))]
fn coopmat_gemm_selected(gpu: &Gpu) -> bool {
    kernels::dory2::use_dory2_wmma(gpu) || kernels::dory2::use_dory2_xmx(gpu)
}

/// Metal never selects the Vulkan `DORY2_WMMA` prefill GEMM.
#[cfg(target_os = "macos")]
fn coopmat_gemm_selected(_gpu: &Gpu) -> bool {
    false
}

/// The M5 NAX W8A8 kernels (OP 16 / 17) only exist as MSL; the engine never asks for them off Metal.
#[cfg(target_os = "macos")]
fn dory2_native_pipe(gpu: &Gpu, src: &str, bufs: &[&Buf], push_size: u32, local: u32) -> Result<Pipe> {
    gpu.native_pipe(src, bufs, push_size, local)
}
#[cfg(not(target_os = "macos"))]
fn dory2_native_pipe(_gpu: &Gpu, _src: &str, _bufs: &[&Buf], _push_size: u32, _local: u32) -> Result<Pipe> {
    bail!("Dory 2 W8A8 prefill is Metal-only")
}

fn gdp_local(op: GdpOp) -> u32 {
    match op {
        GdpOp::Conv | GdpOp::GateNorm => 256,
        GdpOp::Prep => 128,
        GdpOp::Recur => 64,
    }
}

fn compile_op(gpu: &Gpu, op: GdpOp, bufs: &[&Buf]) -> Result<Pipe> {
    dory2_pipe(gpu, &format!("#define OP {}\n", op as u32), bufs, std::mem::size_of::<GdpFrame>() as u32, gdp_local(op))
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
    pub proj_stride: u32,
    pub write_f16: u32,
    pub tok_off: u32,
    pub readonly_state: u32,
}

const D2_MAX_SEGS: usize = 64;

pub(crate) fn gdp_proj_stride(cfg: &Dory2Config) -> usize {
    let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
    cfg.conv_dim() + vd + cfg.gdp_val_heads * (1 + cfg.gdp_householder)
}

impl GdpFrame {
    pub(crate) fn new(cfg: &Dory2Config, num_tokens: usize, write_f16: bool) -> Self {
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
            proj_stride: gdp_proj_stride(cfg) as u32,
            write_f16: write_f16 as u32,
            tok_off: 0,
            readonly_state: 0,
        }
    }

    fn grid(&self, op: GdpOp) -> (u32, u32) {
        let n = self.num_tokens.max(1);
        match op {
            GdpOp::Conv => (self.conv_dim.div_ceil(256).max(1), 1),
            GdpOp::Prep => (((self.householder + 1) * self.key_heads).div_ceil(4) + 1, n),
            GdpOp::Recur => {
                let vd = self.val_heads * self.val_dim;
                if self.key_dim == 64 && self.householder == 3 && (self.val_dim & 31) == 0 {
                    ((vd / 32).max(1), 1)
                } else {
                    (vd.div_ceil(64).max(1), 1)
                }
            }
            GdpOp::GateNorm => (self.key_heads.div_ceil(8).max(1), n),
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
        let (gx, gy) = frame.grid(self.op);
        Item::Dispatch3(&self.pipe, bytemuck::bytes_of(frame), gx, gy, 1, true)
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
        for (op, n_bufs) in [(GdpOp::Conv, 4), (GdpOp::Prep, 6), (GdpOp::Recur, 5), (GdpOp::GateNorm, 4)] {
            let bufs: Vec<&Buf> = std::iter::repeat_n(&dummy, n_bufs).collect();
            compile_op(gpu, op, &bufs)?;
        }
        Ok(Self { _private: () })
    }

    fn bind(&self, gpu: &Gpu, op: GdpOp, bufs: &[&Buf]) -> Result<Dory2Op> {
        Ok(Dory2Op { pipe: compile_op(gpu, op, bufs)?, op })
    }

    /// OP 1. Reads the leading `conv_dim` columns (`v | k | q`) of `gproj`
    /// (`n × proj_stride`) and `conv_w` (`[channel][tap]`, last tap on the
    /// current token). `tail` (`(kernel − 1) × conv_dim`, oldest first) holds
    /// the previous pre-convolution vectors and is updated. Writes SiLU'd
    /// channels to `out` (`n × conv_dim`).
    pub(crate) fn conv(&self, gpu: &Gpu, gproj: &Buf, conv_w: &Buf, tail: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Conv, &[gproj, conv_w, tail, out])
    }

    /// OP 1 with per-token tail history snapshots for speculative verification.
    pub(crate) fn conv_snap(
        &self,
        gpu: &Gpu,
        gproj: &Buf,
        conv_w: &Buf,
        tail: &Buf,
        out: &Buf,
        tail_hist: &Buf,
    ) -> Result<Dory2Op> {
        let pipe = dory2_pipe(
            gpu,
            "#define OP 1\n#define SNAP_HIST 1\n",
            &[gproj, conv_w, tail, out, tail_hist],
            std::mem::size_of::<GdpFrame>() as u32,
            256,
        )?;
        Ok(Dory2Op { pipe, op: GdpOp::Conv })
    }

    /// OP 2. L2-normalises every key and query head of `conv` (OP 1's
    /// output) in place, and from `gproj`'s trailing `a` (`val_heads`) and `b`
    /// (`m·val_heads`) columns plus `ssm_a` and `dt_bias` writes `decay = exp(g)`
    /// (`n × val_heads`) and `beta` (`n × m·val_heads`).
    pub(crate) fn prep(
        &self,
        gpu: &Gpu,
        conv: &Buf,
        gproj: &Buf,
        ssm_a: &Buf,
        dt_bias: &Buf,
        decay: &Buf,
        beta: &Buf,
    ) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Prep, &[conv, gproj, ssm_a, dt_bias, decay, beta])
    }

    /// OP 3. Runs the chunk's tokens in order through `state`
    /// (`val_heads × val_dim × key_dim`, value-major as `Dory2GdpState::s`),
    /// reading OP 2's `conv`, `decay` and `beta`; writes `o`
    /// (`n × val_heads·val_dim`).
    pub(crate) fn recur(&self, gpu: &Gpu, conv: &Buf, decay: &Buf, beta: &Buf, state: &Buf, o: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Recur, &[conv, decay, beta, state, o])
    }

    /// OP 3 with per-token state history snapshots for speculative verification.
    pub(crate) fn recur_snap(
        &self,
        gpu: &Gpu,
        conv: &Buf,
        decay: &Buf,
        beta: &Buf,
        state: &Buf,
        o: &Buf,
        state_hist: &Buf,
    ) -> Result<Dory2Op> {
        let pipe = dory2_pipe(
            gpu,
            "#define OP 3\n#define SNAP_HIST 1\n",
            &[conv, decay, beta, state, o, state_hist],
            std::mem::size_of::<GdpFrame>() as u32,
            64,
        )?;
        Ok(Dory2Op { pipe, op: GdpOp::Recur })
    }

    /// OP 4. `out = rmsnorm_groups(o ⊙ silu(z)) ⊙ norm_w`, `key_heads` groups
    /// per token, reading `z` from `gproj`; writes `f32` in decode (`write_f16 == 0`)
    /// or clamped `f16` in prefill (`write_f16 != 0`).
    pub(crate) fn gate_norm(&self, gpu: &Gpu, o: &Buf, gproj: &Buf, norm_w: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::GateNorm, &[o, gproj, norm_w, out])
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

/// Number of per-token GDP history snapshots stored during a verification batch
/// (`MAX_VERIFY - 1`; the last token's state stays in the live buffer).
const SPEC_HIST_SLOTS: usize = MAX_VERIFY - 1;

fn gdp_state_pair_bytes(cfg: &Dory2Config) -> (u64, u64) {
    let state_bytes = (cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim * 4) as u64;
    let tail_bytes = (cfg.gdp_conv_kernel.saturating_sub(1) * cfg.conv_dim() * 4) as u64;
    (state_bytes, tail_bytes)
}

fn spec_hist_bytes(cfg: &Dory2Config, max_loops: usize) -> u64 {
    let (sb, tb) = gdp_state_pair_bytes(cfg);
    (cfg.gdp_instances(max_loops) as u64) * (SPEC_HIST_SLOTS as u64) * (sb + tb)
}

fn loop_spec_scratch_bytes(cfg: &Dory2Config, max_loops: usize) -> u64 {
    let (sb, tb) = gdp_state_pair_bytes(cfg);
    let per_visit = (SPEC_HIST_SLOTS as u64) * (sb + tb);
    let total_visits = (cfg.gdp_instances(max_loops) + cfg.gdp_instances(1)) as u64;
    total_visits * per_visit
}

/// Per-token DeltaProduct rollback buffers for one visit during speculative verification.
struct GdpHistBufs {
    state_hist: Buf,
    tail_hist: Buf,
    state_bytes: u64,
    tail_bytes: u64,
}

impl GdpHistBufs {
    fn new(gpu: &Gpu, cfg: &Dory2Config) -> Result<Self> {
        let (state_bytes, tail_bytes) = gdp_state_pair_bytes(cfg);
        let state_hist = gpu.alloc(((SPEC_HIST_SLOTS as u64) * state_bytes).max(16))?;
        let tail_hist = gpu.alloc(((SPEC_HIST_SLOTS as u64) * tail_bytes).max(16))?;
        Ok(Self { state_hist, tail_hist, state_bytes, tail_bytes })
    }

    fn restore_slot_items<'a>(&'a self, slot: usize, dst: &'a GdpStateBufs) -> [Item<'a>; 2] {
        debug_assert!(slot < SPEC_HIST_SLOTS);
        [
            Item::Copy(&self.state_hist, slot as u64 * self.state_bytes, &dst.state, 0, self.state_bytes),
            Item::Copy(&self.tail_hist, slot as u64 * self.tail_bytes, &dst.conv_tail, 0, self.tail_bytes),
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

/// Threads per threadgroup for OP 5, 10, 11.
const D2_LOCAL: u32 = 256;
const D2_COND: u32 = 1;
const D2_MIX: u32 = 2;
const D2_CLAMP: u32 = 4;
/// Row tile of OP 13 (`dory2.metal` prefill GEMM).
const MM_BM: u32 = 64;
/// Key splits of the shared decode attention.
const ATTN_SPLIT_K: u32 = 8;
/// Query rows per threadgroup of the shared prefill attention (`BR` of the shader: 32 on Metal, 16 on Vulkan).
#[cfg(target_os = "macos")]
const ATTN_PF_ROWS: u32 = 32;
#[cfg(not(target_os = "macos"))]
const ATTN_PF_ROWS: u32 = 16;

/// Push constants of OP 5, 10, 11. Matches `struct D2Push` in `dory2.metal`.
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
    SeamEntry = 10,
    SeamExit = 11,
}

fn d2_pipe(gpu: &Gpu, op: D2Op, bufs: &[&Buf]) -> Result<Pipe> {
    dory2_pipe(gpu, &format!("#define OP {}\n", op as u32), bufs, std::mem::size_of::<D2Push>() as u32, D2_LOCAL)
        .with_context(|| format!("dory2 kernel OP {op:?}"))
}

/// Push constants of OP 12 (GEMV) and OP 13 (prefill GEMM). Matches `struct MmPush` in `dory2.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MmPush {
    n: u32,
    k: u32,
    total_rows: u32,
    mode: u32,
    tab_off: u32,
    flags: u32,
    r: [u32; 5],
    tok0: u32,
}

const MM_PLAIN_F32: u32 = 0;
const MM_SCALE_OUT: u32 = 2;
const MM_ADD_TO_Y: u32 = 3;
const MM_RELU2_OUT: u32 = 4;
const MM_RESID_ADD: u32 = 5;
const MM_SPLIT3_F32: u32 = 6;

const MM_FLAG_GATED: u32 = 1;
const MM_FLAG_W_TRANSPOSED: u32 = 2;
/// Max tokens verified in a single speculative batch (`1` committed + up to `7` drafts).
const MAX_VERIFY: usize = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q8ActPush {
    total_blocks: u32,
    pad0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wfmt {
    Bf16 = 0,
    Q8_0 = 1,
    Q4_1 = 2,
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

fn alloc_f32(gpu: &Gpu, len: usize) -> Result<Buf> {
    gpu.alloc((len.max(4) * 4) as u64)
}

/// Holds `len` f32 values at `n = 1` decode, or `cap * len` f16 values in prefill.
fn alloc_dec32_pf16(gpu: &Gpu, cap: usize, len: usize) -> Result<Buf> {
    gpu.alloc((len * 4).max(cap * len * 2).max(16) as u64)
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

/// Tiled parallel transpose of a `[rows, k]` BF16 byte slice (`rows * k * 2` bytes) into `[k, rows]`.
fn transpose_bf16_bytes(src: &[u8], rows: usize, k: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * k * 2);
    let mut dst = vec![0u8; rows * k * 2];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12);
    let chunk_k = k.div_ceil(n_threads).max(32);
    std::thread::scope(|s| {
        let mut rem = dst.as_mut_slice();
        let mut k0 = 0usize;
        while k0 < k {
            let cnt = chunk_k.min(k - k0);
            let (out_slice, rest) = rem.split_at_mut(cnt * rows * 2);
            rem = rest;
            s.spawn(move || {
                const T: usize = 32;
                for rb in (0..rows).step_by(T) {
                    let r_end = (rb + T).min(rows);
                    for cb in (0..cnt).step_by(T) {
                        let c_end = (cb + T).min(cnt);
                        for r in rb..r_end {
                            let s_row = r * k;
                            for c_loc in cb..c_end {
                                let c = k0 + c_loc;
                                let si = (s_row + c) * 2;
                                let di = (c_loc * rows + r) * 2;
                                out_slice[di] = src[si];
                                out_slice[di + 1] = src[si + 1];
                            }
                        }
                    }
                }
            });
            k0 += cnt;
        }
    });
    dst
}

/// Parallel quantization of `[st_rows, st_cols]` BF16 little-endian bytes (`st_cols % 32 == 0`)
/// into `.qsc`-layout `Q8_0` or `Q4_1` `(codes, params)` without allocating an f32 matrix.
fn quantize_bf16_bytes(src: &[u8], st_rows: usize, st_cols: usize, wfmt: Wfmt) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(src.len(), st_rows * st_cols * 2);
    assert!(st_cols.is_multiple_of(32));
    let nb = st_cols / 32;
    let (code_row_b, param_row_u16) = match wfmt {
        Wfmt::Q8_0 => (st_cols, nb),
        Wfmt::Q4_1 => (st_cols / 2, nb * 2),
        Wfmt::Bf16 => unreachable!(),
    };
    let mut codes = vec![0u8; st_rows * code_row_b];
    let mut params = vec![0u16; st_rows * param_row_u16];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12);
    let chunk_r = st_rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < st_rows {
            let cnt = chunk_r.min(st_rows - r0);
            let (cc, ct) = c_rest.split_at_mut(cnt * code_row_b);
            let (pc, pt) = p_rest.split_at_mut(cnt * param_row_u16);
            c_rest = ct;
            p_rest = pt;
            let s_slice = &src[r0 * st_cols * 2..(r0 + cnt) * st_cols * 2];
            s.spawn(move || {
                let mut sb = [0.0f32; 32];
                for r in 0..cnt {
                    let sr = &s_slice[r * st_cols * 2..(r + 1) * st_cols * 2];
                    let cr = &mut cc[r * code_row_b..(r + 1) * code_row_b];
                    let pr = &mut pc[r * param_row_u16..(r + 1) * param_row_u16];
                    for b in 0..nb {
                        let blk = &sr[b * 64..(b + 1) * 64];
                        for (j, pair) in blk.as_chunks::<2>().0.iter().enumerate() {
                            sb[j] = f32::from_bits((u16::from_le_bytes(*pair) as u32) << 16);
                        }
                        if wfmt == Wfmt::Q8_0 {
                            let mut amax = 0.0f32;
                            for &v in &sb {
                                amax = amax.max(v.abs());
                            }
                            let d_h = half::f16::from_f32(amax * (1.0 / 127.0));
                            pr[b] = d_h.to_bits();
                            let d = d_h.to_f32();
                            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let cb = &mut cr[b * 32..(b + 1) * 32];
                            for j in 0..32 {
                                cb[j] = (sb[j] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        } else {
                            let mut vmin = f32::INFINITY;
                            let mut vmax = f32::NEG_INFINITY;
                            for &v in &sb {
                                vmin = vmin.min(v);
                                vmax = vmax.max(v);
                            }
                            let d_h = half::f16::from_f32((vmax - vmin) * (1.0 / 15.0));
                            let m_h = half::f16::from_f32(vmin);
                            pr[b * 2] = d_h.to_bits();
                            pr[b * 2 + 1] = m_h.to_bits();
                            let d = d_h.to_f32();
                            let m = m_h.to_f32();
                            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let cb = &mut cr[b * 16..(b + 1) * 16];
                            for j in 0..16 {
                                let q0 = ((sb[j] - m) * inv_d).round().clamp(0.0, 15.0) as u8;
                                let q1 = ((sb[j + 16] - m) * inv_d).round().clamp(0.0, 15.0) as u8;
                                cb[j] = q0 | (q1 << 4);
                            }
                        }
                    }
                }
            });
            r0 += cnt;
        }
    });
    let param_bytes = bytemuck::cast_slice::<u16, u8>(&params).to_vec();
    (codes, param_bytes)
}

/// A weight matrix `rows × k` (stored `[rows, k]` or transposed `[k, rows]`), in `BF16`, `Q8_0` or `Q4_1`.
struct MatW {
    codes: Buf,
    params: Option<Buf>,
    rows: u32,
    k: u32,
    wfmt: Wfmt,
    transposed: bool,
}

impl MatW {
    fn upload(gpu: &Gpu, sc: &Sidecar, name: &str, k: usize, rows: usize, wfmt: Wfmt, transposed: bool) -> Result<Self> {
        ensure!(k.is_multiple_of(8) && rows.is_multiple_of(8), "tensor {name} ({rows}x{k}) must be 8-aligned");
        let st_cols = if transposed { rows } else { k };
        if wfmt != Wfmt::Bf16 {
            ensure!(st_cols.is_multiple_of(32), "quantized tensor {name} stored width {st_cols} must be a multiple of 32");
        }
        let e = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
        ensure!(
            e.dims == [k as u64, rows as u64],
            "tensor {name} has dims {:?}, expected [{k}, {rows}]",
            e.dims
        );

        let upload_bytes = |bytes: &[u8]| -> Result<Buf> {
            let len = bytes.len().max(16).next_multiple_of(4);
            let b = gpu.alloc(len as u64)?;
            if !bytes.is_empty() {
                gpu.write_buf(&b, bytes)?;
            }
            Ok(b)
        };

        // Direct zero-copy sidecar import when format and orientation already match.
        match (e.canonical, wfmt, transposed) {
            (Canonical::Bf16, Wfmt::Bf16, false) => {
                let codes = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
                sc.advise_dontneed(e);
                return Ok(Self { codes, params: None, rows: rows as u32, k: k as u32, wfmt, transposed });
            }
            (Canonical::Q8, Wfmt::Q8_0, false) | (Canonical::Q4_1, Wfmt::Q4_1, false) => {
                let codes = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
                let params = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
                sc.advise_dontneed(e);
                return Ok(Self { codes, params: Some(params), rows: rows as u32, k: k as u32, wfmt, transposed });
            }
            (Canonical::Q8, _, false) if wfmt == Wfmt::Bf16 => {
                let codes = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
                let params = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
                sc.advise_dontneed(e);
                return Ok(Self { codes, params: Some(params), rows: rows as u32, k: k as u32, wfmt: Wfmt::Q8_0, transposed: false });
            }
            (Canonical::Q4_1, _, false) if wfmt == Wfmt::Bf16 => {
                let codes = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
                let params = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
                sc.advise_dontneed(e);
                return Ok(Self { codes, params: Some(params), rows: rows as u32, k: k as u32, wfmt: Wfmt::Q4_1, transposed: false });
            }
            _ => {}
        }

        ensure!(
            e.canonical == Canonical::Bf16,
            "tensor {name} is {:?} in the sidecar; the Dory 2 engine reads BF16, Q8_0 or Q4_1 weights",
            e.canonical
        );
        let raw = sc.codes(e);
        let out = if wfmt == Wfmt::Bf16 {
            debug_assert!(transposed);
            let tr = transpose_bf16_bytes(raw, rows, k);
            let codes = upload_bytes(&tr)?;
            Self { codes, params: None, rows: rows as u32, k: k as u32, wfmt, transposed: true }
        } else if transposed {
            let tr = transpose_bf16_bytes(raw, rows, k);
            let (c_bytes, p_bytes) = quantize_bf16_bytes(&tr, k, rows, wfmt);
            drop(tr);
            let codes = upload_bytes(&c_bytes)?;
            let params = upload_bytes(&p_bytes)?;
            Self { codes, params: Some(params), rows: rows as u32, k: k as u32, wfmt, transposed: true }
        } else {
            let (c_bytes, p_bytes) = quantize_bf16_bytes(raw, rows, k, wfmt);
            let codes = upload_bytes(&c_bytes)?;
            let params = upload_bytes(&p_bytes)?;
            Self { codes, params: Some(params), rows: rows as u32, k: k as u32, wfmt, transposed: false }
        };
        sc.advise_dontneed(e);
        Ok(out)
    }
}

/// Fused 1..=6 weight matrices sharing input `x`, bound for `M = 1` decode
/// (OP 12 dense or OP 15 ReLU²-sparse when `transposed`) and `M > 1` prefill /
/// speculative verify (OP 13, or OP 16+17 W8A8 on M5 NAX), across `BF16`, `Q8_0` and `Q4_1`.
struct Proj {
    _weights: Vec<MatW>,
    k: u32,
    total_rows: u32,
    r: [u32; 5],
    mode: u32,
    transposed: bool,
    gemv: Pipe,
    gemv_gx: u32,
    q8_act: Option<Pipe>,
    mm8: Option<Pipe>,
    mm16: Option<Pipe>,
    mm32: Option<Pipe>,
    mm64: Option<Pipe>,
    mm128: Option<Pipe>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmScope {
    None,
    Verify8Only,
    All,
}

impl Proj {
    #[allow(clippy::too_many_arguments)]
    fn build(
        gpu: &Gpu,
        weights: Vec<MatW>,
        x_dec: &Buf,
        x_pf: &Buf,
        w8a8_bufs: Option<(&Buf, &Buf)>,
        tab: &Buf,
        outs: [&Buf; 3],
        sparse_nz: Option<(&Buf, &Buf, &Buf)>,
        dummy: &Buf,
        mode: u32,
        mm_scope: MmScope,
        disable_mpp: bool,
    ) -> Result<Self> {
        ensure!((1..=6).contains(&weights.len()), "Proj expects 1..=6 matrices");
        let k = weights[0].k;
        let wfmt = weights[0].wfmt;
        let transposed = weights[0].transposed;
        if transposed {
            ensure!(weights.len() == 1 && mode == MM_RESID_ADD, "transposed Proj supports single-matrix MM_RESID_ADD");
        }
        let mut r = [0u32; 5];
        let mut cum = 0u32;
        for (i, w) in weights.iter().enumerate() {
            ensure!(w.k == k && w.wfmt == wfmt && w.transposed == transposed, "mismatched matrix in fused Proj");
            cum += w.rows;
            if i < 5 {
                r[i] = cum;
            }
        }
        for slot in &mut r[weights.len().min(5)..] {
            *slot = cum;
        }
        let w_bufs: [&Buf; 6] = std::array::from_fn(|i| weights.get(i).map_or(dummy, |w| &w.codes));
        let p_bufs: [&Buf; 6] = std::array::from_fn(|i| weights.get(i).and_then(|w| w.params.as_ref()).unwrap_or(dummy));
        let push_sz = std::mem::size_of::<MmPush>() as u32;
        let wf = wfmt as u32;
        let mpp_hdr = if disable_mpp { "#define DISABLE_D2_MPP 1\n" } else { "" };

        let (gemv, gemv_gx) = if transposed {
            let (nz_idx, nz_val, nz_cnt) = sparse_nz.expect("transposed Proj requires sparse_nz buffers");
            let src = format!("{mpp_hdr}#define OP 15\n#define WFMT {wf}u\n");
            let binds = [w_bufs[0], p_bufs[0], nz_idx, nz_val, nz_cnt, tab, outs[0]];
            let pipe = dory2_pipe(gpu, &src, &binds, push_sz, 256)?;
            (pipe, cum.div_ceil(64).max(1))
        } else {
            let (gemv_nr, gemv_local) = if cum <= 512 { (1u32, 128u32) } else { (2u32, 256u32) };
            let gemv_src = format!("{mpp_hdr}#define OP 12\n#define WFMT {wf}u\n#define GEMV_NR {gemv_nr}u\n");
            let dec_binds = [
                w_bufs[0], w_bufs[1], w_bufs[2], w_bufs[3], w_bufs[4], w_bufs[5],
                p_bufs[0], p_bufs[1], p_bufs[2], p_bufs[3], p_bufs[4], p_bufs[5],
                x_dec, tab, outs[0], outs[1], outs[2],
            ];
            let pipe = dory2_pipe(gpu, &gemv_src, &dec_binds, push_sz, gemv_local)?;
            let rows_per_wg = (gemv_local / 32) * gemv_nr;
            (pipe, cum.div_ceil(rows_per_wg).max(1))
        };

        let use_w8a8 = !disable_mpp && !transposed && wfmt == Wfmt::Q8_0 && w8a8_bufs.is_some() && mm_scope != MmScope::None;
        let q8_act = if let (true, Some((xq8, xsc))) = (use_w8a8, w8a8_bufs) {
            let qsrc = format!("{mpp_hdr}#define OP 16\n{MSL}");
            Some(dory2_native_pipe(gpu, &qsrc, &[x_pf, xq8, xsc], std::mem::size_of::<Q8ActPush>() as u32, 256)?)
        } else {
            None
        };

        let mk_mm = |bn: u32| -> Result<Pipe> {
            if let (true, Some((xq8, xsc))) = (use_w8a8, w8a8_bufs) {
                let binds = [
                    w_bufs[0], w_bufs[1], w_bufs[2], w_bufs[3], w_bufs[4], w_bufs[5],
                    p_bufs[0], p_bufs[1], p_bufs[2], p_bufs[3], p_bufs[4], p_bufs[5],
                    xq8, xsc, tab, outs[0], outs[1], outs[2],
                ];
                let src = format!("{mpp_hdr}#define OP 17\n#define WFMT 1u\n#define SPEC_BN {bn}u\n{MSL}");
                dory2_native_pipe(gpu, &src, &binds, push_sz, 128)
            } else {
                let pf_binds = [
                    w_bufs[0], w_bufs[1], w_bufs[2], w_bufs[3], w_bufs[4], w_bufs[5],
                    p_bufs[0], p_bufs[1], p_bufs[2], p_bufs[3], p_bufs[4], p_bufs[5],
                    x_pf, tab, outs[0], outs[1], outs[2],
                ];
                let wt = u32::from(transposed);
                let s1 = u32::from(weights.len() == 1);
                let src = format!("{mpp_hdr}#define OP 13\n#define WFMT {wf}u\n#define W_TRANS {wt}u\n#define SPEC_BN {bn}u\n#define SINGLE_MAT {s1}u\n");
                dory2_pipe(gpu, &src, &pf_binds, push_sz, 128)
            }
        };

        // Only RDNA's 16x16x16 F16 tile runs the `DORY2_WMMA` GEMM; Intel's 8x16x16 XMX tile would
        // compute garbage with it, so Xe2/Xe3 keeps the scalar tiled GEMM (see `use_dory2_wmma`).
        let use_mm128 = coopmat_gemm_selected(gpu)
            && std::env::var("DORY2_NO_WMMA").ok().as_deref() != Some("1")
            && mm_scope == MmScope::All;
        let (mm8, mm16, mm32, mm64, mm128) = match mm_scope {
            MmScope::None => (None, None, None, None, None),
            MmScope::Verify8Only => (Some(mk_mm(8)?), None, None, None, None),
            MmScope::All => (
                Some(mk_mm(8)?),
                Some(mk_mm(16)?),
                Some(mk_mm(32)?),
                Some(mk_mm(64)?),
                if use_mm128 { Some(mk_mm(128)?) } else { None },
            ),
        };
        Ok(Self { _weights: weights, k, total_rows: cum, r, mode, transposed, gemv, gemv_gx, q8_act, mm8, mm16, mm32, mm64, mm128 })
    }
}

/// Per-batch scratch, sized for `cap` tokens. Token-major.
struct Scratch {
    /// The residual stream every layer visit updates in place (f32).
    x: Buf,
    h_in: Buf,
    /// Loop state `s` (f32).
    s: Buf,
    /// Normalised (and conditioned) layer input: f32 in decode / prefill adapter add, f16 in `y16` for prefill GEMMs.
    y: Buf,
    y16: Buf,
    /// `x_loop`, the state-update input (f32 in decode, clamped f16 in prefill).
    xl: Buf,
    su: Buf,
    /// Scaled adapter down-projection (f32 in decode, clamped f16 in prefill).
    ad: Buf,
    /// `relu²(ffn_up)` activation (f32 in decode, clamped f16 in prefill).
    hbuf: Buf,
    /// Compact active `(index, value, count)` of `hbuf` for `M = 1` column-sparse `ffn_down`.
    nz_idx: Buf,
    nz_val: Buf,
    nz_cnt: Buf,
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
    /// Fused 6-way DeltaProduct projection `[v | k | q | z | a | b]`, f32.
    gproj: Buf,
    conv: Buf,
    decay: Buf,
    beta: Buf,
    o: Buf,
    /// DeltaProduct `gate_norm` output (f32 in decode, clamped f16 in prefill).
    pre: Buf,
    /// Per-batch `int8_t` activation buffer + block-32 scales for M5 NAX W8A8 prefill.
    xq8: Buf,
    xsc: Buf,
    hn: Buf,
    hn16: Buf,
    logits: Buf,
}

impl Scratch {
    fn new(gpu: &Gpu, c: &Dory2Config, cap: usize, alloc_w8a8: bool) -> Result<Self> {
        let (d, m) = (c.n_embd, c.gdp_householder);
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let hv = c.gdp_val_heads;
        let vd = hv * c.gdp_val_dim;
        let max_k = d.max(c.adapter_rank).max(c.n_ff).max(qd).max(vd);
        let n_head_max = cap.min(MAX_VERIFY).max(1);
        // Pad f16 activation inputs to a multiple of MAX_VERIFY so BN=8 MPP verify
        // dispatches stay on the full static-width path without reading past the buffer.
        let mm_cap = cap.next_multiple_of(MAX_VERIFY);
        let head_cap = if cap >= 2 { n_head_max.next_multiple_of(MAX_VERIFY) } else { 1 };
        let f = |len: usize| alloc_f32(gpu, cap * len);
        let fh_mm = |len: usize| alloc_dec32_pf16(gpu, mm_cap, len);
        Ok(Self {
            x: f(d)?,
            h_in: f(d)?,
            s: f(d)?,
            y: f(d)?,
            y16: gpu.alloc((mm_cap * d * 2).max(16) as u64)?,
            xl: fh_mm(d)?,
            su: f(d)?,
            ad: fh_mm(c.adapter_rank)?,
            hbuf: fh_mm(c.n_ff)?,
            nz_idx: alloc_f32(gpu, c.n_ff)?,
            nz_val: alloc_f32(gpu, c.n_ff)?,
            nz_cnt: alloc_f32(gpu, 4)?,
            q: f(qd)?,
            k: f(kvd)?,
            v: f(kvd)?,
            att16: gpu.alloc((mm_cap * qd * 2).max(16) as u64)?,
            att32: alloc_f32(gpu, qd)?,
            part_o: alloc_f32(gpu, ATTN_SPLIT_K as usize * qd)?,
            part_ml: alloc_f32(gpu, ATTN_SPLIT_K as usize * c.n_head * 2)?,
            segs: alloc_f32(gpu, D2_MAX_SEGS * 8)?,
            frame: alloc_f32(gpu, 4)?,
            gproj: f(gdp_proj_stride(c))?,
            conv: f(c.conv_dim())?,
            decay: f(hv)?,
            beta: f(m * hv)?,
            o: f(vd)?,
            pre: fh_mm(vd)?,
            xq8: gpu.alloc(if alloc_w8a8 { (mm_cap * max_k).max(16) as u64 } else { 16 })?,
            xsc: alloc_f32(gpu, if alloc_w8a8 { mm_cap * (max_k / 32).max(1) } else { 4 })?,
            hn: alloc_f32(gpu, d)?,
            hn16: gpu.alloc((head_cap * d * 2).max(16) as u64)?,
            // Read back to the CPU on every step: use HOST_CACHED memory on UMA APUs (RADV WC reads are ~0.25 GB/s).
            logits: gpu.alloc_readback((n_head_max * c.n_vocab * 4).max(16) as u64)?,
        })
    }
}

struct GdpG {
    proj: Proj,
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
    Attn { qkv: Proj, o: Proj },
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
    D(&'a Pipe, Vec<u8>, u32, u32, u32, bool),
    Gdp(&'a Dory2Op),
    Copy(&'a Buf, &'a Buf, u64),
}

/// Commands per GPU submission for multi-token batches on Vulkan (Metal submits the whole batch).
/// Each submission is a sync point, so splitting between commands (which never rely on `bar == false`
/// across a split: the remainder tiles that use it write disjoint token ranges) only costs the submit.
/// One 512-token batch runs ~3 s as a single job, past the amdgpu `lockup_timeout` default of
/// 2000 ms that resets the GPU.
const BATCH_SUBMIT_ITEMS: usize = 128;

/// One submission for the whole batch. `DORY2_DEBUG_STEP=1` submits the commands one at a time and
/// logs each, so a GPU fault names the kernel that caused it.
fn run_batch(gpu: &Gpu, items: &[Item], n: usize) -> Result<f64> {
    let step = std::env::var("DORY2_DEBUG_STEP").ok().as_deref() == Some("1");
    // `DORY2_SUBMIT_ITEMS=<n>` overrides the chunk size (`0`: one submission) for A/B timing.
    let per_submit = if step {
        1
    } else if cfg!(target_os = "macos") || n <= MAX_VERIFY {
        items.len().max(1)
    } else {
        match std::env::var("DORY2_SUBMIT_ITEMS").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => items.len().max(1),
            Some(v) => v.max(1),
            None => BATCH_SUBMIT_ITEMS,
        }
    };
    let mut secs = 0.0;
    for (i, chunk) in items.chunks(per_submit.max(1)).enumerate() {
        if step {
            let what = match &chunk[0] {
                Item::Dispatch3(_, _, gx, gy, gz, _) => format!("dispatch {gx}x{gy}x{gz}"),
                Item::Copy(_, _, _, _, n) => format!("copy {n} B"),
                _ => "other".into(),
            };
            eprintln!("dory2 batch item {i}/{}: {what}", items.len());
        }
        secs += gpu.run_items(chunk, 1)?;
    }
    Ok(secs)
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
    quant: Dory2Quant,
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
    p_entry: Pipe,
    p_exit: Pipe,
    p_head_norm: Pipe,
    p_kvw: Pipe,
    p_attn_pf: Pipe,
    p_attn_d0: Pipe,
    p_attn_d1: Pipe,
    p_compact_nz: Pipe,
    w8a8_active: bool,
    /// Pre-recorded `M = 1` decode command buffer for the current `loops`.
    decode_cmd: Option<RecordedCmd>,
    /// Pre-recorded `M = 1` decode command buffer without head norm / logits projection.
    decode_no_head_cmd: Option<RecordedCmd>,
    /// Lazy snapshot buffers for multi-token speculative batch rollback (`BurstEdit` fallback).
    spec_snap: Vec<GdpStateBufs>,
    /// Lazy per-token GDP history snapshots and bound `SNAP_HIST` pipelines.
    spec_hist: Vec<GdpHistBufs>,
    visit_gdp_snap: Vec<Option<VisitGdp>>,
    /// Optional 1-loop Q4_1 self-speculative drafter.
    loop_draft: Option<LoopDrafter>,
    spec_gov: SpecGovernor,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

struct LoopDrafter {
    engine: Box<Dory2Gpu>,
    snaps: Vec<Vec<GdpStateBufs>>,
    logits_buf: Vec<f32>,
    /// Unbiased geometric-round EWMA of accepted vs verified (`min(accepted + 1, proposed)`) tokens.
    acc_ewma: f32,
    chk_ewma: f32,
    pause_steps: usize,
}

type DraftItem = (u32, Option<(Vec<u32>, Vec<f32>)>);

impl LoopDrafter {
    fn new(engine: Box<Dory2Gpu>) -> Self {
        let n_vocab = engine.cfg.n_vocab;
        Self {
            engine,
            snaps: Vec::with_capacity(SPEC_HIST_SLOTS),
            logits_buf: vec![0.0; n_vocab],
            acc_ewma: 9.0,
            chk_ewma: 10.0,
            pause_steps: 0,
        }
    }

    fn reset_controller(&mut self) {
        self.acc_ewma = 9.0;
        self.chk_ewma = 10.0;
        self.pause_steps = 0;
    }

    fn choose_k(&mut self, loops: usize, room: usize) -> Option<usize> {
        if room == 0 {
            return None;
        }
        if self.pause_steps > 0 {
            self.pause_steps -= 1;
            if self.pause_steps == 0 {
                // Re-probe after pausing so acceptance recovery doesn't stall permanently.
                self.chk_ewma = 6.0;
                self.acc_ewma = match loops {
                    2 => 5.1,
                    3 => 4.6,
                    _ => 4.4,
                };
            }
            return None;
        }
        let p = self.acc_ewma / self.chk_ewma.max(1e-3);
        let k = if loops >= 4 {
            if p >= 0.78 {
                7
            } else if p >= 0.68 {
                4
            } else {
                self.pause_steps = 6;
                return None;
            }
        } else if loops == 3 {
            if p >= 0.82 {
                7
            } else if p >= 0.74 {
                4
            } else {
                self.pause_steps = 6;
                return None;
            }
        } else if p >= 0.84 {
            7
        } else {
            self.pause_steps = 6;
            return None;
        };
        Some(k.min(room))
    }

    fn record_round(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let checked = (accepted + 1).min(proposed) as f32;
        self.acc_ewma = 0.85 * self.acc_ewma + accepted as f32;
        self.chk_ewma = 0.85 * self.chk_ewma + checked;
    }

    fn sync_to_history(&mut self, gpu: &Gpu, target_history: &[u32], hints: &PromptHints) -> Result<()> {
        if self.engine.history == target_history {
            return Ok(());
        }
        if target_history.len() == self.engine.history.len() + 1 && target_history.starts_with(&self.engine.history) {
            return self.engine.step_no_logits(gpu, *target_history.last().unwrap());
        }
        let anchored = self.engine.history.is_empty();
        self.engine.set_prompt_hints(hints.clone());
        let start = self.engine.begin(gpu, target_history, true)?;
        if start < target_history.len() {
            self.engine.prefill_from(gpu, target_history, start, anchored, false)?;
        }
        Ok(())
    }

    fn snapshot_slot(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        debug_assert!(slot < SPEC_HIST_SLOTS);
        while self.snaps.len() <= slot {
            self.snaps.push(Vec::new());
        }
        let visits = self.engine.cfg.gdp_instances(self.engine.loops);
        while self.snaps[slot].len() < visits {
            self.snaps[slot].push(GdpStateBufs::new(gpu, &self.engine.cfg)?);
        }
        let items: Vec<Item> = self.engine.gdp_states[..visits]
            .iter()
            .zip(&self.snaps[slot][..visits])
            .flat_map(|(live, snap)| live.copy_items(snap))
            .collect();
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn draft_k(
        &mut self,
        gpu: &Gpu,
        cur_tok: u32,
        k: usize,
        mut sample: Option<(&SampleCfg, &mut Rng)>,
    ) -> Result<Vec<DraftItem>> {
        let mut out = Vec::with_capacity(k);
        let mut input = cur_tok;
        for i in 0..k {
            self.engine.step_into(gpu, input, &mut self.logits_buf)?;
            let item = match sample.as_mut() {
                Some((cfg, rng)) if cfg.temp > 0.0 => {
                    let (q_ids, q_probs) = target_distribution(&self.logits_buf, cfg);
                    let dtok = if q_ids.is_empty() { 0 } else { draw_from_probs(&q_ids, &q_probs, *rng) };
                    (dtok, Some((q_ids, q_probs)))
                }
                _ => (argmax(&self.logits_buf), None),
            };
            let dtok = item.0;
            out.push(item);
            if STOP_IDS.contains(&dtok) || i + 1 == k {
                break;
            }
            // Save post-`batch[..=i]` state before advancing the drafter with `dtok`.
            self.snapshot_slot(gpu, i)?;
            input = dtok;
        }
        Ok(out)
    }

    fn rollback_to_prefix(&mut self, gpu: &Gpu, target_history: &[u32], step_idx: usize, actual_k: usize) -> Result<()> {
        debug_assert!(step_idx < actual_k);
        if step_idx + 1 == actual_k {
            debug_assert_eq!(self.engine.history, target_history);
            return Ok(());
        }
        let visits = self.engine.cfg.gdp_instances(self.engine.loops);
        let items: Vec<Item> = self.snaps[step_idx][..visits]
            .iter()
            .zip(&self.engine.gdp_states[..visits])
            .flat_map(|(snap, live)| snap.copy_items(live))
            .collect();
        self.engine.history.clear();
        gpu.run_items(&items, 1)?;
        self.engine.history.extend_from_slice(target_history);
        Ok(())
    }
}

impl Dory2Gpu {
    pub fn new(gpu: &Gpu, g: &Gguf, qsc: &Sidecar, opts: Dory2Opts) -> Result<Self> {
        Self::new_with_quant(gpu, g, qsc, opts, Dory2Quant::Bf16)
    }

    pub fn new_with_quant(gpu: &Gpu, g: &Gguf, qsc: &Sidecar, opts: Dory2Opts, quant: Dory2Quant) -> Result<Self> {
        Self::new_with_quant_and_spec(gpu, g, qsc, opts, quant, true)
    }

    pub fn new_with_quant_and_spec(
        gpu: &Gpu,
        g: &Gguf,
        qsc: &Sidecar,
        opts: Dory2Opts,
        quant: Dory2Quant,
        allow_loop_spec: bool,
    ) -> Result<Self> {
        let disable_mpp = cfg!(not(target_os = "macos"))
            || std::env::var("LUNATIC_ENABLE_NAX").ok().as_deref() == Some("0");
        let w8a8_override = match std::env::var("LUNATIC_DORY_W8A8").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        };
        Self::new_with_flags_inner(gpu, g, qsc, opts, quant, w8a8_override, disable_mpp, allow_loop_spec)
    }

    #[doc(hidden)]
    pub fn new_with_flags(
        gpu: &Gpu,
        g: &Gguf,
        qsc: &Sidecar,
        opts: Dory2Opts,
        quant: Dory2Quant,
        w8a8_override: Option<bool>,
        disable_mpp: bool,
    ) -> Result<Self> {
        Self::new_with_flags_inner(gpu, g, qsc, opts, quant, w8a8_override, disable_mpp, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_flags_inner(
        gpu: &Gpu,
        g: &Gguf,
        qsc: &Sidecar,
        opts: Dory2Opts,
        quant: Dory2Quant,
        w8a8_override: Option<bool>,
        disable_mpp: bool,
        allow_loop_spec: bool,
    ) -> Result<Self> {
        if opts.kv_mode == Dory2KvMode::LastLoop {
            bail!(DORY2_LAST_LOOP_UNSUPPORTED);
        }
        ensure!(quant != Dory2Quant::Native, "Dory 2 --quant native is only supported by the CUDA engine");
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
        #[cfg(target_os = "macos")]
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

        let use_w8a8 = !disable_mpp
            && quant != Dory2Quant::Bf16
            && w8a8_override.unwrap_or_else(|| gpu.has_nax());

        let dummy = gpu.alloc(16)?;
        let sc = Scratch::new(gpu, c, cap, use_w8a8)?;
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

        let trunk_wf = match quant {
            Dory2Quant::Bf16 | Dory2Quant::Native => Wfmt::Bf16,
            Dory2Quant::Q8_0 => Wfmt::Q8_0,
            Dory2Quant::Q4_1 => Wfmt::Q4_1,
        };
        // Keep small adapters, `state_update` and `output.weight` in Q8_0 under `--quant q4_1`.
        let fine_wf = match quant {
            Dory2Quant::Bf16 | Dory2Quant::Native => Wfmt::Bf16,
            Dory2Quant::Q8_0 | Dory2Quant::Q4_1 => Wfmt::Q8_0,
        };
        let n_mlp = c.layers.iter().filter(|&&k| k == Dory2LayerKind::Mlp).count();
        let down_bf16_bytes = (n_mlp * d * c.n_ff * 2) as u64;
        let sparse_mlp = d.is_multiple_of(32)
            && (quant != Dory2Quant::Bf16
                || dory2_memory_bytes(c, opts.ctx, opts.max_loops) + down_bf16_bytes <= gpu.device_local_heap_bytes());

        let mat = |name: &str, k: usize, rows: usize, wf: Wfmt, tr: bool| MatW::upload(gpu, qsc, name, k, rows, wf, tr);
        let vec_f32 = |name: &str, len: usize| -> Result<Buf> { upload_f32(gpu, &tensor_f32(g, name, &[len])?) };
        let nz_binds = Some((&sc.nz_idx, &sc.nz_val, &sc.nz_cnt));
        let w8a8_binds = use_w8a8.then_some((&sc.xq8, &sc.xsc));
        let mut layers = Vec::with_capacity(c.layers.len());
        for (p, &kind) in c.layers.iter().enumerate() {
            let pfx = |s: &str| format!("blk.{p}.{s}");
            let norm = vec_f32(&pfx("attn_norm.weight"), d)?;
            let p_norm = d2_pipe(gpu, D2Op::RmsNorm, &[&sc.x, &norm, &tab, &sc.y, &sc.y16])?;
            let adapter = if p >= c.n_input {
                Some((
                    Proj::build(
                        gpu,
                        vec![mat(&pfx("loop_adapter_down.weight"), d, r, fine_wf, false)?],
                        &sc.y,
                        &sc.y16,
                        w8a8_binds,
                        &tab,
                        [&sc.ad, &dummy, &dummy],
                        None,
                        &dummy,
                        MM_SCALE_OUT,
                        MmScope::All,
                        disable_mpp,
                    )?,
                    Proj::build(
                        gpu,
                        vec![mat(&pfx("loop_adapter_up.weight"), r, d, fine_wf, false)?],
                        &sc.ad,
                        &sc.ad,
                        w8a8_binds,
                        &tab,
                        [&sc.y, &sc.y16, &dummy],
                        None,
                        &dummy,
                        MM_ADD_TO_Y,
                        MmScope::All,
                        disable_mpp,
                    )?,
                ))
            } else {
                None
            };
            let mixer = match kind {
                Dory2LayerKind::Mlp => MixerG::Mlp {
                    up: Proj::build(
                        gpu,
                        vec![mat(&pfx("ffn_up.weight"), d, c.n_ff, trunk_wf, false)?],
                        &sc.y,
                        &sc.y16,
                        w8a8_binds,
                        &tab,
                        [&sc.hbuf, &dummy, &dummy],
                        None,
                        &dummy,
                        MM_RELU2_OUT,
                        MmScope::All,
                        disable_mpp,
                    )?,
                    down: Proj::build(
                        gpu,
                        vec![mat(&pfx("ffn_down.weight"), c.n_ff, d, trunk_wf, sparse_mlp)?],
                        &sc.hbuf,
                        &sc.hbuf,
                        w8a8_binds,
                        &tab,
                        [&sc.x, &dummy, &dummy],
                        if sparse_mlp { nz_binds } else { None },
                        &dummy,
                        MM_RESID_ADD,
                        MmScope::All,
                        disable_mpp,
                    )?,
                },
                Dory2LayerKind::Attn => MixerG::Attn {
                    qkv: Proj::build(
                        gpu,
                        vec![
                            mat(&pfx("attn_q.weight"), d, qd, trunk_wf, false)?,
                            mat(&pfx("attn_k.weight"), d, kvd, trunk_wf, false)?,
                            mat(&pfx("attn_v.weight"), d, kvd, trunk_wf, false)?,
                        ],
                        &sc.y,
                        &sc.y16,
                        w8a8_binds,
                        &tab,
                        [&sc.q, &sc.k, &sc.v],
                        None,
                        &dummy,
                        MM_SPLIT3_F32,
                        MmScope::All,
                        disable_mpp,
                    )?,
                    o: Proj::build(
                        gpu,
                        vec![mat(&pfx("attn_output.weight"), qd, d, trunk_wf, false)?],
                        &sc.att32,
                        &sc.att16,
                        w8a8_binds,
                        &tab,
                        [&sc.x, &dummy, &dummy],
                        None,
                        &dummy,
                        MM_RESID_ADD,
                        MmScope::All,
                        disable_mpp,
                    )?,
                },
                Dory2LayerKind::Gdp => {
                    let dims = gdp_dims(c);
                    let mw = |i: usize| -> Result<MatW> {
                        let (sfx, dm) = &dims[i];
                        mat(&pfx(sfx), dm[0], dm[1], trunk_wf, false)
                    };
                    let v = |i: usize| -> Result<Buf> {
                        let (sfx, dm) = &dims[i];
                        upload_f32(gpu, &tensor_f32(g, &pfx(sfx), dm)?)
                    };
                    // Order `[v | k | q | z | a | b]` so the leading `conv_dim` columns match `ssm_conv1d.weight`.
                    let proj = Proj::build(
                        gpu,
                        vec![mw(2)?, mw(1)?, mw(0)?, mw(3)?, mw(4)?, mw(5)?],
                        &sc.y,
                        &sc.y16,
                        w8a8_binds,
                        &tab,
                        [&sc.gproj, &dummy, &dummy],
                        None,
                        &dummy,
                        MM_PLAIN_F32,
                        MmScope::All,
                        disable_mpp,
                    )?;
                    let (ssm_a, dt_bias, conv_w, gnorm) = (v(6)?, v(7)?, v(8)?, v(9)?);
                    let (_, out_dm) = &dims[10];
                    let out = Proj::build(
                        gpu,
                        vec![mat(&pfx(dims[10].0), out_dm[0], out_dm[1], trunk_wf, false)?],
                        &sc.pre,
                        &sc.pre,
                        w8a8_binds,
                        &tab,
                        [&sc.x, &dummy, &dummy],
                        None,
                        &dummy,
                        MM_RESID_ADD,
                        MmScope::All,
                        disable_mpp,
                    )?;
                    let prep = kernels.prep(gpu, &sc.conv, &sc.gproj, &ssm_a, &dt_bias, &sc.decay, &sc.beta)?;
                    let gate_norm = kernels.gate_norm(gpu, &sc.o, &sc.gproj, &gnorm, &sc.pre)?;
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
        let state_update = Proj::build(
            gpu,
            vec![mat("state_update.weight", d, d, fine_wf, false)?],
            &sc.xl,
            &sc.xl,
            w8a8_binds,
            &tab,
            [&sc.su, &dummy, &dummy],
            None,
            &dummy,
            MM_PLAIN_F32,
            MmScope::All,
            disable_mpp,
        )?;
        let head_mm = if cap >= 2 { MmScope::Verify8Only } else { MmScope::None };
        let head = Proj::build(
            gpu,
            vec![mat("output.weight", d, c.n_vocab, fine_wf, false)?],
            &sc.hn,
            &sc.hn16,
            w8a8_binds,
            &tab,
            [&sc.logits, &dummy, &dummy],
            None,
            &dummy,
            MM_PLAIN_F32,
            head_mm,
            disable_mpp,
        )?;

        let p_entry = d2_pipe(gpu, D2Op::SeamEntry, &[&sc.s, &sc.h_in, &entry_norm, &tab, &sc.x, &sc.xl])?;
        let p_exit = d2_pipe(gpu, D2Op::SeamExit, &[&sc.s, &sc.x, &sc.su, &su_bias, &alpha, &tab])?;
        let p_head_norm = d2_pipe(gpu, D2Op::RmsNorm, &[&sc.x, &output_norm, &tab, &sc.hn, &sc.hn16])?;
        let p_kvw = pipe_nh_op(gpu, NH_OP_KV_WRITE, [&sc.k, &sc.v, &kv_pool, &sc.frame, &dummy, &dummy, &dummy, &dummy])?;
        let hd = c.head_dim as u32;
        let p_attn_pf = pipe_nh_attn(gpu, hd, 2, [&sc.q, &kv_pool, &sc.att16, &sc.segs, &dummy])?;
        let p_attn_d0 = pipe_nh_attn(gpu, hd, 0, [&sc.q, &kv_pool, &sc.part_o, &sc.part_ml, &sc.frame])?;
        let p_attn_d1 = pipe_nh_attn(gpu, hd, 1, [&sc.part_o, &sc.part_ml, &sc.att32, &dummy, &dummy])?;
        let p_compact_nz = dory2_pipe(
            gpu,
            "#define OP 14\n",
            &[&sc.hbuf, &sc.nz_idx, &sc.nz_val, &sc.nz_cnt],
            4,
            256,
        )?;

        let mut e = Self {
            schedule: Vec::new(),
            cfg,
            opts,
            quant,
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
            p_entry,
            p_exit,
            p_head_norm,
            p_kvw,
            p_attn_pf,
            p_attn_d0,
            p_attn_d1,
            p_compact_nz,
            w8a8_active: use_w8a8,
            decode_cmd: None,
            decode_no_head_cmd: None,
            spec_snap: Vec::new(),
            spec_hist: Vec::new(),
            visit_gdp_snap: Vec::new(),
            loop_draft: None,
            spec_gov: SpecGovernor::new(),
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), d2_kv_snapshot_ident(&g.path))),
        };
        (e.schedule, e.visit_gdp) = e.bind_schedule(gpu, e.loops)?;
        e.decode_cmd = Some(e.record_decode(gpu, true)?);
        e.decode_no_head_cmd = Some(e.record_decode(gpu, false)?);
        e.reset_state(gpu)?;
        {
            let auto_loop_spec = allow_loop_spec
                && std::env::var("LUNATIC_DORY_NO_LOOP_SPEC").ok().as_deref() != Some("1")
                && quant == Dory2Quant::Bf16
                && opts.max_loops >= 2
                && cap >= MAX_VERIFY;
            if auto_loop_spec {
                let target_bytes = dory2_memory_bytes(&e.cfg, opts.ctx, opts.max_loops);
                let draft_bytes = dory2_memory_bytes_quant(&e.cfg, opts.ctx, 1, Dory2Quant::Q4_1);
                let snap_bytes = loop_spec_scratch_bytes(&e.cfg, opts.max_loops);
                let headroom = 2u64 << 30;
                let need = target_bytes
                    .saturating_add(draft_bytes)
                    .saturating_add(snap_bytes)
                    .saturating_add(headroom);
                if need <= gpu.device_local_heap_bytes() {
                    let draft_opts = Dory2Opts {
                        ctx: opts.ctx,
                        loops: 1,
                        max_loops: 1,
                        kv_mode: opts.kv_mode,
                        chunk: opts.chunk,
                    };
                    match Dory2Gpu::new_with_flags_inner(
                        gpu,
                        g,
                        qsc,
                        draft_opts,
                        Dory2Quant::Q4_1,
                        Some(false),
                        disable_mpp,
                        false,
                    ) {
                        Ok(d) => e.loop_draft = Some(LoopDrafter::new(Box::new(d))),
                        Err(err) => {
                            eprintln!("lunatic-local: dory2 q4_1 loop drafter skipped: {err:#}");
                        }
                    }
                }
            }
        }
        Ok(e)
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, d2_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"D2KS");
        const VERSION: u32 = 1;
        let q_tag = match self.quant {
            Dory2Quant::Native => 0u64,
            Dory2Quant::Bf16 => 1,
            Dory2Quant::Q8_0 => 2,
            Dory2Quant::Q4_1 => 3,
        };
        let state_bytes = self.gdp_states.first().map_or(0, |s| s.state.size);
        let conv_bytes = self.gdp_states.first().map_or(0, |s| s.conv_tail.size);
        let mut w = Vec::with_capacity(8 * 12);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.opts.ctx as u64,
            self.opts.max_loops as u64,
            q_tag,
            self.cfg.n_head_kv as u64,
            self.cfg.head_dim as u64,
            state_bytes,
            conv_bytes,
        ]) {
            put(v);
        }
        w
    }

    /// Persist live KV (`[0..len)` for active loops), DeltaProduct states, and up to 3 prefix
    /// anchors atomically to `<path>` so restarts and proxy switches skip cold re-prefill.
    pub fn save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let len = self.history.len();
        if len < MIN_ANCHOR_LEN {
            eprintln!("Dory2: kv snapshot skipped: live history holds only {len} tokens");
            return Ok(false);
        }
        let n_caches = self.cfg.attn_caches(self.loops);
        let n_gdp = self.cfg.gdp_instances(self.loops);
        let row_bytes = (self.cfg.n_head_kv * self.cfg.head_dim * 4) as u64;
        let cache_stride = self.opts.ctx as u64 * row_bytes;
        let kv_layer_bytes = len as u64 * row_bytes;
        let state_bytes = self.gdp_states.first().map_or(0, |s| s.state.size);
        let conv_bytes = self.gdp_states.first().map_or(0, |s| s.conv_tail.size);
        let gdp_pair_bytes = state_bytes + conv_bytes;
        let stage_bytes = kv_layer_bytes.max(gdp_pair_bytes).max(16);

        // Pick up to 3 distinct valid anchors: newest pinned base + 2 longest remaining.
        let mut valid_anchors: Vec<usize> = self
            .anchors
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.bufs.len() >= n_gdp
                    && s.meta
                        .as_ref()
                        .is_some_and(|m| m.tokens.len() >= MIN_ANCHOR_LEN && m.tokens.len() <= len)
            })
            .map(|(i, _)| i)
            .collect();
        let mut picked: Vec<usize> = Vec::with_capacity(3);
        if let Some(&pin_i) = valid_anchors
            .iter()
            .filter(|&&i| self.anchors[i].meta.as_ref().is_some_and(|m| m.pinned))
            .max_by_key(|&&i| {
                let m = self.anchors[i].meta.as_ref().unwrap();
                (m.tick, m.tokens.len())
            })
        {
            picked.push(pin_i);
        }
        valid_anchors.sort_by(|&a, &b| {
            let ma = self.anchors[a].meta.as_ref().unwrap();
            let mb = self.anchors[b].meta.as_ref().unwrap();
            mb.tokens.len().cmp(&ma.tokens.len()).then_with(|| mb.tick.cmp(&ma.tick))
        });
        for idx in valid_anchors {
            if picked.len() >= 3 {
                break;
            }
            if !picked.contains(&idx) {
                picked.push(idx);
            }
        }

        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];
        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident))?;
        for v in [self.loops as u64, self.tick, len as u64] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(bytemuck::cast_slice(&self.history))?;

        for c in 0..n_caches as u64 {
            gpu.run_items(&[Item::Copy(&self.kv_pool, c * cache_stride, &stage, 0, kv_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..kv_layer_bytes as usize])?;
            out.write_all(&buf[..kv_layer_bytes as usize])?;
        }
        for st in &self.gdp_states[..n_gdp] {
            gpu.run_items(
                &[
                    Item::Copy(&st.state, 0, &stage, 0, state_bytes),
                    Item::Copy(&st.conv_tail, 0, &stage, state_bytes, conv_bytes),
                ],
                1,
            )?;
            gpu.read_buf_at(&stage, 0, &mut buf[..gdp_pair_bytes as usize])?;
            out.write_all(&buf[..gdp_pair_bytes as usize])?;
        }
        out.write_all(&(picked.len() as u64).to_le_bytes())?;
        for &ai in &picked {
            let slot = &self.anchors[ai];
            let m = slot.meta.as_ref().unwrap();
            for v in [m.pinned as u64, m.tick, m.tokens.len() as u64] {
                out.write_all(&v.to_le_bytes())?;
            }
            out.write_all(bytemuck::cast_slice(&m.tokens))?;
            for st in &slot.bufs[..n_gdp] {
                gpu.run_items(
                    &[
                        Item::Copy(&st.state, 0, &stage, 0, state_bytes),
                        Item::Copy(&st.conv_tail, 0, &stage, state_bytes, conv_bytes),
                    ],
                    1,
                )?;
                gpu.read_buf_at(&stage, 0, &mut buf[..gdp_pair_bytes as usize])?;
                out.write_all(&buf[..gdp_pair_bytes as usize])?;
            }
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Dory2: wrote kv snapshot {} ({len} tokens, loops={}, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            self.loops,
            picked.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a KV + DeltaProduct snapshot saved by the previous process. Missing, mismatched, or
    /// corrupt files log and start cold cleanly.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident);
        let state_bytes = self.gdp_states.first().map_or(0, |s| s.state.size) as usize;
        let conv_bytes = self.gdp_states.first().map_or(0, |s| s.conv_tail.size) as usize;
        let row_bytes = self.cfg.n_head_kv * self.cfg.head_dim * 4;

        let res = (|| -> Result<(usize, u64, Vec<u32>, usize)> {
            let mut pos = 0usize;
            let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
                let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
                *pos += n;
                Ok(s)
            };
            ensure!(
                take(&mut pos, header.len())? == header.as_slice(),
                "written for a different model, context, max_loops, quant or KV geometry"
            );
            let read_u64 = |pos: &mut usize| -> Result<u64> {
                Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
            };
            let loops = read_u64(&mut pos)? as usize;
            let tick = read_u64(&mut pos)?;
            let len = read_u64(&mut pos)? as usize;
            ensure!(
                (1..=self.opts.max_loops).contains(&loops)
                    && len >= MIN_ANCHOR_LEN
                    && len <= self.opts.ctx,
                "invalid bounds loops={loops} len={len}"
            );
            let history: Vec<u32> = take(&mut pos, len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let n_caches = self.cfg.attn_caches(loops);
            let n_gdp = self.cfg.gdp_instances(loops);
            let kv_layer_bytes = len * row_bytes;
            let mut kv_slices = Vec::with_capacity(n_caches);
            for _ in 0..n_caches {
                kv_slices.push(take(&mut pos, kv_layer_bytes)?);
            }
            let mut live_gdp = Vec::with_capacity(n_gdp);
            for _ in 0..n_gdp {
                let st = take(&mut pos, state_bytes)?;
                let cv = take(&mut pos, conv_bytes)?;
                live_gdp.push((st, cv));
            }
            let n_anchors = read_u64(&mut pos)? as usize;
            ensure!(n_anchors <= 3, "{n_anchors} anchors");
            struct ParsedAnchor<'a> {
                pinned: bool,
                tick: u64,
                tokens: Vec<u32>,
                gdp: Vec<(&'a [u8], &'a [u8])>,
            }
            let mut parsed_anchors = Vec::with_capacity(n_anchors);
            for _ in 0..n_anchors {
                let pinned = read_u64(&mut pos)? != 0;
                let a_tick = read_u64(&mut pos)?;
                let a_len = read_u64(&mut pos)? as usize;
                ensure!(a_len >= MIN_ANCHOR_LEN && a_len <= len, "anchor len {a_len} > {len}");
                let tokens: Vec<u32> = take(&mut pos, a_len * 4)?
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut gdp = Vec::with_capacity(n_gdp);
                for _ in 0..n_gdp {
                    let st = take(&mut pos, state_bytes)?;
                    let cv = take(&mut pos, conv_bytes)?;
                    gdp.push((st, cv));
                }
                parsed_anchors.push(ParsedAnchor { pinned, tick: a_tick, tokens, gdp });
            }
            ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

            // Switch to the saved loop count cleanly before writing GPU buffers.
            self.set_loops(gpu, loops)?;
            let cache_stride = (self.opts.ctx * row_bytes) as u64;
            for (c, data) in kv_slices.iter().enumerate() {
                gpu.write_buf_at(&self.kv_pool, c as u64 * cache_stride, data)?;
            }
            for (dst, (st, cv)) in self.gdp_states[..n_gdp].iter().zip(&live_gdp) {
                gpu.write_buf(&dst.state, st)?;
                gpu.write_buf(&dst.conv_tail, cv)?;
            }
            let mut new_anchors = Vec::with_capacity(n_anchors);
            for a in parsed_anchors {
                let mut bufs = Vec::with_capacity(n_gdp);
                for (st, cv) in a.gdp {
                    let g = GdpStateBufs::new(gpu, &self.cfg)?;
                    gpu.write_buf(&g.state, st)?;
                    gpu.write_buf(&g.conv_tail, cv)?;
                    bufs.push(g);
                }
                new_anchors.push(AnchorSlot {
                    bufs,
                    meta: Some(AnchorMeta { tokens: a.tokens, pinned: a.pinned, tick: a.tick }),
                });
            }
            self.anchors = new_anchors;
            Ok((loops, tick, history, n_anchors))
        })();

        match res {
            Ok((loops, tick, history, n_anchors)) => {
                let len = history.len();
                self.history = history;
                self.tick = tick;
                eprintln!(
                    "Dory2: restored kv snapshot {} ({len} tokens, loops={loops}, {n_anchors} anchors, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / (1u64 << 20) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Dory2: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    /// Visit order for `loops`, and each DeltaProduct visit's ops bound to
    /// its own state (a slot's layer depends on the loop count). Changes
    /// nothing on the engine, so a failure leaves the bound schedule intact.
    fn bind_schedule(&self, gpu: &Gpu, loops: usize) -> Result<(Vec<Dory2Visit>, Vec<Option<VisitGdp>>)> {
        let schedule = self.cfg.schedule(loops);
        let mut visit_gdp: Vec<Option<VisitGdp>> = (0..self.gdp_states.len()).map(|_| None).collect();
        for v in &schedule {
            if let MixerG::Gdp(w) = &self.layers[v.layer].mixer {
                let st = &self.gdp_states[v.slot];
                let sc = &self.sc;
                visit_gdp[v.slot] = Some(VisitGdp {
                    conv: self.kernels.conv(gpu, &sc.gproj, &w.conv_w, &st.conv_tail, &sc.conv)?,
                    recur: self.kernels.recur(gpu, &sc.conv, &sc.decay, &sc.beta, &st.state, &sc.o)?,
                });
            }
        }
        Ok((schedule, visit_gdp))
    }

    fn record_decode(&self, gpu: &Gpu, want_logits: bool) -> Result<RecordedCmd> {
        let mut cmds = Vec::with_capacity(16 * self.schedule.len());
        self.encode(&mut cmds, 1, want_logits)?;
        let frame = GdpFrame::new(&self.cfg, 1, false);
        let items: Vec<Item> = cmds
            .iter()
            .map(|c| match c {
                Cmd::D(p, push, gx, gy, gz, bar) => Item::Dispatch3(p, push, *gx, *gy, *gz, *bar),
                Cmd::Gdp(op) => op.item(&frame),
                Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
            })
            .collect();
        gpu.record_items(&items)
    }

    pub fn has_loop_drafter(&self) -> bool {
        self.loop_draft.is_some()
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn quant(&self) -> Dory2Quant {
        self.quant
    }

    pub fn is_w8a8(&self) -> bool {
        self.w8a8_active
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
    /// value is a no-op. The history and anchors go first and the new loop
    /// count, schedule and bound ops are stored together once binding has
    /// succeeded, so a failure leaves the old count with its own ops and no
    /// state to reuse.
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
        self.history.clear();
        let (schedule, visit_gdp) = self.bind_schedule(gpu, loops)?;
        let prev_loops = self.loops;
        let prev_sched = std::mem::replace(&mut self.schedule, schedule);
        let prev_vgdp = std::mem::replace(&mut self.visit_gdp, visit_gdp);
        self.loops = loops;
        match (self.record_decode(gpu, true), self.record_decode(gpu, false)) {
            (Ok(cmd), Ok(no_head)) => {
                self.decode_cmd = Some(cmd);
                self.decode_no_head_cmd = Some(no_head);
                self.visit_gdp_snap.clear();
            }
            (Err(err), _) | (_, Err(err)) => {
                self.loops = prev_loops;
                self.schedule = prev_sched;
                self.visit_gdp = prev_vgdp;
                return Err(err);
            }
        }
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
        if let Some(ld) = self.loop_draft.as_mut() {
            ld.engine.reset_state(gpu)?;
        }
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
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.n_vocab);
        let mut emitted = 0usize;
        loop {
            let tok = match (sample, rng.as_mut()) {
                (Some((cfg, _)), Some(r)) if !cfg.is_greedy_plain() => sample_penalized(&logits, cfg, r, &presence),
                _ => argmax(&logits),
            };
            presence.record(tok);
            emitted += 1;
            if !sink(tok) || STOP_IDS.contains(&tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
                break;
            }
            self.step_into(gpu, tok, &mut logits)?;
        }
        Ok((emitted, start))
    }

    /// As [`Self::generate_stream`], accelerating generation via zero-VRAM `ShadowBurstDrafter`
    /// (`BurstEdit` / `"prediction"`) and, on Metal with sufficient headroom, a 1-loop `q4_1`
    /// self-speculative drafter (`LUNATIC_NO_BURST=1` / `LUNATIC_DORY_NO_LOOP_SPEC=1` opt out).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_spec(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        let has_presence = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let burst_on = !has_presence
            && self.cap >= MAX_VERIFY
            && std::env::var("LUNATIC_NO_BURST").ok().as_deref() != Some("1")
            && (self.quant != Dory2Quant::Q4_1
                || gpu.has_nax()
                || prediction_tokens.is_some()
                || !shadow_views.is_empty());
        let loop_spec_on = !has_presence && self.has_loop_drafter() && self.loops >= 2 && self.cap >= MAX_VERIFY;
        if !burst_on && !loop_spec_on {
            return self.generate_stream(gpu, ids, max_new, sample, sink);
        }
        ensure!(!ids.is_empty(), "empty prompt");
        self.check_request(ids, 0)?;
        if max_new == 0 {
            return Ok((0, 0));
        }
        let start = self.begin(gpu, ids, false)?;
        let mut logits = self.prefill_from(gpu, ids, start, true, true)?.context("prefill produced no logits")?;
        let mut drafter = ShadowBurstDrafter::new(ids, prediction_tokens, shadow_views);
        self.spec_gov.reset_for_request();
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut emitted = 0usize;
        let v = self.cfg.n_vocab;

        let mut cur_tok = match (sample, rng.as_mut()) {
            (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => sample_tok(&logits, cfg, r),
            _ => argmax(&logits),
        };
        emitted += 1;
        if !sink(cur_tok) || STOP_IDS.contains(&cur_tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
            return Ok((emitted, start));
        }

        let mut loop_draft = self.loop_draft.take();
        let loop_spec_allowed = if let Some(ld) = loop_draft.as_mut() {
            ld.reset_controller();
            let gen_budget = (max_new - emitted).min(self.opts.ctx.saturating_sub(self.history.len()));
            let draft_missing = self.history.len().saturating_sub(ld.engine.reusable_prefix_len(&self.history));
            loop_spec_on
                && gen_budget > 4
                && draft_missing <= gen_budget.saturating_mul(8 * (self.loops - 1))
        } else {
            false
        };
        let use_snap_hist = loop_spec_on
            || dory2_memory_bytes_quant(&self.cfg, self.opts.ctx, self.opts.max_loops, self.quant)
                .saturating_add(spec_hist_bytes(&self.cfg, self.opts.max_loops))
                .saturating_add(512u64 << 20)
                <= gpu.device_local_heap_bytes();

        let mut burst_cooldown = 0usize;

        let loop_res = (|| -> Result<()> {
            loop {
                let pos0 = self.history.len();
                let room = (self.opts.ctx - pos0 - 1).min(max_new - emitted).min(MAX_VERIFY - 1);

                // When loop-spec is active on non-prediction requests, let BurstEdit preempt
                // only for strong verbatim matches (>= 5 tokens) instead of short coincidences.
                let min_burst_len = if loop_spec_allowed && prediction_tokens.is_none() { 5 } else { 1 };
                let burst_prop = if burst_on && room >= 1 {
                    drafter
                        .propose(cur_tok, room)
                        .filter(|p| self.spec_gov.allow_spec(p) && p.tokens.len() >= min_burst_len)
                } else {
                    None
                };

                let loop_drafts = if burst_prop.is_none() && loop_spec_allowed && room >= 1 {
                    if burst_cooldown > 0 {
                        burst_cooldown -= 1;
                        None
                    } else if let Some(ld) = loop_draft.as_mut() {
                        if let Some(k) = ld.choose_k(self.loops, room) {
                            ld.sync_to_history(gpu, &self.history, &self.hints)?;
                            let d_sample = match (sample, rng.as_mut()) {
                                (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => Some((cfg, r)),
                                _ => None,
                            };
                            Some(ld.draft_k(gpu, cur_tok, k, d_sample)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                let has_spec = burst_prop.is_some() || loop_drafts.as_ref().is_some_and(|d| !d.is_empty());

                if !has_spec {
                    let t0 = std::time::Instant::now();
                    self.step_into(gpu, cur_tok, &mut logits)?;
                    self.spec_gov.record_plain_step(t0.elapsed().as_secs_f64() * 1e3);
                    drafter.push_committed(&[cur_tok]);
                    cur_tok = match (sample, rng.as_mut()) {
                        (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => sample_tok(&logits, cfg, r),
                        _ => argmax(&logits),
                    };
                    emitted += 1;
                    if !sink(cur_tok) || STOP_IDS.contains(&cur_tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
                        break;
                    }
                    continue;
                }

                let used_loop_spec = burst_prop.is_none();

                let mut batch = Vec::with_capacity(MAX_VERIFY);
                batch.push(cur_tok);
                if let Some(ref prop) = burst_prop {
                    batch.extend_from_slice(&prop.tokens);
                } else if let Some(ref ld_toks) = loop_drafts {
                    for &(dt, _) in ld_toks {
                        batch.push(dt);
                    }
                }
                let actual_k = batch.len() - 1;

                self.drop_anchors_beyond(pos0);
                let t0 = std::time::Instant::now();
                let all_logits = if use_snap_hist {
                    match self.run_verify_raw_snap(gpu, &batch) {
                        Ok(l) => l,
                        Err(e) => {
                            self.history.clear();
                            return Err(e);
                        }
                    }
                } else {
                    self.snapshot_spec_state(gpu)?;
                    match self.run_verify_raw(gpu, &batch) {
                        Ok(l) => l,
                        Err(e) => {
                            self.history.clear();
                            return Err(e);
                        }
                    }
                };

                let mut accepted = 0usize;
                let mut corr_tok = 0u32;
                let mut stopped_in_burst = false;
                for i in 0..actual_k {
                    let dtok = batch[i + 1];
                    let row = &all_logits[i * v..(i + 1) * v];
                    let (ok, repl) = match (sample, rng.as_mut()) {
                        (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => {
                            if used_loop_spec {
                                let q = loop_drafts.as_ref().unwrap()[i].1.as_ref().unwrap();
                                verify_draft_token_f32(row, dtok, &q.0, &q.1, cfg, r)
                            } else {
                                accept_or_resample_f32(row, dtok, cfg, r)
                            }
                        }
                        _ => {
                            let w = argmax(row);
                            (w == dtok, w)
                        }
                    };
                    if !ok {
                        corr_tok = repl;
                        break;
                    }
                    accepted += 1;
                    emitted += 1;
                    if !sink(dtok) || STOP_IDS.contains(&dtok) || emitted >= max_new || (pos0 + i + 1) >= self.opts.ctx {
                        // `dtok` (`batch[i + 1]`) is the final emitted token; keep `batch[..=i]` in the lane.
                        if use_snap_hist {
                            self.restore_spec_hist(gpu, i, &batch[..=i])?;
                        } else {
                            self.restore_spec_state(gpu)?;
                            self.feed(gpu, &batch[..=i], &[], false)?;
                        }
                        if used_loop_spec {
                            if let Some(ld) = loop_draft.as_mut() {
                                ld.rollback_to_prefix(gpu, &self.history, i, actual_k)?;
                            }
                        }
                        stopped_in_burst = true;
                        break;
                    }
                }
                if stopped_in_burst {
                    break;
                }

                let step_ms = t0.elapsed().as_secs_f64() * 1e3;
                if burst_prop.is_some() {
                    self.spec_gov.record_spec_step(step_ms, 1 + accepted);
                    if accepted >= 4 {
                        burst_cooldown = 1;
                    }
                }

                if accepted == actual_k {
                    self.history.extend_from_slice(&batch);
                    if used_loop_spec {
                        if let Some(ld) = loop_draft.as_mut() {
                            ld.record_round(actual_k, actual_k);
                        }
                    }
                    let bonus_row = &all_logits[actual_k * v..(actual_k + 1) * v];
                    let bonus_tok = match (sample, rng.as_mut()) {
                        (Some((cfg, _)), Some(r)) if cfg.temp > 0.0 => sample_tok(bonus_row, cfg, r),
                        _ => argmax(bonus_row),
                    };
                    if let Some(ref prop) = burst_prop {
                        drafter.record_outcome(prop, actual_k, bonus_tok);
                    }
                    drafter.push_committed(&batch);
                    emitted += 1;
                    if !sink(bonus_tok) || STOP_IDS.contains(&bonus_tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
                        break;
                    }
                    cur_tok = bonus_tok;
                } else {
                    if use_snap_hist {
                        self.restore_spec_hist(gpu, accepted, &batch[..=accepted])?;
                    } else {
                        self.restore_spec_state(gpu)?;
                        self.feed(gpu, &batch[..=accepted], &[], false)?;
                    }
                    if used_loop_spec {
                        if let Some(ld) = loop_draft.as_mut() {
                            ld.rollback_to_prefix(gpu, &self.history, accepted, actual_k)?;
                            ld.record_round(accepted, actual_k);
                        }
                    }
                    if let Some(ref prop) = burst_prop {
                        drafter.record_outcome(prop, accepted, corr_tok);
                    }
                    drafter.push_committed(&batch[..=accepted]);
                    emitted += 1;
                    if !sink(corr_tok) || STOP_IDS.contains(&corr_tok) || emitted >= max_new || self.history.len() >= self.opts.ctx {
                        break;
                    }
                    cur_tok = corr_tok;
                }
            }
            Ok(())
        })();

        self.loop_draft = loop_draft;
        loop_res?;
        Ok((emitted, start))
    }

    fn snapshot_spec_state(&mut self, gpu: &Gpu) -> Result<()> {
        let visits = self.cfg.gdp_instances(self.loops);
        while self.spec_snap.len() < visits {
            self.spec_snap.push(GdpStateBufs::new(gpu, &self.cfg)?);
        }
        let items: Vec<Item> = self.gdp_states[..visits]
            .iter()
            .zip(&self.spec_snap[..visits])
            .flat_map(|(live, snap)| live.copy_items(snap))
            .collect();
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn restore_spec_state(&mut self, gpu: &Gpu) -> Result<()> {
        let visits = self.cfg.gdp_instances(self.loops);
        let items: Vec<Item> = self.spec_snap[..visits]
            .iter()
            .zip(&self.gdp_states[..visits])
            .flat_map(|(snap, live)| snap.copy_items(live))
            .collect();
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Lazily allocate per-token GDP history snapshots and bind `SNAP_HIST` pipelines.
    fn ensure_spec_hist(&mut self, gpu: &Gpu) -> Result<()> {
        let visits = self.cfg.gdp_instances(self.loops);
        while self.spec_hist.len() < visits {
            self.spec_hist.push(GdpHistBufs::new(gpu, &self.cfg)?);
        }
        let need_bind = self.visit_gdp_snap.len() != self.gdp_states.len()
            || self.schedule.iter().any(|v| {
                matches!(self.layers[v.layer].mixer, MixerG::Gdp(_)) && self.visit_gdp_snap[v.slot].is_none()
            });
        if need_bind {
            let mut vgdp: Vec<Option<VisitGdp>> = (0..self.gdp_states.len()).map(|_| None).collect();
            for v in &self.schedule {
                if let MixerG::Gdp(w) = &self.layers[v.layer].mixer {
                    let st = &self.gdp_states[v.slot];
                    let sh = &self.spec_hist[v.slot];
                    let sc = &self.sc;
                    vgdp[v.slot] = Some(VisitGdp {
                        conv: self.kernels.conv_snap(gpu, &sc.gproj, &w.conv_w, &st.conv_tail, &sc.conv, &sh.tail_hist)?,
                        recur: self.kernels.recur_snap(gpu, &sc.conv, &sc.decay, &sc.beta, &st.state, &sc.o, &sh.state_hist)?,
                    });
                }
            }
            self.visit_gdp_snap = vgdp;
        }
        Ok(())
    }

    fn restore_spec_hist(&mut self, gpu: &Gpu, slot: usize, add_tokens: &[u32]) -> Result<()> {
        ensure!(slot < SPEC_HIST_SLOTS, "GDP history slot {slot} out of range 0..{SPEC_HIST_SLOTS}");
        let visits = self.cfg.gdp_instances(self.loops);
        let items: Vec<Item> = self.spec_hist[..visits]
            .iter()
            .zip(&self.gdp_states[..visits])
            .flat_map(|(hist, live)| hist.restore_slot_items(slot, live))
            .collect();
        let mut next_hist = std::mem::take(&mut self.history);
        gpu.run_items(&items, 1)?;
        next_hist.extend_from_slice(add_tokens);
        self.history = next_hist;
        Ok(())
    }

    /// Run a `2..=MAX_VERIFY` verification batch while saving per-token GDP snapshots
    /// into `self.spec_hist[0..ids.len()-1]`, without modifying `self.history`.
    fn run_verify_raw_snap(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        self.ensure_spec_hist(gpu)?;
        let n = ids.len();
        ensure!((2..=MAX_VERIFY).contains(&n) && n <= self.cap, "verify batch {n} outside 2..={}", self.cap.min(MAX_VERIFY));
        self.check_ids(ids)?;
        let pos0 = self.history.len() as u32;
        gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(ids)))?;
        gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
        let seg = [0u32, n as u32, 0, pos0, pos0, pos0 + n as u32, pos0, 0];
        gpu.write_buf(&self.sc.segs, bytemuck::cast_slice(&seg))?;
        let mut cmds = Vec::with_capacity(16 * self.schedule.len());
        self.encode_rows(&mut cmds, n, n, true)?;
        let frame = GdpFrame::new(&self.cfg, n, true);
        let items: Vec<Item> = cmds
            .iter()
            .map(|c| match c {
                Cmd::D(p, push, gx, gy, gz, bar) => Item::Dispatch3(p, push, *gx, *gy, *gz, *bar),
                Cmd::Gdp(op) => op.item(&frame),
                Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
            })
            .collect();
        run_batch(gpu, &items, n)?;
        let mut logits = vec![0f32; n * self.cfg.n_vocab];
        gpu.read_buf_at(&self.sc.logits, 0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(logits)
    }

    /// Run a `2..=MAX_VERIFY` verification batch without modifying `self.history`, returning all `m * n_vocab` logits.
    #[allow(dead_code)]
    fn run_verify_raw(&self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        let n = ids.len();
        ensure!((2..=MAX_VERIFY).contains(&n) && n <= self.cap, "verify batch {n} outside 2..={}", self.cap.min(MAX_VERIFY));
        self.check_ids(ids)?;
        let pos0 = self.history.len() as u32;
        gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(ids)))?;
        gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
        let seg = [0u32, n as u32, 0, pos0, pos0, pos0 + n as u32, pos0, 0];
        gpu.write_buf(&self.sc.segs, bytemuck::cast_slice(&seg))?;
        let mut cmds = Vec::with_capacity(16 * self.schedule.len());
        self.encode_rows(&mut cmds, n, n, false)?;
        let frame = GdpFrame::new(&self.cfg, n, true);
        let items: Vec<Item> = cmds
            .iter()
            .map(|c| match c {
                Cmd::D(p, push, gx, gy, gz, bar) => Item::Dispatch3(p, push, *gx, *gy, *gz, *bar),
                Cmd::Gdp(op) => op.item(&frame),
                Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
            })
            .collect();
        run_batch(gpu, &items, n)?;
        let mut logits = vec![0f32; n * self.cfg.n_vocab];
        gpu.read_buf_at(&self.sc.logits, 0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(logits)
    }

    /// Logits after `prefix ++ s` for each suffix `s`: the prefix is primed
    /// once (an exact anchor match is allowed) and each suffix starts from
    /// its anchor, so every suffix takes the same batches wherever it is in
    /// Single-pass read-only segmented evaluation of `suffixes` sharing `prefix`.
    /// Dense GEMMs, norms, adapters, and residuals run once across all packed suffix tokens, while
    /// attention (`p_attn_pf` with `sc.segs`) and DeltaProduct (`OP 1`/`OP 3` with `readonly_state=1`)
    /// isolate every segment and keep the primed prefix state untouched.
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
        if prefix.is_empty() {
            let mut out = Vec::with_capacity(suffixes.len());
            for s in suffixes {
                self.clear_states(gpu)?;
                out.push(self.prefill_from(gpu, s, 0, false, true)?.context("prefill produced no logits")?);
            }
            return Ok((out, 0));
        }
        let reused = self.prime(gpu, prefix)?;
        let slot = self.anchor_slot_of(prefix).context("primed prefix has no anchor")?;
        let total_reused = reused + (suffixes.len() - 1) * prefix.len();

        let pos0 = prefix.len();
        let avail = self.opts.ctx.saturating_sub(pos0);
        let eff_cap = self.cap.min(avail);
        // Sequential fallback when only 1 question, key_dim > 64 (in-place state fallback), or cap too small.
        if suffixes.len() < 2 || self.cfg.gdp_key_dim > 64 || eff_cap < 2 {
            let mut out = Vec::with_capacity(suffixes.len());
            for s in suffixes {
                self.restore(gpu, slot)?;
                let ids = [prefix, s].concat();
                out.push(self.prefill_from(gpu, &ids, pos0, false, true)?.context("prefill produced no logits")?);
            }
            return Ok((out, total_reused));
        }

        // Pack suffixes into sub-batches bounded by `eff_cap` tokens and `D2_MAX_SEGS` segments.
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        for (i, suf) in suffixes.iter().enumerate() {
            if suf.len() > eff_cap {
                seq_indices.push(i);
                continue;
            }
            if !cur.is_empty() && (cur_toks + suf.len() > eff_cap || cur.len() >= D2_MAX_SEGS) {
                batches.push(std::mem::take(&mut cur));
                cur_toks = 0;
            }
            cur.push(i);
            cur_toks += suf.len();
        }
        if !cur.is_empty() {
            batches.push(cur);
        }

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let multi_batches: Vec<Vec<usize>> = batches
            .into_iter()
            .filter_map(|b| {
                if b.len() == 1 {
                    seq_indices.extend(b);
                    None
                } else {
                    Some(b)
                }
            })
            .collect();

        if !multi_batches.is_empty() {
            self.restore(gpu, slot)?;
            self.drop_anchors_beyond(pos0);
            let d = self.cfg.n_embd;
            let n_vocab = self.cfg.n_vocab;
            let head_chunk = self.cap.min(MAX_VERIFY).max(1);
            let row_bytes = (d * 4) as u64;

            for batch in multi_batches {
                let mut packed_ids: Vec<u32> = Vec::new();
                let mut seg_ranges: Vec<(u32, u32)> = Vec::with_capacity(batch.len());
                let mut seg_desc: Vec<[u32; 8]> = Vec::with_capacity(batch.len());
                let mut seg_last: Vec<(usize, usize)> = Vec::with_capacity(batch.len());
                for &qi in &batch {
                    let suf = suffixes[qi];
                    let off = packed_ids.len() as u32;
                    let len = suf.len() as u32;
                    packed_ids.extend_from_slice(suf);
                    seg_ranges.push((off, len));
                    let p0 = pos0 as u32;
                    seg_desc.push([off, off + len, 0, p0, p0 + off, p0 + off + len, p0 + off, 0]);
                    seg_last.push((qi, (off + len - 1) as usize));
                }
                let sub_n = packed_ids.len();
                gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(&packed_ids)))?;
                gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0 as u32, 0, 0, 0]))?;
                gpu.write_buf(&self.sc.segs, bytemuck::cast_slice(&seg_desc))?;

                let mut cmds = Vec::with_capacity(16 * self.schedule.len() + batch.len() * self.schedule.len());
                self.encode_rows_seg(&mut cmds, sub_n, 0, false, Some(&seg_ranges))?;
                let frame = GdpFrame::new(&self.cfg, sub_n, true);
                let items: Vec<Item> = cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::D(p, pc, gx, gy, gz, bar) => Item::Dispatch3(p, pc, *gx, *gy, *gz, *bar),
                        Cmd::Gdp(op) => op.item(&frame),
                        Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
                    })
                    .collect();
                run_batch(gpu, &items, sub_n)?;

                // Project final token of each segment in chunks of `head_chunk` (up to `MAX_VERIFY` = 8).
                let mut host_logits = vec![0f32; head_chunk * n_vocab];
                for chunk in seg_last.chunks(head_chunk) {
                    let k = chunk.len();
                    let mut head_cmds = Vec::with_capacity(4);
                    let push = D2Push {
                        row0: 0,
                        eps: self.cfg.rms_eps,
                        ..D2Push::new(k, d, if k > 1 { D2_CLAMP } else { 0 })
                    };
                    Self::row_op(&mut head_cmds, &self.p_head_norm, push);
                    self.mat(&mut head_cmds, &self.head, k, 0, 0);

                    let mut head_items: Vec<Item> = Vec::with_capacity(k + head_cmds.len());
                    for (j, &(_, last_tok)) in chunk.iter().enumerate() {
                        if last_tok != j {
                            head_items.push(Item::Copy(
                                &self.sc.x,
                                last_tok as u64 * row_bytes,
                                &self.sc.x,
                                j as u64 * row_bytes,
                                row_bytes,
                            ));
                        }
                    }
                    for c in &head_cmds {
                        match c {
                            Cmd::D(p, pc, gx, gy, gz, bar) => {
                                head_items.push(Item::Dispatch3(p, pc, *gx, *gy, *gz, *bar));
                            }
                            Cmd::Gdp(op) => head_items.push(op.item(&frame)),
                            Cmd::Copy(src, dst, len) => head_items.push(Item::Copy(src, 0, dst, 0, *len)),
                        }
                    }
                    run_batch(gpu, &head_items, k)?;
                    gpu.read_buf_at(
                        &self.sc.logits,
                        0,
                        bytemuck::cast_slice_mut(&mut host_logits[..k * n_vocab]),
                    )?;
                    for (j, &(qi, _)) in chunk.iter().enumerate() {
                        results[qi] = Some(host_logits[j * n_vocab..(j + 1) * n_vocab].to_vec());
                    }
                }
            }
        }

        for qi in seq_indices {
            self.restore(gpu, slot)?;
            let ids = [prefix, suffixes[qi]].concat();
            let logits = self
                .prefill_from(gpu, &ids, pos0, false, true)?
                .context("prefill produced no logits")?;
            results[qi] = Some(logits);
        }

        let out = results
            .into_iter()
            .map(|r| r.expect("eval_logits_batch result populated"))
            .collect();
        Ok((out, total_reused))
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
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.step_into(gpu, tok, &mut logits)?;
        Ok(logits)
    }

    fn step_into(&mut self, gpu: &Gpu, tok: u32, logits: &mut [f32]) -> Result<()> {
        self.check_ids(&[tok])?;
        self.drop_anchors_beyond(self.history.len());
        let r = self.run_decode_step(gpu, tok, logits);
        match &r {
            Ok(()) => self.history.push(tok),
            Err(_) => self.history.clear(),
        }
        r
    }

    fn run_decode_step(&self, gpu: &Gpu, tok: u32, logits: &mut [f32]) -> Result<()> {
        let pos0 = self.history.len() as u32;
        gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(&[tok])))?;
        gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
        let rec = self.decode_cmd.as_ref().context("decode graph not recorded")?;
        gpu.submit_recorded(rec)?;
        gpu.read_buf_at(&self.sc.logits, 0, bytemuck::cast_slice_mut(logits))?;
        Ok(())
    }

    fn step_no_logits(&mut self, gpu: &Gpu, tok: u32) -> Result<()> {
        self.check_ids(&[tok])?;
        self.drop_anchors_beyond(self.history.len());
        let pos0 = self.history.len() as u32;
        let r = (|| -> Result<()> {
            gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(&[tok])))?;
            gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
            let rec = self.decode_no_head_cmd.as_ref().context("decode no-head graph not recorded")?;
            gpu.submit_recorded(rec)?;
            Ok(())
        })();
        match &r {
            Ok(()) => self.history.push(tok),
            Err(_) => self.history.clear(),
        }
        r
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
        if n == 1 && want_logits {
            let mut logits = vec![0f32; self.cfg.n_vocab];
            self.run_decode_step(gpu, ids[0], &mut logits)?;
            return Ok(Some(logits));
        }
        let pos0 = self.history.len() as u32;
        gpu.write_buf(&self.sc.x, bytemuck::cast_slice(&self.embed(ids)))?;
        gpu.write_buf(&self.sc.frame, bytemuck::cast_slice(&[pos0, 0, 0, 0]))?;
        if n > 1 {
            // One segment: queries 0..n attend to the cached 0..pos0 and to the batch.
            let seg = [0u32, n as u32, 0, pos0, pos0, pos0 + n as u32, pos0, 0];
            gpu.write_buf(&self.sc.segs, bytemuck::cast_slice(&seg))?;
        }
        let mut cmds = Vec::with_capacity(16 * self.schedule.len());
        self.encode(&mut cmds, n, want_logits)?;
        let frame = GdpFrame::new(&self.cfg, n, n > 1);
        let items: Vec<Item> = cmds
            .iter()
            .map(|c| match c {
                Cmd::D(p, push, gx, gy, gz, bar) => Item::Dispatch3(p, push, *gx, *gy, *gz, *bar),
                Cmd::Gdp(op) => op.item(&frame),
                Cmd::Copy(src, dst, len) => Item::Copy(src, 0, dst, 0, *len),
            })
            .collect();
        let t0 = std::time::Instant::now();
        run_batch(gpu, &items, n)?;
        if std::env::var("DORY2_DEBUG_STEP").ok().as_deref() == Some("batch") {
            eprintln!("dory2 batch n={n} pos={pos0}: {} items in {:.1} ms", items.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.cfg.n_vocab];
        gpu.read_buf_at(&self.sc.logits, 0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(Some(logits))
    }

    fn mat<'a>(&self, cmds: &mut Vec<Cmd<'a>>, p: &'a Proj, n: usize, tab_off: u32, flags: u32) {
        let mk_pc = |tok0: u32| {
            let pc = MmPush {
                n: n as u32,
                k: p.k,
                total_rows: p.total_rows,
                mode: p.mode,
                tab_off,
                flags,
                r: p.r,
                tok0,
            };
            bytemuck::bytes_of(&pc).to_vec()
        };
        let gy = p.total_rows.div_ceil(MM_BM);
        if n == 1 {
            cmds.push(Cmd::D(&p.gemv, mk_pc(0), p.gemv_gx, 1, 1, true));
            return;
        }
        if let Some(qa) = &p.q8_act {
            let total_blocks = (n as u32) * (p.k >> 5);
            let qpc = Q8ActPush { total_blocks, pad0: 0 };
            cmds.push(Cmd::D(qa, bytemuck::bytes_of(&qpc).to_vec(), total_blocks.div_ceil(8).max(1), 1, 1, true));
        }
        // On Vulkan WMMA, tile large prefills with 128x128 (256-thread WG, SG_M=4 SG_N=2 -> RM=2 CN=4:
        // 2x weight & activation reuse with low VGPR count), finishing <128 tails with disjoint dispatches.
        if let Some(mm128) = p.mm128.as_ref().filter(|_| n >= 128 && p.total_rows >= 1024) {
            let full128 = n & !127;
            cmds.push(Cmd::D(mm128, mk_pc(0), (full128 / 128) as u32, gy, 1, true));
            let mut off = full128;
            let mut left = n - full128;
            if left >= 64 {
                let mm64 = p.mm64.as_ref().expect("prefill mm64");
                cmds.push(Cmd::D(mm64, mk_pc(off as u32), 1, gy, 1, false));
                off += 64;
                left -= 64;
            }
            if left > 0 {
                let tail = if left <= 8 {
                    p.mm8.as_ref().expect("prefill mm8")
                } else if left <= 16 {
                    p.mm16.as_ref().expect("prefill mm16")
                } else if left <= 32 {
                    p.mm32.as_ref().expect("prefill mm32")
                } else {
                    p.mm64.as_ref().expect("prefill mm64")
                };
                cmds.push(Cmd::D(tail, mk_pc(off as u32), 1, gy, 1, false));
            }
            return;
        }
        let full64 = n & !63;
        let rem = n - full64;
        if full64 > 0 && (1..=32).contains(&rem) {
            let mm64 = p.mm64.as_ref().expect("prefill mm64");
            cmds.push(Cmd::D(mm64, mk_pc(0), (full64 / 64) as u32, gy, 1, true));
            if rem <= 8 {
                let mm8 = p.mm8.as_ref().expect("prefill mm8");
                cmds.push(Cmd::D(mm8, mk_pc(full64 as u32), 1, gy, 1, false));
            } else if rem <= 16 {
                let mm16 = p.mm16.as_ref().expect("prefill mm16");
                cmds.push(Cmd::D(mm16, mk_pc(full64 as u32), 1, gy, 1, false));
            } else {
                let mm32 = p.mm32.as_ref().expect("prefill mm32");
                cmds.push(Cmd::D(mm32, mk_pc(full64 as u32), 1, gy, 1, false));
            }
        } else if n <= 8 {
            let mm = p.mm8.as_ref().expect("prefill mm8");
            cmds.push(Cmd::D(mm, mk_pc(0), 1, gy, 1, true));
        } else if n <= 16 {
            let mm = p.mm16.as_ref().expect("prefill mm16");
            cmds.push(Cmd::D(mm, mk_pc(0), 1, gy, 1, true));
        } else if n <= 32 {
            let mm = p.mm32.as_ref().expect("prefill mm32");
            cmds.push(Cmd::D(mm, mk_pc(0), 1, gy, 1, true));
        } else {
            let mm = p.mm64.as_ref().expect("prefill mm64");
            cmds.push(Cmd::D(mm, mk_pc(0), (n as u32).div_ceil(64), gy, 1, true));
        }
    }

    fn row_op<'a>(cmds: &mut Vec<Cmd<'a>>, p: &'a Pipe, push: D2Push) {
        cmds.push(Cmd::D(p, bytemuck::bytes_of(&push).to_vec(), push.n, 1, 1, true));
    }

    fn elem_op<'a>(cmds: &mut Vec<Cmd<'a>>, p: &'a Pipe, push: D2Push) {
        let groups = (push.n * push.d).div_ceil(D2_LOCAL);
        cmds.push(Cmd::D(p, bytemuck::bytes_of(&push).to_vec(), groups, 1, 1, true));
    }

    /// The whole forward for a batch of `n` tokens, in the design doc's order.
    fn encode<'a>(&'a self, cmds: &mut Vec<Cmd<'a>>, n: usize, want_logits: bool) -> Result<()> {
        self.encode_rows(cmds, n, usize::from(want_logits), false)
    }

    fn encode_rows<'a>(&'a self, cmds: &mut Vec<Cmd<'a>>, n: usize, logit_rows: usize, record_hist: bool) -> Result<()> {
        self.encode_rows_seg(cmds, n, logit_rows, record_hist, None)
    }

    fn encode_rows_seg<'a>(
        &'a self,
        cmds: &mut Vec<Cmd<'a>>,
        n: usize,
        logit_rows: usize,
        record_hist: bool,
        segs: Option<&[(u32, u32)]>,
    ) -> Result<()> {
        let c = &self.cfg;
        let d = c.n_embd;
        // Outputs feeding the batched multiply are clamped to the f16 range;
        // one-token batches use the f32 matrix-vector op and are not.
        let clamp = if n > 1 { D2_CLAMP } else { 0 };
        let ck = &self.cond[self.loops - 1];
        let mut visits = self.schedule.iter();
        let bytes = (n * d * 4) as u64;

        for _ in 0..c.n_input {
            self.encode_layer(cmds, *visits.next().unwrap(), None, n, clamp, record_hist, segs)?;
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
                self.encode_layer(cmds, *visits.next().unwrap(), Some(lc), n, clamp, record_hist, segs)?;
            }
            self.mat(cmds, &self.state_update, n, 0, 0);
            let prior = if k == 0 { 1.0 } else { 0.0 };
            Self::elem_op(cmds, &self.p_exit, D2Push { off0: lo.exit_gate, prior, ..D2Push::new(n, d, 0) });
        }
        cmds.push(Cmd::Copy(&self.sc.s, &self.sc.x, bytes));
        for lc in &ck.output {
            self.encode_layer(cmds, *visits.next().unwrap(), Some(lc), n, clamp, record_hist, segs)?;
        }
        debug_assert!(visits.next().is_none());
        if logit_rows == 1 {
            // The last row only, through the exact matrix-vector op.
            let push = D2Push { row0: n as u32 - 1, eps: c.rms_eps, ..D2Push::new(1, d, 0) };
            Self::row_op(cmds, &self.p_head_norm, push);
            self.mat(cmds, &self.head, 1, 0, 0);
        } else if logit_rows > 1 {
            // Multi-token verification: norm all `logit_rows` into `hn16` and project once via `mm8`.
            debug_assert_eq!(logit_rows, n);
            let push = D2Push { row0: 0, eps: c.rms_eps, ..D2Push::new(n, d, D2_CLAMP) };
            Self::row_op(cmds, &self.p_head_norm, push);
            self.mat(cmds, &self.head, n, 0, 0);
        }
        Ok(())
    }

    fn encode_layer<'a>(
        &'a self,
        cmds: &mut Vec<Cmd<'a>>,
        visit: Dory2Visit,
        cond: Option<&LayerOff>,
        n: usize,
        clamp: u32,
        record_hist: bool,
        segs: Option<&[(u32, u32)]>,
    ) -> Result<()> {
        let c = &self.cfg;
        let d = c.n_embd;
        let lw = &self.layers[visit.layer];
        let condf = if cond.is_some() { D2_COND } else { 0 };
        let off = cond.copied().unwrap_or(LayerOff { gamma: 0, beta: 0, gate: 0, adapter_gate: 0 });

        let push = D2Push { off0: off.gamma, off1: off.beta, eps: c.rms_eps, ..D2Push::new(n, d, condf | clamp) };
        Self::row_op(cmds, &lw.p_norm, push);
        if cond.is_some() {
            let (down, up) = lw.adapter.as_ref().expect("conditioned layer without adapter");
            self.mat(cmds, down, n, off.adapter_gate, 0);
            self.mat(cmds, up, n, 0, 0);
        }
        let resid_flags = if cond.is_some() { MM_FLAG_GATED } else { 0 };
        match &lw.mixer {
            MixerG::Mlp { up, down } => {
                self.mat(cmds, up, n, 0, 0);
                if n == 1 && down.transposed {
                    let nff = c.n_ff as u32;
                    cmds.push(Cmd::D(&self.p_compact_nz, bytemuck::bytes_of(&nff).to_vec(), 1, 1, 1, true));
                }
                let df = resid_flags | if down.transposed { MM_FLAG_W_TRANSPOSED } else { 0 };
                self.mat(cmds, down, n, off.gate, df);
            }
            MixerG::Attn { qkv, o } => {
                self.mat(cmds, qkv, n, 0, 0);
                let (slot, nkv, nh) = (visit.slot as u32, c.n_head_kv as u32, c.n_head as u32);
                let kvw = nh_op_push(NH_OP_KV_WRITE, slot, self.opts.ctx as u32, nkv, c.head_dim as u32, 0, 0.0, 0.0);
                cmds.push(Cmd::D(&self.p_kvw, bytemuck::cast_slice(&kvw).to_vec(), nkv, n as u32, 1, true));
                let (n_segs, gx_pf) = match segs {
                    Some(s) => {
                        let max_seg = s.iter().map(|&(_, l)| l).max().unwrap_or(1);
                        (s.len() as u32, max_seg.div_ceil(ATTN_PF_ROWS))
                    }
                    None => (1u32, (n as u32).div_ceil(ATTN_PF_ROWS)),
                };
                let pc = PcNhAttn {
                    layer_slot: slot,
                    kv_len: self.opts.ctx as u32,
                    n_head: nh,
                    n_kv: nkv,
                    n_segs_or_m: n_segs,
                    split_k: if n == 1 && segs.is_none() { ATTN_SPLIT_K } else { 1 },
                    scale: 1.0 / (c.head_dim as f32).sqrt(),
                };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                if n == 1 && segs.is_none() {
                    cmds.push(Cmd::D(&self.p_attn_d0, pcb.clone(), ATTN_SPLIT_K, nkv, 1, true));
                    cmds.push(Cmd::D(&self.p_attn_d1, pcb, nh, 1, 1, true));
                } else {
                    cmds.push(Cmd::D(&self.p_attn_pf, pcb, gx_pf, nh, n_segs, true));
                }
                self.mat(cmds, o, n, off.gate, resid_flags);
            }
            MixerG::Gdp(w) => {
                self.mat(cmds, &w.proj, n, 0, 0);
                let vg = if record_hist {
                    self.visit_gdp_snap.get(visit.slot).and_then(Option::as_ref)
                } else {
                    self.visit_gdp.get(visit.slot).and_then(Option::as_ref)
                };
                let vg = vg.with_context(|| {
                    let (slot, layer) = (visit.slot, visit.layer);
                    format!("DeltaProduct visit {slot} (layer {layer}) has no bound ops at {} loops", self.loops)
                })?;
                if let Some(segs) = segs {
                    for (si, &(seg_off, seg_len)) in segs.iter().enumerate() {
                        let mut sf = GdpFrame::new(c, seg_len as usize, n > 1);
                        sf.tok_off = seg_off;
                        sf.readonly_state = 1;
                        let (gx, gy) = sf.grid(GdpOp::Conv);
                        cmds.push(Cmd::D(&vg.conv.pipe, bytemuck::bytes_of(&sf).to_vec(), gx, gy, 1, si == 0));
                    }
                    cmds.push(Cmd::Gdp(&w.prep));
                    for (si, &(seg_off, seg_len)) in segs.iter().enumerate() {
                        let mut sf = GdpFrame::new(c, seg_len as usize, n > 1);
                        sf.tok_off = seg_off;
                        sf.readonly_state = 1;
                        let (gx, gy) = sf.grid(GdpOp::Recur);
                        cmds.push(Cmd::D(&vg.recur.pipe, bytemuck::bytes_of(&sf).to_vec(), gx, gy, 1, si == 0));
                    }
                    cmds.push(Cmd::Gdp(&w.gate_norm));
                } else {
                    cmds.push(Cmd::Gdp(&vg.conv));
                    cmds.push(Cmd::Gdp(&w.prep));
                    cmds.push(Cmd::Gdp(&vg.recur));
                    cmds.push(Cmd::Gdp(&w.gate_norm));
                }
                self.mat(cmds, &w.out, n, off.gate, resid_flags);
            }
        }
        Ok(())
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

    /// Upload `proj` (one entry per token) into a single strided `gproj`
    /// (`[v | k | q | z | a | b]`), NaN-fill every output and build OP 1–4 over `st`.
    fn rig(gpu: &Gpu, k: &Dory2Kernels, cfg: &Dory2Config, w: &GdpWeightsF32, proj: &[GdpProjF32], st: &GdpStateBufs) -> Rig {
        let n = proj.len();
        let mut gproj_v = Vec::with_capacity(n * gdp_proj_stride(cfg));
        for p in proj {
            gproj_v.extend_from_slice(&p.v);
            gproj_v.extend_from_slice(&p.k);
            gproj_v.extend_from_slice(&p.q);
            gproj_v.extend_from_slice(&p.z);
            gproj_v.extend_from_slice(&p.a);
            gproj_v.extend_from_slice(&p.b);
        }
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        let m = cfg.gdp_householder;
        let inputs = vec![
            upload(gpu, &gproj_v),
            upload(gpu, &w.conv),
            upload(gpu, &w.ssm_a),
            upload(gpu, &w.dt_bias),
            upload(gpu, &w.norm),
        ];
        let conv = nan_buf(gpu, n * cfg.conv_dim());
        let decay = nan_buf(gpu, n * hv);
        let beta = nan_buf(gpu, n * m * hv);
        let o = nan_buf(gpu, n * vd);
        let out = nan_buf(gpu, n * vd);
        let i = &inputs;
        let ops = vec![
            k.conv(gpu, &i[0], &i[1], &st.conv_tail, &conv).unwrap(),
            k.prep(gpu, &conv, &i[0], &i[2], &i[3], &decay, &beta).unwrap(),
            k.recur(gpu, &conv, &decay, &beta, &st.state, &o).unwrap(),
            k.gate_norm(gpu, &o, &i[0], &i[4], &out).unwrap(),
        ];
        Rig { frame: GdpFrame::new(cfg, n, false), _inputs: inputs, conv, decay, beta, o, out, ops }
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

    /// Verify that `SNAP_HIST` slots `0..7` from a single 8-token `OP 1` + `OP 3` dispatch are
    /// bit-identical to running prefixes of length `1..8`, on both toy (`dk=8, dv=4`) and real
    /// (`dk=64, dv=32, hv=96`) DeltaProduct shapes.
    #[test]
    fn gdp_snap_hist_matches_prefix_bit_for_bit() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (toy, toy_w) = toy_cfg_and_weights(dir.path());
        let mut rng = Rng(99);
        let (real, real_w) = real_cfg_and_weights(&toy, &mut rng);
        let k = Dory2Kernels::new(&gpu).unwrap();

        for (label, cfg, w, is_toy) in [("toy", &toy, &toy_w, true), ("real", &real, &real_w, false)] {
            let n = MAX_VERIFY;
            let (s_len, t_len) = state_lens(cfg);
            let init_state = rng.vec(s_len, 0.3);
            let init_tail = rng.vec(t_len, 1.0);
            let proj: Vec<GdpProjF32> = (0..n)
                .map(|_| if is_toy { cpu_gdp_project(w, &rng.vec(cfg.n_embd, 1.0)) } else { random_proj(cfg, &mut rng) })
                .collect();

            let mut gproj_v = Vec::with_capacity(n * gdp_proj_stride(cfg));
            for p in &proj {
                gproj_v.extend_from_slice(&p.v);
                gproj_v.extend_from_slice(&p.k);
                gproj_v.extend_from_slice(&p.q);
                gproj_v.extend_from_slice(&p.z);
                gproj_v.extend_from_slice(&p.a);
                gproj_v.extend_from_slice(&p.b);
            }
            let hv = cfg.gdp_val_heads;
            let vd = hv * cfg.gdp_val_dim;
            let m = cfg.gdp_householder;
            let gproj = upload(&gpu, &gproj_v);
            let conv_w = upload(&gpu, &w.conv);
            let ssm_a = upload(&gpu, &w.ssm_a);
            let dt_bias = upload(&gpu, &w.dt_bias);
            let norm_w = upload(&gpu, &w.norm);

            let live_snap = GdpStateBufs::new(&gpu, cfg).unwrap();
            let hist = GdpHistBufs::new(&gpu, cfg).unwrap();
            gpu.write_buf(&live_snap.state, bytemuck::cast_slice(&init_state)).unwrap();
            gpu.write_buf(&live_snap.conv_tail, bytemuck::cast_slice(&init_tail)).unwrap();
            let conv = nan_buf(&gpu, n * cfg.conv_dim());
            let decay = nan_buf(&gpu, n * hv);
            let beta = nan_buf(&gpu, n * m * hv);
            let o = nan_buf(&gpu, n * vd);
            let out = nan_buf(&gpu, n * vd);
            let ops_snap = vec![
                k.conv_snap(&gpu, &gproj, &conv_w, &live_snap.conv_tail, &conv, &hist.tail_hist).unwrap(),
                k.prep(&gpu, &conv, &gproj, &ssm_a, &dt_bias, &decay, &beta).unwrap(),
                k.recur_snap(&gpu, &conv, &decay, &beta, &live_snap.state, &o, &hist.state_hist).unwrap(),
                k.gate_norm(&gpu, &o, &gproj, &norm_w, &out).unwrap(),
            ];
            let frame_n = GdpFrame::new(cfg, n, false);
            let items_snap: Vec<Item> = ops_snap.iter().map(|op| op.item(&frame_n)).collect();
            gpu.run_items(&items_snap, 1).unwrap();

            for slot in 0..SPEC_HIST_SLOTS {
                let len = slot + 1;
                let restored = GdpStateBufs::new(&gpu, cfg).unwrap();
                gpu.run_items(&hist.restore_slot_items(slot, &restored), 1).unwrap();

                let ref_st = GdpStateBufs::new(&gpu, cfg).unwrap();
                gpu.write_buf(&ref_st.state, bytemuck::cast_slice(&init_state)).unwrap();
                gpu.write_buf(&ref_st.conv_tail, bytemuck::cast_slice(&init_tail)).unwrap();
                let r_ref = rig(&gpu, &k, cfg, w, &proj[..len], &ref_st);
                r_ref.run(&gpu);

                assert_eq!(
                    read(&gpu, &restored.state, s_len),
                    read(&gpu, &ref_st.state, s_len),
                    "{label}: slot {slot} state mismatch vs {len}-token run"
                );
                assert_eq!(
                    read(&gpu, &restored.conv_tail, t_len),
                    read(&gpu, &ref_st.conv_tail, t_len),
                    "{label}: slot {slot} conv_tail mismatch vs {len}-token run"
                );
            }
        }
    }

    /// On Intel Xe2/Xe3 XMX (`f16_m == 8`), verify OP 13 across all three weight formats (`BF16`,
    /// `Q8_0`, `Q4_1`), both layouts (`W_TRANS` 0 and 1, single- and multi-matrix), all tile widths
    /// (`SPEC_BN` 8/16/32/64/128), non-aligned token/row boundaries, and all F32/packed-F16 epilogues
    /// against the scalar `DORY2_NO_XMX=1` kernel.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn xmx_op13_all_formats_layouts_and_epilogues_match_scalar() {
        let Some(gpu) = maybe_gpu() else { return };
        if gpu.coopmat.f16_m != 8 {
            eprintln!("skip: not an 8x16x16 F16 cooperative-matrix device (f16_m={})", gpu.coopmat.f16_m);
            return;
        }
        assert!(kernels::dory2::use_dory2_xmx(&gpu), "XMX OP 13 must be selected by default on f16_m=8");

        let mut rng = Rng(42);
        let dummy = gpu.alloc(16).unwrap();
        let (k, rows) = (96usize, 96usize); // multiples of 32; 96 rows exercises 2 BM=64 tiles with a 32-row boundary!
        let n_max = 133usize; // exercises BN=128 + boundary tokens
        let raw_f32 = rng.vec(rows * k, 0.5);
        let raw_bf16_u16: Vec<u16> = raw_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let raw_bf16: &[u8] = bytemuck::cast_slice(&raw_bf16_u16);
        let tr_bf16 = transpose_bf16_bytes(raw_bf16, rows, k);

        let upload_bytes = |bytes: &[u8]| -> Buf {
            let b = gpu.alloc(bytes.len().max(16).next_multiple_of(4) as u64).unwrap();
            if !bytes.is_empty() {
                gpu.write_buf(&b, bytes).unwrap();
            }
            b
        };
        let x_f16: Vec<u16> = rng.vec(n_max * k, 0.75).iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let x_buf = upload_bytes(bytemuck::cast_slice(&x_f16));
        let tab_v = rng.vec(rows + 16, 1.25);
        let tab_buf = upload(&gpu, &tab_v);
        let init_o0 = rng.vec(n_max * rows, 0.4);

        for wfmt in [Wfmt::Bf16, Wfmt::Q8_0, Wfmt::Q4_1] {
            let wf = wfmt as u32;
            for (wt, s1) in [(0u32, 1u32), (0, 0), (1, 1)] {
                let (w0_b, p0_b, w1_b, p1_b, r_arr) = if wt == 1 {
                    let (cb, pb) = match wfmt {
                        Wfmt::Bf16 => (tr_bf16.clone(), Vec::new()),
                        _ => quantize_bf16_bytes(&tr_bf16, k, rows, wfmt),
                    };
                    (upload_bytes(&cb), upload_bytes(&pb), upload_bytes(&[]), upload_bytes(&[]), [rows as u32; 5])
                } else if s1 == 1 {
                    let (cb, pb) = match wfmt {
                        Wfmt::Bf16 => (raw_bf16.to_vec(), Vec::new()),
                        _ => quantize_bf16_bytes(raw_bf16, rows, k, wfmt),
                    };
                    (upload_bytes(&cb), upload_bytes(&pb), upload_bytes(&[]), upload_bytes(&[]), [rows as u32; 5])
                } else {
                    // Two split matrices: 32 rows + 64 rows = 96 rows
                    let split_b = 32 * k * 2;
                    let (c0, p0) = match wfmt {
                        Wfmt::Bf16 => (raw_bf16[..split_b].to_vec(), Vec::new()),
                        _ => quantize_bf16_bytes(&raw_bf16[..split_b], 32, k, wfmt),
                    };
                    let (c1, p1) = match wfmt {
                        Wfmt::Bf16 => (raw_bf16[split_b..].to_vec(), Vec::new()),
                        _ => quantize_bf16_bytes(&raw_bf16[split_b..], 64, k, wfmt),
                    };
                    (upload_bytes(&c0), upload_bytes(&p0), upload_bytes(&c1), upload_bytes(&p1), [32, 96, 96, 96, 96])
                };

                for &(mode, flags, n, bn) in &[
                    (MM_PLAIN_F32, 0u32, 20usize, 16u32),
                    (MM_PLAIN_F32, 0, 20, 32),
                    (MM_PLAIN_F32, 0, 77, 64),
                    (MM_PLAIN_F32, 0, 133, 128),
                    (MM_PLAIN_F32, 0, 6, 8),
                    (MM_RELU2_OUT, 0, 37, 32),
                    (MM_SCALE_OUT, 0, 37, 64),
                    (MM_ADD_TO_Y, 0, 37, 128),
                    (MM_RESID_ADD, MM_FLAG_GATED, 37, 64),
                    (MM_SPLIT3_F32, 0, 20, 32),
                ] {
                    if mode == MM_SPLIT3_F32 && !(wt == 0 && s1 == 0) {
                        continue;
                    }
                    let o0_x = upload(&gpu, &init_o0[..n * rows]);
                    let o1_x = nan_buf(&gpu, n * rows);
                    let o2_x = nan_buf(&gpu, n * rows);
                    let hdr = format!("#define OP 13\n#define WFMT {wf}u\n#define W_TRANS {wt}u\n#define SPEC_BN {bn}u\n#define SINGLE_MAT {s1}u\n");
                    let bufs_x = [&w0_b, &w1_b, &dummy, &dummy, &dummy, &dummy, &p0_b, &p1_b, &dummy, &dummy, &dummy, &dummy, &x_buf, &tab_buf, &o0_x, &o1_x, &o2_x];
                    let pipe_x = kernels::dory2::pipe(&gpu, &hdr, &bufs_x, std::mem::size_of::<MmPush>() as u32).unwrap();
                    let r_pc = if mode == MM_SPLIT3_F32 { [32, 64, 96, 96, 96] } else { r_arr };
                    let pc = MmPush { n: n as u32, k: k as u32, total_rows: rows as u32, mode, tab_off: 4, flags, r: r_pc, tok0: 0 };
                    gpu.run_items(&[Item::Dispatch3(&pipe_x, bytemuck::bytes_of(&pc), (n as u32).div_ceil(bn), (rows as u32).div_ceil(MM_BM), 1, true)], 1).unwrap();

                    // Scalar reference (`Op13Engine::Scalar`; for bn=128 scalar uses bn=64).
                    let o0_s = upload(&gpu, &init_o0[..n * rows]);
                    let o1_s = nan_buf(&gpu, n * rows);
                    let o2_s = nan_buf(&gpu, n * rows);
                    let bn_s = bn.min(64);
                    let hdr_s = format!("#define OP 13\n#define WFMT {wf}u\n#define W_TRANS {wt}u\n#define SPEC_BN {bn_s}u\n#define SINGLE_MAT {s1}u\n");
                    let bufs_s = [&w0_b, &w1_b, &dummy, &dummy, &dummy, &dummy, &p0_b, &p1_b, &dummy, &dummy, &dummy, &dummy, &x_buf, &tab_buf, &o0_s, &o1_s, &o2_s];
                    let pipe_s = kernels::dory2::pipe_for_engine(
                        &gpu,
                        &hdr_s,
                        &bufs_s,
                        std::mem::size_of::<MmPush>() as u32,
                        kernels::dory2::Op13Engine::Scalar,
                    )
                    .unwrap();
                    gpu.run_items(&[Item::Dispatch3(&pipe_s, bytemuck::bytes_of(&pc), (n as u32).div_ceil(bn_s), (rows as u32).div_ceil(MM_BM), 1, true)], 1).unwrap();

                    let tag = format!("wf={wf} wt={wt} s1={s1} mode={mode} bn={bn} n={n}");
                    if matches!(mode, MM_RELU2_OUT | MM_SCALE_OUT | MM_ADD_TO_Y) {
                        let (bx, bs) = if mode == MM_ADD_TO_Y { (&o1_x, &o1_s) } else { (&o0_x, &o0_s) };
                        let mut ux = vec![0u16; n * rows];
                        let mut us = vec![0u16; n * rows];
                        gpu.read_buf_at(bx, 0, bytemuck::cast_slice_mut(&mut ux)).unwrap();
                        gpu.read_buf_at(bs, 0, bytemuck::cast_slice_mut(&mut us)).unwrap();
                        let fx: Vec<f32> = ux.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
                        let fs: Vec<f32> = us.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
                        let d = max_abs_diff(&tag, &fx, &fs);
                        assert!(d <= 2e-2, "{tag}: f16 max diff {d:e}");
                    } else if mode == MM_SPLIT3_F32 {
                        for (part, bx, bs, len) in [("p0", &o0_x, &o0_s, n * 32), ("p1", &o1_x, &o1_s, n * 32), ("p2", &o2_x, &o2_s, n * 32)] {
                            let d = max_abs_diff(&format!("{tag}/{part}"), &read(&gpu, bx, len), &read(&gpu, bs, len));
                            assert!(d <= 1e-2, "{tag}/{part}: max diff {d:e}");
                        }
                    } else {
                        let d = max_abs_diff(&tag, &read(&gpu, &o0_x, n * rows), &read(&gpu, &o0_s, n * rows));
                        assert!(d <= 1e-2, "{tag}: max diff {d:e}");
                    }
                }
            }
        }
    }
}
