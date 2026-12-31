//! Native FP32 GPU engine for SpeechBrain **ECAPA-TDNN** speaker embeddings (Voice ID): Vulkan
//! on Linux (AMD RDNA Strix Point / Radeon 890M, RDNA dGPUs, Intel Xe) and Metal on Apple
//! Silicon, both through the `vk` GPU shim; the counterpart of `crates/cuda/src/voice_id.rs`.
//!
//! Mirrors `model::speaker_embedding::ecapa::EcapaTdnn` op for op: every Conv1d is a tiled FP32
//! GEMM whose X-tile loader gathers its activations where they live ([`XSrc`]: reflect-padded
//! im2col of a widened kernel, the Res2Net chaining add and pass-through rows, the ASP global
//! context's broadcast mean / std vectors) and whose epilogue applies bias and the folded
//! BatchNorm1d / ReLU / Tanh, so no im2col, add or broadcast pass ever touches memory. The SE
//! block, the statistics pooling, `mean_var_norm_emb` + L2 and the SpeechBrain fbank frontend are
//! dedicated kernels (`crates/vk/shaders/voice_id_ops.comp` and `voice_id_fbank.comp`). Weights
//! are k-block repacked at
//! load ([`EcapaVk::load`], see `repack_k_blocks`) and short clips split K across workgroups,
//! both so the weight stream keeps DRAM busy. Everything lives in one FP32 arena buffer: one
//! pipeline per op (11), each dispatch only varies push constants.
//!
//! No tensor cores: the GPU embedding agrees with the CPU engine to ~1e-6 (cosine `1.0`), far
//! inside the identification thresholds.

#![cfg(feature = "vulkan")]

use crate::safetensors::Safetensors;
use crate::speaker_embedding::fbank::{LOG_AMIN, TOP_DB};
use crate::speaker_embedding::{FbankFrontend, SpeakerEmbeddingConfig};
use anyhow::{Context as _, Result, ensure};
use kernels::voice_id::*;
use std::path::Path;
use vk::{Buf, Gpu, Item, Pipe};

/// Clips up to this length run as one fbank + ECAPA pass; longer clips use non-overlapping
/// [`WINDOW_SECS`] windows, averaged and re-normalized (as the CPU and CUDA engines do).
pub const SINGLE_PASS_SECS: usize = 30;
pub const WINDOW_SECS: usize = 15;
pub const SAMPLE_RATE: usize = 16_000;

const FLAG_RELU: u32 = 1;
const FLAG_TANH: u32 = 2;
const FLAG_BN: u32 = 4;
const GIB: f64 = (1u64 << 30) as f64;

/// Folded BatchNorm1d `(scale, shift)` arena offsets.
type VBn = (u32, u32);

/// How a GEMM gathers its activations (the shader's `a5` modes; see `vi_x` in `voice_id_ops.comp`).
#[derive(Clone, Copy)]
struct XSrc {
    mode: u32,
    /// Secondary base (modes 1-3), pre-offset to the conv's rows.
    aux: u32,
    /// Row boundary (1), channel count (3) or kernel width (4).
    a4: u32,
    /// Frame-major feature count (4).
    a7: u32,
    /// Dilation | pad << 8 (4).
    bits: u32,
}

/// Rows of `x [K, N]`.
const X_PLAIN: XSrc = XSrc { mode: 0, aux: 0, a4: 0, a7: 0, bits: 0 };

/// Conv1d `[c_out, c_in * k]` weights + bias arena offsets, optional folded BN.
struct VConv {
    w: u32,
    bias: u32,
    bn: Option<VBn>,
    c_in: usize,
    c_out: usize,
    k: usize,
    d: usize,
    pad: usize,
}

struct VSeBlock {
    tdnn1: VConv,
    res2net: Vec<VConv>,
    scale: usize,
    tdnn2: VConv,
    se_conv1: VConv,
    se_conv2: VConv,
    channels: usize,
}

/// Arena float offsets of the fbank tables and the network scratch.
#[derive(Clone, Copy)]
struct Offs {
    window: u32,
    cos: u32,
    sin: u32,
    mel_fb: u32,
    ranges: u32,
    frame_max: u32,
    pcm: u32,
    nlc: u32,
    h1: u32,
    r2: u32,
    h2: u32,
    /// tdnn2 output (its input rows 0..part live in `h2`, so it cannot write there).
    h3: u32,
    cat: u32,
    mfa_out: u32,
    attn: u32,
    scores: u32,
    /// ASP per-channel `[mean; std]`, gathered straight by the attention GEMM.
    vec_c4: u32,
    vec_e: u32,
    se_h: u32,
    pooled: u32,
    raw: u32,
    emb: u32,
    /// Split-K partials `[S][M][N]`: [`VI_PART_FLOATS`] floats, so `S * M * N <= VI_PART_FLOATS`.
    part: u32,
}

/// Split-K partials capacity in floats (32 MiB of scratch).
const VI_PART_FLOATS: usize = 8 << 20;
/// Split-K is used only for clips up to this many frames.
const VI_PART_MAX_T: usize = 2048;

/// Host-side arena builder: `push` weights/tables (uploaded once), then `reserve` scratch.
struct Arena {
    data: Vec<f32>,
}

impl Arena {
    /// Every region starts on a 4-float boundary (the GEMM reads weights as vec4).
    fn align4(&mut self) {
        self.data.resize((self.data.len() + 3) & !3, 0.0);
    }

    fn push(&mut self, v: &[f32]) -> Result<u32> {
        self.align4();
        let off = self.data.len();
        ensure!(off <= u32::MAX as usize, "voice id arena exceeds 2^32 floats");
        self.data.extend_from_slice(v);
        Ok(off as u32)
    }

    fn reserve(&mut self, n: usize) -> Result<u32> {
        self.align4();
        let off = self.data.len();
        ensure!(off <= u32::MAX as usize, "voice id arena exceeds 2^32 floats");
        self.data.resize(off + n.max(1), 0.0);
        Ok(off as u32)
    }

    fn static_len(&self) -> usize {
        self.data.len()
    }
}

fn conv_pad(k: usize, d: usize) -> usize {
    (k - 1) * d / 2
}

fn read_exact_f32(st: &Safetensors, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = st.read_f32(name).with_context(|| format!("read {name}"))?;
    ensure!(v.len() == len, "{name}: {} values, expected {len}", v.len());
    ensure!(v.iter().all(|x| x.is_finite()), "{name}: non-finite values");
    Ok(v)
}

/// Repack `[rows, K]` weights into contiguous 16-wide k blocks (`[k / 16][row][k % 16]`, the
/// last block zero-padded): a GEMM k-step then reads one contiguous `rows x 64 B` chunk instead of
/// one 64-byte strip out of each of `rows` DRAM pages.
fn repack_k_blocks(w: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let blocks = k.div_ceil(16);
    let mut out = vec![0.0f32; rows * blocks * 16];
    for r in 0..rows {
        for (i, &v) in w[r * k..(r + 1) * k].iter().enumerate() {
            out[(i / 16 * rows + r) * 16 + i % 16] = v;
        }
    }
    out
}

fn load_bn(st: &Safetensors, prefix: &str, channels: usize, arena: &mut Arena) -> Result<VBn> {
    let weight = read_exact_f32(st, &format!("{prefix}.weight"), channels)?;
    let bias = read_exact_f32(st, &format!("{prefix}.bias"), channels)?;
    let mean = read_exact_f32(st, &format!("{prefix}.running_mean"), channels)?;
    let var = read_exact_f32(st, &format!("{prefix}.running_var"), channels)?;
    const BN_EPS: f32 = 1e-5;
    let mut scale = Vec::with_capacity(channels);
    let mut shift = Vec::with_capacity(channels);
    for c in 0..channels {
        ensure!(var[c] >= 0.0, "{prefix}.running_var[{c}] is negative");
        let s = weight[c] / (var[c] + BN_EPS).sqrt();
        scale.push(s);
        shift.push(bias[c] - mean[c] * s);
    }
    Ok((arena.push(&scale)?, arena.push(&shift)?))
}

fn load_conv(
    st: &Safetensors,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    k: usize,
    d: usize,
    bn_prefix: Option<&str>,
    arena: &mut Arena,
) -> Result<VConv> {
    let w = read_exact_f32(st, &format!("{prefix}.weight"), c_out * c_in * k)?;
    let bias = read_exact_f32(st, &format!("{prefix}.bias"), c_out)?;
    let w = repack_k_blocks(&w, c_out, c_in * k);
    let bn = match bn_prefix {
        Some(b) => Some(load_bn(st, b, c_out, arena)?),
        None => None,
    };
    Ok(VConv { w: arena.push(&w)?, bias: arena.push(&bias)?, bn, c_in, c_out, k, d, pad: conv_pad(k, d) })
}

/// Recorded dispatch list for one GPU pass (one submission via `run_items`). A step flagged
/// `nb` is dispatched without the preceding barrier (it only reads memory nothing writes).
struct Rec<'a> {
    pipes: &'a [Pipe],
    steps: Vec<(u32, PcVi, u32, u32, bool)>,
}

impl<'a> Rec<'a> {
    fn new(pipes: &'a [Pipe]) -> Self {
        Self { pipes, steps: Vec::new() }
    }

    fn push(&mut self, op: u32, pc: PcVi, gx: u32, gy: u32) {
        self.steps.push((op, pc, gx.max(1), gy.max(1), false));
    }

    fn push_nb(&mut self, op: u32, pc: PcVi, gx: u32) {
        self.steps.push((op, pc, gx.max(1), 1, true));
    }

    fn flush(&mut self, gpu: &Gpu) -> Result<()> {
        if self.steps.is_empty() {
            return Ok(());
        }
        let items: Vec<Item> = self
            .steps
            .iter()
            .map(|(op, pc, gx, gy, nb)| {
                let pipe = &self.pipes[*op as usize];
                let push = bytemuck::bytes_of(pc);
                if *nb || *gy > 1 {
                    Item::Dispatch2(pipe, push, *gx, (*gy).max(1), !*nb)
                } else {
                    Item::Dispatch(pipe, push, *gx)
                }
            })
            .collect();
        gpu.run_items(&items, 1)?;
        self.steps.clear();
        Ok(())
    }
}

pub struct EcapaVk {
    arena: Buf,
    pipes: Vec<Pipe>,
    arena_floats: usize,
    o: Offs,
    n_mels: usize,
    embedding_dim: usize,
    std_norm: bool,
    glob_std_len: usize,
    max_t: usize,
    block0: VConv,
    se_blocks: Vec<VSeBlock>,
    mfa: VConv,
    asp_tdnn: VConv,
    asp_conv: VConv,
    asp_channels: usize,
    asp_bn: VBn,
    fc: VConv,
    glob_mean: u32,
    glob_std: u32,
    fbank_n_fft: usize,
    fbank_n_bins: usize,
    fbank_hop: usize,
    /// `(BN, BT)` of the GEMM tile this device's pipelines were specialized with.
    gemm_tile: (u32, u32),
}

impl EcapaVk {
    /// Load and SHA-256-verify the checkpoint on `gpu` (see `SpeakerEmbeddingConfig::from_dir`).
    pub fn load(gpu: &Gpu, dir: &Path) -> Result<Self> {
        let cfg = SpeakerEmbeddingConfig::from_dir(dir)?
            .with_context(|| format!("not an ecapa_tdnn_speaker checkpoint: {}", dir.display()))?;
        cfg.verify_weights_sha256(dir)?;
        ensure!(cfg.global_context, "ECAPA GPU engine requires global_context ASP (the default checkpoint)");
        ensure!(cfg.channels.len() == 5, "ECAPA GPU engine expects 4 ECAPA blocks + MFA (channels.len() == 5)");
        ensure!(cfg.res2net_scale >= 2 && cfg.channels[1] % cfg.res2net_scale == 0, "res2net_scale must divide the block channels");
        let c = &cfg.channels;
        let k = &cfg.kernel_sizes;
        let d = &cfg.dilations;
        ensure!(
            c[0] == c[1] && c[2] == c[1] && c[3] == c[1],
            "ECAPA blocks must share one channel count (residual add): {:?}",
            c
        );
        let fbank = FbankFrontend::new(&cfg.fbank).context("build ECAPA fbank frontend")?;
        ensure!(fbank.config().norm_type == "sentence", "ECAPA GPU engine requires norm_type = sentence");
        let n_fft = cfg.fbank.n_fft;
        let n_bins = n_fft / 2 + 1;
        ensure!(n_fft <= 512, "ECAPA GPU fbank requires n_fft <= 512, got {n_fft}");
        ensure!(n_bins <= 256 && cfg.n_mels <= 256, "ECAPA GPU fbank requires n_bins and n_mels <= 256");
        let st = Safetensors::open_dir(dir)?;

        let mut arena = Arena { data: Vec::new() };
        let block0 = load_conv(&st, "blocks.0.conv.conv", cfg.n_mels, c[0], k[0], d[0], None, &mut arena)?;
        let block0 = VConv { bn: Some(load_bn(&st, "blocks.0.norm.norm", c[0], &mut arena)?), ..block0 };
        let mut se_blocks = Vec::with_capacity(c.len() - 2);
        for b in 1..c.len() - 1 {
            let p = format!("blocks.{b}");
            let tdnn1 = load_conv(&st, &format!("{p}.tdnn1.conv.conv"), c[b - 1], c[b], 1, 1, Some(&format!("{p}.tdnn1.norm.norm")), &mut arena)?;
            let part = c[b] / cfg.res2net_scale;
            let mut res2net = Vec::with_capacity(cfg.res2net_scale - 1);
            for j in 0..cfg.res2net_scale - 1 {
                let q = format!("{p}.res2net_block.blocks.{j}");
                res2net.push(load_conv(
                    &st,
                    &format!("{q}.conv.conv"),
                    part,
                    part,
                    k[b],
                    d[b],
                    Some(&format!("{q}.norm.norm")),
                    &mut arena,
                )?);
            }
            let tdnn2 = load_conv(&st, &format!("{p}.tdnn2.conv.conv"), c[b], c[b], 1, 1, Some(&format!("{p}.tdnn2.norm.norm")), &mut arena)?;
            let se_conv1 = load_conv(&st, &format!("{p}.se_block.conv1.conv"), c[b], cfg.se_channels, 1, 1, None, &mut arena)?;
            let se_conv2 = load_conv(&st, &format!("{p}.se_block.conv2.conv"), cfg.se_channels, c[b], 1, 1, None, &mut arena)?;
            se_blocks.push(VSeBlock { tdnn1, res2net, scale: cfg.res2net_scale, tdnn2, se_conv1, se_conv2, channels: c[b] });
        }
        let last = c.len() - 1;
        let mfa_in = c[last - 1] * (c.len() - 2);
        let mfa = load_conv(&st, "mfa.conv.conv", mfa_in, c[last], k[last], d[last], Some("mfa.norm.norm"), &mut arena)?;
        let c4 = c[last];
        let asp_tdnn = load_conv(&st, "asp.tdnn.conv.conv", 3 * c4, cfg.attention_channels, 1, 1, Some("asp.tdnn.norm.norm"), &mut arena)?;
        let asp_conv = load_conv(&st, "asp.conv.conv", cfg.attention_channels, c4, 1, 1, None, &mut arena)?;
        let asp_bn = load_bn(&st, "asp_bn.norm", 2 * c4, &mut arena)?;
        let fc = load_conv(&st, "fc.conv", 2 * c4, cfg.embedding_dim, 1, 1, None, &mut arena)?;
        let glob_mean_v = read_exact_f32(&st, "mean_var_norm_emb.glob_mean", cfg.embedding_dim)?;
        let std_norm = cfg.fbank.std_norm;
        let (glob_std_v, glob_std_len) = if st.contains("mean_var_norm_emb.glob_std") {
            let v = st.read_f32("mean_var_norm_emb.glob_std")?;
            ensure!(v.len() == 1 || v.len() == cfg.embedding_dim, "mean_var_norm_emb.glob_std len {} must be 1 or {}", v.len(), cfg.embedding_dim);
            ensure!(v.iter().all(|x| x.is_finite()) && (!std_norm || v.iter().all(|x| *x != 0.0)), "mean_var_norm_emb.glob_std invalid");
            let n = v.len();
            (v, n)
        } else {
            ensure!(!std_norm, "missing mean_var_norm_emb.glob_std with fbank.std_norm = true");
            (vec![1.0], 1)
        };
        let glob_mean = arena.push(&glob_mean_v)?;
        let glob_std = arena.push(&glob_std_v)?;

        // fbank tables (the same tables the CPU frontend uses, as FP32 + u32 ranges).
        let (window, cos_tab, sin_tab, mel_fb, mel_ranges, tables_bins) = fbank.tables();
        ensure!(tables_bins == n_bins, "fbank n_bins mismatch");
        let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let ranges_f: Vec<f32> = mel_ranges
            .iter()
            .flat_map(|&(lo, hi)| [f32::from_bits(lo as u32), f32::from_bits(hi as u32)])
            .collect();
        let window_off = arena.push(window)?;
        // The fbank DFT reads one sample row across all bins at a time, so store the cos/sin
        // tables transposed as `[n_fft][n_bins]` for bin-consecutive (coalesced) loads.
        let transpose = |v: &[f32], bins: usize, nfft: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; bins * nfft];
            for s in 0..nfft {
                for k in 0..bins {
                    out[s * bins + k] = v[k * nfft + s];
                }
            }
            out
        };
        let cos = arena.push(&transpose(&to_f32(cos_tab), n_bins, n_fft))?;
        let sin = arena.push(&transpose(&to_f32(sin_tab), n_bins, n_fft))?;
        let mel_fb = arena.push(mel_fb)?;
        let ranges = arena.push(&ranges_f)?;

        // Scratch for the largest single-pass clip.
        let max_t = SINGLE_PASS_SECS * SAMPLE_RATE / 160 + 1;
        let c1 = c[1];
        let mut r = |n: usize| arena.reserve(n);
        let frame_max = r(max_t)?;
        let pcm = r(SINGLE_PASS_SECS * SAMPLE_RATE)?;
        let nlc = r(max_t * cfg.n_mels)?;
        let o = Offs {
            window: window_off,
            cos,
            sin,
            mel_fb,
            ranges,
            frame_max,
            pcm,
            nlc,
            h1: r(c1 * max_t)?,
            r2: r(c1 * max_t)?,
            h2: r(c1 * max_t)?,
            h3: r(c1 * max_t)?,
            cat: r(c1 * (c.len() - 2) * max_t)?,
            mfa_out: r(c4 * max_t)?,
            attn: r(cfg.attention_channels * max_t)?,
            scores: r(c4 * max_t)?,
            vec_c4: r(2 * c4)?,
            vec_e: r(c1)?,
            se_h: r(cfg.se_channels)?,
            pooled: r(2 * c4)?,
            raw: r(cfg.embedding_dim)?,
            emb: r(cfg.embedding_dim)?,
            part: r(VI_PART_FLOATS)?,
        };
        let static_len = arena.static_len();
        let arena_floats = arena.data.len();
        let arena_buf = gpu.alloc(arena_floats as u64 * 4).context("alloc voice id arena")?;
        gpu.write_buf(&arena_buf, bytemuck::cast_slice(&arena.data[..static_len]))?;
        drop(arena);
        let mut pipes = Vec::with_capacity(10);
        for op in 0..=VI_OP_FBANK_NORM {
            pipes.push(pipe_vi_op(gpu, op, &arena_buf)?);
        }
        Ok(Self {
            arena: arena_buf,
            pipes,
            arena_floats,
            o,
            n_mels: cfg.n_mels,
            embedding_dim: cfg.embedding_dim,
            std_norm,
            glob_std_len,
            max_t,
            block0,
            se_blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            asp_channels: c4,
            asp_bn,
            fc,
            glob_mean,
            glob_std,
            fbank_n_fft: n_fft,
            fbank_n_bins: n_bins,
            fbank_hop: cfg.fbank.hop_length,
            gemm_tile: {
                let (bn, bt, _) = vi_gemm_tile(gpu);
                (bn, bt)
            },
        })
    }

    /// GPU bytes held (the single arena: weights, tables and scratch).
    pub fn device_bytes(&self) -> usize {
        self.arena_floats * 4
    }

    pub fn memory_gib(&self) -> f64 {
        self.device_bytes() as f64 / GIB
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Largest clip (samples) handled by one GPU pass; longer clips are windowed.
    pub fn single_pass_samples(&self) -> usize {
        SINGLE_PASS_SECS * SAMPLE_RATE
    }

    fn read_f32(&self, gpu: &Gpu, off: u32, len: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; len];
        gpu.read_buf_at(&self.arena, off as u64 * 4, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    /// SpeechBrain fbank on the GPU: `pcm_16k` -> post-`mean_var_norm` features `[t, n_mels]`
    /// written into the arena's `nlc` region; returns `t`.
    fn fbank_gpu(&self, gpu: &Gpu, pcm_16k: &[f32]) -> Result<usize> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(
            pcm_16k.len() <= SINGLE_PASS_SECS * SAMPLE_RATE,
            "fbank clip {} samples exceeds the {} single-pass window",
            pcm_16k.len(),
            SINGLE_PASS_SECS * SAMPLE_RATE
        );
        let n_frames = 1 + pcm_16k.len() / self.fbank_hop;
        ensure!(n_frames <= self.max_t, "fbank frames {n_frames} exceed max_t {}", self.max_t);
        let o = &self.o;
        gpu.write_buf_at(&self.arena, o.pcm as u64 * 4, bytemuck::cast_slice(pcm_16k))?;
        let mut rec = Rec::new(&self.pipes);
        rec.push(
            VI_OP_FBANK_DB,
            PcVi {
                a: [
                    pcm_16k.len() as u32,
                    self.fbank_hop as u32,
                    self.fbank_n_fft as u32,
                    self.fbank_n_bins as u32,
                    self.n_mels as u32,
                    n_frames as u32,
                    0,
                    0,
                ],
                o: [o.pcm, o.window, o.cos, o.sin, o.mel_fb, o.nlc, o.frame_max, o.ranges],
                f0: LOG_AMIN,
                f1: 0.0,
            },
            n_frames.div_ceil(VI_FBANK_NF as usize) as u32,
            1,
        );
        rec.push(
            VI_OP_FBANK_NORM,
            PcVi {
                a: [n_frames as u32, self.n_mels as u32, u32::from(self.std_norm), 0, 0, 0, 0, 0],
                o: [o.nlc, o.frame_max, 0, 0, 0, 0, 0, 0],
                f0: TOP_DB,
                f1: 0.0,
            },
            self.n_mels as u32,
            1,
        );
        rec.flush(gpu)?;
        Ok(n_frames)
    }

    /// GPU fbank features (`[t, n_mels]`), for parity tests against the CPU frontend.
    #[doc(hidden)]
    pub fn extract_fbank(&self, gpu: &Gpu, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        let t = self.fbank_gpu(gpu, pcm_16k)?;
        Ok((self.read_f32(gpu, self.o.nlc, t * self.n_mels)?, t))
    }

    /// `out = act(conv(x) + bias [+ BN])` as one GEMM (two dispatches when K is split): the
    /// activations are gathered according to `src` inside the GEMM.
    fn conv_into(&self, rec: &mut Rec, cv: &VConv, x: u32, src: XSrc, out: u32, n: usize, flags: u32) -> Result<()> {
        ensure!(n <= self.max_t, "conv_into n={n} exceeds max_t {}", self.max_t);
        let kk = cv.c_in * cv.k;
        ensure!(kk % 4 == 0, "conv K = {kk} is not a multiple of 4");
        // A widened kernel on a channel-major input gathers its reflect-padded im2col rows.
        let src = match (cv.k > 1, src.mode) {
            (true, 0) => XSrc { mode: 5, a4: cv.k as u32, bits: cv.d as u32 | (cv.pad as u32) << 8, ..src },
            (true, 2) => XSrc { mode: 6, a4: cv.k as u32, bits: cv.d as u32 | (cv.pad as u32) << 8, ..src },
            _ => src,
        };
        let (bn_tile, bt) = self.gemm_tile;
        // Split K over S slices when few tiles would leave the GPU mostly idle behind the
        // dependent k-steps (short clips): aim for 64 workgroups within the partials budget.
        let tiles = (n as u32).div_ceil(bt) * (cv.c_out as u32).div_ceil(bn_tile);
        let max_s = ((VI_PART_FLOATS / (cv.c_out.max(1) * n.max(1))) as u32).min(kk.div_ceil(16) as u32).min(16);
        let split = if n <= VI_PART_MAX_T && tiles < 64 { (64 / tiles).clamp(1, max_s.max(1)) } else { 1 };
        let (bn, scale, shift) = match cv.bn {
            Some((sc, sh)) => (flags | FLAG_BN, sc, sh),
            None => (flags, 0, 0),
        };
        // Split slices write raw partials; the reduce applies bias and the activation.
        let (gemm_out, gemm_flags) = if split > 1 { (self.o.part, 0) } else { (out, bn) };
        rec.push(
            VI_OP_GEMM,
            PcVi {
                a: [cv.c_out as u32, n as u32, kk as u32, gemm_flags, src.a4, src.mode, split, src.a7],
                o: [cv.w, x, gemm_out, cv.bias, scale, shift, src.aux, self.o.part],
                f0: 0.0,
                f1: f32::from_bits(src.bits),
            },
            (n as u32).div_ceil(bt) * split,
            (cv.c_out as u32).div_ceil(bn_tile),
        );
        if split > 1 {
            rec.push(
                VI_OP_GEMM_REDUCE,
                PcVi {
                    a: [cv.c_out as u32, n as u32, split, bn, 0, 0, 0, 0],
                    o: [self.o.part, out, cv.bias, scale, shift, 0, 0, 0],
                    f0: 0.0,
                    f1: 0.0,
                },
                ((cv.c_out * n) as u32).div_ceil(VI_WG),
                1,
            );
        }
        Ok(())
    }

    /// In-place ReLU / BN / Tanh on `[c, n]` (`flags`: [`FLAG_RELU`], [`FLAG_TANH`]).
    fn post(&self, rec: &mut Rec, buf: u32, c: usize, n: usize, bn: Option<VBn>, flags: u32) {
        let (scale, shift, f) = match bn {
            Some((s, sh)) => (s, sh, flags | FLAG_BN),
            None => (0, 0, flags),
        };
        rec.push(
            VI_OP_POST,
            PcVi {
                a: [c as u32, n as u32, f, 0, 0, 0, 0, 0],
                o: [buf, scale, shift, 0, 0, 0, 0, 0],
                f0: 0.0,
                f1: 0.0,
            },
            ((c * n) as u32).div_ceil(VI_WG),
            1,
        );
    }

    /// TDNN block: conv -> ReLU -> BN, one GEMM with the fused epilogue.
    fn tdnn_bn(&self, rec: &mut Rec, cv: &VConv, x: u32, src: XSrc, out: u32, n: usize) -> Result<()> {
        self.conv_into(rec, cv, x, src, out, n, FLAG_RELU)
    }

    /// Per-channel (weighted) stats over time; writes `mean[c]` and `std[c]`.
    fn stats(&self, rec: &mut Rec, x: u32, w: Option<u32>, mean: u32, std: u32, c: usize, n: usize) {
        rec.push(
            VI_OP_STATS,
            PcVi {
                a: [c as u32, n as u32, u32::from(w.is_some()), 0, 0, 0, 0, 0],
                o: [x, w.unwrap_or(0), mean, std, 0, 0, 0, 0],
                f0: 0.0,
                f1: 0.0,
            },
            c as u32,
            1,
        );
    }

    fn tap(
        &self,
        gpu: &Gpu,
        rec: &mut Rec,
        taps: &mut Option<&mut Vec<(String, Vec<f32>)>>,
        name: &str,
        off: u32,
        floats: usize,
    ) -> Result<()> {
        let Some(v) = taps.as_deref_mut() else {
            return Ok(());
        };
        rec.flush(gpu)?;
        v.push((name.to_string(), self.read_f32(gpu, off, floats)?));
        Ok(())
    }

    /// Forward post-`mean_var_norm` fbank features `[t, n_mels]` to the L2-normalized embedding.
    pub fn forward_fbank(&self, gpu: &Gpu, fbank_nlc: &[f32], t: usize) -> Result<Vec<f32>> {
        ensure!(fbank_nlc.len() == t * self.n_mels, "fbank shape mismatch: {} != {t} x {}", fbank_nlc.len(), self.n_mels);
        ensure!(fbank_nlc.iter().all(|v| v.is_finite()), "fbank features contain non-finite values");
        gpu.write_buf_at(&self.arena, self.o.nlc as u64 * 4, bytemuck::cast_slice(fbank_nlc))?;
        self.forward_device(gpu, t, None)
    }

    /// Debug taps mirroring `EcapaTdnn::forward_fbank_taps` (engine parity tests).
    #[doc(hidden)]
    pub fn forward_fbank_taps(&self, gpu: &Gpu, fbank_nlc: &[f32], t: usize) -> Result<Vec<(String, Vec<f32>)>> {
        ensure!(fbank_nlc.len() == t * self.n_mels, "fbank shape mismatch: {} != {t} x {}", fbank_nlc.len(), self.n_mels);
        ensure!(fbank_nlc.iter().all(|v| v.is_finite()), "fbank features contain non-finite values");
        gpu.write_buf_at(&self.arena, self.o.nlc as u64 * 4, bytemuck::cast_slice(fbank_nlc))?;
        let mut taps = Vec::new();
        self.forward_device(gpu, t, Some(&mut taps))?;
        Ok(taps)
    }

    /// Network forward on features already resident in the arena's `nlc` region (`[t, n_mels]`).
    fn forward_device(
        &self,
        gpu: &Gpu,
        t: usize,
        mut taps: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> Result<Vec<f32>> {
        ensure!(t >= 1 && t <= self.max_t, "fbank t={t} must be in 1..={}", self.max_t);
        let o = &self.o;
        let tf = t as u32;
        let mut rec = Rec::new(&self.pipes);
        // Block 0: TDNN(k=5) -> ReLU -> BN straight on the frame-major fbank; output becomes `cur`.
        self.tdnn_bn(
            &mut rec,
            &self.block0,
            o.nlc,
            XSrc { mode: 4, aux: 0, a4: self.block0.k as u32, a7: self.n_mels as u32, bits: self.block0.d as u32 | (self.block0.pad as u32) << 8 },
            o.h1,
            t,
        )?;
        self.tap(gpu, &mut rec, &mut taps, "block0", o.h1, self.block0.c_out * t)?;
        let c1 = self.se_blocks[0].channels;
        let mut cur = o.h1;
        for (b, blk) in self.se_blocks.iter().enumerate() {
            self.tdnn_bn(&mut rec, &blk.tdnn1, cur, X_PLAIN, o.h2, t)?;
            if b == 0 {
                self.tap(gpu, &mut rec, &mut taps, "se0.tdnn1", o.h2, blk.channels * t)?;
            }
            // Res2Net: the splits are written straight into r2 rows; s=0 passes through.
            let part = blk.channels / blk.scale;
            // Res2Net: split s=0 passes through (tdnn2 reads those rows of h2 directly);
            // s >= 2 feeds `h2[split s] + r2[split s - 1]` to the conv inside its GEMM.
            if b == 0 {
                // The CPU tap for the pass-through split reads h2's first `part` rows.
                self.tap(gpu, &mut rec, &mut taps, "se0.res2net.0", o.h2, part * t)?;
            }
            for s in 1..blk.scale {
                let dst = o.r2 + (s * part * t) as u32;
                let src = XSrc { mode: 2, aux: dst - (part * t) as u32, ..X_PLAIN };
                let src = if s == 1 { X_PLAIN } else { src };
                self.conv_into(&mut rec, &blk.res2net[s - 1], o.h2 + (s * part * t) as u32, src, dst, t, FLAG_RELU)?;
                if b == 0 {
                    self.tap(gpu, &mut rec, &mut taps, &format!("se0.res2net.{s}"), dst, part * t)?;
                }
            }
            if b == 0 {
                // The CPU tap's first `part` rows are the pass-through split, which the GPU
                // leaves in h2: splice them in so the comparison is like for like.
                if let Some(v) = taps.as_deref_mut() {
                    rec.flush(gpu)?;
                    let mut r2 = self.read_f32(gpu, o.r2, blk.channels * t)?;
                    let head = self.read_f32(gpu, o.h2, part * t)?;
                    r2[..part * t].copy_from_slice(&head);
                    v.push(("se0.r2".to_string(), r2));
                }
            }
            // TDNN2 -> ReLU -> BN on rows `< part` of h2 and the rest of r2; out into h3.
            self.tdnn_bn(&mut rec, &blk.tdnn2, o.r2, XSrc { mode: 1, aux: o.h2, a4: part as u32, ..X_PLAIN }, o.h3, t)?;
            if b == 0 {
                self.tap(gpu, &mut rec, &mut taps, "se0.tdnn2", o.h3, blk.channels * t)?;
            }
            // SE: time mean -> conv1 + ReLU -> conv2 -> sigmoid gain; out = h2 * gain + cur (residual).
            rec.push(
                VI_OP_TIME_MEAN,
                PcVi {
                    a: [blk.channels as u32, tf, 0, 0, 0, 0, 0, 0],
                    o: [o.h3, o.vec_e, 0, 0, 0, 0, 0, 0],
                    f0: 0.0,
                    f1: 0.0,
                },
                blk.channels as u32,
                1,
            );
            if b == 0 {
                self.tap(gpu, &mut rec, &mut taps, "se0.mean", o.vec_e, blk.channels)?;
            }
            self.conv_into(&mut rec, &blk.se_conv1, o.vec_e, X_PLAIN, o.se_h, 1, FLAG_RELU)?;
            if b == 0 {
                self.tap(gpu, &mut rec, &mut taps, "se0.se_h", o.se_h, blk.se_conv1.c_out)?;
            }
            self.conv_into(&mut rec, &blk.se_conv2, o.se_h, X_PLAIN, o.vec_e, 1, 0)?;
            if b == 0 {
                self.tap(gpu, &mut rec, &mut taps, "se0.se", o.vec_e, blk.channels)?;
            }
            let cat_row = o.cat + (b * c1 * t) as u32;
            rec.push(
                VI_OP_SE_SCALE,
                PcVi {
                    a: [blk.channels as u32, tf, 0, 0, 0, 0, 0, 0],
                    o: [o.h3, o.vec_e, cur, cat_row, 0, 0, 0, 0],
                    f0: 0.0,
                    f1: 0.0,
                },
                ((blk.channels * t) as u32).div_ceil(VI_WG),
                1,
            );
            cur = cat_row;
            self.tap(gpu, &mut rec, &mut taps, &format!("se_blocks.{b}"), cat_row, blk.channels * t)?;
        }
        // MFA over concat(blocks 1..=3) -> ReLU -> BN.
        self.tdnn_bn(&mut rec, &self.mfa, o.cat, X_PLAIN, o.mfa_out, t)?;
        self.tap(gpu, &mut rec, &mut taps, "mfa", o.mfa_out, self.mfa.c_out * t)?;
        let c4 = self.asp_channels;
        // ASP: global context [x, mean, std] -> tdnn -> ReLU -> BN -> Tanh -> conv -> softmax_t.
        self.stats(&mut rec, o.mfa_out, None, o.vec_c4, o.vec_c4 + c4 as u32, c4, t);
        // Attention TDNN on the global context [x, mean, std], gathered by the GEMM.
        self.conv_into(
            &mut rec,
            &self.asp_tdnn,
            o.mfa_out,
            XSrc { mode: 3, aux: o.vec_c4, a4: c4 as u32, ..X_PLAIN },
            o.attn,
            t,
            FLAG_RELU | FLAG_TANH,
        )?;
        self.tap(gpu, &mut rec, &mut taps, "asp.attn", o.attn, self.asp_tdnn.c_out * t)?;
        self.conv_into(&mut rec, &self.asp_conv, o.attn, X_PLAIN, o.scores, t, 0)?;
        rec.push(
            VI_OP_SOFTMAX_TIME,
            PcVi {
                a: [c4 as u32, tf, 0, 0, 0, 0, 0, 0],
                o: [o.scores, 0, 0, 0, 0, 0, 0, 0],
                f0: 0.0,
                f1: 0.0,
            },
            c4 as u32,
            1,
        );
        self.tap(gpu, &mut rec, &mut taps, "asp.scores", o.scores, c4 * t)?;
        // Weighted mean / std straight into pooled = [mean; std].
        self.stats(&mut rec, o.mfa_out, Some(o.scores), o.pooled, o.pooled + c4 as u32, c4, t);
        self.tap(gpu, &mut rec, &mut taps, "asp.pooled", o.pooled, 2 * c4)?;
        self.post(&mut rec, o.pooled, 2 * c4, 1, Some(self.asp_bn), 0);
        self.conv_into(&mut rec, &self.fc, o.pooled, X_PLAIN, o.raw, 1, 0)?;
        self.tap(gpu, &mut rec, &mut taps, "fc", o.raw, self.embedding_dim)?;
        rec.push(
            VI_OP_FINALIZE,
            PcVi {
                a: [
                    self.embedding_dim as u32,
                    u32::from(self.std_norm),
                    u32::from(self.glob_std_len == self.embedding_dim),
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                o: [o.raw, self.glob_mean, self.glob_std, o.emb, 0, 0, 0, 0],
                f0: 0.0,
                f1: 0.0,
            },
            1,
            1,
        );
        rec.flush(gpu)?;
        let out = self.read_f32(gpu, o.emb, self.embedding_dim)?;
        // The tap path is a debug bisection aid and returns whatever the network produced.
        if taps.is_none() {
            ensure!(out.iter().all(|v| v.is_finite()), "GPU embedding contains non-finite values");
        }
        Ok(out)
    }

    /// Embed 16 kHz mono PCM (`[-1, 1]`), L2-normalized; clips over 30 s use 15 s windows
    /// averaged and re-normalized (as `EcapaTdnn::embed_16k`).
    pub fn embed_16k(&self, gpu: &Gpu, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(pcm_16k.iter().all(|v| v.is_finite()), "PCM contains non-finite samples");
        if pcm_16k.len() <= SINGLE_PASS_SECS * SAMPLE_RATE {
            let t = self.fbank_gpu(gpu, pcm_16k)?;
            return self.forward_device(gpu, t, None);
        }
        let window = WINDOW_SECS * SAMPLE_RATE;
        let mut acc = vec![0f32; self.embedding_dim];
        let mut n = 0usize;
        for chunk in pcm_16k.chunks(window) {
            if n > 0 && chunk.len() < SAMPLE_RATE {
                break;
            }
            let t = self.fbank_gpu(gpu, chunk)?;
            let emb = self.forward_device(gpu, t, None)?;
            for (a, e) in acc.iter_mut().zip(&emb) {
                *a += *e;
            }
            n += 1;
        }
        ensure!(n > 0, "no ECAPA windows extracted");
        let inv = 1.0 / n as f32;
        let mut norm = 0f64;
        for a in &mut acc {
            *a *= inv;
            norm += (*a as f64) * (*a as f64);
        }
        let inv_n = (norm.max(0.0)).sqrt().recip() as f32;
        for a in &mut acc {
            *a *= inv_n;
        }
        Ok(acc)
    }
}
