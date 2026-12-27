//! Native FP32 CUDA engine for SpeechBrain **ECAPA-TDNN** speaker embeddings (Voice ID).
//!
//! Mirrors `model::speaker_embedding::ecapa::EcapaTdnn` op for op: the SpeechBrain fbank
//! frontend stays on the CPU (`FbankFrontend`, ~30 ms per 30 s clip, validated to 3e-5
//! against SpeechBrain), and this engine runs the network on the GPU in FP32 with zero cuBLAS
//! (`crates/cuda/cu/voice_id_ops.cu`). Every Conv1d is an im2col with PyTorch reflect padding
//! followed by a tiled FP32 GEMM on the weights in their `[c_out, c_in * k]` layout verbatim;
//! BatchNorm1d is pre-folded to `x * scale + shift`; ReLU, Tanh, the SE block, the Res2Net
//! chaining adds, the global-context attentive statistics pooling and the final
//! `mean_var_norm_emb` + L2 normalization are small dedicated kernels. Reductions use FP32
//! tree sums where the CPU engine accumulates in f64, so the GPU embedding agrees with the CPU
//! embedding to ~1e-6 (cosine `1.0`), far inside the identification thresholds.
//!
//! The CPU engine needs ~16 s for a 30 s clip on an 8-core x86 host (RTFx 1.9); this engine
//! runs the same clip in ~10 ms on an RTX 3090.

use crate::params::TtsOpArgs;
use crate::runtime::{Context, Device, DeviceBuffer, Event, Kernels, LaunchConfig, Stream};
use anyhow::{Context as _, Result, ensure};
use model::safetensors::Safetensors;
use model::speaker_embedding::{FbankFrontend, SpeakerEmbeddingConfig};
use std::path::Path;

/// Per-stage GPU timing breakdown for one single-pass (`<= 30 s`) ECAPA-TDNN embedding.
#[derive(Clone, Copy, Debug, Default)]
pub struct EcapaProfile {
    pub frames: usize,
    pub h2d_ms: f64,
    pub fbank_ms: f64,
    pub block0_ms: f64,
    pub se_tdnn1_ms: f64,
    pub res2net_ms: f64,
    pub se_tdnn2_ms: f64,
    pub se_gate_ms: f64,
    pub mfa_ms: f64,
    pub asp_ms: f64,
    pub fc_fin_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
}

/// Clips up to this length run as one fbank + ECAPA pass; longer clips use non-overlapping
/// [`WINDOW_SECS`] windows, averaged and re-normalized (as the CPU engine does).
pub const SINGLE_PASS_SECS: usize = 30;
pub const WINDOW_SECS: usize = 15;
pub const SAMPLE_RATE: usize = 16_000;
const GIB: f64 = (1u64 << 30) as f64;

/// Folded BatchNorm1d (`x * scale + shift`, per channel).
struct DevBn {
    scale: DeviceBuffer,
    shift: DeviceBuffer,
}

/// Conv1d weights `[c_out, c_in * k]` (PyTorch layout, verbatim) + bias, optional folded BN.
struct DevConv {
    w: DeviceBuffer,
    bias: DeviceBuffer,
    c_in: usize,
    c_out: usize,
    k: usize,
    d: usize,
    pad: usize,
    bn: Option<DevBn>,
}

struct DevSeBlock {
    tdnn1: DevConv,
    res2net: Vec<DevConv>,
    scale: usize,
    tdnn2: DevConv,
    se_conv1: DevConv,
    se_conv2: DevConv,
    channels: usize,
}

/// Device scratch, sized once for the largest single-pass clip.
#[allow(dead_code)]
struct Scratch {
    nlc: DeviceBuffer,    // [T, M] fbank upload
    x: DeviceBuffer,      // [M, T]
    col: DeviceBuffer,    // [max(c_in * k), T]
    h1: DeviceBuffer,     // [1024, T]
    r2: DeviceBuffer,     // [1024, T]
    res_sum: DeviceBuffer, // [128, T]
    res_out: DeviceBuffer, // [128, T]
    h2: DeviceBuffer,     // [1024, T]
    cat: DeviceBuffer,    // [3072, T]
    mfa_out: DeviceBuffer, // [3072, T]
    attn_in: DeviceBuffer, // [9216, T]
    attn: DeviceBuffer,   // [128, T]
    scores: DeviceBuffer, // [3072, T]
    vec_c4: DeviceBuffer, // [3072] mean / std scratch
    vec_c4b: DeviceBuffer, // [3072]
    vec_e: DeviceBuffer,  // [1024] SE mean / gain
    se_h: DeviceBuffer,   // [128]
    pooled: DeviceBuffer, // [6144]
    raw: DeviceBuffer,    // [192]
    emb: DeviceBuffer,    // [192]
}

/// Device-side SpeechBrain fbank tables (the CPU frontend's tables as FP32).
struct FbankGpu {
    window: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    mel_fb: DeviceBuffer,
    ranges: DeviceBuffer, // [n_mels] (lo, hi) u32 pairs
    n_bins: usize,
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    std_norm: bool,
    frame_max: DeviceBuffer, // [max_t]
}

pub struct EcapaCuda {
    dev: Device,
    ctx: Context,
    kernels: Kernels,
    stream: Stream,
    fb: FbankGpu,
    pcm: DeviceBuffer,
    n_mels: usize,
    embedding_dim: usize,
    std_norm: bool,
    glob_std_len: usize,
    max_t: usize,
    block0: DevConv,
    se_blocks: Vec<DevSeBlock>,
    mfa: DevConv,
    asp_tdnn: DevConv,
    asp_conv: DevConv,
    asp_channels: usize,
    asp_bn: DevBn,
    fc: DevConv,
    glob_mean: DeviceBuffer,
    glob_std: DeviceBuffer,
    sc: Scratch,
}

/// `(pad = (k - 1) * d / 2)`: Conv1d `padding = same`, reflect.
fn conv_pad(k: usize, d: usize) -> usize {
    (k - 1) * d / 2
}

fn read_exact_f32(st: &Safetensors, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = st.read_f32(name).with_context(|| format!("read {name}"))?;
    ensure!(v.len() == len, "{name}: {} values, expected {len}", v.len());
    ensure!(v.iter().all(|x| x.is_finite()), "{name}: non-finite values");
    Ok(v)
}

fn upload_f32(ctx: &Context, vals: &[f32], name: &str) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, vals.len() * 4).with_context(|| format!("upload {name}"))?;
    b.write(0, bytemuck::cast_slice(vals))?;
    Ok(b)
}

fn load_bn(st: &Safetensors, prefix: &str, channels: usize, ctx: &Context) -> Result<DevBn> {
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
    Ok(DevBn { scale: upload_f32(ctx, &scale, &format!("{prefix}.scale"))?, shift: upload_f32(ctx, &shift, &format!("{prefix}.shift"))? })
}

/// Conv weights `[c_out, c_in, k]` (PyTorch) == `[c_out, c_in * k]` rows for the GEMM.
fn load_conv(st: &Safetensors, prefix: &str, c_in: usize, c_out: usize, k: usize, d: usize, with_bn: bool, ctx: &Context) -> Result<DevConv> {
    let w = read_exact_f32(st, &format!("{prefix}.weight"), c_out * c_in * k)?;
    let bias = read_exact_f32(st, &format!("{prefix}.bias"), c_out)?;
    let bn = if with_bn { Some(load_bn(st, &format!("{prefix}.norm.norm"), c_out, ctx)?) } else { None };
    Ok(DevConv {
        w: upload_f32(ctx, &w, &format!("{prefix}.weight"))?,
        bias: upload_f32(ctx, &bias, &format!("{prefix}.bias"))?,
        c_in,
        c_out,
        k,
        d,
        pad: conv_pad(k, d),
        bn,
    })
}

impl EcapaCuda {
    /// Load and SHA-256-verify the checkpoint on `dev` (see `SpeakerEmbeddingConfig::from_dir`).
    pub fn load(dir: &Path, dev: Device) -> Result<Self> {
        let cfg = SpeakerEmbeddingConfig::from_dir(dir)?
            .with_context(|| format!("not an ecapa_tdnn_speaker checkpoint: {}", dir.display()))?;
        cfg.verify_weights_sha256(dir)?;
        ensure!(cfg.global_context, "ECAPA CUDA engine requires global_context ASP (the default checkpoint)");
        ensure!(cfg.channels.len() == 5, "ECAPA CUDA engine expects 4 ECAPA blocks + MFA (channels.len() == 5)");
        ensure!(cfg.res2net_scale >= 2 && cfg.channels[1] % cfg.res2net_scale == 0, "res2net_scale must divide the block channels");
        let c = &cfg.channels;
        let k = &cfg.kernel_sizes;
        let d = &cfg.dilations;
        ensure!(
            c[0] == c[1] && c[2] == c[1] && c[3] == c[1],
            "ECAPA blocks must share one channel count (residual add): {:?}",
            c
        );
        let ctx = Context::primary(&dev)?;
        let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
        let stream = Stream::new(&ctx, 0)?;
        let st = Safetensors::open_dir(dir)?;

        let block0 = load_conv(&st, "blocks.0.conv.conv", cfg.n_mels, c[0], k[0], d[0], false, &ctx)?;
        let block0 = DevConv { bn: Some(load_bn(&st, "blocks.0.norm.norm", c[0], &ctx)?), ..block0 };
        let mut se_blocks = Vec::with_capacity(c.len() - 2);
        for b in 1..c.len() - 1 {
            let p = format!("blocks.{b}");
            let tdnn1 = load_conv(&st, &format!("{p}.tdnn1.conv.conv"), c[b - 1], c[b], 1, 1, false, &ctx)?;
            let tdnn1 = DevConv { bn: Some(load_bn(&st, &format!("{p}.tdnn1.norm.norm"), c[b], &ctx)?), ..tdnn1 };
            let part = c[b] / cfg.res2net_scale;
            let mut res2net = Vec::with_capacity(cfg.res2net_scale - 1);
            for j in 0..cfg.res2net_scale - 1 {
                let r = load_conv(&st, &format!("{p}.res2net_block.blocks.{j}.conv.conv"), part, part, k[b], d[b], false, &ctx)?;
                let r = DevConv { bn: Some(load_bn(&st, &format!("{p}.res2net_block.blocks.{j}.norm.norm"), part, &ctx)?), ..r };
                res2net.push(r);
            }
            let tdnn2 = load_conv(&st, &format!("{p}.tdnn2.conv.conv"), c[b], c[b], 1, 1, false, &ctx)?;
            let tdnn2 = DevConv { bn: Some(load_bn(&st, &format!("{p}.tdnn2.norm.norm"), c[b], &ctx)?), ..tdnn2 };
            let se_conv1 = load_conv(&st, &format!("{p}.se_block.conv1.conv"), c[b], cfg.se_channels, 1, 1, false, &ctx)?;
            let se_conv2 = load_conv(&st, &format!("{p}.se_block.conv2.conv"), cfg.se_channels, c[b], 1, 1, false, &ctx)?;
            se_blocks.push(DevSeBlock { tdnn1, res2net, scale: cfg.res2net_scale, tdnn2, se_conv1, se_conv2, channels: c[b] });
        }
        let last = c.len() - 1;
        let mfa_in = c[last - 1] * (c.len() - 2);
        let mfa = load_conv(&st, "mfa.conv.conv", mfa_in, c[last], k[last], d[last], false, &ctx)?;
        let mfa = DevConv { bn: Some(load_bn(&st, "mfa.norm.norm", c[last], &ctx)?), ..mfa };
        let c4 = c[last];
        let asp_tdnn = load_conv(&st, "asp.tdnn.conv.conv", 3 * c4, cfg.attention_channels, 1, 1, false, &ctx)?;
        let asp_tdnn = DevConv { bn: Some(load_bn(&st, "asp.tdnn.norm.norm", cfg.attention_channels, &ctx)?), ..asp_tdnn };
        let asp_conv = load_conv(&st, "asp.conv.conv", cfg.attention_channels, c4, 1, 1, false, &ctx)?;
        let asp_bn = load_bn(&st, "asp_bn.norm", 2 * c4, &ctx)?;
        let fc = load_conv(&st, "fc.conv", 2 * c4, cfg.embedding_dim, 1, 1, false, &ctx)?;
        let glob_mean = read_exact_f32(&st, "mean_var_norm_emb.glob_mean", cfg.embedding_dim)?;
        let std_norm = cfg.fbank.std_norm;
        let (glob_std, glob_std_len) = if st.contains("mean_var_norm_emb.glob_std") {
            let v = st.read_f32("mean_var_norm_emb.glob_std")?;
            ensure!(v.len() == 1 || v.len() == cfg.embedding_dim, "mean_var_norm_emb.glob_std len {} must be 1 or {}", v.len(), cfg.embedding_dim);
            ensure!(v.iter().all(|x| x.is_finite()) && (!std_norm || v.iter().all(|x| *x != 0.0)), "mean_var_norm_emb.glob_std invalid");
            let n = v.len();
            (upload_f32(&ctx, &v, "glob_std")?, n)
        } else {
            ensure!(!std_norm, "missing mean_var_norm_emb.glob_std with fbank.std_norm = true");
            (upload_f32(&ctx, &[1.0], "glob_std")?, 1)
        };
        let fbank = FbankFrontend::new(&cfg.fbank).context("build ECAPA fbank frontend")?;
        let (window, cos_tab, sin_tab, mel_fb, mel_ranges, n_bins) = fbank.tables();
        let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let ranges: Vec<u32> = mel_ranges.iter().flat_map(|&(lo, hi)| [lo as u32, hi as u32]).collect();
        ensure!(fbank.config().norm_type == "sentence", "ECAPA CUDA engine requires norm_type = sentence");
        let max_t = SINGLE_PASS_SECS * SAMPLE_RATE / 160 + 1;
        let fb = FbankGpu {
            window: upload_f32(&ctx, window, "fbank.window")?,
            cos: upload_f32(&ctx, &to_f32(cos_tab), "fbank.cos")?,
            sin: upload_f32(&ctx, &to_f32(sin_tab), "fbank.sin")?,
            mel_fb: upload_f32(&ctx, mel_fb, "fbank.mel_fb")?,
            ranges: {
                let b = DeviceBuffer::alloc(&ctx, ranges.len() * 4)?;
                b.write(0, bytemuck::cast_slice(&ranges))?;
                b
            },
            n_bins,
            n_fft: cfg.fbank.n_fft,
            hop: cfg.fbank.hop_length,
            n_mels: cfg.fbank.n_mels,
            std_norm: cfg.fbank.std_norm,
            frame_max: DeviceBuffer::alloc(&ctx, max_t * 4)?,
        };
        let pcm = DeviceBuffer::alloc(&ctx, SINGLE_PASS_SECS * SAMPLE_RATE * 4)?;
        let glob_mean = upload_f32(&ctx, &glob_mean, "glob_mean")?;

        let c1 = c[1];
        let part = c1 / cfg.res2net_scale;
        let max_k = (cfg.n_mels * k[0]).max(part * k[1]);
        let alloc = |name: &'static str, floats: usize| -> Result<DeviceBuffer> {
            DeviceBuffer::alloc(&ctx, floats.max(16) * 4).with_context(|| format!("alloc {name}"))
        };
        let t = max_t;
        let sc = Scratch {
            nlc: alloc("nlc", t * cfg.n_mels)?,
            x: alloc("x", t * cfg.n_mels)?,
            col: alloc("col", max_k * t)?,
            h1: alloc("h1", c1 * t)?,
            r2: alloc("r2", c1 * t)?,
            res_sum: alloc("res_sum", part * t)?,
            res_out: alloc("res_out", part * t)?,
            h2: alloc("h2", c1 * t)?,
            cat: alloc("cat", c1 * (c.len() - 2) * t)?,
            mfa_out: alloc("mfa_out", c4 * t)?,
            attn_in: alloc("attn_in", 3 * c4 * t)?,
            attn: alloc("attn", cfg.attention_channels * t)?,
            scores: alloc("scores", c4 * t)?,
            vec_c4: alloc("vec_c4", c4)?,
            vec_c4b: alloc("vec_c4b", c4)?,
            vec_e: alloc("vec_e", c1)?,
            se_h: alloc("se_h", cfg.se_channels)?,
            pooled: alloc("pooled", 2 * c4)?,
            raw: alloc("raw", cfg.embedding_dim)?,
            emb: alloc("emb", cfg.embedding_dim)?,
        };
        Ok(Self {
            dev,
            ctx,
            kernels,
            stream,
            fb,
            pcm,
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
            sc,
        })
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// GPU bytes held (weights + scratch).
    pub fn device_bytes(&self) -> usize {
        let mut b = 0usize;
        for c in std::iter::once(&self.block0)
            .chain(self.se_blocks.iter().flat_map(|s| std::iter::once(&s.tdnn1).chain(s.res2net.iter()).chain([&s.tdnn2, &s.se_conv1, &s.se_conv2])))
            .chain([&self.mfa, &self.asp_tdnn, &self.asp_conv, &self.fc])
        {
            b += c.w.len() + c.bias.len();
            if let Some(bn) = &c.bn {
                b += bn.scale.len() + bn.shift.len();
            }
        }
        b += self.asp_bn.scale.len() + self.asp_bn.shift.len() + self.glob_mean.len() + self.glob_std.len();
        b += self.sc.nlc.len() + self.sc.x.len() + self.sc.col.len() + self.sc.h1.len() + self.sc.r2.len()
            + self.sc.res_sum.len() + self.sc.res_out.len() + self.sc.h2.len() + self.sc.cat.len()
            + self.sc.mfa_out.len() + self.sc.attn_in.len() + self.sc.attn.len() + self.sc.scores.len()
            + self.sc.vec_c4.len() + self.sc.vec_c4b.len() + self.sc.vec_e.len() + self.sc.se_h.len()
            + self.sc.pooled.len() + self.sc.raw.len() + self.sc.emb.len();
        b += self.fb.window.len() + self.fb.cos.len() + self.fb.sin.len() + self.fb.mel_fb.len()
            + self.fb.ranges.len() + self.fb.frame_max.len() + self.pcm.len();
        b
    }

    /// SpeechBrain fbank on the GPU: `pcm_16k` -> post-`mean_var_norm` features `[t, n_mels]`
    /// written into `self.sc.nlc`; returns `t`.
    fn fbank_gpu(&self, pcm_16k: &[f32]) -> Result<usize> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(pcm_16k.len() <= self.pcm.len() / 4, "fbank clip {} samples exceeds the {} single-pass window", pcm_16k.len(), self.pcm.len() / 4);
        ensure!(self.fb.n_mels == self.n_mels, "fbank n_mels != n_mels");
        self.pcm.write(0, bytemuck::cast_slice(pcm_16k))?;
        let n_frames = 1 + pcm_16k.len() / self.fb.hop;
        ensure!(n_frames <= self.max_t, "fbank frames {n_frames} exceed max_t {}", self.max_t);
        let mut a = TtsOpArgs {
            b0: self.pcm.ptr(),
            b1: self.fb.window.ptr(),
            b2: self.fb.cos.ptr(),
            b3: self.fb.sin.ptr(),
            b4: self.fb.mel_fb.ptr(),
            b5: self.sc.nlc.ptr(),
            b6: self.fb.frame_max.ptr(),
            b7: self.fb.ranges.ptr(),
            a0: pcm_16k.len() as u32,
            a1: self.fb.hop as u32,
            a2: self.fb.n_fft as u32,
            a3: self.fb.n_bins as u32,
            a4: self.fb.n_mels as u32,
            f0: model::speaker_embedding::fbank::LOG_AMIN,
            ..Default::default()
        };
        let smem = (self.fb.n_fft + self.fb.n_bins + 8) * 4;
        let cfg = LaunchConfig { grid: [n_frames as u32, 1, 1], block: [256, 1, 1], smem: smem as u32, ..LaunchConfig::new([0; 3], [0; 3], &self.stream) };
        unsafe { self.kernels.launch("vi_fbank_db", &cfg, &mut a)?; }
        let mut n = TtsOpArgs {
            b0: self.sc.nlc.ptr(),
            b1: self.fb.frame_max.ptr(),
            a0: n_frames as u32,
            a1: self.fb.n_mels as u32,
            a2: u32::from(self.fb.std_norm),
            f0: model::speaker_embedding::fbank::TOP_DB,
            ..Default::default()
        };
        self.launch("vi_fbank_norm", [self.fb.n_mels as u32, 1, 1], 256, &mut n)?;
        Ok(n_frames)
    }

    /// GPU fbank features (`[t, n_mels]`), for parity tests against the CPU frontend.
    #[doc(hidden)]
    pub fn extract_fbank(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        self.ctx.bind()?;
        let t = self.fbank_gpu(pcm_16k)?;
        let mut out = vec![0f32; t * self.n_mels];
        self.stream.synchronize()?;
        self.sc.nlc.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok((out, t))
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Largest clip (samples) handled by one GPU pass; longer clips are windowed.
    pub fn single_pass_samples(&self) -> usize {
        SINGLE_PASS_SECS * SAMPLE_RATE
    }

    fn launch(&self, name: &'static str, grid: [u32; 3], block: u32, a: &mut TtsOpArgs) -> Result<()> {
        unsafe { self.kernels.launch(name, &LaunchConfig::new(grid, [block, 1, 1], &self.stream), a)? }
        Ok(())
    }

    /// `out[c_out, n] = conv(x[c_in, n]) + bias` (im2col first when `k > 1`).
    fn conv_into(&self, cv: &DevConv, x: u64, out: u64, n: usize) -> Result<()> {
        ensure!(n <= self.max_t, "conv_into n={n} exceeds max_t {}", self.max_t);
        let a_ptr = if cv.k == 1 {
            x
        } else {
            let mut a = TtsOpArgs { b0: x, b1: self.sc.col.ptr(), a0: cv.c_in as u32, a1: n as u32, a2: cv.k as u32, a3: cv.pad as u32, a4: cv.d as u32, ..Default::default() };
            let total = (cv.c_in * cv.k * n) as u32;
            self.launch("vi_im2col_reflect", [total.div_ceil(256), 1, 1], 256, &mut a)?;
            self.sc.col.ptr()
        };
        let kk = cv.c_in * cv.k;
        let mut g = TtsOpArgs { b0: cv.w.ptr(), b1: a_ptr, b2: out, b3: cv.bias.ptr(), a0: cv.c_out as u32, a1: n as u32, a2: kk as u32, ..Default::default() };
        self.launch("vi_gemm", [(cv.c_out as u32).div_ceil(128), (n as u32).div_ceil(128), 1], 256, &mut g)?;
        Ok(())
    }

    /// In-place ReLU / BN / Tanh on `[c, n]` (`flags`: 1 = relu, 2 = tanh after BN).
    fn post(&self, buf: u64, c: usize, n: usize, bn: Option<&DevBn>, flags: u32) -> Result<()> {
        let (s, sh) = match bn {
            Some(b) => (b.scale.ptr(), b.shift.ptr()),
            None => (0, 0),
        };
        let mut a = TtsOpArgs { b0: buf, b1: s, b2: sh, a0: c as u32, a1: n as u32, a2: flags, ..Default::default() };
        self.launch("vi_post", [((c * n) as u32).div_ceil(256), 1, 1], 256, &mut a)?;
        Ok(())
    }

    /// TDNN block: conv -> ReLU -> BN.
    fn tdnn_bn(&self, cv: &DevConv, x: u64, out: u64, n: usize) -> Result<()> {
        self.conv_into(cv, x, out, n)?;
        self.post(out, cv.c_out, n, cv.bn.as_ref(), 1)
    }

    /// Per-channel (weighted) stats over time; writes `mean[c]` and `std[c]`.
    fn stats(&self, x: u64, w: u64, mean_out: u64, std_out: u64, c: usize, n: usize) -> Result<()> {
        let mut a = TtsOpArgs { b0: x, b1: w, b2: mean_out, b3: std_out, a0: c as u32, a1: n as u32, ..Default::default() };
        self.launch("vi_stats", [c as u32, 1, 1], 256, &mut a)?;
        Ok(())
    }

    /// Forward post-`mean_var_norm` fbank features `[t, n_mels]` to the L2-normalized embedding.
    pub fn forward_fbank(&self, fbank_nlc: &[f32], t: usize) -> Result<Vec<f32>> {
        self.forward_fbank_tapped(fbank_nlc, t, None)
    }

    fn forward_fbank_device(&self, t: usize) -> Result<Vec<f32>> {
        self.forward_fbank_tapped_device(t, None)
    }

    fn tap(&self, name: &str, ptr: u64, floats: usize, taps: Option<&mut Vec<(String, Vec<f32>)>>) -> Result<()> {
        let Some(taps) = taps else { return Ok(()) };
        self.stream.synchronize()?;
        let mut v = vec![0f32; floats];
        // Device-side readback of an arbitrary scratch pointer.
        let tmp = DeviceBuffer::alloc(&self.ctx, floats * 4)?;
        crate::runtime::copy_dtod_async(tmp.ptr(), ptr, floats * 4, &self.stream)?;
        self.stream.synchronize()?;
        tmp.read(0, bytemuck::cast_slice_mut(&mut v))?;
        taps.push((name.to_string(), v));
        Ok(())
    }

    /// Debug taps mirroring `EcapaTdnn::forward_fbank_taps` (engine parity tests).
    #[doc(hidden)]
    pub fn forward_fbank_taps(&self, fbank_nlc: &[f32], t: usize) -> Result<Vec<(String, Vec<f32>)>> {
        let mut taps = Vec::new();
        self.forward_fbank_tapped(fbank_nlc, t, Some(&mut taps))?;
        Ok(taps)
    }

    fn forward_fbank_tapped(
        &self,
        fbank_nlc: &[f32],
        t: usize,
        taps: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> Result<Vec<f32>> {
        ensure!(fbank_nlc.len() == t * self.n_mels, "fbank shape mismatch: {} != {t} x {}", fbank_nlc.len(), self.n_mels);
        ensure!(fbank_nlc.iter().all(|v| v.is_finite()), "fbank features contain non-finite values");
        self.ctx.bind()?;
        self.sc.nlc.write(0, bytemuck::cast_slice(fbank_nlc))?;
        self.forward_fbank_tapped_device(t, taps)
    }

    /// Network forward on features already resident in `self.sc.nlc` (`[t, n_mels]`).
    fn forward_fbank_tapped_device(
        &self,
        t: usize,
        mut taps: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> Result<Vec<f32>> {
        ensure!(t >= 1 && t <= self.max_t, "fbank t={t} must be in 1..={}", self.max_t);
        let sc = &self.sc;
        let tf = t as u32;
        let mut a = TtsOpArgs { b0: sc.nlc.ptr(), b1: sc.x.ptr(), a0: self.n_mels as u32, a1: tf, ..Default::default() };
        self.launch("vi_transpose_cl", [((t * self.n_mels) as u32).div_ceil(256), 1, 1], 256, &mut a)?;

        // Block 0: TDNN(k=5) -> ReLU -> BN; output lives in h1 and becomes `cur`.
        self.tdnn_bn(&self.block0, sc.x.ptr(), sc.h1.ptr(), t)?;
        self.tap("block0", sc.h1.ptr(), self.block0.c_out * t, taps.as_deref_mut())?;
        let c1 = self.se_blocks[0].channels;
        let mut cur = sc.h1.ptr();
        for (b, blk) in self.se_blocks.iter().enumerate() {
            self.tdnn_bn(&blk.tdnn1, cur, sc.h2.ptr(), t)?;
            if b == 0 {
                self.tap("se0.tdnn1", sc.h2.ptr(), blk.channels * t, taps.as_deref_mut())?;
            }
            // Res2Net: the splits are written straight into r2 rows; s=0 passes through.
            let part = blk.channels / blk.scale;
            for s in 0..blk.scale {
                let dst = sc.r2.ptr() + (s * part * t * 4) as u64;
                if s == 0 {
                    // The first split passes through unchanged.
                    let total = (part * t) as u32;
                    let mut cp = TtsOpArgs { b0: sc.h2.ptr(), b2: dst, a0: total, a1: 0, ..Default::default() };
                    self.launch("vi_add", [total.div_ceil(256), 1, 1], 256, &mut cp)?;
                    if b == 0 {
                        self.tap(&format!("se0.res2net.{s}"), dst, part * t, taps.as_deref_mut())?;
                    }
                } else {
                    let src = sc.h2.ptr() + (s * part * t * 4) as u64;
                    let x_ptr = if s == 1 {
                        src
                    } else {
                        let total = (part * t) as u32;
                        let mut ad = TtsOpArgs { b0: src, b1: dst - (part * t * 4) as u64, b2: sc.res_sum.ptr(), a0: total, a1: 1, ..Default::default() };
                        self.launch("vi_add", [total.div_ceil(256), 1, 1], 256, &mut ad)?;
                        sc.res_sum.ptr()
                    };
                    let cv = &blk.res2net[s - 1];
                    self.conv_into(cv, x_ptr, sc.res_out.ptr(), t)?;
                    self.post(sc.res_out.ptr(), part, t, cv.bn.as_ref(), 1)?;
                    if b == 0 {
                        self.tap(&format!("se0.res2net.{s}"), sc.res_out.ptr(), part * t, taps.as_deref_mut())?;
                    }
                    crate::runtime::copy_dtod_async(dst, sc.res_out.ptr(), part * t * 4, &self.stream)?;
                }
            }
            if b == 0 {
                self.tap("se0.r2", sc.r2.ptr(), blk.channels * t, taps.as_deref_mut())?;
            }
            // TDNN2 -> ReLU -> BN.
            self.tdnn_bn(&blk.tdnn2, sc.r2.ptr(), sc.h2.ptr(), t)?;
            if b == 0 {
                self.tap("se0.tdnn2", sc.h2.ptr(), blk.channels * t, taps.as_deref_mut())?;
            }
            // SE: time mean -> conv1 + ReLU -> conv2 -> sigmoid gain; out = h2 * gain + cur (residual).
            let mut m = TtsOpArgs { b0: sc.h2.ptr(), b1: sc.vec_e.ptr(), a0: blk.channels as u32, a1: tf, ..Default::default() };
            self.launch("vi_time_mean", [blk.channels as u32, 1, 1], 256, &mut m)?;
            if b == 0 {
                self.tap("se0.mean", sc.vec_e.ptr(), blk.channels, taps.as_deref_mut())?;
            }
            self.conv_into(&blk.se_conv1, sc.vec_e.ptr(), sc.se_h.ptr(), 1)?;
            self.post(sc.se_h.ptr(), blk.se_conv1.c_out, 1, None, 1)?;
            if b == 0 {
                self.tap("se0.se_h", sc.se_h.ptr(), blk.se_conv1.c_out, taps.as_deref_mut())?;
            }
            self.conv_into(&blk.se_conv2, sc.se_h.ptr(), sc.vec_e.ptr(), 1)?;
            if b == 0 {
                self.tap("se0.se", sc.vec_e.ptr(), blk.channels, taps.as_deref_mut())?;
            }
            let cat_row = sc.cat.ptr() + (b * c1 * t * 4) as u64;
            let mut se = TtsOpArgs { b0: sc.h2.ptr(), b1: sc.vec_e.ptr(), b2: cur, b3: cat_row, a0: blk.channels as u32, a1: tf, ..Default::default() };
            self.launch("vi_se_scale", [((blk.channels * t) as u32).div_ceil(256), 1, 1], 256, &mut se)?;
            cur = cat_row;
            self.tap(&format!("se_blocks.{b}"), cat_row, blk.channels * t, taps.as_deref_mut())?;
        }
        // MFA over concat(blocks 1..=3) -> ReLU -> BN.
        self.tdnn_bn(&self.mfa, sc.cat.ptr(), sc.mfa_out.ptr(), t)?;
        self.tap("mfa", sc.mfa_out.ptr(), self.mfa.c_out * t, taps.as_deref_mut())?;
        let c4 = self.asp_channels;
        // ASP: global context [x, mean, std] -> tdnn -> ReLU -> BN -> Tanh -> conv -> softmax_t.
        self.stats(sc.mfa_out.ptr(), 0, sc.vec_c4.ptr(), sc.vec_c4b.ptr(), c4, t)?;
        let mut gc = TtsOpArgs { b0: sc.mfa_out.ptr(), b1: sc.vec_c4.ptr(), b2: sc.vec_c4b.ptr(), b3: sc.attn_in.ptr(), a0: c4 as u32, a1: tf, ..Default::default() };
        self.launch("vi_global_context", [((3 * c4 * t) as u32).div_ceil(256), 1, 1], 256, &mut gc)?;
        self.conv_into(&self.asp_tdnn, sc.attn_in.ptr(), sc.attn.ptr(), t)?;
        self.post(sc.attn.ptr(), self.asp_tdnn.c_out, t, self.asp_tdnn.bn.as_ref(), 3)?;
        self.tap("asp.attn", sc.attn.ptr(), self.asp_tdnn.c_out * t, taps.as_deref_mut())?;
        self.conv_into(&self.asp_conv, sc.attn.ptr(), sc.scores.ptr(), t)?;
        let mut sm = TtsOpArgs { b0: sc.scores.ptr(), a0: c4 as u32, a1: tf, ..Default::default() };
        self.launch("vi_softmax_time", [c4 as u32, 1, 1], 256, &mut sm)?;
        self.tap("asp.scores", sc.scores.ptr(), c4 * t, taps.as_deref_mut())?;
        // Weighted mean / std straight into pooled = [mean; std].
        self.stats(sc.mfa_out.ptr(), sc.scores.ptr(), sc.pooled.ptr(), sc.pooled.ptr() + (c4 * 4) as u64, c4, t)?;
        self.tap("asp.pooled", sc.pooled.ptr(), 2 * c4, taps.as_deref_mut())?;
        self.post(sc.pooled.ptr(), 2 * c4, 1, Some(&self.asp_bn), 0)?;
        self.conv_into(&self.fc, sc.pooled.ptr(), sc.raw.ptr(), 1)?;
        self.tap("fc", sc.raw.ptr(), self.embedding_dim, taps.as_deref_mut())?;
        let mut fin = TtsOpArgs {
            b0: sc.raw.ptr(),
            b1: self.glob_mean.ptr(),
            b2: self.glob_std.ptr(),
            b3: sc.emb.ptr(),
            a0: self.embedding_dim as u32,
            a1: u32::from(self.std_norm),
            a2: u32::from(self.glob_std_len == self.embedding_dim),
            ..Default::default()
        };
        self.launch("vi_finalize", [1, 1, 1], 256, &mut fin)?;
        let mut out = vec![0f32; self.embedding_dim];
        self.stream.synchronize()?;
        sc.emb.read(0, bytemuck::cast_slice_mut(&mut out))?;
        ensure!(out.iter().all(|v| v.is_finite()), "GPU embedding contains non-finite values");
        Ok(out)
    }

    /// Embed 16 kHz mono PCM (`[-1, 1]`), L2-normalized; clips over 30 s use 15 s windows
    /// averaged and re-normalized (as `EcapaTdnn::embed_16k`).
    pub fn embed_16k(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(pcm_16k.iter().all(|v| v.is_finite()), "PCM contains non-finite samples");
        if pcm_16k.len() <= SINGLE_PASS_SECS * SAMPLE_RATE {
            self.ctx.bind()?;
            let t = self.fbank_gpu(pcm_16k)?;
            return self.forward_fbank_device(t);
        }
        let window = WINDOW_SECS * SAMPLE_RATE;
        let mut acc = vec![0f32; self.embedding_dim];
        let mut n = 0usize;
        for chunk in pcm_16k.chunks(window) {
            if n > 0 && chunk.len() < SAMPLE_RATE {
                break;
            }
            let t = self.fbank_gpu(chunk)?;
            let emb = self.forward_fbank_device(t)?;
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

    pub fn memory_gib(&self) -> f64 {
        self.device_bytes() as f64 / GIB
    }

    /// Profile one single-pass clip (`<= 30 s`, clipped to 30 s if longer) with CUDA events per stage.
    pub fn profile_16k(&self, pcm_16k: &[f32]) -> Result<EcapaProfile> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        let pcm = &pcm_16k[..pcm_16k.len().min(SINGLE_PASS_SECS * SAMPLE_RATE)];
        self.ctx.bind()?;
        let ev = || Event::new_timed(&self.ctx);
        let t_wall = std::time::Instant::now();
        let e_h2d_0 = ev()?;
        e_h2d_0.record(&self.stream)?;
        self.pcm.write(0, bytemuck::cast_slice(pcm))?;
        let e_h2d_1 = ev()?;
        e_h2d_1.record(&self.stream)?;

        let n_frames = 1 + pcm.len() / self.fb.hop;
        ensure!(n_frames <= self.max_t, "fbank frames {n_frames} exceed max_t {}", self.max_t);
        let mut a = TtsOpArgs {
            b0: self.pcm.ptr(),
            b1: self.fb.window.ptr(),
            b2: self.fb.cos.ptr(),
            b3: self.fb.sin.ptr(),
            b4: self.fb.mel_fb.ptr(),
            b5: self.sc.nlc.ptr(),
            b6: self.fb.frame_max.ptr(),
            b7: self.fb.ranges.ptr(),
            a0: pcm.len() as u32,
            a1: self.fb.hop as u32,
            a2: self.fb.n_fft as u32,
            a3: self.fb.n_bins as u32,
            a4: self.fb.n_mels as u32,
            f0: model::speaker_embedding::fbank::LOG_AMIN,
            ..Default::default()
        };
        let smem = (self.fb.n_fft + self.fb.n_bins + 8) * 4;
        let cfg = LaunchConfig { grid: [n_frames as u32, 1, 1], block: [256, 1, 1], smem: smem as u32, ..LaunchConfig::new([0; 3], [0; 3], &self.stream) };
        unsafe { self.kernels.launch("vi_fbank_db", &cfg, &mut a)?; }
        let mut n = TtsOpArgs {
            b0: self.sc.nlc.ptr(),
            b1: self.fb.frame_max.ptr(),
            a0: n_frames as u32,
            a1: self.fb.n_mels as u32,
            a2: u32::from(self.fb.std_norm),
            f0: model::speaker_embedding::fbank::TOP_DB,
            ..Default::default()
        };
        self.launch("vi_fbank_norm", [self.fb.n_mels as u32, 1, 1], 256, &mut n)?;
        let sc = &self.sc;
        let tf = n_frames as u32;
        let mut tr = TtsOpArgs { b0: sc.nlc.ptr(), b1: sc.x.ptr(), a0: self.n_mels as u32, a1: tf, ..Default::default() };
        self.launch("vi_transpose_cl", [((n_frames * self.n_mels) as u32).div_ceil(256), 1, 1], 256, &mut tr)?;
        let e_fb = ev()?;
        e_fb.record(&self.stream)?;

        self.tdnn_bn(&self.block0, sc.x.ptr(), sc.h1.ptr(), n_frames)?;
        let e_b0 = ev()?;
        e_b0.record(&self.stream)?;

        let c1 = self.se_blocks[0].channels;
        let mut cur = sc.h1.ptr();
        let mut se_evs: Vec<(Event, Event, Event, Event, Event)> = Vec::with_capacity(self.se_blocks.len());
        for (b, blk) in self.se_blocks.iter().enumerate() {
            let e0 = ev()?;
            e0.record(&self.stream)?;
            self.tdnn_bn(&blk.tdnn1, cur, sc.h2.ptr(), n_frames)?;
            let e1 = ev()?;
            e1.record(&self.stream)?;
            let part = blk.channels / blk.scale;
            for s in 0..blk.scale {
                let dst = sc.r2.ptr() + (s * part * n_frames * 4) as u64;
                if s == 0 {
                    let total = (part * n_frames) as u32;
                    let mut cp = TtsOpArgs { b0: sc.h2.ptr(), b2: dst, a0: total, a1: 0, ..Default::default() };
                    self.launch("vi_add", [total.div_ceil(256), 1, 1], 256, &mut cp)?;
                } else {
                    let src = sc.h2.ptr() + (s * part * n_frames * 4) as u64;
                    let x_ptr = if s == 1 {
                        src
                    } else {
                        let total = (part * n_frames) as u32;
                        let mut ad = TtsOpArgs { b0: src, b1: dst - (part * n_frames * 4) as u64, b2: sc.res_sum.ptr(), a0: total, a1: 1, ..Default::default() };
                        self.launch("vi_add", [total.div_ceil(256), 1, 1], 256, &mut ad)?;
                        sc.res_sum.ptr()
                    };
                    let cv = &blk.res2net[s - 1];
                    self.conv_into(cv, x_ptr, sc.res_out.ptr(), n_frames)?;
                    self.post(sc.res_out.ptr(), part, n_frames, cv.bn.as_ref(), 1)?;
                    crate::runtime::copy_dtod_async(dst, sc.res_out.ptr(), part * n_frames * 4, &self.stream)?;
                }
            }
            let e2 = ev()?;
            e2.record(&self.stream)?;
            self.tdnn_bn(&blk.tdnn2, sc.r2.ptr(), sc.h2.ptr(), n_frames)?;
            let e3 = ev()?;
            e3.record(&self.stream)?;
            let mut m = TtsOpArgs { b0: sc.h2.ptr(), b1: sc.vec_e.ptr(), a0: blk.channels as u32, a1: tf, ..Default::default() };
            self.launch("vi_time_mean", [blk.channels as u32, 1, 1], 256, &mut m)?;
            self.conv_into(&blk.se_conv1, sc.vec_e.ptr(), sc.se_h.ptr(), 1)?;
            self.post(sc.se_h.ptr(), blk.se_conv1.c_out, 1, None, 1)?;
            self.conv_into(&blk.se_conv2, sc.se_h.ptr(), sc.vec_e.ptr(), 1)?;
            let cat_row = sc.cat.ptr() + (b * c1 * n_frames * 4) as u64;
            let mut se = TtsOpArgs { b0: sc.h2.ptr(), b1: sc.vec_e.ptr(), b2: cur, b3: cat_row, a0: blk.channels as u32, a1: tf, ..Default::default() };
            self.launch("vi_se_scale", [((blk.channels * n_frames) as u32).div_ceil(256), 1, 1], 256, &mut se)?;
            cur = cat_row;
            let e4 = ev()?;
            e4.record(&self.stream)?;
            se_evs.push((e0, e1, e2, e3, e4));
        }

        self.tdnn_bn(&self.mfa, sc.cat.ptr(), sc.mfa_out.ptr(), n_frames)?;
        let e_mfa = ev()?;
        e_mfa.record(&self.stream)?;

        let c4 = self.asp_channels;
        self.stats(sc.mfa_out.ptr(), 0, sc.vec_c4.ptr(), sc.vec_c4b.ptr(), c4, n_frames)?;
        let mut gc = TtsOpArgs { b0: sc.mfa_out.ptr(), b1: sc.vec_c4.ptr(), b2: sc.vec_c4b.ptr(), b3: sc.attn_in.ptr(), a0: c4 as u32, a1: tf, ..Default::default() };
        self.launch("vi_global_context", [((3 * c4 * n_frames) as u32).div_ceil(256), 1, 1], 256, &mut gc)?;
        self.conv_into(&self.asp_tdnn, sc.attn_in.ptr(), sc.attn.ptr(), n_frames)?;
        self.post(sc.attn.ptr(), self.asp_tdnn.c_out, n_frames, self.asp_tdnn.bn.as_ref(), 3)?;
        self.conv_into(&self.asp_conv, sc.attn.ptr(), sc.scores.ptr(), n_frames)?;
        let mut sm = TtsOpArgs { b0: sc.scores.ptr(), a0: c4 as u32, a1: tf, ..Default::default() };
        self.launch("vi_softmax_time", [c4 as u32, 1, 1], 256, &mut sm)?;
        self.stats(sc.mfa_out.ptr(), sc.scores.ptr(), sc.pooled.ptr(), sc.pooled.ptr() + (c4 * 4) as u64, c4, n_frames)?;
        self.post(sc.pooled.ptr(), 2 * c4, 1, Some(&self.asp_bn), 0)?;
        let e_asp = ev()?;
        e_asp.record(&self.stream)?;

        self.conv_into(&self.fc, sc.pooled.ptr(), sc.raw.ptr(), 1)?;
        let mut fin = TtsOpArgs {
            b0: sc.raw.ptr(),
            b1: self.glob_mean.ptr(),
            b2: self.glob_std.ptr(),
            b3: sc.emb.ptr(),
            a0: self.embedding_dim as u32,
            a1: u32::from(self.std_norm),
            a2: u32::from(self.glob_std_len == self.embedding_dim),
            ..Default::default()
        };
        self.launch("vi_finalize", [1, 1, 1], 256, &mut fin)?;
        let e_fc = ev()?;
        e_fc.record(&self.stream)?;
        self.stream.synchronize()?;
        let t_d2h = std::time::Instant::now();
        let mut out = vec![0f32; self.embedding_dim];
        sc.emb.read(0, bytemuck::cast_slice_mut(&mut out))?;
        let d2h_ms = t_d2h.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_wall.elapsed().as_secs_f64() * 1e3;

        let mut p = EcapaProfile {
            frames: n_frames,
            h2d_ms: e_h2d_1.elapsed_ms(&e_h2d_0)? as f64,
            fbank_ms: e_fb.elapsed_ms(&e_h2d_1)? as f64,
            block0_ms: e_b0.elapsed_ms(&e_fb)? as f64,
            mfa_ms: e_mfa.elapsed_ms(&se_evs.last().unwrap().4)? as f64,
            asp_ms: e_asp.elapsed_ms(&e_mfa)? as f64,
            fc_fin_ms: e_fc.elapsed_ms(&e_asp)? as f64,
            d2h_ms,
            total_ms,
            ..Default::default()
        };
        for (e0, e1, e2, e3, e4) in &se_evs {
            p.se_tdnn1_ms += e1.elapsed_ms(e0)? as f64;
            p.res2net_ms += e2.elapsed_ms(e1)? as f64;
            p.se_tdnn2_ms += e3.elapsed_ms(e2)? as f64;
            p.se_gate_ms += e4.elapsed_ms(e3)? as f64;
        }
        Ok(p)
    }
}
