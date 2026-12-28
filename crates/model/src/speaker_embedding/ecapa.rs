//! Pure-Rust FP32 SpeechBrain ECAPA-TDNN speaker embedding network.
//!
//! Mirrors `speechbrain/lobes/models/ECAPA_TDNN.py` (`TDNNBlock`, `Res2NetBlock`, `SEBlock`,
//! `AttentiveStatisticsPooling`, `ECAPA_TDNN`) with the checkpoint tensor schema documented in
//! [`super`], followed by `mean_var_norm_emb` (`x - glob_mean`) and L2 normalization.

use super::{FbankFrontend, OperatingPoint, SpeakerEmbeddingConfig, sha256_hex_file};
use crate::qwen3_tts::weights::{Conv1dF32, load_f32_1d};
use crate::safetensors::{Safetensors, write_safetensors};
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

const SAMPLE_RATE: usize = 16_000;
/// Longest audio passed through one fbank + ECAPA pass (30 s).
const SINGLE_PASS_SECS: usize = 30;
/// Non-overlapping window length (15 s) for longer clips.
const WINDOW_SECS: usize = 15;
/// BatchNorm1d eval `eps` (`speechbrain.nnet.normalization.BatchNorm1d`).
const BN_EPS: f32 = 1e-5;
/// `AttentiveStatisticsPooling.eps`.
const STATS_EPS: f32 = 1e-12;

/// BatchNorm1d in eval mode, pre-folded to `x * scale + shift` per channel.
struct BatchNorm1dF32 {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl BatchNorm1dF32 {
    fn load(st: &Safetensors, prefix: &str, channels: usize) -> Result<Self> {
        let weight = load_f32_1d(st, &format!("{prefix}.weight"), channels)
            .with_context(|| format!("load {prefix}.weight"))?;
        let bias = load_f32_1d(st, &format!("{prefix}.bias"), channels)?;
        let mean = load_f32_1d(st, &format!("{prefix}.running_mean"), channels)?;
        let var = load_f32_1d(st, &format!("{prefix}.running_var"), channels)?;
        let mut scale = Vec::with_capacity(channels);
        let mut shift = Vec::with_capacity(channels);
        for c in 0..channels {
            ensure!(
                var[c].is_finite() && var[c] >= 0.0,
                "{prefix}.running_var[{c}] is invalid ({})",
                var[c]
            );
            ensure!(
                weight[c].is_finite() && bias[c].is_finite() && mean[c].is_finite(),
                "{prefix} has non-finite parameters"
            );
            let s = weight[c] / (var[c] + BN_EPS).sqrt();
            scale.push(s);
            shift.push(bias[c] - mean[c] * s);
        }
        Ok(Self { scale, shift })
    }

    /// Apply to `[channels, t]` channel-major activations in place.
    fn apply(&self, x: &mut [f32], t: usize) {
        for (c, row) in x.chunks_exact_mut(t).enumerate() {
            let s = self.scale[c];
            let b = self.shift[c];
            for v in row {
                *v = *v * s + b;
            }
        }
    }
}

/// Reflect-padded Conv1d `[c_in, t] -> [c_out, t]` (channel-major, matching PyTorch
/// `F.pad(mode="reflect")` without repeating the edge sample).
fn conv1d_reflect(conv: &Conv1dF32, x: &[f32], t: usize, pad: usize) -> Vec<f32> {
    let c_in = conv.in_c;
    let c_out = conv.out_c;
    let k = conv.k;
    let d = conv.dilation;
    let mut out = vec![0.0f32; c_out * t];
    if k == 1 && pad == 0 {
        for o in 0..c_out {
            let b = conv.bias[o];
            let w_row = &conv.weight[o * c_in..(o + 1) * c_in];
            let o_row = &mut out[o * t..(o + 1) * t];
            o_row.fill(b);
            for ic in 0..c_in {
                let w = w_row[ic];
                if w == 0.0 {
                    continue;
                }
                let x_row = &x[ic * t..(ic + 1) * t];
                for ti in 0..t {
                    o_row[ti] += w * x_row[ti];
                }
            }
        }
        return out;
    }
    let reflect = |pos: isize| -> usize {
        if t <= 1 {
            return 0;
        }
        let max = (t - 1) as isize;
        let mut p = pos;
        while p < 0 || p > max {
            if p < 0 {
                p = -p;
            } else {
                p = 2 * max - p;
            }
        }
        p as usize
    };
    for o in 0..c_out {
        let b = conv.bias[o];
        let o_row = &mut out[o * t..(o + 1) * t];
        o_row.fill(b);
        for ic in 0..c_in {
            let w_k = &conv.weight[(o * c_in + ic) * k..(o * c_in + ic + 1) * k];
            let x_row = &x[ic * t..(ic + 1) * t];
            for ki in 0..k {
                let w = w_k[ki];
                if w == 0.0 {
                    continue;
                }
                let offset = (ki * d) as isize - pad as isize;
                for ti in 0..t {
                    o_row[ti] += w * x_row[reflect(ti as isize + offset)];
                }
            }
        }
    }
    out
}

/// SpeechBrain `TDNNBlock`: `Conv1d -> ReLU -> BatchNorm1d`.
struct TdnnBnBlock {
    conv: Conv1dF32,
    bn: BatchNorm1dF32,
    pad: usize,
}

impl TdnnBnBlock {
    fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self> {
        let conv = Conv1dF32::load(
            st,
            &format!("{prefix}.conv.conv"),
            in_c,
            out_c,
            kernel_size,
            dilation,
            1,
        )
        .with_context(|| format!("load {prefix}.conv.conv"))?;
        let bn = BatchNorm1dF32::load(st, &format!("{prefix}.norm.norm"), out_c)?;
        Ok(Self {
            conv,
            bn,
            pad: (kernel_size - 1) * dilation / 2,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = conv1d_reflect(&self.conv, x, t, self.pad);
        for v in &mut out {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        self.bn.apply(&mut out, t);
        out
    }
}

/// SpeechBrain `SERes2NetBlock`: `TDNN1 -> Res2Net -> TDNN2 -> SE -> + residual`.
struct SeRes2NetBlock {
    tdnn1: TdnnBnBlock,
    res2net: Vec<TdnnBnBlock>,
    scale: usize,
    tdnn2: TdnnBnBlock,
    se_conv1: Conv1dF32,
    se_conv2: Conv1dF32,
    channels: usize,
}

impl SeRes2NetBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        scale: usize,
        se_channels: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self> {
        let tdnn1 = TdnnBnBlock::load(st, &format!("{prefix}.tdnn1"), in_c, out_c, 1, 1)?;
        let part = out_c / scale;
        let mut res2net = Vec::with_capacity(scale - 1);
        for j in 0..scale - 1 {
            res2net.push(TdnnBnBlock::load(
                st,
                &format!("{prefix}.res2net_block.blocks.{j}"),
                part,
                part,
                kernel_size,
                dilation,
            )?);
        }
        let tdnn2 = TdnnBnBlock::load(st, &format!("{prefix}.tdnn2"), out_c, out_c, 1, 1)?;
        let se_conv1 = Conv1dF32::load(
            st,
            &format!("{prefix}.se_block.conv1.conv"),
            out_c,
            se_channels,
            1,
            1,
            1,
        )?;
        let se_conv2 = Conv1dF32::load(
            st,
            &format!("{prefix}.se_block.conv2.conv"),
            se_channels,
            out_c,
            1,
            1,
            1,
        )?;
        Ok(Self {
            tdnn1,
            res2net,
            scale,
            tdnn2,
            se_conv1,
            se_conv2,
            channels: out_c,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let c = self.channels;
        let part = c / self.scale;
        let part_len = part * t;
        let h1 = self.tdnn1.forward(x, t);
        let mut r2 = vec![0.0f32; c * t];
        let mut prev: Vec<f32> = Vec::new();
        for s in 0..self.scale {
            let off = s * part_len;
            let chunk = &h1[off..off + part_len];
            let y: Vec<f32> = if s == 0 {
                chunk.to_vec()
            } else if s == 1 {
                self.res2net[0].forward(chunk, t)
            } else {
                let mut sum = vec![0.0f32; part_len];
                for i in 0..part_len {
                    sum[i] = chunk[i] + prev[i];
                }
                self.res2net[s - 1].forward(&sum, t)
            };
            r2[off..off + part_len].copy_from_slice(&y);
            prev = y;
        }

        let h2 = self.tdnn2.forward(&r2, t);
        // SEBlock: channel mean over time -> conv1+ReLU -> conv2 -> sigmoid -> scale `h2`.
        let inv_t = 1.0 / t as f32;
        let mut mean = vec![0.0f32; c];
        for (ci, slot) in mean.iter_mut().enumerate() {
            let row = &h2[ci * t..(ci + 1) * t];
            *slot = row.iter().sum::<f32>() * inv_t;
        }
        let mut se = conv1d_reflect(&self.se_conv1, &mean, 1, 0);
        for v in &mut se {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let se = conv1d_reflect(&self.se_conv2, &se, 1, 0);
        let mut out = vec![0.0f32; c * t];
        for ci in 0..c {
            let gain = 1.0 / (1.0 + (-se[ci]).exp());
            let h_row = &h2[ci * t..(ci + 1) * t];
            let x_row = &x[ci * t..(ci + 1) * t];
            let o_row = &mut out[ci * t..(ci + 1) * t];
            for ti in 0..t {
                o_row[ti] = h_row[ti] * gain + x_row[ti];
            }
        }
        out
    }
}

/// Global-context `AttentiveStatisticsPooling` returning `[2 * channels]`.
struct AttentiveStatisticsPooling {
    global_context: bool,
    tdnn: TdnnBnBlock,
    conv: Conv1dF32,
    channels: usize,
}

impl AttentiveStatisticsPooling {
    fn load(
        st: &Safetensors,
        channels: usize,
        attention_channels: usize,
        global_context: bool,
    ) -> Result<Self> {
        let in_c = if global_context {
            channels * 3
        } else {
            channels
        };
        let tdnn = TdnnBnBlock::load(st, "asp.tdnn", in_c, attention_channels, 1, 1)?;
        let conv = Conv1dF32::load(st, "asp.conv.conv", attention_channels, channels, 1, 1, 1)?;
        Ok(Self {
            global_context,
            tdnn,
            conv,
            channels,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let c = self.channels;
        let attn_in = if self.global_context {
            let (g_mean, g_std) = channel_stats(x, t, c, None);
            let mut v = vec![0.0f32; 3 * c * t];
            v[..c * t].copy_from_slice(x);
            for ci in 0..c {
                v[(c + ci) * t..(c + ci + 1) * t].fill(g_mean[ci]);
                v[(2 * c + ci) * t..(2 * c + ci + 1) * t].fill(g_std[ci]);
            }
            v
        } else {
            x.to_vec()
        };
        let attn = self.tdnn.forward(&attn_in, t);
        let attn: Vec<f32> = attn.into_iter().map(|v| v.tanh()).collect();
        let mut scores = conv1d_reflect(&self.conv, &attn, t, 0);
        // Per-channel softmax over time.
        for ci in 0..c {
            let row = &mut scores[ci * t..(ci + 1) * t];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let (mean, std) = channel_stats(x, t, c, Some(&scores));
        let mut pooled = vec![0.0f32; 2 * c];
        pooled[..c].copy_from_slice(&mean);
        pooled[c..].copy_from_slice(&std);
        pooled
    }
}

/// Per-channel weighted mean and `sqrt(max(var, 1e-12))` std over time.
///
/// `weights = None` uses uniform `1 / t` per frame (SpeechBrain `mask.sum() == t`);
/// `weights = Some([channels, t])` uses the per-channel attention softmax weights.
fn channel_stats(
    x: &[f32],
    t: usize,
    channels: usize,
    weights: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let inv_t = 1.0f64 / t as f64;
    let mut mean = vec![0.0f32; channels];
    let mut std = vec![0.0f32; channels];
    for ci in 0..channels {
        let row = &x[ci * t..(ci + 1) * t];
        let w_row = weights.map(|w| &w[ci * t..(ci + 1) * t]);
        let mut m = 0.0f64;
        match w_row {
            Some(w) => {
                for ti in 0..t {
                    m += w[ti] as f64 * row[ti] as f64;
                }
            }
            None => {
                for &v in row {
                    m += v as f64;
                }
                m *= inv_t;
            }
        }
        let m32 = m as f32;
        let mut var = 0.0f64;
        match w_row {
            Some(w) => {
                for ti in 0..t {
                    let d = row[ti] as f64 - m32 as f64;
                    var += w[ti] as f64 * d * d;
                }
            }
            None => {
                for &v in row {
                    let d = v as f64 - m32 as f64;
                    var += d * d;
                }
                var *= inv_t;
            }
        }
        mean[ci] = m32;
        std[ci] = (var as f32).max(STATS_EPS).sqrt();
    }
    (mean, std)
}

fn l2_normalize_in_place(v: &mut [f32]) -> Result<()> {
    ensure!(!v.is_empty(), "empty embedding");
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "embedding contains non-finite values"
    );
    let norm: f64 = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    ensure!(norm.is_finite(), "embedding norm is non-finite");
    if norm < 1e-12 {
        bail!("embedding has zero norm");
    }
    let inv = (1.0 / norm) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "normalized embedding contains non-finite values"
    );
    Ok(())
}

/// Immutable pure-Rust FP32 SpeechBrain ECAPA-TDNN speaker embedding network (`Send + Sync`).
pub struct EcapaTdnn {
    fbank: FbankFrontend,
    n_mels: usize,
    embedding_dim: usize,
    std_norm: bool,
    block0: TdnnBnBlock,
    se_blocks: Vec<SeRes2NetBlock>,
    mfa: TdnnBnBlock,
    asp: AttentiveStatisticsPooling,
    asp_bn: BatchNorm1dF32,
    fc: Conv1dF32,
    glob_mean: Vec<f32>,
    glob_std: Vec<f32>,
}

impl EcapaTdnn {
    /// Load and SHA-256-verify `dir/config.json` + `dir/model.safetensors`.
    pub fn load(dir: &Path) -> Result<(Self, SpeakerEmbeddingConfig)> {
        let cfg = SpeakerEmbeddingConfig::from_dir(dir)?
            .with_context(|| format!("not an ecapa_tdnn_speaker checkpoint: {}", dir.display()))?;
        cfg.verify_weights_sha256(dir)?;
        let st = Safetensors::open_dir(dir)?;

        let c = &cfg.channels;
        let k = &cfg.kernel_sizes;
        let d = &cfg.dilations;
        let block0 = TdnnBnBlock::load(&st, "blocks.0", cfg.n_mels, c[0], k[0], d[0])?;
        let mut se_blocks = Vec::with_capacity(c.len() - 2);
        for b in 1..c.len() - 1 {
            se_blocks.push(
                SeRes2NetBlock::load(
                    &st,
                    &format!("blocks.{b}"),
                    c[b - 1],
                    c[b],
                    cfg.res2net_scale,
                    cfg.se_channels,
                    k[b],
                    d[b],
                )
                .with_context(|| format!("load blocks.{b}"))?,
            );
        }
        let last = c.len() - 1;
        let mfa_in = c[last - 1] * (c.len() - 2);
        let c4 = c[last];
        let mfa = TdnnBnBlock::load(&st, "mfa", mfa_in, c4, k[last], d[last])?;
        let asp =
            AttentiveStatisticsPooling::load(&st, c4, cfg.attention_channels, cfg.global_context)?;
        let asp_bn = BatchNorm1dF32::load(&st, "asp_bn.norm", 2 * c4)?;
        let fc = Conv1dF32::load(&st, "fc.conv", 2 * c4, cfg.embedding_dim, 1, 1, 1)?;
        let glob_mean = load_f32_1d(&st, "mean_var_norm_emb.glob_mean", cfg.embedding_dim)?;
        let std_norm = cfg.fbank.std_norm;
        let glob_std = if st.contains("mean_var_norm_emb.glob_std") {
            let v = st.read_f32("mean_var_norm_emb.glob_std")?;
            ensure!(
                v.len() == 1 || v.len() == cfg.embedding_dim,
                "mean_var_norm_emb.glob_std len {} must be 1 or {}",
                v.len(),
                cfg.embedding_dim
            );
            ensure!(
                v.iter().all(|x| x.is_finite()) && (!std_norm || v.iter().all(|x| *x != 0.0)),
                "mean_var_norm_emb.glob_std must be finite (and nonzero with fbank.std_norm = true)"
            );
            v
        } else {
            ensure!(
                !std_norm,
                "missing mean_var_norm_emb.glob_std with fbank.std_norm = true"
            );
            vec![1.0]
        };
        let fbank = FbankFrontend::new(&cfg.fbank).context("build ECAPA fbank frontend")?;
        Ok((
            Self {
                fbank,
                n_mels: cfg.n_mels,
                embedding_dim: cfg.embedding_dim,
                std_norm,
                block0,
                se_blocks,
                mfa,
                asp,
                asp_bn,
                fc,
                glob_mean,
                glob_std,
            },
            cfg,
        ))
    }

    /// The SpeechBrain fbank frontend (`[pcm] -> [t, n_mels]` post-`mean_var_norm` features),
    /// shared with GPU engines that run `forward_fbank` on the same features.
    pub fn fbank(&self) -> &FbankFrontend {
        &self.fbank
    }

    /// Forward post-`mean_var_norm` fbank features `[t, n_mels]` to the L2-normalized embedding.
    pub fn forward_fbank(&self, fbank_nlc: &[f32], t: usize) -> Result<Vec<f32>> {
        ensure!(t >= 1, "fbank needs at least 1 frame");
        ensure!(
            fbank_nlc.len() == t * self.n_mels,
            "fbank shape mismatch: len {} != {t} x {}",
            fbank_nlc.len(),
            self.n_mels
        );
        ensure!(
            fbank_nlc.iter().all(|v| v.is_finite()),
            "fbank features contain non-finite values"
        );
        // [T, M] -> [M, T] channel-major.
        let mut x = vec![0.0f32; self.n_mels * t];
        for ti in 0..t {
            let row = &fbank_nlc[ti * self.n_mels..(ti + 1) * self.n_mels];
            for m in 0..self.n_mels {
                x[m * t + ti] = row[m];
            }
        }
        let mut cur = self.block0.forward(&x, t);
        let mut cat = Vec::new();
        for blk in &self.se_blocks {
            cur = blk.forward(&cur, t);
            cat.extend_from_slice(&cur);
        }
        let mfa = self.mfa.forward(&cat, t);
        let mut pooled = self.asp.forward(&mfa, t);
        self.asp_bn.apply(&mut pooled, 1);
        let raw = conv1d_reflect(&self.fc, &pooled, 1, 0);
        self.finalize(&raw)
    }

    /// Debug taps for engine parity tests: the intermediate activations of [`Self::forward_fbank`]
    /// (`block0`, `se_blocks.{b}`, `mfa`, `asp.attn`, `asp.scores`, `asp.pooled`, `fc`), all
    /// channel-major `[C, T]` (or `[C]` for the vectors).
    #[doc(hidden)]
    pub fn forward_fbank_taps(&self, fbank_nlc: &[f32], t: usize) -> Result<Vec<(String, Vec<f32>)>> {
        ensure!(t >= 1, "fbank needs at least 1 frame");
        let mut x = vec![0.0f32; self.n_mels * t];
        for ti in 0..t {
            let row = &fbank_nlc[ti * self.n_mels..(ti + 1) * self.n_mels];
            for m in 0..self.n_mels {
                x[m * t + ti] = row[m];
            }
        }
        let mut taps = Vec::new();
        let mut cur = self.block0.forward(&x, t);
        taps.push(("block0".to_string(), cur.clone()));
        let mut cat = Vec::new();
        for (b, blk) in self.se_blocks.iter().enumerate() {
            if b == 0 {
                // First block with internal taps (engine parity bisection).
                let c = blk.channels;
                let part = c / blk.scale;
                let part_len = part * t;
                let h1 = blk.tdnn1.forward(&cur, t);
                taps.push(("se0.tdnn1".to_string(), h1.clone()));
                let mut r2 = vec![0.0f32; c * t];
                let mut prev: Vec<f32> = Vec::new();
                for s in 0..blk.scale {
                    let off = s * part_len;
                    let chunk = &h1[off..off + part_len];
                    let y: Vec<f32> = if s == 0 {
                        chunk.to_vec()
                    } else if s == 1 {
                        blk.res2net[0].forward(chunk, t)
                    } else {
                        let mut sum = vec![0.0f32; part_len];
                        for i in 0..part_len {
                            sum[i] = chunk[i] + prev[i];
                        }
                        blk.res2net[s - 1].forward(&sum, t)
                    };
                    taps.push((format!("se0.res2net.{s}"), y.clone()));
                    r2[off..off + part_len].copy_from_slice(&y);
                    prev = y;
                }
                taps.push(("se0.r2".to_string(), r2.clone()));
                let h2 = blk.tdnn2.forward(&r2, t);
                taps.push(("se0.tdnn2".to_string(), h2.clone()));
                let inv_t = 1.0 / t as f32;
                let mut mean = vec![0.0f32; c];
                for (ci, slot) in mean.iter_mut().enumerate() {
                    let row = &h2[ci * t..(ci + 1) * t];
                    *slot = row.iter().sum::<f32>() * inv_t;
                }
                taps.push(("se0.mean".to_string(), mean.clone()));
                let mut se = conv1d_reflect(&blk.se_conv1, &mean, 1, 0);
                for v in &mut se {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                taps.push(("se0.se_h".to_string(), se.clone()));
                let se = conv1d_reflect(&blk.se_conv2, &se, 1, 0);
                taps.push(("se0.se".to_string(), se.clone()));
                let mut out = vec![0.0f32; c * t];
                for ci in 0..c {
                    let gain = 1.0 / (1.0 + (-se[ci]).exp());
                    let h_row = &h2[ci * t..(ci + 1) * t];
                    let x_row = &cur[ci * t..(ci + 1) * t];
                    let o_row = &mut out[ci * t..(ci + 1) * t];
                    for ti in 0..t {
                        o_row[ti] = h_row[ti] * gain + x_row[ti];
                    }
                }
                cur = out;
            } else {
                cur = blk.forward(&cur, t);
            }
            taps.push((format!("se_blocks.{b}"), cur.clone()));
            cat.extend_from_slice(&cur);
        }
        let mfa = self.mfa.forward(&cat, t);
        taps.push(("mfa".to_string(), mfa.clone()));
        let attn_in = {
            let (g_mean, g_std) = channel_stats(&mfa, t, self.asp.channels, None);
            let mut v = vec![0.0f32; 3 * self.asp.channels * t];
            v[..self.asp.channels * t].copy_from_slice(&mfa);
            for ci in 0..self.asp.channels {
                v[(self.asp.channels + ci) * t..(self.asp.channels + ci + 1) * t].fill(g_mean[ci]);
                v[(2 * self.asp.channels + ci) * t..(2 * self.asp.channels + ci + 1) * t].fill(g_std[ci]);
            }
            v
        };
        let attn = self.asp.tdnn.forward(&attn_in, t);
        let attn: Vec<f32> = attn.into_iter().map(|v| v.tanh()).collect();
        taps.push(("asp.attn".to_string(), attn.clone()));
        let mut scores = conv1d_reflect(&self.asp.conv, &attn, t, 0);
        for ci in 0..self.asp.channels {
            let row = &mut scores[ci * t..(ci + 1) * t];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        taps.push(("asp.scores".to_string(), scores.clone()));
        let (mean, std) = channel_stats(&mfa, t, self.asp.channels, Some(&scores));
        let mut pooled = vec![0.0f32; 2 * self.asp.channels];
        pooled[..self.asp.channels].copy_from_slice(&mean);
        pooled[self.asp.channels..].copy_from_slice(&std);
        taps.push(("asp.pooled".to_string(), pooled.clone()));
        self.asp_bn.apply(&mut pooled, 1);
        let raw = conv1d_reflect(&self.fc, &pooled, 1, 0);
        taps.push(("fc".to_string(), raw.clone()));
        Ok(taps)
    }

    /// Embed 16 kHz mono PCM (`[-1, 1]`), L2-normalized.
    ///
    /// Clips up to 30 s run in one fbank + ECAPA pass; longer clips are embedded in non-overlapping
    /// 15 s windows (a trailing `< 1 s` tail is dropped), averaged and re-normalized so scratch
    /// memory stays bounded.
    pub fn embed_16k(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(
            pcm_16k.iter().all(|v| v.is_finite()),
            "PCM contains non-finite samples"
        );
        if pcm_16k.len() <= SINGLE_PASS_SECS * SAMPLE_RATE {
            let (feats, t) = self.fbank.extract(pcm_16k)?;
            return self.forward_fbank(&feats, t);
        }
        let window = WINDOW_SECS * SAMPLE_RATE;
        let mut acc = vec![0.0f32; self.embedding_dim];
        let mut n = 0usize;
        for chunk in pcm_16k.chunks(window) {
            if n > 0 && chunk.len() < SAMPLE_RATE {
                break; // drop a trailing < 1 s tail
            }
            let (feats, t) = self.fbank.extract(chunk)?;
            let emb = self.forward_fbank(&feats, t)?;
            for (a, e) in acc.iter_mut().zip(&emb) {
                *a += *e;
            }
            n += 1;
        }
        ensure!(n > 0, "no ECAPA windows extracted");
        let inv_n = 1.0 / n as f32;
        for a in &mut acc {
            *a *= inv_n;
        }
        l2_normalize_in_place(&mut acc)?;
        Ok(acc)
    }

    fn finalize(&self, raw: &[f32]) -> Result<Vec<f32>> {
        let dim = self.embedding_dim;
        ensure!(
            raw.len() == dim,
            "ECAPA output length {} != embedding_dim {dim}",
            raw.len()
        );
        let mut v = vec![0.0f32; dim];
        for d in 0..dim {
            let mut x = raw[d] - self.glob_mean[d];
            if self.std_norm {
                let sd = if self.glob_std.len() == 1 {
                    self.glob_std[0]
                } else {
                    self.glob_std[d]
                };
                x /= sd;
            }
            v[d] = x;
        }
        l2_normalize_in_place(&mut v)?;
        Ok(v)
    }
}

fn lcg_next(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*seed >> 33) as f32) / ((1u64 << 31) as f32);
    (u - 0.5) * 0.1
}

fn push_rand(
    owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    seed: &mut u64,
    name: &str,
    shape: &[usize],
) {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| lcg_next(seed)).collect();
    owned.push((name.to_string(), shape.to_vec(), vals));
}

fn push_const(
    owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    name: &str,
    shape: &[usize],
    val: f32,
) {
    let n: usize = shape.iter().product();
    owned.push((name.to_string(), shape.to_vec(), vec![val; n]));
}

fn push_norm(owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>, prefix: &str, channels: usize) {
    push_const(owned, &format!("{prefix}.weight"), &[channels], 1.0);
    push_const(owned, &format!("{prefix}.bias"), &[channels], 0.0);
    push_const(owned, &format!("{prefix}.running_mean"), &[channels], 0.0);
    push_const(owned, &format!("{prefix}.running_var"), &[channels], 1.0);
}

/// Shape of the synthetic ECAPA-TDNN checkpoints written by [`write_ecapa_dir`].
struct EcapaShape {
    channels: [usize; 5],
    kernels: [usize; 5],
    dilations: [usize; 5],
    scale: usize,
    se: usize,
    attn: usize,
    dim: usize,
    n_mels: usize,
}

/// Tiny (16-wide) shapes: forward passes finish in milliseconds.
const TINY_ECAPA_SHAPE: EcapaShape = EcapaShape {
    channels: [16, 16, 16, 16, 48],
    kernels: [5, 3, 3, 3, 1],
    dilations: [1, 2, 3, 4, 1],
    scale: 4,
    se: 8,
    attn: 8,
    dim: 16,
    n_mels: 80,
};

/// The published `speechbrain/spkrec-ecapa-voxceleb` shapes (`~87 MiB` of F32 weights): for
/// latency harnesses that run without the real export.
const REAL_ECAPA_SHAPE: EcapaShape = EcapaShape {
    channels: [1024, 1024, 1024, 1024, 3072],
    kernels: [5, 3, 3, 3, 1],
    dilations: [1, 2, 3, 4, 1],
    scale: 8,
    se: 128,
    attn: 128,
    dim: 192,
    n_mels: 80,
};

/// Write a tiny synthetic ECAPA-TDNN checkpoint directory for tests.
///
/// Uses `n_mels = 80, channels = [16, 16, 16, 16, 48], res2net_scale = 4, se_channels = 8,
/// attention_channels = 8, embedding_dim = 16` so forward passes finish in milliseconds.
#[doc(hidden)]
pub fn write_tiny_ecapa_dir(
    dir: &Path,
    operating_point: Option<OperatingPoint>,
) -> Result<SpeakerEmbeddingConfig> {
    write_ecapa_dir(dir, operating_point, &TINY_ECAPA_SHAPE)
}

/// Write a synthetic ECAPA-TDNN checkpoint with the published model's shapes and random weights
/// (`~87 MiB`), for latency harnesses that run without the real export.
#[doc(hidden)]
pub fn write_real_shape_ecapa_dir(
    dir: &Path,
    operating_point: Option<OperatingPoint>,
) -> Result<SpeakerEmbeddingConfig> {
    write_ecapa_dir(dir, operating_point, &REAL_ECAPA_SHAPE)
}

fn write_ecapa_dir(
    dir: &Path,
    operating_point: Option<OperatingPoint>,
    shape: &EcapaShape,
) -> Result<SpeakerEmbeddingConfig> {
    let EcapaShape { channels, kernels, dilations, scale, se, attn, dim, n_mels } = *shape;
    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut seed = 0x5eed_1234_5678u64;

    push_rand(
        &mut owned,
        &mut seed,
        "blocks.0.conv.conv.weight",
        &[channels[0], n_mels, kernels[0]],
    );
    push_rand(
        &mut owned,
        &mut seed,
        "blocks.0.conv.conv.bias",
        &[channels[0]],
    );
    push_norm(&mut owned, "blocks.0.norm.norm", channels[0]);

    for b in 1..4 {
        let c = channels[b];
        let part = c / scale;
        let prefix = format!("blocks.{b}");
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.tdnn1.conv.conv.weight"),
            &[c, channels[b - 1], 1],
        );
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.tdnn1.conv.conv.bias"),
            &[c],
        );
        push_norm(&mut owned, &format!("{prefix}.tdnn1.norm.norm"), c);
        for j in 0..scale - 1 {
            let r = format!("{prefix}.res2net_block.blocks.{j}");
            push_rand(
                &mut owned,
                &mut seed,
                &format!("{r}.conv.conv.weight"),
                &[part, part, kernels[b]],
            );
            push_rand(
                &mut owned,
                &mut seed,
                &format!("{r}.conv.conv.bias"),
                &[part],
            );
            push_norm(&mut owned, &format!("{r}.norm.norm"), part);
        }
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.tdnn2.conv.conv.weight"),
            &[c, c, 1],
        );
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.tdnn2.conv.conv.bias"),
            &[c],
        );
        push_norm(&mut owned, &format!("{prefix}.tdnn2.norm.norm"), c);
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.se_block.conv1.conv.weight"),
            &[se, c, 1],
        );
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.se_block.conv1.conv.bias"),
            &[se],
        );
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.se_block.conv2.conv.weight"),
            &[c, se, 1],
        );
        push_rand(
            &mut owned,
            &mut seed,
            &format!("{prefix}.se_block.conv2.conv.bias"),
            &[c],
        );
    }

    let c4 = channels[4];
    push_rand(
        &mut owned,
        &mut seed,
        "mfa.conv.conv.weight",
        &[c4, channels[3] * 3, kernels[4]],
    );
    push_rand(&mut owned, &mut seed, "mfa.conv.conv.bias", &[c4]);
    push_norm(&mut owned, "mfa.norm.norm", c4);

    push_rand(
        &mut owned,
        &mut seed,
        "asp.tdnn.conv.conv.weight",
        &[attn, c4 * 3, 1],
    );
    push_rand(&mut owned, &mut seed, "asp.tdnn.conv.conv.bias", &[attn]);
    push_norm(&mut owned, "asp.tdnn.norm.norm", attn);
    push_rand(
        &mut owned,
        &mut seed,
        "asp.conv.conv.weight",
        &[c4, attn, 1],
    );
    push_rand(&mut owned, &mut seed, "asp.conv.conv.bias", &[c4]);
    push_norm(&mut owned, "asp_bn.norm", c4 * 2);

    push_rand(&mut owned, &mut seed, "fc.conv.weight", &[dim, c4 * 2, 1]);
    push_rand(&mut owned, &mut seed, "fc.conv.bias", &[dim]);
    push_rand(&mut owned, &mut seed, "mean_var_norm_emb.glob_mean", &[dim]);
    push_const(&mut owned, "mean_var_norm_emb.glob_std", &[1], 1.0);

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, s, v)| (n.as_str(), "F32", s.as_slice(), bytemuck::cast_slice(v)))
        .collect();
    let weights_path = dir.join("model.safetensors");
    write_safetensors(&weights_path, &refs)?;
    let sha = sha256_hex_file(&weights_path)?;

    let mut cfg = serde_json::json!({
        "model_type": super::MODEL_TYPE,
        "frontend_version": 1,
        "embedding_dim": dim,
        "n_mels": n_mels,
        "channels": channels,
        "kernel_sizes": kernels,
        "dilations": dilations,
        "res2net_scale": scale,
        "se_channels": se,
        "attention_channels": attn,
        "global_context": true,
        "weights_sha256": sha,
        "fbank": {
            "sample_rate": 16000, "n_mels": n_mels, "n_fft": 400, "win_length": 400,
            "hop_length": 160, "f_min": 0.0, "f_max": 8000.0,
            "norm_type": "sentence", "std_norm": false
        }
    });
    if let Some(op) = operating_point {
        cfg["operating_point"] = serde_json::json!({
            "accept_threshold": op.accept_threshold,
            "ambiguity_margin": op.ambiguity_margin,
            "min_speech_ms": op.min_speech_ms,
            "overlap_threshold": op.overlap_threshold,
        });
    }
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, cfg.to_string())
        .with_context(|| format!("write {}", cfg_path.display()))?;
    SpeakerEmbeddingConfig::from_dir(dir)?.context("synthetic ECAPA config was not written")
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use std::f32::consts::PI;

    fn tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / 16_000.0).sin() * amp)
            .collect()
    }

    #[test]
    fn ecapa_forward_unit_norm_and_deterministic() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = write_tiny_ecapa_dir(dir.path(), None)?;
        let (ecapa, loaded_cfg) = EcapaTdnn::load(dir.path())?;
        assert_eq!(loaded_cfg.model_key(), cfg.model_key());
        assert_eq!(loaded_cfg.embedding_dim, 16);
        assert_eq!(loaded_cfg.n_mels, 80);

        let frontend = FbankFrontend::new(&loaded_cfg.fbank)?;
        let pcm = tone(16_000, 220.0, 0.3);
        let (feats, t) = frontend.extract(&pcm)?;

        let e1 = ecapa.forward_fbank(&feats, t)?;
        let e2 = ecapa.forward_fbank(&feats, t)?;
        assert_eq!(e1.len(), loaded_cfg.embedding_dim);
        assert!(e1.iter().all(|v| v.is_finite()));
        let norm = e1.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");
        assert_eq!(e1, e2, "forward must be deterministic");
        assert_eq!(
            ecapa.embed_16k(&pcm)?,
            e1,
            "embed_16k must match forward_fbank"
        );
        Ok(())
    }

    #[test]
    fn ecapa_long_clip_windows_without_oom() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_tiny_ecapa_dir(dir.path(), None)?;
        let (ecapa, cfg) = EcapaTdnn::load(dir.path())?;
        let pcm = tone(720_000, 220.0, 0.3); // 45 s at 16 kHz
        assert_eq!(pcm.len(), 45 * 16_000);
        let emb = ecapa.embed_16k(&pcm)?;
        assert_eq!(emb.len(), cfg.embedding_dim);
        assert!(emb.iter().all(|v| v.is_finite()));
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");
        Ok(())
    }

    fn read_npy_f32(path: &Path) -> Result<Vec<f32>> {
        let bytes = std::fs::read(path)?;
        anyhow::ensure!(
            bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY",
            "bad npy magic in {}",
            path.display()
        );
        let major = bytes[6];
        let (hdr_len, hdr_start) = match major {
            1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
            2 | 3 => (
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
                12usize,
            ),
            other => anyhow::bail!("unsupported npy version {other}"),
        };
        let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len])?;
        anyhow::ensure!(
            hdr.contains("'<f4'") || hdr.contains("\"<f4\""),
            "npy must be little-endian f32: {hdr}"
        );
        anyhow::ensure!(
            !hdr.contains("'fortran_order': True") && !hdr.contains("\"fortran_order\": True"),
            "npy must be C order"
        );
        let data = &bytes[hdr_start + hdr_len..];
        anyhow::ensure!(
            data.len() % 4 == 0,
            "npy float32 data size {} not divisible by 4",
            data.len()
        );
        Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    #[test]
    #[ignore = "requires VOICE_ID_REF_DIR fixtures from tools/voice_id_reference/export_ecapa.py --fixture-wav"]
    fn speechbrain_reference_parity() -> Result<()> {
        let dir = std::path::PathBuf::from(
            std::env::var("VOICE_ID_REF_DIR")
                .expect("set VOICE_ID_REF_DIR to the fixture directory"),
        );
        let (ecapa, cfg) = EcapaTdnn::load(&dir)?;
        let (pcm, _dur) = crate::cohere_audio::load_wav_16k_mono(&dir.join("audio.wav"))?;
        let frontend = FbankFrontend::new(&cfg.fbank)?;
        let (feats, t) = frontend.extract(&pcm)?;

        let ref_fbank = read_npy_f32(&dir.join("fbank.npy"))?;
        assert_eq!(ref_fbank.len(), feats.len(), "fbank frame count mismatch");
        let fbank_diff = feats
            .iter()
            .zip(&ref_fbank)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("fbank_diff={fbank_diff}");
        assert!(fbank_diff < 1e-4, "max |fbank_diff| = {fbank_diff}");

        let rust_emb = ecapa.forward_fbank(&feats, t)?;
        assert_eq!(rust_emb, ecapa.embed_16k(&pcm)?);
        let ref_emb = read_npy_f32(&dir.join("norm_emb.npy"))?;
        assert_eq!(rust_emb.len(), ref_emb.len());
        let emb_diff = rust_emb
            .iter()
            .zip(&ref_emb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dot: f32 = rust_emb.iter().zip(&ref_emb).map(|(a, b)| a * b).sum();
        let n1: f32 = rust_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n2: f32 = ref_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cosine = dot / (n1 * n2);
        eprintln!("emb_diff={emb_diff} cosine={cosine}");
        assert!(emb_diff < 1e-4, "max |emb_diff| = {emb_diff}");
        assert!(cosine > 0.99999, "cosine = {cosine}");
        Ok(())
    }
}
