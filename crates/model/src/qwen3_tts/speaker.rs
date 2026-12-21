//! Pure CPU FP32 ECAPA-TDNN speaker encoder for Qwen3-TTS X-vector voice cloning.
//!
//! Matches `mlx_audio.tts.models.qwen3_tts.speaker_encoder.Qwen3TTSSpeakerEncoder`:
//! - TDNN blocks with symmetric reflect padding (`(k - 1) * d / 2`, excluding boundary sample) and ReLU
//! - Res2Net (`scale = 8`): split 0 identity, split 1 block 0, splits `i >= 2` run `block[i-1](chunk + prev)`
//! - Squeeze-and-Excitation (global avg pool -> Conv1d 1x1 ReLU -> Conv1d 1x1 Sigmoid -> scale)
//! - MFA concatenating SE-Res2Net outputs (excluding initial TDNN block 0) -> Conv1d 1x1 ReLU
//! - Attentive Statistics Pooling (global mean/std `sqrt(var + 1e-12)`, per-channel softmax over time,
//!   weighted mean/std `sqrt(max(var, 1e-12))`)
//! - Final Conv1d 1x1 projection to `enc_dim` (1024 on 0.6B, 2048 on 1.7B), NO L2 normalization.

use super::config::SpeakerEncoderConfig;
use super::weights::Conv1dF32;
use crate::safetensors::Safetensors;
use anyhow::{ensure, Result};

/// Reflect-padded causal/symmetric 1D convolution in NCL `[C, T]` format with ReLU.
#[derive(Clone)]
pub struct TdnnBlock {
    pub conv: Conv1dF32,
    pub pad: usize,
}

impl TdnnBlock {
    fn load(st: &Safetensors, prefix: &str, in_c: usize, out_c: usize, k: usize, dilation: usize) -> Result<Self> {
        let conv = Conv1dF32::load(st, &format!("{prefix}.conv"), in_c, out_c, k, dilation, 1)?;
        let pad = (k - 1) * dilation / 2;
        Ok(Self { conv, pad })
    }

    /// Forward `[in_c, t]` -> `[out_c, t]` with reflect padding and optional ReLU.
    pub fn forward(&self, x: &[f32], t: usize, apply_relu: bool) -> Vec<f32> {
        let c_in = self.conv.in_c;
        let c_out = self.conv.out_c;
        let k = self.conv.k;
        let d = self.conv.dilation;
        let pad = self.pad;
        let mut out = vec![0.0f32; c_out * t];

        if k == 1 && pad == 0 {
            // Fast 1x1 pointwise conv.
            for o in 0..c_out {
                let b = self.conv.bias[o];
                let w_row = &self.conv.weight[o * c_in..(o + 1) * c_in];
                let o_row = &mut out[o * t..(o + 1) * t];
                for ti in 0..t {
                    o_row[ti] = b;
                }
                for ic in 0..c_in {
                    let w = w_row[ic];
                    let x_row = &x[ic * t..(ic + 1) * t];
                    for ti in 0..t {
                        o_row[ti] += w * x_row[ti];
                    }
                }
                if apply_relu {
                    for v in o_row {
                        if *v < 0.0 {
                            *v = 0.0;
                        }
                    }
                }
            }
            return out;
        }

        // Reflect index matching `reflect_pad_1d` (mirrors without repeating boundary sample).
        let reflect_idx = |pos: isize| -> usize {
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
            let b = self.conv.bias[o];
            let o_row = &mut out[o * t..(o + 1) * t];
            for ti in 0..t {
                o_row[ti] = b;
            }
            for ic in 0..c_in {
                let w_k = &self.conv.weight[(o * c_in + ic) * k..(o * c_in + ic + 1) * k];
                let x_row = &x[ic * t..(ic + 1) * t];
                for ki in 0..k {
                    let w = w_k[ki];
                    let offset = (ki * d) as isize - pad as isize;
                    for ti in 0..t {
                        let xi = reflect_idx(ti as isize + offset);
                        o_row[ti] += w * x_row[xi];
                    }
                }
            }
            if apply_relu {
                for v in o_row {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }
        out
    }
}

#[derive(Clone)]
pub struct SeRes2NetBlock {
    pub tdnn1: TdnnBlock,
    pub res2net: Vec<TdnnBlock>,
    pub scale: usize,
    pub tdnn2: TdnnBlock,
    pub se_conv1: TdnnBlock,
    pub se_conv2: TdnnBlock,
}

impl SeRes2NetBlock {
    fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        scale: usize,
        se_c: usize,
        k: usize,
        dilation: usize,
    ) -> Result<Self> {
        let tdnn1 = TdnnBlock::load(st, &format!("{prefix}.tdnn1"), in_c, out_c, 1, 1)?;
        let part_c = out_c / scale;
        let mut res2net = Vec::with_capacity(scale - 1);
        for i in 0..(scale - 1) {
            res2net.push(TdnnBlock::load(
                st,
                &format!("{prefix}.res2net_block.blocks.{i}"),
                part_c,
                part_c,
                k,
                dilation,
            )?);
        }
        let tdnn2 = TdnnBlock::load(st, &format!("{prefix}.tdnn2"), out_c, out_c, 1, 1)?;
        let se_conv1 = TdnnBlock {
            conv: Conv1dF32::load(st, &format!("{prefix}.se_block.conv1"), out_c, se_c, 1, 1, 1)?,
            pad: 0,
        };
        let se_conv2 = TdnnBlock {
            conv: Conv1dF32::load(st, &format!("{prefix}.se_block.conv2"), se_c, out_c, 1, 1, 1)?,
            pad: 0,
        };
        Ok(Self { tdnn1, res2net, scale, tdnn2, se_conv1, se_conv2 })
    }

    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let c = self.tdnn2.conv.out_c;
        let h1 = self.tdnn1.forward(x, t, true);

        // Res2Net multi-scale split
        let part_c = c / self.scale;
        let mut r2 = vec![0.0f32; c * t];
        let mut prev: Vec<f32> = Vec::new();
        for s in 0..self.scale {
            let off = s * part_c * t;
            let chunk = &h1[off..off + part_c * t];
            let part_out = if s == 0 {
                chunk.to_vec()
            } else if s == 1 {
                self.res2net[0].forward(chunk, t, true)
            } else {
                let mut sum = vec![0.0f32; part_c * t];
                for i in 0..sum.len() {
                    sum[i] = chunk[i] + prev[i];
                }
                self.res2net[s - 1].forward(&sum, t, true)
            };
            r2[off..off + part_c * t].copy_from_slice(&part_out);
            prev = part_out;
        }

        let h2 = self.tdnn2.forward(&r2, t, true);

        // Squeeze-and-excitation
        let mut g_mean = vec![0.0f32; c];
        let inv_t = 1.0 / (t as f32);
        for ci in 0..c {
            let row = &h2[ci * t..(ci + 1) * t];
            let sum: f32 = row.iter().sum();
            g_mean[ci] = sum * inv_t;
        }
        let se1 = self.se_conv1.forward(&g_mean, 1, true);
        let se2 = self.se_conv2.forward(&se1, 1, false);
        let mut out = vec![0.0f32; c * t];
        for ci in 0..c {
            let gain = 1.0 / (1.0 + (-se2[ci]).exp()); // sigmoid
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

#[derive(Clone)]
pub struct SpeakerEncoder {
    pub cfg: SpeakerEncoderConfig,
    pub block0: TdnnBlock,
    pub se_blocks: Vec<SeRes2NetBlock>,
    pub mfa: TdnnBlock,
    pub asp_tdnn: TdnnBlock,
    pub asp_conv: TdnnBlock,
    pub fc: TdnnBlock,
}

impl SpeakerEncoder {
    pub fn load(st: &Safetensors, cfg: &SpeakerEncoderConfig) -> Result<Self> {
        let p = "speaker_encoder";
        let block0 = TdnnBlock::load(
            st,
            &format!("{p}.blocks.0"),
            cfg.mel_dim,
            cfg.enc_channels[0],
            cfg.enc_kernel_sizes[0],
            cfg.enc_dilations[0],
        )?;
        let mut se_blocks = Vec::with_capacity(cfg.enc_channels.len() - 2);
        for i in 1..(cfg.enc_channels.len() - 1) {
            se_blocks.push(SeRes2NetBlock::load(
                st,
                &format!("{p}.blocks.{i}"),
                cfg.enc_channels[i - 1],
                cfg.enc_channels[i],
                cfg.enc_res2net_scale,
                cfg.enc_se_channels,
                cfg.enc_kernel_sizes[i],
                cfg.enc_dilations[i],
            )?);
        }
        let mfa_c = *cfg.enc_channels.last().unwrap();
        let mfa = TdnnBlock::load(
            st,
            &format!("{p}.mfa"),
            mfa_c,
            mfa_c,
            *cfg.enc_kernel_sizes.last().unwrap(),
            *cfg.enc_dilations.last().unwrap(),
        )?;
        let asp_tdnn = TdnnBlock::load(
            st,
            &format!("{p}.asp.tdnn"),
            mfa_c * 3,
            cfg.enc_attention_channels,
            1,
            1,
        )?;
        let asp_conv = TdnnBlock {
            conv: Conv1dF32::load(
                st,
                &format!("{p}.asp.conv"),
                cfg.enc_attention_channels,
                mfa_c,
                1,
                1,
                1,
            )?,
            pad: 0,
        };
        let fc = TdnnBlock {
            conv: Conv1dF32::load(st, &format!("{p}.fc"), mfa_c * 2, cfg.enc_dim, 1, 1, 1)?,
            pad: 0,
        };
        Ok(Self {
            cfg: cfg.clone(),
            block0,
            se_blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
        })
    }

    /// Forward mel spectrogram `[n_frames, mel_dim]` -> `(speaker_emb [enc_dim], block0, mfa, asp)`.
    pub fn forward_with_intermediates(
        &self,
        mel_nlc: &[f32],
        t: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mel_dim = self.cfg.mel_dim;
        ensure!(mel_nlc.len() == t * mel_dim, "mel shape mismatch");
        ensure!(t >= 2, "mel too short ({t} frames)");

        // Transpose [T, mel_dim] -> [mel_dim, T] (NCL)
        let mut x = vec![0.0f32; mel_dim * t];
        for ti in 0..t {
            for m in 0..mel_dim {
                x[m * t + ti] = mel_nlc[ti * mel_dim + m];
            }
        }

        let b0 = self.block0.forward(&x, t, true);
        let mut cur = b0.clone();
        let mut cat = Vec::new();
        for blk in &self.se_blocks {
            cur = blk.forward(&cur, t);
            cat.extend_from_slice(&cur);
        }
        let mfa_out = self.mfa.forward(&cat, t, true);
        let c = self.mfa.conv.out_c;
        let eps = 1e-12f32;

        // Attentive statistics pooling
        let mut asp_in = vec![0.0f32; c * 3 * t];
        let inv_t = 1.0 / (t as f32);
        for ci in 0..c {
            let row = &mfa_out[ci * t..(ci + 1) * t];
            let mean: f32 = row.iter().sum::<f32>() * inv_t;
            let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_t;
            let std = (var + eps).sqrt();
            asp_in[ci * t..(ci + 1) * t].copy_from_slice(row);
            for ti in 0..t {
                asp_in[(c + ci) * t + ti] = mean;
                asp_in[(2 * c + ci) * t + ti] = std;
            }
        }

        let mut attn = self.asp_tdnn.forward(&asp_in, t, true);
        for v in &mut attn {
            *v = v.tanh();
        }
        let mut scores = self.asp_conv.forward(&attn, t, false);
        // Per-channel softmax over time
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

        let mut pooled = vec![0.0f32; c * 2];
        for ci in 0..c {
            let row = &mfa_out[ci * t..(ci + 1) * t];
            let w_row = &scores[ci * t..(ci + 1) * t];
            let mut mean = 0.0f32;
            for ti in 0..t {
                mean += w_row[ti] * row[ti];
            }
            let mut var = 0.0f32;
            for ti in 0..t {
                let d = row[ti] - mean;
                var += w_row[ti] * d * d;
            }
            pooled[ci] = mean;
            pooled[c + ci] = var.max(eps).sqrt();
        }

        let emb = self.fc.forward(&pooled, 1, false);
        Ok((emb, b0, mfa_out, pooled))
    }

    pub fn forward(&self, mel_nlc: &[f32], t: usize) -> Result<Vec<f32>> {
        let (emb, _, _, _) = self.forward_with_intermediates(mel_nlc, t)?;
        Ok(emb)
    }
}
