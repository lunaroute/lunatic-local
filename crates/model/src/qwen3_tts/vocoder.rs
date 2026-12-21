//! CPU FP32 Qwen3-TTS 12 Hz Streaming Vocoder Decoder.
//!
//! Architecture (`speech_tokenizer/config.json` decoder):
//! - `SplitRVQ`: 1 semantic codebook + 15 acoustic codebooks (`dim = 256`, `bins = 2048`),
//!   projected independently by `rvq_first.output_proj` and `rvq_rest.output_proj` (`256 -> 512`) and summed.
//! - `pre_conv`: `CausalConv1d(512 -> 1024, k = 3)`.
//! - `pre_transformer`: `input_proj(1024 -> 512)` -> 8L SWA=72 transformer (`16Q/16KV`, `head_dim = 64`,
//!   `rope_theta = 10000`, `rms_norm_eps = 1e-5`, NO QK-norm, separate LayerScale on attn & MLP) ->
//!   `norm` -> `output_proj(512 -> 1024)`.
//! - `upsample` (×2): stateless `CausalTransposeConv1d(1024 -> 1024, k = 2, s = 2)` + `ConvNeXtBlock`.
//! - `decoder.0`: `CausalConv1d(1024 -> 1536, k = 7)`.
//! - `decoder.1..5`: `SnakeBeta` -> overlap-add `CausalTransposeConv1d(k = 2*r, s = r)` (`r ∈ [8,5,4,3]`,
//!   bias subtracted from carried tail) -> 3× `ResidualUnit` (`dilations [1, 3, 9]`).
//! - `decoder.5`: `SnakeBeta(96)`.
//! - `decoder.6`: `CausalConv1d(96 -> 1, k = 7)` -> `clamp(-1.0, 1.0)`.
//!
//! Every frame (`12.5 Hz`) produces **exact** `1920` samples at `24 kHz`.

use super::config::VocoderDecoderConfig;
use super::talker::{apply_rope_split_half, rmsnorm_inplace, silu};
use super::weights::{load_f32_1d, load_rvq_codebook, Conv1dF32, ConvT1dF32, LinearF32, SnakeBetaParams};
use crate::safetensors::Safetensors;
use anyhow::{ensure, Result};

/// Exact Gaussian Error Linear Unit (`tanh` approximation? No — exact erf matching `mlx.nn.gelu`!).
#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 max error)
    let z = (x as f64) * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-az * az).exp();
    (0.5 * (x as f64) * (1.0 + sign * y)) as f32
}

/// Apply SnakeBeta activation in-place on NLC `[t, c]` buffer.
fn snake_beta_inplace(x: &mut [f32], t: usize, c: usize, p: &SnakeBetaParams) {
    for ti in 0..t {
        let row = &mut x[ti * c..(ti + 1) * c];
        for ci in 0..c {
            let v = row[ci];
            let s = (v * p.exp_alpha[ci]).sin();
            row[ci] = v + p.inv_beta[ci] * s * s;
        }
    }
}

/// Causal 1D convolution with explicit left-context state buffer in NLC `[T, C]` layout.
#[derive(Clone)]
pub struct CausalConv1d {
    pub w: Conv1dF32,
    pub pad: usize,
}

impl CausalConv1d {
    pub fn new(w: Conv1dF32) -> Self {
        let pad = (w.k - 1) * w.dilation;
        Self { w, pad }
    }

    pub fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self::new(Conv1dF32::load(st, prefix, in_c, out_c, k, dilation, groups)?))
    }

    /// Forward NLC `[t, in_c]` updating `state` (`[pad, in_c]`) and returning `[t, out_c]`.
    pub fn step(&self, x: &[f32], t: usize, state: &mut Vec<f32>) -> Vec<f32> {
        let c_in = self.w.in_c;
        let c_out = self.w.out_c;
        let k = self.w.k;
        let d = self.w.dilation;
        let pad = self.pad;
        let g = self.w.groups;
        let in_per_g = c_in / g;

        if state.len() != pad * c_in {
            state.clear();
            state.resize(pad * c_in, 0.0);
        }

        // Fast path for 1x1 pointwise causal conv (no padding/state).
        if k == 1 && pad == 0 && g == 1 {
            let mut out = vec![0.0f32; t * c_out];
            for ti in 0..t {
                let xr = &x[ti * c_in..(ti + 1) * c_in];
                let or = &mut out[ti * c_out..(ti + 1) * c_out];
                for o in 0..c_out {
                    let wr = &self.w.weight[o * c_in..(o + 1) * c_in];
                    let mut acc = self.w.bias[o];
                    for ic in 0..c_in {
                        acc += wr[ic] * xr[ic];
                    }
                    or[o] = acc;
                }
            }
            return out;
        }

        // Immutable concatenated view: [state (pad rows), x (t rows)]
        let full_t = pad + t;
        let mut full = Vec::with_capacity(full_t * c_in);
        full.extend_from_slice(state);
        full.extend_from_slice(x);

        let mut out = vec![0.0f32; t * c_out];
        if g == c_in && c_out == c_in {
            // Depthwise conv1d (ConvNeXt)
            for ti in 0..t {
                let or = &mut out[ti * c_out..(ti + 1) * c_out];
                for c in 0..c_out {
                    let wk = &self.w.weight[c * k..(c + 1) * k];
                    let mut acc = self.w.bias[c];
                    for ki in 0..k {
                        acc += wk[ki] * full[(ti + ki * d) * c_in + c];
                    }
                    or[c] = acc;
                }
            }
        } else {
            let out_per_g = c_out / g;
            for ti in 0..t {
                let or = &mut out[ti * c_out..(ti + 1) * c_out];
                for o in 0..c_out {
                    let grp = o / out_per_g;
                    let ic_base = grp * in_per_g;
                    let mut acc = self.w.bias[o];
                    for ki in 0..k {
                        let xr = &full[(ti + ki * d) * c_in + ic_base..(ti + ki * d) * c_in + ic_base + in_per_g];
                        for ic in 0..in_per_g {
                            acc += self.w.weight[(o * in_per_g + ic) * k + ki] * xr[ic];
                        }
                    }
                    or[o] = acc;
                }
            }
        }

        // Update history buffer to the last `pad` rows (works even if `t < pad`).
        if pad > 0 {
            let keep_from = full_t - pad;
            state.copy_from_slice(&full[keep_from * c_in..]);
        }
        out
    }
}

/// Causal transposed 1D convolution with overlap-add carry buffer (subtracts bias from carried tail).
#[derive(Clone)]
pub struct CausalTransposeConv1d {
    pub w: ConvT1dF32,
    pub trim_right: usize,
}

impl CausalTransposeConv1d {
    pub fn new(w: ConvT1dF32) -> Self {
        let trim_right = w.k.saturating_sub(w.stride);
        Self { w, trim_right }
    }

    pub fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
    ) -> Result<Self> {
        Ok(Self::new(ConvT1dF32::load(st, prefix, in_c, out_c, k, stride)?))
    }

    /// Forward NLC `[t, in_c]` -> `[t * stride, out_c]` updating `overflow` (`[trim_right, out_c]`).
    pub fn step(&self, x: &[f32], t: usize, overflow: &mut Vec<f32>) -> Vec<f32> {
        let c_in = self.w.in_c;
        let c_out = self.w.out_c;
        let k = self.w.k;
        let s = self.w.stride;
        let trim = self.trim_right;
        let raw_t = if t == 0 { 0 } else { (t - 1) * s + k };
        if raw_t == 0 {
            return Vec::new();
        }
        let mut y = vec![0.0f32; raw_t * c_out];
        for ot in 0..raw_t {
            let row = &mut y[ot * c_out..(ot + 1) * c_out];
            row.copy_from_slice(&self.w.bias);
        }
        for ti in 0..t {
            let xr = &x[ti * c_in..(ti + 1) * c_in];
            let base = ti * s;
            for ic in 0..c_in {
                let xv = xr[ic];
                if xv == 0.0 {
                    continue;
                }
                for o in 0..c_out {
                    let wk = &self.w.weight[(ic * c_out + o) * k..(ic * c_out + o + 1) * k];
                    for ki in 0..k {
                        y[(base + ki) * c_out + o] += xv * wk[ki];
                    }
                }
            }
        }
        if trim > 0 {
            if overflow.len() == trim * c_out {
                for i in 0..overflow.len() {
                    y[i] += overflow[i];
                }
            }
            let tail_start = (raw_t - trim) * c_out;
            overflow.resize(trim * c_out, 0.0);
            for ot in 0..trim {
                for o in 0..c_out {
                    // Subtract bias from carried tail because next chunk's head already adds bias!
                    overflow[ot * c_out + o] = y[tail_start + ot * c_out + o] - self.w.bias[o];
                }
            }
            y.truncate(tail_start);
        }
        y
    }
}

#[derive(Clone)]
pub struct ConvNeXtBlock {
    pub dwconv: CausalConv1d,
    pub ln_weight: Vec<f32>,
    pub ln_bias: Vec<f32>,
    pub pwconv1: LinearF32,
    pub pwconv2: LinearF32,
    pub gamma: Vec<f32>,
    pub dim: usize,
}

impl ConvNeXtBlock {
    fn load(st: &Safetensors, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            dwconv: CausalConv1d::load(st, &format!("{prefix}.dwconv.conv"), dim, dim, 7, 1, dim)?,
            ln_weight: load_f32_1d(st, &format!("{prefix}.norm.weight"), dim)?,
            ln_bias: load_f32_1d(st, &format!("{prefix}.norm.bias"), dim)?,
            pwconv1: LinearF32::load(st, &format!("{prefix}.pwconv1"), dim, 4 * dim, true)?,
            pwconv2: LinearF32::load(st, &format!("{prefix}.pwconv2"), 4 * dim, dim, true)?,
            gamma: load_f32_1d(st, &format!("{prefix}.gamma"), dim)?,
            dim,
        })
    }

    pub fn step(&self, x: &[f32], t: usize, state: &mut Vec<f32>) -> Vec<f32> {
        let d = self.dim;
        let mut h = self.dwconv.step(x, t, state);
        // Channel-wise LayerNorm (eps = 1e-6)
        for ti in 0..t {
            let row = &mut h[ti * d..(ti + 1) * d];
            let mean: f32 = row.iter().sum::<f32>() / (d as f32);
            let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
            let inv = 1.0 / (var + 1e-6).sqrt();
            for c in 0..d {
                row[c] = (row[c] - mean) * inv * self.ln_weight[c] + self.ln_bias[c];
            }
        }
        let mut m = self.pwconv1.forward_seq(&h, t);
        for v in &mut m {
            *v = gelu_exact(*v);
        }
        let mut o = self.pwconv2.forward_seq(&m, t);
        for ti in 0..t {
            let row = &mut o[ti * d..(ti + 1) * d];
            let res = &x[ti * d..(ti + 1) * d];
            for c in 0..d {
                row[c] = res[c] + self.gamma[c] * row[c];
            }
        }
        o
    }
}

#[derive(Clone)]
pub struct DecoderResidualUnit {
    pub act1: SnakeBetaParams,
    pub conv1: CausalConv1d,
    pub act2: SnakeBetaParams,
    pub conv2: CausalConv1d,
    pub dim: usize,
}

impl DecoderResidualUnit {
    fn load(st: &Safetensors, prefix: &str, dim: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            act1: SnakeBetaParams::load(st, &format!("{prefix}.act1"), dim)?,
            conv1: CausalConv1d::load(st, &format!("{prefix}.conv1.conv"), dim, dim, 7, dilation, 1)?,
            act2: SnakeBetaParams::load(st, &format!("{prefix}.act2"), dim)?,
            conv2: CausalConv1d::load(st, &format!("{prefix}.conv2.conv"), dim, dim, 1, 1, 1)?,
            dim,
        })
    }

    pub fn step(&self, x: &[f32], t: usize, s1: &mut Vec<f32>, s2: &mut Vec<f32>) -> Vec<f32> {
        let mut h = x.to_vec();
        snake_beta_inplace(&mut h, t, self.dim, &self.act1);
        h = self.conv1.step(&h, t, s1);
        snake_beta_inplace(&mut h, t, self.dim, &self.act2);
        h = self.conv2.step(&h, t, s2);
        for i in 0..h.len() {
            h[i] += x[i];
        }
        h
    }
}

#[derive(Clone)]
pub struct DecoderBlock {
    pub snake: SnakeBetaParams,
    pub upsample: CausalTransposeConv1d,
    pub units: [DecoderResidualUnit; 3],
    pub in_dim: usize,
    pub out_dim: usize,
}

impl DecoderBlock {
    fn load(st: &Safetensors, prefix: &str, in_dim: usize, out_dim: usize, rate: usize) -> Result<Self> {
        Ok(Self {
            snake: SnakeBetaParams::load(st, &format!("{prefix}.block.0"), in_dim)?,
            upsample: CausalTransposeConv1d::load(
                st,
                &format!("{prefix}.block.1.conv"),
                in_dim,
                out_dim,
                2 * rate,
                rate,
            )?,
            units: [
                DecoderResidualUnit::load(st, &format!("{prefix}.block.2"), out_dim, 1)?,
                DecoderResidualUnit::load(st, &format!("{prefix}.block.3"), out_dim, 3)?,
                DecoderResidualUnit::load(st, &format!("{prefix}.block.4"), out_dim, 9)?,
            ],
            in_dim,
            out_dim,
        })
    }
}

#[derive(Clone)]
pub struct VocoderAttnLayer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: LinearF32,
    pub k_proj: LinearF32,
    pub v_proj: LinearF32,
    pub o_proj: LinearF32,
    pub attn_scale: Vec<f32>,
    pub gate_proj: LinearF32,
    pub up_proj: LinearF32,
    pub down_proj: LinearF32,
    pub mlp_scale: Vec<f32>,
}

/// Chronological sliding-window KV cache storing up to `window - 1` prior entries before
/// processing a new chunk of arbitrary length (prevents overwriting history needed by query 0
/// of the new chunk!).
#[derive(Clone, Default)]
pub struct SwaKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub kv_dim: usize,
    pub offset: usize,
    pub window: usize,
}

impl SwaKvCache {
    pub fn new(kv_dim: usize, window: usize) -> Self {
        Self { k: Vec::new(), v: Vec::new(), kv_dim, offset: 0, window }
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.offset = 0;
    }

    pub fn hist_len(&self) -> usize {
        if self.kv_dim == 0 {
            0
        } else {
            self.k.len() / self.kv_dim
        }
    }
}

#[derive(Clone)]
pub struct SplitRvq {
    /// 1 semantic codebook (`[bins, rvq_dim]`)
    pub semantic_codebook: Vec<f32>,
    pub semantic_out_proj: LinearF32,
    /// 15 acoustic codebooks (`[bins, rvq_dim]`)
    pub acoustic_codebooks: Vec<Vec<f32>>,
    pub acoustic_out_proj: LinearF32,
    pub rvq_dim: usize,
    pub out_dim: usize,
    pub bins: usize,
}

impl SplitRvq {
    pub fn load(st: &Safetensors, cfg: &VocoderDecoderConfig) -> Result<Self> {
        let rvq_dim = cfg.rvq_dim();
        let out_dim = cfg.codebook_dim;
        let bins = cfg.codebook_size;
        let n_ac = cfg.num_quantizers - cfg.num_semantic_quantizers;
        ensure!(cfg.num_semantic_quantizers == 1, "expected 1 semantic quantizer");

        let semantic_codebook = load_rvq_codebook(st, "decoder.quantizer.rvq_first.vq.layers.0", bins, rvq_dim)?;
        let sem_w = super::weights::load_conv1d_oik(st, "decoder.quantizer.rvq_first.output_proj.weight", out_dim, rvq_dim, 1)?;
        let sem_b = super::weights::load_optional_bias(st, "decoder.quantizer.rvq_first.output_proj.bias", out_dim)?;
        let semantic_out_proj = LinearF32 { weight: sem_w, bias: Some(sem_b), in_dim: rvq_dim, out_dim };

        let mut acoustic_codebooks = Vec::with_capacity(n_ac);
        for i in 0..n_ac {
            acoustic_codebooks.push(load_rvq_codebook(
                st,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{i}"),
                bins,
                rvq_dim,
            )?);
        }
        let ac_w = super::weights::load_conv1d_oik(st, "decoder.quantizer.rvq_rest.output_proj.weight", out_dim, rvq_dim, 1)?;
        let ac_b = super::weights::load_optional_bias(st, "decoder.quantizer.rvq_rest.output_proj.bias", out_dim)?;
        let acoustic_out_proj = LinearF32 { weight: ac_w, bias: Some(ac_b), in_dim: rvq_dim, out_dim };

        Ok(Self {
            semantic_codebook,
            semantic_out_proj,
            acoustic_codebooks,
            acoustic_out_proj,
            rvq_dim,
            out_dim,
            bins,
        })
    }

    /// Decode `codes` (`[t][16]`) -> NLC `[t, out_dim]`.
    pub fn decode_frames(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        let t = frames.len();
        let d = self.rvq_dim;
        let od = self.out_dim;
        let mut out = vec![0.0f32; t * od];
        let mut sem_v = vec![0.0f32; d];
        let mut ac_v = vec![0.0f32; d];
        let mut sem_p = vec![0.0f32; od];
        let mut ac_p = vec![0.0f32; od];
        for (ti, codes) in frames.iter().enumerate() {
            ensure!(codes.len() == 1 + self.acoustic_codebooks.len(), "codebook count mismatch");
            let c0 = codes[0] as usize;
            ensure!(c0 < self.bins, "semantic code {c0} out of range {}", self.bins);
            sem_v.copy_from_slice(&self.semantic_codebook[c0 * d..(c0 + 1) * d]);
            ac_v.fill(0.0);
            for (qi, cb) in self.acoustic_codebooks.iter().enumerate() {
                let cq = codes[qi + 1] as usize;
                ensure!(cq < self.bins, "acoustic code {cq} (q={}) out of range {}", qi + 1, self.bins);
                let row = &cb[cq * d..(cq + 1) * d];
                for j in 0..d {
                    ac_v[j] += row[j];
                }
            }
            self.semantic_out_proj.forward_vec(&sem_v, &mut sem_p);
            self.acoustic_out_proj.forward_vec(&ac_v, &mut ac_p);
            let dst = &mut out[ti * od..(ti + 1) * od];
            for j in 0..od {
                dst[j] = sem_p[j] + ac_p[j];
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Default)]
pub struct VocoderState {
    pub pre_conv: Vec<f32>,
    pub kv: Vec<SwaKvCache>,
    pub upsample_convnext: [Vec<f32>; 2],
    pub init_conv: Vec<f32>,
    pub block_overflow: [Vec<f32>; 4],
    pub block_res_s1: [[Vec<f32>; 3]; 4],
    pub block_res_s2: [[Vec<f32>; 3]; 4],
    pub out_conv: Vec<f32>,
}

impl VocoderState {
    pub fn new(cfg: &VocoderDecoderConfig) -> Self {
        let kv_dim = cfg.kv_dim();
        Self {
            kv: (0..cfg.num_hidden_layers)
                .map(|_| SwaKvCache::new(kv_dim, cfg.sliding_window))
                .collect(),
            ..Default::default()
        }
    }

    pub fn reset(&mut self) {
        self.pre_conv.clear();
        for c in &mut self.kv {
            c.clear();
        }
        for s in &mut self.upsample_convnext {
            s.clear();
        }
        self.init_conv.clear();
        for s in &mut self.block_overflow {
            s.clear();
        }
        for arr in &mut self.block_res_s1 {
            for s in arr {
                s.clear();
            }
        }
        for arr in &mut self.block_res_s2 {
            for s in arr {
                s.clear();
            }
        }
        self.out_conv.clear();
    }
}

#[derive(Clone)]
pub struct VocoderDecoder {
    pub cfg: VocoderDecoderConfig,
    pub rvq: SplitRvq,
    pub pre_conv: CausalConv1d,
    pub pt_in_proj: LinearF32,
    pub pt_layers: Vec<VocoderAttnLayer>,
    pub pt_norm: Vec<f32>,
    pub pt_out_proj: LinearF32,
    pub upsample: [(CausalTransposeConv1d, ConvNeXtBlock); 2],
    pub init_conv: CausalConv1d,
    pub blocks: [DecoderBlock; 4],
    pub out_snake: SnakeBetaParams,
    pub out_conv: CausalConv1d,
}

impl VocoderDecoder {
    pub fn load(st: &Safetensors, cfg: &VocoderDecoderConfig) -> Result<Self> {
        let rvq = SplitRvq::load(st, cfg)?;
        let pre_conv = CausalConv1d::load(
            st,
            "decoder.pre_conv.conv",
            cfg.codebook_dim,
            cfg.latent_dim,
            3,
            1,
            1,
        )?;
        let pt_in_proj = LinearF32::load(
            st,
            "decoder.pre_transformer.input_proj",
            cfg.latent_dim,
            cfg.hidden_size,
            true,
        )?;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let mut pt_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("decoder.pre_transformer.layers.{i}");
            pt_layers.push(VocoderAttnLayer {
                input_norm: load_f32_1d(st, &format!("{p}.input_layernorm.weight"), cfg.hidden_size)?,
                post_norm: load_f32_1d(st, &format!("{p}.post_attention_layernorm.weight"), cfg.hidden_size)?,
                q_proj: LinearF32::load(st, &format!("{p}.self_attn.q_proj"), cfg.hidden_size, q_dim, false)?,
                k_proj: LinearF32::load(st, &format!("{p}.self_attn.k_proj"), cfg.hidden_size, kv_dim, false)?,
                v_proj: LinearF32::load(st, &format!("{p}.self_attn.v_proj"), cfg.hidden_size, kv_dim, false)?,
                o_proj: LinearF32::load(st, &format!("{p}.self_attn.o_proj"), q_dim, cfg.hidden_size, false)?,
                attn_scale: load_f32_1d(st, &format!("{p}.self_attn_layer_scale.scale"), cfg.hidden_size)?,
                gate_proj: LinearF32::load(st, &format!("{p}.mlp.gate_proj"), cfg.hidden_size, cfg.intermediate_size, false)?,
                up_proj: LinearF32::load(st, &format!("{p}.mlp.up_proj"), cfg.hidden_size, cfg.intermediate_size, false)?,
                down_proj: LinearF32::load(st, &format!("{p}.mlp.down_proj"), cfg.intermediate_size, cfg.hidden_size, false)?,
                mlp_scale: load_f32_1d(st, &format!("{p}.mlp_layer_scale.scale"), cfg.hidden_size)?,
            });
        }
        let pt_norm = load_f32_1d(st, "decoder.pre_transformer.norm.weight", cfg.hidden_size)?;
        let pt_out_proj = LinearF32::load(
            st,
            "decoder.pre_transformer.output_proj",
            cfg.hidden_size,
            cfg.latent_dim,
            true,
        )?;
        let upsample = [
            (
                CausalTransposeConv1d::load(
                    st,
                    "decoder.upsample.0.0.conv",
                    cfg.latent_dim,
                    cfg.latent_dim,
                    cfg.upsampling_ratios[0],
                    cfg.upsampling_ratios[0],
                )?,
                ConvNeXtBlock::load(st, "decoder.upsample.0.1", cfg.latent_dim)?,
            ),
            (
                CausalTransposeConv1d::load(
                    st,
                    "decoder.upsample.1.0.conv",
                    cfg.latent_dim,
                    cfg.latent_dim,
                    cfg.upsampling_ratios[1],
                    cfg.upsampling_ratios[1],
                )?,
                ConvNeXtBlock::load(st, "decoder.upsample.1.1", cfg.latent_dim)?,
            ),
        ];
        let init_conv = CausalConv1d::load(
            st,
            "decoder.decoder.0.conv",
            cfg.latent_dim,
            cfg.decoder_dim,
            7,
            1,
            1,
        )?;
        let d0 = cfg.decoder_dim;
        let blocks = [
            DecoderBlock::load(st, "decoder.decoder.1", d0, d0 / 2, cfg.upsample_rates[0])?,
            DecoderBlock::load(st, "decoder.decoder.2", d0 / 2, d0 / 4, cfg.upsample_rates[1])?,
            DecoderBlock::load(st, "decoder.decoder.3", d0 / 4, d0 / 8, cfg.upsample_rates[2])?,
            DecoderBlock::load(st, "decoder.decoder.4", d0 / 8, d0 / 16, cfg.upsample_rates[3])?,
        ];
        let out_dim = d0 / 16;
        let out_snake = SnakeBetaParams::load(st, "decoder.decoder.5", out_dim)?;
        let out_conv = CausalConv1d::load(st, "decoder.decoder.6.conv", out_dim, 1, 7, 1, 1)?;

        Ok(Self {
            cfg: cfg.clone(),
            rvq,
            pre_conv,
            pt_in_proj,
            pt_layers,
            pt_norm,
            pt_out_proj,
            upsample,
            init_conv,
            blocks,
            out_snake,
            out_conv,
        })
    }

    pub fn make_state(&self) -> VocoderState {
        VocoderState::new(&self.cfg)
    }

    pub(crate) fn run_pre_transformer(&self, x: &[f32], t: usize, kv_state: &mut [SwaKvCache]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let n_h = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let groups = n_h / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = self.cfg.sliding_window;

        let mut cur = self.pt_in_proj.forward_seq(x, t);

        for (layer, cache) in self.pt_layers.iter().zip(kv_state.iter_mut()) {
            let offset = cache.offset;
            let hist_len = cache.hist_len();
            // Build chronological view [history (<= window - 1), current chunk (t)]
            let total_k = hist_len + t;
            let mut k_view = Vec::with_capacity(total_k * kv_dim);
            let mut v_view = Vec::with_capacity(total_k * kv_dim);
            k_view.extend_from_slice(&cache.k);
            v_view.extend_from_slice(&cache.v);

            let mut q_all = vec![0.0f32; t * q_dim];
            for ti in 0..t {
                let mut nx = cur[ti * h..(ti + 1) * h].to_vec();
                rmsnorm_inplace(&mut nx, &layer.input_norm, self.cfg.rms_norm_eps);
                layer.q_proj.forward_vec(&nx, &mut q_all[ti * q_dim..(ti + 1) * q_dim]);
                let mut kt = vec![0.0f32; kv_dim];
                let mut vt = vec![0.0f32; kv_dim];
                layer.k_proj.forward_vec(&nx, &mut kt);
                layer.v_proj.forward_vec(&nx, &mut vt);
                let pos = offset + ti;
                for hi in 0..n_h {
                    apply_rope_split_half(&mut q_all[ti * q_dim + hi * hd..ti * q_dim + (hi + 1) * hd], pos, self.cfg.rope_theta);
                }
                for hi in 0..n_kv {
                    apply_rope_split_half(&mut kt[hi * hd..(hi + 1) * hd], pos, self.cfg.rope_theta);
                }
                k_view.extend_from_slice(&kt);
                v_view.extend_from_slice(&vt);
            }

            // Sliding-window causal attention: for query at view index `hist_len + ti` (abs `offset + ti`),
            // valid view indices `ki` satisfy `hist_len + ti - (window - 1) <= ki <= hist_len + ti`.
            let mut attn_buf = vec![0.0f32; q_dim];
            let mut o_buf = vec![0.0f32; h];
            let mut scores = vec![0.0f32; window];
            for ti in 0..t {
                attn_buf.fill(0.0);
                let q_vi = hist_len + ti;
                let k_start = (q_vi + 1).saturating_sub(window);
                let k_end = q_vi + 1;
                let span = k_end - k_start;
                for hi in 0..n_h {
                    let kvh = hi / groups;
                    let qh = &q_all[ti * q_dim + hi * hd..ti * q_dim + (hi + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for (si, ki) in (k_start..k_end).enumerate() {
                        let kh = &k_view[ki * kv_dim + kvh * hd..ki * kv_dim + (kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qh[d] * kh[d];
                        }
                        let sc = dot * scale;
                        scores[si] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores[..span] {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let oh = &mut attn_buf[hi * hd..(hi + 1) * hd];
                    for (si, ki) in (k_start..k_end).enumerate() {
                        let w = scores[si] * inv;
                        let vh = &v_view[ki * kv_dim + kvh * hd..ki * kv_dim + (kvh + 1) * hd];
                        for d in 0..hd {
                            oh[d] += w * vh[d];
                        }
                    }
                }
                layer.o_proj.forward_vec(&attn_buf, &mut o_buf);
                let cr = &mut cur[ti * h..(ti + 1) * h];
                for d in 0..h {
                    cr[d] += layer.attn_scale[d] * o_buf[d];
                }
            }

            // Retain the last `window - 1` entries chronologically for the next chunk!
            let keep = total_k.min(window.saturating_sub(1));
            let drop_n = total_k - keep;
            cache.k.clear();
            cache.v.clear();
            cache.k.extend_from_slice(&k_view[drop_n * kv_dim..]);
            cache.v.extend_from_slice(&v_view[drop_n * kv_dim..]);
            cache.offset = offset + t;

            // MLP with LayerScale
            let inter = layer.gate_proj.out_dim;
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            let mut down = vec![0.0f32; h];
            for ti in 0..t {
                let mut nx = cur[ti * h..(ti + 1) * h].to_vec();
                rmsnorm_inplace(&mut nx, &layer.post_norm, self.cfg.rms_norm_eps);
                layer.gate_proj.forward_vec(&nx, &mut gate);
                layer.up_proj.forward_vec(&nx, &mut up);
                for i in 0..inter {
                    gate[i] = silu(gate[i]) * up[i];
                }
                layer.down_proj.forward_vec(&gate, &mut down);
                let cr = &mut cur[ti * h..(ti + 1) * h];
                for d in 0..h {
                    cr[d] += layer.mlp_scale[d] * down[d];
                }
            }
        }

        for ti in 0..t {
            rmsnorm_inplace(&mut cur[ti * h..(ti + 1) * h], &self.pt_norm, self.cfg.rms_norm_eps);
        }
        self.pt_out_proj.forward_seq(&cur, t)
    }

    /// Incrementally decode `frames` (`&[Vec<u32>]`, each length 16) into exact `1920 * frames.len()`
    /// mono 24 kHz samples clamped to `[-1.0, 1.0]`.
    pub fn streaming_step(&self, frames: &[Vec<u32>], state: &mut VocoderState) -> Result<Vec<f32>> {
        let t0 = frames.len();
        if t0 == 0 {
            return Ok(Vec::new());
        }
        let mut h = self.rvq.decode_frames(frames)?;
        h = self.pre_conv.step(&h, t0, &mut state.pre_conv);
        h = self.run_pre_transformer(&h, t0, &mut state.kv);

        let mut cur_t = t0;
        let mut dummy_ov = Vec::new();
        for (i, (up, cnx)) in self.upsample.iter().enumerate() {
            // Stateless upsampler (k == stride, trim_right == 0)
            h = up.step(&h, cur_t, &mut dummy_ov);
            cur_t *= up.w.stride;
            h = cnx.step(&h, cur_t, &mut state.upsample_convnext[i]);
        }

        h = self.init_conv.step(&h, cur_t, &mut state.init_conv);
        for (bi, blk) in self.blocks.iter().enumerate() {
            snake_beta_inplace(&mut h, cur_t, blk.in_dim, &blk.snake);
            h = blk.upsample.step(&h, cur_t, &mut state.block_overflow[bi]);
            cur_t *= blk.upsample.w.stride;
            for (ui, unit) in blk.units.iter().enumerate() {
                h = unit.step(
                    &h,
                    cur_t,
                    &mut state.block_res_s1[bi][ui],
                    &mut state.block_res_s2[bi][ui],
                );
            }
        }
        snake_beta_inplace(&mut h, cur_t, self.out_conv.w.in_c, &self.out_snake);
        let mut wav = self.out_conv.step(&h, cur_t, &mut state.out_conv);
        for v in &mut wav {
            *v = v.clamp(-1.0, 1.0);
        }
        ensure!(wav.len() == t0 * self.cfg.total_upsample(), "unexpected vocoder output length");
        Ok(wav)
    }

    /// Full-utterance decode (resets a fresh state and decodes all frames at once).
    pub fn decode_full(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        let mut state = self.make_state();
        self.streaming_step(frames, &mut state)
    }
}
