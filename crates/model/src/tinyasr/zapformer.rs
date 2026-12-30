//! Native Zapformer (`arch = 1`) full-context encoder for TinyASR.

use super::kernels::{
    exp, gemm, gemm_attn_qk, gemm_attn_wv, ln, sigmoid, softmax_inplace, Linear, Packed, Quant,
    Weight,
};
use super::par;
use super::tzf::{Data, Tensors};
use anyhow::{bail, Result};

const FW: usize = 19;
const C3: usize = 128;
const NUM_FREQS: usize = 64;

#[inline(always)]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln(1.0 + exp(-x.abs()))
}

fn swash(x: &mut [f32]) {
    for v in x.iter_mut() {
        let t = *v;
        *v = 0.25 * softplus(4.0 * t - 1.0) - 0.08 * t - 0.078_315_42;
    }
}

fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v * sigmoid(*v);
    }
}

#[inline(always)]
fn add(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

fn transpose_2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

struct RmsNorm {
    scale: f32,
    eps2: f32,
}

impl RmsNorm {
    fn load(w: &mut Tensors, k: &str) -> Result<Self> {
        let scale = w.scalar(&format!("{k}.scale"))?;
        let eps = w.scalar(&format!("{k}.eps"))?;
        if !scale.is_finite() || !eps.is_finite() {
            bail!("Zapformer: non-finite RmsNorm at '{k}'");
        }
        Ok(Self {
            scale,
            eps2: (eps * eps).max(1e-12),
        })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / d as f32;
        for row in x.chunks_exact_mut(d) {
            let s: f32 = row.iter().map(|&v| v * v).sum();
            let mult = self.scale / (s * inv_d + self.eps2).sqrt();
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

struct CausalSeqNorm {
    scale: f32,
    offset: f32,
    ballast_frames: f32,
    ballast_sum: f32,
}

impl CausalSeqNorm {
    fn load(w: &mut Tensors, k: &str) -> Result<Self> {
        let scale = w.scalar(&format!("{k}.scale"))?;
        let offset = w.scalar(&format!("{k}.offset"))?;
        let ballast_rms = w.scalar(&format!("{k}.ballast_rms"))?;
        let bf_raw = w.scalar(&format!("{k}.ballast_frames"))?;
        if !scale.is_finite() || !offset.is_finite() || !ballast_rms.is_finite() || !bf_raw.is_finite()
        {
            bail!("Zapformer: non-finite CausalSeqNorm at '{k}'");
        }
        let ballast_frames = 100.0 * bf_raw.abs();
        let ballast_sum = ballast_frames * ballast_rms * ballast_rms;
        Ok(Self {
            scale,
            offset,
            ballast_frames,
            ballast_sum,
        })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / d as f32;
        let mut run = self.ballast_sum;
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            let s: f32 = row.iter().map(|&v| v * v).sum();
            run += s * inv_d;
            let len = self.ballast_frames + (t + 1) as f32;
            let mult = self.scale * (len / run.max(1e-12)).sqrt() + self.offset;
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

struct ZapEmbed {
    c0: Linear,
    c1: Linear,
    c2: Linear,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw1: Linear,
    pw2: Linear,
    out: Linear,
}

#[allow(clippy::too_many_arguments)]
fn conv3_swash(
    x: &[f32],
    t: usize,
    f: usize,
    cin: usize,
    lin: &Linear,
    st: usize,
    sf: usize,
    pf: usize,
    pad: usize,
) -> (Vec<f32>, usize, usize) {
    let to = (t - 3) / st + 1;
    let fo = (f + 2 * pf - 3) / sf + 1;
    let tb = ((1 << 18) / (fo * 9 * cin)).max(1);
    let n = lin.n();
    let mut y = vec![0.0f32; (to + 2 * pad) * fo * n];
    par::par_chunks_mut(
        &mut y[pad * fo * n..(pad + to) * fo * n],
        tb * fo * n,
        to * fo * 9 * cin * n,
        |blk, yo| {
            let (i0, nb) = (blk * tb, yo.len() / (fo * n));
            let mut col = vec![0.0f32; nb * fo * 9 * cin];
            for i in i0..i0 + nb {
                for j in 0..fo {
                    let row =
                        &mut col[((i - i0) * fo + j) * 9 * cin..((i - i0) * fo + j + 1) * 9 * cin];
                    for a in 0..3 {
                        for b in 0..3 {
                            let (tt, ff) = (i * st + a, (j * sf + b) as isize - pf as isize);
                            let dst = &mut row[(a * 3 + b) * cin..(a * 3 + b + 1) * cin];
                            if ff >= 0 && (ff as usize) < f {
                                let s0 = (tt * f + ff as usize) * cin;
                                dst.copy_from_slice(&x[s0..s0 + cin]);
                            }
                        }
                    }
                }
            }
            let mut yb = lin.run(&col, nb * fo);
            swash(&mut yb);
            yo.copy_from_slice(&yb);
        },
    );
    (y, to, fo)
}

impl ZapEmbed {
    fn load(w: &mut Tensors, d0: usize) -> Result<Self> {
        let (od, odata) = w.take("encoder_embed.out.weight")?;
        let ok = FW * C3;
        if od.first() != Some(&d0) || od[1..].iter().product::<usize>() != ok {
            bail!("Zapformer: unexpected encoder_embed.out.weight shape {od:?}");
        }
        let perm = |p: usize| (p % C3) * FW + p / C3;
        let ow = odata.f32(&od);
        let ow2: Vec<f32> = (0..d0 * ok)
            .map(|i| ow[(i / ok) * ok + perm(i % ok)])
            .collect();
        let out_w = Weight::F32(Packed::from_rows(&ow2, d0, ok));
        let pw1 = w.linear("encoder_embed.convnext.pointwise_conv1", true, None, C3)?;
        Ok(Self {
            c0: w.conv_linear("encoder_embed.conv.0", 16, 1)?,
            c1: w.conv_linear("encoder_embed.conv.3", 64, 16)?,
            c2: w.conv_linear("encoder_embed.conv.5", C3, 64)?,
            dw_w: transpose_2d(
                &w.vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49)?,
                C3,
                49,
            ),
            dw_b: w.vec("encoder_embed.convnext.depthwise_conv.bias", C3)?,
            pw2: w.linear("encoder_embed.convnext.pointwise_conv2", true, Some(C3), pw1.n())?,
            pw1,
            out: Linear {
                w: out_w,
                b: Some(w.vec("encoder_embed.out.bias", d0)?),
            },
        })
    }

    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swash(feats, t, 80, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swash(&x0, t0, f0, 16, &self.c1, 2, 2, 0, 0);
        drop(x0);
        let (rows, tc, _) = conv3_swash(&x1, t1, f1, 64, &self.c2, 1, 2, 0, 3);
        drop(x1);

        let row = FW * C3;
        let tb = (128 / FW).max(1);
        let mut z = vec![0.0f32; tc * row];
        let work = tc * FW * (2 * C3 * self.pw1.n() + 49 * C3);
        par::par_chunks_mut(&mut z, tb * row, work, |blk, zo| {
            let (i0, nb) = (blk * tb, zo.len() / row);
            let mut y = vec![0.0f32; nb * row];
            for i in i0..i0 + nb {
                for f in 0..FW {
                    let a = &mut y[(i - i0) * row + f * C3..(i - i0) * row + (f + 1) * C3];
                    a.copy_from_slice(&self.dw_b);
                    let (f0, f1) = (3usize.saturating_sub(f), 7.min(FW + 3 - f));
                    for dt in 0..7 {
                        for df in f0..f1 {
                            let ff = f + df - 3;
                            let dw = &self.dw_w[(dt * 7 + df) * C3..(dt * 7 + df + 1) * C3];
                            let src = &rows[(i + dt) * row + ff * C3..(i + dt) * row + (ff + 1) * C3];
                            for c in 0..C3 {
                                a[c] += dw[c] * src[c];
                            }
                        }
                    }
                }
            }
            let mut h = self.pw1.run(&y, nb * FW);
            swash(&mut h);
            let mut zb = self.pw2.run(&h, nb * FW);
            add(&mut zb, &rows[(3 + i0) * row..(3 + i0 + nb) * row]);
            zo.copy_from_slice(&zb);
        });
        let mut out = self.out.run(&z, tc);
        for v in &mut out {
            *v *= 0.15;
        }
        (out, tc)
    }
}

fn angular_freq_basis(t: usize) -> Vec<f32> {
    let low = 0.001f64;
    let lo = low.ln();
    let hi = (1.0 + low).ln();
    let mut freqs = [0.0f64; NUM_FREQS];
    for (k, v) in freqs.iter_mut().enumerate().skip(1) {
        let a = lo + (hi - lo) * (k as f64) / ((NUM_FREQS - 1) as f64);
        *v = std::f64::consts::PI * (std::f64::consts::E.powf(a) - low);
    }
    let mut wl = [0.0f64; NUM_FREQS];
    let mut wr = [0.0f64; NUM_FREQS];
    let mut sf = [0.0f64; NUM_FREQS];
    for k in 0..NUM_FREQS {
        wl[k] = if k == 0 { freqs[1] - freqs[0] } else { freqs[k] - freqs[k - 1] };
        wr[k] = if k + 1 == NUM_FREQS {
            freqs[NUM_FREQS - 1] - freqs[NUM_FREQS - 2]
        } else {
            freqs[k + 1] - freqs[k]
        };
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }
    let n_lags = 2 * t - 1;
    let nf2 = 2 * NUM_FREQS;
    let mut basis = vec![0.0f32; n_lags * nf2];
    let zero_idx = t - 1;
    for k in 0..NUM_FREQS {
        basis[zero_idx * nf2 + k] = 1.0;
    }
    for d in 1..t {
        let dt = d as f64;
        let t2 = dt * dt;
        let pos_off = (zero_idx + d) * nf2;
        let neg_off = (zero_idx - d) * nf2;
        for k in 0..NUM_FREQS {
            let c = freqs[k];
            let ang = c * dt;
            let ang_r = (c - wr[k]) * dt;
            let ang_l = (c + wl[k]) * dt;
            let inv_sf = 1.0 / sf[k];
            let re = (((ang.cos() - ang_r.cos()) / (wr[k] * t2)
                + (ang.cos() - ang_l.cos()) / (wl[k] * t2))
                * inv_sf) as f32;
            let im = (((ang.sin() - ang_r.sin()) / (wr[k] * t2)
                + (ang.sin() - ang_l.sin()) / (wl[k] * t2))
                * inv_sf) as f32;
            basis[pos_off + k] = re;
            basis[pos_off + NUM_FREQS + k] = im;
            basis[neg_off + k] = re;
            basis[neg_off + NUM_FREQS + k] = -im;
        }
    }
    basis
}

struct ZapFfn {
    in_proj: Linear,
    out_proj: Linear,
}

impl ZapFfn {
    fn load(w: &mut Tensors, p: &str, dim: usize) -> Result<Self> {
        let in_proj = w.linear(&format!("{p}.in_proj"), true, None, dim)?;
        let out_proj = w.linear(&format!("{p}.out_proj"), true, Some(dim), in_proj.n())?;
        Ok(Self { in_proj, out_proj })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = self.in_proj.run(x, t);
        silu(&mut h);
        self.out_proj.run(&h, t)
    }
}

struct ZapConv {
    in_proj: Linear,
    dw_w: Vec<f32>,
    wm_w: Vec<f32>,
    out_proj: Linear,
    dim: usize,
    kernel: usize,
}

impl ZapConv {
    fn load(w: &mut Tensors, p: &str, dim: usize, kernel: usize) -> Result<Self> {
        Ok(Self {
            in_proj: w.linear(&format!("{p}.in_proj"), true, Some(2 * dim), dim)?,
            dw_w: transpose_2d(&w.vec(&format!("{p}.depthwise_conv.weight"), dim * kernel)?, dim, kernel),
            wm_w: w.vec(&format!("{p}.weighted_mean.weights"), dim)?,
            out_proj: w.linear(&format!("{p}.out_proj"), true, Some(dim), dim)?,
            dim,
            kernel,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let (d, k) = (self.dim, self.kernel);
        let left_pad = k - 1;
        let xs: Vec<f32> = x.iter().map(|&v| v * 3.0).collect();
        let xy = self.in_proj.run(&xs, t);
        let mut x_part = vec![0.0f32; t * d];
        let mut y_gate = vec![0.0f32; t * d];
        for i in 0..t {
            let src = &xy[i * 2 * d..(i + 1) * 2 * d];
            x_part[i * d..(i + 1) * d].copy_from_slice(&src[..d]);
            for c in 0..d {
                y_gate[i * d + c] = sigmoid(src[d + c]);
            }
        }
        let mut h = vec![0.0f32; t * d];
        let mut cumsum = vec![0.0f32; d];
        for i in 0..t {
            let cur = &x_part[i * d..(i + 1) * d];
            for c in 0..d {
                cumsum[c] += cur[c];
            }
            let inv_n = 1.0 / (i + 1) as f32;
            let dst = &mut h[i * d..(i + 1) * d];
            let j0 = left_pad.saturating_sub(i);
            for j in j0..k {
                let ti = i + j - left_pad;
                let w = &self.dw_w[j * d..(j + 1) * d];
                let src = &x_part[ti * d..(ti + 1) * d];
                for c in 0..d {
                    dst[c] += w[c] * src[c];
                }
            }
            let yg = &y_gate[i * d..(i + 1) * d];
            for c in 0..d {
                dst[c] = (dst[c] + cumsum[c] * inv_n * self.wm_w[c]) * yg[c];
            }
        }
        silu(&mut h);
        self.out_proj.run(&h, t)
    }
}

struct ZapAttn {
    in_norm: RmsNorm,
    qkp_in_proj: Linear,
    rel_w: Vec<f32>,
    vg_in_proj: Linear,
    wm_w: Vec<f32>,
    out_proj: Linear,
    heads: usize,
    qd: usize,
    pd: usize,
    vd: usize,
}

impl ZapAttn {
    fn load(
        w: &mut Tensors,
        p: &str,
        dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
    ) -> Result<Self> {
        let nf2 = 2 * NUM_FREQS;
        Ok(Self {
            in_norm: RmsNorm::load(w, &format!("{p}.in_norm"))?,
            qkp_in_proj: w.linear(&format!("{p}.qkp_in_proj"), true, Some(heads * (2 * qd + pd)), dim)?,
            rel_w: w.vec(&format!("{p}.rel_pos.weight"), heads * pd * nf2)?,
            vg_in_proj: w.linear(&format!("{p}.vg_in_proj"), true, Some(3 * heads * vd), dim)?,
            wm_w: w.vec(&format!("{p}.weighted_mean.weights"), heads * vd)?,
            out_proj: w.linear(&format!("{p}.out_proj"), true, Some(dim), heads * vd)?,
            heads,
            qd,
            pd,
            vd,
        })
    }

    fn forward(&self, x_qkp: &[f32], x_vg: &[f32], t: usize, dim: usize, basis_p: &Packed) -> Vec<f32> {
        let (h, qd, pd, vd) = (self.heads, self.qd, self.pd, self.vd);
        let qdim = h * qd;
        let vdim = h * vd;
        let qkp_dim = 2 * qdim + h * pd;
        let n_lags = 2 * t - 1;

        let mut xq = x_qkp.to_vec();
        self.in_norm.apply(&mut xq, dim);
        let qkp = self.qkp_in_proj.run(&xq, t);
        let rwb = gemm(&self.rel_w, h * pd, basis_p, None);

        let vg = self.vg_in_proj.run(x_vg, t);
        let mut v_all = vec![0.0f32; t * vdim];
        let mut g_out = vec![0.0f32; t * vdim];
        for i in 0..t {
            let src = &vg[i * 3 * vdim..(i + 1) * 3 * vdim];
            for c in 0..vdim {
                v_all[i * vdim + c] = src[c] * sigmoid(src[vdim + c]);
                g_out[i * vdim + c] = sigmoid(src[2 * vdim + c]);
            }
        }

        let mut wm = vec![0.0f32; t * vdim];
        let mut cumsum = vec![0.0f32; vdim];
        for i in 0..t {
            let vrow = &v_all[i * vdim..(i + 1) * vdim];
            let wrow = &mut wm[i * vdim..(i + 1) * vdim];
            let inv_n = 1.0 / (i + 1) as f32;
            for c in 0..vdim {
                cumsum[c] += vrow[c];
                wrow[c] = cumsum[c] * inv_n * self.wm_w[c];
            }
        }

        let k_scale = 1.0 / (qd as f32).sqrt();
        let mut head_outs = vec![0.0f32; h * t * vd];
        par::par_chunks_mut(&mut head_outs, t * vd, h * t * t * (qd + vd), |hi, out_h| {
            let mut qh = vec![0.0f32; t * qd];
            let mut ph = vec![0.0f32; t * pd];
            for i in 0..t {
                let row = &qkp[i * qkp_dim..(i + 1) * qkp_dim];
                for c in 0..qd {
                    qh[i * qd + c] = row[hi * qd + c] * k_scale;
                }
                ph[i * pd..(i + 1) * pd]
                    .copy_from_slice(&row[2 * qdim + hi * pd..2 * qdim + (hi + 1) * pd]);
            }
            let mut scores = vec![0.0f32; t * t];
            gemm_attn_qk(&qh, qd, 0, &qkp, qkp_dim, qdim + hi * qd, t, t, qd, &mut scores);
            let rwb_h = &rwb[hi * pd * n_lags..(hi + 1) * pd * n_lags];
            let rwb_p = Packed::from_cols(rwb_h, pd, n_lags);
            let pos_all = gemm(&ph, t, &rwb_p, None);
            for i in 0..t {
                let srow = &mut scores[i * t..(i + 1) * t];
                let prow = &pos_all[i * n_lags + (t - 1 - i)..i * n_lags + (t - 1 - i) + t];
                for j in 0..t {
                    srow[j] += prow[j];
                }
                softmax_inplace(srow);
            }
            gemm_attn_wv(&scores, &v_all, vdim, hi * vd, t, t, vd, out_h, vd, 0);
        });

        let mut out_v = vec![0.0f32; t * vdim];
        for hi in 0..h {
            let oh = &head_outs[hi * t * vd..(hi + 1) * t * vd];
            for i in 0..t {
                out_v[i * vdim + hi * vd..i * vdim + (hi + 1) * vd]
                    .copy_from_slice(&oh[i * vd..(i + 1) * vd]);
            }
        }
        for i in 0..t * vdim {
            out_v[i] = (out_v[i] + wm[i]) * g_out[i];
        }
        self.out_proj.run(&out_v, t)
    }
}

struct ZapLayer {
    ff1: ZapFfn,
    attn: ZapAttn,
    conv: Option<ZapConv>,
    ff2: Option<ZapFfn>,
    norm: CausalSeqNorm,
}

impl ZapLayer {
    fn forward(&self, src: &mut [f32], t: usize, dim: usize, basis_p: &Packed) {
        let src_orig = src.to_vec();
        let f1 = self.ff1.forward(src, t);
        add(src, &f1);
        let sa = self.attn.forward(&src_orig, src, t, dim, basis_p);
        add(src, &sa);
        if let Some(conv) = &self.conv {
            let cv = conv.forward(src, t);
            add(src, &cv);
            if let Some(ff2) = &self.ff2 {
                let f2 = ff2.forward(src, t);
                add(src, &f2);
            }
        }
        for (s, &o) in src.iter_mut().zip(&src_orig) {
            *s = o + 0.25 * (*s - o);
        }
        self.norm.apply(src, dim);
        for v in src.iter_mut() {
            *v = v.clamp(-5.0, 5.0);
        }
    }
}

struct ZapStack {
    ds: usize,
    dim: usize,
    proj: Linear,
    proj_t: Linear,
    input_scale: f32,
    residual_scales: Vec<f32>,
    layers: Vec<ZapLayer>,
}

impl ZapStack {
    fn forward(&self, x_full: &mut [f32], t_pad: usize) {
        let t = t_pad / self.ds;
        let dim = self.dim;
        let mut src = self.proj.run(x_full, t);
        let mut bypass = vec![0.0f32; t * dim];
        let r0 = self.residual_scales[0];
        let isc = self.input_scale;
        for i in 0..t * dim {
            bypass[i] = r0 * src[i];
            src[i] *= isc;
        }
        let basis = angular_freq_basis(t);
        let basis_p = Packed::from_rows(&basis, 2 * t - 1, 2 * NUM_FREQS);
        for (l, layer) in self.layers.iter().enumerate() {
            layer.forward(&mut src, t, dim, &basis_p);
            let rl = self.residual_scales[l + 1];
            for (b, &s) in bypass.iter_mut().zip(&src) {
                *b += rl * s;
            }
        }
        let delta = self.proj_t.run(&bypass, t);
        add(x_full, &delta);
    }
}

pub struct ZapEncoder {
    embed: ZapEmbed,
    stacks: Vec<ZapStack>,
    out_norm: RmsNorm,
    pub d0: usize,
    pub enc_dim: usize,
    ds_max: usize,
    out_ds: usize,
}

impl ZapEncoder {
    pub fn load(w: &mut Tensors) -> Result<Self> {
        let ns = w.c("n_stacks", 1, 16)?;
        let d0 = w.c("encoder_dim.0", 4, 4096)?;
        let out_ds = if w.cfg.contains_key("output_downsampling_factor") {
            w.c("output_downsampling_factor", 1, 16)?
        } else {
            2
        };
        let enc_dim = d0.checked_mul(out_ds).ok_or_else(|| anyhow::anyhow!("Zapformer: overflow"))?;
        let mut stacks = Vec::with_capacity(ns);
        let mut ds_max = 1usize;
        for s in 0..ns {
            let dim = w.c(&format!("encoder_dim.{s}"), 4, 4096)?;
            let nl = w.c(&format!("num_encoder_layers.{s}"), 1, 64)?;
            let ds = w.c(&format!("downsampling_factor.{s}"), 1, 64)?;
            let heads = w.c(&format!("num_heads.{s}"), 1, 64)?;
            let qd = w.c(&format!("query_head_dim.{s}"), 1, 1024)?;
            let vd = w.c(&format!("value_head_dim.{s}"), 1, 1024)?;
            let pd = w.c(&format!("pos_head_dim.{s}"), 1, 1024)?;
            let kernel = w.c(&format!("cnn_module_kernel.{s}"), 0, 255)?;
            ds_max = ds_max.max(ds);

            let base = format!("encoder.encoders.{s}");
            let full_dim = d0.checked_mul(ds).ok_or_else(|| anyhow::anyhow!("Zapformer: overflow"))?;
            let (pd_dims, pdata) = w.take(&format!("{base}.proj.weight"))?;
            if pd_dims.first() != Some(&dim) || pd_dims[1..].iter().product::<usize>() != full_dim {
                bail!("Zapformer: unexpected {base}.proj.weight shape {pd_dims:?}");
            }
            let (proj, proj_t) = match pdata {
                Data::Int(q) if q.row >= full_dim && q.row % q.group == 0 => {
                    let proj_w = Weight::Int(Quant::from_ints(
                        dim,
                        full_dim,
                        q.bits,
                        q.group,
                        q.row,
                        &q.raw,
                        &q.scale,
                    ));
                    let pw_f32 = Data::Int(q).f32(&pd_dims);
                    let pwt_f32 = transpose_2d(&pw_f32, dim, full_dim);
                    (
                        Linear { w: proj_w, b: None },
                        Linear {
                            w: Weight::F32(Packed::from_rows(&pwt_f32, full_dim, dim)),
                            b: None,
                        },
                    )
                }
                data => {
                    let pw_f32 = data.f32(&pd_dims);
                    let pwt_f32 = transpose_2d(&pw_f32, dim, full_dim);
                    (
                        Linear {
                            w: Weight::F32(Packed::from_rows(&pw_f32, dim, full_dim)),
                            b: None,
                        },
                        Linear {
                            w: Weight::F32(Packed::from_rows(&pwt_f32, full_dim, dim)),
                            b: None,
                        },
                    )
                }
            };
            let input_scale = w.scalar(&format!("{base}.input_scale"))?;
            let residual_scales = w.vec(&format!("{base}.residual_scales"), nl + 1)?;
            let mut layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let ff1 = ZapFfn::load(w, &format!("{p}.feed_forward1"), dim)?;
                let attn = ZapAttn::load(w, &format!("{p}.self_attn"), dim, heads, qd, pd, vd)?;
                let (conv, ff2) = if kernel > 0 {
                    (
                        Some(ZapConv::load(w, &format!("{p}.conv_module"), dim, kernel)?),
                        Some(ZapFfn::load(w, &format!("{p}.feed_forward2"), dim)?),
                    )
                } else {
                    (None, None)
                };
                let norm = CausalSeqNorm::load(w, &format!("{p}.norm"))?;
                layers.push(ZapLayer { ff1, attn, conv, ff2, norm });
            }
            stacks.push(ZapStack {
                ds,
                dim,
                proj,
                proj_t,
                input_scale,
                residual_scales,
                layers,
            });
        }
        if ds_max % out_ds != 0 {
            bail!("Zapformer: ds_max {ds_max} not divisible by out_ds {out_ds}");
        }
        let out_norm = RmsNorm::load(w, "encoder.out_norm")?;
        let embed = ZapEmbed::load(w, d0)?;
        Ok(Self {
            embed,
            stacks,
            out_norm,
            d0,
            enc_dim,
            ds_max,
            out_ds,
        })
    }

    pub fn encode(&self, feats: &[f32], t: usize, lang_vec: &[f32]) -> (Vec<f32>, usize) {
        if t < 7 || feats.len() < t * 80 || lang_vec.len() != self.d0 {
            return (Vec::new(), 0);
        }
        let (mut e, tc) = self.embed.forward(feats, t);
        if tc == 0 {
            return (Vec::new(), 0);
        }
        let d0 = self.d0;
        for r in e.chunks_exact_mut(d0) {
            add(r, lang_vec);
        }
        let t_pad = tc.div_ceil(self.ds_max) * self.ds_max;
        if t_pad > tc {
            let last = e[(tc - 1) * d0..tc * d0].to_vec();
            e.resize(t_pad * d0, 0.0);
            for i in tc..t_pad {
                e[i * d0..(i + 1) * d0].copy_from_slice(&last);
            }
        }
        for st in &self.stacks {
            st.forward(&mut e, t_pad);
        }
        let t_out = tc.div_ceil(self.out_ds);
        e.truncate(t_out * self.enc_dim);
        self.out_norm.apply(&mut e, self.enc_dim);
        (e, t_out)
    }
}
