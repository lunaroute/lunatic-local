//! Native Zipformer2 (`arch = 0`) + Zapformer (`arch = 1`) full-context transducer model,
//! stateless/hybrid RNN-T & TDT decoder/joiner, beam=4 search, and EOU head.

use super::fbank::Fbank;
use super::kernels::{
    add_tanh_into, exp, gemm_attn_qk, gemm_attn_wv, log_sum_exp, max_slice, sigmoid, sigmoid_gate_mul_inplace,
    softmax_inplace, swoosh_l_inplace, swoosh_r_inplace, tanh, tanh_mul_inplace, vec_add_inplace,
    vec_axpy_inplace, vec_fmadd_slice_inplace, Linear, Packed, Quant, Weight,
};
use super::par;
use super::tzf::{Data, Tensors};
use super::zapformer::ZapEncoder;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

const FW: usize = 19;
const C3: usize = 128;
const RB: usize = 64;
const HEAD_K: usize = 50;
const TDT_MAX_SYM: usize = 5;
const MAX_SYMBOLS: usize = 3;

#[inline]
fn row_block(t: usize) -> usize {
    if t <= RB {
        RB
    } else {
        let th = par::current_threads().max(1);
        t.div_ceil(th).clamp(16, RB)
    }
}

fn swoosh_l(x: &mut [f32]) {
    swoosh_l_inplace(x);
}

fn swoosh_r(x: &mut [f32]) {
    swoosh_r_inplace(x);
}

fn erf_approx(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * exp(-x * x);
    if x < 0.0 { -y } else { y }
}

fn gelu_exact(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erf_approx(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

#[inline(always)]
fn add(x: &mut [f32], y: &[f32]) {
    vec_add_inplace(x, y);
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = x[r * cols + c];
        }
    }
    t
}

fn softmax_vec(b: &[f32]) -> Vec<f32> {
    let m = b.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = b.iter().map(|&v| exp(v - m)).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}

impl BiasNorm {
    fn load(w: &mut Tensors, k: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            bias: w.vec(&format!("{k}.bias"), dim)?,
            scale: exp(w.scalar(&format!("{k}.log_scale"))?),
        })
    }

    fn apply(&self, x: &mut [f32]) {
        let d = self.bias.len();
        let inv_d = 1.0 / d as f32;
        for r in x.chunks_exact_mut(d) {
            let ms = r
                .iter()
                .zip(&self.bias)
                .map(|(&v, &b)| {
                    let t = v - b;
                    t * t
                })
                .sum::<f32>()
                * inv_d;
            let s = self.scale / ms.sqrt();
            for v in r.iter_mut() {
                *v *= s;
            }
        }
    }
}

fn bypass(orig: &[f32], x: &mut [f32], scale: &[f32]) {
    let d = scale.len();
    for (xr, or) in x.chunks_exact_mut(d).zip(orig.chunks_exact(d)) {
        for ((v, &o), &s) in xr.iter_mut().zip(or).zip(scale) {
            *v = o + (*v - o) * s;
        }
    }
}

fn rel_pe(v: f32, dim: usize, out: &mut [f32]) {
    let cl = (dim as f32).sqrt();
    let xc = cl * v.signum() * ((v.abs() + cl).ln() - cl.ln());
    let ls = dim as f32 / (2.0 * std::f32::consts::PI);
    let a = (xc / ls).atan();
    for f in 0..dim / 2 {
        let (s, c) = (a * (f + 1) as f32).sin_cos();
        out[2 * f] = c;
        out[2 * f + 1] = s;
    }
    out[dim - 1] = 1.0;
}

struct FeedForward {
    inp: Linear,
    out: Linear,
}

impl FeedForward {
    fn add_to(&self, x: &mut [f32], t: usize) {
        let d = x.len() / t;
        let rb = row_block(t);
        par::par_chunks_mut(x, rb * d, 2 * t * d * self.inp.n(), |_, xo| {
            let r = xo.len() / d;
            let mut h = self.inp.run(xo, r);
            swoosh_l(&mut h);
            let o = self.out.run(&h, r);
            add(xo, &o);
        });
    }
}

struct AttnWeights {
    in_proj: Linear,
    pos: Linear,
    heads: usize,
    qd: usize,
    pd: usize,
}

impl AttnWeights {
    fn apply(&self, x: &[f32], t: usize, pe: &[f32]) -> Vec<f32> {
        let (h, qd, pd) = (self.heads, self.qd, self.pd);
        let y = self.in_proj.run(x, t);
        let w = y.len() / t;
        let qdim = h * qd;
        let np = 2 * t - 1;
        let p = self.pos.run(pe, np);
        let mut out = vec![0.0f32; h * t * t];
        par::par_chunks_mut(&mut out, t * t, h * t * t * (qd + pd), |hh, out_h| {
            gemm_attn_qk(&y, w, hh * qd, &y, w, qdim + hh * qd, t, t, qd, out_h);
            let mut pt = vec![0.0f32; pd * np];
            for n in 0..np {
                for c in 0..pd {
                    pt[c * np + n] = p[n * h * pd + hh * pd + c];
                }
            }
            for i in 0..t {
                let row = &mut out_h[i * t..(i + 1) * t];
                let n0 = t - 1 - i;
                for c in 0..pd {
                    let pq = y[i * w + 2 * qdim + hh * pd + c];
                    vec_axpy_inplace(row, pq, &pt[c * np + n0..c * np + n0 + t]);
                }
                softmax_inplace(row);
            }
        });
        out
    }
}

fn weighted(wts: &[f32], heads: usize, t: usize, v: &[f32], d: usize) -> Vec<f32> {
    let vd = v.len() / t;
    let mut head_outs = vec![0.0f32; heads * t * d];
    par::par_chunks_mut(&mut head_outs, t * d, heads * t * t * d, |hh, out_h| {
        gemm_attn_wv(&wts[hh * t * t..(hh + 1) * t * t], v, vd, hh * d, t, t, d, out_h, d, 0);
    });
    let mut out = vec![0.0f32; t * heads * d];
    for hh in 0..heads {
        let o = &head_outs[hh * t * d..(hh + 1) * t * d];
        for i in 0..t {
            out[i * heads * d + hh * d..i * heads * d + (hh + 1) * d]
                .copy_from_slice(&o[i * d..(i + 1) * d]);
        }
    }
    out
}

struct SelfAttn {
    inp: Linear,
    out: Linear,
    heads: usize,
}

impl SelfAttn {
    fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32]) {
        let v = self.inp.run(x, t);
        let d = self.inp.n() / self.heads;
        let o = weighted(wts, self.heads, t, &v, d);
        let k = o.len() / t;
        let xd = x.len() / t;
        let rb = row_block(t);
        par::par_chunks_mut(x, rb * xd, t * k * self.out.n(), |b, xo| {
            let r0 = b * rb;
            let r = xo.len() / xd;
            let y = self.out.run(&o[r0 * k..(r0 + r) * k], r);
            add(xo, &y);
        });
    }
}

struct NonlinAttn {
    inp: Linear,
    out: Linear,
    hid: usize,
}

impl NonlinAttn {
    fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32]) {
        let hid = self.hid;
        let z = self.inp.run(x, t);
        let mut xs = vec![0.0f32; t * hid];
        for i in 0..t {
            let r = &z[i * 3 * hid..(i + 1) * 3 * hid];
            tanh_mul_inplace(&mut xs[i * hid..(i + 1) * hid], &r[..hid], &r[hid..2 * hid]);
        }
        let o = weighted(&wts[..t * t], 1, t, &xs, hid);
        let xd = x.len() / t;
        let rb = row_block(t);
        par::par_chunks_mut(x, rb * xd, t * hid * self.out.n(), |b, xo| {
            let r0 = b * rb;
            let r = xo.len() / xd;
            let mut ob = o[r0 * hid..(r0 + r) * hid].to_vec();
            for (i, row) in ob.chunks_exact_mut(hid).enumerate() {
                let zr = &z[(r0 + i) * 3 * hid + 2 * hid..(r0 + i + 1) * 3 * hid];
                for (v, &zv) in row.iter_mut().zip(zr) {
                    *v *= zv;
                }
            }
            let y = self.out.run(&ob, r);
            add(xo, &y);
        });
    }
}

struct Conv {
    inp: Linear,
    causal_w: Vec<f32>,
    causal_b: Vec<f32>,
    chunk_w: Vec<f32>,
    chunk_b: Vec<f32>,
    scale: Vec<f32>,
    out: Linear,
    dim: usize,
    kernel: usize,
}

impl Conv {
    fn add_to(&self, x: &mut [f32], t: usize) {
        let (d, k) = (self.dim, self.kernel);
        let lp = k / 2;
        let rb = row_block(t);
        let mut g = vec![0.0f32; t * d];
        par::par_chunks_mut(&mut g, rb * d, 2 * t * d * d, |b, o| {
            let r = o.len() / d;
            let z = self.inp.run(&x[b * rb * d..(b * rb + r) * d], r);
            for (row, zr) in o.chunks_exact_mut(d).zip(z.chunks_exact(2 * d)) {
                sigmoid_gate_mul_inplace(row, &zr[..d], &zr[d..2 * d]);
            }
        });
        let mut pad = vec![0.0f32; (lp + t) * d];
        pad[lp * d..].copy_from_slice(&g);
        let half = lp + 1;
        par::par_chunks_mut(x, rb * d, t * d * (half + k + d), |blk, xo| {
            let r0 = blk * rb;
            let rows = xo.len() / d;
            let mut yo = vec![0.0f32; rows * d];
            let mut b = vec![0.0f32; d];
            for i in r0..r0 + rows {
                let a = &mut yo[(i - r0) * d..(i - r0 + 1) * d];
                a.copy_from_slice(&self.causal_b);
                for u in 0..half {
                    let cw = &self.causal_w[u * d..(u + 1) * d];
                    let ps = &pad[(i + u) * d..(i + u + 1) * d];
                    vec_fmadd_slice_inplace(a, cw, ps);
                }
                b.copy_from_slice(&self.chunk_b);
                let (u0, u1) = (lp.saturating_sub(i), k.min(t + lp - i));
                for u in u0..u1 {
                    let cw = &self.chunk_w[u * d..(u + 1) * d];
                    let gs = &g[(i + u - lp) * d..(i + u - lp + 1) * d];
                    vec_fmadd_slice_inplace(&mut b, cw, gs);
                }
                let (l, r) = if t < k {
                    (Some(i), Some(k - t + i))
                } else {
                    ((i < k).then_some(i), (i >= t - k).then(|| i - (t - k)))
                };
                let le = l.map(|j| &self.scale[j * d..(j + 1) * d]);
                let re = r.map(|j| &self.scale[(k + j) * d..(k + j + 1) * d]);
                match (le, re) {
                    (None, None) => {
                        for c in 0..d {
                            a[c] += b[c];
                        }
                    }
                    (Some(le), None) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + le[c]);
                        }
                    }
                    (None, Some(re)) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + re[c]);
                        }
                    }
                    (Some(le), Some(re)) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + le[c] + re[c]);
                        }
                    }
                }
            }
            swoosh_r(&mut yo);
            let y = self.out.run(&yo, rows);
            add(xo, &y);
        });
    }
}

struct Layer {
    attn: AttnWeights,
    ff1: FeedForward,
    ff2: FeedForward,
    ff3: FeedForward,
    nonlin: NonlinAttn,
    sa1: SelfAttn,
    sa2: SelfAttn,
    conv1: Conv,
    conv2: Conv,
    norm: BiasNorm,
    bypass: Vec<f32>,
    bypass_mid: Vec<f32>,
}

impl Layer {
    fn forward(&self, x: &mut [f32], t: usize, pe: &[f32]) {
        let orig = x.to_vec();
        let w = self.attn.apply(x, t, pe);
        self.ff1.add_to(x, t);
        self.nonlin.add_to(x, t, &w);
        self.sa1.add_to(x, t, &w);
        self.conv1.add_to(x, t);
        self.ff2.add_to(x, t);
        bypass(&orig, x, &self.bypass_mid);
        self.sa2.add_to(x, t, &w);
        self.conv2.add_to(x, t);
        self.ff3.add_to(x, t);
        self.norm.apply(x);
        bypass(&orig, x, &self.bypass);
    }
}

struct Stack {
    layers: Vec<Layer>,
    dim: usize,
    ds: usize,
    down: Vec<f32>,
    combine: Vec<f32>,
}

fn downsample(x: &[f32], t: usize, d: usize, w: &[f32]) -> (Vec<f32>, usize) {
    let ds = w.len();
    let dt = t.div_ceil(ds);
    let mut out = vec![0.0f32; dt * d];
    for i in 0..dt {
        for (k, &wk) in w.iter().enumerate() {
            let s = (i * ds + k).min(t - 1);
            for (o, &v) in out[i * d..(i + 1) * d].iter_mut().zip(&x[s * d..(s + 1) * d]) {
                *o += wk * v;
            }
        }
    }
    (out, dt)
}

impl Stack {
    fn forward(&self, x: &mut Vec<f32>, t: usize, pos_dim: usize) {
        let d = self.dim;
        if self.ds == 1 {
            run_layers(&self.layers, x, t, pos_dim);
            return;
        }
        let orig = x.clone();
        let (mut y, dt) = downsample(x, t, d, &self.down);
        run_layers(&self.layers, &mut y, dt, pos_dim);
        let mut up = vec![0.0f32; t * d];
        for i in 0..t {
            up[i * d..(i + 1) * d].copy_from_slice(&y[(i / self.ds) * d..(i / self.ds + 1) * d]);
        }
        bypass(&orig, &mut up, &self.combine);
        *x = up;
    }
}

fn run_layers(layers: &[Layer], x: &mut [f32], t: usize, pos_dim: usize) {
    let np = 2 * t - 1;
    let mut pe = vec![0.0f32; np * pos_dim];
    for i in 0..np {
        rel_pe(i as f32 - (t - 1) as f32, pos_dim, &mut pe[i * pos_dim..(i + 1) * pos_dim]);
    }
    for l in layers {
        l.forward(x, t, &pe);
    }
}

struct Embed {
    c0: Linear,
    c1: Linear,
    c2: Linear,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw1: Linear,
    pw2: Linear,
    out: Linear,
    norm: BiasNorm,
}

#[allow(clippy::too_many_arguments)]
fn conv3_swoosh(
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
            swoosh_r(&mut yb);
            yo.copy_from_slice(&yb);
        },
    );
    (y, to, fo)
}

impl Embed {
    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swoosh(feats, t, 80, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swoosh(&x0, t0, f0, 8, &self.c1, 2, 2, 0, 0);
        drop(x0);
        let (rows, tc, _) = conv3_swoosh(&x1, t1, f1, 32, &self.c2, 1, 2, 0, 3);
        drop(x1);
        let row = FW * C3;
        let tb = (RB / FW).max(1);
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
                            vec_fmadd_slice_inplace(a, dw, src);
                        }
                    }
                }
            }
            let mut h = self.pw1.run(&y, nb * FW);
            swoosh_l(&mut h);
            let mut zb = self.pw2.run(&h, nb * FW);
            add(&mut zb, &rows[(3 + i0) * row..(3 + i0 + nb) * row]);
            zo.copy_from_slice(&zb);
        });
        let mut out = self.out.run(&z, tc);
        self.norm.apply(&mut out);
        (out, tc)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
    pub logp: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    Word,
    Char,
    Khmer,
}

#[derive(Clone, Debug)]
pub struct LangInfo {
    pub code: String,
    pub full_stop: char,
    pub quotes: Option<(char, char)>,
    pub own: String,
    pub units: Units,
    pub ends: String,
    pub trim: String,
}

impl LangInfo {
    fn new(code: &str) -> Self {
        Self {
            code: code.to_string(),
            full_stop: '.',
            quotes: None,
            own: String::new(),
            units: Units::Word,
            ends: String::new(),
            trim: String::new(),
        }
    }
}

struct Joiner {
    enc: Linear,
    dec: Linear,
    out: Vec<(Linear, Vec<u32>)>,
}

struct Head {
    e: Linear,
    pos: Vec<f32>,
    att: Linear,
    d: Linear,
    out0: Linear,
    out2: Linear,
}

impl Head {
    fn load(w: &mut Tensors, enc_dim: usize, dec_dim: usize) -> Result<Option<Self>> {
        if !w.has("eou_head.e.0.weight") {
            return Ok(None);
        }
        let e = w.linear("eou_head.e.0", true, None, enc_dim)?;
        let hd = e.n();
        let d = w.linear("eou_head.d.0", true, None, dec_dim)?;
        let out0 = w.linear("eou_head.out.0", true, None, 2 * hd + d.n())?;
        Ok(Some(Self {
            pos: w.vec("eou_head.pos", HEAD_K * hd)?,
            att: w.linear("eou_head.att", true, Some(1), hd)?,
            out2: w.linear("eou_head.out.2", true, None, out0.n())?,
            e,
            d,
            out0,
        }))
    }

    fn prob(&self, enc: &[f32], valid: usize, dec: &[f32]) -> f32 {
        let k = HEAD_K;
        let valid = valid.clamp(1, k);
        let d = enc.len() / k;
        let mut h = self.e.run(&enc[(k - valid) * d..], valid);
        gelu_exact(&mut h);
        let hd = h.len() / valid;
        for (i, row) in h.chunks_exact_mut(hd).enumerate() {
            let p = &self.pos[(k - valid + i) * hd..(k - valid + i + 1) * hd];
            add(row, p);
        }
        let sc = self.att.run(&h, valid);
        let wts = softmax_vec(&sc);
        let mut x = vec![0.0f32; 2 * hd];
        for (i, row) in h.chunks_exact(hd).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                x[j] += wts[i] * v;
            }
        }
        x[hd..].copy_from_slice(&h[(valid - 1) * hd..]);
        let mut dd = self.d.run(dec, 1);
        gelu_exact(&mut dd);
        x.extend_from_slice(&dd);
        let mut y = self.out0.run(&x, 1);
        gelu_exact(&mut y);
        sigmoid(self.out2.run(&y, 1)[0])
    }
}

struct Lstm {
    ih: Linear,
    hh: Linear,
    proj: Linear,
    gate: f32,
    hidden: usize,
}

impl Lstm {
    fn step(&self, x: &[f32], h: &mut [f32], c: &mut [f32]) {
        let n = self.hidden;
        let mut g = self.ih.run(x, 1);
        let r = self.hh.run(h, 1);
        add(&mut g, &r);
        for j in 0..n {
            let (i, f, gg, o) = (
                sigmoid(g[j]),
                sigmoid(g[n + j]),
                tanh(g[2 * n + j]),
                sigmoid(g[3 * n + j]),
            );
            c[j] = f * c[j] + i * gg;
            h[j] = o * tanh(c[j]);
        }
    }
}

enum Emb {
    F32(Vec<f32>, usize),
    I8 { q: Vec<i8>, s: Vec<f32>, d: usize },
}

impl Emb {
    fn row(&self, id: u32) -> Vec<f32> {
        let d = match self {
            Emb::F32(_, d) | Emb::I8 { d, .. } => *d,
        };
        let mut out = vec![0.0f32; d];
        self.row_into(id, &mut out);
        out
    }

    fn row_into(&self, id: u32, out: &mut [f32]) {
        let id = id as usize;
        match self {
            Emb::F32(v, d) => out[..*d].copy_from_slice(&v[id * d..(id + 1) * d]),
            Emb::I8 { q, s, d } => {
                let sc = s[id];
                for (o, &c) in out[..*d].iter_mut().zip(&q[id * d..(id + 1) * d]) {
                    *o = c as f32 * sc;
                }
            }
        }
    }
}

struct DecConv2 {
    k2: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    lin_in: Linear,
    lin_out: Linear,
    gate: f32,
}

#[derive(Clone)]
struct Decoding {
    ctx: Vec<u32>,
    out: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    lang: usize,
    skip: usize,
    run: usize,
}

impl Decoding {
    fn new(m: &PackModel, lang: usize) -> Self {
        let ctx = vec![0; m.context];
        let n = m.lstm.as_ref().map_or(0, |l| l.hidden);
        let (mut h, mut c) = (vec![0.0f32; n], vec![0.0f32; n]);
        if let Some(l) = &m.lstm {
            l.step(&m.dec_emb.row(0), &mut h, &mut c);
        }
        let out = m.decoder_out(&ctx, &h, lang);
        Self { ctx, out, h, c, lang, skip: 0, run: 0 }
    }
}

#[derive(Clone)]
struct Hyp {
    dec: Decoding,
    logp: f32,
    toks: Vec<Token>,
    pending: bool,
}

pub struct PackModel {
    head: Option<Head>,
    embed: Option<Embed>,
    stacks: Vec<Stack>,
    out_down: Vec<f32>,
    zap: Option<ZapEncoder>,
    lang_vec: Vec<Vec<f32>>,
    lang_dec: Vec<Vec<f32>>,
    dec_emb: Emb,
    dec_conv: Vec<f32>,
    dec_conv2: Option<DecConv2>,
    dec_dim: usize,
    context: usize,
    joiner: Joiner,
    lstm: Option<Lstm>,
    dur: Option<Linear>,
    pos_dim: usize,
    pub pieces: Vec<String>,
    pub langs: Vec<LangInfo>,
    pub vad_on: f32,
    pub vad_off: f32,
    fbank: Fbank,
}

fn file_langs(w: &Tensors, n: usize) -> Result<Vec<LangInfo>> {
    let one = |k: usize, key: &str| {
        w.text
            .get(&format!("lang.{k}.{key}"))
            .and_then(|s| s.chars().next())
    };
    (0..n)
        .map(|k| {
            let code = w
                .text
                .get(&format!("lang.{k}"))
                .filter(|c| !c.is_empty())
                .ok_or_else(|| anyhow::anyhow!("TZF: missing lang.{k}"))?;
            let mut l = LangInfo::new(code);
            l.full_stop = one(k, "full_stop").unwrap_or('.');
            l.quotes = w.text.get(&format!("lang.{k}.quotes")).and_then(|q| {
                let mut c = q.chars();
                Some((c.next()?, c.next()?))
            });
            l.own = w
                .text
                .get(&format!("lang.{k}.own"))
                .cloned()
                .unwrap_or_default();
            if w.cfg
                .get(&format!("lang.{k}.syllables"))
                .is_some_and(|&v| v != 0)
            {
                l.units = Units::Khmer;
            }
            match w.text.get(&format!("lang.{k}.units")).map(String::as_str) {
                Some("char") => l.units = Units::Char,
                Some("khmer") => l.units = Units::Khmer,
                Some("word") => l.units = Units::Word,
                Some(u) => bail!("TZF: unknown lang.{k}.units '{u}'"),
                None => {}
            }
            l.ends = w
                .text
                .get(&format!("lang.{k}.ends"))
                .cloned()
                .unwrap_or_default();
            l.trim = w
                .text
                .get(&format!("lang.{k}.trim"))
                .cloned()
                .unwrap_or_default();
            Ok(l)
        })
        .collect()
}

fn legacy_langs(n: usize) -> Vec<LangInfo> {
    let defaults = ["en", "ru", "uk"];
    (0..n)
        .map(|k| LangInfo::new(defaults.get(k).copied().unwrap_or("en")))
        .collect()
}

fn vad_thresholds(text: &std::collections::BTreeMap<String, String>) -> (f32, f32) {
    let on = text
        .get("vad_on")
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
        .unwrap_or(0.5);
    let off = text
        .get("vad_off")
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= on)
        .unwrap_or(0.35_f32.min(on));
    (on, off)
}

impl PackModel {
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        Self::from_tensors(Tensors::parse(b)?)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        Self::from_tensors(Tensors::parse_file(f)?)
    }

    fn from_tensors(mut w: Tensors<'_>) -> Result<Self> {
        let context = w.c("context", 1, 16)?;
        let is_zap = w.text.get("arch").map(String::as_str) == Some("zapformer")
            || w.cfg.get("arch") == Some(&1);
        let (embed, stacks, out_down, zap, d0, enc_dim, pos_dim) = if is_zap {
            let z = ZapEncoder::load(&mut w)?;
            let (d0, enc_dim) = (z.d0, z.enc_dim);
            (None, Vec::new(), Vec::new(), Some(z), d0, enc_dim, 0usize)
        } else {
            let ns = w.c("n_stacks", 1, 16)?;
            let pos_dim = w.c("pos_dim", 2, 1024)?;
            let mut stacks = Vec::with_capacity(ns);
            for s in 0..ns {
                let dim = w.c(&format!("encoder_dim.{s}"), 4, 4096)?;
                let nl = w.c(&format!("num_encoder_layers.{s}"), 1, 64)?;
                let ds = w.c(&format!("downsampling_factor.{s}"), 1, 64)?;
                let heads = w.c(&format!("num_heads.{s}"), 1, 64)?;
                let qd = w.c(&format!("query_head_dim.{s}"), 1, 1024)?;
                let pd = w.c(&format!("pos_head_dim.{s}"), 1, 1024)?;
                let kernel = w.c(&format!("cnn_module_kernel.{s}"), 1, 255)?;
                let half = kernel / 2 + 1;
                let hid = 3 * dim / 4;
                let base = if ds == 1 {
                    format!("encoder.encoders.{s}")
                } else {
                    format!("encoder.encoders.{s}.encoder")
                };
                let mut layers = Vec::with_capacity(nl);
                for l in 0..nl {
                    let p = format!("{base}.layers.{l}");
                    let ff = |w: &mut Tensors, n: &str| -> Result<FeedForward> {
                        let pn = format!("{p}.{n}");
                        let inp = w.linear(&format!("{pn}.in_proj"), true, None, dim)?;
                        let out = w.linear(&format!("{pn}.out_proj"), true, Some(dim), inp.n())?;
                        Ok(FeedForward { inp, out })
                    };
                    let conv = |w: &mut Tensors, n: &str| -> Result<Conv> {
                        let pn = format!("{p}.{n}");
                        let sc =
                            w.vec(&format!("{pn}.depthwise_conv.chunkwise_conv_scale"), 2 * dim * kernel)?;
                        let (l_sc, r_sc) = sc.split_at(dim * kernel);
                        let mut scale = transpose(l_sc, dim, kernel);
                        scale.extend(transpose(r_sc, dim, kernel));
                        Ok(Conv {
                            inp: w.linear(&format!("{pn}.in_proj"), true, Some(2 * dim), dim)?,
                            causal_w: transpose(
                                &w.vec(&format!("{pn}.depthwise_conv.causal_conv.weight"), dim * half)?,
                                dim,
                                half,
                            ),
                            causal_b: w.vec(&format!("{pn}.depthwise_conv.causal_conv.bias"), dim)?,
                            chunk_w: transpose(
                                &w.vec(&format!("{pn}.depthwise_conv.chunkwise_conv.weight"), dim * kernel)?,
                                dim,
                                kernel,
                            ),
                            chunk_b: w.vec(&format!("{pn}.depthwise_conv.chunkwise_conv.bias"), dim)?,
                            scale,
                            out: w.linear(&format!("{pn}.out_proj"), true, Some(dim), dim)?,
                            dim,
                            kernel,
                        })
                    };
                    let sa = |w: &mut Tensors, n: &str| -> Result<SelfAttn> {
                        let pn = format!("{p}.{n}");
                        let inp = w.linear(&format!("{pn}.in_proj"), true, None, dim)?;
                        if inp.n() % heads != 0 {
                            bail!("TZF: self_attn {pn} width not divisible by heads");
                        }
                        let out = w.linear(&format!("{pn}.out_proj"), true, Some(dim), inp.n())?;
                        Ok(SelfAttn { inp, out, heads })
                    };
                    layers.push(Layer {
                        attn: AttnWeights {
                            in_proj: w.linear(
                                &format!("{p}.self_attn_weights.in_proj"),
                                true,
                                Some(2 * heads * qd + heads * pd),
                                dim,
                            )?,
                            pos: w.linear(
                                &format!("{p}.self_attn_weights.linear_pos"),
                                false,
                                Some(heads * pd),
                                pos_dim,
                            )?,
                            heads,
                            qd,
                            pd,
                        },
                        ff1: ff(&mut w, "feed_forward1")?,
                        ff2: ff(&mut w, "feed_forward2")?,
                        ff3: ff(&mut w, "feed_forward3")?,
                        nonlin: NonlinAttn {
                            inp: w.linear(&format!("{p}.nonlin_attention.in_proj"), true, Some(3 * hid), dim)?,
                            out: w.linear(&format!("{p}.nonlin_attention.out_proj"), true, Some(dim), hid)?,
                            hid,
                        },
                        sa1: sa(&mut w, "self_attn1")?,
                        sa2: sa(&mut w, "self_attn2")?,
                        conv1: conv(&mut w, "conv_module1")?,
                        conv2: conv(&mut w, "conv_module2")?,
                        norm: BiasNorm::load(&mut w, &format!("{p}.norm"), dim)?,
                        bypass: w.vec(&format!("{p}.bypass.bypass_scale"), dim)?,
                        bypass_mid: w.vec(&format!("{p}.bypass_mid.bypass_scale"), dim)?,
                    });
                }
                let (down, combine) = if ds == 1 {
                    (Vec::new(), Vec::new())
                } else {
                    (
                        softmax_vec(&w.vec(&format!("encoder.encoders.{s}.downsample.bias"), ds)?),
                        w.vec(&format!("encoder.encoders.{s}.out_combiner.bypass_scale"), dim)?,
                    )
                };
                stacks.push(Stack { layers, dim, ds, down, combine });
            }
            let d0 = stacks[0].dim;
            let enc_dim = stacks.iter().map(|s| s.dim).max().unwrap_or(d0);
            let out_down = softmax_vec(&w.vec_in("encoder.downsample_output.bias", 1, 64)?);
            let (od, odata) = w.take("encoder_embed.out.weight")?;
            let ok = FW * C3;
            if od.first() != Some(&d0) || od[1..].iter().product::<usize>() != ok {
                bail!("TZF: unexpected encoder_embed.out.weight shape {od:?}");
            }
            let perm = |p: usize| (p % C3) * FW + p / C3;
            let ow = odata.f32(&od);
            let ow2: Vec<f32> = (0..d0 * ok)
                .map(|i| ow[(i / ok) * ok + perm(i % ok)])
                .collect();
            let pw1 = w.linear("encoder_embed.convnext.pointwise_conv1", true, None, C3)?;
            let embed = Embed {
                c0: w.conv_linear("encoder_embed.conv.0", 8, 1)?,
                c1: w.conv_linear("encoder_embed.conv.4", 32, 8)?,
                c2: w.conv_linear("encoder_embed.conv.7", C3, 32)?,
                dw_w: transpose(
                    &w.vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49)?,
                    C3,
                    49,
                ),
                dw_b: w.vec("encoder_embed.convnext.depthwise_conv.bias", C3)?,
                pw2: w.linear("encoder_embed.convnext.pointwise_conv2", true, Some(C3), pw1.n())?,
                pw1,
                out: Linear {
                    w: Weight::F32(Packed::from_rows(&ow2, d0, ok)),
                    b: Some(w.vec("encoder_embed.out.bias", d0)?),
                },
                norm: BiasNorm::load(&mut w, "encoder_embed.out_norm", d0)?,
            };
            (Some(embed), stacks, out_down, None, d0, enc_dim, pos_dim)
        };

        let n = w.c("n_langs", 1, 256)?;
        let langs = if w.text.is_empty() { legacy_langs(n) } else { file_langs(&w, n)? };
        let le = w.get("lang_embed.weight")?.1;
        if le.len() < n * d0 {
            bail!("TZF: lang_embed.weight too small");
        }
        let lang_vec = (0..n).map(|k| le[k * d0..(k + 1) * d0].to_vec()).collect();

        let (dd, demb) = w.take("decoder.embedding.weight")?;
        let dec_dim: usize = dd.get(1..).map_or(0, |r| r.iter().product());
        if dd.len() < 2 || dec_dim == 0 || dec_dim % 4 != 0 || dd[0] == 0 {
            bail!("TZF: unexpected decoder.embedding.weight shape {dd:?}");
        }
        let dec_emb = match demb {
            Data::Int(q) if q.bits == 8 && q.row == dec_dim && q.group == dec_dim => Emb::I8 {
                q: (0..dd[0] * dec_dim)
                    .map(|i| q.code(i / dec_dim, i % dec_dim))
                    .collect(),
                s: (0..dd[0]).map(|r| q.scale(r, 0)).collect(),
                d: dec_dim,
            },
            data => Emb::F32(data.f32(&dd), dec_dim),
        };
        let dec_conv2_k = if w.cfg.contains_key("dec_conv2_k") {
            w.c("dec_conv2_k", 0, 16)?
        } else {
            0
        };
        let k1 = if dec_conv2_k > 1 {
            context
                .checked_sub(dec_conv2_k - 1)
                .filter(|&k| k > 0)
                .ok_or_else(|| anyhow::anyhow!("TZF: invalid dec_conv2_k"))?
        } else {
            context
        };
        let dec_conv = w.vec("decoder.conv.weight", dec_dim * 4 * k1)?;
        let dec_conv2 = if dec_conv2_k > 1 {
            let dw_w = w.vec("decoder.conv2_dw.weight", dec_dim * dec_conv2_k)?;
            let dw_b = w.vec("decoder.conv2_dw.bias", dec_dim)?;
            let lin_in = w.linear("decoder.conv2_in", true, Some(dec_dim), dec_dim)?;
            let lin_out = w.linear("decoder.conv2_out", false, Some(dec_dim), dec_dim / 2)?;
            let gate = w.scalar("decoder.conv2_gate.g")?;
            Some(DecConv2 {
                k2: dec_conv2_k,
                dw_w,
                dw_b,
                lin_in,
                lin_out,
                gate,
            })
        } else {
            None
        };
        let lang_dec = if w.has("lang_dec.weight") {
            let ld = w.get("lang_dec.weight")?.1;
            if ld.len() < n * dec_dim {
                bail!("TZF: lang_dec.weight too small");
            }
            (0..n)
                .map(|k| ld[k * dec_dim..(k + 1) * dec_dim].to_vec())
                .collect()
        } else {
            Vec::new()
        };

        let shared = w.c("shared", 0, 1 << 16)?;
        let size = w.c("lang_size", 0, 1 << 16)?;
        let enc = w.linear("joiner.encoder_proj", true, None, enc_dim)?;
        let jdim = enc.n();
        let (jd, jdata) = w.take("joiner.output_linear.weight")?;
        let vocab = jd.first().copied().unwrap_or(0);
        if vocab == 0
            || jd[1..].iter().product::<usize>() != jdim
            || shared + size == 0
            || shared + n * size > vocab
            || vocab > dd[0]
        {
            bail!("TZF: invalid joiner.output_linear.weight shape {jd:?}");
        }
        let jb = w.vec("joiner.output_linear.bias", vocab)?;
        let first_all = w.cfg.get("first_block_all").is_none_or(|&v| v != 0);
        let jw_int = match jdata {
            Data::Int(q) if q.row >= jdim && q.row % q.group == 0 => Ok(q),
            other => Err(other.f32(&jd)),
        };
        let (shared, size) = (shared as u32, size as u32);
        let out = (0..n as u32)
            .map(|k| {
                let mine: BTreeSet<char> = langs[k as usize].own.chars().collect();
                let theirs: BTreeSet<char> = langs
                    .iter()
                    .flat_map(|l| l.own.chars())
                    .filter(|c| !mine.contains(c))
                    .collect();
                let first = if first_all || k == 0 { shared + size } else { shared };
                let mut ids: Vec<u32> = (0..first).collect();
                if k != 0 {
                    ids.extend(shared + k * size..shared + (k + 1) * size);
                }
                if !theirs.is_empty() {
                    ids.retain(|&i| {
                        !w.pieces
                            .get(i as usize)
                            .is_some_and(|p| p.chars().any(|c| theirs.contains(&c)))
                    });
                }
                let lw = match &jw_int {
                    Ok(q) => Weight::Int(Quant::from_fn(
                        ids.len(),
                        jdim,
                        q.bits,
                        q.group,
                        |j, p| q.code(ids[j] as usize, p),
                        |j, g| q.scale(ids[j] as usize, g * q.group),
                    )),
                    Err(jw_f32) => {
                        let mut rows = Vec::with_capacity(ids.len() * jdim);
                        for &i in &ids {
                            rows.extend_from_slice(&jw_f32[i as usize * jdim..(i as usize + 1) * jdim]);
                        }
                        Weight::F32(Packed::from_rows(&rows, ids.len(), jdim))
                    }
                };
                let b = ids.iter().map(|&i| jb[i as usize]).collect();
                (Linear { w: lw, b: Some(b) }, ids)
            })
            .collect::<Vec<_>>();
        if out.iter().any(|(_, ids)| ids.first() != Some(&0)) {
            bail!("TZF: blank id 0 missing from joiner output");
        }
        let joiner = Joiner {
            enc,
            dec: w.linear("joiner.decoder_proj", true, Some(jdim), dec_dim)?,
            out,
        };
        let dur = if w.has("joiner.duration_linear.weight") {
            Some(w.linear("joiner.duration_linear", true, None, jdim)?)
        } else {
            None
        };
        let lstm = if w.has("decoder.lstm.weight_ih_l0") {
            let b2 = w.vec_in("decoder.lstm.bias_hh_l0", 4, 1 << 16)?;
            let hidden = b2.len() / 4;
            let b1 = w.vec("decoder.lstm.bias_ih_l0", 4 * hidden)?;
            let mut ih = w.linear_named("decoder.lstm.weight_ih_l0", None, Some(4 * hidden), dec_dim)?;
            ih.b = Some(b1.iter().zip(&b2).map(|(a, b)| a + b).collect());
            let hh = w.linear_named("decoder.lstm.weight_hh_l0", None, Some(4 * hidden), hidden)?;
            let proj = w.linear_named("decoder.lstm_proj.weight", None, Some(dec_dim), hidden)?;
            Some(Lstm {
                ih,
                hh,
                proj,
                gate: w.scalar("decoder.lstm_gate_m.g")?,
                hidden,
            })
        } else {
            None
        };
        let head = Head::load(&mut w, enc_dim, dec_dim)?;
        let (vad_on, vad_off) = vad_thresholds(&w.text);
        Ok(Self {
            head,
            embed,
            stacks,
            out_down,
            zap,
            lang_vec,
            lang_dec,
            dec_emb,
            dec_conv,
            dec_conv2,
            dec_dim,
            context,
            joiner,
            lstm,
            dur,
            pos_dim,
            pieces: std::mem::take(&mut w.pieces),
            langs,
            vad_on,
            vad_off,
            fbank: Fbank::new(),
        })
    }

    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    pub fn encode_audio(&self, audio: &[f32], lang: usize) -> Option<(Vec<f32>, usize)> {
        self.encode_audio_timed(audio, lang).map(|(enc, te, _)| (enc, te))
    }

    pub fn encode_audio_timed(&self, audio: &[f32], lang: usize) -> Option<(Vec<f32>, usize, (f64, f64, f64))> {
        let t = Fbank::num_frames(audio.len());
        if t < 16 {
            return None;
        }
        let t0 = std::time::Instant::now();
        let feats = self.fbank.frames(audio, 0, t);
        let mel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (enc, te, embed_ms, stacks_ms) = self.encode_full(&feats, t, lang);
        Some((enc, te, (mel_ms, embed_ms, stacks_ms)))
    }

    fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize, f64, f64) {
        if let Some(z) = &self.zap {
            let t0 = std::time::Instant::now();
            let (enc, te) = z.encode(feats, t, &self.lang_vec[lang]);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return (enc, te, 0.0, ms);
        }
        let Some(emb) = &self.embed else {
            return (Vec::new(), 0, 0.0, 0.0);
        };
        let t_emb = std::time::Instant::now();
        let (mut cur, tc) = emb.forward(feats, t);
        let embed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        let t_st = std::time::Instant::now();
        let lv = &self.lang_vec[lang];
        for r in cur.chunks_exact_mut(lv.len()) {
            add(r, lv);
        }
        let mut outs = Vec::with_capacity(self.stacks.len());
        let mut cd = self.stacks[0].dim;
        for st in &self.stacks {
            if st.dim != cd {
                let mut y = vec![0.0f32; tc * st.dim];
                let m = st.dim.min(cd);
                for i in 0..tc {
                    y[i * st.dim..i * st.dim + m].copy_from_slice(&cur[i * cd..i * cd + m]);
                }
                cur = y;
                cd = st.dim;
            }
            st.forward(&mut cur, tc, self.pos_dim);
            outs.push(cur.clone());
        }
        let last = self.stacks.len() - 1;
        let mut pieces = vec![(last, 0, self.stacks[last].dim)];
        let mut od = self.stacks[last].dim;
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > od {
                pieces.push((i, od, d));
                od = d;
            }
        }
        let mut full = vec![0.0f32; tc * od];
        for i in 0..tc {
            let mut o = 0;
            for &(s, a, b) in &pieces {
                let sd = self.stacks[s].dim;
                full[i * od + o..i * od + o + b - a]
                    .copy_from_slice(&outs[s][i * sd + a..i * sd + b]);
                o += b - a;
            }
        }
        let (enc, te) = downsample(&full, tc, od, &self.out_down);
        let stacks_ms = t_st.elapsed().as_secs_f64() * 1000.0;
        (enc, te, embed_ms, stacks_ms)
    }

    fn decoder_y(&self, ctx: &[u32]) -> Vec<f32> {
        let d = self.dec_dim;
        let c = self.context;
        let mut rows = vec![0.0f32; c * d];
        for (idx, &tok) in ctx[ctx.len() - c..].iter().enumerate() {
            self.dec_emb.row_into(tok, &mut rows[idx * d..(idx + 1) * d]);
        }
        if let Some(c2) = &self.dec_conv2 {
            let k2 = c2.k2;
            let k1 = c + 1 - k2;
            let mut h1 = vec![0.0f32; k2 * d];
            for t in 0..k2 {
                let h1_t = &mut h1[t * d..(t + 1) * d];
                for o in 0..d {
                    let g = o / 4;
                    let mut a = 0.0f32;
                    for i in 0..4 {
                        for k in 0..k1 {
                            a += self.dec_conv[(o * 4 + i) * k1 + k] * rows[(t + k) * d + g * 4 + i];
                        }
                    }
                    h1_t[o] = a.max(0.0);
                }
            }
            let mut dw = vec![0.0f32; d];
            for o in 0..d {
                let mut a = c2.dw_b[o];
                for t in 0..k2 {
                    a += c2.dw_w[o * k2 + t] * h1[t * d + o];
                }
                dw[o] = a;
            }
            let mut y = h1[(k2 - 1) * d..k2 * d].to_vec();
            let vg = c2.lin_in.run(&dw, 1);
            let half = d / 2;
            let mut mid = vec![0.0f32; half];
            for j in 0..half {
                let g = vg[half + j];
                mid[j] = vg[j] * (g * sigmoid(g));
            }
            let res = c2.lin_out.run(&mid, 1);
            for o in 0..d {
                y[o] += c2.gate * res[o];
            }
            return y;
        }
        let mut y = vec![0.0f32; d];
        for o in 0..d {
            let g = o / 4;
            let mut a = 0.0f32;
            for i in 0..4 {
                for k in 0..c {
                    a += self.dec_conv[(o * 4 + i) * c + k] * rows[k * d + g * 4 + i];
                }
            }
            y[o] = a.max(0.0);
        }
        y
    }

    fn decoder_out(&self, ctx: &[u32], h: &[f32], lang: usize) -> Vec<f32> {
        let mut y = self.decoder_y(ctx);
        if let Some(l) = &self.lstm {
            let p = l.proj.run(h, 1);
            for (a, &b) in y.iter_mut().zip(&p) {
                *a += l.gate * b;
            }
        }
        if let Some(v) = self.lang_dec.get(lang) {
            add(&mut y, v);
        }
        self.joiner.dec.run(&y, 1)
    }

    fn advance(&self, dec: &mut Decoding, id: u32) {
        dec.ctx.push(id);
        if let Some(l) = &self.lstm {
            l.step(&self.dec_emb.row(id), &mut dec.h, &mut dec.c);
        }
        dec.out = self.decoder_out(&dec.ctx, &dec.h, dec.lang);
    }

    fn joint_rows_into(&self, ep: &[f32], i: usize, hyps: &[Hyp], h: &mut Vec<f32>) {
        let jd = self.joiner.enc.n();
        h.resize(hyps.len() * jd, 0.0);
        let e = &ep[i * jd..(i + 1) * jd];
        for (idx, hy) in hyps.iter().enumerate() {
            add_tanh_into(&mut h[idx * jd..(idx + 1) * jd], e, &hy.dec.out);
        }
    }

    pub fn head_on(&self, enc: &[f32], te: usize, lang: usize) -> (Vec<Token>, Option<f32>) {
        if te == 0 {
            return (Vec::new(), None);
        }
        let d = self
            .zap
            .as_ref()
            .map_or_else(|| self.stacks.iter().map(|s| s.dim).max().unwrap_or(0), |z| z.enc_dim);
        if d == 0 || enc.len() < te * d {
            return (Vec::new(), None);
        }
        let enc = &enc[..te * d];
        let mut dec = Decoding::new(self, lang);
        let toks = self.greedy(enc, te, lang, &mut dec);
        let p = self.head.as_ref().map(|h| {
            let n = te.min(HEAD_K);
            let mut last = vec![0.0f32; HEAD_K * d];
            last[(HEAD_K - n) * d..].copy_from_slice(&enc[(te - n) * d..te * d]);
            let ids: Vec<u32> = toks.iter().map(|t| t.id).filter(|&i| i != 12).collect();
            let mut ctx = vec![0u32; self.context];
            ctx.extend(&ids);
            let mut y = self.decoder_y(&ctx);
            if let Some(l) = &self.lstm {
                let (mut hs, mut cs) = (vec![0.0f32; l.hidden], vec![0.0f32; l.hidden]);
                for &i in [0].iter().chain(&ids) {
                    l.step(&self.dec_emb.row(i), &mut hs, &mut cs);
                }
                let p = l.proj.run(&hs, 1);
                for (a, &b) in y.iter_mut().zip(&p) {
                    *a += l.gate * b;
                }
            }
            h.prob(&last, n, &y)
        });
        (toks, p)
    }

    pub fn search(&self, enc: &[f32], te: usize, lang: usize, beam: usize) -> Vec<Token> {
        if te == 0 {
            return Vec::new();
        }
        if beam > 1 {
            if let Some(dur) = &self.dur {
                return self.beam_tdt(dur, enc, te, lang, beam);
            }
            return self.beam_rnnt(enc, te, lang, beam);
        }
        let mut dec = Decoding::new(self, lang);
        self.greedy(enc, te, lang, &mut dec)
    }

    fn greedy(&self, enc: &[f32], t: usize, lang: usize, dec: &mut Decoding) -> Vec<Token> {
        if let Some(dur) = &self.dur {
            return self.greedy_tdt(dur, enc, t, lang, dec);
        }
        let ep = self.joiner.enc.run(enc, t);
        let jd = self.joiner.enc.n();
        let (out, ids) = &self.joiner.out[lang];
        let mut toks = Vec::new();
        let mut h = vec![0.0f32; jd];
        for i in 0..t {
            for _ in 0..MAX_SYMBOLS {
                let e = &ep[i * jd..(i + 1) * jd];
                for ((v, &ev), &ov) in h.iter_mut().zip(e).zip(&dec.out) {
                    *v = tanh(ev + ov);
                }
                let logit = out.run(&h, 1);
                let (best, &m) = logit
                    .iter()
                    .enumerate()
                    .fold((0, &f32::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
                let id = ids[best];
                if id == 0 {
                    break;
                }
                let lse = log_sum_exp(&logit, m);
                toks.push(Token { id, frame: i as u32, logp: m - lse });
                self.advance(dec, id);
            }
        }
        toks
    }

    fn greedy_tdt(&self, dur: &Linear, enc: &[f32], t: usize, lang: usize, dec: &mut Decoding) -> Vec<Token> {
        let ep = self.joiner.enc.run(enc, t);
        let jd = self.joiner.enc.n();
        let (out, ids) = &self.joiner.out[lang];
        let mut toks = Vec::new();
        let mut h = vec![0.0f32; jd];
        let argmax = |v: &[f32], from: usize| {
            (from..v.len()).fold(from, |a, j| if v[j] > v[a] { j } else { a })
        };
        let mut i = dec.skip;
        while i < t {
            let e = &ep[i * jd..(i + 1) * jd];
            for ((v, &ev), &ov) in h.iter_mut().zip(e).zip(&dec.out) {
                *v = tanh(ev + ov);
            }
            let logit = out.run(&h, 1);
            let dl = dur.run(&h, 1);
            let best = argmax(&logit, 0);
            let id = ids[best];
            let mut d;
            if id == 0 {
                d = argmax(&dl, 1);
                dec.run = 0;
            } else {
                d = argmax(&dl, 0);
                let m = logit[best];
                let lse = log_sum_exp(&logit, m);
                toks.push(Token { id, frame: i as u32, logp: m - lse });
                self.advance(dec, id);
                dec.run = if d == 0 { dec.run + 1 } else { 0 };
                if dec.run >= TDT_MAX_SYM {
                    d = 1;
                    dec.run = 0;
                }
            }
            i += d;
        }
        dec.skip = i - t;
        toks
    }

    fn beam_rnnt(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<Token> {
        let ep = self.joiner.enc.run(enc, t);
        let (out, ids) = &self.joiner.out[lang];
        let mut hyps = vec![Hyp {
            dec: Decoding::new(self, lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        }];
        let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1);
        let mut hrows: Vec<f32> = Vec::new();
        let mut lg: Vec<f32> = Vec::new();
        let vn = out.n();
        for i in 0..t {
            cand.clear();
            let nh = hyps.len();
            self.joint_rows_into(&ep, i, &hyps, &mut hrows);
            lg.resize(nh * vn, 0.0);
            out.run_into(&hrows, nh, &mut lg);
            for (hi, hy) in hyps.iter().enumerate() {
                let logit = &lg[hi * vn..(hi + 1) * vn];
                let m = max_slice(logit);
                let lse = log_sum_exp(logit, m);
                let base = hy.logp - lse;
                let mut thresh_v = if cand.len() < beam {
                    f32::NEG_INFINITY
                } else {
                    cand[beam - 1].0 - base
                };
                for (k, &v) in logit.iter().enumerate() {
                    if v > thresh_v || cand.len() < beam {
                        let score = base + v;
                        if cand.len() < beam || score.total_cmp(&cand.last().unwrap().0).is_gt() {
                            let pos = cand
                                .iter()
                                .position(|c| score.total_cmp(&c.0).is_gt())
                                .unwrap_or(cand.len());
                            cand.insert(pos, (score, hi, k, v - lse));
                            if cand.len() > beam {
                                cand.pop();
                            }
                            if cand.len() == beam {
                                thresh_v = cand[beam - 1].0 - base;
                            }
                        }
                    }
                }
            }
            let mut next: Vec<Hyp> = Vec::with_capacity(cand.len());
            for &(score, hi, k, lp) in &cand {
                let id = ids[k];
                let mut hy = hyps[hi].clone();
                hy.logp = score;
                if id != 0 {
                    hy.toks.push(Token { id, frame: i as u32, logp: lp });
                    hy.pending = true;
                }
                if let Some(o) = next.iter_mut().find(|o| {
                    o.toks.len() == hy.toks.len()
                        && o.toks.iter().zip(&hy.toks).all(|(a, b)| a.id == b.id)
                }) {
                    let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                    o.logp = a + (1.0 + exp(b - a)).ln();
                } else {
                    next.push(hy);
                }
            }
            for hy in &mut next {
                if hy.pending {
                    let id = hy.toks.last().unwrap().id;
                    self.advance(&mut hy.dec, id);
                    hy.pending = false;
                }
            }
            hyps = next;
        }
        hyps.into_iter()
            .max_by(|a, b| a.logp.total_cmp(&b.logp))
            .map(|h| h.toks)
            .unwrap_or_default()
    }

    fn beam_tdt(&self, dur: &Linear, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<Token> {
        let ep = self.joiner.enc.run(enc, t);
        let (out, ids) = &self.joiner.out[lang];
        let lsm_into = |v: &[f32], dst: &mut Vec<f32>| {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = log_sum_exp(v, m);
            dst.clear();
            dst.extend(v.iter().map(|&x| x - lse));
        };
        let same = |a: &Hyp, b: &Hyp| {
            a.toks.len() == b.toks.len() && a.toks.iter().zip(&b.toks).all(|(x, y)| x.id == y.id)
        };
        let push = |list: &mut Vec<Hyp>, hy: Hyp| {
            if let Some(o) = list.iter_mut().find(|o| same(o, &hy)) {
                let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                o.logp = a + (1.0 + exp(b - a)).ln();
            } else {
                list.push(hy);
            }
        };
        let mut buckets: Vec<Vec<Hyp>> = (0..t).map(|_| Vec::new()).collect();
        let mut done: Vec<Hyp> = Vec::new();
        let mut ld = Vec::new();
        let mut hrows: Vec<f32> = Vec::new();
        let mut lgall: Vec<f32> = Vec::new();
        let mut ldall: Vec<f32> = Vec::new();
        let vn = out.n();
        let dn = dur.n();
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(beam + 1);
        let mut cand: Vec<(f32, usize, usize)> = Vec::with_capacity(beam + 1);
        buckets[0] = vec![Hyp {
            dec: Decoding::new(self, lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        }];
        for i in 0..t {
            let mut cur = std::mem::take(&mut buckets[i]);
            for _round in 0..=TDT_MAX_SYM {
                if cur.is_empty() {
                    break;
                }
                cur.sort_by(|a, b| b.logp.total_cmp(&a.logp));
                cur.truncate(beam);
                for hy in &mut cur {
                    if hy.pending {
                        let id = hy.toks.last().unwrap().id;
                        self.advance(&mut hy.dec, id);
                        hy.pending = false;
                    }
                }
                let mut stay: Vec<Hyp> = Vec::new();
                let nh = cur.len();
                self.joint_rows_into(&ep, i, &cur, &mut hrows);
                lgall.resize(nh * vn, 0.0);
                ldall.resize(nh * dn, 0.0);
                out.run_into(&hrows, nh, &mut lgall);
                dur.run_into(&hrows, nh, &mut ldall);
                for (hi, hy) in cur.iter().enumerate() {
                    let logit = &lgall[hi * vn..(hi + 1) * vn];
                    let m = max_slice(logit);
                    let lse = log_sum_exp(logit, m);
                    lsm_into(&ldall[hi * dn..(hi + 1) * dn], &mut ld);
                    let kk = beam.min(vn);
                    top.clear();
                    let mut thresh = f32::NEG_INFINITY;
                    for (idx, &val) in logit.iter().enumerate() {
                        if val > thresh || top.len() < kk {
                            let pos = top.iter().position(|&(v, _)| val > v).unwrap_or(top.len());
                            top.insert(pos, (val, idx));
                            if top.len() > kk {
                                top.pop();
                            }
                            if top.len() == kk {
                                thresh = top[kk - 1].0;
                            }
                        }
                    }
                    for entry in &mut top {
                        entry.0 -= lse;
                    }
                    cand.clear();
                    for &(val, k) in &top {
                        for (d, &l) in ld.iter().enumerate() {
                            if ids[k] == 0 && d == 0 {
                                continue;
                            }
                            let score = hy.logp + val + l;
                            if cand.len() < beam || score.total_cmp(&cand.last().unwrap().0).is_gt() {
                                let pos = cand
                                    .iter()
                                    .position(|c| score.total_cmp(&c.0).is_gt())
                                    .unwrap_or(cand.len());
                                cand.insert(pos, (score, k, d));
                                if cand.len() > beam {
                                    cand.pop();
                                }
                            }
                        }
                    }
                    for &(score, k, d) in &cand {
                        let id = ids[k];
                        let mut nh = hy.clone();
                        nh.logp = score;
                        if id != 0 {
                            nh.toks.push(Token { id, frame: i as u32, logp: logit[k] - lse });
                            nh.pending = true;
                        }
                        if d == 0 {
                            push(&mut stay, nh);
                        } else if i + d >= t {
                            push(&mut done, nh);
                        } else {
                            push(&mut buckets[i + d], nh);
                        }
                    }
                }
                cur = stay;
            }
            for mut hy in cur {
                if hy.pending {
                    let id = hy.toks.last().map(|x| x.id).unwrap_or(0);
                    self.advance(&mut hy.dec, id);
                    hy.pending = false;
                }
                if i + 1 >= t {
                    push(&mut done, hy);
                } else {
                    push(&mut buckets[i + 1], hy);
                }
            }
        }
        done.into_iter()
            .max_by(|a, b| a.logp.total_cmp(&b.logp))
            .map(|h| h.toks)
            .unwrap_or_default()
    }
}
