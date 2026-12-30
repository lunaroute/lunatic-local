//! Silero VAD v5 / v6 (16 kHz branch of `silero_vad.onnx`): speech probability per 512-sample chunk.

use super::kernels::{gemm, sigmoid, tanh, Packed};
use super::onnx::Graph;
use anyhow::{ensure, Result};

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;

struct Conv {
    w: Packed,
    b: Vec<f32>,
    stride: usize,
}

pub struct Vad {
    basis: Packed,
    convs: Vec<Conv>,
    w_ih: Packed,
    w_hh: Packed,
    b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
}

#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> Self {
        Self {
            h: vec![0.0; H],
            c: vec![0.0; H],
            ctx: vec![0.0; CTX],
        }
    }
}

impl Vad {
    pub fn from_onnx(b: &[u8]) -> Result<Self> {
        let g = Graph::parse(b)?;
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let wn = |name: &str, n: usize| -> Result<Vec<f32>> {
            let key = format!("{pfx}{name}");
            let v = g
                .tensor(&key)
                .map_err(|_| anyhow::anyhow!("silero_vad.onnx: missing '{key}' (Silero VAD v5/v6 expected)"))?
                .f32s();
            ensure!(v.len() == n, "silero_vad.onnx: weight '{key}' has {} values, expected {n}", v.len());
            Ok(v)
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let mut convs = Vec::with_capacity(4);
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)]
            .into_iter()
            .enumerate()
        {
            let wt = wn(&format!("encoder.{i}.reparam_conv.weight"), cout * cin * 3)?;
            let bias = wn(&format!("encoder.{i}.reparam_conv.bias"), cout)?;
            convs.push(Conv {
                w: Packed::from_rows(&wt, cout, cin * 3),
                b: bias,
                stride,
            });
        }
        let bi = wn("decoder.rnn.bias_ih", 4 * H)?;
        let bh = wn("decoder.rnn.bias_hh", 4 * H)?;
        Ok(Self {
            basis: Packed::from_rows(&basis, 258, 256),
            convs,
            w_ih: Packed::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Packed::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        debug_assert_eq!(x.len(), CHUNK);
        let n = CTX + CHUNK;
        let mut a = vec![0.0f32; n + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        let t = (a.len() - 256) / 128 + 1;
        let mut frames = vec![0.0f32; t * 256];
        for (i, f) in frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, t, &self.basis, None);
        let mut h: Vec<f32> = spec
            .chunks_exact(258)
            .flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt()))
            .collect();
        let (mut frames, mut ch) = (t, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col = im2col(&h, frames, ch, out_t, c.stride);
            h = gemm(&col, out_t, &c.w, Some(&c.b));
            for v in &mut h {
                *v = v.max(0.0);
            }
            frames = out_t;
            ch = c.w.n;
        }
        let gi = gemm(&h[..H], 1, &self.w_ih, Some(&self.b));
        let gh = gemm(&st.h, 1, &self.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st
            .h
            .iter()
            .zip(&self.out_w)
            .map(|(h, w)| h.max(0.0) * w)
            .sum::<f32>()
            + self.out_b;
        sigmoid(z)
    }
}

pub fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = vec![0.0f32; out_frames * ch * 3];
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, &v) in s.iter().enumerate() {
                row[i * 3 + j] = v;
            }
        }
    }
    col
}
