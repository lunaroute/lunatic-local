//! Caramel-2 audio vocoder on the CPU (F32): causal depthwise/pointwise convolutions, snake
//! activations and transposed-conv upsampling blocks, with carried left context and overlap
//! tails for streaming. Mirrors `caramel.py`'s `CaramelVocoder.decode`. Data layout is
//! `[frame][channel]`.

use crate::caramel::weights::CaramelWeights;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

/// Snake activation: `x + sin(a*x)^2 / (a + 1e-9)`, per channel.
pub fn snake(x: &[f32], a: &[f32]) -> Vec<f32> {
    x.iter().zip(a.iter().cycle()).map(|(&v, &av)| { let s = (av * v).sin(); v + s * s / (av + 1e-9) }).collect()
}

/// Transposed 1-D convolution (one channel in and out): `out[t] = sum_{l, k: stride*l + k = t} w[k] * x[l]`,
/// length `(L-1)*stride + K`, less `trim` trailing samples.
pub fn conv_transpose_1d(x: &[f32], stride: usize, w: &[f32], trim: usize) -> Vec<f32> {
    let mut out = vec![0.0; (x.len() - 1) * stride + w.len()];
    for (l, &v) in x.iter().enumerate() {
        for (k, &wk) in w.iter().enumerate() {
            out[l * stride + k] += wk * v;
        }
    }
    if trim > 0 {
        out.truncate(out.len() - trim);
    }
    out
}

/// Split a transposed-convolution output into its body and the overlap tail carried to the next chunk.
pub fn split_tail(out: Vec<f32>, trim: usize) -> (Vec<f32>, Vec<f32>) {
    let n = out.len();
    (out[..n - trim].to_vec(), out[n - trim..].to_vec())
}

struct Unit {
    a0: Vec<f32>,
    w1: Vec<f32>, // [C][7]
    b1: Vec<f32>,
    dil: usize,
    a2: Vec<f32>,
    w3: Vec<f32>, // [C][C]
    b3: Vec<f32>,
}

struct Block {
    sr_scale: Vec<f32>,
    sr_bias: Vec<f32>,
    up_a: Vec<f32>,
    up_w: Vec<f32>, // [C_out][K][C_in]
    up_b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    stride: usize,
    k: usize,
    trim: usize,
    units: Vec<Unit>,
}

pub struct VocoderWeights {
    in0_w: Vec<f32>, // [64][7]
    in0_b: Vec<f32>,
    in1_w: Vec<f32>, // [2048][64]
    in1_b: Vec<f32>,
    blocks: Vec<Block>,
    out_a: Vec<f32>,
    out_w: Vec<f32>, // [7][32]
    out_b: Vec<f32>,
    n_blocks: usize,
}

pub struct Vocoder {
    pub weights: VocoderWeights,
}

/// Carried left context per causal conv (`"in"`, `"(block,unit)"`, `"out"`) and overlap tails per block.
pub struct VocoderState {
    ctx: HashMap<String, Vec<f32>>,
    tails: Vec<Option<Vec<f32>>>,
}

impl VocoderState {
    pub fn new(w: &VocoderWeights) -> Self {
        Self { ctx: HashMap::new(), tails: vec![None; w.n_blocks] }
    }
}

fn tensor_f32(w: &CaramelWeights, name: &str, want: &[usize]) -> Result<Vec<f32>> {
    let t = w.vocoder_tensor(name)?;
    if t.shape != want {
        bail!("vocoder tensor {name}: shape {:?}, expected {want:?}", t.shape);
    }
    Ok(t.as_f32()?.to_vec())
}

/// Split `out` (frame-major, `frame_len` values per frame) into whole-frame ranges across threads.
fn par_frames<T: Send>(out: &mut [T], frame_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let frames = out.len() / frame_len;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let per = (frames + threads - 1) / threads;
    if per >= frames || threads == 1 {
        f(0, out);
        return;
    }
    std::thread::scope(|s| {
        let mut rest: &mut [T] = out;
        let mut start = 0usize;
        while !rest.is_empty() {
            let take = (per * frame_len).min(rest.len());
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let f = &f;
            s.spawn(move || f(start / frame_len, chunk));
            start += take;
        }
    });
}

impl Vocoder {
    pub fn load(w: &CaramelWeights) -> Result<Self> {
        let rates = w.cfg.vocoder_rates;
        let f = |name: &str, shape: &[usize]| tensor_f32(w, name, shape);
        const C_IN: [usize; 6] = [2048, 1024, 512, 256, 128, 64];
        const C_OUT: [usize; 6] = [1024, 512, 256, 128, 64, 32];
        const K: [usize; 6] = [16, 12, 10, 4, 4, 4];
        let mut blocks = Vec::new();
        for (bi, &stride) in rates.iter().enumerate() {
            let (c_in, c_out, k) = (C_IN[bi], C_OUT[bi], K[bi]);
            let pad = (stride + 1) / 2;
            let p = format!("b{bi}");
            let mut units = Vec::new();
            for (ri, &dil) in [1usize, 3, 9].iter().enumerate() {
                let q = format!("{p}.r{ri}");
                units.push(Unit {
                    a0: f(&format!("{q}.a0"), &[1, 1, c_out])?,
                    w1: f(&format!("{q}.w1"), &[c_out, 7, 1])?,
                    b1: f(&format!("{q}.b1"), &[c_out])?,
                    dil,
                    a2: f(&format!("{q}.a2"), &[1, 1, c_out])?,
                    w3: f(&format!("{q}.w3"), &[c_out, 1, c_out])?,
                    b3: f(&format!("{q}.b3"), &[c_out])?,
                });
            }
            blocks.push(Block {
                sr_scale: f(&format!("{p}.sr_scale"), &[1, 1, c_in])?,
                sr_bias: f(&format!("{p}.sr_bias"), &[1, 1, c_in])?,
                up_a: f(&format!("{p}.up_a"), &[1, 1, c_in])?,
                up_w: f(&format!("{p}.up_w"), &[c_out, k, c_in])?,
                up_b: f(&format!("{p}.up_b"), &[c_out])?,
                c_in,
                c_out,
                stride,
                k,
                trim: 2 * pad - stride % 2,
                units,
            });
        }
        let weights = VocoderWeights {
            in0_w: f("in0.w", &[64, 7, 1])?,
            in0_b: f("in0.b", &[64])?,
            in1_w: f("in1.w", &[2048, 1, 64])?,
            in1_b: f("in1.b", &[2048])?,
            blocks,
            out_a: f("out.a", &[1, 1, 32])?,
            out_w: f("out.w", &[1, 7, 32])?,
            out_b: f("out.b", &[1])?,
            n_blocks: rates.len(),
        };
        Ok(Self { weights })
    }

    /// Decode `[frames][64]` latents to 48 kHz samples. `state` carries left context and overlap
    /// tails between chunks (`None`: whole utterance, zero left context, no overlap-add).
    pub fn decode(&self, latents: &[f32], state: Option<&mut VocoderState>) -> Result<Vec<f32>> {
        Ok(self.decode_inner(latents, state)?[7].clone())
    }



    /// Test hook: per-stage buffers of one decode (`after in1`, each block output, the final samples).
    #[doc(hidden)]
    pub fn decode_trace(&self, latents: &[f32], state: Option<&mut VocoderState>) -> Vec<Vec<f32>> {
        self.decode_inner(latents, state).unwrap().to_vec()
    }

    fn decode_inner(&self, latents: &[f32], mut state: Option<&mut VocoderState>) -> Result<[Vec<f32>; 8]> {
        if latents.is_empty() || latents.len() % 64 != 0 {
            bail!("latents must be a non-empty [frames][64] array");
        }
        let w = &self.weights;
        let x0 = self.depthwise(latents, 64, &w.in0_w, &w.in0_b, 6, 1, "in", state.as_deref_mut());
        let mut x = self.pointwise(&x0, 64, 2048, &w.in1_w, &w.in1_b);
        let mut trace = Vec::new();
        trace.push(x.clone());
        for (bi, b) in w.blocks.iter().enumerate() {
            let act: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let c = i % b.c_in;
                    let v = v * b.sr_scale[c] + b.sr_bias[c];
                    let s = (b.up_a[c] * v).sin();
                    v + s * s / (b.up_a[c] + 1e-9)
                })
                .collect();
            // The transposed convolution overruns by `trim` frames; those overlap the next chunk.
            let mut up = self.transposed(&act, b);
            let split = up.len() - b.trim * b.c_out;
            let tail = up[split..].to_vec();
            up.truncate(split);
            if let Some(s) = state.as_deref_mut() {
                if let Some(prev) = s.tails[bi].take() {
                    for (o, p) in up.iter_mut().zip(prev) {
                        *o += p;
                    }
                }
                s.tails[bi] = Some(tail);
            }
            // + up_b, then the residual units.
            for (i, v) in up.iter_mut().enumerate() {
                *v += b.up_b[i % b.c_out];
            }
            let mut acc = up;
            for (ui, u) in b.units.iter().enumerate() {
                let y0 = snake(&acc, &u.a0);
                let key = format!("({bi},{ui})");
                let y1 = self.depthwise(&y0, b.c_out, &u.w1, &u.b1, 6 * u.dil, u.dil, &key, state.as_deref_mut());
                let y2 = snake(&y1, &u.a2);
                let y3 = self.pointwise(&y2, b.c_out, b.c_out, &u.w3, &u.b3);
                for (a, v) in acc.iter_mut().zip(y3) {
                    *a += v;
                }
            }
            x = acc;
            trace.push(x.clone());
        }
        let pre = snake(&x, &w.out_a);
        let y = self.out_conv(&pre, "out", state.as_deref_mut());
        let y: Vec<f32> = y.into_iter().map(|v| v.tanh()).collect();
        let mut arr: [Vec<f32>; 8] = Default::default();
        for (i, t) in trace.into_iter().enumerate() { arr[i] = t; }
        arr[7] = y;
        Ok(arr)
    }

    /// Causal depthwise conv, k=7, dilation `dil`, left context `6*dil` frames under `key`.
    fn depthwise(&self, x: &[f32], c: usize, w: &[f32], bias: &[f32], pad: usize, dil: usize, key: &str, mut state: Option<&mut VocoderState>) -> Vec<f32> {
        let frames = x.len() / c;
        // Previous chunk's tail frames are the left context; a first chunk gets zero padding instead.
        let mut buf = Vec::with_capacity((pad + frames) * c);
        match state.as_deref_mut().and_then(|s| s.ctx.remove(key)) {
            Some(prev) if prev.len() == pad * c => buf.extend_from_slice(&prev),
            _ => buf.resize(pad * c, 0.0),
        }
        buf.extend_from_slice(x);
        // Left context for the next chunk: the last `pad` frames of [context | chunk].
        let keep = buf[buf.len() - pad * c..].to_vec();
        if let Some(s) = state {
            s.ctx.insert(key.to_string(), keep);
        }
        let mut out = vec![0.0; frames * c];
        par_frames(&mut out, c, |t0, rows| {
            for (t, chunk) in rows.chunks_exact_mut(c).enumerate() {
                let t = t0 + t;
                for ch in 0..c {
                    let mut acc = bias[ch];
                    for j in 0..7 {
                        acc += w[ch * 7 + j] * buf[(t + j * dil) * c + ch];
                    }
                    chunk[ch] = acc;
                }
            }
        });
        out
    }

    fn pointwise(&self, x: &[f32], c_in: usize, c_out: usize, w: &[f32], bias: &[f32]) -> Vec<f32> {
        let frames = x.len() / c_in;
        let mut out = vec![0.0; frames * c_out];
        par_frames(&mut out, c_out, |t0, rows| {
            for (t, chunk) in rows.chunks_exact_mut(c_out).enumerate() {
                let xr = &x[(t0 + t) * c_in..(t0 + t + 1) * c_in];
                for (o, ov) in chunk.iter_mut().enumerate() {
                    let wr = &w[o * c_in..(o + 1) * c_in];
                    let mut acc = bias[o];
                    for (i, &xv) in xr.iter().enumerate() {
                        acc += xv * wr[i];
                    }
                    *ov = acc;
                }
            }
        });
        out
    }

    /// Transposed convolution: `out[t][o] = sum_{k ≡ t (mod stride)} sum_i up_w[o][k][i] * x[(t-k)/stride][i]`.
    fn transposed(&self, x: &[f32], b: &Block) -> Vec<f32> {
        let frames = x.len() / b.c_in;
        let out_frames = frames * b.stride + b.trim; // == (frames-1)*stride + K - trim
        let mut out = vec![0.0; out_frames * b.c_out];
        par_frames(&mut out, b.c_out, |t0, rows| {
            for (t, chunk) in rows.chunks_exact_mut(b.c_out).enumerate() {
                let t = t0 + t;
                for o in 0..b.c_out {
                    let mut acc = 0.0;
                    for k in 0..b.k {
                        if t < k || (t - k) % b.stride != 0 {
                            continue;
                        }
                        let l = (t - k) / b.stride;
                        if l >= frames {
                            continue;
                        }
                        let wr = &b.up_w[(o * b.k + k) * b.c_in..(o * b.k + k + 1) * b.c_in];
                        let xr = &x[l * b.c_in..(l + 1) * b.c_in];
                        let mut s = 0.0;
                        for (i, &xv) in xr.iter().enumerate() {
                            s += xv * wr[i];
                        }
                        acc += s;
                    }
                    chunk[o] = acc;
                }
            }
        });
        out
    }

    /// `out.w = [1][7][32]`: one output channel, k=7 over 32 inputs, pad 6.
    fn out_conv(&self, x: &[f32], key: &str, mut state: Option<&mut VocoderState>) -> Vec<f32> {
        let c = 32;
        let frames = x.len() / c;
        let mut buf = Vec::with_capacity((6 + frames) * c);
        match state.as_deref_mut().and_then(|s| s.ctx.remove(key)) {
            Some(prev) if prev.len() == 6 * c => buf.extend_from_slice(&prev),
            _ => buf.resize(6 * c, 0.0),
        }
        buf.extend_from_slice(x);
        let keep = buf[buf.len() - 6 * c..].to_vec();
        if let Some(s) = state {
            s.ctx.insert(key.to_string(), keep);
        }
        let w = &self.weights.out_w;
        (0..frames)
            .map(|t| {
                let mut acc = self.weights.out_b[0];
                for j in 0..7 {
                    for i in 0..c {
                        acc += w[j * c + i] * buf[(t + j) * c + i];
                    }
                }
                acc
            })
            .collect()
    }
}
