//! Native spoken language identification (`tinylid.bin`) for TinyASR.
//! 4-layer Whisper-tiny encoder + attention pooling + linear head over 78 languages + `other`,
//! with Silero VAD speech slicing so music/silence are ignored.

use super::kernels::{
    gelu_inplace, gemm, gemm_attn_qk, gemm_attn_wv, layer_norm_inplace, ln, softmax_inplace,
    Linear, Packed, Quant, Weight,
};
use super::par;
use super::vad::{im2col, Vad, VadState, CHUNK as VAD_CHUNK};
use anyhow::{bail, Result};
use std::f64::consts::PI;

pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
/// Ceiling for the spoken-LID audio: 10 s of VAD speech (upstream caps at 30 s). Checked on the 28
/// FLEURS clips + 3x concatenations (`lid_cap_tests::lid_top1_full_vs_10s_prefix`): 55/56 top-1
/// matches between 10 s and 30 s, the one difference being a clip whose full-context answer was
/// random (`ro 0.16` vs the correct `de 0.19`). `lid` costs ~2.4 ms per second of speech, so this
/// caps auto-LID at ~30 ms instead of ~75-85 ms on long clips.
const MAX_SAMPLES: usize = 10 * SAMPLE_RATE as usize;
/// Positional table length: upstream's 30 s maximum (kept even though `MAX_SAMPLES` caps the input
/// at 10 s, so `predict_fast_capped(.., 30 s)` compares correctly).
const MAX_POS: usize = 30 * SAMPLE_RATE as usize / HOP / 2;

const VAD_ON: f32 = 0.5;
const VAD_OFF: f32 = 0.35;
const VAD_MIN_SPEECH: usize = SAMPLE_RATE as usize / 4;
const VAD_MIN_SILENCE: usize = SAMPLE_RATE as usize / 10;
const VAD_PAD: usize = SAMPLE_RATE as usize / 5;

struct Layer {
    ln1: (Vec<f32>, Vec<f32>),
    qkv: Linear,
    o: Linear,
    ln2: (Vec<f32>, Vec<f32>),
    fc1: Linear,
    fc2: Linear,
}

pub struct LidModel {
    n_mels: usize,
    d: usize,
    heads: usize,
    langs: Vec<String>,
    sisters: Vec<Vec<usize>>,
    mel_filters: Packed,
    fft: Fft400,
    pos: Vec<f32>,
    conv1: Linear,
    conv2: Linear,
    layers: Vec<Layer>,
    ln_out: (Vec<f32>, Vec<f32>),
    pool: Vec<f32>,
    pool_b: Vec<f32>,
    norm: (Vec<f32>, Vec<f32>),
    head: Linear,
    vad: Option<Vad>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| anyhow::anyhow!("tinylid: model file truncated"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4).ok_or_else(|| anyhow::anyhow!("tinylid: overflow"))?)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn mat(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let kind = self.u8()?;
        if self.u32()? != rows || self.u32()? != cols {
            bail!("tinylid: unexpected tensor shape");
        }
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("tinylid: tensor too large"))?;
        match kind {
            0 => self.f32s(n),
            1 => {
                let group = self.u32()?;
                if group == 0 || n % group != 0 || n % 2 != 0 {
                    bail!("tinylid: bad quantization group");
                }
                let scales: Vec<f32> = self
                    .take(n / group * 2)?
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                let packed = self.take(n / 2)?;
                Ok((0..n)
                    .map(|i| (((packed[i / 2] >> (4 * (i % 2))) & 15) as f32 - 8.0) * scales[i / group])
                    .collect())
            }
            _ => bail!("tinylid: unknown tensor kind {kind}"),
        }
    }

    fn weight(&mut self, rows: usize, cols: usize) -> Result<Weight> {
        let kind = self.u8()?;
        if self.u32()? != rows || self.u32()? != cols {
            bail!("tinylid: unexpected tensor shape");
        }
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("tinylid: tensor too large"))?;
        match kind {
            0 => Ok(Weight::F32(Packed::from_rows(&self.f32s(n)?, rows, cols))),
            1 => {
                let group = self.u32()?;
                if group == 0 || n % group != 0 || n % 2 != 0 {
                    bail!("tinylid: bad quantization group");
                }
                let scales: Vec<f32> = self
                    .take(n / group * 2)?
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                let packed = self.take(n / 2)?;
                if cols % group == 0 {
                    Ok(Weight::Int(Quant::from_ints(rows, cols, 4, group, cols, packed, &scales)))
                } else {
                    let data: Vec<f32> = (0..n)
                        .map(|i| {
                            (((packed[i / 2] >> (4 * (i % 2))) & 15) as f32 - 8.0) * scales[i / group]
                        })
                        .collect();
                    Ok(Weight::F32(Packed::from_rows(&data, rows, cols)))
                }
            }
            _ => bail!("tinylid: unknown tensor kind {kind}"),
        }
    }

    fn linear(&mut self, rows: usize, cols: usize, bias: bool) -> Result<Linear> {
        let w = self.weight(rows, cols)?;
        let b = if bias { Some(self.vec(rows)?) } else { None };
        Ok(Linear { w, b })
    }

    fn linear_qkv(&mut self, d: usize, q_scale: f32) -> Result<Linear> {
        let mut q = self.mat(d, d)?;
        let q_b = self.vec(d)?;
        let k = self.mat(d, d)?;
        let v = self.mat(d, d)?;
        let v_b = self.vec(d)?;
        for x in &mut q {
            *x *= q_scale;
        }
        let mut data = Vec::with_capacity(3 * d * d);
        data.extend_from_slice(&q);
        data.extend_from_slice(&k);
        data.extend_from_slice(&v);
        let mut bias = vec![0.0f32; 3 * d];
        for i in 0..d {
            bias[i] = q_b[i] * q_scale;
        }
        bias[2 * d..].copy_from_slice(&v_b);
        Ok(Linear {
            w: Weight::F32(Packed::from_rows(&data, 3 * d, d)),
            b: Some(bias),
        })
    }

    fn vec(&mut self, n: usize) -> Result<Vec<f32>> {
        self.mat(n, 1)
    }
}

impl LidModel {
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let mut r = Reader { buf, pos: 0 };
        if r.take(4)? != b"TLID" || r.u32()? != 1 {
            bail!("not a tinylid v1 model file");
        }
        let (n_mels, d, heads, n_layers, n_langs) =
            (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        if heads == 0
            || d % heads != 0
            || d % 2 != 0
            || n_layers > 64
            || !(1..=1024).contains(&n_mels)
            || d > 8192
            || n_langs > 4096
        {
            bail!("tinylid: bad model header");
        }
        let ffn = (0..n_layers).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
        if ffn.iter().any(|&f| f > 65536) {
            bail!("tinylid: bad FFN header");
        }
        let mut langs = Vec::with_capacity(n_langs);
        let mut sister_names = Vec::with_capacity(n_langs);
        for _ in 0..n_langs {
            let len = r.u8()? as usize;
            let raw = String::from_utf8(r.take(len)?.to_vec())
                .map_err(|_| anyhow::anyhow!("tinylid: bad language code"))?;
            let (code, rest) = raw.split_once('\0').unwrap_or((&raw, ""));
            langs.push(String::from(renamed(code)));
            sister_names.push(
                rest.split(',')
                    .filter(|c| !c.is_empty())
                    .map(|c| String::from(renamed(c)))
                    .collect::<Vec<_>>(),
            );
        }
        let sisters = resolve_sisters(&langs, &sister_names);
        let mel_filters = Packed::from_rows(&r.f32s(n_mels * N_BINS)?, n_mels, N_BINS);
        let conv1 = r.linear(d, n_mels * 3, true)?;
        let conv2 = r.linear(d, d * 3, true)?;
        let q_scale = 1.0 / ((d / heads) as f32).sqrt();
        let mut layers = Vec::with_capacity(n_layers);
        for &f in &ffn {
            layers.push(Layer {
                ln1: (r.vec(d)?, r.vec(d)?),
                qkv: r.linear_qkv(d, q_scale)?,
                o: r.linear(d, d, true)?,
                ln2: (r.vec(d)?, r.vec(d)?),
                fc1: r.linear(f, d, true)?,
                fc2: r.linear(d, f, true)?,
            });
        }
        let ln_out = (r.vec(d)?, r.vec(d)?);
        let pool = r.mat(1, d)?;
        let pool_b = r.vec(1)?;
        let norm = (r.vec(d)?, r.vec(d)?);
        let head = r.linear(n_langs, d, true)?;
        if r.pos != buf.len() {
            bail!("tinylid: trailing bytes in model file");
        }
        Ok(Self {
            n_mels,
            d,
            heads,
            langs,
            sisters,
            mel_filters,
            fft: Fft400::new(),
            pos: sinusoids(MAX_POS, d),
            conv1,
            conv2,
            layers,
            ln_out,
            pool,
            pool_b,
            norm,
            head,
            vad: None,
        })
    }

    pub fn set_vad(&mut self, silero_onnx: &[u8]) -> Result<()> {
        self.vad = Some(Vad::from_onnx(silero_onnx)?);
        Ok(())
    }

    pub fn speech_from_probs(&self, audio: &[f32], probs: &[f32]) -> Vec<f32> {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let (mut start, mut quiet) = (None::<usize>, None::<usize>);
        let mut end = 0;
        for (idx, &p) in probs.iter().enumerate() {
            let at = idx * VAD_CHUNK;
            end = at + VAD_CHUNK;
            match start {
                None if p > VAD_ON => {
                    start = Some(at);
                    quiet = None;
                }
                None => {}
                Some(_) if p > VAD_OFF => quiet = None,
                Some(s) => {
                    let q = *quiet.get_or_insert(at);
                    if at + VAD_CHUNK - q >= VAD_MIN_SILENCE {
                        if q - s >= VAD_MIN_SPEECH {
                            ranges.push((s, q));
                        }
                        start = None;
                        quiet = None;
                    }
                }
            }
        }
        if let Some(s) = start {
            let e = quiet.unwrap_or(end);
            if e - s >= VAD_MIN_SPEECH {
                ranges.push((s, e));
            }
        }
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (s, e) in ranges {
            let (s, e) = (s.saturating_sub(VAD_PAD), (e + VAD_PAD).min(audio.len()));
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        let mut out = Vec::with_capacity(merged.iter().map(|(s, e)| e - s).sum());
        for (s, e) in merged {
            out.extend_from_slice(&audio[s..e]);
        }
        out
    }

    pub fn speech(&self, audio: &[f32]) -> Option<Vec<f32>> {
        let vad = self.vad.as_ref()?;
        let mut st = VadState::new();
        let n_chunks = audio.len() / VAD_CHUNK;
        let mut probs = Vec::with_capacity(n_chunks);
        for idx in 0..n_chunks {
            let at = idx * VAD_CHUNK;
            probs.push(vad.chunk(&mut st, &audio[at..at + VAD_CHUNK]));
        }
        Some(self.speech_from_probs(audio, &probs))
    }

    /// Detect using precomputed per-512-sample Silero VAD probabilities (avoids running VAD twice).
    pub fn detect_with_vad_probs(
        &self,
        audio: &[f32],
        vad_probs: &[f32],
        candidates: &[&str],
    ) -> Option<(String, f32)> {
        let speech = self.speech_from_probs(audio, vad_probs);
        if speech.is_empty() {
            return None;
        }
        let probs = self.predict_fast(&speech);
        pick(&self.langs, &self.sisters, &probs, candidates)
    }

    /// Detect the spoken language among `candidates` (returns `None` on silence or if no candidate is known).
    pub fn detect(&self, audio: &[f32], candidates: &[&str]) -> Option<(String, f32)> {
        let speech = self.speech(audio);
        let x = speech.as_deref().unwrap_or(audio);
        if x.is_empty() {
            return None;
        }
        let probs = self.predict_fast(x);
        pick(&self.langs, &self.sisters, &probs, candidates)
    }

    fn predict_fast(&self, audio: &[f32]) -> Vec<f32> {
        self.predict_fast_capped(audio, MAX_SAMPLES)
    }

    fn predict_fast_capped(&self, audio: &[f32], max_samples: usize) -> Vec<f32> {
        let n = audio.len().min(max_samples);
        let padded = n.div_ceil(2 * HOP).max(1) * 2 * HOP;
        let mut x = vec![0.0f32; padded];
        x[..n].copy_from_slice(&audio[..n]);
        let mel = self.log_mel(&x);
        let valid = (n / (2 * HOP)).clamp(1, padded / (2 * HOP));
        self.classify(&mel, padded / HOP, valid)
    }

    fn log_mel(&self, audio: &[f32]) -> Vec<f32> {
        let frames = audio.len() / HOP;
        let last = audio.len() as isize - 1;
        let mut power = vec![0.0f32; frames * N_BINS];
        par::par_chunks_mut(&mut power, 64 * N_BINS, frames * 8_000, |blk, out| {
            let t0 = blk * 64;
            let mut win = [0.0f32; N_FFT];
            for (j, prow) in out.chunks_exact_mut(N_BINS).enumerate() {
                let t = t0 + j;
                let start = (t * HOP) as isize - (N_FFT / 2) as isize;
                if start >= 0 && (start as usize + N_FFT) <= audio.len() {
                    let s0 = start as usize;
                    win.copy_from_slice(&audio[s0..s0 + N_FFT]);
                } else {
                    for (k, v) in win.iter_mut().enumerate() {
                        let mut i = start + k as isize;
                        if i < 0 {
                            i = -i;
                        }
                        if i > last {
                            i = 2 * last - i;
                        }
                        *v = audio[i.clamp(0, last) as usize];
                    }
                }
                self.fft.power(&win, prow);
            }
        });
        let mut mel = gemm(&power, frames, &self.mel_filters, None);
        let mut max = f32::MIN;
        let log10_e = std::f32::consts::LOG10_E;
        for v in &mut mel {
            *v = ln(v.max(1e-10)) * log10_e;
            if *v > max {
                max = *v;
            }
        }
        for v in &mut mel {
            *v = (v.max(max - 8.0) + 4.0) / 4.0;
        }
        mel
    }

    fn classify(&self, mel: &[f32], frames: usize, valid: usize) -> Vec<f32> {
        let d = self.d;
        let col = im2col(mel, frames, self.n_mels, frames, 1);
        let mut h = self.conv1.run(&col, frames);
        gelu_inplace(&mut h);
        let t = frames / 2;
        let col = im2col(&h, frames, d, t, 2);
        let mut x = self.conv2.run(&col, t);
        gelu_inplace(&mut x);
        for (v, p) in x.iter_mut().zip(&self.pos) {
            *v += p;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let rows = if i + 1 == self.layers.len() { valid } else { t };
            x = self.layer(&x, t, rows, layer);
        }
        layer_norm_inplace(&mut x, &self.ln_out.0, &self.ln_out.1, 1e-5);
        let mut score: Vec<f32> = x
            .chunks_exact(d)
            .take(valid)
            .map(|r| r.iter().zip(&self.pool).map(|(a, b)| a * b).sum::<f32>() + self.pool_b[0])
            .collect();
        softmax_inplace(&mut score);
        let mut pooled = vec![0.0f32; d];
        for (r, &w) in x.chunks_exact(d).zip(&score) {
            for (p, &v) in pooled.iter_mut().zip(r) {
                *p += w * v;
            }
        }
        layer_norm_inplace(&mut pooled, &self.norm.0, &self.norm.1, 1e-5);
        let mut probs = self.head.run(&pooled, 1);
        softmax_inplace(&mut probs);
        probs
    }

    fn layer(&self, x: &[f32], t: usize, rows: usize, l: &Layer) -> Vec<f32> {
        let (d, heads) = (self.d, self.heads);
        let dh = d / heads;
        let mut h = x.to_vec();
        layer_norm_inplace(&mut h, &l.ln1.0, &l.ln1.1, 1e-5);
        let qkv = l.qkv.run(&h, t);
        let mut head_outs = vec![0.0f32; heads * rows * dh];
        par::par_chunks_mut(&mut head_outs, rows * dh, 2 * rows * t * dh * heads, |hd, out_h| {
            let col0 = hd * dh;
            let mut att = vec![0.0f32; rows * t];
            gemm_attn_qk(&qkv, 3 * d, col0, &qkv, 3 * d, d + col0, rows, t, dh, &mut att);
            for row in att.chunks_exact_mut(t) {
                softmax_inplace(row);
            }
            gemm_attn_wv(&att, &qkv, 3 * d, 2 * d + col0, rows, t, dh, out_h, dh, 0);
        });
        let mut ctx = vec![0.0f32; rows * d];
        for hd in 0..heads {
            let col0 = hd * dh;
            let out_h = &head_outs[hd * rows * dh..(hd + 1) * rows * dh];
            for i in 0..rows {
                ctx[i * d + col0..i * d + col0 + dh]
                    .copy_from_slice(&out_h[i * dh..(i + 1) * dh]);
            }
        }
        let mut out_x = x[..rows * d].to_vec();
        let o = l.o.run(&ctx, rows);
        for (a, b) in out_x.iter_mut().zip(&o) {
            *a += b;
        }
        let mut h2 = out_x.clone();
        layer_norm_inplace(&mut h2, &l.ln2.0, &l.ln2.1, 1e-5);
        let mut f = l.fc1.run(&h2, rows);
        gelu_inplace(&mut f);
        let o2 = l.fc2.run(&f, rows);
        for (a, b) in out_x.iter_mut().zip(&o2) {
            *a += b;
        }
        out_x
    }
}

struct Fft400 {
    hann: [f32; N_FFT],
    tw16: [(f32, f32); 8],
    tw25: [(f32, f32); 25],
    tw400: [(f32, f32); N_FFT],
}

impl Fft400 {
    fn new() -> Self {
        let mut hann = [0.0f32; N_FFT];
        for (n, v) in hann.iter_mut().enumerate() {
            *v = (0.5 - 0.5 * (2.0 * PI * n as f64 / N_FFT as f64).cos()) as f32;
        }
        let mut tw16 = [(0.0f32, 0.0f32); 8];
        for (k, v) in tw16.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / 16.0;
            *v = (a.cos() as f32, a.sin() as f32);
        }
        let mut tw25 = [(0.0f32, 0.0f32); 25];
        for (k, v) in tw25.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / 25.0;
            *v = (a.cos() as f32, a.sin() as f32);
        }
        let mut tw400 = [(0.0f32, 0.0f32); N_FFT];
        for (k, v) in tw400.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / N_FFT as f64;
            *v = (a.cos() as f32, a.sin() as f32);
        }
        Self { hann, tw16, tw25, tw400 }
    }

    #[inline(always)]
    fn fft5(r: &mut [f32; 5], i: &mut [f32; 5]) {
        const C1: f32 = 0.309_017;
        const S1: f32 = 0.951_056_5;
        const C2: f32 = -0.809_017;
        const S2: f32 = 0.587_785_24;
        let (t1r, t1i) = (r[1] + r[4], i[1] + i[4]);
        let (t2r, t2i) = (r[2] + r[3], i[2] + i[3]);
        let (t3r, t3i) = (r[1] - r[4], i[1] - i[4]);
        let (t4r, t4i) = (r[2] - r[3], i[2] - i[3]);
        let (r0, i0) = (r[0], i[0]);
        r[0] = r0 + t1r + t2r;
        i[0] = i0 + t1i + t2i;
        let (m1r, m1i) = (r0 + C1 * t1r + C2 * t2r, i0 + C1 * t1i + C2 * t2i);
        let (m2r, m2i) = (r0 + C2 * t1r + C1 * t2r, i0 + C2 * t1i + C1 * t2i);
        let (s1r, s1i) = (S1 * t3i + S2 * t4i, -(S1 * t3r + S2 * t4r));
        let (s2r, s2i) = (S2 * t3i - S1 * t4i, -(S2 * t3r - S1 * t4r));
        r[1] = m1r + s1r;
        i[1] = m1i + s1i;
        r[4] = m1r - s1r;
        i[4] = m1i - s1i;
        r[2] = m2r + s2r;
        i[2] = m2i + s2i;
        r[3] = m2r - s2r;
        i[3] = m2i - s2i;
    }

    fn power(&self, x: &[f32; N_FFT], out: &mut [f32]) {
        const BITREV16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        let mut gr = [[0.0f32; 25]; 16];
        let mut gi = [[0.0f32; 25]; 16];
        for n2 in 0..25 {
            let mut rr = [0.0f32; 16];
            let mut ii = [0.0f32; 16];
            for n1 in 0..16 {
                let idx = 25 * n1 + n2;
                rr[BITREV16[n1]] = x[idx] * self.hann[idx];
            }
            for s in (0..16).step_by(2) {
                let (a, b) = (rr[s], rr[s + 1]);
                rr[s] = a + b;
                rr[s + 1] = a - b;
            }
            let mut len = 4;
            while len <= 16 {
                let half = len / 2;
                let step = 16 / len;
                for s in (0..16).step_by(len) {
                    for k in 0..half {
                        let (c, d) = self.tw16[k * step];
                        let (a, b) = (s + k, s + k + half);
                        let (xr, xi) = (rr[b] * c - ii[b] * d, rr[b] * d + ii[b] * c);
                        rr[b] = rr[a] - xr;
                        ii[b] = ii[a] - xi;
                        rr[a] += xr;
                        ii[a] += xi;
                    }
                }
                len <<= 1;
            }
            for k1 in 0..16 {
                let (c, d) = self.tw400[(k1 * n2) % N_FFT];
                gr[k1][n2] = rr[k1] * c - ii[k1] * d;
                gi[k1][n2] = rr[k1] * d + ii[k1] * c;
            }
        }
        for k1 in 0..16 {
            let (ar, ai) = (&gr[k1], &gi[k1]);
            let mut tr = [[0.0f32; 5]; 5];
            let mut ti = [[0.0f32; 5]; 5];
            for m2 in 0..5 {
                let mut r = [ar[m2], ar[5 + m2], ar[10 + m2], ar[15 + m2], ar[20 + m2]];
                let mut i = [ai[m2], ai[5 + m2], ai[10 + m2], ai[15 + m2], ai[20 + m2]];
                Self::fft5(&mut r, &mut i);
                for q1 in 0..5 {
                    let (c, d) = self.tw25[(q1 * m2) % 25];
                    tr[q1][m2] = r[q1] * c - i[q1] * d;
                    ti[q1][m2] = r[q1] * d + i[q1] * c;
                }
            }
            for q1 in 0..5 {
                Self::fft5(&mut tr[q1], &mut ti[q1]);
                for q2 in 0..5 {
                    let k2 = 5 * q2 + q1;
                    let k = 16 * k2 + k1;
                    if k < N_BINS {
                        out[k] = tr[q1][q2] * tr[q1][q2] + ti[q1][q2] * ti[q1][q2];
                    }
                }
            }
        }
    }
}

fn sinusoids(len: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let inc = 10000f64.ln() / (half - 1) as f64;
    let mut p = vec![0.0f32; len * d];
    for t in 0..len {
        for i in 0..half {
            let a = t as f64 * (-inc * i as f64).exp();
            p[t * d + i] = a.sin() as f32;
            p[t * d + half + i] = a.cos() as f32;
        }
    }
    p
}

const DEFAULT_GROUPS: &[&[&str]] = &[
    &["uk", "ru", "be"],
    &["id", "ms"],
    &["bs", "hr", "sr"],
    &["cs", "sk"],
    &["da", "no", "nb", "nn"],
    &["hi", "ur", "mr"],
    &["bg", "mk"],
    &["zh", "yue"],
    &["th", "lo"],
];

fn resolve_sisters(langs: &[String], names: &[Vec<String>]) -> Vec<Vec<usize>> {
    let index = |c: &str| langs.iter().position(|l| l.eq_ignore_ascii_case(c));
    if names.iter().any(|n| !n.is_empty()) {
        return names
            .iter()
            .enumerate()
            .map(|(i, n)| n.iter().filter_map(|c| index(c)).filter(|&j| j != i).collect())
            .collect();
    }
    let mut out = vec![Vec::new(); langs.len()];
    for g in DEFAULT_GROUPS {
        let members: Vec<usize> = g.iter().filter_map(|c| index(c)).collect();
        for &i in &members {
            out[i].extend(members.iter().copied().filter(|&j| j != i));
        }
    }
    out
}

fn base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

fn renamed(code: &str) -> &str {
    match code {
        "ckb" => "ku-Sorani",
        "kmr" => "ku-Kurmanji",
        c => c,
    }
}

fn allows(allowed: &str, lang: &str) -> bool {
    allowed.eq_ignore_ascii_case(lang)
        || base(allowed).eq_ignore_ascii_case(lang)
        || (base(allowed).len() == allowed.len() && allowed.eq_ignore_ascii_case(base(lang)))
}

fn restrict_probs(langs: &[String], sisters: &[Vec<usize>], probs: &[f32], allowed: &[&str]) -> Vec<f32> {
    let n = probs.len().min(langs.len());
    let ok: Vec<bool> = (0..n)
        .map(|i| allowed.iter().any(|a| allows(a, &langs[i])))
        .collect();
    if !ok.iter().any(|&b| b) {
        return probs.to_vec();
    }
    let other = langs.iter().position(|l| l == "other").filter(|&o| o < n);
    let mut out = vec![0.0f32; probs.len()];
    for i in 0..n {
        if ok[i] || Some(i) == other {
            out[i] += probs[i];
            continue;
        }
        let best = sisters
            .get(i)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&j| j < n && ok[j])
            .max_by(|&a, &b| probs[a].total_cmp(&probs[b]));
        if let Some(j) = best.or(other) {
            out[j] += probs[i];
        }
    }
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for v in &mut out {
            *v /= sum;
        }
    }
    out
}

fn pick(langs: &[String], sisters: &[Vec<usize>], probs: &[f32], candidates: &[&str]) -> Option<(String, f32)> {
    let probs = restrict_probs(langs, sisters, probs, candidates);
    let listed = |l: &str| candidates.iter().copied().find(|c| allows(c, l));
    let best = (0..probs.len().min(langs.len()))
        .filter(|&i| {
            if candidates.is_empty() {
                langs[i] != "other" && langs[i] != "nospeech"
            } else {
                listed(&langs[i]).is_some()
            }
        })
        .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))?;
    let lang = langs[best].as_str();
    let code = listed(lang).filter(|c| c.len() >= lang.len()).unwrap_or(lang);
    Some((code.into(), probs[best]))
}

#[cfg(test)]
mod lid_cap_tests {
    use super::*;
    use std::path::Path;

    /// Compare full-context (30 s cap) vs 10 s-prefix top-1 language on the local FLEURS clips
    /// and 3x-concatenated copies (`TINYASR_DIR=<dir with tinylid.bin.gz + silero_vad.onnx.gz>`
    /// and `models/cohere-transcribe-2.0/tests/audio` present; ignored).
    #[test]
    #[ignore]
    fn lid_top1_full_vs_10s_prefix() {
        let Ok(dir) = std::env::var("TINYASR_DIR") else { return };
        let d = Path::new(&dir);
        let lid_p = [d.join("tinylid.bin"), d.join("tinylid.bin.gz")].into_iter().find(|p| p.exists());
        let vad_p = [d.join("silero_vad.onnx"), d.join("silero_vad.onnx.gz")].into_iter().find(|p| p.exists());
        let (Some(lid_p), Some(vad_p)) = (lid_p, vad_p) else { return };
        let vad_bytes = crate::tinyasr::tzf::read_maybe_gz(&vad_p).unwrap();
        let vad = Vad::from_onnx(&vad_bytes).unwrap();
        let mut lid = LidModel::from_bytes(&crate::tinyasr::tzf::read_maybe_gz(&lid_p).unwrap()).unwrap();
        lid.set_vad(&vad_bytes).unwrap();
        let audio_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cohere-transcribe-2.0/tests/audio");
        let audio_dir = audio_dir.as_path();
        let mut files: Vec<_> = std::fs::read_dir(audio_dir).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav")).collect()).unwrap_or_default();
        files.sort();
        let mut changed = 0usize;
        let mut total = 0usize;
        for f in files {
            let Ok((pcm, _)) = crate::cohere_audio::load_wav_16k_mono(&f) else { continue };
            let mut long = pcm.clone();
            for _ in 0..2 { long.extend_from_slice(&pcm); }
            for (label, audio) in [("1x", pcm), ("3x", long)] {
                let probs = crate::tinyasr::text::compute_vad_probs(&vad, &audio);
                let chunks = audio.len() / super::VAD_CHUNK;
                let speech = lid.speech_from_probs(&audio, &probs[..chunks.min(probs.len())]);
                if speech.len() < 16000 { continue; }
                let full = lid.predict_fast_capped(&speech, 30 * 16000);
                let cap10 = lid.predict_fast_capped(&speech, 10 * 16000);
                let top = |pr: &[f32]| super::pick(&lid.langs, &lid.sisters, pr, &[]);
                let (a, b) = (top(&full), top(&cap10));
                total += 1;
                if a.as_ref().map(|x| &x.0) != b.as_ref().map(|x| &x.0) {
                    changed += 1;
                    eprintln!("CHANGED {} {label} speech={:.1}s: full {:?} -> 10s {:?}", f.file_name().unwrap().to_string_lossy(), speech.len() as f32 / 16000.0, a, b);
                } else {
                    eprintln!("ok {} {label} speech={:.1}s: {:?}", f.file_name().unwrap().to_string_lossy(), speech.len() as f32 / 16000.0, a);
                }
            }
        }
        eprintln!("lid cap check: {changed}/{total} changed");
    }
}
