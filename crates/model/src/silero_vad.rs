//! Pure-Rust CPU inference for **Silero VAD v5 / v6** (16 kHz, MIT-licensed weights).
//!
//! Loads either `ggml-silero-v5*.bin` / `ggml-silero-v6*.bin` (`ggml-org/whisper-vad`, ~864 KiB)
//! or `.safetensors` (`idle-intelligence/silero-vad-v5-safetensors`, ~1.2 MiB) directly with zero
//! external runtimes. `SileroVad` is immutable (`Send + Sync`) so concurrent HTTP threads can gate
//! silent audio chunks in parallel on CPU before acquiring any GPU ASR lock.

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cohere_asr::{CohereTiming, WordTimestamp};
use crate::cohere_audio::SAMPLE_RATE;
use crate::safetensors::Safetensors;

pub const VAD_SAMPLE_RATE: u32 = SAMPLE_RATE; // 16_000
pub const VAD_WINDOW_SAMPLES: usize = 512; // 32 ms @ 16 kHz
pub const VAD_CONTEXT_SAMPLES: usize = 64; // 4 ms rolling context

/// Speech-activity segmentation parameters.
///
/// Defaults mirror Silero / `faster-whisper` (`threshold = 0.5`, `speech_pad_ms = 400`) except
/// `min_speech_ms = 100` (instead of 250 ms) so short backchannels like "yeah" and "okay" survive.
#[derive(Debug, Clone)]
pub struct VadOptions {
    /// Speech onset probability threshold (`0.0..=1.0`, default `0.5`).
    pub threshold: f32,
    /// Hysteresis offset threshold (default `(threshold - 0.15).max(0.01)`).
    pub neg_threshold: Option<f32>,
    /// Minimum contiguous speech duration in milliseconds (default `100`).
    pub min_speech_ms: u32,
    /// Minimum silence duration in milliseconds to split segments (default `500`).
    pub min_silence_ms: u32,
    /// Pre-roll and post-roll padding added around each detected speech span (default `400`).
    pub speech_pad_ms: u32,
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: None,
            min_speech_ms: 100,
            min_silence_ms: 500,
            speech_pad_ms: 400,
        }
    }
}

/// Detected speech interval in original 16 kHz PCM sample indices (`start..end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadSegment {
    pub start: usize,
    pub end: usize,
    /// Start sample index of this segment inside the compacted `VadFiltered::speech_pcm`.
    pub compact_start: usize,
}

/// Result of running pre-ASR VAD filtering over a 16 kHz mono PCM clip.
#[derive(Debug, Clone)]
pub struct VadFiltered {
    pub orig_samples: usize,
    pub speech_pcm: Vec<f32>,
    pub segments: Vec<VadSegment>,
    pub vad_ms: f64,
}

impl VadFiltered {
    pub fn speech_detected(&self) -> bool {
        !self.speech_pcm.is_empty()
    }

    pub fn orig_audio_s(&self) -> f64 {
        self.orig_samples as f64 / VAD_SAMPLE_RATE as f64
    }

    pub fn speech_audio_s(&self) -> f64 {
        self.speech_pcm.len() as f64 / VAD_SAMPLE_RATE as f64
    }

    /// Map a timestamp (seconds) on the compacted `speech_pcm` timeline back to the original clip.
    pub fn remap_time_s(&self, compact_s: f64) -> f64 {
        self.remap_time_s_bound(compact_s, false)
    }

    fn remap_time_s_bound(&self, compact_s: f64, is_start: bool) -> f64 {
        if self.segments.is_empty() {
            return compact_s.clamp(0.0, self.orig_audio_s());
        }
        let target = (compact_s * VAD_SAMPLE_RATE as f64).max(0.0) as usize;
        for (idx, seg) in self.segments.iter().enumerate() {
            let len = seg.end - seg.start;
            let bound = seg.compact_start + len;
            let is_last = idx + 1 == self.segments.len();
            let in_seg = if is_start && !is_last { target < bound } else { target <= bound };
            if in_seg {
                let rel = target.saturating_sub(seg.compact_start).min(len);
                return (seg.start + rel) as f64 / VAD_SAMPLE_RATE as f64;
            }
        }
        self.segments.last().unwrap().end as f64 / VAD_SAMPLE_RATE as f64
    }

    /// Remap ASR timing & word timestamps from compacted speech back to the original audio timeline.
    /// For engines with estimated timestamps (`tm.words.is_empty()`, e.g. Whisper), estimates word
    /// spans over the compacted speech duration first so words stay inside detected speech spans.
    pub fn remap_timing(&self, text: &str, tm: &mut CohereTiming) {
        let orig_s = self.orig_audio_s();
        if tm.words.is_empty() && !text.is_empty() {
            tm.words = crate::cohere_asr::estimate_word_timestamps(text, 0.0, self.speech_audio_s());
        }
        self.remap_words(&mut tm.words);
        tm.audio_s = orig_s;
        tm.vad_ms = self.vad_ms;
        tm.total_ms += self.vad_ms;
    }

    /// Build a zero-GPU timing struct when VAD skipped a silent clip.
    pub fn silent_timing(&self) -> CohereTiming {
        CohereTiming {
            audio_s: self.orig_audio_s(),
            total_ms: self.vad_ms,
            vad_ms: self.vad_ms,
            ..Default::default()
        }
    }

    /// Map word timestamps in place (convenience for callers outside `CohereTiming`).
    pub fn remap_words(&self, words: &mut [WordTimestamp]) {
        for w in words {
            w.start = (self.remap_time_s_bound(w.start, true) * 100.0).round() / 100.0;
            w.end = (self.remap_time_s_bound(w.end, false) * 100.0).round() / 100.0;
            if w.end < w.start {
                w.end = w.start;
            }
        }
    }
}

struct Conv1dK3 {
    c_in: usize,
    c_out: usize,
    stride: usize,
    /// Packed as `[c_out, 3, c_in]` for contiguous per-frame dot products.
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Immutable Silero VAD v5 / v6 model weights (`Send + Sync`, ~1.2 MiB RAM).
pub struct SileroVad {
    /// STFT filterbank `[258, 256]` (129 real rows followed by 129 imag rows).
    stft_w: Vec<f32>,
    enc: [Conv1dK3; 4],
    /// LSTM input-to-hidden `[512, 128]` (gate order: i, f, g, o).
    lstm_w_ih: Vec<f32>,
    /// LSTM hidden-to-hidden `[512, 128]`.
    lstm_w_hh: Vec<f32>,
    /// Pre-summed `bias_ih + bias_hh` `[512]`.
    lstm_bias: Vec<f32>,
    /// Output linear `[128]` + scalar bias.
    out_w: Vec<f32>,
    out_b: f32,
}

impl SileroVad {
    /// Load Silero VAD v5 / v6 from either a `ggml-silero-v5/v6*.bin` file or a `.safetensors` file.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read Silero VAD model {}", path.display()))?;
        if bytes.len() >= 4 && &bytes[0..4] == b"lmgg" {
            Self::from_ggml_bytes(&bytes)
                .with_context(|| format!("parse GGML Silero VAD {}", path.display()))
        } else {
            Self::from_safetensors(path)
                .with_context(|| format!("parse safetensors Silero VAD {}", path.display()))
        }
    }

    fn from_ggml_bytes(data: &[u8]) -> Result<Self> {
        ensure!(data.len() >= 8 && &data[0..4] == b"lmgg", "bad GGML VAD magic");
        let mut off = 4usize;
        let read_u32 = |off: &mut usize| -> Result<u32> {
            ensure!(*off + 4 <= data.len(), "truncated GGML VAD header");
            let v = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(v)
        };
        let name_len = read_u32(&mut off)? as usize;
        ensure!(off + name_len <= data.len(), "truncated GGML VAD model name");
        let model_name = std::str::from_utf8(&data[off..off + name_len]).unwrap_or("");
        ensure!(
            model_name.contains("16k"),
            "unsupported Silero VAD model '{model_name}' (expected 16 kHz Silero v5/v6)"
        );
        off += name_len;
        let _major = read_u32(&mut off)?;
        let _minor = read_u32(&mut off)?;
        let _patch = read_u32(&mut off)?;
        let n_window = read_u32(&mut off)? as usize;
        let n_context = read_u32(&mut off)? as usize;
        ensure!(
            n_window == VAD_WINDOW_SAMPLES && n_context == VAD_CONTEXT_SAMPLES,
            "unsupported Silero VAD framing (window={n_window}, context={n_context}; expected 512/64)"
        );
        let n_enc = read_u32(&mut off)? as usize;
        ensure!(n_enc == 4, "expected 4 Silero encoder layers, got {n_enc}");
        // Skip 4*(in, out, k) + lstm_in, lstm_hid, final_in, final_out = 16 u32s.
        ensure!(off + 16 * 4 <= data.len(), "truncated GGML VAD hparams");
        off += 16 * 4;

        let mut tensors: HashMap<String, Vec<f32>> = HashMap::with_capacity(16);
        while off < data.len() {
            let n_dims = read_u32(&mut off)? as usize;
            let slen = read_u32(&mut off)? as usize;
            let ftype = read_u32(&mut off)?;
            ensure!(n_dims <= 4, "invalid tensor rank {n_dims}");
            let mut ne = 1usize;
            for _ in 0..n_dims {
                let d = read_u32(&mut off)? as usize;
                ne = ne.checked_mul(d).context("tensor size overflow")?;
            }
            ensure!(off + slen <= data.len(), "truncated GGML tensor name");
            let name = std::str::from_utf8(&data[off..off + slen])
                .context("non-UTF8 tensor name")?
                .to_string();
            off += slen;
            let vals = match ftype {
                0 => {
                    let nb = ne.checked_mul(4).context("f32 byte overflow")?;
                    ensure!(off + nb <= data.len(), "truncated f32 tensor {name}");
                    let mut v = Vec::with_capacity(ne);
                    for c in data[off..off + nb].chunks_exact(4) {
                        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    off += nb;
                    v
                }
                1 => {
                    let nb = ne.checked_mul(2).context("f16 byte overflow")?;
                    ensure!(off + nb <= data.len(), "truncated f16 tensor {name}");
                    let mut v = Vec::with_capacity(ne);
                    for c in data[off..off + nb].chunks_exact(2) {
                        v.push(f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                    }
                    off += nb;
                    v
                }
                other => bail!("unsupported GGML VAD ftype {other} for {name}"),
            };
            tensors.insert(name, vals);
        }

        Self::from_tensor_map(|names| {
            for &n in names {
                if let Some(v) = tensors.remove(n) {
                    return Ok(v);
                }
            }
            bail!("missing Silero VAD tensor (tried {:?})", names)
        })
    }

    fn from_safetensors(path: &Path) -> Result<Self> {
        let st = Safetensors::open_file(path)?;
        Self::from_tensor_map(|names| {
            for &n in names {
                if st.contains(n) {
                    return st.read_f32(n);
                }
            }
            bail!("missing Silero VAD tensor (tried {:?})", names)
        })
    }

    fn from_tensor_map<F>(mut get: F) -> Result<Self>
    where
        F: FnMut(&[&str]) -> Result<Vec<f32>>,
    {
        let stft_w = get(&["_model.stft.forward_basis_buffer", "stft.conv.weight"])?;
        ensure!(stft_w.len() == 258 * 256, "stft weight len {} != {}", stft_w.len(), 258 * 256);

        let specs = [
            (129usize, 128usize, 1usize, "_model.encoder.0.reparam_conv.weight", "encoder.0.conv.weight", "_model.encoder.0.reparam_conv.bias", "encoder.0.conv.bias"),
            (128, 64, 2, "_model.encoder.1.reparam_conv.weight", "encoder.1.conv.weight", "_model.encoder.1.reparam_conv.bias", "encoder.1.conv.bias"),
            (64, 64, 2, "_model.encoder.2.reparam_conv.weight", "encoder.2.conv.weight", "_model.encoder.2.reparam_conv.bias", "encoder.2.conv.bias"),
            (64, 128, 1, "_model.encoder.3.reparam_conv.weight", "encoder.3.conv.weight", "_model.encoder.3.reparam_conv.bias", "encoder.3.conv.bias"),
        ];
        let mut enc_vec = Vec::with_capacity(4);
        for (c_in, c_out, stride, w0, w1, b0, b1) in specs {
            let w_raw = get(&[w0, w1])?;
            let b = get(&[b0, b1])?;
            ensure!(w_raw.len() == c_out * c_in * 3, "encoder weight len {} != {}", w_raw.len(), c_out * c_in * 3);
            ensure!(b.len() == c_out, "encoder bias len {} != {c_out}", b.len());
            // Transpose [c_out, c_in, 3] -> [c_out, 3, c_in] for contiguous SIMD dot products.
            let mut w = vec![0.0f32; c_out * 3 * c_in];
            for co in 0..c_out {
                for ci in 0..c_in {
                    for k in 0..3 {
                        w[(co * 3 + k) * c_in + ci] = w_raw[(co * c_in + ci) * 3 + k];
                    }
                }
            }
            enc_vec.push(Conv1dK3 { c_in, c_out, stride, w, b });
        }
        let enc: [Conv1dK3; 4] = enc_vec.try_into().ok().unwrap();

        let lstm_w_ih = get(&["_model.decoder.rnn.weight_ih", "decoder.lstm.weight_ih_l0"])?;
        let lstm_w_hh = get(&["_model.decoder.rnn.weight_hh", "decoder.lstm.weight_hh_l0"])?;
        let bih = get(&["_model.decoder.rnn.bias_ih", "decoder.lstm.bias_ih_l0"])?;
        let bhh = get(&["_model.decoder.rnn.bias_hh", "decoder.lstm.bias_hh_l0"])?;
        ensure!(lstm_w_ih.len() == 512 * 128, "lstm weight_ih len {}", lstm_w_ih.len());
        ensure!(lstm_w_hh.len() == 512 * 128, "lstm weight_hh len {}", lstm_w_hh.len());
        ensure!(bih.len() == 512 && bhh.len() == 512, "lstm bias len {}/{}", bih.len(), bhh.len());
        let lstm_bias: Vec<f32> = bih.iter().zip(&bhh).map(|(a, b)| a + b).collect();

        let out_w = get(&["_model.decoder.decoder.2.weight", "decoder.output.weight"])?;
        let out_b_v = get(&["_model.decoder.decoder.2.bias", "decoder.output.bias"])?;
        ensure!(out_w.len() == 128, "decoder output weight len {}", out_w.len());
        ensure!(out_b_v.len() == 1, "decoder output bias len {}", out_b_v.len());

        Ok(Self {
            stft_w,
            enc,
            lstm_w_ih,
            lstm_w_hh,
            lstm_bias,
            out_w,
            out_b: out_b_v[0],
        })
    }

    /// Compute per-32 ms speech probabilities over 16 kHz mono PCM (`[-1.0, 1.0]`).
    pub fn speech_probs(&self, pcm_16k: &[f32]) -> Vec<f32> {
        if pcm_16k.is_empty() {
            return Vec::new();
        }
        let n_chunks = pcm_16k.len().div_ceil(VAD_WINDOW_SAMPLES);
        let mut probs = Vec::with_capacity(n_chunks);
        let mut h = [0.0f32; 128];
        let mut c = [0.0f32; 128];
        let mut ctx = [0.0f32; VAD_CONTEXT_SAMPLES];
        let mut x = [0.0f32; VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES + VAD_CONTEXT_SAMPLES]; // 640
        let mut stft_mag = [0.0f32; 4 * 129]; // [T=4, 129]
        let mut buf0 = [0.0f32; 4 * 128]; // [T=4, 128]
        let mut buf1 = [0.0f32; 2 * 64]; // [T=2, 64]
        let mut buf2 = [0.0f32; 64]; // [T=1, 64]
        let mut buf3 = [0.0f32; 128]; // [T=1, 128]
        let mut gates = [0.0f32; 512];

        for ci in 0..n_chunks {
            let start = ci * VAD_WINDOW_SAMPLES;
            let avail = (pcm_16k.len() - start).min(VAD_WINDOW_SAMPLES);
            x[..VAD_CONTEXT_SAMPLES].copy_from_slice(&ctx);
            x[VAD_CONTEXT_SAMPLES..VAD_CONTEXT_SAMPLES + avail]
                .copy_from_slice(&pcm_16k[start..start + avail]);
            if avail < VAD_WINDOW_SAMPLES {
                x[VAD_CONTEXT_SAMPLES + avail..VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES].fill(0.0);
            }
            // Right-side reflect padding of 64 samples (matches PyTorch ReflectionPad1d(128) + [:, :, 1:]).
            let win_end = VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES; // 576
            for i in 0..VAD_CONTEXT_SAMPLES {
                x[win_end + i] = x[win_end - 2 - i];
            }
            ctx.copy_from_slice(&x[win_end - VAD_CONTEXT_SAMPLES..win_end]);

            // 1. STFT magnitude: 4 frames of 256 samples (stride 128) -> [4, 129].
            for t in 0..4 {
                let seg = &x[t * 128..t * 128 + 256];
                let out_row = &mut stft_mag[t * 129..(t + 1) * 129];
                for m in 0..129 {
                    let re = dot_slice(&self.stft_w[m * 256..(m + 1) * 256], seg);
                    let im = dot_slice(&self.stft_w[(m + 129) * 256..(m + 130) * 256], seg);
                    out_row[m] = (re * re + im * im).sqrt();
                }
            }

            // 2. 4-layer Conv1d + ReLU encoder: [4,129]->[4,128]->[2,64]->[1,64]->[1,128].
            conv1d_k3_relu(&self.enc[0], &stft_mag, 4, &mut buf0, 4);
            conv1d_k3_relu(&self.enc[1], &buf0, 4, &mut buf1, 2);
            conv1d_k3_relu(&self.enc[2], &buf1, 2, &mut buf2, 1);
            conv1d_k3_relu(&self.enc[3], &buf2, 1, &mut buf3, 1);

            // 3. Single-step LSTMCell(128, 128).
            for g in 0..512 {
                let row_ih = &self.lstm_w_ih[g * 128..(g + 1) * 128];
                let row_hh = &self.lstm_w_hh[g * 128..(g + 1) * 128];
                gates[g] = self.lstm_bias[g] + dot_slice(row_ih, &buf3) + dot_slice(row_hh, &h);
            }
            for j in 0..128 {
                let ig = sigmoid(gates[j]);
                let fg = sigmoid(gates[128 + j]);
                let gg = gates[256 + j].tanh();
                let og = sigmoid(gates[384 + j]);
                c[j] = fg * c[j] + ig * gg;
                h[j] = og * c[j].tanh();
            }

            // 4. ReLU + Conv1d(128 -> 1, k=1) + Sigmoid.
            let mut logit = self.out_b;
            for j in 0..128 {
                if h[j] > 0.0 {
                    logit += self.out_w[j] * h[j];
                }
            }
            probs.push(sigmoid(logit));
        }
        probs
    }

    /// Detect padded, merged speech intervals in `pcm_16k`.
    pub fn detect_segments(&self, pcm_16k: &[f32], opts: &VadOptions) -> Vec<VadSegment> {
        let probs = self.speech_probs(pcm_16k);
        segments_from_probs(&probs, pcm_16k.len(), opts)
    }

    /// Filter a 16 kHz mono clip to its speech spans (empty `speech_pcm` if no speech detected).
    pub fn filter_speech(&self, pcm_16k: &[f32], opts: &VadOptions) -> VadFiltered {
        let t0 = Instant::now();
        let orig_samples = pcm_16k.len();
        let mut segments = self.detect_segments(pcm_16k, opts);
        if segments.is_empty() {
            return VadFiltered {
                orig_samples,
                speech_pcm: Vec::new(),
                segments,
                vad_ms: t0.elapsed().as_secs_f64() * 1e3,
            };
        }
        // When speech covers >= 90% of the clip as one span, keep the original audio untouched.
        if segments.len() == 1 && (segments[0].end - segments[0].start) * 10 >= orig_samples * 9 {
            segments[0].start = 0;
            segments[0].end = orig_samples;
            segments[0].compact_start = 0;
            return VadFiltered {
                orig_samples,
                speech_pcm: pcm_16k.to_vec(),
                segments,
                vad_ms: t0.elapsed().as_secs_f64() * 1e3,
            };
        }
        let total_speech: usize = segments.iter().map(|s| s.end - s.start).sum();
        let mut speech_pcm = Vec::with_capacity(total_speech);
        for seg in &mut segments {
            seg.compact_start = speech_pcm.len();
            speech_pcm.extend_from_slice(&pcm_16k[seg.start..seg.end]);
        }
        VadFiltered {
            orig_samples,
            speech_pcm,
            segments,
            vad_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

/// Convert per-32 ms speech probabilities into padded, merged speech segments.
pub fn segments_from_probs(probs: &[f32], n_samples: usize, opts: &VadOptions) -> Vec<VadSegment> {
    if probs.is_empty() || n_samples == 0 {
        return Vec::new();
    }
    let threshold = opts.threshold.clamp(0.01, 0.99);
    let neg_threshold = opts
        .neg_threshold
        .unwrap_or_else(|| (threshold - 0.15).max(0.01))
        .clamp(0.005, threshold);
    let min_speech = (opts.min_speech_ms as usize * VAD_SAMPLE_RATE as usize) / 1000;
    let min_silence = (opts.min_silence_ms as usize * VAD_SAMPLE_RATE as usize) / 1000;
    let pad = (opts.speech_pad_ms as usize * VAD_SAMPLE_RATE as usize) / 1000;

    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut triggered = false;
    let mut speech_start = 0usize;
    let mut temp_end = 0usize;

    for (i, &p) in probs.iter().enumerate() {
        let cur = i * VAD_WINDOW_SAMPLES;
        if p >= threshold && temp_end != 0 {
            temp_end = 0;
        }
        if p >= threshold && !triggered {
            triggered = true;
            speech_start = cur;
            continue;
        }
        if p < neg_threshold && triggered {
            if temp_end == 0 {
                temp_end = cur;
            }
            if cur.saturating_sub(temp_end) < min_silence {
                continue;
            }
            let end = temp_end.min(n_samples);
            if end.saturating_sub(speech_start) >= min_speech {
                raw.push((speech_start, end));
            }
            triggered = false;
            temp_end = 0;
        }
    }
    if triggered {
        let end = if temp_end != 0 { temp_end.min(n_samples) } else { n_samples };
        if end.saturating_sub(speech_start) >= min_speech {
            raw.push((speech_start, end));
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }

    // Pad and merge overlapping/touching spans.
    let mut merged: Vec<VadSegment> = Vec::with_capacity(raw.len());
    for (s, e) in raw {
        let ps = s.saturating_sub(pad);
        let pe = (e + pad).min(n_samples);
        if let Some(last) = merged.last_mut() {
            if ps <= last.end {
                last.end = last.end.max(pe);
                continue;
            }
        }
        merged.push(VadSegment { start: ps, end: pe, compact_start: 0 });
    }
    merged
}

/// Auto-discover a Silero VAD v5/v6 weight file from `LUNATIC_VAD_MODEL`, `model_dir`,
/// `model_dir/..`, or the current executable's directory.
pub fn discover_vad_model(model_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("LUNATIC_VAD_MODEL") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let mut dirs = vec![model_dir.to_path_buf()];
    if let Some(parent) = model_dir.parent() {
        dirs.push(parent.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    let exact_names = [
        "ggml-silero-v6.2.0.bin",
        "ggml-silero-v5.1.2.bin",
        "silero-vad-v5.safetensors",
        "silero_vad_v5.safetensors",
        "silero-vad.safetensors",
    ];
    for dir in &dirs {
        for name in exact_names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut matches: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|s| {
                                let lo = s.to_ascii_lowercase();
                                (lo.starts_with("ggml-silero") && lo.ends_with(".bin"))
                                    || ((lo.starts_with("silero-vad") || lo.starts_with("silero_vad"))
                                        && lo.ends_with(".safetensors"))
                            })
                            .unwrap_or(false)
                })
                .collect();
            matches.sort();
            if let Some(found) = matches.into_iter().last() {
                return Some(found);
            }
        }
    }
    None
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n4 = a.len() & !3;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

fn conv1d_k3_relu(layer: &Conv1dK3, input: &[f32], t_in: usize, out: &mut [f32], t_out: usize) {
    let ci = layer.c_in;
    let co = layer.c_out;
    let stride = layer.stride;
    for t in 0..t_out {
        let base = t as isize * stride as isize - 1;
        let out_row = &mut out[t * co..(t + 1) * co];
        let f0 = if base >= 0 && (base as usize) < t_in {
            Some(&input[base as usize * ci..(base as usize + 1) * ci])
        } else {
            None
        };
        let f1 = if base + 1 >= 0 && ((base + 1) as usize) < t_in {
            Some(&input[(base + 1) as usize * ci..((base + 1) as usize + 1) * ci])
        } else {
            None
        };
        let f2 = if base + 2 >= 0 && ((base + 2) as usize) < t_in {
            Some(&input[(base + 2) as usize * ci..((base + 2) as usize + 1) * ci])
        } else {
            None
        };
        for o in 0..co {
            let w_base = o * 3 * ci;
            let mut acc = layer.b[o];
            if let Some(x) = f0 {
                acc += dot_slice(&layer.w[w_base..w_base + ci], x);
            }
            if let Some(x) = f1 {
                acc += dot_slice(&layer.w[w_base + ci..w_base + 2 * ci], x);
            }
            if let Some(x) = f2 {
                acc += dot_slice(&layer.w[w_base + 2 * ci..w_base + 3 * ci], x);
            }
            out_row[o] = acc.max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::write_safetensors;

    fn write_synthetic_vad_safetensors(path: &Path) -> Result<()> {
        // Deterministic weights with positive out_b for testing loader + forward pass.
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>, val: f32| {
            let ne: usize = shape.iter().product();
            owned.push((name.to_string(), shape, vec![val; ne]));
        };
        add("stft.conv.weight", vec![258, 1, 256], 0.01);
        add("encoder.0.conv.weight", vec![128, 129, 3], 0.005);
        add("encoder.0.conv.bias", vec![128], 0.0);
        add("encoder.1.conv.weight", vec![64, 128, 3], 0.005);
        add("encoder.1.conv.bias", vec![64], 0.0);
        add("encoder.2.conv.weight", vec![64, 64, 3], 0.005);
        add("encoder.2.conv.bias", vec![64], 0.0);
        add("encoder.3.conv.weight", vec![128, 64, 3], 0.005);
        add("encoder.3.conv.bias", vec![128], 0.0);
        add("decoder.lstm.weight_ih_l0", vec![512, 128], 0.01);
        add("decoder.lstm.weight_hh_l0", vec![512, 128], 0.0);
        add("decoder.lstm.bias_ih_l0", vec![512], 0.0);
        add("decoder.lstm.bias_hh_l0", vec![512], 0.0);
        add("decoder.output.weight", vec![1, 128, 1], 0.1);
        add("decoder.output.bias", vec![1], -2.0);
        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), "F32", s.as_slice(), bytemuck::cast_slice(v)))
            .collect();
        write_safetensors(path, &refs)
    }

    #[test]
    fn synthetic_safetensors_loads_and_scores_speech_above_silence() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("silero-vad-v5.safetensors");
        write_synthetic_vad_safetensors(&p)?;
        let vad = SileroVad::load(&p)?;

        let silence = vec![0.0f32; 16_000];
        let p_sil = vad.speech_probs(&silence);
        assert_eq!(p_sil.len(), 16_000usize.div_ceil(VAD_WINDOW_SAMPLES));
        assert!(p_sil.iter().all(|&v| v.is_finite() && v > 0.0 && v < 0.2));

        let tone: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let p_tone = vad.speech_probs(&tone);
        assert!(p_tone.last().copied().unwrap() > p_sil.last().copied().unwrap());
        Ok(())
    }

    #[test]
    fn segments_preserve_short_backchannel_and_remap_timestamps() {
        // 5 seconds = 157 windows of 512 samples; short 128 ms ("yeah") burst at 2.0 s.
        let n_samples: usize = 5 * 16_000;
        let mut probs = vec![0.01f32; n_samples.div_ceil(VAD_WINDOW_SAMPLES)];
        for p in &mut probs[62..66] {
            // 4 windows = 128 ms (> default 100 ms min_speech_ms)
            *p = 0.9;
        }
        let segs = segments_from_probs(&probs, n_samples, &VadOptions::default());
        assert_eq!(segs.len(), 1);
        assert!(segs[0].start < 62 * 512, "expected pre-roll padding");
        assert!(segs[0].end > 66 * 512, "expected post-roll padding");

        // Verify pure silence yields zero segments.
        let silent_segs = segments_from_probs(&vec![0.02f32; probs.len()], n_samples, &VadOptions::default());
        assert!(silent_segs.is_empty());

        // Verify two separated segments remap compacted timestamps back to original timeline.
        let filtered = VadFiltered {
            orig_samples: 10 * 16_000,
            speech_pcm: vec![0.0f32; 4 * 16_000],
            segments: vec![
                VadSegment { start: 16_000, end: 3 * 16_000, compact_start: 0 }, // [1s..3s] -> [0s..2s]
                VadSegment { start: 7 * 16_000, end: 9 * 16_000, compact_start: 2 * 16_000 }, // [7s..9s] -> [2s..4s]
            ],
            vad_ms: 1.5,
        };
        let mut tm = CohereTiming {
            audio_s: 4.0,
            total_ms: 10.0,
            words: vec![
                WordTimestamp { word: "yeah".into(), start: 0.5, end: 0.8 },
                WordTimestamp { word: "okay".into(), start: 2.5, end: 2.9 },
            ],
            ..Default::default()
        };
        filtered.remap_timing("yeah okay", &mut tm);
        assert!((tm.audio_s - 10.0).abs() < 1e-6);
        assert!((tm.words[0].start - 1.5).abs() < 1e-6);
        assert!((tm.words[0].end - 1.8).abs() < 1e-6);
        assert!((tm.words[1].start - 7.5).abs() < 1e-6);
        assert!((tm.words[1].end - 7.9).abs() < 1e-6);
        assert!((tm.vad_ms - 1.5).abs() < 1e-6);

        // Estimated timestamps (Whisper, `tm.words` empty) must also land inside the detected speech spans.
        let mut tm_est = CohereTiming { audio_s: 4.0, total_ms: 10.0, ..Default::default() };
        filtered.remap_timing("hello world", &mut tm_est);
        assert_eq!(tm_est.words.len(), 2);
        assert!(!tm_est.timestamps_exact);
        assert!(tm_est.words[0].start >= 1.0 && tm_est.words[0].end <= 3.0);
        assert!(tm_est.words[1].start >= 7.0 && tm_est.words[1].end <= 9.0);
    }

    #[test]
    fn real_ggml_silero_matches_reference_if_present() -> Result<()> {
        let model_path = Path::new("/tmp/ggml-silero-v5.1.2.bin");
        let jfk_path = Path::new("/tmp/jfk.wav");
        if !model_path.is_file() || !jfk_path.is_file() {
            return Ok(());
        }
        let vad = SileroVad::load(model_path)?;
        let (pcm, _) = crate::cohere_audio::load_wav_16k_mono(jfk_path)?;
        let probs = vad.speech_probs(&pcm);
        assert_eq!(probs.len(), pcm.len().div_ceil(VAD_WINDOW_SAMPLES));
        let max_p = probs.iter().copied().fold(0.0f32, f32::max);
        assert!(max_p > 0.99, "expected JFK max prob > 0.99, got {max_p}");
        let n_speech = probs.iter().filter(|&&p| p > 0.5).count();
        assert!(n_speech > 200, "expected >200 speech frames in JFK, got {n_speech}");

        // Pure silence and quiet office hiss must yield 0 segments.
        let silent = vad.filter_speech(&vec![0.0f32; 5 * 16_000], &VadOptions::default());
        assert!(!silent.speech_detected(), "silence must not trigger VAD");

        let mut rng = 0x1234_5678_u64;
        let hiss: Vec<f32> = (0..5 * 16_000)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((rng >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
                u * 0.005
            })
            .collect();
        let quiet_hiss = vad.filter_speech(&hiss, &VadOptions::default());
        assert!(!quiet_hiss.speech_detected(), "low room-tone hiss must not trigger VAD");
        Ok(())
    }
}
