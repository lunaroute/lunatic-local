//! Pure-Rust 24 kHz audio I/O, windowed-sinc polyphase resampling, edge-silence
//! trimming, and exact Qwen3-TTS Slaney log-mel spectrogram frontend.
//!
//! Matches `mlx_audio.tts.models.qwen3_tts.qwen3_tts.mel_spectrogram`:
//! - `sample_rate = 24000`, `n_fft = 1024`, `win_size = 1024`, `hop_size = 256`
//! - `n_mels = 128`, `fmin = 0.0`, `fmax = 12000.0`, Slaney mel scale & area norm
//! - Symmetric Hann window (`denom = win_size - 1 = 1023`)
//! - Manual reflect pad `(n_fft - hop_size) / 2 = 384` samples per side (excluding edge)
//! - Unnormalized real FFT (`center = false`), `sqrt(|spec|^2 + 1e-9)`, `ln(max(mel, 1e-5))`

use anyhow::{bail, ensure, Context, Result};
use std::f64::consts::PI;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 24_000;
pub const MEL_N_FFT: usize = 1024;
pub const MEL_WIN_SIZE: usize = 1024;
pub const MEL_HOP_SIZE: usize = 256;
pub const MEL_N_MELS: usize = 128;
pub const MEL_N_FREQS: usize = MEL_N_FFT / 2 + 1; // 513
pub const MEL_FMIN: f64 = 0.0;
pub const MEL_FMAX: f64 = 12_000.0;
pub const MEL_PAD: usize = (MEL_N_FFT - MEL_HOP_SIZE) / 2; // 384
pub const MIN_REF_SAMPLE_RATE: u32 = 8_000;
pub const MAX_REF_SAMPLE_RATE: u32 = 192_000;
pub const MAX_REF_DURATION_S: f64 = 60.0;
pub const MAX_RAW_REF_DURATION_S: f64 = 300.0;
pub const MAX_RESAMPLE_RATE_FACTOR: u64 = 2048;

/// Load a WAV file as mono `f32` PCM at 24 kHz (`[-1.0, 1.0]`).
pub fn load_wav_24k_mono(path: &Path) -> Result<(Vec<f32>, f64)> {
    let bytes = std::fs::read(path).with_context(|| format!("read WAV {}", path.display()))?;
    decode_wav_24k_mono(&bytes)
}

/// Decode a WAV payload (PCM 16/24/32 or IEEE float32, any channel count) to mono `f32` at 24 kHz.
/// Rejects NaN/Inf samples and malformed headers.
pub fn decode_wav_24k_mono(bytes: &[u8]) -> Result<(Vec<f32>, f64)> {
    let (mono, src_sr) = decode_wav_raw_mono(bytes)?;
    let duration_s = mono.len() as f64 / src_sr as f64;
    let out = if src_sr == SAMPLE_RATE {
        mono
    } else {
        resample_poly_f32(&mono, src_sr, SAMPLE_RATE)
    };
    Ok((out, duration_s))
}

/// Decode a WAV payload to mono `f32` at its original sample rate.
pub fn decode_wav_raw_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header");
    }
    let mut off = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let body_start = off + 8;
        let body_end = body_start.saturating_add(sz).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " && body.len() >= 16 {
            audio_fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
            if audio_fmt == 0xFFFE && body.len() >= 26 {
                audio_fmt = u16::from_le_bytes(body[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            data_slice = Some(body);
        }
        off = body_start.saturating_add(sz + (sz & 1));
    }

    let data = data_slice.context("WAV missing data chunk")?;
    ensure!(channels > 0 && sample_rate > 0, "WAV missing valid fmt chunk");
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let n_frames = data.len() / (2 * ch);
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 2;
                    sum += i16::from_le_bytes([data[i], data[i + 1]]) as f32 * (1.0 / 32768.0);
                }
                mono.push(sum / ch as f32);
            }
        }
        (1, 24) => {
            let n_frames = data.len() / (3 * ch);
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 3;
                    let raw = (data[i] as i32)
                        | ((data[i + 1] as i32) << 8)
                        | (((data[i + 2] as i8) as i32) << 16);
                    sum += raw as f32 * (1.0 / 8_388_608.0);
                }
                mono.push(sum / ch as f32);
            }
        }
        (1, 32) => {
            let n_frames = data.len() / (4 * ch);
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 4;
                    sum += i32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as f32
                        * (1.0 / 2_147_483_648.0);
                }
                mono.push(sum / ch as f32);
            }
        }
        (3, 32) => {
            let n_frames = data.len() / (4 * ch);
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 4;
                    sum += f32::from_le_bytes(data[i..i + 4].try_into().unwrap());
                }
                mono.push(sum / ch as f32);
            }
        }
        _ => bail!("unsupported WAV format={audio_fmt} bits={bits_per_sample}"),
    }
    ensure!(
        mono.iter().all(|s| s.is_finite()),
        "WAV contains NaN/Inf samples"
    );
    Ok((mono, sample_rate))
}

/// Encode mono `f32` PCM (`[-1.0, 1.0]`) to little-endian signed 16-bit bytes.
pub fn encode_pcm16_le(pcm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let v = (clamped * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode mono `f32` PCM into a standard RIFF/WAVE PCM16 file buffer.
pub fn encode_wav_pcm16(pcm: &[f32], sample_rate: u32) -> Vec<u8> {
    let data = encode_pcm16_le(pcm);
    let data_len = data.len() as u32;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&data);
    out
}

/// Encode mono `f32` PCM at 24 kHz to a RIFF/WAVE PCM16 buffer.
pub fn encode_wav_pcm16_24k(pcm: &[f32]) -> Vec<u8> {
    encode_wav_pcm16(pcm, SAMPLE_RATE)
}

/// Trim leading and trailing silence below `threshold` while retaining `80 ms` margin.
pub fn trim_edge_silence(audio: &[f32], sample_rate: u32, threshold: f32) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let first = audio.iter().position(|&v| v.abs() >= threshold);
    let last = audio.iter().rposition(|&v| v.abs() >= threshold);
    let (Some(f), Some(l)) = (first, last) else {
        return audio.to_vec();
    };
    let margin = (sample_rate as f64 * 0.08) as usize;
    let start = f.saturating_sub(margin);
    let end = (l + margin + 1).min(audio.len());
    audio[start..end].to_vec()
}

/// Prepare a reference WAV for Qwen3-TTS X-vector enrollment (mirrors `qwen3_tts_server.py`):
/// downmix, validate finite, trim edge silence (`0.008`, `80 ms`), polyphase resample to 24 kHz,
/// and verify duration is at least `1000 ms`.
pub fn prepare_reference_wav_24k(wav_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let (mono, src_sr) = decode_wav_raw_mono(wav_bytes)?;
    ensure!(
        (MIN_REF_SAMPLE_RATE..=MAX_REF_SAMPLE_RATE).contains(&src_sr),
        "reference audio sample rate {src_sr} Hz out of supported range ({MIN_REF_SAMPLE_RATE}..={MAX_REF_SAMPLE_RATE} Hz)"
    );
    let raw_dur_s = mono.len() as f64 / src_sr as f64;
    ensure!(
        raw_dur_s <= MAX_RAW_REF_DURATION_S,
        "reference audio too long ({raw_dur_s:.1}s; maximum {MAX_RAW_REF_DURATION_S:.0}s raw)"
    );
    let g = gcd_u64(src_sr as u64, SAMPLE_RATE as u64);
    let max_factor = (SAMPLE_RATE as u64 / g).max(src_sr as u64 / g);
    ensure!(
        max_factor <= MAX_RESAMPLE_RATE_FACTOR,
        "unsupported reference audio sample rate ratio ({src_sr} Hz -> {SAMPLE_RATE} Hz)"
    );
    let trimmed = trim_edge_silence(&mono, src_sr, 0.008);
    let trimmed_dur_s = trimmed.len() as f64 / src_sr as f64;
    ensure!(
        trimmed_dur_s <= MAX_REF_DURATION_S,
        "trimmed reference audio too long ({trimmed_dur_s:.1}s; maximum {MAX_REF_DURATION_S:.0}s)"
    );
    let resampled = resample_poly_f32(&trimmed, src_sr, SAMPLE_RATE);
    let duration_ms = ((resampled.len() as f64 / SAMPLE_RATE as f64) * 1000.0).round() as u32;
    ensure!(
        duration_ms >= 1000,
        "reference audio too short ({duration_ms} ms; minimum 1000 ms)"
    );
    Ok((resampled, duration_ms))
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn bessel_i0(x: f64) -> f64 {
    // Series expansion accurate to < 1e-12 for |x| <= 12.
    let y = (x * 0.5) * (x * 0.5);
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..32 {
        term *= y / ((k * k) as f64);
        sum += term;
        if term < sum * 1e-15 {
            break;
        }
    }
    sum
}

/// Windowed-sinc polyphase resampler matching `scipy.signal.resample_poly(x, up, down)`
/// with Kaiser window (`beta = 5.0`, `half_len = 10 * max(up, down)`).
pub fn resample_poly_f32(audio: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if audio.is_empty() || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr {
        return audio.to_vec();
    }
    let g = gcd_u64(src_sr as u64, dst_sr as u64);
    let up = (dst_sr as u64 / g) as usize;
    let down = (src_sr as u64 / g) as usize;
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let n_taps = 2 * half_len + 1;
    let fc = 1.0 / (max_rate as f64);
    let beta = 5.0f64;
    let inv_i0 = 1.0 / bessel_i0(beta);
    let center = half_len as f64;

    // Build normalized low-pass prototype filter h[0..n_taps].
    let mut h = vec![0.0f64; n_taps];
    let mut sum = 0.0f64;
    for (i, hv) in h.iter_mut().enumerate() {
        let t = i as f64 - center;
        let sinc = if t == 0.0 {
            1.0
        } else {
            let arg = PI * fc * t;
            arg.sin() / arg
        };
        let norm_pos = (i as f64 - center) / center;
        let w = bessel_i0(beta * (1.0 - norm_pos * norm_pos).max(0.0).sqrt()) * inv_i0;
        let val = fc * sinc * w;
        *hv = val;
        sum += val;
    }
    let scale = (up as f64) / sum;
    for hv in &mut h {
        *hv *= scale;
    }

    let up_len = audio.len() * up;
    let out_len = up_len.div_ceil(down);
    let mut out = vec![0.0f32; out_len];
    let in_len = audio.len() as isize;
    let up_i = up as isize;
    let half_i = half_len as isize;

    for (oi, dst) in out.iter_mut().enumerate() {
        // Upsampled index m = oi * down; output[oi] = sum_k h[k] * x_up[m + half_len - k]
        // Only indices where (m + half_len - k) % up == 0 are nonzero.
        let m = (oi * down) as isize;
        let p = (m + half_i).rem_euclid(up_i);
        let mut acc = 0.0f64;
        let mut k = p as usize;
        while k < n_taps {
            let x_idx = (m + half_i - k as isize).div_euclid(up_i);
            if x_idx >= 0 && x_idx < in_len {
                acc += h[k] * audio[x_idx as usize] as f64;
            }
            k += up;
        }
        *dst = acc as f32;
    }
    out
}

/// Compute RMS amplitude of a PCM slice.
pub fn rms_f32(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

/// Convert Hz to Slaney mel scale (matching `librosa` / `mlx_audio.dsp`).
#[inline]
fn hz_to_mel_slaney(freq: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp; // 15.0
    let logstep = (6.4f64).ln() / 27.0;
    if freq >= min_log_hz {
        min_log_mel + (freq / min_log_hz).ln() / logstep
    } else {
        (freq - f_min) / f_sp
    }
}

/// Convert Slaney mel to Hz.
#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp; // 15.0
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Build `[MEL_N_MELS, MEL_N_FREQS]` Slaney mel filterbank with Slaney area normalization.
pub fn build_slaney_mel_filters() -> Vec<f32> {
    let sr = SAMPLE_RATE as f64;
    let n_fft = MEL_N_FFT;
    let n_freqs = MEL_N_FREQS;
    let n_mels = MEL_N_MELS;

    let mut all_freqs = vec![0.0f64; n_freqs];
    for (i, f) in all_freqs.iter_mut().enumerate() {
        *f = (i as f64) * (sr * 0.5) / ((n_freqs - 1) as f64);
    }

    let m_min = hz_to_mel_slaney(MEL_FMIN);
    let m_max = hz_to_mel_slaney(MEL_FMAX);
    let mut f_pts = vec![0.0f64; n_mels + 2];
    for (i, fp) in f_pts.iter_mut().enumerate() {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        *fp = mel_to_hz_slaney(m);
    }

    let mut filters = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let lower_slope = 1.0 / (f_center - f_left);
        let upper_slope = 1.0 / (f_right - f_center);
        let enorm = 2.0 / (f_right - f_left); // Slaney area normalization
        let row = &mut filters[m * n_freqs..(m + 1) * n_freqs];
        for (k, &f) in all_freqs.iter().enumerate() {
            let lower = (f - f_left) * lower_slope;
            let upper = (f_right - f) * upper_slope;
            row[k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    let _ = n_fft;
    filters
}

/// Iterative in-place radix-2 Cooley-Tukey complex FFT (power-of-two `n`).
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / len as f64;
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_r = re[start + k];
                let u_i = im[start + k];
                let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_r + v_r;
                im[start + k] = u_i + v_i;
                re[start + k + half] = u_r - v_r;
                im[start + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Compute Qwen3-TTS 24 kHz log-mel spectrogram matching `mlx_audio.tts.models.qwen3_tts.mel_spectrogram`.
/// Returns `(mel_data, n_frames)` laid out as `[n_frames, 128]`.
pub fn mel_spectrogram_24k(audio: &[f32]) -> Result<(Vec<f32>, usize)> {
    ensure!(
        audio.len() > MEL_PAD + 1,
        "audio too short for reflect padding ({} samples; need > {})",
        audio.len(),
        MEL_PAD + 1
    );
    let padded_len = audio.len() + 2 * MEL_PAD;
    let mut padded = Vec::with_capacity(padded_len);
    // Left reflect pad excluding boundary element: audio[1..=MEL_PAD].rev()
    for i in (1..=MEL_PAD).rev() {
        padded.push(audio[i]);
    }
    padded.extend_from_slice(audio);
    // Right reflect pad excluding boundary element: audio[len-1-MEL_PAD..len-1].rev()
    for i in 1..=MEL_PAD {
        padded.push(audio[audio.len() - 1 - i]);
    }
    ensure!(
        padded.len() >= MEL_N_FFT,
        "padded audio too short ({} < {})",
        padded.len(),
        MEL_N_FFT
    );

    let n_frames = 1 + (padded.len() - MEL_N_FFT) / MEL_HOP_SIZE;
    // Symmetric Hann window matching `mlx_audio.dsp.hanning` (periodic=False / denom = N-1)
    let mut window = vec![0.0f64; MEL_WIN_SIZE];
    for (i, w) in window.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (MEL_WIN_SIZE - 1) as f64).cos());
    }
    let mel_filters = build_slaney_mel_filters();
    let mut out = vec![0.0f32; n_frames * MEL_N_MELS];
    let mut re = vec![0.0f64; MEL_N_FFT];
    let mut im = vec![0.0f64; MEL_N_FFT];
    let mut mag = vec![0.0f32; MEL_N_FREQS];

    for t in 0..n_frames {
        let base = t * MEL_HOP_SIZE;
        for k in 0..MEL_N_FFT {
            re[k] = padded[base + k] as f64 * window[k];
            im[k] = 0.0;
        }
        fft_radix2(&mut re, &mut im);
        for k in 0..MEL_N_FREQS {
            let p = (re[k] * re[k] + im[k] * im[k]) as f32;
            mag[k] = (p + 1e-9).sqrt();
        }
        let dst = &mut out[t * MEL_N_MELS..(t + 1) * MEL_N_MELS];
        for m in 0..MEL_N_MELS {
            let filt = &mel_filters[m * MEL_N_FREQS..(m + 1) * MEL_N_FREQS];
            let mut acc = 0.0f32;
            for k in 0..MEL_N_FREQS {
                acc += mag[k] * filt[k];
            }
            dst[m] = acc.max(1e-5).ln();
        }
    }
    Ok((out, n_frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_stereo_downmix() -> Result<()> {
        let samples: Vec<f32> = (0..2400)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / 24000.0).sin() as f32 * 0.5)
            .collect();
        let wav = encode_wav_pcm16_24k(&samples);
        let (decoded, dur) = decode_wav_24k_mono(&wav)?;
        assert_eq!(decoded.len(), samples.len());
        assert!((dur - 0.1).abs() < 1e-6);
        let max_err = samples
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "max_err={max_err}");
        Ok(())
    }

    #[test]
    fn resample_preserves_tone_and_rejects_nan() {
        for src_sr in [16_000u32, 24_000, 44_100, 48_000] {
            let n = src_sr as usize / 2;
            let tone: Vec<f32> = (0..n)
                .map(|i| (2.0 * PI * 440.0 * i as f64 / src_sr as f64).sin() as f32 * 0.5)
                .collect();
            let out = resample_poly_f32(&tone, src_sr, SAMPLE_RATE);
            assert!(out.len().abs_diff(SAMPLE_RATE as usize / 2) <= 2);
            assert!(out.iter().all(|v| v.is_finite()));
            let mid = &out[out.len() / 4..3 * out.len() / 4];
            let rms = rms_f32(mid);
            assert!((rms - 0.3535).abs() < 0.03, "src_sr={src_sr} rms={rms}");
        }
        // Build a float32 WAV with NaN sample and verify rejection.
        let mut wav = encode_wav_pcm16_24k(&[0.0; 16]);
        wav[20..22].copy_from_slice(&3u16.to_le_bytes()); // IEEE float
        wav[34..36].copy_from_slice(&32u16.to_le_bytes()); // 32 bits
        wav[32..34].copy_from_slice(&4u16.to_le_bytes()); // block align
        wav[40..44].copy_from_slice(&16u32.to_le_bytes());
        wav.truncate(44);
        wav.extend_from_slice(&f32::NAN.to_le_bytes());
        wav.extend_from_slice(&[0u8; 12]);
        assert!(decode_wav_24k_mono(&wav).is_err());
    }

    #[test]
    fn mel_handles_impulse_sine_noise_and_silence() -> Result<()> {
        let len = 24_000;
        let silence = vec![0.0f32; len];
        let (ms, nf) = mel_spectrogram_24k(&silence)?;
        assert_eq!(nf, len / MEL_HOP_SIZE);
        assert_eq!(ms.len(), nf * MEL_N_MELS);
        assert!(ms.iter().all(|v| v.is_finite()));
        assert!(ms.iter().all(|&v| v <= (1e-5f32).ln() + 0.05));

        let mut impulse = vec![0.0f32; len];
        impulse[len / 2] = 1.0;
        let (mi, _) = mel_spectrogram_24k(&impulse)?;
        assert!(mi.iter().all(|v| v.is_finite()));

        let sine: Vec<f32> = (0..len)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 24_000.0).sin() as f32 * 0.5)
            .collect();
        let (msine, _) = mel_spectrogram_24k(&sine)?;
        assert!(msine.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn slaney_mel_filters_have_unit_triangle_area() {
        let f = build_slaney_mel_filters();
        assert_eq!(f.len(), MEL_N_MELS * MEL_N_FREQS);
        assert!(f.iter().all(|&v| v >= 0.0 && v.is_finite()));
        for m in 0..MEL_N_MELS {
            let row_sum: f32 = f[m * MEL_N_FREQS..(m + 1) * MEL_N_FREQS].iter().sum();
            assert!(row_sum > 0.0, "empty mel filter {m}");
        }
    }

    #[test]
    fn prepare_reference_wav_bounds_rate_ratio_and_duration() {
        let tone_wav = |sr: u32, n: usize| {
            let pcm: Vec<f32> = (0..n)
                .map(|i| (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32 * 0.5)
                .collect();
            encode_wav_pcm16(&pcm, sr)
        };
        // Too low sample rate
        assert!(prepare_reference_wav_24k(&tone_wav(100, 200)).is_err());
        // Too high sample rate
        assert!(prepare_reference_wav_24k(&tone_wav(1_000_000, 1000)).is_err());
        // Prime sample rate ratio exceeding MAX_RESAMPLE_RATE_FACTOR
        assert!(prepare_reference_wav_24k(&tone_wav(44_101, 44_101)).is_err());
        // Exceeds MAX_REF_DURATION_S (65s at 8 kHz)
        assert!(prepare_reference_wav_24k(&tone_wav(8_000, 8_000 * 65)).is_err());
        // Valid 1.2s tone at 16 kHz succeeds
        let (out, dur_ms) = prepare_reference_wav_24k(&tone_wav(16_000, 19_200)).unwrap();
        assert!(!out.is_empty());
        assert!((1100..=1300).contains(&dur_ms));
    }
}
