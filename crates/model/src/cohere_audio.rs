//! Pure-Rust audio loader (WAV) and Cohere ASR v2 log-mel spectrogram frontend.
//!
//! Matches `CohereAsrFeatureExtractor` (`sampling_rate=16000, n_fft=512, win_length=400,
//! hop_length=160, feature_size=128, preemphasis=0.97, log_zero_guard=2^-24,
//! per-mel-bin unbiased (x - mean) / (std + 1e-5) normalization`).

use anyhow::{bail, Context, Result};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1; // 257
pub const PREEMPHASIS: f32 = 0.97;
pub const LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24
pub const NORM_EPS: f32 = 1e-5;
pub const MAX_CLIP_SAMPLES: usize = 35 * SAMPLE_RATE as usize; // 35s
pub const OVERLAP_SEARCH_SAMPLES: usize = 5 * SAMPLE_RATE as usize; // 5s
pub const MIN_ENERGY_WIN_SAMPLES: usize = 1600; // 100ms

/// Load a WAV file as mono `f32` PCM resampled to 16 kHz (`[-1.0, 1.0]`).
pub fn load_wav_16k_mono(path: &Path) -> Result<(Vec<f32>, f64)> {
    let bytes = std::fs::read(path).with_context(|| format!("read audio {}", path.display()))?;
    decode_audio_16k_mono(&bytes)
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn sniff_audio_ext(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return "wav";
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return "m4a";
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        return "ogg";
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        return "flac";
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"\x1a\x45\xdf\xa3" {
        return "webm";
    }
    if (bytes.len() >= 3 && &bytes[0..3] == b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
    {
        return "mp3";
    }
    "bin"
}

fn make_temp_path(ext: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("lunatic-asr-{}-{n}.{ext}", std::process::id()))
}

/// Decode any audio payload (WAV natively in pure Rust; MP3, M4A/MP4 incl. AAC & AMR-NB,
/// OGG/Opus, FLAC, WebM via `ffmpeg` or macOS `afconvert`) into 16 kHz mono `f32` PCM.
pub fn decode_audio_16k_mono(bytes: &[u8]) -> Result<(Vec<f32>, f64)> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_16k_mono(bytes);
    }
    if bytes.is_empty() {
        bail!("empty audio payload");
    }

    // Write to a seekable temp file so non-faststart MP4/M4A (moov at EOF, e.g. Android MediaRecorder)
    // decodes cleanly in both ffmpeg and macOS afconvert.
    let ext = sniff_audio_ext(bytes);
    let in_path = make_temp_path(ext);
    std::fs::write(&in_path, bytes).with_context(|| format!("write temp audio {}", in_path.display()))?;
    let _in_guard = TempFileGuard(in_path.clone());

    let mut errs: Vec<String> = Vec::new();

    // 1. Try `ffmpeg` (handles MP3, M4A/AAC, M4A/AMR-NB, OGG/Opus, WebM, FLAC on Linux & macOS).
    match Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&in_path)
        .args(["-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"])
        .output()
    {
        Ok(out) if out.status.success() && out.stdout.len() >= 2 => {
            let n = out.stdout.len() / 2;
            let mut pcm = Vec::with_capacity(n);
            for chunk in out.stdout.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f32;
                pcm.push(s * (1.0 / 32768.0));
            }
            let dur = pcm.len() as f64 / SAMPLE_RATE as f64;
            return Ok((pcm, dur));
        }
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
            errs.push(format!("ffmpeg: {}", if msg.is_empty() { "empty output" } else { &msg }));
        }
        Err(e) => errs.push(format!("ffmpeg unavailable: {e}")),
    }

    // 2. macOS built-in fallback: `/usr/bin/afconvert` (handles M4A/AAC, M4A/AMR-NB, MP3, CAF, AIFF).
    #[cfg(target_os = "macos")]
    {
        let out_path = make_temp_path("wav");
        let _out_guard = TempFileGuard(out_path.clone());
        match Command::new("/usr/bin/afconvert")
            .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
            .arg(&in_path)
            .arg(&out_path)
            .output()
        {
            Ok(out) if out.status.success() => {
                if let Ok(wav_bytes) = std::fs::read(&out_path) {
                    if let Ok(res) = decode_wav_16k_mono(&wav_bytes) {
                        return Ok(res);
                    }
                }
                errs.push("afconvert produced unreadable WAV".to_string());
            }
            Ok(out) => {
                let msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
                errs.push(format!("afconvert: {}", if msg.is_empty() { "failed" } else { &msg }));
            }
            Err(e) => errs.push(format!("afconvert unavailable: {e}")),
        }
    }

    bail!(
        "unsupported non-WAV audio ({ext}); install `ffmpeg` to decode MP3/M4A/OGG/Opus/WebM ({})",
        errs.join("; ")
    )
}

pub fn decode_wav_16k_mono(bytes: &[u8]) -> Result<(Vec<f32>, f64)> {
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
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE) embeds SubFormat at offset 24
            if audio_fmt == 0xFFFE && body.len() >= 26 {
                audio_fmt = u16::from_le_bytes(body[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            data_slice = Some(body);
        }
        off = body_start.saturating_add(sz + (sz & 1));
    }

    let data = data_slice.context("WAV missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        bail!("WAV missing valid fmt chunk");
    }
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
                    let s = i16::from_le_bytes([data[i], data[i + 1]]) as f32;
                    sum += s * (1.0 / 32768.0);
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
                    let raw = (data[i] as i32) | ((data[i + 1] as i32) << 8) | (((data[i + 2] as i8) as i32) << 16);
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
                    let s = i32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as f32;
                    sum += s * (1.0 / 2_147_483_648.0);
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

    let duration_s = mono.len() as f64 / sample_rate as f64;
    if sample_rate == SAMPLE_RATE {
        return Ok((mono, duration_s));
    }
    let mut g = sample_rate as u64;
    let mut b_gcd = SAMPLE_RATE as u64;
    while b_gcd != 0 {
        let t = g % b_gcd;
        g = b_gcd;
        b_gcd = t;
    }
    let max_rate = (sample_rate as u64 / g).max(SAMPLE_RATE as u64 / g);
    // Use Kaiser-windowed polyphase sinc resampling for standard sample rates (48/44.1/96 kHz, etc.)
    // so ultrasonic mic noise does not alias into the speech band.
    if max_rate <= 1024 {
        let resampled = crate::qwen3_tts_audio::resample_poly_f32(&mono, sample_rate, SAMPLE_RATE);
        return Ok((resampled, duration_s));
    }
    // Fallback linear resample only for pathological non-standard prime rates.
    let out_len = ((mono.len() as u64 * SAMPLE_RATE as u64) / sample_rate as u64).max(1) as usize;
    let ratio = sample_rate as f64 / SAMPLE_RATE as f64;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos as usize).min(mono.len().saturating_sub(1));
        let frac = (src_pos - idx as f64) as f32;
        let a = mono[idx];
        let b = mono[(idx + 1).min(mono.len().saturating_sub(1))];
        resampled.push(a + (b - a) * frac);
    }
    Ok((resampled, duration_s))
}

/// Split long audio (>30s) at energy-based quiet boundaries into chunks <=35s.
pub fn split_audio_chunks(pcm: &[f32]) -> Vec<&[f32]> {
    let fast_thresh = MAX_CLIP_SAMPLES - OVERLAP_SEARCH_SAMPLES; // 30s
    if pcm.len() <= fast_thresh {
        return vec![pcm];
    }
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < pcm.len() {
        if idx + MAX_CLIP_SAMPLES >= pcm.len() {
            chunks.push(&pcm[idx..]);
            break;
        }
        let search_start = (idx + MAX_CLIP_SAMPLES).saturating_sub(OVERLAP_SEARCH_SAMPLES).max(idx);
        let search_end = (idx + MAX_CLIP_SAMPLES).min(pcm.len());
        let seg = &pcm[search_start..search_end];
        let split = if seg.len() <= MIN_ENERGY_WIN_SAMPLES {
            (search_start + search_end) / 2
        } else {
            let mut min_e = f32::INFINITY;
            let mut best = search_start;
            let upper = seg.len() - MIN_ENERGY_WIN_SAMPLES;
            let mut i = 0usize;
            while i < upper {
                let w = &seg[i..i + MIN_ENERGY_WIN_SAMPLES];
                let mut sum_sq = 0.0f32;
                for &v in w {
                    sum_sq += v * v;
                }
                if sum_sq < min_e {
                    min_e = sum_sq;
                    best = search_start + i;
                }
                i += MIN_ENERGY_WIN_SAMPLES;
            }
            best
        };
        let split = split.max(idx + 1).min(pcm.len());
        chunks.push(&pcm[idx..split]);
        idx = split;
    }
    chunks
}

/// Precomputed Cohere ASR mel frontend (FFT twiddles + Hann window + sparse `[128, 257]` mel filterbank).
pub struct MelFrontend {
    window_padded: [f32; N_FFT],
    mel_fb: Vec<f32>, // [N_MELS * N_FREQ_BINS]
    mel_ranges: [(u16, u16); N_MELS],
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
    bit_rev_256: [u8; N_FFT / 2],
}

impl MelFrontend {
    /// Build from optional safetensors `preprocessor.featurizer.fb` `[128*257]` and `window` `[400]`.
    pub fn new(fb_opt: Option<Vec<f32>>, win_opt: Option<Vec<f32>>) -> Self {
        let mut window_padded = [0.0f32; N_FFT];
        let pad_left = (N_FFT - WIN_LENGTH) / 2; // 56
        if let Some(w) = win_opt.filter(|w| w.len() == WIN_LENGTH) {
            window_padded[pad_left..pad_left + WIN_LENGTH].copy_from_slice(&w);
        } else {
            // Symmetric Hann window (periodic=False)
            for i in 0..WIN_LENGTH {
                let v = 0.5 * (1.0 - (2.0 * PI * i as f32 / (WIN_LENGTH - 1) as f32).cos());
                window_padded[pad_left + i] = v;
            }
        }
        let mel_fb = match fb_opt {
            Some(fb) if fb.len() == N_MELS * N_FREQ_BINS => fb,
            _ => build_slaney_mel_fb(),
        };
        let mut mel_ranges = [(0u16, 0u16); N_MELS];
        for m in 0..N_MELS {
            let row = &mel_fb[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
            let mut s = N_FREQ_BINS;
            let mut e = 0usize;
            for b in 0..N_FREQ_BINS {
                if row[b] != 0.0 {
                    if s == N_FREQ_BINS { s = b; }
                    e = b + 1;
                }
            }
            mel_ranges[m] = if s < e { (s as u16, e as u16) } else { (0, 0) };
        }

        // Precompute radix-2 bit-reversal and twiddle factors for N_FFT/2 = 256 real-to-complex FFT
        let mut bit_rev_256 = [0u8; N_FFT / 2];
        let log2n2 = (N_FFT / 2).trailing_zeros();
        for (i, slot) in bit_rev_256.iter_mut().enumerate() {
            *slot = (i as u32).reverse_bits().wrapping_shr(32 - log2n2) as u8;
        }
        let mut tw_re = Vec::with_capacity(N_FFT);
        let mut tw_im = Vec::with_capacity(N_FFT);
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let ang = -2.0 * std::f64::consts::PI / len as f64;
            for k in 0..half {
                let a = ang * k as f64;
                tw_re.push(a.cos() as f32);
                tw_im.push(a.sin() as f32);
            }
            len <<= 1;
        }
        Self {
            window_padded,
            mel_fb,
            mel_ranges,
            tw_re,
            tw_im,
            bit_rev_256,
        }
    }

    /// Hann window with the centred zero pad (`[N_FFT]`), as uploaded for the CUDA GPU log-mel kernel.
    pub fn window_padded(&self) -> &[f32; N_FFT] {
        &self.window_padded
    }

    /// Mel filterbank `[N_MELS * N_FREQ_BINS]` and per-mel nonzero `(start, end)` ranges.
    pub fn mel_filterbank(&self) -> (&[f32], &[(u16, u16); N_MELS]) {
        (&self.mel_fb, &self.mel_ranges)
    }

    /// Tables for the CUDA GPU log-mel kernel (`diar_mel_f16`): 256-point complex FFT twiddles
    /// (`re`, `im`; 255 each for stages `len = 2..=256`), 256-entry bit reversal (`u16`), and the
    /// `W_512^k` unpack twiddles for bins `0..=N_FFT/2` (`re`, `im`; 257 each).
    pub fn rfft_tables(&self) -> (Vec<f32>, Vec<f32>, Vec<u16>, Vec<f32>, Vec<f32>) {
        let tw_re = self.tw_re[..255].to_vec();
        let tw_im = self.tw_im[..255].to_vec();
        let bitrev: Vec<u16> = self.bit_rev_256.iter().map(|&b| b as u16).collect();
        let mut up_re = vec![0.0f32; N_FREQ_BINS];
        let mut up_im = vec![0.0f32; N_FREQ_BINS];
        // Stage-512 twiddles live at `tw_re[255 + k]` for k = 0..=255 (`exp(-2*pi*i*k/512)`).
        up_re[..N_FFT / 2].copy_from_slice(&self.tw_re[255..255 + N_FFT / 2]);
        up_im[..N_FFT / 2].copy_from_slice(&self.tw_im[255..255 + N_FFT / 2]);
        up_re[N_FFT / 2] = -1.0;
        up_im[N_FFT / 2] = 0.0;
        (tw_re, tw_im, bitrev, up_re, up_im)
    }

    #[cfg(test)]
    fn mel_frame_f64_oracle(&self, frame: &[f32], out_row: &mut [f32]) {
        let mut power = [0.0f64; N_FREQ_BINS];
        for (k, pk) in power.iter_mut().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for n in 0..N_FFT {
                let x = frame[n] as f64 * self.window_padded[n] as f64;
                let a = ang * n as f64;
                re += x * a.cos();
                im += x * a.sin();
            }
            *pk = re * re + im * im;
        }
        for m in 0..N_MELS {
            let (sb, eb) = self.mel_ranges[m];
            let fb_row = &self.mel_fb[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
            let mut acc = 0.0f64;
            for b in sb as usize..eb as usize {
                acc += fb_row[b] as f64 * power[b];
            }
            out_row[m] = ((acc + LOG_ZERO_GUARD as f64).ln()) as f32;
        }
    }

    #[inline]
    fn mel_frame_real_256_scalar(&self, frame: &[f32], out_row: &mut [f32]) {
        const N2: usize = N_FFT / 2;
        let mut re = [0.0f32; N2];
        let mut im = [0.0f32; N2];
        for i in 0..N2 {
            let j2 = (self.bit_rev_256[i] as usize) * 2;
            re[i] = frame[j2] * self.window_padded[j2];
            im[i] = frame[j2 + 1] * self.window_padded[j2 + 1];
        }
        let mut tw_off = 0usize;
        let mut len = 2usize;
        while len <= N2 {
            let half = len / 2;
            let mut i = 0usize;
            while i < N2 {
                for k in 0..half {
                    let wr = self.tw_re[tw_off + k];
                    let wi = self.tw_im[tw_off + k];
                    let u_re = re[i + k];
                    let u_im = im[i + k];
                    let b_re = re[i + k + half];
                    let b_im = im[i + k + half];
                    let v_re = b_re * wr - b_im * wi;
                    let v_im = b_re * wi + b_im * wr;
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + half] = u_re - v_re;
                    im[i + k + half] = u_im - v_im;
                }
                i += len;
            }
            tw_off += half;
            len <<= 1;
        }
        let mut power = [0.0f32; N_FREQ_BINS];
        let dc = re[0] + im[0];
        let nyq = re[0] - im[0];
        power[0] = dc * dc;
        power[N2] = nyq * nyq;
        for k in 1..N2 {
            let nk = N2 - k;
            let er = 0.5 * (re[k] + re[nk]);
            let ei = 0.5 * (im[k] - im[nk]);
            let or_ = 0.5 * (im[k] + im[nk]);
            let oi = 0.5 * (re[nk] - re[k]);
            let wr = self.tw_re[255 + k];
            let wi = self.tw_im[255 + k];
            let xr = er + (or_ * wr - oi * wi);
            let xi = ei + (or_ * wi + oi * wr);
            power[k] = xr * xr + xi * xi;
        }
        for m in 0..N_MELS {
            let (sb, eb) = self.mel_ranges[m];
            let fb_row = &self.mel_fb[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
            let mut acc = 0.0f32;
            for b in sb as usize..eb as usize {
                acc += fb_row[b] * power[b];
            }
            out_row[m] = (acc + LOG_ZERO_GUARD).ln();
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mel_frame_real_256_avx2(&self, frame: &[f32], out_row: &mut [f32]) {
        use std::arch::x86_64::*;
        const N2: usize = N_FFT / 2;
        let mut re = [0.0f32; N2];
        let mut im = [0.0f32; N2];
        for i in 0..N2 {
            let j2 = (self.bit_rev_256[i] as usize) * 2;
            re[i] = frame[j2] * self.window_padded[j2];
            im[i] = frame[j2 + 1] * self.window_padded[j2 + 1];
        }
        let mut tw_off = 0usize;
        let mut len = 2usize;
        while len <= 8 {
            let half = len / 2;
            let mut i = 0usize;
            while i < N2 {
                for k in 0..half {
                    let wr = self.tw_re[tw_off + k];
                    let wi = self.tw_im[tw_off + k];
                    let u_re = re[i + k];
                    let u_im = im[i + k];
                    let b_re = re[i + k + half];
                    let b_im = im[i + k + half];
                    let v_re = b_re.mul_add(wr, -(b_im * wi));
                    let v_im = b_re.mul_add(wi, b_im * wr);
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + half] = u_re - v_re;
                    im[i + k + half] = u_im - v_im;
                }
                i += len;
            }
            tw_off += half;
            len <<= 1;
        }
        unsafe {
            let tw_re_p = self.tw_re.as_ptr();
            let tw_im_p = self.tw_im.as_ptr();
            let re_p = re.as_mut_ptr();
            let im_p = im.as_mut_ptr();
            while len <= N2 {
                let half = len / 2;
                let mut i = 0usize;
                while i < N2 {
                    let mut k = 0usize;
                    while k < half {
                        let wr = _mm256_loadu_ps(tw_re_p.add(tw_off + k));
                        let wi = _mm256_loadu_ps(tw_im_p.add(tw_off + k));
                        let ur = _mm256_loadu_ps(re_p.add(i + k));
                        let ui = _mm256_loadu_ps(im_p.add(i + k));
                        let br = _mm256_loadu_ps(re_p.add(i + k + half));
                        let bi = _mm256_loadu_ps(im_p.add(i + k + half));
                        let vr = _mm256_fmsub_ps(br, wr, _mm256_mul_ps(bi, wi));
                        let vi = _mm256_fmadd_ps(br, wi, _mm256_mul_ps(bi, wr));
                        _mm256_storeu_ps(re_p.add(i + k), _mm256_add_ps(ur, vr));
                        _mm256_storeu_ps(im_p.add(i + k), _mm256_add_ps(ui, vi));
                        _mm256_storeu_ps(re_p.add(i + k + half), _mm256_sub_ps(ur, vr));
                        _mm256_storeu_ps(im_p.add(i + k + half), _mm256_sub_ps(ui, vi));
                        k += 8;
                    }
                    i += len;
                }
                tw_off += half;
                len <<= 1;
            }
        }
        let mut power = [0.0f32; N_FREQ_BINS];
        let dc = re[0] + im[0];
        let nyq = re[0] - im[0];
        power[0] = dc * dc;
        power[N2] = nyq * nyq;
        for k in 1..N2 {
            let nk = N2 - k;
            let er = 0.5 * (re[k] + re[nk]);
            let ei = 0.5 * (im[k] - im[nk]);
            let or_ = 0.5 * (im[k] + im[nk]);
            let oi = 0.5 * (re[nk] - re[k]);
            let wr = self.tw_re[255 + k];
            let wi = self.tw_im[255 + k];
            let xr = er + or_.mul_add(wr, -(oi * wi));
            let xi = ei + or_.mul_add(wi, oi * wr);
            power[k] = xr.mul_add(xr, xi * xi);
        }
        unsafe {
            let pow_p = power.as_ptr();
            for m in 0..N_MELS {
                let (sb, eb) = (self.mel_ranges[m].0 as usize, self.mel_ranges[m].1 as usize);
                let fb_p = self.mel_fb.as_ptr().add(m * N_FREQ_BINS);
                let mut b = sb;
                let mut vacc = _mm256_setzero_ps();
                while b + 8 <= eb {
                    let vf = _mm256_loadu_ps(fb_p.add(b));
                    let vp = _mm256_loadu_ps(pow_p.add(b));
                    vacc = _mm256_fmadd_ps(vf, vp, vacc);
                    b += 8;
                }
                let hi = _mm256_extractf128_ps(vacc, 1);
                let lo = _mm256_castps256_ps128(vacc);
                let s4 = _mm_add_ps(lo, hi);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                let mut acc = _mm_cvtss_f32(s1);
                while b < eb {
                    acc = (*fb_p.add(b)).mul_add(*pow_p.add(b), acc);
                    b += 1;
                }
                out_row[m] = (acc + LOG_ZERO_GUARD).ln();
            }
        }
    }

    #[inline]
    fn mel_frame_fast(&self, frame: &[f32], out_row: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { self.mel_frame_real_256_avx2(frame, out_row) };
            return;
        }
        self.mel_frame_real_256_scalar(frame, out_row);
    }

    /// Compute raw (unnormalized) log-mel spectrogram `[n_frames, 128]` (used by streaming models like Nemotron 3.5 ASR).
    pub fn extract_raw(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        self.extract_impl(pcm, false)
    }

    /// Compute normalized log-mel spectrogram `[n_frames, 128]` (row-major, `n_frames = pcm.len() / 160`).
    pub fn extract(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        self.extract_impl(pcm, true)
    }

    /// Raw log-mel frames `frame0 .. frame0 + n_frames` only, `[k, 128]` row-major: identical to the same rows of
    /// `extract_raw(pcm).0`. Pre-emphasis and the centred zero pad refer to the whole `pcm`. Frames past the end
    /// are dropped, so the result holds `min(frame0 + n_frames, mel_frame_count(pcm.len())) - frame0` rows (none
    /// when `frame0` is at or past the end).
    pub fn extract_raw_frames(&self, pcm: &[f32], frame0: usize, n_frames: usize) -> Vec<f32> {
        let total = mel_frame_count(pcm.len());
        if frame0 >= total {
            return Vec::new();
        }
        let n = n_frames.min(total - frame0);
        if n == 0 {
            return Vec::new();
        }
        // Frame f reads padded[f * HOP .. f * HOP + N_FFT].
        let seg = padded_segment(pcm, frame0 * HOP_LENGTH, (n - 1) * HOP_LENGTH + N_FFT);
        let mut mel = vec![0.0f32; n * N_MELS];
        self.mel_frames(&seg, &mut mel);
        mel
    }

    /// Log-mel rows for consecutive frames, one per `N_MELS` of `mel`; frame `i` reads `padded[i * HOP ..][..N_FFT]`.
    fn mel_frames(&self, padded: &[f32], mel: &mut [f32]) {
        let n_frames = mel.len() / N_MELS;
        let n_threads = if n_frames >= 256 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
        } else {
            1
        };
        if n_threads <= 1 {
            for lf in 0..n_frames {
                let start = lf * HOP_LENGTH;
                self.mel_frame_fast(
                    &padded[start..start + N_FFT],
                    &mut mel[lf * N_MELS..(lf + 1) * N_MELS],
                );
            }
            return;
        }
        let chunk = n_frames.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rest = mel;
            for tid in 0..n_threads {
                let f0 = tid * chunk;
                if f0 >= n_frames {
                    break;
                }
                let cnt = chunk.min(n_frames - f0);
                let (dst, tail) = rest.split_at_mut(cnt * N_MELS);
                rest = tail;
                s.spawn(move || {
                    for lf in 0..cnt {
                        let start = (f0 + lf) * HOP_LENGTH;
                        self.mel_frame_fast(
                            &padded[start..start + N_FFT],
                            &mut dst[lf * N_MELS..(lf + 1) * N_MELS],
                        );
                    }
                });
            }
        });
    }

    fn extract_impl(&self, pcm: &[f32], normalize: bool) -> (Vec<f32>, usize) {
        let n_frames = mel_frame_count(pcm.len());
        if n_frames == 0 {
            return (Vec::new(), 0);
        }
        let padded = padded_segment(pcm, 0, pcm.len() + N_FFT);
        let mut mel = vec![0.0f32; n_frames * N_MELS];
        self.mel_frames(&padded, &mut mel);

        if !normalize {
            return (mel, n_frames);
        }
        // Per-mel-bin normalization over valid frames `0..n_frames` (unbiased variance: / (n_frames - 1))
        let denom_var = (n_frames.saturating_sub(1)).max(1) as f64;
        for m in 0..N_MELS {
            let mut sum = 0.0f64;
            for f in 0..n_frames {
                sum += mel[f * N_MELS + m] as f64;
            }
            let mean = sum / n_frames as f64;
            let mut var_sum = 0.0f64;
            for f in 0..n_frames {
                let d = mel[f * N_MELS + m] as f64 - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / ((var_sum / denom_var).sqrt() + NORM_EPS as f64);
            for f in 0..n_frames {
                let x = mel[f * N_MELS + m] as f64;
                mel[f * N_MELS + m] = ((x - mean) * inv_std) as f32;
            }
        }
        (mel, n_frames)
    }
}

/// Number of log-mel frames `MelFrontend::extract_raw` returns for `n_samples` samples (`n_samples / 160`).
pub fn mel_frame_count(n_samples: usize) -> usize {
    n_samples / HOP_LENGTH
}

/// `len` values of the pre-emphasised, centre-padded signal (`N_FFT / 2` zeros each side) starting at `start`.
/// Position `p` holds `pcm[p - 256] - PREEMPHASIS * pcm[p - 257]` (just `pcm[0]` for the first sample, 0 outside `pcm`).
fn padded_segment(pcm: &[f32], start: usize, len: usize) -> Vec<f32> {
    let pad = N_FFT / 2;
    let mut out = vec![0.0f32; len];
    for (k, o) in out.iter_mut().enumerate() {
        let Some(i) = (start + k).checked_sub(pad) else { continue };
        if i >= pcm.len() { break; }
        *o = if i == 0 { pcm[0] } else { pcm[i] - PREEMPHASIS * pcm[i - 1] };
    }
    out
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

fn build_slaney_mel_fb() -> Vec<f32> {
    let f_max = SAMPLE_RATE as f64 / 2.0;
    let m_min = hz_to_mel_slaney(0.0);
    let m_max = hz_to_mel_slaney(f_max);
    let mut mel_pts = Vec::with_capacity(N_MELS + 2);
    for i in 0..N_MELS + 2 {
        let m = m_min + (m_max - m_min) * (i as f64 / (N_MELS + 1) as f64);
        mel_pts.push(mel_to_hz_slaney(m));
    }
    let mut fft_freqs = Vec::with_capacity(N_FREQ_BINS);
    for b in 0..N_FREQ_BINS {
        fft_freqs.push(b as f64 * (f_max / (N_FREQ_BINS - 1) as f64));
    }
    let mut fb = vec![0.0f32; N_MELS * N_FREQ_BINS];
    for m in 0..N_MELS {
        let f_lo = mel_pts[m];
        let f_mid = mel_pts[m + 1];
        let f_hi = mel_pts[m + 2];
        let enorm = 2.0 / (f_hi - f_lo);
        for b in 0..N_FREQ_BINS {
            let f = fft_freqs[b];
            let up = (f - f_lo) / (f_mid - f_lo);
            let dn = (f_hi - f) / (f_hi - f_mid);
            let w = up.min(dn).max(0.0) * enorm;
            fb[m * N_FREQ_BINS + b] = w as f32;
        }
    }
    fb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(samples: &[i16], sr: u32, ch: u16) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * ch as u32 * 2).to_le_bytes());
        out.extend_from_slice(&(ch * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_decode_stereo_downmix_and_mel_shape() {
        let mut stereo = Vec::with_capacity(3200 * 2);
        for i in 0..3200 {
            let v = ((i as f32 * 0.1).sin() * 10_000.0) as i16;
            stereo.push(v);
            stereo.push(v);
        }
        let wav = make_pcm16_wav(&stereo, 16_000, 2);
        let (pcm, dur) = decode_wav_16k_mono(&wav).unwrap();
        assert_eq!(pcm.len(), 3200);
        assert!((dur - 0.2).abs() < 1e-6);

        let fe = MelFrontend::new(None, None);
        let (mel, n_frames) = fe.extract(&pcm);
        assert_eq!(n_frames, 3200 / HOP_LENGTH);
        assert_eq!(mel.len(), n_frames * N_MELS);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn energy_chunking_splits_over_30s() {
        let short = vec![0.01f32; 16_000 * 10];
        assert_eq!(split_audio_chunks(&short).len(), 1);
        let long = vec![0.01f32; 16_000 * 45];
        let chunks = split_audio_chunks(&long);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks.iter().map(|c| c.len()).sum::<usize>(), long.len());
    }

    #[test]
    fn real_fft_256_matches_scalar_512_oracle() {
        let fe = MelFrontend::new(None, None);
        let mut cases: Vec<[f32; N_FFT]> = Vec::new();
        // Impulses at even & odd windowed positions, DC, Nyquist, and multi-harmonic waveform.
        for pos in [56usize, 57, 200, 201, 455] {
            let mut f = [0.0f32; N_FFT];
            f[pos] = 1.0;
            cases.push(f);
        }
        cases.push([0.5f32; N_FFT]);
        let mut nyq = [0.0f32; N_FFT];
        for (i, v) in nyq.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.4 } else { -0.4 };
        }
        cases.push(nyq);
        let mut speech = [0.0f32; N_FFT];
        for (i, v) in speech.iter_mut().enumerate() {
            let t = i as f32;
            *v = 0.35 * (t * 0.071).sin() + 0.22 * (t * 0.313).cos() + 0.11 * (t * 1.17).sin();
        }
        cases.push(speech);

        let mut want = [0.0f32; N_MELS];
        let mut got = [0.0f32; N_MELS];
        let mut got_scalar = [0.0f32; N_MELS];
        for (ci, frame) in cases.iter().enumerate() {
            fe.mel_frame_f64_oracle(frame, &mut want);
            fe.mel_frame_fast(frame, &mut got);
            fe.mel_frame_real_256_scalar(frame, &mut got_scalar);
            for m in 0..N_MELS {
                for (tag, val) in [("fast", got[m]), ("scalar256", got_scalar[m])] {
                    let d = (val - want[m]).abs();
                    let tol = if want[m] > -8.0 { 2e-5 } else if want[m] > -12.0 { 1e-4 } else { 1e-3 };
                    assert!(
                        d <= tol,
                        "case {ci} bin {m} ({tag}): got {val} vs want {} (diff {d:e} > {tol:e})",
                        want[m]
                    );
                }
            }
        }
    }

    #[test]
    fn decode_audio_handles_wav_and_m4a() {
        let samples: Vec<i16> = (0..4000)
            .map(|i| ((i as f32 * 0.15).sin() * 12_000.0) as i16)
            .collect();
        let wav = make_pcm16_wav(&samples, 16_000, 1);
        let (pcm, dur) = decode_audio_16k_mono(&wav).unwrap();
        assert_eq!(pcm.len(), 4000);
        assert!((dur - 0.25).abs() < 1e-6);

        // If macOS afconvert is available, encode to M4A/AAC and decode back via decode_audio_16k_mono.
        #[cfg(target_os = "macos")]
        {
            let wav_p = make_temp_path("wav");
            let m4a_p = make_temp_path("m4a");
            let _g1 = TempFileGuard(wav_p.clone());
            let _g2 = TempFileGuard(m4a_p.clone());
            std::fs::write(&wav_p, &wav).unwrap();
            let status = Command::new("/usr/bin/afconvert")
                .args(["-f", "m4af", "-d", "aac"])
                .arg(&wav_p)
                .arg(&m4a_p)
                .status();
            if matches!(status, Ok(s) if s.success()) {
                let m4a_bytes = std::fs::read(&m4a_p).unwrap();
                assert_eq!(sniff_audio_ext(&m4a_bytes), "m4a");
                let (pcm2, dur2) = decode_audio_16k_mono(&m4a_bytes).unwrap();
                assert!(pcm2.len() >= 3000, "decoded M4A too short: {}", pcm2.len());
                assert!(dur2 > 0.18 && dur2 < 0.45, "unexpected M4A duration: {dur2}");
            }
        }
    }

    #[test]
    fn wav_resample_48k_to_16k_rejects_aliased_ultrasonic_tone() {
        let sr = 48_000u32;
        let n = sr as usize / 2; // 0.5 s
        // 14 kHz is above 16 kHz Nyquist (8 kHz) and would alias to 2 kHz under linear decimation.
        let high: Vec<i16> = (0..n)
            .map(|i| ((2.0 * PI * 14_000.0 * i as f32 / sr as f32).sin() * 20_000.0) as i16)
            .collect();
        let (pcm_high, dur) = decode_wav_16k_mono(&make_pcm16_wav(&high, sr, 1)).unwrap();
        assert!((dur - 0.5).abs() < 1e-6);
        assert_eq!(pcm_high.len(), 8_000);
        // Interior samples (away from filter edge transient) must be strongly attenuated (>40 dB).
        let mid_rms = crate::qwen3_tts_audio::rms_f32(&pcm_high[200..7_800]);
        assert!(mid_rms < 0.005, "expected ultrasonic tone to be filtered out, got rms={mid_rms}");

        // In-band 1 kHz speech-band tone must pass through intact.
        let low: Vec<i16> = (0..n)
            .map(|i| ((2.0 * PI * 1_000.0 * i as f32 / sr as f32).sin() * 20_000.0) as i16)
            .collect();
        let (pcm_low, _) = decode_wav_16k_mono(&make_pcm16_wav(&low, sr, 1)).unwrap();
        let low_rms = crate::qwen3_tts_audio::rms_f32(&pcm_low[200..7_800]);
        let expected_rms = (20_000.0 / 32_768.0) / 2.0f32.sqrt();
        assert!(
            (low_rms - expected_rms).abs() < 0.01,
            "in-band 1 kHz tone degraded: got rms={low_rms}, expected ~{expected_rms}"
        );
    }
}
