//! Output mastering (`caramel.py`'s `_master_audio`): 72 Hz high-pass, +1 dB presence at
//! 2.7 kHz, an optional Opus round trip through `ffmpeg` as "voice conditioning", and
//! −16 LUFS normalisation with a smooth true-peak limiter.

use super::dsp::{butter_highpass, gaussian_filter1d, integrated_loudness, lfilter, minimum_filter1d, sosfilt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const TARGET_LUFS: f64 = -16.0;

/// `ffmpeg` on PATH or in `/opt/homebrew/bin`, unless `LUNATIC_CARAMEL_NO_FFMPEG=1`.
pub fn find_ffmpeg() -> Option<PathBuf> {
    if std::env::var_os("LUNATIC_CARAMEL_NO_FFMPEG").as_deref() == Some(std::ffi::OsStr::new("1")) {
        return None;
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let p = dir.join("ffmpeg");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let brew = Path::new("/opt/homebrew/bin/ffmpeg");
    brew.is_file().then(|| brew.to_path_buf())
}

/// Master one utterance. `ffmpeg` (when given) encodes to Opus VoIP 48k VBR and decodes back.
pub fn master_audio(audio: &[f32], rate: u32, target_lufs: f64, ffmpeg: Option<&Path>) -> Vec<f32> {
    let rate = rate as f64;
    let mut y: Vec<f64> = audio.iter().map(|&v| v as f64).collect();
    if y.iter().fold(0.0f64, |m, v| m.max(v.abs())) < 0.001 {
        return y.iter().map(|&v| v as f32).collect();
    }
    // 2nd-order high-pass at 72 Hz.
    y = sosfilt(&butter_highpass(2, 72.0, rate).expect("valid cutoff"), &y);
    // Presence: +1 dB, Q 0.8 at 2.7 kHz.
    let w = 2.0 * std::f64::consts::PI * 2700.0 / rate;
    let a = 10f64.powf(1.0 / 40.0);
    let alpha = w.sin() / 1.6;
    let mid = -2.0 * w.cos();
    y = lfilter(&[1.0 + alpha * a, mid, 1.0 - alpha * a], &[1.0 + alpha / a, mid, 1.0 - alpha / a], &y);
    // Voice conditioning: Opus round trip.
    if let Some(ff) = ffmpeg {
        let scale = (0.80 / y.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9)).min(1.0);
        let pcm: Vec<u8> = y.iter().flat_map(|v| ((v * scale) as f32).to_le_bytes()).collect();
        let enc_args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "-",
            "-c:a", "libopus", "-application", "voip", "-b:a", "48k", "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"];
        let dec_args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-f", "ogg", "-c:a", "libopus", "-i", "-",
            "-f", "f32le", "-ar", "48000", "-ac", "1", "-"];
        if let Some(decoded) = run_ffmpeg_roundtrip(ff, &enc_args, &dec_args, &pcm) {
            let samples: Vec<f64> = decoded.chunks_exact(4).take(y.len()).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64 / scale).collect();
            if samples.len() == y.len() {
                y = samples;
            }
        }
    }
    // Single-gain normalisation with a smooth limiter (reference algorithm).
    let before = integrated_loudness(&pad_block(&y, rate), rate as u32);
    let mut gain = if before.is_finite() && before > -55.0 { (-16.0 + (target_lufs + 16.0)) - before } else { 0.0 };
    gain = gain.min(24.0);
    let size = (rate / 1000.0) as usize;
    let peaks: Vec<f64> = (0..y.len()).step_by(size).map(|i| y[i..(i + size).min(y.len())].iter().fold(0.0f64, |m, v| m.max(v.abs()))).collect();
    let ceiling = 10f64.powf(-1.35 / 20.0);
    let mut out = y.clone();
    for _ in 0..3 {
        let factor = 10f64.powf(gain / 20.0);
        let trim: Vec<f64> = peaks.iter().map(|p| (20.0 * (ceiling / (p * factor).max(1e-9)).log10()).min(0.0)).collect();
        if trim.iter().any(|t| *t < 0.0) {
            let held = minimum_filter1d(&trim, 45, 10);
            let smooth = gaussian_filter1d(&held, 4.0, 2.5);
            let env: Vec<f64> = (0..y.len()).map(|i| {
                let x = i as f64 / size as f64;
                let lo = x.floor() as usize;
                let hi = (lo + 1).min(smooth.len().saturating_sub(1));
                let frac = x - lo as f64;
                smooth[lo] * (1.0 - frac) + smooth[hi] * frac
            }).collect();
            out = y.iter().zip(&env).map(|(v, e)| v * 10f64.powf((gain + e) / 20.0)).collect();
        } else {
            out = y.iter().map(|v| v * factor).collect();
        }
        let after = integrated_loudness(&pad_block(&out, rate), rate as u32);
        if !after.is_finite() || !before.is_finite() || before <= -55.0 || gain >= 24.0 || (target_lufs - after) < 0.06 {
            break;
        }
        gain = (gain + (target_lufs - after)).min(24.0);
    }
    let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if peak > ceiling {
        for v in out.iter_mut() {
            *v *= ceiling / peak;
        }
    }
    out.iter().map(|&v| v as f32).collect()
}

fn pad_block(y: &[f64], rate: f64) -> Vec<f64> {
    let need = (rate * 0.4) as usize;
    if y.len() >= need { y.to_vec() } else { let mut v = y.to_vec(); v.resize(need, 0.0); v }
}

fn run_ffmpeg_roundtrip(ff: &Path, enc: &[&str], dec: &[&str], pcm: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    // Feed stdin from a thread while the main thread drains stdout: ffmpeg emits Ogg pages
    // progressively and blocks once its 64 KiB stdout pipe fills, which deadlocks a
    // write-everything-first caller on audio longer than about 11 s.
    let mut ogg = Command::new(ff).args(enc).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let mut ogg_stdin = ogg.stdin.take()?;
    let pcm = pcm.to_vec();
    let writer = std::thread::spawn(move || ogg_stdin.write_all(&pcm));
    let encoded = ogg.wait_with_output().ok()?;
    writer.join().ok()?.ok()?;
    if !encoded.status.success() || encoded.stdout.is_empty() {
        return None;
    }
    let mut dec = Command::new(ff).args(dec).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let mut dec_stdin = dec.stdin.take()?;
    let ogg_bytes = encoded.stdout.clone();
    let writer = std::thread::spawn(move || dec_stdin.write_all(&ogg_bytes));
    let decoded = dec.wait_with_output().ok()?;
    writer.join().ok()?.ok()?;
    decoded.status.success().then_some(decoded.stdout)
}
