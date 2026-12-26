//! Pure-Rust SpeechBrain 80-bin log-mel fbank frontend for ECAPA-TDNN.
//!
//! Mirrors `speechbrain.lobes.features.Fbank` + `speechbrain.processing.features.InputNormalization`
//! (`norm_type="sentence"`, `std_norm=False`) as configured by `speechbrain/spkrec-ecapa-voxceleb`:
//! centered `n_fft / 2` zero-padded STFT (`torch.stft`, `center=True`, `pad_mode="constant"`),
//! periodic Hamming window (`torch.hamming_window(win_length)`), power spectrum `re^2 + im^2`,
//! SpeechBrain triangular mel filters from `f_min..f_max` on the `2595 * log10(1 + hz / 700)`
//! scale (each filter centered at `hz[i + 1]` with symmetric half-width `hz[i + 1] - hz[i]`, the
//! upstream formula), `10 * log10(max(e, 1e-10))` clamped to `max - 80.0` dB over the utterance,
//! and per-mel-bin sentence normalization.
//!
//! `extract` returns the post-`mean_var_norm` features that `embedding_model` consumes:
//! `[n_frames, n_mels]` row-major with `n_frames = pcm.len() / hop_length + 1` (SpeechBrain's
//! center-padded frame count; `1 s` at 16 kHz is `101` frames).

use anyhow::{Result, ensure};
use std::f64::consts::PI;

/// SpeechBrain `Filterbank` `amin` (floor before `log10`).
pub const LOG_AMIN: f32 = 1e-10;
/// SpeechBrain `Filterbank` `top_db` (dB clamp below the utterance maximum).
pub const TOP_DB: f32 = 80.0;
/// SpeechBrain `InputNormalization` `epsilon` (std clamp).
pub const NORM_EPS: f32 = 1e-10;

/// SpeechBrain `Fbank` frontend parameters (`config.json`'s `fbank` object).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct FbankConfig {
    pub sample_rate: u32,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub norm_type: String,
    pub std_norm: bool,
}

impl FbankConfig {
    /// Parameters used by `speechbrain/spkrec-ecapa-voxceleb` (`Fbank(n_mels=80)` with defaults,
    /// followed by `InputNormalization(norm_type="sentence", std_norm=False)`).
    pub fn speechbrain_default() -> Self {
        Self {
            sample_rate: 16_000,
            n_mels: 80,
            n_fft: 400,
            win_length: 400,
            hop_length: 160,
            f_min: 0.0,
            f_max: 8_000.0,
            norm_type: "sentence".to_string(),
            std_norm: false,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.sample_rate > 0, "fbank sample_rate must be > 0");
        ensure!(self.n_mels >= 1, "fbank n_mels must be >= 1");
        ensure!(
            self.n_fft >= 2 && self.n_fft % 2 == 0,
            "fbank n_fft must be even and >= 2, got {}",
            self.n_fft
        );
        ensure!(
            self.win_length >= 1 && self.win_length <= self.n_fft,
            "fbank win_length {} must be in 1..={}",
            self.win_length,
            self.n_fft
        );
        ensure!(self.hop_length >= 1, "fbank hop_length must be >= 1");
        ensure!(
            self.f_min.is_finite() && self.f_min >= 0.0,
            "fbank f_min must be finite and >= 0"
        );
        ensure!(
            self.f_max.is_finite() && self.f_max > self.f_min,
            "fbank f_max must be finite and > f_min"
        );
        ensure!(
            self.f_max <= (self.sample_rate / 2) as f32,
            "fbank f_max {} exceeds sample_rate / 2",
            self.f_max
        );
        ensure!(
            self.norm_type == "sentence",
            "unsupported fbank norm_type {:?} (only \"sentence\")",
            self.norm_type
        );
        Ok(())
    }
}

/// Precomputed SpeechBrain fbank tables (window, real-DFT trig tables, mel filterbank).
pub struct FbankFrontend {
    cfg: FbankConfig,
    n_bins: usize,
    window: Vec<f32>,
    // f64 tables + f64 accumulation keep the length-`n_fft` real DFT near-exact; f32 naive
    // summation drifts ~0.1 dB on near-silent mel bins (torch's f32 pocketfft is accurate here).
    cos_tab: Vec<f64>,
    sin_tab: Vec<f64>,
    mel_fb: Vec<f32>, // [n_mels * n_bins]
    mel_ranges: Vec<(usize, usize)>,
}

impl FbankFrontend {
    pub fn new(cfg: &FbankConfig) -> Result<Self> {
        cfg.validate()?;
        let n_fft = cfg.n_fft;
        let n_bins = n_fft / 2 + 1;

        // `torch.hamming_window(win_length)` is periodic: `0.54 - 0.46 * cos(2*pi*n / win_length)`,
        // centered inside the `n_fft` frame when `win_length < n_fft` (as `torch.stft` does).
        let win_off = (n_fft - cfg.win_length) / 2;
        let mut window = vec![0.0f32; n_fft];
        for j in 0..cfg.win_length {
            let ang = 2.0 * PI * j as f64 / cfg.win_length as f64;
            window[win_off + j] = (0.54 - 0.46 * ang.cos()) as f32;
        }

        // Real-input DFT of length `n_fft` (`torch.stft` uses `n_fft = 400`, not a power of two).
        let mut cos_tab = vec![0.0f64; n_bins * n_fft];
        let mut sin_tab = vec![0.0f64; n_bins * n_fft];
        for k in 0..n_bins {
            for n in 0..n_fft {
                let ang = 2.0 * PI * (k * n) as f64 / n_fft as f64;
                cos_tab[k * n_fft + n] = ang.cos();
                sin_tab[k * n_fft + n] = ang.sin();
            }
        }

        // SpeechBrain `Filterbank`: mel points from `f_min` to `f_max`, `f_central = hz[1:-1]`,
        // `band = (hz[1:] - hz[:-1])[:-1]`, all frequencies = `linspace(0, sample_rate // 2, n_bins)`.
        let n_mels = cfg.n_mels;
        let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
        let to_hz = |mel: f64| 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
        let mel_min = to_mel(cfg.f_min as f64);
        let mel_max = to_mel(cfg.f_max as f64);
        let mut hz = vec![0.0f64; n_mels + 2];
        for (i, slot) in hz.iter_mut().enumerate() {
            let mel = mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64;
            *slot = to_hz(mel);
        }
        let nyquist = (cfg.sample_rate / 2) as f64;
        let all_freqs: Vec<f64> = (0..n_bins)
            .map(|j| nyquist * j as f64 / (n_bins - 1) as f64)
            .collect();

        let mut mel_fb = vec![0.0f32; n_mels * n_bins];
        let mut mel_ranges = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let f_central = hz[m + 1];
            let band = hz[m + 1] - hz[m];
            let mut lo = n_bins;
            let mut hi = 0usize;
            for j in 0..n_bins {
                let slope = (all_freqs[j] - f_central) / band;
                let w = (slope + 1.0).min(1.0 - slope).max(0.0);
                ensure!(w.is_finite(), "fbank mel filter {m} is not finite");
                mel_fb[m * n_bins + j] = w as f32;
                if w > 0.0 {
                    lo = lo.min(j);
                    hi = hi.max(j + 1);
                }
            }
            mel_ranges.push(if lo < hi { (lo, hi) } else { (0, 0) });
        }

        Ok(Self {
            cfg: cfg.clone(),
            n_bins,
            window,
            cos_tab,
            sin_tab,
            mel_fb,
            mel_ranges,
        })
    }

    /// Extract post-`mean_var_norm` SpeechBrain log-mel features `[n_frames, n_mels]` row-major
    /// from mono PCM at `cfg.sample_rate` (`f32`, `[-1, 1]`).
    /// The frontend's tables for GPU engines that reproduce `extract` on the device:
    /// `(window [n_fft], cos_tab [n_bins * n_fft], sin_tab [n_bins * n_fft], mel_fb [n_mels * n_bins],
    /// mel_ranges [n_mels], n_bins)`.
    #[doc(hidden)]
    pub fn tables(
        &self,
    ) -> (
        &[f32],
        &[f64],
        &[f64],
        &[f32],
        &[(usize, usize)],
        usize,
    ) {
        (
            &self.window,
            &self.cos_tab,
            &self.sin_tab,
            &self.mel_fb,
            &self.mel_ranges,
            self.n_bins,
        )
    }

    pub fn config(&self) -> &FbankConfig {
        &self.cfg
    }

    pub fn extract(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!pcm_16k.is_empty(), "empty PCM input");
        ensure!(
            pcm_16k.iter().all(|v| v.is_finite()),
            "PCM contains non-finite samples"
        );

        let n_fft = self.cfg.n_fft;
        let n_mels = self.cfg.n_mels;
        let n_bins = self.n_bins;
        let hop = self.cfg.hop_length;
        let pad = n_fft / 2;
        let n_frames = 1 + pcm_16k.len() / hop;

        let mut frame = vec![0.0f32; n_fft];
        let mut power = vec![0.0f32; n_bins];
        let mut out = vec![0.0f32; n_frames * n_mels];
        let mut max_db = f32::NEG_INFINITY;

        for t in 0..n_frames {
            let base = t * hop;
            for s in 0..n_fft {
                let padded = base + s;
                let v = if padded >= pad && padded - pad < pcm_16k.len() {
                    pcm_16k[padded - pad]
                } else {
                    0.0
                };
                frame[s] = v * self.window[s];
            }
            for k in 0..n_bins {
                let c = &self.cos_tab[k * n_fft..(k + 1) * n_fft];
                let sn = &self.sin_tab[k * n_fft..(k + 1) * n_fft];
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for s in 0..n_fft {
                    let x = frame[s] as f64;
                    re += x * c[s];
                    im -= x * sn[s];
                }
                power[k] = (re * re + im * im) as f32;
            }
            for m in 0..n_mels {
                let (lo, hi) = self.mel_ranges[m];
                let fb = &self.mel_fb[m * n_bins..(m + 1) * n_bins];
                let mut e = 0.0f32;
                for j in lo..hi {
                    e += fb[j] * power[j];
                }
                let db = 10.0 * e.max(LOG_AMIN).log10();
                max_db = max_db.max(db);
                out[t * n_mels + m] = db;
            }
        }

        let floor = max_db - TOP_DB;
        for v in &mut out {
            if *v < floor {
                *v = floor;
            }
        }

        // `InputNormalization(norm_type="sentence")`: per-mel-bin mean (and optional std) over time.
        for m in 0..n_mels {
            let mut sum = 0.0f64;
            for t in 0..n_frames {
                sum += out[t * n_mels + m] as f64;
            }
            let mean = (sum / n_frames as f64) as f32;
            let std = if self.cfg.std_norm {
                let mut var = 0.0f64;
                for t in 0..n_frames {
                    let d = (out[t * n_mels + m] - mean) as f64;
                    var += d * d;
                }
                ((var / n_frames as f64).sqrt() as f32).max(NORM_EPS)
            } else {
                1.0
            };
            for t in 0..n_frames {
                out[t * n_mels + m] = (out[t * n_mels + m] - mean) / std;
            }
        }

        ensure!(
            out.iter().all(|v| v.is_finite()),
            "fbank produced non-finite features"
        );
        Ok((out, n_frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_shape_finiteness_and_sentence_zero_mean() {
        let cfg = FbankConfig::speechbrain_default();
        let fe = FbankFrontend::new(&cfg).unwrap();
        let pcm: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let (feats, t) = fe.extract(&pcm).unwrap();
        assert_eq!(t, 101); // SpeechBrain center-padded STFT: 16000 / 160 + 1
        assert_eq!(feats.len(), t * 80);
        assert!(feats.iter().all(|v| v.is_finite()));
        for m in 0..80 {
            let mean: f32 = (0..t).map(|ti| feats[ti * 80 + m]).sum::<f32>() / (t as f32);
            assert!(mean.abs() < 1e-5, "mel bin {m} mean={mean}");
        }
    }

    #[test]
    fn fbank_rejects_empty_and_non_finite_pcm() {
        let fe = FbankFrontend::new(&FbankConfig::speechbrain_default()).unwrap();
        assert!(fe.extract(&[]).is_err());
        assert!(fe.extract(&[0.0, f32::NAN, 0.1]).is_err());
        assert!(fe.extract(&[0.0, f32::INFINITY, 0.1]).is_err());
    }
}
