//! Best-of-N take scoring (`caramel.py`'s `_score_candidates`): harmonic clarity, creak, pause
//! bleed, speaker similarity in patch space, duration consensus and the clean-stop bonus.

use super::dsp::{butter_bandpass, percentile, sosfilt};
use std::f64::consts::PI;

pub struct ScoreCandidate<'a> {
    /// `[frames][64]` latent patches.
    pub patches: &'a [f32],
    pub wav: &'a [f32],
    pub stopped: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreComponents {
    pub hnr: f64,
    pub fry_frac: f64,
    pub bleed_pen: f64,
    pub sim: f64,
    pub dur_dev: f64,
    pub stop_pen: f64,
    pub score: f64,
}

/// Reference speaker vector: rows above the 25th-percentile norm averaged, then normalised.
pub fn reference_vector(vec: &[f32]) -> Vec<f64> {
    let v: Vec<f64> = vec.iter().map(|&x| x as f64).collect();
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter().map(|x| x / (n + 1e-8)).collect()
}

fn frames(x: &[f64], win: usize, hop: usize) -> Vec<&[f64]> {
    let n = (x.len().saturating_sub(win)) / hop + 1;
    (0..n).map(|t| &x[t * hop..t * hop + win]).collect()
}

fn rms(f: &[f64]) -> f64 {
    (f.iter().map(|v| v * v).sum::<f64>() / f.len() as f64).sqrt()
}

pub fn score_components(c: &ScoreCandidate<'_>, ref_vec: &[f64], med_dur: f64, sr: u32) -> ScoreComponents {
    let sr = sr as f64;
    let dur = c.wav.len() as f64 / sr;
    let win = (0.030 * sr) as usize;
    let hop = (0.010 * sr) as usize;
    // As in the reference: takes shorter than four 30 ms frames cannot be scored.
    if c.wav.len() < win * 4 {
        return ScoreComponents { hnr: 0.0, fry_frac: 1.0, bleed_pen: 0.0, sim: 0.0, dur_dev: (dur - med_dur).abs() / med_dur.max(1.0), stop_pen: if c.stopped { 0.0 } else { 3.5 }, score: -100.0 };
    }
    let (lag_lo, lag_hi, fry_lag) = ((sr / 400.0) as usize, (sr / 65.0) as usize, (sr / 79.0) as usize);
    let x: Vec<f64> = c.wav.iter().map(|&v| v as f64).collect();
    // 1. Harmonic clarity (HNR) and vocal fry.
    let voice = sosfilt(&butter_bandpass(3, 80.0, 3400.0, sr).expect("valid band"), &x);
    let fr = frames(&voice, win, hop);
    let mut frms: Vec<f64> = fr.iter().map(|f| rms(f)).collect();
    let p90 = {
        let mut s = frms.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        percentile(&s, 90.0)
    } + 1e-8;
    let voiced: Vec<&[f64]> = fr.iter().zip(&frms).filter(|(_, r)| **r > 0.012f64.max(0.25 * p90)).map(|(f, _)| *f).collect();
    let _ = &mut frms;
    let (hnr, fry_frac) = if voiced.len() >= 4 {
        let mut peaks = Vec::new();
        let mut fry = 0usize;
        for f in &voiced {
            let mean = f.iter().sum::<f64>() / f.len() as f64;
            let v: Vec<f64> = f.iter().map(|x| x - mean).collect();
            let e0: f64 = v.iter().map(|x| x * x).sum::<f64>() + 1e-8;
            let mut best = f64::NEG_INFINITY;
            let mut best_lag = lag_lo;
            for lag in lag_lo..lag_hi {
                let mut ac = 0.0;
                for k in 0..v.len() - lag {
                    ac += v[k] * v[k + lag];
                }
                let r = ac / e0;
                if r > best {
                    best = r;
                    best_lag = lag;
                }
            }
            peaks.push(best);
            if best_lag > fry_lag {
                fry += 1;
            }
        }
        peaks.sort_by(|a, b| a.total_cmp(b));
        let hnr = if peaks.len() % 2 == 1 { peaks[peaks.len() / 2] } else { (peaks[peaks.len() / 2 - 1] + peaks[peaks.len() / 2]) / 2.0 };
        (hnr, fry as f64 / voiced.len() as f64)
    } else {
        (0.0, 1.0)
    };
    // 2. Pause bleed.
    let mid = sosfilt(&butter_bandpass(3, 150.0, 3400.0, sr).expect("valid band"), &x);
    let mrms: Vec<f64> = frames(&mid, win, hop).iter().map(|f| rms(f)).collect();
    let inner = if mrms.len() > 40 { &mrms[15..mrms.len() - 15] } else { &mrms[..] };
    let mut sorted = inner.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mp90 = percentile(&sorted, 90.0) + 1e-8;
    let p35 = percentile(&sorted, 35.0);
    let mut quiet: Vec<f64> = inner.iter().copied().filter(|v| *v <= p35).collect();
    let bleed = if quiet.is_empty() { 0.0 } else { quiet.sort_by(|a, b| a.total_cmp(b)); percentile(&quiet, 75.0) / mp90 };
    let bleed_pen = (bleed - 0.03).max(0.0);
    // 3. Speaker similarity in patch space.
    let rows: Vec<&[f32]> = c.patches.chunks(64).collect();
    let norms: Vec<f64> = rows.iter().map(|r| (r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt()).collect();
    let active: Vec<&[f32]> = if rows.len() > 4 {
        let mut s = norms.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let p25 = percentile(&s, 25.0);
        rows.iter().zip(&norms).filter(|(_, n)| **n >= p25).map(|(r, _)| *r).collect()
    } else {
        rows
    };
    let mut cand = vec![0.0f64; 64];
    for r in &active {
        for (i, &v) in r.iter().enumerate() {
            cand[i] += v as f64;
        }
    }
    for v in cand.iter_mut() {
        *v /= active.len().max(1) as f64;
    }
    let cn = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sim = cand.iter().zip(ref_vec).map(|(a, b)| a * b).sum::<f64>() / (cn + 1e-8);
    // 4. Duration consensus and clean stop.
    let dur_dev = (dur - med_dur).abs() / med_dur.max(1.0);
    let stop_pen = if c.stopped { 0.0 } else { 3.5 };
    let score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen;
    ScoreComponents { hnr, fry_frac, bleed_pen, sim, dur_dev, stop_pen, score }
}

/// Index of the best take; the first wins ties, as in the reference (`score > best` only).
pub fn score_candidates<'a>(cs: &[ScoreCandidate<'a>], ref_vec: &[f64], sr: u32) -> anyhow::Result<usize> {
    if cs.is_empty() {
        anyhow::bail!("score_candidates needs at least one take");
    }
    if cs.len() == 1 {
        return Ok(0);
    }
    let durs: Vec<f64> = cs.iter().map(|c| c.wav.len() as f64 / sr as f64).collect();
    let clean: Vec<f64> = cs.iter().zip(&durs).filter(|(c, _)| c.stopped).map(|(_, d)| *d).collect();
    let pool = if clean.is_empty() { &durs } else { &clean };
    let mut sorted = pool.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med_dur = if sorted.len() % 2 == 1 { sorted[sorted.len() / 2] } else { (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0 };
    let scores: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = cs
            .iter()
            .map(|c| s.spawn(move || score_components(c, ref_vec, med_dur, sr).score))
            .collect();
        handles.into_iter().map(|h| h.join().expect("score thread panicked")).collect()
    });
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, s) in scores.into_iter().enumerate() {
        if s > best_score {
            best_score = s;
            best = i;
        }
    }
    Ok(best)
}

#[allow(unused)]
fn _pi() -> f64 { PI }
