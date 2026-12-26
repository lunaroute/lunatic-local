//! DSP for Caramel-2's take scorer and mastering: Butterworth designs (scipy-compatible by
//! impulse response), IIR filtering, ITU-R BS.1770 integrated loudness (pyloudnorm semantics)
//! and the two scipy order-statistic filters the limiter uses.

use anyhow::{bail, Result};
use std::f64::consts::PI;

/// Second-order sections `[b0, b1, b2, 1, a1, a2]` of a digital Butterworth band-pass
/// (scipy `butter(N, [lo, hi], 'bandpass', fs=fs, output='sos')`, by impulse response).
pub fn butter_bandpass(order: usize, lo: f64, hi: f64, fs: f64) -> Result<Vec<[f64; 6]>> {
    if lo <= 0.0 || hi >= fs / 2.0 || lo >= hi {
        bail!("invalid band-pass band {lo}..{hi} at fs {fs}");
    }
    let (z, p, k) = butter_analog(order);
    // Nyquist-normalised pre-warp (scipy: Wn/(fs/2), fs=2, warped = 2*fs*tan(pi*Wn/fs)).
    let wl = 4.0 * (PI * lo / fs).tan();
    let wh = 4.0 * (PI * hi / fs).tan();
    let (wo, bw) = ((wl * wh).sqrt(), wh - wl);
    let mut pz = Vec::new();
    for &(re, im) in &p {
        let (bre, bim) = (re * bw / 2.0, im * bw / 2.0);
        let (ur, ui) = csqrt(bre * bre - bim * bim - wo * wo, 2.0 * bre * bim);
        pz.push((bre + ur, bim + ui));
        pz.push((bre - ur, bim - ui));
    }
    // `degree` zeros move to the origin; the rest stay at infinity until the bilinear step.
    let zz = vec![(0.0, 0.0); p.len()];
    let (z, p, k) = bilinear(&zz, &pz, k * bw.powi(order as i32));
    Ok(zpk_to_sos(&z, &p, k))
}

/// Second-order sections of a digital Butterworth high-pass (scipy, by impulse response).
pub fn butter_highpass(order: usize, cutoff: f64, fs: f64) -> Result<Vec<[f64; 6]>> {
    if cutoff <= 0.0 || cutoff >= fs / 2.0 {
        bail!("invalid high-pass cutoff {cutoff} at fs {fs}");
    }
    let (z, p, k) = butter_analog(order);
    let wo = 4.0 * (PI * cutoff / fs).tan();
    let p: Vec<(f64, f64)> = p.iter().map(|&(re, im)| { let d = re * re + im * im; (wo * re / d, -wo * im / d) }).collect();
    // `degree` zeros at the origin; the inversion's gain change is cancelled (`k` unchanged).
    let z = vec![(0.0, 0.0); p.len()];
    let (z, p, k) = bilinear(&z, &p, k);
    Ok(zpk_to_sos(&z, &p, k))
}

/// Analog Butterworth low-pass prototype (poles on the unit circle, unit gain at DC).
fn butter_analog(n: usize) -> (Vec<(f64, f64)>, Vec<(f64, f64)>, f64) {
    let mut p = Vec::with_capacity(n);
    let m: Vec<i64> = (0..n).map(|i| i as i64 * 2 - n as i64 + 1).collect();
    for &mi in &m {
        let th = PI * mi as f64 / (2.0 * n as f64);
        p.push((-(th.cos()), -(th.sin())));
    }
    (Vec::new(), p, 1.0)
}

fn csqrt(re: f64, im: f64) -> (f64, f64) {
    let r = (re * re + im * im).sqrt();
    let mut u = ((r + re.abs()) / 2.0).sqrt();
    let mut v = ((r - re.abs()) / 2.0).sqrt();
    if im < 0.0 {
        v = -v;
    }
    if re < 0.0 {
        std::mem::swap(&mut u, &mut v);
    }
    (u, v)
}

/// Bilinear transform in scipy's Nyquist-normalised units (`bilinear_zpk` with `fs = 2`, so
/// `fs2 = 4`), appending `degree` zeros at −1 for zeros left at infinity.
fn bilinear(z: &[(f64, f64)], p: &[(f64, f64)], k: f64) -> (Vec<(f64, f64)>, Vec<(f64, f64)>, f64) {
    let fs2 = 4.0;
    let map = |&(re, im): &(f64, f64)| -> (f64, f64) {
        // (fs2 + s) / (fs2 - s)
        let (nr, ni) = (fs2 + re, im);
        let (dr, di) = (fs2 - re, -im);
        let d = dr * dr + di * di;
        ((nr * dr + ni * di) / d, (ni * dr - nr * di) / d)
    };
    let mut zz: Vec<(f64, f64)> = z.iter().map(map).collect();
    let pz: Vec<(f64, f64)> = p.iter().map(map).collect();
    let prod = |v: &[(f64, f64)], sign: f64| -> (f64, f64) {
        v.iter().fold((1.0, 0.0), |(ar, ai), &(re, im)| (ar * (fs2 + sign * re) - ai * (sign * im), ar * (sign * im) + ai * (fs2 + sign * re)))
    };
    let (zr, _) = prod(z, -1.0); // Π (fs2 − z_i)
    let (pr, _) = prod(p, -1.0); // Π (fs2 − p_i)
    zz.extend(std::iter::repeat((-1.0, 0.0)).take(p.len().saturating_sub(z.len())));
    (zz, pz, k * zr / pr)
}

/// Pair conjugate poles into second-order sections (gain on the first section); real poles
/// become first-order sections. Any pairing is equivalent to scipy's up to rounding.
fn zpk_to_sos(z: &[(f64, f64)], p: &[(f64, f64)], k: f64) -> Vec<[f64; 6]> {
    let mut poles: Vec<(f64, f64)> = p.to_vec();
    poles.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap()));
    let mut zeros: Vec<(f64, f64)> = z.to_vec();
    zeros.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap()));
    let mut used_z = vec![false; zeros.len()];
    let mut sections: Vec<([f64; 3], [f64; 3])> = Vec::new();
    let mut i = 0;
    while i < poles.len() {
        let (pr, pi) = poles[i];
        if pi.abs() < 1e-12 {
            // First order: a real pole with one real zero (`1 - z0 q` over `1 - p q`).
            let (z0, _) = pick_zero(&zeros, &mut used_z, None);
            sections.push(([1.0, -z0, 0.0], [1.0, -pr, 0.0]));
            i += 1;
        } else {
            // Every zero of these designs is real (0 or -1 before the transform), so two
            // real zeros pair with a conjugate pole pair: `(1 - z1 q)(1 - z2 q)`.
            let (zr1, z1i) = pick_zero(&zeros, &mut used_z, None);
            let (zr2, _) = pick_zero(&zeros, &mut used_z, None);
            let (b1, b2) = if z1i { (-2.0 * zr1, zr1 * zr1) } else { (-(zr1 + zr2), zr1 * zr2) };
            sections.push(([1.0, b1, b2], [1.0, -2.0 * pr, pr * pr + pi * pi]));
            i += 2;
        }
    }
    sections.iter().enumerate().map(|(idx, (b, a))| [if idx == 0 { k * b[0] } else { b[0] }, if idx == 0 { k * b[1] } else { b[1] }, if idx == 0 { k * b[2] } else { b[2] }, 1.0, a[1], a[2]]).collect()
}

/// Every zero of these designs sits at the origin, so any unused zero pairs with any pole.
fn pick_zero(zeros: &[(f64, f64)], used: &mut [bool], _im: Option<f64>) -> (f64, bool) {
    let i = used.iter().position(|u| !u).expect("not enough zeros for the poles");
    used[i] = true;
    (zeros[i].0, false)
}

/// Cascade of second-order sections in transposed direct form II (scipy `sosfilt`).
pub fn sosfilt(sos: &[[f64; 6]], x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    for s in sos {
        let (b0, b1, b2, a1, a2) = (s[0], s[1], s[2], s[4], s[5]);
        let (mut s1, mut s2) = (0.0, 0.0);
        for v in y.iter_mut() {
            let xn = *v;
            let yn = b0 * xn + s1;
            s1 = b1 * xn - a1 * yn + s2;
            s2 = b2 * xn - a2 * yn;
            *v = yn;
        }
    }
    y
}

/// Direct form II transposed biquad (`scipy.signal.lfilter`).
pub fn lfilter(b: &[f64; 3], a: &[f64; 3], x: &[f64]) -> Vec<f64> {
    let (b0, b1, b2) = (b[0] / a[0], b[1] / a[0], b[2] / a[0]);
    let (a1, a2) = (a[1] / a[0], a[2] / a[0]);
    let (mut s1, mut s2) = (0.0, 0.0);
    x.iter()
        .map(|&xn| {
            let yn = b0 * xn + s1;
            s1 = b1 * xn - a1 * yn + s2;
            s2 = b2 * xn - a2 * yn;
            yn
        })
        .collect()
}

/// Integrated loudness exactly as pyloudnorm's default `Meter` (filter class "K-weighting":
/// RBJ high-shelf +4 dB at 1.5 kHz, Q 1/√2, then an RBJ high-pass at 38 Hz, Q 0.5; 400 ms
/// blocks at 75 % overlap; absolute gate −70 LUFS; relative gate 10 LU below the gated mean).
pub fn integrated_loudness(x: &[f64], rate: u32) -> f64 {
    let rate = rate as f64;
    let y = lfilter(&rbj_high_shelf(4.0, 1.0 / 2f64.sqrt(), 1500.0, rate).0, &rbj_high_shelf(4.0, 1.0 / 2f64.sqrt(), 1500.0, rate).1, x);
    let hp = rbj_high_pass(0.5, 38.0, rate);
    let y = lfilter(&hp.0, &hp.1, &y);
    let (t_g, step) = (0.4, 0.25);
    let block = (t_g * rate) as usize;
    let t = x.len() as f64 / rate;
    let num_blocks = ((t - t_g) / (t_g * step) + 1.0).round() as usize;
    let z: Vec<f64> = (0..num_blocks)
        .map(|j| {
            let lo = (t_g * (j as f64 * step) * rate) as usize;
            let hi = ((t_g * (j as f64 * step + 1.0) * rate) as usize).min(y.len());
            if hi <= lo { return f64::NAN; }
            y[lo..hi].iter().map(|v| v * v).sum::<f64>() / block as f64
        })
        .collect();
    if z.is_empty() {
        return f64::NEG_INFINITY;
    }
    let to_lufs = |z: f64| -0.691 + 10.0 * z.log10();
    let l: Vec<f64> = z.iter().map(|&v| to_lufs(v)).collect();
    let z_gated = |sel: &[bool]| -> f64 {
        let picked: Vec<f64> = z.iter().zip(sel).filter(|(_, s)| **s).map(|(v, _)| *v).collect();
        if picked.is_empty() { 0.0 } else { picked.iter().sum::<f64>() / picked.len() as f64 }
    };
    let abs_sel: Vec<bool> = l.iter().map(|v| *v >= -70.0).collect();
    let gamma_r = to_lufs(z_gated(&abs_sel)) - 10.0;
    let rel_sel: Vec<bool> = l.iter().map(|v| *v > gamma_r && *v > -70.0).collect();
    to_lufs(z_gated(&rel_sel))
}

/// RBJ audio-EQ-cookbook high-shelf biquad (S = 1), coefficients normalised by `a0`.
fn rbj_high_shelf(g_db: f64, q: f64, fc: f64, rate: f64) -> ([f64; 3], [f64; 3]) {
    let a = 10f64.powf(g_db / 40.0);
    let w0 = 2.0 * PI * fc / rate;
    let (alpha, c, sa) = (w0.sin() / (2.0 * q), w0.cos(), a.sqrt());
    let a0 = (a + 1.0) - (a - 1.0) * c + 2.0 * sa * alpha;
    (
        [a * ((a + 1.0) + (a - 1.0) * c + 2.0 * sa * alpha) / a0,
         -2.0 * a * ((a - 1.0) + (a + 1.0) * c) / a0,
         a * ((a + 1.0) + (a - 1.0) * c - 2.0 * sa * alpha) / a0],
        [1.0, 2.0 * ((a - 1.0) - (a + 1.0) * c) / a0, ((a + 1.0) - (a - 1.0) * c - 2.0 * sa * alpha) / a0],
    )
}

/// RBJ high-pass biquad, coefficients normalised by `a0`.
fn rbj_high_pass(q: f64, fc: f64, rate: f64) -> ([f64; 3], [f64; 3]) {
    let w0 = 2.0 * PI * fc / rate;
    let (alpha, c) = (w0.sin() / (2.0 * q), w0.cos());
    let a0 = 1.0 + alpha;
    ([(1.0 + c) / 2.0 / a0, -(1.0 + c) / a0, (1.0 + c) / 2.0 / a0], [1.0, -2.0 * c / a0, (1.0 - alpha) / a0])
}

/// `scipy.ndimage.minimum_filter1d(x, size, origin, mode="nearest")`.
pub fn minimum_filter1d(x: &[f64], size: usize, origin: isize) -> Vec<f64> {
    let half = (size / 2) as isize;
    (0..x.len())
        .map(|i| {
            let i0 = i as isize - half - origin;
            let i1 = i as isize + half - origin;
            let mut m = f64::INFINITY;
            for j in i0..=i1 {
                let jj = j.clamp(0, x.len() as isize - 1) as usize;
                m = m.min(x[jj]);
            }
            m
        })
        .collect()
}

/// `scipy.ndimage.gaussian_filter1d(x, sigma, truncate, mode="nearest")`.
pub fn gaussian_filter1d(x: &[f64], sigma: f64, truncate: f64) -> Vec<f64> {
    let radius = (truncate * sigma + 0.5) as isize;
    let w: Vec<f64> = (-radius..=radius).map(|k| (-(k as f64) * (k as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let total = w.iter().sum::<f64>();
    (0..x.len())
        .map(|i| {
            let mut acc = 0.0;
            for (k, wk) in w.iter().enumerate() {
                let j = (i as isize + k as isize - radius).clamp(0, x.len() as isize - 1) as usize;
                acc += wk * x[j];
            }
            acc / total
        })
        .collect()
}

/// numpy's default linear-interpolation percentile.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = (sorted.len() - 1) as f64 * q / 100.0;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bandpass_has_unit_peak_gain_near_centre() {
        let sos = butter_bandpass(3, 80.0, 3400.0, 48_000.0).unwrap();
        // Steady-state gain at 1 kHz from a long sine: expect ≈ 1 (0 dB ± 0.5).
        let n = 48_000;
        let x: Vec<f64> = (0..n).map(|i| (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin()).collect();
        let y = sosfilt(&sos, &x);
        let rms_y = (y[n / 2..].iter().map(|v| v * v).sum::<f64>() / (n / 2) as f64).sqrt();
        let rms_x = 1.0 / 2f64.sqrt();
        assert!((20.0 * (rms_y / rms_x).log10()).abs() < 0.5);
    }

    #[test]
    fn percentile_linear() {
        let s = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&s, 0.0), 1.0);
        assert_eq!(percentile(&s, 50.0), 2.5);
        assert_eq!(percentile(&s, 100.0), 4.0);
        assert_eq!(percentile(&s, 25.0), 1.75);
    }
}
