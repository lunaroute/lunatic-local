//! Guidance schedules, RoPE tables and the flow time embedding (all host-side tables).

use anyhow::{bail, Context, Result};

#[derive(Debug)]
pub struct FlowSchedule {
    /// Euler step sizes `t[j] - t[j+1]`, one per flow step.
    pub dts: Vec<f32>,
    /// Guidance weights per flow step (zero for the first `zero` steps).
    pub ws: Vec<f32>,
    /// Number of leading steps with zero guidance weight.
    pub zero: usize,
}

/// `n >= 2`; names and `(kind, lo, hi)` from `caramel.py`'s `SCHEDULES`.
pub fn guidance_schedule(steps: usize, name: &str) -> Result<FlowSchedule> {
    let (kind, lo, hi): (&str, f64, f64) = match name {
        "cosine125_180" => ("cosine", 1.25, 1.80),
        "cosine130_185" => ("cosine", 1.30, 1.85),
        "linear120_185" => ("linear", 1.20, 1.85),
        "flat125" => ("flat", 1.25, 1.25),
        other => bail!("unknown schedule '{other}' (expected one of {})", super::CARAMEL_SCHEDULES.join(", ")),
    };
    if steps < 2 {
        bail!("steps must be at least 2, got {steps}");
    }
    let n = steps as f64;
    // t = linspace(1, 0, n+1) + (cos(pi/2 * t) - 1 + t)
    let t: Vec<f64> = (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / n;
            t + ((std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t)
        })
        .collect();
    let dts: Vec<f32> = (0..steps).map(|j| (t[j] - t[j + 1]) as f32).collect();
    let zero = (((steps + 1) as f64 * 0.04) as usize).max(1);
    let mut ws = vec![0.0f32; zero];
    let denom = (steps.saturating_sub(zero).saturating_sub(1)).max(1);
    for i in 0..steps - zero {
        let mut u = i as f64 / denom as f64;
        u = match kind {
            "cosine" => (1.0 - (std::f64::consts::PI * u).cos()) / 2.0,
            "flat" => 0.0,
            _ => u,
        };
        ws.push((lo + (hi - lo) * u) as f32);
    }
    Ok(FlowSchedule { dts, ws, zero })
}

/// `(cos, sin)` tables of shape `[cache_len][head_dim]` for GPT-NeoX rotate-half RoPE.
/// `angles[p] = concat(f, f)` with `f[i] = p / ext[i] * theta^(-2i/head_dim)` (the reference's
/// `factor` is 1 because `max_pos == rope_orig_max_pos`).
pub fn rope_table(cache_len: usize, head_dim: usize, theta: f32, ext: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let half = head_dim / 2;
    if ext.len() != half {
        bail!("rope ext has {} entries, expected head_dim/2 = {half}", ext.len());
    }
    let inv_freq: Vec<f64> = (0..half).map(|i| 1.0 / (theta as f64).powf((2 * i) as f64 / head_dim as f64)).collect();
    let mut cos = Vec::with_capacity(cache_len * head_dim);
    let mut sin = Vec::with_capacity(cache_len * head_dim);
    for p in 0..cache_len {
        for rep in 0..2 {
            for i in 0..half {
                let a = p as f64 / ext[i] as f64 * inv_freq[i];
                if rep == 0 {
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                } else {
                    // second half repeats the first (concat(freqs, freqs))
                    cos.push(cos[p * head_dim + i]);
                    sin.push(sin[p * head_dim + i]);
                }
            }
        }
    }
    Ok((cos, sin))
}

/// Sinusoidal embedding of a flow time value, rounded to BF16 like the reference's table.
/// Arithmetic follows numpy's float32 pipeline (exponent, exp, angle, sin/cos) so values sit on
/// the same BF16 levels up to libm rounding of the angle.
pub fn sin_embedding(t: f32, hidden: usize) -> Vec<f32> {
    let half = hidden / 2;
    let step = -(10_000.0f32.ln() / (half as f32 - 1.0)) as f32;
    let freq: Vec<f32> = (0..half).map(|i| ((i as f32) * step).exp()).collect();
    let angle = |i: usize| 1000.0f32 * t * freq[i];
    let mut out = Vec::with_capacity(hidden);
    for i in 0..half {
        out.push(rounds_to_bf16(angle(i).sin()));
    }
    for i in 0..half {
        out.push(rounds_to_bf16(angle(i).cos()));
    }
    out
}

/// Round through BF16 and back, the way the reference stores BF16 tables.
pub fn rounds_to_bf16(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caramel::fixtures::read_npy;
    use std::path::{Path, PathBuf};

    fn fx(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
    }

    fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
        let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        let n: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
        d / n.max(1e-12)
    }

    #[test]
    fn guidance_schedule_matches_reference() -> Result<()> {
        let idx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("sched.json"))?)?;
        for s in idx["schedules"].as_array().context("schedules")? {
            let steps = s["steps"].as_u64().unwrap() as usize;
            let name = s["name"].as_str().unwrap();
            let sch = guidance_schedule(steps, name)?;
            assert_eq!(sch.zero, s["zero"].as_u64().unwrap() as usize, "{name} {steps}");
            let (_, dt) = read_npy(&fx(&format!("sched_{steps}_{name}_dt.npy")))?;
            let (_, w) = read_npy(&fx(&format!("sched_{steps}_{name}_w.npy")))?;
            assert_eq!(sch.dts.len(), steps);
            assert_eq!(sch.ws.len(), steps);
            for j in 0..steps {
                assert!((sch.dts[j] - dt[j]).abs() < 1e-6, "{name} {steps} dt[{j}] {} vs {}", sch.dts[j], dt[j]);
                assert!((sch.ws[j] - w[j]).abs() < 1e-6, "{name} {steps} w[{j}] {} vs {}", sch.ws[j], w[j]);
            }
        }
        Ok(())
    }

    #[test]
    fn unknown_schedule_is_rejected() {
        let err = guidance_schedule(16, "cosine").unwrap_err().to_string();
        assert!(err.contains("cosine125_180"), "{err}");
        assert!(guidance_schedule(1, "flat125").is_err());
    }

    #[test]
    fn rope_tables_match_reference() -> Result<()> {
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("rope.json"))?)?;
        let ext: Vec<f32> = meta["short_factor"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let theta = meta["theta"].as_f64().unwrap() as f32;
        let (cos, sin) = rope_table(8192, 128, theta, &ext)?;
        let (_, want_cos) = read_npy(&fx("rope_lm_cos.npy"))?;
        let (_, want_sin) = read_npy(&fx("rope_lm_sin.npy"))?;
        let rows: Vec<usize> = meta["lm_rows"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        for (i, &r) in rows.iter().enumerate() {
            let c = &cos[r * 128..r * 128 + 128];
            let s = &sin[r * 128..r * 128 + 128];
            assert!(rel_rms(c, &want_cos[i * 128..i * 128 + 128]) < 1e-6, "lm cos row {r}");
            assert!(rel_rms(s, &want_sin[i * 128..i * 128 + 128]) < 1e-6, "lm sin row {r}");
        }
        let (cos, sin) = rope_table(64, 128, theta, &ext)?;
        let (_, want_cos) = read_npy(&fx("rope_local_cos.npy"))?;
        let (_, want_sin) = read_npy(&fx("rope_local_sin.npy"))?;
        for r in 0..11 {
            assert!(rel_rms(&cos[r * 128..r * 128 + 128], &want_cos[r * 128..r * 128 + 128]) < 1e-6, "local cos row {r}");
            assert!(rel_rms(&sin[r * 128..r * 128 + 128], &want_sin[r * 128..r * 128 + 128]) < 1e-6, "local sin row {r}");
        }
        Ok(())
    }

    #[test]
    fn sin_embedding_matches_reference() -> Result<()> {
        let (_, want) = read_npy(&fx("time_emb.npy"))?;
        assert_eq!(want.len(), 2 * 1024);
        let e0 = sin_embedding(0.0, 1024);
        let e1 = sin_embedding(1.0, 1024);
        let close = |a: &f32, b: &f32| (a - b).abs() <= b.abs().max(1e-3) * 2.0f32.powi(-7) * 1.02;
        assert!(e0.iter().zip(&want[..1024]).all(|(a, b)| close(a, b)));
        let worst = e1.iter().zip(&want[1024..]).filter(|(a, b)| !close(a, b)).count();
        assert_eq!(worst, 0, "sin_embedding(1.0) differs from the reference by more than one BF16 level");
        // First half sin(0) = 0, second half cos(0) = 1.
        assert!(e0[..512].iter().all(|&v| v == 0.0));
        assert!(e0[512..].iter().all(|&v| v == 1.0));
        Ok(())
    }
}
