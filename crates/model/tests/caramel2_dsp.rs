//! scipy-compatible filters, loudness, take scoring and mastering against reference fixtures.

use anyhow::Result;
use model::caramel::{dsp, fixtures::read_npy, master, score};

fn fx(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
}

fn filters() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fx("master_filters.json")).unwrap()).unwrap()
}

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "length {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn f64s(v: &[f32]) -> Vec<f64> { v.iter().map(|&x| x as f64).collect() }

#[test]
fn sosfilt_matches_scipy_output() {
    let f = filters();
    let imp: Vec<f64> = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].to_vec();
    for (key, (kind, lo, hi)) in [("sos_voice", ("bandpass", 80, 3400)), ("sos_mid", ("bandpass", 150, 3400)), ("sos_highpass", ("highpass", 72, 0))] {
        let want: Vec<f64> = f["sosfilt_impulse"][key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let got = match kind {
            "bandpass" => dsp::sosfilt(&dsp::butter_bandpass(3, lo as f64, hi as f64, 48_000.0).unwrap(), &imp),
            _ => dsp::sosfilt(&dsp::butter_highpass(2, lo as f64, 48_000.0).unwrap(), &imp),
        };
        let e = max_abs(&got, &want);
        eprintln!("{key}: impulse response max |diff| {e:.2e}");
        assert!(e < 1e-9, "{key}: {e}");
    }
    let b: Vec<f64> = f["presence_b"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let a: Vec<f64> = f["presence_a"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let want: Vec<f64> = f["presence_impulse"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let ba: [f64; 3] = b[..3].try_into().unwrap();
    let aa: [f64; 3] = a[..3].try_into().unwrap();
    let got = dsp::lfilter(&ba, &aa, &imp);
    let e = max_abs(&got, &want);
    eprintln!("presence biquad: impulse max |diff| {e:.2e}");
    assert!(e < 1e-12);
}

#[test]
fn integrated_loudness_of_reference_sine() {
    let want = filters()["sine_23dbfs_lufs"].as_f64().unwrap();
    let t = (0..48_000 * 10).map(|i| i as f64 / 48_000.0);
    let sine: Vec<f64> = t.map(|t| (2.0 * std::f64::consts::PI * 997.0 * t).sin() * 10f64.powf(-23.0 / 20.0)).collect();
    let got = dsp::integrated_loudness(&sine, 48_000);
    eprintln!("sine: {got} LUFS, scipy/pyloudnorm {want}");
    assert!((got - want).abs() < 0.1, "{got} vs {want}");
}

#[test]
fn integrated_loudness_matches_reference() {
    let (_, x) = read_npy(&fx("master_in.npy")).unwrap();
    let want = filters()["master_in_lufs"].as_f64().unwrap();
    let got = dsp::integrated_loudness(&f64s(&x), 48_000);
    eprintln!("master_in: {got} LUFS vs {want}");
    assert!((got - want).abs() < 0.1, "{got} vs {want}");
}

#[test]
fn minimum_filter_and_gaussian_match_scipy() {
    let f = filters();
    let inp = |k: &str| -> Vec<f64> { f[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() };
    let e1 = max_abs(&dsp::minimum_filter1d(&inp("minfilt_in"), 45, 10), &inp("minfilt_out"));
    let e2 = max_abs(&dsp::gaussian_filter1d(&inp("gauss_in"), 4.0, 2.5), &inp("gauss_out"));
    eprintln!("minimum_filter1d max |diff| {e1:.2e}, gaussian_filter1d {e2:.2e}");
    assert!(e1 < 1e-12 && e2 < 1e-12, "{e1} {e2}");
}

#[test]
fn score_picks_reference_take() -> Result<()> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("score.json"))?)?;
    let vec: Vec<f32> = meta["ref_vec"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let ref_vec = score::reference_vector(&vec);
    let patches: Vec<Vec<f32>> = (0..2).map(|k| read_npy(&fx(&format!("take{k}_patches.npy"))).unwrap().1).collect();
    let wavs: Vec<Vec<f32>> = (0..2).map(|k| read_npy(&fx(&format!("take{k}_wav.npy"))).unwrap().1).collect();
    let cands: Vec<score::ScoreCandidate> = (0..2).map(|k| score::ScoreCandidate { patches: &patches[k], wav: &wavs[k], stopped: true }).collect();
    let durs: Vec<f64> = cands.iter().map(|c| c.wav.len() as f64 / 48_000.0).collect();
    let med = med(&durs);
    for (k, c) in cands.iter().enumerate() {
        let got = score::score_components(c, &ref_vec, med, 48_000);
        let want = &meta["components"].as_array().unwrap()[k];
        for (name, g) in [("hnr", got.hnr), ("fry_frac", got.fry_frac), ("bleed_pen", got.bleed_pen), ("sim", got.sim), ("dur_dev", got.dur_dev), ("score", got.score)] {
            let w = want[name].as_f64().unwrap();
            assert!((g - w).abs() < 1e-3, "take {k} {name}: {g} vs {w}");
        }
    }
    assert_eq!(score::score_candidates(&cands, &ref_vec, 48_000)?, meta["best"].as_u64().unwrap() as usize);
    Ok(())
}

fn med(v: &[f64]) -> f64 {
    let mut s = v.to_vec(); s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 }
}

#[test]
fn master_matches_reference_without_ffmpeg() -> Result<()> {
    let (_, x) = read_npy(&fx("master_in.npy"))?;
    let (_, want) = read_npy(&fx("master_out.npy"))?;
    let got = master::master_audio(&x, 48_000, -16.0, None);
    let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let peak = got.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("master max |diff| {e:.2e}, peak {peak:.4} (ceiling {})", 10f32.powf(-1.35 / 20.0));
    assert!(e < 1e-4, "{e}");
    assert!(peak <= 10f32.powf(-1.35 / 20.0) + 1e-6);
    Ok(())
}

#[test]
fn find_ffmpeg_respects_opt_out() {
    let no_ff = master::master_audio(&[0.5f32; 4800], 48_000, -16.0, master::find_ffmpeg().as_deref());
    assert!(no_ff.iter().all(|v| v.is_finite()));
    unsafe { std::env::set_var("LUNATIC_CARAMEL_NO_FFMPEG", "1") };
    assert!(master::find_ffmpeg().is_none());
    unsafe { std::env::remove_var("LUNATIC_CARAMEL_NO_FFMPEG") };
}


#[test]
fn master_ffmpeg_round_trip_does_not_deadlock_on_long_audio() -> Result<()> {
    // A fake ffmpeg that writes 200 KiB of output *before* draining stdin: the old write-all-then-read
    // implementation deadlocks once the 64 KiB pipe fills. Decoded length != input => falls back to the
    // unroundtripped audio, which must still be returned.
    let dir = tempfile::tempdir()?;
    let fake = dir.path().join("fake_ffmpeg.sh");
    std::fs::write(&fake, "#!/bin/sh\nhead -c 200000 /dev/zero\nexec cat >/dev/null\n")?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755))?;
    let x: Vec<f32> = (0..48_000 * 15).map(|i| (i as f32 * 0.01).sin() * 0.3).collect();
    let out = master::master_audio(&x, 48_000, -16.0, Some(&fake));
    assert_eq!(out.len(), x.len());
    assert!(out.iter().all(|v| v.is_finite()) && out.iter().fold(0.0f32, |m, v| m.max(v.abs())) <= 0.87);
    Ok(())
}

#[test]
fn score_skips_takes_shorter_than_four_frames() -> Result<()> {
    let (_, patches) = read_npy(&fx("take0_patches.npy"))?;
    let wav: Vec<f32> = vec![0.0; 1000]; // < 1440 samples
    let cands = [
        score::ScoreCandidate { patches: &patches, wav: &wav, stopped: true },
        score::ScoreCandidate { patches: &patches, wav: &wav, stopped: false },
    ];
    let idx = score::score_candidates(&cands, &[0.0; 64], 48_000)?;
    assert_eq!(idx, 0, "the stopped take wins once both are unscoreable");
    Ok(())
}
