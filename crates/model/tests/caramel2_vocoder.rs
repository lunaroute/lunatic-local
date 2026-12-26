//! CPU streaming conv vocoder against the MLX reference fixtures.

use anyhow::Result;
use model::caramel::{fixtures::read_npy, vocoder, weights::CaramelWeights};

fn fx(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
}

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "length {} vs {}", got.len(), want.len());
    let s: f64 = want.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let e: f64 = got.iter().zip(want).map(|(g, w)| ((g - w) as f64) * ((g - w) as f64)).sum();
    10.0 * (s / e.max(1e-30)).log10()
}

#[test]
fn snake_is_x_plus_sin_sq_over_a() {
    let x = [0.5f32, -1.0, 2.0];
    let out = vocoder::snake(&x, &[2.0, 0.5, 10.0]);
    for i in 0..3 {
        let s = (2.0f32 * 0.0 + [2.0, 0.5, 10.0][i] * x[i]).sin();
        let want = x[i] + s * s / ([2.0, 0.5, 10.0][i] + 1e-9);
        assert!((out[i] - want).abs() < 1e-5, "{i}: {} vs {want}", out[i]);
    }
}

#[test]
fn conv_transpose_length_and_overlap() {
    // K = 4, s = 2, one channel in, one out: weights w[k] = k + 1.
    let w = [1.0f32, 2.0, 3.0, 4.0];
    let x = [1.0f32, 0.0, 0.0]; // impulse at frame 0 -> outputs t=0..3 = w
    let out = vocoder::conv_transpose_1d(&x, 2, &w, 0);
    assert_eq!(out.len(), 3 * 2 - 2 + 4); // (L-1)*s + K = 8
    assert_eq!(&out[..4], &w);
    assert!(out[4..].iter().all(|v| *v == 0.0));
    // trim = 2: the last two outputs overlap the next chunk's first two.
    let (body, tail) = vocoder::split_tail(out, 2);
    assert_eq!(body.len(), 6);
    assert_eq!(tail.len(), 2);
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn vocoder_buffered_matches_reference() -> Result<()> {
    let dir = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR");
    let w = CaramelWeights::open(std::path::Path::new(&dir))?;
    let voc = vocoder::Vocoder::load(&w)?;
    let (_, patches) = read_npy(&fx("take0_patches.npy"))?;
    let (_, want) = read_npy(&fx("take0_wav.npy"))?;
    let got = voc.decode(&patches, None)?;
    assert_eq!(got.len(), patches.len() / 64 * 1920, "frames * 1920");
    assert_eq!(got.len(), want.len());
    let db = snr_db(&got, &want);
    eprintln!("buffered SNR {db:.1} dB");
    assert!(db >= 40.0, "SNR {db}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn vocoder_stream_equals_buffered() -> Result<()> {
    let dir = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR");
    let w = CaramelWeights::open(std::path::Path::new(&dir))?;
    let voc = vocoder::Vocoder::load(&w)?;
    let (_, patches) = read_npy(&fx("take0_patches.npy"))?;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("vocoder.json"))?)?;
    let split = meta["split_patches"].as_u64().unwrap() as usize * 4 * 64;
    let mut state = vocoder::VocoderState::new(&voc.weights);
    let c1 = voc.decode(&patches[..split], Some(&mut state))?;
    let c2 = voc.decode(&patches[split..], Some(&mut state))?;
    let full = voc.decode(&patches, None)?;
    let joined: Vec<f32> = c1.iter().chain(&c2).copied().collect();
    assert_eq!(joined.len(), full.len());
    let (_, s1) = read_npy(&fx("voc_stream1.npy"))?;
    let (_, s2) = read_npy(&fx("voc_stream2.npy"))?;
    eprintln!("c1 vs full[:n] {:.3e}  c2 vs full[n:] {:.3e}  c1 vs ref s1 {:.1} dB  c2 vs ref s2 {:.1} dB  joined vs ref joined {:.1} dB",
        c1.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max),
        c2.iter().zip(&full[c1.len()..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max),
        snr_db(&c1, &s1), snr_db(&c2, &s2), { let rj: Vec<f32> = s1.iter().chain(&s2).copied().collect(); snr_db(&joined, &rj) });
    let first_bad = joined.iter().zip(&full).position(|(a, b)| (a - b).abs() > 1e-4).unwrap_or(usize::MAX);
    eprintln!("first differing sample {first_bad} of {} (split at {})", joined.len(), c1.len());
    let maxdiff = joined.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    eprintln!("stream vs buffered max |diff| {maxdiff:e}");
    assert!(maxdiff < 1e-4, "max diff {maxdiff}");
    // Streamed chunks equal the reference's streamed chunks.
    let db = snr_db(&c1, &s1);
    eprintln!("stream chunk 1 SNR {db:.1} dB");
    assert!(db >= 40.0, "stream SNR {db}");
    Ok(())
}


