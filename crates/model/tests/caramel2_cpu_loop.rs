//! CPU take generation (the autoregressive loop), seeded noise and the batch stop rules.

use anyhow::Result;
use model::caramel::{cpu, fixtures::read_npy, weights::CaramelWeights};

fn fx(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
}

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let n: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    d / n.max(1e-12)
}

#[test]
fn batch_stop_rules_match_reference() {
    // One take finishing early caps the rest once half the batch is done: median * 1.35 + 4.
    assert_eq!(cpu::batch_patch_budget(&[Some(10), None, None, None], 94, 4), 94, "one finished of four: no cap yet");
    assert_eq!(cpu::batch_patch_budget(&[Some(10), Some(30), None, None], 94, 4), (20.0 * 1.35) as usize + 4);
    assert_eq!(cpu::batch_patch_budget(&[Some(10)], 94, 1), 10, "single take stops at its own end");
    assert_eq!(cpu::batch_patch_budget(&[None], 5, 1), 5, "cap applies when nothing stopped");
    assert_eq!(cpu::batch_patch_budget(&[Some(10), Some(30), None, None], 20, 4), 20);
}

#[test]
fn noise_is_deterministic_per_seed() {
    let mut a = cpu::CaramelRng::new(697);
    let mut b = cpu::CaramelRng::new(697);
    let mut c = cpu::CaramelRng::new(698);
    let (na, nb, nc) = (a.noise_for(16), b.noise_for(16), c.noise_for(16));
    assert_eq!(na, nb);
    assert_ne!(na, nc);
    let mean = na.iter().sum::<f32>() / na.len() as f32;
    let var = na.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / na.len() as f32;
    assert!((mean.abs() < 0.5) && (var > 0.3 && var < 3.0), "standard normal: mean {mean} var {var}");
    // Injected noise wins over drawing.
    let inj = vec![vec![1.0; 16], vec![2.0; 16]];
    let got = cpu::inject_or_draw_noise(5, 2, 16, Some(&inj));
    assert_eq!(got, inj);
    assert_eq!(cpu::inject_or_draw_noise(5, 2, 16, None)[0].len(), 16 * 256);
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn run_takes_matches_reference_first_patches() -> Result<()> {
    let dir = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR");
    let w = CaramelWeights::open(std::path::Path::new(&dir))?;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("prefill.json"))?)?;
    let voice = &meta["voices"]["caramel-2-female"];
    let mut ids: Vec<u32> = voice["text_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    ids.push(101);
    let (_, noise) = read_npy(&fx("take0_noise.npy"))?; // [cap][4][64]
    let (_, want) = read_npy(&fx("take0_patches.npy"))?; // [frames][64]
    let cap = noise.len() / 256;
    let injected = vec![noise];
    let model = model::caramel::model::CaramelModel::new(std::sync::Arc::new(w));
    let takes = cpu::run_takes(
        &model, &ids, 0, &injected, 16, "cosine125_180", cap, None, None,
    )?;
    let (_, ref_logits) = read_npy(&fx("take0_stoplogits.npy"))?;
    for (i, l) in takes[0].stop_logits.iter().enumerate() {
        eprintln!("stop {i}: mine [{:.2}, {:.2}] ref [{:.2}, {:.2}]", l[0], l[1], ref_logits[i * 2], ref_logits[i * 2 + 1]);
    }
    assert_eq!(takes.len(), 1);
    let got = &takes[0].patches;
    let frames = got.len() / 64;
    eprintln!("generated {frames} frames ({} patches), reference {}", frames / 4, want.len() / 64);
    for p in 0..2 {
        let g = &got[p * 256..(p + 1) * 256];
        let wv = &want[p * 256..(p + 1) * 256];
        let e = rel_rms(g, wv);
        eprintln!("patch {p}: rel-rms {e:.3e}");
        assert!(e < 2e-2, "patch {p}: {e:.3e}");
        let _ = p;
    }
    // Stop logits track the reference for ~8 patches, then FSQ level flips (BF16-vs-FP32 noise at
    // the `round()` discontinuity) diverge the feedback; the stop lands near the reference's 17.
    assert!((12..=24).contains(&(frames / 4)), "patches {}", frames / 4);
    assert!(takes[0].stopped);
    for (i, l) in takes[0].stop_logits.iter().take(8).enumerate() {
        assert!((l[1] - ref_logits[i * 2 + 1]).abs() < 1.5, "stop logit {i}: {:?} vs {}", l, ref_logits[i * 2 + 1]);
    }
    Ok(())
}

