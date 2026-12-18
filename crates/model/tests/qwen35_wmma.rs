#![cfg(feature = "vulkan")]
//! Live checkpoint regression: set QWEN35_TEST_MODEL to an absolute GGUF path
//! with its adjacent .qsc, then run `cargo test -p model --release --test qwen35_wmma -- --ignored --nocapture`.
use model::{qwen35::Qwen35Config, qwen35_gpu::Qwen35Gpu, vision::InputSegment};
use std::{path::PathBuf, time::Instant};

#[test]
#[ignore = "requires Wave32 GPU and QWEN35_TEST_MODEL"]
fn prefill_matches_serial_and_mrope() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let g = gguf::Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;
    assert!(Qwen35Gpu::supports_prefill(&gpu));
    assert_eq!(gpu.coopmat.f16_m, 16);
    let cfg = Qwen35Config::from_gguf(&g)?;
    let mut model = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 2048, 2, true)?;
    // Cross GDN and attention tiles with a partial final tile.
    let ids: Vec<_> = (0..131).map(|i| (i * 7919 + 13) % 32000).collect();
    let t = Instant::now();
    let (batched, _) = model.eval_logits(&gpu, &ids)?;
    eprintln!("batched {:?}, MTP={}", t.elapsed(), model.has_mtp);
    let (mrope, _) = model.eval_logits_mm(&gpu, &[InputSegment::Text(&ids)])?;
    assert_eq!(batched.len(), mrope.len());
    assert!(batched
        .iter()
        .zip(mrope)
        .all(|(&a, b)| (a - b).abs() < 0.001));
    model.reset_state(&gpu)?;
    let t = Instant::now();
    for (pos, &id) in ids[..ids.len() - 1].iter().enumerate() {
        model.step(&gpu, id, pos as u32)?;
    }
    let (_, serial, _) = model.step_logits(&gpu, *ids.last().unwrap(), ids.len() as u32 - 1)?;
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>()
    };
    let cos = dot(&batched, &serial) / (dot(&batched, &batched) * dot(&serial, &serial)).sqrt();
    eprintln!("serial {:?}, cosine {cos}", t.elapsed());
    assert!(cos > 0.98);
    Ok(())
}

/// Use an MTP GGUF or set QWEN35_TEST_DFLASH to the matching external draft.
#[test]
#[ignore = "requires a Qwen3.5-4B checkpoint with embedded MTP or external DFlash"]
fn speculative_greedy_matches_plain() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let g = gguf::Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let draft = std::env::var_os("QWEN35_TEST_DFLASH").map(PathBuf::from);
    let mut model = if let Some(path) = &draft {
        Qwen35Gpu::with_dflash(&g, &cfg, &sc, &gpu, 2048, path)?
    } else {
        Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 2048, 2, true)?
    };
    // Qwen3.5 chat template: Count from 1 to 30 separated by commas.
    let prompt = [
        248045, 846, 198, 2427, 494, 220, 16, 310, 220, 18, 15, 18101, 539, 73982, 13, 248046, 198,
        248045, 74455, 198, 248068, 271, 248069, 271,
    ];
    let mut plain = Vec::new();
    model.generate_stream(&gpu, &prompt, 37, None, &mut |id| {
        plain.push(id);
        true
    })?;
    model.reset_state(&gpu)?;
    let mut spec = Vec::new();
    let mut sink = |id| {
        spec.push(id);
        true
    };
    if draft.is_some() {
        model.generate_stream_dflash(&gpu, &g, &prompt, 37, 7, &mut sink)?;
    } else {
        assert!(model.has_mtp);
        model.generate_stream_mtp(&gpu, &prompt, 37, 1, &mut sink)?;
    }
    assert_eq!(plain.len(), 37);
    assert_eq!(plain, spec);
    Ok(())
}
