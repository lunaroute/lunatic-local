//! End-to-end CPU engine: buffered generation with scoring and mastering, streaming, determinism.

use anyhow::Result;
use model::caramel::cpu::{CaramelCpu, CaramelRequest, CaramelStop};

fn dir() -> std::path::PathBuf {
    std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into()
}

fn req(text_ids: Vec<u32>, max_patches: usize) -> CaramelRequest {
    CaramelRequest {
        text_ids, voice: 0, seed: 697, steps: 4, best_of: 1, schedule: "cosine125_180".to_string(),
        max_patches, chunk_frames: 8, deadline: None, cancel: None,
    }
}

fn ids(engine: &CaramelCpu, text: &str) -> Vec<u32> {
    engine.encode(text, "normal").unwrap()
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cpu_generate_produces_48k_mastered_audio() -> Result<()> {
    let mut engine = CaramelCpu::load(&dir())?;
    let r = req(ids(&engine, "Hey, um... I'm Caramel."), 5);
    let out = engine.generate(&r)?;
    assert_eq!(out.sample_rate, 48_000);
    assert!(out.patches >= 1 && out.patches <= 5, "patches {}", out.patches);
    assert_eq!(out.pcm.len(), out.patches * 7680);
    assert!(out.pcm.iter().all(|v| v.is_finite()));
    let peak = out.pcm.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak <= 10f32.powf(-1.35 / 20.0) + 1e-3, "peak {peak}");
    assert!(matches!(out.stop, CaramelStop::Eos | CaramelStop::MaxPatches));
    eprintln!("patches {} stop {:?} timing {:?}", out.patches, out.stop, out.timing);
    assert!(out.timing.flow_ms > 0.0 && out.timing.lm_ms > 0.0 && out.timing.vocoder_ms > 0.0);
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cpu_engine_is_deterministic_across_calls() -> Result<()> {
    let mut engine = CaramelCpu::load(&dir())?;
    let r = req(ids(&engine, "Hey there."), 2);
    let a = engine.generate_unmastered(&r)?;
    let b = engine.generate_unmastered(&r)?;
    assert_eq!(a.pcm.len(), b.pcm.len());
    assert!(a.pcm == b.pcm, "two identical requests produced different audio");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cpu_stream_matches_generate_take() -> Result<()> {
    let mut engine = CaramelCpu::load(&dir())?;
    let text = ids(&engine, "Hey there.");
    let buffered = engine.generate_unmastered(&req(text.clone(), 2))?;
    let mut chunks: Vec<Vec<f32>> = Vec::new();
    let streamed = engine.stream(&req(text, 2), |c| {
        chunks.push(c.to_vec());
        Ok(true)
    })?;
    assert_eq!(streamed.stop, buffered.stop);
    assert!(streamed.pcm.is_empty(), "streaming delivers audio through the callback");
    let joined: Vec<f32> = chunks.concat();
    assert_eq!(joined, buffered.pcm, "streamed chunks must equal the buffered unmastered take");
    assert!(chunks.iter().all(|c| c.len() % 7680 == 0), "chunks are whole patches");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cpu_stream_cancel_stops_promptly() -> Result<()> {
    let mut engine = CaramelCpu::load(&dir())?;
    let text = ids(&engine, "Hey there.");
    let mut calls = 0;
    let out = engine.stream(&req(text, 3), |_c| {
        calls += 1;
        Ok(calls < 2)
    })?;
    assert_eq!(out.stop, CaramelStop::ConsumerClosed);
    assert_eq!(calls, 2);
    // A cancel flag set before generation stops before the first patch.
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let mut r = req(ids(&engine, "Hey."), 2);
    r.cancel = Some(cancel);
    let err = engine.generate(&r).unwrap_err().to_string();
    assert!(err.contains("cancelled"), "{err}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cpu_generate_with_large_patch_cap_uses_a_matching_cache() -> Result<()> {
    let mut engine = CaramelCpu::load(&dir())?;
    let r = CaramelRequest { steps: 2, ..req(ids(&engine, "Hey."), 1000) };
    let out = engine.generate(&r)?;
    assert!(out.patches >= 1 && out.patches < 1000, "patches {}", out.patches);
    assert!(out.pcm.iter().all(|v| v.is_finite()));
    Ok(())
}
