//! Caramel-2 through `lunatic-tts`: detection, loading rules, and (with the checkpoint) generation.

use anyhow::Result;

fn caramel_config() -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/tests/fixtures/caramel2/config.json")).unwrap()
}

#[test]
fn inspect_detects_caramel2() -> Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), caramel_config())?;
    let info = lunatic_tts::inspect_model(dir.path())?.expect("caramel-2 directory");
    assert_eq!(info.family, lunatic_tts::ModelFamily::Caramel2);
    assert_eq!(info.family.as_str(), "caramel2");
    assert_eq!(info.sample_rate, 48_000);
    assert_eq!(info.speakers, vec!["caramel-2-female", "caramel-2-male"]);
    assert!(!info.supports_voice_cloning);
    assert!(info.supports_instruct && info.supports_streaming);
    assert_eq!(info.default_quant, "bf16");
    Ok(())
}

#[test]
fn load_refuses_quant_for_caramel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), caramel_config())?;
    let err = match lunatic_tts::TtsEngine::load(dir.path(), Some("q8_0"), None) {
        Ok(_) => panic!("quantised Caramel-2 load must fail"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("BF16") && err.contains("q8_0"), "{err}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn caramel_generate_and_stream() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("CARAMEL_DIR").unwrap());
    let mut engine = lunatic_tts::TtsEngine::load(&dir, None, None)?;
    assert!(!engine.is_cpu(), "Metal engine expected on Apple Silicon");
    let opts = lunatic_tts::SynthesizeOptions {
        voice: Some("caramel-2-male"),
        tone: Some("happy"),
        steps: Some(4),
        best_of: Some(1),
        max_tokens: 3,
        seed: 697,
        ..Default::default()
    };
    let (pcm, tm) = engine.synthesize("Hey, um... I'm Caramel.", &opts)?;
    assert_eq!(engine.info().sample_rate, 48_000);
    assert!(pcm.len() >= 7680 && pcm.len() <= 3 * 7680, "{} samples", pcm.len());
    assert!(pcm.iter().all(|v| v.is_finite()));
    let mut chunks = Vec::new();
    let sopts = lunatic_tts::SynthesizeOptions { streaming_chunk_frames: 8, unmastered_stream: true, steps: Some(4), best_of: Some(1), max_tokens: 2, ..Default::default() };
    let stm = engine.synthesize_stream("Hey there.", &sopts, |c| {
        chunks.push(c.to_vec());
        Ok(true)
    })?;
    assert!(stm.ttfa_ms > 0.0);
    assert!(chunks.iter().all(|c| c.len() % 7680 == 0 && !c.is_empty()));
    Ok(())
}
