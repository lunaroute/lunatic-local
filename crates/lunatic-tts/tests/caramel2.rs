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

/// Whole-utterance functional check: our 48 kHz audio for a fixture sentence must transcribe (Whisper
/// Large v3 Turbo via `lunatic-asr`) to the same words as the MLX reference audio for that sentence.
#[test]
#[ignore = "needs CARAMEL_DIR and LUNATIC_TEST_ASR_DIR"]
fn caramel_asr_round_trip_matches_reference_words() -> Result<()> {
    let (Some(dir), Some(asr_dir)) = (std::env::var_os("CARAMEL_DIR"), std::env::var_os("LUNATIC_TEST_ASR_DIR")) else {
        eprintln!("skipping: set CARAMEL_DIR and LUNATIC_TEST_ASR_DIR");
        return Ok(());
    };
    let (dir, asr_dir) = (std::path::PathBuf::from(dir), std::path::PathBuf::from(asr_dir));
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/tests/fixtures/caramel2");
    let read_npy = |name: &str| -> Result<Vec<f32>> {
        let bytes = std::fs::read(fixtures.join(name))?;
        let n = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        Ok(bytes[10 + n..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let ref_wav = read_npy("take0_wav.npy")?;
    let mut engine = lunatic_tts::TtsEngine::load(&dir, None, None)?;
    let opts = lunatic_tts::SynthesizeOptions {
        voice: Some("caramel-2-female"), steps: Some(16), best_of: Some(1), max_tokens: 40, seed: 697,
        language: "english",
        ..Default::default()
    };
    let (ours, _) = engine.synthesize("Wait, hold on... you actually got the apartment?", &opts)?;
    let mut asr = lunatic_asr::AsrEngine::load(&asr_dir, None, None)?;
    let tOpts = lunatic_asr::TranscribeOptions { language: Some("en".into()), ..Default::default() };
    let to16 = |pcm: &[f32]| lunatic_tts::resample_poly_f32(pcm, 48_000, 16_000);
    let (ours_text, _) = asr.transcribe(&to16(&ours), &tOpts)?;
    let (ref_text, _) = asr.transcribe(&to16(&ref_wav), &tOpts)?;
    fn words(s: &str) -> Vec<String> {
        s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
    }
    eprintln!("ours: {ours_text}\nref:  {ref_text}");
    let (a, b) = (words(&ours_text), words(&ref_text));
    assert!(!a.is_empty() && !b.is_empty());
    let shared = a.iter().filter(|w| b.contains(w)).count();
    assert!(shared * 10 >= a.len() * 8 && shared * 10 >= b.len() * 8, "ours {a:?} vs ref {b:?}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn oversized_text_is_rejected_before_tokenizing() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("CARAMEL_DIR").unwrap());
    let mut engine = lunatic_tts::TtsEngine::load(&dir, None, None)?;
    let text = "um ".repeat(2000); // 6000 characters without whitespace-free long words
    let err = match engine.synthesize(&text, &lunatic_tts::SynthesizeOptions { voice: Some("caramel-2-female"), ..Default::default() }) {
        Ok(_) => panic!("oversized text must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("4000 characters"), "{err}");
    Ok(())
}
