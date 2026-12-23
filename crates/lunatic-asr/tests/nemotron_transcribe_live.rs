//! Live Nemotron 3.5 Transcribe 30B-A4B tests on Linux Vulkan (AMD RDNA 3/3.5 Wave32 WMMA).
//! Paths come from environment variables; a test prints why and returns when one is unset or
//! missing.
//!   NEMOTRON_TRANSCRIBE_DIR       GGUF pair directory
//!   NEMOTRON_TRANSCRIBE_AUDIO_EN  10 s FLEURS English clip
//!   NEMOTRON_TRANSCRIBE_AUDIO_DE  10 s FLEURS German clip
#![cfg(all(feature = "gpu", not(target_os = "macos")))]
use lunatic_asr::*;
use std::path::PathBuf;

fn env_path(var: &str) -> Option<PathBuf> {
    let p = std::env::var_os(var).map(PathBuf::from);
    if p.is_none() {
        println!("SKIP: {var} unset");
    }
    p
}

#[test]
fn fleurs_transcribe_and_translate() {
    let (Some(model), Some(en_wav), Some(de_wav)) = (
        env_path("NEMOTRON_TRANSCRIBE_DIR"),
        env_path("NEMOTRON_TRANSCRIBE_AUDIO_EN"),
        env_path("NEMOTRON_TRANSCRIBE_AUDIO_DE"),
    ) else {
        return;
    };
    if !model.is_dir() || !en_wav.is_file() || !de_wav.is_file() {
        println!(
            "SKIP: need model dir {} and audio {} / {}",
            model.display(),
            en_wav.display(),
            de_wav.display()
        );
        return;
    }
    let mut engine = match AsrEngine::load(&model, Some("f16"), None) {
        Ok(e) => e,
        Err(e) if format!("{e:#}").contains("requires AMD RDNA") => {
            println!("SKIP: {e:#}");
            return;
        }
        Err(e) => panic!("load Nemotron 3.5 Transcribe: {e:#}"),
    };
    assert_eq!(engine.info().family, ModelFamily::NemotronTranscribe30B);
    assert!(engine.info().supports_translate);

    let (pcm_en, _) = load_wav_16k_mono(&en_wav).expect("read EN wav");
    let (en, tm) = engine
        .transcribe(&pcm_en, &TranscribeOptions { language: Some("en".into()), ..Default::default() })
        .expect("transcribe EN");
    println!("EN ({:.0} ms, {} frames, {} tok): {en}", tm.total_ms, tm.enc_frames, tm.n_tokens);
    let en_lc = en.to_ascii_lowercase();
    assert!(en_lc.contains("congress") && en_lc.contains("fbi") && en_lc.contains("pornography"), "EN transcript: {en}");
    assert!(tm.enc_frames > 0 && tm.n_tokens > 0);

    let (pcm_de, _) = load_wav_16k_mono(&de_wav).expect("read DE wav");
    let (de, _) = engine
        .transcribe(&pcm_de, &TranscribeOptions { language: Some("de".into()), ..Default::default() })
        .expect("transcribe DE");
    println!("DE: {de}");
    assert!(de.to_lowercase().contains("syrien"), "DE transcript: {de}");

    let (tr, _) = engine
        .transcribe(
            &pcm_de,
            &TranscribeOptions { language: Some("en".into()), task: Task::Translate, ..Default::default() },
        )
        .expect("translate DE->EN");
    println!("DE->EN: {tr}");
    let tr_lc = tr.to_ascii_lowercase();
    assert!(tr_lc.contains("syria") && tr_lc.contains("trump"), "DE->EN transcript: {tr}");

    // 82 s repetition (>1000 LLM prefill tokens and multiple PEE sliding windows) exercises the
    // amdgpu 2 s lockup-timeout submission split; only 4 decode tokens are requested.
    let long_pcm: Vec<f32> = pcm_en.iter().copied().cycle().take(82 * 16_000).collect();
    let (long_txt, long_tm) = engine
        .transcribe(
            &long_pcm,
            &TranscribeOptions { language: Some("en".into()), max_tokens: 4, ..Default::default() },
        )
        .expect("long-form transcribe");
    println!("LONG 82s ({:.0} ms, {} frames): {long_txt}", long_tm.total_ms, long_tm.enc_frames);
    assert!(long_tm.enc_frames > 1000, "expected >1000 encoder frames, got {}", long_tm.enc_frames);
    assert!(!long_txt.is_empty());

    let (empty, _) = engine.transcribe(&[], &TranscribeOptions::default()).expect("empty audio");
    assert!(empty.is_empty());
}
