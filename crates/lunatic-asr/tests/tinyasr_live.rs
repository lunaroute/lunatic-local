//! Live integration test for native `TelegramMessenger/TinyASR` multi-pack loading,
//! `tinylid` spoken language detection, comma-separated `--lang` shortlists, and LRU eviction.
//!
//! Run with:
//! `TINYASR_DIR=/tmp/tinyasr-test TINYASR_EN_WAV=/tmp/tinyasr-en.wav TINYASR_DE_WAV=/tmp/tinyasr-de.wav cargo test --release --features metal -p lunatic-asr --test tinyasr_live -- --ignored --nocapture`

use lunatic_asr::{
    inspect_model, load_wav_16k_mono, AsrEngine, ModelFamily, TimestampQuality, TranscribeOptions,
};
use std::path::Path;

#[test]
#[ignore = "set TINYASR_DIR (and optional TINYASR_EN_WAV / TINYASR_DE_WAV) to test real TinyASR packs"]
fn tinyasr_multipack_tinylid_and_lru_live() {
    let dir_s = std::env::var("TINYASR_DIR").expect("set TINYASR_DIR");
    let dir = Path::new(&dir_s);

    let info = inspect_model(dir).unwrap().expect("TinyASR directory detected");
    assert_eq!(info.family, ModelFamily::TinyAsr);
    assert_eq!(info.arch, "tinyasr");
    assert_eq!(info.timestamps, TimestampQuality::Exact);
    assert!(!info.supports_translate);

    // Force LRU capacity = 1 so switching between English and German exercises eviction & reload.
    unsafe { std::env::set_var("LUNATIC_TINYASR_MAX_PACKS", "1") };
    let mut eng = AsrEngine::load(dir, None, None).expect("load TinyASR engine");

    // 1. Silence returns empty transcript without error.
    let silence = vec![0.0f32; 16_000];
    let (txt, _) = eng
        .transcribe(&silence, &TranscribeOptions::default())
        .expect("silence auto-detect");
    assert!(txt.trim().is_empty(), "expected empty on silence, got {txt:?}");

    // 2. English WAV: explicit --lang en, comma-separated --lang en,de, and full auto (tinylid).
    if let Ok(en_wav) = std::env::var("TINYASR_EN_WAV") {
        let (pcm, _) = load_wav_16k_mono(Path::new(&en_wav)).expect("load EN wav");

        let (txt_explicit, timing) = eng
            .transcribe(
                &pcm,
                &TranscribeOptions {
                    language: Some("en".into()),
                    ..Default::default()
                },
            )
            .expect("transcribe EN explicit");
        println!(
            "EN explicit ({:.2}s in {:.0}ms, {:.1}x RT): {txt_explicit:?} ({} words)",
            timing.audio_s,
            timing.total_ms,
            timing.audio_s / (timing.total_ms / 1000.0),
            timing.words.len()
        );
        assert!(!txt_explicit.trim().is_empty());
        assert!(timing.timestamps_exact);
        assert!(!timing.words.is_empty());

        let (txt_shortlist, timing_warm) = eng
            .transcribe(
                &pcm,
                &TranscribeOptions {
                    language: Some("en,de".into()),
                    ..Default::default()
                },
            )
            .expect("transcribe EN shortlist");
        println!(
            "EN shortlist warm (en,de, {:.2}s in {:.1}ms, {:.1}x RT): {txt_shortlist:?}",
            timing_warm.audio_s,
            timing_warm.total_ms,
            timing_warm.audio_s / (timing_warm.total_ms / 1000.0)
        );
        assert_eq!(txt_shortlist, txt_explicit);

        let (txt_auto, timing_auto) = eng
            .transcribe(&pcm, &TranscribeOptions::default())
            .expect("transcribe EN auto");
        println!(
            "EN auto warm (tinylid, {:.2}s in {:.1}ms, {:.1}x RT): {txt_auto:?}",
            timing_auto.audio_s,
            timing_auto.total_ms,
            timing_auto.audio_s / (timing_auto.total_ms / 1000.0)
        );
        assert_eq!(txt_auto, txt_explicit);
    }

    // 3. German WAV: forces LRU eviction of en-ru-uk and dynamic load of fr-de!
    if let Ok(de_wav) = std::env::var("TINYASR_DE_WAV") {
        let (pcm, _) = load_wav_16k_mono(Path::new(&de_wav)).expect("load DE wav");
        let (txt_de, timing) = eng
            .transcribe(&pcm, &TranscribeOptions::default())
            .expect("transcribe DE auto");
        println!(
            "DE auto ({:.2}s in {:.0}ms, {:.1}x RT): {txt_de:?} ({} words)",
            timing.audio_s,
            timing.total_ms,
            timing.audio_s / (timing.total_ms / 1000.0),
            timing.words.len()
        );
        assert!(!txt_de.trim().is_empty());
        assert!(!timing.words.is_empty());
    }
}
