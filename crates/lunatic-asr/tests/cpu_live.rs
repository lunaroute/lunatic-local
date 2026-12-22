//! Ignored live validation for the CPU Cohere backend.
//! Run with:
//!   ASR_MODELS=/path/to/models ASR_JFK=/path/to/jfk.wav \
//!   cargo test -p lunatic-asr --no-default-features --test cpu_live -- --ignored --nocapture

use anyhow::Result;
use lunatic_asr::{
    load_wav_16k_mono, AsrEngine, StreamConfig, TimestampQuality, TranscribeOptions, SAMPLE_RATE,
};
use std::{path::PathBuf, time::Instant};

fn words(text: &str) -> String {
    text.split_whitespace()
        .map(|s| s.trim_matches(|c: char| !c.is_alphabetic()).to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "requires Cohere Nano checkpoint and whisper.cpp samples/jfk.wav"]
fn cpu_jfk_live() -> Result<()> {
    let root = PathBuf::from(std::env::var("ASR_MODELS")?);
    let wav = PathBuf::from(std::env::var("ASR_JFK")?);
    let (pcm, duration) = load_wav_16k_mono(&wav)?;
    let opts = TranscribeOptions { language: Some("en".into()), ..Default::default() };
    let expected = "and so my fellow americans ask not what your country can do for you ask what you can do for your country";

    let mut engine = AsrEngine::load_cpu(&root.join("cohere-transcribe-2.0-nano"), Some("q4_1"))?;
    assert_eq!(engine.info().timestamps, TimestampQuality::Exact);
    for run in 0..2 {
        let start = Instant::now();
        let (text, tm) = engine.transcribe(&pcm, &opts)?;
        assert_eq!(words(&text), expected);
        assert!(tm.timestamps_exact);
        assert!(!tm.words.is_empty());
        assert!(tm.words
            .iter()
            .all(|w| w.start >= 0.0 && w.start <= w.end && w.end <= duration + 0.1));
        assert!(tm.words.windows(2).all(|w| w[0].start <= w[1].start));
        eprintln!(
            "cpu run {run}: total={:.1}ms enc={:.1}ms dec={:.1}ms rtfx={:.1}x",
            tm.total_ms, tm.enc_ms, tm.dec_ms, tm.rtfx()
        );
        assert!(start.elapsed().as_secs_f64() < 30.0);
    }

    let mut stream = engine.stream(StreamConfig { transcribe: opts.clone(), ..Default::default() });
    let mut deltas = String::new();
    let mut first = None;
    let mut stable = None;
    let start = Instant::now();
    for chunk in pcm.chunks(SAMPLE_RATE as usize / 2) {
        let step = Instant::now();
        let u = stream.push_pcm(chunk)?;
        let latency = (stream.total_audio_s(), step.elapsed());
        if !u.partial.is_empty() {
            first.get_or_insert(latency);
        }
        if !u.committed_delta.is_empty() {
            stable.get_or_insert(latency);
        }
        deltas.push_str(&u.committed_delta);
    }
    let u = stream.finalize()?;
    deltas.push_str(&u.committed_delta);
    eprintln!("cpu stream first={first:?} stable={stable:?} wall={:?} {}", start.elapsed(), u.committed);
    assert_eq!(deltas, u.committed);
    assert!(first.is_some() && stable.is_some() && u.partial.is_empty());
    assert_eq!(words(&u.committed), expected);
    Ok(())
}

#[test]
#[ignore = "requires Whisper Large v3 checkpoint and whisper.cpp samples/jfk.wav"]
fn cpu_whisper_large_v3_jfk_live() -> Result<()> {
    let root = PathBuf::from(std::env::var("ASR_MODELS")?);
    let wav = PathBuf::from(std::env::var("ASR_JFK")?);
    let (pcm, _duration) = load_wav_16k_mono(&wav)?;
    let opts = TranscribeOptions { language: Some("en".into()), ..Default::default() };
    let expected = "and so my fellow americans ask not what your country can do for you ask what you can do for your country";
    let mut engine = AsrEngine::load_cpu(&root.join("whisper-large-v3"), Some("hybrid"))?;
    assert_eq!(engine.info().timestamps, TimestampQuality::Estimated);
    for run in 0..2 {
        let start = Instant::now();
        let (text, tm) = engine.transcribe(&pcm, &opts)?;
        assert_eq!(words(&text), expected);
        assert!(!tm.timestamps_exact);
        assert!(tm.enc_frames == 1500);
        eprintln!(
            "whisper cpu run {run}: total={:.1}ms enc={:.1}ms dec={:.1}ms rtfx={:.1}x",
            tm.total_ms, tm.enc_ms, tm.dec_ms, tm.rtfx()
        );
        assert!(start.elapsed().as_secs_f64() < 120.0);
    }
    let mut stream = engine.stream(StreamConfig { transcribe: opts.clone(), ..Default::default() });
    let mut deltas = String::new();
    for chunk in pcm.chunks(SAMPLE_RATE as usize) {
        let u = stream.push_pcm(chunk)?;
        deltas.push_str(&u.committed_delta);
    }
    let u = stream.finalize()?;
    deltas.push_str(&u.committed_delta);
    assert_eq!(deltas, u.committed);
    Ok(())
}
