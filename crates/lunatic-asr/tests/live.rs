//! Run sequentially with ASR_MODELS and ASR_JFK pointing to local fixtures.
#![cfg(feature = "gpu")]
use anyhow::Result;
use lunatic_asr::*;
use std::{path::PathBuf, time::Instant};

fn words(text: &str) -> String {
    text.split_whitespace()
        .map(|s| s.trim_matches(|c: char| !c.is_alphabetic()).to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "requires all five checkpoints and whisper.cpp samples/jfk.wav"]
fn speech_and_stream() -> Result<()> {
    let root = PathBuf::from(std::env::var("ASR_MODELS")?);
    let (pcm, duration) = load_wav_16k_mono(&PathBuf::from(std::env::var("ASR_JFK")?))?;
    assert!(!devices().is_empty());
    let opts = TranscribeOptions {
        language: Some("en".into()),
        ..Default::default()
    };
    let expected = "and so my fellow americans ask not what your country can do for you ask what you can do for your country";
    let mut mismatches = Vec::new();
    for name in [
        "cohere-transcribe-2.0-nano",
        "cohere-transcribe-2.0",
        "nemotron-3.5-asr-streaming-0.6b",
        "whisper-large-v3-turbo",
        "whisper-large-v3",
    ] {
        for quant in [Some("q4_1"), None] {
            let start = Instant::now();
            let mut engine = AsrEngine::load(&root.join(name), quant, None)?;
            let load = start.elapsed();
            let mut warm = Vec::new();
            for _ in 0..4 {
                let (text, tm) = engine.transcribe(&pcm, &opts)?;
                assert_eq!(words(&text), expected, "{name} {quant:?}");
                let timestamps = if engine.info().timestamps == TimestampQuality::Estimated {
                    estimate_word_timestamps(&text, 0., tm.audio_s)
                } else {
                    assert!(tm.timestamps_exact);
                    tm.words
                };
                assert!(!timestamps.is_empty());
                assert!(timestamps
                    .iter()
                    .all(|w| w.start >= 0. && w.start <= w.end && w.end <= duration + 0.1));
                assert!(timestamps.windows(2).all(|w| w[0].start <= w[1].start));
                warm.push(tm.total_ms);
            }
            warm[1..].sort_by(f64::total_cmp);
            eprintln!(
                "{name} {quant:?} load={load:?} first={:.1}ms warm={:.1}ms",
                warm[0], warm[2]
            );
            if quant.is_none() {
                engine.release();
                continue;
            }
            // The full clip ends on a decode boundary. Cut 10 ms so the last
            // 990 ms (including the final word) must be decoded by finalize().
            for audio in [&pcm[..], &pcm[..pcm.len() - SAMPLE_RATE as usize / 100]] {
                let mut stream = engine.stream(StreamConfig {
                    transcribe: opts.clone(),
                    ..Default::default()
                });
                let mut deltas = String::new();
                let mut committed = Vec::new();
                let mut first = None;
                let mut stable = None;
                let start = Instant::now();
                for chunk in audio.chunks(SAMPLE_RATE as usize / 2) {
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
                    assert_eq!(deltas, u.committed);
                    committed.extend(u.committed_words);
                }
                let seconds = stream.total_audio_s();
                let u = stream.finalize()?;
                deltas.push_str(&u.committed_delta);
                committed.extend(u.committed_words);
                eprintln!(
                    "{name} stream seconds={seconds} first={first:?} stable={stable:?} wall={:?} {}",
                    start.elapsed(),
                    u.committed
                );
                assert_eq!(deltas, u.committed);
                assert_eq!(join_words(&committed, false), u.committed);
                assert!(committed
                    .iter()
                    .all(|w| w.start >= 0. && w.start <= w.end && w.end <= seconds + 0.1));
                assert!(committed
                    .windows(2)
                    .all(|w| w[0].start <= w[1].start && w[0].end <= w[1].end));
                assert!(first.is_some() && stable.is_some());
                assert!(u.partial.is_empty() && u.partial_words.is_empty());
                if audio.len() < pcm.len() {
                    assert!(words(&u.committed_delta).ends_with("country"), "{name}");
                }
                if words(&u.committed) != expected {
                    mismatches.push((name, seconds));
                }
            }
            engine.release();
        }
    }
    assert!(mismatches.is_empty(), "stream mismatch: {mismatches:?}");
    Ok(())
}

#[test]
#[ignore = "requires Cohere Nano and whisper.cpp samples/jfk.wav"]
fn beyond_window() -> Result<()> {
    let root = PathBuf::from(std::env::var("ASR_MODELS")?);
    let (pcm, _) = load_wav_16k_mono(&PathBuf::from(std::env::var("ASR_JFK")?))?;
    let mut engine = AsrEngine::load(&root.join("cohere-transcribe-2.0-nano"), Some("q4_1"), None)?;
    let mut stream = engine.stream(StreamConfig {
        transcribe: TranscribeOptions {
            language: Some("en".into()),
            ..Default::default()
        },
        ..Default::default()
    });
    let mut deltas = String::new();
    let start = Instant::now();
    let audio = pcm.repeat(3);
    let (prefix, tail) = audio.split_at(2 * SAMPLE_RATE as usize);
    let chunks = tail.chunks(SAMPLE_RATE as usize / 2);
    let first = stream.push_pcm(prefix)?;
    assert_eq!(
        stream.flush()?.committed,
        first.committed,
        "no new samples, no new agreement"
    );
    for chunk in chunks {
        let u = stream.push_pcm(chunk)?;
        deltas.push_str(&u.committed_delta);
    }
    let u = stream.finalize()?;
    deltas.push_str(&u.committed_delta);
    eprintln!("33s in {:?}: {}", start.elapsed(), u.committed);
    assert_eq!(deltas, u.committed);
    assert_eq!(words(&u.committed), "and so my fellow americans ask not what your country can do for you ask what you can do for your country ".repeat(3).trim());
    Ok(())
}
