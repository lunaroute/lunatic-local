//! Live diarisation tests on Metal. Paths come from the environment (defaults shown); a test
//! prints why and returns when its model or audio is missing.
//!   NEMOTRON_DIAR_DIR   model (default ~/Models/asr/nemotron-3-diarization)
//!   NEMOTRON_DIAR_REF   reference clips (default ~/.local/share/lunatic-diar/ref)
//!   NEMOTRON_DIAR_DATA  recordings (default ~/.local/share/lunatic-diar/data)
#![cfg(all(feature = "gpu", target_os = "macos"))]
use lunatic_asr::*;
use std::path::PathBuf;

fn dir(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(default.replacen('~', &home, 1))
    })
}

fn load(wav: PathBuf) -> Option<(Diarizer, Vec<f32>)> {
    let model = dir("NEMOTRON_DIAR_DIR", "~/Models/asr/nemotron-3-diarization");
    if !is_diarizer_dir(&model) || !wav.is_file() {
        println!("SKIP: need model {} and audio {}", model.display(), wav.display());
        return None;
    }
    let (pcm, _) = load_wav_16k_mono(&wav).expect("read wav");
    Some((Diarizer::load(&model, None).expect("load diarizer"), pcm))
}

#[test]
fn memo_is_one_speaker() {
    let wav = dir("NEMOTRON_DIAR_DATA", "~/.local/share/lunatic-diar/data").join("nat-reference-16k.wav");
    let Some((mut d, pcm)) = load(wav) else { return };
    let r = d.diarize(&pcm).unwrap();
    println!("memo: {:.1} s, {} speaker(s), {} segments", pcm.len() as f64 / 16000.0, r.n_speakers, r.segments.len());
    assert_eq!(r.n_speakers, 1);
}

#[test]
fn two_speaker_excerpt_gives_two() {
    let wav = dir("NEMOTRON_DIAR_REF", "~/.local/share/lunatic-diar/ref").join("lisp2m/audio.wav");
    let Some((mut d, pcm)) = load(wav) else { return };
    let r = d.diarize(&pcm).unwrap();
    // Speaker runs: maximal stretches of consecutive segments by one speaker. The Transformers reference
    // on this clip has 4 runs (3 switches), so "alternates at least 4 times" is counted in runs.
    let switches = r.segments.windows(2).filter(|w| w[0].speaker != w[1].speaker).count();
    let runs = if r.segments.is_empty() { 0 } else { switches + 1 };
    println!("lisp2m: {} speaker(s), {} segments, {runs} runs", r.n_speakers, r.segments.len());
    assert_eq!(r.n_speakers, 2);
    assert!(runs >= 4, "only {runs} speaker runs");
}
