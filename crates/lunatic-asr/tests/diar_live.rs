//! Live diarisation tests on Metal and CUDA. Paths come from environment variables; a test prints why and
//! returns when a variable is unset or its path is missing.
//!   NEMOTRON_DIAR_DIR   Nemotron-3-Diarization checkpoint directory
//!   NEMOTRON_DIAR_REF   reference clips root (needs lisp2m/audio.wav)
//!   NEMOTRON_DIAR_DATA  full recordings (needs nat-reference-16k.wav)
#![cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))]
use lunatic_asr::*;
use std::path::PathBuf;

fn env_path(var: &str) -> Option<PathBuf> {
    let p = std::env::var_os(var).map(PathBuf::from);
    if p.is_none() {
        println!("SKIP: {var} unset");
    }
    p
}

fn load(root_var: &str, rel: &str) -> Option<(Diarizer, Vec<f32>)> {
    let model = env_path("NEMOTRON_DIAR_DIR")?;
    let wav = env_path(root_var)?.join(rel);
    if !is_diarizer_dir(&model) || !wav.is_file() {
        println!("SKIP: need model {} and audio {}", model.display(), wav.display());
        return None;
    }
    let (pcm, _) = load_wav_16k_mono(&wav).expect("read wav");
    Some((Diarizer::load(&model, None).expect("load diarizer"), pcm))
}

#[test]
fn memo_is_one_speaker() {
    let Some((mut d, pcm)) = load("NEMOTRON_DIAR_DATA", "nat-reference-16k.wav") else { return };
    let r = d.diarize(&pcm).unwrap();
    println!("memo: {:.1} s, {} speaker(s), {} segments", pcm.len() as f64 / 16000.0, r.n_speakers, r.segments.len());
    assert_eq!(r.n_speakers, 1);
}

#[test]
fn two_speaker_excerpt_gives_two() {
    let Some((mut d, pcm)) = load("NEMOTRON_DIAR_REF", "lisp2m/audio.wav") else { return };
    let r = d.diarize(&pcm).unwrap();
    // Speaker runs: maximal stretches of consecutive segments by one speaker. The Transformers reference
    // on this clip has 4 runs (3 switches), so "alternates at least 4 times" is counted in runs.
    let switches = r.segments.windows(2).filter(|w| w[0].speaker != w[1].speaker).count();
    let runs = if r.segments.is_empty() { 0 } else { switches + 1 };
    println!("lisp2m: {} speaker(s), {} segments, {runs} runs", r.n_speakers, r.segments.len());
    assert_eq!(r.n_speakers, 2);
    assert!(runs >= 4, "only {runs} speaker runs");
}
