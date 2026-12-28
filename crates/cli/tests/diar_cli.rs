//! Live `lunatic-local diarize` test on Metal, AMD RDNA / Intel Vulkan and CUDA. Needs NEMOTRON_DIAR_DIR (model) and NEMOTRON_DIAR_REF
//! (reference clips root with lisp2m/audio.wav); prints `SKIP: <VAR> unset` and returns when unset.
#![cfg(any(feature = "cuda", feature = "vulkan"))]
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_path(var: &str) -> Option<PathBuf> {
    let p = std::env::var_os(var).map(PathBuf::from);
    if p.is_none() {
        println!("SKIP: {var} unset");
    }
    p
}

/// 44.1 kHz stereo 16-bit WAV from 16 kHz mono samples, by linear interpolation.
fn write_44k_stereo(path: &Path, pcm: &[f32]) {
    let n = (pcm.len() as f64 * 44100.0 / 16000.0) as usize;
    let mut data = Vec::with_capacity(n * 4);
    for i in 0..n {
        let t = i as f64 * 16000.0 / 44100.0;
        let k = t as usize;
        let f = (t - k as f64) as f32;
        let a = pcm[k.min(pcm.len() - 1)];
        let b = pcm[(k + 1).min(pcm.len() - 1)];
        let s = ((a + (b - a) * f).clamp(-1.0, 1.0) * 32767.0) as i16;
        data.extend_from_slice(&s.to_le_bytes());
        data.extend_from_slice(&s.to_le_bytes());
    }
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&2u16.to_le_bytes()); // channels
    w.extend_from_slice(&44100u32.to_le_bytes());
    w.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    w.extend_from_slice(&4u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    std::fs::write(path, w).unwrap();
}

fn run_json(model: &Path, audio: &Path) -> serde_json::Value {
    let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
        .arg("diarize")
        .arg(model)
        .arg(audio)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "exit {:?}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("diarized ") && err.contains("x RT"), "timing line missing: {err}");
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn cli_json_matches_library_and_resampled_input() {
    let (Some(model), Some(reference)) = (env_path("NEMOTRON_DIAR_DIR"), env_path("NEMOTRON_DIAR_REF")) else { return };
    let wav = reference.join("lisp2m/audio.wav");
    if !lunatic_asr::is_diarizer_dir(&model) || !wav.is_file() {
        println!("SKIP: need model {} and audio {}", model.display(), wav.display());
        return;
    }
    let (pcm, _) = lunatic_asr::load_wav_16k_mono(&wav).unwrap();
    let lib = lunatic_asr::Diarizer::load(&model, None).unwrap().diarize(&pcm).unwrap();

    let cli16 = run_json(&model, &wav);
    assert_eq!(cli16["speakers"].as_u64().unwrap() as usize, lib.n_speakers);
    let segs = cli16["segments"].as_array().unwrap();
    assert_eq!(segs.len(), lib.segments.len());
    for (j, s) in segs.iter().zip(&lib.segments) {
        assert!((j["start"].as_f64().unwrap() - s.start).abs() < 1e-9);
        assert!((j["end"].as_f64().unwrap() - s.end).abs() < 1e-9);
        assert_eq!(j["speaker"].as_str().unwrap(), lunatic_asr::speaker_letter(s.speaker));
    }

    let dir = tempfile::tempdir().unwrap();
    let wav44 = dir.path().join("lisp2m-44k-stereo.wav");
    write_44k_stereo(&wav44, &pcm);
    let cli44 = run_json(&model, &wav44);
    assert_eq!(cli44["speakers"], cli16["speakers"], "44.1 kHz stereo gives the same speaker count");
    assert!(lib.n_speakers >= 2, "lisp2m is a two-speaker excerpt");

    // RTTM format and --probs-out
    let npy = dir.path().join("p.npy");
    let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
        .arg("diarize")
        .arg(&model)
        .arg(&wav)
        .arg("--probs-out")
        .arg(&npy)
        .output()
        .unwrap();
    assert!(out.status.success());
    let rttm = String::from_utf8(out.stdout).unwrap();
    assert_eq!(rttm.lines().count(), lib.segments.len());
    assert!(rttm.lines().all(|l| l.starts_with("SPEAKER audio 1 ")));
    let b = std::fs::read(&npy).unwrap();
    assert_eq!(&b[..6], b"\x93NUMPY");
    assert_eq!(b.len() % 4, 0);
}

/// Refusals exit 2 with the reason, as `transcribe` and `serve` do; nothing is loaded first.
#[test]
fn refusals_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let not_diar = dir.path().join("cohere");
    std::fs::create_dir(&not_diar).unwrap();
    std::fs::write(not_diar.join("config.json"), r#"{"model_type": "cohere_asr_v2"}"#).unwrap();
    let diar = dir.path().join("diar");
    std::fs::create_dir(&diar).unwrap();
    std::fs::write(diar.join("config.json"), r#"{"model_type": "nemotron3_diarization"}"#).unwrap();
    let audio = dir.path().join("a.wav");
    std::fs::write(&audio, b"not audio").unwrap();

    let cases: [(&Path, &[&str], &str); 6] = [
        (&not_diar, &[], "is not a Nemotron-3-Diarization checkpoint"),
        (&diar, &["--format", "xml"], "--format must be rttm or json"),
        (&diar, &["--threshold", "abc"], "invalid --threshold 'abc'"),
        (&diar, &["--min-speaker-s", "abc"], "invalid --min-speaker-s 'abc'"),
        (&diar, &["--device", "abc"], "invalid --device 'abc'"),
        (&diar, &["--device", "cpu"], "invalid --device 'cpu'"),
    ];
    for (model, extra, want) in cases {
        let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
            .arg("diarize")
            .arg(model)
            .arg(&audio)
            .args(extra)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{extra:?}: {err}");
        assert!(err.contains(want), "{extra:?}: {err}");
        assert!(!err.contains("Error:"), "a refusal is a plain message, not an error chain: {err}");
    }

    // `transcribe --diarizer --device cpu` must exit 2 before loading weights.
    let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
        .arg("transcribe")
        .arg(&not_diar)
        .arg("--diarizer")
        .arg(&diar)
        .args(["--device", "cpu"])
        .arg(&audio)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "transcribe --device cpu: {err}");
    assert!(err.contains("--device cpu"), "{err}");

    // `transcribe --min-speaker-s` without `--diarizer` or with invalid value exits 2 before loading weights.
    let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
        .arg("transcribe")
        .arg(&not_diar)
        .args(["--min-speaker-s", "0.5"])
        .arg(&audio)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "transcribe --min-speaker-s without diarizer: {err}");
    assert!(err.contains("--min-speaker-s needs --diarizer"), "{err}");

    let out = Command::new(env!("CARGO_BIN_EXE_lunatic-local"))
        .arg("transcribe")
        .arg(&not_diar)
        .arg("--diarizer")
        .arg(&diar)
        .args(["--min-speaker-s", "-1"])
        .arg(&audio)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "transcribe --min-speaker-s -1: {err}");
    assert!(err.contains("invalid --min-speaker-s '-1'"), "{err}");
}
