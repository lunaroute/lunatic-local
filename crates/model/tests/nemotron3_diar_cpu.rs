use model::nemotron3_diar::refdata::RefDir;
use model::nemotron3_diar::{is_diar_dir, Nemotron3DiarConfig};
use std::path::Path;

const REAL_CONFIG: &str = include_str!("fixtures/nemotron3_diar_config.json");

#[test]
fn config_offline_values_from_real_json() {
    let cfg = Nemotron3DiarConfig::from_json(REAL_CONFIG).unwrap();
    assert_eq!((cfg.hidden, cfg.layers, cfg.heads, cfg.head_dim, cfg.ffn), (512, 31, 8, 64, 2048));
    assert_eq!((cfg.n_mels, cfg.head_hidden), (128, 192));
    assert_eq!(cfg.rope_theta, 10000.0);
    assert_eq!((cfg.chunk_len, cfg.right_ctx, cfg.fifo_len, cfg.update_period, cfg.cache_len), (340, 40, 40, 300, 264));
    assert_eq!(cfg.silence_per_spk, 1);
    assert_eq!((cfg.score_threshold, cfg.latest_boost), (0.25, 0.05));
    // budget = 264 / 8 - 1 = 32 -> floor(32 * 0.5), floor(32 * 0.75), floor(32 * 1.5)
    assert_eq!((cfg.min_positive, cfg.strong_boosted, cfg.weak_boosted), (16, 24, 48));
    assert_eq!(cfg.max_step_frames(), 684);
    assert_eq!(model::nemotron3_diar::MODEL_TYPE, "nemotron3_diarization");
    assert_eq!((model::nemotron3_diar::N_SPK, model::nemotron3_diar::SUBSAMPLE), (8, 8));
}

#[test]
fn config_rejects_other_model_type() {
    let s = REAL_CONFIG.replace("\"model_type\": \"nemotron3_diarization\"", "\"model_type\": \"whisper\"");
    let err = Nemotron3DiarConfig::from_json(&s).unwrap_err();
    assert!(format!("{err:#}").contains("whisper"), "{err:#}");
}

#[test]
fn is_diar_dir_checks_model_type() {
    let d = tempfile::tempdir().unwrap();
    assert!(!is_diar_dir(d.path()));
    std::fs::write(d.path().join("config.json"), REAL_CONFIG).unwrap();
    assert!(is_diar_dir(d.path()));
    assert!(Nemotron3DiarConfig::from_dir(d.path()).is_ok());
    std::fs::write(d.path().join("config.json"), "{\"model_type\":\"whisper\"}").unwrap();
    assert!(!is_diar_dir(d.path()));
    assert!(!is_diar_dir(Path::new("/nonexistent/dir")));
}

#[test]
fn refdir_reads_exported_arrays() {
    let d = tempfile::tempdir().unwrap();
    let f: Vec<u8> = [1.0f32, -2.5, 3.0, 4.25, 0.0, 6.5].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(d.path().join("probs.bin"), f).unwrap();
    std::fs::write(d.path().join("ids.bin"), [7i32, -8].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(d.path().join("n_steps.bin"), 5i32.to_le_bytes()).unwrap();
    std::fs::write(
        d.path().join("index.json"),
        r#"{"probs":{"dtype":"f32","shape":[2,3],"file":"probs.bin"},
            "ids":{"dtype":"i32","shape":[2],"file":"ids.bin"},
            "num_steps":{"dtype":"i32","shape":[],"file":"n_steps.bin"}}"#,
    )
    .unwrap();
    let r = RefDir::open(d.path()).unwrap();
    assert!(r.has("probs") && !r.has("nope"));
    let (v, shape) = r.f32("probs").unwrap();
    assert_eq!((v, shape), (vec![1.0, -2.5, 3.0, 4.25, 0.0, 6.5], vec![2, 3]));
    assert_eq!(r.i32("ids").unwrap(), (vec![7, -8], vec![2]));
    assert_eq!(r.scalar("num_steps").unwrap(), 5);
    assert_eq!(r.n_steps(), 5); // the exported num_steps scalar
    // wrong dtype and missing names are errors
    assert!(r.i32("probs").is_err() && r.f32("ids").is_err() && r.f32("nope").is_err());
    assert!(r.scalar("ids").is_err());
}

#[test]
fn refdir_counts_steps_and_rejects_truncated_file() {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("a.bin"), [0u8; 4]).unwrap();
    std::fs::write(
        d.path().join("index.json"),
        r#"{"step00000_embeds":{"dtype":"f32","shape":[1],"file":"a.bin"},
            "step00001_embeds":{"dtype":"f32","shape":[1],"file":"a.bin"},
            "step00002_embeds":{"dtype":"f32","shape":[1],"file":"a.bin"},
            "short":{"dtype":"f32","shape":[2],"file":"a.bin"}}"#,
    )
    .unwrap();
    let r = RefDir::open(d.path()).unwrap();
    assert!(r.f32("short").is_err());
    assert_eq!(r.n_steps(), 3); // no num_steps: counted from the step<NNNNN>_ names
}

#[test]
fn refdir_live_clip_if_available() {
    let Ok(root) = std::env::var("NEMOTRON_DIAR_REF") else {
        eprintln!("skip: NEMOTRON_DIAR_REF not set");
        return;
    };
    let r = RefDir::open(&Path::new(&root).join("memo10s")).unwrap();
    println!("memo10s n_steps = {}", r.n_steps());
}

use model::cohere_audio::{load_wav_16k_mono, mel_frame_count, MelFrontend};

#[test]
fn mel_frames_match_whole_file_bit_for_bit() {
    // 60 s + 123 samples: 6012 frames, so (2720, 3040) and (5760, ..) lie inside / at the end of the file.
    let pcm: Vec<f32> = (0..16_000usize * 60 + 123)
        .map(|i| ((i as f32 * 0.013).sin() * 0.3) + ((i * 7919 % 101) as f32 - 50.0) * 1e-3)
        .collect();
    let fe = MelFrontend::new(None, None);
    let (all, n) = fe.extract_raw(&pcm);
    assert_eq!(n, pcm.len() / 160);
    assert_eq!(mel_frame_count(pcm.len()), pcm.len() / 160);
    for (f0, len) in [(0, 1), (0, 2720), (1, 2719), (n - 3, 3), (n - 3, 10), (2720, 3040), (5760, 3040)] {
        let part = fe.extract_raw_frames(&pcm, f0, len);
        let end = (f0 + len).min(n);
        assert_eq!(part, all[f0 * 128..end * 128], "frame0={f0} len={len}");
    }
    assert!(fe.extract_raw_frames(&pcm, n, 5).is_empty());
    assert!(fe.extract_raw_frames(&pcm, n + 7, 5).is_empty());
    assert!(fe.extract_raw_frames(&[], 0, 5).is_empty());
    assert_eq!(mel_frame_count(0), 0);
    assert_eq!(mel_frame_count(159), 0);
    assert_eq!(mel_frame_count(160), 1);
}

#[test]
fn mel_matches_reference_extractor() {
    let Ok(root) = std::env::var("NEMOTRON_DIAR_REF") else {
        eprintln!("skip: NEMOTRON_DIAR_REF not set");
        return;
    };
    let fe = MelFrontend::new(None, None);
    for clip in ["memo10s", "lisp2m"] {
        let dir = Path::new(&root).join(clip);
        let r = RefDir::open(&dir).unwrap();
        let (refmel, shape) = r.f32("mel").unwrap();
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav")).unwrap();
        let n = pcm.len() / 160; // computed here, independent of the code under test
        assert_eq!(mel_frame_count(pcm.len()), n, "{clip}");
        // The reference array holds the centred STFT's extra last frame, zeroed by the attention mask.
        assert_eq!(shape, vec![n + 1, 128], "{clip}");
        assert!(refmel[n * 128..].iter().all(|&v| v == 0.0), "{clip}: masked row not zero");
        let (mine, nm) = fe.extract_raw(&pcm);
        assert_eq!(nm, n);
        let diff = |keep: &dyn Fn(f32) -> bool| mine.iter().zip(&refmel).filter(|(_, b)| keep(**b)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let max = diff(&|_| true);
        let max_loud = diff(&|b| b > -12.0);
        println!("{clip}: frames {n} (reference rows {}), max |diff| = {max:e}, above -12: {max_loud:e}", shape[0]);
        // f32 FFT round-off: it is largest where the log is of a near-zero power (values below -12, digital silence).
        assert!(max_loud <= 1e-4, "{clip}: max diff above -12: {max_loud}");
        assert!(max <= 1e-3, "{clip}: max diff {max}");
    }
}
