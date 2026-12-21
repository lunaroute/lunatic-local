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

use model::nemotron3_diar::cache::{SpeakerCache, SILENCE};

fn real_cfg() -> Nemotron3DiarConfig {
    Nemotron3DiarConfig::from_json(REAL_CONFIG).unwrap()
}

/// Synthetic pooled probabilities: speaker 0 active (above 0.5) on every row, speaker 1 on rows in `spk1`.
fn synth_probs(n: usize, spk1: std::ops::Range<usize>) -> Vec<[f32; 8]> {
    (0..n)
        .map(|i| {
            let mut p = [0.01f32; 8];
            p[0] = 0.55 + 0.4 * ((i * 37 % 101) as f32 / 100.0);
            if spk1.contains(&i) {
                p[1] = 0.6 + 0.3 * ((i * 13 % 17) as f32 / 16.0);
            }
            p
        })
        .collect()
}

#[test]
fn fifo_fills_then_pops_update_period() {
    let cfg = real_cfg();
    // Short chunks: 30 frames fit the FIFO (40); 30 + 20 = 50 overflow it, and the pop count
    // max(300, 50 - 40) is capped at the 50 frames held, so all move to the cache, uncompressed.
    let mut c = SpeakerCache::new(&cfg);
    assert!(c.step_sources().is_empty());
    let up = c.update(&synth_probs(30 + 40, 0..0), 0, 30);
    assert!(!up.compressed && up.kept.is_empty());
    assert_eq!(c.step_sources(), (0..30).collect::<Vec<i32>>());
    assert!(c.cache_sources().is_empty());
    let up = c.update(&synth_probs(30 + 20 + 40, 0..0), 30, 20);
    assert!(!up.compressed);
    assert_eq!(c.cache_sources(), (0..50).collect::<Vec<i32>>());
    assert_eq!(c.step_sources(), (0..50).collect::<Vec<i32>>()); // FIFO empty

    // First offline step: 340 chunk frames + 40 look-ahead. FIFO 340 > 40 pops max(300, 300) = 300,
    // the cache's 300 > 264 compresses it; FIFO keeps sources 300..340.
    let mut c = SpeakerCache::new(&cfg);
    let up = c.update(&synth_probs(380, 0..0), 0, 340);
    assert!(up.compressed);
    assert_eq!(up.kept.len(), 264);
    assert_eq!(c.cache_sources().len(), 264);
    let s = c.step_sources();
    assert_eq!(s.len(), 304);
    assert_eq!(s[264..], (300..340).collect::<Vec<i32>>()[..]);
    assert!(c.cache_sources().iter().all(|&v| v == SILENCE || (0..300).contains(&v)));
}

#[test]
fn compressed_cache_holds_one_silence_row_per_speaker_with_speech() {
    let cfg = real_cfg();
    let mut c = SpeakerCache::new(&cfg);
    let up = c.update(&synth_probs(380, 100..150), 0, 340);
    assert!(up.compressed);
    let src = c.cache_sources();
    assert_eq!(src.len(), 264);
    // speaker-major: each speaker's kept frames in ascending source order, closed by its one silence row;
    // 8 speakers -> 8 silence rows, and no -inf picks since 350 frames score finite.
    let groups: Vec<&[i32]> = src.split(|&v| v == SILENCE).collect();
    assert_eq!(groups.len(), 9, "{src:?}");
    assert!(groups[8].is_empty());
    for g in &groups {
        assert!(g.windows(2).all(|w| w[0] < w[1]), "group not ascending: {g:?}");
    }
    assert!(!groups[0].is_empty()); // speaker 0 speaks on every frame
    assert!(!groups[1].is_empty() && groups[1].iter().all(|v| (100..150).contains(v)), "{:?}", groups[1]);
    assert!(groups[2..8].iter().all(|g| g.is_empty()));
    assert_eq!(src.iter().filter(|&&v| v == SILENCE).count(), 8);
    for (s, p) in c.cache_rows() {
        if *s == SILENCE {
            assert_eq!(*p, [0.0f32; 8]);
        }
    }
}

#[test]
fn equal_scores_break_by_lowest_index() {
    // Speaker 0 at 0.9 on all 300 candidates: every score ties except the 36 popped frames past the
    // cache length, which the latest-frames boost lifts. Those 36 are kept, then the lowest-indexed
    // 220 of the rest (264 - 8 silence rows - 36).
    let cfg = real_cfg();
    let mut p = vec![[0.01f32; 8]; 380];
    p.iter_mut().for_each(|r| r[0] = 0.9);
    let mut c = SpeakerCache::new(&cfg);
    assert!(c.update(&p, 0, 340).compressed);
    let mut want: Vec<i32> = (0..220).chain(264..300).collect();
    want.extend([SILENCE; 8]);
    assert_eq!(c.cache_sources(), want);
}

#[test]
fn replay_matches_reference_steps() {
    let Ok(root) = std::env::var("NEMOTRON_DIAR_REF") else {
        eprintln!("skip: NEMOTRON_DIAR_REF not set");
        return;
    };
    let cfg = real_cfg();
    for clip in ["lisp2m", "en2002b"] {
        let r = RefDir::open(&Path::new(&root).join(clip)).unwrap();
        let n_steps = r.n_steps();
        assert!(n_steps > 0, "{clip}: no steps");
        let mut c = SpeakerCache::new(&cfg);
        let (mut n_compressed, mut n_tie) = (0, 0);
        for i in 0..n_steps {
            let name = |f: &str| format!("step{i:05}_{f}");
            let mut want = r.i32(&name("cache_src")).unwrap().0;
            want.extend(r.i32(&name("fifo_src")).unwrap().0);
            assert_eq!(c.step_sources(), want, "{clip} step {i}: step input rows");
            let (p, shape) = r.f32(&name("probs80")).unwrap();
            assert_eq!(shape[1], 8);
            let probs: Vec<[f32; 8]> = p.chunks_exact(8).map(|r| r.try_into().unwrap()).collect();
            let chunk_start = r.scalar(&name("chunk_start")).unwrap() as i32;
            let n_chunk = r.scalar(&name("num_chunk_frames")).unwrap() as usize;
            let up = c.update(&probs, chunk_start, n_chunk);
            assert_eq!(up.compressed, r.scalar(&name("compressed")).unwrap() != 0, "{clip} step {i}");
            let want_after = r.i32(&name("cache_src_after")).unwrap().0;
            if up.compressed {
                n_compressed += 1;
                let ref_kept: Vec<usize> = r.i32(&name("kept")).unwrap().0.iter().map(|&k| k as usize).collect();
                let mine = base_multiset(&c, &up.kept); // also checks the speaker-group layout of `kept`
                if up.kept != ref_kept {
                    // torch.topk(sorted=False) leaves the order among equal scores undefined. Accept a
                    // selection whose scores before the top-k boosts (which do not depend on how ties were
                    // broken) form the same multiset as the reference's; then adopt the reference's.
                    let theirs = base_multiset(&c, &ref_kept);
                    assert_eq!(mine, theirs, "{clip} step {i}: kept sets differ beyond ties");
                    n_tie += 1;
                    c.replace_kept(&ref_kept);
                }
            }
            assert_eq!(c.cache_sources(), want_after, "{clip} step {i}: cache after update");
        }
        println!("{clip}: replayed {n_steps} steps, {n_compressed} compressions, {n_tie} needed the tie rule");
    }
}

/// Multiset (sorted bit patterns) of the base scores of a kept list. Kept entries are speaker-major
/// candidate frame indices; the candidate count `n` marks a speaker's silence row (+inf) for the first
/// 8 occurrences and a sentinel (-inf pick) after them.
fn base_multiset(c: &SpeakerCache, kept: &[usize]) -> Vec<u32> {
    let (base, n) = (c.last_base_scores(), c.last_n_candidates());
    let n_scored = base.len() / 8;
    let mut spk = 0;
    let mut out: Vec<f32> = kept
        .iter()
        .map(|&k| {
            if k == n {
                spk += 1;
                if spk <= 8 { f32::INFINITY } else { f32::NEG_INFINITY }
            } else {
                assert!(spk < 8 && k < n, "kept index {k} after all speaker groups");
                base[spk * n_scored + k]
            }
        })
        .collect();
    out.sort_by(|a, b| a.total_cmp(b));
    out.iter().map(|v| v.to_bits()).collect()
}
