//! Live benchmarks & integration tests for native `TelegramMessenger/TinyASR`:
//! 1. Dynamic language detection (`tinylid`) & sequential flip-flop across Zipformer2 + Zapformer
//!    packs under both `LUNATIC_TINYASR_MAX_PACKS=1` (evict every switch) and `=2` (LRU warm hits).
//! 2. Exact word timestamps paired with Nemotron-3-Diarization (`assign_speakers` + `speaker_turns`).
//!
//! Run with:
//! ```sh
//! TINYASR_DIR=/tmp/tinyasr-bench \
//! TINYASR_EN_WAV=/tmp/tinyasr-bench/en.wav \
//! TINYASR_DE_WAV=/tmp/tinyasr-bench/de.wav \
//! TINYASR_KO_WAV=/tmp/tinyasr-bench/ko.wav \
//! [NEMOTRON_DIAR_DIR=/path/to/Nemotron-3-Diarization] \
//! cargo test --release --features metal -p lunatic-asr --test tinyasr_live -- --ignored --nocapture --test-threads=1
//! ```

use lunatic_asr::{
    assign_speakers, diarization_support, inspect_model, load_wav_16k_mono, speaker_letter,
    speaker_turns, AsrEngine, DiarResult, DiarTiming, ModelFamily, Segment, TimestampQuality,
    TranscribeOptions,
};
use std::path::Path;

#[test]
#[ignore = "set TINYASR_DIR + TINYASR_EN_WAV / TINYASR_DE_WAV / TINYASR_KO_WAV"]
fn tinyasr_flip_flop_lru_benchmark() {
    let dir_s = std::env::var("TINYASR_DIR").expect("set TINYASR_DIR");
    let dir = Path::new(&dir_s);

    let info = inspect_model(dir).unwrap().expect("TinyASR directory detected");
    assert_eq!(info.family, ModelFamily::TinyAsr);
    assert_eq!(info.arch, "tinyasr");
    assert_eq!(info.timestamps, TimestampQuality::Exact);
    assert!(!info.supports_translate);
    assert!(diarization_support(&info).is_ok());

    let mut clips: Vec<(&str, Vec<f32>)> = Vec::new();
    for (tag, var) in [
        ("en", "TINYASR_EN_WAV"),
        ("de", "TINYASR_DE_WAV"),
        ("ko", "TINYASR_KO_WAV"),
    ] {
        if let Ok(p) = std::env::var(var) {
            let (pcm, _) = load_wav_16k_mono(Path::new(&p)).unwrap_or_else(|e| panic!("load {var}: {e}"));
            clips.push((tag, pcm));
        }
    }
    assert!(!clips.is_empty(), "set at least TINYASR_EN_WAV");

    // Verify silence returns empty without loading any pack.
    unsafe { std::env::set_var("LUNATIC_TINYASR_MAX_PACKS", "1") };
    let mut eng1 = AsrEngine::load(dir, None, None).expect("load TinyASR (max_packs=1)");
    let silence = vec![0.0f32; 16_000];
    let (txt, _) = eng1.transcribe(&silence, &TranscribeOptions::default()).expect("silence");
    assert!(txt.trim().is_empty(), "expected empty on silence, got {txt:?}");

    // Verify explicit --lang, comma-separated --lang shortlist, and full auto agree on clip 0.
    let (tag0, pcm0) = &clips[0];
    let (txt_explicit, timing_cold) = eng1
        .transcribe(
            pcm0,
            &TranscribeOptions {
                language: Some((*tag0).to_string()),
                ..Default::default()
            },
        )
        .expect("explicit lang");
    assert!(!txt_explicit.trim().is_empty());
    assert!(timing_cold.timestamps_exact);
    assert!(!timing_cold.words.is_empty());
    if clips.len() >= 2 {
        let shortlist = format!("{},{}", clips[0].0, clips[1].0);
        let (txt_short, _) = eng1
            .transcribe(
                pcm0,
                &TranscribeOptions {
                    language: Some(shortlist),
                    ..Default::default()
                },
            )
            .expect("shortlist lang");
        assert_eq!(txt_short, txt_explicit);
    }

    // Mode A: max_packs = 1 -> every language flip-flop dynamically evicts & reloads!
    println!("\n=== Sequential flip-flop with LUNATIC_TINYASR_MAX_PACKS=1 (tinylid auto) ===");
    let mut baseline: Vec<String> = Vec::new();
    for round in 0..2 {
        for (idx, (tag, pcm)) in clips.iter().enumerate() {
            let (txt, t) = eng1
                .transcribe(pcm, &TranscribeOptions::default())
                .expect("flip-flop max_packs=1");
            let rtfx = t.audio_s / (t.total_ms / 1000.0);
            println!(
                "  round={round} lang={tag} audio={:.2}s elapsed={:6.1}ms ({:5.1}x RT) words={:2} text={txt:?}",
                t.audio_s, t.total_ms, rtfx, t.words.len()
            );
            assert!(!txt.trim().is_empty(), "empty transcript for {tag}");
            assert!(t.timestamps_exact && !t.words.is_empty());
            if round == 0 {
                baseline.push(txt);
            } else {
                assert_eq!(txt, baseline[idx], "flip-flop round 1 diverged on {tag}");
            }
        }
    }

    // Mode B: max_packs = 2 -> EN <-> DE stays warm in LRU, KO evicts LRU!
    if clips.len() >= 2 {
        unsafe { std::env::set_var("LUNATIC_TINYASR_MAX_PACKS", "2") };
        let mut eng2 = AsrEngine::load(dir, None, None).expect("load TinyASR (max_packs=2)");
        println!("\n=== Sequential flip-flop with LUNATIC_TINYASR_MAX_PACKS=2 (LRU warm hits) ===");
        let mut seq: Vec<usize> = vec![0, 1, 0, 1];
        if clips.len() >= 3 {
            seq.extend([2, 1, 2, 0]);
        }
        for (step, &idx) in seq.iter().enumerate() {
            let (tag, pcm) = &clips[idx];
            let (txt, t) = eng2
                .transcribe(pcm, &TranscribeOptions::default())
                .expect("flip-flop max_packs=2");
            let rtfx = t.audio_s / (t.total_ms / 1000.0);
            println!(
                "  step={step} lang={tag} audio={:.2}s elapsed={:6.1}ms ({:5.1}x RT) words={:2}",
                t.audio_s, t.total_ms, rtfx, t.words.len()
            );
            assert_eq!(txt, baseline[idx], "LRU mode diverged on {tag}");
        }
    }
}

#[test]
#[ignore = "set TINYASR_DIR + TINYASR_EN_WAV (and optional NEMOTRON_DIAR_DIR for real Metal diarizer)"]
fn tinyasr_word_timestamps_with_diarization() {
    let dir_s = std::env::var("TINYASR_DIR").expect("set TINYASR_DIR");
    let en_wav = std::env::var("TINYASR_EN_WAV").expect("set TINYASR_EN_WAV");
    let (pcm_a, _) = load_wav_16k_mono(Path::new(&en_wav)).expect("load EN wav");

    // Build a 2-turn clip separated by 1 s of silence (or use TINYASR_DIAR_WAV if provided).
    let pcm = if let Ok(dw) = std::env::var("TINYASR_DIAR_WAV") {
        load_wav_16k_mono(Path::new(&dw)).expect("load TINYASR_DIAR_WAV").0
    } else {
        let mut both = pcm_a.clone();
        both.extend(std::iter::repeat_n(0.0f32, 16_000));
        both.extend_from_slice(&pcm_a);
        both
    };

    let mut asr = AsrEngine::load(Path::new(&dir_s), None, None).expect("load TinyASR");
    let (txt, timing) = asr
        .transcribe(
            &pcm,
            &TranscribeOptions {
                language: Some("en".into()),
                ..Default::default()
            },
        )
        .expect("transcribe");
    assert!(!txt.trim().is_empty());
    assert!(timing.timestamps_exact);
    assert!(timing.words.len() >= 4, "expected >= 4 words, got {}", timing.words.len());

    // Monotonic exact timestamps check.
    for w in timing.words.windows(2) {
        assert!(w[0].start <= w[0].end + 1e-6);
        assert!(w[0].start <= w[1].start + 1e-6, "non-monotonic word timestamps: {:?} vs {:?}", w[0], w[1]);
    }

    // If NEMOTRON_DIAR_DIR is set, run the real Metal/Vulkan/CUDA Nemotron-3-Diarization engine
    // alongside CPU TinyASR; otherwise test `assign_speakers` + `speaker_turns` with synthetic 2-speaker segments.
    let synthetic_diar = || -> DiarResult {
        let mid = timing.audio_s / 2.0;
        let frames = (timing.audio_s / 0.08).ceil() as usize;
        let mid_f = frames / 2;
        let mut probs = vec![[0.0f32; 8]; frames];
        for (f, row) in probs.iter_mut().enumerate() {
            row[usize::from(f >= mid_f)] = 0.95;
        }
        DiarResult {
            segments: vec![
                Segment { start: 0.0, end: mid, speaker: 0 },
                Segment { start: mid, end: timing.audio_s, speaker: 1 },
            ],
            probs,
            frame_s: 0.08,
            slot_speaker: [Some(0), Some(1), None, None, None, None, None, None],
            n_speakers: 2,
            timing: DiarTiming::default(),
        }
    };
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    let diar_result: DiarResult = if let Ok(diar_dir) = std::env::var("NEMOTRON_DIAR_DIR") {
        let mut diar = lunatic_asr::Diarizer::load(Path::new(&diar_dir), None).expect("load diarizer");
        let dr = diar.diarize(&pcm).expect("diarize");
        println!(
            "Real Nemotron-3-Diarization: {} speaker(s), {} segment(s), {:.1}ms",
            dr.n_speakers,
            dr.segments.len(),
            dr.timing.total_ms
        );
        dr
    } else {
        synthetic_diar()
    };
    #[cfg(not(any(feature = "cuda", feature = "gpu")))]
    let diar_result: DiarResult = synthetic_diar();

    let labels = assign_speakers(&timing.words, &diar_result, 0.5);
    assert_eq!(labels.len(), timing.words.len());
    let turns = speaker_turns(&timing.words, &labels);
    println!("Diarized turns ({}):", turns.len());
    for turn in &turns {
        let text: String = timing.words[turn.words.clone()]
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let spk = turn.speaker.map(speaker_letter).unwrap_or_else(|| "?".into());
        println!(
            "  [{spk}] {:.2}s..{:.2}s ({} words): {text}",
            turn.start,
            turn.end,
            turn.words.len()
        );
    }
    assert!(turns.len() >= 2, "expected >= 2 speaker turns, got {}", turns.len());
}
