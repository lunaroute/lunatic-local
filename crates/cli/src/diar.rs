//! `lunatic-local diarize`: output formats (RTTM, JSON, NPY probabilities) and the command body.

use anyhow::{Context, Result};
use lunatic_asr::voice_id::{
    resolve_operating_point, validate_candidates_json, CandidateProfile, DiarAttribution,
    OperatingPoint, SpeakerEmbeddingEngine,
};
use lunatic_asr::{speaker_letter, DiarResult};
use std::path::Path;

/// One RTTM `SPEAKER` line per segment, speakers lettered `A`, `B`, ...
pub fn format_rttm(file_id: &str, d: &DiarResult) -> String {
    // RTTM is whitespace-delimited, so a file id with spaces would shift every later field.
    let file_id: String = file_id.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect();
    let mut out = String::new();
    for s in &d.segments {
        out.push_str(&format!(
            "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> {} <NA> <NA>\n",
            s.start,
            s.end - s.start,
            speaker_letter(s.speaker)
        ));
    }
    out
}

/// Segments JSON readable by `tools/diar_reference/score.py der`.
pub fn format_diar_json(d: &DiarResult) -> String {
    format_diar_json_with_voice_id(d, None)
}

/// [`format_diar_json`] with optional top-level `speaker_identities` / `speaker_embeddings` and
/// `timing.voice_id_ms` when Voice ID attribution ran.
pub fn format_diar_json_with_voice_id(d: &DiarResult, attr: Option<&DiarAttribution>) -> String {
    let t = &d.timing;
    let segments: Vec<_> = d
        .segments
        .iter()
        .map(|s| serde_json::json!({ "start": s.start, "end": s.end, "speaker": speaker_letter(s.speaker) }))
        .collect();
    let mut timing = serde_json::json!({
        "audio_s": t.audio_s, "mel_ms": t.mel_ms, "embed_ms": t.embed_ms, "steps_ms": t.steps_ms,
        "cache_ms": t.cache_ms, "total_ms": t.total_ms, "n_steps": t.n_steps, "rtfx": t.rtfx(),
    });
    if let Some(attr) = attr {
        if let Some(obj) = timing.as_object_mut() {
            obj.insert("voice_id_ms".to_string(), serde_json::json!((attr.voice_id_ms * 100.0).round() / 100.0));
        }
    }
    let mut v = serde_json::json!({
        "duration": t.audio_s,
        "frame_s": d.frame_s,
        "speakers": d.n_speakers,
        "segments": segments,
        "timing": timing,
    });
    crate::diar_format::voice_id_fields(&mut v, attr);
    serde_json::to_string_pretty(&v).expect("json")
}

/// Write `probs` as an NPY v1.0 file, `<f4`, shape `(n, 8)`.
pub fn write_probs_npy(path: &Path, probs: &[[f32; 8]]) -> Result<()> {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 8), }}", probs.len());
    // Magic (6) + version (2) + length (2) + header must be a multiple of 64, ending in a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + probs.len() * 32);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for row in probs {
        for v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// The stderr timing line `diarize` and `transcribe --diarizer` print.
pub fn timing_line(r: &DiarResult) -> String {
    let t = &r.timing;
    format!(
        "diarized {:.2}s in {:.2} ms ({:.1}x RT | mel={:.2}ms embed={:.2}ms steps={:.2}ms cache={:.2}ms | {} steps, {} speakers)",
        t.audio_s, t.total_ms, t.rtfx(), t.mel_ms, t.embed_ms, t.steps_ms, t.cache_ms, t.n_steps, r.n_speakers
    )
}

/// Voice ID flags for `diarize`. `--accept-threshold` is Voice ID's accept threshold;
/// `--threshold` stays the diariser's speaker threshold.
#[derive(Default)]
pub struct DiarVoiceIdArgs<'a> {
    pub speaker_model: Option<&'a str>,
    pub candidates: Option<&'a str>,
    pub identify_speakers: bool,
    pub return_speaker_embeddings: bool,
    pub accept_threshold: Option<&'a str>,
    pub ambiguity_margin: Option<&'a str>,
    pub min_speech_ms: Option<&'a str>,
}

/// Check `diarize`'s checkpoint and flags before anything is loaded. `Err` is the refusal message, which
/// the command prints before exiting 2, as `transcribe` and `serve` do for theirs.
pub fn check_args(
    model_dir: &Path,
    format: &str,
    threshold: Option<&str>,
    min_speaker_s: Option<&str>,
    voice: Option<&DiarVoiceIdArgs>,
) -> std::result::Result<lunatic_asr::DiarOptions, String> {
    if !lunatic_asr::is_diarizer_dir(model_dir) {
        return Err(format!("{} is not a Nemotron-3-Diarization checkpoint", model_dir.display()));
    }
    if format != "rttm" && format != "json" {
        return Err(format!("--format must be rttm or json, got '{format}'"));
    }
    if let Some(v) = voice {
        let overrides = v.accept_threshold.is_some() || v.ambiguity_margin.is_some() || v.min_speech_ms.is_some();
        if v.speaker_model.is_none() {
            return Err("--speaker-model <spk_dir> is required for Voice ID options".into());
        }
        if !v.identify_speakers && !v.return_speaker_embeddings && v.candidates.is_none() && !overrides {
            return Err("--speaker-model needs --identify-speakers or --return-speaker-embeddings".into());
        }
        if format != "json" {
            return Err("--identify-speakers and --return-speaker-embeddings need --format json".into());
        }
        if v.candidates.is_some() && !v.identify_speakers {
            return Err("--candidates requires --identify-speakers".into());
        }
        if overrides && !v.identify_speakers {
            return Err("--accept-threshold, --margin and --min-speech-ms require --identify-speakers".into());
        }
        if v.identify_speakers && v.candidates.is_none() {
            return Err("--identify-speakers requires --candidates <file.json>".into());
        }
    }
    let mut opts = lunatic_asr::DiarOptions::default();
    if let Some(v) = threshold {
        let t: f32 = v.parse().map_err(|_| format!("invalid --threshold '{v}'"))?;
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(format!("invalid --threshold '{v}' (must be in 0..=1)"));
        }
        opts.threshold = t;
    }
    if let Some(v) = min_speaker_s {
        let s: f64 = v.parse().map_err(|_| format!("invalid --min-speaker-s '{v}'"))?;
        if !s.is_finite() || s < 0.0 {
            return Err(format!("invalid --min-speaker-s '{v}' (must be >= 0)"));
        }
        opts.min_speaker_s = s;
    }
    Ok(opts)
}

/// Validate `--device <N>` for `diarize` (numeric GPU ordinal; `cpu` and non-numeric values are refused).
pub fn parse_diar_device(device: Option<&str>) -> std::result::Result<Option<usize>, String> {
    match device {
        None => Ok(None),
        Some(v) => v
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| format!("invalid --device '{v}' (expected numeric GPU ordinal)")),
    }
}

/// Loaded Voice ID settings for one CLI run (`diarize` / `transcribe --speaker-model`).
pub struct DiarVoiceId {
    pub engine: SpeakerEmbeddingEngine,
    pub candidates: Option<Vec<CandidateProfile>>,
    pub operating_point: Option<OperatingPoint>,
    pub return_speaker_embeddings: bool,
}

/// Load `speaker_dir` and validate `voice`'s candidates and overrides before any audio is decoded.
pub fn load_voice_id(voice: &DiarVoiceIdArgs, speaker_dir: &Path) -> Result<DiarVoiceId> {
    let engine = SpeakerEmbeddingEngine::load(speaker_dir)?;
    let info = engine.info();
    let overrides = crate::voice_http::parse_match_overrides(
        voice.accept_threshold,
        voice.ambiguity_margin,
        voice.min_speech_ms,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (candidates, operating_point) = if voice.identify_speakers {
        let path = voice.candidates.context("--identify-speakers requires --candidates <file.json>")?;
        let raw = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let candidates = validate_candidates_json(&raw, &info.model_key, info.dimension)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let op = resolve_operating_point(info.operating_point.as_ref(), &overrides)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        (Some(candidates), Some(op))
    } else {
        (None, info.operating_point)
    };
    Ok(DiarVoiceId {
        engine,
        candidates,
        operating_point,
        return_speaker_embeddings: voice.return_speaker_embeddings,
    })
}

/// The `diarize` command body: decode `audio` (any format `transcribe` accepts), diarise, print.
/// `format`, `opts`, and `device` come from [`check_args`] / [`parse_diar_device`].
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub fn run(
    model_dir: &Path,
    audio: &Path,
    format: &str,
    opts: &lunatic_asr::DiarOptions,
    probs_out: Option<&Path>,
    device: Option<usize>,
    voice: Option<&DiarVoiceIdArgs>,
) -> Result<()> {
    // Load before decoding, so the checkpoint's mapped pages are released before the whole-file PCM
    // exists; the encoded bytes are dropped as soon as they are decoded.
    let mut diarizer = lunatic_asr::Diarizer::load(model_dir, device)?;
    let voice_id = match voice.and_then(|v| v.speaker_model.map(|dir| (v, dir))) {
        Some((v, dir)) => Some(load_voice_id(v, Path::new(dir))?),
        None => None,
    };
    let (pcm, _) = lunatic_asr::load_wav_16k_mono(audio)?;
    let r = diarizer.diarize_with(&pcm, opts)?;
    eprintln!("{}", timing_line(&r));
    if let Some(p) = probs_out {
        write_probs_npy(p, &r.probs)?;
    }
    let attr = match &voice_id {
        Some(v) => Some(
            lunatic_asr::voice_id::attribute_diarized_speakers(
                &pcm,
                &r,
                &v.engine,
                v.candidates.as_deref(),
                v.operating_point.as_ref(),
                v.return_speaker_embeddings,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        ),
        None => None,
    };
    if format == "json" {
        println!("{}", format_diar_json_with_voice_id(&r, attr.as_ref()));
    } else {
        let id = audio.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
        print!("{}", format_rttm(id, &r));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lunatic_asr::{DiarTiming, Segment};

    fn sample() -> DiarResult {
        DiarResult {
            frame_s: 0.01,
            probs: vec![[0.25; 8]; 2],
            slot_speaker: [None; 8],
            segments: vec![
                Segment { speaker: 0, start: 1.0, end: 2.5 },
                Segment { speaker: 1, start: 2.25, end: 3.0 },
            ],
            n_speakers: 2,
            timing: DiarTiming { audio_s: 4.0, total_ms: 100.0, n_steps: 1, ..Default::default() },
        }
    }

    #[test]
    fn rttm_lines() {
        let s = format_rttm("rec", &sample());
        assert_eq!(
            s,
            "SPEAKER rec 1 1.000 1.500 <NA> <NA> A <NA> <NA>\nSPEAKER rec 1 2.250 0.750 <NA> <NA> B <NA> <NA>\n"
        );
    }

    #[test]
    fn rttm_spaced_file_id_keeps_fields_aligned() {
        let s = format_rttm("New Recording 3", &sample());
        let f: Vec<&str> = s.lines().nth(1).unwrap().split_whitespace().collect();
        assert_eq!(f.len(), 10);
        assert_eq!(f[1], "New_Recording_3");
        assert_eq!((f[3], f[4], f[7]), ("2.250", "0.750", "B"));
    }

    #[test]
    fn json_is_scoreable() {
        let v: serde_json::Value = serde_json::from_str(&format_diar_json(&sample())).unwrap();
        assert_eq!(v["duration"], 4.0);
        assert_eq!(v["speakers"], 2);
        assert_eq!(v["frame_s"], 0.01);
        let segs = v["segments"].as_array().unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[1]["speaker"], "B");
        assert_eq!(segs[1]["start"], 2.25);
        assert_eq!(segs[1]["end"], 3.0);
        assert!(v["timing"]["total_ms"].is_number());
    }

    #[test]
    fn diar_json_with_voice_id_appends_identities_and_embeddings() {
        use lunatic_asr::voice_id::{
            DiarAttribution, EmbeddingStatus, RecognitionOutcome, SpeakerEmbeddingResult,
            SpeakerIdentity,
        };

        let d = sample();
        // No attribution: byte-identical to the existing formatter.
        assert_eq!(format_diar_json_with_voice_id(&d, None), format_diar_json(&d));

        let attr = DiarAttribution {
            identities: Some(vec![SpeakerIdentity {
                speaker: "A".into(),
                status: RecognitionOutcome::Matched,
                voiceprint_id: Some("p1".into()),
                name: Some("Alex".into()),
            }]),
            embeddings: Some(vec![SpeakerEmbeddingResult {
                speaker: "A".into(),
                status: EmbeddingStatus::Ok,
                model_key: "k".into(),
                dimension: 2,
                embedding: Some(vec![0.5, 0.25]),
                speech_ms: 4_200,
            }]),
            voice_id_ms: 12.345,
        };
        let base: serde_json::Value = serde_json::from_str(&format_diar_json(&d)).unwrap();
        let v: serde_json::Value =
            serde_json::from_str(&format_diar_json_with_voice_id(&d, Some(&attr))).unwrap();
        for k in ["duration", "frame_s", "speakers", "segments"] {
            assert_eq!(v[k], base[k], "{k}");
        }
        for k in ["audio_s", "mel_ms", "embed_ms", "steps_ms", "cache_ms", "total_ms", "n_steps", "rtfx"] {
            assert_eq!(v["timing"][k], base["timing"][k], "timing.{k}");
        }
        assert_eq!(
            v["speaker_identities"][0],
            serde_json::json!({"speaker": "A", "status": "matched", "voiceprint_id": "p1", "name": "Alex"})
        );
        assert_eq!(
            v["speaker_embeddings"][0],
            serde_json::json!({
                "speaker": "A", "status": "ok", "model_key": "k", "dimension": 2,
                "embedding": [0.5, 0.25], "speech_ms": 4200
            })
        );
        assert_eq!(v["timing"]["voice_id_ms"], 12.35);
    }

    #[test]
    fn check_args_refuses_voice_id_flags_on_rttm() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "nemotron3_diarization"}"#).unwrap();
        let identify = DiarVoiceIdArgs {
            speaker_model: Some("spk"),
            candidates: Some("c.json"),
            identify_speakers: true,
            ..Default::default()
        };
        let embeddings = DiarVoiceIdArgs {
            speaker_model: Some("spk"),
            return_speaker_embeddings: true,
            ..Default::default()
        };
        for voice in [&identify, &embeddings] {
            let err = check_args(dir.path(), "rttm", None, None, Some(voice)).unwrap_err();
            assert!(err.contains("json"), "{err}");
            assert!(check_args(dir.path(), "json", None, None, Some(voice)).is_ok());
        }
        // Voice ID options need a speaker model, and identify needs candidates.
        let no_model = DiarVoiceIdArgs { identify_speakers: true, candidates: Some("c.json"), ..Default::default() };
        assert!(check_args(dir.path(), "json", None, None, Some(&no_model)).is_err());
        let no_candidates = DiarVoiceIdArgs {
            speaker_model: Some("spk"),
            identify_speakers: true,
            ..Default::default()
        };
        assert!(check_args(dir.path(), "json", None, None, Some(&no_candidates)).is_err());
        // --candidates and threshold overrides need --identify-speakers.
        let unused = DiarVoiceIdArgs {
            speaker_model: Some("spk"),
            return_speaker_embeddings: true,
            candidates: Some("c.json"),
            ..Default::default()
        };
        assert!(check_args(dir.path(), "json", None, None, Some(&unused)).is_err());
        let overrides = DiarVoiceIdArgs {
            speaker_model: Some("spk"),
            return_speaker_embeddings: true,
            accept_threshold: Some("0.5"),
            ..Default::default()
        };
        assert!(check_args(dir.path(), "json", None, None, Some(&overrides)).is_err());
    }

    #[test]
    fn npy_header_and_payload() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("p.npy");
        let mut probs = vec![[0.0f32; 8]; 2];
        probs[1][7] = 0.5;
        write_probs_npy(&p, &probs).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..6], b"\x93NUMPY");
        assert_eq!(&b[6..8], &[1, 0]);
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
        assert!(header.contains("'descr': '<f4'"), "{header}");
        assert!(header.contains("'fortran_order': False"), "{header}");
        assert!(header.contains("'shape': (2, 8)"), "{header}");
        assert!(header.ends_with('\n'));
        assert_eq!((10 + hlen) % 64, 0, "header padded to 64");
        let payload = &b[10 + hlen..];
        assert_eq!(payload.len(), 64);
        assert_eq!(f32::from_le_bytes(payload[60..64].try_into().unwrap()), 0.5);
    }

    #[test]
    fn check_args_rejects_nonfinite_and_out_of_range_floats() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "nemotron3_diarization"}"#).unwrap();
        for bad in ["NaN", "inf", "-0.1", "1.5"] {
            assert!(check_args(dir.path(), "rttm", Some(bad), None, None).is_err(), "threshold {bad}");
        }
        for bad in ["NaN", "inf", "-1"] {
            assert!(check_args(dir.path(), "rttm", None, Some(bad), None).is_err(), "min_speaker_s {bad}");
        }
        let ok = check_args(dir.path(), "json", Some("0.5"), Some("0"), None).unwrap();
        assert_eq!((ok.threshold, ok.min_speaker_s), (0.5, 0.0));
    }

    #[test]
    fn parse_diar_device_validates_ordinal() {
        assert_eq!(parse_diar_device(None).unwrap(), None);
        assert_eq!(parse_diar_device(Some("0")).unwrap(), Some(0));
        assert_eq!(parse_diar_device(Some("2")).unwrap(), Some(2));
        for bad in ["cpu", "abc", "-1", ""] {
            assert!(parse_diar_device(Some(bad)).is_err(), "device {bad}");
        }
    }
}
