//! Speaker-labelled transcription responses: OpenAI `diarized_json`, a `verbose_json` carrying speakers, and
//! `Speaker A: ...` text. Pure functions over a `DiarResult`, so they compile on every platform.

use lunatic_asr::stream::join_words;
use lunatic_asr::{assign_speakers, speaker_letter, speaker_turns, DiarResult, Task, Turn};
use model::cohere_asr::{estimate_word_timestamps, is_cjk_char, CohereTiming, WordTimestamp};
use serde_json::{json, Value};

/// Speaker probability threshold for labelling words (the `DiarOptions` default).
const LABEL_THRESHOLD: f32 = 0.5;

/// Words with a speaker each, grouped into turns.
#[derive(Debug, Clone)]
pub struct Labelled {
    pub words: Vec<WordTimestamp>,
    pub speakers: Vec<Option<usize>>,
    pub turns: Vec<Turn>,
    pub n_speakers: usize,
    pub diar_ms: f64,
}

/// Label each word of `text` with a speaker. Uses `tm.words`, or character-proportional estimates over the
/// whole clip when there are none.
pub fn label_words(text: &str, tm: &CohereTiming, diar: &DiarResult) -> Labelled {
    let words = if tm.words.is_empty() { estimate_word_timestamps(text, 0.0, tm.audio_s) } else { tm.words.clone() };
    let mut speakers = assign_speakers(&words, diar, LABEL_THRESHOLD);
    let mut n_speakers = diar.n_speakers;
    // Words but nobody found to attribute them to (a short or odd clip): one speaker, A.
    if !words.is_empty() && speakers.iter().all(|s| s.is_none()) {
        speakers = vec![Some(0); words.len()];
        n_speakers = n_speakers.max(1);
    }
    let turns = speaker_turns(&words, &speakers);
    // Each word carries its turn's speaker, so words and turns always agree.
    for t in &turns {
        for s in &mut speakers[t.words.clone()] {
            *s = t.speaker;
        }
    }
    Labelled { words, speakers, turns, n_speakers, diar_ms: diar.timing.total_ms }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn speaker_json(s: Option<usize>) -> Value {
    // Words and turns always have a speaker once there are words; `A` only backs the empty edge.
    Value::String(speaker_letter(s.unwrap_or(0)))
}

fn turn_text(l: &Labelled, t: &Turn) -> String {
    join_words(&l.words[t.words.clone()], false)
}

fn words_json(l: &Labelled, leading_space_words: bool) -> Vec<Value> {
    l.words
        .iter()
        .zip(&l.speakers)
        .map(|(w, s)| {
            let starts_cjk = w.word.chars().next().is_some_and(is_cjk_char);
            let word = if leading_space_words && !starts_cjk && !w.word.starts_with(' ') {
                format!(" {}", w.word)
            } else {
                w.word.clone()
            };
            json!({ "word": word, "start": w.start, "end": w.end, "speaker": speaker_json(*s) })
        })
        .collect()
}

/// OpenAI's `diarized_json` (`task`, `duration`, `text`, `segments`, `usage`) plus `words` and `speakers`.
pub fn format_diarized_json(text: &str, tm: &CohereTiming, l: &Labelled) -> String {
    let dur = round3(tm.audio_s);
    let segments: Vec<Value> = l
        .turns
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({
                "type": "transcript.text.segment",
                "id": format!("seg_{i}"),
                "start": t.start,
                "end": t.end,
                "speaker": speaker_json(t.speaker),
                "text": turn_text(l, t),
            })
        })
        .collect();
    json!({
        "task": "transcribe",
        "duration": dur,
        "text": text,
        "segments": segments,
        "usage": { "type": "duration", "seconds": dur },
        "words": words_json(l, false),
        "speakers": l.n_speakers,
    })
    .to_string()
}

/// Today's `verbose_json` with a `speaker` on each word, one segment per speaker turn, a top-level `speakers`
/// count and `usage.diar_ms`.
pub fn format_verbose_json_diarized(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    task: Task,
    leading_space_words: bool,
    l: &Labelled,
) -> String {
    let dur = round3(tm.audio_s);
    let segments: Vec<Value> = l
        .turns
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({
                "id": i,
                "start": t.start,
                "end": t.end,
                "speaker": speaker_json(t.speaker),
                "text": turn_text(l, t),
            })
        })
        .collect();
    json!({
        "task": task.as_str(),
        "language": lang.unwrap_or("auto"),
        "duration": dur,
        "text": text,
        "words": words_json(l, leading_space_words),
        "timestamps_exact": tm.timestamps_exact,
        "segments": segments,
        "speakers": l.n_speakers,
        "usage": {
            "audio_s": dur,
            "elapsed_ms": (tm.total_ms * 100.0).round() / 100.0,
            "rtfx": (tm.rtfx() * 10.0).round() / 10.0,
            "mel_ms": (tm.mel_ms * 100.0).round() / 100.0,
            "enc_ms": (tm.enc_ms * 100.0).round() / 100.0,
            "dec_ms": (tm.dec_ms * 100.0).round() / 100.0,
            "tokens": tm.n_tokens,
            "diar_ms": (l.diar_ms * 100.0).round() / 100.0,
        }
    })
    .to_string()
}

/// `Speaker A: <turn text>` paragraphs separated by a blank line.
pub fn format_speaker_text(l: &Labelled) -> String {
    l.turns
        .iter()
        .map(|t| format!("Speaker {}: {}", speaker_letter(t.speaker.unwrap_or(0)), turn_text(l, t)))
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr_http::format_transcription_response_with_opts;
    use lunatic_asr::{DiarTiming, Segment};
    use lunatic_asr::assign_speakers;
    use std::collections::BTreeSet;

    fn keys(v: &Value) -> BTreeSet<String> {
        v.as_object().unwrap().keys().cloned().collect()
    }

    fn tm_words(words: &[(&str, f64, f64)], audio_s: f64, exact: bool) -> CohereTiming {
        CohereTiming {
            audio_s,
            mel_ms: 1.0,
            enc_ms: 20.0,
            dec_ms: 10.0,
            total_ms: 31.0,
            enc_frames: 25,
            n_tokens: 4,
            words: words
                .iter()
                .map(|(w, s, e)| WordTimestamp { word: w.to_string(), start: *s, end: *e })
                .collect(),
            timestamps_exact: exact,
        }
    }

    /// Two speakers on 10 ms frames: slot 0 speaks the first `a` frames, slot 1 the next `b`.
    fn diar(a: usize, b: usize, n_speakers: usize) -> DiarResult {
        let mut probs = Vec::new();
        for _ in 0..a {
            let mut p = [0.0f32; 8];
            p[0] = 0.9;
            probs.push(p);
        }
        for _ in 0..b {
            let mut p = [0.0f32; 8];
            p[1] = 0.9;
            probs.push(p);
        }
        let mut slot_speaker = [None; 8];
        let mut segments = Vec::new();
        if n_speakers > 0 {
            slot_speaker[0] = Some(0);
            segments.push(Segment { speaker: 0, start: 0.0, end: a as f64 * 0.01 });
        }
        if n_speakers > 1 {
            slot_speaker[1] = Some(1);
            segments.push(Segment { speaker: 1, start: a as f64 * 0.01, end: (a + b) as f64 * 0.01 });
        }
        DiarResult {
            frame_s: 0.01,
            probs,
            slot_speaker,
            segments,
            n_speakers,
            timing: DiarTiming { total_ms: 12.345, ..Default::default() },
        }
    }

    fn two_speaker_case() -> (CohereTiming, DiarResult) {
        let tm = tm_words(&[("hello", 0.0, 0.5), ("there", 0.5, 1.0), ("hi", 1.0, 1.5), ("back", 1.5, 2.0)], 2.0, true);
        (tm, diar(100, 100, 2))
    }

    #[test]
    fn diarized_json_matches_openai_schema() {
        let (tm, d) = two_speaker_case();
        let l = label_words("hello there hi back", &tm, &d);
        let v: Value = serde_json::from_str(&format_diarized_json("hello there hi back", &tm, &l)).unwrap();
        let top: BTreeSet<String> =
            ["task", "duration", "text", "segments", "usage", "words", "speakers"].iter().map(|s| s.to_string()).collect();
        assert_eq!(keys(&v), top);
        assert_eq!(v["task"], "transcribe");
        assert_eq!(v["duration"], 2.0);
        assert_eq!(v["speakers"], 2);
        let segs = v["segments"].as_array().unwrap();
        assert_eq!(segs.len(), 2);
        let seg_keys: BTreeSet<String> =
            ["type", "id", "start", "end", "speaker", "text"].iter().map(|s| s.to_string()).collect();
        assert_eq!(keys(&segs[0]), seg_keys);
        assert_eq!(segs[0]["type"], "transcript.text.segment");
        assert_eq!(segs[0]["id"], "seg_0");
        assert_eq!(segs[1]["id"], "seg_1");
        assert_eq!(segs[0]["speaker"], "A");
        assert_eq!(segs[1]["speaker"], "B");
        assert_eq!(segs[0]["text"], "hello there");
        assert_eq!(segs[1]["text"], "hi back");
        assert_eq!(v["usage"], json!({"type": "duration", "seconds": 2.0}));
        assert_eq!(v["words"][2], json!({"word": "hi", "start": 1.0, "end": 1.5, "speaker": "B"}));
    }

    #[test]
    fn verbose_json_diarized_adds_only_speaker_fields() {
        let (tm, d) = two_speaker_case();
        let text = "hello there hi back";
        let l = label_words(text, &tm, &d);
        let (old, _) = format_transcription_response_with_opts(text, &tm, Some("en"), "verbose_json", true);
        let old: Value = serde_json::from_str(&old).unwrap();
        let new: Value =
            serde_json::from_str(&format_verbose_json_diarized(text, &tm, Some("en"), Task::Transcribe, true, &l)).unwrap();
        let extra: BTreeSet<String> = keys(&new).difference(&keys(&old)).cloned().collect();
        assert_eq!(extra, BTreeSet::from(["speakers".to_string()]));
        assert!(keys(&old).is_subset(&keys(&new)));
        let usage_extra: BTreeSet<String> = keys(&new["usage"]).difference(&keys(&old["usage"])).cloned().collect();
        assert_eq!(usage_extra, BTreeSet::from(["diar_ms".to_string()]));
        assert_eq!(new["usage"]["diar_ms"], 12.35);
        for (o, n) in old["words"].as_array().unwrap().iter().zip(new["words"].as_array().unwrap()) {
            let wextra: BTreeSet<String> = keys(n).difference(&keys(o)).cloned().collect();
            assert_eq!(wextra, BTreeSet::from(["speaker".to_string()]));
            assert_eq!(o["word"], n["word"]);
        }
        assert_eq!(new["words"][0]["speaker"], "A");
        assert_eq!(new["words"][3]["speaker"], "B");
        // Everything else is unchanged.
        for k in ["task", "language", "duration", "text", "timestamps_exact"] {
            assert_eq!(old[k], new[k], "{k}");
        }
        assert_eq!(new["speakers"], 2);
        let segs = new["segments"].as_array().unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(keys(&segs[0]), ["id", "start", "end", "speaker", "text"].iter().map(|s| s.to_string()).collect());
        assert_eq!(segs[1]["speaker"], "B");
        assert_eq!(segs[1]["id"], 1);
    }

    #[test]
    fn estimated_words_still_labelled() {
        // Estimated word times over 2 s: hello 0-0.625, there 0.625-1.25, hi 1.25-1.5, back 1.5-2.0.
        // Speaker A talks 0-0.1 s and B 1.9-2.0 s, so "there" is more than 0.5 s from any segment and gets
        // no speaker from the diarizer; it must still carry its turn's letter.
        let mut probs = vec![[0.0f32; 8]; 200];
        for p in &mut probs[0..10] {
            p[0] = 0.9;
        }
        for p in &mut probs[190..200] {
            p[1] = 0.9;
        }
        let mut slot_speaker = [None; 8];
        slot_speaker[0] = Some(0);
        slot_speaker[1] = Some(1);
        let d = DiarResult {
            frame_s: 0.01,
            probs,
            slot_speaker,
            segments: vec![
                Segment { speaker: 0, start: 0.0, end: 0.1 },
                Segment { speaker: 1, start: 1.9, end: 2.0 },
            ],
            n_speakers: 2,
            timing: DiarTiming::default(),
        };
        let tm = tm_words(&[], 2.0, false);
        let text = "hello there hi back";
        let raw = assign_speakers(&estimate_word_timestamps(text, 0.0, 2.0), &d, 0.5);
        assert_eq!(raw[1], None, "setup: 'there' has no speaker from the diarizer");
        let l = label_words(text, &tm, &d);
        assert_eq!(l.words.len(), 4);
        let v: Value =
            serde_json::from_str(&format_verbose_json_diarized(text, &tm, None, Task::Transcribe, false, &l)).unwrap();
        assert_eq!(v["timestamps_exact"], false);
        let letters: Vec<&str> = v["words"].as_array().unwrap().iter().map(|w| w["speaker"].as_str().unwrap()).collect();
        assert_eq!(letters, ["A", "A", "B", "B"]);
        let segs = v["segments"].as_array().unwrap();
        assert_eq!(segs[0]["text"], "hello there");
        assert_eq!(segs[0]["speaker"], "A");
    }

    #[test]
    fn words_without_any_speaker_are_labelled_a() {
        let tm = tm_words(&[("hello", 0.0, 0.5), ("there", 0.5, 1.0)], 1.0, true);
        let d = diar(0, 0, 0);
        let l = label_words("hello there", &tm, &d);
        assert_eq!(l.n_speakers, 1);
        assert_eq!(l.turns.len(), 1);
        let v: Value = serde_json::from_str(&format_diarized_json("hello there", &tm, &l)).unwrap();
        assert_eq!(v["speakers"], 1);
        assert_eq!(v["segments"][0]["speaker"], "A");
        assert_eq!(v["segments"][0]["text"], "hello there");
        assert_eq!(v["words"][1]["speaker"], "A");
        assert_eq!(format_speaker_text(&l), "Speaker A: hello there");
    }

    #[test]
    fn silence_gives_empty_segments() {
        let tm = tm_words(&[], 0.5, false);
        let d = diar(0, 0, 0);
        let l = label_words("", &tm, &d);
        assert!(l.turns.is_empty());
        let v: Value = serde_json::from_str(&format_diarized_json("", &tm, &l)).unwrap();
        assert_eq!(v["segments"], json!([]));
        assert_eq!(v["speakers"], 0);
        assert_eq!(v["text"], "");
        let v: Value = serde_json::from_str(&format_verbose_json_diarized("", &tm, None, Task::Transcribe, false, &l)).unwrap();
        assert_eq!(v["segments"], json!([]));
        assert_eq!(v["speakers"], 0);
        assert_eq!(format_speaker_text(&l), "");
    }

    #[test]
    fn speaker_text_paragraphs() {
        let (tm, d) = two_speaker_case();
        let l = label_words("hello there hi back", &tm, &d);
        assert_eq!(format_speaker_text(&l), "Speaker A: hello there\n\nSpeaker B: hi back");
    }

    #[test]
    fn undiarised_verbose_json_unchanged() {
        // Captured from `format_response` before the diarised formatters existed.
        let tm = CohereTiming {
            audio_s: 2.0,
            mel_ms: 1.0,
            enc_ms: 20.0,
            dec_ms: 10.0,
            total_ms: 31.0,
            enc_frames: 25,
            n_tokens: 4,
            ..Default::default()
        };
        let (s, ct) = format_transcription_response_with_opts("hello world", &tm, Some("en"), "verbose_json", false);
        assert_eq!(ct, "application/json");
        assert_eq!(
            s,
            r#"{"duration":2.0,"language":"en","segments":[{"end":2.0,"id":0,"start":0.0,"text":"hello world"}],"task":"transcribe","text":"hello world","timestamps_exact":false,"usage":{"audio_s":2.0,"dec_ms":10.0,"elapsed_ms":31.0,"enc_ms":20.0,"mel_ms":1.0,"rtfx":64.5,"tokens":4},"words":[{"end":1.0,"start":0.0,"word":"hello"},{"end":2.0,"start":1.0,"word":"world"}]}"#
        );
    }
}
