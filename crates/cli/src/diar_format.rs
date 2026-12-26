//! Speaker-labelled transcription responses: OpenAI `diarized_json`, a `verbose_json` carrying speakers, and
//! `Speaker A: ...` text. Pure functions over a `DiarResult`, so they compile on every platform.

use lunatic_asr::stream::join_words;
use lunatic_asr::voice_id::{DiarAttribution, SpeakerEmbeddingResult, SpeakerIdentity};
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

/// Whether `w` at byte `p` of `text` starts a token: at the start, after whitespace, or next to CJK
/// (which has no spaces between words).
fn starts_token(text: &str, p: usize, w: &str) -> bool {
    match text[..p].chars().next_back() {
        None => true,
        Some(c) => c.is_whitespace() || is_cjk_char(c) || w.chars().next().is_some_and(is_cjk_char),
    }
}

/// Whether `w` ending at byte `e` of `text` ends a token: at the end, before whitespace, or next to CJK.
fn ends_token(text: &str, e: usize, w: &str) -> bool {
    match text[e..].chars().next() {
        None => true,
        Some(c) => c.is_whitespace() || is_cjk_char(c) || w.chars().next_back().is_some_and(is_cjk_char),
    }
}

/// Where `w` sits if `text` continues with it at `pos`, after any whitespace, as a whole token: its byte
/// range. `pos` itself counts as a token start, since it is where the previous word ended.
fn match_at(text: &str, pos: usize, w: &str) -> Option<(usize, usize)> {
    let rest = &text[pos..];
    let start = pos + rest.len() - rest.trim_start().len();
    let end = start + w.len();
    (text[start..].starts_with(w) && ends_token(text, end, w)).then_some((start, end))
}

/// How many of `words` follow one another in `text` from `pos`, counting at most `cap`.
fn run_len(text: &str, mut pos: usize, words: &[WordTimestamp], cap: usize) -> usize {
    let mut n = 0;
    for w in words.iter().take(cap) {
        match match_at(text, pos, w.word.trim()) {
            Some((_, end)) => {
                pos = end;
                n += 1;
            }
            None => break,
        }
    }
    n
}

/// The byte range of each of `words` in `text`, in order; `None` for a word not found.
/// A word is taken where it follows the previous one when the next few words follow it too. Otherwise text
/// with no word times may lie between, so the word may go at a later occurrence after which more of the
/// following words match (the earliest on a tie). A later occurrence counts only if at least
/// `min(remaining, 3)` words, the word included, match from it, and only inside a window after the
/// previous word sized to the speech time between them. So a word that differs from its text (`don't`
/// against `don’t`, `the` against `The`) is `None` rather than a jump to some later `the`.
fn locate_words(text: &str, words: &[WordTimestamp]) -> Vec<Option<(usize, usize)>> {
    const RUN_CAP: usize = 8;
    const MIN_AWAY_RUN: usize = 3;
    // Speech is about 15 bytes a second (CJK up to 25); four times that covers untimed text, and the floor
    // steps over a few mismatched tokens when there is no time gap.
    const WINDOW_BYTES_PER_S: f64 = 64.0;
    const MIN_WINDOW: usize = 1024;
    let (mut cur, mut prev_end) = (0usize, 0.0f64);
    let mut out = Vec::with_capacity(words.len());
    for (i, w) in words.iter().enumerate() {
        let needle = w.word.trim();
        let cap = RUN_CAP.min(words.len() - i);
        let direct = (!needle.is_empty())
            .then(|| match_at(text, cur, needle))
            .flatten()
            .map(|r| (r, run_len(text, r.0, &words[i..], cap)));
        let found = match direct {
            _ if needle.is_empty() => None,
            Some((r, run)) if run == cap => Some(r),
            _ => {
                let window = MIN_WINDOW.max((WINDOW_BYTES_PER_S * (w.start - prev_end).max(0.0)) as usize);
                // Search only the window, so the scan per word is bounded by it.
                let mut hay_end = (cur + window + needle.len()).min(text.len());
                while !text.is_char_boundary(hay_end) {
                    hay_end -= 1;
                }
                let mut best = direct.map(|((p, _), run)| (p, run));
                for (off, _) in text[cur..hay_end].match_indices(needle) {
                    let p = cur + off;
                    if Some(p) == direct.map(|(r, _)| r.0)
                        || !starts_token(text, p, needle)
                        || !ends_token(text, p + needle.len(), needle)
                    {
                        continue;
                    }
                    let run = run_len(text, p, &words[i..], cap);
                    if run >= MIN_AWAY_RUN.min(cap) && best.is_none_or(|(_, b)| run > b) {
                        best = Some((p, run));
                    }
                    if run == cap {
                        break;
                    }
                }
                best.map(|(p, _)| (p, p + needle.len()))
            }
        };
        if let Some((_, end)) = found {
            cur = end;
            prev_end = prev_end.max(w.end);
        }
        out.push(found);
    }
    out
}

/// Character-proportional times for the whitespace tokens of `gap` between `lo` and `hi` seconds.
fn interpolate(gap: &str, lo: f64, hi: f64, out: &mut Vec<WordTimestamp>) {
    if gap.trim().is_empty() {
        return;
    }
    if hi > lo {
        out.extend(estimate_word_timestamps(gap, lo, hi - lo));
    } else {
        out.extend(gap.split_whitespace().map(|w| WordTimestamp { word: w.to_string(), start: lo, end: lo }));
    }
}

/// Every token of `text` with a time: `tm.words` where the engine aligned them, and times interpolated between
/// the neighbouring aligned words (or the start and end of the audio) for text without word times, such as
/// a chunk whose alignment failed. A word not found in the text is left out: its text is covered by the
/// interpolated tokens. So every token of the text lands in exactly one turn.
fn timed_words(text: &str, tm: &CohereTiming) -> Vec<WordTimestamp> {
    let spans = locate_words(text, &tm.words);
    let mut out = Vec::with_capacity(tm.words.len());
    let (mut cur, mut prev_t) = (0usize, 0.0f64);
    for (w, span) in tm.words.iter().zip(spans) {
        let Some((start, end)) = span else { continue };
        interpolate(&text[cur..start], prev_t, w.start, &mut out);
        cur = end;
        out.push(w.clone());
        prev_t = prev_t.max(w.end);
    }
    interpolate(&text[cur..], prev_t, tm.audio_s, &mut out);
    out
}

/// Label each word of `text` with a speaker. Uses `tm.words`, with interpolated times for any text they
/// don't cover (all of it when there are none).
pub fn label_words(text: &str, tm: &CohereTiming, diar: &DiarResult) -> Labelled {
    let words = timed_words(text, tm);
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
    format_diarized_json_with_voice_id(text, tm, l, None)
}

/// Append `speaker_identities` / `speaker_embeddings` to a JSON object when Voice ID ran.
pub(crate) fn voice_id_fields(v: &mut Value, attr: Option<&DiarAttribution>) {
    let Some(attr) = attr else { return };
    let obj = v.as_object_mut().expect("json object");
    if let Some(identities) = &attr.identities {
        let items: Vec<Value> = identities.iter().map(identity_json).collect();
        obj.insert("speaker_identities".to_string(), Value::Array(items));
    }
    if let Some(embeddings) = &attr.embeddings {
        let items: Vec<Value> = embeddings.iter().map(embedding_json).collect();
        obj.insert("speaker_embeddings".to_string(), Value::Array(items));
    }
}

fn identity_json(i: &SpeakerIdentity) -> Value {
    json!({
        "speaker": i.speaker,
        "status": i.status.as_str(),
        "voiceprint_id": i.voiceprint_id,
        "name": i.name,
    })
}

fn embedding_json(e: &SpeakerEmbeddingResult) -> Value {
    json!({
        "speaker": e.speaker,
        "status": e.status.as_str(),
        "model_key": e.model_key,
        "dimension": e.dimension,
        "embedding": e.embedding,
        "speech_ms": e.speech_ms,
    })
}

/// [`format_diarized_json`] with optional top-level `speaker_identities` / `speaker_embeddings`.
pub fn format_diarized_json_with_voice_id(
    text: &str,
    tm: &CohereTiming,
    l: &Labelled,
    attr: Option<&DiarAttribution>,
) -> String {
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
    let mut v = json!({
        "task": "transcribe",
        "duration": dur,
        "text": text,
        "segments": segments,
        "usage": { "type": "duration", "seconds": dur },
        "words": words_json(l, false),
        "speakers": l.n_speakers,
    });
    voice_id_fields(&mut v, attr);
    v.to_string()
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
    format_verbose_json_diarized_with_voice_id(text, tm, lang, task, leading_space_words, l, None)
}

/// [`format_verbose_json_diarized`] with optional top-level `speaker_identities` /
/// `speaker_embeddings` and `usage.voice_id_ms` when Voice ID ran.
pub fn format_verbose_json_diarized_with_voice_id(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    task: Task,
    leading_space_words: bool,
    l: &Labelled,
    attr: Option<&DiarAttribution>,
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
    let mut v = json!({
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
    });
    if let Some(attr) = attr {
        if let Some(usage) = v.get_mut("usage").and_then(Value::as_object_mut) {
            usage.insert(
                "voice_id_ms".to_string(),
                json!((attr.voice_id_ms * 100.0).round() / 100.0),
            );
        }
    }
    voice_id_fields(&mut v, attr);
    v.to_string()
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
    use lunatic_asr::voice_id::{EmbeddingStatus, RecognitionOutcome};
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
            ..Default::default()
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

    fn turns_text(l: &Labelled) -> Vec<String> {
        l.turns.iter().map(|t| turn_text(l, t)).collect()
    }

    fn assert_monotonic(l: &Labelled) {
        for w in l.words.windows(2) {
            assert!(w[0].start <= w[0].end && w[0].end <= w[1].start, "{:?} then {:?}", w[0], w[1]);
        }
    }

    #[test]
    fn unaligned_chunk_text_is_kept() {
        // A multi-chunk file whose middle chunk ("c d") decoded text but no aligned word times.
        let text = "a b c d e f";
        let tm = tm_words(&[("a", 0.0, 0.5), ("b", 0.5, 1.0), ("e", 2.0, 2.5), ("f", 2.5, 3.0)], 3.0, false);
        let l = label_words(text, &tm, &diar(150, 150, 2));
        let got: Vec<&str> = l.words.iter().map(|w| w.word.as_str()).collect();
        assert_eq!(got, ["a", "b", "c", "d", "e", "f"]);
        assert_eq!(turns_text(&l).join(" "), text, "every token in exactly one turn");
        assert_monotonic(&l);
        // c and d sit between b's end and e's start.
        assert!(l.words[2].start >= 1.0 && l.words[3].end <= 2.0, "{:?}", &l.words[2..4]);
        // Aligned words keep the engine's times.
        assert_eq!((l.words[4].start, l.words[4].end), (2.0, 2.5));
        let v: Value =
            serde_json::from_str(&format_verbose_json_diarized(text, &tm, None, Task::Transcribe, false, &l)).unwrap();
        assert_eq!(v["timestamps_exact"], false);
    }

    #[test]
    fn unaligned_text_at_edges_and_repeated_words() {
        // "the dog then" has no times; the aligned "the" is the second one, not the first.
        let text = "um we saw the dog then the cat ran away";
        let tm = tm_words(
            &[("we", 1.0, 1.2), ("saw", 1.2, 1.5), ("the", 3.0, 3.2), ("cat", 3.2, 3.5), ("ran", 3.5, 4.0)],
            5.0,
            true,
        );
        let l = label_words(text, &tm, &diar(250, 250, 2));
        let got: Vec<(&str, f64)> = l.words.iter().map(|w| (w.word.as_str(), w.start)).collect();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), text.split(' ').collect::<Vec<_>>());
        assert_eq!(turns_text(&l).join(" "), text);
        assert_monotonic(&l);
        assert!(l.words[0].start >= 0.0 && l.words[0].end <= 1.0, "um before we: {:?}", l.words[0]);
        assert!(l.words[3].start >= 1.5 && l.words[5].end <= 3.0, "gap between saw and the: {:?}", &l.words[3..6]);
        assert_eq!((l.words[6].start, l.words[6].end), (3.0, 3.2), "second 'the' keeps its time");
        assert!(l.words[9].start >= 4.0 && l.words[9].end <= 5.0, "away after ran: {:?}", l.words[9]);
    }

    #[test]
    fn word_differing_from_its_text_is_not_duplicated() {
        // The engine's word has a straight apostrophe, the text a curly one.
        let text = "we said don’t go there";
        let tm = tm_words(
            &[("we", 0.0, 0.3), ("said", 0.3, 0.6), ("don't", 0.6, 1.0), ("go", 1.0, 1.3), ("there", 1.3, 1.8)],
            2.0,
            true,
        );
        let l = label_words(text, &tm, &diar(100, 100, 2));
        assert_eq!(turns_text(&l).join(" "), text, "no duplicate, no loss");
        assert_eq!(l.words.len(), 5);
        assert_monotonic(&l);
        assert!(l.words[2].start >= 0.6 && l.words[2].end <= 1.0, "don’t between said and go: {:?}", l.words[2]);
    }

    #[test]
    fn case_mismatch_does_not_jump_ahead() {
        // The first word's case differs from the text; a later "the" must not take its place.
        let text = "The cat sat on the mat and the dog ran off";
        let words: Vec<(&str, f64, f64)> = ["the", "cat", "sat", "on", "the", "mat", "and", "the", "dog", "ran", "off"]
            .iter()
            .enumerate()
            .map(|(i, w)| (*w, i as f64 * 0.5, i as f64 * 0.5 + 0.4))
            .collect();
        let tm = tm_words(&words, 6.0, true);
        let l = label_words(text, &tm, &diar(300, 300, 2));
        assert_eq!(turns_text(&l).join(" "), text, "no duplicate, no loss");
        assert_eq!(l.words.len(), 11);
        assert_monotonic(&l);
        for (i, w) in l.words.iter().enumerate().skip(1) {
            assert_eq!(w.start, i as f64 * 0.5, "{} keeps its time", w.word);
        }
    }

    /// Words `(w, i * 0.1, i * 0.1 + 0.08)` for each whitespace token of `words`.
    fn tm_even(words: &str, audio_s: f64) -> CohereTiming {
        let ws: Vec<(&str, f64, f64)> =
            words.split(' ').enumerate().map(|(i, w)| (w, i as f64 * 0.1, i as f64 * 0.1 + 0.08)).collect();
        tm_words(&ws, audio_s, true)
    }

    #[test]
    fn word_matches_whole_tokens_only() {
        // The engine's "the" must not match the start of the text's "there".
        let text = "we went there today";
        let tm = tm_even("we went the today", 1.0);
        let l = label_words(text, &tm, &diar(50, 50, 2));
        assert_eq!(turns_text(&l).join(" "), text);
        let got: Vec<&str> = l.words.iter().map(|w| w.word.as_str()).collect();
        assert_eq!(got, ["we", "went", "there", "today"]);
        assert_monotonic(&l);
    }

    #[test]
    fn later_copy_beyond_window_is_not_taken() {
        // "alpha" differs in case from the text's "Alpha"; the same phrase recurs after 300 timed filler words
        // (about 1.4 KB), further on than the window allows for a word with no time gap before it.
        let filler: Vec<String> = (0..300).map(|i| format!("w{i}")).collect();
        let filler = filler.join(" ");
        let text = format!("Alpha beta gamma delta {filler} alpha beta gamma delta");
        assert!(text.len() > 1024 + 30, "setup: the later copy is beyond the 1 KB floor");
        let tm = tm_even(&format!("alpha beta gamma delta {filler} alpha beta gamma delta"), 31.0);
        let l = label_words(&text, &tm, &diar(1550, 1550, 2));
        assert_eq!(turns_text(&l).join(" "), text);
        assert_eq!(l.words.len(), 308);
        assert_monotonic(&l);
        for (i, w) in l.words.iter().enumerate().skip(1) {
            assert!((w.start - i as f64 * 0.1).abs() < 1e-9, "{} keeps its time: {}", w.word, w.start);
        }
    }

    #[test]
    #[ignore = "open: the second saw is 14 bytes on with no time gap, inside any window floor of 14 bytes or more"]
    fn untimed_text_ending_in_the_last_timed_word() {
        // "dog then saw" has no times and ends with the same token as the timed "saw" before it. The later
        // "saw" has the longer run, so it takes the timed word's place and the untimed text gets 0.3-0.3 s.
        let text = "we saw dog then saw the cat ran";
        let tm = tm_words(
            &[("we", 0.0, 0.3), ("saw", 0.3, 0.6), ("the", 5.0, 5.2), ("cat", 5.2, 5.5), ("ran", 5.5, 6.0)],
            6.0,
            true,
        );
        let l = label_words(text, &tm, &diar(300, 300, 2));
        assert_eq!(turns_text(&l).join(" "), text);
        assert_monotonic(&l);
        assert_eq!((l.words[1].start, l.words[1].end), (0.3, 0.6), "the timed saw is the first one");
        assert!(l.words[2].start >= 0.6 && l.words[4].end <= 5.0, "dog then saw fill 0.6-5.0: {:?}", &l.words[2..5]);
    }

    #[test]
    fn cjk_words_align_without_spaces() {
        let text = "你好世界";
        let tm = tm_words(&[("你", 0.0, 0.2), ("好", 0.2, 0.4), ("世", 0.4, 0.6), ("界", 0.6, 0.8)], 1.0, true);
        let l = label_words(text, &tm, &diar(100, 0, 1));
        assert_eq!(l.words.len(), 4, "{:?}", l.words);
        assert_eq!(l.words[3].start, 0.6);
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

    fn attribution(identities: bool, embeddings: bool, voice_id_ms: f64) -> DiarAttribution {
        DiarAttribution {
            identities: identities.then(|| {
                vec![
                    SpeakerIdentity {
                        speaker: "A".into(),
                        status: RecognitionOutcome::Matched,
                        voiceprint_id: Some("p1".into()),
                        name: Some("Alex".into()),
                    },
                    SpeakerIdentity {
                        speaker: "B".into(),
                        status: RecognitionOutcome::Ambiguous,
                        voiceprint_id: None,
                        name: None,
                    },
                ]
            }),
            embeddings: embeddings.then(|| {
                vec![
                    SpeakerEmbeddingResult {
                        speaker: "A".into(),
                        status: EmbeddingStatus::Ok,
                        model_key: "k".into(),
                        dimension: 2,
                        embedding: Some(vec![0.6, 0.8]),
                        speech_ms: 4_200,
                    },
                    SpeakerEmbeddingResult {
                        speaker: "B".into(),
                        status: EmbeddingStatus::InsufficientAudio,
                        model_key: "k".into(),
                        dimension: 2,
                        embedding: None,
                        speech_ms: 120,
                    },
                ]
            }),
            voice_id_ms,
        }
    }

    #[test]
    fn formatters_with_none_are_byte_identical_to_existing_formatters() {
        let (tm, d) = two_speaker_case();
        let text = "hello there hi back";
        let l = label_words(text, &tm, &d);
        assert_eq!(
            format_diarized_json_with_voice_id(text, &tm, &l, None),
            format_diarized_json(text, &tm, &l)
        );
        for leading_space_words in [false, true] {
            assert_eq!(
                format_verbose_json_diarized_with_voice_id(
                    text,
                    &tm,
                    Some("en"),
                    Task::Transcribe,
                    leading_space_words,
                    &l,
                    None,
                ),
                format_verbose_json_diarized(
                    text,
                    &tm,
                    Some("en"),
                    Task::Transcribe,
                    leading_space_words,
                    &l,
                )
            );
        }
    }

    #[test]
    fn formatters_with_voice_id_append_only_top_level_fields_and_preserve_letters() {
        let (tm, d) = two_speaker_case();
        let text = "hello there hi back";
        let l = label_words(text, &tm, &d);
        let base: Value = serde_json::from_str(&format_diarized_json(text, &tm, &l)).unwrap();
        let base_verbose: Value = serde_json::from_str(&format_verbose_json_diarized(
            text,
            &tm,
            Some("en"),
            Task::Transcribe,
            true,
            &l,
        ))
        .unwrap();

        // Identities only.
        let attr = attribution(true, false, 12.345);
        let v: Value =
            serde_json::from_str(&format_diarized_json_with_voice_id(text, &tm, &l, Some(&attr)))
                .unwrap();
        let extra: BTreeSet<String> = keys(&v).difference(&keys(&base)).cloned().collect();
        assert_eq!(extra, BTreeSet::from(["speaker_identities".to_string()]));
        assert!(keys(&base).is_subset(&keys(&v)));
        assert_eq!(
            keys(&v["speaker_identities"][0]),
            ["speaker", "status", "voiceprint_id", "name"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(
            v["speaker_identities"][0],
            json!({"speaker": "A", "status": "matched", "voiceprint_id": "p1", "name": "Alex"})
        );
        assert_eq!(
            v["speaker_identities"][1],
            json!({"speaker": "B", "status": "ambiguous", "voiceprint_id": null, "name": null})
        );
        assert_eq!(v["speakers"], 2);
        assert_eq!(v["segments"], base["segments"]);
        assert_eq!(v["words"][0]["speaker"], "A");
        assert_eq!(v["words"][3]["speaker"], "B");
        for k in ["task", "duration", "text", "usage", "words"] {
            assert_eq!(v[k], base[k], "{k}");
        }

        // Embeddings only.
        let attr = attribution(false, true, 12.345);
        let v: Value =
            serde_json::from_str(&format_diarized_json_with_voice_id(text, &tm, &l, Some(&attr)))
                .unwrap();
        let extra: BTreeSet<String> = keys(&v).difference(&keys(&base)).cloned().collect();
        assert_eq!(extra, BTreeSet::from(["speaker_embeddings".to_string()]));
        let e0 = &v["speaker_embeddings"][0];
        assert_eq!(
            keys(e0),
            ["speaker", "status", "model_key", "dimension", "embedding", "speech_ms"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(e0["speaker"], "A");
        assert_eq!(e0["status"], "ok");
        assert_eq!(e0["model_key"], "k");
        assert_eq!(e0["dimension"], 2);
        assert_eq!(e0["speech_ms"], 4200);
        let vector: Vec<f32> = serde_json::from_value(e0["embedding"].clone()).unwrap();
        assert_eq!(vector, vec![0.6, 0.8]);
        let e1 = &v["speaker_embeddings"][1];
        assert_eq!(e1["speaker"], "B");
        assert_eq!(e1["status"], "insufficient_audio");
        assert_eq!(e1["speech_ms"], 120);
        assert!(e1["embedding"].is_null());
        assert_eq!(v["speakers"], 2);
        assert_eq!(v["segments"], base["segments"]);

        // Both together.
        let attr = attribution(true, true, 12.345);
        let v: Value =
            serde_json::from_str(&format_diarized_json_with_voice_id(text, &tm, &l, Some(&attr)))
                .unwrap();
        let extra: BTreeSet<String> = keys(&v).difference(&keys(&base)).cloned().collect();
        assert_eq!(
            extra,
            BTreeSet::from(["speaker_embeddings".to_string(), "speaker_identities".to_string()])
        );
        assert_eq!(v["speakers"], 2);
        assert_eq!(v["segments"], base["segments"]);

        // verbose_json: same top-level additions plus usage.voice_id_ms.
        let v: Value = serde_json::from_str(&format_verbose_json_diarized_with_voice_id(
            text,
            &tm,
            Some("en"),
            Task::Transcribe,
            true,
            &l,
            Some(&attr),
        ))
        .unwrap();
        let extra: BTreeSet<String> = keys(&v).difference(&keys(&base_verbose)).cloned().collect();
        assert_eq!(
            extra,
            BTreeSet::from(["speaker_embeddings".to_string(), "speaker_identities".to_string()])
        );
        let usage_extra: BTreeSet<String> = keys(&v["usage"])
            .difference(&keys(&base_verbose["usage"]))
            .cloned()
            .collect();
        assert_eq!(usage_extra, BTreeSet::from(["voice_id_ms".to_string()]));
        assert_eq!(v["usage"]["voice_id_ms"], 12.35);
        assert_eq!(v["usage"]["diar_ms"], base_verbose["usage"]["diar_ms"]);
        assert_eq!(v["speakers"], 2);
        assert_eq!(v["words"][0]["speaker"], "A");
        assert_eq!(v["words"][3]["speaker"], "B");
        assert_eq!(v["segments"][1]["speaker"], "B");
        for k in ["task", "language", "duration", "text", "timestamps_exact", "words", "segments"] {
            assert_eq!(v[k], base_verbose[k], "{k}");
        }
    }

    #[test]
    fn undiarised_verbose_json_unchanged() {
        // Captured from `format_response` before the diarised formatters existed; keys in
        // insertion order (serde_json `preserve_order`).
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
            r#"{"task":"transcribe","language":"en","duration":2.0,"text":"hello world","words":[{"word":"hello","start":0.0,"end":1.0},{"word":"world","start":1.0,"end":2.0}],"timestamps_exact":false,"segments":[{"id":0,"start":0.0,"end":2.0,"text":"hello world"}],"usage":{"audio_s":2.0,"elapsed_ms":31.0,"rtfx":64.5,"mel_ms":1.0,"enc_ms":20.0,"dec_ms":10.0,"tokens":4}}"#
        );
    }
}
