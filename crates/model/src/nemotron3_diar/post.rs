//! Segments, speakers and word assignment from the 10 ms speaker probabilities.
//! CPU-only, compiles on every platform.

use super::{FRAME_S, N_SPK};
use crate::cohere_asr::WordTimestamp;
use std::ops::Range;

/// One run of speech of one final speaker, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DiarTiming {
    pub audio_s: f64,
    pub mel_ms: f64,
    pub embed_ms: f64,
    pub steps_ms: f64,
    pub cache_ms: f64,
    pub total_ms: f64,
    pub n_steps: usize,
}

impl DiarTiming {
    /// Audio seconds per wall-clock second (0 when no time was measured).
    pub fn rtfx(&self) -> f64 {
        if self.total_ms > 0.0 {
            self.audio_s / (self.total_ms / 1000.0)
        } else {
            0.0
        }
    }
}

/// `probs` is indexed by raw model slot; `segments[].speaker` and `slot_speaker` use final speaker numbers
/// (0 = `A`, in order of first appearance, after small speakers are dropped).
#[derive(Debug, Clone, PartialEq)]
pub struct DiarResult {
    pub frame_s: f64,
    pub probs: Vec<[f32; 8]>,
    pub slot_speaker: [Option<usize>; 8],
    pub segments: Vec<Segment>,
    pub n_speakers: usize,
    pub timing: DiarTiming,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiarOptions {
    pub threshold: f32,
    pub min_speaker_s: f64,
}

impl Default for DiarOptions {
    fn default() -> Self {
        Self { threshold: 0.5, min_speaker_s: 5.0 }
    }
}

/// Runs of frames with probability above `threshold`, as `(slot, start_s, end_s)` sorted by start then slot.
/// Port of `extract_speaker_dict`; times are exact multiples of `frame_s`.
pub fn extract_segments(probs: &[[f32; 8]], frame_s: f64, threshold: f32) -> Vec<(usize, f64, f64)> {
    let mut out = Vec::new();
    for slot in 0..N_SPK {
        let mut run: Option<usize> = None;
        for (i, p) in probs.iter().enumerate() {
            let on = p[slot] > threshold;
            match (on, run) {
                (true, None) => run = Some(i),
                (false, Some(s)) => {
                    out.push((slot, s as f64 * frame_s, i as f64 * frame_s));
                    run = None;
                }
                _ => {}
            }
        }
        if let Some(s) = run {
            out.push((slot, s as f64 * frame_s, probs.len() as f64 * frame_s));
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    out
}

/// Segment the probabilities, drop slots with under `min_speaker_s` seconds of speech in the whole file and
/// number the rest in order of first appearance. When no slot reaches `min_speaker_s` but some slot has speech,
/// the slot with the most speech is kept (a short clip still has its speaker); pure silence gives none.
pub fn finalize(probs: Vec<[f32; 8]>, opts: &DiarOptions, timing: DiarTiming) -> DiarResult {
    let raw = extract_segments(&probs, FRAME_S, opts.threshold);
    let mut speech = [0.0f64; N_SPK];
    for &(slot, s, e) in &raw {
        speech[slot] += e - s;
    }
    let mut keep_only: Option<usize> = None;
    if !speech.iter().any(|&x| x >= opts.min_speaker_s) {
        let mut best = 0.0f64;
        for (slot, &x) in speech.iter().enumerate() {
            if x > best {
                best = x;
                keep_only = Some(slot);
            }
        }
    }
    let mut slot_speaker = [None; N_SPK];
    let mut n_speakers = 0;
    let mut segments = Vec::new();
    for &(slot, s, e) in &raw {
        if keep_only.map_or(speech[slot] < opts.min_speaker_s, |k| slot != k) {
            continue;
        }
        let spk = *slot_speaker[slot].get_or_insert_with(|| {
            n_speakers += 1;
            n_speakers - 1
        });
        segments.push(Segment { speaker: spk, start: s, end: e });
    }
    DiarResult { frame_s: FRAME_S, probs, slot_speaker, segments, n_speakers, timing }
}

/// `0` -> `"A"`, `25` -> `"Z"`, `26` -> `"AA"`.
pub fn speaker_letter(i: usize) -> String {
    let mut n = i + 1;
    let mut s = Vec::new();
    while n > 0 {
        n -= 1;
        s.push(b'A' + (n % 26) as u8);
        n /= 26;
    }
    s.reverse();
    String::from_utf8(s).unwrap()
}

/// Each word gets the final speaker with the largest summed probability over the word's 10 ms frames
/// (frames above `threshold` only). A word with none takes the speaker of the nearest segment within 0.5 s of
/// the word's span, else `None`.
pub fn assign_speakers(words: &[WordTimestamp], diar: &DiarResult, threshold: f32) -> Vec<Option<usize>> {
    let fs = diar.frame_s;
    words
        .iter()
        .map(|w| {
            let lo = ((w.start / fs + 1e-6).floor().max(0.0) as usize).min(diar.probs.len());
            let hi = ((w.end / fs - 1e-6).ceil().max(0.0) as usize).max(lo + 1).min(diar.probs.len());
            let mut mass = vec![0.0f64; diar.n_speakers];
            let mut any = false;
            for p in &diar.probs[lo..hi] {
                for (slot, &v) in p.iter().enumerate() {
                    if v > threshold {
                        if let Some(s) = diar.slot_speaker[slot] {
                            mass[s] += v as f64;
                            any = true;
                        }
                    }
                }
            }
            if any {
                let mut best = 0;
                for (s, &m) in mass.iter().enumerate() {
                    if m > mass[best] {
                        best = s;
                    }
                }
                return Some(best);
            }
            let mut best: Option<(f64, usize)> = None;
            for seg in &diar.segments {
                let d = (seg.start - w.end).max(w.start - seg.end).max(0.0);
                if d <= 0.5 && best.map_or(true, |(bd, _)| d < bd) {
                    best = Some((d, seg.speaker));
                }
            }
            best.map(|(_, s)| s)
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub speaker: Option<usize>,
    pub start: f64,
    pub end: f64,
    pub words: Range<usize>,
}

/// Group consecutive words with the same speaker. A word without a speaker joins the turn before it, or the
/// next turn when it comes first. A turn's speaker is `None` only when no word has one.
pub fn speaker_turns(words: &[WordTimestamp], speakers: &[Option<usize>]) -> Vec<Turn> {
    assert_eq!(words.len(), speakers.len(), "one speaker entry per word");
    let first = speakers.iter().flatten().next().copied();
    let mut cur = first;
    let filled: Vec<Option<usize>> = speakers
        .iter()
        .map(|s| {
            if s.is_some() {
                cur = *s;
            }
            cur
        })
        .collect();
    let mut turns: Vec<Turn> = Vec::new();
    for (i, w) in words.iter().enumerate() {
        match turns.last_mut() {
            Some(t) if t.speaker == filled[i] => {
                t.end = w.end;
                t.words.end = i + 1;
            }
            _ => turns.push(Turn { speaker: filled[i], start: w.start, end: w.end, words: i..i + 1 }),
        }
    }
    turns
}
