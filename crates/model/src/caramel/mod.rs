//! Caramel-2 (`naklecha/caramel-2`) text-to-speech: config, zero-copy weights, SentencePiece
//! tokenization, schedules, a CPU FP32 implementation (the oracle) and a Metal engine.
//! See `docs/superpowers/specs/2026-12-26-caramel2-metal-design.md`.

pub mod config;
pub mod cpu;
pub mod dsp;
pub mod master;
pub mod score;
pub mod fixtures;
pub mod model;
pub mod tables;
pub mod vocoder;
pub mod tokenize;
pub mod weights;

use anyhow::{bail, Context, Result};

pub const CARAMEL_VOICES: [&str; 2] = ["caramel-2-female", "caramel-2-male"];
/// `(name, style text)`; `normal` has no style text. Strings copied from `caramel.py`'s `STYLES`.
pub const CARAMEL_TONES: [(&str, &str); 6] = [
    ("normal", ""),
    ("thinking", "thoughtful and warm, speaking clearly with little pauses"),
    ("happy", "warm, smiling, cheerful tone"),
    ("excited", "joyful, warm and animated, speaking clearly at an easy pace"),
    ("serious", "serious, lower pitched, slow and restrained"),
    ("shout", "shouting loudly, projecting the voice over a long distance"),
];
pub const CARAMEL_SCHEDULES: [&str; 4] = ["cosine125_180", "cosine130_185", "linear120_185", "flat125"];
pub const BOS_ID: u32 = 1;
pub const AUDIO_START_ID: u32 = 101;
pub const PAUSE_TOKENS: [(&str, u32); 3] = [("<p:200>", 73442), ("<p:500>", 73443), ("<p:900>", 73444)];

pub fn tone_names() -> impl Iterator<Item = &'static str> {
    CARAMEL_TONES.iter().map(|(n, _)| *n)
}

/// Style text for a tone name; unknown names list the valid ones.
pub fn tone_text(tone: &str) -> Result<&'static str> {
    CARAMEL_TONES
        .iter()
        .find(|(n, _)| *n == tone)
        .map(|(_, s)| *s)
        .with_context(|| format!("unknown tone '{tone}' (expected {})", tone_names().collect::<Vec<_>>().join(", ")))
}

/// Whitespace-collapse, split on pause tags, encode chunks without special tokens, wrap in
/// BOS and `AUDIO_START_ID` — `CaramelTokenizer.encode` in `caramel.py`.
pub fn encode_text(tok: &tokenize::CaramelTokenizer, text: &str, tone: &str) -> Result<Vec<u32>> {
    let collapsed: String = text.split(|c: char| c.is_whitespace()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
    let style = tone_text(tone)?;
    let has_text = collapsed.split(|c: char| c.is_whitespace()).filter(|s| !s.is_empty()).any(|w| {
        let mut rest = w.to_string();
        for (tag, _) in PAUSE_TOKENS {
            rest = rest.replace(tag, "");
        }
        !rest.trim().is_empty()
    });
    anyhow::ensure!(has_text, "text must not be empty (only pause tags or whitespace)");
    let prompt = if style.is_empty() { collapsed } else { format!("({style}){collapsed}") };
    let mut ids = vec![BOS_ID];
    let mut rest = prompt.as_str();
    let mut saw_text = false;
    while !rest.is_empty() {
        let (tag, at) = PAUSE_TOKENS
            .iter()
            .filter_map(|(t, id)| rest.find(t).map(|i| (*id, i)))
            .min_by_key(|&(_, i)| i)
            .unwrap_or((0, rest.len()));
        let chunk = &rest[..at];
        let trimmed = chunk.trim_matches(' ');
        if !trimmed.is_empty() {
            saw_text = true;
            ids.extend(tok.encode(trimmed));
        }
        if at == rest.len() {
            break;
        }
        ids.push(tag);
        rest = &rest[at + PAUSE_TOKENS.iter().find(|(t, _)| rest[at..].starts_with(t)).unwrap().0.len()..];
    }
    if !saw_text {
        bail!("text must not be empty (only pause tags or whitespace)");
    }
    ids.push(AUDIO_START_ID);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_text_wraps_with_bos_and_audio_start() {
        let tok = tokenize::CaramelTokenizer::empty_for_tests();
            // Empty vocabulary: every character (including the `▁` the normalizer prepends) is
        // `<unk>` (0); only the wrapper ids matter here.
        assert_eq!(encode_text(&tok, "hi <p:500> there", "normal").unwrap(),
                   vec![1, 0, 0, 0, 73443, 0, 0, 0, 0, 0, 0, 101]);
        assert_eq!(encode_text(&tok, "a <p:200><p:900>", "normal").unwrap(), vec![1, 0, 0, 73442, 73444, 101]);
        let plain = encode_text(&tok, "a", "normal").unwrap().len();
        let happy = encode_text(&tok, "a", "happy").unwrap().len();
        assert!(happy > plain, "tone text is prefixed: {happy} vs {plain}");
    }
}
