//! Streaming ASR session (`AsrStream`) with windowed re-decode, LocalAgreement-N commit policy,
//! overlap deduplication, CJK-aware text joining, and bounded-memory audio trimming.

use crate::{
    estimate_word_timestamps, is_cjk_char, AsrEngine, TranscribeOptions, WordTimestamp, SAMPLE_RATE,
};
use anyhow::Result;

/// Configuration for [`AsrStream`].
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Underlying transcription options (language, task, mode, punctuation, max_tokens).
    pub transcribe: TranscribeOptions,
    /// Minimum newly pushed audio (seconds) before running a decode step (default `1.0`).
    pub step_s: f64,
    /// Maximum rolling audio buffer duration (seconds) before force-trimming (default `20.0`).
    pub max_window_s: f64,
    /// Consecutive agreeing steps required to commit a prefix (`>= 2`, default `2`, i.e. LocalAgreement-2).
    pub agreement_n: usize,
    /// Context margin (seconds) retained before the last committed word when trimming PCM (default `2.0`).
    pub trim_margin_s: f64,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            transcribe: TranscribeOptions::default(),
            step_s: 1.0,
            max_window_s: 20.0,
            agreement_n: 2,
            trim_margin_s: 2.0,
        }
    }
}

/// Output returned by [`AsrStream::push_pcm`], [`AsrStream::flush`], and [`AsrStream::finalize`].
#[derive(Debug, Clone, Default)]
pub struct StreamUpdate {
    /// Newly committed text from this step (empty if no new words reached agreement).
    pub committed_delta: String,
    /// Complete committed transcript accumulated so far across the stream.
    pub committed: String,
    /// Current uncommitted (tentative) tail text following `committed`.
    pub partial: String,
    /// Newly committed word timestamps (stream-global seconds).
    pub committed_words: Vec<WordTimestamp>,
    /// Current uncommitted word timestamps (stream-global seconds).
    pub partial_words: Vec<WordTimestamp>,
}

/// Pure LocalAgreement-N + window-trimming state machine (decoupled from GPU for testing).
#[derive(Debug, Clone)]
pub(crate) struct AgreementState {
    agreement_n: usize,
    trim_margin_s: f64,
    max_window_s: f64,
    pub buffer_offset_s: f64,
    committed_words: Vec<WordTimestamp>,
    committed_text: String,
    /// History of recent uncommitted hypotheses (most recent last).
    history: Vec<Vec<WordTimestamp>>,
}

impl AgreementState {
    pub fn new(agreement_n: usize, trim_margin_s: f64, max_window_s: f64) -> Self {
        Self {
            agreement_n: agreement_n.max(2),
            trim_margin_s: trim_margin_s.max(0.0),
            max_window_s: max_window_s.max(4.0),
            buffer_offset_s: 0.0,
            committed_words: Vec::new(),
            committed_text: String::new(),
            history: Vec::new(),
        }
    }

    fn estimate_window(&self, text: &str, duration: f64) -> Vec<WordTimestamp> {
        let words = estimate_word_timestamps(text, self.buffer_offset_s, duration);
        let Some(last) = self.committed_words.last() else {
            return words;
        };
        // Character-proportional estimates slide earlier as words arrive. Only
        // re-anchor at an unambiguous boundary in the overlap, never a repeat.
        let key = normalize_word(&last.word);
        let end = self.buffer_offset_s + duration;
        let mut matches = words.iter().enumerate().filter(|(_, w)| {
            (w.end - last.end).abs() <= 1.0 && normalize_word(&w.word) == key
        });
        let window_words: Vec<&str> = text.split_whitespace().collect();
        let anchor = match matches.next() {
            Some((i, boundary)) => (!key.is_empty()
                && matches.next().is_none()
                && boundary.end <= last.end - 0.10
                && end > last.end)
                .then_some(i + 1),
            // On a short trimmed window the character-proportional estimates can slide
            // more than 1 s from the previous ones; fall back to the committed word suffix
            // so the new words still start at `last.end` instead of before it.
            None if !key.is_empty() && end > last.end => {
                let max_k = self.committed_words.len().min(window_words.len());
                (1..=max_k).rev().find_map(|k| {
                    self.committed_words[self.committed_words.len() - k..]
                        .iter()
                        .zip(window_words.iter())
                        .all(|(a, b)| {
                            let nb = normalize_word(b);
                            !nb.is_empty() && normalize_word(&a.word) == nb
                        })
                        .then_some(k)
                })
            }
            None => None,
        };
        if let Some(skip) = anchor {
            let tail = window_words.into_iter().skip(skip).collect::<Vec<_>>().join(" ");
            return estimate_word_timestamps(&tail, last.end, end - last.end);
        }
        words
    }

    pub fn current_update(&self) -> StreamUpdate {
        let partial_words = self.history.last().cloned().unwrap_or_default();
        let partial = join_words(&partial_words, !self.committed_text.is_empty());
        StreamUpdate {
            committed_delta: String::new(),
            committed: self.committed_text.clone(),
            partial,
            committed_words: Vec::new(),
            partial_words,
        }
    }

    /// Feed a new decoded window hypothesis (with timestamps already shifted to stream-global seconds).
    /// Returns `(update, samples_to_trim_from_front_of_pcm_buffer)`.
    pub fn ingest_hypothesis(
        &mut self,
        window_words: Vec<WordTimestamp>,
        buffered_s: f64,
        is_final: bool,
    ) -> (StreamUpdate, usize) {
        let uncomm = self.strip_committed_overlap(window_words);

        let (newly_committed, remaining_partial) = if is_final {
            self.history.clear();
            (uncomm, Vec::new())
        } else {
            self.history.push(uncomm);
            while self.history.len() > self.agreement_n {
                self.history.remove(0);
            }
            let lcp = if self.history.len() >= self.agreement_n {
                longest_common_prefix_len(&self.history)
            } else {
                0
            };

            let mut cur = self.history.last().cloned().unwrap_or_default();
            // Two decodes can agree on a cut-off word (e.g. “you” before “your”).
            let mut commit_n = if lcp == cur.len() && cur.last().is_some_and(|w| {
                w.end > self.buffer_offset_s + buffered_s - 0.5
            }) {
                lcp.saturating_sub(1)
            } else {
                lcp
            };

            // Safety valve: if the audio buffer exceeded `max_window_s` and nothing agreed yet,
            // force-commit the older half of the current hypothesis so latency stays bounded.
            if commit_n == 0 && buffered_s >= self.max_window_s && cur.len() > 1 {
                commit_n = cur.len() / 2;
            }

            if commit_n > 0 {
                let committed_slice: Vec<WordTimestamp> = cur.drain(..commit_n).collect();
                // Trim committed prefix from all history entries so the next step compares only the tail.
                for h in &mut self.history {
                    let drop_n = commit_n.min(h.len());
                    h.drain(..drop_n);
                }
                (committed_slice, cur)
            } else {
                (Vec::new(), cur)
            }
        };

        let delta = if newly_committed.is_empty() {
            String::new()
        } else {
            let need_sep = !self.committed_text.is_empty();
            let piece = join_words(&newly_committed, need_sep);
            self.committed_text.push_str(&piece);
            self.committed_words.extend(newly_committed.iter().cloned());
            piece
        };

        // Compute how much PCM can be safely trimmed from the front of the rolling buffer.
        let mut trim_samples = 0usize;
        if !is_final {
            // Trim committed audio once we can reclaim >= 1.5s past the retained context margin
            // (i.e. >= 3.5s of committed audio ahead with default 2.0s margin), keeping ~2s of
            // sentence context so the rolling buffer stays bounded instead of growing to max_window_s.
            if let Some(last) = self.committed_words.last() {
                let target_offset = (last.end - self.trim_margin_s).max(self.buffer_offset_s);
                let advance_s = target_offset - self.buffer_offset_s;
                if advance_s >= 1.5 {
                    let max_trim_s = (buffered_s - 0.5).max(0.0);
                    let actual_advance = advance_s.min(max_trim_s);
                    if actual_advance > 0.0 {
                        trim_samples = (actual_advance * SAMPLE_RATE as f64) as usize;
                        self.buffer_offset_s += trim_samples as f64 / SAMPLE_RATE as f64;
                    }
                }
            }
            if trim_samples == 0 && buffered_s >= self.max_window_s {
                let half = self.max_window_s * 0.5;
                let safe = self.committed_words.last().map_or(0., |w| {
                    (w.end - self.trim_margin_s - self.buffer_offset_s).max(0.)
                });
                let advance = if remaining_partial.is_empty() { half } else { safe.min(half) };
                let advance = advance.max(buffered_s - self.max_window_s);
                trim_samples = (advance * SAMPLE_RATE as f64) as usize;
                self.buffer_offset_s += trim_samples as f64 / SAMPLE_RATE as f64;
            }
        }

        let partial = join_words(&remaining_partial, !self.committed_text.is_empty());
        let update = StreamUpdate {
            committed_delta: delta,
            committed: self.committed_text.clone(),
            partial,
            committed_words: newly_committed,
            partial_words: remaining_partial,
        };
        (update, trim_samples)
    }

    /// Strip leading words in `words` that overlap already-committed words.
    ///
    /// Follows `whisper_streaming`'s `HypothesisBuffer` order:
    /// 1. Filter out words whose `start <= last_end - 0.10s` so earlier revisions in the
    ///    retained audio context can never defeat overlap stripping.
    /// 2. Run 1..=5-word suffix deduplication against `committed_words` on the remaining tail
    ///    when the first remaining word starts near `last_end`, preventing duplicates even if
    ///    a boundary word's timestamp drifts slightly forward.
    fn strip_committed_overlap(&self, words: Vec<WordTimestamp>) -> Vec<WordTimestamp> {
        if self.committed_words.is_empty() || words.is_empty() {
            return words;
        }
        let last_end = self.committed_words.last().unwrap().end;

        // 1. Timestamp filter first: drop words that started before the end of the last
        //    committed word (with 0.10s tolerance).
        let remaining: Vec<WordTimestamp> = words
            .into_iter()
            .filter(|w| w.start > last_end - 0.10)
            .collect();
        if remaining.is_empty() {
            return remaining;
        }

        // 2. N-gram suffix dedup (1..=5 words) on the remaining tail if near `last_end`.
        if remaining[0].start <= last_end + 1.0 {
            let max_k = self.committed_words.len().min(remaining.len()).min(5);
            for k in (1..=max_k).rev() {
                let comm_suf = &self.committed_words[self.committed_words.len() - k..];
                let cand_pre = &remaining[..k];
                let text_match = comm_suf.iter().zip(cand_pre.iter()).all(|(a, b)| {
                    let na = normalize_word(&a.word);
                    let nb = normalize_word(&b.word);
                    !na.is_empty() && na == nb
                });
                if text_match {
                    return remaining[k..].to_vec();
                }
            }
        }

        remaining
    }
}

fn normalize_word(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| c.is_ascii_punctuation())
        .to_ascii_lowercase()
}

fn longest_common_prefix_len(history: &[Vec<WordTimestamp>]) -> usize {
    if history.len() < 2 {
        return 0;
    }
    let min_len = history.iter().map(|v| v.len()).min().unwrap_or(0);
    let mut k = 0;
    while k < min_len {
        let target = normalize_word(&history[0][k].word);
        if target.is_empty() {
            break;
        }
        if history[1..].iter().all(|v| normalize_word(&v[k].word) == target) {
            k += 1;
        } else {
            break;
        }
    }
    k
}

/// Join words into display text, inserting spaces between non-CJK words while keeping CJK
/// tokens contiguous (matching Whisper / Cohere conventions).
pub fn join_words(words: &[WordTimestamp], has_preceding_text: bool) -> String {
    let mut out = String::new();
    let mut prev_exists = has_preceding_text;
    for w in words {
        let t = w.word.trim();
        if t.is_empty() {
            continue;
        }
        let starts_cjk = t.chars().next().is_some_and(is_cjk_char);
        if prev_exists && !starts_cjk {
            out.push(' ');
        }
        out.push_str(t);
        prev_exists = true;
    }
    out
}

/// Live streaming ASR session borrowing an [`AsrEngine`].
pub struct AsrStream<'a> {
    engine: &'a mut AsrEngine,
    cfg: StreamConfig,
    pcm_buf: Vec<f32>,
    pending_samples: usize,
    total_samples: usize,
    state: AgreementState,
}

impl<'a> AsrStream<'a> {
    pub(crate) fn new(engine: &'a mut AsrEngine, cfg: StreamConfig) -> Self {
        let state = AgreementState::new(cfg.agreement_n, cfg.trim_margin_s, cfg.max_window_s);
        Self {
            engine,
            cfg,
            pcm_buf: Vec::with_capacity(SAMPLE_RATE as usize * 8),
            pending_samples: 0,
            total_samples: 0,
            state,
        }
    }

    /// Push a chunk of 16 kHz mono `f32` PCM samples (`[-1.0, 1.0]`).
    ///
    /// Runs a decode step once at least `cfg.step_s` of new audio has accumulated.
    pub fn push_pcm(&mut self, pcm_16k_mono: &[f32]) -> Result<StreamUpdate> {
        if pcm_16k_mono.is_empty() {
            return Ok(self.state.current_update());
        }
        self.pcm_buf.extend_from_slice(pcm_16k_mono);
        self.pending_samples += pcm_16k_mono.len();
        self.total_samples += pcm_16k_mono.len();

        let step_samples = ((self.cfg.step_s.max(0.05)) * SAMPLE_RATE as f64) as usize;
        if self.pending_samples < step_samples {
            return Ok(self.state.current_update());
        }
        self.run_step(false)
    }

    /// Decode any new audio even if less than `step_s` has accumulated.
    pub fn flush(&mut self) -> Result<StreamUpdate> {
        if self.pending_samples == 0 {
            return Ok(self.state.current_update());
        }
        self.run_step(false)
    }

    /// Finalize the stream: decode any remaining tail audio, commit all remaining partial words,
    /// and release the internal PCM buffer.
    pub fn finalize(mut self) -> Result<StreamUpdate> {
        if self.pending_samples != 0 {
            return self.run_step(true);
        }
        // The last decode already covered the tail. Do not decode the trimmed overlap again.
        let mut update = self.state.current_update();
        update.committed.push_str(&update.partial);
        update.committed_delta = std::mem::take(&mut update.partial);
        update.committed_words = std::mem::take(&mut update.partial_words);
        Ok(update)
    }

    /// Total audio duration pushed into this stream so far (seconds).
    pub fn total_audio_s(&self) -> f64 {
        self.total_samples as f64 / SAMPLE_RATE as f64
    }

    fn run_step(&mut self, is_final: bool) -> Result<StreamUpdate> {
        let (text, tm) = self.engine.transcribe(&self.pcm_buf, &self.cfg.transcribe)?;
        self.pending_samples = 0;
        let mut words = tm.words;
        if words.is_empty() {
            words = self.state.estimate_window(&text, tm.audio_s);
        } else {
            let offset = self.state.buffer_offset_s;
            for w in &mut words {
                w.start = ((w.start + offset) * 100.0).round() / 100.0;
                w.end = ((w.end + offset) * 100.0).round() / 100.0;
            }
        }
        let buffered_s = self.pcm_buf.len() as f64 / SAMPLE_RATE as f64;
        let (update, trim_samples) = self.state.ingest_hypothesis(words, buffered_s, is_final);
        if trim_samples > 0 {
            let n = trim_samples.min(self.pcm_buf.len());
            self.pcm_buf.drain(..n);
        }
        Ok(update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wt(word: &str, start: f64, end: f64) -> WordTimestamp {
        WordTimestamp { word: word.to_string(), start, end }
    }

    #[test]
    fn local_agreement_commits_stable_prefix_and_dedups_overlap_after_trim() {
        let mut st = AgreementState::new(2, 0.15, 20.0);

        // Step 1 (1.5s audio): first hypothesis -> nothing committed yet, all partial.
        let (u1, trim1) = st.ingest_hypothesis(
            vec![wt("The", 0.1, 0.3), wt("quick", 0.35, 0.7), wt("bro", 0.75, 1.0)],
            1.5,
            false,
        );
        assert_eq!(u1.committed, "");
        assert_eq!(u1.partial, "The quick bro");
        assert_eq!(trim1, 0);

        // Step 2 (2.2s audio): "The quick" agrees -> committed! "brown fox" stays partial.
        let (u2, _trim2) = st.ingest_hypothesis(
            vec![
                wt("The", 0.1, 0.3),
                wt("quick", 0.35, 0.7),
                wt("brown", 0.75, 1.15),
                wt("fox", 1.2, 1.6),
            ],
            2.2,
            false,
        );
        assert_eq!(u2.committed_delta, "The quick");
        assert_eq!(u2.committed, "The quick");
        assert_eq!(u2.partial, " brown fox");

        // Step 3 (3.0s audio): decoder re-emits "quick" from overlap margin -> must NOT duplicate!
        let (u3, trim3) = st.ingest_hypothesis(
            vec![
                wt("quick", 0.35, 0.7),
                wt("brown", 0.75, 1.15),
                wt("fox", 1.2, 1.6),
                wt("jumps", 1.7, 2.2),
            ],
            3.0,
            false,
        );
        assert_eq!(u3.committed_delta, " brown fox");
        assert_eq!(u3.committed, "The quick brown fox");
        assert_eq!(u3.partial, " jumps");
        assert_eq!(trim3, 0, "keep speech context while the window fits");

        // Finalize: commits remaining "jumps" cleanly without duplicating "fox".
        let (uf, _) = st.ingest_hypothesis(
            vec![wt("fox", 1.2, 1.6), wt("jumps", 1.7, 2.2)],
            1.5,
            true,
        );
        assert_eq!(uf.committed_delta, " jumps");
        assert_eq!(uf.committed, "The quick brown fox jumps");
        assert_eq!(uf.partial, "");
    }

    #[test]
    fn cjk_streaming_joins_without_artificial_spaces() {
        let mut st = AgreementState::new(2, 0.15, 20.0);
        let _ = st.ingest_hypothesis(
            vec![wt("今天", 0.1, 0.5), wt("天氣", 0.5, 0.9), wt("真", 0.9, 1.1)],
            1.5,
            false,
        );
        let (u2, _) = st.ingest_hypothesis(
            vec![
                wt("今天", 0.1, 0.5),
                wt("天氣", 0.5, 0.9),
                wt("真", 0.9, 1.1),
                wt("好。", 1.1, 1.5),
            ],
            2.0,
            false,
        );
        assert_eq!(u2.committed, "今天天氣真");
        assert_eq!(u2.partial, "好。");
        let (uf, _) = st.ingest_hypothesis(vec![wt("真", 0.9, 1.1), wt("好。", 1.1, 1.5)], 1.0, true);
        assert_eq!(uf.committed, "今天天氣真好。");
    }

    #[test]
    fn incomplete_last_word_stays_partial_until_it_has_context() {
        let mut st = AgreementState::new(2, 0.15, 20.0);
        for end in [1., 1.5] {
            st.ingest_hypothesis(vec![wt("for", 0., 0.5), wt("you", 0.5, end)], end, false);
        }
        let (u, _) = st.ingest_hypothesis(vec![wt("for", 0., 0.5), wt("your", 0.5, 1.6), wt("country", 1.6, 2.)], 2., true);
        assert_eq!(u.committed, "for your country");
    }

    #[test]
    fn repeated_full_window_does_not_recommit_words_when_estimates_drift() {
        let mut state = AgreementState::new(2, 0.15, 20.0);
        let words: Vec<_> = (0..12).map(|i| wt(&format!("word{i}"), i as f64, i as f64 + 0.5)).collect();
        for _ in 0..2 { state.ingest_hypothesis(words.clone(), 12., false); }
        let (u, _) = state.ingest_hypothesis(words, 12., true);
        assert!(u.committed_delta.is_empty());
    }

    #[test]
    fn estimated_overlap_keeps_new_words_when_the_boundary_moves_earlier() {
        let mut state = AgreementState::new(2, 2.0, 20.0);
        state.buffer_offset_s = 1.54;
        state.committed_words = vec![wt("Americans,", 2.0, 3.54), wt("Ask", 3.58, 4.19)];
        state.committed_text = "Americans, Ask".into();
        let words = state.estimate_window("Americans, ask not what your country", 4.46);
        let (u, _) = state.ingest_hypothesis(words, 4.46, true);
        assert_eq!(u.committed_delta, " not what your country");
        assert_eq!(u.committed_words[0].start, 4.19);
        assert_eq!(u.committed_words.last().unwrap().end, 6.0);
        assert!(u.committed_words.iter().all(|w| w.start < w.end));
    }

    #[test]
    fn estimated_overlap_falls_back_to_text_anchor_when_estimates_drift_far() {
        // Trimmed window with few words over 4.46 s: the previous "Ask" ends at 4.19 s but
        // the character-proportional estimate now puts it at 2.18 s (> 1 s away).
        let mut state = AgreementState::new(2, 2.0, 20.0);
        state.buffer_offset_s = 1.54;
        state.committed_words = vec![wt("Americans,", 2.0, 3.54), wt("Ask", 3.58, 4.19)];
        state.committed_text = "Americans, Ask".into();
        let words = state.estimate_window("ask not what your country", 4.46);
        let (u, _) = state.ingest_hypothesis(words, 4.46, true);
        assert_eq!(u.committed_delta, " not what your country");
    }

    #[test]
    fn ambiguous_estimated_boundary_does_not_retime_a_repetition() {
        let mut state = AgreementState::new(2, 2.0, 20.0);
        state.committed_words = vec![wt("go", 0., 1.), wt("go", 1., 2.)];
        state.committed_text = "go go".into();
        let words = state.estimate_window("go go now", 3.5);
        let (u, _) = state.ingest_hypothesis(words, 3.5, true);
        assert_eq!(u.committed_delta, " now");
        assert_eq!(u.committed_words[0].start, 2.0);
    }

    #[test]
    fn silence_after_speech_still_trims_pcm() {
        let mut state = AgreementState::new(2, 0.15, 4.0);
        for _ in 0..2 {
            state.ingest_hypothesis(vec![wt("hello", 0., 1.5)], 2., false);
        }
        assert_eq!(state.committed_text, "hello");
        let (_, trim) = state.ingest_hypothesis(vec![], 4., false);
        assert!(trim >= SAMPLE_RATE as usize);
    }

    #[test]
    fn max_window_safety_valve_prevents_unbounded_buffer_growth() {
        let mut st = AgreementState::new(2, 0.15, 10.0);
        // Even with a single hypothesis exceeding max_window_s, oldest half commits and trims.
        let (u, trim) = st.ingest_hypothesis(
            vec![
                wt("one", 0.5, 1.5),
                wt("two", 2.0, 3.0),
                wt("three", 4.0, 5.0),
                wt("four", 6.0, 7.0),
            ],
            10.5,
            false,
        );
        assert_eq!(u.committed, "one two");
        assert_eq!(u.partial, " three four");
        assert!(trim > 0);
    }

    #[test]
    fn earlier_revision_and_timestamp_drift_never_duplicate_committed_words() {
        let mut st = AgreementState::new(2, 2.0, 20.0);

        // Steps 1-2: commit "Well, no one knows for certain" (ending at 1.80s).
        let _ = st.ingest_hypothesis(
            vec![
                wt("Well,", 0.0, 0.25),
                wt("no", 0.30, 0.45),
                wt("one", 0.46, 0.65),
                wt("knows", 0.70, 1.05),
                wt("for", 1.10, 1.35),
                wt("certain", 1.40, 1.80),
                wt("wh", 1.82, 1.95),
            ],
            2.0,
            false,
        );
        let (u2, _) = st.ingest_hypothesis(
            vec![
                wt("Well,", 0.0, 0.25),
                wt("no", 0.30, 0.45),
                wt("one", 0.46, 0.65),
                wt("knows", 0.70, 1.05),
                wt("for", 1.10, 1.35),
                wt("certain", 1.40, 1.80),
                wt("who", 1.80, 2.05),
                wt("wrote", 2.05, 2.40),
            ],
            2.5,
            false,
        );
        assert_eq!(u2.committed, "Well, no one knows for certain");
        assert_eq!(u2.partial, " who wrote");

        // Step 3: model revises earlier "no one" -> "noone" in the retained window.
        // Timestamp filter must drop everything up through "certain" (start 1.40 <= 1.70),
        // keeping only "who wrote life," and committing "who wrote" without duplicating "certain".
        let (u3, _) = st.ingest_hypothesis(
            vec![
                wt("Well,", 0.0, 0.25),
                wt("noone", 0.30, 0.65),
                wt("knows", 0.70, 1.05),
                wt("for", 1.10, 1.35),
                wt("certain", 1.40, 1.80),
                wt("who", 1.80, 2.05),
                wt("wrote", 2.05, 2.40),
                wt("life,", 2.45, 2.85),
            ],
            3.0,
            false,
        );
        assert_eq!(u3.committed, "Well, no one knows for certain who wrote");
        assert_eq!(u3.partial, " life,");

        // Step 4: commit "life," at [2.45, 2.85].
        let (u4, _) = st.ingest_hypothesis(
            vec![
                wt("for", 1.10, 1.35),
                wt("certain", 1.40, 1.80),
                wt("who", 1.80, 2.05),
                wt("wrote", 2.05, 2.40),
                wt("life,", 2.45, 2.85),
                wt("early", 2.90, 3.30),
            ],
            3.5,
            false,
        );
        assert_eq!(u4.committed, "Well, no one knows for certain who wrote life,");

        // Step 5: "life," drifts forward to [2.80, 3.10] (> last_end - 0.10 = 2.75).
        // Suffix n-gram dedup must still strip "life," so it is never committed twice.
        let (u5, _) = st.ingest_hypothesis(
            vec![
                wt("wrote", 2.10, 2.45),
                wt("life,", 2.80, 3.10),
                wt("early", 3.15, 3.55),
                wt("in", 3.60, 3.80),
            ],
            4.0,
            false,
        );
        assert_eq!(u5.committed, "Well, no one knows for certain who wrote life, early");
        assert_eq!(u5.partial, " in");
    }

    #[test]
    fn default_config_keeps_context_margin_and_trims_bounded_window() {
        let cfg = StreamConfig::default();
        assert_eq!(cfg.step_s, 1.0);
        assert_eq!(cfg.trim_margin_s, 2.0);

        let mut st = AgreementState::new(cfg.agreement_n, cfg.trim_margin_s, cfg.max_window_s);
        // Simulate 1s steps where committed words reach 3.5s -> should trim ~1.5s, keeping 2.0s context.
        let _ = st.ingest_hypothesis(
            vec![
                wt("a", 0.2, 0.8),
                wt("b", 1.0, 1.8),
                wt("c", 2.0, 2.8),
                wt("d", 3.0, 3.5),
                wt("e", 3.6, 4.0),
            ],
            4.0,
            false,
        );
        let (u2, trim2) = st.ingest_hypothesis(
            vec![
                wt("a", 0.2, 0.8),
                wt("b", 1.0, 1.8),
                wt("c", 2.0, 2.8),
                wt("d", 3.0, 3.5),
                wt("f", 3.6, 4.2),
            ],
            5.0,
            false,
        );
        assert_eq!(u2.committed, "a b c d");
        assert!(trim2 > 0, "expected PCM trim once committed >= 3.5s ahead");
        assert!(
            (st.buffer_offset_s - 1.5).abs() < 0.01,
            "expected ~2.0s context retained before 3.5s"
        );
    }
}
