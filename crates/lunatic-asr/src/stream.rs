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
    /// Minimum newly pushed audio (seconds) before running a decode step (default `0.5`).
    pub step_s: f64,
    /// Maximum rolling audio buffer duration (seconds) before force-trimming (default `20.0`).
    pub max_window_s: f64,
    /// Consecutive agreeing steps required to commit a prefix (`>= 2`, default `2`, i.e. LocalAgreement-2).
    pub agreement_n: usize,
    /// Overlap margin (seconds) retained before the last committed word when trimming PCM (default `0.15`).
    pub trim_margin_s: f64,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            transcribe: TranscribeOptions::default(),
            step_s: 0.5,
            max_window_s: 20.0,
            agreement_n: 2,
            trim_margin_s: 0.15,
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
            let mut commit_n = lcp;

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
            if let Some(last) = self.committed_words.last() {
                let target_offset = (last.end - self.trim_margin_s).max(self.buffer_offset_s);
                let advance_s = target_offset - self.buffer_offset_s;
                // Trim once we can reclaim >= 1.0s (or when approaching max_window_s).
                if advance_s >= 1.0 || (buffered_s >= self.max_window_s * 0.85 && advance_s > 0.25) {
                    let max_trim_s = (buffered_s - 0.5).max(0.0);
                    let actual_advance = advance_s.min(max_trim_s);
                    if actual_advance > 0.0 {
                        trim_samples = (actual_advance * SAMPLE_RATE as f64) as usize;
                        self.buffer_offset_s += trim_samples as f64 / SAMPLE_RATE as f64;
                    }
                }
            } else if buffered_s >= self.max_window_s {
                // Pure silence / no words decoded: slide the window forward by half.
                let slide_s = self.max_window_s * 0.5;
                trim_samples = (slide_s * SAMPLE_RATE as f64) as usize;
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

    /// Strip leading words in `words` that overlap already-committed words from the trimmed margin.
    fn strip_committed_overlap(&self, words: Vec<WordTimestamp>) -> Vec<WordTimestamp> {
        if self.committed_words.is_empty() || words.is_empty() {
            return words;
        }
        let last_end = self.committed_words.last().unwrap().end;
        // 1. Drop words whose midpoint is strictly before the last committed word's end
        //    if they match a recent committed suffix, or match the exact committed suffix text.
        let max_k = self.committed_words.len().min(words.len()).min(8);
        for k in (1..=max_k).rev() {
            let comm_suf = &self.committed_words[self.committed_words.len() - k..];
            let cand_pre = &words[..k];
            let text_match = comm_suf
                .iter()
                .zip(cand_pre.iter())
                .all(|(a, b)| normalize_word(&a.word) == normalize_word(&b.word));
            if text_match && cand_pre[0].start <= last_end + 0.6 {
                return words[k..].to_vec();
            }
        }
        // 2. Fallback: drop any leading word that clearly ended well before `last_end - 0.1s`.
        let skip = words
            .iter()
            .take_while(|w| w.end <= last_end - 0.10)
            .count();
        words[skip..].to_vec()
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

    /// Force a decode step on currently buffered audio even if `< step_s` has accumulated.
    pub fn flush(&mut self) -> Result<StreamUpdate> {
        if self.pcm_buf.is_empty() {
            return Ok(self.state.current_update());
        }
        self.run_step(false)
    }

    /// Finalize the stream: decode any remaining tail audio, commit all remaining partial words,
    /// and release the internal PCM buffer.
    pub fn finalize(mut self) -> Result<StreamUpdate> {
        if self.pcm_buf.is_empty() {
            return Ok(self.state.current_update());
        }
        let update = self.run_step(true)?;
        self.pcm_buf.clear();
        self.pending_samples = 0;
        Ok(update)
    }

    /// Total audio duration pushed into this stream so far (seconds).
    pub fn total_audio_s(&self) -> f64 {
        self.total_samples as f64 / SAMPLE_RATE as f64
    }

    fn run_step(&mut self, is_final: bool) -> Result<StreamUpdate> {
        self.pending_samples = 0;
        let (text, tm) = self.engine.transcribe(&self.pcm_buf, &self.cfg.transcribe)?;
        let offset = self.state.buffer_offset_s;
        let mut words = if !tm.words.is_empty() {
            tm.words
        } else {
            estimate_word_timestamps(&text, 0.0, tm.audio_s)
        };
        for w in &mut words {
            w.start = ((w.start + offset) * 100.0).round() / 100.0;
            w.end = ((w.end + offset) * 100.0).round() / 100.0;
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
        assert!(trim3 > 0, "expected PCM trim after committing up to 1.6s");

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
}
