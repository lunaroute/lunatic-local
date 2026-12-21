//! Shared synthesis lifecycle, cancellation, deadline, EOS, and timing contract.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Terminal outcome of a synthesis request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Model emitted `codec_eos_token_id`; trailing partial chunk flushed cleanly.
    Eos,
    /// Reached `max_tokens` before emitting EOS (NOT a clean completion!).
    MaxTokens,
    /// Caller flipped the `cancel` atomic flag.
    Cancelled,
    /// Wall-clock `deadline` elapsed.
    Deadline,
    /// Streaming callback returned `Err` or `Ok(false)`.
    ConsumerClosed,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::MaxTokens => "max_tokens",
            Self::Cancelled => "cancelled",
            Self::Deadline => "deadline",
            Self::ConsumerClosed => "consumer_closed",
        }
    }
}

/// Per-utterance synthesis timing & terminal metadata.
#[derive(Debug, Clone)]
pub struct TtsTiming {
    /// Time from start of `synthesize_stream` to first emitted PCM chunk (ms).
    pub ttfa_ms: f64,
    /// Per-request prompt preparation & text projection time (ms).
    pub prep_ms: f64,
    /// Talker KV prefill time (ms); also included in `talker_ms`.
    pub prefill_ms: f64,
    /// Cumulative Talker LM forward time (ms, includes `prefill_ms`).
    pub talker_ms: f64,
    /// Cumulative Code Predictor forward time (ms).
    pub predictor_ms: f64,
    /// Cumulative 12 Hz Vocoder decode time (ms).
    pub vocoder_ms: f64,
    /// Total wall-clock time (ms).
    pub total_ms: f64,
    /// Leading Talker prefix tokens reused from KV prefix cache (`0` on cold miss).
    pub prefix_cache_hit_tokens: usize,
    /// Accepted audio codec frames emitted (`12.5 Hz`; EOS is NEVER counted).
    pub frames: usize,
    /// Output audio sample rate (`24000`).
    pub sample_rate: u32,
    /// Explicit terminal outcome.
    pub stop_reason: StopReason,
    /// True iff `stop_reason == StopReason::Eos`.
    pub eos_hit: bool,
}

impl TtsTiming {
    pub fn audio_s(&self) -> f64 {
        (self.frames * 1920) as f64 / (self.sample_rate.max(1) as f64)
    }

    pub fn rtf(&self) -> f64 {
        let a = self.audio_s();
        if a > 0.0 {
            (self.total_ms * 1e-3) / a
        } else {
            0.0
        }
    }

    pub fn rtfx(&self) -> f64 {
        let r = self.rtf();
        if r > 0.0 {
            1.0 / r
        } else {
            0.0
        }
    }

    pub fn frames_per_s(&self) -> f64 {
        if self.total_ms > 0.0 {
            self.frames as f64 / (self.total_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Helper checking cancellation flag and wall-time deadline.
#[inline]
pub fn check_abort(
    cancel: Option<&AtomicBool>,
    start: Instant,
    deadline: Option<Duration>,
) -> Option<StopReason> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Some(StopReason::Cancelled);
    }
    if deadline.is_some_and(|d| start.elapsed() >= d) {
        return Some(StopReason::Deadline);
    }
    None
}
