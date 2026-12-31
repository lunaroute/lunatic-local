//! Persistent OpenAI-compatible HTTP ASR server (`POST /v1/audio/transcriptions`,
//! `GET /v1/models`, `GET /health`) and warm-model `--stdin-jsonl` worker for
//! Cohere Transcribe 2.0, Nemotron 3.5 ASR Streaming 0.6B, and Whisper Large v3 / Turbo.

use anyhow::{bail, Context, Result};
use model::cohere_asr::{estimate_word_timestamps, is_cjk_char, CohereTiming};
use model::cohere_audio::{decode_audio_16k_mono, load_wav_16k_mono};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::diar_format::{
    format_diarized_json_with_voice_id, format_verbose_json_diarized_with_voice_id, label_words, Labelled,
};
use crate::voice_http::{format_voice_id_capability, parse_match_overrides, write_voice_error};
use lunatic_asr::voice_id::{
    attribute_diarized_speakers, resolve_operating_point, validate_candidates_json, CandidateProfile,
    OperatingPoint, SpeakerEmbeddingEngine, SpeakerModelInfo, VoiceIdError, VoiceIdErrorCode,
};
use lunatic_asr::{
    diarization_support, AsrEngine as Engine, DiarOptions, DiarResult, ModelInfo, SileroVad, Task,
    TranscribeOptions, VadOptions, WhisperFilterOptions,
};

/// Server-wide optional Silero VAD + Whisper filter configuration. `SileroVad` is immutable
/// (`Send + Sync`) so HTTP worker threads run speech gating in parallel on CPU before acquiring
/// the ASR engine lock.
pub struct VadConfig {
    pub model: Option<SileroVad>,
    pub default_enabled: bool,
    pub default_options: VadOptions,
    pub default_whisper_filter: WhisperFilterOptions,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model: None,
            default_enabled: false,
            default_options: VadOptions::default(),
            default_whisper_filter: WhisperFilterOptions::default(),
        }
    }
}

/// Whether a request asks for speaker labels, and in which response shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiarRequest {
    Off,
    /// `verbose_json` with `diarize` set: today's verbose JSON plus speakers.
    Verbose,
    /// OpenAI's `diarized_json`.
    DiarizedJson,
}

/// `diarized_json` always diarises; `verbose_json` does when `diarize` is 1, true or yes; nothing else does.
pub fn diar_request(response_format: &str, diarize_field: Option<&str>) -> DiarRequest {
    let yes = diarize_field.map(str::trim).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    });
    match response_format {
        "diarized_json" => DiarRequest::DiarizedJson,
        "verbose_json" if yes => DiarRequest::Verbose,
        _ => DiarRequest::Off,
    }
}

pub const NO_DIARIZER: &str = "this server was started without --diarizer";

/// Why a diarised request must be refused, decided before any work: an ASR model without model-aligned
/// word times (checked first, because restarting with `--diarizer` can't help it), or no diariser loaded.
/// `None` when the request can be served.
pub fn diar_refusal(req: DiarRequest, info: &ModelInfo, have_diarizer: bool) -> Option<String> {
    if req == DiarRequest::Off {
        return None;
    }
    if let Err(why) = diarization_support(info) {
        return Some(why);
    }
    (!have_diarizer).then(|| NO_DIARIZER.to_string())
}

pub const NO_SPEAKER_MODEL: &str = "this server was started without --speaker-model";

const OVERRIDES_NEED_IDENTIFY: &str =
    "accept_threshold, ambiguity_margin and min_speech_ms require identify_speakers=true";

const VOICE_ID_NEEDS_DIARISED_OUTPUT: &str =
    "Voice ID needs a diarised response: response_format=diarized_json, or verbose_json with diarize=true";

/// Voice ID fields of a transcription request, from the query string or multipart form.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VoiceIdRequest {
    pub identify_speakers: bool,
    pub return_speaker_embeddings: bool,
    pub candidates: Option<String>,
    pub accept_threshold: Option<String>,
    pub ambiguity_margin: Option<String>,
    pub min_speech_ms: Option<String>,
}

/// Voice ID settings that passed [`validate_transcription_voice_id`] for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedVoiceId {
    pub candidates: Option<Vec<CandidateProfile>>,
    pub operating_point: Option<OperatingPoint>,
    pub return_speaker_embeddings: bool,
}

fn has_overrides(req: &VoiceIdRequest) -> bool {
    req.accept_threshold.is_some() || req.ambiguity_margin.is_some() || req.min_speech_ms.is_some()
}

/// Reject unsupported Voice ID combinations before any ASR, diarisation or GPU work, and resolve
/// the candidates and operating point. `Ok(None)` when the request asked for no Voice ID output,
/// so opt-out requests pay zero Voice ID compute.
pub(crate) fn validate_transcription_voice_id(
    req: &VoiceIdRequest,
    diar_req: DiarRequest,
    asr_info: &ModelInfo,
    have_diarizer: bool,
    speaker_info: Option<&SpeakerModelInfo>,
) -> std::result::Result<Option<ValidatedVoiceId>, VoiceIdError> {
    let overrides = has_overrides(req);
    if !req.identify_speakers && !req.return_speaker_embeddings && req.candidates.is_none() {
        return if overrides {
            Err(VoiceIdError::new(VoiceIdErrorCode::InvalidRequest, OVERRIDES_NEED_IDENTIFY))
        } else {
            Ok(None)
        };
    }
    if req.candidates.is_some() && !req.identify_speakers {
        return Err(VoiceIdError::new(
            VoiceIdErrorCode::InvalidRequest,
            "candidates requires identify_speakers=true",
        ));
    }
    if overrides && !req.identify_speakers {
        return Err(VoiceIdError::new(VoiceIdErrorCode::InvalidRequest, OVERRIDES_NEED_IDENTIFY));
    }
    let Some(speaker_info) = speaker_info else {
        return Err(VoiceIdError::new(VoiceIdErrorCode::VoiceIdDisabled, NO_SPEAKER_MODEL));
    };
    if diar_req == DiarRequest::Off {
        return Err(VoiceIdError::new(
            VoiceIdErrorCode::UnsupportedOutputMode,
            VOICE_ID_NEEDS_DIARISED_OUTPUT,
        ));
    }
    if let Some(reason) = diar_refusal(diar_req, asr_info, have_diarizer) {
        return Err(VoiceIdError::new(VoiceIdErrorCode::UnsupportedOutputMode, reason));
    }
    let overrides = parse_match_overrides(
        req.accept_threshold.as_deref(),
        req.ambiguity_margin.as_deref(),
        req.min_speech_ms.as_deref(),
    )?;
    if !req.identify_speakers {
        return Ok(Some(ValidatedVoiceId {
            candidates: None,
            operating_point: speaker_info.operating_point,
            return_speaker_embeddings: req.return_speaker_embeddings,
        }));
    }
    let Some(raw_candidates) = req.candidates.as_deref() else {
        return Err(VoiceIdError::new(
            VoiceIdErrorCode::InvalidCandidates,
            "identify_speakers=true requires a 'candidates' JSON array",
        ));
    };
    let operating_point = resolve_operating_point(speaker_info.operating_point.as_ref(), &overrides)?;
    let candidates =
        validate_candidates_json(raw_candidates, &speaker_info.model_key, speaker_info.dimension)?;
    Ok(Some(ValidatedVoiceId {
        candidates: Some(candidates),
        operating_point: Some(operating_point),
        return_speaker_embeddings: req.return_speaker_embeddings,
    }))
}

/// A diarisation result with no speakers, for silent audio that never reached the diariser.
fn empty_diar_result() -> DiarResult {
    DiarResult {
        frame_s: 0.01,
        probs: Vec::new(),
        slot_speaker: [None; 8],
        segments: Vec::new(),
        n_speakers: 0,
        timing: Default::default(),
    }
}

/// The loaded diariser, if any. Diarisation runs on Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan and NVIDIA CUDA.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub type DiarSlot = Option<lunatic_asr::Diarizer>;
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub type DiarSlot = ();

/// Load the diariser in `dir` on `device`, or an empty slot when `dir` is `None`.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub fn load_diar_slot(dir: Option<&Path>, device: Option<usize>) -> Result<DiarSlot> {
    dir.map(|d| lunatic_asr::Diarizer::load(d, device)).transpose()
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub fn load_diar_slot(dir: Option<&Path>, _device: Option<usize>) -> Result<DiarSlot> {
    anyhow::ensure!(dir.is_none(), "diarisation needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn diar_loaded(slot: &DiarSlot) -> bool {
    slot.is_some()
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
fn diar_loaded(_slot: &DiarSlot) -> bool {
    false
}

/// Parse a non-negative finite `min_speaker_s` value.
pub fn parse_min_speaker_s(v: &str) -> std::result::Result<f64, String> {
    let s: f64 = v
        .trim()
        .parse()
        .map_err(|_| format!("invalid min_speaker_s '{v}' (expected number >= 0)"))?;
    if !s.is_finite() || s < 0.0 {
        return Err(format!("invalid min_speaker_s '{v}' (must be >= 0)"));
    }
    Ok(s)
}

/// Diarise 16 kHz mono PCM with the slot's diariser.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub fn run_diar(slot: &mut DiarSlot, pcm: &[f32], opts: &DiarOptions) -> Result<DiarResult> {
    slot.as_mut().context(NO_DIARIZER)?.diarize_with(pcm, opts)
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub fn run_diar(_slot: &mut DiarSlot, _pcm: &[f32], _opts: &DiarOptions) -> Result<DiarResult> {
    bail!("diarisation needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA")
}

/// Both engines behind the server's one lock, so requests run one at a time.
struct Engines {
    asr: Engine,
    diar: DiarSlot,
}

/// A request field value fit for a log line: control characters replaced, at most 100 characters,
/// `-` when absent or empty.
fn log_value(v: Option<&str>) -> String {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => "-".to_string(),
        Some(s) => s.chars().take(100).map(|c| if c.is_control() { '_' } else { c }).collect(),
    }
}

pub(crate) const MAX_ASR_BODY_BYTES: usize = 256 * 1024 * 1024; // 256 MiB (~2 hours of 16 kHz PCM)

/// Transcription request settings from the query string, overridden by multipart form fields.
/// OpenAI's `chunking_strategy`, `known_speaker_names[]` and `known_speaker_references[]` are accepted
/// and ignored (no speaker naming).
pub(crate) struct RequestFields {
    lang: Option<String>,
    mode: String,
    max_tokens: usize,
    leading_space_words: bool,
    vad_filter: Option<String>,
    vad_threshold: Option<String>,
    vad_min_speech_ms: Option<String>,
    vad_min_silence_ms: Option<String>,
    vad_pad_ms: Option<String>,
    whisper_filter: Option<String>,
    no_speech_threshold: Option<String>,
    logprob_threshold: Option<String>,
    compression_ratio_threshold: Option<String>,
    pub(crate) response_format: String,
    pub(crate) task: Option<String>,
    pub(crate) diarize: Option<String>,
    min_speaker_s: Option<String>,
    pub(crate) request_model: Option<String>,
    identify_speakers: Option<String>,
    return_speaker_embeddings: Option<String>,
    candidates: Option<String>,
    accept_threshold: Option<String>,
    ambiguity_margin: Option<String>,
    min_speech_ms: Option<String>,
}

fn is_yes(v: &str) -> bool {
    matches!(v, "1" | "true" | "TRUE" | "yes")
}

fn parse_bool_field(name: &str, v: &str) -> Result<bool> {
    let t = v.trim();
    if t.eq_ignore_ascii_case("true") || t == "1" || t.eq_ignore_ascii_case("yes") {
        Ok(true)
    } else if t.eq_ignore_ascii_case("false") || t == "0" || t.eq_ignore_ascii_case("no") {
        Ok(false)
    } else {
        bail!("invalid boolean '{v}' for '{name}' (expected true or false)")
    }
}

impl RequestFields {
    pub(crate) fn from_query(q: &HashMap<String, String>, default_mode: &str, default_max_tokens: usize) -> Self {
        let response_format = q
            .get("response_format")
            .cloned()
            .or_else(|| {
                q.get("output").and_then(|o| match o.as_str() {
                    "txt" | "text" => Some("text".to_string()),
                    "json" => Some("json".to_string()),
                    _ => None,
                })
            })
            .unwrap_or_else(|| "json".to_string());
        let mut leading_space_words =
            std::env::var("LUNATIC_ASR_LEADING_SPACE_WORDS").ok().as_deref().is_some_and(is_yes);
        if let Some(v) = q.get("leading_space_words") {
            leading_space_words = is_yes(v);
        }
        Self {
            lang: q.get("language").or_else(|| q.get("lang")).cloned(),
            response_format,
            mode: q.get("mode").cloned().unwrap_or_else(|| default_mode.to_string()),
            task: q.get("task").cloned(),
            max_tokens: q.get("max_tokens").and_then(|s| s.parse::<usize>().ok()).unwrap_or(default_max_tokens),
            leading_space_words,
            vad_filter: q.get("vad_filter").cloned(),
            vad_threshold: q.get("vad_threshold").cloned(),
            vad_min_speech_ms: q.get("vad_min_speech_ms").cloned(),
            vad_min_silence_ms: q.get("vad_min_silence_ms").cloned(),
            vad_pad_ms: q.get("vad_pad_ms").cloned(),
            whisper_filter: q.get("whisper_filter").cloned(),
            no_speech_threshold: q.get("no_speech_threshold").cloned(),
            logprob_threshold: q
                .get("logprob_threshold")
                .or_else(|| q.get("log_prob_threshold"))
                .cloned(),
            compression_ratio_threshold: q.get("compression_ratio_threshold").cloned(),
            diarize: q.get("diarize").cloned(),
            min_speaker_s: q.get("min_speaker_s").cloned(),
            request_model: q.get("model").cloned(),
            identify_speakers: q.get("identify_speakers").cloned(),
            return_speaker_embeddings: q.get("return_speaker_embeddings").cloned(),
            candidates: q.get("candidates").cloned(),
            accept_threshold: q.get("accept_threshold").cloned(),
            ambiguity_margin: q.get("ambiguity_margin").cloned(),
            min_speech_ms: q.get("min_speech_ms").cloned(),
        }
    }

    pub(crate) fn apply_multipart(&mut self, fields: &HashMap<String, &[u8]>) {
        let text = |k: &str| fields.get(k).and_then(|v| std::str::from_utf8(v).ok()).map(str::trim);
        let nonempty = |k: &str| text(k).filter(|s| !s.is_empty()).map(str::to_string);
        let lang = fields.get("language").or_else(|| fields.get("lang"));
        if let Some(s) = lang.and_then(|v| std::str::from_utf8(v).ok()).map(str::trim).filter(|s| !s.is_empty()) {
            self.lang = Some(s.to_string());
        }
        if let Some(s) = nonempty("response_format") {
            self.response_format = s;
        }
        if let Some(s) = nonempty("mode") {
            self.mode = s;
        }
        if let Some(v) = fields.get("task") {
            self.task = Some(std::str::from_utf8(v).unwrap_or_default().trim().to_string());
        }
        if let Some(n) = text("max_tokens").and_then(|s| s.parse::<usize>().ok()) {
            self.max_tokens = n;
        }
        if let Some(s) = text("leading_space_words") {
            self.leading_space_words = is_yes(s);
        }
        if let Some(s) = nonempty("vad_filter") {
            self.vad_filter = Some(s);
        }
        if let Some(s) = nonempty("vad_threshold") {
            self.vad_threshold = Some(s);
        }
        if let Some(s) = nonempty("vad_min_speech_ms") {
            self.vad_min_speech_ms = Some(s);
        }
        if let Some(s) = nonempty("vad_min_silence_ms") {
            self.vad_min_silence_ms = Some(s);
        }
        if let Some(s) = nonempty("vad_pad_ms") {
            self.vad_pad_ms = Some(s);
        }
        if let Some(s) = nonempty("whisper_filter") {
            self.whisper_filter = Some(s);
        }
        if let Some(s) = nonempty("no_speech_threshold") {
            self.no_speech_threshold = Some(s);
        }
        if let Some(s) = nonempty("logprob_threshold").or_else(|| nonempty("log_prob_threshold")) {
            self.logprob_threshold = Some(s);
        }
        if let Some(s) = nonempty("compression_ratio_threshold") {
            self.compression_ratio_threshold = Some(s);
        }
        if let Some(s) = text("diarize") {
            self.diarize = Some(s.to_string());
        }
        if let Some(s) = nonempty("min_speaker_s") {
            self.min_speaker_s = Some(s);
        }
        if let Some(s) = nonempty("model") {
            self.request_model = Some(s);
        }
        if let Some(s) = nonempty("identify_speakers") {
            self.identify_speakers = Some(s);
        }
        if let Some(s) = nonempty("return_speaker_embeddings") {
            self.return_speaker_embeddings = Some(s);
        }
        if let Some(s) = nonempty("candidates") {
            self.candidates = Some(s);
        }
        if let Some(s) = nonempty("accept_threshold") {
            self.accept_threshold = Some(s);
        }
        if let Some(s) = nonempty("ambiguity_margin") {
            self.ambiguity_margin = Some(s);
        }
        if let Some(s) = nonempty("min_speech_ms") {
            self.min_speech_ms = Some(s);
        }
    }

    /// The Voice ID fields as a request; a malformed boolean is `invalid_request`, as for `vad_filter`.
    pub(crate) fn voice_id_request(&self) -> std::result::Result<VoiceIdRequest, VoiceIdError> {
        let flag = |name: &str, raw: &Option<String>| match raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(false),
            Some(s) => parse_bool_field(name, s)
                .map_err(|e| VoiceIdError::new(VoiceIdErrorCode::InvalidRequest, e.to_string())),
        };
        Ok(VoiceIdRequest {
            identify_speakers: flag("identify_speakers", &self.identify_speakers)?,
            return_speaker_embeddings: flag("return_speaker_embeddings", &self.return_speaker_embeddings)?,
            candidates: self.candidates.clone(),
            accept_threshold: self.accept_threshold.clone(),
            ambiguity_margin: self.ambiguity_margin.clone(),
            min_speech_ms: self.min_speech_ms.clone(),
        })
    }

    /// Resolve diariser options for one request. `min_speaker_s` requires diarisation to be active
    /// so callers get a 400 rather than silently ignoring the parameter.
    pub(crate) fn resolve_diar_options(&self, diar: DiarRequest) -> Result<DiarOptions> {
        let mut opts = DiarOptions::default();
        if let Some(s) = self.min_speaker_s.as_deref() {
            if diar == DiarRequest::Off {
                bail!(
                    "min_speaker_s requires a diarised response: response_format=diarized_json, or verbose_json with diarize=true"
                );
            }
            opts.min_speaker_s = parse_min_speaker_s(s).map_err(anyhow::Error::msg)?;
        }
        Ok(opts)
    }

    pub(crate) fn resolve_vad(&self, cfg: &VadConfig) -> Result<(bool, VadOptions)> {
        let enabled = match self.vad_filter.as_deref() {
            Some(s) => parse_bool_field("vad_filter", s)?,
            None => cfg.default_enabled,
        };
        let mut opts = cfg.default_options.clone();
        if let Some(s) = self.vad_threshold.as_deref() {
            opts.threshold = s
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
                .with_context(|| format!("invalid vad_threshold '{s}' (expected 0 < F < 1)"))?;
        }
        if let Some(s) = self.vad_min_speech_ms.as_deref() {
            opts.min_speech_ms = s
                .trim()
                .parse::<u32>()
                .with_context(|| format!("invalid vad_min_speech_ms '{s}' (expected integer >= 0)"))?;
        }
        if let Some(s) = self.vad_min_silence_ms.as_deref() {
            opts.min_silence_ms = s
                .trim()
                .parse::<u32>()
                .with_context(|| format!("invalid vad_min_silence_ms '{s}' (expected integer >= 0)"))?;
        }
        if let Some(s) = self.vad_pad_ms.as_deref() {
            opts.speech_pad_ms = s
                .trim()
                .parse::<u32>()
                .with_context(|| format!("invalid vad_pad_ms '{s}' (expected integer >= 0)"))?;
        }
        Ok((enabled, opts))
    }

    pub(crate) fn resolve_whisper_filter(&self, base: &WhisperFilterOptions) -> Result<WhisperFilterOptions> {
        let mut opts = *base;
        if let Some(s) = self.whisper_filter.as_deref() {
            opts.enabled = parse_bool_field("whisper_filter", s)?;
        }
        if let Some(s) = self.no_speech_threshold.as_deref() {
            opts.no_speech_threshold = s
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                .with_context(|| format!("invalid no_speech_threshold '{s}' (expected 0.0..=1.0)"))?;
        }
        if let Some(s) = self.logprob_threshold.as_deref() {
            opts.log_prob_threshold = s
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v <= 0.0)
                .with_context(|| format!("invalid logprob_threshold '{s}' (expected finite <= 0.0)"))?;
        }
        if let Some(s) = self.compression_ratio_threshold.as_deref() {
            opts.compression_ratio_threshold = s
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .with_context(|| format!("invalid compression_ratio_threshold '{s}' (expected finite > 0.0)"))?;
        }
        Ok(opts)
    }
}

pub(crate) fn request_task(path: &str, requested: Option<&str>, supports_translate: bool) -> Result<Task> {
    let translations = path == "/v1/audio/translations";
    let task = Task::from_str(requested.unwrap_or(if translations { "translate" } else { "transcribe" }))?;
    anyhow::ensure!(!translations || task == Task::Translate, "translations require task=translate");
    anyhow::ensure!(task != Task::Translate || supports_translate, "model does not support translation");
    Ok(task)
}

/// Build the OpenAI-compatible response payload (`json`, `verbose_json`, or `text`).
pub fn format_transcription_response(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    response_format: &str,
) -> (String, &'static str) {
    format_transcription_response_with_opts(text, tm, lang, response_format, false)
}

/// Build the OpenAI-compatible response payload with optional leading-space word formatting
/// (`leading_space_words = true` emits `" word"` entries for `whisper_streaming` / WLK compatibility).
pub fn format_transcription_response_with_opts(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    response_format: &str,
    leading_space_words: bool,
) -> (String, &'static str) {
    format_response(text, tm, lang, response_format, leading_space_words, Task::Transcribe)
}

fn format_response(text: &str, tm: &CohereTiming, lang: Option<&str>, response_format: &str,
                   leading_space_words: bool, task: Task) -> (String, &'static str) {
    match response_format {
        "text" => (format!("{text}\n"), "text/plain; charset=utf-8"),
        "verbose_json" => {
            let words_vec = if !tm.words.is_empty() {
                tm.words.clone()
            } else {
                estimate_word_timestamps(text, 0.0, tm.audio_s)
            };
            let words_json: Vec<Value> = words_vec
                .iter()
                .map(|w| {
                    let starts_cjk = w.word.chars().next().is_some_and(is_cjk_char);
                    let word = if leading_space_words && !starts_cjk && !w.word.starts_with(' ') {
                        format!(" {}", w.word)
                    } else {
                        w.word.clone()
                    };
                    json!({ "word": word, "start": w.start, "end": w.end })
                })
                .collect();
            let dur = (tm.audio_s * 1000.0).round() / 1000.0;
            let mut seg = json!({
                "id": 0,
                "start": 0.0,
                "end": dur,
                "text": text,
            });
            if let Some(obj) = seg.as_object_mut() {
                if let Some(v) = tm.no_speech_prob {
                    obj.insert("no_speech_prob".to_string(), json!(((v as f64) * 10_000.0).round() / 10_000.0));
                }
                if let Some(v) = tm.avg_logprob {
                    obj.insert("avg_logprob".to_string(), json!(((v as f64) * 10_000.0).round() / 10_000.0));
                }
                if let Some(v) = tm.compression_ratio {
                    obj.insert("compression_ratio".to_string(), json!(((v as f64) * 10_000.0).round() / 10_000.0));
                }
            }
            let mut usage = json!({
                "audio_s": dur,
                "elapsed_ms": (tm.total_ms * 100.0).round() / 100.0,
                "rtfx": (tm.rtfx() * 10.0).round() / 10.0,
                "mel_ms": (tm.mel_ms * 100.0).round() / 100.0,
                "enc_ms": (tm.enc_ms * 100.0).round() / 100.0,
                "dec_ms": (tm.dec_ms * 100.0).round() / 100.0,
                "tokens": tm.n_tokens,
            });
            if tm.vad_ms > 0.0 {
                if let Some(obj) = usage.as_object_mut() {
                    obj.insert("vad_ms".to_string(), json!((tm.vad_ms * 100.0).round() / 100.0));
                }
            }
            let body = json!({
                "task": task.as_str(),
                "language": lang.unwrap_or("auto"),
                "duration": dur,
                "text": text,
                "words": words_json,
                "timestamps_exact": tm.timestamps_exact,
                "segments": [seg],
                "usage": usage,
            });
            (body.to_string(), "application/json")
        }
        _ => (json!({ "text": text }).to_string(), "application/json"),
    }
}

/// Persistent warm-model JSON-lines worker on `stdin`/`stdout`.
/// Input line: `{"wav": "/path/to.wav", "language": "en", "mode": "verbatim"}`
///          or `{"wav_base64": "...", "language": "en"}`
///          or `{"pcm_s16le_base64": "...", "language": "en"}`
pub fn run_stdin_jsonl(
    engine: &mut Engine,
    vad: &VadConfig,
    default_lang: Option<&str>,
    default_mode: &str,
    default_max_tokens: usize,
) -> Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match handle_jsonl_line(engine, vad, trimmed, default_lang, default_mode, default_max_tokens) {
            Ok(v) => v,
            Err(e) => json!({ "error": e.to_string() }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

fn handle_jsonl_line(
    engine: &mut Engine,
    vad: &VadConfig,
    line: &str,
    default_lang: Option<&str>,
    default_mode: &str,
    default_max_tokens: usize,
) -> Result<Value> {
    let v: Value = serde_json::from_str(line).context("invalid JSON line")?;
    let lang = v
        .get("language")
        .or_else(|| v.get("lang"))
        .and_then(|x| x.as_str())
        .or(default_lang);
    let mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or(default_mode);
    let max_tokens = v
        .get("max_tokens")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default_max_tokens);
    let use_vad = match v.get("vad_filter") {
        Some(x) => x.as_bool().context("'vad_filter' must be a boolean")?,
        None => vad.default_enabled,
    };
    let mut vad_opts = vad.default_options.clone();
    if let Some(x) = v.get("vad_threshold") {
        vad_opts.threshold = x
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && *n > 0.0 && *n < 1.0)
            .context("'vad_threshold' must be a number in (0, 1)")?;
    }
    if let Some(x) = v.get("vad_min_speech_ms") {
        vad_opts.min_speech_ms = u32::try_from(
            x.as_u64().context("'vad_min_speech_ms' must be a non-negative integer")?,
        )
        .context("'vad_min_speech_ms' out of range")?;
    }
    if let Some(x) = v.get("vad_min_silence_ms") {
        vad_opts.min_silence_ms = u32::try_from(
            x.as_u64().context("'vad_min_silence_ms' must be a non-negative integer")?,
        )
        .context("'vad_min_silence_ms' out of range")?;
    }
    if let Some(x) = v.get("vad_pad_ms") {
        vad_opts.speech_pad_ms = u32::try_from(
            x.as_u64().context("'vad_pad_ms' must be a non-negative integer")?,
        )
        .context("'vad_pad_ms' out of range")?;
    }
    let mut whisper_filter = vad.default_whisper_filter;
    if let Some(x) = v.get("whisper_filter") {
        whisper_filter.enabled = x.as_bool().context("'whisper_filter' must be a boolean")?;
    }
    if let Some(x) = v.get("no_speech_threshold") {
        whisper_filter.no_speech_threshold = x
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && (0.0..=1.0).contains(n))
            .context("'no_speech_threshold' must be a number in [0, 1]")?;
    }
    if let Some(x) = v.get("logprob_threshold").or_else(|| v.get("log_prob_threshold")) {
        whisper_filter.log_prob_threshold = x
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && *n <= 0.0)
            .context("'logprob_threshold' must be a number <= 0")?;
    }
    if let Some(x) = v.get("compression_ratio_threshold") {
        whisper_filter.compression_ratio_threshold = x
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && *n > 0.0)
            .context("'compression_ratio_threshold' must be a number > 0")?;
    }
    if use_vad && vad.model.is_none() {
        bail!("vad_filter=true requested but no Silero VAD model is loaded (pass --vad-model <path>)");
    }

    let pcm = if let Some(p) = v.get("wav").and_then(|x| x.as_str()) {
        load_wav_16k_mono(Path::new(p))?.0
    } else if let Some(b64) = v.get("wav_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_audio_16k_mono(&bytes)?.0
    } else if let Some(b64) = v.get("pcm_s16le_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_pcm_s16le(&bytes)
    } else if let Some(b64) = v.get("pcm_f32le_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_pcm_f32le(&bytes)
    } else {
        bail!("JSON line must include 'wav', 'wav_base64', 'pcm_s16le_base64', or 'pcm_f32le_base64'");
    };

    let (text, tm) = if use_vad {
        let filtered = vad.model.as_ref().unwrap().filter_speech(&pcm, &vad_opts);
        if !filtered.speech_detected() {
            (String::new(), filtered.silent_timing())
        } else {
            let (text, mut tm) = engine.transcribe(&filtered.speech_pcm, &TranscribeOptions {
                language: lang.map(str::to_owned),
                mode: mode.to_owned(),
                max_tokens,
                whisper_filter,
                ..Default::default()
            })?;
            filtered.remap_timing(&text, &mut tm);
            (text, tm)
        }
    } else {
        engine.transcribe(&pcm, &TranscribeOptions {
            language: lang.map(str::to_owned),
            mode: mode.to_owned(),
            max_tokens,
            whisper_filter,
            ..Default::default()
        })?
    };
    let (body, _) = format_transcription_response(&text, &tm, lang, "verbose_json");
    Ok(serde_json::from_str(&body)?)
}

/// Start a persistent HTTP/1.1 ASR server exposing `/v1/audio/transcriptions`, `/v1/models`, and `/health`.
/// With a diariser in `diarizer`, `diarized_json` and `verbose_json` + `diarize=true` requests get speakers.
/// With a speaker model in `speaker`, opted-in requests also get Voice ID attribution; ECAPA-TDNN runs
/// on CPU after the GPU engine lock is released.
pub fn serve_asr_http(
    bind_addr: SocketAddr,
    model_name: String,
    engine: Engine,
    diarizer: DiarSlot,
    speaker: Option<Arc<SpeakerEmbeddingEngine>>,
    vad: VadConfig,
    default_mode: String,
    default_max_tokens: usize,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr).with_context(|| format!("bind {bind_addr}"))?;
    serve::http::report_proxy_addr(listener.local_addr()?)?;
    let info = Arc::new(engine.info().clone());
    let have_diarizer = diar_loaded(&diarizer);
    let vad = Arc::new(vad);
    let engines = Arc::new(Mutex::new(Engines { asr: engine, diar: diarizer }));
    let status = Arc::new(crate::ServiceStatus::new());
    let vad_note = match (&vad.model, vad.default_enabled) {
        (Some(_), true) => format!(", vad=silero (default=on, thr={:.2})", vad.default_options.threshold),
        (Some(_), false) => format!(", vad=silero (default=off, thr={:.2})", vad.default_options.threshold),
        (None, _) => String::new(),
    };
    println!(
        "serving ASR on http://{bind_addr} (model={model_name}{}{vad_note}; POST /v1/audio/transcriptions, GET /v1/models, GET /health)",
        if have_diarizer { ", diarizer loaded" } else { "" }
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let eng = Arc::clone(&engines);
        let info = Arc::clone(&info);
        let vad = Arc::clone(&vad);
        let speaker = speaker.clone();
        let mname = model_name.clone();
        let dmode = default_mode.clone();
        let st = Arc::clone(&status);
        std::thread::spawn(move || {
            let _ = handle_conn(stream, &mname, &info, &eng, &speaker, &vad, have_diarizer, &dmode, default_max_tokens, &st);
        });
    }
    Ok(())
}

fn handle_conn(
    mut stream: TcpStream,
    model_name: &str,
    info: &ModelInfo,
    engines: &Arc<Mutex<Engines>>,
    speaker: &Option<Arc<SpeakerEmbeddingEngine>>,
    vad: &VadConfig,
    have_diarizer: bool,
    default_mode: &str,
    default_max_tokens: usize,
    status: &crate::ServiceStatus,
) -> Result<()> {
    let supports_translate = info.supports_translate;
    let speaker_info = speaker.as_ref().map(|s| s.info());
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let (path, query_str) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 {
            break;
        }
        let t = h.trim();
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if headers
        .get("expect")
        .map(|v| v.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    match (method, path) {
        ("GET", "/health") => {
            let body = json!({ "status": "ok", "model": model_name, "type": "asr" }).to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/status") | ("GET", "/v1/status") => {
            let body = status.json(model_name, "asr").to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let entry = format_asr_model_entry_with_caps(
                model_name,
                supports_translate,
                None,
                Some(format_voice_id_capability(speaker_info, None)),
            );
            let body = json!({
                "object": "list",
                "data": [entry],
                "first_id": model_name,
                "last_id": model_name,
                "has_more": false,
            })
            .to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
            let raw_id = p
                .strip_prefix("/v1/models/")
                .or_else(|| p.strip_prefix("/models/"))
                .unwrap_or("")
                .trim_end_matches('/');
            let decoded = url_decode(raw_id);
            if !decoded.is_empty() && (decoded == model_name || decoded == "default") {
                let body = format_asr_model_entry_with_caps(
                    model_name,
                    supports_translate,
                    None,
                    Some(format_voice_id_capability(speaker_info, None)),
                )
                .to_string();
                write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
            } else {
                let err = json!({ "error": { "message": format!("model '{decoded}' not found (loaded model: '{model_name}')") } }).to_string();
                write_http(&mut stream, 404, "Not Found", "application/json", err.as_bytes())?;
            }
        }
        ("POST", "/v1/audio/transcriptions") | ("POST", "/v1/audio/translations") => {
            let mut req_guard = status.begin();
            let body = match read_http_body(&mut reader, &headers) {
                Ok(b) => b,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
            };
            let ct = headers.get("content-type").map(String::as_str).unwrap_or("");
            let mut rf = RequestFields::from_query(&parse_query(query_str), default_mode, default_max_tokens);
            let fields = extract_boundary_or_sniff(ct, &body).map(|b| parse_multipart(&body, &b));
            if let Some(f) = &fields {
                rf.apply_multipart(f);
            }

            let task = match request_task(path, rf.task.as_deref(), supports_translate) {
                Ok(task) => task,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
                }
            };
            let diar = diar_request(&rf.response_format, rf.diarize.as_deref());
            let voice_req = match rf.voice_id_request() {
                Ok(v) => v,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let voice_id = match validate_transcription_voice_id(&voice_req, diar, info, have_diarizer, speaker_info) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!(
                        "asr: refused Voice ID request: request_model={} model={} code={} reason={}",
                        log_value(rf.request_model.as_deref()),
                        model_name,
                        e.code.as_str(),
                        e.message
                    );
                    return write_voice_error(&mut stream, &e);
                }
            };
            if let Some(reason) = diar_refusal(diar, info, have_diarizer) {
                eprintln!(
                    "asr: refused diarised request: request_model={} model={} family={} reason={}",
                    log_value(rf.request_model.as_deref()),
                    model_name,
                    info.family.as_str(),
                    reason
                );
                let err = json!({ "error": { "message": reason } }).to_string();
                return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
            }
            let diar_opts = match rf.resolve_diar_options(diar) {
                Ok(v) => v,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
                }
            };

            let (use_vad, vad_opts) = match rf.resolve_vad(vad) {
                Ok(v) => v,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
                }
            };
            let whisper_filter = match rf.resolve_whisper_filter(&vad.default_whisper_filter) {
                Ok(v) => v,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
                }
            };
            if use_vad && vad.model.is_none() {
                let err = json!({
                    "error": {
                        "message": "vad_filter=true requested but this server has no Silero VAD model loaded (pass --vad-model <path>)"
                    }
                })
                .to_string();
                return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
            }

            let pcm_res = if let Some(fields) = &fields {
                if let Some(audio_bytes) = fields.get("file").or_else(|| fields.get("audio_file")) {
                    decode_audio_16k_mono(audio_bytes).map(|(p, _)| p)
                } else {
                    Err(anyhow::anyhow!("multipart body missing 'file' field"))
                }
            } else if ct.contains("audio/pcm") {
                if ct.contains("f32") {
                    Ok(decode_pcm_f32le(&body))
                } else {
                    Ok(decode_pcm_s16le(&body))
                }
            } else {
                decode_audio_16k_mono(&body).map(|(p, _)| p)
            };
            let pcm = match pcm_res {
                Ok(p) if !p.is_empty() => p,
                Ok(_) => {
                    let err = json!({ "error": { "message": "empty audio payload" } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
            };

            let RequestFields { lang, response_format, mode, max_tokens, leading_space_words, .. } = rf;

            // Run Silero VAD lock-free on CPU BEFORE acquiring the GPU engine mutex so silent
            // chunks from always-on mic streams never contend on the GPU lock.
            let vad_filtered = if use_vad {
                Some(vad.model.as_ref().unwrap().filter_speech(&pcm, &vad_opts))
            } else {
                None
            };

            let res: Result<(String, CohereTiming, Option<(Labelled, DiarResult)>)> =
                if let Some(ref f) = vad_filtered
                    && !f.speech_detected()
                {
                    let diarised = match diar {
                        DiarRequest::Off => None,
                        _ => Some((
                            Labelled {
                                words: Vec::new(),
                                speakers: Vec::new(),
                                turns: Vec::new(),
                                n_speakers: 0,
                                diar_ms: 0.0,
                            },
                            empty_diar_result(),
                        )),
                    };
                    Ok((String::new(), f.silent_timing(), diarised))
                } else {
                    let asr_pcm: &[f32] = match &vad_filtered {
                        Some(f) => &f.speech_pcm,
                        None => &pcm,
                    };
                    let mut guard = engines
                        .lock()
                        .map_err(|_| anyhow::anyhow!("ASR engine lock poisoned"))?;
                    let g = &mut *guard;
                    g.asr
                        .transcribe(asr_pcm, &TranscribeOptions {
                            language: lang.clone(),
                            mode,
                            task,
                            max_tokens,
                            whisper_filter,
                            ..Default::default()
                        })
                        .and_then(|(text, mut tm)| {
                            if let Some(ref f) = vad_filtered {
                                f.remap_timing(&text, &mut tm);
                            }
                            // Diarise the original PCM (word timestamps were already remapped back onto it).
                            let diarised = match diar {
                                DiarRequest::Off => None,
                                _ => {
                                    let r = run_diar(&mut g.diar, &pcm, &diar_opts)?;
                                    Some((label_words(&text, &tm, &r), r))
                                }
                            };
                            Ok((text, tm, diarised))
                        })
                };
            match res {
                Ok((text, tm, diarised)) => {
                    // ECAPA-TDNN is CPU-only and runs after the GPU engine lock is released.
                    let attribution = match (&voice_id, &diarised, speaker.as_deref()) {
                        (Some(v), Some((_, r)), Some(speaker_engine)) => {
                            match attribute_diarized_speakers(
                                &pcm,
                                r,
                                speaker_engine,
                                v.candidates.as_deref(),
                                v.operating_point.as_ref(),
                                v.return_speaker_embeddings,
                            ) {
                                Ok(a) => Some(a),
                                Err(e) => return write_voice_error(&mut stream, &e),
                            }
                        }
                        _ => None,
                    };
                    let (resp_body, resp_ct) = match (diar, &diarised) {
                        (DiarRequest::DiarizedJson, Some((l, _))) => (
                            format_diarized_json_with_voice_id(&text, &tm, l, attribution.as_ref()),
                            "application/json",
                        ),
                        (DiarRequest::Verbose, Some((l, _))) => (
                            format_verbose_json_diarized_with_voice_id(
                                &text,
                                &tm,
                                lang.as_deref(),
                                task,
                                leading_space_words,
                                l,
                                attribution.as_ref(),
                            ),
                            "application/json",
                        ),
                        _ => format_response(&text, &tm, lang.as_deref(), &response_format, leading_space_words, task),
                    };
                    req_guard.finish_ok();
                    write_http(&mut stream, 200, "OK", resp_ct, resp_body.as_bytes())?;
                }
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 500, "Internal Server Error", "application/json", err.as_bytes())?;
                }
            }
        }
        _ => {
            let err = json!({ "error": { "message": format!("unsupported route {method} {path}") } }).to_string();
            write_http(&mut stream, 404, "Not Found", "application/json", err.as_bytes())?;
        }
    }
    Ok(())
}

fn write_http(stream: &mut TcpStream, status: u16, reason: &str, ct: &str, body: &[u8]) -> Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

/// Request body framing failure for [`read_http_body_limited`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BodyReadError {
    /// `Content-Length` or a chunked frame exceeds `max_bytes`.
    TooLarge(usize),
    /// Unparsable chunk size or truncated body.
    Malformed(String),
}

fn read_http_body<R: BufRead>(reader: &mut R, headers: &HashMap<String, String>) -> Result<Vec<u8>> {
    read_http_body_limited(reader, headers, MAX_ASR_BODY_BYTES).map_err(|e| match e {
        BodyReadError::TooLarge(limit) => anyhow::anyhow!("request body exceeds {limit} bytes"),
        BodyReadError::Malformed(msg) => anyhow::anyhow!("{msg}"),
    })
}

/// Read a `Content-Length` or chunked HTTP/1.1 request body, rejecting anything above `max_bytes`.
pub(crate) fn read_http_body_limited<R: BufRead>(
    reader: &mut R,
    headers: &HashMap<String, String>,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, BodyReadError> {
    let malformed = |e: std::io::Error| BodyReadError::Malformed(e.to_string());
    if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            reader.read_line(&mut sz_line).map_err(malformed)?;
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("");
            let sz = usize::from_str_radix(sz_hex, 16)
                .map_err(|_| BodyReadError::Malformed("invalid chunk size".to_string()))?;
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if out.len().saturating_add(sz) > max_bytes {
                return Err(BodyReadError::TooLarge(max_bytes));
            }
            let start = out.len();
            out.resize(start + sz, 0);
            reader.read_exact(&mut out[start..]).map_err(malformed)?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(malformed)?;
        }
        return Ok(out);
    }
    let len: usize = headers
        .get("content-length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if len > max_bytes {
        return Err(BodyReadError::TooLarge(max_bytes));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(malformed)?;
    Ok(buf)
}

fn url_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `GET /v1/models` entry for an ASR server, plus optional `capabilities.audio_diarization`
/// (`diar_cap`) and `capabilities.voice_id` (`voice_cap`) discovery entries.
pub fn format_asr_model_entry_with_caps(
    model_name: &str,
    supports_translate: bool,
    diar_cap: Option<Value>,
    voice_cap: Option<Value>,
) -> Value {
    let surfaces = if supports_translate {
        vec!["audio/transcriptions", "audio/translations"]
    } else {
        vec!["audio/transcriptions"]
    };
    let endpoints = if supports_translate {
        vec!["/v1/audio/transcriptions", "/v1/audio/translations"]
    } else {
        vec!["/v1/audio/transcriptions"]
    };
    let mut capabilities = json!({
        "audio_transcription": { "supported": true },
        "audio_translation": { "supported": supports_translate },
        "chat": { "supported": false },
        "decisions": { "supported": false }
    });
    if let Some(obj) = capabilities.as_object_mut() {
        if let Some(diar) = diar_cap {
            obj.insert("audio_diarization".to_string(), diar);
        }
        if let Some(voice) = voice_cap {
            obj.insert("voice_id".to_string(), voice);
        }
    }
    json!({
        "id": model_name,
        "object": "model",
        "type": "model",
        "display_name": model_name,
        "owned_by": "lunatic-local",
        "lifecycle": "active",
        "surfaces": surfaces,
        "endpoints": endpoints,
        "status": { "value": "loaded" },
        "architecture": {
            "modality": "audio->text",
            "input_modalities": ["audio"],
            "output_modalities": ["text"]
        },
        "capabilities": capabilities
    })
}

pub fn format_asr_model_entry(model_name: &str, supports_translate: bool) -> Value {
    format_asr_model_entry_with_caps(model_name, supports_translate, None, None)
}

pub(crate) fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

pub fn extract_boundary(ct: &str) -> Option<String> {
    if !ct.to_ascii_lowercase().contains("multipart/form-data") {
        return None;
    }
    for part in ct.split(';').skip(1) {
        let t = part.trim();
        if let Some(rest) = t.strip_prefix("boundary=").or_else(|| t.strip_prefix("BOUNDARY=")) {
            return Some(rest.trim_matches('"').to_string());
        }
    }
    None
}

/// Extract `boundary=` from `Content-Type`, or sniff it from the first `--<boundary>\r\n`
/// line of the body when a client (e.g. `triggered-whisper` / OkHttp with manual
/// `Content-Type: multipart/form-data`) omits the `boundary=` parameter.
pub fn extract_boundary_or_sniff(ct: &str, body: &[u8]) -> Option<String> {
    if let Some(b) = extract_boundary(ct) {
        return Some(b);
    }
    if !ct.to_ascii_lowercase().contains("multipart/form-data") || !body.starts_with(b"--") {
        return None;
    }
    let line_end = body.iter().position(|&b| b == b'\r' || b == b'\n')?;
    let candidate = std::str::from_utf8(&body[2..line_end]).ok()?.trim();
    if candidate.is_empty() || candidate.ends_with("--") {
        return None;
    }
    Some(candidate.to_string())
}

pub fn parse_multipart<'a>(body: &'a [u8], boundary: &str) -> HashMap<String, &'a [u8]> {
    let mut out = HashMap::new();
    let delim = format!("--{boundary}");
    let dbytes = delim.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], dbytes) {
        let part_start = pos + rel + dbytes.len();
        if part_start + 2 > body.len() || &body[part_start..part_start + 2] == b"--" {
            break;
        }
        let header_start = if &body[part_start..part_start + 2] == b"\r\n" {
            part_start + 2
        } else {
            part_start
        };
        let Some(hdr_end_rel) = find_bytes(&body[header_start..], b"\r\n\r\n") else {
            break;
        };
        let hdr_bytes = &body[header_start..header_start + hdr_end_rel];
        let val_start = header_start + hdr_end_rel + 4;
        let Some(next_rel) = find_bytes(&body[val_start..], dbytes) else {
            break;
        };
        let mut val_end = val_start + next_rel;
        if val_end >= val_start + 2 && &body[val_end - 2..val_end] == b"\r\n" {
            val_end -= 2;
        }
        if let Ok(hdr_str) = std::str::from_utf8(hdr_bytes) {
            if let Some(name) = extract_form_name(hdr_str) {
                out.insert(name, &body[val_start..val_end]);
            }
        }
        pos = val_start + next_rel;
    }
    out
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_form_name(headers: &str) -> Option<String> {
    for line in headers.lines() {
        if line.to_ascii_lowercase().starts_with("content-disposition:") {
            for seg in line.split(';') {
                let t = seg.trim();
                if let Some(rest) = t.strip_prefix("name=") {
                    return Some(rest.trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

pub(crate) fn decode_pcm_s16le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 * (1.0 / 32768.0))
        .collect()
}

pub(crate) fn decode_pcm_f32le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals.push(0xFFu8);
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("invalid base64 byte {b}"),
        };
        vals.push(v);
    }
    if vals.len() % 4 != 0 {
        bail!("invalid base64 length");
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for ch in vals.chunks_exact(4) {
        let (a, b, c, d) = (ch[0], ch[1], ch[2], ch[3]);
        out.push((a << 2) | (b >> 4));
        if c != 0xFF {
            out.push((b << 4) | (c >> 2));
        }
        if d != 0xFF {
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_requires_model_support() {
        for path in ["/v1/audio/translations", "/v1/audio/transcriptions"] {
            assert!(request_task(path, Some("translate"), false).is_err());
            assert_eq!(request_task(path, Some("translate"), true).unwrap(), Task::Translate);
        }
        assert!(request_task("/v1/audio/translations", Some("transcribe"), true).is_err());
        assert!(request_task("/v1/audio/transcriptions", Some("invalid"), true).is_err());
        assert_eq!(request_task("/v1/audio/transcriptions", None, false).unwrap(), Task::Transcribe);
        assert_eq!(request_task("/v1/audio/translations", None, true).unwrap(), Task::Translate);
    }

    #[test]
    fn multipart_extracts_file_and_fields() {
        let ct = "multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW";
        let b = extract_boundary(ct).unwrap();
        let body = concat!(
            "------WebKitFormBoundary7MA4YWxkTrZu0gW\r\n",
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n",
            "en\r\n",
            "------WebKitFormBoundary7MA4YWxkTrZu0gW\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFF1234\r\n",
            "------WebKitFormBoundary7MA4YWxkTrZu0gW--\r\n"
        );
        let fields = parse_multipart(body.as_bytes(), &b);
        assert_eq!(fields.get("language").copied(), Some(&b"en"[..]));
        assert_eq!(fields.get("file").copied(), Some(&b"RIFF1234"[..]));

        // Clients like triggered-whisper send `Content-Type: multipart/form-data` without `boundary=`.
        let sniffed = extract_boundary_or_sniff("multipart/form-data", body.as_bytes()).unwrap();
        assert_eq!(sniffed, "----WebKitFormBoundary7MA4YWxkTrZu0gW");
    }

    fn info(family: lunatic_asr::ModelFamily) -> lunatic_asr::ModelInfo {
        lunatic_asr::ModelInfo {
            name: "m".into(),
            family,
            arch: "x",
            languages: &[],
            supports_streaming: false,
            timestamps: lunatic_asr::TimestampQuality::Estimated,
            supports_translate: false,
            default_quant: "q4_1",
        }
    }

    #[test]
    fn request_kinds() {
        assert_eq!(diar_request("diarized_json", None), DiarRequest::DiarizedJson);
        assert_eq!(diar_request("diarized_json", Some("false")), DiarRequest::DiarizedJson);
        for yes in ["1", "true", "yes"] {
            assert_eq!(diar_request("verbose_json", Some(yes)), DiarRequest::Verbose);
        }
        assert_eq!(diar_request("verbose_json", None), DiarRequest::Off);
        assert_eq!(diar_request("verbose_json", Some("false")), DiarRequest::Off);
        assert_eq!(diar_request("json", Some("true")), DiarRequest::Off);
        assert_eq!(diar_request("text", Some("true")), DiarRequest::Off);
    }

    #[test]
    fn refusals() {
        use lunatic_asr::ModelFamily;
        let whisper = info(ModelFamily::Whisper);
        let cohere = info(ModelFamily::CohereTranscribe);
        // A Whisper server never has a diariser (`serve` refuses `--diarizer` for it at startup), so the
        // reachable Whisper case is no diariser: it must say why Whisper can't, not suggest --diarizer.
        for req in [DiarRequest::DiarizedJson, DiarRequest::Verbose] {
            let msg = diar_refusal(req, &whisper, false).unwrap();
            assert!(msg.contains("estimated"), "{msg}");
            assert!(!msg.contains("--diarizer"), "{msg}");
        }
        let msg = diar_refusal(DiarRequest::Verbose, &cohere, false).unwrap();
        assert!(msg.contains("--diarizer"), "{msg}");
        let msg = diar_refusal(DiarRequest::DiarizedJson, &cohere, false).unwrap();
        assert!(msg.contains("--diarizer"), "{msg}");
        assert_eq!(diar_refusal(DiarRequest::DiarizedJson, &cohere, true), None);
        assert_eq!(diar_refusal(DiarRequest::Verbose, &info(ModelFamily::NemotronAsr), true), None);
        assert_eq!(diar_refusal(DiarRequest::Off, &whisper, false), None);
        assert_eq!(diar_refusal(DiarRequest::Off, &cohere, false), None);
    }

    #[test]
    fn request_fields_parse_voice_id_query_and_multipart() {
        let mut rf = RequestFields::from_query(
            &parse_query("identify_speakers=true&candidates=[]&accept_threshold=0.5&min_speech_ms=900"),
            "verbatim",
            448,
        );
        let v = rf.voice_id_request().unwrap();
        assert!(v.identify_speakers);
        assert!(!v.return_speaker_embeddings);
        assert_eq!(v.candidates.as_deref(), Some("[]"));
        assert_eq!(
            (v.accept_threshold.as_deref(), v.min_speech_ms.as_deref()),
            (Some("0.5"), Some("900"))
        );
        assert_eq!(v.ambiguity_margin, None);

        // Multipart overrides the query; an unset flag stays false.
        let mut mp = HashMap::new();
        mp.insert("return_speaker_embeddings".to_string(), &b"true"[..]);
        mp.insert("ambiguity_margin".to_string(), &b"0.15"[..]);
        rf.apply_multipart(&mp);
        let v = rf.voice_id_request().unwrap();
        assert!(v.identify_speakers && v.return_speaker_embeddings);
        assert_eq!(v.ambiguity_margin.as_deref(), Some("0.15"));

        assert_eq!(RequestFields::from_query(&parse_query(""), "verbatim", 448).voice_id_request().unwrap(), VoiceIdRequest::default());
        let bad = RequestFields::from_query(&parse_query("identify_speakers=maybe"), "verbatim", 448);
        assert_eq!(bad.voice_id_request().unwrap_err().code, lunatic_asr::voice_id::VoiceIdErrorCode::InvalidRequest);
    }

    #[test]
    fn diar_request_fields_and_ignored_openai_fields() {
        let ct = "multipart/form-data; boundary=XyZ";
        let part = |name: &str, val: &str| {
            format!("--XyZ\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n")
        };
        let body = [
            part("model", "gpt-4o-transcribe-diarize"),
            part("response_format", "verbose_json"),
            part("diarize", "true"),
            part("chunking_strategy", "auto"),
            part("known_speaker_names[]", "agent"),
            part("known_speaker_references[]", "data:audio/wav;base64,AAAA"),
            part("file", "RIFF1234"),
            "--XyZ--\r\n".to_string(),
        ]
        .concat();
        let fields = parse_multipart(body.as_bytes(), &extract_boundary(ct).unwrap());
        let mut q = RequestFields::from_query(&parse_query("diarize=false&model=q"), "verbatim", 448);
        q.apply_multipart(&fields);
        assert_eq!(q.request_model.as_deref(), Some("gpt-4o-transcribe-diarize"));
        assert_eq!(diar_request(&q.response_format, q.diarize.as_deref()), DiarRequest::Verbose);
        assert_eq!(fields.get("file").copied(), Some(&b"RIFF1234"[..]));

        let q = RequestFields::from_query(&parse_query("response_format=diarized_json"), "verbatim", 448);
        assert_eq!(q.request_model, None);
        assert_eq!(diar_request(&q.response_format, q.diarize.as_deref()), DiarRequest::DiarizedJson);
    }

    #[test]
    fn min_speaker_s_parses_and_validates() {
        // Default when omitted.
        let rf = RequestFields::from_query(&parse_query("response_format=diarized_json"), "verbatim", 448);
        assert_eq!(rf.resolve_diar_options(DiarRequest::DiarizedJson).unwrap().min_speaker_s, 5.0);
        assert_eq!(rf.resolve_diar_options(DiarRequest::Off).unwrap().min_speaker_s, 5.0);

        // Query param works and multipart overrides query.
        let mut rf = RequestFields::from_query(
            &parse_query("response_format=diarized_json&min_speaker_s=0.5"),
            "verbatim",
            448,
        );
        assert_eq!(rf.resolve_diar_options(DiarRequest::DiarizedJson).unwrap().min_speaker_s, 0.5);
        let mut mp = HashMap::new();
        mp.insert("min_speaker_s".to_string(), &b"0"[..]);
        rf.apply_multipart(&mp);
        assert_eq!(rf.resolve_diar_options(DiarRequest::DiarizedJson).unwrap().min_speaker_s, 0.0);

        // Rejected when diarisation is not active.
        let rf = RequestFields::from_query(&parse_query("min_speaker_s=0.5"), "verbatim", 448);
        assert!(rf.resolve_diar_options(DiarRequest::Off).is_err());

        // Invalid / negative / non-finite values rejected.
        for bad in ["-0.1", "NaN", "inf", "abc"] {
            let rf = RequestFields::from_query(
                &parse_query(&format!("response_format=diarized_json&min_speaker_s={bad}")),
                "verbatim",
                448,
            );
            assert!(rf.resolve_diar_options(DiarRequest::DiarizedJson).is_err(), "min_speaker_s={bad}");
        }
    }

    fn speaker_info(operating_point: Option<model::speaker_embedding::OperatingPoint>) -> SpeakerModelInfo {
        let dir = tempfile::tempdir().unwrap();
        model::speaker_embedding::write_tiny_ecapa_dir(dir.path(), operating_point).unwrap();
        SpeakerEmbeddingEngine::load(dir.path()).unwrap().info().clone()
    }

    fn calibrated_operating_point() -> model::speaker_embedding::OperatingPoint {
        model::speaker_embedding::OperatingPoint {
            accept_threshold: 0.5,
            ambiguity_margin: 0.1,
            min_speech_ms: 500,
            overlap_threshold: 0.3,
        }
    }

    fn candidates_json(model_key: &str, dimension: usize) -> String {
        let mut unit = vec![0.0f32; dimension];
        unit[0] = 1.0;
        json!([{ "id": "p1", "name": "Alex", "model_key": model_key, "embeddings": [unit] }])
            .to_string()
    }

    fn voice_req(identify: bool, embeddings: bool, candidates: Option<&str>) -> VoiceIdRequest {
        VoiceIdRequest {
            identify_speakers: identify,
            return_speaker_embeddings: embeddings,
            candidates: candidates.map(str::to_string),
            accept_threshold: None,
            ambiguity_margin: None,
            min_speech_ms: None,
        }
    }

    #[test]
    fn validate_transcription_voice_id_refuses_invalid_combinations() {
        use lunatic_asr::voice_id::VoiceIdErrorCode;
        let asr_info = info(lunatic_asr::ModelFamily::CohereTranscribe);
        let speaker = speaker_info(Some(calibrated_operating_point()));
        let uncalibrated = speaker_info(None);
        let good = candidates_json(&speaker.model_key, speaker.dimension);
        let good_uncalibrated = candidates_json(&uncalibrated.model_key, uncalibrated.dimension);
        let wrong_key = candidates_json("ecapa_tdnn_speaker:v1:16:ffffffffffffffff", speaker.dimension);
        let check = |r: &VoiceIdRequest, diar: DiarRequest, have_diarizer: bool, spk: Option<&SpeakerModelInfo>| {
            validate_transcription_voice_id(r, diar, &asr_info, have_diarizer, spk)
        };

        // Nothing requested: Ok(None) so non-opted-in requests pay zero Voice ID work.
        assert_eq!(check(&voice_req(false, false, None), DiarRequest::Off, false, None).unwrap(), None);
        assert_eq!(
            check(&voice_req(false, false, None), DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap(),
            None
        );

        // Both outputs need a diarised response format.
        let err = check(&voice_req(true, false, Some(&good)), DiarRequest::Off, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::UnsupportedOutputMode, "{err}");
        let err = check(&voice_req(false, true, None), DiarRequest::Off, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::UnsupportedOutputMode, "{err}");

        // No speaker model loaded.
        let err = check(&voice_req(false, true, None), DiarRequest::DiarizedJson, true, None).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::VoiceIdDisabled, "{err}");
        let err = check(&voice_req(true, false, Some(&good)), DiarRequest::DiarizedJson, true, None).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::VoiceIdDisabled, "{err}");

        // An ASR model without model-aligned word times cannot be diarised.
        let whisper = info(lunatic_asr::ModelFamily::Whisper);
        let err = validate_transcription_voice_id(
            &voice_req(false, true, None),
            DiarRequest::DiarizedJson,
            &whisper,
            false,
            Some(&speaker),
        )
        .unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::UnsupportedOutputMode, "{err}");

        // identify_speakers needs candidates; candidates and overrides need identify_speakers.
        let err = check(&voice_req(true, false, None), DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::InvalidCandidates, "{err}");
        let err = check(&voice_req(false, false, Some(&good)), DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::InvalidRequest, "{err}");
        let mut with_threshold = voice_req(false, true, None);
        with_threshold.accept_threshold = Some("0.5".into());
        let err = check(&with_threshold, DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::InvalidRequest, "{err}");
        let mut bad_threshold = voice_req(true, false, Some(&good));
        bad_threshold.accept_threshold = Some("abc".into());
        let err = check(&bad_threshold, DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::InvalidRequest, "{err}");

        // Uncalibrated speaker model with only accept_threshold fails closed.
        let mut partial = voice_req(true, false, Some(&good_uncalibrated));
        partial.accept_threshold = Some("0.5".into());
        let err = check(&partial, DiarRequest::DiarizedJson, true, Some(&uncalibrated)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::ModelUncalibrated, "{err}");

        // Candidate model_key must match the loaded speaker model.
        let err = check(&voice_req(true, false, Some(&wrong_key)), DiarRequest::DiarizedJson, true, Some(&speaker)).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::ModelIncompatible, "{err}");

        // Accepted combinations resolve candidates and the operating point.
        let ok = check(&voice_req(true, false, Some(&good)), DiarRequest::DiarizedJson, true, Some(&speaker))
            .unwrap()
            .unwrap();
        assert_eq!(ok.candidates.as_ref().map(Vec::len), Some(1));
        assert_eq!(ok.operating_point, speaker.operating_point);
        assert!(!ok.return_speaker_embeddings);

        let ok = check(&voice_req(false, true, None), DiarRequest::DiarizedJson, true, Some(&speaker))
            .unwrap()
            .unwrap();
        assert!(ok.candidates.is_none());
        assert_eq!(ok.operating_point, speaker.operating_point);
        assert!(ok.return_speaker_embeddings);

        let mut overridden = voice_req(true, true, Some(&good));
        overridden.accept_threshold = Some("0.9".into());
        let ok = check(&overridden, DiarRequest::Verbose, true, Some(&speaker)).unwrap().unwrap();
        let op = ok.operating_point.expect("calibrated operating point");
        assert!((op.accept_threshold - 0.9).abs() < 1e-6);
        assert!((op.ambiguity_margin - 0.1).abs() < 1e-6);
        assert!(ok.return_speaker_embeddings);
        assert!(ok.candidates.is_some());
    }

    #[test]
    fn asr_model_entry_keeps_surfaces_and_endpoints_unchanged_with_voice_id() {
        let speaker = speaker_info(Some(calibrated_operating_point()));
        let entry = format_asr_model_entry_with_caps(
            "cohere-transcribe-2.0-nano",
            false,
            None,
            Some(crate::voice_http::format_voice_id_capability(Some(&speaker), None)),
        );
        assert_eq!(entry["surfaces"], json!(["audio/transcriptions"]));
        assert_eq!(entry["endpoints"], json!(["/v1/audio/transcriptions"]));
        assert_eq!(entry["capabilities"]["audio_transcription"]["supported"], true);
        assert_eq!(entry["capabilities"]["audio_translation"]["supported"], false);
        let voice = &entry["capabilities"]["voice_id"];
        assert_eq!(voice["supported"], true);
        assert_eq!(voice["model_key"], speaker.model_key);
        assert_eq!(voice["dimension"], speaker.dimension);
        assert_eq!(voice["calibrated"], true);

        // Without optional capabilities the entry stays byte-identical to today's.
        assert_eq!(
            format_asr_model_entry_with_caps("whisper-large-v3", true, None, None).to_string(),
            format_asr_model_entry("whisper-large-v3", true).to_string()
        );

        // An unconfigured speaker model reports an unsupported capability, not an error.
        let unconfigured = format_asr_model_entry_with_caps(
            "m",
            false,
            None,
            Some(crate::voice_http::format_voice_id_capability(None, None)),
        );
        assert_eq!(
            unconfigured["capabilities"]["voice_id"],
            json!({ "supported": false, "reason": "not_configured" })
        );
        // A diarisation capability lands under capabilities.audio_diarization.
        let diar = format_asr_model_entry_with_caps("m", false, Some(json!({ "supported": true })), None);
        assert_eq!(diar["capabilities"]["audio_diarization"], json!({ "supported": true }));
    }

    #[test]
    fn log_value_strips_control_characters() {
        assert_eq!(log_value(None), "-");
        assert_eq!(log_value(Some("")), "-");
        assert_eq!(log_value(Some("a\nb\tc")), "a_b_c");
        assert_eq!(log_value(Some(&"x".repeat(500))).len(), 100);
    }

    #[test]
    fn verbose_json_includes_words_and_usage() {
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
        let (s, ct) = format_transcription_response("hello world", &tm, Some("en"), "verbose_json");
        assert_eq!(ct, "application/json");
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["text"], "hello world");
        assert_eq!(v["words"].as_array().unwrap().len(), 2);
        assert_eq!(v["words"][0]["word"], "hello");
        assert_eq!(v["words"][1]["word"], "world");

        let (s_ls, _) =
            format_transcription_response_with_opts("hello world", &tm, Some("en"), "verbose_json", true);
        let v_ls: Value = serde_json::from_str(&s_ls).unwrap();
        assert_eq!(v_ls["words"][0]["word"], " hello");
        assert_eq!(v_ls["words"][1]["word"], " world");
    }

    #[test]
    fn asr_model_entry_reports_surfaces_modalities_and_status() {
        let cohere = format_asr_model_entry("cohere-transcribe-2.0-nano", false);
        assert_eq!(cohere["id"], "cohere-transcribe-2.0-nano");
        assert_eq!(cohere["object"], "model");
        assert_eq!(cohere["type"], "model");
        assert_eq!(cohere["status"]["value"], "loaded");
        assert_eq!(cohere["surfaces"], json!(["audio/transcriptions"]));
        assert_eq!(cohere["architecture"]["modality"], "audio->text");
        assert_eq!(cohere["capabilities"]["audio_translation"]["supported"], false);

        let whisper = format_asr_model_entry("whisper-large-v3", true);
        assert_eq!(whisper["surfaces"], json!(["audio/transcriptions", "audio/translations"]));
        assert_eq!(whisper["capabilities"]["audio_translation"]["supported"], true);
    }

    #[test]
    fn verbose_json_emits_whisper_metrics_and_vad_ms_when_present() {
        let tm = CohereTiming {
            audio_s: 5.0,
            mel_ms: 1.0,
            enc_ms: 15.0,
            dec_ms: 8.0,
            total_ms: 26.5,
            enc_frames: 1500,
            n_tokens: 3,
            no_speech_prob: Some(0.12345),
            avg_logprob: Some(-0.23456),
            compression_ratio: Some(1.11111),
            vad_ms: 2.5,
            ..Default::default()
        };
        let (s, _) = format_transcription_response("yeah, okay", &tm, Some("en"), "verbose_json");
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["segments"][0]["no_speech_prob"], json!(0.1235));
        assert_eq!(v["segments"][0]["avg_logprob"], json!(-0.2346));
        assert_eq!(v["segments"][0]["compression_ratio"], json!(1.1111));
        assert_eq!(v["usage"]["vad_ms"], json!(2.5));
    }

    #[test]
    fn request_fields_parse_vad_query_and_multipart() {
        let mut rf = RequestFields::from_query(
            &parse_query(
                "vad_filter=false&vad_threshold=0.35&vad_min_speech_ms=80&vad_min_silence_ms=300&vad_pad_ms=250&whisper_filter=false&no_speech_threshold=0.8&logprob_threshold=-1.5&compression_ratio_threshold=2.8",
            ),
            "verbatim",
            448,
        );
        let cfg = VadConfig::default();
        let (on, vo) = rf.resolve_vad(&cfg).unwrap();
        assert!(!on);
        assert!((vo.threshold - 0.35).abs() < 1e-6);
        assert_eq!(vo.min_speech_ms, 80);
        assert_eq!(vo.min_silence_ms, 300);
        assert_eq!(vo.speech_pad_ms, 250);
        let wf = rf.resolve_whisper_filter(&WhisperFilterOptions::default()).unwrap();
        assert!(!wf.enabled);
        assert!((wf.no_speech_threshold - 0.8).abs() < 1e-6);
        assert!((wf.log_prob_threshold - (-1.5)).abs() < 1e-6);
        assert!((wf.compression_ratio_threshold - 2.8).abs() < 1e-6);

        // Multipart overrides query (including `log_prob_threshold` alias).
        let mut mp = HashMap::new();
        mp.insert("vad_filter".to_string(), &b"true"[..]);
        mp.insert("vad_threshold".to_string(), &b"0.6"[..]);
        mp.insert("vad_pad_ms".to_string(), &b"500"[..]);
        mp.insert("whisper_filter".to_string(), &b"true"[..]);
        mp.insert("log_prob_threshold".to_string(), &b"-0.75"[..]);
        rf.apply_multipart(&mp);
        let (on2, vo2) = rf.resolve_vad(&cfg).unwrap();
        assert!(on2);
        assert!((vo2.threshold - 0.6).abs() < 1e-6);
        assert_eq!(vo2.speech_pad_ms, 500);
        let wf2 = rf.resolve_whisper_filter(&WhisperFilterOptions::default()).unwrap();
        assert!(wf2.enabled);
        assert!((wf2.log_prob_threshold - (-0.75)).abs() < 1e-6);

        // Invalid threshold values error cleanly (surfaced as HTTP 400).
        let bad = RequestFields::from_query(&parse_query("vad_threshold=50"), "verbatim", 448);
        assert!(bad.resolve_vad(&cfg).is_err());
        let bad_wf = RequestFields::from_query(&parse_query("no_speech_threshold=2.0"), "verbatim", 448);
        assert!(bad_wf.resolve_whisper_filter(&WhisperFilterOptions::default()).is_err());
    }

    #[test]
    fn http_vad_rejects_missing_model_and_skips_silence_without_taking_engine_lock() {
        use std::io::Read;

        // Build a tiny synthetic Whisper CPU checkpoint and a silent-output synthetic Silero VAD.
        let dir = tempfile::tempdir().unwrap();
        let vad_path = dir.path().join("silero-vad-v5.safetensors");
        {
            let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut add = |name: &str, shape: Vec<usize>, val: f32| {
                let ne: usize = shape.iter().product();
                let mut bytes = Vec::with_capacity(ne * 4);
                for _ in 0..ne {
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
                owned.push((name.to_string(), shape, bytes));
            };
            add("stft.conv.weight", vec![258, 1, 256], 0.0);
            add("encoder.0.conv.weight", vec![128, 129, 3], 0.0);
            add("encoder.0.conv.bias", vec![128], 0.0);
            add("encoder.1.conv.weight", vec![64, 128, 3], 0.0);
            add("encoder.1.conv.bias", vec![64], 0.0);
            add("encoder.2.conv.weight", vec![64, 64, 3], 0.0);
            add("encoder.2.conv.bias", vec![64], 0.0);
            add("encoder.3.conv.weight", vec![128, 64, 3], 0.0);
            add("encoder.3.conv.bias", vec![128], 0.0);
            add("decoder.lstm.weight_ih_l0", vec![512, 128], 0.0);
            add("decoder.lstm.weight_hh_l0", vec![512, 128], 0.0);
            add("decoder.lstm.bias_ih_l0", vec![512], 0.0);
            add("decoder.lstm.bias_hh_l0", vec![512], 0.0);
            add("decoder.output.weight", vec![1, 128, 1], 0.0);
            add("decoder.output.bias", vec![1], -6.0);
            let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
                .iter()
                .map(|(n, s, v)| (n.as_str(), "F32", s.as_slice(), v.as_slice()))
                .collect();
            model::safetensors::write_safetensors(&vad_path, &refs).unwrap();
        }
        let vad = SileroVad::load(&vad_path).unwrap();

        // Tiny synthetic Whisper CPU checkpoint for the Engines mutex.
        let ckpt = dir.path().join("whisper");
        std::fs::create_dir_all(&ckpt).unwrap();
        let (d, ffn, vocab, mel_bins) = (32usize, 64usize, 32usize, 80usize);
        std::fs::write(
            ckpt.join("config.json"),
            json!({
                "model_type": "whisper", "d_model": d, "encoder_layers": 1,
                "encoder_attention_heads": 1, "encoder_ffn_dim": ffn, "decoder_layers": 1,
                "decoder_attention_heads": 1, "decoder_ffn_dim": ffn, "num_mel_bins": mel_bins,
                "max_source_positions": 1500, "max_target_positions": 16, "vocab_size": vocab,
                "eos_token_id": 5, "decoder_start_token_id": 0
            })
            .to_string(),
        )
        .unwrap();
        let mut map = serde_json::Map::new();
        let mut added = Vec::new();
        for (i, p) in ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|translate|>", "<|notimestamps|>", "<|endoftext|>"]
            .iter()
            .enumerate()
        {
            map.insert((*p).into(), json!(i));
            added.push(json!({"id": i, "content": p, "special": true}));
        }
        for i in 6..vocab {
            map.insert(format!("Ġw{i}"), json!(i));
        }
        std::fs::write(ckpt.join("tokenizer.json"), json!({"model": {"vocab": map}, "added_tokens": added}).to_string()).unwrap();
        let mut wt: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |n: &str, s: Vec<usize>| {
            let ne: usize = s.iter().product();
            wt.push((n.to_string(), s, vec![0u8; ne * 4]));
        };
        push("model.encoder.conv1.weight", vec![d, mel_bins, 3]);
        push("model.encoder.conv1.bias", vec![d]);
        push("model.encoder.conv2.weight", vec![d, d, 3]);
        push("model.encoder.conv2.bias", vec![d]);
        push("model.encoder.embed_positions.weight", vec![1500, d]);
        for p in ["model.encoder.layers.0"] {
            for k in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.out_proj.weight"] {
                push(&format!("{p}.{k}"), vec![d, d]);
            }
            for k in ["self_attn.q_proj.bias", "self_attn.v_proj.bias", "self_attn.out_proj.bias", "self_attn_layer_norm.weight", "self_attn_layer_norm.bias", "final_layer_norm.weight", "final_layer_norm.bias", "fc2.bias"] {
                push(&format!("{p}.{k}"), vec![d]);
            }
            push(&format!("{p}.fc1.weight"), vec![ffn, d]);
            push(&format!("{p}.fc1.bias"), vec![ffn]);
            push(&format!("{p}.fc2.weight"), vec![d, ffn]);
        }
        push("model.encoder.layer_norm.weight", vec![d]);
        push("model.encoder.layer_norm.bias", vec![d]);
        for p in ["model.decoder.layers.0"] {
            for k in [
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.out_proj.weight",
                "encoder_attn.q_proj.weight", "encoder_attn.k_proj.weight", "encoder_attn.v_proj.weight", "encoder_attn.out_proj.weight",
            ] {
                push(&format!("{p}.{k}"), vec![d, d]);
            }
            for k in [
                "self_attn.q_proj.bias", "self_attn.v_proj.bias", "self_attn.out_proj.bias",
                "encoder_attn.q_proj.bias", "encoder_attn.v_proj.bias", "encoder_attn.out_proj.bias",
                "self_attn_layer_norm.weight", "self_attn_layer_norm.bias",
                "encoder_attn_layer_norm.weight", "encoder_attn_layer_norm.bias",
                "final_layer_norm.weight", "final_layer_norm.bias", "fc2.bias",
            ] {
                push(&format!("{p}.{k}"), vec![d]);
            }
            push(&format!("{p}.fc1.weight"), vec![ffn, d]);
            push(&format!("{p}.fc1.bias"), vec![ffn]);
            push(&format!("{p}.fc2.weight"), vec![d, ffn]);
        }
        push("model.decoder.layer_norm.weight", vec![d]);
        push("model.decoder.layer_norm.bias", vec![d]);
        push("model.decoder.embed_positions.weight", vec![16, d]);
        push("model.decoder.embed_tokens.weight", vec![vocab, d]);
        let refs: Vec<(&str, &str, &[usize], &[u8])> = wt
            .iter()
            .map(|(n, s, v)| (n.as_str(), "F32", s.as_slice(), v.as_slice()))
            .collect();
        model::safetensors::write_safetensors(&ckpt.join("model.safetensors"), &refs).unwrap();

        let eng = Engine::load_cpu(&ckpt, Some("f16")).unwrap();
        let info = Arc::new(eng.info().clone());
        let diar = load_diar_slot(None, None).unwrap();
        let engines = Arc::new(Mutex::new(Engines { asr: eng, diar }));

        // Helper to send a raw PCM silence POST to `handle_conn` over loopback.
        let post = |path: &str, vad_cfg: Arc<VadConfig>| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let engines_c = Arc::clone(&engines);
            let info_c = Arc::clone(&info);
            let t = std::thread::spawn(move || {
                let (s, _) = listener.accept().unwrap();
                let no_speaker: Option<Arc<SpeakerEmbeddingEngine>> = None;
                let st = crate::ServiceStatus::new();
                handle_conn(s, "whisper", &info_c, &engines_c, &no_speaker, &vad_cfg, false, "verbatim", 16, &st).unwrap();
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let body = vec![0u8; 16_000 * 2]; // 1 s s16le silence
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            client.write_all(req.as_bytes()).unwrap();
            client.write_all(&body).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            t.join().unwrap();
            resp
        };

        // 1. vad_filter=true with no VAD model loaded -> 400 Bad Request.
        let r400 = post("/v1/audio/transcriptions?vad_filter=true", Arc::new(VadConfig::default()));
        assert!(r400.starts_with("HTTP/1.1 400"), "expected 400, got {r400}");

        // 2. Hold `engines.lock()` on this thread and send silent audio with VAD enabled:
        //    proves silent chunks return 200 OK {"text":""} WITHOUT ever taking the engine mutex!
        let _hold_engine_lock = engines.lock().unwrap();
        let vad_cfg = Arc::new(VadConfig {
            model: Some(vad),
            default_enabled: true,
            default_options: VadOptions::default(),
            default_whisper_filter: WhisperFilterOptions::default(),
        });
        let r200 = post("/v1/audio/transcriptions?response_format=verbose_json", vad_cfg);
        assert!(r200.starts_with("HTTP/1.1 200"), "expected 200, got {r200}");
        let body = r200.split("\r\n\r\n").nth(1).unwrap();
        let v: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["text"], "");
        assert!(v["usage"]["vad_ms"].as_f64().unwrap() >= 0.0);
        drop(_hold_engine_lock);
    }
}
