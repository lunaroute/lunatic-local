//! Stateless open-set speaker recognition over caller-supplied candidate profiles.

use crate::voice_id::{SpeakerEmbedding, VoiceIdError, VoiceIdErrorCode};
use model::speaker_embedding::OperatingPoint;

/// Maximum inline candidates accepted per request.
pub const MAX_CANDIDATES: usize = 1_000;
/// Maximum embeddings stored on one candidate profile.
pub const MAX_EMBEDDINGS_PER_CANDIDATE: usize = 16;
/// Maximum total embeddings across all candidates in one request.
pub const MAX_TOTAL_EMBEDDINGS: usize = 4_096;
/// Maximum UTF-8 byte length of a candidate `id` or `name`.
pub const MAX_LABEL_BYTES: usize = 128;
/// Minimum active speech duration required to enroll a single-clip embedding.
pub const MIN_EMBED_SPEECH_MS: u32 = 500;

/// L2 norms below this are treated as zero (`invalid_candidates`, never `NaN`).
const MIN_VECTOR_NORM: f64 = 1e-12;
/// `min_speech_ms` default applied only when an uncalibrated model gets explicit overrides.
const DEFAULT_MIN_SPEECH_MS: u32 = 1_500;
/// `overlap_threshold` default applied only when an uncalibrated model gets explicit overrides.
const DEFAULT_OVERLAP_THRESHOLD: f32 = 0.3;

/// Caller-supplied candidate speaker profile with L2-normalized sample embeddings.
#[derive(Clone, PartialEq)]
pub struct CandidateProfile {
    pub id: String,
    pub name: Option<String>,
    pub model_key: String,
    pub embeddings: Vec<Vec<f32>>,
}

impl std::fmt::Debug for CandidateProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandidateProfile")
            .field("id", &self.id)
            .field("name", &self.name.as_ref().map(|_| "<redacted>"))
            .field("model_key", &self.model_key)
            .field(
                "embeddings",
                &format_args!("<redacted {} vectors>", self.embeddings.len()),
            )
            .finish()
    }
}

/// Source of candidate profiles for a given `model_key` (e.g. a host application's database).
pub trait CandidateSource {
    fn candidates(&self, model_key: &str) -> Result<Vec<CandidateProfile>, VoiceIdError>;
}

impl CandidateSource for [CandidateProfile] {
    fn candidates(&self, model_key: &str) -> Result<Vec<CandidateProfile>, VoiceIdError> {
        self.iter()
            .map(|c| {
                if c.model_key != model_key {
                    return Err(VoiceIdError::new(
                        VoiceIdErrorCode::ModelIncompatible,
                        "candidate model_key does not match the loaded speaker model",
                    ));
                }
                Ok(c.clone())
            })
            .collect()
    }
}

/// Per-request threshold overrides for `resolve_operating_point`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MatchOverrides {
    pub accept_threshold: Option<f32>,
    pub ambiguity_margin: Option<f32>,
    pub min_speech_ms: Option<u32>,
}

/// Open-set recognition outcomes (`unknown` / `ambiguous` / `insufficient_audio` / `unavailable`
/// are `200 OK` results, never HTTP errors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecognitionOutcome {
    Matched,
    Unknown,
    Ambiguous,
    InsufficientAudio,
    Unavailable,
}

impl RecognitionOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Matched => "matched",
            Self::Unknown => "unknown",
            Self::Ambiguous => "ambiguous",
            Self::InsufficientAudio => "insufficient_audio",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Recognition result without raw vectors or candidate rankings.
#[derive(Clone, PartialEq)]
pub struct RecognitionResult {
    pub outcome: RecognitionOutcome,
    pub voiceprint_id: Option<String>,
    pub name: Option<String>,
    pub speech_ms: u32,
}

impl std::fmt::Debug for RecognitionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecognitionResult")
            .field("outcome", &self.outcome)
            .field("voiceprint_id", &self.voiceprint_id)
            .field("name", &self.name.as_ref().map(|_| "<redacted>"))
            .field("speech_ms", &self.speech_ms)
            .finish()
    }
}

fn invalid_candidates(message: impl Into<String>) -> VoiceIdError {
    VoiceIdError::new(VoiceIdErrorCode::InvalidCandidates, message)
}

fn invalid_request(message: impl Into<String>) -> VoiceIdError {
    VoiceIdError::new(VoiceIdErrorCode::InvalidRequest, message)
}

/// Unit-normalized copy of `v`, or `None` when its L2 norm is below `MIN_VECTOR_NORM`.
fn normalize(v: &[f32]) -> Option<Vec<f32>> {
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    (norm >= MIN_VECTOR_NORM).then(|| v.iter().map(|x| (*x as f64 / norm) as f32).collect())
}

/// Resolve the effective operating point for one request.
///
/// Fails closed with `ModelUncalibrated` when the model has no calibrated `operating_point` and
/// the caller did not supply BOTH `accept_threshold` and `ambiguity_margin`.
pub fn resolve_operating_point(
    model_op: Option<&OperatingPoint>,
    overrides: &MatchOverrides,
) -> Result<OperatingPoint, VoiceIdError> {
    if let Some(t) = overrides.accept_threshold {
        if !t.is_finite() || !(-1.0..=1.0).contains(&t) {
            return Err(invalid_request(format!(
                "accept_threshold {t} must be finite and in [-1, 1]"
            )));
        }
    }
    if let Some(m) = overrides.ambiguity_margin {
        if !m.is_finite() || !(0.0..=2.0).contains(&m) {
            return Err(invalid_request(format!(
                "ambiguity_margin {m} must be finite and in [0, 2]"
            )));
        }
    }
    let resolved = match model_op {
        Some(op) => OperatingPoint {
            accept_threshold: overrides.accept_threshold.unwrap_or(op.accept_threshold),
            ambiguity_margin: overrides.ambiguity_margin.unwrap_or(op.ambiguity_margin),
            min_speech_ms: overrides.min_speech_ms.unwrap_or(op.min_speech_ms),
            overlap_threshold: op.overlap_threshold,
        },
        None => {
            let (Some(accept_threshold), Some(ambiguity_margin)) =
                (overrides.accept_threshold, overrides.ambiguity_margin)
            else {
                return Err(VoiceIdError::new(
                    VoiceIdErrorCode::ModelUncalibrated,
                    "speaker model has no calibrated operating_point; pass both accept_threshold and ambiguity_margin",
                ));
            };
            OperatingPoint {
                accept_threshold,
                ambiguity_margin,
                min_speech_ms: overrides.min_speech_ms.unwrap_or(DEFAULT_MIN_SPEECH_MS),
                overlap_threshold: DEFAULT_OVERLAP_THRESHOLD,
            }
        }
    };
    resolved
        .validate()
        .map_err(|e| invalid_request(format!("{e:#}")))?;
    Ok(resolved)
}

/// Parse and validate an inline `candidates` JSON array against `expected_model_key` and
/// `expected_dim`, enforcing `MAX_CANDIDATES`, `MAX_EMBEDDINGS_PER_CANDIDATE`,
/// `MAX_TOTAL_EMBEDDINGS` and `MAX_LABEL_BYTES`, and L2-normalizing every embedding.
pub fn validate_candidates_json(
    raw: &str,
    expected_model_key: &str,
    expected_dim: usize,
) -> Result<Vec<CandidateProfile>, VoiceIdError> {
    let root: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| invalid_candidates(format!("candidates is not valid JSON: {e}")))?;
    let items = root
        .as_array()
        .ok_or_else(|| invalid_candidates("candidates must be a JSON array"))?;
    if items.len() > MAX_CANDIDATES {
        return Err(invalid_candidates(format!(
            "too many candidates: {} > {MAX_CANDIDATES}",
            items.len()
        )));
    }
    let mut total_embeddings = 0usize;
    let mut seen_ids = std::collections::HashSet::with_capacity(items.len());
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| invalid_candidates(format!("candidate[{idx}] must be an object")))?;
        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_candidates(format!("candidate[{idx}].id must be a string")))?;
        if id.is_empty() {
            return Err(invalid_candidates(format!(
                "candidate[{idx}].id must not be empty"
            )));
        }
        if id.len() > MAX_LABEL_BYTES {
            return Err(invalid_candidates(format!(
                "candidate[{idx}].id exceeds {MAX_LABEL_BYTES} UTF-8 bytes"
            )));
        }
        if !seen_ids.insert(id) {
            return Err(invalid_candidates(format!(
                "duplicate candidate id at index {idx}"
            )));
        }
        let name = match obj.get("name") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => {
                if s.len() > MAX_LABEL_BYTES {
                    return Err(invalid_candidates(format!(
                        "candidate[{idx}].name exceeds {MAX_LABEL_BYTES} UTF-8 bytes"
                    )));
                }
                Some(s.clone())
            }
            Some(_) => {
                return Err(invalid_candidates(format!(
                    "candidate[{idx}].name must be a string or null"
                )));
            }
        };
        let model_key = obj
            .get("model_key")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                invalid_candidates(format!("candidate[{idx}].model_key must be a string"))
            })?;
        if model_key != expected_model_key {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::ModelIncompatible,
                format!(
                    "candidate[{idx}].model_key does not match loaded model {expected_model_key}"
                ),
            ));
        }
        let embeddings_value = obj
            .get("embeddings")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                invalid_candidates(format!("candidate[{idx}].embeddings must be an array"))
            })?;
        if embeddings_value.is_empty() {
            return Err(invalid_candidates(format!(
                "candidate[{idx}].embeddings must not be empty"
            )));
        }
        if embeddings_value.len() > MAX_EMBEDDINGS_PER_CANDIDATE {
            return Err(invalid_candidates(format!(
                "candidate[{idx}] has {} embeddings (max {MAX_EMBEDDINGS_PER_CANDIDATE})",
                embeddings_value.len()
            )));
        }
        total_embeddings += embeddings_value.len();
        if total_embeddings > MAX_TOTAL_EMBEDDINGS {
            return Err(invalid_candidates(format!(
                "too many total embeddings: {total_embeddings} > {MAX_TOTAL_EMBEDDINGS}"
            )));
        }
        let mut embeddings = Vec::with_capacity(embeddings_value.len());
        for (j, value) in embeddings_value.iter().enumerate() {
            let arr = value.as_array().ok_or_else(|| {
                invalid_candidates(format!("candidate[{idx}].embeddings[{j}] must be an array"))
            })?;
            if arr.len() != expected_dim {
                return Err(invalid_candidates(format!(
                    "candidate[{idx}].embeddings[{j}] has dimension {} != expected {expected_dim}",
                    arr.len()
                )));
            }
            let mut vector = Vec::with_capacity(expected_dim);
            for raw_value in arr {
                let x = raw_value.as_f64().ok_or_else(|| {
                    invalid_candidates(format!(
                        "candidate[{idx}].embeddings[{j}] values must be numbers"
                    ))
                })? as f32;
                if !x.is_finite() {
                    return Err(invalid_candidates(format!(
                        "candidate[{idx}].embeddings[{j}] contains non-finite values"
                    )));
                }
                vector.push(x);
            }
            let unit = normalize(&vector).ok_or_else(|| {
                invalid_candidates(format!("candidate[{idx}].embeddings[{j}] has zero norm"))
            })?;
            embeddings.push(unit);
        }
        out.push(CandidateProfile {
            id: id.to_string(),
            name,
            model_key: model_key.to_string(),
            embeddings,
        });
    }
    Ok(out)
}

/// L2-normalized centroid of a candidate's unit sample embeddings.
///
/// `Err` means the candidate is malformed (empty, wrong dimension, non-finite or zero-norm
/// sample); `Ok(None)` means the unit samples cancelled out so the candidate scores `-1.0`.
fn centroid_unit(c: &CandidateProfile, dim: usize) -> Result<Option<Vec<f32>>, VoiceIdError> {
    if c.embeddings.is_empty() {
        return Err(invalid_candidates(
            "candidate must have at least one embedding",
        ));
    }
    if c.embeddings.len() > MAX_EMBEDDINGS_PER_CANDIDATE {
        return Err(invalid_candidates(format!(
            "candidate has too many embeddings (max {MAX_EMBEDDINGS_PER_CANDIDATE})"
        )));
    }
    let mut sum = vec![0.0f64; dim];
    for v in &c.embeddings {
        if v.len() != dim {
            return Err(invalid_candidates(format!(
                "candidate embedding dimension {} != expected {dim}",
                v.len()
            )));
        }
        if !v.iter().all(|x| x.is_finite()) {
            return Err(invalid_candidates(
                "candidate embedding contains non-finite values",
            ));
        }
        let unit =
            normalize(v).ok_or_else(|| invalid_candidates("candidate embedding has zero norm"))?;
        for (acc, x) in sum.iter_mut().zip(&unit) {
            *acc += *x as f64;
        }
    }
    let norm = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm < MIN_VECTOR_NORM {
        return Ok(None);
    }
    Ok(Some(sum.iter().map(|x| (x / norm) as f32).collect()))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    (dot as f32).clamp(-1.0, 1.0)
}

fn sort_scores(scores: &mut [(usize, f32)]) {
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

/// Stateless open-set matcher over caller-supplied candidate profiles.
pub struct SpeakerRecognizer;

impl SpeakerRecognizer {
    /// Cosine score of every candidate against `emb`, sorted descending with ties by index.
    ///
    /// Invalid candidate profiles score `-1.0` here; [`Self::match_embedding`] rejects them.
    pub fn score_embedding(emb: &[f32], candidates: &[CandidateProfile]) -> Vec<(usize, f32)> {
        let mut scores: Vec<(usize, f32)> = candidates
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let score = match centroid_unit(c, emb.len()) {
                    Ok(Some(centroid)) => cosine(emb, &centroid),
                    _ => -1.0,
                };
                (idx, score)
            })
            .collect();
        sort_scores(&mut scores);
        scores
    }

    /// Match `emb` against `candidates` under `op` (`accept_threshold` + `ambiguity_margin`).
    pub fn match_embedding(
        emb: &SpeakerEmbedding,
        candidates: &[CandidateProfile],
        op: &OperatingPoint,
    ) -> Result<RecognitionResult, VoiceIdError> {
        if emb.vector.is_empty() || emb.vector.len() != emb.dimension {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "embedding vector is empty or does not match its dimension",
            ));
        }
        if !emb.vector.iter().all(|x| x.is_finite()) {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "embedding vector contains non-finite values",
            ));
        }
        if normalize(&emb.vector).is_none() {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "embedding vector has zero norm",
            ));
        }
        if emb.speech_ms < op.min_speech_ms {
            return Ok(RecognitionResult {
                outcome: RecognitionOutcome::InsufficientAudio,
                voiceprint_id: None,
                name: None,
                speech_ms: emb.speech_ms,
            });
        }
        if candidates.is_empty() {
            return Ok(RecognitionResult {
                outcome: RecognitionOutcome::Unavailable,
                voiceprint_id: None,
                name: None,
                speech_ms: emb.speech_ms,
            });
        }
        let mut scores = Vec::with_capacity(candidates.len());
        for (idx, c) in candidates.iter().enumerate() {
            if c.model_key != emb.model_key {
                return Err(VoiceIdError::new(
                    VoiceIdErrorCode::ModelIncompatible,
                    "candidate model_key does not match the embedding model_key",
                ));
            }
            let score = match centroid_unit(c, emb.vector.len())? {
                Some(centroid) => cosine(&emb.vector, &centroid),
                None => -1.0,
            };
            scores.push((idx, score));
        }
        sort_scores(&mut scores);
        let (top_idx, top_score) = scores[0];
        let (outcome, voiceprint_id, name) = if top_score < op.accept_threshold {
            (RecognitionOutcome::Unknown, None, None)
        } else if scores.len() > 1 && top_score - scores[1].1 < op.ambiguity_margin {
            (RecognitionOutcome::Ambiguous, None, None)
        } else {
            let c = &candidates[top_idx];
            (
                RecognitionOutcome::Matched,
                Some(c.id.clone()),
                c.name.clone(),
            )
        };
        Ok(RecognitionResult {
            outcome,
            voiceprint_id,
            name,
            speech_ms: emb.speech_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice_id::SpeakerEmbedding;

    const KEY: &str = "ecapa_tdnn_speaker:v1:2:0123456789abcdef";

    fn candidate(id: &str, name: Option<&str>, embeddings: Vec<Vec<f32>>) -> CandidateProfile {
        CandidateProfile {
            id: id.to_string(),
            name: name.map(str::to_string),
            model_key: KEY.to_string(),
            embeddings,
        }
    }

    fn op() -> OperatingPoint {
        OperatingPoint {
            accept_threshold: 0.6,
            ambiguity_margin: 0.1,
            min_speech_ms: 500,
            overlap_threshold: 0.3,
        }
    }

    fn embedding(vector: Vec<f32>, speech_ms: u32) -> SpeakerEmbedding {
        SpeakerEmbedding {
            model_key: KEY.to_string(),
            dimension: vector.len(),
            vector,
            duration_ms: 2_000,
            speech_ms,
        }
    }

    fn raw_candidate(id: &str, key: &str, embeddings: &[&[f32]]) -> serde_json::Value {
        serde_json::json!({
            "id": id,
            "model_key": key,
            "embeddings": embeddings,
        })
    }

    fn array_json(item: serde_json::Value) -> String {
        serde_json::Value::Array(vec![item]).to_string()
    }

    fn code_of(raw: &str, key: &str, dim: usize) -> VoiceIdErrorCode {
        validate_candidates_json(raw, key, dim).unwrap_err().code
    }

    #[test]
    fn validate_candidates_accepts_valid_and_normalizes() {
        let raw = serde_json::json!([
            { "id": "a", "name": "Alice", "model_key": KEY, "embeddings": [[3.0, 4.0], [0.0, 5.0]] },
            { "id": "b", "model_key": KEY, "embeddings": [[1.0, 0.0]] },
        ])
        .to_string();
        let cands = validate_candidates_json(&raw, KEY, 2).unwrap();
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].id, "a");
        assert_eq!(cands[0].name.as_deref(), Some("Alice"));
        assert_eq!(cands[0].model_key, KEY);
        assert_eq!(cands[1].name, None);
        assert_eq!(cands[0].embeddings.len(), 2);
        for v in &cands[0].embeddings {
            let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "norm = {norm}");
        }
        assert!((cands[0].embeddings[0][0] - 0.6).abs() < 1e-6);
        assert!((cands[0].embeddings[0][1] - 0.8).abs() < 1e-6);
        assert!((cands[0].embeddings[1][0]).abs() < 1e-6);
        assert!((cands[0].embeddings[1][1] - 1.0).abs() < 1e-6);

        // Redacted Debug hides floats and candidate names.
        let dbg = format!("{cands:?}");
        assert!(dbg.contains("redacted"), "{dbg}");
        assert!(!dbg.contains("0.6"), "{dbg}");
        assert!(!dbg.contains("0.8"), "{dbg}");
        assert!(!dbg.contains("Alice"), "{dbg}");

        // Candidate a centroid is mean(unit([0.6, 0.8]), unit([0, 1])) re-normalized:
        // [0.31622777, 0.9486833], so its cosine with [1, 0] is 0.31622777.
        let query: [f32; 2] = [1.0, 0.0];
        let scores = SpeakerRecognizer::score_embedding(&query, &cands);
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].0, 1);
        assert!((scores[0].1 - 1.0).abs() < 1e-6, "score = {}", scores[0].1);
        assert_eq!(scores[1].0, 0);
        assert!(
            (scores[1].1 - 0.316_227_77).abs() < 1e-5,
            "score = {}",
            scores[1].1
        );

        // CandidateSource is implemented for candidate slices.
        let source: &[CandidateProfile] = &cands;
        assert_eq!(source.candidates(KEY).unwrap(), cands);
        assert_eq!(
            source.candidates("other").unwrap_err().code,
            VoiceIdErrorCode::ModelIncompatible
        );
    }

    #[test]
    fn validate_candidates_rejects_bounds_and_bad_vectors() {
        let one: [f32; 2] = [1.0, 0.0];

        // > MAX_CANDIDATES candidates.
        let too_many: Vec<serde_json::Value> = (0..=MAX_CANDIDATES)
            .map(|i| raw_candidate(&format!("id-{i}"), KEY, &[&one]))
            .collect();
        let raw = serde_json::Value::Array(too_many).to_string();
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);

        // > MAX_EMBEDDINGS_PER_CANDIDATE embeddings on one candidate.
        let many = vec![&one[..]; MAX_EMBEDDINGS_PER_CANDIDATE + 1];
        let raw = array_json(raw_candidate("a", KEY, &many));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);

        // > MAX_TOTAL_EMBEDDINGS total embeddings (300 x 16 = 4800).
        let sixteen = vec![&one[..]; MAX_EMBEDDINGS_PER_CANDIDATE];
        let total: Vec<serde_json::Value> = (0..300)
            .map(|i| raw_candidate(&format!("id-{i}"), KEY, &sixteen))
            .collect();
        let raw = serde_json::Value::Array(total).to_string();
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);

        // Duplicate id.
        let raw = serde_json::Value::Array(vec![
            raw_candidate("dup", KEY, &[&one]),
            raw_candidate("dup", KEY, &[&one]),
        ])
        .to_string();
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);

        // Empty id, overlong id, overlong name.
        let raw = array_json(raw_candidate("", KEY, &[&one]));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let raw = array_json(raw_candidate(
            &"i".repeat(MAX_LABEL_BYTES + 1),
            KEY,
            &[&one],
        ));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let raw = array_json(serde_json::json!({
            "id": "a",
            "name": "n".repeat(MAX_LABEL_BYTES + 1),
            "model_key": KEY,
            "embeddings": [one],
        }));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let ok = array_json(serde_json::json!({
            "id": "a",
            "name": "n".repeat(MAX_LABEL_BYTES),
            "model_key": KEY,
            "embeddings": [one],
        }));
        assert!(validate_candidates_json(&ok, KEY, 2).is_ok());

        // Empty embeddings, wrong dimension, non-finite, zero norm.
        let raw = array_json(raw_candidate("a", KEY, &[]));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let raw = array_json(raw_candidate("a", KEY, &[&[1.0, 0.0, 0.0][..]]));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let raw = array_json(serde_json::json!({
            "id": "a",
            "model_key": KEY,
            "embeddings": [[1e40, 0.0]],
        }));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);
        let raw = array_json(raw_candidate("a", KEY, &[&[0.0, 0.0][..]]));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::InvalidCandidates);

        // Mismatched model_key, malformed JSON and non-array payloads.
        let raw = array_json(raw_candidate(
            "a",
            "ecapa_tdnn_speaker:v1:2:ffffffffffffffff",
            &[&one],
        ));
        assert_eq!(code_of(&raw, KEY, 2), VoiceIdErrorCode::ModelIncompatible);
        assert_eq!(
            code_of("not json", KEY, 2),
            VoiceIdErrorCode::InvalidCandidates
        );
        assert_eq!(
            code_of(r#"{"id":"a"}"#, KEY, 2),
            VoiceIdErrorCode::InvalidCandidates
        );
    }

    #[test]
    fn resolve_operating_point_fails_closed_when_uncalibrated_or_partial_override() {
        let empty = MatchOverrides::default();
        assert_eq!(
            resolve_operating_point(None, &empty).unwrap_err().code,
            VoiceIdErrorCode::ModelUncalibrated
        );
        let only_accept = MatchOverrides {
            accept_threshold: Some(0.5),
            ..Default::default()
        };
        assert_eq!(
            resolve_operating_point(None, &only_accept)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::ModelUncalibrated
        );
        let only_margin = MatchOverrides {
            ambiguity_margin: Some(0.1),
            ..Default::default()
        };
        assert_eq!(
            resolve_operating_point(None, &only_margin)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::ModelUncalibrated
        );

        let both = MatchOverrides {
            accept_threshold: Some(0.5),
            ambiguity_margin: Some(0.1),
            min_speech_ms: None,
        };
        assert_eq!(
            resolve_operating_point(None, &both).unwrap(),
            OperatingPoint {
                accept_threshold: 0.5,
                ambiguity_margin: 0.1,
                min_speech_ms: 1_500,
                overlap_threshold: 0.3,
            }
        );

        let base = op();
        assert_eq!(resolve_operating_point(Some(&base), &empty).unwrap(), base);
        let overridden = MatchOverrides {
            accept_threshold: Some(0.7),
            ambiguity_margin: None,
            min_speech_ms: Some(800),
        };
        assert_eq!(
            resolve_operating_point(Some(&base), &overridden).unwrap(),
            OperatingPoint {
                accept_threshold: 0.7,
                ambiguity_margin: 0.1,
                min_speech_ms: 800,
                overlap_threshold: 0.3,
            }
        );

        for (overrides, model_op) in [
            (
                MatchOverrides {
                    accept_threshold: Some(1.5),
                    ..Default::default()
                },
                Some(&base),
            ),
            (
                MatchOverrides {
                    accept_threshold: Some(1.5),
                    ambiguity_margin: Some(0.1),
                    min_speech_ms: None,
                },
                None,
            ),
            (
                MatchOverrides {
                    ambiguity_margin: Some(-0.1),
                    ..Default::default()
                },
                Some(&base),
            ),
        ] {
            assert_eq!(
                resolve_operating_point(model_op, &overrides)
                    .unwrap_err()
                    .code,
                VoiceIdErrorCode::InvalidRequest
            );
        }
    }

    #[test]
    fn match_embedding_all_five_outcomes() {
        let op = op();
        let cands = vec![
            candidate("a", Some("Alice"), vec![vec![1.0, 0.0]]),
            candidate("b", Some("Bob"), vec![vec![0.0, 1.0]]),
        ];

        // speech_ms < min_speech_ms -> InsufficientAudio.
        let short = embedding(vec![1.0, 0.0], op.min_speech_ms - 1);
        assert_eq!(
            SpeakerRecognizer::match_embedding(&short, &cands, &op).unwrap(),
            RecognitionResult {
                outcome: RecognitionOutcome::InsufficientAudio,
                voiceprint_id: None,
                name: None,
                speech_ms: op.min_speech_ms - 1,
            }
        );

        // Empty candidates -> Unavailable.
        let long = embedding(vec![1.0, 0.0], 1_000);
        let r = SpeakerRecognizer::match_embedding(&long, &[], &op).unwrap();
        assert_eq!(
            r,
            RecognitionResult {
                outcome: RecognitionOutcome::Unavailable,
                voiceprint_id: None,
                name: None,
                speech_ms: 1_000,
            }
        );

        // Single strong candidate -> Matched.
        assert_eq!(
            SpeakerRecognizer::match_embedding(&long, &cands, &op).unwrap(),
            RecognitionResult {
                outcome: RecognitionOutcome::Matched,
                voiceprint_id: Some("a".to_string()),
                name: Some("Alice".to_string()),
                speech_ms: 1_000,
            }
        );

        // Two close candidates (cos 1.0 vs 0.95, margin 0.05 < 0.1) -> Ambiguous.
        let close = vec![
            candidate("a", Some("Alice"), vec![vec![1.0, 0.0]]),
            candidate("b", Some("Bob"), vec![vec![0.95, 0.312_249_9]]),
        ];
        assert_eq!(
            SpeakerRecognizer::match_embedding(&long, &close, &op).unwrap(),
            RecognitionResult {
                outcome: RecognitionOutcome::Ambiguous,
                voiceprint_id: None,
                name: None,
                speech_ms: 1_000,
            }
        );

        // Low top similarity -> Unknown.
        let low = embedding(vec![0.0, 1.0], 1_000);
        let r = SpeakerRecognizer::match_embedding(&low, &close, &op).unwrap();
        assert_eq!(r.outcome, RecognitionOutcome::Unknown);
        assert_eq!((r.voiceprint_id, r.name), (None, None));

        assert_eq!(RecognitionOutcome::Matched.as_str(), "matched");
        assert_eq!(RecognitionOutcome::Unknown.as_str(), "unknown");
        assert_eq!(RecognitionOutcome::Ambiguous.as_str(), "ambiguous");
        assert_eq!(
            RecognitionOutcome::InsufficientAudio.as_str(),
            "insufficient_audio"
        );
        assert_eq!(RecognitionOutcome::Unavailable.as_str(), "unavailable");
    }

    #[test]
    fn match_embedding_rejects_invalid_query_vectors() {
        let op = op();
        let cands = vec![candidate("a", Some("Alice"), vec![vec![1.0, 0.0]])];
        // A NaN query sorts first under total_cmp; it must fail closed, never match.
        let mut wrong_dim = embedding(vec![1.0, 0.0], 1_000);
        wrong_dim.dimension = 3;
        for bad in [
            embedding(vec![f32::NAN, 0.0], 1_000),
            embedding(vec![f32::INFINITY, 0.0], 1_000),
            embedding(vec![0.0, 0.0], 1_000),
            embedding(vec![], 1_000),
            wrong_dim,
            embedding(vec![f32::NAN, 0.0], 1),
        ] {
            assert_eq!(
                SpeakerRecognizer::match_embedding(&bad, &cands, &op)
                    .unwrap_err()
                    .code,
                VoiceIdErrorCode::InvalidAudio
            );
        }
    }

    #[test]
    fn recognition_result_debug_redacts_name() {
        let op = op();
        let cands = vec![candidate("a", Some("Alice"), vec![vec![1.0, 0.0]])];
        let result = SpeakerRecognizer::match_embedding(
            &embedding(vec![1.0, 0.0], 1_000),
            &cands,
            &op,
        )
        .unwrap();
        assert_eq!(result.name.as_deref(), Some("Alice"));
        let dbg = format!("{result:?}");
        assert!(dbg.contains("RecognitionResult"), "{dbg}");
        assert!(dbg.contains("outcome: Matched"), "{dbg}");
        assert!(dbg.contains("name: Some(\"<redacted>\")"), "{dbg}");
        assert!(!dbg.contains("Alice"), "{dbg}");
    }

    #[test]
    fn match_embedding_rejects_bad_candidates_and_score_handles_cancellation() {
        let op = op();
        let emb = embedding(vec![1.0, 0.0], 1_000);

        let mut incompatible = candidate("a", None, vec![vec![1.0, 0.0]]);
        incompatible.model_key = "ecapa_tdnn_speaker:v1:2:ffffffffffffffff".to_string();
        assert_eq!(
            SpeakerRecognizer::match_embedding(&emb, &[incompatible], &op)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::ModelIncompatible
        );

        let zero = candidate("a", None, vec![vec![0.0, 0.0]]);
        assert_eq!(
            SpeakerRecognizer::match_embedding(&emb, &[zero], &op)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::InvalidCandidates
        );

        let wrong_dim = candidate("a", None, vec![vec![1.0, 0.0, 0.0]]);
        assert_eq!(
            SpeakerRecognizer::match_embedding(&emb, &[wrong_dim], &op)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::InvalidCandidates
        );

        let empty = candidate("a", None, vec![]);
        assert_eq!(
            SpeakerRecognizer::match_embedding(&emb, &[empty], &op)
                .unwrap_err()
                .code,
            VoiceIdErrorCode::InvalidCandidates
        );

        let query: [f32; 2] = [1.0, 0.0];
        let cancelled = candidate("x", None, vec![vec![1.0, 0.0], vec![-1.0, 0.0]]);
        assert_eq!(
            SpeakerRecognizer::score_embedding(&query, &[cancelled]),
            vec![(0, -1.0)]
        );

        let good = candidate("a", None, vec![vec![1.0, 0.0]]);
        let zero = candidate("b", None, vec![vec![0.0, 0.0]]);
        assert_eq!(
            SpeakerRecognizer::score_embedding(&query, &[zero, good]),
            vec![(1, 1.0), (0, -1.0)]
        );
    }
}
