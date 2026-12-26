//! Clean non-overlapping diarized speaker spans and stateless Voice ID attribution.

use crate::diar::{DiarResult, speaker_letter};
use crate::voice_id::{
    CandidateProfile, MIN_EMBED_SPEECH_MS, OperatingPoint, RecognitionOutcome, SpeakerEmbedding,
    SpeakerEmbeddingEngine, SpeakerRecognizer, VoiceIdError, VoiceIdErrorCode,
};

/// Active-frame probability threshold for a diarizer speaker slot.
const FRAME_PROB_THRESHOLD: f32 = 0.5;
/// Default `overlap_threshold` used when no calibrated operating point is supplied.
const DEFAULT_OVERLAP_THRESHOLD: f32 = 0.3;
/// Maximum clean speech per diarized speaker fed to ECAPA-TDNN (25 s).
const MAX_SPEAKER_CLEAN_MS: u32 = 25_000;
/// ECAPA-TDNN frontend sample rate.
const SAMPLE_RATE: f64 = 16_000.0;

/// Status of one diarized speaker's clean embedding extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingStatus {
    Ok,
    InsufficientAudio,
}

impl EmbeddingStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::InsufficientAudio => "insufficient_audio",
        }
    }
}

/// Open-set recognition result for one diarized speaker (`A`, `B`, ...).
#[derive(Clone, PartialEq)]
pub struct SpeakerIdentity {
    pub speaker: String,
    pub status: RecognitionOutcome,
    pub voiceprint_id: Option<String>,
    pub name: Option<String>,
}

impl std::fmt::Debug for SpeakerIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeakerIdentity")
            .field("speaker", &self.speaker)
            .field("status", &self.status)
            .field("voiceprint_id", &self.voiceprint_id)
            .field("name", &self.name.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Clean embedding for one diarized speaker (`return_speaker_embeddings=true`).
#[derive(Clone, PartialEq)]
pub struct SpeakerEmbeddingResult {
    pub speaker: String,
    pub status: EmbeddingStatus,
    pub model_key: String,
    pub dimension: usize,
    pub embedding: Option<Vec<f32>>,
    pub speech_ms: u32,
}

impl std::fmt::Debug for SpeakerEmbeddingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeakerEmbeddingResult")
            .field("speaker", &self.speaker)
            .field("status", &self.status)
            .field("model_key", &self.model_key)
            .field("dimension", &self.dimension)
            .field(
                "embedding",
                &self
                    .embedding
                    .as_ref()
                    .map(|v| format!("<redacted {} floats>", v.len())),
            )
            .field("speech_ms", &self.speech_ms)
            .finish()
    }
}

/// Optional Voice ID outputs for one diarized response plus attribution wall time.
#[derive(Debug, Clone, PartialEq)]
pub struct DiarAttribution {
    pub identities: Option<Vec<SpeakerIdentity>>,
    pub embeddings: Option<Vec<SpeakerEmbeddingResult>>,
    pub voice_id_ms: f64,
}

/// Contiguous run of clean (active and non-overlapped) frames for one diarizer slot.
struct CleanRun {
    start: usize,
    end: usize,
    mean_prob: f32,
}

fn clean_runs(probs: &[[f32; 8]], slot: usize, overlap_threshold: f32) -> Vec<CleanRun> {
    let is_clean = |p: &[f32; 8]| {
        p[slot] > FRAME_PROB_THRESHOLD
            && p.iter()
                .enumerate()
                .all(|(other, &v)| other == slot || v <= overlap_threshold)
    };
    let mut runs = Vec::new();
    let mut current: Option<(usize, f32)> = None;
    for (t, p) in probs.iter().enumerate() {
        match (is_clean(p), current) {
            (true, Some((start, sum))) => current = Some((start, sum + p[slot])),
            (true, None) => current = Some((t, p[slot])),
            (false, Some((start, sum))) => {
                runs.push(CleanRun {
                    start,
                    end: t,
                    mean_prob: sum / (t - start) as f32,
                });
                current = None;
            }
            (false, None) => {}
        }
    }
    if let Some((start, sum)) = current {
        runs.push(CleanRun {
            start,
            end: probs.len(),
            mean_prob: sum / (probs.len() - start) as f32,
        });
    }
    runs
}

fn ms_from_samples(samples: usize) -> u32 {
    (samples as f64 * 1000.0 / SAMPLE_RATE).round() as u32
}

/// Clean 16 kHz PCM for `slot`: the highest-confidence runs up to `MAX_SPEAKER_CLEAN_MS`,
/// concatenated in chronological order.
fn clean_span_pcm(
    pcm_16k: &[f32],
    diar: &DiarResult,
    slot: usize,
    overlap_threshold: f32,
) -> Vec<f32> {
    let frame_ms = diar.frame_s * 1000.0;
    if frame_ms <= 0.0 {
        return Vec::new();
    }
    let samples_per_frame = (diar.frame_s * SAMPLE_RATE).round().max(1.0) as usize;
    let max_frames = ((MAX_SPEAKER_CLEAN_MS as f64) / frame_ms).floor().max(1.0) as usize;
    let mut runs = clean_runs(&diar.probs, slot, overlap_threshold);
    // Highest mean probability first; `sort_by` is stable, so ties keep the earliest frame.
    runs.sort_by(|a, b| b.mean_prob.total_cmp(&a.mean_prob));
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    let mut remaining = max_frames;
    for run in &runs {
        if remaining == 0 {
            break;
        }
        let take = (run.end - run.start).min(remaining);
        chosen.push((run.start, run.start + take));
        remaining -= take;
    }
    chosen.sort_unstable();
    let mut pcm = Vec::new();
    for (start, end) in chosen {
        let lo = (start * samples_per_frame).min(pcm_16k.len());
        let hi = (end * samples_per_frame).min(pcm_16k.len());
        if hi > lo {
            pcm.extend_from_slice(&pcm_16k[lo..hi]);
        }
    }
    pcm
}

/// Recording-level uniqueness: when two diarized speakers claim the same candidate, keep the best
/// only when it beats the runner-up by `ambiguity_margin`; otherwise mark every claimant
/// `Ambiguous`.
fn resolve_duplicate_claims(
    matched: &[(usize, String, Vec<f32>)],
    candidates: &[CandidateProfile],
    identities: &mut [SpeakerIdentity],
    ambiguity_margin: f32,
) {
    let mut claimed: Vec<&str> = matched.iter().map(|(_, id, _)| id.as_str()).collect();
    claimed.sort_unstable();
    claimed.dedup();
    for id in claimed {
        let claimants: Vec<(usize, &[f32])> = matched
            .iter()
            .filter(|(_, claimed_id, _)| claimed_id == id)
            .map(|(index, _, vector)| (*index, vector.as_slice()))
            .collect();
        if claimants.len() < 2 {
            continue;
        }
        let Some(candidate_index) = candidates.iter().position(|c| c.id == id) else {
            continue;
        };
        let mut scores: Vec<(usize, f32)> = claimants
            .into_iter()
            .map(|(index, vector)| {
                let score = SpeakerRecognizer::score_embedding(vector, candidates)
                    .into_iter()
                    .find(|(i, _)| *i == candidate_index)
                    .map_or(-1.0, |(_, score)| score);
                (index, score)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let keep_best = scores[0].1 - scores[1].1 >= ambiguity_margin;
        for (rank, (index, _)) in scores.iter().enumerate() {
            if rank == 0 && keep_best {
                continue;
            }
            identities[*index].status = RecognitionOutcome::Ambiguous;
            identities[*index].voiceprint_id = None;
            identities[*index].name = None;
        }
    }
}

/// Attribute every final diarized speaker from its clean, non-overlapped frames.
pub fn attribute_diarized_speakers(
    pcm_16k: &[f32],
    diar: &DiarResult,
    engine: &SpeakerEmbeddingEngine,
    candidates: Option<&[CandidateProfile]>,
    op: Option<&OperatingPoint>,
    return_embeddings: bool,
) -> Result<DiarAttribution, VoiceIdError> {
    if candidates.is_some() && op.is_none() {
        return Err(VoiceIdError::new(
            VoiceIdErrorCode::ModelUncalibrated,
            "speaker matching requires a calibrated operating point",
        ));
    }
    // Non-opted-in requests pay zero Voice ID compute.
    if candidates.is_none() && !return_embeddings {
        return Ok(DiarAttribution {
            identities: None,
            embeddings: None,
            voice_id_ms: 0.0,
        });
    }
    let started = std::time::Instant::now();
    let overlap_threshold = op.map_or(DEFAULT_OVERLAP_THRESHOLD, |o| o.overlap_threshold);
    let min_speech_ms = op.map_or(MIN_EMBED_SPEECH_MS, |o| o.min_speech_ms);
    let info = engine.info();
    let mut identities = Vec::new();
    let mut embeddings = Vec::new();
    // (identity index, candidate id, speaker vector) for matched speakers.
    let mut matched: Vec<(usize, String, Vec<f32>)> = Vec::new();

    for speaker in 0..diar.n_speakers {
        let letter = speaker_letter(speaker);
        let slot = diar
            .slot_speaker
            .iter()
            .position(|&mapped| mapped == Some(speaker));
        let clean_pcm = slot
            .map(|slot| clean_span_pcm(pcm_16k, diar, slot, overlap_threshold))
            .unwrap_or_default();
        let speech_ms = ms_from_samples(clean_pcm.len());

        if clean_pcm.is_empty() || speech_ms < min_speech_ms {
            if candidates.is_some() {
                identities.push(SpeakerIdentity {
                    speaker: letter.clone(),
                    status: RecognitionOutcome::InsufficientAudio,
                    voiceprint_id: None,
                    name: None,
                });
            }
            if return_embeddings {
                embeddings.push(SpeakerEmbeddingResult {
                    speaker: letter,
                    status: EmbeddingStatus::InsufficientAudio,
                    model_key: info.model_key.clone(),
                    dimension: info.dimension,
                    embedding: None,
                    speech_ms,
                });
            }
            continue;
        }

        let emb = SpeakerEmbedding {
            model_key: info.model_key.clone(),
            dimension: info.dimension,
            vector: engine.embed_16k_raw(&clean_pcm)?,
            duration_ms: speech_ms,
            speech_ms,
        };
        if let (Some(candidates), Some(op)) = (candidates, op) {
            let result = SpeakerRecognizer::match_embedding(&emb, candidates, op)?;
            if let (RecognitionOutcome::Matched, Some(id)) = (result.outcome, &result.voiceprint_id)
            {
                matched.push((identities.len(), id.clone(), emb.vector.clone()));
            }
            identities.push(SpeakerIdentity {
                speaker: letter.clone(),
                status: result.outcome,
                voiceprint_id: result.voiceprint_id,
                name: result.name,
            });
        }
        if return_embeddings {
            embeddings.push(SpeakerEmbeddingResult {
                speaker: letter,
                status: EmbeddingStatus::Ok,
                model_key: emb.model_key,
                dimension: emb.dimension,
                embedding: Some(emb.vector),
                speech_ms: emb.speech_ms,
            });
        }
    }

    if let (Some(candidates), Some(op)) = (candidates, op) {
        resolve_duplicate_claims(&matched, candidates, &mut identities, op.ambiguity_margin);
    }
    Ok(DiarAttribution {
        identities: candidates.map(|_| identities),
        embeddings: return_embeddings.then_some(embeddings),
        voice_id_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diar::DiarTiming;
    use model::speaker_embedding::write_tiny_ecapa_dir;
    use std::f32::consts::PI;

    /// 10 ms frame at 16 kHz.
    const FRAME: usize = 160;

    fn tone(samples: usize, sample_rate: u32, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / sample_rate as f32).sin() * amp)
            .collect()
    }

    fn engine() -> (tempfile::TempDir, SpeakerEmbeddingEngine) {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        (dir, engine)
    }

    fn diar_from(probs: Vec<[f32; 8]>, n_speakers: usize) -> DiarResult {
        let mut slot_speaker = [None; 8];
        for s in 0..n_speakers {
            slot_speaker[s] = Some(s);
        }
        DiarResult {
            frame_s: 0.01,
            probs,
            slot_speaker,
            segments: Vec::new(),
            n_speakers,
            timing: DiarTiming::default(),
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
    }

    fn two_speaker_diar(clean_frames: usize) -> (Vec<f32>, DiarResult) {
        let pcm_a = tone(clean_frames * FRAME, 16_000, 220.0, 0.3);
        let pcm_b = tone(clean_frames * FRAME, 16_000, 900.0, 0.3);
        let mut probs = Vec::new();
        for _ in 0..clean_frames {
            let mut p = [0.0f32; 8];
            p[0] = 0.9;
            probs.push(p);
        }
        for _ in 0..clean_frames {
            let mut p = [0.0f32; 8];
            p[1] = 0.9;
            probs.push(p);
        }
        let mut pcm = pcm_a.clone();
        pcm.extend_from_slice(&pcm_b);
        (pcm, diar_from(probs, 2))
    }

    #[test]
    fn clean_span_extraction_excludes_overlaps_and_caps_at_25s() {
        let (_tmp, engine) = engine();
        // A clean 0-35 s, B clean 35-38 s, C 38-42 s only while A is also above 0.5.
        let mut probs = Vec::new();
        for _ in 0..3_500 {
            let mut p = [0.0f32; 8];
            p[0] = 0.9;
            probs.push(p);
        }
        for _ in 0..300 {
            let mut p = [0.0f32; 8];
            p[1] = 0.9;
            probs.push(p);
        }
        for _ in 0..400 {
            let mut p = [0.0f32; 8];
            p[0] = 0.9;
            p[2] = 0.9;
            probs.push(p);
        }
        let pcm = tone(probs.len() * FRAME, 16_000, 220.0, 0.3);
        let d = diar_from(probs, 3);
        let attr = attribute_diarized_speakers(&pcm, &d, &engine, None, None, true).unwrap();
        assert!(attr.identities.is_none());
        let embs = attr.embeddings.expect("embeddings requested");
        assert_eq!(embs.len(), 3);

        assert_eq!(
            (embs[0].speaker.as_str(), embs[0].status),
            ("A", EmbeddingStatus::Ok)
        );
        assert_eq!(embs[0].speech_ms, 25_000, "clean span is capped at 25 s");
        assert_eq!(embs[0].dimension, 16);
        assert_eq!(embs[0].model_key, engine.info().model_key);
        let vector = embs[0].embedding.as_ref().unwrap();
        assert_eq!(vector.len(), 16);
        assert!(vector.iter().all(|v| v.is_finite()));
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");

        assert_eq!(
            (embs[1].speaker.as_str(), embs[1].status),
            ("B", EmbeddingStatus::Ok)
        );
        assert_eq!(embs[1].speech_ms, 3_000);
        assert!(embs[1].embedding.is_some());

        // C only speaks while A is also > 0.5, so every frame is overlapped.
        assert_eq!(
            (embs[2].speaker.as_str(), embs[2].status),
            ("C", EmbeddingStatus::InsufficientAudio)
        );
        assert_eq!(embs[2].speech_ms, 0);
        assert!(embs[2].embedding.is_none());
        assert!(attr.voice_id_ms >= 0.0);

        // Debug redacts raw embedding floats.
        let dbg = format!("{:?}", embs[0]);
        assert!(dbg.contains("redacted 16 floats"), "{dbg}");
        assert!(!dbg.contains("[0."), "{dbg}");
    }

    #[test]
    fn recording_level_uniqueness_resolves_duplicate_profile_claims() {
        let (_tmp, engine) = engine();
        let (pcm, d) = two_speaker_diar(200); // 2 s per speaker
        let emb_a = engine.embed_16k_raw(&pcm[..200 * FRAME]).unwrap();
        let emb_b = engine.embed_16k_raw(&pcm[200 * FRAME..]).unwrap();
        let c = cosine(&emb_a, &emb_b);
        let key = engine.info().model_key.clone();

        // Clear winner: A is p1's centroid, B trails by more than the margin.
        let p1 = CandidateProfile {
            id: "p1".into(),
            name: Some("Alex".into()),
            model_key: key.clone(),
            embeddings: vec![emb_a.clone()],
        };
        let op = OperatingPoint {
            accept_threshold: -1.0,
            ambiguity_margin: 0.05,
            min_speech_ms: 500,
            overlap_threshold: 0.3,
        };
        assert!(
            1.0 - c >= op.ambiguity_margin,
            "setup: B must trail A by the margin, cos = {c}"
        );
        let attr =
            attribute_diarized_speakers(&pcm, &d, &engine, Some(&[p1]), Some(&op), false).unwrap();
        assert!(attr.embeddings.is_none());
        let ids = attr.identities.expect("identities requested");
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0].speaker, "A");
        assert_eq!(ids[0].status, RecognitionOutcome::Matched);
        assert_eq!(ids[0].voiceprint_id.as_deref(), Some("p1"));
        assert_eq!(ids[0].name.as_deref(), Some("Alex"));
        assert_eq!(ids[1].speaker, "B");
        assert_eq!(ids[1].status, RecognitionOutcome::Ambiguous);
        assert_eq!(
            (ids[1].voiceprint_id.as_deref(), ids[1].name.as_deref()),
            (None, None)
        );

        // Both equidistant from p1: neither may keep the claim.
        let mut mid: Vec<f32> = emb_a.iter().zip(&emb_b).map(|(a, b)| a + b).collect();
        let norm = mid.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in &mut mid {
            *v /= norm;
        }
        let tied = CandidateProfile {
            id: "p1".into(),
            name: Some("Alex".into()),
            model_key: key,
            embeddings: vec![mid],
        };
        let attr = attribute_diarized_speakers(&pcm, &d, &engine, Some(&[tied]), Some(&op), false)
            .unwrap();
        let ids = attr.identities.expect("identities requested");
        assert_eq!(ids.len(), 2);
        for id in &ids {
            assert_eq!(id.status, RecognitionOutcome::Ambiguous, "{id:?}");
            assert_eq!(
                (id.voiceprint_id.as_deref(), id.name.as_deref()),
                (None, None)
            );
        }
    }

    #[test]
    fn empty_clean_span_with_zero_min_speech_is_insufficient_audio() {
        let (_tmp, engine) = engine();
        // Both speakers are always overlapped, so neither has a clean frame.
        let probs = vec![[0.9f32, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 100];
        let pcm = tone(100 * FRAME, 16_000, 220.0, 0.3);
        let d = diar_from(probs, 2);
        let op = OperatingPoint {
            accept_threshold: 0.5,
            ambiguity_margin: 0.1,
            min_speech_ms: 0,
            overlap_threshold: 0.3,
        };
        let attr = attribute_diarized_speakers(&pcm, &d, &engine, Some(&[]), Some(&op), true)
            .expect("empty clean spans must be per-speaker InsufficientAudio, not an error");
        let ids = attr.identities.expect("identities requested");
        assert_eq!(ids.len(), 2);
        for id in &ids {
            assert_eq!(id.status, RecognitionOutcome::InsufficientAudio, "{id:?}");
        }
        let embs = attr.embeddings.expect("embeddings requested");
        assert_eq!(embs.len(), 2);
        for emb in &embs {
            assert_eq!(emb.status, EmbeddingStatus::InsufficientAudio);
            assert_eq!(emb.speech_ms, 0);
            assert!(emb.embedding.is_none());
        }
    }

    #[test]
    fn attribute_supports_embeddings_only_identities_only_and_both() {
        let (_tmp, engine) = engine();
        let (pcm, d) = two_speaker_diar(100); // 1 s per speaker
        let emb_a = engine.embed_16k_raw(&pcm[..100 * FRAME]).unwrap();
        let emb_b = engine.embed_16k_raw(&pcm[100 * FRAME..]).unwrap();
        let c = cosine(&emb_a, &emb_b);
        assert!(c < 1.0, "setup: tones must differ, cos = {c}");
        let key = engine.info().model_key.clone();
        let p1 = CandidateProfile {
            id: "p1".into(),
            name: Some("Alex".into()),
            model_key: key,
            embeddings: vec![emb_a],
        };
        let op = OperatingPoint {
            accept_threshold: (1.0 + c) / 2.0,
            ambiguity_margin: 0.01,
            min_speech_ms: 500,
            overlap_threshold: 0.3,
        };
        assert!(c < op.accept_threshold, "setup: B must miss p1, cos = {c}");

        // Neither flag requested: zero Voice ID compute, even with embeddable audio.
        let none = attribute_diarized_speakers(&pcm, &d, &engine, None, None, false).unwrap();
        assert!(none.identities.is_none());
        assert!(none.embeddings.is_none());
        assert_eq!(none.voice_id_ms, 0.0);
        // Empty PCM proves no embedding is attempted when neither flag is requested.
        let none = attribute_diarized_speakers(&[], &d, &engine, None, None, false).unwrap();
        assert!(none.identities.is_none());
        assert!(none.embeddings.is_none());
        assert_eq!(none.voice_id_ms, 0.0);

        // Embeddings only.
        let embs = attribute_diarized_speakers(&pcm, &d, &engine, None, None, true)
            .unwrap()
            .embeddings
            .expect("embeddings requested");
        assert_eq!(embs.len(), 2);
        assert_eq!(
            (embs[0].speaker.as_str(), embs[0].status),
            ("A", EmbeddingStatus::Ok)
        );
        assert_eq!(embs[0].speech_ms, 1_000);
        assert_eq!(embs[0].dimension, 16);
        assert_eq!(embs[0].model_key, engine.info().model_key);
        assert_eq!(embs[0].embedding.as_ref().unwrap().len(), 16);
        assert_eq!(
            (embs[1].speaker.as_str(), embs[1].status),
            ("B", EmbeddingStatus::Ok)
        );

        // Identities only.
        let only_id =
            attribute_diarized_speakers(&pcm, &d, &engine, Some(&[p1.clone()]), Some(&op), false)
                .unwrap();
        assert!(only_id.embeddings.is_none());
        let ids = only_id.identities.expect("identities requested");
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0].speaker, "A");
        assert_eq!(ids[0].status, RecognitionOutcome::Matched);
        assert_eq!(ids[0].voiceprint_id.as_deref(), Some("p1"));
        assert_eq!(ids[1].speaker, "B");
        assert_eq!(ids[1].status, RecognitionOutcome::Unknown);
        assert_eq!(ids[1].voiceprint_id, None);

        // Both together.
        let both =
            attribute_diarized_speakers(&pcm, &d, &engine, Some(&[p1]), Some(&op), true).unwrap();
        assert_eq!(both.identities.as_ref().unwrap().len(), 2);
        assert_eq!(both.embeddings.as_ref().unwrap().len(), 2);

        // No speakers: requested outputs are empty lists, not missing.
        let empty = diar_from(Vec::new(), 0);
        let attr =
            attribute_diarized_speakers(&pcm, &empty, &engine, Some(&[]), Some(&op), true).unwrap();
        assert_eq!(attr.identities.unwrap(), Vec::new());
        assert_eq!(attr.embeddings.unwrap(), Vec::new());
    }
}
