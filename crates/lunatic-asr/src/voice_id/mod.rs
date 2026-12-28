//! Stateless Voice ID: SpeechBrain ECAPA-TDNN speaker embeddings and speech gating.

pub mod diar_attr;
pub mod recognizer;
pub use diar_attr::{
    DiarAttribution, EmbeddingStatus, SpeakerEmbeddingResult, SpeakerIdentity,
    attribute_diarized_speakers,
};
pub use model::speaker_embedding::OperatingPoint;
pub use recognizer::{
    CandidateProfile, CandidateSource, MatchOverrides, RecognitionOutcome, RecognitionResult,
    SpeakerRecognizer, MAX_CANDIDATES, MAX_EMBEDDINGS_PER_CANDIDATE, MAX_LABEL_BYTES,
    MAX_TOTAL_EMBEDDINGS, MIN_EMBED_SPEECH_MS, resolve_operating_point,
    validate_candidates_json,
};

use anyhow::{bail, Context, Result};
use model::silero_vad::{SileroVad, VadOptions};
use model::speaker_embedding::{EcapaTdnn, SpeakerEmbeddingConfig};
use std::path::Path;

/// 16 kHz mono PCM sample rate expected by the ECAPA-TDNN frontend.
const TARGET_SAMPLE_RATE: u32 = 16_000;
/// 20 ms frame length for the built-in energy speech gate.
const ENERGY_FRAME_SAMPLES: usize = 320;
/// Absolute RMS floor (~-70 dBFS) of the built-in energy speech gate so quiet real microphones
/// (~-50 dBFS) are not rejected as silence while digital silence / 16-bit hiss stays at 0 ms.
const MIN_FRAME_RMS: f32 = 0.0003;

/// Machine-readable Voice ID error codes (`error.code` on HTTP responses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceIdErrorCode {
    VoiceIdDisabled,
    UnsupportedOutputMode,
    InvalidAudio,
    InsufficientSpeech,
    InvalidCandidates,
    ModelNotFound,
    ModelUnavailable,
    ModelIncompatible,
    ModelUncalibrated,
    PayloadTooLarge,
    CapacityExceeded,
    InvalidRequest,
}

impl VoiceIdErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VoiceIdDisabled => "voice_id_disabled",
            Self::UnsupportedOutputMode => "unsupported_output_mode",
            Self::InvalidAudio => "invalid_audio",
            Self::InsufficientSpeech => "insufficient_speech",
            Self::InvalidCandidates => "invalid_candidates",
            Self::ModelNotFound => "model_not_found",
            Self::ModelUnavailable => "model_unavailable",
            Self::ModelIncompatible => "model_incompatible",
            Self::ModelUncalibrated => "model_uncalibrated",
            Self::PayloadTooLarge => "payload_too_large",
            Self::CapacityExceeded => "capacity_exceeded",
            Self::InvalidRequest => "invalid_request",
        }
    }

    pub fn http_status(self) -> u16 {
        match self {
            Self::ModelNotFound => 404,
            Self::PayloadTooLarge => 413,
            Self::InsufficientSpeech => 422,
            Self::ModelUnavailable | Self::CapacityExceeded => 503,
            Self::VoiceIdDisabled
            | Self::UnsupportedOutputMode
            | Self::InvalidAudio
            | Self::InvalidCandidates
            | Self::ModelIncompatible
            | Self::ModelUncalibrated
            | Self::InvalidRequest => 400,
        }
    }
}

/// Voice ID request/engine error carrying a stable code and a caller-safe message.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceIdError {
    pub code: VoiceIdErrorCode,
    pub message: String,
}

impl VoiceIdError {
    pub fn new(code: VoiceIdErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for VoiceIdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.message)
    }
}

impl std::error::Error for VoiceIdError {}

/// Static metadata for a loaded `ecapa_tdnn_speaker` checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerModelInfo {
    pub name: String,
    pub model_key: String,
    pub dimension: usize,
    pub sample_rate: u32,
    pub operating_point: Option<OperatingPoint>,
}

/// Extracted speaker embedding plus clip quality metrics.
#[derive(Clone, PartialEq)]
pub struct SpeakerEmbedding {
    pub model_key: String,
    pub dimension: usize,
    pub vector: Vec<f32>,
    pub duration_ms: u32,
    pub speech_ms: u32,
}

impl std::fmt::Debug for SpeakerEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeakerEmbedding")
            .field("model_key", &self.model_key)
            .field("dimension", &self.dimension)
            .field(
                "vector",
                &format_args!("<redacted {} floats>", self.vector.len()),
            )
            .field("duration_ms", &self.duration_ms)
            .field("speech_ms", &self.speech_ms)
            .finish()
    }
}

fn speaker_name(dir: &Path) -> String {
    dir.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("speaker-model")
        .to_string()
}

/// Inspect a checkpoint directory's `config.json` without reading `model.safetensors`.
///
/// Returns `Ok(None)` when `dir` is not a `ecapa_tdnn_speaker` checkpoint.
pub fn inspect_speaker_model(dir: &Path) -> Result<Option<SpeakerModelInfo>> {
    let Some(cfg) = SpeakerEmbeddingConfig::from_dir(dir)? else {
        return Ok(None);
    };
    Ok(Some(SpeakerModelInfo {
        name: speaker_name(dir),
        model_key: cfg.model_key(),
        dimension: cfg.embedding_dim,
        sample_rate: cfg.fbank.sample_rate,
        operating_point: cfg.operating_point,
    }))
}

/// Measure active speech duration in milliseconds without modifying `pcm_16k`.
///
/// Uses `SileroVad` segments when loaded; otherwise a 20 ms frame RMS gate with an adaptive
/// noise floor (`max(0.0003, min(max(3 * p10_rms, 0.1 * max_rms), 0.5 * max_rms))`) so both
/// quiet real microphones and steady tones count as speech while digital silence stays at 0 ms.
pub fn measure_speech_ms(pcm_16k: &[f32], vad: Option<&SileroVad>) -> u32 {
    if pcm_16k.is_empty() {
        return 0;
    }
    let duration_ms = ms_from_16k_samples(pcm_16k.len());
    if let Some(vad) = vad {
        let filtered = vad.filter_speech(
            pcm_16k,
            &VadOptions {
                speech_pad_ms: 0,
                ..Default::default()
            },
        );
        let speech_samples: usize = filtered
            .segments
            .iter()
            .map(|seg| seg.end - seg.start)
            .sum();
        return ms_from_16k_samples(speech_samples).min(duration_ms);
    }
    let frame_rms: Vec<f32> = pcm_16k
        .chunks(ENERGY_FRAME_SAMPLES)
        .map(|frame| {
            let sum: f64 = frame.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            (sum / frame.len() as f64).sqrt() as f32
        })
        .collect();
    if frame_rms.is_empty() {
        return 0;
    }
    let max_rms = frame_rms.iter().copied().fold(0.0f32, f32::max);
    let mut sorted = frame_rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p10_rms = sorted[(sorted.len() - 1) / 10];
    let floor = (3.0 * p10_rms)
        .max(0.1 * max_rms)
        .min(0.5 * max_rms)
        .max(MIN_FRAME_RMS);
    let active = frame_rms.iter().filter(|&&rms| rms > floor).count();
    ((active * 20) as u32).min(duration_ms)
}

/// The CUDA device the Voice ID engine should use: `LUNATIC_CUDA_DEVICE` (ordinal) when a GPU
/// is present, else `None`.
#[cfg(feature = "cuda")]
fn cuda_device() -> Result<Option<usize>> {
    let count = cuda::runtime::Device::count()?;
    if count == 0 {
        return Ok(None);
    }
    let ord: usize = std::env::var("LUNATIC_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if ord >= count {
        anyhow::bail!("LUNATIC_CUDA_DEVICE {ord} is out of range ({count} CUDA device(s))");
    }
    Ok(Some(ord))
}

fn ms_from_16k_samples(samples: usize) -> u32 {
    ((samples as f64) * 1000.0 / TARGET_SAMPLE_RATE as f64).round() as u32
}

/// Speaker-embedding backend of a loaded [`SpeakerEmbeddingEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEmbeddingBackend {
    /// `model::speaker_embedding::EcapaTdnn` on the CPU.
    Cpu,
    /// `cuda::EcapaCuda`: the same math on a CUDA GPU (`cuda` feature).
    #[cfg(feature = "cuda")]
    Cuda { device: usize },
    /// `model::speaker_embedding::EcapaVk`: the same math on the GPU (Vulkan on Linux AMD RDNA /
    /// Intel Xe, Metal on Apple Silicon; `gpu` feature).
    #[cfg(feature = "gpu")]
    Vk { device: usize },
}

impl SpeakerEmbeddingBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => "cuda",
            #[cfg(feature = "gpu")]
            Self::Vk { .. } => {
                if cfg!(target_os = "macos") { "metal" } else { "vulkan" }
            }
        }
    }
}

/// Device selection for a speaker embedding engine: `None` / `"auto"` picks CUDA, then the
/// Vulkan/Metal GPU, when available and falls back to the CPU engine; `"cpu"` the CPU engine; a
/// number a CUDA device ordinal (or `0` for the single Vulkan/Metal GPU device).
pub fn parse_speaker_device(s: Option<&str>) -> Result<Option<SpeakerEmbeddingBackend>> {
    match s {
        None => Ok(None),
        Some(v) => {
            let t = v.trim();
            if t.eq_ignore_ascii_case("auto") {
                Ok(None)
            } else if t.eq_ignore_ascii_case("cpu") {
                Ok(Some(SpeakerEmbeddingBackend::Cpu))
            } else {
                let n: usize = t
                    .parse()
                    .with_context(|| format!("invalid --device value '{v}' (expected numeric GPU ordinal, 'cpu', or 'auto')"))?;
                #[cfg(feature = "cuda")]
                {
                    Ok(Some(SpeakerEmbeddingBackend::Cuda { device: n }))
                }
                #[cfg(all(not(feature = "cuda"), feature = "gpu"))]
                {
                    if n != 0 {
                        bail!("--device {n} not found: only GPU device 0 exists");
                    }
                    Ok(Some(SpeakerEmbeddingBackend::Vk { device: 0 }))
                }
                #[cfg(all(not(feature = "cuda"), not(feature = "gpu")))]
                {
                    let _ = n;
                    bail!("--device {n}: this build has no GPU voice-id backend (use 'cpu' or 'auto')")
                }
            }
        }
    }
}

/// Load a speaker embedding engine on the selected backend (`parse_speaker_device`).
pub fn load_speaker_engine(dir: &Path, device: Option<&str>) -> Result<SpeakerEmbeddingEngine> {
    match parse_speaker_device(device)? {
        None => SpeakerEmbeddingEngine::load(dir),
        Some(SpeakerEmbeddingBackend::Cpu) => SpeakerEmbeddingEngine::load_cpu(dir),
        #[cfg(feature = "cuda")]
        Some(SpeakerEmbeddingBackend::Cuda { device }) => SpeakerEmbeddingEngine::load_cuda(dir, device),
        #[cfg(feature = "gpu")]
        Some(SpeakerEmbeddingBackend::Vk { device }) => SpeakerEmbeddingEngine::load_vk(dir, device),
    }
}

/// Per-stage GPU timing breakdown for `perf_voice_id --profile` (CUDA backend only).
#[derive(Clone, Copy, Debug, Default)]
pub struct VoiceIdStageProfile {
    pub frames: usize,
    pub h2d_ms: f64,
    pub fbank_ms: f64,
    pub block0_ms: f64,
    pub se_tdnn1_ms: f64,
    pub res2net_ms: f64,
    pub se_tdnn2_ms: f64,
    pub se_gate_ms: f64,
    pub mfa_ms: f64,
    pub asp_ms: f64,
    pub fc_fin_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
}

enum Embedder {
    Cpu(EcapaTdnn),
    #[cfg(feature = "cuda")]
    Cuda(Box<cuda::EcapaCuda>),
    /// Vulkan/Metal engine and its device: the engine's buffers drop before the device.
    #[cfg(feature = "gpu")]
    Vk(Box<(model::speaker_embedding::EcapaVk, vk::Gpu)>),
}

/// Loaded SpeechBrain ECAPA-TDNN speaker embedding engine (`Send + Sync`).
///
/// `load` picks the backend: a CUDA GPU (ordinal from `LUNATIC_CUDA_DEVICE`, else `0`) when
/// built with the `cuda` feature and one is present, else the Vulkan (Linux) / Metal (Apple
/// Silicon) GPU when built with the `gpu` feature, otherwise the CPU engine; `load_cpu`,
/// `load_cuda` and `load_vk` choose explicitly. All produce the same 192-dimensional unit
/// embedding for one `model_key` (GPU vs CPU agreement `cosine 1.0`, max `|diff|` `< 1e-5`), so
/// candidate profiles are interchangeable across backends.
pub struct SpeakerEmbeddingEngine {
    info: SpeakerModelInfo,
    embedder: Embedder,
}

impl SpeakerEmbeddingEngine {
    /// Load and SHA-256-verify a `ecapa_tdnn_speaker` checkpoint directory on the best backend.
    pub fn load(dir: &Path) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            match cuda_device() {
                Ok(Some(ord)) => return Self::load_cuda(dir, ord),
                Err(e) => eprintln!("lunatic-local: Voice ID CUDA unavailable ({e:#}); using the CPU engine"),
                Ok(None) => {}
            }
        }
        #[cfg(feature = "gpu")]
        match Self::load_vk(dir, 0) {
            Ok(e) => return Ok(e),
            Err(e) => eprintln!("lunatic-local: Voice ID GPU unavailable ({e:#}); using the CPU engine"),
        }
        Self::load_cpu(dir)
    }

    /// Load on the CPU engine regardless of available GPUs.
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        let (ecapa, cfg) = EcapaTdnn::load(dir)
            .with_context(|| format!("load speaker embedding model {}", dir.display()))?;
        let info = SpeakerModelInfo {
            name: speaker_name(dir),
            model_key: cfg.model_key(),
            dimension: cfg.embedding_dim,
            sample_rate: cfg.fbank.sample_rate,
            operating_point: cfg.operating_point,
        };
        Ok(Self { info, embedder: Embedder::Cpu(ecapa) })
    }

    /// Load on the CUDA engine of device `ord` (`cuda` feature).
    #[cfg(feature = "cuda")]
    pub fn load_cuda(dir: &Path, ord: usize) -> Result<Self> {
        let cfg = model::speaker_embedding::SpeakerEmbeddingConfig::from_dir(dir)?
            .with_context(|| format!("load speaker embedding model {}", dir.display()))?;
        let dev = cuda::runtime::Device::get(ord)
            .with_context(|| format!("CUDA device {ord} for the speaker embedding model"))?;
        let ecapa = cuda::EcapaCuda::load(dir, dev)
            .with_context(|| format!("load speaker embedding model {} on CUDA device {ord}", dir.display()))?;
        let info = SpeakerModelInfo {
            name: speaker_name(dir),
            model_key: cfg.model_key(),
            dimension: cfg.embedding_dim,
            sample_rate: cfg.fbank.sample_rate,
            operating_point: cfg.operating_point,
        };
        Ok(Self { info, embedder: Embedder::Cuda(Box::new(ecapa)) })
    }

    /// Load on the GPU engine of device `0` (Vulkan on Linux AMD RDNA / Intel Xe, Metal on Apple
    /// Silicon; `gpu` feature).
    #[cfg(feature = "gpu")]
    pub fn load_vk(dir: &Path, device: usize) -> Result<Self> {
        anyhow::ensure!(device == 0, "--device {device}: only GPU device 0 exists");
        let cfg = SpeakerEmbeddingConfig::from_dir(dir)?
            .with_context(|| format!("load speaker embedding model {}", dir.display()))?;
        let gpu = vk::Gpu::new().context("create a GPU device for the speaker embedding model")?;
        let ecapa = model::speaker_embedding::EcapaVk::load(&gpu, dir)
            .with_context(|| format!("load speaker embedding model {} on GPU", dir.display()))?;
        let info = SpeakerModelInfo {
            name: speaker_name(dir),
            model_key: cfg.model_key(),
            dimension: cfg.embedding_dim,
            sample_rate: cfg.fbank.sample_rate,
            operating_point: cfg.operating_point,
        };
        Ok(Self { info, embedder: Embedder::Vk(Box::new((ecapa, gpu))) })
    }

    /// The backend this engine runs on.
    pub fn backend(&self) -> SpeakerEmbeddingBackend {
        match &self.embedder {
            Embedder::Cpu(_) => SpeakerEmbeddingBackend::Cpu,
            #[cfg(feature = "cuda")]
            Embedder::Cuda(e) => SpeakerEmbeddingBackend::Cuda { device: e.device().ordinal() },
            #[cfg(feature = "gpu")]
            Embedder::Vk(_) => SpeakerEmbeddingBackend::Vk { device: 0 },
        }
    }

    pub fn info(&self) -> &SpeakerModelInfo {
        &self.info
    }

    /// Embed mono PCM at `sample_rate`.
    ///
    /// `vad` only measures `speech_ms`; the embedding always runs on the passed PCM so vectors
    /// under one `model_key` are identical with or without VAD.
    pub fn embed_pcm(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        vad: Option<&SileroVad>,
    ) -> std::result::Result<SpeakerEmbedding, VoiceIdError> {
        if sample_rate == 0 {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "sample rate must be > 0",
            ));
        }
        if pcm.is_empty() {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "empty audio",
            ));
        }
        if !pcm.iter().all(|v| v.is_finite()) {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "audio contains non-finite samples",
            ));
        }
        let pcm_16k: std::borrow::Cow<'_, [f32]> = if sample_rate == TARGET_SAMPLE_RATE {
            std::borrow::Cow::Borrowed(pcm)
        } else {
            std::borrow::Cow::Owned(model::qwen3_tts_audio::resample_poly_f32(
                pcm,
                sample_rate,
                TARGET_SAMPLE_RATE,
            ))
        };
        if pcm_16k.is_empty() {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "audio is too short after resampling to 16 kHz",
            ));
        }
        let speech_ms = measure_speech_ms(&pcm_16k, vad);
        let vector = self.embed_16k_raw(&pcm_16k)?;
        Ok(SpeakerEmbedding {
            model_key: self.info.model_key.clone(),
            dimension: self.info.dimension,
            vector,
            duration_ms: ((pcm.len() as f64) * 1000.0 / sample_rate as f64).round() as u32,
            speech_ms,
        })
    }

    /// Embed 16 kHz mono PCM directly (used for clean diarized speaker spans).
    pub fn embed_16k_raw(&self, pcm_16k: &[f32]) -> std::result::Result<Vec<f32>, VoiceIdError> {
        let r = match &self.embedder {
            Embedder::Cpu(e) => e.embed_16k(pcm_16k),
            #[cfg(feature = "cuda")]
            Embedder::Cuda(e) => e.embed_16k(pcm_16k),
            #[cfg(feature = "gpu")]
            Embedder::Vk(b) => b.0.embed_16k(&b.1, pcm_16k),
        };
        r.map_err(|e| VoiceIdError::new(VoiceIdErrorCode::InvalidAudio, format!("{e:#}")))
    }

    /// Profile one 16 kHz mono clip per stage on CUDA (returns `Ok(None)` on CPU).
    pub fn profile_16k(&self, pcm_16k: &[f32]) -> Result<Option<VoiceIdStageProfile>> {
        match &self.embedder {
            #[cfg(feature = "cuda")]
            Embedder::Cuda(e) => {
                let p = e.profile_16k(pcm_16k)?;
                Ok(Some(VoiceIdStageProfile {
                    frames: p.frames,
                    h2d_ms: p.h2d_ms,
                    fbank_ms: p.fbank_ms,
                    block0_ms: p.block0_ms,
                    se_tdnn1_ms: p.se_tdnn1_ms,
                    res2net_ms: p.res2net_ms,
                    se_tdnn2_ms: p.se_tdnn2_ms,
                    se_gate_ms: p.se_gate_ms,
                    mfa_ms: p.mfa_ms,
                    asp_ms: p.asp_ms,
                    fc_fin_ms: p.fc_fin_ms,
                    d2h_ms: p.d2h_ms,
                    total_ms: p.total_ms,
                }))
            }
            _ => {
                let _ = pcm_16k;
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::speaker_embedding::write_tiny_ecapa_dir;
    use std::f32::consts::PI;

    fn tone(samples: usize, sample_rate: u32, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / sample_rate as f32).sin() * amp)
            .collect()
    }

    fn synthetic_silero_vad() -> SileroVad {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("silero-vad-v5.safetensors");
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        fn push(
            owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            name: &str,
            shape: &[usize],
            val: f32,
        ) {
            let ne: usize = shape.iter().product();
            owned.push((name.to_string(), shape.to_vec(), vec![val; ne]));
        }
        // STFT basis tuned to a 1 kHz tone (bin 16 of a 256-sample frame at 16 kHz) so the
        // synthetic model scores a 1 kHz tone high and silence low.
        let mut stft = vec![0.0f32; 258 * 256];
        for n in 0..256 {
            let phase = 2.0 * PI * 16.0 * n as f32 / 256.0;
            stft[16 * 256 + n] = 0.05 * phase.cos();
            stft[(129 + 16) * 256 + n] = 0.05 * phase.sin();
        }
        owned.push(("stft.conv.weight".to_string(), vec![258, 1, 256], stft));
        push(&mut owned, "encoder.0.conv.weight", &[128, 129, 3], 0.01);
        push(&mut owned, "encoder.0.conv.bias", &[128], 0.0);
        push(&mut owned, "encoder.1.conv.weight", &[64, 128, 3], 0.01);
        push(&mut owned, "encoder.1.conv.bias", &[64], 0.0);
        push(&mut owned, "encoder.2.conv.weight", &[64, 64, 3], 0.01);
        push(&mut owned, "encoder.2.conv.bias", &[64], 0.0);
        push(&mut owned, "encoder.3.conv.weight", &[128, 64, 3], 0.01);
        push(&mut owned, "encoder.3.conv.bias", &[128], 0.0);
        push(&mut owned, "decoder.lstm.weight_ih_l0", &[512, 128], 1.0);
        push(&mut owned, "decoder.lstm.weight_hh_l0", &[512, 128], 0.0);
        push(&mut owned, "decoder.lstm.bias_ih_l0", &[512], 0.0);
        push(&mut owned, "decoder.lstm.bias_hh_l0", &[512], 0.0);
        push(&mut owned, "decoder.output.weight", &[1, 128, 1], 0.1);
        push(&mut owned, "decoder.output.bias", &[1], -5.0);
        let bytes: Vec<Vec<u8>> = owned
            .iter()
            .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .zip(bytes.iter())
            .map(|((n, s, _), b)| (n.as_str(), "F32", s.as_slice(), b.as_slice()))
            .collect();
        model::safetensors::write_safetensors(&path, &refs).unwrap();
        SileroVad::load(&path).unwrap()
    }

    #[test]
    fn measure_speech_ms_uses_unpadded_vad_segments() {
        let vad = synthetic_silero_vad();
        let mut pcm = vec![0.0f32; 2 * 16_000];
        pcm.extend(tone(16_000, 16_000, 1_000.0, 0.8));
        pcm.extend(vec![0.0f32; 3 * 16_000]);
        let no_pad = VadOptions {
            speech_pad_ms: 0,
            ..Default::default()
        };
        let unpadded = vad.filter_speech(&pcm, &no_pad);
        assert!(!unpadded.segments.is_empty(), "synthetic VAD must detect the tone");
        let unpadded_samples: usize = unpadded
            .segments
            .iter()
            .map(|seg| seg.end - seg.start)
            .sum();
        let padded = vad.filter_speech(&pcm, &VadOptions::default());
        let padded_samples: usize = padded
            .segments
            .iter()
            .map(|seg| seg.end - seg.start)
            .sum();
        assert!(
            padded_samples > unpadded_samples,
            "default padding must expand the span (padded={padded_samples}, unpadded={unpadded_samples})"
        );
        assert_eq!(
            measure_speech_ms(&pcm, Some(&vad)),
            ms_from_16k_samples(unpadded_samples).min(ms_from_16k_samples(pcm.len()))
        );
    }

    #[test]
    fn energy_gate_accepts_quiet_speech_and_rejects_digital_hiss() {
        // Quiet ~-52 dBFS speech burst (0.0025 amplitude) over 0.0001 background should register
        // speech (not 0 ms as with an overly loud -46 dBFS floor), while -76 dBFS hiss stays 0 ms.
        let mut quiet_speech = tone(16_000 / 2, 16_000, 120.0, 0.0001);
        quiet_speech.extend(tone(2 * 16_000, 16_000, 300.0, 0.0025));
        quiet_speech.extend(tone(16_000 / 2, 16_000, 120.0, 0.0001));
        let speech_ms = measure_speech_ms(&quiet_speech, None);
        assert!(speech_ms >= 1_500, "quiet -52 dBFS speech must be detected, got {speech_ms} ms");

        let hiss = tone(16_000, 16_000, 440.0, 0.0002);
        assert_eq!(measure_speech_ms(&hiss, None), 0);
        assert_eq!(measure_speech_ms(&vec![0.0f32; 16_000], None), 0);
    }

    #[test]
    fn engine_rejects_tampered_weights_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let engine = match SpeakerEmbeddingEngine::load(dir.path()) {
            Ok(engine) => engine,
            Err(e) => panic!("load failed: {e:#}"),
        };
        assert_eq!(engine.info().dimension, cfg.embedding_dim);
        let info = inspect_speaker_model(dir.path()).unwrap().unwrap();
        assert_eq!(info.model_key, engine.info().model_key);

        // Mutating model.safetensors after config.json must fail closed on SHA-256.
        let weights_path = dir.path().join("model.safetensors");
        let mut bytes = std::fs::read(&weights_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&weights_path, &bytes).unwrap();
        let err = match SpeakerEmbeddingEngine::load(dir.path()) {
            Ok(_) => panic!("tampered weights must fail to load"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("sha256 mismatch"), "{err}");
    }

    /// Auto device selection and parity on a Vulkan/Metal GPU build (skips without a GPU).
    #[cfg(all(feature = "gpu", not(feature = "cuda")))]
    #[test]
    fn loads_on_vulkan_and_matches_cpu() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let pcm = tone(16_000, 16_000, 220.0, 0.3);
        let cpu = SpeakerEmbeddingEngine::load_cpu(dir.path()).unwrap();
        let c = cpu.embed_pcm(&pcm, 16_000, None).unwrap();
        if vk::Gpu::new().is_err() {
            eprintln!("skipping: no GPU device");
            return;
        }
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        assert_eq!(engine.backend(), SpeakerEmbeddingBackend::Vk { device: 0 });
        assert_eq!(engine.backend().as_str(), if cfg!(target_os = "macos") { "metal" } else { "vulkan" });
        let g = engine.embed_pcm(&pcm, 16_000, None).unwrap();
        assert_eq!(g.dimension, c.dimension);
        assert_eq!(g.model_key, c.model_key);
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in c.vector.iter().zip(&g.vector) {
            dot += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb += (*y as f64) * (*y as f64);
        }
        let cos = (dot / (na.sqrt() * nb.sqrt())) as f32;
        assert!(cos > 0.9999, "gpu vs cpu cosine {cos}");

        // `--device` parsing: 0 is the only GPU ordinal, `cpu` forces the CPU engine.
        assert_eq!(parse_speaker_device(Some("0")).unwrap(), Some(SpeakerEmbeddingBackend::Vk { device: 0 }));
        assert!(parse_speaker_device(Some("1")).is_err());
        assert_eq!(parse_speaker_device(Some("cpu")).unwrap(), Some(SpeakerEmbeddingBackend::Cpu));
        assert_eq!(load_speaker_engine(dir.path(), Some("cpu")).unwrap().backend(), SpeakerEmbeddingBackend::Cpu);
    }

    #[test]
    fn engine_debug_redacts_embedding_floats() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        let pcm = tone(16_000, 16_000, 220.0, 0.3);
        let emb = engine.embed_pcm(&pcm, 16_000, None).unwrap();
        let dbg = format!("{emb:?}");
        assert!(dbg.contains(&emb.model_key), "{dbg}");
        assert!(dbg.contains("dimension: 16"), "{dbg}");
        assert!(!dbg.contains("vector: ["), "{dbg}");
        for v in &emb.vector {
            let s = format!("{v}");
            assert!(!dbg.contains(&s), "debug leaked embedding float {s}: {dbg}");
        }
    }

    #[test]
    fn engine_measurement_only_vad_does_not_alter_vector() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SpeakerEmbeddingEngine>();
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();

        let pcm = tone(16_000, 16_000, 220.0, 0.3);
        let no_vad = engine.embed_pcm(&pcm, 16_000, None).unwrap();
        assert_eq!(no_vad.vector.len(), 16);
        assert!(no_vad.vector.iter().all(|v| v.is_finite()));
        assert_eq!(no_vad.duration_ms, 1000);
        assert!(no_vad.speech_ms > 0, "1 s tone must measure speech");
        let norm = no_vad.vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");
        assert_eq!(no_vad.model_key, engine.info().model_key);

        let vad = synthetic_silero_vad();
        let with_vad = engine.embed_pcm(&pcm, 16_000, Some(&vad)).unwrap();
        assert_eq!(
            with_vad.vector, no_vad.vector,
            "VAD must not alter the embedding"
        );
        assert_eq!(with_vad.duration_ms, no_vad.duration_ms);
        assert_eq!(with_vad.speech_ms, measure_speech_ms(&pcm, Some(&vad)));
        assert_eq!(no_vad.speech_ms, measure_speech_ms(&pcm, None));

        // Reject non-finite samples and invalid sample rates.
        for bad in [vec![0.0f32, f32::NAN], vec![0.0f32, f32::INFINITY], vec![]] {
            let err = engine.embed_pcm(&bad, 16_000, None).unwrap_err();
            assert_eq!(err.code, VoiceIdErrorCode::InvalidAudio);
        }
        let err = engine.embed_pcm(&pcm, 0, None).unwrap_err();
        assert_eq!(err.code, VoiceIdErrorCode::InvalidAudio);

        // Resample 48 kHz -> 16 kHz using the shared polyphase resampler.
        let pcm48 = tone(48_000, 48_000, 220.0, 0.3);
        let resampled = model::qwen3_tts_audio::resample_poly_f32(&pcm48, 48_000, 16_000);
        let resampled_raw = engine.embed_16k_raw(&resampled).unwrap();
        let at_48k = engine.embed_pcm(&pcm48, 48_000, None).unwrap();
        assert_eq!(at_48k.vector, resampled_raw);
        assert_eq!(at_48k.duration_ms, 1000);
        assert!(at_48k.vector.iter().all(|v| v.is_finite()));

        // Pure silence measures zero speech.
        let silence = vec![0.0f32; 16_000];
        let silent = engine.embed_pcm(&silence, 16_000, None).unwrap();
        assert_eq!(silent.speech_ms, 0);
        assert!(silent.vector.iter().all(|v| v.is_finite()));
        let norm = silent.vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");
    }
}
