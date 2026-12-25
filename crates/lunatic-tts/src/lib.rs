//! Lean, embeddable Rust TTS library for **Qwen3-TTS-12Hz** (`0.6B` / `1.7B`, `Base` X-vector
//! voice cloning + `CustomVoice` preset speakers) with Apple Silicon Metal, AMD RDNA Vulkan
//! and NVIDIA CUDA acceleration plus a pure-Rust CPU FP32 reference oracle — without pulling in
//! `tokio`, `hyper`, or the HTTP server.
//!
//! # Supported Platforms & Features
//! - **macOS (Apple Silicon `aarch64`, macOS 15+):** `default-features = false, features = ["metal"]`
//!   (native Metal compute engine + CPU FP32 ECAPA-TDNN speaker encoder).
//! - **Linux AMD RDNA 3/3.5 Wave32 Vulkan (Radeon 890M / Strix Halo / RDNA dGPUs):**
//!   `features = ["vulkan"]` (default `gpu`; native `model::qwen3_tts_vk::Qwen3TtsVulkan` engine).
//! - **Linux NVIDIA CUDA (`sm_86`/`sm_120a`/`sm_121a`):** `default-features = false, features = ["cuda"]`
//!   (native `cuda::Qwen3TtsCuda` compute engine, sharing the `.ttsc` weight cache with Metal).
//! - **CPU FP32 oracle (all platforms):** [`TtsEngine::load_cpu`] works without any GPU feature.

use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

pub use model::qwen3_tts::{
    expected_prefill_len, Qwen3TtsConfig, Qwen3TtsCpu, Qwen3TtsRequest, StopReason, TtsModelType,
    TtsQuant, TtsSampleParams, TtsTiming, MAX_TALKER_POS,
};
pub use model::qwen3_tts_audio::{
    decode_wav_24k_mono, decode_wav_raw_mono, encode_pcm16_le, encode_wav_pcm16,
    encode_wav_pcm16_24k, load_wav_24k_mono, mel_spectrogram_24k, prepare_reference_wav_24k,
    resample_poly_f32, rms_f32, trim_edge_silence, SAMPLE_RATE,
};

/// GPU backend kind reported by [`devices()`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Vulkan,
    Cuda,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        }
    }
}

/// Detected GPU device descriptor returned by [`devices()`].
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub id: usize,
    pub name: String,
    pub backend: BackendKind,
    pub is_integrated: bool,
    pub memory_bytes: u64,
}

/// Enumerate TTS-capable GPU devices across enabled backends (Apple Silicon Metal; NVIDIA CUDA).
pub fn devices() -> Vec<DeviceInfo> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        if let Ok(gpu) = vk::Gpu::new() {
            out.push(DeviceInfo {
                id: 0,
                name: gpu.device_name(),
                backend: BackendKind::Metal,
                is_integrated: true,
                memory_bytes: gpu.device_local_heap_bytes(),
            });
        }
    }
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    {
        if let Ok(gpu) = vk::Gpu::new() {
            if model::tts_vulkan_supported(&gpu) {
                out.push(DeviceInfo {
                    id: 0,
                    name: gpu.device_name(),
                    backend: BackendKind::Vulkan,
                    is_integrated: gpu.is_integrated(),
                    memory_bytes: gpu.device_local_heap_bytes(),
                });
            }
        }
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(count) = cuda::runtime::Device::count() {
            for ord in 0..count {
                if let Ok(dev) = cuda::runtime::Device::get(ord) {
                    let cc = dev.compute_capability().ok();
                    if !matches!(cc, Some((8, 6)) | Some((8, 9)) | Some((12, 0)) | Some((12, 1))) {
                        continue;
                    }
                    out.push(DeviceInfo {
                        id: ord,
                        name: dev.name().unwrap_or_else(|_| format!("CUDA {ord}")),
                        backend: BackendKind::Cuda,
                        is_integrated: dev.is_integrated().unwrap_or(false),
                        memory_bytes: dev.total_mem().unwrap_or(0) as u64,
                    });
                }
            }
        }
    }
    out
}

/// Supported TTS model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Qwen3Tts12Hz,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3Tts12Hz => "qwen3_tts",
        }
    }
}

/// Static capability metadata for a detected TTS model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub family: ModelFamily,
    pub arch: &'static str,
    pub variant: TtsModelType,
    pub model_size: String,
    pub sample_rate: u32,
    pub languages: Vec<String>,
    pub speakers: Vec<String>,
    pub supports_voice_cloning: bool,
    pub supports_instruct: bool,
    pub supports_streaming: bool,
    pub default_quant: &'static str,
}

/// Inspect a HuggingFace Qwen3-TTS checkpoint directory without loading weights.
pub fn inspect_model(dir: &Path) -> Result<Option<ModelInfo>> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let cfg_txt = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    if !cfg_txt.contains("\"qwen3_tts\"") {
        return Ok(None);
    }
    let cfg = Qwen3TtsConfig::from_dir(dir)?;
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen3-tts")
        .to_string();
    Ok(Some(ModelInfo {
        name,
        family: ModelFamily::Qwen3Tts12Hz,
        arch: "qwen3_tts",
        variant: cfg.model_type,
        model_size: cfg.model_size.clone(),
        sample_rate: cfg.sample_rate,
        languages: cfg.talker.language_names(),
        speakers: cfg.talker.speaker_names(),
        supports_voice_cloning: cfg.model_type == TtsModelType::Base,
        supports_instruct: cfg.supports_instruct(),
        supports_streaming: true,
        default_quant: "q8_0",
    }))
}

/// Opaque X-vector speaker embedding tagged with its producing model identity and dimension.
#[derive(Debug, Clone)]
pub struct SpeakerEmbedding {
    model_size: String,
    data: Vec<f32>,
}

impl SpeakerEmbedding {
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn model_size(&self) -> &str {
        &self.model_size
    }
}

/// Options for [`TtsEngine::synthesize`] and [`TtsEngine::synthesize_stream`].
#[derive(Clone, Debug)]
pub struct SynthesizeOptions<'a> {
    /// Language name (`"auto"`, `"english"`, `"spanish"`, `"chinese"`, ...).
    pub language: &'a str,
    /// Preset speaker name (`CustomVoice` models only).
    pub voice: Option<&'a str>,
    /// Enrolled X-vector speaker embedding (`Base` models only).
    pub speaker: Option<&'a SpeakerEmbedding>,
    /// Style/emotion instruction (`1.7B CustomVoice` only).
    pub instruct: Option<&'a str>,
    /// Maximum codec frames (`12.5 Hz`, e.g. `64..=320` for 5.1s–25.6s).
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`0` disables top-k and considers the full vocabulary).
    pub top_k: usize,
    /// Nucleus top-p cutoff (`>= 1.0` disables nucleus filtering).
    pub top_p: f32,
    /// Signed repetition penalty applied to unique codec-0 IDs in the last 64 frames.
    pub repetition_penalty: f32,
    /// Deterministic xorshift64* seed.
    pub seed: u64,
    /// Codec frames decoded per streaming callback chunk (`4` = `320 ms` at 12.5 Hz).
    pub streaming_chunk_frames: usize,
    /// Optional wall-clock deadline abort.
    pub deadline: Option<Duration>,
    /// Optional cooperative cancellation token checked before each stage.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for SynthesizeOptions<'_> {
    fn default() -> Self {
        Self {
            language: "auto",
            voice: None,
            speaker: None,
            instruct: None,
            max_tokens: 320,
            temperature: 0.6,
            top_k: 25,
            top_p: 0.9,
            repetition_penalty: 1.5,
            seed: 42,
            streaming_chunk_frames: 4,
            deadline: None,
            cancel: None,
        }
    }
}

/// Format the Qwen3-TTS chat wrapper matching `mlx_audio/tts/models/qwen3_tts/qwen3_tts.py`.
pub fn format_chat_text(text: &str) -> String {
    let collapsed = text.lines().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    format!("<|im_start|>assistant\n{trimmed}<|im_end|>\n<|im_start|>assistant\n")
}

/// Format the optional `1.7B CustomVoice` instruct prefix.
pub fn format_instruct_text(instruct: &str) -> String {
    let trimmed = instruct.trim();
    format!("<|im_start|>user\n{trimmed}<|im_end|>\n")
}

enum BackendEngine {
    Cpu(Box<Qwen3TtsCpu>),
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    Metal(Box<model::qwen3_tts_gpu::Qwen3TtsMetal>),
    #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
    Vulkan(Box<model::qwen3_tts_vk::Qwen3TtsVulkan>),
    #[cfg(feature = "cuda")]
    Cuda(Box<cuda::Qwen3TtsCuda>),
}

/// Loaded Qwen3-TTS engine (one instance per loaded checkpoint).
pub struct TtsEngine {
    info: ModelInfo,
    tokenizer: tokenizer::Tokenizer,
    inner: BackendEngine,
}

impl TtsEngine {
    /// Load the pure-CPU FP32 reference oracle (works on all platforms without GPU features).
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported TTS model in {} (expected qwen3_tts)", dir.display()))?;
        let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
        let engine = Qwen3TtsCpu::load(dir)?;
        Ok(Self {
            info,
            tokenizer: tok,
            inner: BackendEngine::Cpu(Box::new(engine)),
        })
    }

    /// Load the native GPU TTS engine (Apple Silicon Metal on macOS, AMD RDNA Vulkan or NVIDIA CUDA on Linux).
    pub fn load(dir: &Path, quant: Option<&str>, _device: Option<usize>) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported TTS model in {} (expected qwen3_tts)", dir.display()))?;
        let q = TtsQuant::from_str(quant.unwrap_or(info.default_quant))?;
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        {
            let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
            let gpu = vk::Gpu::new()?;
            let eng = model::qwen3_tts_gpu::Qwen3TtsMetal::load(gpu, dir, q)?;
            Ok(Self {
                info,
                tokenizer: tok,
                inner: BackendEngine::Metal(Box::new(eng)),
            })
        }
        #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
        {
            let _ = _device;
            let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
            let gpu = vk::Gpu::new()?;
            let eng = model::qwen3_tts_vk::Qwen3TtsVulkan::load(gpu, dir, q)?;
            Ok(Self {
                info,
                tokenizer: tok,
                inner: BackendEngine::Vulkan(Box::new(eng)),
            })
        }
        #[cfg(all(feature = "cuda", not(all(feature = "gpu", target_os = "macos"))))]
        {
            let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
            let eng = cuda::Qwen3TtsCuda::load(dir, q, _device)?;
            Ok(Self {
                info,
                tokenizer: tok,
                inner: BackendEngine::Cuda(Box::new(eng)),
            })
        }
        #[cfg(not(any(
            all(feature = "gpu", target_os = "macos"),
            feature = "cuda",
            all(feature = "gpu", not(target_os = "macos"))
        )))]
        {
            let _ = q;
            bail!(
                "native GPU TTS acceleration requires Apple Silicon Metal (macOS), AMD RDNA Vulkan (Linux) \
                 or NVIDIA CUDA (Linux); use TtsEngine::load_cpu for the CPU FP32 oracle"
            )
        }
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self.inner, BackendEngine::Cpu(_))
    }

    fn model_config(&self) -> &Qwen3TtsConfig {
        match &self.inner {
            BackendEngine::Cpu(e) => &e.cfg,
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            BackendEngine::Metal(e) => e.config(),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            BackendEngine::Vulkan(e) => e.config(),
            #[cfg(feature = "cuda")]
            BackendEngine::Cuda(e) => e.config(),
        }
    }

    /// Validate request parameters, tokenize, and check that `prefill_len + max_tokens <= MAX_TALKER_POS`
    /// without allocating or projecting prompt embeddings.
    pub fn validate_request_budget(
        &self,
        text: &str,
        opts: &SynthesizeOptions<'_>,
    ) -> Result<usize> {
        let (chat_ids, instruct_ids) = self.validate_and_tokenize(text, opts)?;
        let prefill_len = expected_prefill_len(
            self.model_config(),
            chat_ids.len(),
            instruct_ids.as_ref().map_or(0, Vec::len),
            opts.language,
            opts.voice,
            opts.speaker.is_some(),
        )?;
        ensure!(
            prefill_len + opts.max_tokens <= MAX_TALKER_POS,
            "prompt ({prefill_len}) + max_tokens ({}) exceeds TTS context limit ({MAX_TALKER_POS})",
            opts.max_tokens
        );
        Ok(prefill_len)
    }

    /// Extract a reusable X-vector speaker embedding from 24 kHz mono PCM (`Base` models only).
    pub fn encode_speaker(&self, pcm_24k_mono: &[f32]) -> Result<SpeakerEmbedding> {
        ensure!(
            self.info.supports_voice_cloning,
            "model '{}' ({}) does not support X-vector voice cloning (use a Base checkpoint)",
            self.info.name,
            self.info.variant.as_str()
        );
        ensure!(
            pcm_24k_mono.iter().all(|v| v.is_finite()),
            "reference audio contains NaN/Inf samples"
        );
        let data = match &self.inner {
            BackendEngine::Cpu(e) => e.encode_speaker_24k(pcm_24k_mono)?,
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            BackendEngine::Metal(e) => e.encode_speaker_24k(pcm_24k_mono)?,
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            BackendEngine::Vulkan(e) => e.encode_speaker_24k(pcm_24k_mono)?,
            #[cfg(feature = "cuda")]
            BackendEngine::Cuda(e) => e.encode_speaker_24k(pcm_24k_mono)?,
        };
        Ok(SpeakerEmbedding {
            model_size: self.info.model_size.clone(),
            data,
        })
    }

    fn validate_and_tokenize(
        &self,
        text: &str,
        opts: &SynthesizeOptions<'_>,
    ) -> Result<(Vec<u32>, Option<Vec<u32>>)> {
        let trimmed = text.lines().collect::<Vec<_>>().join(" ");
        ensure!(!trimmed.trim().is_empty(), "text must not be empty");
        ensure!(opts.max_tokens > 0, "max_tokens must be > 0");
        ensure!(
            opts.temperature.is_finite() && opts.temperature >= 0.0,
            "temperature must be finite and >= 0.0"
        );
        ensure!(
            opts.top_p.is_finite() && opts.top_p > 0.0 && opts.top_p <= 1.0,
            "top_p must be in (0.0, 1.0]"
        );
        ensure!(
            opts.repetition_penalty.is_finite() && opts.repetition_penalty > 0.0,
            "repetition_penalty must be finite and > 0.0"
        );

        let lang_lower = opts.language.to_ascii_lowercase();
        if lang_lower != "auto"
            && !self
                .info
                .languages
                .iter()
                .any(|l| l.to_ascii_lowercase() == lang_lower)
        {
            bail!(
                "unsupported language '{}' (available: {})",
                opts.language,
                self.info.languages.join(", ")
            );
        }

        match self.info.variant {
            TtsModelType::Base => {
                if opts.voice.is_some() {
                    bail!("Base models have no preset voices; omit 'voice' and pass a SpeakerEmbedding");
                }
                if opts.instruct.is_some_and(|s| !s.trim().is_empty()) {
                    bail!("Base models do not support 'instruct' conditioning");
                }
                if let Some(spk) = opts.speaker {
                    ensure!(
                        spk.model_size == self.info.model_size,
                        "speaker embedding was encoded for model size '{}' but loaded model is '{}'",
                        spk.model_size,
                        self.info.model_size
                    );
                }
            }
            TtsModelType::CustomVoice => {
                if opts.speaker.is_some() {
                    bail!("CustomVoice models do not support reference voice cloning (use a Base checkpoint)");
                }
                let voice = opts.voice.ok_or_else(|| {
                    anyhow::anyhow!(
                        "CustomVoice model requires 'voice' (available: {})",
                        self.info.speakers.join(", ")
                    )
                })?;
                if !self
                    .info
                    .speakers
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case(voice))
                {
                    bail!(
                        "unknown speaker '{voice}' (available: {})",
                        self.info.speakers.join(", ")
                    );
                }
                if opts.instruct.is_some_and(|s| !s.trim().is_empty()) && !self.info.supports_instruct {
                    bail!(
                        "model '{}' ({} CustomVoice) does not support 'instruct' conditioning",
                        self.info.name,
                        self.info.model_size
                    );
                }
            }
        }

        let chat_ids = self.tokenizer.encode(&format_chat_text(&trimmed))?;
        let instruct_ids = opts
            .instruct
            .filter(|s| !s.trim().is_empty())
            .map(|s| self.tokenizer.encode(&format_instruct_text(s)))
            .transpose()?;
        Ok((chat_ids, instruct_ids))
    }

    /// Incrementally synthesize 24 kHz mono `f32` PCM chunks.
    /// Callback returns `Ok(true)` to continue, `Ok(false)` to stop (`StopReason::ConsumerClosed`).
    pub fn synthesize_stream<F>(
        &mut self,
        text: &str,
        opts: &SynthesizeOptions<'_>,
        on_chunk: F,
    ) -> Result<TtsTiming>
    where
        F: FnMut(&[f32]) -> Result<bool>,
    {
        let (chat_ids, instruct_ids) = self.validate_and_tokenize(text, opts)?;
        let prefill_len = expected_prefill_len(
            self.model_config(),
            chat_ids.len(),
            instruct_ids.as_ref().map_or(0, Vec::len),
            opts.language,
            opts.voice,
            opts.speaker.is_some(),
        )?;
        ensure!(
            prefill_len + opts.max_tokens <= MAX_TALKER_POS,
            "prompt ({prefill_len}) + max_tokens ({}) exceeds TTS context limit ({MAX_TALKER_POS})",
            opts.max_tokens
        );
        let req = Qwen3TtsRequest {
            chat_ids: &chat_ids,
            instruct_ids: instruct_ids.as_deref(),
            language: opts.language,
            preset_speaker: opts.voice,
            xvec_speaker: opts.speaker.map(SpeakerEmbedding::as_slice),
            max_tokens: opts.max_tokens,
            sampling: TtsSampleParams {
                temperature: opts.temperature,
                top_k: opts.top_k,
                top_p: opts.top_p,
                repetition_penalty: opts.repetition_penalty,
                repetition_window: 64,
            },
            seed: opts.seed,
            streaming_chunk_frames: opts.streaming_chunk_frames,
            deadline: opts.deadline,
            cancel: opts.cancel.as_deref(),
        };
        match &mut self.inner {
            BackendEngine::Cpu(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            BackendEngine::Metal(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            BackendEngine::Vulkan(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(feature = "cuda")]
            BackendEngine::Cuda(e) => e.synthesize_stream(&req, on_chunk),
        }
    }

    /// Convenience helper returning the complete buffered 24 kHz mono PCM waveform.
    pub fn synthesize(
        &mut self,
        text: &str,
        opts: &SynthesizeOptions<'_>,
    ) -> Result<(Vec<f32>, TtsTiming)> {
        let mut pcm = Vec::new();
        let tm = self.synthesize_stream(text, opts, |chunk| {
            pcm.extend_from_slice(chunk);
            Ok(true)
        })?;
        Ok((pcm, tm))
    }

    pub fn release(self) {
        drop(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_model_detects_base_and_custom_voice() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir_all(dir.path().join("speech_tokenizer"))?;
        std::fs::write(
            dir.path().join("speech_tokenizer/config.json"),
            r#"{"output_sample_rate":24000,"decoder_config":{"num_quantizers":16}}"#,
        )?;
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
              "model_type":"qwen3_tts",
              "tts_model_type":"base",
              "tts_model_size":"0b6",
              "talker_config":{
                "code_predictor_config":{"num_code_groups":16},
                "codec_language_id":{"english":2050,"chinese":2055}
              }
            }"#,
        )?;
        let info = inspect_model(dir.path())?.unwrap();
        assert_eq!(info.family, ModelFamily::Qwen3Tts12Hz);
        assert_eq!(info.variant, TtsModelType::Base);
        assert!(info.supports_voice_cloning);
        assert!(!info.supports_instruct);
        assert_eq!(info.sample_rate, 24_000);
        assert_eq!(info.default_quant, "q8_0");

        std::fs::write(
            dir.path().join("config.json"),
            r#"{
              "model_type":"qwen3_tts",
              "tts_model_type":"custom_voice",
              "tts_model_size":"1b7",
              "talker_config":{
                "code_predictor_config":{"num_code_groups":16},
                "codec_language_id":{"english":2050},
                "spk_id":{"ryan":3061,"vivian":3065}
              }
            }"#,
        )?;
        let info = inspect_model(dir.path())?.unwrap();
        assert_eq!(info.variant, TtsModelType::CustomVoice);
        assert!(!info.supports_voice_cloning);
        assert!(info.supports_instruct);
        assert_eq!(info.speakers, vec!["ryan", "vivian"]);
        Ok(())
    }
}
