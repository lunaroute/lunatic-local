//! Lean, embeddable Rust TTS library for **Qwen3-TTS-12Hz** (`0.6B` / `1.7B`, `Base` X-vector
//! voice cloning + `CustomVoice` preset speakers) with Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan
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
    /// Caramel-2 (Cloudy): flow-matching TTS, 48 kHz, two voices, BF16 safetensors.
    Caramel2,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3Tts12Hz => "qwen3_tts",
            Self::Caramel2 => "caramel2",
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
    // Caramel-2 directories carry `"model": "caramel-2"`; detection parses the config strictly so an
    // unsupported or malformed config fails here (proxy `--check`) instead of at load time.
    if cfg_txt.contains("\"caramel-2\"") && model::caramel::config::CaramelConfig::from_dir(dir).is_ok() {
        return Ok(Some(caramel_info(dir)));
    }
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

/// Static facts about a Caramel-2 checkpoint directory (no weights are read).
pub fn caramel_info(dir: &Path) -> ModelInfo {
    let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("caramel-2").to_string();
    ModelInfo {
        name,
        family: ModelFamily::Caramel2,
        arch: "caramel2",
        variant: TtsModelType::Caramel2,
        model_size: "1b1".to_string(),
        sample_rate: 48_000,
        languages: vec!["english".to_string()],
        speakers: model::caramel::CARAMEL_VOICES.iter().map(|s| s.to_string()).collect(),
        supports_voice_cloning: false,
        supports_instruct: true,
        supports_streaming: true,
        default_quant: "bf16",
    }
}

/// Tone names Caramel-2 accepts (`SynthesizeOptions::tone`).
pub fn caramel_tones() -> Vec<&'static str> {
    model::caramel::tone_names().collect()
}

/// Schedule names Caramel-2 accepts (`SynthesizeOptions::schedule`).
pub const CARAMEL_SCHEDULES: [&str; 4] = model::caramel::CARAMEL_SCHEDULES;
pub const CARAMEL_VOICES: [&str; 2] = model::caramel::CARAMEL_VOICES;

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
    /// Caramel-2 tone: `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`.
    pub tone: Option<&'a str>,
    /// Caramel-2 flow steps (`2..=64`; default 16).
    pub steps: Option<usize>,
    /// Caramel-2 parallel candidates (`1..=4`; default 4 for WAV, forced 1 when streaming).
    pub best_of: Option<usize>,
    /// Caramel-2 guidance schedule (`cosine125_180`, `cosine130_185`, `linear120_185`, `flat125`).
    pub schedule: Option<&'a str>,
    /// Caramel-2 streaming: one unmastered take in `streaming_chunk_frames` (25 Hz) chunks.
    pub unmastered_stream: bool,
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
            tone: None,
            steps: None,
            best_of: None,
            schedule: None,
            unmastered_stream: false,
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
    Caramel(CaramelBackend),
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    Metal(Box<model::qwen3_tts_gpu::Qwen3TtsMetal>),
    #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
    Vulkan(Box<model::qwen3_tts_vk::Qwen3TtsVulkan>),
    #[cfg(feature = "cuda")]
    Cuda(Box<cuda::Qwen3TtsCuda>),
}

/// The Caramel-2 engine: Metal on Apple Silicon (`gpu` feature), Vulkan on Linux `gpu` builds
/// (AMD RDNA / Intel Arc), NVIDIA CUDA (`cuda` feature), or the CPU engine elsewhere / when
/// `load_cpu` was requested.
pub enum CaramelBackend {
    Cpu(Box<model::caramel::cpu::CaramelCpu>),
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    Metal(Box<model::caramel_gpu::CaramelGpu>),
    #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
    Vulkan(Box<model::caramel_vk::CaramelVk>),
    #[cfg(feature = "cuda")]
    Cuda(Box<cuda::CaramelCuda>),
}

impl CaramelBackend {
    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu(_))
    }
    pub fn encode(&self, text: &str, tone: &str) -> Result<Vec<u32>> {
        match self {
            Self::Cpu(e) => model::caramel::cpu::CaramelCpu::encode(e, text, tone),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            Self::Metal(e) => model::caramel_gpu::CaramelGpu::encode(e, text, tone),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            Self::Vulkan(e) => model::caramel_vk::CaramelVk::encode(e, text, tone),
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.encode(text, tone),
        }
    }
    pub fn generate(&mut self, req: &model::caramel::cpu::CaramelRequest) -> Result<model::caramel::cpu::CaramelResult> {
        match self {
            Self::Cpu(e) => model::caramel::cpu::CaramelCpu::generate(e, req),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            Self::Metal(e) => model::caramel_gpu::CaramelGpu::generate(e, req),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            Self::Vulkan(e) => model::caramel_vk::CaramelVk::generate(e, req),
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.generate(req),
        }
    }
    pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &model::caramel::cpu::CaramelRequest, on_chunk: F) -> Result<model::caramel::cpu::CaramelResult> {
        match self {
            Self::Cpu(e) => model::caramel::cpu::CaramelCpu::stream(e, req, on_chunk),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            Self::Metal(e) => model::caramel_gpu::CaramelGpu::stream(e, req, on_chunk),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            Self::Vulkan(e) => model::caramel_vk::CaramelVk::stream(e, req, on_chunk),
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.stream(req, on_chunk),
        }
    }
}

/// Loaded Qwen3-TTS / Caramel-2 engine (one instance per loaded checkpoint).
pub struct TtsEngine {
    info: ModelInfo,
    tokenizer: tokenizer::Tokenizer,
    inner: BackendEngine,
}

impl TtsEngine {
    /// Load the pure-CPU FP32 reference oracle (works on all platforms without GPU features).
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported TTS model in {} (expected qwen3_tts or caramel-2)", dir.display()))?;
        if info.family == ModelFamily::Caramel2 {
            let engine = model::caramel::cpu::CaramelCpu::load(dir)?;
            return Ok(Self { info, tokenizer: tokenizer::Tokenizer::from_hf_dir(dir)?, inner: BackendEngine::Caramel(CaramelBackend::Cpu(Box::new(engine))) });
        }
        let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
        let engine = Qwen3TtsCpu::load(dir)?;
        Ok(Self {
            info,
            tokenizer: tok,
            inner: BackendEngine::Cpu(Box::new(engine)),
        })
    }

    /// Load a Caramel-2 checkpoint (Metal on Apple Silicon, CUDA on NVIDIA GPUs, else the CPU engine);
    /// `quant` must be `bf16`/`f16` or None (weights are used as stored).
    fn load_caramel(dir: &Path, info: ModelInfo, quant: Option<&str>, device: Option<usize>) -> Result<Self> {
        if let Some(q) = quant.filter(|q| *q != "bf16" && *q != "f16") {
            bail!("Caramel-2 loads its BF16 safetensors as stored; quantisation '{q}' is not supported");
        }
        let tok = tokenizer::Tokenizer::from_hf_dir(dir)?;
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        {
            let _ = device;
            let gpu = vk::Gpu::new()?;
            let engine = model::caramel_gpu::CaramelGpu::load(gpu, dir)?;
            return Ok(Self { info, tokenizer: tok, inner: BackendEngine::Caramel(CaramelBackend::Metal(Box::new(engine))) });
        }
        #[cfg(all(feature = "cuda", not(all(feature = "gpu", target_os = "macos"))))]
        {
            let engine = cuda::CaramelCuda::load(dir, device)?;
            return Ok(Self { info, tokenizer: tok, inner: BackendEngine::Caramel(CaramelBackend::Cuda(Box::new(engine))) });
        }
        #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
        {
            let _ = device;
            let gpu = vk::Gpu::new()?;
            let engine = model::caramel_vk::CaramelVk::load(gpu, dir)?;
            return Ok(Self { info, tokenizer: tok, inner: BackendEngine::Caramel(CaramelBackend::Vulkan(Box::new(engine))) });
        }
        #[cfg(not(any(all(feature = "gpu", target_os = "macos"), all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")), feature = "cuda")))]
        {
            let _ = device;
            let engine = model::caramel::cpu::CaramelCpu::load(dir)?;
            Ok(Self { info, tokenizer: tok, inner: BackendEngine::Caramel(CaramelBackend::Cpu(Box::new(engine))) })
        }
    }

    /// Load the native GPU TTS engine (Apple Silicon Metal on macOS, AMD RDNA / Intel Arc Vulkan or NVIDIA CUDA on Linux).
    pub fn load(dir: &Path, quant: Option<&str>, _device: Option<usize>) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported TTS model in {} (expected qwen3_tts or caramel-2)", dir.display()))?;
        if info.family == ModelFamily::Caramel2 {
            return Self::load_caramel(dir, info, quant, _device);
        }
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
                "native GPU TTS acceleration requires Apple Silicon Metal (macOS), AMD RDNA / Intel Arc Vulkan (Linux) \
                 or NVIDIA CUDA (Linux); use TtsEngine::load_cpu for the CPU FP32 oracle"
            )
        }
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn is_cpu(&self) -> bool {
        match &self.inner {
            BackendEngine::Cpu(_) => true,
            BackendEngine::Caramel(c) => c.is_cpu(),
            _ => false,
        }
    }

    fn is_caramel(&self) -> bool {
        self.info.family == ModelFamily::Caramel2
    }

    fn caramel_backend(&self) -> &CaramelBackend {
        match &self.inner {
            BackendEngine::Caramel(c) => c,
            _ => unreachable!("caramel engine expected"),
        }
    }

    fn caramel_engine(&mut self) -> &mut CaramelBackend {
        match &mut self.inner {
            BackendEngine::Caramel(c) => c,
            _ => unreachable!("caramel engine expected"),
        }
    }

    fn model_config(&self) -> &Qwen3TtsConfig {
        match &self.inner {
            BackendEngine::Caramel(_) => unreachable!("caramel models have no Qwen3-TTS config"),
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
        if self.is_caramel() {
            self.validate_caramel(text, opts)?;
            return Ok(0);
        }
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
            !self.is_caramel(),
            "Caramel-2 has two fixed voices and does not clone voices; omit ref_audio"
        );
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
            BackendEngine::Caramel(_) => bail!("Caramel-2 has two fixed voices and does not clone voices"),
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
            TtsModelType::Caramel2 => return Ok((Vec::new(), None)),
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
        if self.is_caramel() {
            return self.caramel_synthesize_stream(text, opts, on_chunk);
        }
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
            BackendEngine::Caramel(_) => unreachable!("caramel requests are routed before tokenization"),
            BackendEngine::Cpu(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            BackendEngine::Metal(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
            BackendEngine::Vulkan(e) => e.synthesize_stream(&req, on_chunk),
            #[cfg(feature = "cuda")]
            BackendEngine::Cuda(e) => e.synthesize_stream(&req, on_chunk),
        }
    }

    /// Caramel-2 path of [`Self::synthesize_stream`]: validates the request, encodes the text,
    /// runs `generate` (mastered, scored) or the unmastered streaming take, and reports timing.
    /// Caramel-2 request validation (no generation): names, limits, text rules and token budget.
    pub fn validate_caramel(&self, text: &str, opts: &SynthesizeOptions<'_>) -> Result<()> {
        self.caramel_request_parts(text, opts).map(|_| ())
    }

    /// Validated Caramel-2 request pieces: (voice index, token ids, tone, steps, best_of, schedule).
    #[allow(clippy::type_complexity)]
    fn caramel_request_parts(&self, text: &str, opts: &SynthesizeOptions<'_>) -> Result<(usize, Vec<u32>, &'static str, usize, usize, &'static str)> {
        // The SentencePiece BPE merge loop is quadratic in a word's length; cap the text up front.
        ensure!(text.chars().count() <= 4000, "Caramel-2 accepts at most 4000 characters per request");
        let tone_name = match (opts.tone, opts.instruct) {
            (Some(t), _) => Some(t),
            (None, Some(i)) if !i.trim().is_empty() => Some(i),
            _ => None,
        };
        let tone_name = tone_name.unwrap_or("normal");
        let tone = model::caramel::CARAMEL_TONES.iter().find(|(n, _)| *n == tone_name).map(|(n, _)| *n)
            .with_context(|| format!("unknown tone '{tone_name}' (available: {})", caramel_tones().join(", ")))?;
        ensure!(opts.language.eq_ignore_ascii_case("auto") || opts.language.eq_ignore_ascii_case("en") || opts.language.eq_ignore_ascii_case("english"), "Caramel-2 speaks English only");
        ensure!(opts.speaker.is_none(), "Caramel-2 has two fixed voices and does not clone voices; omit the speaker embedding");
        let voice_name = opts.voice.map(str::trim).filter(|v| !v.is_empty()).unwrap_or(model::caramel::CARAMEL_VOICES[0]);
        let voice = model::caramel::CARAMEL_VOICES.iter().position(|v| *v == voice_name).with_context(|| {
            format!("unknown voice '{voice_name}' (available: {})", model::caramel::CARAMEL_VOICES.join(", "))
        })?;
        let schedule = opts.schedule.unwrap_or("cosine125_180");
        let schedule = CARAMEL_SCHEDULES.iter().find(|s| **s == schedule).copied()
            .with_context(|| format!("unknown schedule '{schedule}' (available: {})", CARAMEL_SCHEDULES.join(", ")))?;
        let steps = opts.steps.unwrap_or(if opts.unmastered_stream { 7 } else { 16 });
        ensure!((2..=64).contains(&steps), "steps must be in 2..=64, got {steps}");
        let best_of = match opts.best_of {
            Some(n) if !(1..=4).contains(&n) => bail!("best_of must be in 1..=4, got {n}"),
            Some(n) if opts.unmastered_stream && n != 1 => n.min(1),
            Some(n) => n,
            None => 4,
        };
        // Caramel-2 generates from seeded noise; Qwen3-TTS sampling controls do not apply.
        ensure!(
            opts.temperature == 0.6 && opts.top_k == 25 && opts.top_p == 0.9 && opts.repetition_penalty == 1.5,
            "temperature, top_k, top_p and repetition_penalty are not supported by Caramel-2 (generation uses seeded noise); omit them"
        );
        let ids = self.caramel_backend().encode(text, tone)?;
        ensure!(ids.len() <= 256, "text of {} tokens exceeds the 256-token Caramel-2 limit", ids.len());
        ensure!(opts.max_tokens <= 4096, "max_tokens {} exceeds the Caramel-2 patch cap (4096)", opts.max_tokens);
        Ok((voice, ids, tone, steps, best_of, schedule))
    }

    /// Caramel-2 path of [`Self::synthesize_stream`]: validates the request, encodes the text,
    /// runs `generate` (mastered, scored) or the unmastered streaming take, and reports timing.
    fn caramel_synthesize_stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, text: &str, opts: &SynthesizeOptions<'_>, mut on_chunk: F) -> Result<TtsTiming> {
        use model::caramel::cpu::{CaramelRequest, CaramelStop};
        let (voice, ids, tone, steps, best_of, schedule) = self.caramel_request_parts(text, opts)?;
        let req = CaramelRequest {
            text_ids: ids,
            voice,
            seed: opts.seed,
            steps,
            best_of,
            schedule: schedule.to_string(),
            max_patches: opts.max_tokens.min(4096),
            chunk_frames: opts.streaming_chunk_frames.max(4) & !3,
            deadline: opts.deadline,
            cancel: opts.cancel.clone(),
        };
        let _ = tone;
        let t0 = std::time::Instant::now();
        let (tm, frames, stop) = if opts.unmastered_stream {
            let mut frames = 0usize;
            let res = self.caramel_engine().stream(&req, |chunk| {
                frames += chunk.len() / 1920;
                on_chunk(chunk)
            })?;
            (res.timing, frames, res.stop)
        } else {
            let res = self.caramel_engine().generate(&req)?;
            let keep = on_chunk(&res.pcm)?;
            (res.timing, res.pcm.len() / 1920, if keep { res.stop } else { CaramelStop::ConsumerClosed })
        };
        // The shared timing helpers count 1920 samples per frame (25 Hz frames at 48 kHz).
        Ok(TtsTiming {
            ttfa_ms: if opts.unmastered_stream { tm.ttfa_ms } else { t0.elapsed().as_secs_f64() * 1e3 },
            prep_ms: tm.prep_ms,
            prefill_ms: tm.prefill_ms,
            talker_ms: tm.lm_ms,
            predictor_ms: tm.flow_ms,
            vocoder_ms: tm.vocoder_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
            prefix_cache_hit_tokens: 0,
            frames,
            sample_rate: 48_000,
            stop_reason: match stop {
                CaramelStop::Eos => StopReason::Eos,
                CaramelStop::MaxPatches => StopReason::MaxTokens,
                CaramelStop::Cancelled | CaramelStop::Deadline | CaramelStop::ConsumerClosed => StopReason::Cancelled,
            },
            eos_hit: stop == CaramelStop::Eos,
        })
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
