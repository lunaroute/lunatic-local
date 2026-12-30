//! Lean, embeddable Rust ASR library for **Cohere Transcribe 2.0**, **NVIDIA Nemotron 3.5 ASR**,
//! and **OpenAI Whisper Large v3 / v3-Turbo** across x86_64 CPU (Cohere Nano/Full & Whisper), Apple Silicon Metal,
//! Linux Vulkan (AMD RDNA / Intel Arc), and NVIDIA CUDA — without pulling in `tokio`, `hyper`, or
//! the CLI HTTP server.
//!
//! # Supported Platforms & Features
//! - **x86_64 CPU (`--no-default-features`):** Cohere Transcribe 2.0 (Nano / Full) and OpenAI
//!   Whisper Large v3 / v3 Turbo on CPU with AVX2/FMA/AVX-512 dispatch and scalar fallback
//!   (`AsrEngine::load_cpu` or automatic fallback when no ASR-capable GPU is present).
//! - **macOS (Apple Silicon `aarch64`, macOS 15+):** `default-features = false, features = ["metal"]`
//!   (or default `gpu` feature). Compiles embedded MSL shaders at runtime; no Xcode Metal CLI needed.
//! - **Linux (`x86_64`, AMD RDNA / Intel Arc):** `features = ["vulkan"]` (or default `gpu`).
//! - **Linux (`x86_64` / `aarch64` DGX Spark, NVIDIA):** `features = ["cuda"]` (or `["vulkan", "cuda"]`).

use anyhow::{bail, Context, Result};
use std::path::Path;

pub mod diar;
pub mod stream;
pub mod voice_id;
pub use voice_id::{
    inspect_speaker_model, measure_speech_ms, resolve_operating_point, validate_candidates_json,
    CandidateProfile, CandidateSource, MatchOverrides, RecognitionOutcome, RecognitionResult,
    SpeakerEmbedding, SpeakerEmbeddingEngine, SpeakerModelInfo, SpeakerRecognizer, VoiceIdError,
    VoiceIdErrorCode,
};
pub use diar::{
    assign_speakers, diarization_support, is_diarizer_dir, speaker_letter, speaker_turns, DiarOptions, DiarResult, DiarTiming,
    Segment, Turn,
};
#[cfg(any(feature = "cuda", feature = "gpu"))]
pub use diar::Diarizer;
pub use stream::{join_words, AsrStream, StreamConfig, StreamUpdate};

pub use model::cohere_asr::{
    align_word_timestamps_dtw, estimate_word_timestamps, is_cjk_char, CohereQuant, CohereTiming,
    WeightFmt, WordTimestamp,
};
pub use model::cohere_audio::{decode_audio_16k_mono, decode_wav_16k_mono, load_wav_16k_mono, SAMPLE_RATE};
pub use model::silero_vad::{discover_vad_model, SileroVad, VadFiltered, VadOptions, VadSegment};
pub use model::whisper::WhisperFilterOptions;
use model::cohere_asr::CohereAsrConfig;
use model::whisper::WhisperConfig;
use model::whisper_cpu::WhisperCpu;

/// Alias for per-utterance transcription timing & word timestamps.
pub type TranscribeTiming = CohereTiming;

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
    /// Device index within its backend (pass to [`AsrEngine::load`] as `device`).
    pub id: usize,
    pub name: String,
    pub backend: BackendKind,
    pub is_integrated: bool,
    /// Usable GPU memory in bytes (Metal recommended working set, CUDA VRAM, or Vulkan device-local heap).
    pub memory_bytes: u64,
}

/// Enumerate ASR-capable devices across enabled backends. Vulkan loads physical device zero;
/// only CUDA accepts a device ordinal in [`AsrEngine::load`].
pub fn devices() -> Vec<DeviceInfo> {
    let mut out = Vec::new();
    #[allow(unused_mut)]
    let mut has_cuda_nvidia = false;

    #[cfg(feature = "cuda")]
    {
        if let Ok(count) = cuda::runtime::Device::count() {
            for i in 0..count {
                if let Ok(dev) = cuda::runtime::Device::get(i) {
                    let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {i}"));
                    let is_integrated = dev.is_integrated().unwrap_or(false)
                        || matches!(dev.compute_capability(), Ok((12, 1)));
                    let memory_bytes = dev.total_mem().unwrap_or(0) as u64;
                    has_cuda_nvidia = true;
                    out.push(DeviceInfo {
                        id: i,
                        name,
                        backend: BackendKind::Cuda,
                        is_integrated,
                        memory_bytes,
                    });
                }
            }
        }
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        let _ = has_cuda_nvidia;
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
        if let Ok(vk_devs) = vk::enumerate_devices() {
            for (idx, d) in vk_devs.into_iter().enumerate() {
                if !d.supports_asr || d.device_type == vk::VkDeviceKind::Cpu {
                    continue;
                }
                if d.vendor_id == 0x10de && has_cuda_nvidia {
                    continue;
                }
                let is_integrated = d.device_type == vk::VkDeviceKind::Integrated;
                let memory_bytes = if is_integrated {
                    d.device_local_bytes.max(d.host_visible_bytes)
                } else {
                    d.device_local_bytes
                };
                out.push(DeviceInfo {
                    id: idx,
                    name: d.name,
                    backend: BackendKind::Vulkan,
                    is_integrated,
                    memory_bytes,
                });
            }
        }
    }

    out
}

/// Supported ASR model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    CohereTranscribe,
    NemotronAsr,
    NemotronTranscribe30B,
    Whisper,
    TinyAsr,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CohereTranscribe => "cohere_asr_v2",
            Self::NemotronAsr => "nemotron3_5_asr",
            Self::NemotronTranscribe30B => "nemotron_h_moe_transcribe",
            Self::Whisper => "whisper",
            Self::TinyAsr => "tinyasr",
        }
    }
}

/// Word timestamp accuracy level provided by an ASR model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampQuality {
    /// Model-aligned timestamps (cross-attention DTW on Cohere, TDT frame durations on Nemotron).
    Exact,
    /// Character-proportional fallback timestamps over chunk duration.
    Estimated,
}

impl TimestampQuality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Estimated => "estimated",
        }
    }
}

/// Static capability metadata for a detected ASR model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub family: ModelFamily,
    pub arch: &'static str,
    pub languages: &'static [&'static str],
    pub supports_streaming: bool,
    pub timestamps: TimestampQuality,
    pub supports_translate: bool,
    pub default_quant: &'static str,
}

pub const COHERE_LANGUAGES: &[&str] = &[
    "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar",
];

pub const NEMOTRON_LANGUAGES: &[&str] = &["en"];

pub const NEMOTRON35_TRANSCRIBE_LANGUAGES: &[&str] = &[
    "en", "ar", "zh", "fr", "de", "hi", "it", "ja", "es", "ko", "pt", "ru", "th", "hy", "no", "bg",
    "hr", "cs", "da", "nl", "et", "fi", "el", "he", "hu", "id", "lv", "lt", "mt", "ta", "bn", "pl",
    "ro", "sk", "sl", "sv", "tr", "tl", "uk", "vi",
];

pub const WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
    "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
    "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
];

/// Inspect a HuggingFace checkpoint directory (`config.json`) or a TinyASR `.tzf`/`.tzf.gz`
/// pack file/directory and return its [`ModelInfo`] without loading weights.
pub fn inspect_model(dir: &Path) -> Result<Option<ModelInfo>> {
    if let Some(layout) = model::tinyasr::discover_tinyasr(dir)? {
        return Ok(Some(ModelInfo {
            name: layout.name,
            family: ModelFamily::TinyAsr,
            arch: "tinyasr",
            languages: model::tinyasr::TINYASR_LANGUAGES,
            supports_streaming: true,
            timestamps: TimestampQuality::Exact,
            supports_translate: false,
            default_quant: "int4",
        }));
    }
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("asr-model")
        .to_string();
    if model::nemotron_transcribe::resolve_nemotron35_transcribe_paths(dir)?.is_some() {
        return Ok(Some(ModelInfo {
            name,
            family: ModelFamily::NemotronTranscribe30B,
            arch: "nemotron_h_moe_transcribe",
            languages: NEMOTRON35_TRANSCRIBE_LANGUAGES,
            supports_streaming: false,
            timestamps: TimestampQuality::Estimated,
            supports_translate: true,
            default_quant: "f16",
        }));
    }
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let cfg_txt = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;

    if cfg_txt.contains("\"cohere_asr_v2\"") {
        Ok(Some(ModelInfo {
            name,
            family: ModelFamily::CohereTranscribe,
            arch: "cohere_asr_v2",
            languages: COHERE_LANGUAGES,
            supports_streaming: true,
            timestamps: TimestampQuality::Exact,
            supports_translate: false,
            default_quant: "hybrid",
        }))
    } else if cfg_txt.contains("\"nemotron3_5_asr\"") || cfg_txt.contains("\"nemotron_asr_streaming\"") {
        Ok(Some(ModelInfo {
            name,
            family: ModelFamily::NemotronAsr,
            arch: "nemotron3_5_asr",
            languages: NEMOTRON_LANGUAGES,
            supports_streaming: true,
            timestamps: TimestampQuality::Exact,
            supports_translate: false,
            default_quant: "q4_1",
        }))
    } else if cfg_txt.contains("\"whisper\"") {
        let cfg = model::whisper::WhisperConfig::from_dir(dir)?;
        // Large v3 Turbo accepts the task token but was not trained for translation.
        let turbo = cfg.d_model == 1280 && cfg.dec_layers == 4;
        Ok(Some(ModelInfo {
            name,
            family: ModelFamily::Whisper,
            arch: "whisper",
            languages: WHISPER_LANGUAGES,
            supports_streaming: true,
            timestamps: TimestampQuality::Estimated,
            supports_translate: !turbo,
            default_quant: "hybrid",
        }))
    } else {
        Ok(None)
    }
}

/// ASR task mode (Whisper Large v3, not Turbo, supports translation to English).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    #[default]
    Transcribe,
    Translate,
}

impl Task {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }

    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "transcribe" => Ok(Self::Transcribe),
            "translate" => Ok(Self::Translate),
            other => bail!("unknown ASR task '{other}' (expected 'transcribe' or 'translate')"),
        }
    }
}

/// Options for [`AsrEngine::transcribe`].
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// ISO-639-1 language code (e.g. `"en"`, `"zh"`), or `None` for auto-detect.
    pub language: Option<String>,
    /// `"transcribe"` (default) or `"translate"` (Whisper Large v3, not Turbo, to English).
    pub task: Task,
    /// Cohere Transcribe 2.0 mode: `"verbatim"` (default) or `"clean"`.
    pub mode: String,
    /// Cohere Transcribe 2.0 punctuation/capitalization flag (default `true`).
    pub punctuation: bool,
    /// Maximum generated tokens per audio chunk (default `448`).
    pub max_tokens: usize,
    /// Whisper built-in silence & hallucination-loop suppression thresholds.
    pub whisper_filter: WhisperFilterOptions,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            task: Task::Transcribe,
            mode: "verbatim".to_string(),
            punctuation: true,
            max_tokens: 448,
            whisper_filter: WhisperFilterOptions::default(),
        }
    }
}

enum BackendEngine {
    CohereCpu(model::cohere_asr_cpu::CohereAsrCpu),
    WhisperCpu(model::whisper_cpu::WhisperCpu),
    TinyAsr(model::tinyasr::TinyAsrEngine),
    #[cfg(feature = "cuda")]
    CohereCuda(cuda::CohereAsrCuda),
    #[cfg(feature = "cuda")]
    NemotronCuda(cuda::NemotronAsrCuda),
    #[cfg(feature = "cuda")]
    NemotronTranscribe30BCuda(cuda::Nemotron35TranscribeCuda),
    #[cfg(feature = "cuda")]
    WhisperCuda(cuda::WhisperCuda),
    // Field order matters: drop the model and its buffers before dropping `vk::Gpu`.
    #[cfg(feature = "gpu")]
    Cohere(model::cohere_asr_gpu::CohereAsrGpu, vk::Gpu),
    #[cfg(feature = "gpu")]
    Nemotron(model::nemotron_asr_gpu::NemotronAsrGpu, vk::Gpu),
    #[cfg(feature = "gpu")]
    Whisper(model::whisper_gpu::WhisperGpu, vk::Gpu),
    #[cfg(feature = "gpu")]
    NemotronTranscribe30BGpu(model::nemotron_transcribe_gpu::NemotronTranscribeGpu, vk::Gpu),
}

/// Loaded GPU ASR engine (one instance per loaded model).
///
/// Dropping `AsrEngine` (or calling [`AsrEngine::release`]) frees all GPU weight/scratch buffers
/// and releases the underlying Metal / Vulkan / CUDA handles.
pub struct AsrEngine {
    info: ModelInfo,
    inner: BackendEngine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutoChoice {
    Cuda,
    Gpu,
    Cpu,
    Unsupported,
}

fn choose_auto_backend(
    family: ModelFamily,
    cpu_compatible: bool,
    cuda_ready: bool,
    gpu_ready: bool,
) -> AutoChoice {
    if family == ModelFamily::TinyAsr {
        return AutoChoice::Cpu;
    }
    if cuda_ready {
        return AutoChoice::Cuda;
    }
    if gpu_ready {
        return AutoChoice::Gpu;
    }
    if matches!(family, ModelFamily::CohereTranscribe | ModelFamily::Whisper) && cpu_compatible {
        AutoChoice::Cpu
    } else {
        AutoChoice::Unsupported
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn select_cuda_ordinal(caps: &[Option<(i32, i32)>], env: Option<&str>) -> Option<usize> {
    let supported =
        |cc: Option<(i32, i32)>| matches!(cc, Some((8, 6)) | Some((8, 9)) | Some((12, 0)) | Some((12, 1)));
    if let Some(raw) = env {
        let ord: usize = raw.trim().parse().ok()?;
        return (ord < caps.len() && supported(caps[ord])).then_some(ord);
    }
    caps.iter().position(|cc| supported(*cc))
}

#[cfg(feature = "cuda")]
pub(crate) fn cuda_asr_device() -> Option<usize> {
    let count = cuda::runtime::Device::count().ok()?;
    let mut caps = Vec::with_capacity(count);
    let mut devices = Vec::with_capacity(count);
    for i in 0..count {
        match cuda::runtime::Device::get(i) {
            Ok(dev) => {
                caps.push(dev.compute_capability().ok());
                devices.push(Some(dev));
            }
            Err(_) => {
                caps.push(None);
                devices.push(None);
            }
        }
    }
    let env = std::env::var("LUNATIC_CUDA_DEVICE").ok();
    let ord = select_cuda_ordinal(&caps, env.as_deref())?;
    let dev = devices.get(ord).and_then(|d| d.as_ref())?;
    cuda::runtime::Context::primary(dev).ok().map(|_| ord)
}

#[cfg(feature = "gpu")]
fn gpu_asr_available() -> bool {
    match vk::Gpu::new() {
        Ok(gpu) => {
            #[cfg(target_os = "macos")]
            {
                let _ = gpu;
                true
            }
            #[cfg(not(target_os = "macos"))]
            {
                gpu.supports_asr()
            }
        }
        Err(_) => false,
    }
}

#[cfg(feature = "cuda")]
fn load_cuda_engine(
    info: &ModelInfo,
    dir: &Path,
    quant_s: &str,
    device: Option<usize>,
) -> Result<BackendEngine> {
    Ok(match info.family {
        ModelFamily::CohereTranscribe => {
            let q = CohereQuant::from_str(quant_s)?;
            BackendEngine::CohereCuda(cuda::CohereAsrCuda::load(dir, q, device)?)
        }
        ModelFamily::NemotronAsr => {
            let q = WeightFmt::from_str(quant_s)?;
            BackendEngine::NemotronCuda(cuda::NemotronAsrCuda::load(dir, q, device)?)
        }
        ModelFamily::NemotronTranscribe30B => {
            let q = WeightFmt::from_str(quant_s)?;
            BackendEngine::NemotronTranscribe30BCuda(cuda::Nemotron35TranscribeCuda::load(dir, q, device)?)
        }
        ModelFamily::Whisper => {
            let q = CohereQuant::from_str(quant_s)?;
            BackendEngine::WhisperCuda(cuda::WhisperCuda::load(dir, q, device)?)
        }
        ModelFamily::TinyAsr => {
            bail!("TinyASR runs on CPU only (omit --device or pass --device cpu)")
        }
    })
}

#[cfg(feature = "gpu")]
fn load_vulkan_engine(info: &ModelInfo, dir: &Path, quant_s: &str) -> Result<BackendEngine> {
    if info.family == ModelFamily::TinyAsr {
        bail!("TinyASR runs on CPU only (omit --device or pass --device cpu)");
    }
    let gpu = vk::Gpu::new()?;
    Ok(match info.family {
        ModelFamily::CohereTranscribe => {
            let q = CohereQuant::from_str(quant_s)?;
            BackendEngine::Cohere(model::cohere_asr_gpu::CohereAsrGpu::load(&gpu, dir, q)?, gpu)
        }
        ModelFamily::NemotronAsr => {
            let q = WeightFmt::from_str(quant_s)?;
            BackendEngine::Nemotron(model::nemotron_asr_gpu::NemotronAsrGpu::load(&gpu, dir, q)?, gpu)
        }
        ModelFamily::NemotronTranscribe30B => {
            let q = WeightFmt::from_str(quant_s)?;
            let eng = model::nemotron_transcribe_gpu::NemotronTranscribeGpu::load(&gpu, dir, q)?;
            BackendEngine::NemotronTranscribe30BGpu(eng, gpu)
        }
        ModelFamily::Whisper => {
            let q = CohereQuant::from_str(quant_s)?;
            BackendEngine::Whisper(model::whisper_gpu::WhisperGpu::load(&gpu, dir, q)?, gpu)
        }
        ModelFamily::TinyAsr => unreachable!(),
    })
}

fn check_tinyasr_quant(quant_s: &str) -> Result<()> {
    if quant_s.eq_ignore_ascii_case("int4") || quant_s.eq_ignore_ascii_case("auto") {
        Ok(())
    } else {
        bail!("TinyASR uses pre-quantized int4 .tzf packs; unsupported --quant '{quant_s}' (use int4 or omit --quant)")
    }
}

impl AsrEngine {
    /// Load the CPU engine explicitly (any architecture; AVX2/AVX-512 dispatched when
    /// available). Supports `cohere_asr_v2`, `whisper`, and `tinyasr` checkpoints.
    pub fn load_cpu(dir: &Path, quant: Option<&str>) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported ASR model in {} (expected cohere_asr_v2, whisper, or tinyasr)", dir.display()))?;
        let quant_s = quant.unwrap_or(info.default_quant);
        if info.family == ModelFamily::TinyAsr {
            check_tinyasr_quant(quant_s)?;
            return Ok(Self {
                info,
                inner: BackendEngine::TinyAsr(model::tinyasr::TinyAsrEngine::load(dir)?),
            });
        }
        let q = CohereQuant::from_str(quant_s)?;
        let inner = match info.family {
            ModelFamily::CohereTranscribe => {
                BackendEngine::CohereCpu(model::cohere_asr_cpu::CohereAsrCpu::load(dir, q)?)
            }
            ModelFamily::Whisper => BackendEngine::WhisperCpu(WhisperCpu::load(dir, q)?),
            other => bail!(
                "CPU backend supports Cohere Transcribe 2.0, Whisper, and TinyASR only (got {})",
                other.as_str()
            ),
        };
        Ok(Self { info, inner })
    }

    /// Load an ASR model directory (`cohere_asr_v2`, `nemotron3_5_asr`, `nemotron_h_moe_transcribe`,
    /// or `whisper`).
    ///
    /// - `quant`: optional quantization preset (e.g. `"hybrid"`, `"q4_1"`, `"q8_0"`, `"f16"`).
    ///   Defaults to [`ModelInfo::default_quant`].
    /// - `device`: optional CUDA device ordinal (or `None` to auto-select). With `None`, a
    ///   capable GPU is preflighted first; validated Cohere Nano/Full and standard Whisper
    ///   geometries fall back to the CPU engine when none is usable. An explicit ordinal never
    ///   falls back to CPU.
    pub fn load(dir: &Path, quant: Option<&str>, device: Option<usize>) -> Result<Self> {
        let info = inspect_model(dir)?
            .with_context(|| format!("unsupported ASR model in {} (expected cohere_asr_v2, nemotron3_5_asr, nemotron_h_moe_transcribe, or whisper)", dir.display()))?;
        let quant_s = quant.unwrap_or(info.default_quant);

        if let Some(d) = device {
            #[cfg(feature = "cuda")]
            if cuda::runtime::Device::count().unwrap_or(0) > 0
                || !cfg!(feature = "gpu")
                || std::env::var_os("LUNATIC_CUDA_DEVICE").is_some()
            {
                let inner = load_cuda_engine(&info, dir, quant_s, Some(d))?;
                return Ok(Self { info, inner });
            }
            #[cfg(feature = "gpu")]
            {
                if d != 0 {
                    bail!("device {d} not found: Metal and Vulkan support only device 0");
                }
                let inner = load_vulkan_engine(&info, dir, quant_s)?;
                return Ok(Self { info, inner });
            }
            #[cfg(not(any(feature = "cuda", feature = "gpu")))]
            {
                let _ = d;
                bail!("explicit GPU device requested but lunatic-asr was built without a GPU backend; use --device cpu");
            }
        }

        #[cfg(feature = "cuda")]
        let cuda_device = cuda_asr_device();
        #[cfg(not(feature = "cuda"))]
        let cuda_device: Option<usize> = None;
        let cuda_ready = cuda_device.is_some();
        #[cfg(feature = "gpu")]
        let gpu_ready = gpu_asr_available();
        #[cfg(not(feature = "gpu"))]
        let gpu_ready = false;
        let cpu_compatible = match info.family {
            ModelFamily::CohereTranscribe => match CohereAsrConfig::from_dir(dir) {
                Ok(cfg) => model::cohere_asr_cpu::CohereAsrCpu::supports_auto_fallback(&cfg),
                Err(_) => false,
            },
            ModelFamily::Whisper => match WhisperConfig::from_dir(dir) {
                Ok(cfg) => model::whisper_cpu::supports_auto_fallback(&cfg),
                Err(_) => false,
            },
            _ => false,
        };
        match choose_auto_backend(info.family, cpu_compatible, cuda_ready, gpu_ready) {
            AutoChoice::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    let inner = load_cuda_engine(&info, dir, quant_s, cuda_device)?;
                    return Ok(Self { info, inner });
                }
                #[cfg(not(feature = "cuda"))]
                unreachable!()
            }
            AutoChoice::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    let inner = load_vulkan_engine(&info, dir, quant_s)?;
                    return Ok(Self { info, inner });
                }
                #[cfg(not(feature = "gpu"))]
                unreachable!()
            }
            AutoChoice::Cpu => {
                if info.family == ModelFamily::TinyAsr {
                    check_tinyasr_quant(quant_s)?;
                    return Ok(Self {
                        info,
                        inner: BackendEngine::TinyAsr(model::tinyasr::TinyAsrEngine::load(dir)?),
                    });
                }
                let q = CohereQuant::from_str(quant_s)?;
                let inner = match info.family {
                    ModelFamily::CohereTranscribe => {
                        BackendEngine::CohereCpu(model::cohere_asr_cpu::CohereAsrCpu::load(dir, q)?)
                    }
                    ModelFamily::Whisper => BackendEngine::WhisperCpu(WhisperCpu::load(dir, q)?),
                    other => bail!(
                        "CPU backend supports Cohere Transcribe 2.0, Whisper, and TinyASR only (got {})",
                        other.as_str()
                    ),
                };
                Ok(Self { info, inner })
            }
            AutoChoice::Unsupported => {
                if info.family == ModelFamily::CohereTranscribe {
                    bail!(
                        "no ASR-capable GPU available for Cohere Transcribe 2.0; CPU auto-fallback is validated only for Cohere Transcribe 2.0 Nano and Full — pass --device cpu (or call AsrEngine::load_cpu) to force the CPU engine"
                    );
                }
                if info.family == ModelFamily::Whisper {
                    bail!(
                        "no ASR-capable GPU available for Whisper ({}); CPU auto-fallback is validated for standard Whisper geometries (head_dim=64, vocab 51865/51866, 1500 source positions) — pass --device cpu (or call AsrEngine::load_cpu) to force the CPU engine",
                        info.name
                    );
                }
                bail!(
                    "no ASR-capable GPU available for {} (CPU backend supports Cohere Transcribe 2.0 and Whisper only)",
                    info.family.as_str()
                );
            }
        }
    }

    /// Return static metadata & capabilities for the loaded model.
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Transcribe (or translate on Whisper) 16 kHz mono `f32` PCM samples (`[-1.0, 1.0]`).
    pub fn transcribe(
        &mut self,
        pcm_16k_mono: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<(String, TranscribeTiming)> {
        if opts.task == Task::Translate && !self.info.supports_translate {
            bail!(
                "model '{}' ({}) does not support task='translate'",
                self.info.name,
                self.info.arch
            );
        }
        let lang = opts.language.as_deref();
        match &mut self.inner {
            BackendEngine::CohereCpu(e) => {
                e.transcribe(pcm_16k_mono, lang, &opts.mode, opts.punctuation, opts.max_tokens)
            }
            BackendEngine::WhisperCpu(e) => {
                e.transcribe_with_filter(pcm_16k_mono, lang, opts.task.as_str(), opts.max_tokens, &opts.whisper_filter)
            }
            BackendEngine::TinyAsr(e) => e.transcribe(pcm_16k_mono, lang),
            #[cfg(feature = "cuda")]
            BackendEngine::CohereCuda(e) => {
                e.transcribe(pcm_16k_mono, lang, &opts.mode, opts.punctuation, opts.max_tokens)
            }
            #[cfg(feature = "cuda")]
            BackendEngine::NemotronCuda(e) => e.transcribe(pcm_16k_mono, lang),
            #[cfg(feature = "cuda")]
            BackendEngine::NemotronTranscribe30BCuda(e) => {
                e.transcribe(pcm_16k_mono, lang, opts.task.as_str(), None, opts.max_tokens)
            }
            #[cfg(feature = "cuda")]
            BackendEngine::WhisperCuda(e) => {
                e.transcribe_with_filter(pcm_16k_mono, lang, opts.task.as_str(), opts.max_tokens, &opts.whisper_filter)
            }
            #[cfg(feature = "gpu")]
            BackendEngine::Cohere(e, gpu) => {
                e.transcribe(gpu, pcm_16k_mono, lang, &opts.mode, opts.punctuation, opts.max_tokens)
            }
            #[cfg(feature = "gpu")]
            BackendEngine::Nemotron(e, gpu) => e.transcribe(gpu, pcm_16k_mono, lang),
            #[cfg(feature = "gpu")]
            BackendEngine::Whisper(e, gpu) => {
                e.transcribe_with_filter(gpu, pcm_16k_mono, lang, opts.task.as_str(), opts.max_tokens, &opts.whisper_filter)
            }
            #[cfg(feature = "gpu")]
            BackendEngine::NemotronTranscribe30BGpu(e, gpu) => {
                e.transcribe(gpu, pcm_16k_mono, lang, opts.task.as_str(), None, opts.max_tokens)
            }
        }
    }

    /// Open a streaming transcription session borrowing this engine.
    pub fn stream(&mut self, cfg: StreamConfig) -> AsrStream<'_> {
        AsrStream::new(self, cfg)
    }

    /// Explicitly release all GPU buffers and device handles held by this engine.
    pub fn release(self) {
        drop(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_model_detects_all_three_asr_families() {
        let dir = tempfile::tempdir().unwrap();

        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "cohere_asr_v2"}"#).unwrap();
        let info = inspect_model(dir.path()).unwrap().unwrap();
        assert_eq!(info.family, ModelFamily::CohereTranscribe);
        assert_eq!(info.timestamps, TimestampQuality::Exact);
        assert!(!info.supports_translate);
        assert!(info.languages.contains(&"zh"));

        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "nemotron3_5_asr"}"#).unwrap();
        let info = inspect_model(dir.path()).unwrap().unwrap();
        assert_eq!(info.family, ModelFamily::NemotronAsr);
        assert!(info.supports_streaming);
        assert_eq!(info.timestamps, TimestampQuality::Exact);

        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"whisper","decoder_layers":4,"d_model":1280}"#).unwrap();
        assert!(!inspect_model(dir.path()).unwrap().unwrap().supports_translate);
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"whisper","decoder_layers":32}"#).unwrap();
        let info = inspect_model(dir.path()).unwrap().unwrap();
        assert_eq!(info.family, ModelFamily::Whisper);
        assert!(info.supports_translate);
        assert_eq!(info.timestamps, TimestampQuality::Estimated);
    }

    #[cfg(all(feature = "gpu", target_os = "linux"))]
    #[test]
    fn vulkan_discovery_requires_asr_capabilities() {
        let Ok(probes) = vk::enumerate_devices() else { return };
        for device in devices().into_iter().filter(|d| d.backend == BackendKind::Vulkan) {
            assert!(probes[device.id].supports_asr);
        }
    }

    #[test]
    fn choose_auto_backend_rules() {
        use super::{choose_auto_backend, AutoChoice};
        assert!(matches!(choose_auto_backend(ModelFamily::CohereTranscribe, true, false, false), AutoChoice::Cpu));
        assert!(matches!(choose_auto_backend(ModelFamily::CohereTranscribe, true, true, false), AutoChoice::Cuda));
        assert!(matches!(choose_auto_backend(ModelFamily::CohereTranscribe, true, false, true), AutoChoice::Gpu));
        assert!(matches!(choose_auto_backend(ModelFamily::CohereTranscribe, false, false, false), AutoChoice::Unsupported));
        assert!(matches!(choose_auto_backend(ModelFamily::Whisper, true, false, false), AutoChoice::Cpu));
        assert!(matches!(choose_auto_backend(ModelFamily::Whisper, true, true, false), AutoChoice::Cuda));
        assert!(matches!(choose_auto_backend(ModelFamily::Whisper, false, false, false), AutoChoice::Unsupported));
        assert!(matches!(choose_auto_backend(ModelFamily::NemotronAsr, true, false, false), AutoChoice::Unsupported));
        assert!(matches!(choose_auto_backend(ModelFamily::TinyAsr, false, true, true), AutoChoice::Cpu));
    }

    #[test]
    fn inspect_model_detects_tinyasr_file_and_dir() {
        let dir = tempfile::tempdir().unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TZF3");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&7u16.to_le_bytes());
        buf.extend_from_slice(b"n_langs");
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&6u16.to_le_bytes());
        buf.extend_from_slice(b"lang.0");
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(b"en");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let file = dir.path().join("en.tzf");
        std::fs::write(&file, &buf).unwrap();

        for p in [dir.path(), file.as_path()] {
            let info = inspect_model(p).unwrap().unwrap();
            assert_eq!(info.family, ModelFamily::TinyAsr);
            assert_eq!(info.arch, "tinyasr");
            assert_eq!(info.timestamps, TimestampQuality::Exact);
            assert!(!info.supports_translate);
            assert_eq!(info.default_quant, "int4");
        }
    }

    #[test]
    fn cuda_preflight_picks_capable_device_and_honors_env() {
        let caps = [Some((7, 5)), Some((8, 6)), Some((12, 0))];
        assert_eq!(select_cuda_ordinal(&caps, None), Some(1));
        assert_eq!(select_cuda_ordinal(&caps, Some("2")), Some(2));
        assert_eq!(select_cuda_ordinal(&caps, Some("0")), None);
        assert_eq!(select_cuda_ordinal(&caps, Some("9")), None);
        assert_eq!(select_cuda_ordinal(&caps, Some("x")), None);
        assert_eq!(select_cuda_ordinal(&[Some((7, 5))], None), None);
        assert_eq!(select_cuda_ordinal(&[Some((8, 9))], None), Some(0));
    }

    #[test]
    fn cpu_family_rejects_non_cohere() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "nemotron3_5_asr"}"#).unwrap();
        let err = match AsrEngine::load_cpu(dir.path(), None) {
            Ok(_) => panic!("expected non-Cohere rejection"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("Cohere Transcribe 2.0, Whisper, and TinyASR only"), "unexpected error: {err}");
    }

    #[test]
    fn task_parsing_roundtrips() {
        assert_eq!(Task::from_str("transcribe").unwrap(), Task::Transcribe);
        assert_eq!(Task::from_str("translate").unwrap(), Task::Translate);
        assert!(Task::from_str("invalid").is_err());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn explicit_nonzero_vulkan_or_metal_ordinal_is_rejected_without_cuda() {
        #[cfg(feature = "cuda")]
        if cuda::runtime::Device::count().unwrap_or(0) > 0 || std::env::var_os("LUNATIC_CUDA_DEVICE").is_some() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "nemotron3_5_asr"}"#).unwrap();
        let err = match AsrEngine::load(dir.path(), None, Some(1)) {
            Ok(_) => panic!("expected ordinal 1 rejection"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("Metal and Vulkan support only device 0"), "unexpected error: {err}");
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    #[test]
    fn metal_device_enumeration_finds_apple_gpu() {
        if vk::Gpu::new().is_err() && std::env::var_os("LUNATIC_REQUIRE_GPU").is_none() {
            return; // Headless macOS CI VM without Metal GPU
        }
        let devs = devices();
        assert!(!devs.is_empty(), "expected at least one Metal GPU");
        assert_eq!(devs[0].backend, BackendKind::Metal);
        assert!(devs[0].memory_bytes > 0);
    }
}
