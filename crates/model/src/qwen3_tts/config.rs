//! Configuration types for Qwen3-TTS-12Hz (`0.6B`/`1.7B`, `Base`/`CustomVoice`).

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsModelType {
    Base,
    CustomVoice,
    /// Caramel-2 (flow-matching TTS); see `model::caramel`.
    Caramel2,
}

impl TtsModelType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::CustomVoice => "custom_voice",
            Self::Caramel2 => "caramel2",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerEncoderConfig {
    #[serde(default = "default_128")]
    pub mel_dim: usize,
    #[serde(default = "default_1024")]
    pub enc_dim: usize,
    #[serde(default = "default_enc_channels")]
    pub enc_channels: Vec<usize>,
    #[serde(default = "default_enc_kernels")]
    pub enc_kernel_sizes: Vec<usize>,
    #[serde(default = "default_enc_dilations")]
    pub enc_dilations: Vec<usize>,
    #[serde(default = "default_128")]
    pub enc_attention_channels: usize,
    #[serde(default = "default_8")]
    pub enc_res2net_scale: usize,
    #[serde(default = "default_128")]
    pub enc_se_channels: usize,
    #[serde(default = "default_24000")]
    pub sample_rate: u32,
}

impl Default for SpeakerEncoderConfig {
    fn default() -> Self {
        Self {
            mel_dim: 128,
            enc_dim: 1024,
            enc_channels: default_enc_channels(),
            enc_kernel_sizes: default_enc_kernels(),
            enc_dilations: default_enc_dilations(),
            enc_attention_channels: 128,
            enc_res2net_scale: 8,
            enc_se_channels: 128,
            sample_rate: 24_000,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodePredictorConfig {
    #[serde(default = "default_2048")]
    pub vocab_size: usize,
    #[serde(default = "default_1024")]
    pub hidden_size: usize,
    #[serde(default = "default_3072")]
    pub intermediate_size: usize,
    #[serde(default = "default_5")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_16")]
    pub num_attention_heads: usize,
    #[serde(default = "default_8")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_128")]
    pub head_dim: usize,
    #[serde(default = "default_eps_6")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_1m")]
    pub rope_theta: f32,
    #[serde(default = "default_16")]
    pub num_code_groups: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TalkerConfig {
    pub code_predictor_config: CodePredictorConfig,
    #[serde(default = "default_3072")]
    pub vocab_size: usize,
    #[serde(default = "default_1024")]
    pub hidden_size: usize,
    #[serde(default = "default_3072")]
    pub intermediate_size: usize,
    #[serde(default = "default_28")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_16")]
    pub num_attention_heads: usize,
    #[serde(default = "default_8")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_128")]
    pub head_dim: usize,
    #[serde(default = "default_eps_6")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_1m")]
    pub rope_theta: f32,
    #[serde(default = "default_16")]
    pub num_code_groups: usize,
    #[serde(default = "default_2048")]
    pub text_hidden_size: usize,
    #[serde(default = "default_text_vocab")]
    pub text_vocab_size: usize,
    #[serde(default = "default_codec_bos")]
    pub codec_bos_id: u32,
    #[serde(default = "default_codec_eos")]
    pub codec_eos_token_id: u32,
    #[serde(default = "default_codec_pad")]
    pub codec_pad_id: u32,
    #[serde(default = "default_codec_think")]
    pub codec_think_id: u32,
    #[serde(default = "default_codec_nothink")]
    pub codec_nothink_id: u32,
    #[serde(default = "default_codec_think_bos")]
    pub codec_think_bos_id: u32,
    #[serde(default = "default_codec_think_eos")]
    pub codec_think_eos_id: u32,
    #[serde(default)]
    pub codec_language_id: HashMap<String, u32>,
    #[serde(default)]
    pub spk_id: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub spk_is_dialect: HashMap<String, serde_json::Value>,
}

impl TalkerConfig {
    /// Resolve a preset speaker ID (case-insensitive) from `spk_id` (handles both integer and `[int]` forms).
    pub fn speaker_id(&self, name: &str) -> Option<u32> {
        let lower = name.to_ascii_lowercase();
        self.spk_id.iter().find_map(|(k, v)| {
            if k.to_ascii_lowercase() != lower {
                return None;
            }
            v.as_u64()
                .map(|n| n as u32)
                .or_else(|| v.as_array()?.first()?.as_u64().map(|n| n as u32))
        })
    }

    /// Return sorted preset speaker names declared in `config.json`.
    pub fn speaker_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.spk_id.keys().cloned().collect();
        names.sort();
        names
    }

    /// Resolve a dialect override for a speaker when language is `"chinese"` or `"auto"`.
    pub fn speaker_dialect(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.spk_is_dialect.iter().find_map(|(k, v)| {
            if k.to_ascii_lowercase() != lower {
                return None;
            }
            v.as_str().filter(|s| !s.is_empty())
        })
    }

    /// Resolve a language codec token ID (case-insensitive, applying dialect override when appropriate).
    pub fn resolve_language_id(&self, language: &str, speaker: Option<&str>) -> Option<u32> {
        let lang_lower = language.to_ascii_lowercase();
        let mut id = if lang_lower != "auto" {
            self.codec_language_id
                .iter()
                .find(|(k, _)| k.to_ascii_lowercase() == lang_lower)
                .map(|(_, &v)| v)
        } else {
            None
        };
        if matches!(lang_lower.as_str(), "chinese" | "auto") {
            if let Some(spk) = speaker {
                if let Some(dialect) = self.speaker_dialect(spk) {
                    if let Some(&did) = self.codec_language_id.get(dialect) {
                        id = Some(did);
                    }
                }
            }
        }
        id
    }

    /// Return sorted supported language names (`"auto"` + non-dialect keys).
    pub fn language_names(&self) -> Vec<String> {
        let mut langs = vec!["auto".to_string()];
        let mut extra: Vec<String> = self
            .codec_language_id
            .keys()
            .filter(|k| !k.contains("dialect"))
            .cloned()
            .collect();
        extra.sort();
        langs.extend(extra);
        langs
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VocoderDecoderConfig {
    #[serde(default = "default_1024")]
    pub latent_dim: usize,
    #[serde(default = "default_512")]
    pub codebook_dim: usize,
    #[serde(default = "default_2048")]
    pub codebook_size: usize,
    #[serde(default = "default_1536")]
    pub decoder_dim: usize,
    #[serde(default = "default_512")]
    pub hidden_size: usize,
    #[serde(default = "default_1024")]
    pub intermediate_size: usize,
    #[serde(default = "default_64")]
    pub head_dim: usize,
    #[serde(default = "default_16")]
    pub num_attention_heads: usize,
    #[serde(default = "default_8")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_16")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_16")]
    pub num_quantizers: usize,
    #[serde(default = "default_1")]
    pub num_semantic_quantizers: usize,
    #[serde(default = "default_eps_5")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_10k")]
    pub rope_theta: f32,
    #[serde(default = "default_72")]
    pub sliding_window: usize,
    #[serde(default = "default_upsample_rates")]
    pub upsample_rates: Vec<usize>,
    #[serde(default = "default_upsampling_ratios")]
    pub upsampling_ratios: Vec<usize>,
}

impl VocoderDecoderConfig {
    /// Internal RVQ vector dimension (`codebook_dim / 2 = 256`).
    pub fn rvq_dim(&self) -> usize {
        self.codebook_dim / 2
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn total_upsample(&self) -> usize {
        self.upsample_rates
            .iter()
            .chain(self.upsampling_ratios.iter())
            .product()
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct GenerationDefaults {
    pub temperature: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    pub model_type: TtsModelType,
    pub model_size: String,
    pub sample_rate: u32,
    pub tts_pad_token_id: u32,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub talker: TalkerConfig,
    pub speaker_encoder: Option<SpeakerEncoderConfig>,
    pub vocoder: VocoderDecoderConfig,
    pub gen_defaults: GenerationDefaults,
}

impl Qwen3TtsConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&raw).with_context(|| format!("parse {}", cfg_path.display()))?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        ensure!(
            mt == "qwen3_tts",
            "expected model_type='qwen3_tts', got '{mt}'"
        );
        let tts_type_s = root
            .get("tts_model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("base");
        let model_type = match tts_type_s {
            "base" => TtsModelType::Base,
            "custom_voice" => TtsModelType::CustomVoice,
            other => bail!(
                "unsupported Qwen3-TTS variant '{other}' (expected 'base' or 'custom_voice')"
            ),
        };
        let model_size = root
            .get("tts_model_size")
            .and_then(|v| v.as_str())
            .unwrap_or("0b6")
            .to_string();
        let tts_pad_token_id = root
            .get("tts_pad_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(151_671) as u32;
        let tts_bos_token_id = root
            .get("tts_bos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(151_672) as u32;
        let tts_eos_token_id = root
            .get("tts_eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(151_673) as u32;

        let talker: TalkerConfig = serde_json::from_value(
            root.get("talker_config")
                .cloned()
                .context("config.json missing talker_config")?,
        )
        .context("parse talker_config")?;

        let speaker_encoder = if model_type == TtsModelType::Base {
            let mut se = match root.get("speaker_encoder_config") {
                Some(v) if !v.is_null() => {
                    serde_json::from_value::<SpeakerEncoderConfig>(v.clone())
                        .context("parse speaker_encoder_config")?
                }
                _ => SpeakerEncoderConfig::default(),
            };
            if se.enc_channels.len() != 5 {
                se.enc_channels = default_enc_channels();
            }
            Some(se)
        } else {
            None
        };

        let tok_cfg_path = dir.join("speech_tokenizer/config.json");
        let tok_raw = std::fs::read_to_string(&tok_cfg_path)
            .with_context(|| format!("read {}", tok_cfg_path.display()))?;
        let tok_root: serde_json::Value = serde_json::from_str(&tok_raw)
            .with_context(|| format!("parse {}", tok_cfg_path.display()))?;
        let sample_rate = tok_root
            .get("output_sample_rate")
            .and_then(|v| v.as_u64())
            .unwrap_or(24_000) as u32;
        let vocoder: VocoderDecoderConfig = serde_json::from_value(
            tok_root
                .get("decoder_config")
                .cloned()
                .context("speech_tokenizer/config.json missing decoder_config")?,
        )
        .context("parse decoder_config")?;

        let gen_defaults = std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<GenerationDefaults>(&s).ok())
            .unwrap_or_default();

        ensure!(
            talker.code_predictor_config.num_code_groups == talker.num_code_groups,
            "talker/predictor num_code_groups mismatch"
        );
        ensure!(
            vocoder.num_quantizers == talker.num_code_groups,
            "vocoder num_quantizers ({}) != talker num_code_groups ({})",
            vocoder.num_quantizers,
            talker.num_code_groups
        );
        ensure!(
            vocoder.upsample_rates.len() == 4 && vocoder.upsampling_ratios.len() == 2,
            "unsupported vocoder upsample layout"
        );

        Ok(Self {
            model_type,
            model_size,
            sample_rate,
            tts_pad_token_id,
            tts_bos_token_id,
            tts_eos_token_id,
            talker,
            speaker_encoder,
            vocoder,
            gen_defaults,
        })
    }

    pub fn supports_instruct(&self) -> bool {
        self.model_type == TtsModelType::CustomVoice && self.model_size != "0b6"
    }
}

fn default_1() -> usize { 1 }
fn default_5() -> usize { 5 }
fn default_8() -> usize { 8 }
fn default_16() -> usize { 16 }
fn default_28() -> usize { 28 }
fn default_64() -> usize { 64 }
fn default_72() -> usize { 72 }
fn default_128() -> usize { 128 }
fn default_512() -> usize { 512 }
fn default_1024() -> usize { 1024 }
fn default_1536() -> usize { 1536 }
fn default_2048() -> usize { 2048 }
fn default_3072() -> usize { 3072 }
fn default_24000() -> u32 { 24_000 }
fn default_text_vocab() -> usize { 151_936 }
fn default_codec_pad() -> u32 { 2148 }
fn default_codec_bos() -> u32 { 2149 }
fn default_codec_eos() -> u32 { 2150 }
fn default_codec_think() -> u32 { 2154 }
fn default_codec_nothink() -> u32 { 2155 }
fn default_codec_think_bos() -> u32 { 2156 }
fn default_codec_think_eos() -> u32 { 2157 }
fn default_eps_5() -> f32 { 1e-5 }
fn default_eps_6() -> f32 { 1e-6 }
fn default_rope_10k() -> f32 { 10_000.0 }
fn default_rope_1m() -> f32 { 1_000_000.0 }
fn default_enc_channels() -> Vec<usize> { vec![512, 512, 512, 512, 1536] }
fn default_enc_kernels() -> Vec<usize> { vec![5, 3, 3, 3, 1] }
fn default_enc_dilations() -> Vec<usize> { vec![1, 2, 3, 4, 1] }
fn default_upsample_rates() -> Vec<usize> { vec![8, 5, 4, 3] }
fn default_upsampling_ratios() -> Vec<usize> { vec![2, 2] }
