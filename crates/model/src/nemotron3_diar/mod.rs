//! Nemotron-3-Diarization (speaker diarisation): config and reference-data reader.
//! CPU-side code compiles on every platform; the GPU engine supports Apple Metal and Intel Vulkan.

pub mod cache;
pub mod parity;
pub mod post;
pub mod refdata;

pub use cache::{CacheUpdate, SpeakerCache, SILENCE};
pub use post::{
    assign_speakers, extract_segments, finalize, speaker_letter, speaker_turns, DiarOptions, DiarResult, DiarTiming, Segment,
    Turn,
};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::path::Path;

pub const MODEL_TYPE: &str = "nemotron3_diarization";
pub const N_SPK: usize = 8;
pub const SUBSAMPLE: usize = 8;
pub const FRAME_S: f64 = 0.01;

/// Offline-mode settings: chunk/right-context/FIFO/update period come from the top level of
/// `config.json`; the speaker-cache policy comes from `streaming_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct Nemotron3DiarConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub n_mels: usize,
    pub rope_theta: f32,
    pub head_hidden: usize,
    pub chunk_len: usize,
    pub right_ctx: usize,
    pub fifo_len: usize,
    pub cache_len: usize,
    pub update_period: usize,
    pub silence_per_spk: usize,
    pub score_threshold: f32,
    pub latest_boost: f32,
    pub min_positive: usize,
    pub strong_boosted: usize,
    pub weak_boosted: usize,
}

fn obj<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key).filter(|x| x.is_object()).ok_or_else(|| anyhow!("config.json: missing object `{key}`"))
}
fn uint(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("config.json: missing or non-integer `{key}`"))
}
fn float(v: &Value, key: &str) -> Result<f64> {
    v.get(key).and_then(Value::as_f64).ok_or_else(|| anyhow!("config.json: missing or non-numeric `{key}`"))
}

impl Nemotron3DiarConfig {
    pub fn from_json(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s).context("parse config.json")?;
        let mt = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        if mt != MODEL_TYPE {
            bail!("config.json: model_type `{mt}` is not `{MODEL_TYPE}`");
        }
        let audio = obj(&root, "audio_config")?;
        let head = obj(&root, "head_config")?;
        let st = obj(&root, "streaming_config")?;
        let hidden = uint(audio, "hidden_size")?;
        let heads = uint(audio, "num_attention_heads")?;
        if heads == 0 || hidden % heads != 0 {
            bail!("config.json: hidden_size {hidden} is not divisible by num_attention_heads {heads}");
        }
        let rope_theta = audio
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow!("config.json: missing audio_config.rope_parameters.rope_theta"))?
            as f32;
        let num_speakers = uint(st, "num_speakers")?;
        if num_speakers != N_SPK {
            bail!("config.json: num_speakers {num_speakers} is not supported (expected {N_SPK})");
        }
        let cache_len = uint(st, "speaker_cache_length")?;
        let silence_per_spk = uint(st, "speaker_cache_silence_frames_per_speaker")?;
        if cache_len / num_speakers < silence_per_spk {
            bail!("config.json: speaker cache {cache_len} too small for {num_speakers} speakers");
        }
        let chunk_len = uint(&root, "chunk_length")?;
        if chunk_len == 0 {
            bail!("config.json: chunk_length must be > 0");
        }
        // Same arithmetic as Nemotron3DiarizationSpeakerCache.__init__.
        let budget = (cache_len / num_speakers - silence_per_spk) as f64;
        let rate = |k: &str| float(st, k).map(|r| (budget * r).floor() as usize);
        Ok(Self {
            hidden,
            layers: uint(audio, "num_hidden_layers")?,
            heads,
            head_dim: hidden / heads,
            ffn: uint(audio, "intermediate_size")?,
            n_mels: uint(audio, "num_mel_bins")?,
            rope_theta,
            head_hidden: uint(head, "hidden_size")?,
            chunk_len,
            right_ctx: uint(&root, "chunk_right_context")?,
            fifo_len: uint(&root, "fifo_length")?,
            cache_len,
            update_period: uint(&root, "speaker_cache_update_period")?,
            silence_per_spk,
            score_threshold: float(st, "prediction_score_threshold")? as f32,
            latest_boost: float(st, "latest_frames_score_boost")? as f32,
            min_positive: rate("min_positive_scores_rate")?,
            strong_boosted: rate("strong_boost_rate")?,
            weak_boosted: rate("weak_boost_rate")?,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Self::from_json(&txt).with_context(|| format!("in {}", p.display()))
    }

    /// Longest encoder input of one step: speaker cache + FIFO + chunk + right context.
    pub fn max_step_frames(&self) -> usize {
        self.cache_len + self.fifo_len + self.chunk_len + self.right_ctx
    }
}

/// True when `dir/config.json` has `model_type` `MODEL_TYPE`.
pub fn is_diar_dir(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("model_type").and_then(Value::as_str).map(|s| s == MODEL_TYPE))
        .unwrap_or(false)
}
