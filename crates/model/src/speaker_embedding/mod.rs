//! SpeechBrain ECAPA-TDNN speaker-embedding checkpoint config, compatibility key and verification.
//!
//! A speaker checkpoint directory (`tools/voice_id_reference/export_ecapa.py`) holds:
//! - `config.json`: `model_type = "ecapa_tdnn_speaker"`, architecture hyperparameters, `fbank`
//!   frontend parameters, `frontend_version`, `weights_sha256` (SHA-256 of `model.safetensors`),
//!   upstream provenance, and optional calibrated `operating_point`.
//! - `model.safetensors`: every `embedding_model.ckpt` tensor verbatim (F32) plus
//!   `mean_var_norm_emb.glob_mean` / `mean_var_norm_emb.glob_std` from `mean_var_norm_emb.ckpt`.
//!
//! # Canonical `model.safetensors` tensor schema
//!
//! Names are the unchanged `speechbrain/spkrec-ecapa-voxceleb` state-dict keys. With
//! `C = channels = [c0, c1, c2, c3, c4]` (`c0 = c1 = c2 = c3`, `c4 = 3 * c3`; default
//! `[1024, 1024, 1024, 1024, 3072]`), `K = kernel_sizes` (`[5, 3, 3, 3, 1]`),
//! `D = dilations` (`[1, 2, 3, 4, 1]`), `S = res2net_scale` (`8`), `E = se_channels` (`128`),
//! `A = attention_channels` (`128`), `M = n_mels` (`80`), `DIM = embedding_dim` (`192`):
//!
//! | Key | Shape | Notes |
//! |---|---|---|
//! | `blocks.0.conv.conv.weight` | `[c0, M, K[0]]` | TDNN block 0 conv (`padding=same`, reflect) |
//! | `blocks.0.conv.conv.bias` | `[c0]` | |
//! | `blocks.0.norm.norm.{weight,bias,running_mean,running_var}` | `[c0]` | BatchNorm1d, `eps = 1e-5` |
//! | `blocks.{b}.tdnn1.conv.conv.weight` | `[c_b, c_{b-1}, 1]` | SERes2Net block, `b = 1..=3` |
//! | `blocks.{b}.tdnn1.conv.conv.bias` | `[c_b]` | |
//! | `blocks.{b}.tdnn1.norm.norm.{weight,bias,running_mean,running_var}` | `[c_b]` | |
//! | `blocks.{b}.res2net_block.blocks.{j}.conv.conv.weight` | `[c_b/S, c_b/S, K[b]]` | `j = 0..S-1`, dilation `D[b]` |
//! | `blocks.{b}.res2net_block.blocks.{j}.conv.conv.bias` | `[c_b/S]` | |
//! | `blocks.{b}.res2net_block.blocks.{j}.norm.norm.{weight,bias,running_mean,running_var}` | `[c_b/S]` | |
//! | `blocks.{b}.tdnn2.conv.conv.weight` | `[c_b, c_b, 1]` | |
//! | `blocks.{b}.tdnn2.conv.conv.bias` | `[c_b]` | |
//! | `blocks.{b}.tdnn2.norm.norm.{weight,bias,running_mean,running_var}` | `[c_b]` | |
//! | `blocks.{b}.se_block.conv1.conv.weight` | `[E, c_b, 1]` | SE squeeze (no norm) |
//! | `blocks.{b}.se_block.conv1.conv.bias` | `[E]` | |
//! | `blocks.{b}.se_block.conv2.conv.weight` | `[c_b, E, 1]` | SE excite (no norm) |
//! | `blocks.{b}.se_block.conv2.conv.bias` | `[c_b]` | |
//! | `mfa.conv.conv.weight` | `[c4, 3 * c3, K[4]]` | MFA TDNN on `concat(blocks 1..=3)` |
//! | `mfa.conv.conv.bias` | `[c4]` | |
//! | `mfa.norm.norm.{weight,bias,running_mean,running_var}` | `[c4]` | |
//! | `asp.tdnn.conv.conv.weight` | `[A, 3 * c4, 1]` | global-context ASP attention TDNN |
//! | `asp.tdnn.conv.conv.bias` | `[A]` | |
//! | `asp.tdnn.norm.norm.{weight,bias,running_mean,running_var}` | `[A]` | |
//! | `asp.conv.conv.weight` | `[c4, A, 1]` | ASP attention projection (no norm) |
//! | `asp.conv.conv.bias` | `[c4]` | |
//! | `asp_bn.norm.{weight,bias,running_mean,running_var}` | `[2 * c4]` | BN on pooled `[mean, std]` |
//! | `fc.conv.weight` | `[DIM, 2 * c4, 1]` | final projection (no BN after `fc`) |
//! | `fc.conv.bias` | `[DIM]` | |
//! | `mean_var_norm_emb.glob_mean` | `[DIM]` | global embedding mean subtracted at inference |
//! | `mean_var_norm_emb.glob_std` | `[1]` | upstream std (unused: `fbank.std_norm = false`) |
//!
//! The default checkpoint also carries `*.num_batches_tracked` (`I64` scalar `[]`) for every
//! BatchNorm module above; they are unused at inference and optional for synthetic checkpoints.
//! A default checkpoint has `7` `res2net_block.blocks.{0..6}` entries per SERes2Net block
//! (`S - 1 = 7`), `se_channels = 128` (`se_block.conv1` `[128, 1024, 1]`), `mfa` `[3072, 3072, 1]`,
//! `asp.tdnn` `[128, 9216, 1]`, `asp.conv` `[3072, 128, 1]`, `asp_bn` `6144`, `fc` `[192, 6144, 1]`.
//!
//! # Inference pipeline
//!
//! 1. [`FbankFrontend::extract`](fbank::FbankFrontend::extract) yields the post-`mean_var_norm`
//!    log-mel features `[T, M]` (`T = pcm.len() / 160 + 1`).
//! 2. ECAPA-TDNN consumes `[M, T]` channel-major: block 0 TDNN (conv -> ReLU -> BN), blocks
//!    `1..=3` SERes2Net (TDNN1 -> Res2Net split `S` -> TDNN2 -> SE -> `+ residual`, where the SE
//!    block scales by `sigmoid(conv2(relu(conv1(time_mean(x)))))` and `residual = x` because
//!    `c_{b-1} == c_b` so no shortcut tensors exist), MFA over `concat(blocks 1..=3)`, global
//!    context ASP (`concat([x, mean(x), std(x)])` over time -> `asp.tdnn` -> Tanh -> `asp.conv`
//!    -> per-channel softmax over `T` -> weighted mean and `sqrt(max(var, 1e-12))` std ->
//!    `asp_bn`), `fc`, then `x - glob_mean`.
//! 3. Respect `Conv1d` `padding=same` reflect padding `pad = (K - 1) * D / 2` per side (mirror
//!    without repeating the edge sample), BatchNorm1d eval form
//!    `((x - running_mean) / sqrt(running_var + 1e-5)) * weight + bias` (folds to
//!    `x * scale + shift`), and `InputNormalization` std clamp `1e-10`.
//! 4. L2-normalize the final `[DIM]` embedding (a zero norm is an error, never `NaN`).

pub mod ecapa;
pub mod fbank;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod vk;

pub use ecapa::EcapaTdnn;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub use vk::EcapaVk;
#[doc(hidden)]
pub use ecapa::write_tiny_ecapa_dir;
pub use fbank::{FbankConfig, FbankFrontend};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::path::Path;

/// `config.json` `model_type` of SpeechBrain ECAPA-TDNN speaker checkpoints.
pub const MODEL_TYPE: &str = "ecapa_tdnn_speaker";

/// Calibrated open-set operating point stored in `config.json` (`operating_point`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
pub struct OperatingPoint {
    pub accept_threshold: f32,
    pub ambiguity_margin: f32,
    pub min_speech_ms: u32,
    pub overlap_threshold: f32,
}

impl OperatingPoint {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.accept_threshold.is_finite() && (-1.0..=1.0).contains(&self.accept_threshold),
            "operating_point.accept_threshold {} must be in [-1, 1]",
            self.accept_threshold
        );
        ensure!(
            self.ambiguity_margin.is_finite() && (0.0..=2.0).contains(&self.ambiguity_margin),
            "operating_point.ambiguity_margin {} must be in [0, 2]",
            self.ambiguity_margin
        );
        ensure!(
            self.overlap_threshold.is_finite() && (0.0..=1.0).contains(&self.overlap_threshold),
            "operating_point.overlap_threshold {} must be in [0, 1]",
            self.overlap_threshold
        );
        Ok(())
    }
}

/// `config.json` of a SpeechBrain ECAPA-TDNN speaker checkpoint (see module docs for the
/// matching `model.safetensors` tensor schema).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct SpeakerEmbeddingConfig {
    pub frontend_version: u32,
    pub embedding_dim: usize,
    pub n_mels: usize,
    pub channels: Vec<usize>,
    pub kernel_sizes: Vec<usize>,
    pub dilations: Vec<usize>,
    pub res2net_scale: usize,
    pub se_channels: usize,
    pub attention_channels: usize,
    pub global_context: bool,
    pub weights_sha256: String,
    pub fbank: FbankConfig,
    #[serde(default)]
    pub upstream_repo: Option<String>,
    #[serde(default)]
    pub upstream_revision: Option<String>,
    #[serde(default)]
    pub operating_point: Option<OperatingPoint>,
}

impl SpeakerEmbeddingConfig {
    /// Read and validate `dir/config.json` without touching `model.safetensors`.
    ///
    /// Returns `Ok(None)` when `config.json` is absent or describes another `model_type`.
    pub fn from_dir(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("config.json");
        if !path.is_file() {
            return Ok(None);
        }
        let txt = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&txt).with_context(|| format!("parse {}", path.display()))?;
        if root.get("model_type").and_then(|v| v.as_str()) != Some(MODEL_TYPE) {
            return Ok(None);
        }
        let mut cfg: Self = serde_json::from_value(root)
            .with_context(|| format!("invalid {MODEL_TYPE} config {}", path.display()))?;
        cfg.weights_sha256 = cfg.weights_sha256.to_ascii_lowercase();
        cfg.validate()
            .with_context(|| format!("invalid {}", path.display()))?;
        Ok(Some(cfg))
    }

    /// Validate architecture invariants required by the ECAPA-TDNN loader.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.frontend_version >= 1, "frontend_version must be >= 1");
        ensure!(self.embedding_dim > 0, "embedding_dim must be > 0");
        ensure!(
            self.weights_sha256.len() == 64
                && self.weights_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "weights_sha256 must be 64 hex chars, got {:?}",
            self.weights_sha256
        );
        ensure!(
            self.channels.len() == 5,
            "channels must have 5 entries, got {}",
            self.channels.len()
        );
        ensure!(
            self.kernel_sizes.len() == 5,
            "kernel_sizes must have 5 entries, got {}",
            self.kernel_sizes.len()
        );
        ensure!(
            self.dilations.len() == 5,
            "dilations must have 5 entries, got {}",
            self.dilations.len()
        );
        ensure!(
            self.kernel_sizes.iter().all(|&k| k >= 1),
            "kernel_sizes must all be >= 1"
        );
        ensure!(
            self.dilations.iter().all(|&d| d >= 1),
            "dilations must all be >= 1"
        );
        ensure!(
            self.channels[0] == self.channels[1]
                && self.channels[1] == self.channels[2]
                && self.channels[2] == self.channels[3],
            "channels[0..4] must be equal (the checkpoint has no SERes2Net shortcut weights)"
        );
        ensure!(
            self.channels[4] == self.channels[3] * 3,
            "channels[4] {} must equal channels[3] * 3 (MFA input width)",
            self.channels[4]
        );
        ensure!(
            self.res2net_scale >= 2 && self.channels[1] % self.res2net_scale == 0,
            "res2net_scale {} must divide channels[1] {}",
            self.res2net_scale,
            self.channels[1]
        );
        ensure!(self.se_channels >= 1, "se_channels must be >= 1");
        ensure!(self.attention_channels >= 1, "attention_channels must be >= 1");
        ensure!(
            self.n_mels >= 1 && self.n_mels == self.fbank.n_mels,
            "n_mels {} != fbank.n_mels {}",
            self.n_mels,
            self.fbank.n_mels
        );
        self.fbank.validate()?;
        if let Some(op) = &self.operating_point {
            op.validate()?;
        }
        Ok(())
    }

    /// Compatibility key `<model_type>:v<frontend_version>:<embedding_dim>:<weights_sha256[..16]>`.
    pub fn model_key(&self) -> String {
        let digest: String = self.weights_sha256.chars().take(16).collect();
        format!(
            "{MODEL_TYPE}:v{}:{}:{}",
            self.frontend_version, self.embedding_dim, digest
        )
    }

    /// Recompute SHA-256 of `dir/model.safetensors` and fail closed on mismatch.
    pub fn verify_weights_sha256(&self, dir: &Path) -> Result<()> {
        let path = dir.join("model.safetensors");
        let actual = sha256_hex_file(&path)?;
        if !actual.eq_ignore_ascii_case(&self.weights_sha256) {
            bail!(
                "model.safetensors sha256 mismatch: config {} != file {}",
                self.weights_sha256,
                actual
            );
        }
        Ok(())
    }
}

/// Lowercase hex SHA-256 of a file's bytes.
pub fn sha256_hex_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_config(dir: &Path, cfg: &serde_json::Value) {
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    }

    fn base_config(sha: &str) -> serde_json::Value {
        serde_json::json!({
            "model_type": "ecapa_tdnn_speaker",
            "frontend_version": 1,
            "embedding_dim": 192,
            "n_mels": 80,
            "channels": [1024, 1024, 1024, 1024, 3072],
            "kernel_sizes": [5, 3, 3, 3, 1],
            "dilations": [1, 2, 3, 4, 1],
            "res2net_scale": 8,
            "se_channels": 128,
            "attention_channels": 128,
            "global_context": true,
            "weights_sha256": sha,
            "fbank": {
                "sample_rate": 16000, "n_mels": 80, "n_fft": 400, "win_length": 400,
                "hop_length": 160, "f_min": 0.0, "f_max": 8000.0,
                "norm_type": "sentence", "std_norm": false
            }
        })
    }

    #[test]
    fn config_inspect_model_key_and_sha256_verification() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("model.safetensors");
        std::fs::write(&weights, b"fake-weights-payload").unwrap();
        let sha = sha256_hex_file(&weights).unwrap();
        write_config(dir.path(), &base_config(&sha));

        let parsed = SpeakerEmbeddingConfig::from_dir(dir.path()).unwrap().unwrap();
        assert_eq!(parsed.model_key(), format!("ecapa_tdnn_speaker:v1:192:{}", &sha[..16]));
        parsed.verify_weights_sha256(dir.path()).unwrap();

        std::fs::write(&weights, b"tampered-weights").unwrap();
        let err = parsed.verify_weights_sha256(dir.path()).unwrap_err().to_string();
        assert!(err.contains("sha256 mismatch"), "{err}");
    }

    #[test]
    fn config_returns_none_for_other_model_types() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"cohere_asr_v2"}"#).unwrap();
        assert!(SpeakerEmbeddingConfig::from_dir(dir.path()).unwrap().is_none());

        let empty = tempfile::tempdir().unwrap();
        assert!(SpeakerEmbeddingConfig::from_dir(empty.path()).unwrap().is_none());
    }

    #[test]
    fn config_validates_operating_point_sha_and_architecture() {
        let dir = tempfile::tempdir().unwrap();
        let sha = "ab".repeat(32);

        let mut cfg = base_config(&sha);
        cfg["operating_point"] = serde_json::json!({
            "accept_threshold": 0.5, "ambiguity_margin": 0.1,
            "min_speech_ms": 500, "overlap_threshold": 0.3
        });
        write_config(dir.path(), &cfg);
        let parsed = SpeakerEmbeddingConfig::from_dir(dir.path()).unwrap().unwrap();
        assert_eq!(parsed.operating_point.unwrap().min_speech_ms, 500);

        for (field, bad) in [
            ("accept_threshold", serde_json::json!(1.5)),
            ("ambiguity_margin", serde_json::json!(-0.1)),
            ("overlap_threshold", serde_json::json!(1.2)),
        ] {
            let mut cfg = base_config(&sha);
            cfg["operating_point"] = serde_json::json!({
                "accept_threshold": 0.5, "ambiguity_margin": 0.1,
                "min_speech_ms": 500, "overlap_threshold": 0.3
            });
            cfg["operating_point"][field] = bad;
            write_config(dir.path(), &cfg);
            let err = SpeakerEmbeddingConfig::from_dir(dir.path()).unwrap_err();
            assert!(format!("{err:#}").contains(field), "{field}: {err:#}");
        }

        let mut bad_sha = base_config("not-hex");
        write_config(dir.path(), &bad_sha);
        assert!(SpeakerEmbeddingConfig::from_dir(dir.path()).is_err());

        bad_sha = base_config(&sha);
        bad_sha["channels"] = serde_json::json!([1024, 1024, 1024, 1024, 1024]);
        write_config(dir.path(), &bad_sha);
        assert!(SpeakerEmbeddingConfig::from_dir(dir.path()).is_err());

        let malformed = tempfile::tempdir().unwrap();
        std::fs::write(malformed.path().join("config.json"), "{not json").unwrap();
        assert!(SpeakerEmbeddingConfig::from_dir(malformed.path()).is_err());
    }
}
