//! Speaker diarisation with Nemotron-3-Diarization.
//!
//! The result types and the word-labelling helpers compile on every platform; [`Diarizer`] exists
//! on macOS Apple Silicon Metal (`gpu` feature) and Linux NVIDIA CUDA (`cuda` feature).

use crate::{ModelFamily, ModelInfo};
use std::path::Path;

pub use model::nemotron3_diar::{
    assign_speakers, speaker_letter, speaker_turns, DiarOptions, DiarResult, DiarTiming, Segment, Turn,
};

/// True when `dir` holds a Nemotron-3-Diarization checkpoint (`config.json` `model_type`).
pub fn is_diarizer_dir(dir: &Path) -> bool {
    model::nemotron3_diar::is_diar_dir(dir)
}

/// Whether words from the ASR model described by `info` can be labelled with speakers.
/// Only models with model-aligned word times qualify.
pub fn diarization_support(info: &ModelInfo) -> std::result::Result<(), String> {
    match info.family {
        ModelFamily::CohereTranscribe | ModelFamily::NemotronAsr => Ok(()),
        _ => Err(format!(
            "model '{}' ({}) gives estimated word times, so its words cannot be labelled with speakers; \
             use Cohere Transcribe 2.0 or Nemotron 3.5 ASR",
            info.name,
            info.family.as_str()
        )),
    }
}

#[cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))]
pub use gpu::Diarizer;

#[cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))]
mod gpu {
    use super::*;
    use anyhow::{bail, Result};

    enum DiarInner {
        #[cfg(feature = "cuda")]
        Cuda(cuda::Nemotron3DiarCuda),
        // Drop the model and its Metal buffers before dropping `vk::Gpu`.
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        Metal(model::nemotron3_diar_gpu::Nemotron3DiarGpu, vk::Gpu),
    }

    /// Nemotron-3-Diarization engine (Apple Silicon Metal or NVIDIA CUDA).
    pub struct Diarizer {
        inner: DiarInner,
        name: String,
    }

    impl Diarizer {
        /// Load the checkpoint in `dir`. On Metal `device` must be `None` or `Some(0)`; on CUDA
        /// `device` selects a GPU ordinal (defaulting to `LUNATIC_CUDA_DEVICE` or the first
        /// supported `sm_120a`/`sm_121a`/`sm_86` GPU).
        pub fn load(dir: &Path, device: Option<usize>) -> Result<Self> {
            let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("nemotron-3-diarization").to_string();

            #[cfg(feature = "cuda")]
            {
                if !is_diarizer_dir(dir) {
                    bail!("{} is not a Nemotron-3-Diarization checkpoint", dir.display());
                }
                let ord = match device {
                    Some(d) => d,
                    None => crate::cuda_asr_device().ok_or_else(|| {
                        anyhow::anyhow!(
                            "no supported NVIDIA CUDA GPU (sm_120a / sm_121a / sm_86) found for Nemotron-3-Diarization"
                        )
                    })?,
                };
                let engine = cuda::Nemotron3DiarCuda::load(dir, Some(ord))?;
                return Ok(Self { inner: DiarInner::Cuda(engine), name });
            }

            #[cfg(all(feature = "gpu", target_os = "macos", not(feature = "cuda")))]
            {
                if let Some(d) = device.filter(|&d| d != 0) {
                    bail!("device {d} not found: Metal exposes one device (0)");
                }
                if !is_diarizer_dir(dir) {
                    bail!("{} is not a Nemotron-3-Diarization checkpoint", dir.display());
                }
                let gpu = vk::Gpu::new()?;
                let engine = model::nemotron3_diar_gpu::Nemotron3DiarGpu::load(&gpu, dir)?;
                Ok(Self { inner: DiarInner::Metal(engine, gpu), name })
            }
        }

        /// Diarise 16 kHz mono PCM with the default options (threshold 0.5, 5 s minimum speaker).
        pub fn diarize(&mut self, pcm_16k: &[f32]) -> Result<DiarResult> {
            self.diarize_with(pcm_16k, &DiarOptions::default())
        }

        pub fn diarize_with(&mut self, pcm_16k: &[f32], opts: &DiarOptions) -> Result<DiarResult> {
            match &mut self.inner {
                #[cfg(feature = "cuda")]
                DiarInner::Cuda(engine) => engine.diarize(pcm_16k, opts),
                #[cfg(all(feature = "gpu", target_os = "macos"))]
                DiarInner::Metal(engine, gpu) => engine.diarize(gpu, pcm_16k, opts),
            }
        }

        pub fn name(&self) -> &str {
            &self.name
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{inspect_model, TimestampQuality};

    fn info(name: &str, family: ModelFamily) -> ModelInfo {
        ModelInfo {
            name: name.into(),
            family,
            arch: "x",
            languages: &[],
            supports_streaming: false,
            timestamps: TimestampQuality::Estimated,
            supports_translate: false,
            default_quant: "f16",
        }
    }

    #[test]
    fn support_by_family() {
        assert!(diarization_support(&info("c", ModelFamily::CohereTranscribe)).is_ok());
        assert!(diarization_support(&info("n", ModelFamily::NemotronAsr)).is_ok());
        let e = diarization_support(&info("whisper-large-v3", ModelFamily::Whisper)).unwrap_err();
        assert_eq!(
            e,
            "model 'whisper-large-v3' (whisper) gives estimated word times, so its words cannot be labelled \
             with speakers; use Cohere Transcribe 2.0 or Nemotron 3.5 ASR"
        );
        let e = diarization_support(&info("big", ModelFamily::NemotronTranscribe30B)).unwrap_err();
        assert!(e.contains("estimated") && e.contains("nemotron_h_moe_transcribe"), "{e}");
    }

    #[test]
    fn detects_diarizer_dir() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("config.json");
        std::fs::write(&cfg, r#"{"model_type": "nemotron3_diarization"}"#).unwrap();
        assert!(is_diarizer_dir(dir.path()));
        assert!(inspect_model(dir.path()).unwrap().is_none());
        std::fs::write(&cfg, r#"{"model_type": "cohere_asr_v2"}"#).unwrap();
        assert!(!is_diarizer_dir(dir.path()));
        assert!(!is_diarizer_dir(&dir.path().join("missing")));
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    #[test]
    fn load_rejects_other_device_and_other_model() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "cohere_asr_v2"}"#).unwrap();
        let e = Diarizer::load(dir.path(), Some(1)).err().unwrap().to_string();
        assert!(e.contains("device 1"), "{e}");
        let e = Diarizer::load(dir.path(), None).err().unwrap().to_string();
        assert!(e.contains("not a Nemotron-3-Diarization"), "{e}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn rejects_non_diarizer_dir_on_cuda() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "cohere_asr_v2"}"#).unwrap();
        let e = Diarizer::load(dir.path(), None).err().unwrap().to_string();
        assert!(e.contains("not a Nemotron-3-Diarization"), "{e}");
    }

    #[test]
    fn select_diar_cuda_ordinal_skips_unsupported_sm() {
        assert_eq!(
            crate::select_cuda_ordinal(&[Some((7, 5)), Some((12, 0))], None),
            Some(1)
        );
        assert_eq!(
            crate::select_cuda_ordinal(&[Some((7, 5))], None),
            None
        );
    }
}
