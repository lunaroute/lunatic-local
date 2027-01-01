//! Native CUDA (`sm_86` Ampere, `sm_120a` Blackwell, `sm_121a` DGX Spark/N1X) backend &
//! HuggingFace safetensors loader for `lunatic-local`.

include!(concat!(env!("OUT_DIR"), "/cubins.rs"));

pub mod config;
pub mod host;
pub use model::glm5_config;
pub use model::nemochonk_config;
pub mod qwen4_config;
#[cfg(feature = "cuda")]
pub mod qwen4_slots;
pub use model::safetensors;
pub mod toy_ckpt;

#[cfg(feature = "cuda")]
pub mod caramel;
#[cfg(feature = "cuda")]
pub mod cluster;
#[cfg(feature = "cuda")]
pub mod cohere_asr;
#[cfg(feature = "cuda")]
pub mod dflash;
#[cfg(feature = "cuda")]
pub mod dory2;
#[cfg(feature = "cuda")]
pub mod draft_tree;
#[cfg(feature = "cuda")]
pub mod engine;
#[cfg(feature = "cuda")]
pub mod flint;
#[cfg(feature = "cuda")]
pub mod glimmer;
#[cfg(feature = "cuda")]
pub mod glimmer_dflash2;
#[cfg(feature = "cuda")]
pub mod glimmer_hf;
#[cfg(feature = "cuda")]
pub mod glimmer_q4k;
#[cfg(feature = "cuda")]
pub mod glm5_runner;
#[cfg(feature = "cuda")]
pub mod glm5_vision;
#[cfg(feature = "cuda")]
pub mod glm5_weights;
#[cfg(feature = "cuda")]
pub mod hunyuan;
#[cfg(feature = "cuda")]
pub mod kv_snapshot;
#[cfg(feature = "cuda")]
pub mod moe_stream;
#[cfg(feature = "cuda")]
pub mod mtp;
#[cfg(feature = "cuda")]
pub mod nemochonk_runner;
#[cfg(feature = "cuda")]
pub mod nemochonk_tp;
#[cfg(feature = "cuda")]
pub mod nemochonk_weights;
#[cfg(feature = "cuda")]
pub mod nemotron3_diar;
#[cfg(feature = "cuda")]
pub mod nemotron_asr;
#[cfg(feature = "cuda")]
pub mod nemotron_decision;
#[cfg(feature = "cuda")]
pub mod nemotron_h;
#[cfg(feature = "cuda")]
pub mod nemotron_h_runner;
#[cfg(feature = "cuda")]
pub mod pplx_decider;
#[cfg(feature = "cuda")]
pub use nemotron_h_runner::NemotronHRunner;
#[cfg(feature = "cuda")]
pub mod nemotron_transcribe;
#[cfg(feature = "cuda")]
pub mod neutrino;
#[cfg(feature = "cuda")]
pub mod params;
#[cfg(feature = "cuda")]
pub mod qsc_cuda;
#[cfg(feature = "cuda")]
pub mod qwen35;
#[cfg(feature = "cuda")]
pub mod qwen35_hf;
#[cfg(feature = "cuda")]
pub mod qwen3_tts;
#[cfg(feature = "cuda")]
pub mod qwen4;
#[cfg(feature = "cuda")]
pub mod qwen4_dflash2;
#[cfg(feature = "cuda")]
pub mod qwen4_runner;
#[cfg(feature = "cuda")]
pub mod qwen4_weights;
#[cfg(feature = "cuda")]
pub mod rdma;
#[cfg(feature = "cuda")]
pub mod rdma_proxy;
#[cfg(feature = "cuda")]
pub mod runner;
#[cfg(feature = "cuda")]
pub mod runtime;
#[cfg(feature = "cuda")]
pub mod tp;
#[cfg(feature = "cuda")]
pub mod vision;
#[cfg(feature = "cuda")]
#[cfg(feature = "cuda")]
pub mod voice_id;
#[cfg(feature = "cuda")]
pub mod weights;
#[cfg(feature = "cuda")]
pub mod whisper;

#[cfg(feature = "cuda")]
pub use caramel::CaramelCuda;
#[cfg(feature = "cuda")]
pub use cohere_asr::CohereAsrCuda;
#[cfg(feature = "cuda")]
pub use dflash::{DFlashCuda, DFlashGgufConfig, DFlashProposal, discover_dflash_gguf};
#[cfg(feature = "cuda")]
pub use engine::CudaEngine;
#[cfg(feature = "cuda")]
pub use flint::{FlintCuda, FlintCudaConfig};
#[cfg(feature = "cuda")]
pub use glimmer::GlimmerCuda;
#[cfg(feature = "cuda")]
pub use glimmer_q4k::{GlimmerCudaConfig, GlimmerQ4kCuda};
#[cfg(feature = "cuda")]
pub use glm5_runner::Glm5Engine;
#[cfg(feature = "cuda")]
pub use hunyuan::{HunyuanCuda, HyCudaConfig};
#[cfg(feature = "cuda")]
pub use nemochonk_runner::NemoChonkCuda;
#[cfg(feature = "cuda")]
pub use nemochonk_tp::{NemoChonkEngine, NemoChonkTp, NemoTpShard};
#[cfg(feature = "cuda")]
pub use nemotron_asr::NemotronAsrCuda;
#[cfg(feature = "cuda")]
pub use nemotron_decision::NemotronDecisionCuda;
#[cfg(feature = "cuda")]
pub use nemotron_h::NemotronHCuda;
#[cfg(feature = "cuda")]
pub use nemotron_transcribe::Nemotron35TranscribeCuda;
#[cfg(feature = "cuda")]
pub use nemotron3_diar::Nemotron3DiarCuda;
#[cfg(feature = "cuda")]
pub use qwen3_tts::Qwen3TtsCuda;
#[cfg(feature = "cuda")]
pub use qwen4::{PleModePref, Qwen4Cuda as Qwen4QscCuda, Qwen4CudaConfig};
#[cfg(feature = "cuda")]
pub use qwen4_runner::Qwen4Cuda;
#[cfg(feature = "cuda")]
pub use qwen4_weights::Qwen4ExpertsPrecision;
#[cfg(feature = "cuda")]
pub use qwen35::{Qwen35Cuda, Qwen35CudaConfig};
#[cfg(feature = "cuda")]
pub use runner::{CudaOpts, CudaSampleCfg, CudaSpecStats, InklingCuda};
#[cfg(feature = "cuda")]
pub use vision::{VisionEncoderCuda, glimmer_hf_vision_proj_dim};
#[cfg(feature = "cuda")]
pub use voice_id::{EcapaCuda, EcapaProfile};
#[cfg(feature = "cuda")]
pub use whisper::WhisperCuda;
