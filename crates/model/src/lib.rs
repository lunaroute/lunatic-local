//! Model graphs, hyperparameters, CPU reference oracles, and Vulkan decode
//! engines for `lunatic-local` (`qwen35`, `inkling2_loop`, and `dflash`/DSpark).
pub mod asr_cache;
pub mod blocks;
pub mod burst_draft;
pub mod caramel;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod caramel_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod caramel_vk;
pub mod cohere_asr;
pub mod cohere_asr_cpu;
#[cfg(feature = "vulkan")]
pub mod cohere_asr_gpu;
pub mod cohere_audio;
pub mod config;
pub mod cpu;
pub mod cpu_lane;
pub mod dory2;
#[cfg(feature = "vulkan")]
pub mod dory2_gpu;
pub mod dory2_hf;
pub mod dspark;
#[cfg(feature = "vulkan")]
pub mod dflash_gpu;
#[cfg(feature = "vulkan")]
pub mod dspark_gpu;
pub mod flint;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod glimmer;
pub mod glm5_config;
pub mod glimmer_vk;
#[cfg(feature = "vulkan")]
pub mod flint_gpu;
#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub mod glimmer_xe;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod glimmer_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod hunyuan_gpu;
pub mod forward;
#[cfg(feature = "vulkan")]
pub mod gpu;
#[cfg(feature = "vulkan")]
pub mod gpu_prefill;
pub mod inkling;
pub mod neutrino;
#[cfg(feature = "vulkan")]
pub mod inkling_gpu;
#[cfg(feature = "vulkan")]
pub mod moe_stream;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod nemochonk;
pub mod nemochonk_config;
pub mod nemotron3_diar;
#[cfg(feature = "vulkan")]
pub mod nemotron3_diar_gpu;
pub mod nemotron_asr;
#[cfg(feature = "vulkan")]
pub mod nemotron_asr_gpu;
pub mod nemotron_decision;
#[cfg(feature = "vulkan")]
pub(crate) mod decider_b256;
pub mod nemotron_decision_hf;
pub mod pplx_decider;
#[cfg(feature = "vulkan")]
pub mod pplx_decider_gpu;
pub mod pplx_decider_hf;
pub mod pplx_locate;
#[cfg(feature = "vulkan")]
pub mod nemotron_decision_gpu;
#[cfg(feature = "vulkan")]
mod nemotron_decision_state;
pub mod nemotron_h;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_gpu;
pub mod nemotron_transcribe;
#[cfg(feature = "vulkan")]
pub mod nemotron_transcribe_gpu;
pub mod qwen35;
#[cfg(feature = "vulkan")]
pub mod qwen35_gpu;
#[cfg(feature = "vulkan")]
pub mod qwen35_metal;
#[cfg(feature = "vulkan")]
mod qwen35_prefill;
pub mod qwen3_tts;
pub mod qwen3_tts_audio;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen3_tts_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod qwen3_tts_vk;
pub mod qwen4;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen4_decode_ahead;
#[cfg(feature = "vulkan")]
pub mod qwen4_dflash2_gpu;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen4_dflash2_lanes;
#[cfg(feature = "vulkan")]
pub mod qwen4_gpu;
pub mod qwen4_spec;
pub mod safetensors;
pub mod silero_vad;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod spec_gpu;
pub mod tinyasr;
pub mod speaker_embedding;
pub mod suffix;
#[cfg(feature = "vulkan")]
mod qwen4_prefill;
#[cfg(feature = "vulkan")]
mod qwen4_wht;
pub mod sample;
pub mod tts_cache;
pub mod vision;
#[cfg(feature = "vulkan")]
pub mod weight_image;
pub mod whisper;
pub mod whisper_cpu;
#[cfg(feature = "vulkan")]
pub mod whisper_gpu;

pub use blocks::{validate, BlockKind, Inventory};
pub use config::Config;

/// True when the Vulkan device can run the Qwen3-TTS kernels (32-lane subgroups).
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub fn tts_vulkan_supported(gpu: &vk::Gpu) -> bool {
    kernels::tts::tts_supported(gpu)
}
