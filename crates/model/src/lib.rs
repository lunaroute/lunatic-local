//! Model graphs, hyperparameters, CPU reference oracles, and Vulkan decode
//! engines for `lunatic-local` (`qwen35`, `inkling2_loop`, and `dflash`/DSpark).
pub mod blocks;
pub mod burst_draft;
pub mod config;
pub mod cpu;
pub mod cpu_lane;
pub mod dspark;
#[cfg(feature = "vulkan")]
pub mod dflash_gpu;
#[cfg(feature = "vulkan")]
pub mod dspark_gpu;
pub mod flint;
#[cfg(feature = "vulkan")]
pub mod flint_gpu;
pub mod forward;
#[cfg(feature = "vulkan")]
pub mod gpu;
#[cfg(feature = "vulkan")]
pub mod gpu_prefill;
pub mod inkling;
#[cfg(feature = "vulkan")]
pub mod inkling_gpu;
pub mod qwen35;
#[cfg(feature = "vulkan")]
pub mod qwen35_gpu;
#[cfg(feature = "vulkan")]
pub mod qwen35_metal;
#[cfg(feature = "vulkan")]
mod qwen35_prefill;
pub mod qwen4;
#[cfg(feature = "vulkan")]
pub mod qwen4_dflash2_gpu;
#[cfg(feature = "vulkan")]
pub mod qwen4_gpu;
pub mod suffix;
#[cfg(feature = "vulkan")]
mod qwen4_prefill;
pub mod sample;
#[cfg(feature = "vulkan")]
pub mod vision;
#[cfg(feature = "vision")]
pub mod vision_input;

pub use blocks::{validate, BlockKind, Inventory};
pub use config::Config;
