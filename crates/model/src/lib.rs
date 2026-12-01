//! Model graphs, hyperparameters, CPU reference oracles, and Vulkan decode
//! engines for `lunatic-local` (`qwen35`, `inkling2_loop`, and `dflash`/DSpark).
pub mod blocks;
pub mod config;
pub mod cpu;
pub mod forward;
pub mod cpu_lane;
pub mod dspark;
pub mod dspark_gpu;
pub mod inkling;
pub mod inkling_gpu;
pub mod sample;
pub mod gpu;

pub use blocks::{validate, BlockKind, Inventory};
pub use config::Config;
