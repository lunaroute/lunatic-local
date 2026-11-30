//! Model graph: hyperparameters, block kinds, and the complete tensor
//! inventory for the qwen35 architecture (48 GDN + 16 gated-attention trunk
//! blocks + 1 MTP layer), ported from llama.cpp/src/models/qwen35.cpp.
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
