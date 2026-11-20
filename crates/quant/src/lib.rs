//! ggml quantization types: canonical layouts, decoders, and the CPU reference
//! the GPU kernels are checked against.

mod canonical;

pub use canonical::{type_histogram, Canonical};

/// The on-disk type table lives in `gguf`; `quant` owns decoding and layout.
pub use gguf::GgufType as GgmlType;
