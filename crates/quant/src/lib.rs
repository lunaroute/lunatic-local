//! ggml quantization types: canonical layouts, decoders, and the CPU reference
//! the GPU kernels are checked against.

mod canonical;

mod dequant;
mod ggml_tables;

pub use canonical::{type_histogram, Canonical, Family};
pub use dequant::{dequant_block, dequant_row, gemv_ref, quantize_acts};

/// The on-disk type table lives in `gguf`; `quant` owns decoding and layout.
pub use gguf::GgufType as GgmlType;
