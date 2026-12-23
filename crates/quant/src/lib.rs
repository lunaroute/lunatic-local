//! ggml quantization types: canonical layouts, decoders, and the CPU reference
//! the GPU kernels are checked against.

mod canonical;

mod dequant;
pub mod ggml_tables;

pub use canonical::{segments, type_histogram, Canonical, Family, STREAM_CODES, STREAM_PARAMS};
pub use dequant::{
    dequant_block, dequant_row, fp8_e4m3_to_f32, gemv_ref, gemv_ref_f32, pack_f32_to_q8_0_row,
    quantize_acts, ue4m3_to_fp32_half, ue8m0_to_fp32_half,
};

/// The on-disk type table lives in `gguf`; `quant` owns decoding and layout.
pub use gguf::GgufType as GgmlType;
