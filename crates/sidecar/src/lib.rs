//! The repacked cache: the GGUF's weight bytes, relaid out for wide loads.
//! Layout changes; values never do.

mod header;
mod read;
mod write;

pub use header::{
    BundleProjKind, Entry, ExpertBundleGroup, SidecarHeader, BUNDLE_ALIGN, MAGIC, SUB_ALIGN,
    VERSION, VERSION_V2,
};
pub use read::{moe_sidecar_path, Sidecar};
pub use write::{build, build_moe_streaming, plan_moe_streaming, MoeBundleOpts, MoeLayout};

/// Canonical id <-> enum, exposed so binary formats stay self-describing.
pub fn canonical_id(c: quant::Canonical) -> u32 {
    header::canonical_to_u32(c)
}
