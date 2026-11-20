//! The repacked cache: the GGUF's weight bytes, relaid out for wide loads.
//! Layout changes; values never do.

mod header;
mod read;
mod write;

pub use header::{Entry, SidecarHeader, MAGIC};
pub use read::Sidecar;
pub use write::build;

/// Canonical id <-> enum, exposed so binary formats stay self-describing.
pub fn canonical_id(c: quant::Canonical) -> u32 {
    header::canonical_to_u32(c)
}
