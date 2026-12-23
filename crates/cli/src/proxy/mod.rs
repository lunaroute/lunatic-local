//! Proxy configuration, discovery and residency.

pub mod config;

/// Annotated sample configuration printed by `proxy --example-config`.
pub const EXAMPLE: &str = include_str!("example.yaml");
