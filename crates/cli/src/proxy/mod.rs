//! Proxy configuration, discovery and residency.

pub mod config;
pub mod registry;

#[cfg(test)]
pub(crate) mod fixtures;

pub use registry::{Entry, Kind, Registry};

use anyhow::Result;
use std::path::Path;

/// Annotated sample configuration printed by `proxy --example-config`.
pub const EXAMPLE: &str = include_str!("example.yaml");

/// Validate the proxy configuration at `path` and return the `--check` report.
pub fn check(path: &Path) -> Result<String> {
    let config = config::Config::read(path)?;
    let registry = registry::Registry::inspect(config)?;
    Ok(registry.report())
}
