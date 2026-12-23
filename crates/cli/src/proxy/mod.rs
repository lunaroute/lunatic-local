//! Proxy configuration, discovery and residency.

mod child;
pub mod config;
mod discovery;
mod http;
mod pool;
pub mod registry;
mod route;
mod upstream;

#[cfg(test)]
pub(crate) mod fixtures;

#[cfg(test)]
mod tests;

// Consumed by the proxy HTTP and lifecycle modules added in later tasks.
pub(crate) use pool::{Lease, Pools};
pub use registry::{Entry, Kind, Registry};

use anyhow::Result;
use hyper::StatusCode;
use std::path::Path;

/// An HTTP status and message produced while validating or discovering a proxy route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Problem(pub(crate) StatusCode, pub(crate) String);

/// Annotated sample configuration printed by `proxy --example-config`.
pub const EXAMPLE: &str = include_str!("example.yaml");

/// Validate the proxy configuration at `path` and return the `--check` report.
pub fn check(path: &Path) -> Result<String> {
    let config = config::Config::read(path)?;
    let registry = registry::Registry::inspect(config)?;
    Ok(registry.report())
}
