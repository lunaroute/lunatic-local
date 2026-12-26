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

pub(crate) use pool::{Lease, Pools};
pub use registry::{Entry, Kind, Registry};

use anyhow::{Context, Result};
use hyper::StatusCode;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::signal::unix::{Signal, SignalKind};
use tokio::sync::oneshot;

/// An HTTP status, message and optional machine-readable code produced while validating or
/// discovering a proxy route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Problem {
    pub(crate) status: StatusCode,
    pub(crate) message: String,
    pub(crate) code: Option<&'static str>,
}

impl Problem {
    pub(crate) fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Problem { status, message: message.into(), code: None }
    }

    pub(crate) fn coded(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Problem { status, message: message.into(), code: Some(code) }
    }
}

/// Annotated sample configuration printed by `proxy --example-config`.
pub const EXAMPLE: &str = include_str!("example.yaml");

/// Validate the proxy configuration at `path` and return the `--check` report.
pub fn check(path: &Path) -> Result<String> {
    let config = config::Config::read(path)?;
    let registry = registry::Registry::inspect(config)?;
    Ok(registry.report())
}

/// Validate `path`, bind the configured address and serve until SIGINT or SIGTERM.
pub fn run(path: &Path) -> Result<()> {
    let config = config::Config::read(path)?;
    let addr = config.addr;
    let wait = config.wait;
    let registry = registry::Registry::inspect(config)?;
    for warning in &registry.warnings {
        eprintln!("proxy: warning: {warning}");
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    runtime.block_on(serve(addr, wait, Arc::new(registry)))
}

async fn serve(addr: std::net::SocketAddr, wait: Duration, registry: Arc<registry::Registry>) -> Result<()> {
    // Install both handlers before binding or starting children so signals during an eager
    // launch still initiate shutdown.
    let mut interrupt = tokio::signal::unix::signal(SignalKind::interrupt())
        .context("install SIGINT handler")?;
    let mut terminate = tokio::signal::unix::signal(SignalKind::terminate())
        .context("install SIGTERM handler")?;
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind proxy listener on {addr}"))?;
    eprintln!("proxy: listening on {addr} (wait_timeout_s={})", wait.as_secs());
    let started = Instant::now();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let mut shutdown_tx = Some(shutdown_tx);
    let server = http::serve(listener, registry, shutdown_rx);
    tokio::pin!(server);
    let result = tokio::select! {
        result = &mut server => result,
        name = wait_for_signal(&mut interrupt, &mut terminate) => {
            eprintln!("proxy: received {name}; draining live responses");
            if let Some(tx) = shutdown_tx.take() {
                let _ = tx.send(());
            }
            server.await
        }
    };
    let elapsed = started.elapsed();
    match &result {
        Ok(()) => eprintln!("proxy: stopped after {:.2}s", elapsed.as_secs_f64()),
        Err(err) => eprintln!("proxy: stopped after {:.2}s: {err:#}", elapsed.as_secs_f64()),
    }
    result
}

async fn wait_for_signal(interrupt: &mut Signal, terminate: &mut Signal) -> &'static str {
    tokio::select! {
        _ = interrupt.recv() => "SIGINT",
        _ = terminate.recv() => "SIGTERM",
    }
}
