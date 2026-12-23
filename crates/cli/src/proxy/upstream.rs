//! Cancellable loopback HTTP client for proxy children.
// Consumed by the proxy scheduling and HTTP modules added in later tasks.
#![allow(dead_code)]

use anyhow::{Context, Result};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Incoming;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::net::SocketAddr;
use std::time::Duration;
use tokio::task::JoinHandle;

const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);

/// Aborts the HTTP/1 connection task when dropped, including while awaiting response headers.
pub(super) struct Driver {
    task: JoinHandle<()>,
    sender: hyper::client::conn::http1::SendRequest<Full<Bytes>>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(super) async fn send(
    addr: SocketAddr,
    req: Request<Full<Bytes>>,
) -> Result<(Response<Incoming>, Driver)> {
    let stream = tokio::net::TcpStream::connect(addr)
        .await
        .with_context(|| format!("connect proxy child {addr}"))?;
    let _ = stream.set_nodelay(true);
    let (sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .with_context(|| format!("initialise proxy child request to {addr}"))?;
    let task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut driver = Driver { task, sender };
    let response = driver
        .sender
        .send_request(req)
        .await
        .with_context(|| format!("send proxy child request to {addr}"))?;
    Ok((response, driver))
}

fn get_request(addr: SocketAddr, path: &str) -> Result<Request<Full<Bytes>>> {
    Ok(Request::builder()
        .method("GET")
        .uri(path)
        .header(hyper::header::HOST, format!("{}:{}", addr.ip(), addr.port()))
        .body(Full::new(Bytes::new()))?)
}

pub(super) async fn get_json(addr: SocketAddr, path: &str, limit: usize) -> Result<Value> {
    let (response, driver) = send(addr, get_request(addr, path)?).await?;
    anyhow::ensure!(
        response.status() == StatusCode::OK,
        "proxy child {addr}{path} returned {}",
        response.status()
    );
    let body = Limited::new(response.into_body(), limit)
        .collect()
        .await
        .map_err(|e| anyhow::anyhow!("read proxy child {addr}{path} response: {e}"))?;
    let value = serde_json::from_slice(&body.to_bytes())
        .with_context(|| format!("parse proxy child {addr}{path} response"))?;
    drop(driver);
    Ok(value)
}

pub(super) async fn healthy(addr: SocketAddr) -> bool {
    let check = async {
        let (response, _driver) = send(addr, get_request(addr, "/health")?).await?;
        Ok::<_, anyhow::Error>(response.status() == StatusCode::OK)
    };
    matches!(tokio::time::timeout(HEALTH_TIMEOUT, check).await, Ok(Ok(true)))
}
