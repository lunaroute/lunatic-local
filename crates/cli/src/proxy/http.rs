//! Bounded HTTP relay, request admission and connection lifecycle for proxy mode.

use super::discovery;
use super::route;
use super::upstream::{self, Driver};
use super::{Lease, Pools, Problem, Registry};
use anyhow::Result;
use bytes::Bytes;
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Body as HttpBody, Frame, Incoming, SizeHint};
use hyper::header::{
    HeaderMap, HeaderName, CONTENT_LENGTH, CONTENT_TYPE, HOST,
};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;

const MAX_REQUESTS: usize = 64;
const MAX_RESERVED_BYTES: u32 = 512 << 20;
const CONN_GRACE: Duration = Duration::from_secs(2);
const CONN_CLEANUP_BOUND: Duration = Duration::from_secs(2);
const STATUS_TIMEOUT: Duration = Duration::from_secs(1);
const STATUS_BODY_LIMIT: usize = 64 * 1024;
const FORWARD_HEADERS: [&str; 4] = [
    "content-type",
    "x-session-id",
    "x-lunatic-session",
    "typesafe-danger-zone-images",
];
const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

pub(super) type Body = UnsyncBoxBody<Bytes, hyper::Error>;

pub(super) struct Limits {
    pub(super) requests: usize,
    pub(super) bytes: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { requests: MAX_REQUESTS, bytes: MAX_RESERVED_BYTES }
    }
}

pub(super) struct State {
    registry: Arc<Registry>,
    pools: Pools,
    requests: Arc<Semaphore>,
    bytes: Arc<Semaphore>,
    stop: watch::Sender<bool>,
    started_ms: u128,
}

impl State {
    pub(super) fn new(registry: Arc<Registry>, limits: Limits) -> State {
        let pools = Pools::start(registry.clone());
        let (stop, _) = watch::channel(false);
        let started_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        State {
            registry,
            pools,
            requests: Arc::new(Semaphore::new(limits.requests)),
            bytes: Arc::new(Semaphore::new(limits.bytes as usize)),
            stop,
            started_ms,
        }
    }
}

/// Serve proxy HTTP requests on `listener` until `shutdown` resolves.
pub(crate) async fn serve(
    listener: TcpListener,
    registry: Arc<Registry>,
    shutdown: oneshot::Receiver<()>,
) -> Result<()> {
    let state = Arc::new(State::new(registry, Limits::default()));
    serve_state(listener, state, shutdown).await
}

/// Serve requests with a caller-constructed state (injected admission capacities in tests).
pub(super) async fn serve_state(
    listener: TcpListener,
    state: Arc<State>,
    shutdown: oneshot::Receiver<()>,
) -> Result<()> {
    let mut connections: JoinSet<()> = JoinSet::new();
    let mut shutdown = std::pin::pin!(shutdown);
    let mut accept_error = None;
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    let connection_state = state.clone();
                    let stop = state.stop.subscribe();
                    connections.spawn(serve_connection(stream, connection_state, stop));
                }
                Err(err) => {
                    accept_error = Some(err);
                    break;
                }
            },
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
        }
    }
    let _ = state.stop.send(true);
    state.pools.shutdown().await;
    let drained = tokio::time::timeout(CONN_CLEANUP_BOUND, async {
        while connections.join_next().await.is_some() {}
    })
    .await;
    if drained.is_err() {
        connections.abort_all();
        while connections.join_next().await.is_some() {}
    }
    match accept_error {
        Some(err) => Err(anyhow::Error::new(err).context("accept proxy request")),
        None => Ok(()),
    }
}

async fn serve_connection(stream: TcpStream, state: Arc<State>, mut stop: watch::Receiver<bool>) {
    let _ = stream.set_nodelay(true);
    let peer = clone_socket(&stream);
    let service_state = state.clone();
    let service = service_fn(move |req: Request<Incoming>| {
        let state = service_state.clone();
        async move { Ok::<_, Infallible>(handle(req, state).await) }
    });
    let conn =
        http1::Builder::new().serve_connection(TokioIo::new(stream), service);
    tokio::pin!(conn);
    let peer = async move {
        match peer {
            Some(peer) => peer_gone(peer).await,
            None => std::future::pending::<()>().await,
        }
    };
    tokio::pin!(peer);
    let stopping = async {
        loop {
            if *stop.borrow_and_update() {
                return;
            }
            if stop.changed().await.is_err() {
                return;
            }
        }
    };
    tokio::pin!(stopping);
    tokio::select! {
        _ = conn.as_mut() => {}
        _ = peer.as_mut() => {
            // shortcut: a peer FIN cancels even before response headers; clients that
            // half-close the write side before reading a response are not supported.
        }
        _ = stopping.as_mut() => {
            conn.as_mut().graceful_shutdown();
            let _ = tokio::time::timeout(CONN_GRACE, conn.as_mut()).await;
        }
    }
}

#[cfg(unix)]
fn clone_socket(stream: &TcpStream) -> Option<TcpStream> {
    use std::os::fd::{AsRawFd, FromRawFd};
    // CLOEXEC so supervised children spawned while a connection is open never
    // inherit the duplicate and keep the peer connection alive.
    let fd = unsafe { libc::fcntl(stream.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if fd < 0 {
        return None;
    }
    let std_stream = unsafe { std::net::TcpStream::from_raw_fd(fd) };
    std_stream.set_nonblocking(true).ok()?;
    TcpStream::from_std(std_stream).ok()
}

#[cfg(not(unix))]
fn clone_socket(_stream: &TcpStream) -> Option<TcpStream> {
    None
}

async fn peer_gone(socket: TcpStream) {
    let mut byte = [0u8; 1];
    loop {
        match socket.peek(&mut byte).await {
            Ok(0) | Err(_) => return,
            Ok(_) => tokio::time::sleep(Duration::from_millis(10)).await,
        }
    }
}

async fn handle(req: Request<Incoming>, state: Arc<State>) -> Response<Body> {
    match *req.method() {
        Method::GET => get(req, &state).await,
        Method::POST => post(req, state).await,
        _ => problem_response(Problem::new(StatusCode::METHOD_NOT_ALLOWED, "method not allowed".to_string())),
    }
}

async fn get(req: Request<Incoming>, state: &State) -> Response<Body> {
    let path = req.uri().path();
    if matches!(path, "/status" | "/v1/status") {
        let targets = {
            let views = state.pools.views.read().unwrap_or_else(|e| e.into_inner());
            discovery::live_status_targets(&state.registry, &views)
        };
        let mut child_status = BTreeMap::new();
        if !targets.is_empty() {
            let mut fetches = JoinSet::new();
            for (id, addr) in targets {
                fetches.spawn(async move {
                    let res = tokio::time::timeout(
                        STATUS_TIMEOUT,
                        upstream::get_json(addr, "/status", STATUS_BODY_LIMIT),
                    )
                    .await;
                    (id, res.ok().and_then(Result::ok))
                });
            }
            while let Some(joined) = fetches.join_next().await {
                if let Ok((id, Some(val))) = joined {
                    child_status.insert(id, val);
                }
            }
        }
        let views = state.pools.views.read().unwrap_or_else(|e| e.into_inner());
        let value = discovery::status(&state.registry, &views, state.started_ms, &child_status);
        return json_response(StatusCode::OK, &value);
    }
    let views = state.pools.views.read().unwrap_or_else(|e| e.into_inner());
    match discovery::get(&state.registry, &views, path) {
        Ok(value) => json_response(StatusCode::OK, &value),
        Err(problem) => problem_response(problem),
    }
}

async fn post(req: Request<Incoming>, state: Arc<State>) -> Response<Body> {
    let (parts, incoming) = req.into_parts();
    let path = parts.uri.path().to_string();
    let Some(limit) = route::limit(&path) else {
        return problem_response(Problem::new(StatusCode::NOT_FOUND, "not found".to_string()));
    };
    let request_permit = match state.requests.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return problem_response(Problem::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "proxy request capacity is exhausted".to_string(),
            ));
        }
    };
    let chunked = parts.headers.contains_key(hyper::header::TRANSFER_ENCODING);
    let content_len = if chunked {
        None
    } else {
        parts
            .headers
            .get(CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<usize>().ok())
    };
    if content_len.is_some_and(|len| len > limit) {
        return problem_response(Problem::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body exceeds {limit} bytes"),
        ));
    }
    let reserve = content_len.unwrap_or(limit);
    let byte_permit = if reserve == 0 {
        None
    } else {
        match u32::try_from(reserve)
            .ok()
            .and_then(|n| state.bytes.clone().try_acquire_many_owned(n).ok())
        {
            Some(permit) => Some(permit),
            None => {
                return problem_response(Problem::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "proxy upload capacity is exhausted".to_string(),
                ));
            }
        }
    };
    let incoming_tokens = connection_tokens(&parts.headers);
    let content_type = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = match Limited::new(incoming, limit).collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(err) if err.downcast_ref::<LengthLimitError>().is_some() => {
            return problem_response(Problem::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("request body exceeds {limit} bytes"),
            ));
        }
        Err(_) => {
            return problem_response(Problem::new(
                StatusCode::BAD_REQUEST,
                "request body could not be read".to_string(),
            ));
        }
    };
    let entry = match route::select(&state.registry, &parts.uri, &content_type, &body) {
        Ok(entry) => entry,
        Err(problem) => return problem_response(problem),
    };
    let deadline = tokio::time::Instant::now() + state.registry.config.wait;
    let lease = match state.pools.acquire(entry, deadline).await {
        Ok(lease) => lease,
        Err(problem) => return problem_response(problem),
    };
    let target = parts.uri.path_and_query().map(|pq| pq.as_str()).unwrap_or("/").to_string();
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(target)
        .header(HOST, lease.addr.to_string())
        .header(CONTENT_LENGTH, body.len().to_string());
    for name in FORWARD_HEADERS {
        if incoming_tokens.iter().any(|token| token == name) {
            continue;
        }
        for value in parts.headers.get_all(name) {
            builder = builder.header(name, value.clone());
        }
    }
    let upstream_request = match builder.body(Full::new(body)) {
        Ok(request) => request,
        Err(_) => {
            return problem_response(Problem::new(
                StatusCode::BAD_GATEWAY,
                "proxy child request could not be built".to_string(),
            ));
        }
    };
    let (response, driver) = match upstream::send(lease.addr, upstream_request).await {
        Ok(pair) => pair,
        Err(_) => {
            lease.suspect();
            return problem_response(Problem::new(
                StatusCode::BAD_GATEWAY,
                "proxy child request failed".to_string(),
            ));
        }
    };
    let suspected = response.status() == StatusCode::SERVICE_UNAVAILABLE;
    if suspected {
        lease.suspect();
    }
    drop(byte_permit);
    let (mut parts, incoming) = response.into_parts();
    strip_hop_by_hop(&mut parts.headers);
    let relay = Relay {
        incoming: Box::pin(incoming),
        _driver: driver,
        lease,
        _request_permit: request_permit,
        suspected,
    };
    Response::from_parts(parts, relay.boxed_unsync())
}

struct Relay {
    incoming: Pin<Box<Incoming>>,
    _driver: Driver,
    lease: Lease,
    _request_permit: OwnedSemaphorePermit,
    suspected: bool,
}

impl HttpBody for Relay {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Bytes>, hyper::Error>>> {
        let this = self.get_mut();
        match this.incoming.as_mut().poll_frame(cx) {
            Poll::Ready(Some(Err(err))) => {
                if !this.suspected {
                    this.suspected = true;
                    this.lease.suspect();
                }
                Poll::Ready(Some(Err(err)))
            }
            other => other,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.incoming.as_ref().get_ref().is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.incoming.as_ref().get_ref().size_hint()
    }
}

fn connection_tokens(headers: &HeaderMap) -> Vec<String> {
    headers
        .get_all(hyper::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|token| token.trim().to_ascii_lowercase())
        .filter(|token| !token.is_empty())
        .collect()
}

fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let tokens = connection_tokens(headers);
    let names: Vec<HeaderName> = headers.keys().cloned().collect();
    for name in names {
        let listed = tokens.iter().any(|token| token == name.as_str());
        if listed || HOP_BY_HOP.contains(&name.as_str()) {
            headers.remove(&name);
        }
    }
}

fn full_body(bytes: Bytes) -> Body {
    Full::new(bytes)
        .map_err(|never: Infallible| -> hyper::Error { match never {} })
        .boxed_unsync()
}

fn json_response(status: StatusCode, value: &Value) -> Response<Body> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(full_body(Bytes::from(value.to_string())))
        .expect("static response headers are valid")
}

fn problem_response(problem: Problem) -> Response<Body> {
    let error = match problem.code {
        Some(code) => json!({ "message": problem.message, "code": code }),
        None => json!({ "message": problem.message }),
    };
    json_response(problem.status, &json!({ "error": error }))
}
