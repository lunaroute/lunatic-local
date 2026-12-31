//! Loopback HTTP relay, admission and disconnect tests for proxy mode.

use super::config::Config;
use super::fixtures;
use super::http;
use super::registry::{DiarHost, Registry};
use super::route;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::{HeaderMap, Request, Response, StatusCode};
use serde_json::Value;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant as StdInstant};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const WAIT: Duration = Duration::from_secs(20);

struct Harness {
    _models: TempDir,
    control: TempDir,
    reg: Arc<Registry>,
}

impl Harness {
    fn new(yaml: &str) -> Harness {
        let (models, _) = fixtures::demo();
        let cfg = Config::parse(yaml, models.path()).unwrap();
        let host = DiarHost { metal: true, ..DiarHost::default() };
        let reg = Registry::inspect_with_devices(cfg, host).unwrap();
        let control = tempfile::tempdir().unwrap();
        for entry in reg.entries.values() {
            fixtures::fake(entry, control.path());
            fixtures::set_gate(control.path(), &entry.id, "go");
        }
        Harness { _models: models, control, reg: Arc::new(reg) }
    }

    fn path(&self) -> &Path {
        self.control.path()
    }

    fn gate(&self, id: &str, name: &str) {
        fixtures::set_gate(self.path(), id, name);
    }

    fn clear(&self, id: &str, name: &str) {
        fixtures::clear_gate(self.path(), id, name);
    }

    fn start_pids(&self, id: &str) -> Vec<u32> {
        fixtures::start_pids(self.path(), id)
    }

    fn health_count(&self, id: &str) -> usize {
        fixtures::event_count(self.path(), id, "health")
    }

    fn post_attempts(&self, id: &str) -> usize {
        fixtures::post_attempts(self.path(), id)
    }

    fn requests(&self, id: &str) -> Vec<Value> {
        fixtures::requests(self.path(), id)
    }
}

struct Proxy {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: JoinHandle<anyhow::Result<()>>,
}

impl Proxy {
    async fn start(reg: Arc<Registry>) -> Proxy {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = oneshot::channel();
        let task = tokio::spawn(http::serve(listener, reg, rx));
        Proxy { addr, shutdown: Some(tx), task }
    }

    async fn start_limited(reg: Arc<Registry>, requests: usize, bytes: u32) -> Proxy {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(http::State::new(reg, http::Limits { requests, bytes }));
        let (tx, rx) = oneshot::channel();
        let task = tokio::spawn(http::serve_state(listener, state, rx));
        Proxy { addr, shutdown: Some(tx), task }
    }

    async fn stop(mut self) {
        let _ = self.shutdown.take().unwrap().send(());
        tokio::time::timeout(WAIT, self.task)
            .await
            .expect("proxy did not stop")
            .expect("proxy task panicked")
            .expect("proxy serve returned an error");
    }
}

fn get(addr: SocketAddr, target: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method("GET")
        .uri(target)
        .header("host", addr.to_string())
        .body(Full::new(Bytes::new()))
        .unwrap()
}

fn post(
    addr: SocketAddr,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Request<Full<Bytes>> {
    let mut builder = Request::builder().method("POST").uri(target).header("host", addr.to_string());
    for (key, value) in headers {
        builder = builder.header(*key, *value);
    }
    builder.body(Full::new(Bytes::copy_from_slice(body))).unwrap()
}

async fn call(
    addr: SocketAddr,
    req: Request<Full<Bytes>>,
) -> anyhow::Result<(StatusCode, HeaderMap, Bytes)> {
    tokio::time::timeout(WAIT, async {
        let (response, driver) = super::upstream::send(addr, req).await?;
        let (parts, body) = response.into_parts();
        let bytes = body.collect().await.map_err(|e| anyhow::anyhow!("{e}"))?.to_bytes();
        drop(driver);
        Ok((parts.status, parts.headers, bytes))
    })
    .await
    .map_err(|_| anyhow::anyhow!("proxy request timed out"))?
}

async fn send_response(
    addr: SocketAddr,
    req: Request<Full<Bytes>>,
) -> (Response<Incoming>, super::upstream::Driver) {
    tokio::time::timeout(WAIT, super::upstream::send(addr, req))
        .await
        .expect("proxy response headers timed out")
        .unwrap()
}

fn raw_request(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Vec<u8> {
    let mut head = format!("{method} {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    let framed = headers.iter().any(|(key, _)| {
        key.eq_ignore_ascii_case("content-length") || key.eq_ignore_ascii_case("transfer-encoding")
    });
    for (key, value) in headers {
        head.push_str(&format!("{key}: {value}\r\n"));
    }
    if !framed {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

async fn raw_call(addr: SocketAddr, request: &[u8]) -> Vec<u8> {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let _ = stream.write_all(request).await;
    let mut out = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut out)).await;
    out
}

fn status_of(raw: &[u8]) -> Option<u16> {
    let text = String::from_utf8_lossy(raw);
    let mut parts = text.lines().next()?.split_whitespace();
    parts.next()?;
    parts.next()?.parse().ok()
}

async fn read_until(stream: &mut TcpStream, needle: &[u8], wait: Duration) -> Vec<u8> {
    let deadline = tokio::time::Instant::now() + wait;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    while !buf.windows(needle.len()).any(|window| window == needle) {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for {:?} in {:?}",
            String::from_utf8_lossy(needle),
            String::from_utf8_lossy(&buf)
        );
        let n = tokio::time::timeout(remaining, stream.read(&mut tmp))
            .await
            .expect("read timed out")
            .unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    buf
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let started = StdInstant::now();
    while !cond() {
        assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

const NO_WAKE_YAML: &str = r#"
models:
  nw-text: {path: ./models/qwen4-hf}
  nw-flint: {path: ./models/flint-Q4_K_M.gguf}
groups:
  nw-coding: {models: [nw-text], startup: lazy, exclusive_pool: nw-large}
  nw-reasoning: {models: [nw-flint], startup: lazy, exclusive_pool: nw-large}
"#;

#[tokio::test]
async fn no_wake() {
    let fx = Harness::new(NO_WAKE_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let starts = || -> Vec<String> {
        fixtures::events(fx.path())
            .into_iter()
            .filter(|line| line.split_whitespace().nth(1) == Some("start"))
            .collect()
    };
    let launches_before_valid_post = starts();

    for target in ["/v1/models", "/models", "/v1/models/nw-text", "/props", "/v1/props", "/health", "/status", "/v1/status"] {
        let (status, headers, body) = call(proxy.addr, get(proxy.addr, target)).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{target}: {:?}", String::from_utf8_lossy(&body));
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
    }
    assert_eq!(
        call(proxy.addr, get(proxy.addr, "/v1/models/default")).await.unwrap().0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        call(proxy.addr, get(proxy.addr, "/v1/unknown")).await.unwrap().0,
        StatusCode::NOT_FOUND
    );
    assert!(launches_before_valid_post.is_empty());

    // Rejected selectors, malformed JSON and unknown routes never wake a model.
    let json = "application/json";
    let missing = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"missing"}"#),
    )
    .await
    .unwrap();
    assert_eq!(missing.0, StatusCode::NOT_FOUND);
    let malformed =
        call(proxy.addr, post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], b"{"))
            .await
            .unwrap();
    assert_eq!(malformed.0, StatusCode::BAD_REQUEST);
    let unknown =
        call(proxy.addr, post(proxy.addr, "/v1/unknown", &[("content-type", json)], b"{}"))
            .await
            .unwrap();
    assert_eq!(unknown.0, StatusCode::NOT_FOUND);
    assert_eq!(starts(), launches_before_valid_post);

    // The first valid POST launches only the selected group.
    let (status, _, body) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"nw-text"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, Bytes::from_static(br#"{"ok":true}"#));
    assert_eq!(fx.start_pids("nw-text").len(), 1);
    assert!(fx.start_pids("nw-flint").is_empty());

    // An idle connection does not block graceful shutdown.
    let _idle = TcpStream::connect(proxy.addr).await.unwrap();
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const RELAY_YAML: &str = r#"
models:
  relay-text: {path: ./models/qwen4-hf}
groups:
  relay-group: {models: [relay-text], startup: lazy}
"#;

#[tokio::test]
async fn relay_bytes() {
    let fx = Harness::new(RELAY_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let json = "application/json";
    fx.gate("relay-text", "hop");

    let input_bytes = br#"{"model":"relay-text","messages":[{"role":"user","content":"hi"}]}"#;
    let (status, headers, response_body) = call(
        proxy.addr,
        post(
            proxy.addr,
            "/v1/chat/completions?trace=1",
            &[
                ("content-type", "application/json; charset=utf-8"),
                ("x-session-id", "sess-42"),
                ("x-lunatic-session", "lun-7"),
                ("typesafe-danger-zone-images", "true"),
                ("authorization", "Bearer secret"),
                ("x-api-key", "secret-key"),
            ],
            input_bytes,
        ),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response_body, Bytes::from_static(br#"{"ok":true}"#));
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    assert_eq!(headers.get("x-lunatic-prefix-hit").unwrap(), "7");
    assert!(headers.get("x-hop-token").is_none());
    assert!(headers.get("keep-alive").is_none());
    assert!(headers.get("proxy-authenticate").is_none());

    let recorded = fx.requests("relay-text");
    let last = recorded.last().unwrap();
    let headers = last["headers"].as_object().unwrap();
    let upstream_body = fixtures::last_body(fx.path(), "relay-text");
    let seen_session =
        headers.get("x-session-id").and_then(Value::as_str) == Some("sess-42")
            && headers.get("x-lunatic-session").and_then(Value::as_str) == Some("lun-7");
    let seen_image_opt_in =
        headers.get("typesafe-danger-zone-images").and_then(Value::as_str) == Some("true");
    let seen_credentials = headers.contains_key("authorization") || headers.contains_key("x-api-key");
    assert_eq!(upstream_body, input_bytes);
    assert!(seen_session && seen_image_opt_in && !seen_credentials);
    assert_eq!(last["method"], "POST");
    assert_eq!(last["target"], "/v1/chat/completions?trace=1");
    assert_eq!(last["bytes"], input_bytes.len());
    assert_eq!(headers["content-type"], "application/json; charset=utf-8");
    assert_eq!(headers["content-length"], input_bytes.len().to_string());
    assert_ne!(headers["host"], proxy.addr.to_string());
    fx.clear("relay-text", "hop");

    // A Connection token names an otherwise forwardable header and strips it.
    let stripped = raw_request(
        proxy.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("content-type", json),
            ("connection", "close, X-Session-Id"),
            ("x-session-id", "leaked"),
        ],
        br#"{"model":"relay-text"}"#,
    );
    assert_eq!(status_of(&raw_call(proxy.addr, &stripped).await), Some(200));
    let last = fx.requests("relay-text").pop().unwrap();
    assert!(last["headers"].get("x-session-id").is_none());
    assert!(last["headers"].get("connection").is_none());

    // Chunked uploads are buffered, recomputed with a Content-Length and relayed intact.
    let chunks: [&[u8]; 2] = [br#"{"model":"relay-text","#, br#""value":7}"#];
    let mut wire = Vec::new();
    for chunk in chunks {
        wire.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        wire.extend_from_slice(chunk);
        wire.extend_from_slice(b"\r\n");
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    let chunked = raw_request(
        proxy.addr,
        "POST",
        "/v1/chat/completions",
        &[("content-type", json), ("transfer-encoding", "chunked")],
        &wire,
    );
    let response = raw_call(proxy.addr, &chunked).await;
    assert_eq!(status_of(&response), Some(200));
    let expected: Vec<u8> = chunks.concat();
    assert_eq!(fixtures::last_body(fx.path(), "relay-text"), expected);
    let last = fx.requests("relay-text").pop().unwrap();
    assert_eq!(last["bytes"], expected.len());
    assert_eq!(last["headers"]["content-length"], expected.len().to_string());

    // A warm 4xx is forwarded unchanged without a suspicion health probe or a restart.
    let health_before = fx.health_count("relay-text");
    fx.gate("relay-text", "reject400");
    let (status, _, body) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"relay-text"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body, Bytes::from_static(br#"{"error":{"message":"bad child request"}}"#));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(fx.health_count("relay-text"), health_before);
    assert_eq!(fx.start_pids("relay-text").len(), 1);
    fx.clear("relay-text", "reject400");
    assert_eq!(
        call(
            proxy.addr,
            post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"relay-text"}"#),
        )
        .await
        .unwrap()
        .0,
        StatusCode::OK
    );

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const LIMITS_YAML: &str = r#"
models:
  lim-text: {path: ./models/qwen4-hf}
  lim-asr: {path: ./models/whisper-large-v3}
  lim-tts: {path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice}
groups:
  lim-text-group: {models: [lim-text], startup: lazy}
  lim-asr-group: {models: [lim-asr], startup: lazy}
  lim-tts-group: {models: [lim-tts], startup: lazy}
"#;

#[tokio::test]
async fn limits() {
    let limits_bytes = [
        route::limit("/v1/chat/completions").unwrap(),
        route::limit("/v1/audio/transcriptions").unwrap(),
        route::limit("/v1/audio/speech").unwrap(),
    ];
    assert_eq!(limits_bytes, [32 << 20, 256 << 20, 16 << 20]);

    let fx = Harness::new(LIMITS_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    for (target, limit) in [
        ("/v1/chat/completions", limits_bytes[0]),
        ("/v1/audio/transcriptions", limits_bytes[1]),
        ("/v1/audio/speech", limits_bytes[2]),
    ] {
        let oversized = format!(
            "POST {target} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            proxy.addr,
            limit + 1
        );
        let response = raw_call(proxy.addr, oversized.as_bytes()).await;
        assert_eq!(status_of(&response), Some(413), "{target}");
    }
    assert!(fixtures::events(fx.path()).is_empty(), "oversized requests must not dispatch");
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);

    // Request admission: one outstanding request blocks the next with 503 until it completes.
    let proxy = Proxy::start_limited(fx.reg.clone(), 1, 64 << 20).await;
    let json = "application/json";
    fx.gate("lim-text", "hold-headers");
    let held_before = fixtures::event_count(fx.path(), "lim-text", "held");
    let addr = proxy.addr;
    let first = tokio::spawn(async move {
        call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"lim-text"}"#)).await
    });
    wait_until("first request held at upstream headers", || {
        fixtures::event_count(fx.path(), "lim-text", "held") > held_before
    })
    .await;
    let (exhausted, _, _) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"m":1234}"#),
    )
    .await
    .unwrap();
    assert_eq!(exhausted, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(fx.post_attempts("lim-text"), 1);
    fx.clear("lim-text", "hold-headers");
    assert_eq!(first.await.unwrap().unwrap().0, StatusCode::OK);
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);

    // Body admission with small injected capacities: 413 for an oversized declared length,
    // 503 when known-length or chunked-ceiling reservations are exhausted.
    let base_posts = fx.post_attempts("lim-text");
    let proxy = Proxy::start_limited(fx.reg.clone(), 64, 10).await;
    let oversized = format!(
        "POST /v1/audio/speech HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        proxy.addr,
        (16 << 20) + 1
    );
    let oversized = status_of(&raw_call(proxy.addr, oversized.as_bytes()).await);
    assert_eq!(oversized, Some(413));
    fx.gate("lim-text", "hold-headers");
    let held_before = fixtures::event_count(fx.path(), "lim-text", "held");
    let addr = proxy.addr;
    let first = tokio::spawn(async move {
        call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], br#"{"m":1234}"#)).await
    });
    wait_until("ten-byte request held", || {
        fixtures::event_count(fx.path(), "lim-text", "held") > held_before
    })
    .await;
    let (exhausted, _, _) =
        call(proxy.addr, post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], b"{}"))
            .await
            .unwrap();
    fx.clear("lim-text", "hold-headers");
    assert_eq!(first.await.unwrap().unwrap().0, StatusCode::OK);
    // A known length above the injected capacity is refused before reading.
    let posts_before = fx.post_attempts("lim-text");
    let over_cap = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"m":12345}"#),
    )
    .await
    .unwrap();
    assert_eq!(over_cap.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(fx.post_attempts("lim-text"), posts_before);
    assert_eq!((oversized, exhausted), (Some(413), StatusCode::SERVICE_UNAVAILABLE));
    assert_eq!(fx.post_attempts("lim-text"), base_posts + 1);
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);

    // A chunked upload reserves the route ceiling: a same-sized injected pool lets it run
    // and rejects a concurrent small request.
    let proxy = Proxy::start_limited(fx.reg.clone(), 64, 32 << 20).await;
    fx.gate("lim-text", "hold-headers");
    let mut stream = TcpStream::connect(proxy.addr).await.unwrap();
    let chunk = br#"{"model":"lim-text"}"#;
    let wire = format!("{:x}\r\n{}\r\n0\r\n\r\n", chunk.len(), String::from_utf8_lossy(chunk));
    let request = raw_request(
        proxy.addr,
        "POST",
        "/v1/chat/completions",
        &[("content-type", json), ("transfer-encoding", "chunked")],
        wire.as_bytes(),
    );
    let posts_before_chunked = fx.post_attempts("lim-text");
    stream.write_all(&request).await.unwrap();
    wait_until("chunked upload held", || {
        fx.post_attempts("lim-text") > posts_before_chunked
    })
    .await;
    let (exhausted, _, _) =
        call(proxy.addr, post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], b"{}"))
            .await
            .unwrap();
    assert_eq!(exhausted, StatusCode::SERVICE_UNAVAILABLE);
    fx.clear("lim-text", "hold-headers");
    let mut response = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut response))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status_of(&response), Some(200));
    assert_eq!(fixtures::last_body(fx.path(), "lim-text"), chunk);
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const STREAM_SWITCH_YAML: &str = r#"
models:
  sw-a: {path: ./models/qwen4-hf}
  sw-b: {path: ./models/flint-Q4_K_M.gguf}
  sw-c: {path: ./models/inkling-hf}
groups:
  sw-coding: {models: [sw-a], startup: lazy, exclusive_pool: sw-large}
  sw-reasoning: {models: [sw-b], startup: lazy, exclusive_pool: sw-large}
  sw-solo: {models: [sw-c], startup: lazy}
"#;

#[tokio::test]
async fn stream_switch() {
    let fx = Harness::new(STREAM_SWITCH_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let json = "application/json";
    fx.gate("sw-a", "sse");
    fx.gate("sw-a", "hold-final");

    let req = post(
        proxy.addr,
        "/v1/chat/completions",
        &[("content-type", json)],
        br#"{"model":"sw-a","stream":true}"#,
    );
    let (response, driver) = send_response(proxy.addr, req).await;
    assert_eq!(response.status(), StatusCode::OK);
    let (parts, mut body) = response.into_parts();
    assert_eq!(parts.headers.get("content-type").unwrap(), "text/event-stream");
    let first = tokio::time::timeout(WAIT, body.frame())
        .await
        .expect("first stream frame timed out")
        .unwrap()
        .unwrap()
        .into_data()
        .unwrap();
    let first_frame_before_release = String::from_utf8_lossy(&first).contains("data: first");

    let addr = proxy.addr;
    let switch_task = tokio::spawn(async move {
        call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"sw-b"}"#)).await
    });
    tokio::time::sleep(Duration::from_millis(150)).await;
    let replacement_started = !fx.start_pids("sw-b").is_empty();
    assert!(first_frame_before_release && !replacement_started);
    assert!(!switch_task.is_finished(), "switch waits for the streaming lease");

    // A simultaneous unrelated group keeps serving while the pool drains.
    let (status, _, _) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"sw-c"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert!(!switch_task.is_finished());

    // Releasing the final chunk ends the SSE stream cleanly with no terminal event.
    fx.clear("sw-a", "hold-final");
    let mut rest = Vec::new();
    let mut clean_eof = true;
    loop {
        match tokio::time::timeout(WAIT, body.frame())
            .await
            .expect("stream frame timed out")
        {
            None => break,
            Some(Ok(frame)) => {
                if let Ok(data) = frame.into_data() {
                    rest.extend_from_slice(&data);
                }
            }
            Some(Err(_)) => {
                clean_eof = false;
                break;
            }
        }
    }
    drop(driver);
    assert!(clean_eof);
    let all: Vec<u8> = [first.as_ref(), rest.as_slice()].concat();
    let text = String::from_utf8_lossy(&all);
    assert!(text.contains("data: first") && text.contains("data: last"));
    assert!(!text.contains("[DONE]"));

    let (status, _, _) = tokio::time::timeout(WAIT, switch_task).await.unwrap().unwrap().unwrap();
    assert_eq!(status, StatusCode::OK);
    let replacement_ready = !fx.start_pids("sw-b").is_empty();
    assert!(replacement_ready);

    let lines = fixtures::events(fx.path());
    let old_exit = lines.iter().rposition(|line| line.starts_with("sw-a exit")).unwrap();
    let new_start = lines.iter().position(|line| line.starts_with("sw-b start")).unwrap();
    assert!(old_exit < new_start, "old group exits before its replacement starts");
    assert_eq!(fx.start_pids("sw-a").len(), 1);
    assert_eq!(fx.start_pids("sw-b").len(), 1);
    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const DISCONNECT_YAML: &str = r#"
models:
  dc-a: {path: ./models/qwen4-hf}
  dc-b: {path: ./models/flint-Q4_K_M.gguf}
  dc-pcm: {path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice}
  dc-pcm2: {path: ./models/qwen4-hf}
  dc-tts: {path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice}
  dc-sse: {path: ./models/inkling-hf}
groups:
  dc-coding: {models: [dc-a], startup: lazy, exclusive_pool: dc-large}
  dc-reasoning: {models: [dc-b], startup: lazy, exclusive_pool: dc-large}
  dc-voice: {models: [dc-pcm], startup: lazy, exclusive_pool: dc-voice-pool}
  dc-next: {models: [dc-pcm2], startup: lazy, exclusive_pool: dc-voice-pool}
  dc-trunc: {models: [dc-tts], startup: lazy}
  dc-clean: {models: [dc-sse], startup: lazy}
"#;

#[tokio::test]
async fn disconnect() {
    let fx = Harness::new(DISCONNECT_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let json = "application/json";

    // A client that disappears before upstream headers cancels the upstream request,
    // releases exactly one lease and does not suspect the healthy worker.
    let (status, _, _) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"dc-a"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let health_before = fx.health_count("dc-a");
    fx.gate("dc-a", "hold-headers");
    let request = raw_request(
        proxy.addr,
        "POST",
        "/v1/chat/completions",
        &[("content-type", json)],
        br#"{"model":"dc-a"}"#,
    );
    let mut client = TcpStream::connect(proxy.addr).await.unwrap();
    client.write_all(&request).await.unwrap();
    fixtures::wait_event(fx.path(), "dc-a", "held").await;
    let addr = proxy.addr;
    let switch_task = tokio::spawn(async move {
        call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"dc-b"}"#)).await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(fx.start_pids("dc-b").is_empty());
    drop(client);
    fixtures::wait_event(fx.path(), "dc-a", "disconnect").await;
    let upstream_saw_disconnect = fixtures::has_event(fx.path(), "dc-a", "disconnect");
    fx.clear("dc-a", "hold-headers");
    let (status, _, _) = tokio::time::timeout(WAIT, switch_task).await.unwrap().unwrap().unwrap();
    let replacement_ready = status == StatusCode::OK && !fx.start_pids("dc-b").is_empty();
    assert!(upstream_saw_disconnect && replacement_ready);
    assert_eq!(fx.health_count("dc-a"), health_before, "healthy worker must not be suspected");
    assert_eq!(fx.start_pids("dc-a").len(), 1);

    // A client that disappears mid-PCM closes the child stream and releases its lease.
    let (status, _, _) = call(
        proxy.addr,
        post(proxy.addr, "/v1/audio/speech", &[("content-type", json)], br#"{"input":"hi","model":"dc-pcm"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let health_before = fx.health_count("dc-pcm");
    fx.gate("dc-pcm", "pcm-stream");
    let request = raw_request(
        proxy.addr,
        "POST",
        "/v1/audio/speech",
        &[("content-type", json)],
        br#"{"input":"hi","model":"dc-pcm"}"#,
    );
    let mut client = TcpStream::connect(proxy.addr).await.unwrap();
    client.write_all(&request).await.unwrap();
    let seen = read_until(&mut client, b"PCM1", Duration::from_secs(10)).await;
    assert!(seen.windows(4).any(|window| window == b"PCM1"));
    let addr = proxy.addr;
    let switch_task = tokio::spawn(async move {
        call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"dc-pcm2"}"#)).await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(fx.start_pids("dc-pcm2").is_empty());
    drop(client);
    fixtures::wait_event(fx.path(), "dc-pcm", "disconnect").await;
    let upstream_saw_disconnect = fixtures::has_event(fx.path(), "dc-pcm", "disconnect");
    fx.clear("dc-pcm", "pcm-stream");
    let (status, _, _) = tokio::time::timeout(WAIT, switch_task).await.unwrap().unwrap().unwrap();
    let replacement_ready = status == StatusCode::OK && !fx.start_pids("dc-pcm2").is_empty();
    assert!(upstream_saw_disconnect && replacement_ready);
    assert_eq!(fx.health_count("dc-pcm"), health_before, "healthy worker must not be suspected");

    // A truncated PCM body is an error while a close-delimited SSE body with no terminal
    // event is a clean HTTP EOF.
    fx.gate("dc-tts", "pcm-truncated");
    let req = post(
        proxy.addr,
        "/v1/audio/speech",
        &[("content-type", json)],
        br#"{"input":"hi","model":"dc-tts"}"#,
    );
    let (response, driver) = send_response(proxy.addr, req).await;
    assert_eq!(response.status(), StatusCode::OK);
    let truncated_body = tokio::time::timeout(WAIT, response.into_body().collect())
        .await
        .expect("truncated body timed out")
        .map(|c| c.to_bytes())
        .map_err(|e| e.to_string());
    drop(driver);
    assert!(truncated_body.is_err());
    fx.clear("dc-tts", "pcm-truncated");

    fx.gate("dc-sse", "sse-clean");
    let req = post(
        proxy.addr,
        "/v1/chat/completions",
        &[("content-type", json)],
        br#"{"model":"dc-sse","stream":true}"#,
    );
    let (response, driver) = send_response(proxy.addr, req).await;
    assert_eq!(response.status(), StatusCode::OK);
    let clean_eof = tokio::time::timeout(WAIT, response.into_body().collect())
        .await
        .expect("clean sse body timed out")
        .map(|c| c.to_bytes())
        .map_err(|e| e.to_string());
    drop(driver);
    assert!(truncated_body.is_err() && clean_eof.is_ok());
    let clean_eof = clean_eof.unwrap();
    let text = String::from_utf8_lossy(&clean_eof);
    assert!(text.contains("data: first") && text.contains("data: last"));
    assert!(!text.contains("[DONE]"));

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const UPSTREAM_YAML: &str = r#"
models:
  uf-a: {path: ./models/qwen4-hf}
groups:
  uf-g: {models: [uf-a], startup: lazy}
"#;

#[tokio::test]
async fn upstream_failure() {
    let fx = Harness::new(UPSTREAM_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let json = "application/json";
    let addr = proxy.addr;
    let chat = move |model: &'static str| {
        let body = format!(r#"{{"model":"{model}"}}"#);
        async move { call(addr, post(addr, "/v1/chat/completions", &[("content-type", json)], body.as_bytes())).await }
    };

    // An upstream 503 with a healthy probe is forwarded unchanged, not replayed and the
    // worker stays resident.
    fx.gate("uf-a", "fail-post");
    let (status, _, body) = chat("uf-a").await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, Bytes::from_static(br#"{"error":{"message":"worker failed"}}"#));
    let post_attempts = fx.post_attempts("uf-a");
    assert_eq!(post_attempts, 1);
    wait_until("healthy suspicion probe", || fx.health_count("uf-a") >= 2).await;
    fx.clear("uf-a", "fail-post");
    assert_eq!(chat("uf-a").await.unwrap().0, StatusCode::OK);
    assert_eq!(fx.start_pids("uf-a").len(), 1);
    assert_eq!(fx.post_attempts("uf-a"), post_attempts + 1);

    // A transport failure before headers is a 502 JSON error, never replayed, and a
    // healthy probe keeps the group resident.
    let posts_before = fx.post_attempts("uf-a");
    let health_before = fx.health_count("uf-a");
    fx.gate("uf-a", "drop-request");
    let (status, _, body) = chat("uf-a").await.unwrap();
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert!(error["error"]["message"].is_string());
    assert_eq!(fx.post_attempts("uf-a"), posts_before + 1);
    wait_until("healthy probe after transport error", || fx.health_count("uf-a") > health_before).await;
    fx.clear("uf-a", "drop-request");
    assert_eq!(chat("uf-a").await.unwrap().0, StatusCode::OK);
    assert_eq!(fx.start_pids("uf-a").len(), 1);

    // An upstream 503 with an unhealthy probe is forwarded first, then the failed group is
    // stopped and a later request retries from cold.
    let posts_before = fx.post_attempts("uf-a");
    fx.gate("uf-a", "unhealthy");
    let (status, _, body) = chat("uf-a").await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, Bytes::from_static(br#"{"error":{"message":"unhealthy"}}"#));
    assert_eq!(fx.post_attempts("uf-a"), posts_before + 1);
    fixtures::wait_event(fx.path(), "uf-a", "exit").await;
    assert_eq!(fixtures::event_count(fx.path(), "uf-a", "exit"), 1);
    fx.clear("uf-a", "unhealthy");
    assert_eq!(chat("uf-a").await.unwrap().0, StatusCode::OK);
    assert_eq!(fx.start_pids("uf-a").len(), 2);
    assert_ne!(fx.start_pids("uf-a")[0], fx.start_pids("uf-a")[1]);

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const VOICE_EVICT_YAML: &str = r#"
models:
  ve-text: {path: ./models/qwen4-hf}
  ve-asr: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  ve-coding: {models: [ve-text], startup: lazy, exclusive_pool: ve-large}
  ve-audio:
    models: [ve-asr]
    startup: lazy
    exclusive_pool: ve-large
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/ecapa-tdnn-voxceleb}
"#;

fn voice_multipart(boundary: &str, parts: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn voice_id_pre_eviction_error_does_not_evict_resident_pooled_group() {
    let fx = Harness::new(VOICE_EVICT_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let json = "application/json";

    // Warm the pooled LLM group.
    let (status, _, _) = call(
        proxy.addr,
        post(proxy.addr, "/v1/chat/completions", &[("content-type", json)], br#"{"model":"ve-text"}"#),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let residents = fx.start_pids("ve-text");
    assert_eq!(residents.len(), 1);

    // A malformed Voice ID transcription must fail 400 with a code before touching the pool.
    let ct = "multipart/form-data; boundary=B";
    let body = voice_multipart(
        "B",
        &[
            ("file", "RIFF"),
            ("model", "ve-asr"),
            ("response_format", "diarized_json"),
            ("identify_speakers", "true"),
            ("candidates", "not-json"),
            ("accept_threshold", "0.5"),
            ("ambiguity_margin", "0.1"),
        ],
    );
    let (status, _, response) = call(
        proxy.addr,
        post(proxy.addr, "/v1/audio/transcriptions", &[("content-type", ct)], &body),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&response));
    let error: Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(error["error"]["code"], "invalid_candidates", "{error}");
    assert!(error["error"]["message"].is_string(), "{error}");

    // The resident group is still loaded and was never restarted; the ASR group never started.
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(fx.start_pids("ve-text"), residents);
    assert_eq!(fixtures::event_count(fx.path(), "ve-text", "exit"), 0);
    assert!(fx.start_pids("ve-asr").is_empty());
    let (status, _, models) = call(proxy.addr, get(proxy.addr, "/v1/models")).await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let models: Value = serde_json::from_slice(&models).unwrap();
    let status_of = |id: &str| -> String {
        models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == id)
            .unwrap()["status"]["value"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(status_of("ve-text"), "loaded");
    assert_eq!(status_of("ve-asr"), "unloaded");

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const VOICE_RELAY_YAML: &str = r#"
models:
  vr-speaker: {path: ./models/ecapa-tdnn-voxceleb}
groups:
  vr-voice: {models: [vr-speaker], startup: lazy}
"#;

#[tokio::test]
async fn speaker_endpoints_relay_and_strip_credentials() {
    let fx = Harness::new(VOICE_RELAY_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;
    let info = fx.reg.entries["vr-speaker"].speaker_info.as_ref().unwrap();
    let candidates = format!(
        r#"[{{"id":"p1","name":"Alex","model_key":"{}","embeddings":[[{}]]}}]"#,
        info.model_key,
        vec!["0.25"; info.dimension].join(",")
    );
    let ct = "multipart/form-data; boundary=B";
    let embed_body = voice_multipart("B", &[("model", "vr-speaker"), ("file", "RIFF")]);
    let identify_body = voice_multipart(
        "B",
        &[
            ("model", "vr-speaker"),
            ("file", "RIFF"),
            ("candidates", &candidates),
            ("accept_threshold", "0.5"),
            ("ambiguity_margin", "0.1"),
        ],
    );

    for (target, body) in [
        ("/v1/audio/embeddings", embed_body.as_slice()),
        ("/v1/audio/voiceprints/identify", identify_body.as_slice()),
    ] {
        let (status, _, response) = call(
            proxy.addr,
            post(
                proxy.addr,
                target,
                &[
                    ("content-type", ct),
                    ("authorization", "Bearer secret"),
                    ("x-api-key", "k"),
                ],
                body,
            ),
        )
        .await
        .unwrap();
        assert_eq!(status, StatusCode::OK, "{target}: {}", String::from_utf8_lossy(&response));
        let last = fx.requests("vr-speaker").pop().unwrap();
        let headers = last["headers"].as_object().unwrap();
        assert_eq!(last["target"], target);
        assert_eq!(last["method"], "POST");
        assert_eq!(last["bytes"], body.len(), "{target}");
        assert_eq!(fixtures::last_body(fx.path(), "vr-speaker"), body, "{target}");
        assert!(headers.get("authorization").is_none(), "{target}");
        assert!(headers.get("x-api-key").is_none(), "{target}");
        assert_eq!(headers["content-type"], ct, "{target}");
    }
    assert_eq!(fx.start_pids("vr-speaker").len(), 1);

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}

const STATUS_YAML: &str = r#"
models:
  st-text: {path: ./models/qwen4-hf}
  st-flint: {path: ./models/flint-Q4_K_M.gguf}
groups:
  st-primary: {models: [st-text], startup: lazy, exclusive_pool: st-pool}
  st-alt: {models: [st-flint], startup: lazy, exclusive_pool: st-pool}
"#;

#[tokio::test]
async fn status_aggregates_live_children() {
    let fx = Harness::new(STATUS_YAML);
    let proxy = Proxy::start(fx.reg.clone()).await;

    // Cold /status never wakes any child and reports zeroed totals + unloaded models.
    for target in ["/status", "/v1/status"] {
        let (code, headers, body) = call(proxy.addr, get(proxy.addr, target)).await.unwrap();
        assert_eq!(code, StatusCode::OK, "{target}");
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
        assert!(v["started_ms"].as_u64().unwrap_or(0) > 0);
        assert_eq!(v["requests"], serde_json::json!({"submitted": 0, "completed": 0, "cancelled": 0, "failed": 0}));
        assert_eq!(v["metrics"], serde_json::json!({"decode_tokens": 0, "decode_wall_ms": 0, "emitted_tokens": 0}));
        assert_eq!(v["models"]["st-text"]["status"], "unloaded");
        assert_eq!(v["models"]["st-flint"]["status"], "unloaded");
    }
    assert!(fx.start_pids("st-text").is_empty());
    assert!(fx.start_pids("st-flint").is_empty());

    // Wake st-text only; /status aggregates its live counters without waking st-flint.
    let (code, _, _) = call(
        proxy.addr,
        post(
            proxy.addr,
            "/v1/chat/completions",
            &[("content-type", "application/json")],
            br#"{"model":"st-text"}"#,
        ),
    )
    .await
    .unwrap();
    assert_eq!(code, StatusCode::OK);

    let (code, _, body) = call(proxy.addr, get(proxy.addr, "/v1/status")).await.unwrap();
    assert_eq!(code, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["requests"], serde_json::json!({"submitted": 2, "completed": 1, "cancelled": 1, "failed": 0}));
    assert_eq!(v["metrics"], serde_json::json!({"decode_tokens": 42, "decode_wall_ms": 100, "emitted_tokens": 45}));
    assert_eq!(v["models"]["st-text"]["status"], "loaded");
    assert_eq!(v["models"]["st-text"]["requests"]["submitted"], 2);
    assert_eq!(v["models"]["st-text"]["metrics"]["decode_tokens"], 42);
    assert_eq!(v["models"]["st-text"]["metrics"]["emitted_tokens"], 45);
    assert_eq!(v["models"]["st-flint"]["status"], "unloaded");
    assert!(v["models"]["st-flint"].get("requests").is_none());
    assert!(fx.start_pids("st-flint").is_empty());

    // Switch exclusive_pool from st-text -> st-flint; banked counters from st-text must persist.
    let (code, _, _) = call(
        proxy.addr,
        post(
            proxy.addr,
            "/v1/chat/completions",
            &[("content-type", "application/json")],
            br#"{"model":"st-flint"}"#,
        ),
    )
    .await
    .unwrap();
    assert_eq!(code, StatusCode::OK);

    let (code, _, body) = call(proxy.addr, get(proxy.addr, "/status")).await.unwrap();
    assert_eq!(code, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["requests"], serde_json::json!({"submitted": 4, "completed": 2, "cancelled": 2, "failed": 0}));
    assert_eq!(v["metrics"], serde_json::json!({"decode_tokens": 84, "decode_wall_ms": 200, "emitted_tokens": 90}));
    assert_eq!(v["models"]["st-text"]["status"], "unloaded");
    assert_eq!(v["models"]["st-flint"]["status"], "loaded");

    proxy.stop().await;
    assert_eq!(fixtures::remaining_children(fx.path()), 0);
}
