//! hyper wiring: routing, the two dialects, SSE bodies.

use crate::decisions::{
    evaluate_decisions, format_openai_response, format_systemone_response,
    parse_openai_decision_gated, parse_systemone_request, DecisionErr,
};
use crate::{drain_generation_queue, GenReq, ModelDialect, QueuedGenReq, SharedEngine};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

type Body = http_body_util::combinators::BoxBody<Bytes, std::io::Error>;

fn full_body(b: Bytes) -> Body {
    Full::new(b).map_err(|e| match e {}).boxed()
}

fn full_json(v: Value) -> Response<Body> {
    json_resp(v, StatusCode::OK)
}

fn json_resp(v: Value, status: StatusCode) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(full_body(Bytes::from(v.to_string())))
        .unwrap()
}

fn err_resp(msg: &str, status: StatusCode) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(full_body(Bytes::from(
            json!({"error": {"message": msg}}).to_string(),
        )))
        .unwrap()
}

/// Armed cancellation guard for non-streaming HTTP handlers: sets `flag = true` if Hyper drops
/// the request future early (client TCP disconnect / reset), and disarms on normal completion.
struct CancelOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

fn sse_send_timeout() -> std::time::Duration {
    let ms = std::env::var("LUNATIC_SSE_SEND_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(30_000);
    std::time::Duration::from_millis(ms)
}

/// Bounded SSE sender (`128`-event backpressure + instant `closed()` wake + zombie-socket timeout).
#[derive(Clone)]
pub struct SseSender {
    tx: mpsc::Sender<String>,
    outbox: Arc<Mutex<VecDeque<String>>>,
    cancel: Arc<AtomicBool>,
}

impl SseSender {
    fn queue(&self, frame: String) -> bool {
        if self.tx.is_closed() || self.cancel.load(Ordering::Acquire) {
            self.cancel.store(true, Ordering::Release);
            return false;
        }
        self.outbox.lock().unwrap().push_back(frame);
        true
    }

    async fn flush(&self) -> bool {
        let timeout = sse_send_timeout();
        loop {
            let next = self.outbox.lock().unwrap().pop_front();
            let Some(frame) = next else { break };
            match tokio::time::timeout(timeout, self.tx.send(frame)).await {
                Ok(Ok(())) => {}
                _ => {
                    self.cancel.store(true, Ordering::Release);
                    self.outbox.lock().unwrap().clear();
                    return false;
                }
            }
        }
        if self.tx.is_closed() {
            self.cancel.store(true, Ordering::Release);
            return false;
        }
        true
    }

    async fn send_now(&self, frame: String) -> bool {
        self.queue(frame) && self.flush().await
    }
}

/// pre-rendered SSE lines -> streaming response body (marks `cancel = true` immediately when Hyper drops the stream!)
struct SseStream {
    rx: mpsc::Receiver<String>,
    cancel: Arc<AtomicBool>,
}

impl Drop for SseStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl futures_core::Stream for SseStream {
    type Item = std::io::Result<Frame<Bytes>>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            std::task::Poll::Ready(Some(s)) => {
                std::task::Poll::Ready(Some(Ok(Frame::data(Bytes::from(s)))))
            }
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

fn sse_channel(cancel: Arc<AtomicBool>) -> (SseSender, Response<Body>) {
    let (tx, rx) = mpsc::channel::<String>(128);
    let sender = SseSender {
        tx,
        outbox: Arc::new(Mutex::new(VecDeque::with_capacity(8))),
        cancel: cancel.clone(),
    };
    let resp = Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(StreamBody::new(SseStream { rx, cancel }).boxed())
        .unwrap();
    (sender, resp)
}

struct SrvCtx {
    engine: SharedEngine,
    tok: Arc<tokenizer::Tokenizer>,
    model_name: String,
    created: u64,
    max_model_len: u32,
    dialect: ModelDialect,
    supports_vision: bool,
    decision_only: bool,
    is_qwen4: bool,
    extra_stops: Vec<u32>,
    default_effort: Option<String>,
    queue: Mutex<VecDeque<QueuedGenReq>>,
    worker_active: AtomicBool,
    /// Set if the generation worker unwinds. The engine mutex is poisoned by then and
    /// the server can never recover without a restart, so `/health` must report failure.
    worker_panicked: AtomicBool,
    /// When this server started serving (unix ms), reported by `/health`.
    started_ms: u128,
}

impl SrvCtx {
    fn new(engine: SharedEngine, default_effort: Option<String>) -> Arc<Self> {
        let (tok, model_name, max_model_len, dialect, supports_vision, decision_only, is_qwen4, extra_stops) = {
            let eng = engine.lock().unwrap_or_else(|p| p.into_inner());
            (
                eng.tok.clone(),
                eng.model_name.clone(),
                eng.max_model_len,
                eng.model_dialect(),
                eng.supports_vision(),
                eng.is_decision_only(),
                eng.is_qwen4(),
                eng.extra_stops.clone(),
            )
        };
        Arc::new(Self {
            engine,
            tok,
            model_name,
            created: unix_now(),
            max_model_len,
            dialect,
            supports_vision,
            decision_only,
            is_qwen4,
            extra_stops,
            default_effort,
            queue: Mutex::new(VecDeque::new()),
            worker_active: AtomicBool::new(false),
            worker_panicked: AtomicBool::new(false),
            started_ms: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0),
        })
    }

    fn is_unhealthy(&self) -> bool {
        self.worker_panicked.load(Ordering::Acquire) || self.engine.is_poisoned()
    }
}

const UNHEALTHY_MSG: &str =
    "server unavailable: a previous request panicked while holding the engine lock; restart required";

/// Resets `worker_active` if the generation worker unwinds while holding the flag, so a
/// panicking request cannot wedge the queue with no worker ever spawned again.
struct WorkerActiveGuard<'a> {
    ctx: &'a SrvCtx,
    armed: &'a std::cell::Cell<bool>,
}

impl Drop for WorkerActiveGuard<'_> {
    fn drop(&mut self) {
        if self.armed.get() {
            self.ctx.worker_active.store(false, Ordering::Release);
        }
    }
}

/// Cap client `max_tokens` at the model context window; `0` stays "generate nothing".
fn clamp_max_tokens(raw: u64, max_model_len: u32) -> usize {
    raw.min(max_model_len as u64) as usize
}

pub async fn serve(engine: SharedEngine, port: u16) -> anyhow::Result<()> {
    serve_with_opts(engine, std::net::SocketAddr::from(([127, 0, 0, 1], port)), None).await
}

pub async fn serve_with_opts(
    engine: SharedEngine,
    addr: std::net::SocketAddr,
    default_effort: Option<String>,
) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let ctx = SrvCtx::new(engine, default_effort);
    eprintln!(
        "lunatic-local serve: http://{addr} (/v1/completions, /v1/chat/completions, /v1/responses, /v1/messages, /v1/messages/count_tokens, /v1/decisions, /v1/systemone)"
    );
    loop {
        let (stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let ctx = ctx.clone();
        let io = TokioIo::new(stream);
        tokio::spawn(async move {
            let svc = service_fn(move |req| {
                let ctx = ctx.clone();
                async move { handle(ctx, req).await }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, svc)
                .await;
        });
    }
}

pub fn format_models_list(
    model_name: &str,
    created: u64,
    max_model_len: u32,
    supports_vision: bool,
) -> Value {
    format_models_list_with_surfaces(model_name, created, max_model_len, supports_vision, false)
}

pub fn format_models_list_with_surfaces(
    model_name: &str,
    created: u64,
    max_model_len: u32,
    supports_vision: bool,
    decision_only: bool,
) -> Value {
    let surfaces = if decision_only {
        json!(["decisions", "systemone"])
    } else {
        json!(["chat", "decisions", "systemone"])
    };
    json!({
        "object": "list",
        "data": [{
            "id": model_name,
            "object": "model",
            "created": created,
            "owned_by": "lunatic-local",
            "max_model_len": max_model_len,
            "surfaces": surfaces,
            "vision": supports_vision,
        }]
    })
}

/// One stderr line per POST, so an operator can tell who used the server and when (no request content).
fn access_line(unix_ms: u128, path: &str, caller: &str) -> String {
    format!("lunatic: request {unix_ms} {path} agent={caller}")
}

/// The caller's name: the header named by `LUNATIC_AGENT_HEADER` if set and present, else its user-agent. Whitespace
/// and control characters (incl. ANSI escapes) become `_`, capped at 128 chars, so a name can't forge or corrupt logs.
fn caller_name(named: Option<&str>, user_agent: Option<&str>) -> String {
    named
        .or(user_agent)
        .unwrap_or("-")
        .chars()
        .take(128)
        .map(|c| if c.is_whitespace() || c.is_control() { '_' } else { c })
        .collect()
}

fn agent_header_from(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty())
}

fn agent_header() -> &'static Option<String> {
    static H: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    H.get_or_init(|| agent_header_from(std::env::var("LUNATIC_AGENT_HEADER").ok()))
}

tokio::task_local! {
    /// The caller of the request being handled, for the queue's per-request `done` line.
    static REQUEST_AGENT: String;
}

/// `/health`: `started_ms` changes on every restart (prompt caches empty), so a client can tell it restarted.
fn health_body(model: &str, vision: bool, started_ms: u128) -> Value {
    json!({ "status": "ok", "model": model, "vision": vision, "started_ms": started_ms })
}

fn unhealthy_health_body(model: &str, vision: bool, started_ms: u128) -> Value {
    json!({
        "status": "unhealthy",
        "model": model,
        "vision": vision,
        "started_ms": started_ms,
        "error": UNHEALTHY_MSG,
    })
}

async fn handle(ctx: Arc<SrvCtx>, req: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let h = req.headers();
    let get = |k: &str| h.get(k).and_then(|v| v.to_str().ok());
    let caller = caller_name(agent_header().as_deref().and_then(get), get("user-agent"));
    if req.method() == hyper::Method::POST {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        eprintln!("{}", access_line(now, req.uri().path(), &caller));
    }
    REQUEST_AGENT.scope(caller, handle_request(ctx, req)).await
}

async fn handle_request(ctx: Arc<SrvCtx>, req: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let content_type = req
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let danger_zone_images = req
        .headers()
        .get("typesafe-danger-zone-images")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let body = match http_body_util::Limited::new(req.into_body(), crate::decisions::MAX_BODY_BYTES).collect().await {
        Ok(b) => b.to_bytes(),
        Err(e) if e.is::<http_body_util::LengthLimitError>() => {
            if matches!(path.as_str(), "/v1/systemone" | "/systemone") {
                return Ok(decision_err_resp(DecisionErr::systemone_bad(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body exceeds 32 MiB",
                )));
            }
            return Ok(err_resp("request body exceeds 32 MiB", StatusCode::PAYLOAD_TOO_LARGE));
        }
        Err(_) => return Ok(err_resp("invalid request body", StatusCode::BAD_REQUEST)),
    };
    if path != "/health" && ctx.is_unhealthy() {
        return Ok(err_resp(UNHEALTHY_MSG, StatusCode::SERVICE_UNAVAILABLE));
    }
    let res = match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            if ctx.is_unhealthy() {
                Ok(json_resp(
                    unhealthy_health_body(&ctx.model_name, ctx.supports_vision, ctx.started_ms),
                    StatusCode::SERVICE_UNAVAILABLE,
                ))
            } else {
                Ok(full_json(health_body(&ctx.model_name, ctx.supports_vision, ctx.started_ms)))
            }
        }
        ("GET", "/v1/models") => Ok(full_json(format_models_list_with_surfaces(
            &ctx.model_name,
            ctx.created,
            ctx.max_model_len,
            ctx.supports_vision,
            ctx.decision_only,
        ))),
        ("POST", "/v1/completions") => completions(ctx, &body).await,
        ("POST", "/v1/chat/completions") => chat_completions(ctx, &body).await,
        ("POST", "/v1/responses") | ("POST", "/responses") => responses_openai(ctx, &body).await,
        ("POST", "/v1/messages") => messages(ctx, &body).await,
        ("POST", "/v1/messages/count_tokens") => messages_count_tokens(ctx, &body).await,
        ("POST", "/v1/decisions") | ("POST", "/decisions") => {
            decisions_openai(ctx, danger_zone_images, &body).await
        }
        ("POST", "/v1/systemone") | ("POST", "/systemone") => {
            decisions_systemone(ctx, &content_type, danger_zone_images, &body).await
        }
        _ => Ok(err_resp("not found", StatusCode::NOT_FOUND)),
    };
    match res {
        Ok(r) => Ok(r),
        Err(e) => {
            eprintln!("request error: {e:#}");
            Ok(err_resp("internal error", StatusCode::INTERNAL_SERVER_ERROR))
        }
    }
}

// ---- shared parsing ----

/// Parse Anthropic `system` field: string or array of `{"type": "text", "text": "..."}` blocks.
pub fn parse_anthropic_system(v: Option<&Value>) -> Result<Option<String>, (StatusCode, String)> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok((!s.is_empty()).then(|| s.clone())),
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::with_capacity(blocks.len());
            for b in blocks {
                let Some(obj) = b.as_object() else {
                    return Err((StatusCode::BAD_REQUEST, "system array elements must be objects".into()));
                };
                if obj.get("type").and_then(|t| t.as_str()) == Some("text") {
                    let Some(t) = obj.get("text").and_then(|t| t.as_str()) else {
                        return Err((StatusCode::BAD_REQUEST, "system text block missing 'text'".into()));
                    };
                    if !t.is_empty() {
                        parts.push(t);
                    }
                }
            }
            Ok((!parts.is_empty()).then(|| parts.join("\n")))
        }
        _ => Err((StatusCode::BAD_REQUEST, "system must be a string or array of text blocks".into())),
    }
}

/// Parse OpenAI `stop` (`allow_string = true`) or Anthropic `stop_sequences` (`allow_string = false`).
pub fn parse_stop_sequences(
    v: Option<&Value>,
    allow_string: bool,
) -> Result<Vec<String>, (StatusCode, String)> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) if allow_string => {
            Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] })
        }
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| (StatusCode::BAD_REQUEST, "stop sequences must be strings".into()))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|v| v.into_iter().filter(|s| !s.is_empty()).collect()),
        _ => Err((
            StatusCode::BAD_REQUEST,
            if allow_string {
                "stop must be a string or array of strings".into()
            } else {
                "stop_sequences must be an array of strings".into()
            },
        )),
    }
}

/// messages: [{role, content}] — supports text, OpenAI `image_url` (`data:` URL), and Anthropic `image` (base64).
fn parse_messages_mm(v: &Value) -> Result<(Vec<(String, String)>, Vec<Vec<u8>>), (StatusCode, String)> {
    let Some(arr) = v.as_array() else {
        return Ok((Vec::new(), Vec::new()));
    };
    let mut msgs = Vec::with_capacity(arr.len());
    let mut images: Vec<Vec<u8>> = Vec::new();
    for m in arr {
        let Some(role) = m.get("role").and_then(|r| r.as_str()) else { continue };
        let mut content = String::new();
        match m.get("content") {
            Some(Value::String(s)) => content.push_str(s),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    let bty = b.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                    match bty {
                        "text" | "input_text" => {
                            if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                                content.push_str(t);
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = b
                                .get("image_url")
                                .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|s| s.as_str())))
                                .or_else(|| b.get("url").and_then(|s| s.as_str()))
                                .ok_or_else(|| (StatusCode::BAD_REQUEST, "image_url block missing url".to_string()))?;
                            if !url.starts_with("data:") {
                                return Err((
                                    StatusCode::UNPROCESSABLE_ENTITY,
                                    "remote image URLs are not supported; pass inline base64 data:image/... URLs".to_string(),
                                ));
                            }
                            let bytes = crate::decisions::decode_chat_image_data_url(url)
                                .map_err(|e| (e.status, e.body["detail"].as_str().unwrap_or("invalid image").to_string()))?;
                            images.push(bytes);
                            content.push_str(crate::IMAGE_SENTINEL);
                        }
                        "image" => {
                            // Anthropic Messages API: {"type":"image","source":{"type":"base64","media_type":"...","data":"..."}}
                            let src = b.get("source").ok_or_else(|| {
                                (StatusCode::BAD_REQUEST, "image block missing source".to_string())
                            })?;
                            let sty = src.get("type").and_then(|s| s.as_str()).unwrap_or("");
                            if sty != "base64" {
                                return Err((
                                    StatusCode::UNPROCESSABLE_ENTITY,
                                    "only base64 image sources are supported".to_string(),
                                ));
                            }
                            let data = src.get("data").and_then(|s| s.as_str()).ok_or_else(|| {
                                (StatusCode::BAD_REQUEST, "image source missing base64 data".to_string())
                            })?;
                            let bytes = crate::decisions::decode_chat_image_raw_base64(data)
                                .map_err(|e| (e.status, e.body["error"]["message"].as_str().unwrap_or("invalid image").to_string()))?;
                            images.push(bytes);
                            content.push_str(crate::IMAGE_SENTINEL);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        msgs.push((role.to_string(), content));
    }
    Ok((msgs, images))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionPrompt {
    Text(String),
    Ids(Vec<u32>),
}

/// Parse single-prompt OpenAI `/v1/completions` `prompt`: `str | [str] | list[int]`.
pub fn parse_completion_prompt(
    v: &Value,
    vocab_size: usize,
) -> Result<CompletionPrompt, (StatusCode, String)> {
    match v.get("prompt") {
        Some(Value::String(s)) => Ok(CompletionPrompt::Text(s.clone())),
        Some(Value::Array(arr)) if arr.is_empty() => {
            Err((StatusCode::BAD_REQUEST, "prompt must not be empty".into()))
        }
        Some(Value::Array(arr)) if arr[0].is_string() => {
            if arr.len() > 1 {
                return Err((StatusCode::BAD_REQUEST, "batched multi-prompt completions are not supported".into()));
            }
            Ok(CompletionPrompt::Text(arr[0].as_str().unwrap().to_string()))
        }
        Some(Value::Array(arr)) if arr[0].is_number() => {
            let mut ids = Vec::with_capacity(arr.len());
            for el in arr {
                let Some(id) = el.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                    return Err((StatusCode::BAD_REQUEST, "prompt token IDs must be non-negative integers".into()));
                };
                if (id as usize) >= vocab_size {
                    return Err((StatusCode::BAD_REQUEST, format!("prompt token ID {id} exceeds vocab size {vocab_size}")));
                }
                ids.push(id);
            }
            Ok(CompletionPrompt::Ids(ids))
        }
        _ => Err((StatusCode::BAD_REQUEST, "prompt required (string or token ID array)".into())),
    }
}

pub fn sample_of(v: &Value) -> Option<(model::sample::SampleCfg, u64)> {
    let temp = v.get("temperature").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32;
    if !temp.is_finite() || temp <= 0.0 {
        return None; // greedy speculative fast path
    }
    let top_p = v.get("top_p").and_then(|t| t.as_f64()).unwrap_or(1.0) as f32;
    let top_k = v.get("top_k").and_then(|t| t.as_u64()).unwrap_or(40) as u32;
    let raw_min_p = v.get("min_p").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32;
    let min_p = if raw_min_p.is_finite() { raw_min_p.clamp(0.0, 1.0) } else { 0.0 };
    let seed = v
        .get("seed")
        .and_then(|s| s.as_u64().or_else(|| s.as_i64().map(|i| i as u64)))
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        });
    Some((model::sample::SampleCfg { temp, top_k, top_p, min_p }, seed))
}

// ---- incremental UTF-8 decoder, stop matcher, and Qwen4 phase tracker ----

/// last position where a complete utf-8 sequence ends (hold back partial tails)
pub fn utf8_boundary(b: &[u8]) -> usize {
    if b.is_empty() {
        return 0;
    }
    let mut i = b.len();
    for _ in 0..4.min(b.len()) {
        i -= 1;
        if (b[i] & 0xC0) != 0x80 {
            break; // sequence start
        }
    }
    let len = match b[i] {
        c if c < 0x80 => 1,
        c if c & 0xE0 == 0xC0 => 2,
        c if c & 0xF0 == 0xE0 => 3,
        c if c & 0xF8 == 0xF0 => 4,
        _ => return i,
    };
    if i + len <= b.len() { b.len() } else { i }
}

struct Utf8Decoder {
    pending: Vec<u8>,
}

impl Utf8Decoder {
    fn new() -> Self {
        Self { pending: Vec::with_capacity(64) }
    }

    fn push_token(&mut self, tok: &tokenizer::Tokenizer, t: u32) -> Option<String> {
        // Fast path: a token that is entirely valid UTF-8 needs no staging buffer at all,
        // which is the common case for ASCII code output.
        if self.pending.is_empty() {
            if let Some(bytes) = tok.token_bytes_slice(t) {
                if let Ok(s) = std::str::from_utf8(bytes) {
                    return (!s.is_empty()).then(|| s.to_owned());
                }
            }
        }
        let bytes = tok.decode_bytes(&[t]).ok()?;
        self.pending.extend_from_slice(&bytes);
        let end = utf8_boundary(&self.pending);
        if end == 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&self.pending[..end]).into_owned();
        self.pending.drain(..end);
        Some(s)
    }

    fn flush(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        Some(s)
    }
}

fn find_earliest_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if !s.is_empty() {
            if let Some(pos) = text.find(s.as_str()) {
                if best.is_none_or(|(bp, _)| pos < bp) {
                    best = Some((pos, s.as_str()));
                }
            }
        }
    }
    best
}

#[derive(Debug, PartialEq, Eq)]
pub enum StopStep {
    Continue(String),
    Matched { emit: String, stop: String },
}

/// UTF-8-safe streaming stop-string matcher holding back at most `max_stop_len - 1` bytes.
pub struct StopMatcher {
    stops: Vec<String>,
    holdback: usize,
    buf: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let holdback = stops.iter().map(|s| s.len()).max().unwrap_or(0).saturating_sub(1);
        Self { stops, holdback, buf: String::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn push(&mut self, chunk: &str) -> StopStep {
        if self.stops.is_empty() {
            return StopStep::Continue(chunk.to_string());
        }
        self.buf.push_str(chunk);
        if let Some((pos, stop)) = find_earliest_stop(&self.buf, &self.stops) {
            let emit = self.buf[..pos].to_string();
            let stop = stop.to_string();
            self.buf.clear();
            return StopStep::Matched { emit, stop };
        }
        if self.buf.len() <= self.holdback {
            return StopStep::Continue(String::new());
        }
        let mut cut = self.buf.len() - self.holdback;
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        StopStep::Continue(emit)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

enum ChatAction {
    Skip,
    EndThinking,
    Reasoning,
    Content,
    StartToolCall,
    ToolCallBody,
    EndToolCall,
    PostToolCallGap,
}

struct ChatPhase {
    id_think_o: Option<u32>,
    id_think_c: Option<u32>,
    id_tc_o: Option<u32>,
    id_tc_c: Option<u32>,
    in_thinking: bool,
    in_tool_call: bool,
    saw_tool_call: bool,
    first_token: bool,
}

impl ChatPhase {
    fn new(tok: &tokenizer::Tokenizer, thinking_open: bool) -> Self {
        let (id_tc_o, id_tc_c) = if tok.is_qwen4() {
            (tok.special_id(crate::qwen4_chat::TOOL_CALL_O), tok.special_id(crate::qwen4_chat::TOOL_CALL_C))
        } else {
            (None, None)
        };
        Self {
            id_think_o: tok.special_id(crate::qwen4_chat::THINK_O),
            id_think_c: tok.special_id(crate::qwen4_chat::THINK_C),
            id_tc_o,
            id_tc_c,
            in_thinking: thinking_open,
            in_tool_call: false,
            saw_tool_call: false,
            first_token: true,
        }
    }

    fn step(&mut self, t: u32) -> ChatAction {
        let first = self.first_token;
        self.first_token = false;
        if first && !self.in_thinking && Some(t) == self.id_think_o {
            self.in_thinking = true;
            return ChatAction::Skip;
        }
        if first && !self.in_thinking && Some(t) == self.id_think_c {
            // Strip stray leading `</think>` if an abliterated/fine-tuned model emits one after `<think></think>`.
            return ChatAction::Skip;
        }
        if self.in_thinking {
            if Some(t) == self.id_think_c {
                self.in_thinking = false;
                return ChatAction::EndThinking;
            }
            return ChatAction::Reasoning;
        }
        if self.in_tool_call {
            if Some(t) == self.id_tc_c {
                self.in_tool_call = false;
                return ChatAction::EndToolCall;
            }
            return ChatAction::ToolCallBody;
        }
        if Some(t) == self.id_tc_o {
            self.in_tool_call = true;
            self.saw_tool_call = true;
            return ChatAction::StartToolCall;
        }
        if self.saw_tool_call {
            ChatAction::PostToolCallGap
        } else {
            ChatAction::Content
        }
    }
}

/// Parse OpenAI Predicted Outputs (`"prediction": "..."` or `{"type": "content", "content": "..." | [...]}`).
fn parse_prediction_text(v: Option<&Value>) -> Option<String> {
    let pred = v?.get("prediction")?;
    if let Some(s) = pred.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    let content = pred.get("content")?;
    if let Some(s) = content.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    if let Some(arr) = content.as_array() {
        let mut out = String::new();
        for b in arr {
            if let Some(t) = b.get("text").and_then(|s| s.as_str()) {
                out.push_str(t);
            }
        }
        return (!out.is_empty()).then_some(out);
    }
    None
}

fn automatic_shadow_source(messages: &[(String, String)]) -> Option<&str> {
    messages
        .iter()
        .rev()
        .find(|(role, content)| role != "assistant" && content.len() >= 96 && content.contains('\n'))
        .map(|(_, content)| content.as_str())
}

/// Build lazy JSON-escaped and unified-diff shadow tokenizations for code/tool-edit prompts.
fn build_shadow_views(
    tok: &tokenizer::Tokenizer,
    messages: &[(String, String)],
    pred_text: Option<&str>,
) -> (Option<Vec<u32>>, Vec<Vec<u32>>) {
    let pred_tokens = pred_text.and_then(|s| tok.encode(s).ok()).filter(|v| !v.is_empty());
    let mut shadows: Vec<Vec<u32>> = Vec::new();
    if let Some(ps) = pred_text {
        let esc = model::burst_draft::json_escape_shadow(ps);
        if esc != ps {
            if let Ok(t) = tok.encode(&esc) {
                if !t.is_empty() {
                    shadows.push(t);
                }
            }
        }
    }
    // Automatic prompt-derived views are lookup drafting and follow
    // `LUNATIC_SUFFIX=0`. An explicit OpenAI `prediction` remains active.
    if model::suffix::suffix_enabled() {
        // Check last multi-line user/tool message (capped at 16 KiB so shadow tokenization takes < 0.3 ms)
        if let Some(last_txt) = automatic_shadow_source(messages) {
            let start = if last_txt.len() > 16384 {
                let mut idx = last_txt.len() - 16384;
                while idx < last_txt.len() && !last_txt.is_char_boundary(idx) {
                    idx += 1;
                }
                idx
            } else {
                0
            };
            let slice = &last_txt[start..];
            let esc = model::burst_draft::json_escape_shadow(slice);
            if let Ok(t) = tok.encode(&esc) {
                if !t.is_empty() {
                    shadows.push(t);
                }
            }
            let (plus, _) = model::burst_draft::diff_shadow_views(slice);
            if let Ok(t) = tok.encode(&plus) {
                if !t.is_empty() {
                    shadows.push(t);
                }
            }
        }
    }
    (pred_tokens, shadows)
}

// ---- pure-CPU prompt preparation & queue dispatch ----

pub struct PreparedPrompt {
    pub ids: Vec<u32>,
    pub mm: Option<(String, Vec<Vec<u8>>)>,
    pub stops: Vec<u32>,
    pub qwen4_thinking_open: bool,
    pub inkling_thinking_open: bool,
    pub prediction_tokens: Option<Vec<u32>>,
    pub shadow_views: Vec<Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_prompt(
    tok: &tokenizer::Tokenizer,
    dialect: ModelDialect,
    is_qwen4: bool,
    extra_stops: &[u32],
    default_effort: Option<&str>,
    req: &GenReq,
    images: Vec<Vec<u8>>,
    raw_body: Option<&Value>,
) -> Result<PreparedPrompt, (StatusCode, String)> {
    let anth_thinking_ty = raw_body
        .and_then(|v| v.get("thinking"))
        .and_then(|t| t.get("type"))
        .and_then(|s| s.as_str());
    let anth_budget_eff = if anth_thinking_ty == Some("enabled") {
        let budget = raw_body
            .and_then(|v| v.get("thinking")?.get("budget_tokens")?.as_u64())
            .unwrap_or(8192);
        Some(if budget <= 2048 {
            "low"
        } else if budget <= 16384 {
            "high"
        } else {
            "xhigh"
        })
    } else if anth_thinking_ty == Some("disabled") {
        Some("none")
    } else {
        None
    };
    let eff = req
        .reasoning_effort
        .as_deref()
        .or(anth_budget_eff)
        .or(default_effort);
    let enable_thinking = raw_body
        .and_then(|v| v.get("enable_thinking").or_else(|| v.get("chat_template_kwargs")?.get("enable_thinking")))
        .and_then(|b| b.as_bool())
        .or_else(|| match anth_thinking_ty {
            Some("disabled") => Some(false),
            Some("enabled") => Some(true),
            _ => None,
        });
    if is_qwen4 {
        let preserve_thinking = raw_body
            .and_then(|v| {
                v.get("preserve_thinking")
                    .or_else(|| v.get("chat_template_kwargs")?.get("preserve_thinking"))
            })
            .and_then(|b| b.as_bool())
            .unwrap_or(true);
        let rich = if let Some(v) = raw_body {
            crate::qwen4_chat::parse_rich_messages(req.system.as_deref(), &v["messages"])
        } else {
            let mut r = Vec::new();
            if let Some(sys) = &req.system {
                r.push(crate::qwen4_chat::Qwen4Message {
                    role: "system".to_string(),
                    content: vec![crate::qwen4_chat::Qwen4ContentPart::Text(sys.clone())],
                    ..Default::default()
                });
            }
            for (role, content) in &req.messages {
                let mut parts = Vec::new();
                if content.contains(crate::IMAGE_SENTINEL) {
                    for (idx, chunk) in content.split(crate::IMAGE_SENTINEL).enumerate() {
                        if idx > 0 {
                            parts.push(crate::qwen4_chat::Qwen4ContentPart::Image);
                        }
                        if !chunk.is_empty() {
                            parts.push(crate::qwen4_chat::Qwen4ContentPart::Text(chunk.to_string()));
                        }
                    }
                } else if !content.is_empty() {
                    parts.push(crate::qwen4_chat::Qwen4ContentPart::Text(content.clone()));
                }
                r.push(crate::qwen4_chat::Qwen4Message {
                    role: role.clone(),
                    content: parts,
                    ..Default::default()
                });
            }
            r
        };
        let tools = raw_body.and_then(|v| v.get("tools"));
        let (ids, mm, norm_eff) = if images.is_empty() {
            let (ids, norm_eff) = crate::qwen4_chat::render_qwen4_tokens_with_preserve(
                tok,
                &rich,
                tools,
                enable_thinking,
                eff,
                preserve_thinking,
            )
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("tokenization failed: {e}")))?;
            (ids, None, norm_eff)
        } else {
            let (prompt, norm_eff) = crate::qwen4_chat::render_qwen4_string_with_images(
                &rich,
                tools,
                enable_thinking,
                eff,
                preserve_thinking,
            );
            let n_sentinels = prompt.matches(crate::IMAGE_SENTINEL).count();
            if n_sentinels != images.len() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("multimodal image count mismatch ({n_sentinels} placeholders vs {} images)", images.len()),
                ));
            }
            let est_ids = tok.encode(&prompt.replace(crate::IMAGE_SENTINEL, "")).unwrap_or_default();
            (est_ids, Some((prompt, images)), norm_eff)
        };
        let pred_text = parse_prediction_text(raw_body);
        let (prediction_tokens, shadow_views) = if mm.is_none() {
            build_shadow_views(tok, &req.messages, pred_text.as_deref())
        } else {
            (None, Vec::new())
        };
        let mut stops = vec![tok.eos()];
        stops.extend_from_slice(extra_stops);
        return Ok(PreparedPrompt {
            ids,
            mm,
            stops,
            qwen4_thinking_open: norm_eff != "off",
            inkling_thinking_open: false,
            prediction_tokens,
            shadow_views,
        });
    }

    if dialect == ModelDialect::Inkling {
        let effort_str = crate::inkling_chat::inkling_effort_str(eff);
        let tools = raw_body.and_then(|v| v.get("tools"));
        let rich = if let Some(v) = raw_body {
            crate::inkling_chat::parse_rich_messages(req.system.as_deref(), &v["messages"])
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = req.system.as_deref() {
                msgs.push(crate::inkling_chat::InklingMessage {
                    role: "system".to_string(),
                    content: Some(sys.to_string()),
                    ..Default::default()
                });
            }
            for (role, content) in &req.messages {
                msgs.push(crate::inkling_chat::InklingMessage {
                    role: role.clone(),
                    content: Some(content.clone()),
                    ..Default::default()
                });
            }
            msgs
        };
        let (ids, mm) = if images.is_empty() {
            let ids = crate::inkling_chat::render_inkling_tokens(tok, &rich, tools, eff)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("tokenization failed: {e}")))?;
            (ids, None)
        } else {
            let prompt = crate::inkling_chat::render_inkling_string(&rich, tools, eff);
            let n_sentinels = prompt.matches(crate::IMAGE_SENTINEL).count();
            if n_sentinels != images.len() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("multimodal image count mismatch ({n_sentinels} placeholders vs {} images)", images.len()),
                ));
            }
            let est_ids = tok.encode(&prompt.replace(crate::IMAGE_SENTINEL, "")).unwrap_or_default();
            (est_ids, Some((prompt, images)))
        };
        let pred_text = parse_prediction_text(raw_body);
        let (prediction_tokens, shadow_views) = if mm.is_none() {
            build_shadow_views(tok, &req.messages, pred_text.as_deref())
        } else {
            (None, Vec::new())
        };
        return Ok(PreparedPrompt {
            ids,
            mm,
            // Inkling assistant turns end with `<|content_model_end_sampling|>` (EOS);
            // `<|end_message|>` only closes a thinking/content/tool block and must not stop generation.
            stops: vec![tok.eos()],
            qwen4_thinking_open: false,
            inkling_thinking_open: effort_str != "0",
            prediction_tokens,
            shadow_views,
        });
    }

    if dialect == ModelDialect::Mistral {
        let effort = if enable_thinking == Some(false) { Some("none") } else { eff };
        let tools = raw_body.and_then(|v| v.get("tools"));
        let rich = if let Some(v) = raw_body {
            crate::inkling_chat::parse_rich_messages(req.system.as_deref(), &v["messages"])
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = req.system.as_deref() {
                msgs.push(crate::inkling_chat::InklingMessage {
                    role: "system".to_string(),
                    content: Some(sys.to_string()),
                    ..Default::default()
                });
            }
            for (role, content) in &req.messages {
                msgs.push(crate::inkling_chat::InklingMessage {
                    role: role.clone(),
                    content: Some(content.clone()),
                    ..Default::default()
                });
            }
            msgs
        };
        let ids = crate::mistral_chat::render_mistral_v15_tokens(tok, &rich, tools, effort)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("tokenization failed: {e}")))?;
        let pred_text = parse_prediction_text(raw_body);
        let (prediction_tokens, shadow_views) = build_shadow_views(tok, &req.messages, pred_text.as_deref());
        let mut stops = vec![tok.eos()];
        stops.extend_from_slice(extra_stops);
        return Ok(PreparedPrompt {
            ids,
            mm: None,
            stops,
            qwen4_thinking_open: false,
            inkling_thinking_open: false,
            prediction_tokens,
            shadow_views,
        });
    }

    let effort = if enable_thinking == Some(false) { Some("none") } else { eff };
    let effort_off = matches!(
        effort.map(str::trim),
        Some("none") | Some("off") | Some("0") | Some("0.0")
    );
    let glimmer_recipient_open = dialect == ModelDialect::Glimmer
        && matches!(
            effort.map(str::trim),
            Some("low" | "medium" | "high" | "xhigh" | "max")
        );
    let prompt = match dialect {
        ModelDialect::Inkling | ModelDialect::Mistral => unreachable!(),
        ModelDialect::NemotronDecision => {
            return Err((
                StatusCode::BAD_REQUEST,
                "this model is a decision-only model; use /v1/decisions or /v1/systemone".into(),
            ));
        }
        ModelDialect::Hunyuan => crate::Engine::render_chat_hunyuan(req.system.as_deref(), &req.messages),
        ModelDialect::Glimmer => {
            crate::Engine::render_chat_glimmer_effort(req.system.as_deref(), &req.messages, effort)
        }
        ModelDialect::Flint => crate::Engine::render_chat_flint_effort(req.system.as_deref(), &req.messages, effort),
        ModelDialect::Qwen => crate::Engine::render_chat_effort(req.system.as_deref(), &req.messages, effort),
    };
    let (ids, mm) = if images.is_empty() {
        let ids = tok
            .encode(&prompt)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("tokenization failed: {e}")))?;
        (ids, None)
    } else {
        let est_ids = tok.encode(&prompt.replace(crate::IMAGE_SENTINEL, "")).unwrap_or_default();
        (est_ids, Some((prompt, images)))
    };
    let mut stops = vec![tok.eos()];
    if matches!(dialect, ModelDialect::Qwen | ModelDialect::Flint | ModelDialect::Glimmer | ModelDialect::Hunyuan) {
        let skip_eom = glimmer_recipient_open.then(|| tok.special_id("<|eom|>")).flatten();
        for &st in extra_stops {
            if Some(st) != skip_eom {
                stops.push(st);
            }
        }
    }
    let pred_text = parse_prediction_text(raw_body);
    let (prediction_tokens, shadow_views) = if mm.is_none() {
        build_shadow_views(tok, &req.messages, pred_text.as_deref())
    } else {
        (None, Vec::new())
    };
    Ok(PreparedPrompt {
        ids,
        mm,
        stops,
        qwen4_thinking_open: (dialect == ModelDialect::Qwen && !effort_off) || glimmer_recipient_open,
        inkling_thinking_open: false,
        prediction_tokens,
        shadow_views,
    })
}

struct Job {
    max_new: usize,
    prompt_tokens: usize,
    cached_tokens: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
    tok: Arc<tokenizer::Tokenizer>,
    model: String,
    is_qwen4: bool,
    split_reasoning: bool,
    qwen4_thinking_open: bool,
    is_inkling: bool,
    inkling_thinking_open: bool,
    is_mistral: bool,
    is_glimmer_recipient: bool,
}

fn check_prompt_len(prompt_tokens: usize, max_model_len: u32) -> Result<(), (StatusCode, String)> {
    if prompt_tokens > max_model_len as usize {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("prompt length {prompt_tokens} exceeds context window {max_model_len}"),
        ));
    }
    Ok(())
}

/// Enqueue a prepared prompt without touching the GPU mutex; spawn scheduler worker if idle.
fn enqueue_prepared(
    ctx: Arc<SrvCtx>,
    prepared: PreparedPrompt,
    max_new: usize,
    sample: Option<(model::sample::SampleCfg, u64)>,
) -> Result<(Arc<Job>, mpsc::UnboundedReceiver<u32>), (StatusCode, String)> {
    check_prompt_len(prepared.ids.len(), ctx.max_model_len)?;
    let (tx, rx) = mpsc::unbounded_channel::<u32>();
    let cached_tokens = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Arc::new(Job {
        max_new,
        prompt_tokens: prepared.ids.len(),
        cached_tokens: cached_tokens.clone(),
        cancel: cancel.clone(),
        tok: ctx.tok.clone(),
        model: ctx.model_name.clone(),
        is_qwen4: ctx.is_qwen4,
        split_reasoning: matches!(ctx.dialect, ModelDialect::Qwen | ModelDialect::Flint),
        qwen4_thinking_open: prepared.qwen4_thinking_open,
        is_inkling: ctx.dialect == ModelDialect::Inkling,
        inkling_thinking_open: prepared.inkling_thinking_open,
        is_mistral: ctx.dialect == ModelDialect::Mistral,
        is_glimmer_recipient: ctx.dialect == ModelDialect::Glimmer && prepared.qwen4_thinking_open,
    });
    if max_new == 0 {
        drop(tx);
        return Ok((job, rx));
    }
    ctx.queue.lock().unwrap().push_back(QueuedGenReq {
        ids: prepared.ids,
        mm: prepared.mm,
        prediction_tokens: prepared.prediction_tokens,
        shadow_views: prepared.shadow_views,
        cached_out: Some(cached_tokens),
        cancel,
        enqueued_at: std::time::Instant::now(),
        max_new,
        sample,
        stops: prepared.stops,
        tx,
        agent: REQUEST_AGENT.try_with(|a| a.clone()).unwrap_or_else(|_| "-".into()),
    });
    if ctx
        .worker_active
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let ctx_w = ctx.clone();
        tokio::task::spawn_blocking(move || {
            let armed = std::cell::Cell::new(true);
            let _guard = WorkerActiveGuard { ctx: &ctx_w, armed: &armed };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loop {
                    drain_generation_queue(&ctx_w.engine, &ctx_w.queue);
                    ctx_w.worker_active.store(false, Ordering::Release);
                    armed.set(false);
                    if ctx_w.queue.lock().unwrap_or_else(|p| p.into_inner()).is_empty() {
                        break;
                    }
                    if ctx_w
                        .worker_active
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        break;
                    }
                    armed.set(true);
                }
            }));
            if outcome.is_err() {
                ctx_w.worker_panicked.store(true, Ordering::Release);
                ctx_w.queue.lock().unwrap_or_else(|p| p.into_inner()).clear();
                eprintln!("lunatic: generation worker panicked; marking server unhealthy so /health fails");
            }
        });
    }
    Ok((job, rx))
}

fn rand_id() -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{n:016x}")
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn apply_stop_step(
    matcher: &mut StopMatcher,
    delta: &str,
    emit: &mut (dyn FnMut(String) -> bool + Send),
) -> (bool, Option<String>) {
    match matcher.push(delta) {
        StopStep::Continue(out) => (out.is_empty() || emit(out), None),
        StopStep::Matched { emit: out, stop } => {
            if !out.is_empty() {
                let _ = emit(out);
            }
            (false, Some(stop))
        }
    }
}

/// Shared UTF-8 + stop-sequence token stream driver. Returns `(emitted_tokens, matched_stop)`.
pub async fn drive_text_stream(
    tok: &tokenizer::Tokenizer,
    stop_seqs: Vec<String>,
    rx: mpsc::UnboundedReceiver<u32>,
    emit: &mut (dyn FnMut(String) -> bool + Send),
) -> (usize, Option<String>) {
    drive_text_stream_inner(tok, stop_seqs, rx, None, emit).await
}

async fn drive_text_stream_inner(
    tok: &tokenizer::Tokenizer,
    stop_seqs: Vec<String>,
    mut rx: mpsc::UnboundedReceiver<u32>,
    sx_opt: Option<&SseSender>,
    emit: &mut (dyn FnMut(String) -> bool + Send),
) -> (usize, Option<String>) {
    let mut dec = Utf8Decoder::new();
    let mut matcher = StopMatcher::new(stop_seqs);
    let mut count = 0usize;
    let mut matched = None;
    let mut closed = false;

    loop {
        let maybe_t = if let Some(sx) = sx_opt {
            tokio::select! {
                biased;
                _ = sx.tx.closed() => {
                    sx.cancel.store(true, Ordering::Release);
                    closed = true;
                    break;
                }
                t = rx.recv() => t,
            }
        } else {
            rx.recv().await
        };
        let Some(t) = maybe_t else { break };
        count += 1;
        if let Some(delta) = dec.push_token(tok, t) {
            let (keep_going, hit) = apply_stop_step(&mut matcher, &delta, emit);
            if let Some(sx) = sx_opt {
                if !sx.flush().await {
                    closed = true;
                    break;
                }
            }
            if hit.is_some() {
                matched = hit;
                break;
            }
            if !keep_going {
                closed = true;
                break;
            }
        }
    }
    if !closed && matched.is_none() {
        if let Some(rem) = dec.flush() {
            let (_, hit) = apply_stop_step(&mut matcher, &rem, emit);
            matched = hit;
        }
        if matched.is_none() {
            let tail = matcher.finish();
            if !tail.is_empty() {
                let _ = emit(tail);
            }
        }
        if let Some(sx) = sx_opt {
            let _ = sx.flush().await;
        }
    }
    (count, matched)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenAiDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        name: String,
        arguments: String,
    },
}

/// Streaming multi-recipient parser for Muse Glimmer 1.5 (`to=self` -> `Reasoning`,
/// `to=commentary` / `to=user` -> `Content`, continuing across `<|eom|>` and terminating on `<|eot|>`).
pub struct GlimmerStreamParser {
    in_header: bool,
    is_reasoning: bool,
    emitted_visible_msg: bool,
    emitted_in_cur_visible: bool,
    done: bool,
    buf: String,
}

impl Default for GlimmerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GlimmerStreamParser {
    pub fn new() -> Self {
        Self {
            in_header: true,
            is_reasoning: false,
            emitted_visible_msg: false,
            emitted_in_cur_visible: false,
            done: false,
            buf: String::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn push_chunk(&mut self, text: &str) -> Vec<OpenAiDelta> {
        if self.done || text.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.drain(&mut out, false);
        out
    }

    pub fn finish(&mut self) -> Vec<OpenAiDelta> {
        if self.done {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.drain(&mut out, true);
        self.done = true;
        out
    }

    fn hold_back_tag_prefix(s: &str) -> usize {
        const TAGS: &[&str] = &["<|eom|>", "<|eot|>", "<|end_of_text|>"];
        if let Some(lt) = s.rfind('<') {
            let tail = &s[lt..];
            if TAGS.iter().any(|tag| tag.starts_with(tail)) {
                return lt;
            }
        }
        s.len()
    }

    fn emit_body(&mut self, seg: &str, out: &mut Vec<OpenAiDelta>) {
        if seg.is_empty() {
            return;
        }
        if self.is_reasoning {
            out.push(OpenAiDelta::Reasoning(seg.to_string()));
        } else {
            if self.emitted_visible_msg && !self.emitted_in_cur_visible {
                out.push(OpenAiDelta::Content("\n\n".to_string()));
            }
            self.emitted_in_cur_visible = true;
            out.push(OpenAiDelta::Content(seg.to_string()));
        }
    }

    fn drain(&mut self, out: &mut Vec<OpenAiDelta>, flushing: bool) {
        while !self.done && !self.buf.is_empty() {
            if self.in_header {
                let eot_pos = self
                    .buf
                    .find("<|eot|>")
                    .into_iter()
                    .chain(self.buf.find("<|end_of_text|>"))
                    .min();
                let msg_pos = self.buf.find("<|message|>");
                if let Some(ep) = eot_pos {
                    if msg_pos.is_none_or(|mp| ep < mp) {
                        self.buf.clear();
                        self.done = true;
                        break;
                    }
                }
                if let Some(mp) = msg_pos {
                    let hdr = self.buf[..mp].to_string();
                    self.buf.drain(..mp + "<|message|>".len());
                    let recip = hdr
                        .find("to=")
                        .map(|idx| hdr[idx + 3..].trim())
                        .unwrap_or("user");
                    self.is_reasoning = recip == "self";
                    self.emitted_in_cur_visible = false;
                    self.in_header = false;
                    continue;
                }
                if flushing {
                    self.buf.clear();
                }
                break;
            } else {
                let mut earliest: Option<(usize, &str, bool)> = None;
                for &(tag, ends_turn) in &[
                    ("<|eom|>", false),
                    ("<|eot|>", true),
                    ("<|end_of_text|>", true),
                ] {
                    if let Some(pos) = self.buf.find(tag) {
                        if earliest.is_none_or(|(ep, _, _)| pos < ep) {
                            earliest = Some((pos, tag, ends_turn));
                        }
                    }
                }
                if let Some((pos, tag, ends_turn)) = earliest {
                    let seg = self.buf[..pos].to_string();
                    self.buf.drain(..pos + tag.len());
                    self.emit_body(&seg, out);
                    if !self.is_reasoning && self.emitted_in_cur_visible {
                        self.emitted_visible_msg = true;
                    }
                    if ends_turn {
                        self.buf.clear();
                        self.done = true;
                        break;
                    } else {
                        self.in_header = true;
                        continue;
                    }
                }
                let safe_end = if flushing {
                    self.buf.len()
                } else {
                    Self::hold_back_tag_prefix(&self.buf)
                };
                if safe_end == 0 {
                    break;
                }
                let seg = self.buf[..safe_end].to_string();
                self.buf.drain(..safe_end);
                self.emit_body(&seg, out);
                if flushing && !self.is_reasoning && self.emitted_in_cur_visible {
                    self.emitted_visible_msg = true;
                }
                if !flushing {
                    break;
                }
            }
        }
    }
}

/// Decode OpenAI chat deltas with content-only stops across Qwen, Flint, and Inkling.
pub async fn drive_openai_chat_stream(
    tok: &tokenizer::Tokenizer,
    split_reasoning: bool,
    qwen4_thinking_open: bool,
    is_inkling: bool,
    inkling_thinking_open: bool,
    max_new: usize,
    stop_seqs: Vec<String>,
    rx: mpsc::UnboundedReceiver<u32>,
    emit: &mut (dyn FnMut(OpenAiDelta) -> bool + Send),
) -> (usize, &'static str) {
    let (n, finish, _) = drive_openai_chat_stream_inner(
        tok,
        split_reasoning,
        qwen4_thinking_open,
        is_inkling,
        inkling_thinking_open,
        max_new,
        stop_seqs,
        rx,
        None,
        emit,
    )
    .await;
    (n, finish)
}

pub async fn drive_openai_chat_stream_mistral(
    tok: &tokenizer::Tokenizer,
    thinking_open: bool,
    max_new: usize,
    stop_seqs: Vec<String>,
    rx: mpsc::UnboundedReceiver<u32>,
    emit: &mut (dyn FnMut(OpenAiDelta) -> bool + Send),
) -> (usize, &'static str) {
    let (n, finish, _) = drive_openai_chat_stream_inner(
        tok,
        false,
        thinking_open,
        false,
        false,
        max_new,
        stop_seqs,
        rx,
        None,
        emit,
    )
    .await;
    (n, finish)
}

#[allow(clippy::too_many_arguments)]
async fn drive_openai_chat_stream_inner(
    tok: &tokenizer::Tokenizer,
    split_reasoning: bool,
    qwen4_thinking_open: bool,
    is_inkling: bool,
    inkling_thinking_open: bool,
    max_new: usize,
    stop_seqs: Vec<String>,
    mut rx: mpsc::UnboundedReceiver<u32>,
    sx_opt: Option<&SseSender>,
    emit: &mut (dyn FnMut(OpenAiDelta) -> bool + Send),
) -> (usize, &'static str, Option<String>) {
    use crate::inkling_chat::{InklingBlock, InklingPhase, InklingStep};
    use crate::mistral_chat::{MistralBlock, MistralPhase, MistralStep};
    let is_mistral = tok.is_tekken();
    let is_glimmer_recip = qwen4_thinking_open
        && !split_reasoning
        && !is_inkling
        && !is_mistral
        && tok.special_id("<|eom|>").is_some()
        && tok.special_id("<|message|>").is_some();
    let gl_id_start = is_glimmer_recip.then(|| tok.special_id("<|start|>")).flatten();
    let gl_id_msg = is_glimmer_recip.then(|| tok.special_id("<|message|>")).flatten();
    let gl_id_eom = is_glimmer_recip.then(|| tok.special_id("<|eom|>")).flatten();
    let gl_id_eot = is_glimmer_recip.then(|| tok.special_id("<|eot|>")).flatten();
    let mut gl_parser = is_glimmer_recip.then(GlimmerStreamParser::new);
    let mut phase = (split_reasoning && !is_mistral).then(|| ChatPhase::new(tok, qwen4_thinking_open));
    let mut ink = is_inkling.then(|| InklingPhase::new(tok, inkling_thinking_open));
    let mut mis = is_mistral.then(|| MistralPhase::new(tok, qwen4_thinking_open));
    let mut r_dec = Utf8Decoder::new();
    let mut c_dec = Utf8Decoder::new();
    let mut tc_dec = Utf8Decoder::new();
    let mut name_dec = Utf8Decoder::new();
    let mut name_buf = String::new();
    let mut tc_buf = String::new();
    let mut tc_count = 0usize;
    let mut matcher = StopMatcher::new(stop_seqs);
    let mut count = 0usize;
    let mut matched: Option<String> = None;
    let mut closed = false;

    loop {
        let maybe_t = if let Some(sx) = sx_opt {
            tokio::select! {
                biased;
                _ = sx.tx.closed() => {
                    sx.cancel.store(true, Ordering::Release);
                    closed = true;
                    break;
                }
                t = rx.recv() => t,
            }
        } else {
            rx.recv().await
        };
        let Some(t) = maybe_t else { break };
        count += 1;
        if let Some(gp) = gl_parser.as_mut() {
            let mut chunks: Vec<String> = Vec::new();
            if Some(t) == gl_id_start {
                if let Some(rem) = c_dec.flush() { chunks.push(rem); }
                chunks.push("<|start|>".into());
            } else if Some(t) == gl_id_msg {
                if let Some(rem) = c_dec.flush() { chunks.push(rem); }
                chunks.push("<|message|>".into());
            } else if Some(t) == gl_id_eom {
                if let Some(rem) = c_dec.flush() { chunks.push(rem); }
                chunks.push("<|eom|>".into());
            } else if Some(t) == gl_id_eot || t == tok.eos() {
                if let Some(rem) = c_dec.flush() { chunks.push(rem); }
                chunks.push("<|eot|>".into());
            } else if let Some(d) = c_dec.push_token(tok, t) {
                chunks.push(d);
            }
            for ch in chunks {
                for delta in gp.push_chunk(&ch) {
                    match delta {
                        OpenAiDelta::Reasoning(r) => {
                            if !emit(OpenAiDelta::Reasoning(r)) {
                                closed = true;
                                break;
                            }
                        }
                        OpenAiDelta::Content(c) => {
                            let (keep_going, hit) =
                                apply_stop_step(&mut matcher, &c, &mut |s| emit(OpenAiDelta::Content(s)));
                            if let Some(s) = hit {
                                matched = Some(s);
                                break;
                            }
                            if !keep_going {
                                closed = true;
                                break;
                            }
                        }
                        OpenAiDelta::ToolCall { .. } => {}
                    }
                    if let Some(sx) = sx_opt {
                        if !sx.flush().await {
                            closed = true;
                            break;
                        }
                    }
                }
                if closed || matched.is_some() || gp.is_done() {
                    break;
                }
            }
            if closed || matched.is_some() || gp.is_done() {
                break;
            }
            continue;
        }
        if let Some(mp) = mis.as_mut() {
            match mp.step(t) {
                MistralStep::Skip => continue,
                MistralStep::Done => break,
                MistralStep::Reasoning => {
                    if let Some(d) = r_dec.push_token(tok, t) {
                        if !emit(OpenAiDelta::Reasoning(d)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                MistralStep::ReasoningEnd => {
                    if let Some(rem) = r_dec.flush() {
                        if !emit(OpenAiDelta::Reasoning(rem)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                MistralStep::Content => {
                    if let Some(d) = c_dec.push_token(tok, t) {
                        let (keep_going, hit) =
                            apply_stop_step(&mut matcher, &d, &mut |s| emit(OpenAiDelta::Content(s)));
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                        if let Some(s) = hit {
                            matched = Some(s);
                            break;
                        }
                        if !keep_going {
                            closed = true;
                            break;
                        }
                    }
                    continue;
                }
                MistralStep::ToolName => {
                    if let Some(d) = name_dec.push_token(tok, t) {
                        name_buf.push_str(&d);
                    }
                    continue;
                }
                MistralStep::ToolStart => {
                    if let Some(rem) = name_dec.flush() {
                        name_buf.push_str(&rem);
                    }
                    tc_buf.clear();
                    tc_dec = Utf8Decoder::new();
                    continue;
                }
                MistralStep::ToolBody => {
                    if let Some(d) = tc_dec.push_token(tok, t) {
                        tc_buf.push_str(&d);
                    }
                    continue;
                }
                MistralStep::ToolEndAndNext => {
                    if let Some(rem) = tc_dec.flush() {
                        tc_buf.push_str(&rem);
                    }
                    let call_name = name_buf.trim().to_string();
                    if !call_name.is_empty() {
                        let args = crate::mistral_chat::parse_mistral_tool_args(&tc_buf);
                        let ok = emit(OpenAiDelta::ToolCall {
                            index: tc_count,
                            name: call_name,
                            arguments: Value::Object(args).to_string(),
                        });
                        tc_count += 1;
                        if !ok {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    name_buf.clear();
                    tc_buf.clear();
                    name_dec = Utf8Decoder::new();
                    tc_dec = Utf8Decoder::new();
                    continue;
                }
            }
        }
        if let Some(ip) = ink.as_mut() {
            match ip.step(t) {
                InklingStep::Skip => continue,
                InklingStep::Done => break,
                InklingStep::Reasoning => {
                    if let Some(d) = r_dec.push_token(tok, t) {
                        if !emit(OpenAiDelta::Reasoning(d)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                InklingStep::ReasoningEnd => {
                    if let Some(rem) = r_dec.flush() {
                        if !emit(OpenAiDelta::Reasoning(rem)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                InklingStep::Content => {
                    if let Some(d) = c_dec.push_token(tok, t) {
                        let (keep_going, hit) =
                            apply_stop_step(&mut matcher, &d, &mut |s| emit(OpenAiDelta::Content(s)));
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                        if let Some(s) = hit {
                            matched = Some(s);
                            break;
                        }
                        if !keep_going {
                            closed = true;
                            break;
                        }
                    }
                    continue;
                }
                InklingStep::ContentEnd => {
                    if let Some(rem) = c_dec.flush() {
                        let (keep_going, hit) =
                            apply_stop_step(&mut matcher, &rem, &mut |s| emit(OpenAiDelta::Content(s)));
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                        if let Some(s) = hit {
                            matched = Some(s);
                            break;
                        }
                        if !keep_going {
                            closed = true;
                            break;
                        }
                    }
                    continue;
                }
                InklingStep::ToolName => {
                    if let Some(d) = name_dec.push_token(tok, t) {
                        name_buf.push_str(&d);
                    }
                    continue;
                }
                InklingStep::ToolStart => {
                    if let Some(rem) = name_dec.flush() {
                        name_buf.push_str(&rem);
                    }
                    tc_buf.clear();
                    tc_dec = Utf8Decoder::new();
                    continue;
                }
                InklingStep::ToolBody => {
                    if let Some(d) = tc_dec.push_token(tok, t) {
                        tc_buf.push_str(&d);
                    }
                    continue;
                }
                InklingStep::ToolEnd => {
                    if let Some(rem) = tc_dec.flush() {
                        tc_buf.push_str(&rem);
                    }
                    let call_name = name_buf.trim().to_string();
                    if let Some((name, args)) =
                        crate::inkling_chat::parse_tool_call_payload(&call_name, &tc_buf)
                    {
                        let ok = emit(OpenAiDelta::ToolCall {
                            index: tc_count,
                            name,
                            arguments: Value::Object(args).to_string(),
                        });
                        tc_count += 1;
                        if !ok {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    } else if !tc_buf.trim().is_empty() || !call_name.is_empty() {
                        let fallback = format!(
                            "{}{}{}{}{}",
                            crate::inkling_chat::MSG_MODEL,
                            call_name,
                            crate::inkling_chat::CONTENT_INVOKE_TOOL_JSON,
                            tc_buf,
                            crate::inkling_chat::END_MESSAGE
                        );
                        if !emit(OpenAiDelta::Content(fallback)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    name_buf.clear();
                    tc_buf.clear();
                    name_dec = Utf8Decoder::new();
                    tc_dec = Utf8Decoder::new();
                    continue;
                }
            }
        }
        if let Some(p) = phase.as_mut() {
            match p.step(t) {
                ChatAction::Skip | ChatAction::PostToolCallGap => continue,
                ChatAction::EndThinking => {
                    if let Some(rem) = r_dec.flush() {
                        if !emit(OpenAiDelta::Reasoning(rem)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                ChatAction::Reasoning => {
                    if let Some(d) = r_dec.push_token(tok, t) {
                        if !emit(OpenAiDelta::Reasoning(d)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                ChatAction::StartToolCall => {
                    // Flush any buffered pre-tool content before entering tool-call capture.
                    if let Some(rem) = c_dec.flush() {
                        let (keep_going, hit) = apply_stop_step(&mut matcher, &rem, &mut |s| {
                            emit(OpenAiDelta::Content(s))
                        });
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                        if let Some(s) = hit {
                            matched = Some(s);
                            break;
                        }
                        if !keep_going {
                            closed = true;
                            break;
                        }
                    }
                    let tail = matcher.finish();
                    if !tail.is_empty() {
                        if !emit(OpenAiDelta::Content(tail)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    tc_buf.clear();
                    tc_dec = Utf8Decoder::new();
                    continue;
                }
                ChatAction::ToolCallBody => {
                    if let Some(d) = tc_dec.push_token(tok, t) {
                        tc_buf.push_str(&d);
                    }
                    continue;
                }
                ChatAction::EndToolCall => {
                    if let Some(rem) = tc_dec.flush() {
                        tc_buf.push_str(&rem);
                    }
                    if let Some((name, args)) = crate::qwen4_chat::parse_tool_call_markup(&tc_buf) {
                        let ok = emit(OpenAiDelta::ToolCall {
                            index: tc_count,
                            name,
                            arguments: Value::Object(args).to_string(),
                        });
                        tc_count += 1;
                        tc_buf.clear();
                        if !ok {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    } else if !tc_buf.is_empty() {
                        let fallback = format!(
                            "{}{}{}",
                            crate::qwen4_chat::TOOL_CALL_O,
                            tc_buf,
                            crate::qwen4_chat::TOOL_CALL_C
                        );
                        tc_buf.clear();
                        if !emit(OpenAiDelta::Content(fallback)) {
                            closed = true;
                            break;
                        }
                        if let Some(sx) = sx_opt {
                            if !sx.flush().await {
                                closed = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                ChatAction::Content => {}
            }
        }
        if let Some(delta) = c_dec.push_token(tok, t) {
            let (keep_going, hit) =
                apply_stop_step(&mut matcher, &delta, &mut |s| emit(OpenAiDelta::Content(s)));
            if let Some(sx) = sx_opt {
                if !sx.flush().await {
                    closed = true;
                    break;
                }
            }
            if let Some(s) = hit {
                matched = Some(s);
                break;
            }
            if !keep_going {
                closed = true;
                break;
            }
        }
    }
    if !closed && matched.is_none() {
        if let Some(gp) = gl_parser.as_mut() {
            if let Some(rem) = c_dec.flush() {
                for delta in gp.push_chunk(&rem) {
                    match delta {
                        OpenAiDelta::Reasoning(r) => { let _ = emit(OpenAiDelta::Reasoning(r)); }
                        OpenAiDelta::Content(c) => {
                            let (_, hit) = apply_stop_step(&mut matcher, &c, &mut |s| emit(OpenAiDelta::Content(s)));
                            if hit.is_some() { matched = hit; break; }
                        }
                        OpenAiDelta::ToolCall { .. } => {}
                    }
                }
            }
            if matched.is_none() {
                for delta in gp.finish() {
                    match delta {
                        OpenAiDelta::Reasoning(r) => { let _ = emit(OpenAiDelta::Reasoning(r)); }
                        OpenAiDelta::Content(c) => {
                            let (_, hit) = apply_stop_step(&mut matcher, &c, &mut |s| emit(OpenAiDelta::Content(s)));
                            if hit.is_some() { matched = hit; break; }
                        }
                        OpenAiDelta::ToolCall { .. } => {}
                    }
                }
            }
        } else if phase.as_ref().is_some_and(|p| p.in_tool_call) {
            if let Some(rem) = tc_dec.flush() {
                tc_buf.push_str(&rem);
            }
            if let Some((name, args)) = crate::qwen4_chat::parse_tool_call_markup(&tc_buf) {
                let _ = emit(OpenAiDelta::ToolCall {
                    index: tc_count,
                    name,
                    arguments: Value::Object(args).to_string(),
                });
                tc_count += 1;
            }
        } else if phase.as_ref().is_some_and(|p| p.in_thinking) {
            if let Some(rem) = r_dec.flush() {
                let _ = emit(OpenAiDelta::Reasoning(rem));
            }
        } else if let Some(mp) = mis.as_ref() {
            match mp.state() {
                MistralBlock::Reasoning => {
                    if let Some(rem) = r_dec.flush() {
                        let _ = emit(OpenAiDelta::Reasoning(rem));
                    }
                }
                MistralBlock::Content => {
                    if let Some(rem) = c_dec.flush() {
                        let (_, hit) = apply_stop_step(&mut matcher, &rem, &mut |s| {
                            emit(OpenAiDelta::Content(s))
                        });
                        matched = hit;
                    }
                }
                MistralBlock::ToolName | MistralBlock::ToolCallId | MistralBlock::ToolArgs => {
                    if let Some(rem) = name_dec.flush() {
                        name_buf.push_str(&rem);
                    }
                    if let Some(rem) = tc_dec.flush() {
                        tc_buf.push_str(&rem);
                    }
                    let call_name = name_buf.trim().to_string();
                    if !call_name.is_empty() && mp.state() == MistralBlock::ToolArgs {
                        let args = crate::mistral_chat::parse_mistral_tool_args(&tc_buf);
                        let _ = emit(OpenAiDelta::ToolCall {
                            index: tc_count,
                            name: call_name,
                            arguments: Value::Object(args).to_string(),
                        });
                        tc_count += 1;
                    }
                }
            }
            if matched.is_none() {
                let tail = matcher.finish();
                if !tail.is_empty() {
                    let _ = emit(OpenAiDelta::Content(tail));
                }
            }
        } else if let Some(ip) = ink.as_ref() {
            match ip.state() {
                InklingBlock::Reasoning => {
                    if let Some(rem) = r_dec.flush() {
                        let _ = emit(OpenAiDelta::Reasoning(rem));
                    }
                }
                InklingBlock::Content => {
                    if let Some(rem) = c_dec.flush() {
                        let (_, hit) = apply_stop_step(&mut matcher, &rem, &mut |s| {
                            emit(OpenAiDelta::Content(s))
                        });
                        matched = hit;
                    }
                }
                InklingBlock::ToolName | InklingBlock::ToolJson => {
                    if let Some(rem) = name_dec.flush() {
                        name_buf.push_str(&rem);
                    }
                    if let Some(rem) = tc_dec.flush() {
                        tc_buf.push_str(&rem);
                    }
                    if ip.state() == InklingBlock::ToolJson {
                        let call_name = name_buf.trim().to_string();
                        if let Some((name, args)) =
                            crate::inkling_chat::parse_tool_call_payload(&call_name, &tc_buf)
                        {
                            let _ = emit(OpenAiDelta::ToolCall {
                                index: tc_count,
                                name,
                                arguments: Value::Object(args).to_string(),
                            });
                            tc_count += 1;
                        }
                    }
                }
                _ => {}
            }
            if matched.is_none() {
                let tail = matcher.finish();
                if !tail.is_empty() {
                    let _ = emit(OpenAiDelta::Content(tail));
                }
            }
        } else if !phase.as_ref().is_some_and(|p| p.saw_tool_call) {
            if let Some(rem) = c_dec.flush() {
                let (_, hit) =
                    apply_stop_step(&mut matcher, &rem, &mut |s| emit(OpenAiDelta::Content(s)));
                matched = hit;
            }
            if matched.is_none() {
                let tail = matcher.finish();
                if !tail.is_empty() {
                    let _ = emit(OpenAiDelta::Content(tail));
                }
            }
        }
        if let Some(sx) = sx_opt {
            let _ = sx.flush().await;
        }
    }
    let finish = if matched.is_some() {
        "stop"
    } else if tc_count > 0 {
        "tool_calls"
    } else if count >= max_new {
        "length"
    } else {
        "stop"
    };
    (count, finish, matched)
}

// ---- OpenAI /v1/completions ----

async fn completions(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    if ctx.decision_only {
        return Ok(err_resp(
            "this model is a decision-only model; use /v1/decisions or /v1/systemone",
            StatusCode::BAD_REQUEST,
        ));
    }
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let prompt = match parse_completion_prompt(&v, ctx.tok.vocab_size()) {
        Ok(p) => p,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let stop_seqs = match parse_stop_sequences(v.get("stop"), true) {
        Ok(s) => s,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let max_new = clamp_max_tokens(
        v.get("max_tokens").and_then(|m| m.as_u64()).unwrap_or(16),
        ctx.max_model_len,
    );
    let echo = v.get("echo").and_then(|b| b.as_bool()).unwrap_or(false);
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let include_usage = v
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|b| b.as_bool())
        .unwrap_or(false);

    let (ids, echo_text) = match prompt {
        CompletionPrompt::Text(s) => match ctx.tok.encode(&s) {
            Ok(ids) => (ids, s),
            Err(e) => return Ok(err_resp(&format!("tokenization failed: {e}"), StatusCode::BAD_REQUEST)),
        },
        CompletionPrompt::Ids(ids) => {
            let text = if echo { ctx.tok.decode(&ids).unwrap_or_default() } else { String::new() };
            (ids, text)
        }
    };
    if ids.is_empty() {
        return Ok(err_resp("prompt must not be empty", StatusCode::BAD_REQUEST));
    }
    let mut stop_ids = vec![ctx.tok.eos()];
    stop_ids.extend_from_slice(&ctx.extra_stops);
    let prepared = PreparedPrompt { ids, mm: None, stops: stop_ids, qwen4_thinking_open: false, inkling_thinking_open: false, prediction_tokens: None, shadow_views: Vec::new() };
    let (job, rx) = match enqueue_prepared(ctx, prepared, max_new, sample_of(&v)) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let id = format!("cmpl-{}", rand_id());
    let model = job.model.clone();

    if stream {
        let (sx, resp) = sse_channel(job.cancel.clone());
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.clone();
        tokio::spawn(async move {
            let chunk = |text: &str, finish: Option<&str>| {
                json!({"id": id2, "object": "text_completion", "created": unix_now(), "model": model2,
                       "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": finish}]})
            };
            if echo && !echo_text.is_empty() && !sx.send_now(format!("data: {}\n\n", chunk(&echo_text, None))).await {
                return;
            }
            let sx_emit = sx.clone();
            let (n, matched) = drive_text_stream_inner(&j.tok, stop_seqs, rx, Some(&sx), &mut |d| {
                sx_emit.queue(format!("data: {}\n\n", chunk(&d, None)))
            })
            .await;
            if sx.tx.is_closed() {
                return;
            }
            let finish = if matched.is_some() { "stop" } else if n >= j.max_new { "length" } else { "stop" };
            let _ = sx.send_now(format!("data: {}\n\n", chunk("", Some(finish)))).await;
            if include_usage {
                let usage = json!({"id": id2, "object": "text_completion", "created": unix_now(),
                                   "model": model2, "choices": [],
                                   "usage": {"prompt_tokens": j.prompt_tokens, "completion_tokens": n,
                                             "total_tokens": j.prompt_tokens + n}});
                let _ = sx.send_now(format!("data: {usage}\n\n")).await;
            }
            let _ = sx.send_now("data: [DONE]\n\n".to_string()).await;
        });
        Ok(resp)
    } else {
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let mut text = if echo { echo_text } else { String::new() };
        let (n, matched) = drive_text_stream(&job.tok, stop_seqs, rx, &mut |d| {
            text.push_str(&d);
            true
        })
        .await;
        guard.disarm();
        let finish = if matched.is_some() { "stop" } else if n >= job.max_new { "length" } else { "stop" };
        Ok(full_json(json!({
            "id": id,
            "object": "text_completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": finish}],
            "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": n,
                      "total_tokens": job.prompt_tokens + n}
        })))
    }
}

// ---- OpenAI /v1/chat/completions ----

async fn collect_chat_text(
    job: &Job,
    stop_seqs: Vec<String>,
    rx: mpsc::UnboundedReceiver<u32>,
) -> (usize, &'static str, Option<String>, String, String) {
    let mut text = String::new();
    let mut reasoning = String::new();
    let (n, finish, matched) = drive_openai_chat_stream_inner(
        &job.tok,
        job.split_reasoning,
        job.qwen4_thinking_open,
        job.is_inkling,
        job.inkling_thinking_open,
        job.max_new,
        stop_seqs,
        rx,
        None,
        &mut |delta| {
            match delta {
                OpenAiDelta::Content(s) => text.push_str(&s),
                OpenAiDelta::Reasoning(s) => reasoning.push_str(&s),
                OpenAiDelta::ToolCall { .. } => unreachable!("Qwen4/Inkling tools handled separately"),
            }
            true
        },
    )
    .await;
    (n, finish, matched, reasoning, text)
}

pub async fn collect_anthropic_text_message(
    tok: &tokenizer::Tokenizer,
    split_reasoning: bool,
    thinking_open: bool,
    max_new: usize,
    stop_seqs: Vec<String>,
    rx: mpsc::UnboundedReceiver<u32>,
) -> Value {
    let mut text = String::new();
    let mut reasoning = String::new();
    let (n, finish, matched) = drive_openai_chat_stream_inner(
        tok,
        split_reasoning,
        thinking_open,
        false,
        false,
        max_new,
        stop_seqs,
        rx,
        None,
        &mut |delta| {
            match delta {
                OpenAiDelta::Content(s) => text.push_str(&s),
                OpenAiDelta::Reasoning(s) => reasoning.push_str(&s),
                OpenAiDelta::ToolCall { .. } => unreachable!(),
            }
            true
        },
    )
    .await;
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    }
    if !text.is_empty() || blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": text}));
    }
    let (stop_reason, stop_seq_val) = match matched {
        Some(s) => ("stop_sequence", Value::String(s)),
        None if finish == "length" => ("max_tokens", Value::Null),
        None => ("end_turn", Value::Null),
    };
    json!({
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_seq_val,
        "output_tokens": n,
    })
}

async fn chat_completions(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    if ctx.decision_only {
        return Ok(err_resp(
            "this model is a decision-only model; use /v1/decisions or /v1/systemone",
            StatusCode::BAD_REQUEST,
        ));
    }
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let (msgs, images) = match parse_messages_mm(&v["messages"]) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    if !images.is_empty() && !ctx.supports_vision {
        return Ok(err_resp(
            "image inputs require a vision-capable model (no mmproj vision encoder loaded)",
            StatusCode::UNPROCESSABLE_ENTITY,
        ));
    }
    let stop_seqs = match parse_stop_sequences(v.get("stop"), true) {
        Ok(s) => s,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let req = GenReq {
        messages: msgs,
        system: None, // openai carries system inside messages
        max_new: crate::responses::resolve_max_new(&v, ctx.max_model_len as usize),
        sample: sample_of(&v),
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
        reasoning_effort: v.get("reasoning_effort").and_then(|s| s.as_str()).map(|s| s.to_string()),
    };
    if req.messages.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    let stream = req.stream;
    let include_usage = v
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let prepared = match prepare_prompt(
        &ctx.tok,
        ctx.dialect,
        ctx.is_qwen4,
        &ctx.extra_stops,
        ctx.default_effort.as_deref(),
        &req,
        images,
        Some(&v),
    ) {
        Ok(p) => p,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let (job, mut rx) = match enqueue_prepared(ctx, prepared, req.max_new, req.sample) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let id = format!("chatcmpl-{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, resp) = sse_channel(job.cancel.clone());
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_openai(j, rx, stop_seqs, &sx, &id2, &model2, include_usage).await;
        });
        Ok(resp)
    } else if job.is_qwen4 {
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let mut phase = ChatPhase::new(&job.tok, job.qwen4_thinking_open);
        let mut c_dec = Utf8Decoder::new();
        let mut matcher = StopMatcher::new(stop_seqs.clone());
        let mut ids: Vec<u32> = Vec::new();
        let mut matched_stop = false;
        while let Some(t) = rx.recv().await {
            ids.push(t);
            if matches!(phase.step(t), ChatAction::Content) && !matcher.is_empty() {
                if let Some(d) = c_dec.push_token(&job.tok, t) {
                    if matches!(matcher.push(&d), StopStep::Matched { .. }) {
                        matched_stop = true;
                        break;
                    }
                }
            }
        }
        guard.disarm();
        let mut parsed =
            crate::qwen4_chat::parse_qwen4_generated_ids(&job.tok, &ids, job.qwen4_thinking_open);
        if !stop_seqs.is_empty() {
            if let Some(c) = parsed.content.take() {
                if let Some((pos, _)) = find_earliest_stop(&c, &stop_seqs) {
                    matched_stop = true;
                    parsed.content = Some(c[..pos].to_string());
                } else {
                    parsed.content = Some(c);
                }
            }
        }
        let finish = if matched_stop { "stop" } else if ids.len() >= job.max_new { "length" } else { "stop" };
        let mut msg = json!({"role": "assistant", "content": parsed.content});
        if let Some(rc) = parsed.reasoning_content {
            if !rc.is_empty() {
                msg["reasoning_content"] = Value::String(rc);
            }
        }
        let fin = if !parsed.tool_calls.is_empty() {
            let tcs: Vec<Value> = parsed
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(idx, (name, args))| {
                    json!({
                        "id": format!("call_{}_{}", rand_id(), idx),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": Value::Object(args).to_string()
                        }
                    })
                })
                .collect();
            msg["tool_calls"] = Value::Array(tcs);
            "tool_calls"
        } else {
            finish
        };
        let cached = job.cached_tokens.load(Ordering::Acquire);
        Ok(full_json(json!({
            "id": id,
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
            "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": ids.len(),
                      "total_tokens": job.prompt_tokens + ids.len(),
                      "prompt_tokens_details": {"cached_tokens": cached}}
        })))
    } else if job.is_inkling || job.is_mistral {
        use crate::inkling_chat::{InklingPhase, InklingStep};
        use crate::mistral_chat::{MistralPhase, MistralStep};
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let mut ip = job.is_inkling.then(|| InklingPhase::new(&job.tok, job.inkling_thinking_open));
        let mut mp = job.is_mistral.then(|| MistralPhase::new(&job.tok, false));
        let mut c_dec = Utf8Decoder::new();
        let mut matcher = StopMatcher::new(stop_seqs.clone());
        let mut ids: Vec<u32> = Vec::new();
        let mut matched_stop = false;
        while let Some(t) = rx.recv().await {
            ids.push(t);
            let is_content = if let Some(ref mut ik) = ip {
                match ik.step(t) {
                    InklingStep::Done => break,
                    InklingStep::Content => true,
                    _ => false,
                }
            } else if let Some(ref mut mk) = mp {
                match mk.step(t) {
                    MistralStep::Done => break,
                    MistralStep::Content => true,
                    _ => false,
                }
            } else {
                false
            };
            if is_content && !matcher.is_empty() {
                if let Some(d) = c_dec.push_token(&job.tok, t) {
                    if matches!(matcher.push(&d), StopStep::Matched { .. }) {
                        matched_stop = true;
                        break;
                    }
                }
            }
        }
        guard.disarm();
        let mut parsed = if job.is_mistral {
            crate::mistral_chat::parse_mistral_generated_ids(&job.tok, &ids, false)
        } else {
            crate::inkling_chat::parse_inkling_generated_ids(&job.tok, &ids, job.inkling_thinking_open)
        };
        if !stop_seqs.is_empty() {
            if let Some(c) = parsed.content.take() {
                if let Some((pos, _)) = find_earliest_stop(&c, &stop_seqs) {
                    matched_stop = true;
                    parsed.content = Some(c[..pos].to_string());
                } else {
                    parsed.content = Some(c);
                }
            }
        }
        let finish = if matched_stop {
            "stop"
        } else if ids.len() >= job.max_new {
            "length"
        } else {
            "stop"
        };
        let mut msg = json!({"role": "assistant", "content": parsed.content});
        if let Some(rc) = parsed.reasoning_content {
            if !rc.is_empty() {
                msg["reasoning_content"] = Value::String(rc);
            }
        }
        let fin = if !parsed.tool_calls.is_empty() {
            let tcs: Vec<Value> = parsed
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(idx, (name, args))| {
                    json!({
                        "id": format!("call_{}_{}", rand_id(), idx),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": Value::Object(args).to_string()
                        }
                    })
                })
                .collect();
            msg["tool_calls"] = Value::Array(tcs);
            "tool_calls"
        } else {
            finish
        };
        let cached = job.cached_tokens.load(Ordering::Acquire);
        Ok(full_json(json!({
            "id": id,
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
            "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": ids.len(),
                      "total_tokens": job.prompt_tokens + ids.len(),
                      "prompt_tokens_details": {"cached_tokens": cached}}
        })))
    } else {
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let (n, finish, _, reasoning, text) = collect_chat_text(&job, stop_seqs, rx).await;
        guard.disarm();
        let mut msg = json!({"role": "assistant", "content": text});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(reasoning);
        }
        let cached = job.cached_tokens.load(Ordering::Acquire);
        Ok(full_json(json!({
            "id": id,
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": n,
                      "total_tokens": job.prompt_tokens + n,
                      "prompt_tokens_details": {"cached_tokens": cached}}
        })))
    }
}

/// openai SSE: role chunk, reasoning/content/tool_calls deltas (qwen4 thinking
/// stays out of `content`), finish chunk, optional usage chunk, [DONE]
async fn sse_openai(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    stop_seqs: Vec<String>,
    sx: &SseSender,
    id: &str,
    model: &str,
    include_usage: bool,
) {
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": unix_now(),
               "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    if !sx.send_now(format!("data: {}\n\n", chunk(json!({"role": "assistant"}), None))).await {
        return;
    }
    let sx_emit = sx.clone();
    let (n, finish, _) = drive_openai_chat_stream_inner(
        &job.tok,
        job.split_reasoning,
        job.qwen4_thinking_open,
        job.is_inkling,
        job.inkling_thinking_open,
        job.max_new,
        stop_seqs,
        rx,
        Some(sx),
        &mut |d| {
            let delta = match d {
                OpenAiDelta::Reasoning(s) => json!({"reasoning_content": s}),
                OpenAiDelta::Content(s) => json!({"content": s}),
                OpenAiDelta::ToolCall { index, name, arguments } => json!({
                    "tool_calls": [{
                        "index": index,
                        "id": format!("call_{}_{}", rand_id(), index),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                        }
                    }]
                }),
            };
            sx_emit.queue(format!("data: {}\n\n", chunk(delta, None)))
        },
    )
    .await;
    if sx.tx.is_closed() {
        return;
    }
    let _ = sx.send_now(format!("data: {}\n\n", chunk(json!({}), Some(finish)))).await;
    if include_usage {
        let cached = job.cached_tokens.load(Ordering::Acquire);
        let usage = json!({"id": id, "object": "chat.completion.chunk", "created": unix_now(),
                           "model": model, "choices": [],
                           "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": n,
                                     "total_tokens": job.prompt_tokens + n,
                                     "prompt_tokens_details": {"cached_tokens": cached}}});
        let _ = sx.send_now(format!("data: {usage}\n\n")).await;
    }
    let _ = sx.send_now("data: [DONE]\n\n".to_string()).await;
}

// ---- OpenAI Responses API (/v1/responses) ----

fn response_base(id: &str, model: &str, status: &str, output: Value) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": unix_now(),
        "model": model,
        "status": status,
        "output": output,
    })
}

fn stamp_output_ids(output: &mut [Value]) {
    for item in output {
        let prefix = match item.get("type").and_then(|t| t.as_str()) {
            Some("reasoning") => "rs",
            Some("message") => "msg",
            Some("function_call") => "fc",
            _ => "item",
        };
        item["id"] = json!(format!("{}_{}", prefix, rand_id()));
    }
}

async fn responses_openai(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    if ctx.decision_only {
        return Ok(err_resp(
            "this model is a decision-only model; use /v1/decisions or /v1/systemone",
            StatusCode::BAD_REQUEST,
        ));
    }
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    if let Some(pid) = v.get("previous_response_id").and_then(|x| x.as_str()) {
        if !pid.is_empty() {
            return Ok(err_resp(
                "previous_response_id is not supported: this server is stateless (store=false); resend the full input array",
                StatusCode::BAD_REQUEST,
            ));
        }
    }
    let (messages_val, tools_val) = match crate::responses::responses_input_to_chat(&v) {
        Ok(x) => x,
        Err(m) => return Ok(err_resp(&m, StatusCode::BAD_REQUEST)),
    };
    let (msgs, images) = match parse_messages_mm(&messages_val) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    if !images.is_empty() && !ctx.supports_vision {
        return Ok(err_resp(
            "image inputs require a vision-capable model (no mmproj vision encoder loaded)",
            StatusCode::UNPROCESSABLE_ENTITY,
        ));
    }
    let effort = v
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str())
        .map(|s| s.to_string())
        .or_else(|| v.get("reasoning_effort").and_then(|s| s.as_str()).map(|s| s.to_string()));
    let max_new = crate::responses::resolve_max_new(&v, ctx.max_model_len as usize);
    let stream = v.get("stream").and_then(|b| b.as_bool()).unwrap_or(false);
    let synthetic = json!({
        "messages": messages_val,
        "tools": tools_val,
        "reasoning_effort": effort,
    });
    let req = GenReq {
        messages: msgs,
        system: None, // instructions ride inside messages
        max_new,
        sample: sample_of(&v),
        stream,
        reasoning_effort: effort,
    };
    let prepared = match prepare_prompt(
        &ctx.tok,
        ctx.dialect,
        ctx.is_qwen4,
        &ctx.extra_stops,
        ctx.default_effort.as_deref(),
        &req,
        images,
        Some(&synthetic),
    ) {
        Ok(p) => p,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let (job, mut rx) = match enqueue_prepared(ctx, prepared, req.max_new, req.sample) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let id = format!("resp_{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, resp) = sse_channel(job.cancel.clone());
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_responses(j, rx, &sx, &id2, &model2).await;
        });
        Ok(resp)
    } else {
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let (n, finish, mut output) = if job.is_qwen4 || job.is_inkling || job.is_mistral {
            let mut ids: Vec<u32> = Vec::new();
            while let Some(t) = rx.recv().await {
                ids.push(t);
            }
            let finish = if ids.len() >= job.max_new { "length" } else { "stop" };
            let parsed = if job.is_qwen4 {
                let p = crate::qwen4_chat::parse_qwen4_generated_ids(&job.tok, &ids, job.qwen4_thinking_open);
                crate::inkling_chat::ParsedAssistantResponse {
                    reasoning_content: p.reasoning_content,
                    content: p.content,
                    tool_calls: p.tool_calls,
                }
            } else if job.is_mistral {
                crate::mistral_chat::parse_mistral_generated_ids(&job.tok, &ids, false)
            } else {
                crate::inkling_chat::parse_inkling_generated_ids(&job.tok, &ids, job.inkling_thinking_open)
            };
            let calls: Vec<(usize, String, Value)> = parsed
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, (n, a))| (i, n, Value::Object(a)))
                .collect();
            let (reasoning, content) = (parsed.reasoning_content, parsed.content);
            (ids.len(), finish, crate::responses::build_output_items(reasoning.as_deref(), content.as_deref(), &calls))
        } else {
            let (n, finish, _, reasoning, text) = collect_chat_text(&job, Vec::new(), rx).await;
            (n, finish, crate::responses::build_output_items(Some(&reasoning), Some(&text), &[]))
        };
        guard.disarm();
        stamp_output_ids(&mut output);
        let incomplete = finish == "length";
        let cached = job.cached_tokens.load(Ordering::Acquire);
        Ok(full_json(json!({
            "id": id,
            "object": "response",
            "created_at": unix_now(),
            "model": model,
            "status": if incomplete { "incomplete" } else { "completed" },
            "output": output,
            "usage": {
                "input_tokens": job.prompt_tokens,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": n,
                "total_tokens": job.prompt_tokens + n,
                "output_tokens_details": {},
            },
            "incomplete_details": if incomplete { json!({"reason": "max_output_tokens"}) } else { Value::Null },
            "error": Value::Null,
        })))
    }
}

/// Responses SSE: response.created, per-item added/delta/done events,
/// then response.completed (or response.incomplete) carrying the full
/// response object with usage.
fn resp_send(sx: &SseSender, ty: &str, mut payload: Value) -> bool {
    payload["type"] = json!(ty);
    sx.queue(format!("event: {ty}\ndata: {payload}\n\n"))
}

fn resp_close_item(
    sx: &SseSender,
    out_idx: &mut usize,
    open_item: &mut Option<Value>,
    reasoning_text: &mut String,
    content_text: &mut String,
    done_items: &mut Vec<Value>,
) {
    let Some(mut item) = open_item.take() else { return };
    let ty = item.get("type").and_then(|t| t.as_str()).unwrap_or("").to_string();
    let item_id = item.get("id").and_then(|i| i.as_str()).unwrap_or("").to_string();
    let oi = *out_idx;
    match ty.as_str() {
        "reasoning" => {
            let text = std::mem::take(reasoning_text);
            let _ = resp_send(
                sx,
                "response.reasoning_text.done",
                json!({"item_id": item_id, "output_index": oi, "text": text}),
            );
            item["content"] = json!([{"type": "reasoning_text", "text": text}]);
        }
        "message" => {
            let text = std::mem::take(content_text);
            let _ = resp_send(
                sx,
                "response.output_text.done",
                json!({"item_id": item_id, "output_index": oi, "content_index": 0, "text": text}),
            );
            let _ = resp_send(
                sx,
                "response.content_part.done",
                json!({"item_id": item_id, "output_index": oi, "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []}}),
            );
            item["content"] = json!([{"type": "output_text", "text": text, "annotations": []}]);
            item["status"] = json!("completed");
        }
        _ => {}
    }
    let _ = resp_send(sx, "response.output_item.done", json!({"output_index": oi, "item": item}));
    done_items.push(item);
    *out_idx += 1;
}

async fn sse_responses(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    sx: &SseSender,
    id: &str,
    model: &str,
) {
    if !(resp_send(
        sx,
        "response.created",
        json!({"response": response_base(id, model, "in_progress", json!([]))}),
    ) && sx.flush().await)
    {
        return;
    }

    let mut reasoning_text = String::new();
    let mut content_text = String::new();
    let mut out_idx = 0usize;
    let mut open_item: Option<Value> = None;
    let mut done_items: Vec<Value> = Vec::new();
    let sx_emit = sx.clone();

    let (n, finish, _) = drive_openai_chat_stream_inner(
        &job.tok,
        job.split_reasoning,
        job.qwen4_thinking_open,
        job.is_inkling,
        job.inkling_thinking_open,
        job.max_new,
        Vec::new(),
        rx,
        Some(sx),
        &mut |d| match d {
            OpenAiDelta::Reasoning(t) => {
                if open_item.as_ref().and_then(|i| i.get("type")).and_then(|x| x.as_str()) != Some("reasoning") {
                    resp_close_item(&sx_emit, &mut out_idx, &mut open_item, &mut reasoning_text, &mut content_text, &mut done_items);
                    let item_id = format!("rs_{}", rand_id());
                    let _ = resp_send(&sx_emit, "response.output_item.added", json!({
                        "output_index": out_idx,
                        "item": {"type": "reasoning", "id": item_id, "summary": []},
                    }));
                    open_item = Some(json!({"type": "reasoning", "id": item_id, "summary": []}));
                }
                reasoning_text.push_str(&t);
                resp_send(
                    &sx_emit,
                    "response.reasoning_text.delta",
                    json!({"item_id": open_item.as_ref().unwrap().get("id"), "output_index": out_idx, "delta": t}),
                )
            }
            OpenAiDelta::Content(t) => {
                if open_item.as_ref().and_then(|i| i.get("type")).and_then(|x| x.as_str()) != Some("message") {
                    resp_close_item(&sx_emit, &mut out_idx, &mut open_item, &mut reasoning_text, &mut content_text, &mut done_items);
                    let item_id = format!("msg_{}", rand_id());
                    let _ = resp_send(&sx_emit, "response.output_item.added", json!({
                        "output_index": out_idx,
                        "item": {"type": "message", "id": item_id, "role": "assistant", "status": "in_progress", "content": []},
                    }));
                    let _ = resp_send(&sx_emit, "response.content_part.added", json!({
                        "item_id": item_id, "output_index": out_idx, "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    }));
                    open_item = Some(json!({"type": "message", "id": item_id, "role": "assistant", "status": "in_progress", "content": []}));
                }
                content_text.push_str(&t);
                resp_send(
                    &sx_emit,
                    "response.output_text.delta",
                    json!({"item_id": open_item.as_ref().unwrap().get("id"), "output_index": out_idx, "content_index": 0, "delta": t}),
                )
            }
            OpenAiDelta::ToolCall { index: _, name, arguments } => {
                resp_close_item(&sx_emit, &mut out_idx, &mut open_item, &mut reasoning_text, &mut content_text, &mut done_items);
                let item_id = format!("fc_{}", rand_id());
                let call_id = format!("call_{}_{}", rand_id(), done_items.len());
                let _ = resp_send(&sx_emit, "response.output_item.added", json!({
                    "output_index": out_idx,
                    "item": {"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": ""},
                }));
                let _ = resp_send(&sx_emit, "response.function_call_arguments.delta", json!({
                    "item_id": item_id, "output_index": out_idx, "delta": arguments,
                }));
                let _ = resp_send(&sx_emit, "response.function_call_arguments.done", json!({
                    "item_id": item_id, "output_index": out_idx, "arguments": arguments,
                }));
                let ok = resp_send(&sx_emit, "response.output_item.done", json!({
                    "output_index": out_idx,
                    "item": {"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": arguments, "status": "completed"},
                }));
                done_items.push(json!({"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": arguments, "status": "completed"}));
                out_idx += 1;
                ok
            }
        },
    )
    .await;
    if sx.tx.is_closed() {
        return;
    }
    resp_close_item(sx, &mut out_idx, &mut open_item, &mut reasoning_text, &mut content_text, &mut done_items);

    let output = Value::Array(std::mem::take(&mut done_items));
    let cached = job.cached_tokens.load(Ordering::Acquire);
    let incomplete = finish == "length";
    let mut resp = json!({
        "id": id,
        "object": "response",
        "created_at": unix_now(),
        "model": model,
        "status": if incomplete { "incomplete" } else { "completed" },
        "output": output,
        "usage": {
            "input_tokens": job.prompt_tokens,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": n,
            "total_tokens": job.prompt_tokens + n,
            "output_tokens_details": {},
        },
    });
    if incomplete {
        resp["incomplete_details"] = json!({"reason": "max_output_tokens"});
    }
    let terminal = if incomplete { "response.incomplete" } else { "response.completed" };
    let _ = resp_send(sx, terminal, json!({"response": resp}));
    let _ = sx.flush().await;
}

// ---- Anthropic /v1/messages & /v1/messages/count_tokens ----

async fn messages_count_tokens(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let system = match parse_anthropic_system(v.get("system")) {
        Ok(s) => s,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let (msgs, images) = match parse_messages_mm(&v["messages"]) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    if msgs.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    if !images.is_empty() {
        return Ok(err_resp(
            "image token counting is not supported on /v1/messages/count_tokens",
            StatusCode::UNPROCESSABLE_ENTITY,
        ));
    }
    let req = GenReq {
        messages: msgs,
        system,
        max_new: 0,
        sample: None,
        stream: false,
        reasoning_effort: v.get("reasoning_effort").and_then(|s| s.as_str()).map(|s| s.to_string()),
    };
    let prepared = match prepare_prompt(
        &ctx.tok,
        ctx.dialect,
        ctx.is_qwen4,
        &ctx.extra_stops,
        ctx.default_effort.as_deref(),
        &req,
        Vec::new(),
        Some(&v),
    ) {
        Ok(p) => p,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    Ok(full_json(json!({"input_tokens": prepared.ids.len()})))
}

async fn messages(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    if ctx.decision_only {
        return Ok(err_resp(
            "this model is a decision-only model; use /v1/decisions or /v1/systemone",
            StatusCode::BAD_REQUEST,
        ));
    }
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let max_new = match v.get("max_tokens").and_then(|m| m.as_u64()) {
        Some(m) => clamp_max_tokens(m, ctx.max_model_len),
        None => return Ok(err_resp("max_tokens required", StatusCode::BAD_REQUEST)),
    };
    let system = match parse_anthropic_system(v.get("system")) {
        Ok(s) => s,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let stop_seqs = match parse_stop_sequences(v.get("stop_sequences"), false) {
        Ok(s) => s,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let (msgs, images) = match parse_messages_mm(&v["messages"]) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    if !images.is_empty() && !ctx.supports_vision {
        return Ok(err_resp(
            "image inputs require a vision-capable model (no mmproj vision encoder loaded)",
            StatusCode::UNPROCESSABLE_ENTITY,
        ));
    }
    let req = GenReq {
        messages: msgs,
        system,
        max_new,
        sample: sample_of(&v),
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
        reasoning_effort: v.get("reasoning_effort").and_then(|s| s.as_str()).map(|s| s.to_string()),
    };
    if req.messages.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    let stream = req.stream;
    let prepared = match prepare_prompt(
        &ctx.tok,
        ctx.dialect,
        ctx.is_qwen4,
        &ctx.extra_stops,
        ctx.default_effort.as_deref(),
        &req,
        images,
        Some(&v),
    ) {
        Ok(p) => p,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let (job, mut rx) = match enqueue_prepared(ctx, prepared, req.max_new, req.sample) {
        Ok(x) => x,
        Err((st, msg)) => return Ok(err_resp(&msg, st)),
    };
    let id = format!("msg_{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, resp) = sse_channel(job.cancel.clone());
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_anthropic(j, rx, stop_seqs, &sx, &id2, &model2).await;
        });
        Ok(resp)
    } else if job.is_qwen4 || job.is_inkling || job.is_mistral {
        use crate::inkling_chat::{InklingPhase, InklingStep};
        use crate::mistral_chat::{MistralPhase, MistralStep};
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let mut phase = job.is_qwen4.then(|| ChatPhase::new(&job.tok, job.qwen4_thinking_open));
        let mut ip = job.is_inkling.then(|| InklingPhase::new(&job.tok, job.inkling_thinking_open));
        let mut mp = job.is_mistral.then(|| MistralPhase::new(&job.tok, false));
        let mut c_dec = Utf8Decoder::new();
        let mut matcher = StopMatcher::new(stop_seqs.clone());
        let mut ids: Vec<u32> = Vec::new();
        let mut matched_seq: Option<String> = None;
        while let Some(t) = rx.recv().await {
            ids.push(t);
            let in_content = if let Some(ref mut p) = phase {
                matches!(p.step(t), ChatAction::Content)
            } else if let Some(ref mut ik) = ip {
                match ik.step(t) {
                    InklingStep::Done => break,
                    InklingStep::Content => true,
                    _ => false,
                }
            } else if let Some(ref mut mk) = mp {
                match mk.step(t) {
                    MistralStep::Done => break,
                    MistralStep::Content => true,
                    _ => false,
                }
            } else {
                false
            };
            if in_content && !matcher.is_empty() {
                if let Some(d) = c_dec.push_token(&job.tok, t) {
                    if let StopStep::Matched { stop, .. } = matcher.push(&d) {
                        matched_seq = Some(stop);
                        break;
                    }
                }
            }
        }
        guard.disarm();
        let (mut reasoning_content, mut content, tool_calls) = if job.is_qwen4 {
            let p = crate::qwen4_chat::parse_qwen4_generated_ids(&job.tok, &ids, job.qwen4_thinking_open);
            (p.reasoning_content, p.content, p.tool_calls)
        } else if job.is_mistral {
            let p = crate::mistral_chat::parse_mistral_generated_ids(&job.tok, &ids, false);
            (p.reasoning_content, p.content, p.tool_calls)
        } else {
            let p = crate::inkling_chat::parse_inkling_generated_ids(&job.tok, &ids, job.inkling_thinking_open);
            (p.reasoning_content, p.content, p.tool_calls)
        };
        if !stop_seqs.is_empty() {
            if let Some(c) = content.take() {
                if let Some((pos, stop)) = find_earliest_stop(&c, &stop_seqs) {
                    matched_seq = Some(stop.to_string());
                    content = Some(c[..pos].to_string());
                } else {
                    content = Some(c);
                }
            }
        }
        let mut blocks: Vec<Value> = Vec::new();
        if let Some(rc) = reasoning_content.take() {
            if !rc.is_empty() {
                blocks.push(json!({"type": "thinking", "thinking": rc, "signature": ""}));
            }
        }
        if let Some(txt) = content {
            if !txt.is_empty() || (blocks.is_empty() && tool_calls.is_empty()) {
                blocks.push(json!({"type": "text", "text": txt}));
            }
        } else if blocks.is_empty() && tool_calls.is_empty() {
            blocks.push(json!({"type": "text", "text": ""}));
        }
        let has_tools = !tool_calls.is_empty();
        for (idx, (name, args)) in tool_calls.into_iter().enumerate() {
            blocks.push(json!({
                "type": "tool_use",
                "id": format!("toolu_{}_{}", rand_id(), idx),
                "name": name,
                "input": Value::Object(args),
            }));
        }
        let (stop_reason, stop_seq_val) = if let Some(s) = matched_seq {
            ("stop_sequence", Value::String(s))
        } else if has_tools {
            ("tool_use", Value::Null)
        } else if ids.len() >= job.max_new {
            ("max_tokens", Value::Null)
        } else {
            ("end_turn", Value::Null)
        };
        Ok(full_json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq_val,
            "usage": {"input_tokens": job.prompt_tokens, "output_tokens": ids.len()}
        })))
    } else {
        let mut guard = CancelOnDrop::new(job.cancel.clone());
        let parsed = collect_anthropic_text_message(
            &job.tok,
            job.split_reasoning,
            job.qwen4_thinking_open,
            job.max_new,
            stop_seqs,
            rx,
        )
        .await;
        guard.disarm();
        let n = parsed["output_tokens"].as_u64().unwrap_or(0);
        Ok(full_json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": parsed["content"],
            "stop_reason": parsed["stop_reason"],
            "stop_sequence": parsed["stop_sequence"],
            "usage": {"input_tokens": job.prompt_tokens, "output_tokens": n}
        })))
    }
}

/// anthropic SSE: message_start, content_block (thinking / text / tool_use), deltas, stop, message_delta
async fn sse_anthropic(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    stop_seqs: Vec<String>,
    sx: &SseSender,
    id: &str,
    model: &str,
) {
    let fmt_ev = |event: &str, data: Value| format!("event: {event}\ndata: {data}\n\n");
    if !sx
        .send_now(fmt_ev(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": job.prompt_tokens, "output_tokens": 0}}}),
        ))
        .await
    {
        return;
    }

    if job.split_reasoning || job.is_inkling || job.is_mistral || job.is_glimmer_recipient {
        // Track current open Anthropic block: 0 = none, 1 = thinking, 2 = text
        let mut cur_kind: u8 = 0;
        let mut next_idx: usize = 0;
        let sx_emit = sx.clone();
        let (n, finish, matched_seq) = drive_openai_chat_stream_inner(
            &job.tok,
            job.split_reasoning,
            job.qwen4_thinking_open,
            job.is_inkling,
            job.inkling_thinking_open,
            job.max_new,
            stop_seqs.clone(),
            rx,
            Some(sx),
            &mut |d| match d {
                OpenAiDelta::Reasoning(s) => {
                    if s.is_empty() {
                        return true;
                    }
                    if cur_kind != 1 {
                        if cur_kind != 0 {
                            let _ = sx_emit.queue(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": next_idx - 1})));
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        cur_kind = 1;
                        let _ = sx_emit.queue(fmt_ev(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": idx,
                                   "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                        ));
                    }
                    sx_emit.queue(fmt_ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": next_idx - 1,
                               "delta": {"type": "thinking_delta", "thinking": s}}),
                    ))
                }
                OpenAiDelta::Content(s) => {
                    if s.is_empty() {
                        return true;
                    }
                    if cur_kind != 2 {
                        if cur_kind != 0 {
                            let _ = sx_emit.queue(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": next_idx - 1})));
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        cur_kind = 2;
                        let _ = sx_emit.queue(fmt_ev(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": idx,
                                   "content_block": {"type": "text", "text": ""}}),
                        ));
                    }
                    sx_emit.queue(fmt_ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": next_idx - 1,
                               "delta": {"type": "text_delta", "text": s}}),
                    ))
                }
                OpenAiDelta::ToolCall { index, name, arguments } => {
                    if cur_kind != 0 {
                        let _ = sx_emit.queue(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": next_idx - 1})));
                        cur_kind = 0;
                    }
                    let idx = next_idx;
                    next_idx += 1;
                    let tool_id = format!("toolu_{}_{}", rand_id(), index);
                    let _ = sx_emit.queue(fmt_ev(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": idx,
                               "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}}}),
                    ));
                    let _ = sx_emit.queue(fmt_ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": idx,
                               "delta": {"type": "input_json_delta", "partial_json": arguments}}),
                    ));
                    sx_emit.queue(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": idx})))
                }
            },
        )
        .await;
        if sx.tx.is_closed() {
            return;
        }
        if cur_kind != 0 {
            let _ = sx.send_now(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": next_idx - 1}))).await;
        } else if next_idx == 0 {
            let _ = sx.send_now(fmt_ev(
                "content_block_start",
                json!({"type": "content_block_start", "index": 0,
                       "content_block": {"type": "text", "text": ""}}),
            )).await;
            let _ = sx.send_now(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": 0}))).await;
        }
        let (stop_reason, stop_seq_val) = if finish == "tool_calls" {
            ("tool_use", Value::Null)
        } else if let Some(s) = matched_seq {
            ("stop_sequence", Value::String(s))
        } else if finish == "length" {
            ("max_tokens", Value::Null)
        } else {
            ("end_turn", Value::Null)
        };
        let _ = sx
            .send_now(fmt_ev(
                "message_delta",
                json!({"type": "message_delta",
                       "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_val},
                       "usage": {"output_tokens": n}}),
            ))
            .await;
        let _ = sx.send_now(fmt_ev("message_stop", json!({"type": "message_stop"}))).await;
        return;
    }

    if !sx
        .send_now(fmt_ev(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "text", "text": ""}}),
        ))
        .await
    {
        return;
    }
    let sx_emit = sx.clone();
    let (n, matched) = drive_text_stream_inner(&job.tok, stop_seqs, rx, Some(sx), &mut |d| {
        sx_emit.queue(fmt_ev(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": d}}),
        ))
    })
    .await;
    if sx.tx.is_closed() {
        return;
    }
    let _ = sx
        .send_now(fmt_ev("content_block_stop", json!({"type": "content_block_stop", "index": 0})))
        .await;
    let (stop_reason, stop_seq_val) = match matched {
        Some(s) => ("stop_sequence", Value::String(s)),
        None if n >= job.max_new => ("max_tokens", Value::Null),
        None => ("end_turn", Value::Null),
    };
    let _ = sx
        .send_now(fmt_ev(
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_val},
                   "usage": {"output_tokens": n}}),
        ))
        .await;
    let _ = sx.send_now(fmt_ev("message_stop", json!({"type": "message_stop"}))).await;
}

// ---- Decision endpoints: OpenAI `/v1/decisions` & TypeSafe Jev `/v1/systemone` ----

fn decision_err_resp(e: DecisionErr) -> Response<Body> {
    Response::builder()
        .status(e.status)
        .header("content-type", "application/json")
        .body(full_body(Bytes::from(e.body.to_string())))
        .unwrap()
}

async fn decisions_openai(
    ctx: Arc<SrvCtx>,
    danger_zone_images: bool,
    body: &[u8],
) -> anyhow::Result<Response<Body>> {
    let parsed = match parse_openai_decision_gated(body, danger_zone_images) {
        Ok(p) => p,
        Err(e) => return Ok(decision_err_resp(e)),
    };
    let engine = ctx.engine.clone();
    let res = tokio::task::spawn_blocking(move || {
        evaluate_decisions(&engine, &parsed.input, &parsed.questions, false).map(|m| (parsed, m))
    })
    .await?;
    match res {
        Ok((parsed, m)) => {
            let resp_model = parsed.requested_model.as_deref().unwrap_or(&m.model_name);
            let payload = format_openai_response(
                resp_model,
                &parsed.questions,
                &m.answers,
                m.input_tokens,
                m.cached_tokens,
            );
            Ok(Response::builder()
                .header("content-type", "application/json")
                .header("x-openjev-model", &m.model_name)
                .header("x-openjev-cached-tokens", m.cached_tokens.to_string())
                .header("server-timing", format!("inference;dur={:.1}", m.inference_ms))
                .body(full_body(Bytes::from(payload.to_string())))
                .unwrap())
        }
        Err(e) => Ok(decision_err_resp(e)),
    }
}

async fn decisions_systemone(
    ctx: Arc<SrvCtx>,
    content_type: &str,
    danger_zone_images: bool,
    body: &[u8],
) -> anyhow::Result<Response<Body>> {
    let t_req = std::time::Instant::now();
    let parsed = match parse_systemone_request(content_type, danger_zone_images, body) {
        Ok(p) => p,
        Err(e) => return Ok(decision_err_resp(e)),
    };
    let engine = ctx.engine.clone();
    let res = tokio::task::spawn_blocking(move || {
        evaluate_decisions(&engine, &parsed.input, &parsed.questions, true).map(|m| (parsed, m))
    })
    .await?;
    let total_ms = t_req.elapsed().as_secs_f64() * 1e3;
    match res {
        Ok((parsed, m)) => {
            let payload = format_systemone_response(
                &m.model_name,
                &parsed.questions,
                &m.answers,
                m.input_tokens,
                parsed.questions.len(),
            );
            Ok(Response::builder()
                .header("content-type", "application/json")
                .header("x-typesafe-request-id", format!("req_{}", rand_id()))
                .header("x-openjev-model", &m.model_name)
                .header("x-openjev-cached-tokens", m.cached_tokens.to_string())
                .header("x-openjev-processing-ms", format!("{total_ms:.1}"))
                .header(
                    "server-timing",
                    format!("inference;dur={:.1}, total;dur={total_ms:.1}", m.inference_ms),
                )
                .body(full_body(Bytes::from(payload.to_string())))
                .unwrap())
        }
        Err(e) => Ok(decision_err_resp(e)),
    }
}

#[cfg(test)]
mod access_log_tests {
    use super::{
        access_line, agent_header_from, automatic_shadow_source, caller_name, check_prompt_len,
        health_body, unhealthy_health_body, UNHEALTHY_MSG,
    };

    #[test]
    fn names_the_caller_by_the_configured_header_then_user_agent() {
        assert_eq!(caller_name(Some("summarizer"), Some("node")), "summarizer");
        assert_eq!(caller_name(None, Some("curl/8.7")), "curl/8.7");
        assert_eq!(caller_name(None, None), "-");
        assert_eq!(access_line(1_700, "/v1/chat/completions", "chat-a"), "lunatic: request 1700 /v1/chat/completions agent=chat-a");
    }

    #[test]
    fn a_caller_name_cannot_break_the_line() {
        assert_eq!(caller_name(Some("a b\nlunatic: request 9 /y agent=z"), None), "a_b_lunatic:_request_9_/y_agent=z");
        assert_eq!(caller_name(Some("agent\x1b[31mred"), None), "agent_[31mred");
        assert_eq!(caller_name(Some(&"x".repeat(200)), None).len(), 128);
    }

    #[test]
    fn the_caller_header_is_opt_in() {
        assert_eq!(agent_header_from(None), None);
        assert_eq!(agent_header_from(Some(" ".into())), None);
        assert_eq!(agent_header_from(Some("X-Agent".into())), Some("x-agent".into()));
    }

    #[test]
    fn automatic_shadow_views_require_multiline_user_text() {
        let short = vec![("user".into(), "line 1\nline 2".into())];
        assert!(automatic_shadow_source(&short).is_none());
        let oneline = vec![("user".into(), "a".repeat(120))];
        assert!(automatic_shadow_source(&oneline).is_none());
        let multiline = vec![("user".into(), format!("first line\n{}", "x".repeat(100)))];
        assert_eq!(automatic_shadow_source(&multiline), Some(multiline[0].1.as_str()));
        let mut with_reply = multiline;
        with_reply.push(("assistant".into(), "reply\n".repeat(40)));
        assert_eq!(automatic_shadow_source(&with_reply), Some(with_reply[0].1.as_str()));
    }

    #[test]
    fn health_carries_the_start_time_so_a_restart_is_visible() {
        let h = health_body("m", false, 1_797_350_000_123);
        assert_eq!(h["status"], "ok");
        assert_eq!(h["started_ms"], 1_797_350_000_123u64);
        let bad = unhealthy_health_body("m", false, 1_797_350_000_123);
        assert_eq!(bad["status"], "unhealthy");
        assert_eq!(bad["error"], UNHEALTHY_MSG);
    }

    #[test]
    fn prompt_length_guard_rejects_only_over_context() {
        assert!(check_prompt_len(0, 2048).is_ok());
        assert!(check_prompt_len(2048, 2048).is_ok());
        let (st, msg) = check_prompt_len(2049, 2048).unwrap_err();
        assert_eq!(st, hyper::StatusCode::BAD_REQUEST);
        assert!(msg.contains("exceeds context window 2048"), "{msg}");
    }
}

#[cfg(test)]
mod shadow_view_tests {
    use super::build_shadow_views;
    use std::sync::Mutex;

    /// Serializes the `LUNATIC_SUFFIX` env mutations below; other tests in this binary do not read it.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_suffix<T>(val: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("LUNATIC_SUFFIX").ok();
        match val {
            // SAFETY: guarded by `ENV_LOCK`; `build_shadow_views` reads the variable synchronously.
            Some(v) => unsafe { std::env::set_var("LUNATIC_SUFFIX", v) },
            None => unsafe { std::env::remove_var("LUNATIC_SUFFIX") },
        }
        let out = f();
        match prev {
            Some(v) => unsafe { std::env::set_var("LUNATIC_SUFFIX", v) },
            None => unsafe { std::env::remove_var("LUNATIC_SUFFIX") },
        }
        out
    }

    /// Real byte-level `Tokenizer` (all 256 bytes + Qwen4 specials) built via `from_hf_dir`.
    fn byte_tokenizer() -> tokenizer::Tokenizer {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        let mut extra_idx = 0u32;
        for b in 0u8..=255u8 {
            let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                b as u32
            } else {
                let c = 256 + extra_idx;
                extra_idx += 1;
                c
            };
            vocab.insert(char::from_u32(cpt).unwrap().to_string(), serde_json::json!(b as u32));
        }
        let added: Vec<serde_json::Value> = [
            (256u32, "<|im_start|>"),
            (257, "<|im_end|>"),
            (258, "<|endoftext|>"),
            (259, "<think>"),
            (260, "</think>"),
        ]
        .iter()
        .map(|(id, content)| serde_json::json!({"id": id, "content": content, "special": true}))
        .collect();
        let tok_json = serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": added
        });
        std::fs::write(dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::json!({"model_type": "qwen4"}).to_string()).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({"eos_token": "<|im_end|>"}).to_string(),
        )
        .unwrap();
        tokenizer::Tokenizer::from_hf_dir(dir.path()).unwrap()
    }

    #[test]
    fn lunatic_suffix_zero_suppresses_automatic_shadow_views_but_keeps_explicit_prediction() {
        let tok = byte_tokenizer();
        let prompt = format!(
            "def f(x):\n    return x + 1\nfor i in range(4):\n    print(f(i))\n{}",
            "# padding line so the message clears the 96-byte floor\n".repeat(3)
        );
        let msgs = vec![("user".to_string(), prompt)];
        let pred = "def f(x):\n    return x + 2\n";

        // `LUNATIC_SUFFIX=0`: no prompt-derived (lookup) views at all.
        let (pred_none, off) = with_suffix(Some("0"), || build_shadow_views(&tok, &msgs, None));
        assert!(pred_none.is_none());
        assert!(off.is_empty(), "LUNATIC_SUFFIX=0 must not derive shadow views from the prompt, got {}", off.len());

        // Explicit OpenAI `prediction` is opt-in, so its own escaped view survives the gate.
        let (pred_tokens, off_pred) = with_suffix(Some("0"), || build_shadow_views(&tok, &msgs, Some(pred)));
        assert!(pred_tokens.is_some_and(|t| !t.is_empty()), "explicit prediction tokens must still be drafted");
        assert_eq!(off_pred.len(), 1, "only the explicit-prediction escaped view should remain under LUNATIC_SUFFIX=0");

        // Default: the multiline prompt contributes the JSON-escaped + unified-diff pair again.
        let (_, on) = with_suffix(None, || build_shadow_views(&tok, &msgs, None));
        assert_eq!(on.len(), 2, "default build derives 2 automatic views from a multiline prompt");
    }
}
