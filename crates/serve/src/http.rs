//! hyper wiring: routing, the two dialects, SSE bodies.

use crate::{run_generation, Engine, GenReq, SharedEngine};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

type Body = http_body_util::combinators::BoxBody<Bytes, std::io::Error>;

fn full_body(b: Bytes) -> Body {
    Full::new(b).map_err(|e| match e {}).boxed()
}

fn full_json(v: Value) -> Response<Body> {
    Response::builder()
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

/// pre-rendered SSE lines -> streaming response body
struct SseStream {
    rx: mpsc::UnboundedReceiver<String>,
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

fn sse_resp(rx: mpsc::UnboundedReceiver<String>) -> Response<Body> {
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(StreamBody::new(SseStream { rx }).boxed())
        .unwrap()
}

pub async fn serve(engine: SharedEngine, port: u16) -> anyhow::Result<()> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("lunatic-local serve: http://{addr} (/v1/chat/completions, /v1/messages)");
    loop {
        let (stream, _) = listener.accept().await?;
        let engine = engine.clone();
        let io = TokioIo::new(stream);
        tokio::spawn(async move {
            let svc = service_fn(move |req| {
                let engine = engine.clone();
                async move { handle(engine, req).await }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, svc)
                .await;
        });
    }
}

async fn handle(engine: SharedEngine, req: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let body = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => Bytes::new(),
    };
    let res = match (method.as_str(), path.as_str()) {
        ("GET", "/health") => Ok(full_json(json!({"status":"ok"}))),
        ("POST", "/v1/chat/completions") => chat_completions(engine, &body).await,
        ("POST", "/v1/messages") => messages(engine, &body).await,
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

/// messages: [{role, content}] — content: string or blocks [{type:"text"...}]
fn parse_messages(v: &Value) -> Vec<(String, String)> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let role = m.get("role")?.as_str()?.to_string();
                    let content = match m.get("content") {
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Array(blocks)) => blocks
                            .iter()
                            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                            .collect::<Vec<_>>()
                            .join(""),
                        _ => String::new(),
                    };
                    Some((role, content))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn sample_of(v: &Value) -> Option<(model::sample::SampleCfg, u64)> {
    let temp = v.get("temperature").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32;
    if temp <= 0.0 {
        return None; // greedy MTP, the fast path
    }
    let top_p = v.get("top_p").and_then(|t| t.as_f64()).unwrap_or(1.0) as f32;
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    Some((model::sample::SampleCfg { temp, top_k: 40, top_p }, seed))
}

struct Job {
    max_new: usize,
    prompt_tokens: usize,
    tok: Arc<tokenizer::Tokenizer>,
    model: String,
}

/// spawn generation on a blocking thread; tokens arrive on the receiver.
/// the sender dies with the receiver, so a dropped client cancels the run.
fn start(engine: SharedEngine, req: GenReq) -> (Arc<Job>, mpsc::UnboundedReceiver<u32>) {
    let (prompt, tok, model) = {
        let eng = engine.lock().unwrap();
        (eng.render_for_model(req.system.as_deref(), &req.messages), eng.tok.clone(), eng.model_name.clone())
    };
    let prompt_tokens = tok.encode(&prompt).map(|v| v.len()).unwrap_or(0);
    let max_new = req.max_new;
    let (tx, rx) = mpsc::unbounded_channel::<u32>();
    let job = Arc::new(Job { max_new, prompt_tokens, tok, model });
    tokio::task::spawn_blocking(move || {
        if let Err(e) = run_generation(&engine, &req, tx) {
            eprintln!("generation failed: {e:#}");
        }
    });
    (job, rx)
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

/// accumulate ids, emit text deltas at utf-8 boundaries; returns token count
async fn deltas(
    job: &Job,
    mut rx: mpsc::UnboundedReceiver<u32>,
    emit: &mut (dyn FnMut(String) -> bool + Send),
) -> usize {
    let mut ids: Vec<u32> = Vec::new();
    let mut sent = 0usize;
    let mut count = 0usize;
    while let Some(t) = rx.recv().await {
        ids.push(t);
        count += 1;
        if let Ok(bytes) = job.tok.decode_bytes(&ids) {
            let end = utf8_boundary(&bytes);
            if end > sent {
                let delta = String::from_utf8_lossy(&bytes[sent..end]).into_owned();
                sent = end;
                if !emit(delta) {
                    break;
                }
            }
        }
    }
    count
}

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

// ---- OpenAI /v1/chat/completions ----

async fn chat_completions(engine: SharedEngine, body: &Bytes) -> anyhow::Result<Response<Body>> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let req = GenReq {
        messages: parse_messages(&v["messages"]),
        system: None, // openai carries system inside messages
        max_new: v.get("max_tokens")
            .or_else(|| v.get("max_completion_tokens"))
            .and_then(|m| m.as_u64())
            .map(|m| m as usize)
            .unwrap_or(512),
        sample: sample_of(&v),
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
    };
    if req.messages.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    let stream = req.stream;
    let (job, mut rx) = start(engine, req);
    let id = format!("chatcmpl-{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, event_rx) = mpsc::unbounded_channel::<String>();
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_openai(j, rx, &sx, &id2, &model2).await;
        });
        Ok(sse_resp(event_rx))
    } else {
        let mut ids: Vec<u32> = Vec::new();
        while let Some(t) = rx.recv().await {
            ids.push(t);
        }
        let text = job.tok.decode(&ids).unwrap_or_default();
        let finish = if ids.len() >= job.max_new { "length" } else { "stop" };
        Ok(full_json(json!({
            "id": id,
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": ids.len(),
                      "total_tokens": job.prompt_tokens + ids.len()}
        })))
    }
}

/// openai SSE: role chunk, content deltas, finish chunk, [DONE]
async fn sse_openai(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    sx: &mpsc::UnboundedSender<String>,
    id: &str,
    model: &str,
) {
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": unix_now(),
               "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    let _ = sx.send(format!("data: {}\n\n", chunk(json!({"role": "assistant"}), None)));
    let n = deltas(&job, rx, &mut |d| {
        sx.send(format!("data: {}\n\n", chunk(json!({"content": d}), None))).is_ok()
    })
    .await;
    let finish = if n >= job.max_new { "length" } else { "stop" };
    let _ = sx.send(format!("data: {}\n\n", chunk(json!({}), Some(finish))));
    let _ = sx.send("data: [DONE]\n\n".to_string());
}

// ---- Anthropic /v1/messages ----

async fn messages(engine: SharedEngine, body: &Bytes) -> anyhow::Result<Response<Body>> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let max_new = match v.get("max_tokens").and_then(|m| m.as_u64()) {
        Some(m) => m as usize,
        None => return Ok(err_resp("max_tokens required", StatusCode::BAD_REQUEST)),
    };
    let req = GenReq {
        messages: parse_messages(&v["messages"]),
        system: v.get("system").and_then(|s| s.as_str()).map(|s| s.to_string()),
        max_new,
        sample: sample_of(&v),
        stream: v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
    };
    if req.messages.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    let stream = req.stream;
    let (job, mut rx) = start(engine, req);
    let id = format!("msg_{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, event_rx) = mpsc::unbounded_channel::<String>();
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_anthropic(j, rx, &sx, &id2, &model2).await;
        });
        Ok(sse_resp(event_rx))
    } else {
        let mut ids: Vec<u32> = Vec::new();
        while let Some(t) = rx.recv().await {
            ids.push(t);
        }
        let text = job.tok.decode(&ids).unwrap_or_default();
        let stop = if ids.len() >= job.max_new { "max_tokens" } else { "end_turn" };
        Ok(full_json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop,
            "stop_sequence": null,
            "usage": {"input_tokens": job.prompt_tokens, "output_tokens": ids.len()}
        })))
    }
}

/// anthropic SSE: message_start, content_block, deltas, stop, message_delta
async fn sse_anthropic(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    sx: &mpsc::UnboundedSender<String>,
    id: &str,
    model: &str,
) {
    let send = |event: &str, data: Value| {
        sx.send(format!("event: {event}\ndata: {data}\n\n", data = data))
    };
    let _ = send(
        "message_start",
        json!({"type": "message_start", "message": {
            "id": id, "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": job.prompt_tokens, "output_tokens": 0}}}),
    );
    let _ = send(
        "content_block_start",
        json!({"type": "content_block_start", "index": 0,
               "content_block": {"type": "text", "text": ""}}),
    );
    let n = deltas(&job, rx, &mut |d| {
        sx.send(format!(
            "event: content_block_delta\ndata: {}\n\n",
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": d}})
        ))
        .is_ok()
    })
    .await;
    let _ = send("content_block_stop", json!({"type": "content_block_stop", "index": 0}));
    let stop = if n >= job.max_new { "max_tokens" } else { "end_turn" };
    let _ = send(
        "message_delta",
        json!({"type": "message_delta",
               "delta": {"stop_reason": stop, "stop_sequence": null},
               "usage": {"output_tokens": n}}),
    );
    let _ = send("message_stop", json!({"type": "message_stop"}));
}
