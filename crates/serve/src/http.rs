//! hyper wiring: routing, the two dialects, SSE bodies.

use crate::{drain_generation_queue, GenReq, QueuedGenReq, SharedEngine};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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

struct SrvCtx {
    engine: SharedEngine,
    tok: Arc<tokenizer::Tokenizer>,
    model_name: String,
    is_inkling: bool,
    is_qwen4: bool,
    extra_stops: Vec<u32>,
    default_effort: Option<String>,
    queue: Mutex<VecDeque<QueuedGenReq>>,
    worker_active: AtomicBool,
}

impl SrvCtx {
    fn new(engine: SharedEngine, default_effort: Option<String>) -> Arc<Self> {
        let (tok, model_name, is_inkling, is_qwen4, extra_stops) = {
            let eng = engine.lock().unwrap();
            (
                eng.tok.clone(),
                eng.model_name.clone(),
                eng.is_inkling(),
                eng.is_qwen4(),
                eng.extra_stops.clone(),
            )
        };
        Arc::new(Self {
            engine,
            tok,
            model_name,
            is_inkling,
            is_qwen4,
            extra_stops,
            default_effort,
            queue: Mutex::new(VecDeque::new()),
            worker_active: AtomicBool::new(false),
        })
    }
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
    eprintln!("lunatic-local serve: http://{addr} (/v1/chat/completions, /v1/messages)");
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

async fn handle(ctx: Arc<SrvCtx>, req: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let body = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => Bytes::new(),
    };
    let res = match (method.as_str(), path.as_str()) {
        ("GET", "/health") => Ok(full_json(json!({"status":"ok"}))),
        ("GET", "/v1/models") => {
            Ok(full_json(json!({"object": "list", "data": [{"id": ctx.model_name, "object": "model"}]})))
        }
        ("POST", "/v1/chat/completions") => chat_completions(ctx, &body).await,
        ("POST", "/v1/messages") => messages(ctx, &body).await,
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
        return None; // greedy speculative fast path
    }
    let top_p = v.get("top_p").and_then(|t| t.as_f64()).unwrap_or(1.0) as f32;
    let top_k = v.get("top_k").and_then(|t| t.as_u64()).unwrap_or(40) as u32;
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    Some((model::sample::SampleCfg { temp, top_k, top_p }, seed))
}

struct Job {
    max_new: usize,
    prompt_tokens: usize,
    tok: Arc<tokenizer::Tokenizer>,
    model: String,
    is_qwen4: bool,
    qwen4_thinking_open: bool,
}

/// Enqueue generation without touching the GPU mutex; spawn scheduler worker if idle.
fn start_with_raw(
    ctx: Arc<SrvCtx>,
    req: GenReq,
    raw_body: Option<&Value>,
) -> (Arc<Job>, mpsc::UnboundedReceiver<u32>) {
    let eff = req.reasoning_effort.as_deref().or(ctx.default_effort.as_deref());
    let (ids, stops, qwen4_thinking_open) = if ctx.is_qwen4 {
        let enable_thinking = raw_body
            .and_then(|v| v.get("enable_thinking").or_else(|| v.get("chat_template_kwargs")?.get("enable_thinking")))
            .and_then(|b| b.as_bool());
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
                r.push(crate::qwen4_chat::Qwen4Message {
                    role: role.clone(),
                    content: vec![crate::qwen4_chat::Qwen4ContentPart::Text(content.clone())],
                    ..Default::default()
                });
            }
            r
        };
        let tools = raw_body.and_then(|v| v.get("tools"));
        let (ids, norm_eff) = crate::qwen4_chat::render_qwen4_tokens(
            &ctx.tok,
            &rich,
            tools,
            enable_thinking,
            eff,
        )
        .unwrap_or_else(|_| (Vec::new(), "high"));
        let mut stops = vec![ctx.tok.eos()];
        stops.extend_from_slice(&ctx.extra_stops);
        (ids, stops, norm_eff != "off")
    } else {
        let prompt = if ctx.is_inkling {
            crate::Engine::render_chat_inkling_effort(
                req.system.as_deref(),
                &req.messages,
                eff,
            )
        } else {
            crate::Engine::render_chat(req.system.as_deref(), &req.messages)
        };
        let ids = ctx.tok.encode(&prompt).unwrap_or_default();
        let thinking = !matches!(
            eff.map(str::trim),
            None | Some("none") | Some("0") | Some("0.0")
        );
        let mut stops = vec![ctx.tok.eos()];
        if !thinking {
            stops.extend_from_slice(&ctx.extra_stops);
        }
        (ids, stops, false)
    };
    let prompt_tokens = ids.len();
    let max_new = req.max_new;
    let (tx, rx) = mpsc::unbounded_channel::<u32>();
    let job = Arc::new(Job {
        max_new,
        prompt_tokens,
        tok: ctx.tok.clone(),
        model: ctx.model_name.clone(),
        is_qwen4: ctx.is_qwen4,
        qwen4_thinking_open,
    });
    ctx.queue.lock().unwrap().push_back(QueuedGenReq {
        ids,
        max_new,
        sample: req.sample,
        stops,
        tx,
    });
    if ctx
        .worker_active
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let ctx_w = ctx.clone();
        tokio::task::spawn_blocking(move || {
            loop {
                drain_generation_queue(&ctx_w.engine, &ctx_w.queue);
                ctx_w.worker_active.store(false, Ordering::Release);
                if ctx_w.queue.lock().unwrap().is_empty() {
                    break;
                }
                if ctx_w
                    .worker_active
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    break;
                }
            }
        });
    }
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

/// O(1)-per-token incremental UTF-8 decoder: decodes each token's raw bytes once,
/// holding back only incomplete trailing UTF-8 sequences across chunks.
async fn deltas(
    job: &Job,
    mut rx: mpsc::UnboundedReceiver<u32>,
    emit: &mut (dyn FnMut(String) -> bool + Send),
) -> usize {
    let mut pending: Vec<u8> = Vec::with_capacity(64);
    let mut count = 0usize;
    while let Some(t) = rx.recv().await {
        count += 1;
        if let Ok(bytes) = job.tok.decode_bytes(&[t]) {
            pending.extend_from_slice(&bytes);
            let end = utf8_boundary(&pending);
            if end > 0 {
                let delta = String::from_utf8_lossy(&pending[..end]).into_owned();
                pending.drain(..end);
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

async fn chat_completions(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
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
    let (job, mut rx) = start_with_raw(ctx, req, Some(&v));
    let id = format!("chatcmpl-{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, event_rx) = mpsc::unbounded_channel::<String>();
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_openai(j, rx, &sx, &id2, &model2, include_usage).await;
        });
        Ok(sse_resp(event_rx))
    } else {
        let mut ids: Vec<u32> = Vec::new();
        while let Some(t) = rx.recv().await {
            ids.push(t);
        }
        let finish = if ids.len() >= job.max_new { "length" } else { "stop" };
        if job.is_qwen4 {
            let parsed = crate::qwen4_chat::parse_qwen4_generated_ids(&job.tok, &ids, job.qwen4_thinking_open);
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
            return Ok(full_json(json!({
                "id": id,
                "object": "chat.completion",
                "created": unix_now(),
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": ids.len(),
                          "total_tokens": job.prompt_tokens + ids.len()}
            })));
        }
        let text = job.tok.decode(&ids).unwrap_or_default();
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

/// openai SSE: role chunk, content deltas, finish chunk, optional usage chunk, [DONE]
async fn sse_openai(
    job: Arc<Job>,
    rx: mpsc::UnboundedReceiver<u32>,
    sx: &mpsc::UnboundedSender<String>,
    id: &str,
    model: &str,
    include_usage: bool,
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
    if include_usage {
        let usage = json!({"id": id, "object": "chat.completion.chunk", "created": unix_now(),
                           "model": model, "choices": [],
                           "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": n,
                                     "total_tokens": job.prompt_tokens + n}});
        let _ = sx.send(format!("data: {usage}\n\n"));
    }
    let _ = sx.send("data: [DONE]\n\n".to_string());
}

// ---- Anthropic /v1/messages ----

async fn messages(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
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
        reasoning_effort: v.get("reasoning_effort").and_then(|s| s.as_str()).map(|s| s.to_string()),
    };
    if req.messages.is_empty() {
        return Ok(err_resp("messages required", StatusCode::BAD_REQUEST));
    }
    let stream = req.stream;
    let (job, mut rx) = start_with_raw(ctx, req, Some(&v));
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
