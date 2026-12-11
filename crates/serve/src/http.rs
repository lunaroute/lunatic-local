//! hyper wiring: routing, the two dialects, SSE bodies.

use crate::decisions::{
    evaluate_decisions, format_openai_response, format_systemone_response, parse_openai_decision,
    parse_systemone_request, DecisionErr,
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
    dialect: ModelDialect,
    supports_vision: bool,
    is_qwen4: bool,
    extra_stops: Vec<u32>,
    default_effort: Option<String>,
    ctx_tokens: usize,
    queue: Mutex<VecDeque<QueuedGenReq>>,
    worker_active: AtomicBool,
}

impl SrvCtx {
    fn new(engine: SharedEngine, default_effort: Option<String>, ctx_tokens: usize) -> Arc<Self> {
        let (tok, model_name, dialect, supports_vision, is_qwen4, extra_stops) = {
            let eng = engine.lock().unwrap();
            (
                eng.tok.clone(),
                eng.model_name.clone(),
                eng.model_dialect(),
                eng.supports_vision(),
                eng.is_qwen4(),
                eng.extra_stops.clone(),
            )
        };
        Arc::new(Self {
            engine,
            tok,
            model_name,
            dialect,
            supports_vision,
            is_qwen4,
            extra_stops,
            default_effort,
            ctx_tokens,
            queue: Mutex::new(VecDeque::new()),
            worker_active: AtomicBool::new(false),
        })
    }
}

pub async fn serve(engine: SharedEngine, port: u16) -> anyhow::Result<()> {
    serve_with_opts(engine, std::net::SocketAddr::from(([127, 0, 0, 1], port)), None, crate::responses::DEFAULT_MAX_NEW).await
}

pub async fn serve_with_opts(
    engine: SharedEngine,
    addr: std::net::SocketAddr,
    default_effort: Option<String>,
    ctx_tokens: usize,
) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let ctx = SrvCtx::new(engine, default_effort, ctx_tokens);
    eprintln!("lunatic-local serve: http://{addr} (/v1/chat/completions, /v1/messages, /v1/responses, /v1/decisions, /v1/systemone)");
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
    let body = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => Bytes::new(),
    };
    let res = match (method.as_str(), path.as_str()) {
        ("GET", "/health") => Ok(full_json(json!({
            "status": "ok",
            "model": ctx.model_name,
            "vision": ctx.supports_vision,
        }))),
        ("GET", "/v1/models") => Ok(full_json(json!({
            "object": "list",
            "data": [{
                "id": ctx.model_name,
                "object": "model",
                "surfaces": ["chat", "decisions", "systemone"],
                "vision": ctx.supports_vision,
            }]
        }))),
        ("POST", "/v1/chat/completions") => chat_completions(ctx, &body).await,
        ("POST", "/v1/responses") | ("POST", "/responses") => responses_openai(ctx, &body).await,
        ("POST", "/v1/messages") => messages(ctx, &body).await,
        ("POST", "/v1/decisions") | ("POST", "/decisions") => decisions_openai(ctx, &body).await,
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
    cached_tokens: Arc<AtomicUsize>,
    tok: Arc<tokenizer::Tokenizer>,
    model: String,
    is_qwen4: bool,
    qwen4_thinking_open: bool,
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
    // Check last multi-line user/tool message (capped at 16 KiB so shadow tokenization takes < 0.3 ms)
    if let Some((_, last_txt)) = messages
        .iter()
        .rev()
        .find(|(r, c)| r != "assistant" && c.len() >= 96 && c.contains('\n'))
    {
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
    (pred_tokens, shadows)
}

/// Enqueue generation without touching the GPU mutex; spawn scheduler worker if idle.
fn start_with_raw(
    ctx: Arc<SrvCtx>,
    req: GenReq,
    images: Vec<Vec<u8>>,
    raw_body: Option<&Value>,
) -> (Arc<Job>, mpsc::UnboundedReceiver<u32>) {
    let eff = req.reasoning_effort.as_deref().or(ctx.default_effort.as_deref());
    let (ids, mm, stops, qwen4_thinking_open) = if ctx.is_qwen4 && images.is_empty() {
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
        (ids, None, stops, norm_eff != "off")
    } else {
        let prompt = match ctx.dialect {
            ModelDialect::Inkling => crate::Engine::render_chat_inkling_effort(
                req.system.as_deref(),
                &req.messages,
                eff,
            ),
            ModelDialect::Flint => crate::Engine::render_chat_flint(req.system.as_deref(), &req.messages),
            ModelDialect::Qwen => crate::Engine::render_chat_effort(req.system.as_deref(), &req.messages, eff),
        };
        let (ids, mm) = if images.is_empty() {
            (ctx.tok.encode(&prompt).unwrap_or_default(), None)
        } else {
            let est_ids = ctx.tok.encode(&prompt.replace(crate::IMAGE_SENTINEL, "")).unwrap_or_default();
            (est_ids, Some((prompt, images)))
        };
        let mut stops = vec![ctx.tok.eos()];
        if matches!(ctx.dialect, ModelDialect::Qwen | ModelDialect::Flint) {
            stops.extend_from_slice(&ctx.extra_stops);
        } else {
            let thinking = !matches!(
                eff.map(str::trim),
                None | Some("none") | Some("0") | Some("0.0")
            );
            if !thinking {
                stops.extend_from_slice(&ctx.extra_stops);
            }
        }
        (ids, mm, stops, false)
    };
    let pred_text = parse_prediction_text(raw_body);
    let (prediction_tokens, shadow_views) = if mm.is_none() {
        build_shadow_views(&ctx.tok, &req.messages, pred_text.as_deref())
    } else {
        (None, Vec::new())
    };
    let prompt_tokens = ids.len();
    let max_new = req.max_new;
    let cached_tokens = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::unbounded_channel::<u32>();
    let job = Arc::new(Job {
        max_new,
        prompt_tokens,
        cached_tokens: cached_tokens.clone(),
        tok: ctx.tok.clone(),
        model: ctx.model_name.clone(),
        is_qwen4: ctx.is_qwen4,
        qwen4_thinking_open,
    });
    ctx.queue.lock().unwrap().push_back(QueuedGenReq {
        ids,
        mm,
        prediction_tokens,
        shadow_views,
        cached_out: Some(cached_tokens),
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
        system: None, // openai carries system inside messages
        max_new: crate::responses::resolve_max_new(&v, ctx.ctx_tokens),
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
    let (job, mut rx) = start_with_raw(ctx, req, images, Some(&v));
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
            let cached = job.cached_tokens.load(Ordering::Acquire);
            return Ok(full_json(json!({
                "id": id,
                "object": "chat.completion",
                "created": unix_now(),
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": job.prompt_tokens,
                    "completion_tokens": ids.len(),
                    "total_tokens": job.prompt_tokens + ids.len(),
                    "prompt_tokens_details": {"cached_tokens": cached}
                }
            })));
        }
        let text = job.tok.decode(&ids).unwrap_or_default();
        let cached = job.cached_tokens.load(Ordering::Acquire);
        Ok(full_json(json!({
            "id": id,
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {
                "prompt_tokens": job.prompt_tokens,
                "completion_tokens": ids.len(),
                "total_tokens": job.prompt_tokens + ids.len(),
                "prompt_tokens_details": {"cached_tokens": cached}
            }
        })))
    }
}

/// openai SSE: role chunk, reasoning/content/tool_calls deltas (qwen4 thinking
/// stays out of `content`), finish chunk, optional usage chunk, [DONE]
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
    let mut split = crate::responses::GenStreamSplit::new(job.is_qwen4 && job.qwen4_thinking_open);
    let n = deltas(&job, rx, &mut |d| {
        let mut keep = true;
        for piece in split.feed(&d) {
            let delta = match piece {
                crate::responses::StreamPiece::Reasoning(t) => json!({"reasoning_content": t}),
                crate::responses::StreamPiece::Content(t) => json!({"content": t}),
                crate::responses::StreamPiece::ToolCall(name, args) => {
                    let idx = split.tool_call_count() - 1;
                    json!({"tool_calls": [{
                        "index": idx,
                        "id": format!("call_{}", rand_id()),
                        "type": "function",
                        "function": {"name": name, "arguments": args.to_string()},
                    }]})
                }
            };
            keep = sx.send(format!("data: {}\n\n", chunk(delta, None))).is_ok() && keep;
        }
        keep
    })
    .await;
    let finish = if split.tool_call_count() > 0 {
        "tool_calls"
    } else if n >= job.max_new {
        "length"
    } else {
        "stop"
    };
    let _ = sx.send(format!("data: {}\n\n", chunk(json!({}), Some(finish))));
    if include_usage {
        let cached = job.cached_tokens.load(Ordering::Acquire);
        let usage = json!({"id": id, "object": "chat.completion.chunk", "created": unix_now(),
                           "model": model, "choices": [],
                           "usage": {"prompt_tokens": job.prompt_tokens, "completion_tokens": n,
                                     "total_tokens": job.prompt_tokens + n,
                                     "prompt_tokens_details": {"cached_tokens": cached}}});
        let _ = sx.send(format!("data: {usage}\n\n"));
    }
    let _ = sx.send("data: [DONE]\n\n".to_string());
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
    let max_new = crate::responses::resolve_max_new(&v, ctx.ctx_tokens);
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
    let (job, mut rx) = start_with_raw(ctx, req, images, Some(&synthetic));
    let id = format!("resp_{}", rand_id());
    let model = job.model.clone();
    if stream {
        let (sx, event_rx) = mpsc::unbounded_channel::<String>();
        let j = job.clone();
        let id2 = id.clone();
        let model2 = model.to_string();
        tokio::spawn(async move {
            sse_responses(j, rx, &sx, &id2, &model2).await;
        });
        Ok(sse_resp(event_rx))
    } else {
        let mut ids: Vec<u32> = Vec::new();
        while let Some(t) = rx.recv().await {
            ids.push(t);
        }
        let finish = if ids.len() >= job.max_new { "length" } else { "stop" };
        let (reasoning, content, tool_calls) = if job.is_qwen4 {
            let parsed = crate::qwen4_chat::parse_qwen4_generated_ids(&job.tok, &ids, job.qwen4_thinking_open);
            let calls: Vec<(usize, String, Value)> = parsed
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, (n, a))| (i, n, Value::Object(a)))
                .collect();
            (parsed.reasoning_content, parsed.content, calls)
        } else {
            (None, Some(job.tok.decode(&ids).unwrap_or_default()), Vec::new())
        };
        let mut output = crate::responses::build_output_items(reasoning.as_deref(), content.as_deref(), &tool_calls);
        stamp_output_ids(&mut output);
        let incomplete = finish == "length";
        let cached = job.cached_tokens.load(Ordering::Acquire);
        let n = ids.len();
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
fn resp_send(sx: &mpsc::UnboundedSender<String>, ty: &str, mut payload: Value) -> bool {
    payload["type"] = json!(ty);
    sx.send(format!("event: {ty}\ndata: {payload}\n\n")).is_ok()
}

fn resp_close_item(
    sx: &mpsc::UnboundedSender<String>,
    out_idx: &mut usize,
    open_item: &mut Option<Value>,
    reasoning_text: &str,
    content_text: &str,
    done_items: &mut Vec<Value>,
) {
    let Some(mut item) = open_item.take() else { return };
    let ty = item.get("type").and_then(|t| t.as_str()).unwrap_or("").to_string();
    let item_id = item.get("id").and_then(|i| i.as_str()).unwrap_or("").to_string();
    let oi = *out_idx;
    match ty.as_str() {
        "reasoning" => {
            let _ = resp_send(
                sx,
                "response.reasoning_text.done",
                json!({"item_id": item_id, "output_index": oi, "text": reasoning_text}),
            );
            item["content"] = json!([{"type": "reasoning_text", "text": reasoning_text}]);
        }
        "message" => {
            let _ = resp_send(
                sx,
                "response.output_text.done",
                json!({"item_id": item_id, "output_index": oi, "content_index": 0, "text": content_text}),
            );
            let _ = resp_send(
                sx,
                "response.content_part.done",
                json!({"item_id": item_id, "output_index": oi, "content_index": 0,
                        "part": {"type": "output_text", "text": content_text, "annotations": []}}),
            );
            item["content"] = json!([{"type": "output_text", "text": content_text, "annotations": []}]);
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
    sx: &mpsc::UnboundedSender<String>,
    id: &str,
    model: &str,
) {
    let _ = resp_send(
        sx,
        "response.created",
        json!({"response": response_base(id, model, "in_progress", json!([]))}),
    );

    let mut split = crate::responses::GenStreamSplit::new(job.is_qwen4 && job.qwen4_thinking_open);
    let mut reasoning_text = String::new();
    let mut content_text = String::new();
    let mut out_idx = 0usize;
    let mut open_item: Option<Value> = None;
    let mut done_items: Vec<Value> = Vec::new();

    let n = deltas(&job, rx, &mut |d| {
        let mut keep = true;
        for piece in split.feed(&d) {
            match piece {
                crate::responses::StreamPiece::Reasoning(t) => {
                    if open_item.as_ref().and_then(|i| i.get("type")).and_then(|x| x.as_str()) != Some("reasoning") {
                        resp_close_item(sx, &mut out_idx, &mut open_item, &reasoning_text, &content_text, &mut done_items);
                        let item_id = format!("rs_{}", rand_id());
                        let _ = resp_send(sx, "response.output_item.added", json!({
                            "output_index": out_idx,
                            "item": {"type": "reasoning", "id": item_id, "summary": []},
                        }));
                        open_item = Some(json!({"type": "reasoning", "id": item_id, "summary": []}));
                    }
                    reasoning_text.push_str(&t);
                    keep = resp_send(
                        sx,
                        "response.reasoning_text.delta",
                        json!({"item_id": open_item.as_ref().unwrap().get("id"), "output_index": out_idx, "delta": t}),
                    ) && keep;
                }
                crate::responses::StreamPiece::Content(t) => {
                    if open_item.as_ref().and_then(|i| i.get("type")).and_then(|x| x.as_str()) != Some("message") {
                        resp_close_item(sx, &mut out_idx, &mut open_item, &reasoning_text, &content_text, &mut done_items);
                        let item_id = format!("msg_{}", rand_id());
                        let _ = resp_send(sx, "response.output_item.added", json!({
                            "output_index": out_idx,
                            "item": {"type": "message", "id": item_id, "role": "assistant", "status": "in_progress", "content": []},
                        }));
                        let _ = resp_send(sx, "response.content_part.added", json!({
                            "item_id": item_id, "output_index": out_idx, "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        }));
                        open_item = Some(json!({"type": "message", "id": item_id, "role": "assistant", "status": "in_progress", "content": []}));
                    }
                    content_text.push_str(&t);
                    keep = resp_send(
                        sx,
                        "response.output_text.delta",
                        json!({"item_id": open_item.as_ref().unwrap().get("id"), "output_index": out_idx, "content_index": 0, "delta": t}),
                    ) && keep;
                }
                crate::responses::StreamPiece::ToolCall(name, args) => {
                    resp_close_item(sx, &mut out_idx, &mut open_item, &reasoning_text, &content_text, &mut done_items);
                    let item_id = format!("fc_{}", rand_id());
                    let call_id = format!("call_{}_{}", rand_id(), done_items.len());
                    let args_str = args.to_string();
                    let _ = resp_send(sx, "response.output_item.added", json!({
                        "output_index": out_idx,
                        "item": {"type": "function_call", "id": item_id, "call_id": call_id, "name": "", "arguments": ""},
                    }));
                    let _ = resp_send(sx, "response.function_call_arguments.delta", json!({
                        "item_id": item_id, "output_index": out_idx, "delta": args_str,
                    }));
                    let _ = resp_send(sx, "response.function_call_arguments.done", json!({
                        "item_id": item_id, "output_index": out_idx, "arguments": args_str,
                    }));
                    let _ = resp_send(sx, "response.output_item.done", json!({
                        "output_index": out_idx,
                        "item": {"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": args_str, "status": "completed"},
                    }));
                    done_items.push(json!({"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": args_str, "status": "completed"}));
                    out_idx += 1;
                }
            }
        }
        keep
    })
    .await;
    resp_close_item(sx, &mut out_idx, &mut open_item, &reasoning_text, &content_text, &mut done_items);

    let output = Value::Array(std::mem::take(&mut done_items));
    let cached = job.cached_tokens.load(Ordering::Acquire);
    let incomplete = n >= job.max_new;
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
}

async fn messages(ctx: Arc<SrvCtx>, body: &Bytes) -> anyhow::Result<Response<Body>> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return Ok(err_resp(&format!("bad json: {e}"), StatusCode::BAD_REQUEST)),
    };
    let max_new = match v.get("max_tokens").and_then(|m| m.as_u64()) {
        Some(m) => m as usize,
        None => return Ok(err_resp("max_tokens required", StatusCode::BAD_REQUEST)),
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
    let (job, mut rx) = start_with_raw(ctx, req, images, Some(&v));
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

// ---- Decision endpoints: OpenAI `/v1/decisions` & TypeSafe Jev `/v1/systemone` ----

fn decision_err_resp(e: DecisionErr) -> Response<Body> {
    Response::builder()
        .status(e.status)
        .header("content-type", "application/json")
        .body(full_body(Bytes::from(e.body.to_string())))
        .unwrap()
}

async fn decisions_openai(ctx: Arc<SrvCtx>, body: &[u8]) -> anyhow::Result<Response<Body>> {
    let parsed = match parse_openai_decision(body) {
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
