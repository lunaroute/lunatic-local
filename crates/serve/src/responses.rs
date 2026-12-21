//! OpenAI Responses API (`POST /v1/responses`) — pure conversion and rendering
//! helpers shared with the HTTP handler in `http.rs`.
//!
//! The server is stateless (`store: false` semantics): every request carries
//! the full conversation in `input`. Reasoning replay rides on raw
//! `reasoning_text` parts (no `encrypted_content`), which the Qwen4 encoder
//! re-encodes into the `<think block` when present.

use serde_json::{json, Map, Value};

use crate::qwen4_chat::{parse_tool_call_markup, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O};

/// Default generation cap when the request omits every max-tokens spelling.
/// v0.4.3 used a flat 512, which thinking models burn entirely on
/// chain-of-thought — every inference turn then comes back empty
/// (`content: null`, `finish_reason: "length"`). The new default is bounded
/// by the server context instead (8 KiB ceiling keeps absurd values out).
pub const DEFAULT_MAX_NEW: usize = 8192;

/// Resolve the generation cap from any of the three wire spellings.
pub fn resolve_max_new(v: &Value, ctx: usize) -> usize {
    let explicit = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .or_else(|| v.get("max_output_tokens"))
        .and_then(|m| m.as_u64())
        .map(|m| m as usize);
    // Cap client max tokens at the model context window; an explicit value above `ctx` would
    // otherwise reach the engine unclamped (max_new is used to preallocate runner output buffers).
    explicit.unwrap_or_else(|| ctx.min(DEFAULT_MAX_NEW)).min(ctx)
}

/// Convert a `/v1/responses` body into OpenAI-chat-shaped `messages` and
/// `tools` values that the existing Qwen4 encoder pipeline already accepts.
/// `instructions` become a leading system message; `input` items are mapped
/// item-by-item. Returns a user-facing error message on unsupported input.
pub fn responses_input_to_chat(v: &Value) -> Result<(Value, Value), String> {
    let mut messages: Vec<Value> = Vec::new();
    let mut tools: Vec<Value> = Vec::new();

    // tools: Responses flat format -> chat nested format (nested accepted as-is).
    if let Some(arr) = v.get("tools").and_then(|t| t.as_array()) {
        for t in arr {
            match t.get("type").and_then(|x| x.as_str()) {
                Some("function") => {
                    if let Some(f) = t.get("function") {
                        tools.push(json!({"type": "function", "function": f}));
                    } else {
                        let mut f = Map::new();
                        for k in ["name", "description", "parameters", "strict"] {
                            if let Some(val) = t.get(k) {
                                f.insert(k.to_string(), val.clone());
                            }
                        }
                        tools.push(json!({"type": "function", "function": Value::Object(f)}));
                    }
                }
                Some(other) => {
                    return Err(format!("unsupported tool type: {other} (only function tools are served)"));
                }
                // A typeless tool object is out of schema but the sibling surfaces type it
                // `function` (`qwen4_chat::normalize_tools`), so dropping it here silently
                // removed a tool the other endpoints render; mirror that coercion instead.
                None => {
                    if !t.is_object() {
                        continue;
                    }
                    let f = if let Some(f) = t.get("function") {
                        f.clone()
                    } else if let Some(inp_schema) = t.get("input_schema") {
                        let mut f = Map::new();
                        for k in ["name", "description"] {
                            if let Some(val) = t.get(k) {
                                f.insert(k.to_string(), val.clone());
                            }
                        }
                        f.insert("parameters".to_string(), inp_schema.clone());
                        Value::Object(f)
                    } else {
                        t.clone()
                    };
                    tools.push(json!({"type": "function", "function": f}));
                }
            }
        }
    }
    if v.get("tool_choice").and_then(|c| c.as_str()) == Some("none") {
        tools.clear();
    }

    if let Some(inst) = v.get("instructions").and_then(|i| i.as_str()) {
        if !inst.is_empty() {
            messages.push(json!({"role": "system", "content": inst}));
        }
    }

    let mut pending_reasoning = String::new();
    match v.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let ty = item.get("type").and_then(|t| t.as_str()).unwrap_or("message");
                match ty {
                    "message" => {
                        let raw_role = item.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                        let role = if raw_role == "developer" { "system" } else { raw_role };
                        let content = convert_content(item.get("content"));
                        if role == "assistant" && !pending_reasoning.is_empty() {
                            messages.push(json!({"role": "assistant", "content": content, "reasoning_content": std::mem::take(&mut pending_reasoning)}));
                        } else {
                            if role != "assistant" {
                                pending_reasoning.clear();
                            }
                            messages.push(json!({"role": role, "content": content}));
                        }
                    }
                    "reasoning" => {
                        let text = reasoning_text(item);
                        if text.is_empty() {
                            continue;
                        }
                        let prev_is_assistant = matches!(
                            messages.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()),
                            Some("assistant")
                        );
                        if prev_is_assistant {
                            let m = messages.last_mut().unwrap();
                            let prev = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("");
                            m["reasoning_content"] = json!(format!("{prev}{text}"));
                        } else {
                            pending_reasoning.push_str(&text);
                        }
                    }
                    "function_call" => {
                        let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let args = item.get("arguments").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let call_id = item.get("call_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let last_is_assistant = matches!(
                            messages.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()),
                            Some("assistant")
                        );
                        if !last_is_assistant {
                            let mut asst = json!({"role": "assistant", "content": "", "tool_calls": []});
                            if !pending_reasoning.is_empty() {
                                asst["reasoning_content"] = json!(std::mem::take(&mut pending_reasoning));
                            }
                            messages.push(asst);
                        } else if !pending_reasoning.is_empty() {
                            let m = messages.last_mut().unwrap();
                            let prev = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("");
                            let extra = std::mem::take(&mut pending_reasoning);
                            m["reasoning_content"] = json!(format!("{prev}{extra}"));
                        }
                        let m = messages.last_mut().unwrap();
                        if m.get("tool_calls").is_none() {
                            m["tool_calls"] = json!([]);
                        }
                        m["tool_calls"]
                            .as_array_mut()
                            .unwrap()
                            .push(json!({"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}));
                    }
                    "function_call_output" => {
                        pending_reasoning.clear();
                        let call_id = item.get("call_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let output = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(parts)) => parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                                .collect::<Vec<_>>()
                                .join(""),
                            _ => String::new(),
                        };
                        messages.push(json!({"role": "tool", "tool_call_id": call_id, "content": output}));
                    }
                    "item_reference" => {
                        return Err(
                            "item_reference inputs are not supported: this server is stateless (store=false); resend the full input array".to_string(),
                        );
                    }
                    _ => {} // unknown forward-compat item types are skipped
                }
            }
        }
        _ => return Err("input required".to_string()),
    }
    if messages.is_empty() {
        return Err("input required".to_string());
    }
    Ok((Value::Array(messages), Value::Array(tools)))
}

/// content: string | [{type, text}] -> chat content (string | [{type:"text"|"image_url", ...}]).
fn convert_content(c: Option<&Value>) -> Value {
    match c {
        Some(Value::String(s)) => json!(s),
        Some(Value::Array(parts)) => Value::Array(
            parts
                .iter()
                .filter_map(|p| {
                    match p.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text" => {
                            Some(json!({"type": "text", "text": p.get("text").and_then(|t| t.as_str()).unwrap_or("")}))
                        }
                        "input_image" => {
                            let url = match p.get("image_url") {
                                Some(Value::String(s)) => s.clone(),
                                Some(u) => u.get("url").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                None => String::new(),
                            };
                            Some(json!({"type": "image_url", "image_url": {"url": url}}))
                        }
                        _ => None,
                    }
                })
                .collect(),
        ),
        _ => json!(""),
    }
}

/// Raw reasoning text carried by a `reasoning` item (content parts first,
/// then summary parts; encrypted-only reasoning is dropped — it cannot be
/// re-encoded).
fn reasoning_text(item: &Value) -> String {
    let mut out = parts_text(item.get("content"), "reasoning_text");
    if out.is_empty() {
        out = parts_text(item.get("summary"), "summary_text");
    }
    out
}

fn parts_text(raw: Option<&Value>, want: &str) -> String {
    let Some(Value::Array(parts)) = raw else { return String::new() };
    parts
        .iter()
        .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some(want))
        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
        .collect::<Vec<_>>()
        .join("")
}

/// Build the Responses `output` item array from a parsed generation.
/// Empty pieces are omitted: a reasoning-only (truncated) turn carries no
/// message item, and a tool-call turn carries no empty message item.
pub fn build_output_items(reasoning: Option<&str>, content: Option<&str>, tool_calls: &[(usize, String, Value)]) -> Vec<Value> {
    // Unique per response (matching the streaming emitter's `call_<hex>_<idx>` shape) so a
    // deterministic `call_0` cannot collide across turns in the client's echoed history.
    let call_nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut out = Vec::new();
    if let Some(rc) = reasoning {
        if !rc.is_empty() {
            out.push(json!({
                "type": "reasoning",
                "id": "rs_x",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": rc}],
            }));
        }
    }
    if let Some(c) = content {
        if !c.is_empty() {
            out.push(json!({
                "type": "message",
                "id": "msg_x",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": c, "annotations": []}],
            }));
        }
    }
    for (idx, name, args) in tool_calls {
        out.push(json!({
            "type": "function_call",
            "id": "fc_x",
            "call_id": format!("call_{call_nonce:x}_{idx}"),
            "name": name,
            "arguments": args.to_string(),
            "status": "completed",
        }));
    }
    out
}

// ---- generated-stream splitter: routing decoded deltas into reasoning / content / tool calls ----

/// One routed piece of a generated stream. Markers (`THINK_O`/`THINK_C`/
/// `TOOL_CALL_O`/`TOOL_CALL_C`) arrive as complete single-token deltas, so
/// each delta is classified whole.
pub enum StreamPiece {
    Reasoning(String),
    Content(String),
    ToolCall(String, Value),
}

enum Phase {
    Thinking,
    Content,
    ToolBody,
}

pub struct GenStreamSplit {
    phase: Phase,
    saw_output: bool,
    tool_body: String,
    tool_count: usize,
}

impl GenStreamSplit {
    /// `thinking_prefilled_open`: the prompt already ended inside the thinking
    /// block (Qwen4 with reasoning enabled), so generation starts as reasoning.
    pub fn new(thinking_prefilled_open: bool) -> Self {
        Self {
            phase: if thinking_prefilled_open { Phase::Thinking } else { Phase::Content },
            saw_output: false,
            tool_body: String::new(),
            tool_count: 0,
        }
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_count
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamPiece> {
        let mut out = Vec::new();
        match self.phase {
            Phase::Thinking => {
                if delta == THINK_C {
                    self.phase = Phase::Content;
                } else {
                    self.saw_output = true;
                    out.push(StreamPiece::Reasoning(delta.to_string()));
                }
            }
            Phase::Content => {
                if delta == TOOL_CALL_O {
                    self.phase = Phase::ToolBody;
                    self.tool_body.clear();
                } else if delta == THINK_O && !self.saw_output {
                    // the model opened thinking itself (prompt did not prefill it)
                    self.phase = Phase::Thinking;
                } else {
                    self.saw_output = true;
                    out.push(StreamPiece::Content(delta.to_string()));
                }
            }
            Phase::ToolBody => {
                if delta == TOOL_CALL_C {
                    if let Some((name, args)) = parse_tool_call_markup(&self.tool_body) {
                        self.tool_count += 1;
                        out.push(StreamPiece::ToolCall(name, Value::Object(args)));
                    }
                    self.phase = Phase::Content;
                } else {
                    self.tool_body.push_str(delta);
                }
            }
        }
        out
    }
}
