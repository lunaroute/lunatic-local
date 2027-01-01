//! Inkling-2 (`inkling2_loop`) canonical chat-protocol encoder and token-ID response parser.
//!
//! Mirrors the GGUF-embedded `tokenizer.chat_template`:
//! - tools declaration: `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`
//! - thinking effort: `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>`
//! - roles: user `<|message_user|>`, assistant `<|message_model|>`, system `<|message_system|>`,
//!   tool `<|message_tool|>` (tool header appends the tool name)
//! - assistant blocks (each prefixed by `<|message_model|>`):
//!   `<|content_thinking|>...<|end_message|>`,
//!   `<|content_text|>...<|end_message|>`,
//!   `<|tool_name|><|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`
//! - assistant turn terminator: `<|content_model_end_sampling|>`.

use anyhow::Result;
use serde_json::{json, Map, Value};
use tokenizer::Tokenizer;

pub const MSG_USER: &str = "<|message_user|>";
pub const MSG_MODEL: &str = "<|message_model|>";
pub const MSG_SYSTEM: &str = "<|message_system|>";
pub const MSG_TOOL: &str = "<|message_tool|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const END_MESSAGE: &str = "<|end_message|>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Default)]
pub struct InklingToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone, Default)]
pub struct InklingMessage {
    pub role: String,
    pub name: Option<String>,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<InklingToolCall>,
    pub tool_call_id: Option<String>,
    /// True when the client attached Anthropic-style `cache_control` to this message or a block inside it.
    pub cache_control: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<(String, Map<String, Value>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingBlock {
    Reasoning,
    Content,
    Between,
    ExpectBlock,
    ToolName,
    ToolJson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingStep {
    Skip,
    Done,
    Reasoning,
    ReasoningEnd,
    Content,
    ContentEnd,
    ToolName,
    ToolStart,
    ToolBody,
    ToolEnd,
}

/// State machine over generated Inkling token IDs.
pub struct InklingPhase {
    pub(crate) id_model: Option<u32>,
    pub(crate) id_think: Option<u32>,
    pub(crate) id_text: Option<u32>,
    pub(crate) id_invoke: Option<u32>,
    pub(crate) id_end: Option<u32>,
    pub(crate) id_eos: Option<u32>,
    /// The closing think marker of a ChatML model whose think tokens are ordinary vocabulary
    /// tokens (Nemotron-H); Inkling has none, so its state machine never matches this ID.
    pub(crate) id_think_close: Option<u32>,
    state: InklingBlock,
}

impl InklingPhase {
    pub fn new(tok: &Tokenizer, thinking_open: bool) -> Self {
        Self {
            id_model: tok.special_id(MSG_MODEL),
            id_think: tok.special_id(CONTENT_THINKING),
            id_text: tok.special_id(CONTENT_TEXT),
            id_invoke: tok.special_id(CONTENT_INVOKE_TOOL_JSON),
            id_end: tok.special_id(END_MESSAGE),
            id_eos: tok.special_id(CONTENT_MODEL_END_SAMPLING),
            id_think_close: crate::nemotron_chat::marker_id(tok, crate::qwen4_chat::THINK_C),
            state: if thinking_open {
                InklingBlock::Reasoning
            } else {
                InklingBlock::Content
            },
        }
    }

    pub fn state(&self) -> InklingBlock {
        self.state
    }

    pub fn step(&mut self, t: u32) -> InklingStep {
        if Some(t) == self.id_eos {
            return InklingStep::Done;
        }
        use InklingBlock::*;
        match self.state {
            Reasoning => {
                if Some(t) == self.id_think_close {
                    self.state = Content;
                    InklingStep::ReasoningEnd
                } else if Some(t) == self.id_end {
                    self.state = Between;
                    InklingStep::ReasoningEnd
                } else if Some(t) == self.id_model {
                    self.state = ExpectBlock;
                    InklingStep::ReasoningEnd
                } else {
                    InklingStep::Reasoning
                }
            }
            Content => {
                if Some(t) == self.id_end {
                    self.state = Between;
                    InklingStep::ContentEnd
                } else if Some(t) == self.id_model {
                    self.state = ExpectBlock;
                    InklingStep::ContentEnd
                } else {
                    InklingStep::Content
                }
            }
            Between => {
                if Some(t) == self.id_model {
                    self.state = ExpectBlock;
                } else if Some(t) == self.id_think {
                    self.state = Reasoning;
                } else if Some(t) == self.id_text {
                    self.state = Content;
                }
                InklingStep::Skip
            }
            ExpectBlock => {
                if Some(t) == self.id_think {
                    self.state = Reasoning;
                    InklingStep::Skip
                } else if Some(t) == self.id_text {
                    self.state = Content;
                    InklingStep::Skip
                } else if Some(t) == self.id_model || Some(t) == self.id_end {
                    InklingStep::Skip
                } else if Some(t) == self.id_invoke {
                    self.state = ToolJson;
                    InklingStep::ToolStart
                } else {
                    self.state = ToolName;
                    InklingStep::ToolName
                }
            }
            ToolName => {
                if Some(t) == self.id_invoke {
                    self.state = ToolJson;
                    InklingStep::ToolStart
                } else if Some(t) == self.id_end {
                    self.state = Between;
                    InklingStep::Skip
                } else if Some(t) == self.id_model {
                    self.state = ExpectBlock;
                    InklingStep::Skip
                } else {
                    InklingStep::ToolName
                }
            }
            ToolJson => {
                if Some(t) == self.id_end {
                    self.state = Between;
                    InklingStep::ToolEnd
                } else if Some(t) == self.id_model {
                    self.state = ExpectBlock;
                    InklingStep::ToolEnd
                } else {
                    InklingStep::ToolBody
                }
            }
        }
    }
}

/// Map OpenAI / Anthropic `reasoning_effort` to Inkling's `Thinking effort level` string.
pub fn inkling_effort_str(reasoning_effort: Option<&str>) -> String {
    match reasoning_effort.map(|s| s.trim()) {
        None | Some("none") | Some("0") | Some("0.0") => "0".to_string(),
        Some("minimal") => "0.1".to_string(),
        Some("low") => "0.2".to_string(),
        Some("medium") => "0.7".to_string(),
        Some("high") => "0.9".to_string(),
        Some("xhigh") | Some("max") => "0.99".to_string(),
        Some(other) => other.to_string(),
    }
}

fn sp(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: true,
        });
    }
}

fn dt(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: false,
        });
    }
}

/// Emit message content as data segments, expanding each genuine `IMAGE_SENTINEL` (inserted by
/// `parse_rich_messages` for one image block) into an `allow_special` `IMAGE_SENTINEL` segment.
/// Literal sentinel text typed by the user was escaped at parse time, so it stays in data text.
fn dt_with_images(segs: &mut Vec<EncodeSegment>, content: &str) {
    for (i, part) in content.split(crate::IMAGE_SENTINEL).enumerate() {
        if i > 0 {
            sp(segs, crate::IMAGE_SENTINEL);
        }
        dt(segs, part);
    }
}

fn write_sorted_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(arr) => {
            out.push('[');
            for (i, x) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_sorted_json(x, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                write_sorted_json(&map[*k], out);
            }
            out.push('}');
        }
    }
}

pub fn canonical_json(v: &Value) -> String {
    let mut s = String::new();
    write_sorted_json(v, &mut s);
    s
}

fn value_to_map(v: Option<&Value>) -> Map<String, Value> {
    match v {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                return Map::new();
            }
            match serde_json::from_str::<Value>(t) {
                Ok(Value::Object(m)) => m,
                _ => Map::new(),
            }
        }
        _ => Map::new(),
    }
}

fn content_value_to_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => crate::escape_literal_sentinels(s),
        Some(Value::Array(blocks)) => {
            let mut out = String::new();
            for b in blocks {
                if let Some(s) = b.as_str() {
                    out.push_str(&crate::escape_literal_sentinels(s));
                    continue;
                }
                let bt = b.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                match bt {
                    "text" | "input_text" => {
                        if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                            out.push_str(&crate::escape_literal_sentinels(t));
                        }
                    }
                    "image" | "image_url" | "input_image" => out.push_str(crate::IMAGE_SENTINEL),
                    "tool_result" => out.push_str(&content_value_to_text(b.get("content"))),
                    _ => {}
                }
            }
            out
        }
        Some(other) => crate::escape_literal_sentinels(&other.to_string()),
        None => String::new(),
    }
}

fn extract_reasoning(m: &Value) -> Option<String> {
    m.get("reasoning_content")
        .or_else(|| m.get("reasoning"))
        .and_then(|r| match r {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Array(parts) => {
                let s: String = parts
                    .iter()
                    .filter_map(|p| {
                        p.as_str()
                            .map(str::to_string)
                            .or_else(|| p.get("text")?.as_str().map(str::to_string))
                    })
                    .collect();
                (!s.is_empty()).then_some(s)
            }
            _ => None,
        })
}

/// Parse OpenAI `/v1/chat/completions` or Anthropic `/v1/messages` JSON messages into `InklingMessage`s.
pub fn parse_rich_messages(system_top: Option<&str>, messages_val: &Value) -> Vec<InklingMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system_top {
        if !sys.is_empty() {
            out.push(InklingMessage {
                role: "system".to_string(),
                content: Some(crate::escape_literal_sentinels(sys)),
                ..Default::default()
            });
        }
    }
    let Some(arr) = messages_val.as_array() else {
        return out;
    };
    for m in arr {
        let raw_role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let role = match raw_role {
            "developer" => "system",
            "user" | "assistant" | "system" | "tool" => raw_role,
            _ => "user",
        };
        let reasoning_content = extract_reasoning(m);
        let mut tool_calls = Vec::new();
        let tool_call_id = m
            .get("tool_call_id")
            .or_else(|| m.get("id"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let name = m.get("name").and_then(|v| v.as_str()).map(str::to_string);

        let mut text = String::new();
        let mut has_content = false;
        let mut anth_thinking = String::new();
        let mut anth_tool_results: Vec<InklingMessage> = Vec::new();
        let mut had_tool_results = false;
        let mut cache_control = m.get("cache_control").is_some_and(|v| !v.is_null());
        match m.get("content") {
            Some(Value::String(s)) => {
                text.push_str(&crate::escape_literal_sentinels(s));
                has_content = true;
            }
            Some(Value::Array(blocks)) => {
                has_content = true;
                for b in blocks {
                    if let Some(s) = b.as_str() {
                        text.push_str(&crate::escape_literal_sentinels(s));
                        continue;
                    }
                    let block_cc = b.get("cache_control").is_some_and(|v| !v.is_null());
                    if block_cc {
                        cache_control = true;
                    }
                    let bt = b.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                    match bt {
                        "text" | "input_text" => {
                            if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                                text.push_str(&crate::escape_literal_sentinels(t));
                            }
                        }
                        "image" | "image_url" | "input_image" => text.push_str(crate::IMAGE_SENTINEL),
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|t| t.as_str()) {
                                anth_thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let name =
                                b.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                            let id = b.get("id").and_then(|i| i.as_str()).map(str::to_string);
                            let arguments = value_to_map(b.get("input"));
                            tool_calls.push(InklingToolCall { id, name, arguments });
                        }
                        "tool_result" => {
                            had_tool_results = true;
                            let tcid = b.get("tool_use_id").and_then(|i| i.as_str()).map(str::to_string);
                            let res_txt = content_value_to_text(b.get("content"));
                            anth_tool_results.push(InklingMessage {
                                role: "tool".to_string(),
                                content: Some(res_txt),
                                tool_call_id: tcid,
                                cache_control: block_cc,
                                ..Default::default()
                            });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                let (fname, fargs) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                        f.get("arguments"),
                    )
                } else {
                    (
                        tc.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                        tc.get("arguments"),
                    )
                };
                let arguments = value_to_map(fargs);
                let id = tc.get("id").and_then(|i| i.as_str()).map(str::to_string);
                tool_calls.push(InklingToolCall {
                    id,
                    name: fname,
                    arguments,
                });
            }
        }

        for tr in anth_tool_results {
            out.push(tr);
        }
        if had_tool_results && text.is_empty() && tool_calls.is_empty() {
            continue;
        }

        let rc = reasoning_content.or_else(|| (!anth_thinking.is_empty()).then_some(anth_thinking));
        let content = if has_content { Some(text) } else { None };
        if role == "assistant" && content.is_none() && tool_calls.is_empty() && rc.is_none() {
            continue;
        }
        out.push(InklingMessage {
            role: role.to_string(),
            name,
            content,
            reasoning_content: rc,
            tool_calls,
            tool_call_id,
            cache_control,
        });
    }
    out
}

/// Normalize OpenAI / Anthropic tool declarations to the canonical Inkling `tool_declare` specs.
pub fn canonical_tool_specs(tools: Option<&Value>) -> Vec<Value> {
    let Some(Value::Array(arr)) = tools else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let (fn_obj, ty) = if let Some(f) = t.get("function") {
            (
                f,
                t.get("type").and_then(|x| x.as_str()).unwrap_or("function"),
            )
        } else {
            (t, "function")
        };
        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let description = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let parameters = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!({}));
        out.push(json!({
            "description": description,
            "name": name,
            "parameters": parameters,
            "type": ty,
        }));
    }
    out
}

fn emit_tool_header(segs: &mut Vec<EncodeSegment>, role_tok: &str, name: Option<&str>) {
    sp(segs, role_tok);
    if let Some(n) = name {
        if !n.is_empty() {
            dt(segs, n);
        }
    }
}

#[derive(Default)]
struct InkSegMarks {
    base_end_seg: Option<usize>,
    first_turn_end_seg: Option<usize>,
    last_asst_end_seg: Option<usize>,
    pre_gen_seg: Option<usize>,
    cache_control_segs: Vec<usize>,
}

/// Build the exact segment sequence matching the Inkling GGUF chat template (+ generation prompt).
pub fn encode_inkling_segments(
    messages: &[InklingMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
) -> Vec<EncodeSegment> {
    encode_inkling_segments_marked(messages, tools, reasoning_effort, add_generation_prompt, false).0
}

fn encode_inkling_segments_marked(
    messages: &[InklingMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
    neutrino: bool,
) -> (Vec<EncodeSegment>, InkSegMarks) {
    let specs = canonical_tool_specs(tools);
    let effort_str = match (neutrino, reasoning_effort.map(str::trim)) {
        (true, None | Some("medium")) => "0.45".to_owned(),
        (true, Some("high")) => "0.8".to_owned(),
        (true, Some("xhigh" | "max")) => "0.95".to_owned(),
        _ => inkling_effort_str(reasoning_effort),
    };
    let mut segs = Vec::with_capacity(messages.len() * 6 + 16);
    let mut marks = InkSegMarks::default();

    if !specs.is_empty() {
        sp(&mut segs, MSG_SYSTEM);
        dt(&mut segs, "tool_declare");
        sp(&mut segs, CONTENT_XML);
        dt(&mut segs, &canonical_json(&Value::Array(specs)));
        sp(&mut segs, END_MESSAGE);
    }

    const IDENTITY: &str = "You are Neutrino-2, a model by Fermion Research.";
    let mut add_identity = neutrino;
    if neutrino && !messages.iter().any(|m| m.role == "system") {
        add_identity = false;
        sp(&mut segs, MSG_SYSTEM);
        sp(&mut segs, CONTENT_TEXT);
        dt(&mut segs, IDENTITY);
        sp(&mut segs, END_MESSAGE);
    }
    let mut tool_names: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();

    let last_asst_idx = messages.iter().rposition(|m| m.role == "assistant");
    let mut effort_emitted = false;
    for (mi, m) in messages.iter().enumerate() {
        // Scope the tool_call_id -> tool-name map to the most recent assistant turn (mirrors
        // qwen4_chat's `id_index.clear()` per assistant boundary) so a reused id from an earlier
        // turn never mislabels this turn's `<|message_tool|>` header.
        if m.role == "assistant" {
            tool_names.clear();
            for tc in &m.tool_calls {
                if let Some(id) = tc.id.as_deref() {
                    tool_names.entry(id).or_insert(tc.name.as_str());
                }
            }
        }
        if !effort_emitted && m.role != "system" {
            sp(&mut segs, MSG_SYSTEM);
            sp(&mut segs, CONTENT_TEXT);
            dt(&mut segs, &format!("Thinking effort level: {effort_str}"));
            sp(&mut segs, END_MESSAGE);
            effort_emitted = true;
            marks.base_end_seg = Some(segs.len());
        }

        let role_tok = match m.role.as_str() {
            "assistant" => MSG_MODEL,
            "system" => MSG_SYSTEM,
            "tool" => MSG_TOOL,
            _ => MSG_USER,
        };
        let header_name: Option<String> = match m.role.as_str() {
            "tool" => m.name.clone().or_else(|| {
                m.tool_call_id
                    .as_deref()
                    .and_then(|id| tool_names.get(id).map(|s| (*s).to_string()))
            }),
            "assistant" => m.name.clone(),
            _ => None,
        };

        if m.role == "assistant" {
            if let Some(rc) = m.reasoning_content.as_deref() {
                if !rc.is_empty() {
                    emit_tool_header(&mut segs, role_tok, header_name.as_deref());
                    sp(&mut segs, CONTENT_THINKING);
                    dt(&mut segs, rc);
                    sp(&mut segs, END_MESSAGE);
                }
            }
        }

        if let Some(content) = m.content.as_deref() {
            let has_reasoning = m
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty());
            let skip_empty_assistant = content.is_empty()
                && m.role == "assistant"
                && (!m.tool_calls.is_empty() || has_reasoning);
            if !skip_empty_assistant {
                emit_tool_header(&mut segs, role_tok, header_name.as_deref());
                sp(&mut segs, CONTENT_TEXT);
                if add_identity && m.role == "system" {
                    add_identity = false;
                    if content.trim().is_empty() {
                        dt(&mut segs, IDENTITY);
                    } else if content.to_ascii_lowercase().contains("neutrino") {
                        dt_with_images(&mut segs, content);
                    } else {
                        dt_with_images(&mut segs, &format!("{IDENTITY}\n\n{content}"));
                    }
                } else {
                    dt_with_images(&mut segs, content);
                }
                sp(&mut segs, END_MESSAGE);
            }
        }

        if m.role == "assistant" && !m.tool_calls.is_empty() {
            for tc in &m.tool_calls {
                sp(&mut segs, MSG_MODEL);
                dt(&mut segs, &tc.name);
                sp(&mut segs, CONTENT_INVOKE_TOOL_JSON);
                let name_json =
                    serde_json::to_string(&tc.name).unwrap_or_else(|_| "\"\"".to_string());
                let args_json = canonical_json(&Value::Object(tc.arguments.clone()));
                dt(&mut segs, &format!("{{\"name\":{name_json},\"args\":{args_json}}}"));
                sp(&mut segs, END_MESSAGE);
            }
        }

        if m.role == "assistant" {
            sp(&mut segs, CONTENT_MODEL_END_SAMPLING);
        }

        let seg_end = segs.len();
        if effort_emitted && marks.first_turn_end_seg.is_none() {
            marks.first_turn_end_seg = Some(seg_end);
        }
        if Some(mi) == last_asst_idx && mi + 1 < messages.len() {
            marks.last_asst_end_seg = Some(seg_end);
        }
        if m.cache_control {
            marks.cache_control_segs.push(seg_end);
        }
    }

    if !effort_emitted {
        sp(&mut segs, MSG_SYSTEM);
        sp(&mut segs, CONTENT_TEXT);
        dt(&mut segs, &format!("Thinking effort level: {effort_str}"));
        sp(&mut segs, END_MESSAGE);
        marks.base_end_seg = Some(segs.len());
    }

    if add_generation_prompt {
        // Anchor right before the generation prompt scaffolding (`<|message_model|><|content_thinking|>...`):
        // effort=0 injects `"Respond directly."` and tool-call turns skip thinking, so the post-generation-prompt
        // tail is not always echoed into Turn N+1's history, whereas `pre_gen_seg` is always an exact prefix.
        marks.pre_gen_seg = Some(segs.len());
        if neutrino {
            if effort_str == "0" && !messages.last().is_some_and(|m| m.role == "assistant") {
                sp(&mut segs, MSG_MODEL);
                sp(&mut segs, CONTENT_TEXT);
            }
        } else if effort_str == "0" {
            sp(&mut segs, MSG_MODEL);
            sp(&mut segs, CONTENT_THINKING);
            dt(&mut segs, "Respond directly.");
            sp(&mut segs, END_MESSAGE);
            sp(&mut segs, MSG_MODEL);
            sp(&mut segs, CONTENT_TEXT);
        } else {
            sp(&mut segs, MSG_MODEL);
            sp(&mut segs, CONTENT_THINKING);
        }
    }
    (segs, marks)
}

pub fn render_inkling_tokens(
    tok: &Tokenizer,
    messages: &[InklingMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<Vec<u32>> {
    render_inkling_tokens_with_hints(tok, messages, tools, reasoning_effort).map(|(ids, _)| ids)
}

pub fn render_inkling_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[InklingMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, prefix_cache::PromptHints)> {
    let (segs, marks) = encode_inkling_segments_marked(messages, tools, reasoning_effort, true, tok.is_neutrino());
    let mut ids = Vec::new();
    let mut base_end = None;
    let mut pre_gen_end = None;
    let mut first_turn_end = None;
    let mut breakpoints = Vec::new();
    for (si, s) in segs.iter().enumerate() {
        ids.extend(tok.tokenize_segment(&s.text, s.allow_special)?);
        let seg_after = si + 1;
        if marks.base_end_seg == Some(seg_after) {
            base_end = Some(ids.len());
        }
        if marks.pre_gen_seg == Some(seg_after) {
            pre_gen_end = Some(ids.len());
        }
        if marks.first_turn_end_seg == Some(seg_after) {
            first_turn_end = Some(ids.len());
        }
        if marks.last_asst_end_seg == Some(seg_after)
            || marks.cache_control_segs.contains(&seg_after)
        {
            breakpoints.push(ids.len());
        }
    }
    breakpoints.sort_unstable();
    breakpoints.dedup();
    let hints = prefix_cache::PromptHints {
        // Only pin a constant base when there is a real system/tools block (>= 64 tokens),
        // not a bare 15-token `"Thinking effort level: X"` header.
        // Neutrino always has a model identity. Its convolution checkpoint
        // can reuse this shorter base without copying the KV cache.
        base_end: base_end.filter(|&b| tok.is_neutrino() || b >= 64),
        pre_gen_end,
        breakpoints,
        // Session identity spans the tokens after the constant base up to the first turn's end:
        // the turn end is fixed across the session's turns, and skipping the base keeps two
        // tenants behind a >=2048-token shared base from hashing the same tokens.
        session_key: crate::http::session_key_from_region(
            &ids,
            base_end.unwrap_or(0),
            first_turn_end.or(base_end).unwrap_or(ids.len()),
        ),
    };
    Ok((ids, hints))
}

pub fn render_inkling_string(
    messages: &[InklingMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> String {
    encode_inkling_segments(messages, tools, reasoning_effort, true)
        .into_iter()
        .map(|s| if s.allow_special { s.text } else { crate::guard_data_segment(s.text) })
        .collect()
}

/// Compatibility helper for the simple `(role, content)` string-message API.
pub fn render_inkling_simple(
    system: Option<&str>,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
) -> String {
    render_simple(system, messages, reasoning_effort, false)
}

pub(crate) fn render_simple(
    system: Option<&str>,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
    neutrino: bool,
) -> String {
    let mut msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        msgs.push(InklingMessage {
            role: "system".to_string(),
            content: Some(sys.to_string()),
            ..Default::default()
        });
    }
    for (role, content) in messages {
        let r = match role.as_str() {
            "assistant" | "system" | "tool" => role.as_str(),
            _ => "user",
        };
        msgs.push(InklingMessage {
            role: r.to_string(),
            content: Some(content.clone()),
            ..Default::default()
        });
    }
    encode_inkling_segments_marked(&msgs, None, reasoning_effort, true, neutrino).0
        .into_iter()
        .map(|s| s.text)
        .collect()
}

/// Parse one `<|content_invoke_tool_json|>{...}` payload plus its header name.
pub fn parse_tool_call_payload(header_name: &str, raw: &str) -> Option<(String, Map<String, Value>)> {
    let header = header_name.trim();
    let trimmed = raw.trim();
    let parsed = serde_json::from_str::<Value>(trimmed).ok();
    if let Some(Value::Object(m)) = parsed {
        let name = m
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| (!header.is_empty()).then(|| header.to_string()));
        let name = name?;
        let args = match m.get("args").or_else(|| m.get("arguments")) {
            Some(Value::Object(a)) => a.clone(),
            Some(Value::String(s)) => serde_json::from_str::<Value>(s.trim())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
            _ => Map::new(),
        };
        return Some((name, args));
    }
    if header.is_empty() {
        return None;
    }
    let args = if trimmed.starts_with('{') {
        // Best-effort recovery of truncated/unparsable JSON: keep it opaque rather than dropping the call.
        let mut m = Map::new();
        m.insert("_raw".to_string(), Value::String(trimmed.to_string()));
        m
    } else {
        Map::new()
    };
    Some((header.to_string(), args))
}

/// Parse generated Inkling assistant token IDs (where the generation prompt already opened
/// `<|content_thinking|>` or `<|content_text|>`) into `(reasoning_content, content, tool_calls)`.
pub fn parse_inkling_generated_ids(
    tok: &Tokenizer,
    gen_ids: &[u32],
    thinking_open: bool,
) -> ParsedAssistantResponse {
    let mut phase = InklingPhase::new(tok, thinking_open);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<(String, Map<String, Value>)> = Vec::new();
    let mut reasoning_ids: Vec<u32> = Vec::new();
    let mut content_ids: Vec<u32> = Vec::new();
    let mut name_ids: Vec<u32> = Vec::new();
    let mut body_ids: Vec<u32> = Vec::new();

    for &t in gen_ids {
        match phase.step(t) {
            InklingStep::Done => break,
            InklingStep::Skip => {}
            InklingStep::Reasoning => reasoning_ids.push(t),
            InklingStep::ReasoningEnd => {
                if !reasoning_ids.is_empty() {
                    reasoning.push_str(&tok.decode(&reasoning_ids).unwrap_or_default());
                    reasoning_ids.clear();
                }
                name_ids.clear();
            }
            InklingStep::Content => content_ids.push(t),
            InklingStep::ContentEnd => {
                if !content_ids.is_empty() {
                    content.push_str(&tok.decode(&content_ids).unwrap_or_default());
                    content_ids.clear();
                }
                name_ids.clear();
            }
            InklingStep::ToolName => name_ids.push(t),
            InklingStep::ToolStart => {}
            InklingStep::ToolBody => body_ids.push(t),
            InklingStep::ToolEnd => {
                let name = tok.decode(&name_ids).unwrap_or_default();
                let body = tok.decode(&body_ids).unwrap_or_default();
                if let Some(parsed) = parse_tool_call_payload(&name, &body) {
                    tool_calls.push(parsed);
                }
                name_ids.clear();
                body_ids.clear();
            }
        }
    }
    match phase.state() {
        InklingBlock::Reasoning => {
            if !reasoning_ids.is_empty() {
                reasoning.push_str(&tok.decode(&reasoning_ids).unwrap_or_default());
            }
        }
        InklingBlock::Content => {
            if !content_ids.is_empty() {
                content.push_str(&tok.decode(&content_ids).unwrap_or_default());
            }
        }
        InklingBlock::ToolJson => {
            let name = tok.decode(&name_ids).unwrap_or_default();
            let body = tok.decode(&body_ids).unwrap_or_default();
            if let Some(parsed) = parse_tool_call_payload(&name, &body) {
                tool_calls.push(parsed);
            }
        }
        _ => {}
    }

    ParsedAssistantResponse {
        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        content: (!content.is_empty()).then_some(content),
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> InklingMessage {
        InklingMessage {
            role: role.to_string(),
            content: Some(content.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn render_matches_canonical_template_with_tools_and_tool_history() {
        let tools = json!([
            {"type": "function", "function": {
                "name": "durable_memory",
                "description": "Persistent memory",
                "parameters": {"type": "object", "properties": {"op": {"type": "string"}}, "required": ["op"]}
            }},
            {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}}
        ]);
        let mut asst = InklingMessage {
            role: "assistant".to_string(),
            reasoning_content: Some("Need memory".to_string()),
            tool_calls: vec![InklingToolCall {
                id: Some("call_1".to_string()),
                name: "durable_memory".to_string(),
                arguments: {
                    let mut m = Map::new();
                    m.insert("op".to_string(), json!("surface"));
                    m
                },
            }],
            ..Default::default()
        };
        asst.content = Some(String::new());
        let mut tool = msg("tool", "{\"items\":[]}");
        tool.tool_call_id = Some("call_1".to_string());
        let msgs = vec![
            msg("system", "Sys"),
            msg("user", "Hi"),
            asst,
            tool,
        ];
        let rendered = render_inkling_string(&msgs, Some(&tools), Some("high"));
        let expected = concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            "[{\"description\":\"Persistent memory\",\"name\":\"durable_memory\",\"parameters\":{\"properties\":{\"op\":{\"type\":\"string\"}},\"required\":[\"op\"],\"type\":\"object\"},\"type\":\"function\"},",
            "{\"description\":\"Read file\",\"name\":\"Read\",\"parameters\":{\"type\":\"object\"},\"type\":\"function\"}]",
            "<|end_message|>",
            "<|message_system|><|content_text|>Sys<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>Hi<|end_message|>",
            "<|message_model|><|content_thinking|>Need memory<|end_message|>",
            "<|message_model|>durable_memory<|content_invoke_tool_json|>{\"name\":\"durable_memory\",\"args\":{\"op\":\"surface\"}}<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|message_tool|>durable_memory<|content_text|>{\"items\":[]}<|end_message|>",
            "<|message_model|><|content_thinking|>"
        );
        assert_eq!(rendered, expected);
    }

    #[test]
    fn parse_tool_call_payload_handles_template_json() {
        let (name, args) = parse_tool_call_payload(
            "durable_memory",
            "{\"name\":\"durable_memory\",\"args\":{\"op\":\"surface\"}}",
        )
        .unwrap();
        assert_eq!(name, "durable_memory");
        assert_eq!(args.get("op").unwrap(), "surface");
        let (name, args) =
            parse_tool_call_payload("lookup", "{\"name\":\"lookup\",\"args\":{\"id\":42}}").unwrap();
        assert_eq!(name, "lookup");
        assert_eq!(args.get("id").unwrap(), &json!(42));
        // Header name fallback when JSON omits name.
        let (name, _) = parse_tool_call_payload("read_file", "{\"args\":{\"path\":\"x\"}}").unwrap();
        assert_eq!(name, "read_file");
    }

    fn tiny_tok() -> Tokenizer {
        let dir = std::env::temp_dir().join("lunatic-inkling-chat-test-tok");
        let _ = std::fs::create_dir_all(&dir);
        let specials = [
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_invoke_tool_json|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
        ];
        let mut vocab = serde_json::Map::new();
        let mut chars: Vec<String> = Vec::new();
        for b in 33u8..=126 {
            let s = (b as char).to_string();
            if !vocab.contains_key(&s) {
                vocab.insert(s.clone(), json!(vocab.len()));
                chars.push(s);
            }
        }
        // add the space and common pieces
        for w in ["Ġ", "Ġthe", "Ġa", "op", "surface", "durable_memory", "name", "args", "\"", ":", "{", "}", ",", "]"] {
            if !vocab.contains_key(w) {
                vocab.insert(w.to_string(), json!(vocab.len()));
            }
        }
        let mut added = Vec::new();
        for s in specials {
            let id = vocab.len() as u32;
            vocab.insert(s.to_string(), json!(id));
            added.push(json!({"id": id, "content": s, "special": true}));
        }
        let tok_json = json!({
            "model": {"type": "BPE", "ignore_merges": true, "vocab": vocab, "merges": []},
            "added_tokens": added,
        });
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
        let _ = std::fs::write(dir.join("config.json"), json!({"model_type": "inkling2_loop"}).to_string());
        Tokenizer::from_hf_dir(&dir).unwrap()
    }

    #[test]
    fn parse_generated_ids_reasoning_content_and_tool_call() {
        let tok = tiny_tok();
        // Simulate generation after `<|message_model|><|content_thinking|>`.
        let gen_text = "<|end_message|><|message_model|>durable_memory<|content_invoke_tool_json|>{\"name\":\"durable_memory\",\"args\":{\"op\":\"surface\"}}<|end_message|>";
        let ids = tok.encode(gen_text).unwrap();
        let parsed = parse_inkling_generated_ids(&tok, &ids, true);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].0, "durable_memory");
        assert_eq!(parsed.tool_calls[0].1.get("op").unwrap(), "surface");
        assert!(parsed.content.is_none());

        // Simulate generation with thinking then text content, non-thinking open.
        let gen2 = "hello<|end_message|><|message_model|><|content_text|>world<|end_message|><|content_model_end_sampling|>";
        let ids2 = tok.encode(gen2).unwrap();
        let parsed2 = parse_inkling_generated_ids(&tok, &ids2, false);
        assert_eq!(parsed2.content.as_deref(), Some("helloworld"));
        assert!(parsed2.tool_calls.is_empty());
    }
}

#[cfg(test)]
mod neutrino_tests {
    use super::*;

    #[test]
    fn neutrino_identity_and_generation_header() {
        let messages = [("user".to_string(), "Hi".to_string())];
        for system in [None, Some(" "), Some("Be brief."), Some("You are NEUTRINO.")] {
            let text = render_simple(system, &messages, Some("none"), true);
            assert_eq!(text.to_lowercase().matches("neutrino").count(), 1);
            assert!(text.ends_with(&format!("{MSG_MODEL}{CONTENT_TEXT}")));
            assert!(!text.contains("Respond directly."));
        }
        let text = render_simple(Some("Be brief."), &messages, None, true);
        assert!(text.contains("Fermion Research.\n\nBe brief."));
        assert!(text.contains("Thinking effort level: 0.45"));
        assert!(text.ends_with(END_MESSAGE));
        assert!(!render_inkling_simple(None, &messages, None).contains("Neutrino"));
    }
}
