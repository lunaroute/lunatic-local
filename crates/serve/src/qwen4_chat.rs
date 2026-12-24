//! Qwen4 (`encoding_qwen4.py`) segment-exact chat protocol encoder and token-ID response parser.
//!
//! Ensures protocol delimiters (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`,
//! `<tool_call>`, `</tool_call>`) are tokenized with `allow_special = true` while all
//! user/system/assistant/tool data payloads are tokenized with `allow_special = false`
//! (zero control-token injection and zero cross-segment BPE merges).

use anyhow::Result;
use serde_json::{json, Map, Value};
use tokenizer::Tokenizer;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4ToolCall {
    pub id: Option<String>,
    pub name: String,
    /// Ordered `(key, value)` pairs
    pub arguments: Vec<(String, Value)>,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4Message {
    pub role: String,
    pub content: Vec<Qwen4ContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<Qwen4ToolCall>,
    pub tool_call_id: Option<String>,
    /// True when the client attached Anthropic-style `cache_control` to this message or a block inside it.
    pub cache_control: bool,
}

#[derive(Debug, Clone)]
pub enum Qwen4ContentPart {
    Text(String),
    Image,
    Video,
    Audio,
}

#[derive(Debug, Clone)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<(String, Map<String, Value>)>,
}

/// Normalize `(enable_thinking, reasoning_effort)` to Qwen4's canonical `"off" | "low" | "high" | "xhigh"`.
pub fn normalize_qwen4_effort(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> &'static str {
    if enable_thinking == Some(false) {
        return "off";
    }
    match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "none" | "0" | "0.0" | "false") => "off",
        Some("low" | "minimal" | "0.1" | "0.2") => "low",
        Some("medium" | "high" | "0.7" | "0.9") => "high",
        Some("xhigh" | "max" | "0.99" | "1" | "1.0") => "xhigh",
        _ => "high",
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

pub(crate) fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

/// Walk a `tool_result.content` value (string or block array, including nested `tool_result`
/// blocks) into ordered text/image parts so every image that `parse_messages_mm` counted has a
/// matching `Qwen4ContentPart::Image` placeholder.
fn push_qwen4_result_content(res_parts: &mut Vec<Qwen4ContentPart>, content: Option<&Value>) {
    match content {
        Some(Value::String(s)) => res_parts.push(Qwen4ContentPart::Text(s.clone())),
        Some(Value::Array(arr)) => {
            for x in arr {
                if let Some(s) = x.as_str() {
                    res_parts.push(Qwen4ContentPart::Text(s.to_string()));
                    continue;
                }
                let xt = x.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                match xt {
                    "text" | "input_text" => {
                        if let Some(t) = x.get("text").and_then(|t| t.as_str()) {
                            res_parts.push(Qwen4ContentPart::Text(t.to_string()));
                        }
                    }
                    "image" | "image_url" | "input_image" => res_parts.push(Qwen4ContentPart::Image),
                    "tool_result" => push_qwen4_result_content(res_parts, x.get("content")),
                    _ => {}
                }
            }
        }
        Some(other) => res_parts.push(Qwen4ContentPart::Text(as_text(other))),
        None => {}
    }
}

fn parse_tool_arguments(v: Option<&Value>) -> Vec<(String, Value)> {
    let Some(v) = v else { return Vec::new() };
    match v {
        Value::Null => Vec::new(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Vec::new();
            }
            // The template requires `arguments` to be a mapping; unparsable history arguments
            // yield no parameters rather than a malformed `<parameter=>...` block.
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(map)) => map.into_iter().collect(),
                _ => Vec::new(),
            }
        }
        Value::Object(map) => map.iter().map(|(k, val)| (k.clone(), val.clone())).collect(),
        Value::Array(arr) => {
            let mut out = Vec::new();
            for item in arr {
                if let Value::Object(map) = item {
                    for (k, val) in map {
                        out.push((k.clone(), val.clone()));
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Parse OpenAI `/v1/chat/completions` or Anthropic `/v1/messages` JSON messages into `Qwen4Message`s.
pub fn parse_rich_messages(system_top: Option<&str>, messages_val: &Value) -> Vec<Qwen4Message> {
    let mut out = Vec::new();
    if let Some(sys) = system_top {
        if !sys.is_empty() {
            out.push(Qwen4Message {
                role: "system".to_string(),
                content: vec![Qwen4ContentPart::Text(sys.to_string())],
                ..Default::default()
            });
        }
    }
    let Some(arr) = messages_val.as_array() else { return out };
    for m in arr {
        let raw_role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };

        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|r| match r {
                Value::String(s) => Some(s.clone()),
                Value::Array(parts) => {
                    let s: String = parts
                        .iter()
                        .filter_map(|p| p.as_str().map(str::to_string).or_else(|| p.get("text")?.as_str().map(str::to_string)))
                        .collect();
                    Some(s)
                }
                _ => None,
            });

        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        let mut cache_control = m.get("cache_control").is_some_and(|v| !v.is_null());
        // Template contract: missing/null `tool_call_id` never falls back to `id`.
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        match m.get("content") {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    content.push(Qwen4ContentPart::Text(s.clone()));
                }
            }
            Some(Value::Array(blocks)) => {
                let mut anthropic_thinking = String::new();
                for b in blocks {
                    if let Some(s) = b.as_str() {
                        content.push(Qwen4ContentPart::Text(s.to_string()));
                        continue;
                    }
                    let block_cc = b.get("cache_control").is_some_and(|v| !v.is_null());
                    if block_cc {
                        cache_control = true;
                    }
                    let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                    match btype {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                                content.push(Qwen4ContentPart::Text(t.to_string()));
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|t| t.as_str()) {
                                anthropic_thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let name = b.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                            let id = b.get("id").and_then(|i| i.as_str()).map(str::to_string);
                            let arguments = parse_tool_arguments(b.get("input"));
                            tool_calls.push(Qwen4ToolCall { id, name, arguments });
                        }
                        "tool_result" => {
                            let tcid = b.get("tool_use_id").and_then(|i| i.as_str()).map(str::to_string);
                            // Anthropic tool_result.content carries image blocks as well as text;
                            // keeping only `.text` erased the media from tool history.
                            let mut res_parts: Vec<Qwen4ContentPart> = Vec::new();
                            push_qwen4_result_content(&mut res_parts, b.get("content"));
                            if res_parts.is_empty() {
                                res_parts.push(Qwen4ContentPart::Text(String::new()));
                            }
                            out.push(Qwen4Message {
                                role: "tool".to_string(),
                                content: res_parts,
                                tool_call_id: tcid,
                                cache_control: block_cc,
                                ..Default::default()
                            });
                        }
                        "image" | "image_url" | "input_image" => content.push(Qwen4ContentPart::Image),
                        "video" | "video_url" => content.push(Qwen4ContentPart::Video),
                        "audio" | "audio_url" => content.push(Qwen4ContentPart::Audio),
                        _ => {}
                    }
                }
                if !anthropic_thinking.is_empty() && reasoning_content.is_none() {
                    let rc = Some(anthropic_thinking);
                    if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()) {
                        for tc in tcs {
                            let (name, args) = if let Some(f) = tc.get("function") {
                                (
                                    f.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                                    parse_tool_arguments(f.get("arguments")),
                                )
                            } else {
                                (
                                    tc.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                                    parse_tool_arguments(tc.get("arguments")),
                                )
                            };
                            let id = tc.get("id").and_then(|i| i.as_str()).map(str::to_string);
                            tool_calls.push(Qwen4ToolCall { id, name, arguments: args });
                        }
                    }
                    if !content.is_empty() || !tool_calls.is_empty() || rc.is_some() {
                        out.push(Qwen4Message {
                            role: role.to_string(),
                            content,
                            reasoning_content: rc,
                            tool_calls,
                            tool_call_id,
                            cache_control,
                        });
                    }
                    continue;
                }
            }
            _ => {}
        }

        if let Some(tcs) = m.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                let (name, args) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                        parse_tool_arguments(f.get("arguments")),
                    )
                } else {
                    (
                        tc.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                        parse_tool_arguments(tc.get("arguments")),
                    )
                };
                let id = tc.get("id").and_then(|i| i.as_str()).map(str::to_string);
                tool_calls.push(Qwen4ToolCall { id, name, arguments: args });
            }
        }

        if role == "user" && content.is_empty() && tool_calls.is_empty() {
            // Pure Anthropic tool_result user turn already emitted `tool` messages above.
            if m.get("content")
                .and_then(|c| c.as_array())
                .is_some_and(|a| !a.is_empty() && a.iter().all(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result")))
            {
                continue;
            }
        }

        out.push(Qwen4Message {
            role: role.to_string(),
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
            cache_control,
        });
    }
    out
}

pub(crate) fn normalize_tools(tools: Option<&Value>) -> Vec<Value> {
    let Some(Value::Array(arr)) = tools else { return Vec::new() };
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        if t.get("type").and_then(|x| x.as_str()) == Some("function") && t.get("function").is_some() {
            out.push(t.clone());
        } else if let Some(f) = t.get("function") {
            out.push(json!({"type": "function", "function": f}));
        } else if let Some(inp_schema) = t.get("input_schema") {
            // Anthropic tool format -> OpenAI function schema
            let mut fn_obj = Map::new();
            if let Some(n) = t.get("name") {
                fn_obj.insert("name".to_string(), n.clone());
            }
            if let Some(d) = t.get("description") {
                fn_obj.insert("description".to_string(), d.clone());
            }
            fn_obj.insert("parameters".to_string(), inp_schema.clone());
            out.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
        } else if t.is_object() {
            out.push(json!({"type": "function", "function": t}));
        }
    }
    out
}

fn reorder_tool_results(msgs: Vec<Qwen4Message>) -> Vec<Qwen4Message> {
    let mut out = Vec::with_capacity(msgs.len());
    let mut id_index: Vec<(String, usize)> = Vec::new();
    let mut i = 0usize;
    while i < msgs.len() {
        let role = msgs[i].role.as_str();
        if role == "assistant" {
            id_index.clear();
            for (pos, tc) in msgs[i].tool_calls.iter().enumerate() {
                if let Some(id) = &tc.id {
                    if !id_index.iter().any(|(k, _)| k == id) {
                        id_index.push((id.clone(), pos));
                    }
                }
            }
            out.push(msgs[i].clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(msgs[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        let mut run: Vec<(Option<usize>, usize, Qwen4Message)> = Vec::new();
        let mut unresolved = false;
        while i < msgs.len() && msgs[i].role == "tool" {
            let off = i - start;
            let matched = msgs[i]
                .tool_call_id
                .as_ref()
                .and_then(|cid| id_index.iter().find(|(k, _)| k == cid).map(|(_, p)| *p));
            // Template sorts text-only tool-result runs; media-bearing runs keep input order.
            let has_media = msgs[i]
                .content
                .iter()
                .any(|part| !matches!(part, Qwen4ContentPart::Text(_)));
            if matched.is_none() || has_media {
                unresolved = true;
            }
            run.push((matched, off, msgs[i].clone()));
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(p, off, _)| (p.unwrap_or(usize::MAX), *off));
        }
        for (_, _, m) in run {
            out.push(m);
        }
    }
    out
}

pub(crate) fn render_content_parts(segs: &mut Vec<EncodeSegment>, parts: &[Qwen4ContentPart], image_sentinel: bool) {
    for part in parts {
        match part {
            Qwen4ContentPart::Text(t) => dt(segs, t),
            // Real image placeholders are scaffolding, not user data: keep them out of
            // `guard_data_segment` so literal sentinel text in user content can be escaped
            // without touching genuine image slots.
            Qwen4ContentPart::Image if image_sentinel => sp(segs, crate::IMAGE_SENTINEL),
            Qwen4ContentPart::Image => sp(segs, &format!("{VISION_START}{IMAGE_PAD}{VISION_END}")),
            Qwen4ContentPart::Video => sp(segs, &format!("{VISION_START}{VIDEO_PAD}{VISION_END}")),
            Qwen4ContentPart::Audio => sp(segs, &format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")),
        }
    }
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
    sp(
        segs,
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for t in tools_norm {
        dt(segs, &serde_json::to_string(t).unwrap_or_default());
        sp(segs, "\n");
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    sp(segs, &format!("{TOOL_CALL_O}\n"));
    dt(
        segs,
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    );
    sp(segs, TOOL_CALL_C);
}

#[derive(Default)]
struct SegMarks {
    base_end_seg: Option<usize>,
    first_turn_end_seg: Option<usize>,
    last_asst_end_seg: Option<usize>,
    cache_control_segs: Vec<usize>,
}

/// Build the exact `EncodeSegment` sequence matching `Qwen4ChatEncoder.encode`.
pub fn encode_qwen4_segments(
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
) -> (Vec<EncodeSegment>, &'static str) {
    let (segs, effort, _) = encode_qwen4_segments_impl(
        messages,
        tools,
        add_generation_prompt,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        false,
    );
    (segs, effort)
}

fn encode_qwen4_segments_impl(
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
    image_sentinel: bool,
) -> (Vec<EncodeSegment>, &'static str, SegMarks) {
    let effort = normalize_qwen4_effort(enable_thinking, reasoning_effort);
    let mut msgs = messages.to_vec();

    if !preserve_thinking {
        if let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") {
            for m in &mut msgs[..last_user] {
                if m.role == "assistant" {
                    m.reasoning_content = None;
                }
            }
        }
    }
    msgs = reorder_tool_results(msgs);

    let tools_norm = normalize_tools(tools);
    msgs.insert(
        0,
        Qwen4Message {
            role: "system".to_string(),
            content: vec![Qwen4ContentPart::Text(format!("Reasoning effort is set to {effort}."))],
            ..Default::default()
        },
    );
    let tools_target = if !tools_norm.is_empty() { Some(0usize) } else { None };

    let mut marks = SegMarks::default();
    let mut in_leading_system = true;
    let last_asst_idx = msgs.iter().rposition(|m| m.role == "assistant");

    let mut segs = Vec::with_capacity(msgs.len() * 6 + 8);
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                sp(&mut segs, &format!("{IM_START}system\n"));
                let mut content_segs = Vec::new();
                render_content_parts(&mut content_segs, &m.content, image_sentinel);
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                if tools_target == Some(i) {
                    if has_text {
                        sp(&mut segs, "\n\n");
                    }
                    render_tools_block(&mut segs, &tools_norm);
                }
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "user" => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_content_parts(&mut segs, &m.content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "tool" => {
                sp(&mut segs, &format!("{IM_START}tool\n"));
                render_content_parts(&mut segs, &m.content, image_sentinel);
                sp(&mut segs, &format!("\n{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut segs, &format!("{IM_START}assistant\n"));
                let mut content_block = Vec::new();
                render_content_parts(&mut content_block, &m.content, image_sentinel);
                for seg in &mut content_block {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_start().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                for seg in content_block.iter_mut().rev() {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_end().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }

                let reasoning_text = m.reasoning_content.as_deref().unwrap_or("").trim();
                sp(&mut segs, THINK_O);
                dt(&mut segs, reasoning_text);
                sp(&mut segs, THINK_C);

                for seg in content_block {
                    if !seg.text.is_empty() {
                        segs.push(seg);
                    }
                }
                for tc in &m.tool_calls {
                    let mut body = String::new();
                    body.push_str("<function=");
                    body.push_str(&tc.name);
                    body.push_str(">\n");
                    for (k, v) in &tc.arguments {
                        body.push_str("<parameter=");
                        body.push_str(k);
                        body.push_str(">\n");
                        body.push_str(&as_text(v));
                        body.push_str("\n</parameter>\n");
                    }
                    body.push_str("</function>\n");
                    sp(&mut segs, &format!("{TOOL_CALL_O}\n"));
                    dt(&mut segs, &body);
                    sp(&mut segs, TOOL_CALL_C);
                }
                sp(&mut segs, IM_END);
                sp(&mut segs, "\n");
            }
            _ => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_content_parts(&mut segs, &m.content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
        }
        let seg_end = segs.len();
        if in_leading_system && m.role == "system" {
            marks.base_end_seg = Some(seg_end);
        } else {
            in_leading_system = false;
            if marks.first_turn_end_seg.is_none() {
                marks.first_turn_end_seg = Some(seg_end);
            }
        }
        if Some(i) == last_asst_idx && i + 1 < msgs.len() {
            marks.last_asst_end_seg = Some(seg_end);
        }
        if m.cache_control {
            marks.cache_control_segs.push(seg_end);
        }
    }

    if add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == "off" {
            sp(&mut segs, THINK_C);
        }
    }
    (segs, effort, marks)
}

pub fn render_qwen4_tokens(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, &'static str)> {
    render_qwen4_tokens_with_preserve(tok, messages, tools, enable_thinking, reasoning_effort, true)
}

pub fn render_qwen4_tokens_with_preserve(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
) -> Result<(Vec<u32>, &'static str)> {
    let (ids, effort, _) = render_qwen4_tokens_with_hints(
        tok,
        messages,
        tools,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
    )?;
    Ok((ids, effort))
}

pub fn render_qwen4_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
) -> Result<(Vec<u32>, &'static str, prefix_cache::PromptHints)> {
    let (segs, effort, marks) = encode_qwen4_segments_impl(
        messages,
        tools,
        true,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        false,
    );
    let mut ids = Vec::new();
    let mut base_end = None;
    let mut first_turn_end = None;
    let mut breakpoints = Vec::new();
    for (si, s) in segs.iter().enumerate() {
        ids.extend(tok.tokenize_segment(&s.text, s.allow_special)?);
        let seg_after = si + 1;
        if marks.base_end_seg == Some(seg_after) {
            base_end = Some(ids.len());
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
        // not a bare ~11-token `"Reasoning effort is set to X."` header.
        base_end: base_end.filter(|&b| b >= 64),
        pre_gen_end: None,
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
    Ok((ids, effort, hints))
}

/// Render the Qwen4 prompt as a string with one `IMAGE_SENTINEL` per image part so the
/// multimodal pipeline (`split_prompt_with_images`) can attach `<|vision_start|>` / `<|vision_end|>`
/// around the encoded image embeddings.
pub fn render_qwen4_string_with_images(
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
) -> (String, &'static str) {
    let (segs, effort, _) = encode_qwen4_segments_impl(
        messages,
        tools,
        true,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        true,
    );
    let s: String = segs
        .into_iter()
        .map(|seg| if seg.allow_special { seg.text } else { crate::guard_data_segment(seg.text) })
        .collect();
    (s, effort)
}

pub fn render_qwen4_simple_string(
    system: Option<&str>,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
) -> String {
    let mut rich = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        if !sys.is_empty() {
            rich.push(Qwen4Message {
                role: "system".to_string(),
                content: vec![Qwen4ContentPart::Text(sys.to_string())],
                ..Default::default()
            });
        }
    }
    for (role, content) in messages {
        rich.push(Qwen4Message {
            role: role.clone(),
            content: vec![Qwen4ContentPart::Text(content.clone())],
            ..Default::default()
        });
    }
    let (segs, _) = encode_qwen4_segments(&rich, None, true, None, reasoning_effort, true);
    segs.into_iter().map(|s| s.text).collect()
}

/// Parse one XML-ish `<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>` tool-call body.
pub fn parse_tool_call_markup(raw: &str) -> Option<(String, Map<String, Value>)> {
    let s = raw.trim_start_matches(['\r', '\n']);
    let rest = s.strip_prefix("<function=")?;
    let nl = rest.find('>')?;
    let name = rest[..nl].trim().to_string();
    let after_header = rest[nl + 1..]
        .strip_prefix("\r\n")
        .or_else(|| rest[nl + 1..].strip_prefix('\n'))
        .unwrap_or(&rest[nl + 1..]);
    let close_fn = after_header.rfind("</function>")?;
    let body = &after_header[..close_fn];

    let mut args = Map::new();
    let mut cur = body;
    while let Some(p_idx) = cur.find("<parameter=") {
        let after_p = &cur[p_idx + "<parameter=".len()..];
        let Some(gt) = after_p.find('>') else { break };
        let key = after_p[..gt].to_string();
        let after_gt = &after_p[gt + 1..];
        let val_start = after_gt
            .strip_prefix("\r\n")
            .or_else(|| after_gt.strip_prefix('\n'))
            .unwrap_or(after_gt);
        let Some(end_tag) = parameter_close(val_start) else { break };
        let raw_val = val_start[..end_tag]
            .strip_suffix("\r\n")
            .or_else(|| val_start[..end_tag].strip_suffix('\n'))
            .unwrap_or(&val_start[..end_tag]);
        // The template renders string arguments raw/unquoted and non-strings as JSON, so
        // JSON-first decoding with a string fallback is the only inverse; a string value
        // that looks like JSON (e.g. "42") is inherently ambiguous and decodes as JSON.
        let parsed_val = serde_json::from_str::<Value>(raw_val).unwrap_or_else(|_| Value::String(raw_val.to_string()));
        args.insert(key, parsed_val);
        cur = &val_start[end_tag + "</parameter>".len()..];
    }
    Some((name, args))
}

/// Byte offset of the `</parameter>` that closes the block starting at `val`.
///
/// The encoder writes parameter values raw and unescaped, so a value may legitimately contain
/// `<parameter=...>` and `</parameter>` (a document quoting the tool-call format, say). Taking
/// the first literal close truncates the value there and then rescans its tail as further
/// parameters, injecting keys the model never emitted. The encoder emits every block as
/// `<parameter=K>\nVALUE\n</parameter>\n`, so the real close is the first candidate followed by
/// a newline and then either the next `<parameter=` header or the end of the body.
pub(crate) fn parameter_close(val: &str) -> Option<usize> {
    const CLOSE: &str = "</parameter>";
    let mut from = 0usize;
    while let Some(rel) = val[from..].find(CLOSE) {
        let i = from + rel;
        let after = &val[i + CLOSE.len()..];
        // The block ends the body, or the next block starts after the closing newline (and any
        // blank lines). A literal `</parameter>` immediately followed by `<parameter=` (no
        // newline) is value text, not a block boundary.
        if after.trim().is_empty() {
            return Some(i);
        }
        if let Some(rest) = after.strip_prefix("\r\n").or_else(|| after.strip_prefix('\n')) {
            if rest.trim_start().starts_with("<parameter=") {
                return Some(i);
            }
        }
        from = i + CLOSE.len();
    }
    None
}

/// Parse generated assistant token IDs for the shared Qwen4 / Qwen3.x tool protocol (where
/// `<think>` was already prefilled in the prompt when `thinking_prefilled_open == true`) into
/// `(reasoning_content, content, tool_calls)`. Tool-call parsing is all-or-nothing on
/// `Tokenizer::qwen_tool_call_ids()`: without both IDs the literal markup stays content.
pub fn parse_qwen4_generated_ids(
    tok: &Tokenizer,
    gen_ids: &[u32],
    thinking_prefilled_open: bool,
) -> ParsedAssistantResponse {
    parse_with_content_range(tok, gen_ids, thinking_prefilled_open).0
}

/// Use the same token boundaries for buffered text and its optional scores.
pub(crate) fn parse_with_content_range(
    tok: &Tokenizer,
    gen_ids: &[u32],
    thinking_prefilled_open: bool,
) -> (ParsedAssistantResponse, std::ops::Range<usize>) {
    let id_think_o = tok.special_id(THINK_O);
    let id_think_c = tok.special_id(THINK_C);
    // All-or-nothing tool-call capability: a tokenizer without both protocol IDs must keep
    // tool-call markup as ordinary content (neither truncate content nor enter the tool parser).
    let (id_tc_o, id_tc_c) = match tok.qwen_tool_call_ids() {
        Some((open, close)) => (Some(open), Some(close)),
        None => (None, None),
    };
    let id_im_end = tok.special_id(IM_END);
    let id_eot = tok.special_id("<|endoftext|>");

    let end = gen_ids
        .iter()
        .position(|&t| Some(t) == id_im_end || Some(t) == id_eot)
        .unwrap_or(gen_ids.len());
    let ids = &gen_ids[..end];

    let mut pos = 0usize;
    let mut reasoning_content = None;
    if thinking_prefilled_open {
        if let Some(close_idx) = ids.iter().position(|&t| Some(t) == id_think_c) {
            reasoning_content = Some(tok.decode(&ids[..close_idx]).unwrap_or_default());
            pos = close_idx + 1;
        } else {
            // Generation hit max_tokens inside thinking block before `</think>`
            reasoning_content = Some(tok.decode(ids).unwrap_or_default());
            return (ParsedAssistantResponse {
                reasoning_content,
                content: None,
                tool_calls: Vec::new(),
            }, 0..0);
        }
    } else if !ids.is_empty() && Some(ids[0]) == id_think_o {
        if let Some(close_rel) = ids[1..].iter().position(|&t| Some(t) == id_think_c) {
            let close_idx = 1 + close_rel;
            reasoning_content = Some(tok.decode(&ids[1..close_idx]).unwrap_or_default());
            pos = close_idx + 1;
        } else {
            // Generation hit max_tokens inside a self-opened thinking block before `</think>`.
            reasoning_content = Some(tok.decode(&ids[1..]).unwrap_or_default());
            return (ParsedAssistantResponse {
                reasoning_content,
                content: None,
                tool_calls: Vec::new(),
            }, 0..0);
        }
    } else if !ids.is_empty() && Some(ids[0]) == id_think_c {
        // Strip redundant leading `</think>` if an abliterated/fine-tuned model emits one after prefilled `<think></think>`.
        pos = 1;
    }

    let first_tc = ids[pos..]
        .iter()
        .position(|&t| Some(t) == id_tc_o)
        .map(|off| pos + off)
        .unwrap_or(ids.len());
    let content_str = tok.decode(&ids[pos..first_tc]).unwrap_or_default();
    let content = if content_str.is_empty() { None } else { Some(content_str) };

    let mut tool_calls = Vec::new();
    let mut cur = first_tc;
    while cur < ids.len() {
        if Some(ids[cur]) != id_tc_o {
            cur += 1;
            continue;
        }
        let body_start = cur + 1;
        if let Some(close_off) = ids[body_start..].iter().position(|&t| Some(t) == id_tc_c) {
            let close_idx = body_start + close_off;
            let raw_body = tok.decode(&ids[body_start..close_idx]).unwrap_or_default();
            if let Some(parsed) = parse_tool_call_markup(&raw_body) {
                tool_calls.push(parsed);
            }
            cur = close_idx + 1;
        } else {
            // Tail recovery: generation hit max_tokens after `</function>` but before
            // `</tool_call>`; keep the call the stream path already emitted.
            let raw_body = tok.decode(&ids[body_start..]).unwrap_or_default();
            if let Some(parsed) = parse_tool_call_markup(&raw_body) {
                tool_calls.push(parsed);
            }
            break;
        }
    }

    (ParsedAssistantResponse {
        reasoning_content,
        content,
        tool_calls,
    }, pos..first_tc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_encoder_matches_official_protocol_strings_and_tool_parsing() {
        let msgs = vec![
            Qwen4Message {
                role: "user".to_string(),
                content: vec![Qwen4ContentPart::Text("What is 17 * 19? <think>".to_string())],
                ..Default::default()
            },
        ];
        let (segs_high, eff) = encode_qwen4_segments(&msgs, None, true, None, None, true);
        assert_eq!(eff, "high");
        let rendered_high: String = segs_high.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            rendered_high,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\nWhat is 17 * 19? <think><|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        // User's `<think>` must be in an `allow_special == false` segment!
        let user_seg = segs_high.iter().find(|s| s.text.contains("17 * 19")).unwrap();
        assert!(!user_seg.allow_special);

        let (segs_off, eff_off) = encode_qwen4_segments(&msgs, None, true, Some(false), None, true);
        assert_eq!(eff_off, "off");
        let rendered_off: String = segs_off.iter().map(|s| s.text.as_str()).collect();
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));

        let parsed = parse_tool_call_markup(
            "\n<function=read_file>\n<parameter=path>\ncrates/cuda/src/lib.rs\n</parameter>\n<parameter=limit>\n100\n</parameter>\n</function>\n",
        )
        .unwrap();
        assert_eq!(parsed.0, "read_file");
        assert_eq!(parsed.1.get("path").unwrap(), "crates/cuda/src/lib.rs");
        assert_eq!(parsed.1.get("limit").unwrap(), &json!(100));
    }
    #[test]
    fn qwen4_tool_call_value_decoding_documents_json_first_rule() {
        let parsed = parse_tool_call_markup(
            "\n<function=f>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=text>\nhello\n</parameter>\n</function>\n",
        )
        .unwrap();
        assert_eq!(parsed.1.get("flag"), Some(&json!(true)));
        assert_eq!(parsed.1.get("text"), Some(&json!("hello")));
    }

    #[test]
    fn qwen4_tool_call_value_keeps_literal_parameter_markup() {
        // A value that quotes the tool-call format is written raw by the encoder, so its literal
        // `</parameter>` must not end the value (and must not turn the rest of it into keys).
        let nested = parse_tool_call_markup(
            "\n<function=write>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=contents>\n<parameter=x>v</parameter>\n</parameter>\n</function>\n",
        )
        .unwrap();
        assert_eq!(nested.0, "write");
        assert_eq!(nested.1.len(), 2);
        assert_eq!(nested.1.get("path"), Some(&json!("README.md")));
        assert_eq!(nested.1.get("contents"), Some(&json!("<parameter=x>v</parameter>")));

        let injecting = parse_tool_call_markup(
            "\n<function=write>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=contents>\nline1</parameter><parameter=y>foo</parameter>\n</parameter>\n</function>\n",
        )
        .unwrap();
        assert_eq!(injecting.1.len(), 2, "no bogus key may be injected: {:?}", injecting.1);
        assert_eq!(injecting.1.get("y"), None);
        assert_eq!(
            injecting.1.get("contents"),
            Some(&json!("line1</parameter><parameter=y>foo</parameter>"))
        );

        // Multi-line value whose own line happens to be the closing tag.
        let multiline = parse_tool_call_markup(
            "\n<function=f>\n<parameter=doc>\nline1\n</parameter>\nline2\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n",
        )
        .unwrap();
        assert_eq!(multiline.1.len(), 2);
        assert_eq!(multiline.1.get("doc"), Some(&json!("line1\n</parameter>\nline2")));
        assert_eq!(multiline.1.get("n"), Some(&json!(7)));

        // A body whose last block has no trailing newline still closes at its `</parameter>`.
        let tight = parse_tool_call_markup("\n<function=f>\n<parameter=a>\nx\n</parameter></function>\n").unwrap();
        assert_eq!(tight.1.len(), 1);
        assert_eq!(tight.1.get("a"), Some(&json!("x")));
    }

    #[test]
    fn qwen4_image_sentinel_and_preserve_thinking_options() {
        let msgs_with_img = vec![
            Qwen4Message {
                role: "user".to_string(),
                content: vec![
                    Qwen4ContentPart::Text("look ".to_string()),
                    Qwen4ContentPart::Image,
                ],
                ..Default::default()
            },
        ];
        let tools = json!([{"type": "function", "function": {
            "name": "read", "description": "Read a file", "parameters": {"type": "object"}
        }}]);
        let (s, eff) = render_qwen4_string_with_images(&msgs_with_img, Some(&tools), None, Some("high"), true);
        assert_eq!(eff, "high");
        assert!(s.contains("Reasoning effort is set to high."));
        assert!(s.contains("# Tools"));
        assert!(s.contains(crate::IMAGE_SENTINEL));
        assert!(!s.contains("<|vision_start|>"));
        assert!(s.ends_with("<|im_start|>assistant\n<think>"));

        // Text rendering keeps the canonical vision placeholder.
        let (segs, _) = encode_qwen4_segments(&msgs_with_img, None, true, None, Some("high"), true);
        let txt: String = segs.iter().map(|x| x.text.as_str()).collect();
        assert!(txt.contains("<|vision_start|><|image_pad|><|vision_end|>"));

        let msgs = vec![
            Qwen4Message {
                role: "assistant".to_string(),
                reasoning_content: Some("old-thought".to_string()),
                content: vec![Qwen4ContentPart::Text("old-answer".to_string())],
                ..Default::default()
            },
            Qwen4Message {
                role: "user".to_string(),
                content: vec![Qwen4ContentPart::Text("next".to_string())],
                ..Default::default()
            },
        ];
        let (segs_keep, _) = encode_qwen4_segments(&msgs, None, true, None, Some("high"), true);
        let keep: String = segs_keep.iter().map(|x| x.text.as_str()).collect();
        assert!(keep.contains("old-thought"));
        let (segs_drop, _) = encode_qwen4_segments(&msgs, None, true, None, Some("high"), false);
        let drop: String = segs_drop.iter().map(|x| x.text.as_str()).collect();
        assert!(!drop.contains("old-thought"));
        assert!(drop.contains("old-answer"));
    }

    #[test]
    fn qwen4_malformed_tool_arguments_emit_no_empty_parameter() {
        let msgs_val = json!([
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "not-json"}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"README.md\"}"}}
            ]}
        ]);
        let msgs = parse_rich_messages(None, &msgs_val);
        assert!(msgs[0].tool_calls[0].arguments.is_empty());
        assert_eq!(msgs[1].tool_calls[0].arguments[0].0, "path");
        let (segs, _) = encode_qwen4_segments(&msgs, None, true, None, Some("high"), true);
        let txt: String = segs.iter().map(|x| x.text.as_str()).collect();
        assert!(!txt.contains("<parameter=>"));
        assert!(txt.contains("<parameter=path>"));
    }

    #[test]
    fn qwen4_tool_call_id_has_no_id_fallback() {
        let msgs_val = json!([
            {"role": "tool", "id": "call_1", "content": "result"}
        ]);
        let msgs = parse_rich_messages(None, &msgs_val);
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].tool_call_id.is_none());
    }

    #[test]
    fn qwen4_media_tool_results_keep_input_order() {
        let assistant = Qwen4Message {
            role: "assistant".to_string(),
            tool_calls: vec![
                Qwen4ToolCall { id: Some("a".to_string()), name: "f".to_string(), arguments: vec![] },
                Qwen4ToolCall { id: Some("b".to_string()), name: "f".to_string(), arguments: vec![] },
            ],
            ..Default::default()
        };
        let tool_b_text = Qwen4Message {
            role: "tool".to_string(),
            content: vec![Qwen4ContentPart::Text("B".to_string())],
            tool_call_id: Some("b".to_string()),
            ..Default::default()
        };
        let tool_a_text = Qwen4Message {
            role: "tool".to_string(),
            content: vec![Qwen4ContentPart::Text("A".to_string())],
            tool_call_id: Some("a".to_string()),
            ..Default::default()
        };
        let sorted = reorder_tool_results(vec![
            assistant.clone(),
            tool_b_text.clone(),
            tool_a_text.clone(),
        ]);
        assert_eq!(sorted[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(sorted[2].tool_call_id.as_deref(), Some("b"));

        let tool_b_media = Qwen4Message {
            role: "tool".to_string(),
            content: vec![Qwen4ContentPart::Image],
            tool_call_id: Some("b".to_string()),
            ..Default::default()
        };
        let unsorted = reorder_tool_results(vec![assistant, tool_b_media, tool_a_text]);
        assert_eq!(unsorted[1].tool_call_id.as_deref(), Some("b"));
        assert_eq!(unsorted[2].tool_call_id.as_deref(), Some("a"));
    }

    #[test]
    fn qwen4_input_image_and_tool_result_image_parts_are_kept() {
        let msgs_val = json!([
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "shot", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "before"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "after"}
                ]}
            ]}
        ]);
        let msgs = parse_rich_messages(None, &msgs_val);
        assert_eq!(msgs[0].content.len(), 2);
        assert!(matches!(msgs[0].content[1], Qwen4ContentPart::Image));
        assert_eq!(msgs[2].role, "tool");
        assert!(matches!(msgs[2].content[0], Qwen4ContentPart::Text(_)));
        assert!(matches!(msgs[2].content[1], Qwen4ContentPart::Image));
        assert!(matches!(msgs[2].content[2], Qwen4ContentPart::Text(_)));
        let (s, _) = render_qwen4_string_with_images(&msgs, None, None, Some("high"), true);
        assert_eq!(s.matches(crate::IMAGE_SENTINEL).count(), 2);
    }
}
