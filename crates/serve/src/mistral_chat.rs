//! Mistral 5 (`NemoChonk`, Tekken v15) canonical chat-protocol encoder and token-ID response parser.
//!
//! Mirrors `mistral-common` `InstructTokenizerV15`:
//! - BOS: `<s>`
//! - system prompt: `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
//! - tool declarations: `[AVAILABLE_TOOLS][{"type":"function","function":{...}}][/AVAILABLE_TOOLS]`
//! - model settings: `[MODEL_SETTINGS]{"reasoning_effort": "low"|"high"|"max"}[/MODEL_SETTINGS]`
//! - user turns: `[INST]...[/INST]`
//! - assistant turns: optional `[THINK]...[/THINK]` + content + optional `[TOOL_CALLS]name[ARGS]{...}` + `</s>`
//! - tool results: `[TOOL_RESULTS]...[/TOOL_RESULTS]`

use crate::inkling_chat::{EncodeSegment, InklingMessage, ParsedAssistantResponse};
use anyhow::Result;
use serde_json::{json, Map, Value};
use tokenizer::Tokenizer;

pub const BOS_S: &str = "<s>";
pub const EOS_S: &str = "</s>";
pub const INST_O: &str = "[INST]";
pub const INST_C: &str = "[/INST]";
pub const SYS_O: &str = "[SYSTEM_PROMPT]";
pub const SYS_C: &str = "[/SYSTEM_PROMPT]";
pub const TOOLS_O: &str = "[AVAILABLE_TOOLS]";
pub const TOOLS_C: &str = "[/AVAILABLE_TOOLS]";
pub const SETTINGS_O: &str = "[MODEL_SETTINGS]";
pub const SETTINGS_C: &str = "[/MODEL_SETTINGS]";
pub const THINK_O: &str = "[THINK]";
pub const THINK_C: &str = "[/THINK]";
pub const TOOL_CALLS_S: &str = "[TOOL_CALLS]";
pub const CALL_ID_S: &str = "[CALL_ID]";
pub const ARGS_S: &str = "[ARGS]";
pub const TOOL_RESULTS_O: &str = "[TOOL_RESULTS]";
pub const TOOL_RESULTS_C: &str = "[/TOOL_RESULTS]";

/// Map request `reasoning_effort` onto `(mistral_effort_setting, prefill_closed_think)`:
/// - `"low" | "minimal"` -> `("low", false)`
/// - `"xhigh" | "max"` -> `("max", false)`
/// - `"none" | "off" | "0" | "0.0"` -> `("low", true)` (prefills `[THINK][/THINK]` for direct response)
/// - `None | "medium" | "high" | _` -> `("high", false)` (`NemoChonk` default is `"high"`).
pub fn mistral_effort_setting(effort: Option<&str>) -> (&'static str, bool) {
    match effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "off" | "0" | "0.0") => ("low", true),
        Some("low" | "minimal") => ("low", false),
        Some("xhigh" | "max") => ("max", false),
        _ => ("high", false),
    }
}

/// Format a `serde_json::Value` with exact Python `json.dumps` spacing (`": "` and `", "`).
pub fn format_python_json(v: &Value) -> String {
    fn write_val(v: &Value, out: &mut String) {
        match v {
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                out.push_str(&serde_json::to_string(v).unwrap_or_default());
            }
            Value::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_val(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (k, val)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push_str(": ");
                    write_val(val, out);
                }
                out.push('}');
            }
        }
    }
    let mut s = String::with_capacity(256);
    write_val(v, &mut s);
    s
}

fn normalize_v15_tools(tools: Option<&Value>) -> Option<String> {
    let Some(Value::Array(arr)) = tools else {
        return None;
    };
    let mut out = String::from("[");
    let mut count = 0usize;
    for t in arr {
        let (fn_obj, ty) = if let Some(f) = t.get("function") {
            (f, t.get("type").and_then(|x| x.as_str()).unwrap_or("function"))
        } else {
            (t, "function")
        };
        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let params = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        if count > 0 {
            out.push_str(", ");
        }
        // Preserve exact `mistral-common` key order (`type`, `function` -> `name`, `description`, `parameters`)
        // regardless of `serde_json::Map`'s alphabetical BTreeMap key ordering!
        out.push_str("{\"type\": ");
        out.push_str(&serde_json::to_string(ty).unwrap_or_default());
        out.push_str(", \"function\": {\"name\": ");
        out.push_str(&serde_json::to_string(name).unwrap_or_default());
        out.push_str(", \"description\": ");
        out.push_str(&serde_json::to_string(desc).unwrap_or_default());
        out.push_str(", \"parameters\": ");
        out.push_str(&format_python_json(&params));
        out.push_str("}}");
        count += 1;
    }
    if count == 0 {
        None
    } else {
        out.push(']');
        Some(out)
    }
}

/// Build anti-injection `EncodeSegment`s for a Mistral Tekken v15 chat prompt.
pub fn build_mistral_v15_segments(
    messages: &[InklingMessage],
    tools: Option<&Value>,
    effort: Option<&str>,
) -> Vec<EncodeSegment> {
    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(messages.len() * 4 + 8);
    let push_ctrl = |segs: &mut Vec<EncodeSegment>, s: &str| {
        segs.push(EncodeSegment {
            text: s.to_string(),
            allow_special: true,
        });
    };
    let push_data = |segs: &mut Vec<EncodeSegment>, s: &str| {
        if !s.is_empty() {
            segs.push(EncodeSegment {
                text: s.to_string(),
                allow_special: false,
            });
        }
    };

    push_ctrl(&mut segs, BOS_S);

    // Aggregate leading/all system & developer messages at the front (`_DEFAULT_JOIN_STR = "\n\n"`).
    let mut sys_parts: Vec<&str> = Vec::new();
    for m in messages {
        if matches!(m.role.as_str(), "system" | "developer") {
            if let Some(c) = m.content.as_deref().filter(|s| !s.is_empty()) {
                sys_parts.push(c);
            }
        }
    }
    if !sys_parts.is_empty() {
        push_ctrl(&mut segs, SYS_O);
        push_data(&mut segs, &sys_parts.join("\n\n"));
        push_ctrl(&mut segs, SYS_C);
    }

    if let Some(tools_json) = normalize_v15_tools(tools) {
        push_ctrl(&mut segs, TOOLS_O);
        push_data(&mut segs, &tools_json);
        push_ctrl(&mut segs, TOOLS_C);
    }

    let (eff_str, prefill_closed_think) = mistral_effort_setting(effort);
    push_ctrl(&mut segs, SETTINGS_O);
    // Exact Python `json.dumps({"reasoning_effort": eff_str})` spacing (`": "`).
    push_data(&mut segs, &format!("{{\"reasoning_effort\": \"{eff_str}\"}}"));
    push_ctrl(&mut segs, SETTINGS_C);

    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].role.as_str();
        if matches!(role, "system" | "developer") {
            i += 1;
            continue;
        }
        if role == "user" {
            let mut parts: Vec<&str> = Vec::new();
            while i < messages.len() {
                let r = messages[i].role.as_str();
                if matches!(r, "system" | "developer") {
                    i += 1;
                    continue;
                }
                if r != "user" {
                    break;
                }
                if let Some(c) = messages[i].content.as_deref().filter(|s| !s.is_empty()) {
                    parts.push(c);
                }
                i += 1;
            }
            push_ctrl(&mut segs, INST_O);
            push_data(&mut segs, &parts.join("\n\n"));
            push_ctrl(&mut segs, INST_C);
        } else if role == "assistant" {
            let m = &messages[i];
            if let Some(rc) = m.reasoning_content.as_deref().filter(|s| !s.is_empty()) {
                push_ctrl(&mut segs, THINK_O);
                push_data(&mut segs, rc);
                push_ctrl(&mut segs, THINK_C);
            }
            if let Some(c) = m.content.as_deref().filter(|s| !s.is_empty()) {
                push_data(&mut segs, c);
            }
            for tc in &m.tool_calls {
                push_ctrl(&mut segs, TOOL_CALLS_S);
                push_data(&mut segs, &tc.name);
                push_ctrl(&mut segs, ARGS_S);
                let args_s = Value::Object(tc.arguments.clone()).to_string();
                push_data(&mut segs, &args_s);
            }
            push_ctrl(&mut segs, EOS_S);
            i += 1;
        } else if role == "tool" {
            push_ctrl(&mut segs, TOOL_RESULTS_O);
            if let Some(c) = messages[i].content.as_deref() {
                push_data(&mut segs, c);
            }
            push_ctrl(&mut segs, TOOL_RESULTS_C);
            i += 1;
        } else {
            push_ctrl(&mut segs, INST_O);
            if let Some(c) = messages[i].content.as_deref() {
                push_data(&mut segs, c);
            }
            push_ctrl(&mut segs, INST_C);
            i += 1;
        }
    }

    if prefill_closed_think {
        push_ctrl(&mut segs, THINK_O);
        push_ctrl(&mut segs, THINK_C);
    }

    segs
}

pub fn render_mistral_v15_tokens(
    tok: &Tokenizer,
    messages: &[InklingMessage],
    tools: Option<&Value>,
    effort: Option<&str>,
) -> Result<Vec<u32>> {
    let segs = build_mistral_v15_segments(messages, tools, effort);
    let mut ids = Vec::new();
    for seg in &segs {
        let mut part = tok.tokenize_segment(&seg.text, seg.allow_special)?;
        ids.append(&mut part);
    }
    Ok(ids)
}

pub fn render_mistral_v15_string(
    messages: &[InklingMessage],
    tools: Option<&Value>,
    effort: Option<&str>,
) -> String {
    let segs = build_mistral_v15_segments(messages, tools, effort);
    let total: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

pub fn render_mistral_v15_simple(
    system: Option<&str>,
    messages: &[(String, String)],
    effort: Option<&str>,
) -> String {
    let mut rich = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system.filter(|s| !s.is_empty()) {
        rich.push(InklingMessage {
            role: "system".to_string(),
            content: Some(sys.to_string()),
            ..Default::default()
        });
    }
    for (role, content) in messages {
        rich.push(InklingMessage {
            role: role.clone(),
            content: Some(content.clone()),
            ..Default::default()
        });
    }
    render_mistral_v15_string(&rich, None, effort)
}

pub fn parse_mistral_tool_args(raw: &str) -> Map<String, Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Map::new();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(m)) => m,
        _ => {
            let mut m = Map::new();
            m.insert("_raw".to_string(), Value::String(trimmed.to_string()));
            m
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MistralBlock {
    Reasoning,
    Content,
    ToolName,
    ToolCallId,
    ToolArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MistralStep {
    Skip,
    Done,
    Reasoning,
    ReasoningEnd,
    Content,
    ToolName,
    ToolStart,
    ToolBody,
    /// Current `[ARGS]{...}` ended because a parallel `[TOOL_CALLS]` began immediately.
    ToolEndAndNext,
}

pub struct MistralPhase {
    id_eos: Option<u32>,
    id_think_o: Option<u32>,
    id_think_c: Option<u32>,
    id_tool_calls: Option<u32>,
    id_call_id: Option<u32>,
    id_args: Option<u32>,
    state: MistralBlock,
}

impl MistralPhase {
    pub fn new(tok: &Tokenizer, thinking_open: bool) -> Self {
        Self {
            id_eos: tok.special_id(EOS_S),
            id_think_o: tok.special_id(THINK_O),
            id_think_c: tok.special_id(THINK_C),
            id_tool_calls: tok.special_id(TOOL_CALLS_S),
            id_call_id: tok.special_id(CALL_ID_S),
            id_args: tok.special_id(ARGS_S),
            state: if thinking_open {
                MistralBlock::Reasoning
            } else {
                MistralBlock::Content
            },
        }
    }

    pub fn state(&self) -> MistralBlock {
        self.state
    }

    pub fn step(&mut self, t: u32) -> MistralStep {
        if Some(t) == self.id_eos {
            return MistralStep::Done;
        }
        use MistralBlock::*;
        match self.state {
            Reasoning => {
                if Some(t) == self.id_think_c {
                    self.state = Content;
                    MistralStep::ReasoningEnd
                } else if Some(t) == self.id_tool_calls {
                    self.state = ToolName;
                    MistralStep::Skip
                } else {
                    MistralStep::Reasoning
                }
            }
            Content => {
                if Some(t) == self.id_think_o {
                    self.state = Reasoning;
                    MistralStep::Skip
                } else if Some(t) == self.id_think_c {
                    MistralStep::Skip
                } else if Some(t) == self.id_tool_calls {
                    self.state = ToolName;
                    MistralStep::Skip
                } else {
                    MistralStep::Content
                }
            }
            ToolName => {
                if Some(t) == self.id_call_id {
                    self.state = ToolCallId;
                    MistralStep::Skip
                } else if Some(t) == self.id_args {
                    self.state = ToolArgs;
                    MistralStep::ToolStart
                } else {
                    MistralStep::ToolName
                }
            }
            ToolCallId => {
                if Some(t) == self.id_args {
                    self.state = ToolArgs;
                    MistralStep::ToolStart
                } else {
                    MistralStep::Skip
                }
            }
            ToolArgs => {
                if Some(t) == self.id_tool_calls {
                    self.state = ToolName;
                    MistralStep::ToolEndAndNext
                } else {
                    MistralStep::ToolBody
                }
            }
        }
    }
}

pub fn parse_mistral_generated_ids(
    tok: &Tokenizer,
    ids: &[u32],
    thinking_open: bool,
) -> ParsedAssistantResponse {
    let mut phase = MistralPhase::new(tok, thinking_open);
    let mut r_ids: Vec<u32> = Vec::new();
    let mut c_ids: Vec<u32> = Vec::new();
    let mut name_ids: Vec<u32> = Vec::new();
    let mut arg_ids: Vec<u32> = Vec::new();
    let mut tool_calls: Vec<(String, Map<String, Value>)> = Vec::new();
    let mut in_args = false;

    let flush_tool = |tok: &Tokenizer,
                      name_ids: &mut Vec<u32>,
                      arg_ids: &mut Vec<u32>,
                      in_args: &mut bool,
                      tool_calls: &mut Vec<(String, Map<String, Value>)>| {
        if !*in_args && name_ids.is_empty() {
            return;
        }
        let name = tok.decode(name_ids).unwrap_or_default().trim().to_string();
        let raw_args = tok.decode(arg_ids).unwrap_or_default();
        name_ids.clear();
        arg_ids.clear();
        *in_args = false;
        if !name.is_empty() {
            tool_calls.push((name, parse_mistral_tool_args(&raw_args)));
        }
    };

    for &t in ids {
        match phase.step(t) {
            MistralStep::Skip | MistralStep::ReasoningEnd => {}
            MistralStep::Done => break,
            MistralStep::Reasoning => r_ids.push(t),
            MistralStep::Content => c_ids.push(t),
            MistralStep::ToolName => name_ids.push(t),
            MistralStep::ToolStart => in_args = true,
            MistralStep::ToolBody => arg_ids.push(t),
            MistralStep::ToolEndAndNext => {
                flush_tool(tok, &mut name_ids, &mut arg_ids, &mut in_args, &mut tool_calls);
            }
        }
    }
    flush_tool(tok, &mut name_ids, &mut arg_ids, &mut in_args, &mut tool_calls);

    let reasoning_content = (!r_ids.is_empty())
        .then(|| tok.decode(&r_ids).unwrap_or_default())
        .filter(|s| !s.is_empty());
    let content = (!c_ids.is_empty())
        .then(|| tok.decode(&c_ids).unwrap_or_default())
        .filter(|s| !s.is_empty());

    ParsedAssistantResponse {
        reasoning_content,
        content,
        tool_calls,
    }
}
