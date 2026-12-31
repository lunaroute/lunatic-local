//! GLM-5.3-Flash (`glm5_next`) chat template renderer and `<tool_call>` XML parser.
//!
//! Matches `nvidia/GLM-5.3-Flash-NVFP4/chat_template.jinja`:
//!   - Prefix: `[gMASK]<sop>`
//!   - Reasoning effort system header: `<|system|>Reasoning Effort: Low|High|Max`
//!   - Roles: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`
//!   - Tool calls: `<tool_call>fn_name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
//!   - Tool outputs: `<|observation|><tool_response>...</tool_response>`

use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Glm5ToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone)]
pub struct Glm5Message {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<Glm5ToolCall>,
}

/// Render a GLM-5.3-Flash conversation prompt.
pub fn render_chat_prompt(
    messages: &[Glm5Message],
    tools_json: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::from("[gMASK]<sop>");
    let eff = match reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("none" | "off") => None,
        Some("low") => Some("Low"),
        Some("high") => Some("High"),
        _ => Some("Max"),
    };
    if let Some(level) = eff {
        out.push_str("<|system|>Reasoning Effort: ");
        out.push_str(level);
    }

    if let Some(tools) = tools_json {
        if !tools.is_empty() {
            out.push_str(
                "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for t in tools {
                let func = t.get("function").unwrap_or(t);
                if let Ok(s) = serde_json::to_string(func) {
                    out.push_str(&s);
                    out.push('\n');
                }
            }
            out.push_str(
                "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
            );
        }
    }

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|system|>");
                out.push_str(&m.content);
            }
            "user" => {
                out.push_str("<|user|>");
                out.push_str(&m.content);
            }
            "tool" => {
                out.push_str("<|observation|><tool_response>");
                out.push_str(&m.content);
                out.push_str("</tool_response>");
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                if let Some(ref r) = m.reasoning {
                    if !r.is_empty() {
                        out.push_str("<think>");
                        out.push_str(r);
                        out.push_str("</think>");
                    }
                }
                out.push_str(&m.content);
                for tc in &m.tool_calls {
                    out.push_str("<tool_call>");
                    out.push_str(&tc.name);
                    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments_json) {
                        for (k, v) in map {
                            out.push_str("<arg_key>");
                            out.push_str(&k);
                            out.push_str("</arg_key><arg_value>");
                            match v {
                                Value::String(s) => out.push_str(&s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("</arg_value>");
                        }
                    }
                    out.push_str("</tool_call>");
                }
            }
            _ => {
                out.push_str("<|user|>");
                out.push_str(&m.content);
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|assistant|>");
        if eff.is_none() {
            out.push_str("<think></think>");
        }
    }
    out
}

/// Parse the inner text of a single `<tool_call>...</tool_call>` block into `(name, args_map)`.
pub fn parse_glm5_tool_call_inner(body: &str) -> Option<(String, Map<String, Value>)> {
    let (name_part, mut kv_rest) = match body.find("<arg_key>") {
        Some(i) => (&body[..i], &body[i..]),
        None => (body, ""),
    };
    let name = name_part.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut args = Map::new();
    while let Some(ks) = kv_rest.find("<arg_key>") {
        let after_k = &kv_rest[ks + "<arg_key>".len()..];
        let Some(ke) = after_k.find("</arg_key>") else { break };
        let key = after_k[..ke].trim().to_string();
        let after_ke = &after_k[ke + "</arg_key>".len()..];
        let Some(vs) = after_ke.find("<arg_value>") else { break };
        let after_v = &after_ke[vs + "<arg_value>".len()..];
        let Some(ve) = after_v.find("</arg_value>") else { break };
        let val_raw = after_v[..ve].trim();
        let val = serde_json::from_str::<Value>(val_raw)
            .unwrap_or_else(|_| Value::String(val_raw.to_string()));
        args.insert(key, val);
        kv_rest = &after_v[ve + "</arg_value>".len()..];
    }
    Some((name, args))
}

/// Extract `<tool_call>...</tool_call>` blocks from assistant text, returning `(visible_text, calls)`.
pub fn parse_tool_calls(text: &str) -> (String, Vec<Glm5ToolCall>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;

    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            // Incomplete trailing tag: keep as visible
            visible.push_str(&rest[start..]);
            return (visible, calls);
        };
        if let Some((name, args)) = parse_glm5_tool_call_inner(&after[..end]) {
            calls.push(Glm5ToolCall {
                name,
                arguments_json: Value::Object(args).to_string(),
            });
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    visible.push_str(rest);
    (visible, calls)
}

/// Incremental streaming filter for GLM-5 `<tool_call>...</tool_call>` blocks.
///
/// Emits normal text immediately while holding back only any trailing partial prefix
/// of `"<tool_call>"` (at most 10 bytes). Complete `<tool_call>...</tool_call>` blocks
/// are parsed into structured `(name, arguments_json)` calls.
#[derive(Default)]
pub struct Glm5ToolStreamFilter {
    buf: String,
    in_call: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Glm5StreamOut {
    Text(String),
    ToolCall(Glm5ToolCall),
}

impl Glm5ToolStreamFilter {
    pub fn push(&mut self, chunk: &str) -> Vec<Glm5StreamOut> {
        const OPEN: &str = "<tool_call>";
        const CLOSE: &str = "</tool_call>";
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            if !self.in_call {
                if let Some(pos) = self.buf.find(OPEN) {
                    if pos > 0 {
                        out.push(Glm5StreamOut::Text(self.buf[..pos].to_string()));
                    }
                    self.buf.drain(..pos + OPEN.len());
                    self.in_call = true;
                    continue;
                }
                // Keep any trailing suffix that could be a prefix of "<tool_call>"
                let mut keep = 0usize;
                let max_k = self.buf.len().min(OPEN.len() - 1);
                for k in (1..=max_k).rev() {
                    if self.buf.is_char_boundary(self.buf.len() - k)
                        && OPEN.starts_with(&self.buf[self.buf.len() - k..])
                    {
                        keep = k;
                        break;
                    }
                }
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    out.push(Glm5StreamOut::Text(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else if let Some(end) = self.buf.find(CLOSE) {
                let body = self.buf[..end].to_string();
                self.buf.drain(..end + CLOSE.len());
                self.in_call = false;
                if let Some((name, args)) = parse_glm5_tool_call_inner(&body) {
                    out.push(Glm5StreamOut::ToolCall(Glm5ToolCall {
                        name,
                        arguments_json: Value::Object(args).to_string(),
                    }));
                }
                continue;
            } else {
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Glm5StreamOut> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            if self.in_call {
                out.push(Glm5StreamOut::Text(format!("<tool_call>{rem}")));
                self.in_call = false;
            } else {
                out.push(Glm5StreamOut::Text(rem));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_reasoning_effort_and_multiturn_prompt() {
        let msgs = vec![
            Glm5Message {
                role: "system".into(),
                content: "Be concise.".into(),
                reasoning: None,
                tool_calls: vec![],
            },
            Glm5Message {
                role: "user".into(),
                content: "Hi".into(),
                reasoning: None,
                tool_calls: vec![],
            },
        ];
        let p_low = render_chat_prompt(&msgs, None, Some("low"), true);
        assert!(p_low.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low"));
        assert!(p_low.ends_with("<|user|>Hi<|assistant|>"));

        let p_none = render_chat_prompt(&msgs, None, Some("none"), true);
        assert!(!p_none.contains("Reasoning Effort:"));
        assert!(p_none.ends_with("<|assistant|><think></think>"));
    }

    #[test]
    fn parses_multiple_xml_tool_calls_with_typed_args() {
        let raw = "Checking weather.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><tool_call>ping</tool_call>";
        let (vis, calls) = parse_tool_calls(raw);
        assert_eq!(vis, "Checking weather.\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        let v: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(v["city"], "Tokyo");
        assert_eq!(v["days"], 3);
        assert_eq!(calls[1].name, "ping");
        assert_eq!(calls[1].arguments_json, "{}");
    }

    #[test]
    fn streaming_filter_splits_text_and_bpe_fragmented_tool_calls() {
        let mut f = Glm5ToolStreamFilter::default();
        let mut texts = String::new();
        let mut calls = Vec::new();
        for piece in ["Hel", "lo <to", "ol_call>get_", "weather<arg_key>city</arg_key>", "<arg_value>Tokyo</arg_value></tool_", "call> done"] {
            for ev in f.push(piece) {
                match ev {
                    Glm5StreamOut::Text(s) => texts.push_str(&s),
                    Glm5StreamOut::ToolCall(c) => calls.push(c),
                }
            }
        }
        for ev in f.finish() {
            if let Glm5StreamOut::Text(s) = ev {
                texts.push_str(&s);
            }
        }
        assert_eq!(texts, "Hello  done");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, r#"{"city":"Tokyo"}"#);
    }
}
