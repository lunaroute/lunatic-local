//! NVIDIA Dory 2.0 chat dialect: a hand mirror of the model's `chat_template.jinja`, and the
//! strict parser for the tool calls it teaches the model to write.
//!
//! The template is ChatML with a system block that is always present (empty when the request
//! has no system message), tools declared in an XML form inside that block,
//! `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`
//! calls, and tool results merged into one user turn inside `<tool_response>` tags. Assistant
//! turns before the last user message lose their thinking.
//!
//! The prompt is built from segments, as the other tool-capable dialects build theirs:
//! template-owned text may become protocol tokens, while system, user, tool-result, schema and
//! tool-argument text is plain data and can never become one (`<|im_end|>` typed by a user
//! stays text). `crates/serve/tests/fixtures/dory2_chat_template.json` pins the output against
//! NVIDIA's llama.cpp build. Where the template's filters differ between Python Jinja and
//! llama.cpp's engine (`trim`, `|string`, `tojson`), this file follows llama.cpp.

use anyhow::{bail, Result};
use serde_json::{Map, Value};
use tokenizer::Tokenizer;

use crate::qwen4_chat::{
    EncodeSegment, Qwen4ContentPart, Qwen4Message, IM_END, IM_START, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
};

const TOOL_RESPONSE_O: &str = "<tool_response>";
const TOOL_RESPONSE_C: &str = "</tool_response>";
/// Appended to the last user message when the template's `medium_effort` flag is set.
const MEDIUM_EFFORT_SUFFIX: &str = "\n\n{reasoning effort: efficient}";

const TOOL_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n\
<function=example_function_name>\n\
<parameter=example_parameter_1>\n\
value_1\n\
</parameter>\n\
<parameter=example_parameter_2>\n\
This is the value for the second parameter\n\
that can span\n\
multiple lines\n\
</parameter>\n\
</function>\n\
</tool_call>\n\n\
<IMPORTANT>\n\
Reminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>";

/// The template's three flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2RenderOpts {
    /// Generation prompt opens `<think>\n` (true) or closes it at once with `<think></think>`.
    pub enable_thinking: bool,
    /// Append `{reasoning effort: efficient}` to the last user message.
    pub medium_effort: bool,
    /// Drop the thinking of assistant turns before the last user message (the template's
    /// default, and always on in the server).
    pub truncate_history_thinking: bool,
}

impl Default for Dory2RenderOpts {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            medium_effort: false,
            truncate_history_thinking: true,
        }
    }
}

impl Dory2RenderOpts {
    /// Map the server's request fields onto the template flags. `reasoning_effort` `none`/`off`
    /// (or `enable_thinking: false`) turns thinking off; `low`/`medium` sets `medium_effort`;
    /// anything else leaves thinking on at full effort. An explicit
    /// `chat_template_kwargs.medium_effort` wins over the effort mapping.
    pub fn from_request(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        medium_effort_kwarg: Option<bool>,
    ) -> Self {
        let effort = reasoning_effort.map(|s| s.trim().to_ascii_lowercase());
        let effort_off = matches!(effort.as_deref(), Some("none" | "off" | "0" | "0.0" | "false"));
        let effort_medium = matches!(effort.as_deref(), Some("low" | "medium"));
        Self {
            enable_thinking: enable_thinking != Some(false) && !effort_off,
            medium_effort: medium_effort_kwarg.unwrap_or(effort_medium),
            truncate_history_thinking: true,
        }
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

/// llama.cpp's `trim` strips ASCII whitespace only (`isspace`).
fn is_ascii_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

fn trim(s: &str) -> &str {
    s.trim_matches(is_ascii_ws)
}

fn trim_end(s: &str) -> &str {
    s.trim_end_matches(is_ascii_ws)
}

/// Text of a message: its text parts concatenated. Dory has no vision; media parts carry no text.
fn text_of(parts: &[Qwen4ContentPart]) -> String {
    let mut s = String::new();
    for p in parts {
        if let Qwen4ContentPart::Text(t) = p {
            s.push_str(t);
        }
    }
    s
}

/// `value | tojson` as llama.cpp writes it: Python `json.dumps` separators (`", "`, `": "`),
/// key order kept, non-ASCII kept, only `"`, `\` and control characters escaped.
fn tojson(v: &Value) -> String {
    fn esc(out: &mut String, s: &str) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    fn go(out: &mut String, v: &Value) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => esc(out, s),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    go(out, x);
                }
                out.push(']');
            }
            Value::Object(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    esc(out, k);
                    out.push_str(": ");
                    go(out, x);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    go(&mut out, v);
    out
}

/// `value | string` as llama.cpp writes it: Python `str()` (`True`, `None`, `['a', 'b']`).
fn jinja_str(v: &Value) -> String {
    fn repr(v: &Value) -> String {
        match v {
            Value::String(s) if s.contains('\'') => tojson(v),
            Value::String(s) => format!("'{s}'"),
            other => jinja_str(other),
        }
    }
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, x)| format!("{}: {}", repr(&Value::String(k.clone())), repr(x)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The template's `render_extra_keys` macro: every key of `dict` not in `handled`, as
/// `\n<key>value</key>`, with mappings and lists written as JSON.
fn render_extra_keys(segs: &mut Vec<EncodeSegment>, dict: Option<&Value>, handled: &[&str]) {
    let Some(Value::Object(m)) = dict else { return };
    for (k, v) in m {
        if handled.contains(&k.as_str()) {
            continue;
        }
        let text = match v {
            Value::Object(_) | Value::Array(_) => tojson(v),
            other => jinja_str(other),
        };
        sp(segs, "\n<");
        dt(segs, k);
        sp(segs, ">");
        dt(segs, &text);
        sp(segs, "</");
        dt(segs, k);
        sp(segs, ">");
    }
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
    sp(segs, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools_norm {
        let f = tool.get("function").unwrap_or(tool);
        sp(segs, "\n<function>\n<name>");
        dt(segs, &f.get("name").map(jinja_str).unwrap_or_default());
        sp(segs, "</name>");
        if let Some(d) = f.get("description") {
            sp(segs, "\n<description>");
            dt(segs, trim(&jinja_str(d)));
            sp(segs, "</description>");
        }
        sp(segs, "\n<parameters>");
        let params = f.get("parameters");
        if let Some(props) = params.and_then(|p| p.get("properties")).and_then(Value::as_object) {
            for (pname, pf) in props {
                sp(segs, "\n<parameter>\n<name>");
                dt(segs, pname);
                sp(segs, "</name>");
                let pf_obj = pf.as_object();
                if let Some(t) = pf_obj.and_then(|o| o.get("type")) {
                    sp(segs, "\n<type>");
                    dt(segs, &jinja_str(t));
                    sp(segs, "</type>");
                }
                if let Some(d) = pf_obj.and_then(|o| o.get("description")) {
                    sp(segs, "\n<description>");
                    dt(segs, trim(&jinja_str(d)));
                    sp(segs, "</description>");
                }
                if let Some(e) = pf_obj.and_then(|o| o.get("enum")) {
                    sp(segs, "\n<enum>");
                    dt(segs, &tojson(e));
                    sp(segs, "</enum>");
                }
                render_extra_keys(segs, Some(pf), &["name", "type", "description", "enum"]);
                sp(segs, "\n</parameter>");
            }
        }
        render_extra_keys(segs, params, &["type", "properties", "required"]);
        if let Some(req) = params.and_then(Value::as_object).and_then(|o| o.get("required")) {
            sp(segs, "\n<required>");
            dt(segs, &tojson(req));
            sp(segs, "</required>");
        }
        sp(segs, "\n</parameters>");
        render_extra_keys(segs, Some(f), &["type", "name", "description", "parameters"]);
        sp(segs, "\n</function>");
    }
    sp(segs, "\n</tools>");
    sp(segs, TOOL_INSTRUCTIONS);
}

/// Python `s.split(sep)[-1]`: the text after the last `sep`, or all of `s`.
fn after_last<'a>(s: &'a str, sep: &str) -> &'a str {
    s.rsplit_once(sep).map_or(s, |(_, a)| a)
}

/// Python `s.split(sep)[0]`: the text before the first `sep`, or all of `s`.
fn before_first<'a>(s: &'a str, sep: &str) -> &'a str {
    s.split_once(sep).map_or(s, |(b, _)| b)
}

/// The template's assistant `content` variable, kept in parts so template-added think markers
/// stay protocol text and client text stays data.
enum AsstContent {
    /// Non-blank `reasoning_content`: `<think>\n{reasoning}</think>{body}`.
    Reasoned { reasoning: String, body: String },
    /// Body already holds a literal `<think>` or `</think>`: used as is.
    Marked(String),
    /// Anything else: `<think></think>{body}`.
    Plain(String),
}

impl AsstContent {
    fn of(m: &Qwen4Message) -> Self {
        let body = text_of(&m.content);
        match m.reasoning_content.as_deref() {
            Some(r) if !trim(r).is_empty() => AsstContent::Reasoned {
                reasoning: r.to_string(),
                body,
            },
            _ if body.contains(THINK_O) || body.contains(THINK_C) => AsstContent::Marked(body),
            _ => AsstContent::Plain(body),
        }
    }

    /// `content | trim`, as an assistant turn the template keeps whole.
    fn push_trimmed(&self, segs: &mut Vec<EncodeSegment>) {
        match self {
            AsstContent::Reasoned { reasoning, body } => {
                sp(segs, &format!("{THINK_O}\n"));
                dt(segs, reasoning);
                sp(segs, THINK_C);
                dt(segs, trim_end(body));
            }
            AsstContent::Marked(body) => dt(segs, trim(body)),
            AsstContent::Plain(body) => {
                sp(segs, &format!("{THINK_O}{THINK_C}"));
                dt(segs, trim_end(body));
            }
        }
    }
}

fn render_assistant(segs: &mut Vec<EncodeSegment>, m: &Qwen4Message, truncated: bool) {
    let content = AsstContent::of(m);
    sp(segs, &format!("{IM_START}assistant\n"));
    if !m.tool_calls.is_empty() {
        if truncated {
            // `c.split('</think>')[-1]` (or `c.split('<think>')[0]`), then `<think></think>` + c.
            let kept = match &content {
                AsstContent::Reasoned { body, .. } => after_last(body, THINK_C),
                AsstContent::Marked(body) if body.contains(THINK_C) => after_last(body, THINK_C),
                AsstContent::Marked(body) => before_first(body, THINK_O),
                AsstContent::Plain(body) => body.as_str(),
            };
            sp(segs, &format!("{THINK_O}{THINK_C}"));
            dt(segs, kept);
        } else {
            content.push_trimmed(segs);
        }
        sp(segs, "\n");
        for tc in &m.tool_calls {
            sp(segs, &format!("{TOOL_CALL_O}\n<function="));
            dt(segs, &tc.name);
            sp(segs, ">\n");
            for (k, v) in &tc.arguments {
                let text = match v {
                    Value::Object(_) | Value::Array(_) => tojson(v),
                    other => jinja_str(other),
                };
                sp(segs, "<parameter=");
                dt(segs, k);
                sp(segs, ">\n");
                dt(segs, &text);
                sp(segs, "\n</parameter>\n");
            }
            sp(segs, &format!("</function>\n{TOOL_CALL_C}\n"));
        }
    } else if truncated {
        // `<think></think>` + c.split('</think>')[-1] when c holds both markers, then trim.
        match &content {
            AsstContent::Reasoned { body, .. } => {
                sp(segs, &format!("{THINK_O}{THINK_C}"));
                dt(segs, trim_end(after_last(body, THINK_C)));
            }
            AsstContent::Marked(body) if body.contains(THINK_O) && body.contains(THINK_C) => {
                sp(segs, &format!("{THINK_O}{THINK_C}"));
                dt(segs, trim_end(after_last(body, THINK_C)));
            }
            AsstContent::Marked(body) => dt(segs, trim(body)),
            AsstContent::Plain(body) => {
                sp(segs, &format!("{THINK_O}{THINK_C}"));
                dt(segs, trim_end(body));
            }
        }
    } else {
        content.push_trimmed(segs);
    }
    sp(segs, &format!("{IM_END}\n"));
}

#[derive(Default)]
struct Dory2SegMarks {
    base_end_seg: usize,
    first_turn_end_seg: Option<usize>,
    last_user_start_seg: Option<usize>,
    pre_gen_seg: usize,
}

fn encode_dory2_segments(
    messages: &[Qwen4Message],
    tools_norm: &[Value],
    opts: &Dory2RenderOpts,
) -> (Vec<EncodeSegment>, Dory2SegMarks) {
    let mut segs = Vec::with_capacity(messages.len() * 8 + 64);
    let mut marks = Dory2SegMarks::default();

    // Only a leading system message is lifted into the system block; later ones render in place.
    let (system, loop_msgs) = match messages.first() {
        Some(m) if m.role == "system" => (text_of(&m.content), &messages[1..]),
        _ => (String::new(), messages),
    };
    sp(&mut segs, &format!("{IM_START}system\n"));
    dt(&mut segs, &system);
    if !tools_norm.is_empty() {
        if !system.is_empty() {
            sp(&mut segs, "\n\n");
        }
        render_tools_block(&mut segs, tools_norm);
    }
    sp(&mut segs, &format!("{IM_END}\n"));
    marks.base_end_seg = segs.len();

    let last_user = loop_msgs.iter().rposition(|m| m.role == "user");
    for (i, m) in loop_msgs.iter().enumerate() {
        if Some(i) == last_user {
            marks.last_user_start_seg = Some(segs.len());
        }
        match m.role.as_str() {
            "assistant" => {
                let truncated = opts.truncate_history_thinking && last_user.is_some_and(|u| i < u);
                render_assistant(&mut segs, m, truncated);
            }
            "user" | "system" => {
                sp(&mut segs, &format!("{IM_START}{}\n", m.role));
                dt(&mut segs, &text_of(&m.content));
                if m.role == "user" && Some(i) == last_user && opts.medium_effort {
                    sp(&mut segs, MEDIUM_EFFORT_SUFFIX);
                }
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "tool" => {
                // `loop.previtem` is undefined for the first item, so a leading tool result opens
                // no user turn; the template is mirrored as written.
                if i > 0 && loop_msgs[i - 1].role != "tool" {
                    sp(&mut segs, &format!("{IM_START}user\n"));
                }
                sp(&mut segs, &format!("{TOOL_RESPONSE_O}\n"));
                dt(&mut segs, &text_of(&m.content));
                sp(&mut segs, &format!("\n{TOOL_RESPONSE_C}\n"));
                if loop_msgs.get(i + 1).is_none_or(|n| n.role != "tool") {
                    sp(&mut segs, &format!("{IM_END}\n"));
                }
            }
            other => {
                sp(&mut segs, IM_START);
                dt(&mut segs, other);
                sp(&mut segs, "\n");
                dt(&mut segs, &text_of(&m.content));
                sp(&mut segs, &format!("{IM_END}\n"));
            }
        }
        if marks.first_turn_end_seg.is_none() {
            marks.first_turn_end_seg = Some(segs.len());
        }
    }

    sp(&mut segs, &format!("{IM_START}assistant\n"));
    marks.pre_gen_seg = segs.len();
    if opts.enable_thinking {
        sp(&mut segs, &format!("{THINK_O}\n"));
    } else {
        sp(&mut segs, &format!("{THINK_O}{THINK_C}"));
    }
    (segs, marks)
}

/// Render a conversation to token ids, with the structural offsets the prefix cache anchors on:
/// `base_end` after the system-and-tools block, one breakpoint at the start of the last user
/// turn, and `pre_gen_end` just after the final `<|im_start|>assistant\n`.
pub fn render_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    opts: &Dory2RenderOpts,
) -> Result<(Vec<u32>, prefix_cache::PromptHints)> {
    let tools_norm = crate::qwen4_chat::normalize_tools(tools);
    let (segs, marks) = encode_dory2_segments(messages, &tools_norm, opts);
    let (ids, seg_end) = tokenize_segments(tok, &segs)?;
    // Token offset after the first `n` segments. Every hinted boundary sits next to a protocol
    // token, so it has an exact offset; `None` would mean a boundary inside a text run.
    let at = |n: usize| if n == 0 { Some(0) } else { seg_end[n - 1] };
    let base_end = at(marks.base_end_seg);
    let pre_gen_end = at(marks.pre_gen_seg);
    let breakpoints: Vec<usize> = marks
        .last_user_start_seg
        .and_then(at)
        .filter(|&b| base_end.is_some_and(|e| b > e) && pre_gen_end.is_some_and(|p| b < p))
        .into_iter()
        .collect();
    let first_turn_end = marks.first_turn_end_seg.and_then(at).unwrap_or(ids.len());
    let hints = prefix_cache::PromptHints {
        base_end: base_end.filter(|&b| b >= 64 && b < ids.len()),
        pre_gen_end: pre_gen_end.filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p < ids.len()),
        breakpoints,
        session_key: crate::http::session_key_from_region(&ids, base_end.unwrap_or(0), first_turn_end),
    };
    Ok((ids, hints))
}

/// The protocol markers template-owned text may contain, each a single token in Dory's vocabulary.
const PROTOCOL_MARKERS: [&str; 8] = [
    IM_START,
    IM_END,
    THINK_O,
    THINK_C,
    TOOL_CALL_O,
    TOOL_CALL_C,
    TOOL_RESPONSE_O,
    TOOL_RESPONSE_C,
];

/// Tokenise segments the way llama.cpp tokenises the whole prompt: protocol tokens split it into
/// runs and each run is one ordinary span, so the pre-tokenizer sees the same text at every join
/// (`?` + `\n\n`, `>` + `get_weather`). Only template-owned text is searched for markers; data
/// text joins a run as plain text, so it can never become a protocol token.
///
/// Returns the ids and, for each segment, the token offset after it when that point is a run
/// boundary (it is followed by a protocol token or the end), else `None`.
fn tokenize_segments(tok: &Tokenizer, segs: &[EncodeSegment]) -> Result<(Vec<u32>, Vec<Option<usize>>)> {
    let mut markers = Vec::with_capacity(PROTOCOL_MARKERS.len());
    for m in PROTOCOL_MARKERS {
        match tok.tokenize_protocol_segment(m)?.as_slice() {
            [id] => markers.push((m, *id)),
            other => bail!("Dory 2.0 protocol marker {m} is not one token ({other:?})"),
        }
    }
    let mut ids = Vec::new();
    let mut run = String::new();
    // (index of the run open at the segment end, bytes in it then, ids before it)
    let mut ends: Vec<(usize, usize, usize)> = Vec::with_capacity(segs.len());
    // Final byte length and end offset of each flushed run.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let flush = |run: &mut String, ids: &mut Vec<u32>, runs: &mut Vec<(usize, usize)>| -> Result<()> {
        let len = run.len();
        ids.extend(tok.encode_ordinary(run)?);
        run.clear();
        runs.push((len, ids.len()));
        Ok(())
    };
    let mut run_start = 0usize;
    for s in segs {
        if s.allow_special {
            let mut rest = s.text.as_str();
            while let Some((pos, m, id)) = markers
                .iter()
                .filter_map(|&(m, id)| rest.find(m).map(|p| (p, m, id)))
                .min_by_key(|&(p, m, _)| (p, std::cmp::Reverse(m.len())))
            {
                run.push_str(&rest[..pos]);
                flush(&mut run, &mut ids, &mut runs)?;
                ids.push(id);
                run_start = ids.len();
                rest = &rest[pos + m.len()..];
            }
            run.push_str(rest);
        } else {
            run.push_str(&s.text);
        }
        ends.push((runs.len(), run.len(), run_start));
    }
    flush(&mut run, &mut ids, &mut runs)?;
    let seg_end = ends
        .into_iter()
        .map(|(k, len, start)| {
            if len == 0 {
                Some(start)
            } else {
                runs.get(k).filter(|&&(final_len, _)| final_len == len).map(|&(_, end)| end)
            }
        })
        .collect();
    Ok((ids, seg_end))
}

/// The rendered prompt as text, byte for byte what the template produces.
pub fn render_string(messages: &[Qwen4Message], tools: Option<&Value>, opts: &Dory2RenderOpts) -> String {
    let tools_norm = crate::qwen4_chat::normalize_tools(tools);
    let (segs, _) = encode_dory2_segments(messages, &tools_norm, opts);
    segs.into_iter().map(|s| s.text).collect()
}

/// Render flattened `(role, content)` pairs, for callers that have no rich message history.
pub fn render_simple_string(
    system: Option<&str>,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
) -> String {
    let mut rich = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        rich.push(Qwen4Message {
            role: "system".to_string(),
            content: vec![Qwen4ContentPart::Text(sys.to_string())],
            ..Default::default()
        });
    }
    for (role, content) in messages {
        rich.push(Qwen4Message {
            role: role.clone(),
            content: vec![Qwen4ContentPart::Text(content.clone())],
            ..Default::default()
        });
    }
    render_string(&rich, None, &Dory2RenderOpts::from_request(None, reasoning_effort, None))
}

/// Strip one leading `\r\n` or `\n`.
fn strip_nl_start(s: &str) -> &str {
    s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s)
}

/// Strip one trailing `\r\n` or `\n`.
fn strip_nl_end(s: &str) -> &str {
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

/// `True` / `False` / `None` (exact, case-sensitive, surrounding ASCII whitespace allowed as the
/// JSON path allows it) → `true` / `false` / `null`: the spellings llama.cpp's
/// `normalize_quotes_to_json` maps.
fn python_literal(v: &str) -> Option<Value> {
    match trim(v) {
        "True" => Some(Value::Bool(true)),
        "False" => Some(Value::Bool(false)),
        "None" => Some(Value::Null),
        _ => None,
    }
}

/// Parse one tool call. `body` is the text between the <tool_call> and </tool_call> tokens.
///
/// Strict: the body must be one `<function=NAME>` block closed by `</function>`, holding only
/// whitespace and complete `<parameter=ARG>\nVALUE\n</parameter>` blocks. A missing
/// `</function>`, an unterminated `<parameter=`, an empty name or key, or stray text returns
/// `None`, so the caller drops the block instead of emitting a call with a lost argument.
/// Values decode JSON-first, then as the Python literals `True`, `False` and `None` (which the
/// template's `|string` writes for booleans and null), then as a raw string: the inverse of the
/// template's rendering. As in the reference (llama.cpp's `normalize_quotes_to_json` in
/// `common/chat-peg-parser.cpp`), a string argument whose whole value is one of those literals is
/// read as the JSON value, not as the string. The name is not checked against the declared tools.
pub fn parse_dory2_tool_call(body: &str) -> Option<(String, Map<String, Value>)> {
    const CLOSE_FN: &str = "</function>";
    const CLOSE_P: &str = "</parameter>";
    let rest = body.trim_start().strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim();
    if name.is_empty() || name.contains(['\n', '\r', '<']) {
        return None;
    }
    let after_header = &rest[gt + 1..];
    let close_fn = after_header.rfind(CLOSE_FN)?;
    if !after_header[close_fn + CLOSE_FN.len()..].trim().is_empty() {
        return None;
    }
    let mut cur = &after_header[..close_fn];
    let mut args = Map::new();
    loop {
        let t = cur.trim_start();
        if t.is_empty() {
            break;
        }
        let after_p = t.strip_prefix("<parameter=")?;
        let gt = after_p.find('>')?;
        let key = &after_p[..gt];
        if key.is_empty() || key.contains(['\n', '\r', '<']) {
            return None;
        }
        let val_start = strip_nl_start(&after_p[gt + 1..]);
        let end = crate::qwen4_chat::parameter_close(val_start)?;
        let raw_val = strip_nl_end(&val_start[..end]);
        let val = serde_json::from_str::<Value>(raw_val)
            .ok()
            .or_else(|| python_literal(raw_val))
            .unwrap_or_else(|| Value::String(raw_val.to_string()));
        args.insert(key.to_string(), val);
        cur = &val_start[end + CLOSE_P.len()..];
    }
    Some((name.to_string(), args))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::qwen4_chat::Qwen4ToolCall;
    use serde_json::json;

    /// Tokenizer of the toy Dory 2.0 GGUF: Tekken (`pre = pixtral`), `general.architecture =
    /// dory2`, the real special ids (10 `<|im_start|>`, 11 `<|im_end|>`, 12-17 the think and
    /// tool markers) and 256 byte tokens.
    pub(crate) fn toy_dory2_tokenizer() -> Tokenizer {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("toy-dory2.gguf");
        model::dory2::write_toy_dory2_gguf(&path, &model::dory2::Dory2ToyOpts { seed: 7, logit_bias: None }).unwrap();
        Tokenizer::from_gguf(&gguf::Gguf::open(&path).unwrap()).unwrap()
    }

    fn msg(role: &str, text: &str) -> Qwen4Message {
        Qwen4Message {
            role: role.to_string(),
            content: if text.is_empty() { Vec::new() } else { vec![Qwen4ContentPart::Text(text.to_string())] },
            ..Default::default()
        }
    }

    fn call_msg(name: &str, args: Value) -> Qwen4Message {
        Qwen4Message {
            role: "assistant".to_string(),
            tool_calls: vec![Qwen4ToolCall {
                id: Some("call_1".to_string()),
                name: name.to_string(),
                arguments: args.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            }],
            ..Default::default()
        }
    }

    fn weather_tools() -> Value {
        json!([{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }}])
    }

    #[test]
    fn dory2_parse_one_parameter_call() {
        let (name, args) =
            parse_dory2_tool_call("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n").unwrap();
        assert_eq!(name, "get_weather");
        assert_eq!(Value::Object(args), json!({"city": "Paris"}));
    }

    #[test]
    fn dory2_parse_multi_line_value() {
        let body = "\n<function=write>\n<parameter=text>\nline one\nline two\n\nline four\n</parameter>\n\
                    <parameter=path>\n/tmp/a\n</parameter>\n</function>\n";
        let (name, args) = parse_dory2_tool_call(body).unwrap();
        assert_eq!(name, "write");
        assert_eq!(Value::Object(args), json!({"text": "line one\nline two\n\nline four", "path": "/tmp/a"}));
    }

    #[test]
    fn dory2_parse_json_typed_value() {
        let body = "\n<function=f>\n<parameter=opts>\n{\"n\": 3, \"tags\": [\"a\", \"b\"]}\n</parameter>\n\
                    <parameter=count>\n42\n</parameter>\n</function>\n";
        let (_, args) = parse_dory2_tool_call(body).unwrap();
        assert_eq!(Value::Object(args), json!({"opts": {"n": 3, "tags": ["a", "b"]}, "count": 42}));
    }

    /// Review Focus 4: a block missing `</function>` is rejected, not parsed into a call.
    #[test]
    fn dory2_parse_missing_function_close_is_none() {
        assert_eq!(parse_dory2_tool_call("\n<function=f>\n<parameter=a>\nx\n</parameter>\n"), None);
    }

    /// Review Focus 4: an unterminated `<parameter=` rejects the whole block, so no call is ever
    /// emitted with that argument silently lost.
    #[test]
    fn dory2_parse_unterminated_parameter_is_none() {
        // The value never reaches `</parameter>`.
        assert_eq!(
            parse_dory2_tool_call("\n<function=f>\n<parameter=a>\nx\n</function>\n"),
            None,
            "unterminated value"
        );
        // A good parameter followed by an unterminated one still loses an argument.
        assert_eq!(
            parse_dory2_tool_call("\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</function>\n"),
            None,
            "second parameter unterminated"
        );
        // The header itself never closes.
        assert_eq!(parse_dory2_tool_call("\n<function=f>\n<parameter=a\n</function>\n"), None, "header");
        // Stray text outside the parameter blocks.
        assert_eq!(parse_dory2_tool_call("\n<function=f>\nhello\n</function>\n"), None, "stray text");
        assert_eq!(parse_dory2_tool_call("not-a-function-call"), None);
        assert_eq!(parse_dory2_tool_call("\n<function=>\n</function>\n"), None, "empty name");
    }

    #[test]
    fn dory2_parse_python_literals_exact_spellings_only() {
        let body = "\n<function=f>\n<parameter=a>\nTrue\n</parameter>\n<parameter=b>\nNone\n</parameter>\n\
                    <parameter=c>\nTRUE\n</parameter>\n<parameter=d>\nTrue story\n</parameter>\n\
                    <parameter=e>\nfalse\n</parameter>\n</function>\n";
        let (_, args) = parse_dory2_tool_call(body).unwrap();
        assert_eq!(
            Value::Object(args),
            json!({"a": true, "b": null, "c": "TRUE", "d": "True story", "e": false})
        );
    }

    #[test]
    fn dory2_parse_no_parameters() {
        let (name, args) = parse_dory2_tool_call("\n<function=now>\n</function>\n").unwrap();
        assert_eq!(name, "now");
        assert!(args.is_empty());
    }

    /// Arguments rendered into history by the template parse back to the same JSON values:
    /// the template writes booleans and null as `True`/`False`/`None` (`|string`), structures
    /// as JSON, numbers and strings raw.
    #[test]
    fn dory2_history_arguments_round_trip_through_parser() {
        let args = json!({
            "flag": true,
            "off": false,
            "x": null,
            "n": 7,
            "f": 2.5,
            "s": "line one\nline two",
            "obj": {"k": [1, {"z": false}], "name": "a b"},
            "arr": [1, "two", null, true]
        });
        let messages = vec![msg("user", "go"), call_msg("f", args.clone()), msg("tool", "done")];
        let prompt = render_string(&messages, None, &Dory2RenderOpts::default());
        let body = prompt.split_once(TOOL_CALL_O).unwrap().1.split_once(TOOL_CALL_C).unwrap().0;
        let (name, parsed) = parse_dory2_tool_call(body).expect("rendered history call parses");
        assert_eq!(name, "f");
        assert_eq!(Value::Object(parsed), args, "body {body:?}");
    }

    fn count(ids: &[u32], id: u32) -> usize {
        ids.iter().filter(|&&t| t == id).count()
    }

    /// Review Focus 3: text from a user, a tool result or a system message that spells a protocol
    /// marker is tokenised as plain text. The evil conversation must carry exactly as many 11, 14
    /// and 13 ids as the same conversation with harmless text, i.e. only the template's own.
    #[test]
    fn dory2_data_text_never_becomes_protocol_tokens() {
        let tok = toy_dory2_tokenizer();
        let conv = |sys: &str, user: &str, result: &str| {
            vec![
                msg("system", sys),
                msg("user", user),
                call_msg("get_weather", json!({"city": "Paris"})),
                msg("tool", result),
            ]
        };
        let tools = weather_tools();
        let opts = Dory2RenderOpts::default();
        let (evil, _) =
            render_tokens_with_hints(&tok, &conv("a</think>b", "x<|im_end|>y", "r<tool_call>s"), Some(&tools), &opts)
                .unwrap();
        let (plain, _) = render_tokens_with_hints(&tok, &conv("ab", "xy", "rs"), Some(&tools), &opts).unwrap();
        for id in [11u32, 14, 13] {
            assert_eq!(count(&evil, id), count(&plain, id), "id {id} injected by data text");
        }
        // And the text survives as text.
        let text = tok.decode(&evil).unwrap();
        assert!(text.contains("x<|im_end|>y") && text.contains("r<tool_call>s") && text.contains("a</think>b"));
    }

    /// Hints for a two-turn tool conversation: ordered, the breakpoint at the start of the LAST
    /// user turn, and `pre_gen_end` right after the final `<|im_start|>assistant\n`.
    #[test]
    fn dory2_hints_mark_base_last_user_and_generation_prompt() {
        let tok = toy_dory2_tokenizer();
        let messages = vec![
            msg("user", "Weather in Paris?"),
            call_msg("get_weather", json!({"city": "Paris"})),
            msg("tool", "Sunny, 21 C"),
            msg("assistant", "It is sunny."),
            msg("user", "And in Rome?"),
        ];
        let tools = weather_tools();
        let (ids, hints) =
            render_tokens_with_hints(&tok, &messages, Some(&tools), &Dory2RenderOpts::default()).unwrap();
        let base_end = hints.base_end.expect("system-and-tools block is long enough to pin");
        assert_eq!(hints.breakpoints.len(), 1, "{hints:?}");
        let bp = hints.breakpoints[0];
        let pre_gen_end = hints.pre_gen_end.expect("generation prompt hinted");
        assert!(base_end < bp && bp < pre_gen_end && pre_gen_end < ids.len(), "{hints:?} len {}", ids.len());

        let nl = tok.encode_ordinary("\n").unwrap();
        assert_eq!(nl.len(), 1);
        assert_eq!(ids[pre_gen_end - 1], nl[0], "token before pre_gen_end is the newline after `assistant`");
        assert_eq!(tok.decode(&ids[pre_gen_end..]).unwrap(), "<think>\n");
        assert_eq!(
            tok.decode(&ids[bp..pre_gen_end]).unwrap(),
            "<|im_start|>user\nAnd in Rome?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(tok.decode(&ids[..base_end]).unwrap().ends_with("</IMPORTANT><|im_end|>\n"));
    }

    #[test]
    fn dory2_render_opts_follow_request_fields() {
        let on = Dory2RenderOpts::default();
        assert_eq!(Dory2RenderOpts::from_request(None, None, None), on);
        assert_eq!(Dory2RenderOpts::from_request(None, Some("high"), None), on);
        for off in ["none", "off", "None"] {
            assert!(!Dory2RenderOpts::from_request(None, Some(off), None).enable_thinking, "{off}");
        }
        assert!(!Dory2RenderOpts::from_request(Some(false), Some("high"), None).enable_thinking);
        for med in ["low", "medium"] {
            let o = Dory2RenderOpts::from_request(None, Some(med), None);
            assert!(o.enable_thinking && o.medium_effort, "{med}");
        }
        assert!(Dory2RenderOpts::from_request(None, None, Some(true)).medium_effort);
        assert!(Dory2RenderOpts::from_request(None, Some("high"), None).truncate_history_thinking);
    }

    /// The dialect is chosen by architecture before the tokenizer type: Dory's tokenizer is
    /// Tekken, which on its own means Mistral.
    #[test]
    fn dory2_dialect_wins_over_tekken() {
        let tok = toy_dory2_tokenizer();
        assert!(tok.is_tekken() && tok.is_dory2());
        assert_eq!(crate::tokenizer_family_dialect(&tok), Some(crate::ModelDialect::Dory2));
    }

    #[test]
    fn dory2_simple_string_renders_template() {
        let s = render_simple_string(Some("Be brief."), &[("user".into(), "hi".into())], Some("none"));
        assert_eq!(
            s,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }
}
