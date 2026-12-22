//! Qwen3.5/3.6/3.8 native tool protocol renderer shared by the generation surfaces.
//!
//! Qwen3.x uses the `<tools>` declaration block, `<function=...>` / `<parameter=...>` calls and
//! grouped `<tool_response>` results. This module reuses the Qwen4 rich-message types,
//! tool-schema normalization and content-part rendering while keeping the Qwen3.x template
//! differences (merged leading system block, multi-step `<think>` history rule, grouped tool
//! results) in one place. Ordinary tool-free prompts stay on the generic renderer.

use anyhow::Result;
use serde_json::Value;
use tokenizer::Tokenizer;

use crate::qwen4_chat::{
    normalize_tools, render_content_parts, EncodeSegment, Qwen4ContentPart, Qwen4Message, IM_END, IM_START,
    THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
};

const TOOL_RESPONSE_O: &str = "<tool_response>";
const TOOL_RESPONSE_C: &str = "</tool_response>";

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

/// True when the conversation already carries native tool structure (an assistant `tool_calls`
/// turn or any tool result), which requires the rich renderer even without current `tools`.
pub(crate) fn has_tool_history(messages: &[Qwen4Message]) -> bool {
    messages
        .iter()
        .any(|m| m.role == "tool" || (m.role == "assistant" && !m.tool_calls.is_empty()))
}

/// Render message content parts with each text part trimmed, matching the Qwen3.x template's
/// `{trimmed content}` slots. Images still use the shared content-part renderer.
fn render_trimmed_content_parts(segs: &mut Vec<EncodeSegment>, parts: &[Qwen4ContentPart], image_sentinel: bool) {
    let trimmed: Vec<Qwen4ContentPart> = parts
        .iter()
        .map(|part| match part {
            Qwen4ContentPart::Text(t) => Qwen4ContentPart::Text(t.trim().to_string()),
            other => other.clone(),
        })
        .collect();
    render_content_parts(segs, &trimmed, image_sentinel);
}

/// String argument values are emitted raw; non-strings as compact JSON (the template rule).
fn argument_value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

/// The static `<tools>` declaration block. Client schemas are `dt` (data) segments so literal
/// protocol markers inside them can never become control tokens.
fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
    sp(
        segs,
        "# Tools\n\n\
         You have access to the following functions:\n\n\
         <tools>\n",
    );
    for t in tools_norm {
        dt(segs, &serde_json::to_string(t).unwrap_or_default());
        sp(segs, "\n");
    }
    sp(
        segs,
        "</tools>\n\n\
         If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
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
         - Function calls MUST follow the specified format: an inner <function=...</function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
         </IMPORTANT>",
    );
}

#[derive(Default)]
struct Qwen35SegMarks {
    base_end_seg: Option<usize>,
    first_turn_end_seg: Option<usize>,
    last_asst_end_seg: Option<usize>,
    pre_gen_seg: Option<usize>,
    cache_control_segs: Vec<usize>,
}

fn encode_qwen35_segments(
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
    image_sentinel: bool,
) -> (Vec<EncodeSegment>, Qwen35SegMarks) {
    let tools_norm = normalize_tools(tools);
    let mut segs = Vec::with_capacity(messages.len() * 6 + 32);
    let mut marks = Qwen35SegMarks::default();

    // Leading system messages merge into the synthetic tools block (or form the leading system
    // block when tools are absent). An empty leading system message leaves no trace.
    let leading_len = messages.iter().take_while(|m| m.role == "system").count();
    let leading = &messages[..leading_len];
    let mut leading_contents: Vec<Vec<EncodeSegment>> = Vec::new();
    for m in leading {
        let mut content = Vec::new();
        render_trimmed_content_parts(&mut content, &m.content, image_sentinel);
        if !content.is_empty() {
            leading_contents.push(content);
        }
    }
    let has_tools = !tools_norm.is_empty();
    if has_tools || !leading_contents.is_empty() {
        sp(&mut segs, &format!("{IM_START}system\n"));
        if has_tools {
            render_tools_block(&mut segs, &tools_norm);
        }
        if !leading_contents.is_empty() {
            if has_tools {
                sp(&mut segs, "\n\n");
            }
            for (i, content) in leading_contents.into_iter().enumerate() {
                if i > 0 {
                    sp(&mut segs, "\n\n");
                }
                segs.extend(content);
            }
        }
        sp(&mut segs, &format!("{IM_END}\n"));
        marks.base_end_seg = Some(segs.len());
        if leading.iter().any(|m| m.cache_control) {
            marks.cache_control_segs.push(segs.len());
        }
    }

    let last_user_idx = messages.iter().rposition(|m| m.role == "user");
    let last_asst_idx = messages.iter().rposition(|m| m.role == "assistant");

    let mut i = leading_len;
    while i < messages.len() {
        if messages[i].role == "tool" {
            let start = i;
            while i < messages.len() && messages[i].role == "tool" {
                i += 1;
            }
            // Consecutive tool results render as one user turn in input order.
            sp(&mut segs, &format!("{IM_START}user\n"));
            for (k, m) in messages[start..i].iter().enumerate() {
                if k > 0 {
                    sp(&mut segs, "\n");
                }
                sp(&mut segs, &format!("{TOOL_RESPONSE_O}\n"));
                render_trimmed_content_parts(&mut segs, &m.content, image_sentinel);
                sp(&mut segs, &format!("\n{TOOL_RESPONSE_C}"));
            }
            sp(&mut segs, &format!("{IM_END}\n"));
            let seg_end = segs.len();
            if marks.first_turn_end_seg.is_none() {
                marks.first_turn_end_seg = Some(seg_end);
            }
            if messages[start..i].iter().any(|m| m.cache_control) {
                marks.cache_control_segs.push(seg_end);
            }
            continue;
        }

        match messages[i].role.as_str() {
            "system" => {
                sp(&mut segs, &format!("{IM_START}system\n"));
                render_trimmed_content_parts(&mut segs, &messages[i].content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut segs, &format!("{IM_START}assistant\n"));
                // Multi-step tool exchange rule: assistant turns after the last real user query
                // carry their `<think>` block; earlier conversation turns render content only.
                if last_user_idx.is_some_and(|u| i > u) {
                    sp(&mut segs, &format!("{THINK_O}\n"));
                    if let Some(rc) = messages[i].reasoning_content.as_deref() {
                        dt(&mut segs, rc);
                    }
                    sp(&mut segs, &format!("\n{THINK_C}\n\n"));
                }
                let mut content_segs = Vec::new();
                render_trimmed_content_parts(&mut content_segs, &messages[i].content, image_sentinel);
                let has_content = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                for (ci, tc) in messages[i].tool_calls.iter().enumerate() {
                    if ci == 0 {
                        if has_content {
                            sp(&mut segs, "\n\n");
                        }
                    } else {
                        sp(&mut segs, "\n");
                    }
                    sp(&mut segs, &format!("{TOOL_CALL_O}\n"));
                    let mut body = String::new();
                    body.push_str("<function=");
                    body.push_str(&tc.name);
                    body.push_str(">\n");
                    for (k, v) in &tc.arguments {
                        body.push_str("<parameter=");
                        body.push_str(k);
                        body.push_str(">\n");
                        body.push_str(&argument_value_text(v));
                        body.push_str("\n</parameter>\n");
                    }
                    body.push_str("</function>\n");
                    dt(&mut segs, &body);
                    sp(&mut segs, TOOL_CALL_C);
                }
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            _ => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_trimmed_content_parts(&mut segs, &messages[i].content, image_sentinel);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
        }
        let seg_end = segs.len();
        if marks.first_turn_end_seg.is_none() {
            marks.first_turn_end_seg = Some(seg_end);
        }
        if Some(i) == last_asst_idx && i + 1 < messages.len() {
            marks.last_asst_end_seg = Some(seg_end);
        }
        if messages[i].cache_control {
            marks.cache_control_segs.push(seg_end);
        }
        i += 1;
    }

    // Generation suffix: the history assistant turns never echo the scaffold, so callers anchor
    // the prefix cache immediately before it.
    sp(&mut segs, &format!("{IM_START}assistant\n"));
    marks.pre_gen_seg = Some(segs.len());
    sp(&mut segs, crate::Engine::chat_effort_scaffold(reasoning_effort));

    (segs, marks)
}

pub(crate) fn render_tokens_with_hints(
    tok: &Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, prefix_cache::PromptHints)> {
    let (segs, marks) = encode_qwen35_segments(messages, tools, reasoning_effort, false);
    let mut ids = Vec::new();
    let mut base_end = None;
    let mut pre_gen_end = None;
    let mut first_turn_end = None;
    let mut breakpoints = Vec::new();
    for (si, s) in segs.iter().enumerate() {
        if s.allow_special {
            ids.extend(tok.tokenize_protocol_segment(&s.text)?);
        } else {
            ids.extend(tok.tokenize_segment(&s.text, false)?);
        }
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
        if marks.last_asst_end_seg == Some(seg_after) || marks.cache_control_segs.contains(&seg_after) {
            breakpoints.push(ids.len());
        }
    }
    breakpoints.sort_unstable();
    breakpoints.dedup();
    let hints = prefix_cache::PromptHints {
        base_end: base_end.filter(|&b| b >= 64),
        pre_gen_end: pre_gen_end.filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p < ids.len()),
        breakpoints,
        session_key: crate::http::session_key_from_region(
            &ids,
            base_end.unwrap_or(0),
            first_turn_end.or(base_end).unwrap_or(ids.len()),
        ),
    };
    Ok((ids, hints))
}

/// Render the prompt as a string with one `IMAGE_SENTINEL` per image part. Scaffolding stays
/// unguarded (and is tokenized with the protocol-aware tokenizer by the multimodal pipeline);
/// data segments pass through `guard_data_segment` so literal protocol markers, guard markers
/// and sentinel text in user/tool/schema content stay data.
pub(crate) fn render_string_with_images(
    messages: &[Qwen4Message],
    tools: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> String {
    let (segs, _) = encode_qwen35_segments(messages, tools, reasoning_effort, true);
    segs.into_iter()
        .map(|seg| {
            if seg.allow_special {
                seg.text
            } else {
                crate::guard_data_segment(seg.text)
            }
        })
        .collect()
}
