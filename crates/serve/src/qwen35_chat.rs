//! Qwen3.5/3.6/3.8 native tool protocol renderer shared by the generation surfaces.
//!
//! Qwen3.x uses the `<tools>` declaration block, `<function=...>` / `<parameter=...>` calls and
//! grouped `<tool_response>` results. This module reuses the Qwen4 rich-message types,
//! normalized tool schemas and content-part rendering while keeping the Qwen3.x template
//! differences (merged leading system block, multi-step `<think>` history rule, grouped tool
//! results) in one place. Ordinary tool-free prompts stay on the generic renderer.

use anyhow::Result;
use serde_json::Value;
use tokenizer::Tokenizer;

use crate::qwen4_chat::{
    as_text, render_content_parts, EncodeSegment, Qwen4ContentPart, Qwen4Message, IM_END, IM_START, THINK_C, THINK_O,
    TOOL_CALL_C, TOOL_CALL_O,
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

/// Cheap structural check for native tool history before the rich parser clones the message
/// history. Mirrors the rich-parser tool-history predicate exactly: a raw `tool` turn, an
/// assistant `tool_calls` array or `tool_use` block, or any `tool_result` block (which
/// `parse_rich_messages` expands into a standalone `tool` turn).
pub(crate) fn raw_messages_have_tool_history(messages: &Value) -> bool {
    let Some(arr) = messages.as_array() else { return false };
    arr.iter().any(|m| {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        if role == "tool" {
            return true;
        }
        let content_blocks = || m.get("content").and_then(|c| c.as_array());
        if content_blocks().is_some_and(|blocks| {
            blocks
                .iter()
                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result"))
        }) {
            return true;
        }
        role == "assistant"
            && (m.get("tool_calls").and_then(|t| t.as_array()).is_some_and(|a| !a.is_empty())
                || content_blocks().is_some_and(|blocks| {
                    blocks
                        .iter()
                        .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                }))
    })
}

/// Render message content parts and trim whitespace only at the outer edges of the rendered
/// content run, matching the Qwen3.x template's `{trimmed content}` slots and Qwen4's
/// first/last-segment rule. Interior whitespace between adjacent text/media parts is preserved.
fn render_trimmed_content_parts(segs: &mut Vec<EncodeSegment>, parts: &[Qwen4ContentPart], image_sentinel: bool) {
    let mut content = Vec::new();
    render_content_parts(&mut content, parts, image_sentinel);
    for seg in content.iter_mut() {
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
    for seg in content.iter_mut().rev() {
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
    segs.extend(content.into_iter().filter(|seg| !seg.text.is_empty()));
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
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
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
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
    image_sentinel: bool,
) -> (Vec<EncodeSegment>, Qwen35SegMarks) {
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
            render_tools_block(&mut segs, tools_norm);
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
                // (or in a history with no user turn at all) carry their `<think>` block; earlier
                // conversation turns render content only.
                if last_user_idx.is_none_or(|u| i > u) {
                    sp(&mut segs, &format!("{THINK_O}\n"));
                    if let Some(rc) = messages[i].reasoning_content.as_deref() {
                        // The streaming driver captures the trailing `\n` of the generated
                        // `<think>...\n</think>` span into `reasoning_content`; strip the outer
                        // whitespace so replaying it emits exactly one `\n` before `</think>`
                        // (matching the official template and preserving KV prefix reuse).
                        dt(&mut segs, rc.trim());
                    }
                    sp(&mut segs, &format!("\n{THINK_C}\n\n"));
                }
                let mut content_segs = Vec::new();
                render_trimmed_content_parts(&mut content_segs, &messages[i].content, image_sentinel);
                // Only assistant text counts as pre-call content; media scaffolding alone does
                // not insert a blank line before `<tool_call>`.
                let has_content = content_segs.iter().any(|s| !s.allow_special && !s.text.is_empty());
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
                        body.push_str(&as_text(v));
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
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, prefix_cache::PromptHints)> {
    let (segs, marks) = encode_qwen35_segments(messages, tools_norm, reasoning_effort, false);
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
    tools_norm: &[Value],
    reasoning_effort: Option<&str>,
) -> String {
    let (segs, _) = encode_qwen35_segments(messages, tools_norm, reasoning_effort, true);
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
