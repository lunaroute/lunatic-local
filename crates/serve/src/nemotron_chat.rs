//! NVIDIA Nemotron-H (`nemotron_h` / `nemotron_h_moe`) chat rendering.
//!
//! Follows NVIDIA's `chat_template.jinja` for plain chat (system, user, assistant and tool
//! turns). The generation prompt opens a thinking block that the turn closes, or an empty pair
//! when thinking is off, and a history assistant turn without a think block starts with the
//! empty pair. The think markers are ordinary vocabulary tokens rather than specials, so a
//! plain `encode` splits each one into BPE pieces and the model then ends the turn at once;
//! renderer scaffolding is tokenized through `tokenize_protocol_segment` instead.

use anyhow::Result;
use tokenizer::Tokenizer;

use crate::qwen4_chat::{EncodeSegment, IM_END, IM_START, THINK_C, THINK_O};

/// `true` when the turn's generation prompt must not open a thinking block.
pub(crate) fn thinking_off(effort: Option<&str>, enable_thinking: Option<bool>) -> bool {
    match enable_thinking {
        Some(on) => !on,
        None => matches!(effort.map(str::trim), Some("none") | Some("off") | Some("0") | Some("0.0")),
    }
}

/// The vocabulary ID of a ChatML protocol marker that is not a special token (Nemotron-H's think
/// markers). The protocol marker table is resolved before the tokenizer drops its string maps, so a
/// marker encodes to exactly one ID here where `special_id` can no longer find it.
pub(crate) fn marker_id(tok: &Tokenizer, marker: &str) -> Option<u32> {
    let ids = tok.tokenize_protocol_segment(marker).ok()?;
    (ids.len() == 1).then_some(ids[0])
}

/// Tokens in the generation scaffold: the open marker, or the open and close markers.
pub(crate) fn scaffold_len(off: bool) -> usize {
    if off { 2 } else { 1 }
}

fn sp(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment { text: text.to_string(), allow_special: true });
    }
}

fn dt(segs: &mut Vec<EncodeSegment>, text: &str) {
    if !text.is_empty() {
        segs.push(EncodeSegment { text: text.to_string(), allow_special: false });
    }
}

fn turn(segs: &mut Vec<EncodeSegment>, role: &str, content: &str) {
    sp(segs, IM_START);
    sp(segs, role);
    sp(segs, "\n");
    dt(segs, content);
    sp(segs, IM_END);
    sp(segs, "\n");
}

/// Rendered scaffolding and data segments, ending with the generation prompt.
fn render_segments(
    system: Option<&str>,
    messages: &[(String, String)],
    off: bool,
) -> Vec<EncodeSegment> {
    let mut segs = Vec::new();
    // The vendor template always emits a system turn, empty when the request has none.
    turn(&mut segs, "system", system.unwrap_or(""));
    let last_user = messages.iter().rposition(|(role, _)| role == "user");
    for (i, (role, content)) in messages.iter().enumerate() {
        match role.as_str() {
            "assistant" => {
                let mut c = content.trim().to_string();
                if c.contains(THINK_O) || c.contains(THINK_C) {
                    // Turns before the last user message keep only what follows the last
                    // close marker.
                    if i < last_user.unwrap_or(usize::MAX) {
                        c = match c.rfind(THINK_C) {
                            Some(p) => format!("{THINK_O}{THINK_C}{}", c[p + THINK_C.len()..].trim()),
                            None => String::new(),
                        };
                    }
                } else {
                    c = format!("{THINK_O}{THINK_C}{c}");
                }
                sp(&mut segs, IM_START);
                sp(&mut segs, "assistant\n");
                sp(&mut segs, &c);
                sp(&mut segs, IM_END);
                sp(&mut segs, "\n");
            }
            "tool" => {
                // Consecutive tool results share one user turn.
                if i == 0 || messages[i - 1].0 != "tool" {
                    turn(&mut segs, "user", "");
                }
                dt(&mut segs, &format!("-confirm order:{content}\n\n"));
                if i + 1 == messages.len() || messages[i + 1].0 != "tool" {
                    sp(&mut segs, IM_END);
                    sp(&mut segs, "\n");
                }
            }
            _ => turn(&mut segs, role, content),
        }
    }
    sp(&mut segs, IM_START);
    sp(&mut segs, "assistant\n");
    sp(&mut segs, THINK_O);
    if off {
        sp(&mut segs, THINK_C);
    }
    segs
}

pub(crate) fn render_string(system: Option<&str>, messages: &[(String, String)], off: bool) -> String {
    render_segments(system, messages, off).into_iter().map(|s| s.text).collect()
}

pub(crate) fn render_tokens(
    tok: &Tokenizer,
    system: Option<&str>,
    messages: &[(String, String)],
    off: bool,
) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for seg in render_segments(system, messages, off) {
        if seg.allow_special {
            ids.extend(tok.tokenize_protocol_segment(&seg.text)?);
        } else {
            ids.extend(tok.encode(&seg.text)?);
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> (String, String) {
        (role.to_string(), content.to_string())
    }

    #[test]
    fn generation_prompt_matches_vendor_template() {
        let msgs = vec![msg("user", "Hello")];
        let on = render_string(None, &msgs, false);
        assert_eq!(
            on,
            format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n{THINK_O}")
        );
        let off = render_string(None, &msgs, true);
        assert_eq!(
            off,
            format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n{THINK_O}{THINK_C}")
        );
    }

    #[test]
    fn history_assistant_turns_carry_an_empty_think_pair() {
        let msgs = vec![
            msg("user", "Q1"),
            msg("assistant", "A1"),
            msg("user", "Q2"),
            msg("assistant", &format!("{THINK_O}reason{THINK_C}A2")),
            msg("user", "Q3"),
        ];
        let s = render_string(Some("sys"), &msgs, false);
        assert_eq!(
            s,
            format!(
                "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n\
                 <|im_start|>assistant\n{THINK_O}{THINK_C}A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n\
                 <|im_start|>assistant\n{THINK_O}{THINK_C}A2<|im_end|>\n<|im_start|>user\nQ3<|im_end|>\n\
                 <|im_start|>assistant\n{THINK_O}"
            )
        );
    }

    #[test]
    fn thinking_off_follows_enable_thinking_then_effort() {
        assert!(!thinking_off(None, None));
        assert!(thinking_off(None, Some(false)));
        assert!(!thinking_off(Some("none"), Some(true)));
        assert!(thinking_off(Some(" none "), None));
        assert!(thinking_off(Some("high"), None) == false);
        assert_eq!(scaffold_len(false), 1);
        assert_eq!(scaffold_len(true), 2);
    }
}
