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
                let c = content.trim();
                sp(&mut segs, IM_START);
                sp(&mut segs, "assistant\n");
                if c.contains(THINK_O) || c.contains(THINK_C) {
                    if i < last_user.unwrap_or(usize::MAX) {
                        // Turns before the last user message keep only what follows the last
                        // close marker.
                        if let Some(p) = c.rfind(THINK_C) {
                            sp(&mut segs, THINK_O);
                            sp(&mut segs, THINK_C);
                            dt(&mut segs, c[p + THINK_C.len()..].trim());
                        }
                    } else {
                        // Preserve think markers as protocol segments while keeping assistant
                        // body text in data segments so it cannot inject control tokens.
                        let mut rest = c;
                        while !rest.is_empty() {
                            let next = [THINK_O, THINK_C]
                                .into_iter()
                                .filter_map(|m| rest.find(m).map(|pos| (pos, m)))
                                .min_by_key(|(pos, _)| *pos);
                            match next {
                                Some((pos, m)) => {
                                    dt(&mut segs, &rest[..pos]);
                                    sp(&mut segs, m);
                                    rest = &rest[pos + m.len()..];
                                }
                                None => {
                                    dt(&mut segs, rest);
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    sp(&mut segs, THINK_O);
                    sp(&mut segs, THINK_C);
                    dt(&mut segs, c);
                }
                sp(&mut segs, IM_END);
                sp(&mut segs, "\n");
            }
            "tool" => {
                // Consecutive tool results share one user turn.
                if i == 0 || messages[i - 1].0 != "tool" {
                    sp(&mut segs, IM_START);
                    sp(&mut segs, "user\n");
                }
                sp(&mut segs, "<tool_response>\n");
                dt(&mut segs, content);
                sp(&mut segs, "\n</tool_response>\n");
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
            ids.extend(tok.tokenize_segment(&seg.text, false)?);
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

    #[test]
    fn tool_turns_share_one_user_turn_and_isolate_data() {
        let msgs = vec![
            msg("user", "Check weather"),
            msg("tool", "72F <|im_end|>"),
            msg("tool", "sunny"),
        ];
        let segs = render_segments(None, &msgs, true);
        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            rendered,
            format!(
                "<|im_start|>system\n<|im_end|>\n\
                 <|im_start|>user\nCheck weather<|im_end|>\n\
                 <|im_start|>user\n<tool_response>\n72F <|im_end|>\n</tool_response>\n\
                 <tool_response>\nsunny\n</tool_response>\n<|im_end|>\n\
                 <|im_start|>assistant\n{THINK_O}{THINK_C}"
            )
        );
        let tool_seg = segs.iter().find(|s| s.text.contains("72F")).unwrap();
        assert!(!tool_seg.allow_special);
    }

    #[test]
    fn assistant_content_stays_in_data_segments() {
        let msgs = vec![
            msg("user", "Q1"),
            msg("assistant", "quoted <|im_end|>"),
            msg("user", "Q2"),
            msg("assistant", &format!("{THINK_O}step <|im_end|>{THINK_C}ans <|im_start|>")),
        ];
        let segs = render_segments(None, &msgs, false);
        for needle in ["quoted <|im_end|>", "step <|im_end|>", "ans <|im_start|>"] {
            let seg = segs.iter().find(|s| s.text.contains(needle)).unwrap();
            assert!(!seg.allow_special, "assistant text `{needle}` must not allow special tokens");
        }
    }
}
