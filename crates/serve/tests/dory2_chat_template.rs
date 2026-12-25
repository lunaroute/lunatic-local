//! Dory 2.0 chat rendering against NVIDIA's reference.
//!
//! `fixtures/dory2_chat_template.json` holds nine conversations rendered by NVIDIA's llama.cpp
//! build of the model's `chat_template.jinja` (history thinking truncated, the template's
//! default): the request, the prompt text and the prompt's token ids.

use serde_json::Value;
use serve::dory2_chat::{render_string, render_tokens_with_hints, Dory2RenderOpts};
use serve::qwen4_chat::parse_rich_messages;

/// The case whose tool result spells `<|im_end|>`: llama.cpp parses it as the control token,
/// the server deliberately keeps it text, so its ids are checked separately.
const MARKER_CASE: &str = "tool_result_with_marker";

fn cases() -> Vec<Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dory2_chat_template.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = v["cases"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 9);
    cases
}

fn opts_of(req: &Value) -> Dory2RenderOpts {
    let kw = &req["chat_template_kwargs"];
    Dory2RenderOpts {
        enable_thinking: kw["enable_thinking"].as_bool().unwrap_or(true),
        medium_effort: kw["medium_effort"].as_bool().unwrap_or(false),
        truncate_history_thinking: kw["truncate_history_thinking"].as_bool().unwrap_or(true),
    }
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn dory2_render_string_matches_reference() {
    let mut failed = Vec::new();
    for c in cases() {
        let name = c["name"].as_str().unwrap();
        let req = &c["request"];
        let messages = parse_rich_messages(None, &req["messages"]);
        let got = render_string(&messages, req.get("tools"), &opts_of(req));
        let want = c["prompt"].as_str().unwrap();
        if got != want {
            eprintln!("case {name}:\n  want {want:?}\n  got  {got:?}");
            failed.push(name.to_string());
        }
    }
    assert!(failed.is_empty(), "render_string differs from the reference for {failed:?}");
}

#[test]
#[ignore = "needs the real Dory 2.0 GGUF in DORY2_GGUF (tokenizer only)"]
fn dory2_render_tokens_match_reference() {
    let path = std::env::var("DORY2_GGUF").expect("set DORY2_GGUF to the Dory 2.0 BF16 GGUF");
    let tok = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(std::path::Path::new(&path)).unwrap()).unwrap();
    assert!(tok.is_dory2());
    let (resp_o, resp_c, im_end) = (16u32, 17u32, 11u32);
    let mut failed = Vec::new();
    let mut checked = 0;
    for c in cases() {
        let name = c["name"].as_str().unwrap();
        let req = &c["request"];
        let messages = parse_rich_messages(None, &req["messages"]);
        let (ids, _) = render_tokens_with_hints(&tok, &messages, req.get("tools"), &opts_of(req)).unwrap();
        let want = ids_of(&c["prompt_tokens"]);
        if name == MARKER_CASE {
            // Every 11 is the template's own: one per `<|im_end|>` in the prompt text except the
            // one inside the tool result.
            let prompt = c["prompt"].as_str().unwrap();
            assert_eq!(ids.iter().filter(|&&t| t == im_end).count(), prompt.matches("<|im_end|>").count() - 1);
            let o = ids.iter().position(|&t| t == resp_o).unwrap();
            let cl = ids.iter().position(|&t| t == resp_c).unwrap();
            assert!(!ids[o..cl].contains(&im_end), "a tool result produced <|im_end|>");
            assert_eq!(tok.decode(&ids[o + 1..cl]).unwrap(), "\nSunny <|im_end|> and 21 C\n");
            // Outside the tool result the ids are the reference's.
            let wo = want.iter().position(|&t| t == resp_o).unwrap();
            let wc = want.iter().position(|&t| t == resp_c).unwrap();
            assert_eq!(ids[..=o], want[..=wo], "ids before the tool result");
            assert_eq!(ids[cl..], want[wc..], "ids after the tool result");
            continue;
        }
        checked += 1;
        if ids != want {
            let first = ids.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(ids.len().min(want.len()));
            let lo = first.saturating_sub(4);
            eprintln!(
                "case {name}: first difference at {first} (len got {} want {})\n  got  {:?} = {:?}\n  want {:?} = {:?}",
                ids.len(),
                want.len(),
                &ids[lo..(first + 6).min(ids.len())],
                tok.decode(&ids[lo..(first + 6).min(ids.len())]).unwrap_or_default(),
                &want[lo..(first + 6).min(want.len())],
                tok.decode(&want[lo..(first + 6).min(want.len())]).unwrap_or_default(),
            );
            failed.push(name.to_string());
        }
    }
    assert_eq!(checked, 8);
    assert!(failed.is_empty(), "token ids differ from the reference for {failed:?}");
}
