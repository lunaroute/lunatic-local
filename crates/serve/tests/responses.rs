//! no-hardware tests for the OpenAI Responses API surface (/v1/responses):
//! input conversion, tool normalization, output rendering, and the
//! thinking/tool-call stream splitter.
use serde_json::json;

fn conv(v: serde_json::Value) -> (serde_json::Value, serde_json::Value) {
    serve::responses::responses_input_to_chat(&v).expect("input conversion")
}

#[test]
fn responses_string_input_and_instructions() {
    let (messages, tools) = conv(json!({
        "instructions": "Be terse.",
        "input": "hello there"
    }));
    assert_eq!(
        messages,
        json!([
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hello there"}
        ])
    );
    assert_eq!(tools, json!([]));
}

#[test]
fn responses_message_items_with_parts() {
    let (messages, _) = conv(json!({
        "instructions": "sys",
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "hi"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAA"}
            ]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "hello"}
            ]},
            {"type": "message", "role": "user", "content": "plain string"}
        ]
    }));
    assert_eq!(
        messages,
        json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
            {"role": "user", "content": "plain string"}
        ])
    );
}

#[test]
fn responses_reasoning_attaches_to_prior_assistant_message() {
    let (messages, _) = conv(json!({
        "input": [
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "answer"}
            ]},
            {"type": "reasoning", "content": [
                {"type": "reasoning_text", "text": "I pondered."}
            ]},
            {"type": "message", "role": "user", "content": "next"}
        ]
    }));
    assert_eq!(messages[0]["reasoning_content"], json!("I pondered."));
    assert_eq!(messages[0]["role"], json!("assistant"));
    assert_eq!(messages.as_array().unwrap().len(), 2);
    assert_eq!(messages[1]["role"], json!("user"));
}

#[test]
fn responses_function_call_round_trip_items() {
    let (messages, _) = conv(json!({
        "input": [
            {"type": "message", "role": "user", "content": "weather?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "18C sunny"}
        ]
    }));
    assert_eq!(messages[1]["role"], json!("assistant"));
    assert_eq!(messages[1]["tool_calls"][0]["id"], json!("call_1"));
    assert_eq!(
        messages[1]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(messages[2], json!({"role": "tool", "tool_call_id": "call_1", "content": "18C sunny"}));
}

#[test]
fn responses_flat_tools_normalized_to_chat_shape() {
    let(_, tools) = conv(json!({
        "input": "hi",
        "tools": [
            {"type": "function", "name": "get_weather", "description": "weather", "parameters": {"type": "object"}}
        ]
    }));
    assert_eq!(
        tools,
        json!([
            {"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object"}}}
        ])
    );
}

#[test]
fn responses_typeless_tool_is_typed_like_the_sibling_surfaces() {
    // chat/messages accept a tool object without `type` and type it `function`; dropping it here
    // returned 200 with no tools rendered at all.
    let (_, tools) = conv(json!({
        "input": "hi",
        "tools": [
            {"name": "get_weather", "description": "w", "parameters": {"type": "object"}},
            {"name": "Read", "description": "r", "input_schema": {"type": "object"}}
        ]
    }));
    assert_eq!(
        tools,
        json!([
            {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "Read", "description": "r", "parameters": {"type": "object"}}}
        ])
    );
    // Non-object entries are still ignored, and unknown *types* still 400.
    let (_, tools) = conv(json!({"input": "hi", "tools": ["nope", 7]}));
    assert_eq!(tools, json!([]));
    assert!(serve::responses::responses_input_to_chat(&json!({
        "input": "hi",
        "tools": [{"type": "web_search"}]
    }))
    .is_err());
}

#[test]
fn responses_unknown_items_skipped_but_item_reference_rejected() {
    let e = serve::responses::responses_input_to_chat(&json!({
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "something_new", "whatever": 1}
        ]
    }));
    assert!(e.is_ok());
    let e = serve::responses::responses_input_to_chat(&json!({
        "previous_response_id": "resp_1",
        "input": [
            {"type": "item_reference", "id": "msg_1"}
        ]
    }));
    assert!(e.is_err());
}

#[test]
fn responses_max_output_tokens_default_is_generous() {
    // The v0.4.3 default of 512 silently starved thinking models (every turn
    // came back empty); the default is now bounded by context, not a flat 512.
    let v = json!({"input": "hi"});
    assert_eq!(serve::responses::resolve_max_new(&v, 2048), 2048);
    assert_eq!(serve::responses::resolve_max_new(&v, 131072), 8192);
    let v = json!({"input": "hi", "max_output_tokens": 100});
    assert_eq!(serve::responses::resolve_max_new(&v, 2048), 100);
    // chat-completions field names must work through the same resolver
    let v = json!({"max_tokens": 7});
    assert_eq!(serve::responses::resolve_max_new(&v, 2048), 7);
    let v = json!({"max_completion_tokens": 9});
    assert_eq!(serve::responses::resolve_max_new(&v, 2048), 9);
}

#[test]
fn responses_output_object_shapes() {
    let out = serve::responses::build_output_items(
        Some("thinking hard"),
        Some("the answer"),
        &[(0, "get_weather".to_string(), json!({"city": "Paris"}))],
    );
    assert_eq!(out[0]["type"], json!("reasoning"));
    assert_eq!(out[0]["content"][0]["type"], json!("reasoning_text"));
    assert_eq!(out[1]["type"], json!("message"));
    assert_eq!(out[1]["content"][0]["type"], json!("output_text"));
    assert_eq!(out[1]["content"][0]["text"], json!("the answer"));
    assert_eq!(out[2]["type"], json!("function_call"));
    assert_eq!(out[2]["name"], json!("get_weather"));
    assert_eq!(out[2]["arguments"], json!("{\"city\":\"Paris\"}"));
    assert!(out[2]["call_id"].as_str().unwrap().starts_with("call_"));
}

#[test]
fn responses_output_object_omits_empty_pieces() {
    let out = serve::responses::build_output_items(None, None, &[]);
    assert!(out.is_empty());
    let out = serve::responses::build_output_items(Some("only reasoning, truncated"), None, &[]);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["type"], json!("reasoning"));
}

// ---- stream splitter: routing generated text into reasoning / content / tool calls ----

use serve::qwen4_chat::{THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O};
use serve::responses::{GenStreamSplit, StreamPiece};

fn drain(split: &mut GenStreamSplit, chunks: &[&str]) -> Vec<StreamPiece> {
    let mut out = Vec::new();
    for c in chunks {
        out.extend(split.feed(c));
    }
    out
}

#[test]
fn split_thinking_then_content() {
    let mut s = GenStreamSplit::new(true);
    let pieces = drain(&mut s, &["The user", " asks.", THINK_C, "Four", " is", " 2+2."]);
    let reasoning: String = pieces
        .iter()
        .filter_map(|p| match p {
            StreamPiece::Reasoning(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    let content: String = pieces
        .iter()
        .filter_map(|p| match p {
            StreamPiece::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "The user asks.");
    assert_eq!(content, "Four is 2+2.");
}

#[test]
fn split_tool_call_markup_routed_to_tool_pieces() {
    let mut s = GenStreamSplit::new(false);
    let pieces = drain(
        &mut s,
        &[
            "I will call.",
            TOOL_CALL_O,
            "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
            TOOL_CALL_C,
            " done",
        ],
    );
    let content: String = pieces
        .iter()
        .filter_map(|p| match p {
            StreamPiece::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "I will call. done");
    let calls: Vec<_> = pieces
        .iter()
        .filter_map(|p| match p {
            StreamPiece::ToolCall(name, args) => Some((name.clone(), args.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(calls, vec![("get_weather".to_string(), json!({"city": "Paris"}))]);
}

#[test]
fn split_leading_think_open_when_not_prefilled() {
    let mut s = GenStreamSplit::new(false);
    let pieces = drain(&mut s, &[THINK_O, "reason", THINK_C, "ans"]);
    let content: String = pieces
        .iter()
        .filter_map(|p| match p {
            StreamPiece::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "ans");
}

#[test]
fn split_truncated_thinking_yields_reasoning_only() {
    let mut s = GenStreamSplit::new(true);
    let pieces = drain(&mut s, &["partial thought"]);
    assert!(matches!(pieces[0], StreamPiece::Reasoning(_)));
    assert_eq!(pieces.len(), 1);
}

#[test]
fn responses_reasoning_followed_by_function_call_attaches_and_does_not_leak() {
    let body = json!({
        "input": [
            {"type": "message", "role": "user", "content": "Check files."},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Plan turn 1."}]},
            {"type": "function_call", "call_id": "call_1", "name": "ls", "arguments": "{\"path\":\".\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "README.md"},
            {"type": "message", "role": "assistant", "content": "Found README.md."},
            {"type": "message", "role": "user", "content": "Thanks"}
        ]
    });
    let (messages, _) = conv(body);
    let arr = messages.as_array().unwrap();
    // Turn 1 assistant message (created by function_call) MUST carry "Plan turn 1."
    assert_eq!(arr[1]["role"], "assistant");
    assert_eq!(arr[1]["reasoning_content"], json!("Plan turn 1."));
    assert_eq!(arr[1]["tool_calls"][0]["function"]["name"], "ls");
    // Turn 2 assistant message MUST NOT inherit stale pending_reasoning from Turn 1!
    assert_eq!(arr[3]["role"], "assistant");
    assert!(arr[3].get("reasoning_content").is_none());
}
