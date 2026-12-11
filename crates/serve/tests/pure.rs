//! no-hardware tests: template shape, utf-8 boundary logic
use serve::Engine;

#[test]
fn chat_render_shape() {
    let s = Engine::render_chat(
        Some("You are terse."),
        &[
            ("user".into(), "hi".into()),
            ("assistant".into(), "hello".into()),
            ("user".into(), "bye".into()),
        ],
    );
    assert_eq!(
        s,
        "<|im_start|>system\nYou are terse.<|im_end|>\n\
         <|im_start|>user\nhi<|im_end|>\n\
         <|im_start|>assistant\nhello<|im_end|>\n\
         <|im_start|>user\nbye<|im_end|>\n\
         <|im_start|>assistant\n"
    );
    let s2 = Engine::render_chat(None, &[("user".into(), "hi".into())]);
    assert!(s2.starts_with("<|im_start|>user\n"));
    assert!(s2.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn utf8_boundary_holds_partial_tails() {
    let full = "héllo".as_bytes(); // é is 2 bytes
    assert_eq!(serve::http::utf8_boundary(full), full.len());
    assert_eq!(serve::http::utf8_boundary(&full[..2]), 1); // é's first byte only: hold back
    assert_eq!(serve::http::utf8_boundary(&full[..3]), 3); // é complete: emit through
    let e = "a🎉b".as_bytes(); // emoji is 4 bytes
    assert_eq!(serve::http::utf8_boundary(&e[..3]), 1);
    assert_eq!(serve::http::utf8_boundary(e), e.len());
}

#[test]
fn inkling_chat_render_shape() {
    let s = Engine::render_chat_inkling(
        Some("Be brief."),
        &[("user".into(), "2+2?".into())],
    );
    assert_eq!(
        s,
        "<|message_system|><|content_text|>Be brief.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_user|><|content_text|>2+2?<|end_message|>\
         <|message_model|><|content_thinking|>Respond directly.<|end_message|>\
         <|message_model|><|content_text|>"
    );
    let s_high = Engine::render_chat_inkling_effort(
        None,
        &[("user".into(), "2+2?".into())],
        Some("high"),
    );
    assert_eq!(
        s_high,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>2+2?<|end_message|>\
         <|message_model|><|content_thinking|>"
    );
}

#[test]
fn boundary_empty_and_ascii() {
    assert_eq!(serve::http::utf8_boundary(b""), 0);
    assert_eq!(serve::http::utf8_boundary(b"abc"), 3);
}

#[test]
fn decision_math_and_confidence() {
    use serve::decisions::{confidence_from_probs, logsumexp, softmax};
    let lse = logsumexp(&[10.0, 10.0]);
    assert!((lse - (10.0 + 2.0f64.ln())).abs() < 1e-9);
    let p_uniform = softmax(&[0.0, 0.0, 0.0]);
    assert!((p_uniform.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(confidence_from_probs(&p_uniform) < 1e-9);
    let p_sharp = softmax(&[20.0, 0.0, 0.0]);
    assert!(confidence_from_probs(&p_sharp) > 0.999);
    assert_eq!(confidence_from_probs(&[1.0]), 1.0);
}

#[test]
fn openai_decisions_parse_validate_and_format() {
    use serve::decisions::{
        format_openai_response, parse_openai_decision, DecisionAnswer, QuestionKind,
    };
    // stream: true must return 400
    let err = parse_openai_decision(br#"{"model":"m","input":"hi","stream":true,"questions":[{"type":"predicate","instructions":"ok?"}]}"#).err().unwrap();
    assert_eq!(err.status, hyper::StatusCode::BAD_REQUEST);

    // Typed choices distinguish string "true" from bool true, plus input_json & tool calls!
    let req = serde_json::json!({
        "model": "gpt-6-luna",
        "input": [
            {"role": "user", "content": [
                {"type": "input_text", "text": "Refund request"},
                {"type": "input_json", "data": {"order_id": 42, "charged_times": 2}}
            ]},
            {"type": "function_call", "name": "lookup_order", "arguments": "{\"id\":42}"},
            {"type": "function_call_output", "call_id": "c1", "output": "duplicate"}
        ],
        "questions": [
            {"type": "predicate", "name": "dup", "instructions": "Duplicate charge?"},
            {"type": "choice", "name": "escalate", "instructions": "Escalate?", "choices": [
                {"value": true, "description": "Escalate to human"},
                {"value": false, "description": "Auto-handle"},
                {"value": "true", "description": "String literal distinct from bool"}
            ]},
            {"type": "score", "name": "urgency", "instructions": "Urgency", "levels": [
                {"label": "low"}, {"label": "high", "description": "Immediate"}
            ]}
        ]
    });
    let parsed = parse_openai_decision(req.to_string().as_bytes()).unwrap();
    assert!(parsed.input.rendered_state.contains("order_id"));
    assert!(parsed.input.rendered_state.contains("[tool_call lookup_order]"));
    assert_eq!(parsed.questions.len(), 3);
    assert!(matches!(parsed.questions[1].kind, QuestionKind::Choice { ref options, .. } if options.len() == 3));

    let resp = format_openai_response(
        "test-model",
        &parsed.questions,
        &[
            DecisionAnswer::Boolean { prob_true: 0.95 },
            DecisionAnswer::Choice { winner_idx: 0, confidence: 0.85, probs: vec![0.9, 0.05, 0.05] },
            DecisionAnswer::Score { expected: 0.8, confidence: 0.6, probs: vec![0.2, 0.8] },
        ],
        100,
        75,
    );
    assert_eq!(resp["model"], "test-model");
    assert_eq!(resp["answers"][0]["type"], "predicate");
    assert_eq!(resp["answers"][0]["name"], "dup");
    assert_eq!(resp["answers"][1]["choice"], true);
    assert_eq!(resp["answers"][2]["score"], 0.8);
    assert_eq!(resp["usage"]["input_tokens_details"]["cached_tokens"], 75);
    assert_eq!(resp["usage"]["output_tokens"], 0);
}

#[test]
fn systemone_json_multipart_and_image_validation() {
    use serve::decisions::{
        format_systemone_response, parse_systemone_request, DecisionAnswer, ImageFormat,
    };

    // Valid synthetic PNG header (320x320 passes 280..=1568)
    let make_png = |w: u32, h: u32| -> Vec<u8> {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
        b.extend_from_slice(&w.to_be_bytes());
        b.extend_from_slice(&h.to_be_bytes());
        b.extend_from_slice(&[8, 2, 0, 0, 0]);
        b
    };

    // Missing TypeSafe-Danger-Zone-Images header on assets -> 400
    let body_asset = serde_json::json!({
        "model": "jev-latest",
        "state": "Inspect photo1",
        "questions": {"dmg": {"type": "noul", "instructions": "Damaged?"}},
        "assets": {"photo1": {"type": "image", "format": "png", "part": "img0"}}
    });
    let err = parse_systemone_request("application/json", false, body_asset.to_string().as_bytes()).err().unwrap();
    assert_eq!(err.status, hyper::StatusCode::BAD_REQUEST);

    // Multipart/form-data with valid 320x320 PNG succeeds in parsing & captures ImageAsset
    let png320 = make_png(320, 320);
    let mut mp = Vec::new();
    mp.extend_from_slice(b"--BOUND\r\nContent-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n");
    mp.extend_from_slice(body_asset.to_string().as_bytes());
    mp.extend_from_slice(b"\r\n--BOUND\r\nContent-Disposition: form-data; name=\"img0\"\r\nContent-Type: image/png\r\n\r\n");
    mp.extend_from_slice(&png320);
    mp.extend_from_slice(b"\r\n--BOUND--\r\n");
    let parsed_mp = parse_systemone_request("multipart/form-data; boundary=BOUND", true, &mp).unwrap();
    assert_eq!(parsed_mp.input.images.len(), 1);
    assert_eq!(parsed_mp.input.images[0].format, ImageFormat::Png);
    assert_eq!((parsed_mp.input.images[0].width, parsed_mp.input.images[0].height), (320, 320));

    // Undersized 16x16 PNG rejected with 400
    let png16 = make_png(16, 16);
    let mut mp_small = Vec::new();
    mp_small.extend_from_slice(b"--BOUND\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n");
    mp_small.extend_from_slice(body_asset.to_string().as_bytes());
    mp_small.extend_from_slice(b"\r\n--BOUND\r\nContent-Disposition: form-data; name=\"img0\"\r\n\r\n");
    mp_small.extend_from_slice(&png16);
    mp_small.extend_from_slice(b"\r\n--BOUND--\r\n");
    let err_small = parse_systemone_request("multipart/form-data; boundary=BOUND", true, &mp_small).err().unwrap();
    assert_eq!(err_small.status, hyper::StatusCode::BAD_REQUEST);

    // Text-only mixed noul + choice + score JSON parses & formats exact System One response
    let body_txt = serde_json::json!({
        "model": "jev-latest",
        "state": {"message": "Charged twice!"},
        "questions": {
            "billing": {"type": "noul", "instructions": "Is this billing?"},
            "dept": {"type": "choice", "instructions": "Team?", "criteria": {"billing": "Money", "tech": null}},
            "urg": {"type": "score", "instructions": "Urgency?", "criteria": ["Low", "Med", "High"]}
        }
    });
    let parsed = parse_systemone_request("application/json", false, body_txt.to_string().as_bytes()).unwrap();
    let mut answers = Vec::new();
    for q in &parsed.questions {
        match q.id.as_deref() {
            Some("billing") => answers.push(DecisionAnswer::Boolean { prob_true: 0.97 }),
            Some("dept") => answers.push(DecisionAnswer::Choice { winner_idx: 0, confidence: 0.9, probs: vec![0.95, 0.05] }),
            Some("urg") => answers.push(DecisionAnswer::Score { expected: 1.7, confidence: 0.65, probs: vec![0.1, 0.1, 0.8] }),
            _ => unreachable!(),
        }
    }
    let resp = format_systemone_response("Flint-v1.1", &parsed.questions, &answers, 80, 3);
    assert_eq!(resp["answers"]["billing"]["type"], "noul");
    assert_eq!(resp["answers"]["billing"]["noul"], 0.97);
    assert_eq!(resp["answers"]["dept"]["choice"], "billing");
    assert_eq!(resp["answers"]["urg"]["legend"]["2"], "High");
    assert_eq!(resp["usage"]["output_tokens"], 3);

    // Box coordinate parser & formatter (normalized JSON, Qwen-VL 0..1000 bbox_2d, bracket fallback, clamping)
    use serve::decisions::parse_box_coords;
    assert_eq!(parse_box_coords(r#"{"top": 0.1, "left": 0.2, "bottom": 0.8, "right": 0.9}"#), Some((0.1, 0.8, 0.2, 0.9)));
    assert_eq!(parse_box_coords(r#"{"bbox_2d": [280, 520, 680, 750]}"#), Some((0.52, 0.75, 0.28, 0.68)));
    assert_eq!(parse_box_coords("[250, 100, 750, 900]"), Some((0.1, 0.9, 0.25, 0.75)));
    assert_eq!(parse_box_coords(r#"{"top": 0.9, "bottom": 0.2, "left": 1.2, "right": -0.1}"#), Some((0.2, 0.9, 0.0, 1.0)));
    assert_eq!(parse_box_coords("not a bounding box"), None);
}

#[cfg(not(feature = "cuda"))]
#[test]
fn dir_model_without_cuda_feature_gives_clear_error() {
    let dir = tempfile::tempdir().unwrap();
    let err = match Engine::open(dir.path(), 512) {
        Ok(_) => panic!("expected error opening directory without --features cuda"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("--features cuda"), "unexpected error: {err}");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_toy_engine_serves_greedy_and_sampled_tokens_without_vulkan() -> anyhow::Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let mut eng = Engine::open(dir.path(), 512)?;
    assert!(eng.is_inkling());

    let prompt = eng.render_for_model(None, &[("user".into(), "hi".into())]);
    let ids = eng.tok.encode(&prompt)?;
    let eos = eng.tok.eos();

    let mut greedy_toks = Vec::new();
    let n1 = eng.chat_tokens(&ids, 12, None, &mut |t| {
        if t == eos || t == 256 {
            return false;
        }
        greedy_toks.push(t);
        true
    })?;
    assert!(!greedy_toks.is_empty() && n1 >= greedy_toks.len());

    let scfg = model::sample::SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0 };
    let mut sampled_toks = Vec::new();
    let _ = eng.chat_tokens(&ids, 8, Some((&scfg, 42)), &mut |t| {
        if t == eos || t == 256 {
            return false;
        }
        sampled_toks.push(t);
        true
    })?;
    assert!(!sampled_toks.is_empty());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_engine_supports_kv_fp8_and_chunk_opts() -> anyhow::Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let mut eng = Engine::open_with_cuda_opts(dir.path(), None, 3, 512, Some(32), true)?;
    assert!(eng.has_draft());
    assert!(eng.kv_fp8());
    let prompt = eng.render_for_model(None, &[("user".into(), "test".into())]);
    let ids = eng.tok.encode(&prompt)?;
    let mut toks = Vec::new();
    let _ = eng.chat_tokens(&ids, 8, None, &mut |t| {
        toks.push(t);
        true
    })?;
    assert_eq!(toks.len(), 8);
    drop(eng);

    // Also verify ctx > 196_608 auto-enables kv_fp8 and n_draft == 0 skips MTP cleanly!
    let eng_auto = Engine::open_with_draft(dir.path(), None, 0, 196_609)?;
    assert!(!eng_auto.has_draft());
    assert!(eng_auto.kv_fp8());
    Ok(())
}

// ---- HTTP API parity & fortification unit tests ----

/// Build a real byte-level `Tokenizer` (all 256 byte tokens + Qwen4/vision specials) via `from_hf_dir`.
fn make_test_tokenizer(qwen4: bool) -> tokenizer::Tokenizer {
    let dir = tempfile::tempdir().unwrap();
    let mut vocab = serde_json::Map::new();
    let mut extra_idx = 0u32;
    for b in 0u8..=255u8 {
        let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            b as u32
        } else {
            let c = 256 + extra_idx;
            extra_idx += 1;
            c
        };
        let s = char::from_u32(cpt).unwrap().to_string();
        vocab.insert(s, serde_json::json!(b as u32));
    }
    let specials = [
        (256u32, "<|im_start|>"),
        (257, "<|im_end|>"),
        (258, "<|endoftext|>"),
        (259, "<think>"),
        (260, "</think>"),
        (261, "<tool_call>"),
        (262, "</tool_call>"),
        (263, "<|vision_start|>"),
        (264, "<|vision_end|>"),
    ];
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|(id, content)| serde_json::json!({"id": id, "content": content, "special": true}))
        .collect();
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        },
        "added_tokens": added
    });
    std::fs::write(dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();
    let cfg_json = if qwen4 {
        serde_json::json!({"model_type": "qwen4"})
    } else {
        serde_json::json!({"model_type": "qwen35"})
    };
    std::fs::write(dir.path().join("config.json"), cfg_json.to_string()).unwrap();
    let tok_cfg = serde_json::json!({"eos_token": "<|im_end|>"});
    std::fs::write(dir.path().join("tokenizer_config.json"), tok_cfg.to_string()).unwrap();
    tokenizer::Tokenizer::from_hf_dir(dir.path()).unwrap()
}

#[test]
fn resolve_model_name_falls_back_on_generic_model_or_missing() {
    use std::path::Path;
    let p = Path::new("/home/admin/models/Qwen4-35B-A3B-abliterated-Mix-33G.gguf");
    assert_eq!(
        serve::resolve_model_name(Some("Model"), p),
        "Qwen4-35B-A3B-abliterated-Mix-33G"
    );
    assert_eq!(
        serve::resolve_model_name(Some("  model "), p),
        "Qwen4-35B-A3B-abliterated-Mix-33G"
    );
    assert_eq!(
        serve::resolve_model_name(None, p),
        "Qwen4-35B-A3B-abliterated-Mix-33G"
    );
    assert_eq!(
        serve::resolve_model_name(Some(""), p),
        "Qwen4-35B-A3B-abliterated-Mix-33G"
    );
    assert_eq!(
        serve::resolve_model_name(Some("Qwen3.5-9B"), p),
        "Qwen3.5-9B"
    );
    assert_eq!(
        serve::resolve_model_name(None, Path::new("/")),
        "lunatic-local"
    );
}

#[test]
fn models_list_includes_standard_fields_and_preserves_existing() {
    let v = serve::http::format_models_list("Qwen4-35B-A3B", 1_700_000_000, 131_072, true);
    assert_eq!(v["object"], "list");
    let m = &v["data"][0];
    assert_eq!(m["id"], "Qwen4-35B-A3B");
    assert_eq!(m["object"], "model");
    assert_eq!(m["created"], 1_700_000_000);
    assert_eq!(m["owned_by"], "lunatic-local");
    assert_eq!(m["max_model_len"], 131_072);
    assert_eq!(m["surfaces"], serde_json::json!(["chat", "decisions", "systemone"]));
    assert_eq!(m["vision"], true);
}

#[test]
fn sample_of_honors_seed_and_min_p() {
    assert!(serve::http::sample_of(&serde_json::json!({"temperature": 0.0, "seed": 42})).is_none());

    let (cfg, seed) = serve::http::sample_of(&serde_json::json!({
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 32,
        "min_p": 0.05,
        "seed": 12345
    }))
    .unwrap();
    assert!((cfg.temp - 0.7).abs() < 1e-6);
    assert!((cfg.top_p - 0.9).abs() < 1e-6);
    assert_eq!(cfg.top_k, 32);
    assert!((cfg.min_p - 0.05).abs() < 1e-6);
    assert_eq!(seed, 12345);

    // Negative signed seed is accepted as bit-pattern u64; out-of-range min_p clamps to [0, 1]
    let (cfg2, seed2) = serve::http::sample_of(&serde_json::json!({
        "temperature": 1.0,
        "min_p": 2.5,
        "seed": -1
    }))
    .unwrap();
    assert_eq!(cfg2.min_p, 1.0);
    assert_eq!(seed2, u64::MAX);
}

#[test]
fn stop_matcher_handles_multi_token_and_utf8_boundaries() {
    use serve::http::{parse_stop_sequences, StopMatcher, StopStep};

    assert_eq!(
        parse_stop_sequences(Some(&serde_json::json!("END")), true).unwrap(),
        vec!["END".to_string()]
    );
    assert!(parse_stop_sequences(Some(&serde_json::json!("END")), false).is_err());
    assert_eq!(
        parse_stop_sequences(Some(&serde_json::json!(["\nUser:", "END"])), false).unwrap(),
        vec!["\nUser:".to_string(), "END".to_string()]
    );
    assert!(parse_stop_sequences(Some(&serde_json::json!([123])), true).is_err());

    // Stop sequence split across chunks + multi-byte UTF-8 right at the holdback boundary
    let mut m = StopMatcher::new(vec!["STOP".into(), "END".into()]);
    let mut emitted = String::new();
    for chunk in ["hé", "llo ", "ST", "OP", "ignored"] {
        match m.push(chunk) {
            StopStep::Continue(s) => emitted.push_str(&s),
            StopStep::Matched { emit, stop } => {
                emitted.push_str(&emit);
                assert_eq!(stop, "STOP");
                break;
            }
        }
    }
    assert_eq!(emitted, "héllo ");

    // Holdback cutting through a 4-byte emoji never panics and flushes cleanly on finish()
    let mut m2 = StopMatcher::new(vec!["ab".into()]);
    let mut out2 = String::new();
    for chunk in ["🎉", "x", "a"] {
        match m2.push(chunk) {
            StopStep::Continue(s) => out2.push_str(&s),
            StopStep::Matched { .. } => panic!("unexpected match"),
        }
    }
    out2.push_str(&m2.finish());
    assert_eq!(out2, "🎉xa");
}

#[test]
fn parse_anthropic_system_handles_string_and_block_array() {
    use serve::http::parse_anthropic_system;

    assert_eq!(parse_anthropic_system(None).unwrap(), None);
    assert_eq!(parse_anthropic_system(Some(&serde_json::json!(null))).unwrap(), None);
    assert_eq!(
        parse_anthropic_system(Some(&serde_json::json!("Be terse."))).unwrap(),
        Some("Be terse.".to_string())
    );
    assert_eq!(
        parse_anthropic_system(Some(&serde_json::json!([
            {"type": "text", "text": "Part one.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Part two."}
        ])))
        .unwrap(),
        Some("Part one.\nPart two.".to_string())
    );
    assert!(parse_anthropic_system(Some(&serde_json::json!(42))).is_err());
    assert!(parse_anthropic_system(Some(&serde_json::json!(["raw string"]))).is_err());
    assert!(parse_anthropic_system(Some(&serde_json::json!([{"type": "text"}]))).is_err());
}

#[test]
fn parse_completion_prompt_validates_supported_shapes() {
    use serve::http::{parse_completion_prompt, CompletionPrompt};

    assert_eq!(
        parse_completion_prompt(&serde_json::json!({"prompt": "hi"}), 1000).unwrap(),
        CompletionPrompt::Text("hi".into())
    );
    assert_eq!(
        parse_completion_prompt(&serde_json::json!({"prompt": ["hi"]}), 1000).unwrap(),
        CompletionPrompt::Text("hi".into())
    );
    assert_eq!(
        parse_completion_prompt(&serde_json::json!({"prompt": [1, 2, 3]}), 1000).unwrap(),
        CompletionPrompt::Ids(vec![1, 2, 3])
    );
    assert!(parse_completion_prompt(&serde_json::json!({"prompt": ["a", "b"]}), 1000).is_err());
    assert!(parse_completion_prompt(&serde_json::json!({}), 1000).is_err());
    assert!(parse_completion_prompt(&serde_json::json!({"prompt": []}), 1000).is_err());
    assert!(parse_completion_prompt(&serde_json::json!({"prompt": [1000]}), 1000).is_err());
    assert!(parse_completion_prompt(&serde_json::json!({"prompt": [-1]}), 1000).is_err());
    assert!(parse_completion_prompt(&serde_json::json!({"prompt": ["a", 1]}), 1000).is_err());
}

#[test]
fn qwen4_sse_stream_separates_reasoning_content_and_applies_stops() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer(true);
    let id_think_c = tok.special_id("</think>").unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for id in tok.encode_ordinary("step 1").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_think_c).unwrap();
        for id in tok.encode_ordinary("answer!STOPextra").unwrap() {
            tx.send(id).unwrap();
        }
        drop(tx);

        let mut reasoning = String::new();
        let mut content = String::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            true,
            64,
            vec!["STOP".into()],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Reasoning(s) => reasoning.push_str(&s),
                    OpenAiDelta::Content(s) => content.push_str(&s),
                    OpenAiDelta::ToolCall { .. } => panic!("unexpected tool call"),
                }
                true
            },
        )
        .await;
        assert_eq!(reasoning, "step 1");
        assert_eq!(content, "answer!");
        assert_eq!(finish, "stop");
    });
}

#[test]
fn qwen4_sse_stream_parses_single_and_parallel_tool_calls() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer(true);
    let id_think_c = tok.special_id("</think>").unwrap();
    let id_tc_o = tok.special_id("<tool_call>").unwrap();
    let id_tc_c = tok.special_id("</tool_call>").unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for id in tok.encode_ordinary("checking tools").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_think_c).unwrap();
        for id in tok.encode_ordinary("Running two commands.\n").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_tc_o).unwrap();
        for id in tok
            .encode_ordinary("\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n")
            .unwrap()
        {
            tx.send(id).unwrap();
        }
        tx.send(id_tc_c).unwrap();
        for id in tok.encode_ordinary("\n").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_tc_o).unwrap();
        for id in tok
            .encode_ordinary("\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n")
            .unwrap()
        {
            tx.send(id).unwrap();
        }
        tx.send(id_tc_c).unwrap();
        drop(tx);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools: Vec<(usize, String, serde_json::Value)> = Vec::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            true,
            128,
            vec!["STOP".into()],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Reasoning(s) => reasoning.push_str(&s),
                    OpenAiDelta::Content(s) => content.push_str(&s),
                    OpenAiDelta::ToolCall { index, name, arguments } => {
                        tools.push((index, name, serde_json::from_str(&arguments).unwrap()));
                    }
                }
                true
            },
        )
        .await;
        assert_eq!(reasoning, "checking tools");
        assert_eq!(content, "Running two commands.\n");
        assert_eq!(finish, "tool_calls");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0], (0, "bash".into(), serde_json::json!({"command": "echo hi"})));
        assert_eq!(
            tools[1],
            (1, "read".into(), serde_json::json!({"path": "README.md", "limit": 50}))
        );
    });
}

#[test]
fn drive_text_stream_returns_matched_stop_sequence() {
    use serve::http::drive_text_stream;

    let tok = make_test_tokenizer(false);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for id in tok.encode_ordinary("hello\nUser: trailing").unwrap() {
            tx.send(id).unwrap();
        }
        drop(tx);

        let mut out = String::new();
        let (_n, matched) = drive_text_stream(&tok, vec!["\nUser:".into()], rx, &mut |d| {
            out.push_str(&d);
            true
        })
        .await;
        assert_eq!(out, "hello");
        assert_eq!(matched.as_deref(), Some("\nUser:"));
    });
}

#[test]
fn prepare_prompt_matches_system_block_array_token_count() {
    use serve::http::{parse_anthropic_system, prepare_prompt};
    use serve::{GenReq, ModelDialect};

    let tok = make_test_tokenizer(false);
    let system_arr = parse_anthropic_system(Some(&serde_json::json!([
        {"type": "text", "text": "Be concise."},
        {"type": "text", "text": "Reply in JSON."}
    ])))
    .unwrap();
    let req_arr = GenReq {
        messages: vec![("user".into(), "hi".into())],
        system: system_arr,
        max_new: 0,
        sample: None,
        stream: false,
        reasoning_effort: None,
    };
    let req_str = GenReq {
        messages: vec![("user".into(), "hi".into())],
        system: Some("Be concise.\nReply in JSON.".into()),
        max_new: 0,
        sample: None,
        stream: false,
        reasoning_effort: None,
    };
    let p_arr = prepare_prompt(&tok, ModelDialect::Qwen, false, &[], None, &req_arr, vec![], None).unwrap();
    let p_str = prepare_prompt(&tok, ModelDialect::Qwen, false, &[], None, &req_str, vec![], None).unwrap();
    assert_eq!(p_arr.ids, p_str.ids);
    assert!(!p_arr.ids.is_empty());
}
