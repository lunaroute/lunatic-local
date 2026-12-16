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
            false,
            false,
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
            false,
            false,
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

#[test]
fn issue27_qwen4_anthropic_thinking_stray_close_and_sse_disconnect() {
    use serve::http::{drive_openai_chat_stream, prepare_prompt, OpenAiDelta};
    use serve::qwen4_chat::parse_qwen4_generated_ids;
    use serve::{GenReq, ModelDialect};

    let tok = make_test_tokenizer(true);
    let id_think_c = tok.special_id("</think>").unwrap();

    // 1. Anthropic `thinking: {type: "disabled"}` closes `<think></think>` (`qwen4_thinking_open == false`),
    //    and `thinking: {type: "enabled", budget_tokens: 1024}` opens `<think>` (`qwen4_thinking_open == true`).
    let req = GenReq {
        messages: vec![("user".into(), "ping".into())],
        system: None,
        max_new: 16,
        sample: None,
        stream: false,
        reasoning_effort: None,
    };
    let p_dis = prepare_prompt(
        &tok,
        ModelDialect::Qwen,
        true,
        &[],
        None,
        &req,
        vec![],
        Some(&serde_json::json!({"messages": [{"role": "user", "content": "ping"}], "thinking": {"type": "disabled"}})),
    )
    .unwrap();
    assert!(!p_dis.qwen4_thinking_open, "Anthropic thinking.type=disabled must close <think></think>");

    let p_en = prepare_prompt(
        &tok,
        ModelDialect::Qwen,
        true,
        &[],
        None,
        &req,
        vec![],
        Some(&serde_json::json!({"messages": [{"role": "user", "content": "ping"}], "thinking": {"type": "enabled", "budget_tokens": 1024}})),
    )
    .unwrap();
    assert!(p_en.qwen4_thinking_open, "Anthropic thinking.type=enabled must open <think>");

    // 2. Stray leading `</think>` when `qwen4_thinking_open == false` (`reasoning_effort: "none"`)
    //    must NEVER leak `"</think>"` into `content` in either non-streaming or streaming parsers!
    let mut stray_ids = vec![id_think_c];
    stray_ids.extend(tok.encode_ordinary("works\nThe command ran successfully.").unwrap());
    let parsed = parse_qwen4_generated_ids(&tok, &stray_ids, false);
    assert_eq!(parsed.reasoning_content, None);
    assert_eq!(parsed.content.as_deref(), Some("works\nThe command ran successfully."));

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &stray_ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let mut content = String::new();
        let (_n, finish) = drive_openai_chat_stream(&tok, true, false, false, false, 64, vec![], rx, &mut |d| {
            if let OpenAiDelta::Content(s) = d {
                content.push_str(&s);
            }
            true
        })
        .await;
        assert_eq!(content, "works\nThe command ran successfully.");
        assert_eq!(finish, "stop");

        // 3. Verify `emit(...) -> false` (client SSE disconnect) immediately drops `rx` so `tx.is_closed()`
        //    turns `true` on the producer side instead of draining all `max_new = 32768` tokens!
        let (tx_live, rx_live) = tokio::sync::mpsc::unbounded_channel::<u32>();
        let bang = tok.encode_ordinary("!").unwrap()[0];
        for _ in 0..500 {
            tx_live.send(bang).unwrap();
        }
        let mut seen = 0usize;
        let (_cnt, _fin) = drive_openai_chat_stream(&tok, true, true, false, false, 32768, vec![], rx_live, &mut |_| {
            seen += 1;
            seen < 3 // simulate client disconnect after 2 chunks
        })
        .await;
        assert_eq!(seen, 3);
        assert!(tx_live.is_closed(), "producer channel `tx` must close immediately on client disconnect");
    });
}

#[cfg(feature = "vulkan")]
#[test]
fn issue27_live_http_qwen4_messages_and_tcp_disconnect_cancels_generation() -> anyhow::Result<()> {
    use std::io::{Read, Write};

    if vk::Gpu::new().is_err() {
        return Ok(());
    }

    // Build a tiny self-contained Qwen4 GGUF with byte+special vocabulary so `Engine::open` + `serve_with_opts`
    // run a real live HTTP server over TCP!
    let dir = tempfile::tempdir()?;
    let gguf_path = dir.path().join("qwen4-http-test.gguf");
    {
        fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
        fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
        fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
        fn kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
        fn kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
        fn kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }
        fn kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
            put_str(v, k); put_u32(v, 9); put_u32(v, 7); put_u64(v, vals.len() as u64);
            for &b in vals { v.push(b as u8); }
        }
        fn kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
            put_str(v, k); put_u32(v, 9); put_u32(v, 4); put_u64(v, vals.len() as u64);
            for &x in vals { put_u32(v, x); }
        }
        fn kv_str_arr(v: &mut Vec<u8>, k: &str, vals: &[String]) {
            put_str(v, k); put_u32(v, 9); put_u32(v, 8); put_u64(v, vals.len() as u64);
            for s in vals { put_str(v, s); }
        }
        fn kv_i32_arr(v: &mut Vec<u8>, k: &str, vals: &[i32]) {
            put_str(v, k); put_u32(v, 9); put_u32(v, 5); put_u64(v, vals.len() as u64);
            for &x in vals { v.extend_from_slice(&x.to_le_bytes()); }
        }

        let mut tokens = Vec::with_capacity(288);
        let mut ttypes = Vec::with_capacity(288);
        let mut extra = 0u32;
        for b in 0u8..=255u8 {
            let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                b as u32
            } else {
                let c = 256 + extra;
                extra += 1;
                c
            };
            tokens.push(char::from_u32(cpt).unwrap().to_string());
            ttypes.push(1i32);
        }
        let sp = [
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<|vision_start|>", "<|vision_end|>",
        ];
        for s in sp {
            tokens.push(s.to_string());
            ttypes.push(3i32);
        }
        while tokens.len() < 288 {
            tokens.push(format!("<|pad_{}|>", tokens.len()));
            ttypes.push(3i32);
        }

        let (e, hc, lr, vocab) = (128usize, 4usize, 32usize, 288usize);
        let hc_dim = hc * e;
        let (nh, nkv, hd, idx_h, idx_hd, n_exp, top_k, n_ff) = (2usize, 1usize, 128usize, 2usize, 64usize, 4usize, 2usize, 128usize);

        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv { ($ex:expr) => {{ $ex; n_kv += 1; }}; }
        kv!(kv_str(&mut kv, "general.architecture", "qwen4exp"));
        kv!(kv_str(&mut kv, "general.name", "Qwen4-HTTP-Test"));
        kv!(kv_str(&mut kv, "tokenizer.ggml.model", "gpt2"));
        kv!(kv_str(&mut kv, "tokenizer.ggml.pre", "qwen2"));
        kv!(kv_str_arr(&mut kv, "tokenizer.ggml.tokens", &tokens));
        kv!(kv_i32_arr(&mut kv, "tokenizer.ggml.token_type", &ttypes));
        kv!(kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 257));
        kv!(kv_u32(&mut kv, "qwen4exp.block_count", 1));
        kv!(kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
        kv!(kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_count", n_exp as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_used_count", top_k as u32));
        kv!(kv_f32(&mut kv, "qwen4exp.expert_weights_scale", 1.0));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.head_count", nh as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", nkv as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.key_length", hd as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.value_length", hd as u32));
        kv!(kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
        kv!(kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64));
        kv!(kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000_000.0));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.inner_size", 256));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.state_size", 128));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.group_count", 1));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", 2));
        kv!(kv_u32(&mut kv, "qwen4exp.hyper_connection.count", hc as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", lr as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", idx_h as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", idx_hd as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 64));
        kv!(kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[false]));
        kv!(kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[4]));
        kv!(kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[]));
        kv!(kv_u32(&mut kv, "qwen4exp.context_length", 1024));

        let mk = |name: &str, dims: Vec<u64>, val: f32| -> (String, Vec<u64>, u32, Vec<u8>) {
            let n: usize = dims.iter().product::<u64>() as usize;
            let mut v = vec![val; n];
            if name == "token_embd.weight" || name == "output.weight" {
                // Make token 65 ('A') win consistently (non-EOS!) so long generations keep streaming until cancelled!
                for j in 0..e {
                    v[65 * e + j] = 0.5;
                }
            }
            if dims.len() == 1 {
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                (name.to_string(), dims, 0u32, bytes)
            } else {
                let bytes: Vec<u8> = v
                    .iter()
                    .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                (name.to_string(), dims, 30u32, bytes) // BF16
            }
        };
        let ts = vec![
            mk("token_embd.weight", vec![e as u64, vocab as u64], 0.01),
            mk("output_hc_norm.weight", vec![hc_dim as u64], 1.0),
            mk("output_hc_down.weight", vec![hc_dim as u64, lr as u64], 0.01),
            mk("output_hc_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("output.weight", vec![e as u64, vocab as u64], 0.01),
            mk("blk.0.hc_attn_norm.weight", vec![hc_dim as u64], 1.0),
            mk("blk.0.hc_attn_down_inject.weight", vec![hc_dim as u64, (lr + hc) as u64], 0.01),
            mk("blk.0.hc_attn_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("blk.0.attn_q.weight", vec![e as u64, (nh * 2 * hd) as u64], 0.01),
            mk("blk.0.attn_k.weight", vec![e as u64, (nkv * hd) as u64], 0.01),
            mk("blk.0.attn_v.weight", vec![e as u64, (nkv * hd) as u64], 0.01),
            mk("blk.0.attn_q_norm.weight", vec![hd as u64], 1.0),
            mk("blk.0.attn_k_norm.weight", vec![hd as u64], 1.0),
            mk("blk.0.indexer.q_proj.weight", vec![e as u64, (idx_h * idx_hd) as u64], 0.01),
            mk("blk.0.indexer.k_proj.weight", vec![e as u64, idx_hd as u64], 0.01),
            mk("blk.0.indexer.q_norm.weight", vec![idx_hd as u64], 1.0),
            mk("blk.0.indexer.k_norm.weight", vec![idx_hd as u64], 1.0),
            mk("blk.0.attn_output.weight", vec![(nh * hd) as u64, e as u64], 0.01),
            mk("blk.0.hc_ffn_norm.weight", vec![hc_dim as u64], 1.0),
            mk("blk.0.hc_ffn_down_inject.weight", vec![hc_dim as u64, (lr + hc) as u64], 0.01),
            mk("blk.0.hc_ffn_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("blk.0.ffn_gate_inp.weight", vec![e as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_gate_exps.weight", vec![e as u64, n_ff as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_up_exps.weight", vec![e as u64, n_ff as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_down_exps.weight", vec![n_ff as u64, e as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_gate_inp_shexp.weight", vec![e as u64], 0.01),
            mk("blk.0.ffn_gate_shexp.weight", vec![e as u64, n_ff as u64], 0.01),
            mk("blk.0.ffn_up_shexp.weight", vec![e as u64, n_ff as u64], 0.01),
            mk("blk.0.ffn_down_shexp.weight", vec![n_ff as u64, e as u64], 0.01),
        ];

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        put_u32(&mut hdr, 3);
        put_u64(&mut hdr, ts.len() as u64);
        put_u64(&mut hdr, n_kv);
        hdr.extend_from_slice(&kv);
        let mut off = 0u64;
        for (nm, dims, ty, bytes) in &ts {
            put_str(&mut hdr, nm);
            put_u32(&mut hdr, dims.len() as u32);
            for &d in dims { put_u64(&mut hdr, d); }
            put_u32(&mut hdr, *ty);
            put_u64(&mut hdr, off);
            off = (off + bytes.len() as u64).next_multiple_of(32);
        }
        while hdr.len() % 32 != 0 { hdr.push(0); }
        let mut out = hdr;
        let base = out.len();
        let mut cur = 0usize;
        for (_, _, _, bytes) in &ts {
            out.resize(base + cur, 0);
            out.extend_from_slice(bytes);
            cur = (cur + bytes.len()).next_multiple_of(32);
        }
        std::fs::write(&gguf_path, out)?;
    }

    let g_open = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g_open, &gguf_path.with_extension("qsc"), 16384)?;
    drop(g_open);
    let eng = serve::Engine::open_with_cuda_opts(&gguf_path, None, 0, 512, Some(64), false)?;
    assert!(eng.is_qwen4());
    let shared = std::sync::Arc::new(std::sync::Mutex::new(eng));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let probe = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?;
        drop(probe);
        let srv_eng = shared.clone();
        let srv_handle = tokio::spawn(async move {
            let _ = serve::http::serve_with_opts(srv_eng, addr, None).await;
        });
        // Wait for server bind
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // 1. Live HTTP `POST /v1/messages` on Qwen4: thinking enabled produces `type: "thinking"` block (NOT raw text + </think>!),
        //    and `thinking: {type: "disabled"}` produces clean `type: "text"` block!
        let send_http = move |path: &'static str, body_json: serde_json::Value| {
            tokio::task::spawn_blocking(move || {
                let body_s = body_json.to_string();
                let req_s = format!(
                    "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                    body_s.len()
                );
                let mut s = std::net::TcpStream::connect(addr).unwrap();
                s.write_all(req_s.as_bytes()).unwrap();
                let mut resp = Vec::new();
                s.read_to_end(&mut resp).unwrap();
                let txt = String::from_utf8_lossy(&resp).into_owned();
                let body_part = txt.split("\r\n\r\n").nth(1).unwrap_or("");
                serde_json::from_str::<serde_json::Value>(body_part).unwrap()
            })
        };

        let msg_think = send_http(
            "/v1/messages",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await?;
        assert_eq!(msg_think["content"][0]["type"], "thinking", "expected Anthropic thinking block on Qwen4: {msg_think}");
        assert_eq!(msg_think["content"][0]["thinking"].as_str().unwrap().len(), 4);

        let msg_nothink = send_http(
            "/v1/messages",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 4,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await?;
        assert_eq!(msg_nothink["content"][0]["type"], "text", "expected Anthropic text block when thinking disabled: {msg_nothink}");
        assert_eq!(msg_nothink["content"][0]["text"].as_str().unwrap().len(), 4);
        assert!(!msg_nothink["content"][0]["text"].as_str().unwrap().contains("</think>"));

        // 2. Live HTTP TCP client disconnect mid-SSE (`max_completion_tokens: 450`, disconnect after reading first 2 chunks!):
        //    Verify a follow-up request finishes promptly instead of waiting behind 450 remaining steps!
        tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let body_s = serde_json::json!({
                "model": "qwen4",
                "stream": true,
                "max_completion_tokens": 450,
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "stream forever"}]
            })
            .to_string();
            let req_s = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_s}",
                body_s.len()
            );
            let mut s = std::net::TcpStream::connect(addr)?;
            s.write_all(req_s.as_bytes())?;
            let mut buf = [0u8; 512];
            let mut got = String::new();
            while got.matches("data: ").count() < 3 {
                let n = s.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                got.push_str(&String::from_utf8_lossy(&buf[..n]));
            }
            // Abruptly close TCP client socket while ~447 tokens remain!
            drop(s);
            Ok(())
        })
        .await??;

        let t_follow = std::time::Instant::now();
        let follow = send_http(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 3,
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "after disconnect"}]
            }),
        )
        .await?;
        let follow_ms = t_follow.elapsed().as_secs_f64() * 1e3;
        eprintln!("Issue #27 follow-up after mid-SSE TCP disconnect completed in {follow_ms:.2} ms");
        assert_eq!(follow["choices"][0]["message"]["content"].as_str().unwrap().len(), 3);
        assert_eq!(follow["usage"]["completion_tokens"], 3);
        assert!(
            follow_ms < 1000.0,
            "expected disconnected SSE stream to cancel immediately; follow-up took {follow_ms:.1} ms"
        );

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

fn make_inkling_tokenizer() -> tokenizer::Tokenizer {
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
        (300u32, "<|message_user|>"),
        (301, "<|message_model|>"),
        (302, "<|message_system|>"),
        (303, "<|message_tool|>"),
        (304, "<|content_text|>"),
        (305, "<|content_thinking|>"),
        (306, "<|content_xml|>"),
        (307, "<|content_invoke_tool_json|>"),
        (308, "<|content_model_end_sampling|>"),
        (309, "<|end_message|>"),
    ];
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|(id, content)| serde_json::json!({"id": id, "content": content, "special": true}))
        .collect();
    let tok_json = serde_json::json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added
    });
    std::fs::write(dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();
    std::fs::write(dir.path().join("config.json"), serde_json::json!({"model_type": "inkling2_loop"}).to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({"eos_token": "<|content_model_end_sampling|>"}).to_string(),
    )
    .unwrap();
    tokenizer::Tokenizer::from_hf_dir(dir.path()).unwrap()
}

#[test]
fn inkling_sse_stream_separates_thinking_and_tool_calls() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_inkling_tokenizer();
    let id_model = tok.special_id("<|message_model|>").unwrap();
    let id_end = tok.special_id("<|end_message|>").unwrap();
    let id_invoke = tok.special_id("<|content_invoke_tool_json|>").unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for id in tok.encode_ordinary("Need memory").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_end).unwrap();
        tx.send(id_model).unwrap();
        for id in tok.encode_ordinary("durable_memory").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_invoke).unwrap();
        for id in tok
            .encode_ordinary("{\"name\":\"durable_memory\",\"args\":{\"op\":\"surface\"}}")
            .unwrap()
        {
            tx.send(id).unwrap();
        }
        tx.send(id_end).unwrap();
        drop(tx);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools: Vec<(usize, String, serde_json::Value)> = Vec::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            false,
            false,
            true,
            true,
            128,
            vec![],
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
        assert_eq!(reasoning, "Need memory");
        assert_eq!(content, "");
        assert_eq!(finish, "tool_calls");
        assert_eq!(tools, vec![(0, "durable_memory".to_string(), serde_json::json!({"op": "surface"}))]);
    });
}

#[test]
fn inkling_sse_stream_separates_thinking_and_answer_content() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_inkling_tokenizer();
    let id_model = tok.special_id("<|message_model|>").unwrap();
    let id_end = tok.special_id("<|end_message|>").unwrap();
    let id_text = tok.special_id("<|content_text|>").unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for id in tok.encode_ordinary("thinking").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_end).unwrap();
        tx.send(id_model).unwrap();
        tx.send(id_text).unwrap();
        for id in tok.encode_ordinary("answer").unwrap() {
            tx.send(id).unwrap();
        }
        tx.send(id_end).unwrap();
        drop(tx);

        let mut reasoning = String::new();
        let mut content = String::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            false,
            false,
            true,
            true,
            128,
            vec![],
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
        assert_eq!(reasoning, "thinking");
        assert_eq!(content, "answer");
        assert_eq!(finish, "stop");
    });
}

#[test]
fn qwen4_unclosed_self_opened_think_is_reasoning_only() {
    use serve::qwen4_chat::parse_qwen4_generated_ids;

    let tok = make_test_tokenizer(true);
    let id_think_o = tok.special_id("<think>").unwrap();
    let mut ids = vec![id_think_o];
    ids.extend(tok.encode_ordinary("thinking...").unwrap());
    let parsed = parse_qwen4_generated_ids(&tok, &ids, false);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("thinking..."));
    assert!(parsed.content.is_none());
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn qwen4_vision_prepare_prompt_uses_rich_protocol() {
    use serve::http::prepare_prompt;
    use serve::{GenReq, ModelDialect};

    let tok = make_test_tokenizer(true);
    let req = GenReq {
        messages: vec![("user".into(), "look".into())],
        system: None,
        max_new: 16,
        sample: None,
        stream: false,
        reasoning_effort: Some("high".into()),
    };
    let raw = serde_json::json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]
        }],
        "tools": [{"type": "function", "function": {
            "name": "read",
            "description": "Read",
            "parameters": {"type": "object"}
        }}]
    });
    let p = prepare_prompt(
        &tok,
        ModelDialect::Qwen,
        true,
        &[],
        None,
        &req,
        vec![vec![1u8, 2, 3]],
        Some(&raw),
    )
    .unwrap();
    assert!(p.qwen4_thinking_open);
    let (prompt, imgs) = p.mm.expect("vision request must carry multimodal chunks");
    assert_eq!(imgs.len(), 1);
    assert!(prompt.contains("Reasoning effort is set to high."));
    assert!(prompt.contains("# Tools"));
    assert!(prompt.contains(serve::IMAGE_SENTINEL));
    assert!(!prompt.contains("<|vision_start|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
}

#[test]
fn qwen4_prepare_prompt_honors_preserve_thinking_false() {
    use serve::http::prepare_prompt;
    use serve::{GenReq, ModelDialect};

    let tok = make_test_tokenizer(true);
    let req = GenReq {
        messages: vec![("user".into(), "next".into())],
        system: None,
        max_new: 16,
        sample: None,
        stream: false,
        reasoning_effort: Some("high".into()),
    };
    let raw = serde_json::json!({
        "messages": [
            {"role": "assistant", "content": "old-answer", "reasoning_content": "old-thought"},
            {"role": "user", "content": "next"}
        ],
        "chat_template_kwargs": {"preserve_thinking": false}
    });
    let p = prepare_prompt(
        &tok,
        ModelDialect::Qwen,
        true,
        &[],
        None,
        &req,
        Vec::new(),
        Some(&raw),
    )
    .unwrap();
    let prompt = tok.decode(&p.ids).unwrap();
    assert!(!prompt.contains("old-thought"));
    assert!(prompt.contains("old-answer"));
}

#[test]
fn qwen4_tool_call_parameter_order_survives_round_trip() {
    use serve::qwen4_chat::{encode_qwen4_segments, parse_rich_messages, parse_tool_call_markup};

    // Non-alphabetical emission order: path -> oldText -> newText
    let raw_xml = "\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=oldText>\nfoo\n</parameter>\n<parameter=newText>\nbar\n</parameter>\n</function>\n";
    let (name, args_map) = parse_tool_call_markup(raw_xml).unwrap();
    assert_eq!(name, "edit");
    let args_json = serde_json::Value::Object(args_map).to_string();
    // With serde_json preserve_order, JSON preserves emission key order!
    assert_eq!(args_json, "{\"path\":\"src/main.rs\",\"oldText\":\"foo\",\"newText\":\"bar\"}");

    let history = serde_json::json!([
        {"role": "user", "content": "fix"},
        {"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": name, "arguments": args_json}
        }]}
    ]);
    let rich = parse_rich_messages(None, &history);
    let (segs, _) = encode_qwen4_segments(&rich, None, true, None, Some("high"), true);
    let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
    let p_path = rendered.find("<parameter=path>").unwrap();
    let p_old = rendered.find("<parameter=oldText>").unwrap();
    let p_new = rendered.find("<parameter=newText>").unwrap();
    assert!(p_path < p_old && p_old < p_new, "parameter order scrambled: {rendered}");
}

#[test]
fn prepare_prompt_emits_structural_hints_and_session_keys() {
    use serve::http::prepare_prompt;
    use serve::{GenReq, ModelDialect};

    let tok_q4 = make_test_tokenizer(true);
    let req = GenReq {
        messages: vec![
            ("user".into(), "first question".into()),
            ("assistant".into(), "first answer".into()),
            ("user".into(), "second question".into()),
        ],
        system: Some("You are a helpful coding assistant with many rules.".into()),
        max_new: 16,
        sample: None,
        stream: false,
        reasoning_effort: Some("high".into()),
    };
    let raw = serde_json::json!({
        "prompt_cache_key": "agent-session-alpha",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "first question", "cache_control": {"type": "ephemeral"}}
            ]},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"}
        ]
    });
    let p = prepare_prompt(&tok_q4, ModelDialect::Qwen, true, &[], None, &req, Vec::new(), Some(&raw)).unwrap();
    let base_end = p.prompt_hints.base_end.expect("base_end must be set");
    assert!(base_end > 0 && base_end < p.ids.len());
    // Must include both the cache_control breakpoint (after first user) and turn-start (after assistant).
    assert!(
        p.prompt_hints.breakpoints.len() >= 2,
        "expected >=2 structural breakpoints, got {:?}",
        p.prompt_hints.breakpoints
    );
    assert_eq!(
        p.prompt_hints.session_key,
        Some(prefix_cache::fnv1a64(b"agent-session-alpha"))
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn live_http_prefix_cache_multi_turn_attribution_and_anthropic_usage() -> anyhow::Result<()> {
    use std::io::{Read, Write};

    // Build a minimal 1-layer Qwen4 GGUF (same compact geometry as issue27 test) and open with `--slots 2`
    // so AttentionBanks + PinnedBase + multi-turn + /v1/decisions + attribution headers run live over TCP!
    let dir = tempfile::tempdir()?;
    let gguf_path = dir.path().join("qwen4-prefix-live.gguf");
    let vocab_size = 140usize;
    let e = 128usize;
    let hc = 4usize;
    let lr = 64usize;
    let nh = 2usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let n_exp = 2usize;
    let top_k = 1usize;
    let n_ff = 128usize;

    let mut vocab: Vec<String> = Vec::with_capacity(vocab_size);
    for b in 0u8..128 {
        vocab.push(if b == b' ' {
            "\u{0120}".into()
        } else if b == b'\n' {
            "\u{010A}".into()
        } else {
            (b as char).to_string()
        });
    }
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio_start|>",
    ] {
        vocab.push(sp.into());
    }
    let id_im_start = 128u32;
    let id_im_end = 129u32;
    let id_eot = 130u32;

    {
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_str_arr(b: &mut Vec<u8>, k: &str, arr: &[String]) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for s in arr {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
        }
        fn kv_u32_arr(b: &mut Vec<u8>, k: &str, arr: &[u32]) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for &x in arr {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        fn kv_bool_arr(b: &mut Vec<u8>, k: &str, arr: &[bool]) {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&7u32.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for &x in arr {
                b.push(u8::from(x));
            }
        }
        fn f32_bytes(v: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }

        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv {
            ($e:expr) => {{ $e; n_kv += 1; }};
        }
        kv!(kv_str(&mut kv, "general.architecture", "qwen4exp"));
        kv!(kv_str(&mut kv, "general.name", "qwen4-prefix-live"));
        kv!(kv_str(&mut kv, "tokenizer.ggml.model", "gpt2"));
        kv!(kv_str_arr(&mut kv, "tokenizer.ggml.tokens", &vocab));
        kv!(kv_str_arr(&mut kv, "tokenizer.ggml.merges", &[]));
        kv!(kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", id_im_end));
        kv!(kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", id_im_start));
        kv!(kv_u32(&mut kv, "tokenizer.ggml.padding_token_id", id_eot));
        kv!(kv_u32(&mut kv, "qwen4exp.block_count", 1));
        kv!(kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
        kv!(kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_count", n_exp as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.expert_used_count", top_k as u32));
        kv!(kv_f32(&mut kv, "qwen4exp.expert_weights_scale", 1.0));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.head_count", nh as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", nkv as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.key_length", hd as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.value_length", hd as u32));
        kv!(kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
        kv!(kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64));
        kv!(kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000_000.0));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.inner_size", 256));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.state_size", 128));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.group_count", 1));
        kv!(kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", 2));
        kv!(kv_u32(&mut kv, "qwen4exp.hyper_connection.count", hc as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", lr as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", idx_h as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", idx_hd as u32));
        kv!(kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 64));
        kv!(kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[false]));
        kv!(kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[4]));
        kv!(kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[]));
        kv!(kv_u32(&mut kv, "qwen4exp.context_length", 1024));

        let hc_dim = hc * e;
        let mk = |name: &'static str, dims: Vec<u64>, fill: f32| -> (&'static str, Vec<u64>, u32, Vec<u8>) {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut v = vec![fill; n];
            if name == "output.weight" {
                for j in 0..e {
                    v[65 * e + j] = 0.5;
                }
            }
            if dims.len() == 1 {
                (name, dims, 0u32, f32_bytes(&v))
            } else {
                let bytes: Vec<u8> = v
                    .iter()
                    .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                (name, dims, 30u32, bytes)
            }
        };
        let mut ts: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            mk("token_embd.weight", vec![e as u64, vocab_size as u64], 0.01),
            mk("output_hc_norm.weight", vec![hc_dim as u64], 1.0),
            mk("output_hc_down.weight", vec![hc_dim as u64, lr as u64], 0.01),
            mk("output_hc_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("output.weight", vec![e as u64, vocab_size as u64], 0.01),
            mk("blk.0.hc_attn_norm.weight", vec![hc_dim as u64], 1.0),
            mk("blk.0.hc_attn_down_inject.weight", vec![hc_dim as u64, (lr + hc) as u64], 0.01),
            mk("blk.0.hc_attn_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("blk.0.attn_q.weight", vec![e as u64, (nh * 2 * hd) as u64], 0.01),
            mk("blk.0.attn_k.weight", vec![e as u64, (nkv * hd) as u64], 0.01),
            mk("blk.0.attn_v.weight", vec![e as u64, (nkv * hd) as u64], 0.01),
            mk("blk.0.attn_q_norm.weight", vec![hd as u64], 1.0),
            mk("blk.0.attn_k_norm.weight", vec![hd as u64], 1.0),
            mk("blk.0.indexer.q_proj.weight", vec![e as u64, (idx_h * idx_hd) as u64], 0.01),
            mk("blk.0.indexer.k_proj.weight", vec![e as u64, idx_hd as u64], 0.01),
            mk("blk.0.indexer.q_norm.weight", vec![idx_hd as u64], 1.0),
            mk("blk.0.indexer.k_norm.weight", vec![idx_hd as u64], 1.0),
            mk("blk.0.attn_output.weight", vec![(nh * hd) as u64, e as u64], 0.01),
            mk("blk.0.hc_ffn_norm.weight", vec![hc_dim as u64], 1.0),
            mk("blk.0.hc_ffn_down_inject.weight", vec![hc_dim as u64, (lr + hc) as u64], 0.01),
            mk("blk.0.hc_ffn_up.weight", vec![lr as u64, hc_dim as u64], 0.01),
            mk("blk.0.ffn_gate_inp.weight", vec![e as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_gate_exps.weight", vec![e as u64, n_ff as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_up_exps.weight", vec![e as u64, n_ff as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_down_exps.weight", vec![n_ff as u64, e as u64, n_exp as u64], 0.01),
            mk("blk.0.ffn_gate_inp_shexp.weight", vec![e as u64], 0.01),
            mk("blk.0.ffn_gate_shexp.weight", vec![e as u64, n_ff as u64], 0.01),
            mk("blk.0.ffn_up_shexp.weight", vec![e as u64, n_ff as u64], 0.01),
            mk("blk.0.ffn_down_shexp.weight", vec![n_ff as u64, e as u64], 0.01),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(ts.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut off = 0u64;
        for (name, dims, ty, bytes) in &mut ts {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims.iter() {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off = (off + bytes.len() as u64).next_multiple_of(32);
        }
        let base = out.len().next_multiple_of(32);
        out.resize(base, 0);
        let mut cur = 0usize;
        for (_, _, _, bytes) in &ts {
            out.resize(base + cur, 0);
            out.extend_from_slice(bytes);
            cur = (cur + bytes.len()).next_multiple_of(32);
        }
        std::fs::write(&gguf_path, out)?;
    }

    let g_open = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g_open, &gguf_path.with_extension("qsc"), 16384)?;
    drop(g_open);
    let prev_slots = std::env::var("LUNATIC_SLOTS").ok();
    std::env::set_var("LUNATIC_SLOTS", "2");
    let eng = serve::Engine::open_with_all_opts(
        &gguf_path, None, 0, 512, Some(64), false, false, false, 1, None, None, true,
    )?;
    match prev_slots {
        Some(v) => std::env::set_var("LUNATIC_SLOTS", v),
        None => std::env::remove_var("LUNATIC_SLOTS"),
    }
    let shared = std::sync::Arc::new(std::sync::Mutex::new(eng));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let probe = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?;
        drop(probe);
        let srv_eng = shared.clone();
        let srv_handle = tokio::spawn(async move {
            let _ = serve::http::serve_with_opts(srv_eng, addr, None).await;
        });
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let send_http_full = move |path: &'static str, body_json: serde_json::Value| {
            tokio::task::spawn_blocking(move || {
                let body_s = body_json.to_string();
                let req_s = format!(
                    "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                    body_s.len()
                );
                let mut s = std::net::TcpStream::connect(addr).unwrap();
                s.write_all(req_s.as_bytes()).unwrap();
                let mut resp = Vec::new();
                s.read_to_end(&mut resp).unwrap();
                let txt = String::from_utf8_lossy(&resp).into_owned();
                let mut parts = txt.splitn(2, "\r\n\r\n");
                let hdrs_raw = parts.next().unwrap_or("");
                let body_part = parts.next().unwrap_or("");
                let mut hdrs = std::collections::HashMap::new();
                for line in hdrs_raw.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }
                (hdrs, serde_json::from_str::<serde_json::Value>(body_part).unwrap())
            })
        };

        let sys_prompt = "You are a precise coding assistant operating on a Rust repository with strict invariants.";

        // Turn 1 (cold): caches PinnedBase (system) + PromptEnd.
        let (h1, b1) = send_http_full(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 3,
                "reasoning_effort": "none",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Hello turn one!"}
                ]
            }),
        )
        .await?;
        assert_eq!(b1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        assert_eq!(h1.get("x-lunatic-prefix-reason").map(String::as_str), Some("cold-empty"));
        let p1_len = b1["usage"]["prompt_tokens"].as_u64().unwrap();

        // Turn 2 (continuation): must hit >= p1_len tokens!
        let (h2, b2) = send_http_full(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 3,
                "reasoning_effort": "none",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Hello turn one!"},
                    {"role": "assistant", "content": "AAA"},
                    {"role": "user", "content": "Hello turn two!"}
                ]
            }),
        )
        .await?;
        let c2 = b2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        assert!(c2 >= p1_len, "Turn 2 expected cached_tokens >= {p1_len}, got {c2} (hdrs={h2:?})");
        assert_eq!(h2.get("x-lunatic-prefix-reason").map(String::as_str), Some("prefix-hit"));

        // Interleave `/v1/decisions` (different endpoint/mode): must NOT poison the chat prefix!
        let (_, dec) = send_http_full(
            "/v1/decisions",
            serde_json::json!({
                "model": "qwen4",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "Unrelated decision payload"}]}],
                "questions": [{"type": "predicate", "name": "ok", "instructions": "Is this ok?"}]
            }),
        )
        .await?;
        assert!(dec.get("answers").is_some(), "decisions response failed: {dec}");

        // Anthropic `/v1/messages` continuing Turn 2 (or compacted back to sys_prompt!) MUST report cache_read_input_tokens > 0!
        let (h3, b3) = send_http_full(
            "/v1/messages",
            serde_json::json!({
                "model": "qwen4",
                "max_tokens": 3,
                "thinking": {"type": "disabled"},
                "system": sys_prompt,
                "messages": [
                    {"role": "user", "content": "Compacted brand-new user turn after decisions!"}
                ]
            }),
        )
        .await?;
        let anth_cached = b3["usage"]["cache_read_input_tokens"].as_u64().unwrap();
        assert!(
            anth_cached >= 16,
            "Compacted turn after /v1/decisions must hit PinnedBase system prompt, got {anth_cached} (hdrs={h3:?})"
        );
        assert_eq!(
            h3.get("x-lunatic-prefix-hit").and_then(|s| s.parse::<u64>().ok()),
            Some(anth_cached)
        );
        // Divergence position must be reported right after the shared system prompt!
        assert!(
            h3.get("x-lunatic-prefix-diverge-pos")
                .and_then(|s| s.parse::<u64>().ok())
                .is_some_and(|pos| pos >= anth_cached),
            "expected x-lunatic-prefix-diverge-pos >= {anth_cached}, got {h3:?}"
        );

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}
