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
         <|im_start|>assistant\n<think>\n"
    );
    let s2 = Engine::render_chat(None, &[("user".into(), "hi".into())]);
    assert!(s2.starts_with("<|im_start|>user\n"));
    assert!(s2.ends_with("<|im_start|>assistant\n<think>\n"));

    let s_off = Engine::render_chat_effort(None, &[("user".into(), "hi".into())], Some("none"));
    assert!(s_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let s_high = Engine::render_chat_effort(None, &[("user".into(), "hi".into())], Some("high"));
    assert!(s_high.ends_with("<|im_start|>assistant\n<think>\n"));

    assert_eq!(
        Engine::render_chat_flint_effort(None, &[("user".into(), "hi".into())], None),
        "<|user|>hi<|assistant|>"
    );
    assert_eq!(
        Engine::render_chat_flint_effort(None, &[("user".into(), "hi".into())], Some("none")),
        "<|user|>hi<|assistant|><think></think>"
    );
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
    let resp = format_systemone_response("Flint-v1.1", &parsed.questions, &answers, 80, 3).unwrap();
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
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| -> anyhow::Result<()> {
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

            let scfg = model::sample::SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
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
        })?
        .join()
        .unwrap()
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_engine_supports_kv_fp8_and_chunk_opts() -> anyhow::Result<()> {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| -> anyhow::Result<()> {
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
        })?
        .join()
        .unwrap()
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_live_http_anthropic_stream_reports_cached_tokens_in_message_start() -> anyhow::Result<()> {
    use std::io::{Read, Write};

    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| -> anyhow::Result<()> {
            if !cuda::runtime::has_cuda_gpu() {
                return Ok(());
            }
            let dir = tempfile::tempdir()?;
            cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
            let eng = Engine::open(dir.path(), 512)?;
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
                    let _ = serve::http::serve_with_opts(srv_eng, addr, None, 0.0).await;
                });
                for _ in 0..50 {
                    if tokio::net::TcpStream::connect(addr).await.is_ok() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }

                let send_raw = move |body_json: serde_json::Value| {
                    tokio::task::spawn_blocking(move || {
                        let body_s = body_json.to_string();
                        let req_s = format!(
                            "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                            body_s.len()
                        );
                        let mut s = std::net::TcpStream::connect(addr).unwrap();
                        s.write_all(req_s.as_bytes()).unwrap();
                        let mut resp = Vec::new();
                        s.read_to_end(&mut resp).unwrap();
                        String::from_utf8_lossy(&resp).into_owned()
                    })
                };

                let sys_prompt = "You are a precise coding assistant operating on a Rust repository with strict prefix caching invariants and deterministic token accounting.";

                // Turn 1 (cold): primes PinnedBase / PromptEnd in the CUDA prefix cache.
                let r1 = send_raw(serde_json::json!({
                    "model": "inkling",
                    "max_tokens": 4,
                    "stream": false,
                    "thinking": {"type": "disabled"},
                    "system": sys_prompt,
                    "messages": [{"role": "user", "content": "Hello turn one!"}]
                }))
                .await?;
                assert!(r1.contains("200 OK"), "turn 1 failed: {r1}");

                // Turn 2 (`stream: true`): `message_start` must carry `cache_read_input_tokens > 0`
                // and precede `content_block_start`.
                let sse_raw = send_raw(serde_json::json!({
                    "model": "inkling",
                    "max_tokens": 4,
                    "stream": true,
                    "thinking": {"type": "disabled"},
                    "system": sys_prompt,
                    "messages": [{"role": "user", "content": "Hello turn two reusing cached system prefix!"}]
                }))
                .await?;
                let ms_pos = sse_raw.find("event: message_start").expect("missing message_start");
                let cbs_pos = sse_raw.find("event: content_block_start").expect("missing content_block_start");
                assert!(ms_pos < cbs_pos, "message_start must precede content_block_start: {sse_raw}");

                let mut ms_json: Option<serde_json::Value> = None;
                let mut md_json: Option<serde_json::Value> = None;
                let mut cur_ev = "";
                for line in sse_raw.lines() {
                    if let Some(ev) = line.strip_prefix("event: ") {
                        cur_ev = ev.trim();
                    } else if let Some(d) = line.strip_prefix("data: ") {
                        if cur_ev == "message_start" {
                            ms_json = serde_json::from_str(d).ok();
                        } else if cur_ev == "message_delta" {
                            md_json = serde_json::from_str(d).ok();
                        }
                    }
                }
                let ms_u = &ms_json.expect("parsed message_start")["message"]["usage"];
                let md_u = &md_json.expect("parsed message_delta")["usage"];
                let ms_cached = ms_u["cache_read_input_tokens"].as_u64().unwrap();
                assert!(
                    ms_cached >= 16,
                    "CUDA streaming message_start must carry cached_tokens >= 16 before token 0, got {ms_u} (delta={md_u})"
                );
                assert_eq!(ms_cached, md_u["cache_read_input_tokens"].as_u64().unwrap());
                assert_eq!(ms_u["input_tokens"], md_u["input_tokens"]);

                srv_handle.abort();
                Ok::<(), anyhow::Error>(())
            })
        })?
        .join()
        .unwrap()
}

// ---- HTTP API parity & fortification unit tests ----

/// Build a real byte-level `Tokenizer` (all 256 byte tokens + Qwen specials) via `from_hf_dir`
/// for `qwen35` (`qwen4 == false`) or `qwen4` (`qwen4 == true`).
fn make_test_tokenizer(qwen4: bool) -> tokenizer::Tokenizer {
    make_test_tokenizer_flags(qwen4, true, true)
}

/// Tokenizer for a Qwen3.x (`qwen4 == false`) or Qwen4 (`qwen4 == true`) model type with
/// configurable protocol-token flags (see `make_test_tokenizer_model_type_flags`).
fn make_test_tokenizer_flags(qwen4: bool, protocol_special: bool, include_tool_close: bool) -> tokenizer::Tokenizer {
    make_test_tokenizer_model_type_flags(
        if qwen4 { "qwen4" } else { "qwen35" },
        protocol_special,
        include_tool_close,
    )
}

/// Build a tokenizer for any `config.json` `model_type`, with all protocol markers special.
fn make_test_tokenizer_model_type(model_type: &str) -> tokenizer::Tokenizer {
    make_test_tokenizer_model_type_flags(model_type, true, true)
}

/// `protocol_special` marks `<think>`/`</think>`/`<tool_call>`/`</tool_call>`/`<tool_response>`/
/// `</tool_response>` as `"special": true`; official Qwen3.5 exports mark them `"special": false`.
/// `include_tool_close` can omit `</tool_call>` from the vocabulary to exercise the all-or-nothing
/// tool-call capability check.
fn make_test_tokenizer_model_type_flags(
    model_type: &str,
    protocol_special: bool,
    include_tool_close: bool,
) -> tokenizer::Tokenizer {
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
        (256u32, "<|im_start|>", true),
        (257, "<|im_end|>", true),
        (258, "<|endoftext|>", true),
        (259, "<think>", protocol_special),
        (260, "</think>", protocol_special),
        (261, "<tool_call>", protocol_special),
        (262, "</tool_call>", protocol_special),
        (263, "<tool_response>", protocol_special),
        (264, "</tool_response>", protocol_special),
        (265, "<|vision_start|>", true),
        (266, "<|vision_end|>", true),
    ];
    let added: Vec<serde_json::Value> = specials
        .iter()
        .filter(|(id, _, _)| include_tool_close || *id != 262)
        .map(|(id, content, special)| serde_json::json!({"id": id, "content": content, "special": special}))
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
    let cfg_json = serde_json::json!({"model_type": model_type});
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
    assert_eq!(v["first_id"], "Qwen4-35B-A3B");
    assert_eq!(v["last_id"], "Qwen4-35B-A3B");
    assert_eq!(v["has_more"], false);
    let m = &v["data"][0];
    assert_eq!(m["id"], "Qwen4-35B-A3B");
    assert_eq!(m["object"], "model");
    assert_eq!(m["type"], "model");
    assert_eq!(m["display_name"], "Qwen4-35B-A3B");
    assert_eq!(m["created"], 1_700_000_000);
    assert_eq!(m["created_at"], "2023-11-14T22:13:20Z");
    assert_eq!(m["owned_by"], "lunatic-local");
    assert_eq!(m["lifecycle"], "active");
    assert_eq!(m["max_model_len"], 131_072);
    assert_eq!(m["context_length"], 131_072);
    assert_eq!(m["context_window"], 131_072);
    assert_eq!(m["max_input_tokens"], 131_072);
    assert_eq!(m["max_completion_tokens"], 131_072);
    assert_eq!(m["max_output_tokens"], 131_072);
    assert_eq!(m["max_tokens"], 131_072);
    assert_eq!(m["surfaces"], serde_json::json!(["chat", "decisions", "systemone"]));
    assert_eq!(m["vision"], true);
    assert_eq!(m["status"]["value"], "loaded");
    assert_eq!(m["meta"]["n_ctx"], 131_072);
    assert_eq!(m["architecture"]["modality"], "text+image->text");
    assert_eq!(m["architecture"]["input_modalities"], serde_json::json!(["text", "image"]));
    assert_eq!(m["architecture"]["output_modalities"], serde_json::json!(["text", "decisions"]));
    assert_eq!(m["capabilities"]["image_input"]["supported"], true);
    assert_eq!(m["capabilities"]["thinking"]["supported"], true);
    assert_eq!(m["capabilities"]["tool_calling"]["supported"], true);
}

#[test]
fn models_metadata_and_props_reflect_dialect_capabilities_and_context_limits() {
    use serve::http::{
        format_model_entry, format_models_list_from_meta, format_server_props,
        percent_decode_path_segment, ModelMetadata,
    };
    use serve::ModelDialect;

    assert_eq!(
        percent_decode_path_segment("unsloth%2FMuse-Glimmer-1.5-30B"),
        "unsloth/Muse-Glimmer-1.5-30B"
    );

    // 1. Inkling-2 with runtime --ctx 32768 vs trained 262144, multi-slot = 4, vision = false
    let ink_meta = ModelMetadata {
        model_name: "Inkling-2-Mini",
        created: 0,
        max_model_len: 32_768,
        trained_ctx_len: 262_144,
        num_slots: 4,
        dialect: ModelDialect::Inkling,
        is_qwen4: false,
        supports_vision: false,
        supports_locate: false,
        supports_tools: true,
        supports_presence_penalty: true,
        decision_only: false,
    };
    let ink_list = format_models_list_from_meta(ink_meta);
    let ink = &ink_list["data"][0];
    assert_eq!(ink["created_at"], "1970-01-01T00:00:00Z");
    assert_eq!(ink["context_length"], 32_768);
    assert_eq!(ink["meta"]["n_ctx"], 32_768);
    assert_eq!(ink["meta"]["n_ctx_train"], 262_144);
    assert_eq!(ink["meta"]["n_slots"], 4);
    assert_eq!(ink["architecture"]["input_modalities"], serde_json::json!(["text"]));
    assert_eq!(ink["architecture"]["output_modalities"], serde_json::json!(["text", "decisions"]));
    assert_eq!(ink["capabilities"]["effort"]["minimal"]["supported"], true);
    assert_eq!(ink["capabilities"]["effort"]["xhigh"]["supported"], true);
    assert_eq!(ink["capabilities"]["tool_calling"]["supported"], true);
    assert!(ink["supported_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p == "tools"));
    assert!(ink["supported_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p == "presence_penalty"));

    let ink_props = format_server_props(ink_meta);
    assert_eq!(ink_props["total_slots"], 4);
    assert_eq!(ink_props["models_autoload"], false);
    assert_eq!(ink_props["default_generation_settings"]["n_ctx"], 32_768);
    assert_eq!(ink_props["modalities"]["vision"], false);
    assert_eq!(ink_props["chat_template_caps"]["supports_tools"], true);
    assert_eq!(
        ink_props["chat_template_caps"]["reasoning_effort_levels"],
        serde_json::json!(["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    );

    // 2. Decision-only model (Nemotron-3.5-Decision-8B): no chat, no tools, no thinking, output_modalities = ["decisions"]
    let dec_meta = ModelMetadata {
        model_name: "Nemotron-3.5-Decision-8B",
        created: 1_700_000_000,
        max_model_len: 131_072,
        trained_ctx_len: 131_072,
        num_slots: 1,
        dialect: ModelDialect::NemotronDecision,
        is_qwen4: false,
        supports_vision: false,
        supports_locate: false,
        supports_tools: false,
        supports_presence_penalty: false,
        decision_only: true,
    };
    let dec = format_model_entry(dec_meta);
    assert_eq!(dec["surfaces"], serde_json::json!(["decisions", "systemone"]));
    assert_eq!(dec["endpoints"], serde_json::json!(["/v1/decisions", "/v1/systemone"]));
    assert_eq!(dec["architecture"]["modality"], "text->decisions");
    assert_eq!(dec["architecture"]["output_modalities"], serde_json::json!(["decisions"]));
    assert_eq!(dec["capabilities"]["chat"]["supported"], false);
    assert_eq!(dec["capabilities"]["decisions"]["supported"], true);
    assert_eq!(dec["capabilities"]["thinking"]["supported"], false);
    assert_eq!(dec["capabilities"]["tool_calling"]["supported"], false);
    assert!(dec["supported_parameters"].as_array().unwrap().is_empty());

    // 3. Hy-MT3 translation model: chat + decisions, no reasoning, no tool calling
    let hy_meta = ModelMetadata {
        model_name: "Hy-MT3-1.8B",
        created: 1_700_000_000,
        max_model_len: 8192,
        trained_ctx_len: 32_768,
        num_slots: 1,
        dialect: ModelDialect::Hunyuan,
        is_qwen4: false,
        supports_vision: false,
        supports_locate: false,
        supports_tools: false,
        supports_presence_penalty: false,
        decision_only: false,
    };
    let hy = format_model_entry(hy_meta);
    assert!(!hy["supported_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p == "presence_penalty"));
    assert_eq!(hy["capabilities"]["chat"]["supported"], true);
    assert_eq!(hy["capabilities"]["thinking"]["supported"], false);
    assert_eq!(hy["capabilities"]["effort"]["supported"], false);
    assert_eq!(hy["capabilities"]["tool_calling"]["supported"], false);
    let hy_props = format_server_props(hy_meta);
    assert_eq!(hy_props["chat_template_caps"]["reasoning_effort_levels"], serde_json::json!([]));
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
fn presence_penalty_parsing_and_validation() {
    use serve::http::{parse_presence_penalty, sample_of};

    assert_eq!(parse_presence_penalty(&serde_json::json!({})).unwrap(), 0.0);
    assert_eq!(parse_presence_penalty(&serde_json::json!({"presence_penalty": null})).unwrap(), 0.0);
    assert_eq!(parse_presence_penalty(&serde_json::json!({"presence_penalty": 0.0})).unwrap(), 0.0);
    assert!((parse_presence_penalty(&serde_json::json!({"presence_penalty": 1.5})).unwrap() - 1.5).abs() < 1e-6);
    assert!((parse_presence_penalty(&serde_json::json!({"presence_penalty": -2.0})).unwrap() + 2.0).abs() < 1e-6);
    assert!((parse_presence_penalty(&serde_json::json!({"presence_penalty": 2.0})).unwrap() - 2.0).abs() < 1e-6);

    for bad in [
        serde_json::json!({"presence_penalty": 2.01}),
        serde_json::json!({"presence_penalty": -2.5}),
        serde_json::json!({"presence_penalty": "1.5"}),
        serde_json::json!({"presence_penalty": true}),
    ] {
        assert!(parse_presence_penalty(&bad).is_err(), "must reject {bad}");
    }

    // Greedy + zero presence_penalty stays on the fast `None` path.
    assert!(sample_of(&serde_json::json!({"temperature": 0.0, "presence_penalty": 0.0})).is_none());

    // Greedy + non-zero presence_penalty returns `Some` with `temp == 0.0` so argmax runs over penalized logits.
    let (gcfg, _) = sample_of(&serde_json::json!({"temperature": 0.0, "presence_penalty": 1.5})).unwrap();
    assert_eq!(gcfg.temp, 0.0);
    assert!((gcfg.presence_penalty - 1.5).abs() < 1e-6);
    assert!(gcfg.has_presence_penalty());
    assert!(!gcfg.is_greedy_plain());

    // Sampled + presence_penalty preserves all sampling knobs.
    let (scfg, seed) = sample_of(&serde_json::json!({
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 20,
        "min_p": 0.05,
        "presence_penalty": 1.5,
        "seed": 77
    }))
    .unwrap();
    assert!((scfg.temp - 0.7).abs() < 1e-6);
    assert!((scfg.presence_penalty - 1.5).abs() < 1e-6);
    assert_eq!(seed, 77);
}

/// Issue #181: an omitted `temperature` must sample (OpenAI / Anthropic default to 1), not decode
/// greedily; only an explicit `temperature <= 0` is greedy. `--default-temperature 0` restores the
/// old behaviour.
#[test]
fn sample_of_defaults_to_sampling_when_temperature_omitted() {
    let (cfg, _) = serve::http::sample_of(&serde_json::json!({"messages": []})).unwrap();
    assert!((cfg.temp - 1.0).abs() < 1e-6);
    assert_eq!(cfg.top_k, 40);
    assert!((cfg.top_p - 1.0).abs() < 1e-6);

    assert!(serve::http::sample_of(&serde_json::json!({"temperature": 0})).is_none());
    assert!(serve::http::sample_of(&serde_json::json!({"temperature": 0.0})).is_none());
    assert!(serve::http::sample_of(&serde_json::json!({"temperature": -0.5})).is_none());
    // `"temperature": null` is the same as omitting the field.
    let (cfg, _) = serve::http::sample_of(&serde_json::json!({"temperature": null})).unwrap();
    assert!((cfg.temp - 1.0).abs() < 1e-6);
    assert!(serve::http::sample_of_with_default(&serde_json::json!({}), 0.0).is_none());
    let (cfg, _) = serve::http::sample_of_with_default(&serde_json::json!({}), 0.6).unwrap();
    assert!((cfg.temp - 0.6).abs() < 1e-6);
    // A non-finite server default falls back to the standard default instead of going greedy.
    let (cfg, _) = serve::http::sample_of_with_default(&serde_json::json!({}), f32::NAN).unwrap();
    assert!((cfg.temp - 1.0).abs() < 1e-6);
    // An explicit request temperature always wins over the server default.
    let (cfg, _) = serve::http::sample_of_with_default(&serde_json::json!({"temperature": 0.2}), 0.6).unwrap();
    assert!((cfg.temp - 0.2).abs() < 1e-6);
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
                    OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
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
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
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
fn qwen35_sse_stream_parses_tool_calls() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer_model_type("qwen35");
    assert!(tok.is_qwen35());
    assert!(!tok.is_qwen4());
    let ids = tok
        .encode("<think>plan</think>Checking<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools: Vec<(usize, String, serde_json::Value)> = Vec::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            false,
            false,
            false,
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
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
                }
                true
            },
        )
        .await;
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "Checking");
        assert_eq!(finish, "tool_calls");
        assert_eq!(tools, vec![(0, "lookup".to_string(), serde_json::json!({"q": "x"}))]);
    });
}

#[test]
fn qwen35_sse_stream_drops_post_call_content() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer_model_type("qwen35");
    let ids = tok
        .encode(
            "<think>plan</think>Checking\
             <tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>\
             after\
             <tool_call>\n<function=other>\n<parameter=k>\n2\n</parameter>\n</function>\n</tool_call>",
        )
        .unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);

        let mut content = String::new();
        let mut tools: Vec<(usize, String, serde_json::Value)> = Vec::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            false,
            false,
            false,
            128,
            vec![],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Reasoning(_) => {}
                    OpenAiDelta::Content(s) => content.push_str(&s),
                    OpenAiDelta::ToolCall { index, name, arguments } => {
                        tools.push((index, name, serde_json::from_str(&arguments).unwrap()));
                    }
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
                }
                true
            },
        )
        .await;
        assert_eq!(content, "Checking");
        assert!(!content.contains("after"));
        assert_eq!(finish, "tool_calls");
        assert_eq!(
            tools,
            vec![
                (0, "lookup".to_string(), serde_json::json!({"q": "x"})),
                (1, "other".to_string(), serde_json::json!({"k": 2})),
            ]
        );
    });
}

#[test]
fn qwen35_tool_ids_must_be_paired() {
    use serve::http::{drive_openai_chat_stream, OpenAiDelta};

    // `<tool_call>` exists as a control token but `</tool_call>` is missing: the parser must stay
    // disabled (all-or-nothing), leaving the marker in content rather than truncating or dropping text.
    let tok = make_test_tokenizer_flags(false, true, false);
    assert!(tok.is_qwen35());
    assert!(tok.special_id("<tool_call>").is_some());
    assert!(tok.special_id("</tool_call>").is_none());
    let text = "ordinary <tool_call> text";
    let ids = tok.encode(text).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);

        let mut content = String::new();
        let (n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            false,
            false,
            false,
            ids.len() + 16,
            vec![],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Content(s) => content.push_str(&s),
                    OpenAiDelta::Reasoning(_) => panic!("unexpected reasoning"),
                    OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {
                        panic!("an unpaired <tool_call> token must not be parsed as a tool call")
                    }
                }
                true
            },
        )
        .await;
        assert_eq!(n, ids.len());
        assert_eq!(content, text);
        assert_eq!(finish, "stop");
    });
}

#[test]
fn qwen35_buffered_anthropic_tool_only_has_no_empty_text() {
    use serve::http::collect_anthropic_text_message;

    let tok = make_test_tokenizer_model_type("qwen35");
    let ids = tok
        .encode("<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let msg = collect_anthropic_text_message(&tok, true, false, 128, vec![], rx).await;
        assert_eq!(msg["stop_reason"], "tool_use");
        let blocks = msg["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 1, "{msg}");
        assert_eq!(blocks[0]["type"], "tool_use");
        assert_eq!(blocks[0]["name"], "lookup");
        assert_eq!(blocks[0]["input"], serde_json::json!({"q": "x"}));
        assert_eq!(msg["output_tokens"].as_u64().unwrap(), ids.len() as u64);

        // Only the opening `<tool_call>` ID exists: the parser must stay disabled and keep the
        // literal markup in a text block rather than panicking or dropping it.
        let tok_open_only = make_test_tokenizer_flags(false, true, false);
        assert!(tok_open_only.special_id("<tool_call>").is_some());
        assert!(tok_open_only.special_id("</tool_call>").is_none());
        let markup = "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
        let ids = tok_open_only.encode(markup).unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let msg = collect_anthropic_text_message(&tok_open_only, true, false, 128, vec![], rx).await;
        assert_eq!(msg["stop_reason"], "end_turn");
        let blocks = msg["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 1, "{msg}");
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], markup);
    });
}

#[test]
fn qwen35_parse_generated_ids_all_or_nothing() {
    use serve::qwen4_chat::parse_qwen4_generated_ids;

    // Paired protocol IDs: the shared parser reads reasoning, pre-call text and the call.
    let tok = make_test_tokenizer_model_type("qwen35");
    assert_eq!(tok.qwen_tool_call_ids(), Some((tok.special_id("<tool_call>").unwrap(), tok.special_id("</tool_call>").unwrap())));
    let ids = tok
        .encode("<think>plan</think>Checking<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let parsed = parse_qwen4_generated_ids(&tok, &ids, false);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(parsed.content.as_deref(), Some("Checking"));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].0, "lookup");
    assert_eq!(parsed.tool_calls[0].1.get("q"), Some(&serde_json::json!("x")));

    // Open-only tool tokenizer: the all-or-nothing predicate keeps the parser off, so the
    // literal markup stays content instead of truncating into a tool call.
    let tok_open_only = make_test_tokenizer_flags(false, true, false);
    assert!(tok_open_only.special_id("<tool_call>").is_some());
    assert!(tok_open_only.special_id("</tool_call>").is_none());
    assert_eq!(tok_open_only.qwen_tool_call_ids(), None);
    let markup = "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let ids = tok_open_only.encode(markup).unwrap();
    let parsed = parse_qwen4_generated_ids(&tok_open_only, &ids, false);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.reasoning_content, None);
    assert_eq!(parsed.content.as_deref(), Some(markup));
}

#[test]
fn qwen35_preserves_whitespace_only_pre_call_content() {
    use serve::http::{collect_anthropic_text_message, drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer_model_type("qwen35");
    let ids = tok
        .encode("<think>plan</think>\n\n<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let mut content = String::new();
        let mut tools: Vec<(usize, String, serde_json::Value)> = Vec::new();
        let (_n, finish) = drive_openai_chat_stream(
            &tok,
            true,
            false,
            false,
            false,
            128,
            vec![],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Content(s) => content.push_str(&s),
                    OpenAiDelta::Reasoning(_) => {}
                    OpenAiDelta::ToolCall { index, name, arguments } => {
                        tools.push((index, name, serde_json::from_str(&arguments).unwrap()));
                    }
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
                }
                true
            },
        )
        .await;
        assert_eq!(content, "\n\n", "the `\\n\\n` after `</think>` must be preserved verbatim");
        assert_eq!(finish, "tool_calls");
        assert_eq!(tools, vec![(0, "lookup".into(), serde_json::json!({"q": "x"}))]);

        // Buffered Anthropic keeps it as its own text block between thinking and tool_use.
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let msg = collect_anthropic_text_message(&tok, true, false, 128, vec![], rx).await;
        let blocks = msg["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3, "{msg}");
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "\n\n");
        assert_eq!(blocks[2]["type"], "tool_use");
    });
}

#[test]
fn qwen35_buffered_anthropic_mixed_content_and_stop_precedence() {
    use serve::http::collect_anthropic_text_message;

    let tok = make_test_tokenizer_model_type("qwen35");
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        // Mixed thinking + text + tool_use blocks.
        let ids = tok
            .encode("<think>plan</think>Checking<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let msg = collect_anthropic_text_message(&tok, true, false, 128, vec![], rx).await;
        assert_eq!(msg["stop_reason"], "tool_use");
        let blocks = msg["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3, "{msg}");
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[0]["thinking"], "plan");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "Checking");
        assert_eq!(blocks[2]["type"], "tool_use");
        assert_eq!(blocks[2]["name"], "lookup");
        assert_eq!(blocks[2]["input"], serde_json::json!({"q": "x"}));
        assert_eq!(msg["output_tokens"].as_u64().unwrap(), ids.len() as u64);

        // A matched client stop outranks a trailing tool call: generation ends at the stop
        // before the call is parsed, so Anthropic reports `stop_sequence`, not `tool_use`.
        let ids = tok
            .encode("<think>plan</think>CheckingSTOP<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>")
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        for &id in &ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let msg = collect_anthropic_text_message(&tok, true, false, 256, vec!["STOP".into()], rx).await;
        assert_eq!(msg["stop_reason"], "stop_sequence");
        assert_eq!(msg["stop_sequence"], "STOP");
        let blocks = msg["content"].as_array().unwrap();
        assert!(blocks.iter().all(|b| b["type"] != "tool_use"), "{msg}");
        assert!(
            blocks.iter().any(|b| b["type"] == "text" && b["text"] == "Checking"),
            "{msg}"
        );
    });
}

#[test]
fn qwen35_malformed_and_unclosed_tool_calls_drop_without_leaking_markup() {
    use serve::http::{collect_anthropic_text_message, drive_openai_chat_stream, OpenAiDelta};

    // Official Qwen3.5 exports mark protocol tags `"special": false`; the canonical IDs still
    // resolve through `special_id()`, and malformed or truncated calls must never leak markup.
    let tok = make_test_tokenizer_flags(false, false, true);
    assert!(tok.is_qwen35());
    let id_tc_o = tok.special_id("<tool_call>").unwrap();
    let id_tc_c = tok.special_id("</tool_call>").unwrap();
    let closed = {
        let mut ids = tok.encode_ordinary("Checking").unwrap();
        ids.push(id_tc_o);
        ids.extend(tok.encode_ordinary("bad").unwrap());
        ids.push(id_tc_c);
        ids
    };
    let unclosed = {
        let mut ids = tok.encode_ordinary("Checking").unwrap();
        ids.push(id_tc_o);
        ids.extend(tok.encode_ordinary("<function=f><parameter=x>cut").unwrap());
        ids
    };
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for (label, ids) in [("closed", closed), ("unclosed", unclosed)] {
        rt.block_on(async {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
            for &id in &ids {
                tx.send(id).unwrap();
            }
            drop(tx);
            let mut content = String::new();
            let mut tools = 0usize;
            let (n, finish) = drive_openai_chat_stream(
                &tok,
                true,
                false,
                false,
                false,
                64,
                vec![],
                rx,
                &mut |delta| {
                    match delta {
                        OpenAiDelta::Content(s) => content.push_str(&s),
                        OpenAiDelta::ToolCall { .. } => tools += 1,
                        OpenAiDelta::Reasoning(_) => {}
                        OpenAiDelta::ToolCallStart { .. }
                        | OpenAiDelta::ToolCallArgsDelta { .. }
                        | OpenAiDelta::ToolCallEnd { .. } => {}
                    }
                    true
                },
            )
            .await;
            assert_eq!(n, ids.len(), "{label}");
            assert_eq!(content, "Checking", "{label}: raw tool markup must not leak");
            assert_eq!(tools, 0, "{label}: no partial or unparsable call may be emitted");
            assert_eq!(finish, "stop", "{label}");

            // Buffered Anthropic collector runs the same delta driver.
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
            for &id in &ids {
                tx.send(id).unwrap();
            }
            drop(tx);
            let msg = collect_anthropic_text_message(&tok, true, false, 64, vec![], rx).await;
            assert_eq!(msg["stop_reason"], "end_turn", "{label}: {msg}");
            let blocks = msg["content"].as_array().unwrap();
            assert_eq!(blocks.len(), 1, "{label}: {msg}");
            assert_eq!(blocks[0]["type"], "text", "{label}: {msg}");
            assert_eq!(blocks[0]["text"], "Checking", "{label}: {msg}");
        });
    }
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
fn qwen35_chat_closes_an_empty_reasoning_span_like_the_checkpoint() {
    use serve::http::prepare_prompt;
    use serve::{GenReq, ModelDialect};

    let tok = make_test_tokenizer(false);
    let mut req = GenReq {
        messages: vec![("user".into(), "hi".into())],
        system: None,
        max_new: 0,
        sample: None,
        stream: false,
        reasoning_effort: None,
    };
    let head = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    let closed = tok.encode(&format!("{head}<think>\n\n</think>\n\n")).unwrap();
    let open = tok.encode(&format!("{head}<think>\n")).unwrap();
    let off = serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}});
    let disabled = serde_json::json!({"thinking": {"type": "disabled"}});
    let enabled = serde_json::json!({"thinking": {"type": "enabled"}});
    for (effort, default, raw, ids, expect_open) in [
        (Some("none"), None, None, &closed, false),
        (None, Some("off"), None, &closed, false),
        (None, None, Some(&off), &closed, false),
        (None, Some("high"), Some(&disabled), &closed, false),
        (None, Some("none"), Some(&enabled), &open, true),
        (Some("low"), Some("none"), None, &open, true),
        (None, None, None, &open, true),
    ] {
        req.reasoning_effort = effort.map(str::to_owned);
        let p = prepare_prompt(&tok, ModelDialect::Qwen, false, &[], default, &req, vec![], raw).unwrap();
        assert_eq!(&p.ids, ids);
        assert_eq!(p.qwen4_thinking_open, expect_open);
    }
}

#[test]
fn generic_chat_and_messages_route_only_a_leading_reasoning_span() {
    use serve::http::{collect_anthropic_text_message, drive_openai_chat_stream, OpenAiDelta};

    let tok = make_test_tokenizer_model_type("nemotron_h");
    assert!(!tok.is_qwen4());
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        for (thinking_open, source, reason, answer, finish, anth_stop, anth_seq) in [
            (false, "<think>未完…", "未完…", "", "length", "max_tokens", None),
            (false, "<think>STOP before</think>408STOP", "STOP before", "408", "stop", "stop_sequence", Some("STOP")),
            (true, "STOP before</think>408STOP", "STOP before", "408", "stop", "stop_sequence", Some("STOP")),
            (false, "<think></think>answer", "", "answer", "stop", "end_turn", None),
            (false, "</think>answer", "", "answer", "stop", "end_turn", None),
            (false, "plain", "", "plain", "stop", "end_turn", None),
            (false, "say <think>x</think>", "", "say <think>x</think>", "stop", "end_turn", None),
            (false, "<think>a</think><think>b</think>", "a", "<think>b</think>", "stop", "end_turn", None),
            (false, "<think>a</think><tool_call>x</tool_call>!", "a", "<tool_call>x</tool_call>!", "stop", "end_turn", None),
        ] {
            let ids = tok.encode(source).unwrap();
            let cap = ids.len() + usize::from(finish != "length" && !source.ends_with("STOP"));

            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            for &t in &ids {
                tx.send(t).unwrap();
            }
            drop(tx);
            let mut reasoning = String::new();
            let mut content = String::new();
            let (n, why) = drive_openai_chat_stream(
                &tok,
                true,
                thinking_open,
                false,
                false,
                cap,
                vec!["STOP".into()],
                rx,
                &mut |delta| {
                    match delta {
                        OpenAiDelta::Reasoning(s) => reasoning.push_str(&s),
                        OpenAiDelta::Content(s) => content.push_str(&s),
                        OpenAiDelta::ToolCall { .. }
                        | OpenAiDelta::ToolCallStart { .. }
                        | OpenAiDelta::ToolCallArgsDelta { .. }
                        | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call for a non-Qwen4 tokenizer"),
                    }
                    true
                },
            )
            .await;
            assert_eq!((n, why), (ids.len(), finish), "{source}");
            assert_eq!(reasoning, reason, "{source}");
            assert_eq!(content, answer, "{source}");

            // Anthropic `/v1/messages` buffered collector must split thinking blocks and report stop_sequence identically!
            let (tx_m, rx_m) = tokio::sync::mpsc::unbounded_channel();
            for &t in &ids {
                tx_m.send(t).unwrap();
            }
            drop(tx_m);
            let msg = collect_anthropic_text_message(
                &tok,
                true,
                thinking_open,
                cap,
                vec!["STOP".into()],
                rx_m,
            )
            .await;
            assert_eq!(msg["stop_reason"], anth_stop, "anthropic stop_reason for {source}: {msg}");
            match anth_seq {
                Some(s) => assert_eq!(msg["stop_sequence"], s, "{source}"),
                None => assert!(msg["stop_sequence"].is_null(), "{source}"),
            }
            let blocks = msg["content"].as_array().unwrap();
            if !reason.is_empty() && !answer.is_empty() {
                assert_eq!(blocks.len(), 2, "{source}: {msg}");
                assert_eq!(blocks[0]["type"], "thinking");
                assert_eq!(blocks[0]["thinking"], reason);
                assert_eq!(blocks[1]["type"], "text");
                assert_eq!(blocks[1]["text"], answer);
            } else if !reason.is_empty() {
                assert_eq!(blocks.len(), 1, "{source}: {msg}");
                assert_eq!(blocks[0]["type"], "thinking");
                assert_eq!(blocks[0]["thinking"], reason);
            } else {
                assert_eq!(blocks.len(), 1, "{source}: {msg}");
                assert_eq!(blocks[0]["type"], "text");
                assert_eq!(blocks[0]["text"], answer);
            }
        }
    });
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
#[path = "common/vk_gpu.rs"]
mod vk_gpu;

#[cfg(feature = "vulkan")]
#[test]
fn issue27_live_http_qwen4_messages_and_tcp_disconnect_cancels_generation() -> anyhow::Result<()> {
    use std::io::{Read, Write};

    let Some(_gpu) = vk_gpu::try_vk_gpu() else {
        return Ok(());
    };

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
        macro_rules! kv { ($ex:expr_2021) => {{ $ex; n_kv += 1; }}; }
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
            let _ = serve::http::serve_with_opts(srv_eng, addr, None, 0.0).await;
        });
        // Wait for server bind
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // 0. Live HTTP GET `/v1/models`, `/models`, `/v1/models/{id}`, `/v1/models/default`, `/v1/models/unknown` (404), and `/props`:
        let get_http = move |target: &'static str| {
            tokio::task::spawn_blocking(move || {
                let req_s = format!(
                    "GET {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
                );
                let mut s = std::net::TcpStream::connect(addr).unwrap();
                s.write_all(req_s.as_bytes()).unwrap();
                let mut resp = Vec::new();
                s.read_to_end(&mut resp).unwrap();
                let txt = String::from_utf8_lossy(&resp).into_owned();
                let (head, body_part) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
                let code: u16 = head
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse().ok())
                    .unwrap_or(0);
                let val = serde_json::from_str::<serde_json::Value>(body_part).unwrap();
                (code, val)
            })
        };

        let (c_v1, m_v1) = get_http("/v1/models?limit=1000").await?;
        assert_eq!(c_v1, 200);
        assert_eq!(m_v1["object"], "list");
        assert_eq!(m_v1["has_more"], false);
        let loaded_id = m_v1["data"][0]["id"].as_str().unwrap().to_string();
        assert_eq!(m_v1["data"][0]["context_length"], 512);
        assert_eq!(m_v1["data"][0]["meta"]["n_ctx"], 512);
        assert_eq!(m_v1["data"][0]["meta"]["n_ctx_train"], 1024);
        assert_eq!(m_v1["data"][0]["status"]["value"], "loaded");

        let (c_alias, m_alias) = get_http("/models").await?;
        assert_eq!(c_alias, 200);
        assert_eq!(m_alias, m_v1);

        let (c_def, m_def) = get_http("/v1/models/default").await?;
        assert_eq!(c_def, 200);
        assert_eq!(m_def["id"], loaded_id);
        assert_eq!(m_def["context_length"], 512);

        let (c_miss, m_miss) = get_http("/v1/models/does-not-exist").await?;
        assert_eq!(c_miss, 404);
        assert!(m_miss["error"]["message"].as_str().unwrap().contains("not found"));

        let (c_props, props) = get_http("/props?autoload=false").await?;
        assert_eq!(c_props, 200);
        assert_eq!(props["default_generation_settings"]["n_ctx"], 512);
        assert_eq!(
            props["chat_template_caps"]["reasoning_effort_levels"],
            serde_json::json!(["none", "low", "medium", "high", "xhigh", "max"])
        );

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

        // 3. Issue #120: once the engine job panics and poisons the mutex, `/health` must fail
        //    (503) and later requests must return 503 instead of silently succeeding empty 200.
        let poison = shared.clone();
        std::thread::spawn(move || {
            let _g = poison.lock().unwrap();
            panic!("simulated engine panic for issue #120");
        })
        .join()
        .ok();
        let (health_status, health_body) = tokio::task::spawn_blocking(move || -> anyhow::Result<(u16, String)> {
            let mut s = std::net::TcpStream::connect(addr)?;
            s.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")?;
            let mut resp = String::new();
            s.read_to_string(&mut resp)?;
            let status = resp.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse().ok()).unwrap_or(0);
            let body = resp.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
            Ok((status, body))
        })
        .await??;
        assert_eq!(health_status, 503, "health body: {health_body}");
        assert!(health_body.contains("\"status\":\"unhealthy\""), "{health_body}");
        let (req_status, req_body) = tokio::task::spawn_blocking(move || -> anyhow::Result<(u16, String)> {
            let body_s = serde_json::json!({"prompt":[65],"max_tokens":1,"stream":false}).to_string();
            let req_s = format!(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            let mut s = std::net::TcpStream::connect(addr)?;
            s.write_all(req_s.as_bytes())?;
            let mut resp = String::new();
            s.read_to_string(&mut resp)?;
            let status = resp.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse().ok()).unwrap_or(0);
            let body = resp.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
            Ok((status, body))
        })
        .await??;
        assert_eq!(req_status, 503, "post-poison request body: {req_body}");
        assert!(req_body.contains("server unavailable"), "{req_body}");

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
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

    // Also verify `/v1/responses` `input_text` + `input_image` blocks and `raw_body: None` IMAGE_SENTINEL fallback.
    let raw_resp = serde_json::json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe "},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]
        }]
    });
    let p_resp = prepare_prompt(&tok, ModelDialect::Qwen, true, &[], None, &req, vec![vec![1u8]], Some(&raw_resp)).unwrap();
    assert_eq!(p_resp.mm.as_ref().unwrap().0.matches(serve::IMAGE_SENTINEL).count(), 1);

    let req_no_raw = GenReq {
        messages: vec![("user".into(), format!("look {}", serve::IMAGE_SENTINEL))],
        ..req
    };
    let p_no_raw = prepare_prompt(&tok, ModelDialect::Qwen, true, &[], None, &req_no_raw, vec![vec![1u8]], None).unwrap();
    assert_eq!(p_no_raw.mm.as_ref().unwrap().0.matches(serve::IMAGE_SENTINEL).count(), 1);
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
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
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
                    OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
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

    let Some(_gpu) = vk_gpu::try_vk_gpu() else {
        return Ok(());
    };

    // Build a minimal 1-layer Qwen4 GGUF with the same compact geometry as the issue27 test.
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
    // The default single slot enables history banks for the PinnedBase checks below.
    // This model cannot use Metal lanes, so two slots would select concurrent decode
    // with per-slot prompt snapshots and no history banks on both Metal and Vulkan.
    let eng = serve::Engine::open_with_all_opts(
        &gguf_path, None, 0, 512, Some(64), false, false, false, 1, None, None, true,
    )?;
    assert_eq!(eng.num_slots(), 1, "history bank test requires LUNATIC_SLOTS=1");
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
            let _ = serve::http::serve_with_opts(srv_eng, addr, None, 0.0).await;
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

        // Streaming Anthropic `/v1/messages` (`stream: true`) must ALSO report `cache_read_input_tokens >= 16`
        // inside `message_start` (proving `cached_out` is stored BEFORE token 0 is sent) and emit
        // `message_start` strictly before `content_block_start`!
        let sse_raw = tokio::task::spawn_blocking(move || {
            let body_s = serde_json::json!({
                "model": "qwen4",
                "max_tokens": 3,
                "stream": true,
                "thinking": {"type": "disabled"},
                "system": sys_prompt,
                "messages": [
                    {"role": "user", "content": "Streaming Anthropic turn hitting PinnedBase!"}
                ]
            })
            .to_string();
            let req_s = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            s.write_all(req_s.as_bytes()).unwrap();
            let mut resp = Vec::new();
            s.read_to_end(&mut resp).unwrap();
            String::from_utf8_lossy(&resp).into_owned()
        })
        .await?;
        let ms_pos = sse_raw.find("event: message_start").expect("missing message_start in SSE");
        let cbs_pos = sse_raw.find("event: content_block_start").expect("missing content_block_start in SSE");
        assert!(ms_pos < cbs_pos, "message_start must precede content_block_start: {sse_raw}");
        let mut ms_json: Option<serde_json::Value> = None;
        let mut md_json: Option<serde_json::Value> = None;
        let mut cur_ev = "";
        for line in sse_raw.lines() {
            if let Some(ev) = line.strip_prefix("event: ") {
                cur_ev = ev.trim();
            } else if let Some(d) = line.strip_prefix("data: ") {
                if cur_ev == "message_start" {
                    ms_json = serde_json::from_str(d).ok();
                } else if cur_ev == "message_delta" {
                    md_json = serde_json::from_str(d).ok();
                }
            }
        }
        let ms_u = &ms_json.expect("parsed message_start")["message"]["usage"];
        let md_u = &md_json.expect("parsed message_delta")["usage"];
        let ms_cached = ms_u["cache_read_input_tokens"]
            .as_u64()
            .expect("message_start usage must include cache_read_input_tokens");
        assert!(
            ms_cached >= 16,
            "streaming message_start must carry cached_tokens >= 16 before token 0, got {ms_u} (delta={md_u})"
        );
        assert_eq!(ms_cached, md_u["cache_read_input_tokens"].as_u64().unwrap());
        assert_eq!(ms_u["input_tokens"], md_u["input_tokens"]);

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

#[test]
fn mistral_v15_chat_render_thinking_tool_calls_and_sse_stream() {
    use serve::http::{drive_openai_chat_stream_mistral, prepare_prompt, OpenAiDelta};
    use serve::{GenReq, ModelDialect};

    let dir = tempfile::tempdir().unwrap();
    let b64 = |bytes: &[u8]| -> String {
        const ALPH: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let v = (b0 << 16) | (b1 << 8) | b2;
            out.push(ALPH[((v >> 18) & 63) as usize] as char);
            out.push(ALPH[((v >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 { ALPH[((v >> 6) & 63) as usize] as char } else { '=' });
            out.push(if chunk.len() > 2 { ALPH[(v & 63) as usize] as char } else { '=' });
        }
        out
    };
    let mut vocab = Vec::new();
    for b in 0u8..=255u8 {
        vocab.push(serde_json::json!({"rank": b as usize, "token_bytes": b64(&[b])}));
    }
    let named_specials: &[(usize, &str, bool)] = &[
        (0, "<unk>", true),
        (1, "<s>", true),
        (2, "</s>", true),
        (3, "[INST]", true),
        (4, "[/INST]", true),
        (5, "[AVAILABLE_TOOLS]", true),
        (6, "[/AVAILABLE_TOOLS]", true),
        (7, "[TOOL_RESULTS]", true),
        (8, "[/TOOL_RESULTS]", true),
        (9, "[TOOL_CALLS]", true),
        (17, "[SYSTEM_PROMPT]", true),
        (18, "[/SYSTEM_PROMPT]", true),
        (32, "[ARGS]", true),
        (33, "[CALL_ID]", true),
        (34, "[THINK]", false),
        (35, "[/THINK]", false),
        (36, "[MODEL_SETTINGS]", true),
        (37, "[/MODEL_SETTINGS]", true),
    ];
    let mut special_tokens = Vec::with_capacity(1000);
    for r in 0..1000usize {
        if let Some(&(_, s, ctrl)) = named_specials.iter().find(|&&(k, _, _)| k == r) {
            special_tokens.push(serde_json::json!({"rank": r, "token_str": s, "is_control": ctrl}));
        } else {
            special_tokens.push(serde_json::json!({"rank": r, "token_str": format!("<SPECIAL_{r}>"), "is_control": true}));
        }
    }
    let tekken = serde_json::json!({
        "config": {
            "pattern": "(?s).",
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": 1000 + vocab.len(),
            "default_num_special_tokens": 1000,
            "version": "v15"
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
    });
    std::fs::write(dir.path().join("tekken.json"), serde_json::to_string(&tekken).unwrap()).unwrap();
    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path()).unwrap();

    // 1. Canonical Mistral v15 prompt ordering (`<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]`)
    //    AND anti-injection on user text containing literal `[INST]`!
    let raw_body = serde_json::json!({
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U1 [INST]"},
            {"role": "assistant", "reasoning_content": "T1", "content": "A1", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "F1", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "F2", "arguments": "{\"k\":1}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "R1"},
            {"role": "tool", "tool_call_id": "c2", "content": "R2"},
            {"role": "user", "content": "U2"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "F1", "description": "d", "parameters": {"type": "object"}}}
        ]
    });
    let req = GenReq {
        system: None,
        messages: vec![
            ("system".into(), "S".into()),
            ("user".into(), "U1 [INST]".into()),
            ("user".into(), "U2".into()),
        ],
        max_new: 64,
        sample: None,
        stream: false,
        reasoning_effort: None, // defaults to "high" on NemoChonk
    };
    let prep = prepare_prompt(&tok, ModelDialect::Mistral, false, &[], None, &req, vec![], Some(&raw_body)).unwrap();
    let decoded = tok.decode(&prep.ids).unwrap();
    assert!(decoded.starts_with("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
    assert!(decoded.contains("[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]U1 [INST][/INST][THINK]T1[/THINK]A1[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{\"k\":1}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS][INST]U2[/INST]"), "got: {decoded}");
    // Exactly two real `[INST]` control tokens (`id == 3`), NOT three (injected `[INST]` in user message stayed >= 1000)!
    assert_eq!(prep.ids.iter().filter(|&&id| id == 3).count(), 2);

    // 2. Streaming & buffered `[THINK]...[/THINK]` + parallel `[TOOL_CALLS]name[ARGS]{...}` extraction
    let gen_proto = "[THINK]plan[/THINK]Preface[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]ping[ARGS]{}</s>";
    let gen_ids = tok.tokenize_segment(gen_proto, true).unwrap();
    let parsed = serve::mistral_chat::parse_mistral_generated_ids(&tok, &gen_ids, false);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(parsed.content.as_deref(), Some("Preface"));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].0, "get_weather");
    assert_eq!(parsed.tool_calls[0].1.get("city").and_then(|v| v.as_str()), Some("Paris"));
    assert_eq!(parsed.tool_calls[1].0, "ping");

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        for &id in &gen_ids {
            tx.send(id).unwrap();
        }
        drop(tx);
        let mut r_out = String::new();
        let mut c_out = String::new();
        let mut t_out = Vec::new();
        let (_n, finish) = drive_openai_chat_stream_mistral(
            &tok,
            false,
            128,
            vec![],
            rx,
            &mut |delta| {
                match delta {
                    OpenAiDelta::Reasoning(s) => r_out.push_str(&s),
                    OpenAiDelta::Content(s) => c_out.push_str(&s),
                    OpenAiDelta::ToolCall { index, name, arguments } => t_out.push((index, name, arguments)),
                    OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => {}
                }
                true
            },
        )
        .await;
        assert_eq!(r_out, "plan");
        assert_eq!(c_out, "Preface");
        assert_eq!(t_out.len(), 2);
        assert_eq!(t_out[0], (0, "get_weather".into(), "{\"city\":\"Paris\"}".into()));
        assert_eq!(t_out[1], (1, "ping".into(), "{}".into()));
        assert_eq!(finish, "tool_calls");
    });
}

#[test]
fn glimmer_effort_rendering_and_multi_recipient_stream_parser() {
    use serve::http::{GlimmerStreamParser, OpenAiDelta};
    use serve::Engine;

    let msgs = vec![("user".to_string(), "Explain quicksort.".to_string())];
    assert_eq!(
        Engine::render_chat_glimmer_effort(Some("Be concise"), &msgs, None),
        Engine::render_chat_glimmer(Some("Be concise"), &msgs)
    );
    assert_eq!(
        Engine::render_chat_glimmer_effort(Some("Be concise"), &msgs, Some("none")),
        Engine::render_chat_glimmer(Some("Be concise"), &msgs)
    );

    for (eff, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let p = Engine::render_chat_glimmer_effort(Some("Be concise"), &msgs, Some(eff));
        assert!(p.contains(&format!("Reasoning strength: {strength}.")), "{eff}: {p}");
        assert!(p.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."), "{eff}: {p}");
        assert!(p.ends_with("<|start|>assistant"), "{eff}: {p}");
    }

    let raw = " to=self<|message|>plan step<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=user<|message|>done<|eot|>trailing_ignored";

    // 1. Character-by-character split across every tag boundary
    let mut p_char = GlimmerStreamParser::new();
    let mut r1 = String::new();
    let mut c1 = String::new();
    for ch in raw.chars() {
        let mut buf = [0u8; 4];
        for d in p_char.push_chunk(ch.encode_utf8(&mut buf)) {
            match d {
                OpenAiDelta::Reasoning(s) => r1.push_str(&s),
                OpenAiDelta::Content(s) => c1.push_str(&s),
                OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
            }
        }
    }
    for d in p_char.finish() {
        match d {
            OpenAiDelta::Reasoning(s) => r1.push_str(&s),
            OpenAiDelta::Content(s) => c1.push_str(&s),
            OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
        }
    }
    assert_eq!(r1, "plan step");
    assert_eq!(c1, "checking\n\ndone");

    // 2. Multi-token chunked splits
    let mut p_multi = GlimmerStreamParser::new();
    let mut r2 = String::new();
    let mut c2 = String::new();
    for chunk in [
        " to=se",
        "lf<|mess",
        "age|>plan ",
        "step<|eo",
        "m|><|start|>assistant to=comm",
        "entary<|message|>checking<|eom|><|st",
        "art|>assistant to=user<|message|>done<|e",
        "ot|>ignored",
    ] {
        for d in p_multi.push_chunk(chunk) {
            match d {
                OpenAiDelta::Reasoning(s) => r2.push_str(&s),
                OpenAiDelta::Content(s) => c2.push_str(&s),
                OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
            }
        }
    }
    for d in p_multi.finish() {
        match d {
            OpenAiDelta::Reasoning(s) => r2.push_str(&s),
            OpenAiDelta::Content(s) => c2.push_str(&s),
            OpenAiDelta::ToolCall { .. }
                    | OpenAiDelta::ToolCallStart { .. }
                    | OpenAiDelta::ToolCallArgsDelta { .. }
                    | OpenAiDelta::ToolCallEnd { .. } => panic!("unexpected tool call"),
        }
    }
    assert_eq!(r2, "plan step");
    assert_eq!(c2, "checking\n\ndone");
}

#[test]
fn cuda_batched_sampling_with_draft_is_allowed_for_slots_gt_1() {
    assert!(serve::cuda_sampled_needs_batch(true, true, true));
    assert!(!serve::cuda_sampled_needs_batch(true, false, true));
    assert!(serve::cuda_sampled_needs_batch(false, false, true));
    assert!(serve::cuda_sampled_needs_batch(false, true, true));
    // A lone sampled request with a draft stays on the c=1 path and keeps its draft.
    assert!(!serve::cuda_sampled_needs_batch(true, true, false));
    assert!(!serve::cuda_sampled_needs_batch(true, false, false));
    // Pre-existing behaviour: a lone sampled request without a draft still batches.
    assert!(serve::cuda_sampled_needs_batch(false, false, false));
    assert!(serve::cuda_sampled_needs_batch(false, true, false));
}

#[test]
fn pick_batched_slot_honours_prefix_hint() {
    // `free_slots` is `(0..max_slots).rev()`, so a hint-less admission pops the last (slot 0 first).
    let mut free = vec![3, 2, 1, 0];
    assert_eq!(serve::pick_batched_slot(&mut free, Some(2)), 2);
    assert_eq!(free, vec![3, 1, 0]);
    assert_eq!(serve::pick_batched_slot(&mut free, Some(3)), 3);
    assert_eq!(free, vec![1, 0]);
    assert_eq!(serve::pick_batched_slot(&mut free, None), 0);
    assert_eq!(free, vec![1]);
    // A stale hint (slot not in `free_slots`) falls back to the last free slot.
    let mut free = vec![1, 2];
    assert_eq!(serve::pick_batched_slot(&mut free, Some(99)), 2);
    assert_eq!(free, vec![1]);
}

#[test]
fn glimmer_tool_calling_pure_prompt_and_stream_integration() {
    use serve::glimmer_chat::{
        GlimmerControl, GlimmerEvent, GlimmerStreamParser, GlimmerToolRegistry,
    };
    use serve::http::prepare_prompt;
    use serve::{GenReq, ModelDialect};
    use serde_json::{json, Map, Value};

    let dir = tempfile::tempdir().unwrap();
    let mut vocab = Map::new();
    let mut extra_idx = 0u32;
    for b in 0u8..=255u8 {
        let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            b as u32
        } else {
            let c = 256 + extra_idx;
            extra_idx += 1;
            c
        };
        vocab.insert(char::from_u32(cpt).unwrap().to_string(), json!(b as u32));
    }
    let added: Vec<Value> = [
        (256u32, "<|begin_of_text|>"),
        (257, "<|end_of_text|>"),
        (258, "<|eom|>"),
        (259, "<|eot|>"),
        (260, "<|start|>"),
        (261, "<|message|>"),
    ]
    .iter()
    .map(|(id, content)| json!({"id": id, "content": content, "special": true}))
    .collect();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "muse_glimmer"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"eos_token": "<|end_of_text|>"}).to_string(),
    )
    .unwrap();
    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path()).unwrap();

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a key.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["key"]
                }
            }
        }
    ]);
    let raw = json!({
        "messages": [
            {"role": "system", "content": "Be exact."},
            {"role": "user", "content": "Look up alpha."}
        ],
        "tools": tools,
        "reasoning_effort": "low"
    });
    let req = GenReq {
        messages: vec![("user".into(), "Look up alpha.".into())],
        system: Some("Be exact.".into()),
        max_new: 128,
        sample: None,
        stream: true,
        reasoning_effort: Some("low".into()),
    };
    let prep = prepare_prompt(
        &tok,
        ModelDialect::Glimmer,
        false,
        &[258, 259],
        None,
        &req,
        vec![],
        Some(&raw),
    )
    .unwrap();
    assert!(prep.qwen4_thinking_open);
    assert!(!prep.stops.contains(&258), "<|eom|> must be excluded from stops");
    assert!(prep.prompt_hints.base_end.is_some());
    assert!(prep.prompt_hints.pre_gen_end.is_some());

    let reg = prep
        .glimmer_tool_registry
        .unwrap_or_else(|| GlimmerToolRegistry::from_tools(Some(&tools)).unwrap());
    let mut parser = GlimmerStreamParser::with_config(reg, None, false, "pure".into());
    let mut evs = Vec::new();
    evs.extend(parser.push_text(" to=self"));
    evs.extend(parser.push_control(GlimmerControl::Message));
    evs.extend(parser.push_text("I should call lookup."));
    evs.extend(parser.push_control(GlimmerControl::Eom));
    evs.extend(parser.push_control(GlimmerControl::Start));
    evs.extend(parser.push_text("assistant to=lookup"));
    evs.extend(parser.push_control(GlimmerControl::Message));
    evs.extend(parser.push_text("<atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"key\">alp"));
    evs.extend(parser.push_text("ha</atem:parameter>\n<atem:parameter name=\"limit\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"));
    evs.extend(parser.push_control(GlimmerControl::Eot));

    let mut args = String::new();
    let mut arg_deltas = 0usize;
    let mut saw_start = false;
    let mut saw_end = false;
    for ev in evs {
        match ev {
            GlimmerEvent::ToolCallStart { name, .. } => {
                assert_eq!(name, "lookup");
                saw_start = true;
            }
            GlimmerEvent::ToolCallArgsDelta { delta, .. } => {
                arg_deltas += 1;
                args.push_str(&delta);
            }
            GlimmerEvent::ToolCallEnd { .. } => saw_end = true,
            _ => {}
        }
    }
    assert!(saw_start && saw_end);
    assert!(arg_deltas >= 4, "expected incremental deltas, got {arg_deltas}");
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"key": "alpha", "limit": 5})
    );
}
