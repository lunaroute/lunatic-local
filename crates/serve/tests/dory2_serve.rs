#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! Live HTTP test of the Dory 2.0 Metal engine behind `serve`: one server on
//! the toy checkpoint, every endpoint, and the per-request loop count.
//!
//! The only test in its binary. It reads no environment variables, so the
//! server runs at the defaults: 2 loops, at most 4, and the server-wide
//! default temperature (`DEFAULT_TEMPERATURE`, 1.0). Requests whose
//! assertions need a deterministic answer send `"temperature": 0`.

use serve::Engine;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

/// Byte token for `x` in the toy vocabulary (byte tokens are `18 + byte`).
const X_TOKEN: u32 = 18 + b'x' as u32;

/// Prompt for the cold-start comparison. It starts with `z`, a token no request in this test
/// starts with, so no anchor or lane history is ever a prefix of it.
fn reference_ids() -> Vec<u32> {
    b"zq reference prompt for the cold-start check".iter().map(|&b| 18 + b as u32).collect()
}

/// Full logits after `reference_ids()` at whatever loop count the engine is at now, with no
/// prompt hints. Both calls are cold and take the same batches: no anchor or history is a
/// prefix of the prompt (it reuses 0 tokens, asserted), and with default hints prefill cuts no
/// extra batch, so the partition is the same each time and the logits are bit-comparable.
fn cold_reference_logits(eng: &Arc<Mutex<Engine>>) -> Vec<f32> {
    let mut e = eng.lock().unwrap();
    e.set_prompt_hints(prefix_cache::PromptHints::default());
    let (logits, reused) = e.eval_logits(&reference_ids()).unwrap();
    assert_eq!(reused, 0, "the reference evaluation must be cold");
    logits
}

/// `(current, default, max)` loop counts of the shared engine.
fn loops(eng: &Arc<Mutex<Engine>>) -> (u8, u8, u8) {
    eng.lock().unwrap().loop_state().expect("Dory engine has loop state")
}

#[test]
fn dory2_live_http() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skip: no GPU");
        return Ok(());
    };
    if !gpu.coopmat.supported {
        eprintln!("skip: no simdgroup-matrix support");
        return Ok(());
    }
    drop(gpu);

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("dory2-toy.gguf");
    let cfg = model::dory2::write_toy_dory2_gguf(
        &path,
        &model::dory2::Dory2ToyOpts { seed: 11, logit_bias: Some((X_TOKEN, 100.0)) },
    )?;
    let ctx: u32 = 512;
    assert!(ctx as usize <= cfg.n_ctx_train, "ctx must fit the toy's trained context");
    let g = gguf::Gguf::open(&path)?;
    sidecar::build(&g, &path.with_extension("qsc"), 16384)?;
    drop(g);

    let eng = Engine::open(&path, ctx)?;
    assert_eq!(eng.model_dialect(), serve::ModelDialect::Dory2);
    assert_eq!(eng.loop_limits(), Some((2, 4)));
    assert!(eng.backend_summary().contains("dory2"), "{}", eng.backend_summary());
    let shared = Arc::new(Mutex::new(eng));
    assert_eq!(loops(&shared), (2, 2, 4));
    // Cold start at the default loop count, before any request names `num_loops`.
    let cold_default = cold_reference_logits(&shared);

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let probe = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?;
        drop(probe);
        let srv_eng = shared.clone();
        let srv_handle = tokio::spawn(async move {
            let _ = serve::http::serve_with_opts(srv_eng, addr, None, serve::http::DEFAULT_TEMPERATURE).await;
        });
        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let send = move |method: &'static str, target: &'static str, body: Option<serde_json::Value>| {
            tokio::task::spawn_blocking(move || {
                let body_s = body.map(|b| b.to_string()).unwrap_or_default();
                let req = format!(
                    "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                    body_s.len()
                );
                let mut s = std::net::TcpStream::connect(addr).unwrap();
                s.write_all(req.as_bytes()).unwrap();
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
                let mut hdrs = HashMap::new();
                for line in head.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }
                let val = serde_json::from_str::<serde_json::Value>(body_part)
                    .unwrap_or_else(|e| panic!("{target}: body is not JSON ({e}): {body_part:?}"));
                (code, hdrs, val)
            })
        };
        let post = |target: &'static str, body: serde_json::Value| send("POST", target, Some(body));
        let chat = |extra: serde_json::Value| {
            let mut b = serde_json::json!({
                "model": "dory2",
                "max_tokens": 3,
                "temperature": 0,
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "Say x."}]
            });
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            post("/v1/chat/completions", b)
        };
        let content = |b: &serde_json::Value| b["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();

        // 0. `/v1/models` advertises the loop count parameter.
        let (c, _, m) = send("GET", "/v1/models", None).await?;
        assert_eq!(c, 200);
        let params = m["data"][0]["supported_parameters"].as_array().unwrap();
        assert!(params.iter().any(|p| p == "num_loops"), "num_loops not advertised: {params:?}");

        // 1. Plain chat with thinking off: non-empty content at the default loop count.
        let (c, _, b) = chat(serde_json::json!({})).await?;
        assert_eq!(c, 200, "{b}");
        let first = content(&b);
        eprintln!("1. chat: {c} content={first:?} loops={:?}", loops(&shared));
        assert!(!first.is_empty(), "empty content: {b}");
        assert!(first.contains('x'), "biased toy should answer with x: {b}");
        assert_eq!(loops(&shared), (2, 2, 4));

        // 1b. A request that omits `temperature` samples at the server default and still
        // runs at the default loop count.
        let (c, _, b) = post(
            "/v1/chat/completions",
            serde_json::json!({"model": "dory2", "max_tokens": 3, "reasoning_effort": "none",
                               "messages": [{"role": "user", "content": "Say x."}]}),
        )
        .await?;
        eprintln!("1b. omitted temperature: {c} content={:?} loops={:?}", content(&b), loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert!(!content(&b).is_empty(), "empty content: {b}");
        assert_eq!(loops(&shared), (2, 2, 4));

        // 2. `num_loops: 4` reaches the engine.
        let (c, _, b) = chat(serde_json::json!({"num_loops": 4})).await?;
        assert_eq!(c, 200, "{b}");
        eprintln!("2. num_loops 4: {c} content={:?} loops={:?}", content(&b), loops(&shared));
        assert_eq!(loops(&shared).0, 4);
        // The reference prompt can tell the loop counts apart: at 4 loops its logits differ.
        let cold_at_4 = cold_reference_logits(&shared);
        assert_ne!(cold_at_4, cold_default, "4-loop logits must differ from 2-loop logits");

        // 3. No `num_loops` after 4: back at the default, not the previous value.
        let sys = "You are a terse assistant on a toy model. Answer every question in as few words as you can manage.";
        let turn1 = serde_json::json!([
            {"role": "system", "content": sys},
            {"role": "user", "content": "First question?"}
        ]);
        let (c, _, b) = chat(serde_json::json!({"messages": turn1.clone()})).await?;
        assert_eq!(c, 200, "{b}");
        let reply1 = content(&b);
        eprintln!("3. default after 4: {c} content={reply1:?} loops={:?} usage={}", loops(&shared), b["usage"]);
        // Same answer as a cold start at the default: the engine evaluates the reference prompt
        // bit for bit as it did before any request named `num_loops` (full logits, so the toy's
        // logit bias cannot hide a difference).
        let after_default = cold_reference_logits(&shared);
        let max_diff = after_default.iter().zip(&cold_default).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("3. reference logits vs cold start at the default: max |diff| = {max_diff:e}");
        assert_eq!(after_default, cold_default, "a request without num_loops must match a cold start at the default");
        assert_eq!(loops(&shared).0, 2, "a request without num_loops must run at the server default");

        // The cold evaluation above overwrote the lane from position 0 and so dropped its
        // anchors; send the first turn again so the follow-up has them.
        let (c, _, b) = chat(serde_json::json!({"messages": turn1.clone()})).await?;
        assert_eq!(c, 200, "{b}");
        assert_eq!(content(&b), reply1);

        // 3b. The second turn of that conversation reuses a prefix. The assistant turn differs
        // from what the model generated, so the lane's live history is not a prefix of the new
        // prompt and the reuse has to come from an anchor placed at a prompt hint.
        assert_ne!(reply1, "Fine.");
        let turn2 = serde_json::json!([
            {"role": "system", "content": sys},
            {"role": "user", "content": "First question?"},
            {"role": "assistant", "content": "Fine."},
            {"role": "user", "content": "Second question?"}
        ]);
        let (c, h, b) = chat(serde_json::json!({"messages": turn2})).await?;
        assert_eq!(c, 200, "{b}");
        let cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
        let report = shared.lock().unwrap().last_prefix_report(0);
        eprintln!(
            "3b. follow-up: {c} cached_tokens={cached} prompt_tokens={} reason={:?} report.restored={} loops={:?}",
            b["usage"]["prompt_tokens"],
            h.get("x-lunatic-prefix-reason"),
            report.restored_tokens,
            loops(&shared)
        );
        assert!(cached > 0, "second turn must reuse a prefix: {b} {h:?}");
        assert!(report.restored_tokens > 0, "engine prefix report shows no reuse: {report:?}");
        assert_eq!(loops(&shared).0, 2);

        // 4. The vLLM alias.
        let (c, _, b) = chat(serde_json::json!({"vllm_xargs": {"num_loops": 3}})).await?;
        assert_eq!(c, 200, "{b}");
        eprintln!("4. vllm_xargs 3: {c} loops={:?}", loops(&shared));
        assert_eq!(loops(&shared).0, 3);

        // 5. Bad values are 400 naming the range and never reach the engine: the count stays
        // at 3, where a request that ran (even as one without `num_loops`) would set it to 2.
        for bad in [serde_json::json!(9), serde_json::json!(0), serde_json::json!("2"), serde_json::json!(2.5)] {
            let (c, _, b) = chat(serde_json::json!({"num_loops": bad.clone()})).await?;
            let msg = b["error"]["message"].as_str().unwrap_or("").to_string();
            eprintln!("5. num_loops {bad}: {c} {msg:?}");
            assert_eq!(c, 400, "{b}");
            assert!(msg.contains("1..=4") || (msg.contains('1') && msg.contains('4')), "{msg}");
        }
        assert_eq!(loops(&shared).0, 3, "a rejected num_loops reached the engine");

        // 6. Decisions always run at the default, whatever the previous request used.
        let (c, _, b) = post(
            "/v1/decisions",
            serde_json::json!({
                "model": "dory2",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "The sky is blue."}]}],
                "questions": [
                    {"type": "predicate", "name": "blue", "instructions": "Is the sky blue?"},
                    {"type": "predicate", "name": "green", "instructions": "Is the sky green?"}
                ]
            }),
        )
        .await?;
        eprintln!("6. decisions: {c} answers={} loops={:?}", b["answers"], loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert!(b.get("answers").is_some(), "{b}");
        assert_eq!(loops(&shared).0, 2, "decisions must reset to the server default");

        // 7. Anthropic messages.
        let (c, _, b) = post(
            "/v1/messages",
            serde_json::json!({
                "model": "dory2",
                "max_tokens": 3,
                "temperature": 0,
                "reasoning_effort": "none",
                "num_loops": 1,
                "messages": [{"role": "user", "content": "Say x."}]
            }),
        )
        .await?;
        eprintln!("7. messages num_loops 1: {c} content={} loops={:?}", b["content"], loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert_eq!(loops(&shared).0, 1);
        let (c, _, b) = post(
            "/v1/messages",
            serde_json::json!({"model": "dory2", "max_tokens": 3, "num_loops": 5,
                               "messages": [{"role": "user", "content": "Say x."}]}),
        )
        .await?;
        assert_eq!(c, 400, "{b}");

        // 8. OpenAI responses.
        let (c, _, b) = chat(serde_json::json!({"num_loops": 2})).await?;
        assert_eq!(c, 200, "{b}");
        let (c, _, b) = post(
            "/v1/responses",
            serde_json::json!({
                "model": "dory2",
                "max_output_tokens": 3,
                "temperature": 0,
                "reasoning": {"effort": "none"},
                "num_loops": 1,
                "input": "Say x."
            }),
        )
        .await?;
        eprintln!("8. responses num_loops 1: {c} status={} loops={:?}", b["status"], loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert_eq!(loops(&shared).0, 1);

        // 9. Legacy completions.
        let (c, _, b) = post(
            "/v1/completions",
            serde_json::json!({"model": "dory2", "prompt": "Say x.", "max_tokens": 2, "temperature": 0, "num_loops": 3}),
        )
        .await?;
        eprintln!("9. completions num_loops 3: {c} text={} loops={:?}", b["choices"][0]["text"], loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert_eq!(loops(&shared).0, 3);

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}
