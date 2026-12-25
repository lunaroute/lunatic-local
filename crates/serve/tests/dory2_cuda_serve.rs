#![cfg(feature = "cuda")]
//! Live HTTP test of the Dory 2.0 CUDA engine behind `serve`: a toy BF16 GGUF and
//! a toy NVFP4 Hugging Face directory both open as `CudaGraph::Dory2`, and the
//! server runs chat, `/v1/decisions` and `/v1/systemone` at a per-request loop count.

use model::dory2::{write_toy_dory2_gguf, write_toy_dory2_hf_dir, Dory2ToyOpts, ToyHfKind};
use serve::{Engine, ModelDialect};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Byte token for `x` in the toy vocabulary (byte tokens are `18 + byte`). The toy
/// biases this token's logit, so every greedy answer is `x`.
const X_TOKEN: u32 = 18 + b'x' as u32;
const CTX: u32 = 512;

/// The toy HF checkpoint's stored formats, as `crates/cuda/tests/dory2_cuda.rs`
/// packs them: NVFP4 on the 128-wide matrices and the 64-wide loop adapters, MXFP8
/// on the 96-wide attention and GDP outputs, BF16 on everything else.
fn toy_hf_kind(name: &str) -> ToyHfKind {
    if name.ends_with("attn_output.weight") || name.ends_with("ssm_out.weight") {
        ToyHfKind::Mxfp8
    } else if name == "output.weight"
        || name == "state_update.weight"
        || name.ends_with(".attn_q.weight")
        || name.ends_with(".attn_k.weight")
        || name.ends_with(".attn_v.weight")
        || name.ends_with(".attn_gate.weight")
        || name.ends_with(".ffn_up.weight")
        || name.ends_with(".ffn_down.weight")
        || name.ends_with(".ssm_alpha.weight")
        || name.ends_with(".ssm_beta.weight")
        || name.ends_with(".loop_adapter_down.weight")
        || name.ends_with(".loop_adapter_up.weight")
    {
        ToyHfKind::Nvfp4
    } else {
        ToyHfKind::Bf16
    }
}

fn open(model: &Path, bf16: bool) -> anyhow::Result<Engine> {
    Engine::open_with_all_opts(model, None, 0, CTX, None, bf16, false, false, 1, None, None, false)
}

/// `(current, default, max)` loop counts of the shared engine.
fn loops(eng: &Arc<Mutex<Engine>>) -> (u8, u8, u8) {
    eng.lock().unwrap().loop_state().expect("Dory 2 engine has loop state")
}

#[test]
fn dory2_cuda_live_http() -> anyhow::Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        assert!(
            std::env::var("LUNATIC_REQUIRE_GPU").is_err(),
            "LUNATIC_REQUIRE_GPU is set, but no CUDA GPU is available"
        );
        eprintln!("skipping dory2_cuda_live_http: no CUDA GPU available");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let opts = Dory2ToyOpts { seed: 11, logit_bias: Some((X_TOKEN, 100.0)) };

    // 1. A BF16 GGUF: opens as Dory 2 with the default loop counts.
    let gguf_path = dir.path().join("dory2-toy.gguf");
    let cfg = write_toy_dory2_gguf(&gguf_path, &opts)?;
    assert!(CTX as usize <= cfg.n_ctx_train, "ctx must fit the toy's trained context");
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &gguf_path.with_extension("qsc"), 4096)?;
    drop(g);
    let gguf_eng = open(&gguf_path, false)?;
    assert_eq!(gguf_eng.model_dialect(), ModelDialect::Dory2);
    assert_eq!(gguf_eng.loop_limits(), Some((2, 4)));
    let summary = gguf_eng.backend_summary();
    eprintln!("1. GGUF: {summary}");
    assert!(summary.contains("dory2") && summary.contains("bf16"), "GGUF summary {summary:?}");
    // The GGUF carries `general.architecture = dory2`, so its tokenizer knows the tool protocol.
    assert!(gguf_eng.tok.is_dory2(), "a Dory 2 GGUF tokenizer must claim the architecture");
    assert!(gguf_eng.tok.qwen_tool_call_ids().is_some(), "tool calls need the `<tool_call>` pair");

    // 2. An NVFP4 HF directory keeps the checkpoint's own formats.
    let hf_dir = dir.path().join("dory2-hf");
    write_toy_dory2_hf_dir(&hf_dir, &opts, &toy_hf_kind)?;
    let eng = open(&hf_dir, false)?;
    assert_eq!(eng.model_dialect(), ModelDialect::Dory2);
    assert_eq!(eng.loop_limits(), Some((2, 4)));
    let summary = eng.backend_summary();
    eprintln!("2. HF dir: {summary}");
    assert!(summary.contains("dory2") && summary.contains("native"), "HF dir summary {summary:?}");
    // `tokenizer.json` names no architecture: serve marks the tokenizer so the tool-call parser
    // and the protocol token ids match the model (`<tool_call>`/`</tool_call>` are toy tokens).
    assert!(eng.tok.is_dory2(), "a Dory 2 HF directory tokenizer must claim the architecture");
    assert!(eng.tok.qwen_tool_call_ids().is_some(), "tool calls need the `<tool_call>` pair");

    let shared = Arc::new(Mutex::new(eng));
    assert_eq!(loops(&shared), (2, 2, 4));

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

        // `/v1/models` advertises the loop count parameter.
        let (c, _, m) = send("GET", "/v1/models", None).await?;
        assert_eq!(c, 200);
        let params = m["data"][0]["supported_parameters"].as_array().unwrap();
        assert!(params.iter().any(|p| p == "num_loops"), "num_loops not advertised: {params:?}");

        // One chat turn at each end of the range.
        for k in [1, 4] {
            let (c, _, b) = chat(serde_json::json!({"num_loops": k})).await?;
            let content = b["choices"][0]["message"]["content"].as_str().unwrap_or("");
            eprintln!("chat num_loops {k}: {c} content={content:?} loops={:?}", loops(&shared));
            assert_eq!(c, 200, "{b}");
            assert!(content.contains('x'), "the biased toy should answer with x: {b}");
            assert_eq!(loops(&shared).0, k, "num_loops {k} must reach the engine");
        }

        // An out-of-range loop count is 400 and never reaches the engine.
        let (c, _, b) = chat(serde_json::json!({"num_loops": 9})).await?;
        eprintln!("num_loops 9: {c} {}", b["error"]["message"]);
        assert_eq!(c, 400, "{b}");
        assert_eq!(loops(&shared).0, 4, "a rejected num_loops reached the engine");

        // A `/v1/decisions` batch of four questions runs at the server default.
        let (c, _, b) = post(
            "/v1/decisions",
            serde_json::json!({
                "model": "dory2",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "The sky is blue."}]}],
                "questions": [
                    {"type": "predicate", "name": "blue", "instructions": "Is the sky blue?"},
                    {"type": "predicate", "name": "green", "instructions": "Is the sky green?"},
                    {"type": "choice", "name": "colour", "instructions": "Which colour?", "choices": [
                        {"value": "blue", "description": "the sky"},
                        {"value": "green", "description": "the grass"}
                    ]},
                    {"type": "score", "name": "tone", "instructions": "How calm?", "levels": [
                        {"label": "calm"},
                        {"label": "loud"}
                    ]}
                ]
            }),
        )
        .await?;
        eprintln!("decisions: {c} answers={} loops={:?}", b["answers"], loops(&shared));
        assert_eq!(c, 200, "{b}");
        assert_eq!(b["answers"].as_array().map(|a| a.len()), Some(4), "{b}");
        assert_eq!(loops(&shared).0, 2, "decisions must reset to the server default");

        // `/v1/systemone` over the same engine.
        let (c, _, b) = post(
            "/v1/systemone",
            serde_json::json!({
                "model": "dory2",
                "state": {"message": "The sky is blue."},
                "questions": {
                    "is_blue": {"type": "noul", "instructions": "Is the sky blue?"},
                    "owner": {"type": "choice", "instructions": "Who owns it?", "criteria": {
                        "sky": "the sky",
                        "grass": "the grass"
                    }}
                }
            }),
        )
        .await?;
        eprintln!("systemone: {c} answers={}", b["answers"]);
        assert_eq!(c, 200, "{b}");
        let answers = b["answers"].as_object().expect("systemone returns answers by question key");
        assert!(answers.contains_key("is_blue") && answers.contains_key("owner"), "{b}");

        srv_handle.abort();
        Ok::<(), anyhow::Error>(())
    })?;

    // 3. `LUNATIC_DORY_QUANT=q8_0` has no CUDA quantizer: the open fails naming the two
    // accepted spellings, before the checkpoint is read.
    unsafe { std::env::set_var("LUNATIC_DORY_QUANT", "q8_0") };
    let err = match open(&hf_dir, false) {
        Ok(_) => panic!("q8_0 must be refused on the CUDA engine"),
        Err(e) => e,
    };
    unsafe { std::env::remove_var("LUNATIC_DORY_QUANT") };
    let msg = format!("{err:#}");
    eprintln!("3. q8_0: {msg}");
    assert!(msg.contains("--bf16") && msg.contains("native"), "error must name --bf16 and native: {msg}");
    Ok(())
}
