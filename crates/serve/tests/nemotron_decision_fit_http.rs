#![cfg(feature = "vulkan")]
//! Env-gated HTTP test (set `NEMOTRON_DECISION_GGUF` to the real Decision-8B GGUF):
//! over-fit `/v1/systemone` and `/v1/decisions` requests must return a 400 client error before
//! allocating the workspace, and subsequent short requests must stay identical/usable.

use anyhow::Result;
use model::nemotron_decision_gpu::{
    estimate_workspace_bytes, workspace_fits_in_heap, workspace_growth_cap, WORKSPACE_CAP_B,
    WORKSPACE_CAP_SEGS, WORKSPACE_INITIAL_CAP_N,
};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

fn post_json(addr: std::net::SocketAddr, path: &'static str, body: Value) -> Result<(u16, Value)> {
    let body_s = body.to_string();
    let req_s = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
        body_s.len()
    );
    let mut s = std::net::TcpStream::connect(addr)?;
    s.write_all(req_s.as_bytes())?;
    let mut resp = Vec::new();
    s.read_to_end(&mut resp)?;
    let txt = String::from_utf8_lossy(&resp).into_owned();
    let (head, body_part) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let value = serde_json::from_str::<Value>(body_part).unwrap_or(Value::Null);
    Ok((status, value))
}

#[path = "common/vk_gpu.rs"]
mod vk_gpu;

#[test]
fn nemotron_decision_fit_guard_http_rejection_and_atomicity() -> Result<()> {
    let Ok(model) = std::env::var("NEMOTRON_DECISION_GGUF") else {
        return Ok(());
    };
    let path = Path::new(&model);
    if !path.is_file() {
        return Ok(());
    }
    // The rejection needs a live Metal/Vulkan device; skip on GPU-less CI hosts unless required.
    let Some(_gpu) = vk_gpu::try_vk_gpu() else {
        return Ok(());
    };
    let eng = serve::Engine::open_with_cluster_opts(
        path,
        None,
        0,
        131_072,
        None,
        false,
        false,
        false,
        1,
        None,
        None,
        true,
        None,
    )?;
    let serve::Backend::Vulkan {
        gpu,
        graph: serve::ModelGraph::NemotronDecision { engine, .. },
        ..
    } = &eng.backend else {
        return Ok(());
    };
    let estimate = |cap| {
        estimate_workspace_bytes(gpu, &engine.cfg, cap, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B)
    };
    let base_bytes = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed)
        .saturating_sub(estimate(WORKSPACE_INITIAL_CAP_N));
    // Tiling or a larger heap can make the old 120K rejection fixture fit.
    // Only send it if even the lower 115K bound exceeds this engine's budget.
    let reject_fixture = !workspace_fits_in_heap(
        base_bytes,
        estimate(workspace_growth_cap(115_000, WORKSPACE_INITIAL_CAP_N)),
        gpu.device_local_heap_bytes(),
    );
    let reject_tok = reject_fixture.then(|| eng.tok.clone());
    let shared = Arc::new(Mutex::new(eng));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let probe = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?;
        drop(probe);
        let srv_eng = shared.clone();
        let srv = tokio::spawn(async move {
            let _ = serve::http::serve_with_opts(srv_eng, addr, None, 0.0).await;
        });
        for _ in 0..200 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let base = "Account Beta has a duplicate $499 card charge. The customer requests a refund. \
                    Service is online. No one else reported the problem.";
        let systemone_body = |state: &str| {
            json!({
                "model": "default",
                "state": state,
                "questions": {"duplicate": {"type": "noul", "instructions": "Was there a duplicate charge?"}},
            })
        };
        let decisions_body = |state: &str| {
            json!({
                "model": "default",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": state}]}],
                "questions": [{"type": "predicate", "name": "duplicate", "instructions": "Was there a duplicate charge?"}],
            })
        };
        if let Some(tok) = reject_tok {
            let (before_sys, sys_before) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", systemone_body(base))).await??;
            assert_eq!(before_sys, 200, "short /v1/systemone failed: {sys_before}");
            let (before_dec, dec_before) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/decisions", decisions_body(base))).await??;
            assert_eq!(before_dec, 200, "short /v1/decisions failed: {dec_before}");

            // Calibrate to about 120K tokens, below the model max.
            let cal_state = format!("{base} ").repeat(17);
            let (cal_status, cal) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", systemone_body(&cal_state))).await??;
            assert_eq!(cal_status, 200, "calibration request failed: {cal}");
            let n1 = sys_before["usage"]["input_tokens"].as_u64().expect("short usage input_tokens") as f64;
            let n17 = cal["usage"]["input_tokens"].as_u64().expect("calibration usage input_tokens") as f64;
            let per_rep = ((n17 - n1) / 16.0).max(1.0);
            let reps = (((120_000.0 - n1) / per_rep).ceil() as usize).max(1);
            let long_state = format!("{base} ").repeat(reps);
            let state_tokens = tok.encode_no_special(long_state.trim())?.len();
            assert!((116_000..125_000).contains(&state_tokens), "unexpected state size: {state_tokens}");

            let long_sys = long_state.clone();
            let (rej_sys, sys_rej) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", systemone_body(&long_sys))).await??;
            assert_eq!(rej_sys, 400, "expected client-error /v1/systemone fit rejection, got {sys_rej}");
            let detail = sys_rej["detail"].as_str().unwrap_or("");
            assert!(detail.contains("working-set limit"), "unexpected /v1/systemone fit detail: {detail}");

            let long_dec = decisions_body(&long_state);
            let (rej_dec, dec_rej) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/decisions", long_dec)).await??;
            assert_eq!(rej_dec, 400, "expected client-error /v1/decisions fit rejection, got {dec_rej}");
            let detail = dec_rej["error"]["message"].as_str().unwrap_or("");
            assert!(detail.contains("working-set limit"), "unexpected /v1/decisions fit detail: {detail}");

            let late_overfit = json!({
                "model": "default",
                "state": base,
                "questions": {
                    "early": {"type": "noul", "instructions": "Was there a duplicate charge?"},
                    "late": {"type": "noul", "instructions": long_state},
                },
            });
            let (status, rejected) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", late_overfit)).await??;
            assert_eq!(status, 400, "expected whole-request rejection: {rejected}");
            let detail = rejected["detail"].as_str().unwrap_or("");
            assert!(detail.contains("working-set limit"), "unexpected late-pack rejection: {detail}");
            assert!(rejected.get("answers").is_none(), "must not return partial answers");

            // Rejected growth leaves the previous workspace usable on both surfaces.
            let (after_sys, sys_after) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", systemone_body(base))).await??;
            assert_eq!(after_sys, 200, "post-rejection /v1/systemone failed: {sys_after}");
            assert_eq!(sys_before["answers"], sys_after["answers"], "/v1/systemone changed after rejected growth");
            let (after_dec, dec_after) =
                tokio::task::spawn_blocking(move || post_json(addr, "/v1/decisions", decisions_body(base))).await??;
            assert_eq!(after_dec, 200, "post-rejection /v1/decisions failed: {dec_after}");
            assert_eq!(dec_before["answers"], dec_after["answers"], "/v1/decisions changed after rejected growth");
        } else {
            eprintln!("skipping fit rejection fixture: 115K token workspace fits");
        }

        let questions = [
            ("duplicate", "Was there a duplicate charge?"),
            ("refund", "Did the customer request a refund?"),
            ("outage", "Was there a service outage?"),
            ("repeated", "Did any other customer report the problem?"),
            ("billing", "Is the problem with billing?"),
            ("hardware", "Did a hardware device fail?"),
            ("priced", "Does the report state a dollar amount?"),
            ("deployed", "Was a new application deployed?"),
        ];
        let sys_questions = questions.iter().map(|&(name, text)| {
            (name.to_owned(), json!({"type": "noul", "instructions": text}))
        }).collect::<serde_json::Map<_, _>>();
        let dec_questions = questions.iter().map(|&(name, text)| {
            json!({"type": "predicate", "name": name, "instructions": text})
        }).collect::<Vec<_>>();
        let mut dec_q8 = decisions_body(base);
        dec_q8["questions"] = dec_questions.into();
        let sys_q8 = json!({"model": "default", "state": base, "questions": sys_questions});
        let packed_sys = sys_q8.clone();
        let packed_dec = dec_q8.clone();
        let (sys_status, sys_packed) =
            tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", packed_sys)).await??;
        let (dec_status, dec_packed) =
            tokio::task::spawn_blocking(move || post_json(addr, "/v1/decisions", packed_dec)).await??;
        assert_eq!(sys_status, 200, "packed /v1/systemone failed: {sys_packed}");
        assert_eq!(dec_status, 200, "packed /v1/decisions failed: {dec_packed}");
        // Every question still fits at 256 positions; no two can share a pack.
        shared.lock().unwrap().max_model_len = 256;
        let (sys_status, sys_solo) =
            tokio::task::spawn_blocking(move || post_json(addr, "/v1/systemone", sys_q8)).await??;
        let (dec_status, dec_solo) =
            tokio::task::spawn_blocking(move || post_json(addr, "/v1/decisions", dec_q8)).await??;
        assert_eq!(sys_status, 200, "solo /v1/systemone failed: {sys_solo}");
        assert_eq!(dec_status, 200, "solo /v1/decisions failed: {dec_solo}");
        assert_eq!(sys_packed["answers"], sys_solo["answers"]);
        assert_eq!(dec_packed["answers"], dec_solo["answers"]);
        assert_eq!(sys_packed["usage"]["input_tokens"], sys_solo["usage"]["input_tokens"]);
        assert_eq!(dec_packed["usage"]["input_tokens"], dec_solo["usage"]["input_tokens"]);

        srv.abort();
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}
