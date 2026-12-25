#![cfg(feature = "vulkan")]
//! Live HTTP integration test for NVMe MoE expert streaming:
//! - Auto-building `<model>.moe.qsc` without `<model>.qsc` v1
//! - `x-lunatic-moe-hit-rate` & `x-lunatic-moe-read-mib` headers on `/v1/chat/completions`
//! - Real `SIGTERM` graceful shutdown flushing `<model>.gguf.moe.prof` cleanly.

use std::io::{Read, Write};

#[cfg(target_os = "linux")]
fn vulkan_moe_refuses_q35_dflash_before_build() -> anyhow::Result<()> {
    let Ok(mut gpu) = vk::Gpu::new() else { return Ok(()) };
    if !gpu.is_integrated() { return Ok(()) }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("moe.gguf");
    let mut header = b"GGUF\x03\0\0\0".to_vec();
    header.extend(0u64.to_le_bytes());
    header.extend(1u64.to_le_bytes());
    header.extend(20u64.to_le_bytes());
    header.extend(b"general.architecture");
    header.extend(8u32.to_le_bytes());
    header.extend(9u64.to_le_bytes());
    header.extend(b"qwen35moe");
    std::fs::write(&path, header)?;
    let g = gguf::Gguf::open(&path)?;
    gpu.coopmat.f16_m = 16; // exercise the Wave32 admission branch without dispatching kernels
    let err = serve::plan_vulkan_moe(&g, &gpu, 256, 1, 1, Some(&path), None, true, true, None).err().unwrap();
    assert!(err.to_string().contains("DFlash"), "{err:#}");
    let err = serve::Engine::open_with_draft(&path, Some(&path), 1, 256).err().unwrap();
    assert!(err.to_string().contains("DFlash"), "{err:#}");
    assert!(!sidecar::moe_sidecar_path(&path).exists() && !path.with_extension("qsc").exists());
    Ok(())
}

#[test]
fn live_http_moe_streaming_headers_and_sigterm_profile_persistence() -> anyhow::Result<()> {
    if vk::Gpu::new().map_or(true, |g| g.subgroup.2 < 32 || (!cfg!(target_os = "macos") && !model::qwen35_gpu::Qwen35Gpu::supports_prefill(&g))) {
        eprintln!("skipping MoE HTTP: no GPU with supported prefill and subgroup 32");
        return Ok(());
    }

    let dir = tempfile::tempdir()?;
    let gguf_path = dir.path().join("qwen4-stream-http.gguf");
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
        for s in [
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<|vision_start|>", "<|vision_end|>",
        ] {
            tokens.push(s.to_string());
            ttypes.push(3i32);
        }
        while tokens.len() < 288 {
            tokens.push(format!("<|pad_{}|>", tokens.len()));
            ttypes.push(3i32);
        }

        let (e, hc, lr, vocab) = (128usize, 4usize, 32usize, 288usize);
        let hc_dim = hc * e;
        let (nh, nkv, hd, idx_h, idx_hd, n_exp, top_k, n_ff) =
            (2usize, 1usize, 128usize, 2usize, 64usize, 8usize, 2usize, 128usize);

        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv { ($ex:expr) => {{ $ex; n_kv += 1; }}; }
        kv!(kv_str(&mut kv, "general.architecture", "qwen4exp"));
        kv!(kv_str(&mut kv, "general.name", "Qwen4-MoE-Stream-HTTP"));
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
                (name.to_string(), dims, 30u32, bytes)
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

    #[cfg(target_os = "linux")]
    if vk::Gpu::new()?.is_integrated() {
        vulkan_moe_refuses_q35_dflash_before_build()?;
        // moe_entrypoint_agreement: refuse an impossible step before creating either layout.
        unsafe {
            std::env::set_var("LUNATIC_MOE_STREAM", "auto");
            std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "1");
        }
        let refused = serve::Engine::open_with_cuda_opts(&gguf_path, None, 0, 256, Some(32), false);
        assert!(refused.is_err(), "one slot cannot serve top-2 routing");
        assert!(!sidecar::moe_sidecar_path(&gguf_path).exists());
        assert!(!gguf_path.with_extension("qsc").exists());
        // Default draft discovery must work without a drafter; leave room for width-8 verification.
        unsafe { std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "8"); }
        assert!(serve::Engine::open_with_draft(&gguf_path, None, 3, 256).is_err());
        let default = serve::Engine::open(&gguf_path, 256)?;
        assert!(default.moe_stream_stats().is_some());
        assert!(sidecar::moe_sidecar_path(&gguf_path).exists());
    }
    unsafe {
        std::env::set_var("LUNATIC_MOE_STREAM", "on");
        std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "3");
    }

    let eng = serve::Engine::open_with_cuda_opts(&gguf_path, None, 0, 256, Some(32), false)?;
    assert!(sidecar::moe_sidecar_path(&gguf_path).exists(), "expected auto-built .moe.qsc");
    assert!(!gguf_path.with_extension("qsc").exists(), "must not waste disk building unused .qsc v1");
    eprintln!("HTTP backend: {}", eng.backend_summary());
    assert!(eng.moe_stream_stats().is_some());
    assert!(eng.backend_summary().contains("moe-stream"));
    let shared = std::sync::Arc::new(std::sync::Mutex::new(eng));

    let prof_path = {
        let mut os = gguf_path.as_os_str().to_os_string();
        os.push(".moe.prof");
        std::path::PathBuf::from(os)
    };
    assert!(!prof_path.exists());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async {
        let probe = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?;
        drop(probe);
        let srv_eng = shared.clone();
        let srv_handle = tokio::spawn(async move {
            serve::http::serve_with_opts(srv_eng, addr, None, 0.0).await
        });

        for _ in 0..50 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let raw_resp = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            let body = serde_json::json!({
                "model": "default",
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hello"}]
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let mut s = std::net::TcpStream::connect(addr)?;
            s.write_all(req.as_bytes())?;
            let mut buf = Vec::new();
            s.read_to_end(&mut buf)?;
            Ok(String::from_utf8_lossy(&buf).into_owned())
        })
        .await??;

        let lower = raw_resp.to_ascii_lowercase();
        assert!(lower.contains("200 ok"), "unexpected HTTP status: {raw_resp}");
        assert!(lower.contains("x-lunatic-moe-hit-rate:"), "missing x-lunatic-moe-hit-rate header: {raw_resp}");
        assert!(lower.contains("x-lunatic-moe-read-mib:"), "missing x-lunatic-moe-read-mib header: {raw_resp}");

        // Deliver a real POSIX SIGTERM to this test binary -> `serve_with_opts` must catch it,
        // flush `<model>.gguf.moe.prof`, and exit cleanly with `Ok(())`!
        unsafe {
            libc::kill(std::process::id() as libc::pid_t, libc::SIGTERM);
        }
        let srv_res = tokio::time::timeout(std::time::Duration::from_secs(3), srv_handle).await??;
        assert!(srv_res.is_ok(), "serve_with_opts failed on SIGTERM: {srv_res:?}");
        Ok::<(), anyhow::Error>(())
    })?;

    assert!(prof_path.exists(), "SIGTERM shutdown must flush {}", prof_path.display());

    unsafe {
        std::env::remove_var("LUNATIC_MOE_STREAM");
        std::env::remove_var("LUNATIC_MOE_CACHE_SLOTS");
    }
    Ok(())
}
