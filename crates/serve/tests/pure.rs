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

    let scfg = model::sample::SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9 };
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
