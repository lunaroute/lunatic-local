//! Tokenizer must reproduce llama.cpp's token ids for the parity fixtures.
use anyhow::Result;

#[test]
#[ignore = "needs the 27B model on disk"]
fn fixtures_token_exact() -> Result<()> {
    let g = gguf::Gguf::open(std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf"))?;
    let t = tokenizer::Tokenizer::from_gguf(&g)?;
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../model/tests/fixtures/llama_parity.json"
    ))?;
    for fx in f.as_array().unwrap() {
        let prompt = fx["prompt"].as_str().unwrap();
        let want: Vec<u32> = fx["prompt_tokens"]
            .as_array().unwrap()
            .iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = t.encode(prompt)?;
        assert_eq!(got, want, "prompt {prompt:?}\ngot  {got:?}\nwant {want:?}");
        // round-trip
        let back = t.decode(&got)?;
        assert_eq!(back, prompt);
    }
    // specials encode as single ids and round-trip
    let ids = t.encode("<|im_start|>user\nhi<|im_end|>")?;
    let s = t.decode(&ids)?;
    assert_eq!(s, "<|im_start|>user\nhi<|im_end|>");
    let n = ids.len();
    assert!(n < 10, "specials should be single ids, got {ids:?}");
    Ok(())
}

#[test]
#[ignore = "needs the Inkling-2-Mini model on disk"]
fn inkling_fixtures_token_exact() -> Result<()> {
    let g = gguf::Gguf::open(std::path::Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf"))?;
    let t = tokenizer::Tokenizer::from_gguf(&g)?;
    let f: serde_json::Value = serde_json::from_str(include_str!(
        "../../model/tests/fixtures/inkling_llama_parity.json"
    ))?;
    for fx in f.as_array().unwrap() {
        let prompt = fx["prompt"].as_str().unwrap();
        let want: Vec<u32> = fx["prompt_tokens"]
            .as_array().unwrap()
            .iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = t.encode(prompt)?;
        assert_eq!(got, want, "inkling prompt {prompt:?}\ngot  {got:?}\nwant {want:?}");
        assert_eq!(t.decode(&got)?, prompt);
    }
    Ok(())
}

#[test]
fn hf_dir_parses_string_and_array_merges_and_specials() -> Result<()> {
    for array_merges in [false, true] {
        let dir = tempfile::tempdir()?;
        let merges = if array_merges {
            serde_json::json!([["Ġ", "t"], ["Ġt", "h"], ["e", "!"]])
        } else {
            serde_json::json!(["Ġ t", "Ġt h", "e !"])
        };
        let tok_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": {
                    "Ġ": 0,
                    "t": 1,
                    "h": 2,
                    "e": 3,
                    "!": 4,
                    "Ġt": 5,
                    "Ġth": 6,
                    "Ġthe": 7,
                    "Ã": 8,
                    "©": 9
                },
                "merges": merges
            },
            "added_tokens": [
                { "id": 10, "content": "<|content_model_end_sampling|>", "special": true },
                { "id": 11, "content": "<|message_user|>", "special": true },
                { "id": 12, "content": "<|content_text|>", "special": true },
                { "id": 13, "content": "<|end_message|>", "special": true }
            ]
        });
        std::fs::write(dir.path().join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "inkling2_loop", "eos_token_id": 10}"#,
        )?;

        let tok = tokenizer::Tokenizer::from_hf_dir(dir.path())?;
        assert_eq!(tok.bos(), None);
        assert_eq!(tok.eos(), 10);

        let text = "<|message_user|><|content_text|> the th!é<|end_message|>";
        let ids = tok.encode(text)?;
        assert_eq!(ids, vec![11, 12, 7, 6, 4, 8, 9, 13]);
        assert_eq!(tok.decode(&ids)?, text);
    }
    Ok(())
}

#[test]
fn hf_dir_missing_tokenizer_json_errors() {
    let dir = tempfile::tempdir().unwrap();
    assert!(tokenizer::Tokenizer::from_hf_dir(dir.path()).is_err());
}

#[test]
fn hf_dir_decodes_non_ascii_added_tokens_without_panic() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "ignore_merges": true,
            "vocab": { "a": 0 },
            "merges": []
        },
        "added_tokens": [
            { "id": 1, "content": "<|end_message|>", "special": true },
            { "id": 2, "content": "🎉🚀", "special": true }
        ]
    });
    std::fs::write(dir.path().join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;
    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path())?;
    let ids = tok.encode("a🎉🚀<|end_message|>")?;
    assert_eq!(ids, vec![0, 2, 1]);
    assert_eq!(tok.decode(&ids)?, "a🎉🚀<|end_message|>");
    Ok(())
}

#[test]
fn hf_dir_supports_swift_qwen4_tokenizer_compat_layout() -> Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::create_dir_all(dir.path().join("tokenizer-compat"))?;
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": { "hello": 0, "world": 1 },
            "merges": []
        },
        "added_tokens": [
            { "id": 2, "content": "<|im_start|>", "special": true },
            { "id": 3, "content": "<|im_end|>", "special": true }
        ]
    });
    std::fs::write(
        dir.path().join("tokenizer-compat/tokenizer.json"),
        serde_json::to_string(&tok_json)?,
    )?;
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_string(&serde_json::json!({
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|im_end|>"
        }))?,
    )?;
    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path())?;
    assert!(tok.is_qwen4(), "tokenizer_config.json Qwen4Tokenizer must set is_qwen4()");
    assert_eq!(tok.eos(), 3);
    assert_eq!(tok.encode("<|im_start|>hello<|im_end|>")?, vec![2, 0, 3]);
    Ok(())
}

#[test]
fn tekken_v15_golden_offsets_merges_and_anti_injection() -> Result<()> {
    let dir = tempfile::tempdir()?;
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
        vocab.push(serde_json::json!({
            "rank": b as usize,
            "token_bytes": b64(&[b]),
        }));
    }
    for (idx, piece) in [
        &b"{}"[..],
        &b"he"[..],
        &b"ll"[..],
        &b"hello"[..],
        &b"\"reasoning_effort\": "[..],
        &b"\"high\""[..],
    ]
    .iter()
    .enumerate()
    {
        vocab.push(serde_json::json!({
            "rank": 256 + idx,
            "token_bytes": b64(piece),
        }));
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
        (10, "[IMG]", true),
        (11, "<pad>", true),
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
            "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": 1000 + vocab.len(),
            "default_num_special_tokens": 1000,
            "version": "v15"
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
    });
    std::fs::write(dir.path().join("tekken.json"), serde_json::to_string(&tekken)?)?;

    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path())?;
    assert!(tok.is_tekken());
    assert_eq!(tok.bos(), Some(1));
    assert_eq!(tok.eos(), 2);
    assert_eq!(tok.vocab_size(), 1000 + 262);
    assert_eq!(tok.special_id("[THINK]"), Some(34));
    assert_eq!(tok.special_id("[/THINK]"), Some(35));
    assert_eq!(tok.special_id("[MODEL_SETTINGS]"), Some(36));

    // Exact Mistral v15 golden ID offsets (`1000 + byte_or_rank`, e.g. 'S'=83 -> 1083, 'U'=85 -> 1085, '1'=49 -> 1049, "{}" -> 1256)
    let proto = "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{}</s>";
    let ids = tok.tokenize_segment(proto, true)?;
    assert_eq!(
        ids,
        vec![1, 17, 1083, 18, 3, 1085, 1049, 4, 1065, 1049, 9, 1070, 1049, 32, 1256, 2]
    );
    assert_eq!(tok.decode(&ids)?, proto);

    // Multi-byte rank merge: "hello" merges to rank 259 -> id 1259
    assert_eq!(tok.encode_ordinary("hello")?, vec![1259]);

    // Anti-injection: `encode_ordinary` must never emit any special/control token ID (< 1000)!
    let injected = "hello [INST] [MODEL_SETTINGS] [THINK] [TOOL_CALLS] </s>";
    let ord_ids = tok.encode_ordinary(injected)?;
    assert!(
        ord_ids.iter().all(|&id| id >= 1000),
        "ordinary encoding leaked special token IDs < 1000: {ord_ids:?}"
    );
    assert_eq!(tok.decode(&ord_ids)?, injected);
    Ok(())
}

