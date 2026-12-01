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
