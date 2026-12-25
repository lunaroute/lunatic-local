//! Dory 2.0 tokenizer parity against NVIDIA's llama.cpp build.
//! Fixture: `fixtures/dory2_tokenizer_parity.json`, recorded with `llama-tokenize`
//! (`special` = special parsing on, `plain` = `--no-parse-special`).
use anyhow::Result;
use std::path::PathBuf;

const MARKERS: [&str; 6] =
    ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"];

#[test]
#[ignore = "needs the Dory 2.0 GGUF: set DORY2_GGUF"]
fn dory2_tokenizer_matches_llama_cpp() -> Result<()> {
    let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF must point at the Dory 2.0 GGUF"));
    let g = gguf::Gguf::open(&path)?;
    let t = tokenizer::Tokenizer::from_gguf(&g)?;
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/dory2_tokenizer_parity.json"))?;
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    };
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 281, "fixture shrank: {} cases", cases.len());
    for (i, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let special = ids(&c["special"]);
        let plain = ids(&c["plain"]);
        assert_eq!(t.encode(text)?, special, "case {i}: encode of {text:?}");
        assert_eq!(t.decode(&special)?, text, "case {i}: decode of {text:?}");
        let ordinary = t.encode_ordinary(text)?;
        if MARKERS.iter().any(|m| text.contains(m)) {
            assert!(
                !ordinary.iter().any(|id| (12..=17).contains(id)),
                "case {i}: encode_ordinary of {text:?} produced a protocol id: {ordinary:?}"
            );
        } else {
            assert_eq!(ordinary, plain, "case {i}: encode_ordinary of {text:?}");
        }
    }
    let expected: [(&str, u32); 8] = [
        ("<|im_start|>", 10),
        ("<|im_end|>", 11),
        ("<think>", 12),
        ("</think>", 13),
        ("<tool_call>", 14),
        ("</tool_call>", 15),
        ("<tool_response>", 16),
        ("</tool_response>", 17),
    ];
    for (m, id) in expected {
        assert_eq!(t.tokenize_protocol_segment(m)?, vec![id], "protocol segment {m}");
        assert_eq!(t.special_id(m), Some(id), "special_id {m}");
    }
    assert!(t.is_dory2());
    assert_eq!(t.qwen_tool_call_ids(), Some((14, 15)));
    assert_eq!(t.bos(), None);
    Ok(())
}
