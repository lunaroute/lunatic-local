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
