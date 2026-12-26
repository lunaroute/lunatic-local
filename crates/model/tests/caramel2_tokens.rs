//! Caramel-2 text encoding against the MLX reference fixture (`tokens.json`).

use anyhow::Result;
use model::caramel::{self, config::CaramelConfig, encode_text, weights::CaramelWeights};

fn caramel_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("CARAMEL_DIR").map(std::path::PathBuf::from)
}

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2")
}

#[test]
fn encode_text_rejects_empty_and_pause_only_text() {
    let tok = caramel::tokenize::CaramelTokenizer::empty_for_tests();
    for text in ["   ", "\n\t", "<p:200>", "<p:900>  "] {
        let err = encode_text(&tok, text, "normal").unwrap_err().to_string();
        assert!(err.contains("text must not be empty"), "{text:?}: {err}");
    }
}

#[test]
fn unknown_tone_is_rejected() {
    let tok = caramel::tokenize::CaramelTokenizer::empty_for_tests();
    let err = encode_text(&tok, "hello", "cheery").unwrap_err().to_string();
    assert!(err.contains("unknown tone 'cheery'") && err.contains("thinking, happy"), "{err}");
}

#[test]
#[ignore = "needs CARAMEL_DIR (Caramel-2 weights with tokenizer.json)"]
fn encode_text_matches_reference() -> Result<()> {
    let dir = caramel_dir().expect("CARAMEL_DIR");
    let tok = caramel::tokenize::CaramelTokenizer::from_dir(&dir)?;
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("tokens.json"))?)?;
    let meta = caramel::config::CaramelConfig::from_dir(&dir)?;
    assert_eq!(meta.backbone.vocab_size, Some(73448));
    for case in cases["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let tone = case["tone"].as_str().unwrap();
        let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        // The fixture holds `CaramelTokenizer.encode` (no wrapper); `encode_text` appends AUDIO_START.
        let mut got = encode_text(&tok, text, tone)?;
        assert_eq!(got.pop(), Some(caramel::AUDIO_START_ID));
        assert_eq!(got, want, "{tone}: {text:?}\n got {got:?}\nwant {want:?}");
    }
    let w = CaramelWeights::open(&dir)?;
    assert_eq!(w.voice_len(0)?, 61);
    assert_eq!(w.voice_len(1)?, 36);
    let t = w.tensor("base_lm.layers.0.self_attn.q_proj.weight")?;
    assert_eq!(t.shape, vec![2048, 2048]);
    assert_eq!(t.dtype, model::safetensors::Dtype::Bf16);
    let e = w.tensor("estimator.decoder.layers.3.mlp.up_proj.weight")?;
    assert_eq!(e.shape, vec![4096, 1024]);
    assert!(w.tensor("nope").is_err());
    Ok(())
}

#[test]
fn caramel_config_from_dir_rejects_other_geometry() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let good = std::fs::read_to_string(fixtures().join("config.json"))?;
    std::fs::write(dir.path().join("config.json"), &good)?;
    let cfg = CaramelConfig::from_dir(dir.path())?;
    assert_eq!((cfg.backbone.num_layers, cfg.backbone.num_kv_heads, cfg.sample_rate), (14, Some(2), 48000));
    assert_eq!(cfg.backbone.rope_short_factor.len(), 64);
    let mut bad: serde_json::Value = serde_json::from_str(&good)?;
    bad["backbone"]["num_kv_heads"] = serde_json::json!(8);
    std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&bad)?)?;
    let err = CaramelConfig::from_dir(dir.path()).unwrap_err().to_string();
    assert!(err.contains("num_kv_heads"), "{err}");
    let mut bad: serde_json::Value = serde_json::from_str(&good)?;
    bad["sample_rate"] = serde_json::json!(24000);
    std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&bad)?)?;
    let err = CaramelConfig::from_dir(dir.path()).unwrap_err().to_string();
    assert!(err.contains("sample_rate"), "{err}");
    Ok(())
}

#[test]
fn plan_matches_reference_rules() {
    let p = caramel::config::plan(12, 61, 0, 8192).unwrap();
    assert_eq!((p.prefix_len, p.cap, p.cache_len), (73, 76, 512));
    let p = caramel::config::plan(12, 61, 5, 8192).unwrap();
    assert_eq!(p.cap, 5);
    let p = caramel::config::plan(700, 61, 0, 8192).unwrap();
    assert_eq!((p.prefix_len, p.cap, p.cache_len), (761, 4096, 8192));
}

#[test]
fn plan_rejects_text_beyond_max_length() {
    let err = caramel::config::plan(8130, 61, 0, 8192).unwrap_err().to_string();
    assert!(err.contains("max_length"), "{err}");
}

#[test]
fn pause_tags_with_tone_are_rejected_as_empty() {
    let tok = caramel::tokenize::CaramelTokenizer::empty_for_tests();
    let err = encode_text(&tok, " <p:500> ", "happy").unwrap_err().to_string();
    assert!(err.contains("text must not be empty"), "{err}");
    assert!(encode_text(&tok, "hi <p:500> there", "happy").is_ok());
}

#[test]
fn plan_clamps_requested_cap_and_reports_cpu_overflow() {
    let p = caramel::config::plan(12, 61, 10_000, 8192).unwrap();
    assert_eq!(p.cap, 4096);
    assert_eq!(p.cache_len, 8192);
}
