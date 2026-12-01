use lunatic_local::budget::{report, Hparams};

const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

#[test]
fn budget_matches_the_design_table() {
    if !std::path::Path::new(MODEL).exists() {
        return;
    }
    let g = gguf::Gguf::open(std::path::Path::new(MODEL)).unwrap();
    let hp = Hparams::from_model(&g).unwrap();
    let b = report(&hp, 8192, 1);
    assert!((b.total_gib - 14.52).abs() < 0.05, "total {}", b.total_gib);
    assert!(!b.warn, "default config must fit");
    assert!(report(&hp, 32768, 1).warn, "32k single slot is over the soft limit");
    assert!(report(&hp, 8192, 2).warn, "two 8k slots is over the soft limit");
}

#[test]
fn kv_scales_with_context_and_state_with_slots() {
    let hp = Hparams {
        full_attn: 17,
        ssm_layers: 48,
        kv_heads: 4,
        key_len: 256,
        value_len: 256,
        ssm_inner: 6144,
        ssm_state: 128,
        weights_bytes: 14_341_914_624,
    };
    let a = report(&hp, 4096, 1);
    let b = report(&hp, 8192, 1);
    let c = report(&hp, 8192, 2);
    assert!((b.kv_gib - 2.0 * a.kv_gib).abs() < 1e-6, "KV doubles with context");
    assert!((c.state_gib - 2.0 * a.state_gib).abs() < 1e-6, "state scales per slot");
    assert!((c.kv_gib - 2.0 * b.kv_gib).abs() < 1e-6, "KV scales per slot");
}
