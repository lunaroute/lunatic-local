//! CPU reference parity gate for Inkling 2 Mini (`inkling2_loop`).
//! Run: cargo test --release -p model --test inkling_cpu -- --ignored --nocapture
use gguf::Gguf;
use model::inkling::{forward_token_cpu, InklingConfig, InklingCpuState};
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
}

#[test]
#[ignore = "needs the Inkling-2-Mini GGUF on disk"]
fn inkling_cpu_reproduces_first_fixture_tokens() {
    let g = Gguf::open(Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf")).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_phys, 24);
    assert_eq!(cfg.n_slots(), 48);

    let fixtures: Vec<Fixture> = serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();
    let fx = &fixtures[0]; // "The capital of France is"
    let mut state = InklingCpuState::new(&cfg);
    let mut logits = Vec::new();
    for (pos, &tok) in fx.prompt_tokens.iter().enumerate() {
        logits = forward_token_cpu(&g, &cfg, &mut state, tok, pos).unwrap();
    }
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    let mut got = Vec::new();
    let mut next = argmax(&logits);
    for step in 0..4 {
        got.push(next);
        if step + 1 < 4 {
            logits = forward_token_cpu(&g, &cfg, &mut state, next, fx.prompt_tokens.len() + step).unwrap();
            next = argmax(&logits);
        }
    }
    println!("CPU oracle got={got:?} want={:?}", &fx.generated[..4]);
    assert_eq!(got, fx.generated[..4]);
}
