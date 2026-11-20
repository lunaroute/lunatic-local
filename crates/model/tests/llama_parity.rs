//! The accuracy gate: the CPU reference must reproduce llama.cpp's greedy
//! tokens exactly on recorded fixtures. #[ignore]d: needs the 27B model.
use gguf::Gguf;
use model::forward::{cpu_step, greedy, DecodeState};
use model::Config;
use std::path::Path;

const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";
const FIXTURES: &str = "tests/fixtures/llama_parity.json";

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
    chosen_logprob: Vec<f32>,
}

#[test]
#[ignore = "needs the 27B model; slow (minutes) on CPU"]
fn greedy_tokens_match_llama_cpp() {
    let fixtures: Vec<Fixture> =
        serde_json::from_str(&std::fs::read_to_string(FIXTURES).unwrap()).unwrap();
    assert!(!fixtures.is_empty(), "fixtures file is empty");

    let g = Gguf::open(Path::new(MODEL)).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();

    for fx in &fixtures {
        let mut st = DecodeState::new(&cfg, 512);
        let mut logits = Vec::new();
        // teacher-force the prompt, then generate greedily
        let n_gen = fx.generated.len();
        let all: Vec<u32> = fx
            .prompt_tokens
            .iter()
            .copied()
            .chain(fx.generated.iter().copied())
            .take(fx.prompt_tokens.len() + n_gen)
            .collect();
        let mut got = Vec::new();
        for (i, tok) in all.iter().enumerate() {
            logits = cpu_step(&g, &cfg, &mut st, *tok).unwrap();
            if i + 1 >= fx.prompt_tokens.len() && got.len() < n_gen {
                got.push(greedy(&logits));
            }
        }
        let n_match = got
            .iter()
            .zip(&fx.generated)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{}: {}/{} greedy tokens match ({:?} vs {:?})",
            fx.prompt, n_match, n_gen, got, fx.generated
        );
        assert_eq!(
            got, fx.generated,
            "{}: diverged after {n_match} tokens",
            fx.prompt
        );
    }
}
