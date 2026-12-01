#![cfg(feature = "vulkan")]
//! The B=3 verify graph must reproduce three sequential plain steps exactly:
//! same KV/SSM evolution, same logits. Teacher-force [t0, t1, t2] from
//! fixture prompts and compare all three greedy choices against the plain
//! graph. Run: cargo test --release -p model --test verify -- --ignored
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt_tokens: Vec<u32>,
}

#[test]
#[ignore = "needs the 27B model, sidecar and GPU"]
fn verify_triple_matches_sequential_steps() {
    let model = Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let fixtures: Vec<Fixture> = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/llama_parity.json").unwrap(),
    )
    .unwrap();
    let g = Gguf::open(model).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, 512).unwrap();

    let mut checked = 0;
    for fx in fixtures.iter().take(3) {
        let toks = &fx.prompt_tokens;
        assert!(toks.len() >= 4, "fixture too short");
        let starts = if toks.len() >= 6 { vec![0usize, 2] } else { vec![0usize] };
        for start in starts {
            // sequential plain reference
            graph.reset_state(&gpu).unwrap();
            let mut seq = [0u32; 3];
            for (i, t) in toks[start..start + 3.min(toks.len() - start)].iter().enumerate() {
                let (a, _) = graph.step(&gpu, &g, *t, (start + i) as u32).unwrap();
                seq[i] = a;
            }
            // verify batch from the same state
            graph.reset_state(&gpu).unwrap();
            let trio: [u32; 3] = [
                toks[start],
                toks[start + 1],
                toks[start + 2.min(toks.len() - 1)],
            ];
            let (batch, _) = graph.verify_step(&gpu, &g, &trio, start as u32).unwrap();
            println!(
                "pos {start}: verify [{}, {}, {}] vs plain [{}, {}, {}]",
                batch[0], batch[1], batch[2], seq[0], seq[1], seq[2],
            );
            assert_eq!(batch[0], seq[0], "token 0 greedy diverges at pos {start}");
            assert_eq!(batch[1], seq[1], "token 1 greedy diverges at pos {start}");
            if trio[2] == toks[start + 2.min(toks.len() - 1)] {
                assert_eq!(batch[2], seq[2], "token 2 greedy diverges at pos {start}");
            }
            checked += 3;
        }
    }
    println!("verify triple parity: {checked} greedy choices identical");
}
