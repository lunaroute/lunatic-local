//! End-to-end GPU decode parity gate for Inkling 2 Mini (`inkling2_loop`).
//! Run: cargo test --release -p model --test inkling_gpu -- --ignored --nocapture
use gguf::Gguf;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
}

#[test]
#[ignore = "needs Inkling-2-Mini GGUF, sidecar, and Arc B390 GPU"]
fn inkling_gpu_reproduces_llama_fixtures() {
    let model = Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let g = Gguf::open(model).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();
    let t0 = std::time::Instant::now();
    let mut graph = InklingGpu::new(&g, &cfg, &sc, &gpu, 2048).unwrap();
    if std::env::var_os("INK_FULL_BAR").is_some() {
        graph.elide_barriers = false;
    }
    println!(
        "InklingGpu built in {:?} ({} dispatches/token, {:.2} GiB GPU alloc, elide_bar={})",
        t0.elapsed(),
        graph.num_steps(),
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        graph.elide_barriers
    );

    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();
    let mut total_secs = 0.0f64;
    let mut n_toks = 0usize;
    for fx in &fixtures {
        graph.reset_state(&gpu).unwrap();
        let mut next = 0u32;
        for (i, &t) in fx.prompt_tokens.iter().enumerate() {
            let (tok, secs) = graph.step(&gpu, &g, t, i as u32).unwrap();
            next = tok;
            total_secs += secs;
            n_toks += 1;
        }
        let mut got = Vec::new();
        let mut pos = fx.prompt_tokens.len() as u32;
        for _ in 0..fx.generated.len() {
            got.push(next);
            let (tok, secs) = graph.step(&gpu, &g, next, pos).unwrap();
            next = tok;
            pos += 1;
            total_secs += secs;
            n_toks += 1;
        }
        let n_match = got.iter().zip(&fx.generated).take_while(|(a, b)| a == b).count();
        println!(
            "{}: {}/{} tokens match ({:?} vs {:?})",
            fx.prompt, n_match, fx.generated.len(), got, fx.generated
        );
        assert_eq!(got, fx.generated, "{}: gpu diverged after {n_match}", fx.prompt);
    }
    println!(
        "ALL 3 FIXTURES EXACT MATCH! avg {:.2} ms/tok = {:.2} tok/s ({n_toks} steps)",
        1000.0 * total_secs / n_toks as f64,
        n_toks as f64 / total_secs
    );
}
