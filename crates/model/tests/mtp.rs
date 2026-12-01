#![cfg(feature = "vulkan")]
//! MTP speculative decoding gate: the greedy sequence must be IDENTICAL to
//! plain decode (speculative decoding is exact by construction — any
//! divergence is a bug). Also prints accept rate and tok/s.
//! Run: cargo test --release -p model --test mtp -- --ignored --nocapture
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
}

#[test]
#[ignore = "needs the 27B model, sidecar and GPU"]
fn mtp_matches_plain_decode() {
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

    for fx in fixtures.iter().take(3) {
        let n_gen = fx.generated.len();
        graph.reset_state(&gpu).unwrap();
        let t0 = std::time::Instant::now();
        let (out, accepted, iterations, secs) = graph
            .mtp_generate(&gpu, &g, &fx.prompt_tokens, n_gen)
            .unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let rate = out.len() as f64 / secs.max(1e-9);
        let acc = accepted as f64 / iterations.max(1) as f64;
        println!(
            "prompt={:?}: {} tokens in {:.2}s = {:.2} tok/s | accept {}/{} ({:.0}%)",
            fx.prompt,
            out.len(),
            secs,
            rate,
            accepted,
            iterations,
            acc
        );
        assert_eq!(
            &out[..n_gen],
            &fx.generated[..],
            "{:?}: MTP diverged from plain decode",
            fx.prompt
        );
    }
}

