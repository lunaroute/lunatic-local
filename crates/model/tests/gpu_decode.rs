#![cfg(feature = "vulkan")]
//! The end-to-end gate: the GPU decode graph must reproduce llama.cpp's
//! greedy tokens from the recorded fixtures — the same gate the CPU
//! reference passed. Run with -- --ignored --nocapture (needs the model,
//! the sidecar, the GPU; builds ~14 GB of GTT).
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
    chosen_logprob: Vec<f32>,
}

#[test]
#[ignore = "needs the 27B model, sidecar and GPU"]
fn gpu_graph_reproduces_llama_fixtures() {
    let model = Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let fixtures: Vec<Fixture> = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/llama_parity.json").unwrap(),
    )
    .unwrap();
    assert!(!fixtures.is_empty());

    let g = Gguf::open(model).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();

    let t0 = std::time::Instant::now();
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, 512).unwrap();
    println!("graph built in {:?} ({} dispatches/token)", t0.elapsed(), graph.steps());

    let mut total_secs = 0f64;
    let mut n_tokens = 0usize;
    for fx in &fixtures {
        graph.reset_state(&gpu).unwrap();
        // teacher-force the prompt; the return after the last prompt token
        // is the first generated token
        let mut next = 0u32;
        for (i, t) in fx.prompt_tokens.iter().enumerate() {
            let (tok, secs) = graph.step(&gpu, &g, *t, i as u32).unwrap();
            next = tok;
            total_secs += secs;
            n_tokens += 1;
        }
        let mut got = Vec::new();
        let mut pos = fx.prompt_tokens.len() as u32;
        for _ in 0..fx.generated.len() {
            got.push(next);
            let (tok, secs) = graph.step(&gpu, &g, next, pos).unwrap();
            next = tok;
            pos += 1;
            total_secs += secs;
            n_tokens += 1;
        }
        let n_match = got
            .iter()
            .zip(&fx.generated)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{}: {}/{} tokens match ({:?} vs {:?})",
            fx.prompt, n_match, fx.generated.len(), got, fx.generated
        );
        assert_eq!(got, fx.generated, "{}: gpu diverged after {n_match}", fx.prompt);
    }
    println!(
        "GPU decode: {} tokens in {:.2}s = {:.2} tok/s",
        n_tokens,
        total_secs,
        n_tokens as f64 / total_secs
    );
}

/// The CPU-lane gate: identical greedy tokens with the row-split active
/// (QWEN_CPU_SHARE). The lane's rows must be arithmetic-exact with the
/// GPU's, and the handshake must not disturb the schedule.
#[test]
#[ignore = "needs the 27B model, sidecar and GPU"]
fn gpu_graph_reproduces_fixtures_with_cpu_lane() {
    // FIXME: Audit that the environment access only happens in single-threaded code.
    unsafe { std::env::set_var("QWEN_CPU_SHARE", "0.315") };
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
    assert!(graph.lane.is_some(), "lane did not spawn (share env?)");

    for fx in &fixtures {
        graph.reset_state(&gpu).unwrap();
        let mut next = 0u32;
        for (i, t) in fx.prompt_tokens.iter().enumerate() {
            let (tok, _) = graph.step(&gpu, &g, *t, i as u32).unwrap();
            next = tok;
        }
        // free-running greedy, identical to the lane-off gate
        let mut got = Vec::new();
        let mut pos = fx.prompt_tokens.len() as u32;
        for _ in 0..fx.generated.len() {
            got.push(next);
            let (tok, _) = graph.step(&gpu, &g, next, pos).unwrap();
            next = tok;
            pos += 1;
        }
        assert_eq!(got, fx.generated, "lane ON: prompt {:?} diverged", fx.prompt);
        println!("lane ON: prompt {:?} ok ({} tokens)", fx.prompt, fx.generated.len());
    }
}
