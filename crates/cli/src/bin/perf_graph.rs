//! Decode-graph benchmark: full token step vs matvecs-only vs small ops,
//! warm GPU. Run: ./target/release/perf_graph [--model PATH]
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let mut model = Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf").to_path_buf();
    if let Some(i) = std::env::args().position(|a| a == "--model") {
        model = Path::new(&std::env::args().nth(i + 1).unwrap()).to_path_buf();
    }
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;

    let t0 = std::time::Instant::now();
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, 512)?;
    println!("graph built in {:?} ({} dispatches/token)", t0.elapsed(), graph.steps());

    let mut tok = 1u32;
    // warm the GPU clocks, then measure
    for _ in 0..6 {
        let _ = graph.step(&gpu, &g, tok, tok);
        tok += 1;
    }
    let n = 8u32;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = graph.step(&gpu, &g, tok, tok);
        tok += 1;
    }
    let full = t.elapsed().as_secs_f64() / n as f64;
    println!("full: {:.1} ms/token = {:.2} tok/s", full * 1e3, 1.0 / full);
    println!("llama.cpp plain decode: 5.88 tok/s");

    // reuse the same graph: flip the flag on a second build? No — the graph
    // owns its pipelines; the flag lives on the struct, so take it by value
    // via a second (cheap, cached-drivers) build... simplest: mutate the
    // original since we are done with full timing.
    let mut mv = graph;
    mv.debug_only_matvecs = true;

    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = mv.step(&gpu, &g, tok, tok);
        tok += 1;
    }
    let mv_ms = t.elapsed().as_secs_f64() / n as f64 * 1e3;
    println!("matvecs only: {mv_ms:.1} ms/token ({} dispatches)", mv.steps());
    println!("small ops: {:.1} ms/token", (full * 1e3) - mv_ms);
    Ok(())
}
