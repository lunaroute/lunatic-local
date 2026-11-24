//! MTP steady-state benchmark: 32-token generations from the fixture prompts.
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let model = Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, 512)?;
    println!("llama.cpp: 5.88 plain / 9.56 MTP tok/s");

    // fixture prompt token ids (recorded from llama-server)
    let prompts: Vec<Vec<u32>> = vec![
        vec![760, 6511, 314, 9338, 369],
        vec![727, 73111, 1393, 1590],
        vec![3833, 5346, 799, 16327, 1330, 11, 321, 1330, 5346, 1330, 16327],
    ];
    for (i, prompt) in prompts.iter().enumerate() {
        graph.reset_state(&gpu)?;
        let wall = std::time::Instant::now();
        let (out, accepted, iterations, secs) = graph.mtp_generate(&gpu, &g, prompt, 32)?;
        let total = wall.elapsed().as_secs_f64();
        let rate = out.len() as f64 / secs.max(1e-9);
        println!(
            "prompt {i}: {} tokens, prefill {:.0} ms, gen {:.2}s = {rate:.2} tok/s | full accepts {accepted}/{iterations}",
            out.len(),
            (total - secs) * 1e3,
            secs
        );
    }
    Ok(())
}
