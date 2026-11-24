//! B=2 verify sweep benchmark: tokens per second at 2x batch.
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
    println!("graph built ({} plain dispatches)", graph.steps());
    let mut pos = 0u32;
    let warm = 6;
    for _ in 0..warm {
        let _ = graph.verify_step(&gpu, &g, &[1, 2, 3], pos)?;
        pos += 3;
    }
    let n = 8;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = graph.verify_step(&gpu, &g, &[1, 2, 3], pos)?;
        pos += 3;
    }
    let per = t.elapsed().as_secs_f64() / n as f64;
    println!("verify B=3: {:.1} ms/sweep = {:.2} tok/s at 3 tokens/sweep", per * 1e3, 2.0 / per);
    // plain for reference
    let mut pos2 = 0u32;
    for _ in 0..warm {
        let _ = graph.step(&gpu, &g, 1, pos2)?;
        pos2 += 1;
    }
    let t = std::time::Instant::now();
    for _ in 0..2 * n {
        let _ = graph.step(&gpu, &g, 1, pos2)?;
        pos2 += 1;
    }
    let per1 = t.elapsed().as_secs_f64() / (2 * n) as f64;
    println!("plain:      {:.1} ms/token = {:.2} tok/s", per1 * 1e3, 1.0 / per1);
    Ok(())
}
