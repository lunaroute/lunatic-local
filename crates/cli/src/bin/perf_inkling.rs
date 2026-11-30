//! Warm-GPU benchmark & per-category breakdown for Inkling 2 Mini in lunatic local.
//! Run: ./target/release/perf_inkling [--iters N] [--profile]
use gguf::Gguf;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let model = Path::new("models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let n_iters: u32 = std::env::args()
        .position(|a| a == "--iters")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let do_prof = std::env::args().any(|a| a == "--profile");

    let g = Gguf::open(model)?;
    let cfg = InklingConfig::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;

    let t0 = std::time::Instant::now();
    let mut graph = InklingGpu::new(&g, &cfg, &sc, &gpu, 2048)?;
    if std::env::var_os("INK_FULL_BAR").is_some() {
        graph.elide_barriers = false;
    }
    println!(
        "InklingGpu built in {:?} ({} dispatches/tok, {:.2} GiB GPU, elide_bar={})",
        t0.elapsed(),
        graph.num_steps(),
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        graph.elide_barriers
    );

    // Warm clocks + caches (16 steps settles iGPU boost cleanly after idle)
    let mut tok = 371u32;
    for pos in 0..16u32 {
        let (nt, _) = graph.step(&gpu, &g, tok, pos)?;
        tok = nt;
    }

    // Measure steady-state decode with per-32-token splits to see PL1 thermal behavior
    let t_wall = std::time::Instant::now();
    let mut gpu_secs = 0.0f64;
    let mut blk_secs = 0.0f64;
    for i in 0..n_iters {
        let (nt, s) = graph.step(&gpu, &g, tok, 16 + i)?;
        tok = nt;
        gpu_secs += s;
        blk_secs += s;
        if (i + 1) % 32 == 0 {
            println!("  tok {:3}..{:3}: {:.2} ms/tok ({:.2} tok/s)", i + 1 - 32, i + 1, 1000.0 * blk_secs / 32.0, 32.0 / blk_secs);
            blk_secs = 0.0;
        }
    }
    let wall = t_wall.elapsed().as_secs_f64();
    println!(
        "lunatic local decode ({n_iters} tok): wall = {:.2} ms/tok ({:.2} tok/s) | gpu = {:.2} ms/tok ({:.2} tok/s)",
        1000.0 * wall / n_iters as f64,
        n_iters as f64 / wall,
        1000.0 * gpu_secs / n_iters as f64,
        n_iters as f64 / gpu_secs,
    );
    println!("upstream llama.cpp 779b413 baseline: 61.50 ms/tok (16.27 tok/s) | Arc B390 ceiling: 36.9 ms/tok (27.1 tok/s)");

    if do_prof {
        graph.profile_categories(&gpu, &g, tok, 8 + n_iters)?;
    }
    Ok(())
}
