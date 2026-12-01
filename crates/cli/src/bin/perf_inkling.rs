//! Warm/cool GPU benchmark for Inkling 2 Mini in lunatic local (plain, batched prefill, and DSpark speculative).
//! Run:
//!   ./target/release/perf_inkling [--iters N] [--profile]
//!   ./target/release/perf_inkling --draft models/dspark-Inkling-2-Mini-Q8_0.gguf [--n-draft 3] [--iters 128]
//!   ./target/release/perf_inkling --pp 512 [--batch-m 4]
use gguf::Gguf;
use model::dspark::DsparkConfig;
use model::dspark_gpu::DsparkGpu;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use std::path::Path;
use tokenizer::Tokenizer;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag_u32 = |name: &str, default: u32| -> u32 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let flag_str = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };

    let model = Path::new("models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let n_iters = flag_u32("--iters", 128);
    let n_draft = flag_u32("--n-draft", 3) as usize;
    let draft_path = flag_str("--draft");
    let pp_len = flag_u32("--pp", 0) as usize;
    let batch_m = flag_u32("--batch-m", if draft_path.is_some() { (n_draft + 1) as u32 } else { 4 }) as usize;
    let do_prof = args.iter().any(|a| a == "--profile");

    let g = Gguf::open(model)?;
    let cfg = InklingConfig::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;

    let t0 = std::time::Instant::now();
    let mut graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 2048, batch_m)?;
    if std::env::var_os("INK_FULL_BAR").is_some() {
        graph.elide_barriers = false;
    }

    if let Some(dp) = draft_path {
        let g_dft = Gguf::open(Path::new(&dp))?;
        let dcfg = DsparkConfig::from_gguf(&g_dft)?;
        let mut dspark = DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, 2048, n_draft)?;
        println!(
            "InklingGpu + DsparkGpu built in {:?} (n_draft={n_draft}, batch_m={batch_m}, {:.2} GiB GPU)",
            t0.elapsed(),
            gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        );
        let tok = Tokenizer::from_gguf(&g)?;
        let prompt_str = serve::Engine::render_chat_inkling(
            None,
            &[(
                "user".to_string(),
                "Write a concise Python implementation of binary search and explain its time complexity step by step.".to_string(),
            )],
        );
        let prompt = tok.encode(&prompt_str)?;
        // Short warmup pass (16 tokens) so iGPU governor settles after idle
        graph.reset_state(&gpu)?;
        dspark.reset(&gpu)?;
        let _ = graph.generate_stream_spec(&gpu, &g, &mut dspark, &prompt, 16, &mut |_| true)?;

        // Timed speculative run (128 tokens, exact same prompt as upstream llama.cpp 779b413 baseline!)
        graph.reset_state(&gpu)?;
        dspark.reset(&gpu)?;
        let t_wall = std::time::Instant::now();
        let (out, stats) = graph.generate_stream_spec(&gpu, &g, &mut dspark, &prompt, n_iters as usize, &mut |_| true)?;
        let wall = t_wall.elapsed().as_secs_f64();
        let decode_wall = (wall - stats.prefill_secs).max(1e-6);
        let n_gen = out.len();
        let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
        let mean_len = if stats.rounds > 0 { (stats.accepted + stats.rounds) as f64 / stats.rounds as f64 } else { 1.0 };
        println!(
            "lunatic local DSpark (n_draft={n_draft}, {n_gen} tok, prompt={} tok): \
             decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s",
            prompt.len(),
            n_gen as f64 / decode_wall,
            1000.0 * decode_wall / n_gen as f64,
            n_gen as f64 / wall,
        );
        println!(
            "  accept = {}/{} ({:.1}%, mean {:.2} tok/round, {} rounds) | \
             verify={:.1}ms draft={:.1}ms inject={:.1}ms prefill={:.1}ms",
            stats.accepted,
            stats.drafted,
            acc_pct,
            mean_len,
            stats.rounds,
            stats.verify_secs * 1000.0,
            stats.draft_secs * 1000.0,
            stats.inject_secs * 1000.0,
            stats.prefill_secs * 1000.0,
        );
        println!("upstream llama.cpp 779b413 DSpark baseline: 19.43 tok/s (n=3, 70.5% accept) | plain: 16.27 tok/s");
        if do_prof {
            graph.profile_batch_categories(&gpu, &g, out[0], prompt.len() as u32)?;
        }
        return Ok(());
    }

    println!(
        "InklingGpu built in {:?} ({} dispatches/tok, batch_m={batch_m}, {:.2} GiB GPU, elide_bar={})",
        t0.elapsed(),
        graph.num_steps(),
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        graph.elide_barriers
    );

    if pp_len > 0 {
        let prompt: Vec<u32> = (0..pp_len).map(|i| 371 + (i as u32 % 100)).collect();
        // Warmup 1 chunk
        graph.reset_state(&gpu)?;
        let _ = graph.step_batch(&gpu, &prompt[..batch_m], 0)?;
        graph.reset_state(&gpu)?;
        let t_pp = std::time::Instant::now();
        let mut pos = 0usize;
        while pos + batch_m <= pp_len {
            let _ = graph.step_batch(&gpu, &prompt[pos..pos + batch_m], pos as u32)?;
            graph.commit_conv(&gpu, batch_m)?;
            pos += batch_m;
        }
        while pos < pp_len {
            let _ = graph.step(&gpu, &g, prompt[pos], pos as u32)?;
            pos += 1;
        }
        let secs = t_pp.elapsed().as_secs_f64();
        println!("lunatic local prefill (pp{pp_len}, batch_m={batch_m}): {:.2} tok/s ({:.2} ms/tok, {:.1} ms total)", pp_len as f64 / secs, 1000.0 * secs / pp_len as f64, secs * 1000.0);
        if do_prof {
            graph.profile_batch_categories(&gpu, &g, 371, 64)?;
        }
        return Ok(());
    }

    // Warm clocks + caches (16 steps settles iGPU boost cleanly after idle)
    let mut tok = 371u32;
    for pos in 0..16u32 {
        let (nt, _) = graph.step(&gpu, &g, tok, pos)?;
        tok = nt;
    }

    // Measure steady-state plain decode with per-32-token splits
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
        graph.profile_categories(&gpu, &g, tok, 16 + n_iters)?;
    }
    Ok(())
}
