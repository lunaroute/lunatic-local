use anyhow::{ensure, Result};
use lunatic_local::catalog::{glimmer_kv_gib, GLIMMER_SCRATCH_GIB};

pub fn matches(g: &gguf::Gguf) -> bool {
    g.meta.get_str("general.architecture") == Some("muse-glimmer")
}

#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub fn bench(
    g: &gguf::Gguf,
    pp: u64,
    decode: u64,
    trials: u64,
    draft: Option<&std::path::Path>,
    n: usize,
) -> Result<()> {
    use std::time::Instant;
    ensure!(
        pp > 0 && decode > 0 && trials > 0 && pp.saturating_add(decode) <= 1_048_576,
        "expected positive --pp, --n-gen and --iters within model context"
    );
    info(g, pp + decode, 1, draft.filter(|_| n != 0), 1)?;
    let (gpu, mut graph) = model::glimmer::Glimmer::open(g, (pp + decode) as u32, draft, n)?;
    // Warm up the pipelines, but never count a prompt-cache hit as prefill.
    let mut ids: Vec<_> = (0..pp).map(|i| (i % 256) as u32).collect();
    for trial in 0..=trials {
        graph.reset();
        let start = Instant::now();
        let (logits, hit) = graph.eval_logits(&gpu, &ids)?;
        let prefill = start.elapsed().as_secs_f64();
        ensure!(
            hit == 0 && logits.iter().all(|x| x.is_finite()),
            "invalid prefill"
        );
        ids.push(model::sample::argmax(&logits));
        let start = Instant::now();
        let before = graph.draft_stats();
        let mut count = 0;
        let hit = graph.generate(&gpu, &ids, decode as usize, None, &mut |_| {
            count += 1;
            true
        })?;
        let elapsed = start.elapsed().as_secs_f64();
        ensure!(
            hit == pp as usize && count == decode,
            "unexpected decode length"
        );
        ids.pop();
        if trial != 0 {
            if let (Some((r, a, p)), Some((rr, aa, pp))) = (before, graph.draft_stats()) {
                println!(
                    "Speculative: {} rounds, accepted {}/{} proposals",
                    rr - r,
                    aa - a,
                    pp - p
                );
            }
            println!(
                "trial {trial}: pp{pp} {:.2} tok/s, greedy decode {decode} {:.2} tok/s",
                pp as f64 / prefill,
                decode as f64 / elapsed
            );
        }
    }
    Ok(())
}

pub fn info(g: &gguf::Gguf, ctx: u64, slots: u64, draft: Option<&std::path::Path>, tp: u32) -> Result<()> {
    ensure!(
        slots == 1 && (1..=1_048_576).contains(&ctx),
        "Glimmer requires one slot and 1..1048576 context tokens"
    );
    let tp = tp.max(1);
    let cuda_backend = cfg!(all(feature = "cuda", not(feature = "vulkan")));
    let budget = lunatic_local::probe::detect_host().budget_per_gpu_gib(tp);
    let kv = glimmer_kv_gib(ctx as u32, 1) * if tp > 1 { 0.5 } else { 1.0 };
    let weights_full = g.path.metadata()?.len() as f64 / 1_073_741_824.0;
    let weights = if cuda_backend && tp > 1 { weights_full / tp as f64 } else { weights_full };
    let mut total = weights + kv + GLIMMER_SCRATCH_GIB;
    if let Some(path) = draft {
        // Budget for adaptive mode's full 64-token verifier scratch.
        let assistant = (path.metadata()?.len() + (136 << 20)) as f64 / 1_073_741_824.;
        println!("DFlash-2 weights + KV/scratch ~{assistant:.2} GiB");
        total += assistant;
    }
    let label = if cuda_backend { "native CUDA" } else { "native Metal/Vulkan" };
    let budget_label = if cuda_backend { "CUDA" } else { "Metal" };
    println!(
        "Muse Glimmer · {label} · TP={tp} · {ctx} tokens\nweights {weights:.2} GiB/GPU, FP16 KV (39 SWA + 13 global) {kv:.2} GiB/GPU, scratch ~{GLIMMER_SCRATCH_GIB} GiB\nestimated total {total:.2} GiB/GPU / {budget_label} budget {budget:.2} GiB/GPU"
    );
    if total > budget {
        eprintln!("warning: exceeds working set; expect paging or allocation failure");
    }
    Ok(())
}
