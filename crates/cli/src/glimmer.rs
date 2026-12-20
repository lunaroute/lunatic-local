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
    info(g, pp + decode, 1, draft.filter(|_| n != 0))?;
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

pub fn info(g: &gguf::Gguf, ctx: u64, slots: u64, draft: Option<&std::path::Path>) -> Result<()> {
    ensure!(
        slots == 1 && (1..=1_048_576).contains(&ctx),
        "Glimmer requires one slot and 1..1048576 context tokens"
    );
    let budget = lunatic_local::probe::detect_host().budget_per_gpu_gib(1);
    let q8 = std::env::var("LUNATIC_GLIMMER_KV_Q8")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let kv = glimmer_kv_gib(ctx as u32, 1) * if q8 { 272.0 / 512.0 } else { 1.0 };
    let kv_kind = if q8 { "Q8_0" } else { "FP16" };
    let weights = g.path.metadata()?.len() as f64 / 1_073_741_824.0;
    let mut total = weights + kv + GLIMMER_SCRATCH_GIB;
    if let Some(path) = draft {
        // Budget for adaptive mode's full 64-token verifier scratch.
        let assistant = (path.metadata()?.len() + (136 << 20)) as f64 / 1_073_741_824.;
        println!("DFlash-2 weights + KV/scratch ~{assistant:.2} GiB");
        total += assistant;
    }
    println!("Muse Glimmer · native Metal · {ctx} tokens\nweights {weights:.2} GiB, {kv_kind} KV (39 SWA + 13 global) {kv:.2} GiB, scratch ~{GLIMMER_SCRATCH_GIB} GiB\nestimated total {total:.2} GiB / Metal budget {budget:.2} GiB");
    if total > budget {
        eprintln!("warning: exceeds working set; expect paging or allocation failure");
    }
    Ok(())
}
