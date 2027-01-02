use anyhow::{ensure, Result};
use lunatic_local::catalog::{glimmer_kv_gib, BackendKind, GLIMMER_SCRATCH_GIB};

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
        (1..=1_048_576).contains(&ctx),
        "Glimmer requires 1..1048576 context tokens"
    );
    let host = lunatic_local::probe::detect_host();
    let primary = host.primary_gpus();
    let backend = primary.first().map(|gpu| gpu.backend).unwrap_or_else(|| {
        if cfg!(target_os = "macos") { BackendKind::Metal }
        else if cfg!(feature = "cuda") { BackendKind::Cuda }
        else { BackendKind::Vulkan }
    });
    let cuda = backend == BackendKind::Cuda;
    let metal = backend == BackendKind::Metal;
    ensure!(tp == 1 || (cuda && matches!(tp, 2 | 4)), "Glimmer supports TP=1 or CUDA Q4_K TP=2|4");
    ensure!(
        slots == 1
            || (metal && tp == 1 && (1..=4).contains(&slots))
            || (cuda && tp == 1 && (1..=64).contains(&slots)),
        "Glimmer requires --slots 1 (or --slots 1..=4 on macOS Metal / --slots 1..=64 on CUDA TP=1)"
    );
    let q4k = cuda && slots == 1 && lunatic_local::budget::glimmer_cuda_q4k(g, tp)?;
    let flag = |key| std::env::var(key).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let force_q8 = flag("LUNATIC_GLIMMER_KV_Q8");
    ensure!(!q4k || !force_q8, "CUDA Glimmer Q4_K requires FP16 KV; remove --kv-q8");
    let budget = host.budget_per_gpu_gib(tp);
    let weights = g.path.metadata()?.len() as f64 / 1_073_741_824.0 / f64::from(tp);
    let fp16_kv = if metal && slots > 1 {
        let swa_ring = ctx.min(2048 + 1024) as f64;
        let env_raw = std::env::var("LUNATIC_GLIMMER_SLOT_CTX").ok();
        let override_ctx = match env_raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => {
                let parsed: u32 = s.parse().map_err(|_| {
                    anyhow::anyhow!(
                        "invalid Muse Glimmer Metal --slot-ctx / LUNATIC_GLIMMER_SLOT_CTX value '{s}' (expected positive integer)"
                    )
                })?;
                ensure!(
                    parsed > 0,
                    "Muse Glimmer Metal --slot-ctx / LUNATIC_GLIMMER_SLOT_CTX must be > 0 (got 0)"
                );
                Some(parsed)
            }
            None => None,
        };
        #[cfg(all(feature = "vulkan", target_os = "macos"))]
        let extra_ctx = {
            let draft_bytes = draft
                .and_then(|p| p.metadata().ok().map(|m| m.len() + (136 << 20)))
                .unwrap_or(0);
            let model_bytes = g.path.metadata()?.len();
            let budget_bytes = (budget * 1_073_741_824.0) as u64;
            let swa_ring_u32 = (ctx as u32).min(2048 + 1024);
            let paged = (ctx as u32).is_multiple_of(32) && swa_ring_u32.is_multiple_of(32);
            model::glimmer::choose_batch_ctx_for_budget(
                budget_bytes,
                model_bytes,
                ctx as u32,
                1024,
                draft_bytes,
                force_q8,
                paged,
                false,
                slots as usize,
                override_ctx,
            )
            .unwrap_or_else(|_| override_ctx.map_or(ctx as u32, |r| r.min(ctx as u32))) as f64
        };
        #[cfg(not(all(feature = "vulkan", target_os = "macos")))]
        let extra_ctx = override_ctx.map_or(ctx, |r| u64::from(r).min(ctx)) as f64;
        let swa = 39.0 * swa_ring * (slots as f64) * 1024.0;
        let glob = 13.0 * (ctx as f64 + extra_ctx * (slots - 1) as f64) * 1024.0;
        (swa + glob) / 1_073_741_824.0
    } else {
        glimmer_kv_gib(ctx as u32, slots as u32) / f64::from(tp.min(2))
    };
    let force_f16 = flag("LUNATIC_GLIMMER_KV_F16");
    let q8 = match backend {
        BackendKind::Metal | BackendKind::Cpu => force_q8,
        BackendKind::Vulkan => !force_f16,
        BackendKind::Cuda => {
            let single_fp16 = glimmer_kv_gib(ctx as u32, 1) / f64::from(tp.min(2));
            let roomy = primary.first().is_some_and(|gpu| gpu.vram_total_gib >= 40.0)
                && budget >= weights + single_fp16 + 6.0;
            !q4k && (force_q8 || !(force_f16 || roomy))
        }
    };
    let (kv, kv_kind) = if q8 && cuda {
        // Blackwell always retains FP16 SWA; only the 13 global layers use Q8_0.
        let single_swa = 39.0 * (ctx.min(2048 + 64) as f64) * 1024.0 / 1_073_741_824.0;
        let multi_swa = if slots > 1 {
            39.0 * 2560.0 * (slots as f64) * 1024.0 / 1_073_741_824.0
        } else {
            0.0
        };
        let swa_only = single_swa + multi_swa;
        let global_fp16 = (fp16_kv - swa_only).max(0.0);
        (swa_only + global_fp16 * (272.0 / 512.0), "FP16 SWA + Q8_0 global")
    } else if q8 {
        (fp16_kv * (272.0 / 512.0), "Q8_0")
    } else {
        (fp16_kv, "FP16")
    };
    let mut total = weights + kv + GLIMMER_SCRATCH_GIB;
    if let Some(path) = draft {
        let draft_kv_extra = if slots > 1 {
            if metal {
                (slots as usize - 1) * 5 * (ctx.min(2048 + 1024) as usize) * 4096
            } else {
                ((slots as usize).min(64) * 9 * (5 << 20)).min(6 << 30)
            }
        } else {
            0
        };
        // Budget for adaptive mode's full 64-token verifier scratch (+ multi-slot draft KV when slots > 1).
        let assistant = (path.metadata()?.len() + (136 << 20) + draft_kv_extra as u64) as f64 / 1_073_741_824.;
        println!("DFlash-2 weights + KV/scratch ~{assistant:.2} GiB");
        total += assistant;
    }
    let label = if q4k { "CUDA Q4_K" } else { backend.label() };
    let slots_note = if slots > 1 {
        if metal {
            format!(" · {slots} slots")
        } else {
            format!(" · {slots} slots (paged Global KV)")
        }
    } else {
        String::new()
    };
    println!(
        "Muse Glimmer · native {label} · TP={tp}{slots_note} · {ctx} tokens\nweights {weights:.2} GiB/GPU, {kv_kind} KV (39 SWA + 13 global) {kv:.2} GiB/GPU, scratch ~{GLIMMER_SCRATCH_GIB} GiB\nestimated total {total:.2} GiB/GPU / {label} budget {budget:.2} GiB/GPU"
    );
    if let Some(mp) = serve::discover_mmproj(&g.path) {
        if cuda {
            println!(
                "vision  {} (lazy on Rank 0: 0 MiB idle, +1.97 GiB W8A8 default / +3.78 GiB F16 on first image)",
                mp.display()
            );
        } else if metal {
            println!(
                "vision  {} (lazy: 0 MiB idle, +~1.6 GiB Q8_0 ViT + ~1.45 GiB scratch on first image)",
                mp.display()
            );
        } else {
            println!("vision  {} (~1.6 GiB Q8_0 ViT resident from startup)", mp.display());
        }
    }
    if total > budget {
        eprintln!("warning: exceeds working set; expect paging or allocation failure");
    }
    Ok(())
}
