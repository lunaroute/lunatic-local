use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

fn sidecar_path(model: &Path) -> PathBuf {
    model.with_extension("qsc")
}

/// Open the cache, building it first when missing or stale.
fn open_or_build(model: &Path, align: u64) -> Result<sidecar::Sidecar> {
    let g = gguf::Gguf::open(model)?;
    let sc = sidecar_path(model);
    let stale = match sidecar::Sidecar::open(&sc) {
        Ok(s) => s.needs_rebuild(&g),
        Err(_) => true,
    };
    if stale {
        println!("building sidecar {} (one pass over the weights)...", sc.display());
        let sr = std::fs::metadata(model)?.len() as f64 / 1e9;
        let h = sidecar::build(&g, &sc, align)?;
        println!(
            "built: {} tensors, {:.2} GB source, align {}",
            h.tensors.len(),
            sr,
            h.align
        );
    }
    sidecar::Sidecar::open(&sc)
}

fn usage() -> ! {
    eprintln!(
        "usage:
  qwen sidecar build <model.gguf> [--align N]
  qwen info <model.gguf> [--ctx N] [--slots N]
  qwen bench <model.gguf> [--iters N]"
    );
    std::process::exit(2)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, default: u64| -> u64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();

    match positional.first().map(|s| s.as_str()) {
        Some("sidecar") => {
            let model = positional.get(2).context("model path required")?;
            let align = flag("--align", 4096);
            let sc = open_or_build(Path::new(model.as_str()), align)?;
            println!(
                "ok: {} tensors, codes+params, align {}",
                sc.header().tensors.len(),
                sc.header().align
            );
        }
        Some("info") => {
            let model = Path::new(positional.get(1).context("model path required")?.as_str());
            let g = gguf::Gguf::open(model)?;
            let hp = qwen_cli::budget::Hparams::from_model(&g)?;
            let ctx = flag("--ctx", 8192) as u32;
            let slots = flag("--slots", 1) as u32;
            println!(
                "{}: {} blocks ({} full-attention, {} linear), hidden {}",
                model.display(),
                g.tensors
                    .iter()
                    .filter(|t| t.name.starts_with("blk."))
                    .filter_map(|t| t.name.split('.').nth(1))
                    .filter_map(|s| s.parse::<u32>().ok())
                    .max()
                    .map(|m| m + 1)
                    .unwrap_or(0),
                hp.full_attn,
                hp.ssm_layers,
                g.meta.get_u32("qwen35.embedding_length").unwrap_or(0)
            );
            let b = qwen_cli::budget::report(&hp, ctx, slots);
            println!(
                "\n  ctx {} x {} slot(s)\n  weights {:6.2} GiB\n  kv      {:6.2} GiB\n  state   {:6.2} GiB\n  fixed   {:6.2} GiB\n  ------------------\n  total   {:6.2} GiB   (soft limit {:.2} GiB)",
                ctx, slots, b.weights_gib, b.kv_gib, b.state_gib, b.fixed_gib, b.total_gib, b.limit_gib
            );
            if b.warn {
                println!("  warning: over the soft limit; this may still load, but it may not");
            }
        }
        Some("bench") => {
            let model = Path::new(positional.get(1).context("model path required")?.as_str());
            let g = gguf::Gguf::open(model)?;
            let sc = open_or_build(model, flag("--align", 4096))?;
            let gpu = vk::Gpu::new()?;
            let iters = flag("--iters", 2) as u32;
            let mut total_bytes = 0u64;
            let mut total_secs = 0f64;
            let mut skipped: Vec<String> = Vec::new();
            for e in sc.tensors() {
                let k = (e.n_blocks * e.canonical.block_elems()) as usize;
                let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.011).sin() * 1.5).collect();
                let r = match kernels::Resident::upload(&gpu, &sc, &e.name) {
                    Ok(r) => r,
                    Err(_) => {
                        if !skipped.contains(&e.canonical.name().to_string()) {
                            skipped.push(e.canonical.name().to_string());
                        }
                        continue;
                    }
                };
                let xb = r.act(&gpu, &x)?;
                r.run(&gpu, &xb, 1)?;                       // warm
                let secs = r.run(&gpu, &xb, iters)?;
                total_bytes += r.bytes;
                total_secs += secs;
            }
            let gbs = total_bytes as f64 / total_secs / 1e9;
            let tok_s = 1.0 / total_secs;
            println!(
                "\nGEMV sweep: {:.2} GB of weights in {:.1} ms  ->  {:.1} GB/s, {:.2} tok/s of pure matvec",
                total_bytes as f64 / 1e9, total_secs * 1e3, gbs, tok_s
            );
            println!("llama.cpp reference: 5.88 tok/s (82 GB/s) plain, 9.56 with MTP");
            if !skipped.is_empty() {
                println!("no kernel yet for: {}", skipped.join(", "));
            }
        }
        _ => usage(),
    }
    Ok(())
}
