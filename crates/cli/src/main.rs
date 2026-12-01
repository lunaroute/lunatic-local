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
  lunatic-local sidecar build <model.gguf> [--align N]
  lunatic-local info <model.gguf> [--ctx N] [--slots N]
  lunatic-local bench <model.gguf> [--iters N]
  lunatic-local serve <model.gguf> [--draft <dspark.gguf>] [--n-draft N] [--port N] [--ctx N]"
    );
    std::process::exit(2)
}

fn tokio_main(port: u64, engine: std::sync::Arc<std::sync::Mutex<serve::Engine>>) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(serve::http::serve(engine, port as u16))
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
    let flag_str = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let mut positional: Vec<&String> = Vec::new();
    let mut skip_next = false;
    for a in &args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a.starts_with("--") {
            skip_next = true;
            continue;
        }
        positional.push(a);
    }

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
            let hp = lunatic_local::budget::Hparams::from_model(&g)?;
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
            let b = lunatic_local::budget::report(&hp, ctx, slots);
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
            let iters = flag("--iters", 3) as u32;

            // Chunked so the whole model never sits in GTT at once (the desktop
            // shares the 15.4 GB limit). Within a chunk, dispatches compose.
            let chunk_gib: u64 = flag("--chunk-gib", 8);
            let mut skipped: Vec<String> = Vec::new();
            let mut total_bytes = 0u64;
            let mut total_composed = 0f64;
            let mut per_fmt: std::collections::BTreeMap<String, (u64, f64)> = Default::default();

            // plain decode dispatches every matmul weight once per token. The
            // embedding matrix is a one-row lookup, and the nextn head belongs
            // to MTP, so neither belongs in the per-token sweep.
            let names: Vec<String> = sc
                .tensors()
                .iter()
                .map(|e| e.name.clone())
                .filter(|n| n != "token_embd.weight" && !n.contains("nextn"))
                .collect();
            let mut i = 0usize;
            while i < names.len() {
                // probe shapes first, then take tensors until the chunk is full
                let mut chunk: Vec<kernels::Plan> = Vec::new();
                let mut bytes = 0u64;
                while i < names.len() && (chunk.is_empty() || bytes < chunk_gib << 30) {
                    let plan = match kernels::Resident::plan(&sc, &names[i]) {
                        Ok(p) => p,
                        Err(_) => {
                            let e = sc.tensor(&names[i]).unwrap();
                            let n = e.canonical.name().to_string();
                            if !skipped.contains(&n) { skipped.push(n); }
                            i += 1;
                            continue;
                        }
                    };
                    bytes += plan.bytes;
                    chunk.push(plan);
                    i += 1;
                }

                let mut residents = Vec::new();
                for plan in &chunk {
                    let k = plan.weights_per_row as usize;
                    let x: Vec<f32> = (0..k).map(|j| ((j as f32) * 0.011).sin() * 1.5).collect();
                    let act = kernels::Resident::make_act_k(&gpu, k, &x)?;
                    residents.push((kernels::Resident::upload(&gpu, &sc, plan, &act)?, act));
                }

                // composed: one submission, dispatches sequential with barriers
                let items: Vec<(&vk::Pipe, &[u8], u32)> =
                    residents.iter().map(|(r, _)| r.dispatch()).collect();
                gpu.run_many(&items, 1)?;                       // warm
                let composed = gpu.run_many(&items, iters)?;
                total_composed += composed;
                total_bytes += bytes;

                for (r, _) in &residents {
                    r.run(&gpu, 1)?;
                    let secs = r.run(&gpu, iters)?;
                    let e = per_fmt.entry(r.canonical.name().to_string()).or_default();
                    e.0 += r.bytes;
                    e.1 += secs;
                }
                drop(residents);
            }

            println!("\ncomposed (chunked one-submission, sequential dispatches):");
            println!(
                "  {:.2} GB of weights in {:.1} ms  ->  {:.1} GB/s  =  {:.2} tok/s of pure matvec",
                total_bytes as f64 / 1e9,
                total_composed * 1e3,
                total_bytes as f64 / total_composed / 1e9,
                1.0 / total_composed
            );
            println!("\nper-format (isolated dispatches):");
            for (name, (bytes, secs)) in &per_fmt {
                println!(
                    "  {:<9} {:7.2} GB  {:7.1} GB/s",
                    name,
                    *bytes as f64 / 1e9,
                    *bytes as f64 / secs / 1e9
                );
            }
            println!("\nllama.cpp reference: 5.88 tok/s plain decode (~77 GB/s on ~13.05 GB read/token)");
            if !skipped.is_empty() {
                println!("no kernel yet for: {}", skipped.join(", "));
            }
        }
        Some("serve") => {
            let model = positional.get(1).context("model path required")?;
            let port = flag("--port", 8080);
            // f16 KV: 2048 fits the same envelope 512 did at f32
            let ctx = flag("--ctx", 2048);
            let draft = flag_str("--draft");
            let n_draft = flag("--n-draft", 3) as usize;
            let engine = {
                // build the sidecar if missing, exactly like the other commands
                let sc = open_or_build(Path::new(model.as_str()), 4096)?;
                drop(sc);
                serve::Engine::open_with_draft(
                    Path::new(model.as_str()),
                    draft.as_deref().map(Path::new),
                    n_draft,
                    ctx as u32,
                )?
            };
            let engine = std::sync::Arc::new(std::sync::Mutex::new(engine));
            println!(
                "serving on 127.0.0.1:{port} (ctx {ctx}{}; /v1/chat/completions, /v1/messages)",
                draft.as_ref().map(|d| format!(", dspark={d} n_draft={n_draft}")).unwrap_or_default()
            );
            tokio_main(port, engine)?;
        }
        _ => usage(),
    }
    Ok(())
}
