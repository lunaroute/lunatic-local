//! Single-slot greedy benchmark for Meta's Glimmer 1.5 INT4 GGUF.
#[cfg(not(all(target_os = "linux", feature = "vulkan")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_glimmer requires Linux Intel Vulkan")
}

#[cfg(all(target_os = "linux", feature = "vulkan"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, bail, ensure};
    use model::glimmer_gpu::{GlimmerConfig, GlimmerGpu};
    use std::{path::PathBuf, time::Instant};
    let mut args = std::env::args().skip(1);
    let mut draft = None;
    let (mut path, mut prompt, mut ids) = (None, None, None);
    let (mut ctx, mut count, mut repeat, mut xmx) = (8192u32, 64usize, 1usize, false);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .with_context(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--model" => path = Some(PathBuf::from(value()?)),
            "--dflash" => draft = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(value()?),
            "--ids" => ids = Some(serde_json::from_str::<Vec<u32>>(&value()?)?),
            "--ctx" => ctx = value()?.parse()?,
            "--gen" => count = value()?.parse()?,
            "--repeat" => repeat = value()?.parse()?,
            "--xmx" => xmx = true,
            "--help" | "-h" => {
                println!(
                    "perf_glimmer --model FILE (--prompt TEXT | --ids JSON_ARRAY) [--ctx 8192] [--gen 64] [--repeat 1] [--xmx] [--dflash FILE]\nRaw completion. --prompt prepends BOS; --ids is verbatim. --xmx uses FP16 prefill, which may change output."
                );
                return Ok(());
            }
            _ => bail!("unknown argument: {arg}"),
        }
    }
    ensure!(
        count > 0 && repeat > 0,
        "--gen and --repeat must be positive"
    );
    ensure!(
        prompt.is_some() != ids.is_some(),
        "provide --prompt or --ids, not both"
    );
    let path = path.context("missing --model")?;
    let g = gguf::Gguf::open(&path)?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let ids = if let Some(prompt) = prompt {
        let mut v = vec![g.vocab.bos];
        v.extend(tok.encode(&prompt)?);
        v
    } else {
        ids.unwrap()
    };
    ensure!(
        !ids.is_empty()
            && ids.iter().all(|&id| (id as usize) < tok.vocab_size())
            && ids.len().saturating_add(count) <= ctx as usize,
        "invalid prompt or prompt + generation exceeds --ctx"
    );
    let extra = if let Some(d) = &draft {
        d.metadata()?.len() + (1536 << 20)
    } else {
        0
    };
    let need = cfg.kv_bytes(ctx)? + path.metadata()?.len() + (128 << 20) + extra;
    let mem = std::fs::read_to_string("/proc/meminfo")?;
    let available: u64 = mem
        .lines()
        .filter(|l| l.starts_with("MemAvailable:") || l.starts_with("GPUReclaim:"))
        .filter_map(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        .sum();
    ensure!(
        available * 1024 >= need + (2u64 << 30),
        "insufficient RAM for {need} bytes plus 2 GiB headroom"
    );
    let gpu = vk::Gpu::new()?;
    ensure!(
        need <= gpu.device_local_heap_bytes(),
        "Glimmer exceeds GPU heap"
    );
    let cache = path.with_extension("qsc");
    let sc = match sidecar::Sidecar::open(&cache) {
        Ok(s) if !s.needs_rebuild(&g) => s,
        _ => {
            sidecar::build(&g, &cache, 4096)?;
            sidecar::Sidecar::open(&cache)?
        }
    };
    let mut model = GlimmerGpu::with_draft(&g, &sc, &gpu, ctx, draft.as_deref())?;
    let eot = g.meta.get_u32("tokenizer.ggml.eot_token_id");
    for _ in 0..repeat {
        let start = Instant::now();
        let logits = if xmx {
            model.prefill_xmx(&gpu, &ids)?
        } else {
            model.prefill_logits(&gpu, &ids)?
        };
        let mut id = model::sample::argmax(&logits);
        let ttft = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut tokens = vec![id];
        let mut rounds = 0usize;
        let stops = [tok.eos(), eot.unwrap_or(tok.eos())];
        while tokens.len() < count && id != tok.eos() && Some(id) != eot {
            if draft.is_some() {
                let block = model.draft_round(&gpu, &sc, id, count - tokens.len(), &stops)?;
                id = *block.last().context("empty draft round")?;
                tokens.extend(block);
                rounds += 1;
                continue;
            }
            let logits = model.step_logits(&gpu, id, (ids.len() + tokens.len() - 1) as u32)?;
            id = model::sample::argmax(&logits);
            tokens.push(id);
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{}",
            serde_json::json!({"rounds":rounds,"accepted":if rounds>0{tokens.len()-1-rounds}else{0},"prompt_ids":ids,"tokens":tokens,"text":tok.decode(&tokens)?,"xmx":xmx,"prefill_tps":ids.len() as f64/ttft,"ttft_ms":ttft*1000.,"decode_tps":(tokens.len()-1) as f64/elapsed})
        );
    }
    Ok(())
}
