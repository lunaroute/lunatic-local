//! CUDA benchmark, parity, and DFlash-2 speculative decoding harness for Meta Muse Glimmer 1.5 (`muse-glimmer`).
//! Shared by `perf_glimmer` (cuda builds) and `perf_glimmer_cuda`.

use anyhow::{Context, Result};
use gguf::Gguf;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn open_or_build_sidecar(g: &Gguf, model_path: &std::path::Path) -> Result<sidecar::Sidecar> {
    let sc_path = model_path.with_extension("qsc");
    match sidecar::Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(g) && s.header().align >= 4096 => Ok(s),
        _ => {
            let ts = Instant::now();
            eprintln!("Building sidecar {} ...", sc_path.display());
            let h = sidecar::build(g, &sc_path, 4096)?;
            eprintln!(
                "Built sidecar: {} tensors in {:.1}s",
                h.tensors.len(),
                ts.elapsed().as_secs_f64()
            );
            Ok(sidecar::Sidecar::open(&sc_path)?)
        }
    }
}

// Compare at identical positions, with the same sharding and transport as the
// benchmark. TP bulk verification can use FP8 while single-token steps use BF16.
fn check_verify<E>(
    eng: &mut E,
    reset: fn(&mut E) -> Result<()>,
    verify: fn(&mut E, &[u32]) -> Result<Vec<u32>>,
    step: fn(&mut E, u32, usize) -> Result<u32>,
) -> Result<()> {
    let block = [200000, 9906, 11, 1268, 527, 499, 30, 198, 40, 1097, 264, 15228, 315, 279, 1917, 13];
    reset(eng)?;
    let v_ids = verify(eng, &block)?;
    reset(eng)?;
    let mut d_ids = [0u32; 16];
    for (i, &t) in block.iter().enumerate() {
        d_ids[i] = step(eng, t, i)?;
    }
    let matches = v_ids.iter().zip(&d_ids).filter(|(a, b)| a == b).count();
    eprintln!("  verify_block16 vs decode: {matches}/16 exact argmax matches");
    if matches < block.len() {
        eprintln!("    verify: {v_ids:?}\n    decode: {d_ids:?}");
    }
    reset(eng)
}

fn bench_prefill<E>(
    eng: &mut E,
    reset: fn(&mut E) -> Result<()>,
    prefill: fn(&mut E, &[u32], bool) -> Result<u32>,
    pp: usize,
    iters: usize,
    tp: usize,
) -> Result<()> {
    let toks: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 % 5000)).collect();
    reset(eng)?;
    prefill(eng, &toks[..16.min(pp)], false)?;
    let mut times = Vec::new();
    let mut expected = None;
    for _ in 0..iters {
        reset(eng)?;
        let start = Instant::now();
        let next = prefill(eng, &toks, false)?;
        times.push(start.elapsed().as_secs_f64());
        anyhow::ensure!(*expected.get_or_insert(next) == next, "PP{pp}: inconsistent greedy token");
    }
    times.sort_unstable_by(f64::total_cmp);
    let dt = (times[(iters - 1) / 2] + times[iters / 2]) * 0.5;
    let suffix = if tp == 1 { String::new() } else { format!(" TP={tp}") };
    eprintln!("  PP{pp}{suffix}: {:.2} ms ({:.1} tok/s) [median of {iters}]", dt * 1000.0, pp as f64 / dt);
    reset(eng)
}

pub fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
    };
    let has = |k: &str| args.iter().any(|a| a == k);

    let model_path = PathBuf::from(
        get("--model")
            .unwrap_or_else(|| "models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into()),
    );
    let ctx: u32 = get("--ctx").and_then(|s| s.parse().ok()).unwrap_or(4096);
    let chunk: usize = get("--chunk").and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_gen: usize = get("--n-gen").and_then(|s| s.parse().ok()).unwrap_or(64);
    let pp: usize = get("--pp").and_then(|s| s.parse().ok()).unwrap_or(0);
    let iters = get("--iters").and_then(|s| s.parse::<usize>().ok()).unwrap_or(3).max(1);
    let prompt = get("--prompt").unwrap_or_else(|| "Write a fast Rust quicksort function.".into());
    let devices_spec = get("--devices");
    let peer_raw = get("--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let peer_spec = peer_raw
        .as_deref()
        .map(cuda::cluster::PeerSpec::parse)
        .transpose()?;
    if peer_spec.is_some()
        && std::env::var("LUNATIC_PEER_BIN")
            .ok()
            .map_or(true, |v| v.trim().is_empty())
    {
        if let Ok(exe) = std::env::current_exe() {
            let sib = exe.with_file_name("lunatic-local");
            if sib.is_file() {
                unsafe { std::env::set_var("LUNATIC_PEER_BIN", &sib) };
            }
        }
    }
    let tp: usize = if peer_spec.is_some() {
        let t = get("--tp").and_then(|s| s.parse().ok()).unwrap_or(2);
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        get("--tp").and_then(|s| s.parse().ok()).unwrap_or(1)
    };
    let n_draft = if has("--no-draft") { 0 } else {
        get("--n-draft").map(|s| s.parse::<usize>()).transpose()?.unwrap_or(15)
    };
    let temp: f32 = get("--temp")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if has("--sampled") { 0.6 } else { 0.0 });
    let top_k: usize = get("--top-k").and_then(|s| s.parse().ok()).unwrap_or(64);
    let top_p: f32 = get("--top-p").and_then(|s| s.parse().ok()).unwrap_or(0.95);
    let sample_seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let sample_cfg = cuda::CudaSampleCfg {
        temp,
        top_k,
        top_p,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let sample_opt = (temp > 0.0).then_some((&sample_cfg, sample_seed));

    let t0 = Instant::now();
    let g = Arc::new(Gguf::open(&model_path).with_context(|| format!("open {}", model_path.display()))?);
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let sc = open_or_build_sidecar(&g, &model_path)?;
    eprintln!(
        "Model: {} | tokens_bos={} eos={} | sidecar ready ({:.1}s)",
        g.meta.get_str("general.name").unwrap_or("?"),
        g.meta.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(200000),
        g.meta.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(200001),
        t0.elapsed().as_secs_f64()
    );

    // Auto-discover DFlash-2 next to the model when --draft is not disabled and no explicit path was given.
    let draft = if n_draft == 0 {
        None
    } else {
        get("--dflash").or_else(|| get("--draft")).map(PathBuf::from)
            .or_else(|| cuda::glimmer_q4k::discover_glimmer_dflash(&model_path, None))
    };
    if let Some(dp) = &draft {
        eprintln!("DFlash-2 drafter: {}", dp.display());
    }
    if tp != 1 {
        let sc_path = model_path.with_extension("qsc");
        let mut eng = if let Some(ref peer) = peer_spec {
            let dev0 = cuda::tp::resolve_tp_devices(1, devices_spec.as_deref())?[0];
            eprintln!("Cluster TP=2 RDMA: {}#{} + peer {:?}", dev0.name()?, dev0.ordinal(), peer);
            cuda::glimmer_q4k::TpNGlimmer::open_cluster(
                dev0,
                g.clone(),
                &sc_path,
                ctx as usize,
                chunk,
                draft.as_deref(),
                peer,
            )?
        } else {
            let devs = cuda::tp::resolve_tp_devices(tp, devices_spec.as_deref())?;
            let mut names = Vec::new();
            for d in &devs {
                names.push(format!("{}#{}", d.name()?, d.ordinal()));
            }
            eprintln!("Devices (TP={tp}): {}", names.join(", "));
            cuda::glimmer_q4k::TpNGlimmer::open(
                devs,
                g.clone(),
                &sc_path,
                ctx as usize,
                chunk,
                draft.as_deref(),
            )?
        };
        cuda::glimmer_q4k::limit_proposals(&mut eng.dflash, n_draft);
        eprintln!(
            "Loaded Glimmer CUDA {} in {:.2}s | ctx={} chunk={} | dflash={}",
            eng.device_summary(),
            t0.elapsed().as_secs_f64(),
            ctx,
            chunk,
            eng.has_dflash()
        );
        if let Ok(v) = eng.vram_used_per_rank() {
            eprintln!("  VRAM per rank (GiB): {:?}", v.iter().map(|b| *b as f64 / (1u64 << 30) as f64).collect::<Vec<_>>());
        }
        if has("--gpu-parity") {
            check_verify(
                &mut eng,
                cuda::glimmer_q4k::TpNGlimmer::reset,
                |eng, block| eng.verify_block_greedy(block, 0, false),
                cuda::glimmer_q4k::TpNGlimmer::step_m1,
            )?;
        }
        if has("--bench-verify") {
            let vm: usize = std::env::var("GLIMMER_VERIFY_M").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
            let blk = vec![1000u32; vm];
            eng.reset()?;
            let _ = eng.verify_block_greedy(&blk, 0, false)?;
            let _ = eng.verify_block_greedy(&blk, vm, false)?;
            let t_v = Instant::now();
            for i in 0..10 {
                let _ = eng.verify_block_greedy(&blk, vm + i * vm, false)?;
            }
            let dt = t_v.elapsed().as_secs_f64() / 10.0;
            eprintln!(
                "  verify_block{} (M={vm}) TP={tp}: {:.2} ms/step ({:.1} tok/s @{vm})",
                vm, dt * 1000.0, vm as f64 / dt
            );
            eng.reset()?;
            let mut tok_next = 1000u32;
            let _ = eng.step_m1(tok_next, 0)?;
            let _ = eng.step_m1(tok_next, 0)?;
            eng.reset()?;
            let t_m1 = Instant::now();
            for i in 0..10 {
                tok_next = eng.step_m1(tok_next, i)?;
            }
            let dt1 = t_m1.elapsed().as_secs_f64() / 10.0;
            eprintln!(
                "  decode M=1 TP={tp}: {:.2} ms/tok ({:.2} tok/s) [next={tok_next}]",
                dt1 * 1000.0, 1.0 / dt1
            );
            eng.reset()?;
        }
        if pp > 0 {
            use cuda::glimmer_q4k::TpNGlimmer;
            bench_prefill(&mut eng, TpNGlimmer::reset, TpNGlimmer::prefill, pp, iters, tp)?;
        }
        if n_gen > 0 {
            eng.reset()?;
            let mut ids = vec![200000u32];
            ids.extend(tok.encode(&prompt)?);
            let t_g = Instant::now();
            let mut out_ids: Vec<u32> = Vec::new();
            let mut first = true;
            let stats = eng.generate_stream(&ids, n_gen, sample_opt, &mut |t| {
                if first {
                    first = false;
                    eprintln!("  prefill+first-token latency: {:.1} ms", t_g.elapsed().as_secs_f64() * 1000.0);
                }
                out_ids.push(t);
                t != 200001
            })?;
            let total = t_g.elapsed().as_secs_f64();
            let dec = total - stats.prefill_secs;
            let gen_n = out_ids.len().saturating_sub(1);
            eprintln!(
                "\nPrefill {} toks in {:.1} ms ({:.1} tok/s) | Decode {} toks in {:.2} s ({:.2} tok/s, {:.2} ms/tok) | rounds={} drafted={} accepted={} ({:.2} tok/step) | draft={:.2}s verify={:.2}s",
                ids.len(),
                stats.prefill_secs * 1000.0,
                ids.len() as f64 / stats.prefill_secs.max(1e-9),
                gen_n,
                dec,
                if dec > 0.0 { gen_n as f64 / dec } else { 0.0 },
                if gen_n > 0 { dec * 1000.0 / gen_n as f64 } else { 0.0 },
                stats.rounds,
                stats.drafted,
                stats.accepted,
                if stats.rounds > 0 {
                    (stats.accepted + stats.rounds) as f64 / stats.rounds as f64
                } else {
                    1.0
                },
                stats.draft_secs,
                stats.verify_secs
            );
            if let Ok(text) = tok.decode(&out_ids) {
                let snip: String = text.chars().take(400).collect();
                println!("--- generated ---\n{snip}");
            }
        }
        return Ok(());
    }
    let dev = cuda::tp::resolve_tp_devices(1, devices_spec.as_deref())?[0];
    let dev_ord = dev.ordinal();
    eprintln!("Device: {} (ordinal {dev_ord}, sm {:?})", dev.name()?, dev.sm()?);

    let mut eng = cuda::GlimmerQ4kCuda::open(dev, g.clone(), &sc, ctx as usize, chunk, draft.as_deref())?;
    cuda::glimmer_q4k::limit_proposals(&mut eng.dflash, n_draft);
    let cfg = eng.cfg.clone();
    eprintln!(
        "Loaded Glimmer CUDA in {:.2}s | ctx={} chunk={} | VRAM={:.2} GiB | dflash={}",
        t0.elapsed().as_secs_f64(),
        ctx,
        chunk,
        eng.rank.vram_used_bytes() as f64 / (1u64 << 30) as f64,
        eng.has_dflash()
    );

    if has("--gpu-parity") {
        let test_toks = [200000u32, 9906, 11, 1268];
        eng.reset()?;
        let pf_log = eng.prefill_logits(&test_toks, false)?;
        eng.reset()?;
        let mut dec_log = Vec::new();
        for &t in &test_toks {
            let pos = eng.pos();
            let (_, l) = eng.step_logits(t, pos)?;
            dec_log = l;
        }
        let max_pf = pf_log
            .iter()
            .zip(dec_log.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pf_top = pf_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let dec_top = dec_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        eprintln!(
            "  prefill vs decode ({} toks): max_abs={max_pf:.5} | pf_top={pf_top} dec_top={dec_top}",
            test_toks.len()
        );

        check_verify(
            &mut eng,
            cuda::glimmer_q4k::GlimmerQ4kCuda::reset,
            |eng, block| eng.rank.verify_block(block, 0, false),
            cuda::glimmer_q4k::GlimmerQ4kCuda::step_m1,
        )?;
    }

    if has("--bench-verify") {
        let vm: usize = std::env::var("GLIMMER_VERIFY_M").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let blk = vec![1000u32; vm];
        eng.reset()?;
        let _ = eng.rank.verify_block(&blk, 0, false)?;
        let _ = eng.rank.verify_block(&blk, vm, false)?;
        let t_v = Instant::now();
        for i in 0..10 {
            let _ = eng.rank.verify_block(&blk, vm + i * vm, false)?;
        }
        let dt = t_v.elapsed().as_secs_f64() / 10.0;
        eprintln!(
            "  verify_block{} (M={vm}): {:.2} ms/step ({:.1} tok/s @{vm})",
            vm,
            dt * 1000.0,
            vm as f64 / dt
        );
        eng.reset()?;
        let mut tok_next = 1000u32;
        let _ = eng.step_m1(tok_next, 0)?;
        let _ = eng.step_m1(tok_next, 0)?;
        eng.reset()?;
        let t_m1 = Instant::now();
        for i in 0..10 {
            tok_next = eng.step_m1(tok_next, i)?;
        }
        let dt1 = t_m1.elapsed().as_secs_f64() / 10.0;
        eprintln!(
            "  decode M=1: {:.2} ms/tok ({:.2} tok/s) [next={tok_next}]",
            dt1 * 1000.0,
            1.0 / dt1
        );
        eng.reset()?;
    }

    if pp > 0 {
        bench_prefill(&mut eng, cuda::GlimmerQ4kCuda::reset, cuda::GlimmerQ4kCuda::prefill, pp, iters, tp)?;
    }

    if n_gen > 0 {
        eng.reset()?;
        let mut ids = vec![200000u32];
        ids.extend(tok.encode(&prompt)?);
        let t_g = Instant::now();
        let mut out_ids: Vec<u32> = Vec::new();
        let mut first = true;
        let stats = eng.generate_stream(&ids, n_gen, sample_opt, &mut |t| {
            if first {
                first = false;
                eprintln!("  prefill+first-token latency: {:.1} ms", t_g.elapsed().as_secs_f64() * 1000.0);
            }
            out_ids.push(t);
            t != 200001
        })?;
        let total = t_g.elapsed().as_secs_f64();
        let dec = total - stats.prefill_secs;
        let gen_n = out_ids.len().saturating_sub(1);
        eprintln!(
            "\nPrefill {} toks in {:.1} ms ({:.1} tok/s) | Decode {} toks in {:.2} s ({:.2} tok/s, {:.2} ms/tok) | rounds={} drafted={} accepted={} ({:.2} tok/step) | draft={:.2}s verify={:.2}s",
            ids.len(),
            stats.prefill_secs * 1000.0,
            ids.len() as f64 / stats.prefill_secs.max(1e-9),
            gen_n,
            dec,
            if dec > 0.0 { gen_n as f64 / dec } else { 0.0 },
            if gen_n > 0 { dec * 1000.0 / gen_n as f64 } else { 0.0 },
            stats.rounds,
            stats.drafted,
            stats.accepted,
            if stats.rounds > 0 {
                (stats.accepted + stats.rounds) as f64 / stats.rounds as f64
            } else {
                1.0
            },
            stats.draft_secs,
            stats.verify_secs
        );
        let _ = cfg;
        if let Ok(text) = tok.decode(&out_ids) {
            let snip: String = text.chars().take(400).collect();
            println!("--- generated ---\n{snip}");
        }
    }
    Ok(())
}