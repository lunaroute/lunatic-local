//! GPU benchmark & accuracy harness for Inkling 2 Mini in `lunatic-local` (Vulkan `.gguf` & CUDA HF safetensors).
//! Run (CUDA `sm_120a` / RTX 5090):
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini [--iters 128] [--no-draft]
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --pp 512 [--pp 4096]
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --ppl README.md
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --verify-parity
use anyhow::{bail, Result};
use std::path::Path;
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use tokenizer::Tokenizer;

#[cfg(feature = "cuda")]
fn run_cuda(
    model_dir: &Path,
    n_iters: u32,
    no_draft: bool,
    ctx: usize,
    chunk: usize,
    pp_len: usize,
    ppl_path: Option<String>,
    verify_parity: bool,
) -> Result<()> {
    let tok = Tokenizer::from_hf_dir(model_dir)?;
    let t0 = std::time::Instant::now();
    let mut runner = cuda::InklingCuda::open(model_dir, ctx, chunk, !no_draft)?;
    let load_s = t0.elapsed().as_secs_f64();
    let vram_gib = runner.vram_used_bytes() as f64 / (1u64 << 30) as f64;
    println!(
        "InklingCuda loaded in {:.2}s on {} ({:?}) | ctx={} chunk={} mtp={} | VRAM={:.2} GiB",
        load_s,
        runner.device_name(),
        runner.sm(),
        ctx,
        chunk,
        runner.has_mtp(),
        vram_gib
    );

    if let Some(pf) = ppl_path {
        let text = std::fs::read_to_string(&pf)?;
        let mut ids = tok.encode(&text)?;
        if ids.len() > 1400 {
            ids.truncate(1400);
        }
        let n = ids.len();
        println!("PPL eval on {pf}: {n} tokens (crossing SWA-1024 + tau boundary!)");
        runner.reset()?;
        let mut nll_all = 0.0f64;
        let mut nll_pre = 0.0f64;
        let mut c_pre = 0usize;
        let mut nll_post = 0.0f64;
        let mut c_post = 0usize;
        let mut top1_hits = 0usize;

        for pos in 0..n - 1 {
            let (pred, logits) = runner.step_logits(ids[pos], pos)?;
            let target_id = ids[pos + 1] as usize;
            if pred as usize == target_id {
                top1_hits += 1;
            }
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let nll = lse - logits[target_id] as f64;
            nll_all += nll;
            if pos < 1024 {
                nll_pre += nll;
                c_pre += 1;
            } else {
                nll_post += nll;
                c_post += 1;
            }
            if pos == 511 {
                let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top5: Vec<(usize, f64)> = pairs[..5]
                    .iter()
                    .map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4))
                    .collect();
                println!("lunatic-local CUDA pos=511  top-5: {top5:?}");
            }
        }
        println!(
            "lunatic-local CUDA PPL ({} predicted toks): overall = {:.4} | pos<1024 ({c_pre}) = {:.4} | pos>=1024 ({c_post}) = {:.4} | top1 = {:.2}%",
            n - 1,
            (nll_all / (n - 1) as f64).exp(),
            (nll_pre / c_pre.max(1) as f64).exp(),
            (nll_post / c_post.max(1) as f64).exp(),
            100.0 * top1_hits as f64 / (n - 1) as f64,
        );

        let (last_tok, logits) = runner.step_logits(ids[n - 1], n - 1)?;
        {
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top5: Vec<(usize, f64)> = pairs[..5]
                .iter()
                .map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4))
                .collect();
            println!("lunatic-local CUDA pos={} top-5: {top5:?}", n - 1);
        }
        let mut plain_cont = vec![last_tok];
        let mut cur = last_tok;
        for i in 0..31usize {
            cur = runner.step_m1(cur, n + i)?;
            plain_cont.push(cur);
        }
        println!("post-{n} plain continuation (32 tok): {:?}", tok.decode(&plain_cont)?);
        if runner.has_mtp() {
            runner.reset()?;
            let (spec_cont, stats) = runner.generate_stream(&ids, 32, None, &mut |_| true)?;
            println!(
                "post-{n} DSpark continuation match: {} (accept {}/{} = {:.1}%)",
                spec_cont == plain_cont,
                stats.accepted,
                stats.drafted,
                if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 }
            );
        }
        return Ok(());
    }

    if verify_parity {
        let prompts = [
            "What is 17 * 23? Reply with just the number and a one-sentence check.",
            "Write a concise Python implementation of binary search and explain its time complexity.",
            "Explain how TLS 1.3 handshakes achieve 1-RTT key exchange in three short bullet points.",
            "Write a Rust function that merges two sorted slices into a Vec<i32> without extra sorting.",
            "Summarize the trade-off between B-trees and LSM-trees for write-heavy storage engines.",
        ];
        let mut spec_outs = Vec::with_capacity(prompts.len());
        for p in &prompts {
            let rendered = serve::Engine::render_chat_inkling(None, &[("user".into(), (*p).into())]);
            let ids = tok.encode(&rendered)?;
            runner.reset()?;
            spec_outs.push(runner.generate_stream(&ids, 96, None, &mut |t| t != tok.eos() && t != 200_010)?);
        }
        drop(runner);

        let mut plain_runner = cuda::InklingCuda::open(model_dir, ctx, chunk, false)?;
        let mut exact_matches = 0usize;
        for (pi, (p, (s_out, stats))) in prompts.iter().zip(spec_outs).enumerate() {
            let rendered = serve::Engine::render_chat_inkling(None, &[("user".into(), (*p).into())]);
            let ids = tok.encode(&rendered)?;
            plain_runner.reset()?;
            let (p_out, _) = plain_runner.generate_stream(&ids, 96, None, &mut |t| t != tok.eos() && t != 200_010)?;
            let same = p_out == s_out;
            if same {
                exact_matches += 1;
            }
            let common = p_out.iter().zip(&s_out).take_while(|(a, b)| a == b).count();
            let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
            println!(
                "prompt #{pi}: exact={same} common={}/{} accept={}/{} ({acc_pct:.1}%)",
                common,
                p_out.len(),
                stats.accepted,
                stats.drafted
            );
        }
        println!("5-prompt plain vs DSpark greedy summary: {exact_matches}/5 exact");
        return Ok(());
    }

    if pp_len > 0 {
        let prompt: Vec<u32> = (0..pp_len).map(|i| 371 + (i as u32 % 100)).collect();
        runner.reset()?;
        let _ = runner.prefill(&prompt, false)?;
        runner.reset()?;
        let n_reps = 3usize;
        let t_pp = std::time::Instant::now();
        for _ in 0..n_reps {
            runner.reset()?;
            let _ = runner.prefill(&prompt, false)?;
        }
        let secs = t_pp.elapsed().as_secs_f64() / n_reps as f64;
        println!(
            "lunatic-local CUDA prefill (pp{pp_len}, chunk={chunk}): {:.2} tok/s ({:.2} ms total, VRAM={:.2} GiB)",
            pp_len as f64 / secs,
            secs * 1000.0,
            runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        return Ok(());
    }

    let prompt_str = serve::Engine::render_chat_inkling(
        None,
        &[(
            "user".to_string(),
            "Write a concise Python implementation of binary search and explain its time complexity step by step.".to_string(),
        )],
    );
    let prompt = tok.encode(&prompt_str)?;

    // Warmup pass (captures both m=1 and bs=8 CUDA Graphs!)
    runner.reset()?;
    let _ = runner.generate_stream(&prompt, 24, None, &mut |_| true)?;

    // Timed steady-state pass (CUDA Graphs hot)
    runner.reset()?;
    let t_wall = std::time::Instant::now();
    let (out, stats) = runner.generate_stream(&prompt, n_iters as usize, None, &mut |_| true)?;
    let wall = t_wall.elapsed().as_secs_f64();
    let decode_wall = (wall - stats.prefill_secs).max(1e-6);
    let n_gen = out.len();
    let vram_after = runner.vram_used_bytes() as f64 / (1u64 << 30) as f64;

    if runner.has_mtp() {
        let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
        let mean_len = if stats.rounds > 0 { (stats.accepted + stats.rounds) as f64 / stats.rounds as f64 } else { 1.0 };
        println!(
            "lunatic-local CUDA DSpark (bs=8, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s | VRAM = {:.2} GiB",
            prompt.len(),
            n_gen as f64 / decode_wall,
            1000.0 * decode_wall / n_gen as f64,
            n_gen as f64 / wall,
            vram_after
        );
        println!(
            "  accept = {}/{} ({:.1}%, mean {:.2} tok/round, {} rounds) | verify={:.1}ms draft={:.1}ms prefill={:.1}ms",
            stats.accepted,
            stats.drafted,
            acc_pct,
            mean_len,
            stats.rounds,
            stats.verify_secs * 1000.0,
            stats.draft_secs * 1000.0,
            stats.prefill_secs * 1000.0,
        );
    } else {
        println!(
            "lunatic-local CUDA plain (m=1, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s | prefill = {:.1}ms | VRAM = {:.2} GiB",
            prompt.len(),
            n_gen as f64 / decode_wall,
            1000.0 * decode_wall / n_gen as f64,
            n_gen as f64 / wall,
            stats.prefill_secs * 1000.0,
            vram_after
        );
    }
    Ok(())
}

fn main() -> Result<()> {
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

    let model_str = flag_str("--model").unwrap_or_else(|| "models/Inkling-2-Mini-UD-IQ4_XS.gguf".into());
    let model = Path::new(&model_str);
    let n_iters = flag_u32("--iters", 128);
    let no_draft = args.iter().any(|a| a == "--no-draft");
    let ppl_path = flag_str("--ppl");
    let pp_len = flag_u32("--pp", 0) as usize;
    let verify_parity = args.iter().any(|a| a == "--verify-parity");

    if model.is_dir() {
        #[cfg(feature = "cuda")]
        {
            let ctx = flag_u32("--ctx", 32_768) as usize;
            let chunk = flag_u32("--chunk", 4096) as usize;
            return run_cuda(model, n_iters, no_draft, ctx, chunk, pp_len, ppl_path, verify_parity);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (n_iters, no_draft, ppl_path, pp_len, verify_parity);
            bail!("{} is a directory; rebuild perf_inkling with `--features cuda`", model.display());
        }
    }

    #[cfg(feature = "vulkan")]
    {
        use gguf::Gguf;
        use model::dspark::DsparkConfig;
        use model::dspark_gpu::DsparkGpu;
        use model::inkling::InklingConfig;
        use model::inkling_gpu::InklingGpu;

        let n_draft = if no_draft { 0 } else { flag_u32("--n-draft", 3) as usize };
        let draft_path = if no_draft { None } else { flag_str("--draft") };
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

        if let Some(pf) = ppl_path {
            let text = std::fs::read_to_string(&pf)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let mut ids = tok.encode(&text)?;
            if ids.len() > 1400 {
                ids.truncate(1400);
            }
            let n = ids.len();
            println!("PPL eval on {pf}: {n} tokens (crossing SWA-1024 + tau boundary!)");
            graph.reset_state(&gpu)?;
            let mut nll_all = 0.0f64;
            let mut nll_pre = 0.0f64;
            let mut c_pre = 0usize;
            let mut nll_post = 0.0f64;
            let mut c_post = 0usize;
            let mut top1_hits = 0usize;
            for pos in 0..n - 1 {
                let (pred, _) = graph.step(&gpu, &g, ids[pos], pos as u32)?;
                let logits = graph.read_softcapped_logits(&gpu)?;
                let target_id = ids[pos + 1] as usize;
                if pred as usize == target_id {
                    top1_hits += 1;
                }
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
                let nll = lse - logits[target_id] as f64;
                nll_all += nll;
                if pos < 1024 {
                    nll_pre += nll;
                    c_pre += 1;
                } else {
                    nll_post += nll;
                    c_post += 1;
                }
                if pos == 511 {
                    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let top5: Vec<(usize, f64)> = pairs[..5].iter().map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4)).collect();
                    println!("lunatic-local pos=511  top-5: {top5:?}");
                }
            }
            println!(
                "lunatic-local PPL ({} predicted toks): overall = {:.4} | pos<1024 ({c_pre}) = {:.4} | pos>=1024 ({c_post}) = {:.4} | top1 = {:.2}%",
                n - 1,
                (nll_all / (n - 1) as f64).exp(),
                (nll_pre / c_pre.max(1) as f64).exp(),
                (nll_post / c_post.max(1) as f64).exp(),
                100.0 * top1_hits as f64 / (n - 1) as f64,
            );
            let (last_tok, _) = graph.step(&gpu, &g, ids[n - 1], (n - 1) as u32)?;
            let mut plain_cont = vec![last_tok];
            let mut cur = last_tok;
            for i in 0..31usize {
                let (nt, _) = graph.step(&gpu, &g, cur, (n + i) as u32)?;
                plain_cont.push(nt);
                cur = nt;
            }
            if let Some(dp) = draft_path {
                let g_dft = Gguf::open(Path::new(&dp))?;
                let dcfg = DsparkConfig::from_gguf(&g_dft)?;
                let mut dspark = DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, 2048, n_draft)?;
                graph.reset_state(&gpu)?;
                dspark.reset(&gpu)?;
                let (spec_cont, stats) = graph.generate_stream_spec(&gpu, &g, &mut dspark, &ids, 32, &mut |_| true)?;
                println!(
                    "post-{n} DSpark continuation match: {} (accept {}/{} = {:.1}%)",
                    spec_cont == plain_cont,
                    stats.accepted,
                    stats.drafted,
                    if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 },
                );
            }
            return Ok(());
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
            graph.reset_state(&gpu)?;
            dspark.reset(&gpu)?;
            let _ = graph.generate_stream_spec(&gpu, &g, &mut dspark, &prompt, 16, &mut |_| true)?;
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
                "lunatic-local DSpark (n_draft={n_draft}, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s",
                prompt.len(),
                n_gen as f64 / decode_wall,
                1000.0 * decode_wall / n_gen as f64,
                n_gen as f64 / wall,
            );
            println!(
                "  accept = {}/{} ({:.1}%, mean {:.2} tok/round, {} rounds) | verify={:.1}ms draft={:.1}ms inject={:.1}ms prefill={:.1}ms",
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
            if do_prof {
                graph.profile_batch_categories(&gpu, &g, out[0], prompt.len() as u32)?;
            }
            return Ok(());
        }

        if pp_len > 0 {
            let prompt: Vec<u32> = (0..pp_len).map(|i| 371 + (i as u32 % 100)).collect();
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
            println!(
                "lunatic-local prefill (pp{pp_len}, batch_m={batch_m}): {:.2} tok/s ({:.2} ms/tok, {:.1} ms total)",
                pp_len as f64 / secs,
                1000.0 * secs / pp_len as f64,
                secs * 1000.0
            );
            return Ok(());
        }

        let mut tok = 371u32;
        for pos in 0..16u32 {
            let (nt, _) = graph.step(&gpu, &g, tok, pos)?;
            tok = nt;
        }
        let t_wall = std::time::Instant::now();
        let mut gpu_secs = 0.0f64;
        for i in 0..n_iters {
            let (nt, s) = graph.step(&gpu, &g, tok, 16 + i)?;
            tok = nt;
            gpu_secs += s;
        }
        let wall = t_wall.elapsed().as_secs_f64();
        println!(
            "lunatic-local decode ({n_iters} tok): wall = {:.2} ms/tok ({:.2} tok/s) | gpu = {:.2} ms/tok ({:.2} tok/s)",
            1000.0 * wall / n_iters as f64,
            n_iters as f64 / wall,
            1000.0 * gpu_secs / n_iters as f64,
            n_iters as f64 / gpu_secs,
        );
        if do_prof {
            graph.profile_categories(&gpu, &g, tok, 16 + n_iters)?;
        }
        return Ok(());
    }
    #[cfg(not(feature = "vulkan"))]
    bail!("{} is a GGUF file; rebuild perf_inkling with `--features vulkan`", model.display());
}
