//! Benchmark, greedy parity, PPL, and per-category profiler for Qwen4 (`qwen4exp`) on Vulkan.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag_str = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };
    let flag_u64 = |name: &str, default: u64| -> u64 {
        flag_str(name).and_then(|v| v.parse().ok()).unwrap_or(default)
    };
    let has = |name: &str| args.iter().any(|a| a == name);

    let model_path = PathBuf::from(flag_str("--model").unwrap_or_else(|| {
        "models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf".to_string()
    }));
    let ple_path = flag_str("--ple").map(PathBuf::from);
    let ctx = flag_u64("--ctx", 4096) as u32;
    let n_draft = if has("--no-draft") { 0 } else { flag_u64("--n-draft", 1) as usize };
    let n_gen = flag_u64("--gen", 128) as usize;
    let pp_len = flag_u64("--pp", 0) as usize;
    let long_test = flag_u64("--long-test", 0) as usize;
    let prof_pos = flag_u64("--pos", 0) as u32;
    let do_profile = has("--profile");
    let do_profile_pp = has("--profile-pp");
    let do_parity = has("--parity");
    let ppl_file = flag_str("--ppl");

    let t0 = Instant::now();
    let g = gguf::Gguf::open(&model_path)?;
    let sc_path = model_path.with_extension("qsc");
    let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let stale = match sidecar::Sidecar::open(&sc_path) {
        Ok(s) => s.needs_rebuild(&g) || s.header().align < sc_align,
        Err(_) => true,
    };
    if stale {
        println!("building sidecar {} (align {sc_align}) ...", sc_path.display());
        let h = sidecar::build(&g, &sc_path, sc_align)?;
        println!("sidecar built: {} tensors in {:.1}s", h.tensors.len(), t0.elapsed().as_secs_f64());
    }
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let cfg = model::qwen4::Qwen4Config::from_gguf(&g)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let gpu = vk::Gpu::new()?;
    let load_mtp = n_draft > 0;
    let batch_m = if load_mtp { n_draft + 1 } else { 1 };
    let t_load = Instant::now();
    let mut q4 = model::qwen4_gpu::Qwen4Gpu::new(
        &g,
        &cfg,
        &sc,
        &gpu,
        ctx,
        batch_m,
        ple_path.as_deref(),
        load_mtp,
    )?;
    let gpu_gib = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64;
    println!(
        "loaded qwen4exp ({} trunk + {} mtp layers, {} steps/tok, ctx={}, kv={}, batch_m={}, GPU={:.2} GiB) in {:.2}s",
        cfg.n_layer(),
        if q4.has_mtp { 1 } else { 0 },
        q4.num_steps(),
        q4.ctx,
        if q4.kv_q8 { "q8_0" } else { "f16" },
        q4.batch_m,
        gpu_gib,
        t_load.elapsed().as_secs_f64()
    );

    // ---- 0a. Long-context sparse QSA + Needle-in-a-Haystack + Multi-Turn Prefix Cache test ----
    if long_test > 0 {
        let filler_src = std::fs::read_to_string("README.md")
            .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog in the quiet valley. ".repeat(400));
        let filler_toks = tok.encode(&filler_src)?;
        let header = "<|im_start|>user\nYou are reading a hardware engineering log. Answer the question at the end directly and concisely.\n\n";
        let needle = "\n\nHardware calibration log entry #402: The reference calibration ID for sensor array Orion is 582139 (verified on bench 4).\n\n";
        let question = "\n\nQuestion: According to hardware calibration log entry #402 above, what is the 6-digit reference calibration ID for sensor array Orion? Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";

        let h_ids = tok.encode(header)?;
        let n_ids = tok.encode(needle)?;
        let q_ids = tok.encode(question)?;
        let budget = long_test.saturating_sub(h_ids.len() + n_ids.len() + q_ids.len());
        let pre_n = budget / 3;
        let post_n = budget - pre_n;

        let mut prompt = Vec::with_capacity(long_test + 64);
        prompt.extend_from_slice(&h_ids);
        while prompt.len() < h_ids.len() + pre_n {
            let take = (h_ids.len() + pre_n - prompt.len()).min(filler_toks.len());
            prompt.extend_from_slice(&filler_toks[..take]);
        }
        prompt.extend_from_slice(&n_ids);
        let target_post = prompt.len() + post_n;
        while prompt.len() < target_post {
            let take = (target_post - prompt.len()).min(filler_toks.len());
            prompt.extend_from_slice(&filler_toks[..take]);
        }
        prompt.extend_from_slice(&q_ids);

        // Turn 1: cold prefill + 48-tok MTP decode
        q4.reset_state(&gpu)?;
        let mut out1 = Vec::new();
        let t1 = Instant::now();
        let st1 = if q4.has_mtp && n_draft > 0 {
            q4.generate_stream_mtp(&gpu, &prompt, 48, n_draft, &mut |t| {
                out1.push(t);
                t != 248046 && t != 151645
            })?
        } else {
            q4.generate_stream(&gpu, &prompt, 48, None, &mut |t| {
                out1.push(t);
                t != 248046 && t != 151645
            })?
        };
        let dt1 = t1.elapsed().as_secs_f64();
        let dec1_s = (dt1 - st1.prefill_secs).max(1e-9);
        let text1 = tok.decode(&out1).unwrap_or_default();
        let recalled = text1.contains("582139");
        println!(
            "[long @{:6} tok] prefill={:.1} t/s ({:.2}s) | decode={:.2} t/s ({} tok, acc={}/{}) | needle_582139={} | reply={:?}",
            prompt.len(),
            prompt.len() as f64 / st1.prefill_secs.max(1e-9),
            st1.prefill_secs,
            out1.len().saturating_sub(1) as f64 / dec1_s,
            out1.len(),
            st1.accepted,
            st1.drafted,
            recalled,
            text1.trim()
        );

        // Turn 2: multi-turn follow-up using prefix cache (reuses Turn 1 prompt + reply!), verify exact parity & measure decode speed at depth!
        let followup = tok.encode("<|im_end|>\n<|im_start|>user\nWrite the 6 digits of that calibration ID in reverse order, then explain in two concise sentences what bench number verified it and what sensor array it belongs to.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")?;
        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&out1);
        prompt2.extend_from_slice(&followup);

        let use_mtp = q4.has_mtp && n_draft > 0;
        let t2 = Instant::now();
        let hit = q4.restore_prefix_or_reset(&gpu, &prompt2, use_mtp)?;
        let suffix2 = &prompt2[hit..];
        let mut out2_cached = Vec::new();
        let st2 = if use_mtp {
            q4.generate_stream_mtp(&gpu, suffix2, 64, n_draft, &mut |t| {
                out2_cached.push(t);
                t != 248046 && t != 151645
            })?
        } else {
            q4.generate_stream(&gpu, suffix2, 64, None, &mut |t| {
                out2_cached.push(t);
                t != 248046 && t != 151645
            })?
        };
        let dt2 = t2.elapsed().as_secs_f64();
        let dec2_s = (dt2 - st2.prefill_secs).max(1e-9);
        let ttft_cached_ms = st2.prefill_secs * 1e3;
        println!(
            "[prefix-cache turn2 @{}] hit={} ({:.1}%), suffix={} tok | cached_TTFT={:.1} ms | depth_decode={:.2} t/s ({} tok, acc={}/{}) | reply={:?}",
            prompt2.len(),
            hit,
            100.0 * hit as f64 / prompt2.len() as f64,
            suffix2.len(),
            ttft_cached_ms,
            out2_cached.len().saturating_sub(1) as f64 / dec2_s,
            out2_cached.len(),
            st2.accepted,
            st2.drafted,
            tok.decode(&out2_cached).unwrap_or_default().trim()
        );

        // Verify Turn 2 cold parity on <= 8192 prompts (fast to double-check exact bit-equality!)
        if prompt2.len() <= 8192 {
            q4.reset_state(&gpu)?;
            let mut out2_cold = Vec::new();
            let _ = if use_mtp {
                q4.generate_stream_mtp(&gpu, &prompt2, 32, n_draft, &mut |t| {
                    out2_cold.push(t);
                    t != 248046 && t != 151645
                })?
            } else {
                q4.generate_stream(&gpu, &prompt2, 32, None, &mut |t| {
                    out2_cold.push(t);
                    t != 248046 && t != 151645
                })?
            };
            let m_eq = out2_cached.iter().zip(&out2_cold).filter(|(a, b)| a == b).count();
            println!(
                "[prefix-cache parity vs cold] {m_eq}/{} exact token match (cached={:?}, cold={:?})",
                out2_cached.len().max(out2_cold.len()),
                tok.decode(&out2_cached).unwrap_or_default().trim(),
                tok.decode(&out2_cold).unwrap_or_default().trim()
            );
        }
        return Ok(());
    }

    // ---- 0. Dedicated ppN prefill benchmark (--pp 512) + parity vs serial M=1 ----
    if pp_len > 0 || do_profile_pp {
        let n = if pp_len > 0 { pp_len } else { 512 };
        let text = std::fs::read_to_string("README.md").unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
        let mut ids = tok.encode(&text)?;
        while ids.len() < n {
            let ext = ids.clone();
            ids.extend_from_slice(&ext);
        }
        ids.truncate(n);

        if do_profile_pp {
            q4.reset_state(&gpu)?;
            let _ = q4.prefill_fast(&gpu, &ids, false)?;
            q4.reset_state(&gpu)?;
            q4.profile_prefill_at(&gpu, prof_pos as usize, n)?;
            return Ok(());
        }

        // First verify parity on a 32-token prompt AND multi-chunk (if n >= 512, check 64-tok + 16-tok decode parity):
        {
            let test_ids = &ids[..64.min(ids.len())];
            q4.reset_state(&gpu)?;
            let mut ser_next = 0u32;
            for (p, &t) in test_ids.iter().enumerate() {
                ser_next = q4.step(&gpu, t, p as u32)?.0;
            }
            let mut ser_cont = vec![ser_next];
            for k in 0..15 {
                let nxt = q4.step(&gpu, *ser_cont.last().unwrap(), (test_ids.len() + k) as u32)?.0;
                ser_cont.push(nxt);
            }

            q4.reset_state(&gpu)?;
            let (pf_next, _) = q4.prefill_fast(&gpu, test_ids, false)?;
            let mut pf_cont = vec![pf_next];
            for k in 0..15 {
                let nxt = q4.step(&gpu, *pf_cont.last().unwrap(), (test_ids.len() + k) as u32)?.0;
                pf_cont.push(nxt);
            }
            let m16 = ser_cont.iter().zip(&pf_cont).filter(|(a, b)| a == b).count();
            println!("[pp{} parity vs serial M=1] first_tok: ser={ser_next} pf={pf_next} | 16-tok greedy match: {m16}/16", test_ids.len());
            if m16 < 16 {
                println!("  ser: {ser_cont:?}");
                println!("  pf : {pf_cont:?}");
            }
        }

        // Warmup + timed ppN runs (matching llama-bench: 1 warmup + 3 timed runs)
        q4.reset_state(&gpu)?;
        let _ = q4.prefill_fast(&gpu, &ids, false)?;
        let mut gpu_times = Vec::new();
        let mut wall_times = Vec::new();
        let mut ple_times = Vec::new();
        for _ in 0..3 {
            q4.reset_state(&gpu)?;
            let t0 = Instant::now();
            let (_, gpu_s) = q4.prefill_fast(&gpu, &ids, false)?;
            let wall_s = t0.elapsed().as_secs_f64();
            gpu_times.push(gpu_s);
            wall_times.push(wall_s);
            ple_times.push(q4.ple_io_secs);
        }
        let avg_gpu: f64 = gpu_times.iter().sum::<f64>() / gpu_times.len() as f64;
        let avg_wall: f64 = wall_times.iter().sum::<f64>() / wall_times.len() as f64;
        let avg_ple: f64 = ple_times.iter().sum::<f64>() / ple_times.len() as f64;
        println!(
            "[pp{n} plain] GPU={:.2} t/s ({:.1} ms) | wall={:.2} t/s ({:.1} ms) | ple_io={:.1} ms",
            n as f64 / avg_gpu,
            avg_gpu * 1e3,
            n as f64 / avg_wall,
            avg_wall * 1e3,
            avg_ple * 1e3
        );
        if q4.has_mtp {
            q4.reset_state(&gpu)?;
            let _ = q4.prefill_fast(&gpu, &ids, true)?;
            let mut wall_m = 0.0;
            let mut gpu_m = 0.0;
            for _ in 0..3 {
                q4.reset_state(&gpu)?;
                let t0 = Instant::now();
                let (_, gs) = q4.prefill_fast(&gpu, &ids, true)?;
                wall_m += t0.elapsed().as_secs_f64();
                gpu_m += gs;
            }
            gpu_m /= 3.0;
            wall_m /= 3.0;
            println!(
                "[pp{n} +mtp ] GPU={:.2} t/s ({:.1} ms) | wall={:.2} t/s ({:.1} ms)",
                n as f64 / gpu_m,
                gpu_m * 1e3,
                n as f64 / wall_m,
                wall_m * 1e3,
            );
        }
        return Ok(());
    }

    // ---- 1. Short greedy fixture parity against upstream llama.cpp e339c7d ----
    if do_parity || !do_profile && ppl_file.is_none() {
        let prompt = "The capital of France is";
        let ids = tok.encode(prompt)?;
        let expected_prompt = vec![760u32, 6511, 314, 9338, 369];
        println!("tokenizer check: {:?} (expected {:?}, match={})", ids, expected_prompt, ids == expected_prompt);

        let expected_24: Vec<u32> = vec![
            11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
            14898, 369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561,
        ];

        // Plain M=1 greedy
        q4.reset_state(&gpu)?;
        let mut plain_toks = Vec::new();
        let st_p = q4.generate_stream(&gpu, &ids, 24, None, &mut |t| {
            plain_toks.push(t);
            true
        })?;
        let plain_match = plain_toks.iter().zip(&expected_24).filter(|(a, b)| a == b).count();
        println!(
            "[plain] 24-tok parity: {plain_match}/24 | text={:?}",
            tok.decode(&plain_toks)
        );
        if plain_match < 24 {
            println!("  got : {plain_toks:?}");
            println!("  want: {expected_24:?}");
        }
        let _ = st_p;

        if q4.has_mtp && n_draft > 0 {
            q4.reset_state(&gpu)?;
            let mut mtp_toks = Vec::new();
            let st_m = q4.generate_stream_mtp(&gpu, &ids, 24, n_draft, &mut |t| {
                mtp_toks.push(t);
                true
            })?;
            let mtp_match = mtp_toks.iter().zip(&plain_toks).filter(|(a, b)| a == b).count();
            println!(
                "[mtp  ] 24-tok vs plain: {mtp_match}/24 | drafted={} acc={} ({:.1}%) | text={:?}",
                st_m.drafted,
                st_m.accepted,
                if st_m.drafted > 0 { 100.0 * st_m.accepted as f64 / st_m.drafted as f64 } else { 0.0 },
                tok.decode(&mtp_toks)
            );
            if mtp_match < 24 {
                println!("  mtp  : {mtp_toks:?}");
                println!("  plain: {plain_toks:?}");
            }
        }
    }

    // ---- 2. Realistic generation benchmark (same prompt as llama.cpp server baseline) ----
    if !do_profile && ppl_file.is_none() {
        let bench_prompt = "Write a clear technical explanation of how transformer attention works, covering queries, keys, values, and multi-head attention.";
        let ids = tok.encode(bench_prompt)?;
        // Plain M=1
        q4.reset_state(&gpu)?;
        let mut out_plain = Vec::new();
        let t_p = Instant::now();
        let st_p = q4.generate_stream(&gpu, &ids, n_gen, None, &mut |t| {
            out_plain.push(t);
            true
        })?;
        let dt_p = t_p.elapsed().as_secs_f64();
        let tg_p = (out_plain.len().saturating_sub(1)) as f64 / st_p.verify_secs.max(1e-9);
        let wall_p = (out_plain.len().saturating_sub(1)) as f64 / (dt_p - st_p.prefill_secs).max(1e-9);
        println!(
            "[bench plain] prompt={} tok ({:.1} t/s), gen={} tok | gpu_tg={:.2} t/s ({:.2} ms/tok) | wall_tg={:.2} t/s | ple_io={:.3}s (other={:.3}s)",
            ids.len(),
            ids.len() as f64 / st_p.prefill_secs.max(1e-9),
            out_plain.len(),
            tg_p,
            1000.0 / tg_p.max(1e-9),
            wall_p,
            q4.ple_io_secs,
            (dt_p - st_p.prefill_secs) - st_p.verify_secs - q4.ple_io_secs
        );

        if q4.has_mtp && n_draft > 0 {
            q4.reset_state(&gpu)?;
            let mut out_mtp = Vec::new();
            let t_m = Instant::now();
            let st_m = q4.generate_stream_mtp(&gpu, &ids, n_gen, n_draft, &mut |t| {
                out_mtp.push(t);
                true
            })?;
            let dt_m = t_m.elapsed().as_secs_f64();
            let gen_s = (dt_m - st_m.prefill_secs).max(1e-9);
            let wall_m = (out_mtp.len().saturating_sub(1)) as f64 / gen_s;
            let exact = out_mtp.iter().zip(&out_plain).filter(|(a, b)| a == b).count();
            println!(
                "[bench mtp  ] prompt={} tok ({:.1} t/s), gen={} tok | wall_tg={:.2} t/s ({:.2} ms/tok) | rounds={} drafted={} acc={} ({:.1}%, {:.2} tok/rnd) | draft={:.2}s verify={:.2}s commit={:.2}s | parity={}/{}",
                ids.len(),
                ids.len() as f64 / st_m.prefill_secs.max(1e-9),
                out_mtp.len(),
                wall_m,
                1000.0 / wall_m.max(1e-9),
                st_m.rounds,
                st_m.drafted,
                st_m.accepted,
                if st_m.drafted > 0 { 100.0 * st_m.accepted as f64 / st_m.drafted as f64 } else { 0.0 },
                (out_mtp.len().saturating_sub(1)) as f64 / st_m.rounds.max(1) as f64,
                st_m.draft_secs,
                st_m.verify_secs,
                st_m.inject_secs,
                exact,
                out_plain.len().min(out_mtp.len())
            );
        }
        let (hits, misses) = q4.ple_stats();
        println!(
            "PLE cache: hits={hits} misses={misses} ({:.1}% hit), last_run_ple_io={:.3}s",
            if hits + misses > 0 { 100.0 * hits as f64 / (hits + misses) as f64 } else { 0.0 },
            q4.ple_io_secs
        );
    }

    // ---- 3. Isolated per-category GPU profiler ----
    if do_profile {
        q4.reset_state(&gpu)?;
        q4.profile_categories(&gpu, 760, prof_pos)?;
    }

    // ---- 4. Perplexity validation (--ppl <file>) ----
    if let Some(ref fpath) = ppl_file {
        let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
        let mut ids = tok.encode(&text)?;
        let limit = (ctx as usize - 1).min(flag_u64("--max-tokens", 512) as usize);
        ids.truncate(limit + 1);
        q4.reset_state(&gpu)?;
        let mut nll = 0.0f64;
        let mut n_tok = 0usize;
        let mut top1_hits = 0usize;
        for pos in 0..ids.len() - 1 {
            let (pred, logits, _) = q4.step_logits(&gpu, ids[pos], pos as u32)?;
            let target = ids[pos + 1] as usize;
            if pred as usize == target {
                top1_hits += 1;
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_l as f64 + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln();
            nll += lse - logits[target] as f64;
            n_tok += 1;
        }
        println!(
            "PPL ({fpath}, {n_tok} tok): ppl={:.4}, avg_nll={:.4}, top1={:.2}%",
            (nll / n_tok as f64).exp(),
            nll / n_tok as f64,
            100.0 * top1_hits as f64 / n_tok as f64
        );
    }

    Ok(())
}
