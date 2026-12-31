//! Benchmark, CPU-parity, and DFlash-2 speculative decoding harness for Meta Muse Glimmer 1.5 (`muse-glimmer`).

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_glimmer is the Linux CUDA/Vulkan harness; on macOS use `lunatic-local bench` / `serve`");
}

#[cfg(all(not(target_os = "macos"), not(any(feature = "cuda", feature = "vulkan"))))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_glimmer requires `--features cuda` or `--features vulkan`");
}

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use cuda::glimmer_hf::{
        discover_glimmer_drafter_any, is_glimmer_hf_dir, open_glimmer_drafter_any, open_or_build_glimmer_hf_cache,
    };
    use cuda::{CudaSampleCfg, GlimmerCuda};
    use gguf::Gguf;
    use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
    use sidecar::Sidecar;
    use std::path::PathBuf;
    use std::time::Instant;
    use tokenizer::Tokenizer;

    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| -> Option<String> {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .filter(|v| !v.starts_with("--"))
            .cloned()
    };
    let has = |k: &str| args.iter().any(|a| a == k);

    if has("--kv-q8") {
        // Set before spawning any worker threads.
        unsafe { std::env::set_var("LUNATIC_GLIMMER_KV_Q8", "1") };
    }

    let model_path = PathBuf::from(
        get("--model").unwrap_or_else(|| "models/Muse-Glimmer-1.5-30B-NVFP4.gguf".into()),
    );
    let bf16 = has("--bf16");
    let kv_bf16 = has("--kv-bf16");
    let no_draft = has("--no-draft");
    let do_sampled = has("--sampled");
    let verify_spec = has("--verify-spec-parity");
    let do_prefix_test = has("--prefix-test");
    let has_niah = has("--niah");
    let pp: usize = get("--pp").and_then(|s| s.parse().ok()).unwrap_or(0);
    let n_gen: usize = get("--n-gen").and_then(|s| s.parse().ok()).unwrap_or(128);
    let niah_len: Option<usize> = if has_niah {
        Some(
            get("--niah")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| if pp > 0 { pp } else { 32_768 }),
        )
    } else {
        None
    };

    let mut ctx: usize = get("--ctx").and_then(|s| s.parse().ok()).unwrap_or(32_768);
    if let Some(nl) = niah_len {
        ctx = ctx.max(nl + n_gen.max(64) + 512);
    }
    if do_prefix_test {
        ctx = ctx.max(pp.max(4096) + 512);
    }
    let chunk: usize = get("--chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(cuda::glimmer::GLIMMER_DEFAULT_CHUNK_LARGE_VRAM);
    let n_draft: usize = if no_draft {
        0
    } else {
        get("--n-draft").and_then(|s| s.parse().ok()).unwrap_or(15)
    };
    let explicit_dflash = get("--dflash").or_else(|| get("--draft")).map(PathBuf::from);
    let prompt = get("--prompt").unwrap_or_else(|| "Write a complete Python LRU cache with type hints and unit tests.".into());
    let ctx_sweep = get("--context-sweep");
    let decode_at_ctx = get("--decode-at-ctx");
    if let Some(ref dc_csv) = decode_at_ctx {
        let max_dc = dc_csv
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        if max_dc > 0 {
            ctx = ctx.max(max_dc + n_gen.max(64) + 512);
        }
    }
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
    let tp = if peer_spec.is_some() {
        let t = get("--tp").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(2);
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        get("--tp").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(1)
    };

    let sample_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 64,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let sample_seed = 42u64;
    let sample_opt = do_sampled.then_some((&sample_cfg, sample_seed));

    let t0 = Instant::now();
    let is_hf_dir = model_path.is_dir();
    let (g, sc, tok) = if is_hf_dir {
        anyhow::ensure!(
            is_glimmer_hf_dir(&model_path),
            "{} is not a Muse Glimmer HF checkpoint directory",
            model_path.display()
        );
        let tok = Tokenizer::from_hf_dir(&model_path)?;
        let (g, sc) = open_or_build_glimmer_hf_cache(&model_path, bf16)?;
        (g, sc, tok)
    } else {
        let g = Gguf::open(&model_path).with_context(|| format!("open {}", model_path.display()))?;
        if cuda::glimmer_q4k::prefer_q4k(&g, tp, get("--devices").as_deref())?
            && (tp > 1
                || (ctx_sweep.is_none()
                    && decode_at_ctx.is_none()
                    && !verify_spec
                    && !do_prefix_test
                    && niah_len.is_none()
                    && !do_sampled))
        {
            anyhow::ensure!(ctx_sweep.is_none() && decode_at_ctx.is_none(), "--context-sweep / --decode-at-ctx requires TP=1");
            drop(g);
            return lunatic_local::glimmer_bench_cuda::run();
        }
        let tok = Tokenizer::from_gguf(&g)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = match Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
            _ => {
                eprintln!("Building sidecar {} ...", sc_path.display());
                let ts = Instant::now();
                let h = sidecar::build(&g, &sc_path, 4096)?;
                eprintln!("Built sidecar: {} tensors in {:.1}s", h.tensors.len(), ts.elapsed().as_secs_f64());
                Sidecar::open(&sc_path)?
            }
        };
        (g, sc, tok)
    };
    let cfg = GlimmerConfig::from_gguf(&g)?;

    let df_loaded = if n_draft > 0 || verify_spec {
        if let Some(df_path) = discover_glimmer_drafter_any(&model_path, explicit_dflash.as_deref()) {
            let pair = open_glimmer_drafter_any(&df_path, bf16)?;
            eprintln!("Discovered DFlash-2 drafter: {}", df_path.display());
            Some(pair)
        } else {
            None
        }
    } else {
        None
    };

    let init_n_draft = if verify_spec && n_draft == 0 { 15 } else { n_draft };
    let mut eng = if let Some(ref peer) = peer_spec {
        let ord = get("--devices")
            .as_deref()
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<usize>().ok());
        GlimmerCuda::open_cluster(
            peer,
            &model_path,
            bf16,
            &g,
            &sc,
            ctx,
            chunk,
            kv_bf16,
            df_loaded.as_ref().map(|(dg, dsc)| (dg, dsc)),
            init_n_draft,
            ord,
        )?
    } else {
        let mut e = GlimmerCuda::open_with_tp(
            &g,
            &sc,
            ctx,
            chunk,
            kv_bf16,
            df_loaded.as_ref().map(|(dg, dsc)| (dg, dsc)),
            init_n_draft,
            tp,
            get("--devices").as_deref(),
        )?;
        if is_hf_dir {
            e.load_hf_input_scales(&model_path);
        }
        e
    };
    eprintln!(
        "Loaded {} in {:.2}s | ctx={} chunk={} VRAM={:.2} GiB",
        eng.backend_summary(),
        t0.elapsed().as_secs_f64(),
        eng.ctx_cap(),
        chunk,
        eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    if has("--gpu-parity") {
        let test_toks = [200000u32, 9906, 11, 1268];
        eng.reset()?;
        let (pf_log, _) = eng.eval_logits(&test_toks)?;
        eng.reset()?;
        let mut dec_log = Vec::new();
        for (i, &t) in test_toks.iter().enumerate() {
            dec_log = eng.step_logits(t, i)?.1;
        }
        let max_pf = pf_log.iter().zip(&dec_log).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let pf_top = pf_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let dec_top = dec_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        eprintln!("  prefill vs decode ({} toks): max_abs={max_pf:.5} | pf_top={pf_top} dec_top={dec_top}", test_toks.len());

        let blk64: [u32; 64] = [
            200000, 9906, 11, 1268, 527, 499, 30, 198,
            40, 1097, 264, 15228, 315, 279, 1917, 13,
            358, 1097, 3885, 389, 264, 4221, 828, 315,
            279, 1887, 323, 1202, 11478, 369, 499, 13,
            200000, 9906, 11, 1268, 527, 499, 30, 198,
            40, 1097, 264, 15228, 315, 279, 1917, 13,
            358, 1097, 3885, 389, 264, 4221, 828, 315,
            279, 1887, 323, 1202, 11478, 369, 499, 13,
        ];
        eng.reset()?;
        let mut d_ids = Vec::with_capacity(64);
        for (i, &t) in blk64.iter().enumerate() {
            d_ids.push(eng.step_m1(t, i)?);
        }

        eng.reset()?;
        let v16 = eng.verify_block_check_n(&blk64[..16])?;
        let m16 = v16.iter().zip(&d_ids[..16]).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block16 vs decode: {m16}/16 exact argmax matches");
        anyhow::ensure!(m16 == 16, "verify_block16 mismatch: {v16:?} vs {:?}", &d_ids[..16]);

        eng.reset()?;
        let v32 = eng.verify_block_check_n(&blk64[..32])?;
        let m32 = v32.iter().zip(&d_ids[..32]).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block32 vs decode: {m32}/32 exact argmax matches");
        anyhow::ensure!(m32 == 32, "verify_block32 mismatch: {v32:?} vs {:?}", &d_ids[..32]);

        eng.reset()?;
        let v64 = eng.verify_block_check_n(&blk64)?;
        let m64 = v64.iter().zip(&d_ids).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block64 vs decode: {m64}/64 exact argmax matches");
        anyhow::ensure!(m64 == 64, "verify_block64 mismatch: {v64:?} vs {d_ids:?}");
        return Ok(());
    }

    if has("--parity") {
        anyhow::ensure!(!is_hf_dir, "--parity CPU GGUF oracle requires a standalone .gguf file (use --gpu-parity on HF dirs)");
        let test_toks = [200000u32, 9906, 11, 1268];
        let mut cpu = GlimmerCpu::new(cfg.clone());
        eng.reset()?;
        for (i, &t) in test_toks.iter().enumerate() {
            let c_log = cpu.step(&g, t)?;
            let (_, g_log) = eng.step_logits(t, i)?;
            let max_abs = c_log.iter().zip(&g_log).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let c_top = c_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let g_top = g_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            eprintln!("  step {i} (tok={t}): max_abs={max_abs:.5} | cpu_top={c_top} | gpu_top={g_top}");
        }
        return Ok(());
    }

    if verify_spec {
        anyhow::ensure!(
            eng.has_draft(),
            "--verify-spec-parity requires a DFlash-2 drafter (auto-discovered or --dflash <path>)"
        );
        let prompts: [(&str, &str); 3] = [
            (
                "json",
                "Return a valid JSON array of 8 planets with keys name, type, mass_earth, and moons.",
            ),
            (
                "code",
                "Write a complete Python LRU cache class using OrderedDict with type hints and unit tests.",
            ),
            (
                "math",
                "Derive the closed-form sum of the first n squares 1^2 + 2^2 + ... + n^2 by mathematical induction.",
            ),
        ];
        let spec_nd = eng.n_draft();
        let prev_suf = std::env::var("LUNATIC_SUFFIX").ok();
        let modes: Vec<(&str, Option<(&CudaSampleCfg, u64)>)> = if do_sampled {
            vec![("sampled(T=0.6,k=64,p=0.95,seed=42)", Some((&sample_cfg, sample_seed)))]
        } else {
            vec![
                ("greedy(T=0)", None),
                ("sampled(T=0.6,k=64,p=0.95,seed=42)", Some((&sample_cfg, sample_seed))),
            ]
        };
        for (mode_label, mode_sample) in modes {
            println!("=== Speculative Parity [{mode_label}] (n_gen={n_gen}, n_draft={spec_nd}) ===");
            for (tag, raw_p) in &prompts {
                let rendered = serve::Engine::render_chat_glimmer_effort(
                    None,
                    &[("user".into(), (*raw_p).into())],
                    Some("none"),
                );
                let ids = tok.encode(&rendered)?;

                // 1. Plain `--no-draft` (`M = 1`, `LUNATIC_SUFFIX=0`) baseline
                eng.set_n_draft(0);
                unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
                eng.reset()?;
                let _ = eng.chat_stream_with_prediction(&ids[..ids.len().min(16)], 2, mode_sample, None, &[], &mut |_| true)?;
                eng.reset()?;
                let mut plain_ttft = 0.0f64;
                let mut seen = 0usize;
                let t_p0 = Instant::now();
                let (plain_ids, _) = eng.chat_stream_with_prediction(&ids, n_gen, mode_sample, None, &[], &mut |t| {
                    seen += 1;
                    if seen == 1 {
                        plain_ttft = t_p0.elapsed().as_secs_f64();
                    }
                    t != 200001 && t != 200008
                })?;
                let plain_dec_dt = (t_p0.elapsed().as_secs_f64() - plain_ttft).max(1e-9);
                let plain_tps = plain_ids.len().saturating_sub(1) as f64 / plain_dec_dt;
                match &prev_suf {
                    Some(v) => unsafe { std::env::set_var("LUNATIC_SUFFIX", v) },
                    None => unsafe { std::env::remove_var("LUNATIC_SUFFIX") },
                }

                // 2. Speculative `DFlash-2` run
                eng.set_n_draft(spec_nd);
                eng.reset()?;
                let _ = eng.chat_stream_with_prediction(&ids[..ids.len().min(16)], 2, mode_sample, None, &[], &mut |_| true)?;
                eng.reset()?;
                let mut spec_ttft = 0.0f64;
                let mut seen_s = 0usize;
                let t_s0 = Instant::now();
                let (spec_ids, st) = eng.chat_stream_with_prediction(&ids, n_gen, mode_sample, None, &[], &mut |t| {
                    seen_s += 1;
                    if seen_s == 1 {
                        spec_ttft = t_s0.elapsed().as_secs_f64();
                    }
                    t != 200001 && t != 200008
                })?;
                let spec_dec_dt = (t_s0.elapsed().as_secs_f64() - spec_ttft).max(1e-9);
                let spec_dec_n = spec_ids.len().saturating_sub(1);
                let spec_tps = spec_dec_n as f64 / spec_dec_dt;

                let prefix_exact = spec_ids
                    .iter()
                    .zip(&plain_ids)
                    .take_while(|(a, b)| a == b)
                    .count();
                let pos_matches = spec_ids
                    .iter()
                    .zip(&plain_ids)
                    .filter(|(a, b)| a == b)
                    .count();
                let cmp_len = plain_ids.len().max(spec_ids.len());
                let acc_pct = 100.0 * st.accepted as f64 / st.drafted.max(1) as f64;
                let tok_per_rnd = (spec_dec_n as f64) / (st.rounds.max(1) as f64);
                println!(
                    "  [{tag:<4}] prefix_exact={prefix_exact}/{} (pos_match={pos_matches}/{cmp_len}) | plain={plain_tps:.2} tok/s | dflash2={spec_tps:.2} tok/s ({:.2}x) | acc={}/{} ({acc_pct:.1}%, {tok_per_rnd:.2} tok/rnd)",
                    plain_ids.len(),
                    spec_tps / plain_tps.max(1e-9),
                    st.accepted,
                    st.drafted,
                );
            }
        }
        return Ok(());
    }

    if do_prefix_test {
        let target_pfx = if pp > 0 { pp } else { 4096 };
        let header = "<|begin_of_text|><|start|>user<|message|>Read this technical system specification carefully.\n\n";
        let filler_ids = tok.encode(
            "In unified memory systems, caching attention key-value and drafter ring states across multi-turn conversations eliminates redundant prompt prefill latency. ",
        )?;
        let mut base = tok.encode(header)?;
        while base.len() < target_pfx {
            let take = (target_pfx - base.len()).min(filler_ids.len());
            base.extend_from_slice(&filler_ids[..take]);
        }
        let q1 = tok.encode("\n\nSummarize the key benefit in five words.<|eot|><|start|>assistant to=user<|message|>")?;
        let q2 = tok.encode("<|eot|><|start|>user<|message|>Now name the two cached state types mentioned above.<|eot|><|start|>assistant to=user<|message|>")?;

        let mut p1 = base;
        p1.extend_from_slice(&q1);

        // Warmup short pass
        eng.reset()?;
        let _ = eng.chat_stream_with_prediction(&p1[..32.min(p1.len())], 2, None, None, &[], &mut |_| true)?;

        // Turn 1: populate prefix cache
        eng.reset()?;
        let mut t1_ttft = 0.0f64;
        let mut seen1 = 0usize;
        let t1_start = Instant::now();
        let (t1_out, _) = eng.chat_stream_with_prediction(&p1, 4, None, None, &[], &mut |_| {
            seen1 += 1;
            if seen1 == 1 {
                t1_ttft = t1_start.elapsed().as_secs_f64();
            }
            true
        })?;

        let mut p2 = p1.clone();
        p2.extend_from_slice(&t1_out);
        p2.extend_from_slice(&q2);

        // Turn 2 (Warm prefix hit)
        let mut warm_ttft = 0.0f64;
        let mut seen_w = 0usize;
        let tw_start = Instant::now();
        let (warm_out, st_warm) = eng.chat_stream_with_prediction(&p2, 16, None, None, &[], &mut |_| {
            seen_w += 1;
            if seen_w == 1 {
                warm_ttft = tw_start.elapsed().as_secs_f64();
            }
            true
        })?;

        // Turn 2 (Cold prefill after full reset)
        eng.reset()?;
        let mut cold_ttft = 0.0f64;
        let mut seen_c = 0usize;
        let tc_start = Instant::now();
        let (cold_out, _) = eng.chat_stream_with_prediction(&p2, 16, None, None, &[], &mut |_| {
            seen_c += 1;
            if seen_c == 1 {
                cold_ttft = tc_start.elapsed().as_secs_f64();
            }
            true
        })?;

        let eq = warm_out.iter().zip(&cold_out).filter(|(a, b)| a == b).count();
        println!(
            "prefix-cache test (len {} -> hit {} [{:.1}%]): cold TTFT {:.1} ms | warm TTFT {:.1} ms ({:.1}x faster) | turn1 TTFT {:.1} ms | parity {eq}/16",
            p2.len(),
            st_warm.cached_tokens,
            100.0 * st_warm.cached_tokens as f64 / p2.len().max(1) as f64,
            cold_ttft * 1e3,
            warm_ttft * 1e3,
            cold_ttft / warm_ttft.max(1e-6),
            t1_ttft * 1e3,
        );
        return Ok(());
    }

    if let Some(target_len) = niah_len {
        let needle = " [ARCHIVE RECORD 7741: The secret project passphrase is AMBER-QUARTZ-94812.] ";
        let hay_unit = "Standard engineering log entry: thermal telemetry nominal, memory channels balanced, compute queues drained cleanly without stalls. ";
        let hay_toks = tok.encode(hay_unit)?;
        let n_hay_half = (target_len / 2) / hay_toks.len().max(1);
        let mut user_msg = String::from("Read the long archive log below and answer the question at the end.\n\n");
        for _ in 0..n_hay_half {
            user_msg.push_str(hay_unit);
        }
        user_msg.push_str(needle);
        for _ in 0..n_hay_half {
            user_msg.push_str(hay_unit);
        }
        user_msg.push_str(
            "\n\nWhat is the exact secret project passphrase mentioned in ARCHIVE RECORD 7741? Reply with only the passphrase.",
        );
        let rendered = serve::Engine::render_chat_glimmer_effort(None, &[("user".into(), user_msg)], Some("none"));
        let ids = tok.encode(&rendered)?;

        eng.reset()?;
        let _ = eng.prefill(&ids[..16.min(ids.len())])?;
        eng.reset()?;

        let max_ans = n_gen.clamp(24, 64);
        let mut ttft = 0.0f64;
        let mut seen = 0usize;
        let t_start = Instant::now();
        let (out_ids, _) = eng.chat_stream_with_prediction(&ids, max_ans, None, None, &[], &mut |t| {
            seen += 1;
            if seen == 1 {
                ttft = t_start.elapsed().as_secs_f64();
            }
            t != 200001 && t != 200008
        })?;
        let dec_dt = (t_start.elapsed().as_secs_f64() - ttft).max(1e-9);
        let dec_n = out_ids.len().saturating_sub(1);
        let ans = tok.decode(&out_ids)?;
        let ok = ans.contains("AMBER-QUARTZ-94812");
        println!(
            "NIAH CUDA ({} toks): pass={ok} | prefill {:.2}s ({:.1} tok/s) | decode {:.2} tok/s | VRAM={:.2} GiB | ans={:?}",
            ids.len(),
            ttft,
            ids.len() as f64 / ttft.max(1e-9),
            if dec_n > 0 { dec_n as f64 / dec_dt } else { 0.0 },
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            ans.trim(),
        );
        anyhow::ensure!(ok, "NIAH failed at {} tokens: {ans:?}", ids.len());
        return Ok(());
    }

    if let Some(dc_csv) = decode_at_ctx {
        const TOPICS: &[&str] = &[
            "Seismology", "Oceanography", "Metallurgy", "Thermodynamics", "Hydrology",
            "Acoustics", "Meteorology", "Glaciology", "Astrophysics", "Geodesy",
            "Photometry", "Tribology", "Mineralogy", "Cryogenics", "Aeronomy",
            "Limnology", "Petrology", "Magnetometry", "Barometry", "Calorimetry",
            "Spectrometry", "Radiometry", "Rheology", "Crystallography", "Volcanology",
            "Dendrochronology", "Paleoclimatology", "Interferometry", "Bathymetry", "Gravimetry",
            "Heliophysics",
        ];
        const SUBSYSTEMS: &[&str] = &[
            "transducer", "bolometer", "piezometer", "interferometer", "magnetometer",
            "thermocouple", "pyranometer", "anemometer", "gravimeter", "spectrometer",
            "clinometer", "hygrometer", "velocimeter", "accelerometer", "refractometer",
            "fluorometer", "nephelometer", "ceilometer", "lysimeter", "tensometer",
            "dilatometer", "viscometer", "polarimeter", "ellipsometer", "dosimeter",
            "fluxgate", "strain_gauge", "tiltmeter", "hydrophone",
        ];
        const VERBS: &[&str] = &[
            "calibrated", "stabilized", "attenuated", "compensated", "modulated",
            "sampled", "integrated", "filtered", "rectified", "linearized",
            "damped", "equalized", "isolated", "collimated", "annealed",
            "quenched", "sintered", "outgassed", "passivated", "degassed",
            "pressurized", "equilibrated", "homogenized",
        ];
        const METRICS: &[&str] = &[
            "phase_drift", "thermal_gradient", "shear_modulus", "flux_density", "salinity_index",
            "albedo_ratio", "turbidity_floor", "strain_amplitude", "viscosity_slope", "emissivity_band",
            "dielectric_loss", "refraction_angle", "harmonic_floor", "pressure_head", "vorticity_norm",
            "conductance_peak", "dispersion_rate", "attenuation_factor", "coherence_span",
        ];
        const UNITS: &[&str] = &[
            "mrad", "microtesla", "megapascal", "millikelvin", "nanowatt",
            "hectopascal", "microradian", "millisiemens", "kilojoule", "milligal",
            "picofarad", "microstrain", "millibar", "nanotesla", "decibel",
            "micrometer", "millivolt",
        ];

        let lru_rendered =
            serve::Engine::render_chat_glimmer_effort(None, &[("user".into(), prompt.clone())], Some("none"));
        let lru_ids = tok.encode(&lru_rendered)?;

        let head_str = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n# Valid recipients: \"user\".<|eot|><|start|>user<|message|>Background sensor archive (unrelated reference telemetry; ignore when answering the next turn):\n";
        let ack_str = "\n<|eot|><|start|>assistant to=user<|message|>Acknowledged.<|eot|>";
        let tail_str = format!(
            "<|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>",
            prompt.replace("<|", "< |")
        );
        let head_ids = tok.encode(head_str)?;
        let ack_ids = tok.encode(ack_str)?;
        let tail_ids = tok.encode(&tail_str)?;
        let framing_len = head_ids.len() + ack_ids.len() + tail_ids.len();

        for part in dc_csv.split(',') {
            let n_in: usize = part.trim().parse().context("parse --decode-at-ctx length")?;
            anyhow::ensure!(n_in >= 16, "--decode-at-ctx expects >= 16 tokens, got {n_in}");

            let prompt_ids: Vec<u32> = if n_in <= framing_len + 16 {
                let mut v = lru_ids.clone();
                if v.len() > n_in {
                    v.truncate(n_in);
                } else {
                    let pad = tok.encode(" Telemetry nominal.")?;
                    while v.len() < n_in {
                        let take = (n_in - v.len()).min(pad.len());
                        v.splice(1..1, pad[..take].iter().copied());
                    }
                }
                v
            } else {
                let fill_need = n_in - framing_len;
                let mut filler_ids: Vec<u32> = Vec::with_capacity(fill_need + 256);
                let mut rec_idx = 0usize;
                let mut batch_buf = String::with_capacity(8192);
                while filler_ids.len() < fill_need {
                    batch_buf.clear();
                    for _ in 0..64 {
                        let top = TOPICS[rec_idx % TOPICS.len()].trim();
                        let sub = SUBSYSTEMS[(rec_idx * 7 + 3) % SUBSYSTEMS.len()];
                        let vrb = VERBS[(rec_idx * 11 + 5) % VERBS.len()];
                        let met = METRICS[(rec_idx * 13 + 9) % METRICS.len()];
                        let uni = UNITS[(rec_idx * 17 + 2) % UNITS.len()];
                        let station = (rec_idx.wrapping_mul(7919) + 104729) % 999_983;
                        let whole = (rec_idx.wrapping_mul(6151) + 37) % 9973;
                        let frac = (rec_idx.wrapping_mul(3571) + 19) % 1000;
                        use std::fmt::Write as _;
                        let _ = writeln!(
                            batch_buf,
                            "[{top} #{station}] {sub} {vrb} {met} at {whole}.{frac:03} {uni}."
                        );
                        rec_idx += 1;
                    }
                    filler_ids.extend(tok.encode(&batch_buf)?);
                }
                filler_ids.truncate(fill_need);
                let mut out_p = Vec::with_capacity(n_in);
                out_p.extend_from_slice(&head_ids);
                out_p.extend_from_slice(&filler_ids);
                out_p.extend_from_slice(&ack_ids);
                out_p.extend_from_slice(&tail_ids);
                debug_assert_eq!(out_p.len(), n_in);
                out_p
            };

            // Warm short pass + verify/short graphs once before cold N-token timing
            eng.reset()?;
            let _ = eng.chat_stream_with_prediction(
                &lru_ids,
                18.min(n_gen.max(2)),
                sample_opt,
                None,
                &[],
                &mut |_| true,
            )?;
            eng.reset()?;

            let plain_steps = if no_draft { 64usize.max(n_gen) } else { 64usize };
            let (pf_dt, first_tok, spec_tps, spec_rnds, spec_drafted, spec_accepted, spec_dec_n) =
                if eng.has_draft() && !no_draft && n_gen > 0 {
                    let mut ttft = 0.0f64;
                    let mut seen = 0usize;
                    let t_all = Instant::now();
                    let (out, st) = eng.chat_stream_with_prediction(
                        &prompt_ids,
                        n_gen,
                        sample_opt,
                        None,
                        &[],
                        &mut |t| {
                            seen += 1;
                            if seen == 1 {
                                ttft = t_all.elapsed().as_secs_f64();
                            }
                            t != 200001 && t != 200008
                        },
                    )?;
                    let dec_dt = (t_all.elapsed().as_secs_f64() - ttft).max(1e-9);
                    let dec_n = out.len().saturating_sub(1);
                    (
                        ttft,
                        out[0],
                        dec_n as f64 / dec_dt,
                        st.rounds,
                        st.drafted,
                        st.accepted,
                        dec_n,
                    )
                } else {
                    let t_pf = Instant::now();
                    let first = eng.prefill(&prompt_ids)?;
                    let dt = t_pf.elapsed().as_secs_f64();
                    eng.save_prefix_ckpt()?;
                    (dt, first, 0.0, 0, 0, 0, 0)
                };

            // Measure steady-state plain `M = 1` (`--no-draft`) at exact `pos = n_in`
            let saved_nd = eng.n_draft();
            eng.set_n_draft(0);
            let _ = eng.prime_prefix(&prompt_ids)?;
            let w0 = eng.step_m1(first_tok, n_in)?;
            let _ = eng.step_m1(w0, n_in + 1)?;
            let _ = eng.prime_prefix(&prompt_ids)?;
            let mut cur_tok = eng.step_m1(first_tok, n_in)?;
            let t_p = Instant::now();
            for step in 1..=plain_steps {
                cur_tok = eng.step_m1(cur_tok, n_in + step)?;
            }
            let plain_dt = t_p.elapsed().as_secs_f64();
            let plain_tps = plain_steps as f64 / plain_dt.max(1e-9);
            eng.set_n_draft(saved_nd);

            let tok_per_rnd = if spec_rnds > 0 {
                spec_dec_n as f64 / spec_rnds as f64
            } else {
                1.0
            };
            let acc_pct = if spec_drafted > 0 {
                100.0 * spec_accepted as f64 / spec_drafted as f64
            } else {
                0.0
            };
            println!(
                "DECODE@CTX {:>7}: prefill={:>8.1} tok/s ({:>7.1} ms) | plain_m1={:>6.2} tok/s ({:.2} ms/tok, {plain_steps} steps) | dflash2={:>6.2} tok/s ({:.2}x, {tok_per_rnd:.2} tok/rnd, acc={spec_accepted}/{spec_drafted} [{acc_pct:.1}%], rounds={spec_rnds}) | vram={:.2} GiB",
                prompt_ids.len(),
                prompt_ids.len() as f64 / pf_dt.max(1e-9),
                pf_dt * 1000.0,
                plain_tps,
                plain_dt * 1000.0 / plain_steps as f64,
                spec_tps,
                if plain_tps > 0.0 { spec_tps / plain_tps } else { 0.0 },
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
        return Ok(());
    }

    if let Some(sweep_csv) = ctx_sweep {
        let base_ids = tok.encode("fn fibonacci(n: u64) -> u64 { if n <= 1 { return n; } let (mut a, mut b) = (0, 1); for _ in 2..=n { let c = a + b; a = b; b = c; } b }\n")?;
        for part in sweep_csv.split(',') {
            let n_in: usize = part.trim().parse().context("parse --context-sweep length")?;
            let mut prompt_ids = vec![200000u32];
            while prompt_ids.len() < n_in {
                let take = (n_in - prompt_ids.len()).min(base_ids.len());
                prompt_ids.extend_from_slice(&base_ids[..take]);
            }
            // Warmup short pass
            eng.reset()?;
            let _ = eng.prefill(&prompt_ids[..16.min(prompt_ids.len())])?;
            eng.reset()?;

            let t_pf = Instant::now();
            let first = eng.prefill(&prompt_ids)?;
            let pf_dt = t_pf.elapsed().as_secs_f64();

            // Plain M=1 decode rate at this context depth
            let saved_nd = eng.n_draft();
            eng.set_n_draft(0);
            let mut cur_tok = first;
            let plain_steps = 32usize.min(n_gen.max(1));
            let t_p = Instant::now();
            for step in 0..plain_steps {
                cur_tok = eng.step_m1(cur_tok, n_in + step)?;
            }
            let plain_dt = t_p.elapsed().as_secs_f64();
            eng.set_n_draft(saved_nd);

            // Speculative DFlash-2 decode at this context depth
            let (spec_tok_s, avg_acc) = if eng.has_draft() {
                eng.reset()?;
                let mut ttft = 0.0f64;
                let t_all = Instant::now();
                let mut seen = 0usize;
                let (out, st) = eng.chat_stream_with_prediction(&prompt_ids, n_gen, sample_opt, None, &[], &mut |_| {
                    seen += 1;
                    if seen == 1 {
                        ttft = t_all.elapsed().as_secs_f64();
                    }
                    true
                })?;
                let gen_dt = (t_all.elapsed().as_secs_f64() - ttft).max(1e-9);
                let dec_n = out.len().saturating_sub(1);
                let avg = (dec_n as f64) / (st.rounds.max(1) as f64);
                (dec_n as f64 / gen_dt, avg)
            } else {
                (0.0, 1.0)
            };

            println!(
                "CTX {:>7}: prefill={:>8.1} tok/s ({:>7.1} ms) | plain_m1={:>6.2} tok/s | dflash2={:>6.2} tok/s (avg_tok/rnd={:.2}) | vram={:.2} GiB",
                n_in,
                n_in as f64 / pf_dt,
                pf_dt * 1000.0,
                plain_steps as f64 / plain_dt,
                spec_tok_s,
                avg_acc,
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
        return Ok(());
    }

    if pp > 0 {
        let toks: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 % 5000)).collect();
        eng.reset()?;
        let _ = eng.prefill(&toks[..16.min(pp)])?;
        eng.reset()?;
        let t_pf = Instant::now();
        let _ = eng.prefill(&toks)?;
        let dt = t_pf.elapsed().as_secs_f64();
        eprintln!("PP{}: {:.2} ms ({:.1} tok/s)", pp, dt * 1000.0, pp as f64 / dt);
    }

    if n_gen > 0 {
        let rendered = serve::Engine::render_chat_glimmer_effort(None, &[("user".into(), prompt)], Some("none"));
        let ids = tok.encode(&rendered)?;
        // Warm CUDA Graphs once
        eng.reset()?;
        let _ = eng.chat_stream_with_prediction(&ids, 18.min(n_gen), sample_opt, None, &[], &mut |_| true)?;
        eng.reset()?;

        let mut ttft = 0.0f64;
        let mut seen = 0usize;
        let t_all = Instant::now();
        let (out_ids, st) = eng.chat_stream_with_prediction(&ids, n_gen, sample_opt, None, &[], &mut |t| {
            seen += 1;
            if seen == 1 {
                ttft = t_all.elapsed().as_secs_f64();
            }
            t != 200001 && t != 200008
        })?;
        let total_dt = t_all.elapsed().as_secs_f64();
        let dec_dt = (total_dt - ttft).max(1e-9);
        let dec_n = out_ids.len().saturating_sub(1);
        eprintln!(
            "\n[CUDA Glimmer{}] Prefill {} toks TTFT={:.1} ms ({:.1} tok/s) | Gen {} toks in {:.2} s = {:.2} tok/s (e2e {:.2} tok/s) | rounds={} drafted={} accepted={} ({:.2} tok/rnd)",
            if do_sampled { " T=0.6" } else { "" },
            ids.len(),
            ttft * 1000.0,
            ids.len() as f64 / ttft.max(1e-9),
            dec_n,
            dec_dt,
            dec_n as f64 / dec_dt,
            out_ids.len() as f64 / total_dt,
            st.rounds,
            st.drafted,
            st.accepted,
            (dec_n as f64) / (st.rounds.max(1) as f64),
        );
        println!("{}", tok.decode(&out_ids)?);
    }

    Ok(())
}

#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use anyhow::{Context, Result};
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use gguf::Gguf;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::flint::dequant_gguf_row;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::glimmer_gpu::{pad_df2_tree, walk_df2_tree_greedy, GlimmerGpu};
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::qwen4_dflash2_gpu::Df2DraftTree;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::qwen4_spec::{DraftPolicy, StepCosts};
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use model::qwen4_dflash2_gpu::Qwen4DFlash2Gpu;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use sidecar::Sidecar;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use std::path::PathBuf;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use std::time::Instant;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use tokenizer::Tokenizer;
#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
use vk::{Gpu, Item};

#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
    };
    let has = |k: &str| args.iter().any(|a| a == k);

    let model_path = PathBuf::from(
        get("--model").unwrap_or_else(|| "models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into()),
    );
    let ctx: u32 = get("--ctx").and_then(|s| s.parse().ok()).unwrap_or(4096);
    let n_gen: usize = get("--n-gen").and_then(|s| s.parse().ok()).unwrap_or(64);
    let pp: usize = get("--pp").and_then(|s| s.parse().ok()).unwrap_or(0);
    let prompt = get("--prompt").unwrap_or_else(|| "Write a fast Rust quicksort function.".into());
    let dflash_path = get("--dflash").map(PathBuf::from);
    let verify_n: usize = get("--verify-n").and_then(|s| s.parse().ok()).unwrap_or(8);

    let t0 = Instant::now();
    let g = Gguf::open(&model_path).with_context(|| format!("open {}", model_path.display()))?;
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let sc_path = model_path.with_extension("qsc");
    let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let sc = match Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g) && s.header().align >= sc_align => s,
        _ => {
            eprintln!("Building sidecar {} ...", sc_path.display());
            let ts = Instant::now();
            let h = sidecar::build(&g, &sc_path, sc_align)?;
            eprintln!("Built sidecar: {} tensors in {:.1}s", h.tensors.len(), ts.elapsed().as_secs_f64());
            Sidecar::open(&sc_path)?
        }
    };
    let gpu = Gpu::new()?;
    eprintln!(
        "GPU: {} | layers={} H={} FF={} Q/KV={}/{} SWA={} | KV={} | loading...",
        gpu.info(), cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_kv, cfg.n_swa,
        if std::env::var("LUNATIC_GLIMMER_KV_F16").map(|v| v == "1").unwrap_or(false) { "F16" } else { "Q8_0" }
    );
    let mut eng = GlimmerGpu::new(&g, &cfg, &sc, &gpu, ctx)?;
    eprintln!("Loaded Muse Glimmer in {:.2}s (ctx={})", t0.elapsed().as_secs_f64(), ctx);

    if has("--bw") {
        let bytes = 512u64 << 20;
        let secs = vk::probe_bw(&gpu, bytes, 65536)?;
        eprintln!("Radeon 890M raw streaming read (512 MiB): {:.2} GB/s ({:.2} ms)", (bytes as f64 / 1e9) / secs, secs * 1000.0);
        return Ok(());
    }

    if has("--gpu-parity") {
        let test_toks = [200000u32, 9906, 11, 1268];
        eng.reset();
        let pf_log = eng.prefill(&g, &gpu, &test_toks)?.to_vec();
        eng.reset();
        let mut dec_log = Vec::new();
        for &t in &test_toks {
            dec_log = eng.step(&g, &gpu, t)?.to_vec();
        }
        let max_pf = pf_log.iter().zip(dec_log.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let pf_top = pf_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let dec_top = dec_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        eprintln!("  prefill vs decode ({} toks): max_abs={max_pf:.5} | pf_top={pf_top} dec_top={dec_top}", test_toks.len());

        let blk16: [u32; 16] = [
            200000, 9906, 11, 1268, 527, 499, 30, 198,
            40, 1097, 264, 15228, 315, 279, 1917, 13,
        ];
        eng.reset();
        let v_ids = eng.verify_block16_greedy(&g, &gpu, &blk16)?;
        eng.reset();
        let mut d_ids = [0u32; 16];
        for (i, &t) in blk16.iter().enumerate() {
            d_ids[i] = eng.step_greedy(&g, &gpu, t)?;
        }
        let matches = v_ids.iter().zip(d_ids.iter()).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block16 vs decode: {matches}/16 exact argmax matches");
        if matches < 16 {
            eprintln!("    verify: {:?}", v_ids);
            eprintln!("    decode: {:?}", d_ids);
        }
        return Ok(());
    }

    if has("--parity") {
        let test_toks = [200000u32, 9906, 11, 1268];
        eprintln!("Running CPU vs GPU parity on {} tokens...", test_toks.len());
        let mut cpu = GlimmerCpu::new(cfg.clone());
        eng.reset();
        for (i, &t) in test_toks.iter().enumerate() {
            let c_log = cpu.step(&g, t)?;
            let g_log = eng.step(&g, &gpu, t)?.to_vec();
            let mut max_abs = 0.0f32;
            let mut c_best = (0usize, f32::NEG_INFINITY);
            let mut g_best = (0usize, f32::NEG_INFINITY);
            for (j, (&cv, &gv)) in c_log.iter().zip(g_log.iter()).enumerate() {
                max_abs = max_abs.max((cv - gv).abs());
                if cv > c_best.1 { c_best = (j, cv); }
                if gv > g_best.1 { g_best = (j, gv); }
            }
            eprintln!(
                "  step {i} (tok={t}): max_abs={max_abs:.5} | cpu_top={} ({:.4}) | gpu_top={} ({:.4})",
                c_best.0, c_best.1, g_best.0, g_best.1
            );
        }

        // Prefill vs decode parity
        eng.reset();
        let pf_log = eng.prefill(&g, &gpu, &test_toks)?.to_vec();
        eng.reset();
        let mut dec_log = Vec::new();
        for &t in &test_toks {
            dec_log = eng.step(&g, &gpu, t)?.to_vec();
        }
        let max_pf = pf_log.iter().zip(dec_log.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let pf_top = pf_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let dec_top = dec_log.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        eprintln!("  prefill vs decode ({} toks): max_abs={max_pf:.5} | pf_top={pf_top} dec_top={dec_top}", test_toks.len());

        // M=16 verify vs sequential decode parity
        let blk16: [u32; 16] = [
            200000, 9906, 11, 1268, 527, 499, 30, 198,
            40, 1097, 264, 15228, 315, 279, 1917, 13,
        ];
        eng.reset();
        let v_ids = eng.verify_block16_greedy(&g, &gpu, &blk16)?;
        eng.reset();
        let mut d_ids = [0u32; 16];
        for (i, &t) in blk16.iter().enumerate() {
            d_ids[i] = eng.step_greedy(&g, &gpu, t)?;
        }
        let matches = v_ids.iter().zip(d_ids.iter()).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block16 vs decode: {matches}/16 exact argmax matches");
        if matches < 16 {
            eprintln!("    verify: {:?}", v_ids);
            eprintln!("    decode: {:?}", d_ids);
        }
        return Ok(());
    }

    if pp > 0 {
        let toks: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 % 5000)).collect();
        eng.reset();
        // Warmup
        let _ = eng.prefill(&g, &gpu, &toks[..16.min(pp)])?;
        eng.reset();
        let t_pf = Instant::now();
        let _ = eng.prefill(&g, &gpu, &toks)?;
        let dt = t_pf.elapsed().as_secs_f64();
        eprintln!("PP{}: {:.2} ms ({:.1} tok/s)", pp, dt * 1000.0, pp as f64 / dt);
    }

    if has("--bench-v16") {
        let blk16 = [1000u32; 16];
        eng.reset();
        let _ = eng.verify_block16_greedy(&g, &gpu, &blk16)?;
        let iters = 10;
        let t_v = Instant::now();
        for _ in 0..iters {
            eng.set_pos(16);
            let _ = eng.verify_block16_greedy(&g, &gpu, &blk16)?;
        }
        let dt = t_v.elapsed().as_secs_f64() / iters as f64;
        eprintln!("verify_block16 (M=16): {:.2} ms/step ({:.1} tok/s @16, {:.1} tok/s @6 acc)", dt * 1000.0, 16.0 / dt, 6.0 / dt);
    }

    if let Some(df_path) = dflash_path {
        let t_df = Instant::now();
        let mut df2 = Qwen4DFlash2Gpu::open(&df_path, &g, &sc, &gpu, 256)?;
        eprintln!(
            "Loaded DFlash-2 ({}) in {:.2}s | block_size={} layers={} target_layers={:?}",
            df_path.display(), t_df.elapsed().as_secs_f64(),
            df2.cfg.block_size, df2.cfg.n_layer, df2.cfg.target_layers
        );

        eng.reset();
        df2.reset_state(&gpu)?;
        let mut ids = vec![200000u32];
        ids.extend(tok.encode(&prompt)?);
        df2.observe_tokens(&gpu, &sc, &ids)?;

        let n_taps = df2.cfg.target_layers.len();
        let h = cfg.n_embd as usize;
        let tap_row_bytes = (n_taps * h * 2) as u64;

        let t_pf = Instant::now();
        let logits = eng.prefill_with_hook(&g, &gpu, &ids, |tap_buf, chunk, start_pos| {
            let bytes = chunk as u64 * tap_row_bytes;
            gpu.run_items(&[Item::Copy(tap_buf, 0, df2.taps_buf(), 0, bytes)], 1)?;
            df2.commit_staged_taps(&gpu, chunk, start_pos)?;
            Ok(())
        })?;
        let pf_dt = t_pf.elapsed().as_secs_f64();
        let first_tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mut out_ids = vec![first_tok];
        df2.observe_tokens(&gpu, &sc, &[first_tok])?;

        // LUNATIC_GLIMMER_TREE: 0 = linear chain, 8 = 8-node tree (default), 16 = 16-node tree
        let tree_width: usize = std::env::var("LUNATIC_GLIMMER_TREE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if verify_n > 8 || eng.lm_canon == quant::Canonical::Q8 { 16 } else { 8 });
        let policy = DraftPolicy::new(StepCosts::untimed(true), false);
        let mut tree = Df2DraftTree::default();
        let mut anchor = first_tok;
        let mut anchor_emb = vec![0.0f32; h];
        let mut block = Vec::with_capacity(16);
        let mut total_steps = 0usize;
        let mut total_acc = 0usize;
        let mut t_prop = 0.0f64;
        let mut t_ver = 0.0f64;
        let mut t_com = 0.0f64;

        let t_gen = Instant::now();
        while out_ids.len() < n_gen {
            if anchor == 200001 { break; }
            dequant_gguf_row(&g, "token_embd.weight", anchor as usize, &mut anchor_emb)?;
            let old_pos = eng.pos;

            let (n_commit, emitted, bonus) = if tree_width >= 8 {
                let max_drafts = if tree_width >= 16 { 15 } else { 7 };
                let tp0 = Instant::now();
                df2.propose_tree(&gpu, anchor, &anchor_emb, old_pos, max_drafts, &policy, true, true, None, &mut tree)?;
                t_prop += tp0.elapsed().as_secs_f64();

                let tv0 = Instant::now();
                let pred_vec = if tree_width >= 16 {
                    let (t16, m16, d16) = pad_df2_tree::<16>(&tree);
                    eng.verify_tree16_greedy(&g, &gpu, &t16, &m16, &d16)?.to_vec()
                } else {
                    let (t8, m8, d8) = pad_df2_tree::<8>(&tree);
                    eng.verify_tree8_greedy(&g, &gpu, &t8, &m8, &d8)?.to_vec()
                };
                t_ver += tv0.elapsed().as_secs_f64();

                let (path, accepted_inputs, emitted, bonus) = walk_df2_tree_greedy(&tree, &pred_vec);
                let n_commit = path.len();
                let tc0 = Instant::now();
                eng.compact_tree_kv(&gpu, old_pos, &path, &accepted_inputs)?;
                let bytes = n_commit as u64 * tap_row_bytes;
                gpu.run_items(&[Item::Copy(eng.verify_tap_f16_buf(), 0, df2.taps_buf(), 0, bytes)], 1)?;
                df2.commit_staged_taps(&gpu, n_commit, old_pos)?;
                t_com += tc0.elapsed().as_secs_f64();
                (n_commit, emitted, bonus)
            } else {
                let tp0 = Instant::now();
                df2.propose_block(&gpu, anchor, &anchor_emb, old_pos, &mut block)?;
                t_prop += tp0.elapsed().as_secs_f64();

                let tv0 = Instant::now();
                let (pred_vec, max_acc) = if verify_n <= 8 {
                    let mut blk8 = [0u32; 8];
                    blk8.copy_from_slice(&block[..8]);
                    (eng.verify_block8_greedy(&g, &gpu, &blk8)?.to_vec(), 7usize)
                } else {
                    let mut blk16 = [0u32; 16];
                    blk16.copy_from_slice(&block[..16]);
                    (eng.verify_block16_greedy(&g, &gpu, &blk16)?.to_vec(), 15usize)
                };
                t_ver += tv0.elapsed().as_secs_f64();

                let mut n_acc = 0usize;
                while n_acc < max_acc && pred_vec[n_acc] == block[n_acc + 1] {
                    n_acc += 1;
                }
                let n_commit = 1 + n_acc;
                eng.set_pos(old_pos + n_commit as u32);

                let tc0 = Instant::now();
                let bytes = n_commit as u64 * tap_row_bytes;
                gpu.run_items(&[Item::Copy(eng.verify_tap_f16_buf(), 0, df2.taps_buf(), 0, bytes)], 1)?;
                df2.commit_staged_taps(&gpu, n_commit, old_pos)?;
                t_com += tc0.elapsed().as_secs_f64();

                let mut emitted = Vec::with_capacity(n_commit);
                for k in 0..n_acc { emitted.push(block[1 + k]); }
                let bonus = pred_vec[n_acc];
                emitted.push(bonus);
                (n_commit, emitted, bonus)
            };

            let mut step_emitted = Vec::with_capacity(n_commit);
            for &tk in &emitted {
                out_ids.push(tk);
                step_emitted.push(tk);
                if tk == 200001 || out_ids.len() >= n_gen { break; }
            }
            df2.observe_tokens(&gpu, &sc, &step_emitted)?;

            total_steps += 1;
            total_acc += n_commit;
            anchor = bonus;
        }
        let gen_dt = t_gen.elapsed().as_secs_f64();
        let gen_n = out_ids.len().saturating_sub(1);
        eprintln!(
            "\n[DFlash-2] Prefill {} toks in {:.1} ms ({:.1} tok/s) | Gen {} toks in {:.2} s = {:.2} tok/s | avg_accept={:.2} tok/step ({} steps) | propose={:.1}ms verify={:.1}ms commit={:.1}ms",
            ids.len(), pf_dt * 1000.0, ids.len() as f64 / pf_dt,
            gen_n, gen_dt, gen_n as f64 / gen_dt,
            total_acc as f64 / total_steps.max(1) as f64, total_steps,
            t_prop * 1000.0 / total_steps.max(1) as f64,
            t_ver * 1000.0 / total_steps.max(1) as f64,
            t_com * 1000.0 / total_steps.max(1) as f64,
        );
        println!("{}", tok.decode(&out_ids)?);
        return Ok(());
    }

    if n_gen > 0 {
        eng.reset();
        let mut ids = vec![200000u32];
        ids.extend(tok.encode(&prompt)?);
        let t_pf = Instant::now();
        let logits = eng.prefill(&g, &gpu, &ids)?;
        let pf_dt = t_pf.elapsed().as_secs_f64();
        let mut next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mut out_ids = vec![next];

        let t_dec = Instant::now();
        for _ in 1..n_gen {
            if next == 200001 { break; }
            next = eng.step_greedy(&g, &gpu, next)?;
            out_ids.push(next);
        }
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let gen_n = out_ids.len().saturating_sub(1);
        eprintln!(
            "\nPrefill {} toks in {:.1} ms ({:.1} tok/s) | Decode {} toks in {:.2} s ({:.2} tok/s, {:.1} ms/tok)",
            ids.len(), pf_dt * 1000.0, ids.len() as f64 / pf_dt,
            gen_n, dec_dt, gen_n as f64 / dec_dt, dec_dt * 1000.0 / gen_n.max(1) as f64
        );
        println!("{}", tok.decode(&out_ids)?);
    }

    Ok(())
}
