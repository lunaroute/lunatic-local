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
    use cuda::glimmer_dflash2::discover_glimmer_dflash2;
    use cuda::GlimmerCuda;
    use gguf::Gguf;
    use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
    use sidecar::Sidecar;
    use std::path::PathBuf;
    use std::time::Instant;
    use tokenizer::Tokenizer;

    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| -> Option<String> { args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone()) };
    let has = |k: &str| args.iter().any(|a| a == k);

    let model_path = PathBuf::from(
        get("--model").unwrap_or_else(|| "models/Muse-Glimmer-1.5-30B-NVFP4.gguf".into()),
    );
    let ctx: usize = get("--ctx").and_then(|s| s.parse().ok()).unwrap_or(32_768);
    let chunk: usize = get("--chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(cuda::glimmer::GLIMMER_DEFAULT_CHUNK_LARGE_VRAM);
    let n_gen: usize = get("--n-gen").and_then(|s| s.parse().ok()).unwrap_or(128);
    let pp: usize = get("--pp").and_then(|s| s.parse().ok()).unwrap_or(0);
    let kv_bf16 = has("--kv-bf16");
    let no_draft = has("--no-draft");
    let n_draft: usize = if no_draft {
        0
    } else {
        get("--n-draft").and_then(|s| s.parse().ok()).unwrap_or(15)
    };
    let explicit_dflash = get("--dflash").or_else(|| get("--draft")).map(PathBuf::from);
    let prompt = get("--prompt").unwrap_or_else(|| "Write a complete Python LRU cache with type hints and unit tests.".into());
    let ctx_sweep = get("--context-sweep");

    let t0 = Instant::now();
    let g = Gguf::open(&model_path).with_context(|| format!("open {}", model_path.display()))?;
    let tp = get("--tp").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(1);
    if cuda::glimmer_q4k::prefer_q4k(&g, tp, get("--devices").as_deref())?
        && (tp > 1 || ctx_sweep.is_none())
    {
        anyhow::ensure!(ctx_sweep.is_none(), "--context-sweep requires TP=1");
        drop(g);
        return lunatic_local::glimmer_bench_cuda::run();
    }
    let cfg = GlimmerConfig::from_gguf(&g)?;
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

    let df_loaded = if n_draft > 0 {
        if let Some(df_path) = discover_glimmer_dflash2(&model_path, explicit_dflash.as_deref()) {
            let dg = Gguf::open(&df_path)?;
            let dsc_path = df_path.with_extension("qsc");
            let dsc = match Sidecar::open(&dsc_path) {
                Ok(s) if !s.needs_rebuild(&dg) && s.header().align >= 4096 => s,
                _ => {
                    eprintln!("Building DFlash-2 sidecar {} ...", dsc_path.display());
                    sidecar::build(&dg, &dsc_path, 4096)?;
                    Sidecar::open(&dsc_path)?
                }
            };
            eprintln!("Discovered DFlash-2 drafter: {}", df_path.display());
            Some((dg, dsc))
        } else {
            None
        }
    } else {
        None
    };

    let mut eng = GlimmerCuda::open_with_tp(
        &g,
        &sc,
        ctx,
        chunk,
        kv_bf16,
        df_loaded.as_ref().map(|(dg, dsc)| (dg, dsc)),
        n_draft,
        tp,
        get("--devices").as_deref(),
    )?;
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

        let blk16: [u32; 16] = [
            200000, 9906, 11, 1268, 527, 499, 30, 198,
            40, 1097, 264, 15228, 315, 279, 1917, 13,
        ];
        eng.reset()?;
        let v_ids = eng.verify_block_check(&blk16)?;
        eng.reset()?;
        let mut d_ids = Vec::with_capacity(16);
        for (i, &t) in blk16.iter().enumerate() {
            d_ids.push(eng.step_m1(t, i)?);
        }
        let matches = v_ids.iter().zip(&d_ids).filter(|(a, b)| a == b).count();
        eprintln!("  verify_block16 vs decode: {matches}/16 exact argmax matches");
        anyhow::ensure!(matches == 16, "verify_block16 mismatch: {v_ids:?} vs {d_ids:?}");
        return Ok(());
    }

    if has("--parity") {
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
                let (out, st) = eng.chat_stream_with_prediction(&prompt_ids, n_gen, None, None, &[], &mut |_| {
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
        let _ = eng.chat_stream_with_prediction(&ids, 18.min(n_gen), None, None, &[], &mut |_| true)?;
        eng.reset()?;

        let mut ttft = 0.0f64;
        let mut seen = 0usize;
        let t_all = Instant::now();
        let (out_ids, st) = eng.chat_stream_with_prediction(&ids, n_gen, None, None, &[], &mut |t| {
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
            "\n[CUDA Glimmer] Prefill {} toks TTFT={:.1} ms ({:.1} tok/s) | Gen {} toks in {:.2} s = {:.2} tok/s (e2e {:.2} tok/s) | rounds={} drafted={} accepted={} ({:.2} tok/rnd)",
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
use model::glimmer_gpu::GlimmerGpu;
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
            let tp0 = Instant::now();
            df2.propose_block(&gpu, anchor, &anchor_emb, eng.pos, &mut block)?;
            t_prop += tp0.elapsed().as_secs_f64();

            let old_pos = eng.pos;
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

            let mut step_emitted = Vec::with_capacity(n_commit);
            for k in 0..n_acc {
                let tk = block[1 + k];
                out_ids.push(tk);
                step_emitted.push(tk);
                if tk == 200001 || out_ids.len() >= n_gen { break; }
            }
            let bonus = pred_vec[n_acc];
            if out_ids.len() < n_gen && out_ids.last().copied() != Some(200001) {
                out_ids.push(bonus);
                step_emitted.push(bonus);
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
