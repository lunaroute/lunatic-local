//! Benchmark, CPU-parity, and DFlash-2 speculative decoding harness for Meta Muse Glimmer 1.5 (`muse-glimmer`).

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    lunatic_local::glimmer_bench_cuda::run()
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_glimmer is the Linux Vulkan harness; on macOS use `lunatic-local glimmer`");
}

#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use anyhow::{Context, Result};
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use gguf::Gguf;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use model::flint::dequant_gguf_row;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use model::glimmer_gpu::GlimmerGpu;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use model::qwen4_dflash2_gpu::Qwen4DFlash2Gpu;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use sidecar::Sidecar;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use std::path::PathBuf;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use std::time::Instant;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use tokenizer::Tokenizer;
#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
use vk::{Gpu, Item};

#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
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
