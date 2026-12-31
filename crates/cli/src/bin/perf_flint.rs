//! Benchmark, parity, NIAH, and prefix-cache harness for RecursiveSI Flint (`flint`, 39.8B / 2.5B active)
//! across both native CUDA (`TP=1` & PCIe `TP=2`) and Vulkan.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_cuda(
    model_path: &Path,
    dflash_path: Option<&Path>,
    no_draft: bool,
    verify_dflash_parity: bool,
    tp_size: usize,
    devices_spec: Option<&str>,
    peer_spec: Option<&cuda::cluster::PeerSpec>,
    ctx: usize,
    chunk: usize,
    iters: usize,
    prompt_len: usize,
    prompt_text: &str,
    do_prefill_parity: bool,
    do_prefix_test: bool,
    do_niah: bool,
    ppl_file: Option<String>,
    max_ppl_toks: usize,
) -> Result<()> {
    let t0 = Instant::now();
    let g = gguf::Gguf::open(model_path)?;
    let sc_path = model_path.with_extension("qsc");
    let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let sc = match sidecar::Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g) && s.header().align >= sc_align => s,
        _ => {
            println!("building sidecar {} (align {sc_align}) ...", sc_path.display());
            let ts = Instant::now();
            let h = sidecar::build(&g, &sc_path, sc_align)?;
            println!("built sidecar: {} tensors in {:.1}s", h.tensors.len(), ts.elapsed().as_secs_f64());
            sidecar::Sidecar::open(&sc_path)?
        }
    };
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let resolved_df = if no_draft || tp_size > 2 {
        None
    } else if let Some(p) = dflash_path {
        Some(p.to_path_buf())
    } else {
        cuda::dflash::discover_dflash_gguf(model_path, None)
    };
    let mut eng = if let Some(peer) = peer_spec {
        cuda::CudaEngine::open_flint_cluster(model_path, resolved_df.as_deref(), ctx, chunk, peer)?
    } else {
        let mut e = cuda::CudaEngine::open_flint_from_loaded(&g, &sc, ctx, chunk, tp_size, devices_spec)?;
        if let Some(ref df_p) = resolved_df {
            e.attach_dflash(df_p, &g, &sc)?;
        }
        e
    };
    let vram_gib = eng.vram_used_bytes() as f64 / (1u64 << 30) as f64;
    println!(
        "loaded flint CUDA ({}) | ctx={} chunk={} | max_rank_VRAM={:.2} GiB in {:.2}s",
        eng.backend_summary(),
        eng.slot_ctx_cap(),
        eng.chunk(),
        vram_gib,
        t0.elapsed().as_secs_f64()
    );

    if verify_dflash_parity {
        anyhow::ensure!(eng.has_dflash(), "--verify-dflash-parity requires a loaded DFlash drafter");
        let prompts = [
            ("code", "<|user|>Write a clean Rust implementation of a ring buffer with push, pop, and unit tests.<|assistant|><think></think>"),
            ("json", "<|user|>Emit a compact JSON array of 6 GPU server specifications with fields model, vram_gb, tdp_w, and arch.<|assistant|><think></think>"),
            ("prose", "<|user|>Explain in three concise paragraphs how sliding-window attention and Mixture-of-Experts reduce KV and bandwidth costs.<|assistant|><think></think>"),
        ];
        // Run DFlash passes first, then drop `eng` before opening the plain reference engine so 16 GiB cards don't OOM.
        let mut df_runs = Vec::with_capacity(prompts.len());
        for (label, ptxt) in prompts {
            let pids = tok.encode(ptxt)?;
            eng.reset()?;
            let tw_df = Instant::now();
            let (df_out, st_df) = eng.generate_stream(&pids, iters, None, &mut |_| true)?;
            let df_dec_s = (tw_df.elapsed().as_secs_f64() - st_df.prefill_secs).max(1e-9);
            df_runs.push((label, pids, df_out, st_df, df_dec_s));
        }
        drop(eng);
        let mut ref_eng = if let Some(peer) = peer_spec {
            cuda::CudaEngine::open_flint_cluster(model_path, None, ctx, chunk, peer)?
        } else {
            cuda::CudaEngine::open_flint_from_loaded(&g, &sc, ctx, chunk, tp_size, devices_spec)?
        };
        for (label, pids, df_out, st_df, df_dec_s) in df_runs {
            ref_eng.reset()?;
            let tw_ref = Instant::now();
            let (ref_out, st_ref) = ref_eng.generate_stream(&pids, iters, None, &mut |_| true)?;
            let ref_dec_s = (tw_ref.elapsed().as_secs_f64() - st_ref.prefill_secs).max(1e-9);

            let matches = ref_out.iter().zip(&df_out).take_while(|(a, b)| a == b).count();
            let dec_n = df_out.len().saturating_sub(1).max(1);
            println!(
                "DFlash parity [{label}]: exact={matches}/{} | acc={}/{} ({:.2} tok/round) | plain={:.2} t/s -> dflash={:.2} t/s ({:.2}x)",
                ref_out.len(),
                st_df.accepted,
                st_df.drafted,
                dec_n as f64 / st_df.rounds.max(1) as f64,
                dec_n as f64 / ref_dec_s,
                dec_n as f64 / df_dec_s,
                ref_dec_s / df_dec_s,
            );
            anyhow::ensure!(
                ref_out == df_out,
                "Flint DFlash greedy parity mismatch on {label} at token {matches}: ref={:?} vs dflash={:?}",
                ref_out.get(matches),
                df_out.get(matches),
            );
        }
        return Ok(());
    }

    if do_niah {
        let target_len = prompt_len.max(4096);
        let needle = " [ARCHIVE RECORD 7741: The secret project passphrase is AMBER-QUARTZ-94812.] ";
        let hay_unit = "Standard engineering log entry: thermal telemetry nominal, memory channels balanced, compute queues drained cleanly without stalls. ";
        let prefix = "<|user|>Read the long archive log below and answer the question at the end.\n\n";
        let suffix = "\n\nWhat is the exact secret project passphrase mentioned in ARCHIVE RECORD 7741? Reply with only the passphrase.<|assistant|><think></think>";
        let hay_toks = tok.encode(hay_unit)?;
        let n_hay_half = (target_len / 2) / hay_toks.len().max(1);
        let mut text = String::from(prefix);
        for _ in 0..n_hay_half { text.push_str(hay_unit); }
        text.push_str(needle);
        for _ in 0..n_hay_half { text.push_str(hay_unit); }
        text.push_str(suffix);
        let ids = tok.encode(&text)?;

        eng.reset()?;
        let tw0 = Instant::now();
        let (out_ids, st) = eng.generate_stream(&ids, iters.min(32), None, &mut |t| t != tok.eos())?;
        let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
        let dec_toks = out_ids.len().saturating_sub(1);
        let ans = tok.decode(&out_ids).unwrap_or_default();
        let ok = ans.contains("AMBER-QUARTZ-94812");
        println!(
            "NIAH CUDA ({} toks, {}): pass={} | pf {:.2}s ({:.1} tok/s) | dec {:.2} t/s | VRAM={:.2} GiB | ans={:?}",
            ids.len(),
            eng.device_summary(),
            ok,
            st.prefill_secs,
            ids.len() as f64 / st.prefill_secs.max(1e-9),
            if dec_toks > 0 { dec_toks as f64 / wall_dec } else { 0.0 },
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            ans.trim()
        );
        if !ok { anyhow::bail!("NIAH failed: {ans:?}"); }
        return Ok(());
    }

    if do_prefill_parity {
        let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
        let mut long_ids = Vec::with_capacity(prompt_len.max(64));
        while long_ids.len() < prompt_len.max(64) {
            long_ids.extend_from_slice(&base_ids);
        }
        long_ids.truncate(prompt_len.max(64));
        eng.reset()?;
        let mut s_toks = Vec::new();
        let mut nt = 0u32;
        for (i, &t) in long_ids.iter().enumerate() {
            nt = eng.step_m1(t, i)?;
        }
        for i in 0..16 {
            s_toks.push(nt);
            if i + 1 < 16 {
                nt = eng.step_m1(nt, long_ids.len() + i)?;
            }
        }
        eng.reset()?;
        let t_pf = Instant::now();
        let mut nt2 = eng.prefill(&long_ids, false)?;
        let pf_s = t_pf.elapsed().as_secs_f64();
        let mut p_toks = Vec::new();
        for i in 0..16 {
            p_toks.push(nt2);
            if i + 1 < 16 {
                nt2 = eng.step_m1(nt2, long_ids.len() + i)?;
            }
        }
        let matches = s_toks.iter().zip(&p_toks).filter(|(a, b)| a == b).count();
        println!("prefill-vs-step parity (pp{}): {}/16 exact (pf {:.1} t/s)", long_ids.len(), matches, long_ids.len() as f64 / pf_s);
        return Ok(());
    }

    if do_prefix_test {
        let filler = tok.encode("In software systems engineering, caching intermediate representations avoids redundant computation across multi-turn sessions. ")?;
        let plen = prompt_len.max(1024);
        let mut base = tok.encode("<|user|>Read this technical background carefully.\n")?;
        while base.len() < plen { base.extend_from_slice(&filler); }
        base.truncate(plen);
        let q1 = tok.encode("\nSummarize the topic in five words.<|assistant|><think></think>")?;
        let q2 = tok.encode("<|user|>Now repeat the single most important technical term from your summary.<|assistant|><think></think>")?;
        let mut p1 = base.clone(); p1.extend_from_slice(&q1);

        eng.reset()?;
        let (_, st1) = eng.generate_stream(&p1, 4, None, &mut |_| true)?;
        let mut p2 = p1.clone();
        p2.extend_from_slice(&q2);
        let hit = eng.restore_prefix_or_reset(&p2, false)?;
        let (cached_out, st_hit) = eng.generate_stream(&p2[hit..], 16, None, &mut |_| true)?;

        eng.reset()?;
        let (cold_out, st_cold) = eng.generate_stream(&p2, 16, None, &mut |_| true)?;
        let eq = cached_out.iter().zip(&cold_out).filter(|(a, b)| a == b).count();
        println!(
            "prefix-cache test (len {} -> hit {} [{:.1}%]): cold pf {:.1} ms | cached pf {:.1} ms ({:.1}x faster TTFT) | turn1 pf {:.1} ms | parity {}/16",
            p2.len(),
            hit,
            100.0 * hit as f64 / p2.len() as f64,
            st_cold.prefill_secs * 1e3,
            st_hit.prefill_secs * 1e3,
            st_cold.prefill_secs / st_hit.prefill_secs.max(1e-6),
            st1.prefill_secs * 1e3,
            eq
        );
        return Ok(());
    }

    if let Some(ref fpath) = ppl_file {
        let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
        let mut ids = tok.encode(&text)?;
        let limit = (ctx - 1).min(max_ppl_toks);
        ids.truncate(limit + 1);
        eng.reset()?;
        let mut nll = 0.0f64;
        let mut n_tok = 0usize;
        let mut top1_hits = 0usize;
        for pos in 0..ids.len() - 1 {
            let (pred, logits) = eng.step_logits(ids[pos], pos)?;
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
            "PPL CUDA ({fpath}, {n_tok} tok, {}): ppl={:.4}, avg_nll={:.4}, top1={:.2}%",
            eng.device_summary(),
            (nll / n_tok as f64).exp(),
            nll / n_tok as f64,
            100.0 * top1_hits as f64 / n_tok as f64
        );
        return Ok(());
    }

    // Standard prompt benchmark (pp + tg)
    let ids: Vec<u32> = if prompt_len > 0 {
        let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
        let mut v = Vec::with_capacity(prompt_len);
        while v.len() < prompt_len { v.extend_from_slice(&base_ids); }
        v.truncate(prompt_len);
        v
    } else {
        tok.encode(prompt_text)?
    };
    eng.reset()?;
    let _ = eng.generate_stream(&ids[..ids.len().min(16)], 4, None, &mut |_| true)?; // warmup

    eng.reset()?;
    let tw0 = Instant::now();
    let (out_ids, st) = eng.generate_stream(&ids, iters, None, &mut |_| true)?;
    let wall_s = tw0.elapsed().as_secs_f64();
    let dec_toks = out_ids.len().saturating_sub(1);
    let wall_dec = (wall_s - st.prefill_secs).max(1e-9);
    println!(
        "Flint CUDA ({}): prompt={} tok -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | spec rounds={} acc={}/{} | VRAM={:.2} GiB",
        eng.device_summary(),
        ids.len(),
        ids.len() as f64 / st.prefill_secs.max(1e-9),
        st.prefill_secs * 1e3,
        iters,
        dec_toks as f64 / wall_dec,
        1e3 * wall_dec / dec_toks.max(1) as f64,
        st.rounds,
        st.accepted,
        st.drafted,
        eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );
    if prompt_len == 0 {
        println!("out_ids ({}): {:?}", out_ids.len(), &out_ids[..out_ids.len().min(32)]);
        println!("text: {:?}", tok.decode(&out_ids).unwrap_or_default());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag_u = |name: &str, def: usize| -> usize {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(def)
    };
    let flag_s = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };
    let has = |name: &str| args.iter().any(|a| a == name);

    let model_path = PathBuf::from(flag_s("--model").unwrap_or_else(|| {
        "models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf".into()
    }));
    let ctx = flag_u("--ctx", 4096) as u32;
    let iters = flag_u("--iters", 64);
    let prompt_len = flag_u("--prompt-len", 0);
    let prompt_text = flag_s("--prompt").unwrap_or_else(|| "The capital of France is".into());
    let do_prefill_parity = has("--prefill-parity");
    let do_prefix_test = has("--prefix-test");
    let do_niah = has("--niah");
    let ppl_file = flag_s("--ppl");
    let max_ppl = flag_u("--max-tokens", 512);
    let peer_raw = flag_s("--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let tp_size = if peer_raw.is_some() {
        let t = flag_u("--tp", 2);
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        flag_u("--tp", 1).max(1)
    };
    let devices_spec = flag_s("--devices");
    let batch_b = flag_u("--batch", 0);
    if batch_b > 1 {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_SLOTS", batch_b.to_string()) };
    }

    let use_cuda = {
        #[cfg(feature = "cuda")]
        {
            !cfg!(feature = "vulkan") || tp_size > 1 || cuda::runtime::has_cuda_gpu()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    };

    let dflash_opt = flag_s("--dflash").map(PathBuf::from);
    let no_draft = has("--no-draft");
    let verify_dflash_parity = has("--verify-dflash-parity");
    let _ = (&dflash_opt, no_draft, verify_dflash_parity);
    anyhow::ensure!(!(has("--verify-pair") && has("--verify-four")), "choose one verification width");
    let verify = has("--verify-pair") || has("--verify-four");
    anyhow::ensure!(!has("--adaptive") || verify, "--adaptive requires --verify-pair or --verify-four");
    anyhow::ensure!(!verify || has("--dflash"), "--verify-pair/--verify-four require --dflash");
    if has("--dflash") {
        anyhow::ensure!(flag_s("--dflash").is_some_and(|s| !s.starts_with("--")), "--dflash requires a draft GGUF path");
        anyhow::ensure!(
            batch_b <= 1 && (if use_cuda { tp_size <= 2 } else { tp_size == 1 }),
            "Flint DFlash2 requires single-slot execution (TP=1..2 on CUDA, TP=1 on Vulkan)"
        );
        if !use_cuda {
            anyhow::ensure!(cfg!(target_os = "linux"), "Flint DFlash2 probe requires single-slot Linux Vulkan");
            anyhow::ensure!(prompt_len == 0 && !do_niah && !do_prefix_test && !do_prefill_parity && ppl_file.is_none()
                && !has("--dense-override") && std::env::var_os("FLINT_DENSE_OVERRIDE").is_none()
                && !has("--prediction-file") && !has("--profile-decode"), "--dflash is a standalone probe; use --prompt and --iters");
        } else {
            anyhow::ensure!(!verify, "--verify-pair/--verify-four are Vulkan-only probes; CUDA verifies full block-8");
        }
    }
    if use_cuda {
        #[cfg(feature = "cuda")]
        {
            let peer_spec = peer_raw
                .as_deref()
                .map(cuda::cluster::PeerSpec::parse)
                .transpose()?;
            if peer_spec.is_some()
                && std::env::var("LUNATIC_PEER_BIN").ok().map_or(true, |v| v.trim().is_empty())
            {
                if let Ok(exe) = std::env::current_exe() {
                    let sib = exe.with_file_name("lunatic-local");
                    if sib.is_file() {
                        unsafe { std::env::set_var("LUNATIC_PEER_BIN", &sib) };
                    }
                }
            }
            let local_tp = if peer_spec.is_some() { 1 } else { tp_size };
            let def_ch = cuda::runtime::default_prefill_chunk(
                tp_size,
                cuda::runtime::min_device_total_vram_bytes(local_tp, devices_spec.as_deref()),
            );
            let chunk = flag_u("--chunk", def_ch);
            return run_cuda(
                &model_path,
                dflash_opt.as_deref(),
                no_draft,
                verify_dflash_parity,
                tp_size,
                devices_spec.as_deref(),
                peer_spec.as_ref(),
                ctx as usize,
                chunk,
                iters,
                prompt_len,
                &prompt_text,
                do_prefill_parity,
                do_prefix_test,
                do_niah,
                ppl_file,
                max_ppl,
            );
        }
    }

    #[cfg(feature = "vulkan")]
    {
        let _ = (tp_size, devices_spec);
        let g = gguf::Gguf::open(&model_path)?;
        let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let gpu = vk::Gpu::new()?;
        let sc = model::weight_image::open(&g, &gpu, sc_align, 0)?;
        let dense = flag_s("--dense-override").map(PathBuf::from);
        let cfg = model::flint::FlintConfig::from_gguf(&g)?;
        let tok = tokenizer::Tokenizer::from_gguf(&g)?;
        let mut fl = if verify {
            let width = if has("--verify-four") { 4 } else { 2 };
            model::flint_gpu::FlintGpu::new_verify_probe(&g, &cfg, &sc, &gpu, ctx, width, has("--adaptive"))?
        } else {
            model::flint_gpu::FlintGpu::new_with_dense(&g, &cfg, &sc, &gpu, ctx, dense.as_deref())?
        };
        if let Some(path) = flag_s("--dflash") {
            let ids = tok.encode(&prompt_text)?;
            return fl.benchmark_dflash(&gpu, &g, &sc, Path::new(&path), &ids, iters);
        }
        if has("--profile-decode") {
            let ids = tok.encode(&prompt_text)?;
            return fl.profile_decode(&gpu, *ids.first().context("empty prompt")?, 0);
        }

        if do_niah {
            let target_len = prompt_len.max(4096);
            let needle = " [ARCHIVE RECORD 7741: The secret project passphrase is AMBER-QUARTZ-94812.] ";
            let hay_unit = "Standard engineering log entry: thermal telemetry nominal, memory channels balanced, compute queues drained cleanly without stalls. ";
            let prefix = "<|user|>Read the long archive log below and answer the question at the end.\n\n";
            let suffix = "\n\nWhat is the exact secret project passphrase mentioned in ARCHIVE RECORD 7741? Reply with only the passphrase.<|assistant|><think></think>";
            let hay_toks = tok.encode(hay_unit)?;
            let n_hay_half = (target_len / 2) / hay_toks.len().max(1);
            let mut text = String::from(prefix);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(needle);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(suffix);
            let ids = tok.encode(&text)?;
            fl.reset_state();
            let mut out_ids = Vec::new();
            let (pf_s, dec_s, emitted) = fl.generate_stream(&gpu, &ids, iters.min(32).max(8), None, &mut |t| {
                out_ids.push(t);
                true
            })?;
            let ans = tok.decode(&out_ids).unwrap_or_default();
            let ok = ans.contains("AMBER-QUARTZ-94812");
            println!(
                "NIAH Metal ({toks} toks): pass={ok} | pf {pf_s:.2}s ({pf_tps:.1} tok/s) | dec {dec_tps:.2} t/s | ans={ans:?}",
                toks = ids.len(),
                pf_tps = ids.len() as f64 / pf_s.max(1e-9),
                dec_tps = emitted.saturating_sub(1) as f64 / dec_s.max(1e-9),
            );
            if !ok { anyhow::bail!("NIAH failed: {ans:?}"); }
            return Ok(());
        }

        if do_prefill_parity {
            let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut long_ids = Vec::with_capacity(prompt_len.max(64));
            while long_ids.len() < prompt_len.max(64) { long_ids.extend_from_slice(&base_ids); }
            long_ids.truncate(prompt_len.max(64));
            fl.reset_state();
            let mut s_toks = Vec::new();
            let mut nt = 0u32;
            for (i, &t) in long_ids.iter().enumerate() {
                nt = fl.step(&gpu, t, i as u32)?.0;
            }
            for i in 0..16 {
                s_toks.push(nt);
                if i + 1 < 16 {
                    nt = fl.step(&gpu, nt, (long_ids.len() + i) as u32)?.0;
                }
            }
            fl.reset_state();
            let t_pf = Instant::now();
            let mut nt2 = fl.prefill_fast(&gpu, &long_ids)?.0;
            let pf_s = t_pf.elapsed().as_secs_f64();
            let mut p_toks = Vec::new();
            for i in 0..16 {
                p_toks.push(nt2);
                if i + 1 < 16 {
                    nt2 = fl.step(&gpu, nt2, (long_ids.len() + i) as u32)?.0;
                }
            }
            let matches = s_toks.iter().zip(&p_toks).filter(|(a, b)| a == b).count();
            println!(
                "prefill-vs-step parity (pp{}): {}/16 exact (pf {:.1} t/s)",
                long_ids.len(),
                matches,
                long_ids.len() as f64 / pf_s.max(1e-9)
            );
            return Ok(());
        }

        if do_prefix_test {
            let filler = tok.encode("In software systems engineering, caching intermediate representations avoids redundant computation across multi-turn sessions. ")?;
            let plen = prompt_len.max(1024);
            let mut base = tok.encode("<|user|>Read this technical background carefully.\n")?;
            while base.len() < plen { base.extend_from_slice(&filler); }
            base.truncate(plen);
            let q1 = tok.encode("\nSummarize the topic in five words.<|assistant|><think></think>")?;
            let q2 = tok.encode("<|user|>Now repeat the single most important technical term from your summary.<|assistant|><think></think>")?;
            let mut p1 = base.clone();
            p1.extend_from_slice(&q1);
            let mut p2 = p1.clone();
            p2.extend_from_slice(&q2);

            // Turn 1: prime the GPU-resident prefix cache for `p1` and snapshot the SWA ring.
            fl.reset_state();
            let t1 = Instant::now();
            let _ = fl.prime_prefix(&gpu, &p1)?;
            let t1_pf_ms = t1.elapsed().as_secs_f64() * 1e3;

            // Turn 2: restore the longest matching prefix, prefill only the suffix.
            let hit = fl.restore_prefix_or_reset(&gpu, &p2)?;
            let mut cached_out = Vec::new();
            let (pf_hit, _dec_hit, _) = fl.generate_stream(&gpu, &p2[hit..], 16, None, &mut |t| {
                cached_out.push(t);
                true
            })?;

            // Cold reference: full prefill of `p2` from a clean state.
            fl.reset_state();
            let mut cold_out = Vec::new();
            let (pf_cold, _dec_cold, _) = fl.generate_stream(&gpu, &p2, 16, None, &mut |t| {
                cold_out.push(t);
                true
            })?;
            let eq = cached_out.iter().zip(&cold_out).filter(|(a, b)| a == b).count();
            println!(
                "prefix-cache test (len {} -> hit {} [{:.1}%]): cold pf {:.1} ms | cached pf {:.1} ms ({:.1}x faster TTFT) | turn1 pf {:.1} ms | parity {}/16",
                p2.len(),
                hit,
                100.0 * hit as f64 / p2.len() as f64,
                pf_cold * 1e3,
                pf_hit * 1e3,
                pf_cold / pf_hit.max(1e-6),
                t1_pf_ms,
                eq
            );
            return Ok(());
        }

        if let Some(ref fpath) = ppl_file {
            let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
            let mut ids = tok.encode(&text)?;
            let limit = (ctx as usize - 1).min(max_ppl);
            ids.truncate(limit + 1);
            fl.reset_state();
            let mut nll = 0.0f64;
            let mut n_tok = 0usize;
            let mut top1_hits = 0usize;
            for pos in 0..ids.len() - 1 {
                let (pred, logits, _) = fl.step_logits(&gpu, ids[pos], pos as u32)?;
                if pos == 0 && std::env::var("LUNATIC_DEBUG_LOGITS").is_ok() {
                    let mn = logits.iter().copied().fold(f32::INFINITY, f32::min);
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let nz = logits.iter().filter(|v| **v != 0.0).count();
                    let nfin = logits.iter().filter(|v| v.is_finite()).count();
                    println!("DEBUG logits pos0: min={mn} max={mx} nonzero={nz}/{} finite={nfin} argmax={pred}", logits.len());
                }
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
                "PPL Metal ({fpath}, {n_tok} tok): ppl={:.4}, avg_nll={:.4}, top1={:.2}%",
                (nll / n_tok as f64).exp(),
                nll / n_tok as f64,
                100.0 * top1_hits as f64 / n_tok as f64
            );
            return Ok(());
        }

        if batch_b > 1 {
            let p_ids = tok.encode(&prompt_text)?;
            let slots: Vec<usize> = (0..batch_b).collect();
            let mut cur_toks = vec![0u32; batch_b];
            for (pi, &pt) in p_ids.iter().enumerate() {
                let toks_in = vec![pt; batch_b];
                let pos_in = vec![pi as u32; batch_b];
                let (preds, _) = fl.step_batch(&gpu, &slots, &toks_in, &pos_in)?;
                cur_toks = preds;
            }
            let mut outs: Vec<Vec<u32>> = (0..batch_b).map(|b| vec![cur_toks[b]]).collect();
            let mut gpu_s = 0.0f64;
            let tw0 = Instant::now();
            for step_i in 0..iters.saturating_sub(1) {
                let pos_in = vec![(p_ids.len() + step_i) as u32; batch_b];
                let (preds, s) = fl.step_batch(&gpu, &slots, &cur_toks, &pos_in)?;
                gpu_s += s;
                cur_toks = preds;
                for b in 0..batch_b {
                    outs[b].push(cur_toks[b]);
                }
            }
            let wall_s = tw0.elapsed().as_secs_f64();
            let tot_toks = batch_b * iters.saturating_sub(1);
            let all_eq = outs.iter().all(|o| o == &outs[0]);
            println!(
                "Flint batch c={batch_b} ({tot_toks} tok): GPU {:.2} tok/s ({:.2} ms/step) | wall {:.2} tok/s | slot_parity={} | sample={:?}",
                tot_toks as f64 / gpu_s,
                gpu_s * 1e3 / iters.saturating_sub(1) as f64,
                tot_toks as f64 / wall_s,
                all_eq,
                tok.decode(&outs[0]).unwrap_or_default()
            );
            return Ok(());
        }
        let ids: Vec<u32> = if prompt_len > 0 {
            let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut v = Vec::with_capacity(prompt_len);
            while v.len() < prompt_len { v.extend_from_slice(&base_ids); }
            v.truncate(prompt_len);
            v
        } else {
            tok.encode(&prompt_text)?
        };
        // Warmup (16-token prefill + 4 decode steps), then timed run.
        fl.reset_state();
        let _ = fl.generate_stream(&gpu, &ids[..ids.len().min(16)], 4, None, &mut |_| true)?;
        fl.reset_state();
        let prediction = flag_s("--prediction-file").map(|path| -> Result<_> {
            let text = std::fs::read_to_string(&path).context("read prediction file")?;
            Ok(tok.encode(&text)?)
        }).transpose()?;
        fl.set_prediction_tokens(prediction.as_deref());
        let mut out_ids = Vec::new();
        // Metal 3 reports GPU timestamps, while Metal 4 includes the event wait.
        // Time first-to-last token delivery separately for comparable throughput.
        let mut first = None;
        let mut wall_s = 0.0;
        let (pf_s, dec_s, emitted) = fl.generate_stream(&gpu, &ids, iters, None, &mut |t| {
            let now = Instant::now();
            wall_s = now.duration_since(*first.get_or_insert(now)).as_secs_f64();
            out_ids.push(t);
            true
        })?;
        let spec = fl.last_spec;
        if has("--spec-stats") || has("--spec-check") {
            println!("spec: passes={} accepted={}/{} ({:.1}%) widest={}",
                spec.passes, spec.accepted, spec.drafted,
                100.0 * spec.accepted as f64 / spec.drafted.max(1) as f64, spec.widest);
        }
        println!(
            "Flint Metal/Vulkan: pp{} -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | wall={:.2} t/s | text={:?}",
            ids.len(),
            ids.len() as f64 / pf_s.max(1e-9),
            pf_s * 1e3,
            emitted,
            emitted.saturating_sub(1) as f64 / dec_s.max(1e-9),
            dec_s * 1e3 / emitted.saturating_sub(1).max(1) as f64,
            emitted.saturating_sub(1) as f64 / wall_s.max(1e-9),
            tok.decode(&out_ids)
        );
        if has("--spec-check") {
            anyhow::ensure!(spec.accepted > 0, "no accepted drafts to check");
            // Same prefill as generate_stream, but no drafting during reference decode.
            fl.reset_state();
            let mut next = if ids.len() >= 8 && std::env::var_os("FLINT_NO_PREFILL").is_none() {
                fl.prefill_fast(&gpu, &ids)?.0
            } else {
                let mut next = 0;
                for (i, &t) in ids.iter().enumerate() { next = fl.step(&gpu, t, i as u32)?.0; }
                next
            };
            for (i, &t) in out_ids.iter().enumerate() {
                anyhow::ensure!(t == next, "spec divergence at token {i}: got {t}, scalar {next}");
                if i + 1 < emitted { next = fl.step(&gpu, t, (ids.len() + i) as u32)?.0; }
            }
            println!("spec vs scalar: {emitted}/{emitted} exact");

            // Stop the sink during an edit and check that the next request can
            // restore only the consumed inputs, not the uncommitted draft tail.
            let stop = emitted.min(40);
            if ids.len() + stop > 16 {
                fl.reset_state();
                fl.set_prediction_tokens(prediction.as_deref());
                let mut replay = ids.clone();
                fl.generate_stream(&gpu, &ids, iters, None, &mut |t| {
                    replay.push(t);
                    replay.len() < ids.len() + stop
                })?;
                let hit = fl.restore_prefix_or_reset(&gpu, &replay)?;
                anyhow::ensure!(hit + 1 == replay.len(), "unexpected cached prefix: {hit} of {}", replay.len());
                println!("early-stop prefix: {hit} tokens restored");
            }
        }
        return Ok(());
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (model_path, ctx, iters, prompt_len, prompt_text, do_prefill_parity, do_prefix_test, do_niah, ppl_file, max_ppl, tp_size, devices_spec);
        anyhow::bail!("perf_flint requires `--features cuda` or `--features vulkan`")
    }
}
