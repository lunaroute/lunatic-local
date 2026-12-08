//! Benchmark, parity check, and GPU profiler for RecursiveSI Flint (`flint`, 39.8B / 2.5B active).

use anyhow::Result;
use gguf::Gguf;
use model::flint::FlintConfig;
use model::flint_gpu::FlintGpu;
use sidecar::Sidecar;
use std::path::PathBuf;
use std::time::Instant;
use tokenizer::Tokenizer;
use vk::Gpu;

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
        "/home/eran/work/lunatic-qwen-intel/models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf".into()
    }));
    let ctx = flag_u("--ctx", 4096) as u32;
    let iters = flag_u("--iters", 64);
    let prompt_len = flag_u("--prompt-len", 0);
    let prompt_text = flag_s("--prompt").unwrap_or_else(|| "The capital of France is".into());
    let do_profile = has("--profile");
    let do_prefill_parity = has("--prefill-parity");
    let do_prefix_test = has("--prefix-test");
    let do_niah = has("--niah");
    let do_debug = has("--debug");
    let batch_b = flag_u("--batch", 0);
    if batch_b > 1 {
        std::env::set_var("LUNATIC_SLOTS", batch_b.to_string());
    }

    let t0 = Instant::now();
    let g = Gguf::open(&model_path)?;
    let sc_path = model_path.with_extension("qsc");
    let sc = match Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g) => s,
        _ => {
            println!("building sidecar {} ...", sc_path.display());
            let ts = Instant::now();
            let h = sidecar::build(&g, &sc_path, 4096)?;
            println!("built sidecar: {} tensors in {:.1}s", h.tensors.len(), ts.elapsed().as_secs_f64());
            Sidecar::open(&sc_path)?
        }
    };
    let cfg = FlintConfig::from_gguf(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let gpu = Gpu::new()?;
    let mut fl = FlintGpu::new(&g, &cfg, &sc, &gpu, ctx)?;
    println!(
        "loaded {} in {:.2}s | {}L ({} SWA-{} + {} Global) | {} exp (top-{}) | kv={} | ctx={} | {} decode steps",
        model_path.file_name().unwrap_or_default().to_string_lossy(),
        t0.elapsed().as_secs_f64(),
        cfg.n_layer,
        cfg.n_swa_layers(),
        cfg.n_swa,
        cfg.n_global_layers(),
        cfg.n_expert,
        cfg.n_expert_used,
        if fl.kv_q8 { "q8_0" } else { "f16" },
        fl.ctx,
        fl.num_steps()
    );

    if batch_b > 1 {
        let p_ids = tok.encode(&prompt_text)?;
        let slots: Vec<usize> = (0..batch_b).collect();
        let mut cur_toks = vec![0u32; batch_b];
        // Prefill all B slots in lockstep via `step_batch` (tests exact multi-slot KV isolation!)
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
        // Warm up clocks on a tiny prompt first
        fl.reset_state();
        let _ = fl.generate_stream(&gpu, &tok.encode("<|user|>hi<|assistant|>")?, 4, None, &mut |_| true)?;
        fl.reset_state();
        let mut out_ids = Vec::new();
        let tw0 = Instant::now();
        let (pf_s, dec_gpu_s, emitted) = fl.generate_stream(&gpu, &ids, iters.min(32), None, &mut |t| {
            if t == tok.eos() { return false; }
            out_ids.push(t);
            true
        })?;
        let wall_dec = (tw0.elapsed().as_secs_f64() - pf_s).max(1e-9);
        let dec_toks = emitted.saturating_sub(1);
        let ans = tok.decode(&out_ids).unwrap_or_default();
        let ok = ans.contains("AMBER-QUARTZ-94812");
        println!(
            "NIAH ({} toks, ctx={}, kv={}): pass={} | pf {:.3}s ({:.1} tok/s) | dec GPU {:.2} t/s wall {:.2} t/s | ans={:?}",
            ids.len(),
            fl.ctx,
            if fl.kv_q8 { "q8_0" } else { "f16" },
            ok,
            pf_s,
            ids.len() as f64 / pf_s,
            if dec_toks > 0 { dec_toks as f64 / dec_gpu_s } else { 0.0 },
            if dec_toks > 0 { dec_toks as f64 / wall_dec } else { 0.0 },
            ans.trim()
        );
        if !ok { anyhow::bail!("NIAH failed: {ans:?}"); }
        return Ok(());
    }

    if do_debug {
        let ids: Vec<u32> = if prompt_len > 0 {
            let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut v = Vec::with_capacity(prompt_len);
            while v.len() < prompt_len { v.extend_from_slice(&base_ids); }
            v.truncate(prompt_len);
            v
        } else {
            tok.encode(&prompt_text)?
        };
        fl.debug_prefill(&gpu, &ids)?;
        return Ok(());
    }

    if do_prefill_parity {
        let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
        let mut long_ids = Vec::with_capacity(prompt_len.max(64));
        while long_ids.len() < prompt_len.max(64) {
            long_ids.extend_from_slice(&base_ids);
        }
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
        let mut p_toks = Vec::new();
        let (mut nt2, pf_s) = fl.prefill_fast(&gpu, &long_ids)?;
        for i in 0..16 {
            p_toks.push(nt2);
            if i + 1 < 16 {
                nt2 = fl.step(&gpu, nt2, (long_ids.len() + i) as u32)?.0;
            }
        }
        let matches = s_toks.iter().zip(&p_toks).filter(|(a, b)| a == b).count();
        println!("prefill-vs-step parity (pp{}): {}/16 exact (pf {:.1} t/s)", long_ids.len(), matches, long_ids.len() as f64 / pf_s);
        println!("  step   : {:?}", s_toks);
        println!("  prefill: {:?}", p_toks);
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

        // Turn 1 cold (saves slot 0 right after p1 prefill, and slot 1 after decode)
        fl.reset_state();
        let mut t1_out = Vec::new();
        let (t1_pf, _, _) = fl.generate_stream(&gpu, &p1, 4, None, &mut |t| { t1_out.push(t); true })?;
        // Turn 2: exact shared prefill prefix `p1` + follow-up `q2` -> hits slot 0 (100% identical KV to cold!)
        let mut p2 = p1.clone();
        p2.extend_from_slice(&q2);
        let hit = fl.restore_prefix_or_reset(&gpu, &p2)?;
        let mut cached_out = Vec::new();
        let (hit_pf, _, _) = fl.generate_stream(&gpu, &p2[hit..], 16, None, &mut |t| { cached_out.push(t); true })?;

        // Cold reference for exact same p2 (split at exact same boundary? No, full cold prefill!)
        fl.reset_state();
        let mut cold_out = Vec::new();
        let (cold_pf, _, _) = fl.generate_stream(&gpu, &p2, 16, None, &mut |t| { cold_out.push(t); true })?;
        let eq = cached_out.iter().zip(&cold_out).filter(|(a, b)| a == b).count();
        println!(
            "prefix-cache test (len {} -> hit {} [{:.1}%]): cold pf {:.0} ms | cached pf {:.0} ms ({:.1}x faster TTFT) | turn1 pf {:.0} ms | parity {}/16",
            p2.len(), hit, 100.0 * hit as f64 / p2.len() as f64, cold_pf * 1e3, hit_pf * 1e3, cold_pf / hit_pf.max(1e-6), t1_pf * 1e3, eq
        );
        println!("  cached: {:?}", tok.decode(&cached_out));
        println!("  cold  : {:?}", tok.decode(&cold_out));
        return Ok(());
    }

    // Warm up Arc B390 GPU clocks!
    fl.reset_state();
    let warm_ids = tok.encode(&prompt_text)?;
    let _ = fl.generate_stream(&gpu, &warm_ids, 8, None, &mut |_| true)?;

    if do_profile {
        fl.reset_state();
        let _ = fl.prefill_fast(&gpu, &vec![warm_ids[0]; prompt_len.max(64)])?;
        fl.profile_decode(&gpu, warm_ids[0], prompt_len.max(64) as u32)?;
        fl.profile_prefill(&gpu, 0, prompt_len.max(512).min(2048))?;
        return Ok(());
    }

    let prompt_ids: Vec<u32> = if prompt_len > 0 {
        let seed = tok.encode("The quick brown fox jumps over the lazy dog while engineers optimize GPU compute shaders for modern graphics architectures. ")?;
        let mut v = Vec::with_capacity(prompt_len);
        while v.len() < prompt_len { v.extend_from_slice(&seed); }
        v.truncate(prompt_len);
        v
    } else {
        tok.encode(&prompt_text)?
    };

    fl.reset_state();
    let mut out_ids = Vec::with_capacity(iters);
    let tw0 = Instant::now();
    let (pf_s, dec_gpu_s, emitted) = fl.generate_stream(&gpu, &prompt_ids, iters, None, &mut |t| {
        out_ids.push(t);
        true
    })?;
    let wall_dec = (tw0.elapsed().as_secs_f64() - pf_s).max(1e-9);
    let dec_toks = emitted.saturating_sub(1);
    println!("prompt ({} toks): {:?}", prompt_ids.len(), &prompt_ids[..prompt_ids.len().min(16)]);
    println!(
        "prefill: {:6} toks in {:.3}s = {:7.1} tok/s",
        prompt_ids.len(),
        pf_s,
        prompt_ids.len() as f64 / pf_s
    );
    if dec_toks > 0 {
        println!(
            "decode : {:6} toks | GPU {:.2} ms/tok ({:.2} tok/s) | wall {:.2} ms/tok ({:.2} tok/s)",
            dec_toks,
            dec_gpu_s * 1e3 / dec_toks as f64,
            dec_toks as f64 / dec_gpu_s,
            wall_dec * 1e3 / dec_toks as f64,
            dec_toks as f64 / wall_dec
        );
    }
    if prompt_len == 0 {
        println!("out_ids: {:?}", out_ids);
        println!("text   : {:?}", tok.decode(&out_ids));
    }
    Ok(())
}
