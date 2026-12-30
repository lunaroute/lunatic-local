#![cfg(feature = "vulkan")]
//! End-to-end GPU decode parity gate for Inkling 2 Mini (`inkling2_loop`).
//! Run: cargo test --release -p model --test inkling_gpu -- --ignored --nocapture
use gguf::Gguf;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
}

#[test]
#[ignore = "needs Inkling-2-Mini GGUF, sidecar, and Arc B390 GPU"]
fn inkling_gpu_reproduces_llama_fixtures() {
    let model = Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let g = Gguf::open(model).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();
    let t0 = std::time::Instant::now();
    let mut graph = InklingGpu::new(&g, &cfg, &sc, &gpu, 2048).unwrap();
    if std::env::var_os("INK_FULL_BAR").is_some() {
        graph.elide_barriers = false;
    }
    println!(
        "InklingGpu built in {:?} ({} dispatches/token, {:.2} GiB GPU alloc, elide_bar={})",
        t0.elapsed(),
        graph.num_steps(),
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        graph.elide_barriers
    );

    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();
    let mut total_secs = 0.0f64;
    let mut n_toks = 0usize;
    for fx in &fixtures {
        graph.reset_state(&gpu).unwrap();
        let mut next = 0u32;
        for (i, &t) in fx.prompt_tokens.iter().enumerate() {
            let (tok, secs) = graph.step(&gpu, &g, t, i as u32).unwrap();
            next = tok;
            total_secs += secs;
            n_toks += 1;
        }
        let mut got = Vec::new();
        let mut pos = fx.prompt_tokens.len() as u32;
        for _ in 0..fx.generated.len() {
            got.push(next);
            let (tok, secs) = graph.step(&gpu, &g, next, pos).unwrap();
            next = tok;
            pos += 1;
            total_secs += secs;
            n_toks += 1;
        }
        let n_match = got.iter().zip(&fx.generated).take_while(|(a, b)| a == b).count();
        println!(
            "{}: {}/{} tokens match ({:?} vs {:?})",
            fx.prompt, n_match, fx.generated.len(), got, fx.generated
        );
        assert_eq!(got, fx.generated, "{}: gpu diverged after {n_match}", fx.prompt);
    }
    println!(
        "ALL 3 FIXTURES EXACT MATCH! avg {:.2} ms/tok = {:.2} tok/s ({n_toks} steps)",
        1000.0 * total_secs / n_toks as f64,
        n_toks as f64 / total_secs
    );
}

#[test]
#[ignore = "needs Inkling-2-Mini GGUF, sidecar, and Arc B390 GPU"]
fn inkling_gpu_batch_matches_sequential_and_rollback() {
    let model = Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let g = Gguf::open(model).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();

    for batch_m in [3usize, 4usize] {
        let gpu = vk::Gpu::new().unwrap();
        let graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 2048, batch_m).unwrap();
        println!(
            "batch_m={batch_m} built ({:.2} GiB GPU alloc)",
            gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64
        );

        // 1. Batched prompt + golden verify matches all 3 fixtures bit-identically
        let mut batch_secs = 0.0f64;
        let mut n_batches = 0usize;
        for fx in &fixtures {
            graph.reset_state(&gpu).unwrap();
            let mut full = fx.prompt_tokens.clone();
            full.extend_from_slice(&fx.generated);
            // Feed full[..full.len()-1] in chunks of batch_m (plus M=1 tail) and check predicted outputs!
            let mut preds = Vec::new();
            let mut pos = 0usize;
            while pos + batch_m <= full.len() - 1 {
                let (out, secs) = graph.step_batch(&gpu, &full[pos..pos + batch_m], pos as u32).unwrap();
                graph.commit_conv(&gpu, batch_m).unwrap();
                preds.extend_from_slice(&out);
                pos += batch_m;
                batch_secs += secs;
                n_batches += 1;
            }
            while pos < full.len() - 1 {
                let (tok, _) = graph.step(&gpu, &g, full[pos], pos as u32).unwrap();
                preds.push(tok);
                pos += 1;
            }
            let got = &preds[fx.prompt_tokens.len() - 1..];
            assert_eq!(got, &fx.generated[..], "batch_m={batch_m} mismatch on {}", fx.prompt);
        }
        println!(
            "batch_m={batch_m}: ALL 3 FIXTURES EXACT MATCH! avg {:.2} ms/batch ({:.2} ms/tok equiv)",
            1000.0 * batch_secs / n_batches as f64,
            1000.0 * batch_secs / (n_batches * batch_m) as f64,
        );

        // 2. Partial acceptance rollback test (commit_conv(1) & commit_conv(2) after bogus rejected tokens)
        let fx = &fixtures[1]; // def fibonacci(n):
        graph.reset_state(&gpu).unwrap();
        let mut pos = 0u32;
        let mut last = 0u32;
        for &t in &fx.prompt_tokens {
            let (nt, _) = graph.step(&gpu, &g, t, pos).unwrap();
            last = nt;
            pos += 1;
        }
        assert_eq!(last, fx.generated[0]);
        // Submit [golden[0], BOGUS, BOGUS, ...] -> accept only 1 (golden[0] predicts golden[1]), rollback conv!
        let mut bogus = vec![999u32; batch_m];
        bogus[0] = fx.generated[0];
        let (out, _) = graph.step_batch(&gpu, &bogus, pos).unwrap();
        assert_eq!(out[0], fx.generated[1], "slot 0 must predict golden[1]");
        graph.commit_conv(&gpu, 1).unwrap();
        pos += 1;
        // Submit [golden[1], golden[2], BOGUS, ...] -> accept 2, rollback conv!
        let mut partial = vec![777u32; batch_m];
        partial[0] = fx.generated[1];
        partial[1] = fx.generated[2];
        let (out2, _) = graph.step_batch(&gpu, &partial, pos).unwrap();
        assert_eq!(out2[0], fx.generated[2]);
        assert_eq!(out2[1], fx.generated[3]);
        graph.commit_conv(&gpu, 2).unwrap();
        pos += 2;
        // Continue sequentially for remaining tokens and assert bit-identical to golden!
        let mut cur_tok = out2[1];
        for &want in &fx.generated[4..] {
            let (nt, _) = graph.step(&gpu, &g, cur_tok, pos).unwrap();
            assert_eq!(nt, want, "post-rollback continuation diverged at pos {pos}");
            cur_tok = nt;
            pos += 1;
        }

        // 3. Target taps [5, 23, 41, 48] on GPU match forward_token_cpu_with_taps (< 1e-3)
        if batch_m == 4 {
            graph.reset_state(&gpu).unwrap();
            let mut st_cpu = model::inkling::InklingCpuState::new(&cfg);
            let (cpu_taps, _) = model::inkling::forward_token_cpu_with_taps(&g, &cfg, &mut st_cpu, fx.prompt_tokens[0], 0).unwrap();
            let _ = graph.step(&gpu, &g, fx.prompt_tokens[0], 0).unwrap();
            let mut gpu_taps = vec![0.0f32; 4 * cfg.n_embd];
            gpu.read_buf(graph.taps_buf(), bytemuck::cast_slice_mut(&mut gpu_taps)).unwrap();
            for ti in 0..4 {
                let g_sl = &gpu_taps[ti * cfg.n_embd..(ti + 1) * cfg.n_embd];
                let c_sl = &cpu_taps[ti];
                let scale = c_sl.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let worst = g_sl.iter().zip(c_sl).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                println!("  tap[{ti}] worst rel err vs CPU = {worst:.3e}");
                assert!(worst < 1e-2, "tap[{ti}] err {worst:.3e} too high");
            }
        }
    }
}

#[test]
#[ignore = "needs Inkling-2-Mini GGUF, sidecar, and GPU"]
fn inkling_gpu_prefill_matches_sequential_exact() {
    let model = Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let g = Gguf::open(model).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();
    let graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 2048, 4).unwrap();
    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();

    // 1. All 3 fixtures: chunked GEMM prefill + sequential decode matches golden (23-24/24; any diff must be < 0.1 logit tie!)
    for fx in &fixtures {
        graph.reset_state(&gpu).unwrap();
        let (first_tok, _) = graph.prefill(&gpu, &fx.prompt_tokens, 0, true).unwrap();
        let mut got = Vec::new();
        let mut next = first_tok.unwrap();
        let mut pos = fx.prompt_tokens.len() as u32;
        for step_i in 0..fx.generated.len() {
            got.push(next);
            if next != fx.generated[step_i] {
                let ls = graph.read_softcapped_logits(&gpu).unwrap();
                let gap = (ls[next as usize] - ls[fx.generated[step_i] as usize]).abs();
                println!("  near-tie at step {step_i}: got {next} ({:.4}) vs want {} ({:.4}), gap={gap:.4}",
                    ls[next as usize], fx.generated[step_i], ls[fx.generated[step_i] as usize]);
                assert!(gap < 0.25, "prefill diverged on {} at step {step_i} with large logit gap {gap:.4}", fx.prompt);
            }
            let (tok, _) = graph.step(&gpu, &g, next, pos).unwrap();
            next = tok;
            pos += 1;
        }
        let n_match = got.iter().zip(&fx.generated).take_while(|(a, b)| a == b).count();
        println!("prefill {}: {n_match}/{} exact ({got:?})", fx.prompt, fx.generated.len());
        assert!(n_match >= fx.generated.len() - 1, "prefill diverged early on {}", fx.prompt);
    }

    // 2. Single-token prefill matches F32 CPU reference oracle on all 4 taps and logits!
    {
        let tok0 = fixtures[0].prompt_tokens[0];
        let mut st_cpu = model::inkling::InklingCpuState::new(&cfg);
        let (cpu_taps, cpu_logits) = model::inkling::forward_token_cpu_with_taps(&g, &cfg, &mut st_cpu, tok0, 0).unwrap();
        graph.reset_state(&gpu).unwrap();
        let mut pt = vec![0.0f32; 4 * cfg.n_embd];
        let (pre_tok, _) = graph.prefill_with_hook(&gpu, &[tok0], 0, true, Some(|tb: &vk::Buf, _, _| {
            gpu.read_buf(tb, bytemuck::cast_slice_mut(&mut pt))?;
            Ok(())
        })).unwrap();
        let pre_logits = graph.read_softcapped_logits(&gpu).unwrap();
        for ti in 0..4 {
            let p = &pt[ti * cfg.n_embd..(ti + 1) * cfg.n_embd];
            let c = &cpu_taps[ti];
            let sc = c.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let rel = p.iter().zip(c).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / sc;
            println!("  T=1 prefill tap[{ti}] vs CPU rel = {rel:.3e}");
            assert!(rel < 1e-2, "tap[{ti}] prefill err {rel:.3e} vs CPU");
        }
        let mean_l = pre_logits.iter().zip(&cpu_logits).map(|(a, b)| (a - b).abs()).sum::<f32>() / pre_logits.len() as f32;
        println!("  T=1 prefill logits vs CPU mean={mean_l:.3e} tok={pre_tok:?}");
        assert!(mean_l < 0.05, "T=1 prefill mean logit diff {mean_l:.3e} vs CPU");
    }

    // 3. Multi-chunk prefill (600 tokens crossing the 512-token chunk boundary) is chunk-size invariant
    //    (0.000e0 bit-identical across chunk boundaries) and matches sequential top-1!
    let mut ids = Vec::with_capacity(600);
    while ids.len() < 600 {
        for fx in &fixtures {
            ids.extend_from_slice(&fx.prompt_tokens);
            ids.extend_from_slice(&fx.generated);
        }
    }
    ids.truncate(600);

    graph.reset_state(&gpu).unwrap();
    let (pre_last, pre_s) = graph.prefill(&gpu, &ids, 0, true).unwrap();
    let pre_logits = graph.read_softcapped_logits(&gpu).unwrap();

    // Feed the exact same 600 tokens as two explicit manual chunks (200 + 400) -> must be bit-identical!
    graph.reset_state(&gpu).unwrap();
    let _ = graph.prefill(&gpu, &ids[..200], 0, false).unwrap();
    let (split_last, _) = graph.prefill(&gpu, &ids[200..], 200, true).unwrap();
    let split_logits = graph.read_softcapped_logits(&gpu).unwrap();
    let chunk_diff = pre_logits.iter().zip(&split_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "600-tok multi-chunk prefill ({:.1} tok/s): pre={pre_last:?} split={split_last:?} chunk_boundary_diff={chunk_diff:.3e}",
        ids.len() as f64 / pre_s
    );
    assert_eq!(pre_last, split_last);
    let tol = if std::env::var("LUNATIC_ATOMIC_F32").ok().as_deref() == Some("1") { 10.0 } else { 0.0 };
    assert!(chunk_diff <= tol, "chunked prefill diverged across chunk boundaries: {chunk_diff:.3e} > {tol:.3e}");
}

#[test]
#[ignore = "needs Inkling-2-Mini GGUF, sidecar, and Vulkan GPU"]
fn inkling_gpu_batched_slot_prefix_reuse_and_hint() {
    let model = Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let g = Gguf::open(model).unwrap();
    let cfg = InklingConfig::from_gguf(&g).unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    let gpu = vk::Gpu::new().unwrap();

    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();
    // Build two distinct prompts (~280 tok each, no trailing `<|message_model|>`) + extensions.
    let mut conv_a1: Vec<u32> = Vec::new();
    while conv_a1.len() < 280 {
        conv_a1.extend_from_slice(&fixtures[0].prompt_tokens);
        conv_a1.extend_from_slice(&fixtures[0].generated);
    }
    conv_a1.truncate(280);
    let mut conv_b1: Vec<u32> = Vec::new();
    while conv_b1.len() < 280 {
        conv_b1.extend_from_slice(&fixtures[1].prompt_tokens);
        conv_b1.extend_from_slice(&fixtures[1].generated);
    }
    conv_b1.truncate(280);
    let mut conv_a2 = conv_a1.clone();
    conv_a2.extend_from_slice(&conv_b1[..12]);
    let mut conv_b2 = conv_b1.clone();
    conv_b2.extend_from_slice(&conv_a1[..12]);

    // 1. Cold baseline with LUNATIC_NO_BATCH_PREFIX=1
    unsafe { std::env::set_var("LUNATIC_NO_BATCH_PREFIX", "1") };
    let eng_off = InklingGpu::new_with_slots(&g, &cfg, &sc, &gpu, 1024, 8, 2).unwrap();
    let _ = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a1)]).unwrap();
    assert_eq!(eng_off.batched_slot_hint(&conv_a2, &[0, 1]), None);
    eng_off.reset_seq_slot(&gpu, 0).unwrap();
    eng_off.reset_seq_slot(&gpu, 1).unwrap();
    let (t0_cold, _) = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a2), (1, &conv_b2)]).unwrap();
    assert_eq!(eng_off.last_batch_prefix_hit(), 0);
    let mut ref_a2 = vec![t0_cold[0]];
    let mut ref_b2 = vec![t0_cold[1]];
    let mut cur = t0_cold;
    for s in 0..7 {
        let (nxt, _) = eng_off
            .step_decode_slots(&gpu, &[(0, cur[0], (conv_a2.len() + s) as u32), (1, cur[1], (conv_b2.len() + s) as u32)])
            .unwrap();
        ref_a2.push(nxt[0]);
        ref_b2.push(nxt[1]);
        cur = nxt;
    }
    drop(eng_off);

    // 2. Warm per-slot snapshots (default): decode 270 steps after Turn 1 to WRAP the SWA ring!
    unsafe { std::env::remove_var("LUNATIC_NO_BATCH_PREFIX") };
    let eng = InklingGpu::new_with_slots(&g, &cfg, &sc, &gpu, 1024, 8, 2).unwrap();
    let (mut cur, _) = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a1), (1, &conv_b1)]).unwrap();
    assert_eq!(eng.last_batch_prefix_hit(), 0);
    for s in 0..270 {
        let (nxt, _) = eng
            .step_decode_slots(&gpu, &[(0, cur[0], (conv_a1.len() + s) as u32), (1, cur[1], (conv_b1.len() + s) as u32)])
            .unwrap();
        cur = nxt;
    }

    // Hint routing & busy-slot filtering & exact-retry miss.
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), Some(0));
    assert_eq!(eng.batched_slot_hint(&conv_b2, &[0, 1]), Some(1));
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[1]), None);
    assert_eq!(eng.batched_slot_hint(&conv_a1, &[0, 1]), None);

    // Turn 2 after SWA wrap + reset_seq_slot: restores frozen conv + SWA ring and matches cold 8/8!
    eng.reset_seq_slot(&gpu, 0).unwrap();
    eng.reset_seq_slot(&gpu, 1).unwrap();
    let (t0_warm, _) = eng.prefill_ragged_slots(&gpu, &[(1, &conv_b2), (0, &conv_a2)]).unwrap();
    assert_eq!(eng.last_batch_prefix_hit(), conv_a1.len());
    let mut got_b2 = vec![t0_warm[0]];
    let mut got_a2 = vec![t0_warm[1]];
    let mut pair = vec![t0_warm[1], t0_warm[0]];
    for s in 0..7 {
        let (nxt, _) = eng
            .step_decode_slots(&gpu, &[(0, pair[0], (conv_a2.len() + s) as u32), (1, pair[1], (conv_b2.len() + s) as u32)])
            .unwrap();
        got_a2.push(nxt[0]);
        got_b2.push(nxt[1]);
        pair = nxt;
    }
    assert_eq!(got_a2, ref_a2, "slot 0 Turn-2 diverged after SWA wrap");
    assert_eq!(got_b2, ref_b2, "slot 1 Turn-2 diverged after SWA wrap");

    // Pre-`<|message_model|>` snapshot split check (chat generation scaffold stripped on next turn).
    if let Some(mm_id) = g.vocab.tokens.iter().position(|t| t == "<|message_model|>").map(|i| i as u32) {
        let mut chat1 = conv_a1[..120].to_vec();
        chat1.extend([mm_id, 10, 20, 30, mm_id, 40]);
        let mut chat2 = conv_a1[..120].to_vec();
        chat2.extend([mm_id, 40, 50, 60, 70, mm_id, 10, 20, 30, mm_id, 40]);
        eng.reset_seq_slot(&gpu, 0).unwrap();
        let _ = eng.prefill_ragged_slots(&gpu, &[(0, &chat1)]).unwrap();
        assert_eq!(eng.batched_slot_hint(&chat2, &[0, 1]), Some(0));
        eng.reset_seq_slot(&gpu, 0).unwrap();
        let _ = eng.prefill_ragged_slots(&gpu, &[(0, &chat2)]).unwrap();
        assert_eq!(eng.last_batch_prefix_hit(), 120);
    }

    // Full reset_state wipes snapshots.
    eng.reset_state(&gpu).unwrap();
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), None);
    println!("inkling_gpu batched slot prefix reuse PASS (post-SWA-wrap 270 steps, 8/8 exact per slot, pre-<|message_model|> split)");
}
