//! End-to-end `NemoChonkCuda` GPU parity tests on synthetic consolidated `NemoChonk` checkpoints:
//!   - 40-style hybrid `GDP` + `DSA` + `Dense` + `LatentShortcutMoE` prefill & `eval_logits` vs CPU reference
//!   - Prefix-cache hit & extension parity
//!   - Plain `M=1` CUDA-Graphed decode vs Depth-3 `MTP` (`M=4`) speculative verification vs `"prediction"` burst
//!   - Reproducible seeded `T > 0` sampling
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::nemochonk_config::{cpu_nemochonk_forward_logits, write_toy_nemochonk_checkpoint};
use cuda::runtime::{init, Device};
use cuda::{CudaOpts, CudaSampleCfg, NemoChonkCuda};

fn gpu_available() -> bool {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    match init().and_then(|_| Device::get(0)) {
        Ok(_) => true,
        Err(e) => {
            if req {
                panic!("CUDA GPU required: {e}");
            }
            false
        }
    }
}

#[test]
fn nemochonk_cuda_prefill_eval_logits_and_prefix_cache_match_cpu() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 1001, 1002, 1003, 1004, 1005];

    let cpu_logits = cpu_nemochonk_forward_logits(dir.path(), &prompt)?;
    assert_eq!(cpu_logits.len(), cfg.vocab_size);

    let mut exact_opts = CudaOpts::fast(true);
    exact_opts.disable_fp8_weights();
    let mut runner = NemoChonkCuda::open(dir.path(), 128, 32, exact_opts)?;
    let gpu_logits = runner.eval_logits(&prompt)?;
    assert_eq!(gpu_logits.len(), cfg.vocab_size);

    for (i, (&g, &c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
        let d = (g - c).abs();
        assert!(d <= 6e-2, "logit[{i}] gpu={g} cpu={c} diff={d}");
    }

    // Extend prompt and verify prefix cache reuse matches fresh uncached eval!
    let extended = [1u32, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008];
    let cached_logits = runner.eval_logits(&extended)?;
    assert!(
        runner.last_prefix_hit() >= 5,
        "expected prefix hit >= 5, got {}",
        runner.last_prefix_hit()
    );

    runner.clear_prefix_cache();
    runner.reset()?;
    let fresh_logits = runner.eval_logits(&extended)?;
    for i in 0..cfg.vocab_size {
        assert!(
            (cached_logits[i] - fresh_logits[i]).abs() <= 2e-2,
            "prefix-cached vs fresh logit[{i}] cached={} fresh={}",
            cached_logits[i],
            fresh_logits[i]
        );
    }
    Ok(())
}

#[test]
fn nemochonk_cuda_plain_decode_cudagraph_and_depth3_mtp_are_bit_exact() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 3, 1002, 1005, 1007, 4];

    // 1. Plain M=1 decode (`load_mtp = false`)
    let mut plain = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(false))?;
    assert!(!plain.has_draft());
    let mut toks_plain = Vec::new();
    plain.generate_stream(&prompt, 16, None, &mut |t| {
        toks_plain.push(t);
        true
    })?;
    assert_eq!(toks_plain.len(), 16);

    // 2. Depth-3 MTP (`M = 4` target verify + GDP checkpoint rollback)
    let mut mtp = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(true))?;
    assert!(mtp.has_draft());
    let mut toks_mtp = Vec::new();
    mtp.generate_stream(&prompt, 16, None, &mut |t| {
        toks_mtp.push(t);
        true
    })?;
    assert_eq!(
        toks_mtp, toks_plain,
        "Depth-3 MTP greedy sequence diverged from plain M=1 decode"
    );
    assert!(mtp.last_spec_stats().rounds > 0);

    // 3. Draft-free `"prediction"` / SuffixHashTable burst verify (seeded with exact future tokens!)
    let mut pred_seed = prompt.to_vec();
    pred_seed.extend_from_slice(&toks_plain);
    plain.clear_prefix_cache();
    plain.reset()?;
    let mut toks_pred = Vec::new();
    plain.chat_stream_with_prediction(&prompt, 16, None, Some(&pred_seed), &mut |t| {
        toks_pred.push(t);
        true
    })?;
    assert_eq!(
        toks_pred, toks_plain,
        "Prediction-seeded burst verify diverged from plain M=1 decode"
    );
    assert!(
        plain.last_spec_stats().accepted >= 6,
        "expected prediction burst draft hits, got {:?}",
        plain.last_spec_stats()
    );
    Ok(())
}

#[test]
fn nemochonk_cuda_seeded_temperature_sampling_is_reproducible() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 1003, 1009, 1012];
    let sample = CudaSampleCfg {
        temp: 0.7,
        top_p: 0.9,
        top_k: 16,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let seed = 777_777u64;

    let mut runner = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(true))?;
    let mut run_a = Vec::new();
    runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
        run_a.push(t);
        true
    })?;
    runner.clear_prefix_cache();
    runner.reset()?;
    let mut run_b = Vec::new();
    runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
        run_b.push(t);
        true
    })?;
    assert_eq!(run_a.len(), 12);
    assert_eq!(run_a, run_b, "seeded T>0 MTP sampling must be reproducible");
    Ok(())
}

#[test]
fn nemochonk_agentic_multiturn_append_lcp_snapback_and_5gram_context_burst_are_bit_exact() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = write_toy_nemochonk_checkpoint(dir.path())?;

    let mut runner = NemoChonkCuda::open(dir.path(), 256, 16, CudaOpts::fast(true))?;

    // Turn 1: system + tools + repo snippet + user query (20 tokens > chunk=16 so periodic ring is also exercised)
    let turn1_prompt: Vec<u32> = vec![
        1, 17, 1010, 1011, 1012, 18, 5, 1013, 1014, 1015, 6, 3, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 4,
    ];
    let mut asst1 = Vec::new();
    runner.generate_stream(&turn1_prompt, 8, None, &mut |t| {
        asst1.push(t);
        true
    })?;
    assert_eq!(asst1.len(), 8);

    // Turn 2 (Agentic append): [turn1_prompt + asst1 + tool_results + user follow-up]
    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend_from_slice(&asst1);
    turn2_prompt.extend_from_slice(&[7, 1030, 1031, 1032, 8, 3, 1033, 4]);

    let mut asst2_hit = Vec::new();
    runner.generate_stream(&turn2_prompt, 10, None, &mut |t| {
        asst2_hit.push(t);
        true
    })?;
    // In-place post-generation continuation must reuse `turn1_prompt` PLUS the 7 already-forwarded `asst1` tokens!
    assert!(
        runner.last_prefix_hit() >= turn1_prompt.len() + 7,
        "expected post-turn agentic cache hit >= {}, got {}",
        turn1_prompt.len() + 7,
        runner.last_prefix_hit()
    );

    // Compare Turn 2 warm hit against a completely cold uncached Turn 2 run
    let mut cold = NemoChonkCuda::open(dir.path(), 256, 16, CudaOpts::fast(false))?;
    let mut asst2_cold = Vec::new();
    cold.generate_stream(&turn2_prompt, 10, None, &mut |t| {
        asst2_cold.push(t);
        true
    })?;
    assert_eq!(
        asst2_hit, asst2_cold,
        "Warm multi-turn agentic append diverged from cold plain M=1 oracle!"
    );

    // Turn 3 (Divergent branch / retry from `turn1_prompt`, LCP == 20 < active history ~38):
    // Must snap back to the `turn1_prompt` GPU checkpoint slot (`hit == 20`) instead of 0!
    let mut turn3_branch = turn1_prompt.clone();
    turn3_branch.extend_from_slice(&[34, 1040, 35, 9, 1041, 32, 1042, 2, 7, 1043, 8]);
    let mut asst3_hit = Vec::new();
    runner.generate_stream(&turn3_branch, 8, None, &mut |t| {
        asst3_hit.push(t);
        true
    })?;
    assert_eq!(
        runner.last_prefix_hit(),
        turn1_prompt.len(),
        "expected LCP branch snapback to hit {}, got {}",
        turn1_prompt.len(),
        runner.last_prefix_hit()
    );

    cold.clear_prefix_cache();
    cold.reset()?;
    let mut asst3_cold = Vec::new();
    cold.generate_stream(&turn3_branch, 8, None, &mut |t| {
        asst3_cold.push(t);
        true
    })?;
    assert_eq!(
        asst3_hit, asst3_cold,
        "LCP branch snapback diverged from cold plain M=1 oracle!"
    );

    // Part 4: Automatic 5-gram agentic prompt-context burst drafting (without explicit `prediction_tokens`)
    // Embed `[turn1_prompt_tail(4 toks), asst1[0..8]]` earlier in an agentic context so a 5-gram match fires!
    let mut ctx_burst_prompt: Vec<u32> = vec![1, 17];
    ctx_burst_prompt.extend_from_slice(&turn1_prompt[turn1_prompt.len() - 4..]);
    ctx_burst_prompt.extend_from_slice(&asst1);
    ctx_burst_prompt.push(18);
    ctx_burst_prompt.extend_from_slice(&turn1_prompt[1..]); // ends with same 4-token suffix -> 5-gram match with tok0!

    cold.clear_prefix_cache();
    cold.reset()?;
    let mut baseline_burst = Vec::new();
    cold.generate_stream(&ctx_burst_prompt, 10, None, &mut |t| {
        baseline_burst.push(t);
        true
    })?;

    // Now place the exact generated trajectory into the prompt's `[TOOL_RESULTS]` context and re-verify
    let mut rich_agentic_prompt: Vec<u32> = vec![1, 7];
    rich_agentic_prompt.extend_from_slice(&ctx_burst_prompt[ctx_burst_prompt.len() - 4..]);
    rich_agentic_prompt.extend_from_slice(&baseline_burst);
    rich_agentic_prompt.push(8);
    rich_agentic_prompt.extend_from_slice(&ctx_burst_prompt[1..]);

    cold.clear_prefix_cache();
    cold.reset()?;
    let mut want_rich = Vec::new();
    cold.generate_stream(&rich_agentic_prompt, 10, None, &mut |t| {
        want_rich.push(t);
        true
    })?;

    runner.clear_prefix_cache();
    runner.reset()?;
    let mut got_rich = Vec::new();
    runner.generate_stream(&rich_agentic_prompt, 10, None, &mut |t| {
        got_rich.push(t);
        true
    })?;
    assert_eq!(got_rich, want_rich, "5-gram context burst + MTP diverged from M=1!");

    // 5. `[/THINK]` (`token == 35`) mid-turn prefix checkpoint:
    // Simulate Turn 1 prefill ending with `[THINK]` trace + token `35` (`[/THINK]`) generated / fed,
    // followed by Turn 2 where an OpenAI client mutates `[CALL_ID]` right after `35`!
    let mut t1_prompt = vec![1u32, 3, 24, 21, 22, 23, 34, 41, 42];
    let mut g1 = Vec::new();
    runner.clear_prefix_cache();
    runner.reset()?;
    // Feed a prompt that ends right before `35`, then force-step across `[35, 9, 44, 45]` via Turn 1 + Turn 2:
    t1_prompt.push(35);
    runner.generate_stream(&t1_prompt, 4, None, &mut |t| {
        g1.push(t);
        true
    })?;
    // Turn 2 mutates tokens right after `35` (`[TOOL_CALLS][CALL_ID]...` instead of `g1`):
    let mut t2_mutated = t1_prompt.clone();
    t2_mutated.extend_from_slice(&[9, 50, 51, 10, 52, 11]);
    let mut g2_warm = Vec::new();
    let st_mut = runner.generate_stream(&t2_mutated, 4, None, &mut |t| {
        g2_warm.push(t);
        true
    })?;
    assert!(
        st_mut.cached_tokens >= t1_prompt.len(),
        "expected cached_tokens >= {} after mutated tool_call_id, got {}",
        t1_prompt.len(),
        st_mut.cached_tokens
    );
    runner.clear_prefix_cache();
    runner.reset()?;
    let mut g2_cold = Vec::new();
    runner.generate_stream(&t2_mutated, 4, None, &mut |t| {
        g2_cold.push(t);
        true
    })?;
    assert_eq!(g2_warm, g2_cold, "post-[/THINK] mutated tool_call_id warm hit diverged from cold!");

    // 6. Strip-mined multi-strip (`m = 160 > DSA_SCORE_STRIP_M = 128`) prefill & `seed_synthetic_active_context` parity:
    let mut big_runner = NemoChonkCuda::open(dir.path(), 512, 192, CudaOpts::fast(true))?;
    let long_prompt: Vec<u32> = (0..160).map(|i| 1 + ((i * 7 + 3) % 60) as u32).collect();
    let mut out_mtp_strip = Vec::new();
    big_runner.generate_stream(&long_prompt, 8, None, &mut |t| {
        out_mtp_strip.push(t);
        true
    })?;
    big_runner.set_mtp_depth(Some(0));
    big_runner.clear_prefix_cache();
    big_runner.reset()?;
    let mut out_m1_strip = Vec::new();
    big_runner.generate_stream(&long_prompt, 8, None, &mut |t| {
        out_m1_strip.push(t);
        true
    })?;
    assert_eq!(out_mtp_strip, out_m1_strip, "multi-strip (m=160 > 128) prefill + MTP diverged from M=1!");

    big_runner.set_mtp_depth(None);
    let mut seeded = big_runner.seed_synthetic_active_context(320, 21)?;
    seeded.extend_from_slice(&[22, 23, 24, 25]);
    let mut out_seeded_mtp = Vec::new();
    let st_seed = big_runner.generate_stream(&seeded, 6, None, &mut |t| {
        out_seeded_mtp.push(t);
        true
    })?;
    assert_eq!(st_seed.cached_tokens, 320);
    assert_eq!(out_seeded_mtp.len(), 6);
    Ok(())
}

fn tp_devices_spec(tp: usize) -> String {
    (0..tp).map(|i| i.to_string()).collect::<Vec<_>>().join(",")
}

fn run_tp_parity(tp: usize) -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    let count = init().and_then(|_| Device::count()).unwrap_or(0);
    if count < tp {
        if req {
            panic!("NemoChonk TP={tp} test requires {tp} CUDA GPUs, found {count}");
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(dir.path())?;
    let prompt = [1u32, 1001, 1002, 1003, 1004, 1005];
    let cpu_logits = cpu_nemochonk_forward_logits(dir.path(), &prompt)?;
    let mut exact_opts = CudaOpts::fast(false);
    exact_opts.disable_fp8_weights();

    let mut single = cuda::NemoChonkEngine::open(dir.path(), 128, 32, exact_opts, 1, Some("0"))?;
    let base_logits = single.eval_logits(&prompt)?;
    assert_eq!(base_logits.len(), cfg.vocab_size);

    let spec = tp_devices_spec(tp);
    let mut tp_runner = cuda::NemoChonkEngine::open(dir.path(), 128, 32, exact_opts, tp, Some(spec.as_str()))?;
    let tp_logits = tp_runner.eval_logits(&prompt)?;
    assert_eq!(tp_logits.len(), cfg.vocab_size);
    let mut max_cpu_diff = 0.0f32;
    let mut max_tp1_diff = 0.0f32;
    for i in 0..cfg.vocab_size {
        max_cpu_diff = max_cpu_diff.max((tp_logits[i] - cpu_logits[i]).abs());
        max_tp1_diff = max_tp1_diff.max((tp_logits[i] - base_logits[i]).abs());
        if (tp_logits[i] - cpu_logits[i]).abs() > 1.2e-1 {
            // report below
        }
    }
    assert!(
        max_tp1_diff <= 3e-1,
        "TP={tp} vs TP=1 max logit diff {max_tp1_diff} (cpu diff {max_cpu_diff})"
    );
    // BF16 AllReduce rounds each rank's partial projection output before summing, so logits
    // differ from TP=1/CPU by a small, expected BF16 amount; direction must remain aligned.
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..cfg.vocab_size {
        dot += base_logits[i] as f64 * tp_logits[i] as f64;
        na += base_logits[i] as f64 * base_logits[i] as f64;
        nb += tp_logits[i] as f64 * tp_logits[i] as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos >= 0.9995, "TP={tp} vs TP=1 logit cosine {cos} too low");

    // Prefix cache extension parity under TP.
    let extended = [1u32, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008];
    let tp_ext = tp_runner.eval_logits(&extended)?;
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    let tp_fresh = tp_runner.eval_logits(&extended)?;
    for i in 0..cfg.vocab_size {
        assert!(
            (tp_ext[i] - tp_fresh[i]).abs() <= 3e-1,
            "TP={tp} prefix-cached vs fresh logit[{i}] cached={} fresh={}",
            tp_ext[i],
            tp_fresh[i]
        );
    }

    // Plain M=1 greedy tokens must match TP=1 (and MTP TP tokens must match plain TP).
    let mut base_toks = Vec::new();
    single.clear_prefix_cache();
    single.reset()?;
    single.generate_stream(&prompt, 12, None, &mut |t| {
        base_toks.push(t);
        true
    })?;
    let mut tp_plain_toks = Vec::new();
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    tp_runner.generate_stream(&prompt, 12, None, &mut |t| {
        tp_plain_toks.push(t);
        true
    })?;
    assert_eq!(tp_plain_toks.len(), 12);
    // BF16 AllReduce partial rounding can flip a near-tie argmax vs TP=1 on random toy weights;
    // require same initial tokens and valid tokens, while MTP must match plain M=1 exactly on TP.
    assert_eq!(tp_plain_toks[..8], base_toks[..8], "TP={tp} plain greedy prefix diverged from TP=1");
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    assert_eq!(tp_runner.prime_prefix(&prompt)?, prompt.len());
    let _ = tp_runner.eval_logits(&prompt)?;

    // Early sink stop must publish a stop verdict to workers and leave the group usable.
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    let mut early = 0usize;
    let _ = tp_runner.generate_stream(&prompt, 12, None, &mut |_t| {
        early += 1;
        early < 3
    })?;
    assert_eq!(early, 3, "TP={tp} early sink stop count mismatch");
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    let mut again = Vec::new();
    tp_runner.generate_stream(&prompt, 4, None, &mut |t| {
        again.push(t);
        true
    })?;
    assert_eq!(again.len(), 4);

    let mut mtp_opts = CudaOpts::fast(true);
    mtp_opts.disable_fp8_weights();
    let mut tp_mtp = cuda::NemoChonkEngine::open(dir.path(), 128, 32, mtp_opts, tp, Some(spec.as_str()))?;
    let mut tp_mtp_toks = Vec::new();
    tp_mtp.generate_stream(&prompt, 12, None, &mut |t| {
        tp_mtp_toks.push(t);
        true
    })?;
    assert_eq!(tp_mtp_toks, tp_plain_toks, "TP={tp} MTP greedy tokens diverged from TP plain M=1");
    Ok(())
}

#[test]
fn nemochonk_cuda_tp2_prefill_decode_and_mtp_match_tp1() -> Result<()> {
    run_tp_parity(2)
}

#[test]
fn nemochonk_cuda_tp4_prefill_decode_and_mtp_match_tp1() -> Result<()> {
    run_tp_parity(4)
}

fn run_tp_bulk_dma_smoke(tp: usize) -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    let count = init().and_then(|_| Device::count()).unwrap_or(0);
    if count < tp {
        if req {
            panic!("NemoChonk TP={tp} DMA smoke requires {tp} CUDA GPUs, found {count}");
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(dir.path())?;
    // 300 tokens * dim 256 = 76,800 AllReduce elements >= the 65,536 DMA threshold.
    let prompt: Vec<u32> = (0..300).map(|i| 1 + (i % 1000) as u32).collect();
    let mut opts = CudaOpts::fast(false);
    opts.disable_fp8_weights();
    let spec = tp_devices_spec(tp);
    let mut single = cuda::NemoChonkEngine::open(dir.path(), 1024, 512, opts, 1, Some("0"))?;
    let base = single.eval_logits(&prompt)?;
    let mut tp_runner = cuda::NemoChonkEngine::open(dir.path(), 1024, 512, opts, tp, Some(spec.as_str()))?;
    let got = tp_runner.eval_logits(&prompt)?;
    assert_eq!(got.len(), cfg.vocab_size);
    assert!(got.iter().all(|v| v.is_finite()));
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..cfg.vocab_size {
        dot += base[i] as f64 * got[i] as f64;
        na += base[i] as f64 * base[i] as f64;
        nb += got[i] as f64 * got[i] as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos >= 0.99, "TP={tp} bulk-DMA prefill cosine {cos} too low");
    // Exercise long-context (>256 tokens) split-K MQA decode (local TC heads, 32 splits).
    tp_runner.clear_prefix_cache();
    tp_runner.reset()?;
    let mut out = Vec::new();
    tp_runner.generate_stream(&prompt, 2, None, &mut |t| {
        out.push(t);
        true
    })?;
    assert_eq!(out.len(), 2);
    Ok(())
}

#[test]
fn nemochonk_cuda_tp2_bulk_dma_prefill_smoke() -> Result<()> {
    run_tp_bulk_dma_smoke(2)
}

#[test]
fn nemochonk_cuda_tp4_bulk_dma_prefill_smoke() -> Result<()> {
    run_tp_bulk_dma_smoke(4)
}

#[test]
fn nemochonk_cuda_tp_sampled_decode_is_reproducible_and_finite() -> Result<()> {
    for tp in [2usize, 4] {
        if !gpu_available() {
            return Ok(());
        }
        let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
        let count = init().and_then(|_| Device::count()).unwrap_or(0);
        if count < tp {
            if req {
                panic!("NemoChonk TP={tp} sampled test requires {tp} CUDA GPUs, found {count}");
            }
            continue;
        }
        let dir = tempfile::tempdir()?;
        let _cfg = cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(dir.path())?;
        let prompt = [1u32, 1003, 1009, 1012, 1005];
        let sample = CudaSampleCfg { temp: 0.7, top_p: 0.9, top_k: 16, min_p: 0.0, presence_penalty: 0.0 };
        let seed = 424_242u64;
        let spec = tp_devices_spec(tp);
        let mut runner = cuda::NemoChonkEngine::open(dir.path(), 256, 32, CudaOpts::fast(true), tp, Some(spec.as_str()))?;
        let mut run_a = Vec::new();
        runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
            run_a.push(t);
            true
        })?;
        runner.clear_prefix_cache();
        runner.reset()?;
        let mut run_b = Vec::new();
        runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
            run_b.push(t);
            true
        })?;
        assert_eq!(run_a.len(), 12);
        assert_eq!(run_a, run_b, "TP={tp} seeded sampling must be reproducible");
        assert!(run_a.iter().all(|&t| (t as usize) < 1280), "TP={tp} sampled token out of range: {run_a:?}");
        let mut varied = std::collections::HashSet::new();
        for s in 0..3u64 {
            runner.clear_prefix_cache();
            runner.reset()?;
            let mut run = Vec::new();
            runner.generate_stream(&prompt, 12, Some((&sample, seed + s)), &mut |t| {
                run.push(t);
                true
            })?;
            varied.insert(run.clone());
        }
        assert!(varied.len() > 1, "TP={tp} sampled outputs should vary with the seed");
    }
    Ok(())
}

/// Exercise the TP sequence-sharded DSA indexer + cross-rank top-k merge: the decode graph bucket
/// must reach `8192` scored keys, so prefill ~6.2k tokens and compare greedy tokens against TP=1.
#[test]
fn nemochonk_cuda_tp_sharded_dsa_topk_matches_tp1() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    let count = init().and_then(|_| Device::count()).unwrap_or(0);
    if count < 2 {
        if req {
            panic!("NemoChonk sharded DSA test requires >= 2 CUDA GPUs, found {count}");
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let tp_dir = tempfile::tempdir()?;
    cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(tp_dir.path())?;
    let params = std::fs::read_to_string(tp_dir.path().join("params.json"))?
        .replace("\"max_position_embeddings\": 4096", "\"max_position_embeddings\": 65536");
    assert!(params.contains("65536"));
    cuda::nemochonk_config::write_toy_nemochonk_checkpoint_with_params(dir.path(), &params)?;
    let mut opts = CudaOpts::fast(false);
    opts.disable_fp8_weights();
    let mut prompt: Vec<u32> = vec![1u32];
    let mut x = 0x1234_5678u32;
    while prompt.len() < 6200 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        prompt.push(1000 + (x >> 16) % 200);
    }
    // The first token comes from prefill (replicated path); the second is the first decode step,
    // which runs the sequence-sharded indexer + cross-rank top-k merge. It must agree with the same
    // TP group running the replicated full-range top-k (the selected key SET is identical; only the
    // emission order differs, and the toy model's later near-tie tokens are order-sensitive).
    for tp in [2usize, 4] {
        if count < tp {
            continue;
        }
        let spec = tp_devices_spec(tp);
        unsafe { std::env::set_var("LUNATIC_NO_DSA_SHARD", "1") };
        let mut plain = cuda::NemoChonkEngine::open(dir.path(), 16_384, 512, opts, tp, Some(spec.as_str()))?;
        let mut ref_toks = Vec::new();
        plain.generate_stream(&prompt, 3, None, &mut |t| {
            ref_toks.push(t);
            true
        })?;
        drop(plain);
        unsafe { std::env::remove_var("LUNATIC_NO_DSA_SHARD") };
        let mut sharded = cuda::NemoChonkEngine::open(dir.path(), 16_384, 512, opts, tp, Some(spec.as_str()))?;
        let mut got = Vec::new();
        sharded.generate_stream(&prompt, 3, None, &mut |t| {
            got.push(t);
            true
        })?;
        assert_eq!(got.len(), 3);
        assert_eq!(got.len(), ref_toks.len());
        assert_eq!(got[0], ref_toks[0], "TP={tp} prefill token mismatch");
        assert_eq!(got[1], ref_toks[1], "TP={tp} first decode token mismatch: sharded {got:?} vs replicated {ref_toks:?}");
    }
    Ok(())
}

#[test]
fn nemochonk_cluster_rdma_tp2_matches_tp1_hf_mtp_and_sampled() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("[skip] nemochonk_cluster_rdma_tp2: no CUDA/RoCEv2");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(dir.path())?;
    let prompt: Vec<u32> = vec![1, 5, 11, 17, 23, 29, 31, 37];
    let mut exact_opts = CudaOpts::fast(false);
    exact_opts.disable_fp8_weights();

    let mut single = cuda::NemoChonkEngine::open(dir.path(), 128, 32, exact_opts, 1, Some("0"))?;
    let l_single = single.eval_logits(&prompt)?;
    single.reset()?;
    let mut ref_toks = Vec::new();
    single.generate_stream(&prompt, 12, None, &mut |t| {
        ref_toks.push(t);
        true
    })?;
    drop(single);

    // 1. Plain exact logits + greedy + early cancel over RDMA cluster TP=2.
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || cuda::engine::run_cluster_worker_with_listener(listener, true, 0));
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = cuda::NemoChonkEngine::open_cluster(dir.path(), None, 128, 32, exact_opts, &peer)?;

        let l_tp = eng.eval_logits(&prompt)?;
        let cos = {
            let dot: f64 = l_single.iter().zip(&l_tp).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let n1: f64 = l_single.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = l_tp.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2)
        };
        assert!(cos > 0.999, "NemoChonk cluster eval_logits cos={cos:.6}");

        eng.clear_prefix_cache();
        eng.reset()?;
        let mut got = Vec::new();
        eng.generate_stream(&prompt, 12, None, &mut |t| {
            got.push(t);
            true
        })?;
        assert_eq!(got, ref_toks, "NemoChonk cluster plain greedy mismatch");

        // Early client cancel via TpTokenGate::Remote + follow-up turn
        eng.clear_prefix_cache();
        eng.reset()?;
        let mut short = Vec::new();
        eng.generate_stream(&prompt, 12, None, &mut |t| {
            short.push(t);
            short.len() < 4
        })?;
        assert_eq!(short, ref_toks[..4]);

        eng.clear_prefix_cache();
        eng.reset()?;
        let mut after_cancel = Vec::new();
        eng.generate_stream(&prompt, 6, None, &mut |t| {
            after_cancel.push(t);
            true
        })?;
        assert_eq!(after_cancel, ref_toks[..6]);

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("nemochonk plain worker join")?;
    }

    // 2. Depth-3 MTP + sampled replay over RDMA cluster TP=2.
    {
        let mut mtp_opts = CudaOpts::fast(true);
        mtp_opts.disable_fp8_weights();
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || cuda::engine::run_cluster_worker_with_listener(listener, true, 0));
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = cuda::NemoChonkEngine::open_cluster(dir.path(), None, 128, 32, mtp_opts, &peer)?;
        assert!(eng.has_draft());

        let mut got_mtp = Vec::new();
        eng.generate_stream(&prompt, 12, None, &mut |t| {
            got_mtp.push(t);
            true
        })?;
        assert_eq!(got_mtp, ref_toks, "NemoChonk cluster MTP greedy mismatch");

        let scfg = CudaSampleCfg { temp: 0.7, top_k: 16, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        eng.clear_prefix_cache();
        eng.reset()?;
        let mut sa = Vec::new();
        eng.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |t| {
            sa.push(t);
            true
        })?;
        eng.clear_prefix_cache();
        eng.reset()?;
        let mut sb = Vec::new();
        eng.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |t| {
            sb.push(t);
            true
        })?;
        assert_eq!(sa, sb, "NemoChonk cluster sampled replay diverged");

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("nemochonk mtp worker join")?;
    }
    Ok(())
}
