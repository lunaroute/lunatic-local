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
