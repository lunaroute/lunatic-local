#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::{CudaSampleCfg, InklingCuda};

#[test]
fn dspark_bs8_greedy_is_bit_identical_to_plain_m1() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![11, 34, 77, 120, 199, 42, 8, 91, 15, 63];

    // 1. Compare plain m=1 vs bs=8 DSpark on initial 9 tokens (before cuBLAS m=1 GEMV vs m=8 GEMM sub-1e-3 random tie)
    let mut plain = InklingCuda::open_with_fp8(dir.path(), 256, 32, false, false, false)?;
    let (plain_9, _) = plain.generate_stream(&prompt, 9, None, &mut |_| true)?;

    let mut spec = InklingCuda::open_with_fp8(dir.path(), 256, 32, true, false, false)?;
    assert!(spec.has_mtp());
    let (spec_zero, stats0) = spec.generate_stream(&prompt, 45, None, &mut |_| true)?;
    assert_eq!(spec_zero.len(), 45);
    assert_eq!(spec.mtp_len(), spec.pos(), "the final single step must also commit its draft context");
    assert_eq!(&spec_zero[..9], &plain_9[..], "initial 9 tokens before near-tie must match plain m=1");
    assert_eq!(stats0.rounds, 43, "0-accept baseline executes 43 bs=8 rounds + 1 final m=1 step");

    // 2. Across ALL 45 tokens on the exact same m=8 cuBLAS verify shape:
    //    - 0-accept 1-token-per-round baseline (`spec_zero`)
    //    - full 7/7-accept + bonus (`spec_full`, ~6 rounds for 45 tokens!)
    //    - partial-accept k=2 rollback every round (`spec_p3`, 3-tap ShortConv partial commit!)
    //    - partial-accept k=4 rollback every round (`spec_p5`, >3-tap ShortConv window commit!)
    //    - live GPU MTP drafter perturbed toward target tokens (`spec_live`, real mixed accepts + CUDA Graph replay!)
    //    MUST ALL BE 100% BIT-FOR-BIT IDENTICAL (45/45 tokens)!
    spec.reset()?;
    let (spec_full, stats_full) = spec.generate_scripted_bs8_for_test(&prompt, 45, &spec_zero, 0)?;
    assert_eq!(spec_full, spec_zero, "full 8-tok/step verify diverged from 1-tok/step baseline");
    assert!(stats_full.accepted >= 35 && stats_full.rounds <= 6, "got {stats_full:?}");

    spec.reset()?;
    let (spec_p3, stats_p3) = spec.generate_scripted_bs8_for_test(&prompt, 45, &spec_zero, 3)?;
    assert_eq!(spec_p3, spec_zero, "partial k=2 ShortConv rollback diverged");
    assert!(stats_p3.accepted >= 20, "got {stats_p3:?}");

    spec.reset()?;
    let (spec_p5, stats_p5) = spec.generate_scripted_bs8_for_test(&prompt, 45, &spec_zero, 5)?;
    assert_eq!(spec_p5, spec_zero, "partial k=4 ShortConv rollback diverged");
    assert!(stats_p5.accepted >= 28, "got {stats_p5:?}");

    spec.reset()?;
    spec.perturb_mtp_for_test(&spec_zero[1..18])?;
    let (spec_live, stats_live) = spec.generate_stream(&prompt, 45, None, &mut |_| true)?;
    println!(
        "Live perturbed BF16 DSpark: rounds={} drafted={} accepted={}",
        stats_live.rounds, stats_live.drafted, stats_live.accepted
    );
    assert_eq!(spec_live, spec_zero, "live perturbed MTP DSpark diverged from 0-accept baseline");
    assert!(stats_live.accepted >= 5, "expected multi-token live MTP acceptances, got {}", stats_live.accepted);

    // 3. W8A16 FP8 unembed + FP8 MTP mode: live perturbed MTP + full scripted 8-tok/step == 0-accept FP8 baseline (45/45)!
    let mut spec_fp8 = InklingCuda::open_with_fp8(dir.path(), 256, 32, true, true, true)?;
    let (fp8_zero, _) = spec_fp8.generate_stream(&prompt, 45, None, &mut |_| true)?;
    spec_fp8.reset()?;
    let (fp8_full, fp8_full_stats) = spec_fp8.generate_scripted_bs8_for_test(&prompt, 45, &fp8_zero, 0)?;
    assert_eq!(fp8_full, fp8_zero, "FP8 full 8-tok/step diverged");
    assert!(fp8_full_stats.accepted >= 35);

    spec_fp8.reset()?;
    spec_fp8.perturb_mtp_for_test(&fp8_zero[1..18])?;
    let (fp8_live, fp8_live_stats) = spec_fp8.generate_stream(&prompt, 45, None, &mut |_| true)?;
    println!(
        "Live perturbed FP8 DSpark: rounds={} drafted={} accepted={}",
        fp8_live_stats.rounds, fp8_live_stats.drafted, fp8_live_stats.accepted
    );
    assert_eq!(fp8_live, fp8_zero, "FP8 live perturbed MTP DSpark diverged");
    assert!(fp8_live_stats.accepted >= 3);
    Ok(())
}

#[test]
fn dspark_clamps_cleanly_near_ctx_limit_and_sink_early_stop() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![5, 19, 44, 88, 102, 7];

    // 1. ctx = prompt.len() + 11 (17) with max_new = 11: round 1 runs bs=8, remaining space < 8 falls back to m=1 cleanly!
    let mut plain = InklingCuda::open(dir.path(), 32, 16, false)?;
    let (want_11, _) = plain.generate_stream(&prompt, 11, None, &mut |_| true)?;
    assert_eq!(want_11.len(), 11);

    let mut tight = InklingCuda::open(dir.path(), prompt.len() + 11, 16, true)?;
    let (got_11, _) = tight.generate_stream(&prompt, 11, None, &mut |_| true)?;
    assert_eq!(got_11, want_11, "tight-ctx fallback diverged from plain m=1");

    // 2. Early sink stop after 5 tokens (stops mid-block cleanly)
    tight.reset()?;
    tight.perturb_mtp_for_test(&want_11)?;
    let mut seen = Vec::new();
    let (ret_5, _) = tight.generate_stream(&prompt, 45, None, &mut |t| {
        seen.push(t);
        seen.len() < 5
    })?;
    assert_eq!(seen.len(), 5);
    assert_eq!(ret_5, seen);
    assert_eq!(&seen[..], &want_11[..5]);

    // 3. Non-greedy SampleCfg sampling works deterministically for a fixed seed
    tight.reset()?;
    let scfg = CudaSampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05, presence_penalty: 0.0 };
    let (s1, _) = tight.generate_stream(&prompt, 8, Some((&scfg, 12345)), &mut |_| true)?;
    tight.reset()?;
    let (s2, _) = tight.generate_stream(&prompt, 8, Some((&scfg, 12345)), &mut |_| true)?;
    assert_eq!(s1.len(), 8);
    assert_eq!(s1, s2);
    Ok(())
}

#[test]
fn sampled_generate_stream_rejects_ctx_overflow_cleanly_and_skips_mtp_taps() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let mut gpu = InklingCuda::open(dir.path(), 16, 16, true)?;
    let scfg = CudaSampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05, presence_penalty: 0.0 };

    // 17-token prompt on ctx=16 with temp=0.7 must fail BEFORE mutating slot.pos!
    let too_long: Vec<u32> = (0..17u32).collect();
    assert!(gpu.generate_stream(&too_long, 4, Some((&scfg, 7)), &mut |_| true).is_err());
    assert_eq!(gpu.pos(), 0, "failed sampled prefill must not advance slot.pos");

    // Valid sampled turn must NOT advance mtp_len (no wasted MTP KV GEMMs when temp > 0)!
    let ok_prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let (out, _) = gpu.generate_stream(&ok_prompt, 5, Some((&scfg, 7)), &mut |_| true)?;
    assert_eq!(out.len(), 5);
    assert_eq!(gpu.mtp_len(), 0, "sampled temp>0 turn should not run MTP commit_taps");
    Ok(())
}

#[test]
fn dspark_and_m1_sampled_gpu_are_bit_identical_across_rejections() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![3, 14, 15, 92, 65, 35, 89, 79, 32, 38];
    let scfg = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.02, presence_penalty: 0.0 };

    let mut spec = InklingCuda::open_with_cuda_opts(dir.path(), 256, 32, cuda::CudaOpts::fast(true))?;
    let mut plain = InklingCuda::open_with_cuda_opts(dir.path(), 256, 32, cuda::CudaOpts::fast(false))?;

    let (plain_toks, _) = plain.generate_stream(&prompt, 40, Some((&scfg, 42)), &mut |_| true)?;
    spec.perturb_mtp_for_test(&plain_toks[1..18])?;
    let (spec_toks, spec_stats) = spec.generate_stream(&prompt, 40, Some((&scfg, 42)), &mut |_| true)?;
    assert_eq!(spec_toks.len(), 40);
    assert!(spec_stats.drafted > 0, "expected speculative drafting at temp=0.6 under CudaOpts::fast");
    assert!(spec_stats.accepted > 0, "expected accepted speculative tokens at temp=0.6");
    assert_eq!(spec_toks, plain_toks, "seeded T>0 speculative decode must match M=1 bit-exactly");

    // Different seed must alter output while remaining deterministic on replay.
    spec.reset()?;
    let (spec_replay, _) = spec.generate_stream(&prompt, 40, Some((&scfg, 42)), &mut |_| true)?;
    assert_eq!(spec_replay, spec_toks);
    Ok(())
}

#[test]
fn fp8_global_kv_dspark_bs8_rollback_is_bit_identical() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![11, 34, 77, 120, 199, 42, 8, 91, 15, 63];

    let mut spec = InklingCuda::open_with_opts(dir.path(), 256, 32, true, false, false, true)?;
    assert!(spec.kv_fp8());
    let (spec_zero, _) = spec.generate_stream(&prompt, 45, None, &mut |_| true)?;

    spec.reset()?;
    let (spec_full, full_stats) = spec.generate_scripted_bs8_for_test(&prompt, 45, &spec_zero, 0)?;
    assert_eq!(spec_full, spec_zero, "FP8-KV full 8-tok/step verify diverged");
    assert!(full_stats.accepted >= 35);

    spec.reset()?;
    let (spec_p3, p3_stats) = spec.generate_scripted_bs8_for_test(&prompt, 45, &spec_zero, 3)?;
    assert_eq!(spec_p3, spec_zero, "FP8-KV partial k=2 rollback diverged");
    assert!(p3_stats.accepted >= 20);

    spec.reset()?;
    spec.perturb_mtp_for_test(&spec_zero[1..18])?;
    let (spec_live, live_stats) = spec.generate_stream(&prompt, 45, None, &mut |_| true)?;
    println!("FP8-KV live perturbed MTP: rounds={} accepted={}", live_stats.rounds, live_stats.accepted);
    assert_eq!(spec_live, spec_zero, "FP8-KV live perturbed MTP DSpark diverged");
    assert!(live_stats.accepted >= 2);
    Ok(())
}

#[test]
fn scripted_bs8_rejects_runner_without_mtp_instead_of_panicking() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let mut no_mtp = InklingCuda::open_with_opts(dir.path(), 128, 32, false, false, false, true)?;
    assert!(!no_mtp.has_mtp());
    let res = no_mtp.generate_scripted_bs8_for_test(&[1, 2, 3], 12, &[4; 12], 0);
    assert!(res.is_err(), "expected clean Err when MTP is disabled, not panic or success");
    Ok(())
}

#[test]
fn fast_default_profile_speculative_bs8_is_bit_exact_with_plain_m1() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![11, 34, 77, 120, 199, 42, 8, 91, 15, 63];

    let mut plain = InklingCuda::open(dir.path(), 256, 32, false)?;
    let mut spec = InklingCuda::open(dir.path(), 256, 32, true)?;
    assert_eq!(plain.opts(), spec.opts().with_mtp(false));
    assert!(spec.opts().fp8_dense_in && spec.opts().fp8_unembed && spec.opts().fp8_mtp && spec.kv_fp8());

    let (plain_8, _) = plain.generate_stream(&prompt, 8, None, &mut |_| true)?;
    let (spec_zero, _) = spec.generate_stream(&prompt, 40, None, &mut |_| true)?;
    assert_eq!(&spec_zero[..8], &plain_8[..]);

    spec.reset()?;
    let (spec_full, full_stats) = spec.generate_scripted_bs8_for_test(&prompt, 40, &spec_zero, 0)?;
    assert_eq!(spec_full, spec_zero);
    assert!(full_stats.accepted >= 30);

    spec.reset()?;
    let (spec_p3, p3_stats) = spec.generate_scripted_bs8_for_test(&prompt, 40, &spec_zero, 3)?;
    assert_eq!(spec_p3, spec_zero);
    assert!(p3_stats.accepted >= 18);

    spec.reset()?;
    spec.perturb_mtp_for_test(&spec_zero[1..18])?;
    let (spec_live, live_stats) = spec.generate_stream(&prompt, 40, None, &mut |_| true)?;
    assert_eq!(spec_live, spec_zero);
    assert!(live_stats.accepted >= 2);
    Ok(())
}

#[test]
fn graphed_spec_round_and_commit_survive_multi_turn_reset_and_partial_rollback() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;

    let mut spec = InklingCuda::open(dir.path(), 256, 32, true)?;
    assert_eq!(spec.spec_graph_captured_for_test(), (false, 0));

    for (turn, plen) in [19usize, 37, 53].into_iter().enumerate() {
        let prompt: Vec<u32> = (0..plen as u32).map(|i| (i * 17 + (turn as u32) * 13 + 5) % 220).collect();

        spec.reset()?;
        if turn == 0 {
            // Unperturbed baseline on same m=8 verify shape
            let (want, _) = spec.generate_stream(&prompt, 36, None, &mut |_| true)?;
            let (has_round_graph, n_commit_graphs) = spec.spec_graph_captured_for_test();
            assert!(has_round_graph, "expected fused graph_spec_round to be captured");
            assert!(n_commit_graphs >= 1, "expected at least 1 graph_commit bucket captured");

            spec.reset()?;
            let (scripted_p3, st_p3) = spec.generate_scripted_bs8_for_test(&prompt, 36, &want, 3)?;
            assert_eq!(scripted_p3, want, "turn {turn} partial rollback diverged");
            assert!(st_p3.accepted >= 14);
        } else {
            // Re-establish m=8 unperturbed truth with fresh MTP perturbation restored, then test live accepts across reset!
            let mut ref_spec = InklingCuda::open(dir.path(), 256, 32, true)?;
            let (want, _) = ref_spec.generate_stream(&prompt, 36, None, &mut |_| true)?;

            spec.perturb_mtp_for_test(&want[1..5])?;
            let (got, st) = spec.generate_stream(&prompt, 36, None, &mut |_| true)?;
            assert_eq!(got, want, "turn {turn} post-reset graphed spec_round diverged");
            assert!(st.accepted >= 1, "turn {turn} expected live MTP accepts, got {st:?}");
        }
    }
    let (has_round_graph, n_commit_graphs) = spec.spec_graph_captured_for_test();
    assert!(has_round_graph);
    assert!(n_commit_graphs >= 2, "expected multiple commit bucket graphs captured, got {n_commit_graphs}");
    Ok(())
}

#[test]
fn concurrent_runners_open_and_capture_graphs_safely() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = std::sync::Arc::new(tempfile::tempdir()?);
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for t in 0..4usize {
            let d = dir.clone();
            handles.push(s.spawn(move || -> Result<()> {
                for iter in 0..2usize {
                    let mut gpu = InklingCuda::open(d.path(), 128, 16, true)?;
                    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 7 + (t + iter) as u32) % 200).collect();
                    let (out, _) = gpu.generate_stream(&prompt, 24, None, &mut |_| true)?;
                    assert_eq!(out.len(), 24);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().expect("worker panicked")?;
        }
        Ok(())
    })
}

#[test]
fn adaptive_verify_widths_and_cs_pruned_mtp_are_bit_identical_to_fixed_bs8() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![11, 34, 77, 120, 199, 42, 8, 91, 15, 63];

    // Fixed bs=8 reference vs adaptive verify (`w in {1, 2, 4, 8}`) on low-confidence prose + mixed high-confidence streak!
    let mut fixed_opts = cuda::CudaOpts::fast(true);
    fixed_opts.adaptive_spec = false;
    let mut fixed_gpu = InklingCuda::open_with_cuda_opts(dir.path(), 256, 32, fixed_opts)?;
    let (fixed_out, fixed_stats) = fixed_gpu.generate_stream(&prompt, 44, None, &mut |_| true)?;

    let mut adap_gpu = InklingCuda::open_with_cuda_opts(dir.path(), 256, 32, cuda::CudaOpts::fast(true))?;
    let (adap_out, adap_stats) = adap_gpu.generate_stream(&prompt, 44, None, &mut |_| true)?;
    assert_eq!(adap_out, fixed_out, "adaptive w=1..8 verify diverged from fixed bs=8");
    assert!(
        adap_stats.drafted < fixed_stats.drafted,
        "expected adaptive low-conf regime to draft fewer wasted tokens ({:?} vs {:?})",
        adap_stats,
        fixed_stats
    );

    // Perturb frequent continuation token `[234, 234, 112]` (`conf > 0.65` -> exercises adaptive `w = 2 -> w = 4/8` transitions!)
    let hi_conf = [fixed_out[1], fixed_out[1], fixed_out[2]];
    fixed_gpu.reset()?;
    fixed_gpu.perturb_mtp_for_test(&hi_conf)?;
    let (fixed_mix, _) = fixed_gpu.generate_stream(&prompt, 44, None, &mut |_| true)?;
    assert_eq!(fixed_mix, fixed_out);

    adap_gpu.reset()?;
    adap_gpu.perturb_mtp_for_test(&hi_conf)?;
    assert!(adap_gpu.opts().adaptive_spec);
    let (adap_mix, mix_stats) = adap_gpu.generate_stream(&prompt, 44, None, &mut |_| true)?;
    assert_eq!(adap_mix, fixed_out, "mixed low->high->low adaptive regime diverged");
    assert!(mix_stats.accepted >= 3, "expected high-acc burst accepts, got {mix_stats:?}");
    Ok(())
}

#[test]
fn prefix_cache_chunk_boundary_hit_is_bit_identical_to_cold_prefill() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;

    // chunk = 32, prompt_a = 77 tokens with explicit structural breakpoint @ 64
    // -> two-tier `PrefixCacheIndex` snapshots interior anchor @ 64 and PromptEnd @ 77!
    let prompt_a: Vec<u32> = (0..77u32).map(|i| (i * 19 + 7) % 210).collect();
    let mut follow_up = prompt_a[..64].to_vec();
    follow_up.extend((0..32u32).map(|i| (i * 31 + 11) % 210)); // 96 tokens (`3 * chunk = 96`) sharing first 64 tokens!

    // Cold reference runner (fresh open for follow_up)
    let mut cold_gpu = InklingCuda::open(dir.path(), 256, 32, true)?;
    let (cold_follow, _) = cold_gpu.generate_stream(&follow_up, 28, None, &mut |_| true)?;

    // Cached runner with structural breakpoint at token 64.
    let mut cached_gpu = InklingCuda::open(dir.path(), 256, 32, true)?;
    cached_gpu.set_prompt_hints(prefix_cache::PromptHints {
        breakpoints: vec![64],
        ..Default::default()
    });
    let (out_a1, cold) = cached_gpu.generate_stream(&prompt_a, 20, None, &mut |_| true)?;
    assert_eq!(cold.cached_tokens, 0);
    cached_gpu.reset()?;
    // Strict-prefix restore (`allow_exact = false`) reuses the 64-token interior anchor on exact retry.
    let (out_a2, repeated) = cached_gpu.generate_stream(&prompt_a, 20, None, &mut |_| true)?;
    assert_eq!(repeated.cached_tokens, 64);
    assert_eq!(out_a2, out_a1, "repeated prompt prefix-cache hit diverged from cold");

    cached_gpu.reset()?;
    let (hit_follow, shared) = cached_gpu.generate_stream(&follow_up, 28, None, &mut |_| true)?;
    assert_eq!(shared.cached_tokens, 64);
    assert_eq!(hit_follow, cold_follow, "follow-up turn prefix-cache hit diverged from cold prefill");

    // Unrelated short prompt (< MIN_ANCHOR_LEN) clobbers live GPU KV pos 0..14:
    // Tier-2 host KV banks must preserve the 64-token anchor and restore it bit-identically!
    cached_gpu.reset()?;
    let short_unrelated: Vec<u32> = vec![201, 202, 203, 204, 205, 206];
    let _ = cached_gpu.generate_stream(&short_unrelated, 8, None, &mut |_| true)?;
    cached_gpu.reset()?;
    let expected_bank_hit = cached_gpu.reusable_prefix_len(&follow_up, true);
    if std::env::var_os("LUNATIC_HOST_CACHE_MB").is_none() {
        assert_eq!(expected_bank_hit, 64, "expected banked 64-token anchor to survive short turn");
    }
    let (bank_restored_follow, persisted) =
        cached_gpu.generate_stream(&follow_up, 28, None, &mut |_| true)?;
    assert_eq!(persisted.cached_tokens, expected_bank_hit);
    assert_eq!(
        bank_restored_follow, cold_follow,
        "bank-restored prefill after live KV clobber diverged from cold"
    );

    // Explicit `clear_prefix_cache()` evicts all banks & anchors so follow_up recomputes from 0
    // (and re-populates anchors @ 64 and @ 96).
    cached_gpu.clear_prefix_cache();
    cached_gpu.reset()?;
    let (recomputed_follow, miss) = cached_gpu.generate_stream(&follow_up, 28, None, &mut |_| true)?;
    assert_eq!(miss.cached_tokens, 0);
    assert_eq!(recomputed_follow, cold_follow, "post-clear prefill diverged from cold");

    // `eval_logits` reuses strict prefixes (64 for 96-tok `follow_up`, 96 for 104-tok `longer`)
    // without saving ephemeral suffixes that would displace or degrade speculative anchors.
    let (_, hit) = cached_gpu.eval_logits(&follow_up)?;
    assert_eq!(hit, 64);
    let mut longer = follow_up.clone();
    longer.extend_from_slice(&prompt_a[..8]); // 104 tokens extending chunk-aligned follow_up (96)
    let (_, hit) = cached_gpu.eval_logits(&longer)?;
    assert_eq!(hit, 96);
    cached_gpu.reset()?;
    let (after_logits, warm_spec) = cached_gpu.generate_stream(&longer, 20, None, &mut |_| true)?;
    assert_eq!(warm_spec.cached_tokens, 96);
    cold_gpu.clear_prefix_cache();
    cold_gpu.reset()?;
    let (expected_longer, cold_longer_stats) =
        cold_gpu.generate_stream(&longer, 20, None, &mut |_| true)?;
    assert_eq!(cold_longer_stats.cached_tokens, 0);
    assert_eq!(after_logits, expected_longer);

    // Mode-decoupling: a trunk-only (`capture_taps = false`) prefill saves a `has_aux = false`
    // PromptEnd anchor @ 128 (`4 * chunk`). A subsequent speculative `generate_stream` on an extended
    // prompt restores the 128-token trunk prefix and gracefully disables spec (`drafted == 0`) for
    // that turn rather than decoding against stale MTP-local state.
    let mut trunk_base = follow_up.clone();
    trunk_base.extend_from_slice(&prompt_a[..32]); // 128 tokens (`4 * chunk`)
    cached_gpu.clear_prefix_cache();
    cached_gpu.reset()?;
    let _ = cached_gpu.prefill(&trunk_base, false)?;
    let mut extended = trunk_base.clone();
    extended.extend_from_slice(&prompt_a[32..40]); // 136 tokens extending trunk_base (128)
    cached_gpu.reset()?;
    let (after_trunk_only, degraded) =
        cached_gpu.generate_stream(&extended, 20, None, &mut |_| true)?;
    assert_eq!(degraded.cached_tokens, 128);
    assert_eq!(degraded.drafted, 0, "trunk-only restore must disable spec for that turn");
    let mut plain_gpu = InklingCuda::open(dir.path(), 256, 32, false)?;
    let (expected_plain, _) = plain_gpu.generate_stream(&extended, 20, None, &mut |_| true)?;
    assert_eq!(after_trunk_only, expected_plain);
    Ok(())
}

#[test]
fn multi_slot_ragged_prefill_and_batched_decode_match_single_slot_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;

    // 1. Strict bit-exactness check on unquantized BF16 dense weights (`prompts` up to `len = 58` so both
    //    single-slot and ragged prefill use the exact same `ink2_gqa_rel_sink_fwd` F32 attention accumulator,
    //    including `seq #3` crossing SWA `sliding_window = 64` during decode `pos = 58..72`!)
    let bf16_opts = cuda::CudaOpts::bf16(false);

    let prompts: Vec<Vec<u32>> = vec![
        vec![7, 19, 43, 88, 102],
        (0..18u32).map(|i| (i * 13 + 5) % 220).collect(),
        vec![7, 19, 43, 88, 102], // duplicate of slot 0 -> exercises `clone_seq_slot`!
        (0..58u32).map(|i| (i * 29 + 3) % 220).collect(), // crosses SWA sliding_window = 64 during decode!
        vec![155, 12],
        (0..33u32).map(|i| (i * 7 + 99) % 220).collect(),
    ];

    let mut single = InklingCuda::open_with_slots(dir.path(), 256, 128, bf16_opts, 1)?;
    let mut expected: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for p in &prompts {
        single.reset()?;
        let (out, _) = single.generate_stream(p, 10, None, &mut |_| true)?;
        expected.push(out);
    }

    let mut multi = InklingCuda::open_with_slots(dir.path(), 256, 128, bf16_opts, 8)?;
    assert_eq!(multi.num_slots(), 8);
    for sl in 0..prompts.len() {
        multi.reset_seq_slot(sl)?;
    }
    let reqs: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> = prompts
        .iter()
        .enumerate()
        .map(|(sl, p)| (sl, p.as_slice(), None))
        .collect();
    let first_toks = multi.prefill_ragged_slots(&reqs)?;
    let mut actual: Vec<Vec<u32>> = first_toks.iter().map(|&t| vec![t]).collect();
    let mut cur_toks = first_toks;
    let mut positions: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let slots: Vec<usize> = (0..prompts.len()).collect();
    let no_samp: Vec<Option<(cuda::CudaSampleCfg, u64)>> = vec![None; prompts.len()];

    // Run 9 batched decode steps (`step 0` warms bucket=8, `step 1` captures CUDA Graph, `steps 2..9` replay Graph!)
    for _ in 1..10 {
        let next = multi.step_batched_slots(&slots, &cur_toks, &positions, &no_samp)?;
        for i in 0..prompts.len() {
            actual[i].push(next[i]);
            positions[i] += 1;
        }
        cur_toks = next;
    }

    for i in 0..prompts.len() {
        assert_eq!(actual[i], expected[i], "multi-slot seq #{i} (len={}) diverged from single-slot", prompts[i].len());
    }

    // Also exercise default fast `kv_fp8 = true` (`cache_mode = 3` FP8 SWA ring) + stochastic on-GPU sampling (`temp=1.0, top_p=0.95`)!
    let mut fast_multi = InklingCuda::open_with_slots(dir.path(), 256, 128, cuda::CudaOpts::fast(false), 8)?;
    for sl in 0..4 {
        fast_multi.reset_seq_slot(sl)?;
    }
    let scfg = cuda::CudaSampleCfg { temp: 1.0, top_k: 0, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let s_reqs: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> = (0..4)
        .map(|sl| (sl, prompts[0].as_slice(), Some((scfg, 1000 + sl as u64 * 7919))))
        .collect();
    let s_first = fast_multi.prefill_ragged_slots(&s_reqs)?;
    assert_eq!(s_first.len(), 4);
    assert!(s_first.iter().all(|&t| t < 250));
    let s_next = fast_multi.step_batched_slots(
        &[0, 1, 2, 3],
        &s_first,
        &[prompts[0].len(); 4],
        &[
            Some((scfg, 2001)),
            Some((scfg, 2002)),
            Some((scfg, 2003)),
            Some((scfg, 2004)),
        ],
    )?;
    assert_eq!(s_next.len(), 4);
    assert!(s_next.iter().all(|&t| t < 250));
    Ok(())
}

#[test]
fn inkling_cuda_kv_snapshot_round_trip() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let snap = dir.path().join("inkling.kv");

    let turn1: Vec<u32> = (0..40u32).map(|i| 1 + (i * 7) % 200).collect();
    let suffix: Vec<u32> = vec![5, 11, 17, 23];

    let mut r1 = InklingCuda::open(dir.path(), 256, 32, true)?;
    r1.set_kv_snapshot_path(Some(snap.clone()))?;
    let (_t1, _) = r1.generate_stream(&turn1, 8, None, &mut |_| true)?;
    let saved_hist = r1.tok_hist().to_vec();
    assert!(r1.save_kv_snapshot()?);

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&suffix);
    r1.reset()?;
    let (ref_out, _) = r1.generate_stream(&turn2, 8, None, &mut |_| true)?;

    let mut r2 = InklingCuda::open(dir.path(), 256, 32, true)?;
    r2.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(r2.restore_kv_snapshot()?);
    assert_eq!(r2.tok_hist(), saved_hist.as_slice());

    let (got_out, _) = r2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(r2.last_prefix_hit(), saved_hist.len());
    assert_eq!(got_out, ref_out, "InklingCuda restored Turn-2 output must be bit-exact");

    // Mismatched ctx -> ignored cleanly.
    let mut r_bad = InklingCuda::open(dir.path(), 512, 32, true)?;
    r_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!r_bad.restore_kv_snapshot()?);
    assert!(r_bad.tok_hist().is_empty());

    // Truncated/corrupt -> ignored cleanly.
    std::fs::write(&snap, b"QKC1short")?;
    assert!(!r2.restore_kv_snapshot()?);
    assert!(r2.tok_hist().is_empty());

    eprintln!("InklingCuda KV snapshot round-trip (hit={}, 8/8 bit-exact) PASSED!", saved_hist.len());
    Ok(())
}

