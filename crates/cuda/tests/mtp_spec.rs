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
    let scfg = CudaSampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05 };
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
    let scfg = CudaSampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05 };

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
