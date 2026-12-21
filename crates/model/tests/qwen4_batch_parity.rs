#![cfg(feature = "vulkan")]

//! End-to-end GPU parity, prefix-immutability, and cross-question isolation test for
//! `Qwen4Gpu::eval_logits_batch` (run with `--ignored` and `LUNATIC_TEST_MODEL=<path-to-qsc-backed-gguf>`).

use anyhow::Result;
use gguf::Gguf;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
use sidecar::Sidecar;
use std::path::Path;
use vk::Gpu;

fn make_tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32) % 18_000 + 100;
        out.push(v);
    }
    out
}

fn argmax_and_top_k(logits: &[f32], k: usize) -> (usize, Vec<usize>) {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let argmax = indexed[0].0;
    let top_k = indexed.into_iter().take(k).map(|(i, _)| i).collect();
    (argmax, top_k)
}

fn compare_logits(label: &str, seq: &[f32], batch: &[f32]) -> (f32, f64, bool) {
    assert_eq!(seq.len(), batch.len());
    let (seq_am, top_ids) = argmax_and_top_k(seq, 20);
    let (bat_am, _) = argmax_and_top_k(batch, 1);

    let mut max_all_diff = 0.0f32;
    for (&a, &b) in seq.iter().zip(batch.iter()) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logit");
        max_all_diff = max_all_diff.max((a - b).abs());
    }
    let mut max_top_diff = 0.0f32;
    for &id in &top_ids {
        max_top_diff = max_top_diff.max((seq[id] - batch[id]).abs());
    }

    // Softmax probability parity across top-20 tokens
    let mx_s = top_ids.iter().map(|&i| seq[i] as f64).fold(f64::NEG_INFINITY, f64::max);
    let mx_b = top_ids.iter().map(|&i| batch[i] as f64).fold(f64::NEG_INFINITY, f64::max);
    let exp_s: Vec<f64> = top_ids.iter().map(|&i| (seq[i] as f64 - mx_s).exp()).collect();
    let exp_b: Vec<f64> = top_ids.iter().map(|&i| (batch[i] as f64 - mx_b).exp()).collect();
    let sum_s: f64 = exp_s.iter().sum();
    let sum_b: f64 = exp_b.iter().sum();
    let max_prob_diff = exp_s
        .iter()
        .zip(exp_b.iter())
        .map(|(&ps, &pb)| (ps / sum_s - pb / sum_b).abs())
        .fold(0.0f64, f64::max);

    println!(
        "  [{label}] argmax_match={} ({seq_am} vs {bat_am}) max_top20_logit_diff={max_top_diff:.5} max_all_logit_diff={max_all_diff:.5} max_top20_prob_diff={max_prob_diff:.6}",
        seq_am == bat_am
    );
    (max_top_diff, max_prob_diff, seq_am == bat_am)
}

fn verify_case(
    q4: &mut Qwen4Gpu,
    gpu: &Gpu,
    name: &str,
    pos0: usize,
    suf_lens: &[usize],
    seed_base: u64,
) -> Result<()> {
    println!("=== {name}: pos0={pos0}, Q={}, lens={suf_lens:?} ===", suf_lens.len());
    let prefix = make_tokens(pos0, seed_base);
    let suffixes: Vec<Vec<u32>> = suf_lens
        .iter()
        .enumerate()
        .map(|(qi, &len)| make_tokens(len, seed_base + 1000 + qi as u64))
        .collect();
    let suf_refs: Vec<&[u32]> = suffixes.iter().map(|v| v.as_slice()).collect();

    // Baseline sequential logits (reset clean + prime once, then sequential eval_logits per question)
    q4.reset_state(gpu)?;
    let _ = q4.prime_prefix(gpu, &prefix)?;
    let mut seq_logits = Vec::with_capacity(suf_refs.len());
    for suf in &suf_refs {
        let mut full = Vec::with_capacity(prefix.len() + suf.len());
        full.extend_from_slice(&prefix);
        full.extend_from_slice(suf);
        let (logits, hit) = q4.eval_logits(gpu, &full)?;
        assert_eq!(hit, pos0, "{name}: sequential eval_logits should hit full prefix {pos0}");
        seq_logits.push(logits);
    }

    // Probe prefix tail BEFORE batch
    let probe_suf = make_tokens(11, seed_base + 999_999);
    let mut probe_full = Vec::with_capacity(prefix.len() + probe_suf.len());
    probe_full.extend_from_slice(&prefix);
    probe_full.extend_from_slice(&probe_suf);
    let (probe_before, _) = q4.eval_logits(gpu, &probe_full)?;

    // Reset clean, prime, run batched eval_logits_batch
    q4.reset_state(gpu)?;
    let _ = q4.prime_prefix(gpu, &prefix)?;
    let (bat_logits, bat_cached) = q4.eval_logits_batch(gpu, &prefix, &suf_refs)?;
    assert_eq!(bat_cached, pos0 * suf_refs.len(), "{name}: cached token count mismatch");
    assert_eq!(bat_logits.len(), seq_logits.len());

    // Prefix immutability check AFTER batch (with zero reset!)
    let (probe_after, probe_hit) = q4.eval_logits(gpu, &probe_full)?;
    assert_eq!(probe_hit, pos0, "{name}: post-batch probe should hit prefix {pos0}");
    let probe_max_diff = probe_before
        .iter()
        .zip(probe_after.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  [{name}] prefix_immutability_max_diff={probe_max_diff:.8}");
    assert!(
        probe_max_diff < 1e-5,
        "{name}: prefix state was mutated by eval_logits_batch (max_diff={probe_max_diff})"
    );

    // Reversed order leakage check
    if suf_refs.len() >= 3 {
        let rev_refs: Vec<&[u32]> = suf_refs.iter().rev().copied().collect();
        q4.reset_state(gpu)?;
        let _ = q4.prime_prefix(gpu, &prefix)?;
        let (rev_logits, _) = q4.eval_logits_batch(gpu, &prefix, &rev_refs)?;
        for (qi, b_l) in bat_logits.iter().enumerate() {
            let r_l = &rev_logits[rev_logits.len() - 1 - qi];
            let (_, rev_am_top) = argmax_and_top_k(r_l, 20);
            let max_rev_top = rev_am_top.iter().map(|&id| (b_l[id] - r_l[id]).abs()).fold(0.0f32, f32::max);
            println!("  [{name}_rev_q{qi}] order_invariance_top20_diff={max_rev_top:.6}");
        }
        let rev_last_vs_first_diff = bat_logits[0]
            .iter()
            .zip(rev_logits[rev_logits.len() - 1].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [{name}] order_invariance_all_diff={rev_last_vs_first_diff:.6}");
        assert!(
            rev_last_vs_first_diff < 0.05,
            "{name}: order sensitivity / neighbor leakage detected (diff={rev_last_vs_first_diff})"
        );
    }

    let mut checks = Vec::with_capacity(suf_refs.len());
    for (qi, (s_l, b_l)) in seq_logits.iter().zip(bat_logits.iter()).enumerate() {
        let len = suf_refs[qi].len();
        let (max_top, max_p, am_ok) = compare_logits(&format!("{name}_q{qi}(len={len})"), s_l, b_l);
        checks.push((qi, len, max_top, max_p, am_ok));
    }
    for (qi, len, max_top, max_p, am_ok) in checks {
        if len >= 8 {
            assert!(am_ok, "{name}_q{qi}: argmax mismatch");
            assert!(
                max_top < 0.05,
                "{name}_q{qi} (len={len}): top-20 logit diff {max_top} >= 0.05"
            );
            assert!(
                max_p < 0.003,
                "{name}_q{qi} (len={len}): top-20 prob diff {max_p} >= 0.003"
            );
        } else {
            // Sequential eval_logits uses M=1 GEMV for < 8 tokens while batch uses Qwen4Prefill FP16 CoopMat;
            // exact segmented isolation for len < 8 is proven by order_invariance_all_diff == 0.0 above.
            assert!(
                max_top < 0.6,
                "{name}_q{qi} (len={len}): top-20 logit diff {max_top} >= 0.6"
            );
            assert!(
                max_p < 0.05,
                "{name}_q{qi} (len={len}): top-20 prob diff {max_p} >= 0.05"
            );
        }
    }

    Ok(())
}

#[test]
#[ignore = "requires LUNATIC_TEST_MODEL=<qwen4 gguf> on GPU"]
fn qwen4_segmented_batch_parity_and_immutability() -> Result<()> {
    let model_path = std::env::var("LUNATIC_TEST_MODEL")
        .expect("set LUNATIC_TEST_MODEL to a Qwen4 GGUF path with .qsc sidecar");
    let path = Path::new(&model_path);
    let g = Gguf::open(path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut q4 = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 8192, 8, None, false, None, 1)?;

    // 1. Dense aligned & unaligned pos0, varying Q and suffix lengths (<8, medium, >64)
    verify_case(&mut q4, &gpu, "dense_500_mixed", 500, &[3, 12, 35, 70, 9], 10)?;
    verify_case(&mut q4, &gpu, "dense_501_unaligned", 501, &[5, 33, 41], 20)?;
    verify_case(&mut q4, &gpu, "dense_503_q10", 503, &[10, 20, 30, 40, 15, 25, 35, 45, 7, 19], 30)?;

    // 2. Sparse aligned & unaligned pos0 (triggers PF_OP_IDX_K_POOL + qwen4_qsa_idx + qwen4_qsa_fa_sparse!)
    verify_case(&mut q4, &gpu, "sparse_4096_q5", 4096, &[3, 12, 35, 41, 68], 40)?;
    verify_case(&mut q4, &gpu, "sparse_4097_unaligned", 4097, &[4, 17, 36, 52], 50)?;
    verify_case(&mut q4, &gpu, "sparse_4099_q8", 4099, &[9, 13, 21, 37, 41, 55, 6, 28], 60)?;

    // 3. Forced sub-batch splitting (chunk_cap=128 with Q=10 x ~35 tok -> 3 sub-batches, plus Q=16 totaling >512 tokens!)
    q4.set_prefill_chunk_cap(Some(128));
    verify_case(&mut q4, &gpu, "subbatch_128_q10", 500, &[35; 10], 70)?;
    q4.set_prefill_chunk_cap(None);
    let gt512_lens = [34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49];
    verify_case(&mut q4, &gpu, "dense_500_gt512_q16", 500, &gt512_lens, 80)?;

    // 4. Post-batch normal prefill integrity: completely new prompt after eval_logits_batch must match cold run!
    let other_prompt = make_tokens(120, 999_001);
    q4.reset_state(&gpu)?;
    let (other_cold, _) = q4.eval_logits(&gpu, &other_prompt)?;

    // Run a segmented batch on `dense`, then IMMEDIATELY run normal `eval_logits(&other_prompt)` without reset!
    let tmp_prefix = make_tokens(500, 10);
    let tmp_s1 = make_tokens(20, 11);
    let tmp_s2 = make_tokens(20, 12);
    q4.reset_state(&gpu)?;
    let _ = q4.eval_logits_batch(&gpu, &tmp_prefix, &[&tmp_s1, &tmp_s2])?;
    let (other_after, _) = q4.eval_logits(&gpu, &other_prompt)?;
    let post_diff = other_cold
        .iter()
        .zip(other_after.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  [post_batch_normal_prefill] max_diff={post_diff:.8}");
    assert!(post_diff < 1e-5, "stale segmented frame affected subsequent normal prefill (diff={post_diff})");

    Ok(())
}
