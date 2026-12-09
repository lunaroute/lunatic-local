#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::config::Inkling2Config;
use cuda::runtime::{has_cuda_gpu, Device};
use cuda::{CudaEngine, CudaOpts};

#[test]
fn inkling2_config_sharding_halves_heads_and_inter_while_preserving_gqa3_and_mtp() -> Result<()> {
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let full = Inkling2Config::load(dir.path())?;
    let sharded = full.sharded(2)?;

    assert_eq!(sharded.text.hidden_size, full.text.hidden_size);
    assert_eq!(sharded.text.num_attention_heads * 2, full.text.num_attention_heads);
    assert_eq!(sharded.text.num_key_value_heads * 2, full.text.num_key_value_heads);
    assert_eq!(sharded.text.intermediate_size * 2, full.text.intermediate_size);
    assert_eq!(
        sharded.text.num_attention_heads / sharded.text.num_key_value_heads,
        full.text.num_attention_heads / full.text.num_key_value_heads,
        "GQA group ratio must remain invariant under TP=2"
    );
    assert_eq!(sharded.mtp, full.mtp, "replicated MTP config must stay unsharded");

    let mut odd = full;
    odd.text.num_key_value_heads = 3;
    odd.text.swa_num_key_value_heads = 3;
    assert!(odd.sharded(2).is_err(), "odd KV heads must reject TP=2 cleanly");
    Ok(())
}

#[test]
fn tp1_and_tp2_inkling_match_logits_speculative_dspark_and_early_sink_stop() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping tp2_inkling_parity GPU run: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let opts = CudaOpts::fast(true);

    let mut tp1 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 1, None)?;
    let mut tp2 = if Device::count()? >= 2 {
        CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 2, None)?
    } else {
        CudaEngine::open_hf_tp2_simulated_on_single_gpu(dir.path(), Device::get(0)?, 256, 32, opts, 1)?
    };
    assert_eq!(tp2.tp_size(), 2);

    let seq = [3u32, 7, 11, 5, 19, 2, 13, 23];
    tp1.reset()?;
    tp2.reset()?;
    for (pos, &tok) in seq.iter().enumerate() {
        let (p1, l1) = tp1.step_logits(tok, pos)?;
        let (p2, l2) = tp2.step_logits(tok, pos)?;
        let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (n1 * n2);
        let max_diff = l1
            .iter()
            .zip(&l2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "TP=1 vs TP=2 pos={pos}: p1={p1} (l={:.3}) p2={p2} (l={:.3}) cos={cos:.6} max_diff={max_diff:.5}",
            l1[p1 as usize], l2[p2 as usize]
        );
        assert!(
            cos > 0.965 && max_diff < 0.85,
            "TP=1 vs TP=2 diverged at pos {pos}: cos={cos} max_diff={max_diff}"
        );
    }

    // Verify TP=2 speculative DSpark is bit-identical to TP=2 plain m=1, AND test early client-disconnect sink stop!
    tp2.reset()?;
    let (spec_toks, _) = tp2.generate_stream(&seq, 20, None, &mut |_| true)?;
    assert_eq!(spec_toks.len(), 20);

    let mut tp2_plain = if Device::count()? >= 2 {
        CudaEngine::open_auto(dir.path(), None, 256, 32, opts.with_mtp(false), 1, 2, None)?
    } else {
        CudaEngine::open_hf_tp2_simulated_on_single_gpu(dir.path(), Device::get(0)?, 256, 32, opts.with_mtp(false), 1)?
    };
    tp2_plain.reset()?;
    let (plain_toks, _) = tp2_plain.generate_stream(&seq, 20, None, &mut |_| true)?;
    assert_eq!(spec_toks, plain_toks, "TP=2 DSpark must be bit-exact with TP=2 plain m=1");

    // Early client disconnect at token #5 must terminate both Rank 0 and Rank 1 cleanly without hanging!
    tp2.reset()?;
    let mut emitted_cnt = 0usize;
    let (short_toks, _) = tp2.generate_stream(&seq, 20, None, &mut |_t| {
        emitted_cnt += 1;
        emitted_cnt < 5
    })?;
    assert_eq!(short_toks.len(), 5);
    assert_eq!(&short_toks[..], &spec_toks[..5]);
    Ok(())
}
