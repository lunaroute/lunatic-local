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

    let mut odd = full.clone();
    odd.text.num_key_value_heads = 3;
    odd.text.swa_num_key_value_heads = 3;
    assert!(odd.sharded(2).is_err(), "odd KV heads must reject TP=2 cleanly");
    assert!(odd.sharded(4).is_err(), "odd KV heads must reject TP=4 cleanly");

    // TP=4 sharding (toy dims 4 heads / 2 KV heads are not divisible by 4; widen to 8 / 4).
    let mut wide = full.clone();
    wide.text.num_attention_heads = 8;
    wide.text.swa_num_attention_heads = 8;
    wide.text.num_key_value_heads = 4;
    wide.text.swa_num_key_value_heads = 4;
    let q4 = wide.sharded(4)?;
    assert_eq!(q4.text.num_attention_heads, 2);
    assert_eq!(q4.text.num_key_value_heads, 1);
    assert_eq!(q4.text.swa_num_attention_heads, 2);
    assert_eq!(q4.text.swa_num_key_value_heads, 1);
    assert_eq!(q4.text.intermediate_size * 4, wide.text.intermediate_size);
    assert_eq!(q4.mtp, wide.mtp);

    // 64-block intermediate split (real Inkling-2-Mini `inter=1152`):
    // TP=2 stays uniform (576 each); TP=4 uses 64-aligned [320, 320, 256, 256].
    assert_eq!(Inkling2Config::ink_inter_split(1152, 0, 2)?, (0, 576));
    assert_eq!(Inkling2Config::ink_inter_split(1152, 1, 2)?, (576, 576));
    assert_eq!(Inkling2Config::ink_inter_split(1152, 0, 4)?, (0, 320));
    assert_eq!(Inkling2Config::ink_inter_split(1152, 1, 4)?, (320, 320));
    assert_eq!(Inkling2Config::ink_inter_split(1152, 2, 4)?, (640, 256));
    assert_eq!(Inkling2Config::ink_inter_split(1152, 3, 4)?, (896, 256));
    let mut real_inter = wide.clone();
    real_inter.text.intermediate_size = 1152;
    let local_inters: Vec<usize> = (0..4)
        .map(|r| real_inter.sharded_rank(4, r).map(|c| c.text.intermediate_size))
        .collect::<Result<_>>()?;
    assert_eq!(local_inters, vec![320, 320, 256, 256]);
    assert_eq!(local_inters.iter().sum::<usize>(), 1152);
    let mut bad_inter = wide.clone();
    bad_inter.text.intermediate_size = 290;
    assert!(bad_inter.sharded_rank(4, 0).is_err(), "inter not divisible by tp_size must reject TP=4");
    Ok(())
}

#[test]
fn tp1_and_tp4_inkling_match_logits_and_greedy_tokens() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    if Device::count().unwrap_or(0) < 4 {
        eprintln!("skipping TP=4 Inkling GPU run: needs 4 CUDA GPUs");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    // Widen heads/inter so projections and the NVFP4 K=64 MMA tiles shard cleanly over 4 ranks
    // (GQA ratio 2 preserved; local intermediate_size = 256 / 4 = 64).
    cfg.text.num_attention_heads = 8;
    cfg.text.swa_num_attention_heads = 8;
    cfg.text.num_key_value_heads = 4;
    cfg.text.swa_num_key_value_heads = 4;
    cfg.text.intermediate_size = 256;
    if let Some(m) = cfg.mtp.as_mut() {
        m.intermediate_size = 512;
    }
    cuda::toy_ckpt::write_toy_checkpoint_with_cfg(dir.path(), &cfg)?;
    let opts = CudaOpts::fast(true);

    let mut tp1 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 1, None)?;
    let mut tp4 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 4, None)?;
    assert_eq!(tp4.tp_size(), 4);
    assert_eq!(tp4.vram_used_per_rank()?.len(), 4);

    let seq = [3u32, 7, 11, 5, 19, 2, 13, 23];
    tp1.reset()?;
    tp4.reset()?;
    for (pos, &tok) in seq.iter().enumerate() {
        let (p1, l1) = tp1.step_logits(tok, pos)?;
        let (p4, l4) = tp4.step_logits(tok, pos)?;
        let dot: f64 = l1.iter().zip(&l4).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n4: f64 = l4.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (n1 * n4);
        let max_diff = l1
            .iter()
            .zip(&l4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("TP=1 vs TP=4 pos={pos}: p1={p1} p4={p4} cos={cos:.6} max_diff={max_diff:.5}");
        assert!(
            cos > 0.96 && max_diff < 0.85,
            "TP=1 vs TP=4 diverged at pos {pos}: cos={cos} max_diff={max_diff}"
        );
    }

    // Greedy generation parity (TP4 DSpark speculative must be self-consistent with TP4 plain M=1).
    tp4.reset()?;
    let (toks, _) = tp4.generate_stream(&seq, 20, None, &mut |_| true)?;
    assert_eq!(toks.len(), 20);
    let mut tp4_plain = CudaEngine::open_auto(dir.path(), None, 256, 32, opts.with_mtp(false), 1, 4, None)?;
    tp4_plain.reset()?;
    let (plain_toks, _) = tp4_plain.generate_stream(&seq, 20, None, &mut |_| true)?;
    assert_eq!(toks, plain_toks, "TP=4 DSpark must be bit-exact with TP=4 plain m=1");
    Ok(())
}

#[test]
fn tp1_and_tp4_inkling_uneven_inter_split_parity() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    if Device::count().unwrap_or(0) < 4 {
        eprintln!("skipping TP=4 Inkling uneven-inter GPU run: needs 4 CUDA GPUs");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    cfg.text.num_attention_heads = 8;
    cfg.text.swa_num_attention_heads = 8;
    cfg.text.num_key_value_heads = 4;
    cfg.text.swa_num_key_value_heads = 4;
    // 320 = 5 * 64 blocks -> TP=4 uneven [128, 64, 64, 64].
    cfg.text.intermediate_size = 320;
    if let Some(m) = cfg.mtp.as_mut() {
        m.intermediate_size = 512;
    }
    cuda::toy_ckpt::write_toy_checkpoint_with_cfg(dir.path(), &cfg)?;
    let opts = CudaOpts::fast(true);
    let mut tp1 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 1, None)?;
    let mut tp4 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts.with_mtp(false), 1, 4, None)?;
    assert_eq!(tp4.tp_size(), 4);
    let seq = [3u32, 7, 11, 5, 19, 2, 13, 23];
    tp1.reset()?;
    tp4.reset()?;
    for (pos, &tok) in seq.iter().enumerate() {
        let (p1, l1) = tp1.step_logits(tok, pos)?;
        let (p4, l4) = tp4.step_logits(tok, pos)?;
        let dot: f64 = l1.iter().zip(&l4).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n4: f64 = l4.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (n1 * n4);
        let max_diff = l1.iter().zip(&l4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("uneven TP=1 vs TP=4 pos={pos}: p1={p1} p4={p4} cos={cos:.6} max_diff={max_diff:.5}");
        assert!(cos > 0.96 && max_diff < 0.85, "uneven TP=1 vs TP=4 diverged at pos {pos}: cos={cos} max_diff={max_diff}");
    }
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

#[test]
fn tp2_inkling_host_kv_bank_pinned_base_and_mode_decoupling_bit_exact() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let opts = CudaOpts::fast(true);

    let mut eng = if Device::count()? >= 2 {
        CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 2, None)?
    } else {
        CudaEngine::open_hf_tp2_simulated_on_single_gpu(dir.path(), Device::get(0)?, 256, 32, opts, 1)?
    };

    let base: Vec<u32> = (0..25).map(|i| ((i * 5 + 3) % 180 + 2) as u32).collect();
    let mut prompt_a = base.clone();
    prompt_a.extend((25..80).map(|i| ((i * 7 + 11) % 180 + 2) as u32));
    let mut prompt_a_turn2 = prompt_a.clone();
    prompt_a_turn2.extend([19, 27, 35, 43, 51, 59, 67, 75]);

    // 1. Cold reference (tokens + logits).
    let (cold_toks, _) = eng.chat_stream(&prompt_a_turn2, 12, None, &mut |_| true)?;
    assert_eq!(eng.last_prefix_hit(), 0);
    let (cold_logits, _) = eng.eval_logits(&prompt_a_turn2)?;

    // 2. Fresh engine: populate Session A with PinnedBase(25) + Structural(55) + PromptEnd(80).
    let mut eng2 = if Device::count()? >= 2 {
        CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 2, None)?
    } else {
        CudaEngine::open_hf_tp2_simulated_on_single_gpu(dir.path(), Device::get(0)?, 256, 32, opts, 1)?
    };
    eng2.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(25),
        breakpoints: vec![55],
        session_key: Some(11),
        ..Default::default()
    });
    let _ = eng2.chat_stream(&prompt_a, 6, None, &mut |_| true)?;
    assert_eq!(eng2.last_prefix_hit(), 0);

    // 2b. Live-VRAM restore reference (same chunk splits, need_kv_copy == false!).
    let (live_toks, _) = eng2.chat_stream(&prompt_a_turn2, 12, None, &mut |_| true)?;
    assert_eq!(eng2.last_prefix_hit(), 80);
    let (live_logits, live_eval_hit) = eng2.eval_logits(&prompt_a_turn2)?;
    assert!(live_eval_hit >= 80);

    // 3. Overwrite ENTIRE live GPU VRAM arena with a 110-token unrelated prompt + interleave eval_logits!
    let churn: Vec<u32> = (0..110).map(|i| ((i * 13 + 77) % 180 + 2) as u32).collect();
    eng2.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(20),
        breakpoints: Vec::new(),
        session_key: Some(22),
        ..Default::default()
    });
    let _ = eng2.chat_stream(&churn, 4, None, &mut |_| true)?;
    let _ = eng2.eval_logits(&churn[..30])?;

    // 4. Resume Session A turn 2 -> MUST restore from pinned host KV bank (`hit >= 80`) with BIT-IDENTICAL tokens & logits!
    eng2.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(25),
        breakpoints: vec![55],
        session_key: Some(11),
        ..Default::default()
    });
    let (hb_toks, _) = eng2.chat_stream(&prompt_a_turn2, 12, None, &mut |_| true)?;
    assert!(eng2.last_prefix_hit() >= 80, "expected host KV bank hit >= 80, got {}", eng2.last_prefix_hit());
    assert_eq!(hb_toks, live_toks, "Inkling TP=2 host-bank restored tokens differ from live VRAM restore!");

    let _ = eng2.chat_stream(&churn, 4, None, &mut |_| true)?;
    let (hb_logits, hb_eval_hit) = eng2.eval_logits(&prompt_a_turn2)?;
    assert!(hb_eval_hit >= 80, "expected eval_logits host-bank hit >= 80, got {hb_eval_hit}");
    let max_d_live = live_logits
        .iter()
        .zip(&hb_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_d_cold = cold_logits
        .iter()
        .zip(&hb_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f64 = cold_logits.iter().zip(&hb_logits).map(|(&a, &b)| a as f64 * b as f64).sum();
    let nc: f64 = cold_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nh: f64 = hb_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let cos_cold = dot / (nc * nh);
    println!("Inkling TP=2 host-bank restore: max_diff_vs_live={max_d_live:.6} cos_vs_cold={cos_cold:.6} max_diff_vs_cold={max_d_cold:.6}");
    assert!(max_d_live < 1e-4, "Inkling TP=2 host-bank vs live VRAM restore must be exact: {max_d_live:.6}");
    assert!(
        cos_cold > 0.965 && max_d_cold < 0.85,
        "Inkling TP=2 host-bank vs cold drift too large: cos={cos_cold:.6} max_diff={max_d_cold:.6}"
    );
    let _ = cold_toks;

    // 5. Churn 4 unrelated throwaway sessions -> PinnedBase(25) MUST survive in dedicated base_bank!
    for s in 0..4u32 {
        let u: Vec<u32> = (0..50).map(|i| ((i * (s as usize + 19) + s as usize * 7 + 4) % 180 + 2) as u32).collect();
        eng2.set_prompt_hints(prefix_cache::PromptHints {
            base_end: Some(22),
            breakpoints: Vec::new(),
            session_key: Some(500 + s as u64),
            ..Default::default()
        });
        let _ = eng2.chat_stream(&u, 4, None, &mut |_| true)?;
    }
    let mut compacted = base.clone();
    compacted.extend([90, 91, 92, 93, 94, 95, 96, 97]);
    let (_, comp_hit) = eng2.eval_logits(&compacted)?;
    assert_eq!(comp_hit, 25, "Inkling PinnedBase(25) must survive 4 throwaway sessions, got {comp_hit}");
    Ok(())
}

#[test]
fn tp2_inkling_sampled_spec_and_m1_fallback_stay_rank_locked_and_deterministic() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 16, top_p: 0.95, min_p: 0.02, presence_penalty: 0.0 };
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 7 + 5) % 180 + 2) as u32).collect();

    for with_spec in [true, false] {
        if with_spec {
            unsafe { std::env::set_var("INK_SPEC_W", "4"); }
        } else {
            unsafe { std::env::remove_var("INK_SPEC_W"); }
        }
        let opts = CudaOpts::fast(with_spec);
        let mut eng = if Device::count()? >= 2 {
            CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 2, None)?
        } else {
            CudaEngine::open_hf_tp2_simulated_on_single_gpu(dir.path(), Device::get(0)?, 256, 32, opts, 1)?
        };
        let (toks_a, stats_a) = eng.generate_stream(&prompt, 18, Some((&scfg, 42)), &mut |_| true)?;
        assert_eq!(toks_a.len(), 18);
        if with_spec {
            assert!(stats_a.drafted > 0, "TP=2 sampled Inkling with MTP must enter speculative verification");
        }
        // Replay with identical seed must produce identical tokens, and follow-up eval_logits on
        // the extended history must match TP=1 (proving Rank 0 & Rank 1 never diverged!).
        eng.reset()?;
        let (toks_b, _) = eng.generate_stream(&prompt, 18, Some((&scfg, 42)), &mut |_| true)?;
        unsafe { std::env::remove_var("INK_SPEC_W"); }
        assert_eq!(toks_a, toks_b, "TP=2 sampled Inkling seed replay diverged (with_spec={with_spec})");

        let mut ext = prompt.clone();
        ext.extend_from_slice(&toks_a[..8]);
        let (tp2_logits, _) = eng.eval_logits(&ext)?;
        let mut tp1 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 1, Some("0"))?;
        let (tp1_logits, _) = tp1.eval_logits(&ext)?;
        let dot: f64 = tp1_logits.iter().zip(&tp2_logits).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = tp1_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n2: f64 = tp2_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (n1 * n2);
        let max_d = tp1_logits
            .iter()
            .zip(&tp2_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(cos > 0.965 && max_d < 0.85, "post-sampled TP=2 vs TP=1 logits diverged: cos={cos} max_d={max_d}");
    }
    Ok(())
}

#[test]
fn inkling_cluster_rdma_tp2_matches_tp1_hf_mtp_sampled_and_mm() -> Result<()> {
    if !has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("[skip] inkling_cluster_rdma_tp2: no CUDA/RoCEv2");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let prompt: Vec<u32> = vec![1, 5, 11, 17, 23, 29, 31, 37];
    let opts = CudaOpts::fast(true);

    let mut tp1 = CudaEngine::open_auto(dir.path(), None, 256, 32, opts, 1, 1, Some("0"))?;
    let (tp1_logits, _) = tp1.eval_logits(&prompt)?;
    let n_embd = tp1.n_embd();
    // Synthetic multimodal image segment (`2` patch embeddings of `n_embd` floats).
    let fake_img = model::vision::EncodedImage {
        n_tokens: 2,
        embds: (0..2 * n_embd).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect(),
        nx: 2,
        ny: 1,
        is_mrope: false,
        encode_ms: 0.0,
    };
    let mm_segs = [
        model::vision::InputSegment::Text(&prompt[..3]),
        model::vision::InputSegment::Image(&fake_img),
        model::vision::InputSegment::Text(&prompt[3..]),
    ];
    tp1.reset()?;
    let (tp1_mm_logits, _) = tp1.eval_logits_mm(&mm_segs)?;
    drop(tp1);

    // Force speculative draft width 4 on random toy weights (whose confidence is ~1/V) so
    // `TpInklingDraftSync::Remote` exercises both `publish_round` and `publish_verdict`.
    unsafe { std::env::set_var("INK_SPEC_W", "4"); }
    let scfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 16, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let mut local_tp2 = CudaEngine::open_hf_tp2_simulated_on_single_gpu(
        dir.path(),
        Device::get(0)?,
        256,
        32,
        opts,
        1,
    )?;
    let (local_tp2_greedy, _) = local_tp2.generate_stream(&prompt, 12, None, &mut |_| true)?;
    local_tp2.reset()?;
    let (local_tp2_sampled, _) = local_tp2.generate_stream(&prompt, 12, Some((&scfg, 42)), &mut |_| true)?;
    local_tp2.reset()?;
    let (local_tp2_mm_out, _) = local_tp2.chat_stream_mm(&mm_segs, 6, None, &mut |_| true)?;
    drop(local_tp2);

    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let worker = std::thread::spawn(move || cuda::engine::run_cluster_worker_with_listener(listener, true, 0));
    let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
    let mut eng = CudaEngine::open_inkling_cluster(dir.path(), None, 256, 32, opts, &peer)?;
    assert!(eng.has_mtp());

    let (cl_logits, _) = eng.eval_logits(&prompt)?;
    let cos = {
        let dot: f64 = tp1_logits.iter().zip(&cl_logits).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = tp1_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n2: f64 = cl_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        dot / (n1 * n2)
    };
    assert!(cos > 0.99, "Inkling cluster eval_logits cos={cos:.6}");

    // Greedy + MTP speculative decode over RDMA + TpInklingDraftSync::Remote must match local TP=2 bit-for-bit!
    eng.reset()?;
    let (cl_greedy, st_greedy) = eng.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(cl_greedy, local_tp2_greedy, "Inkling cluster greedy+MTP diverged from local TP=2");
    assert!(st_greedy.drafted > 0, "Inkling cluster MTP must draft tokens");

    // Sampled + MTP speculative decode with verdict sync over RDMA must match local TP=2 bit-for-bit!
    eng.reset()?;
    let (sa, _) = eng.generate_stream(&prompt, 12, Some((&scfg, 42)), &mut |_| true)?;
    assert_eq!(sa, local_tp2_sampled, "Inkling cluster sampled+MTP diverged from local TP=2");
    eng.reset()?;
    let (sb, _) = eng.generate_stream(&prompt, 12, Some((&scfg, 42)), &mut |_| true)?;
    assert_eq!(sa, sb, "Inkling cluster sampled replay diverged");

    eng.reset()?;
    let mut seen = 0usize;
    let (short_out, _) = eng.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 4
    })?;
    assert_eq!(short_out, local_tp2_greedy[..4]);

    // Multimodal WireSegment + binary blob forwarding (`EvalLogitsMm` & `GenerateMm`).
    eng.reset()?;
    let (cl_mm_logits, _) = eng.eval_logits_mm(&mm_segs)?;
    let mm_cos = {
        let dot: f64 = tp1_mm_logits.iter().zip(&cl_mm_logits).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = tp1_mm_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let n2: f64 = cl_mm_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        dot / (n1 * n2)
    };
    assert!(mm_cos > 0.99, "Inkling cluster EvalLogitsMm cos={mm_cos:.6}");
    eng.reset()?;
    let (mm_out, _) = eng.chat_stream_mm(&mm_segs, 6, None, &mut |_| true)?;
    assert_eq!(mm_out, local_tp2_mm_out, "Inkling cluster GenerateMm diverged from local TP=2");

    eng.shutdown_cluster();
    drop(eng);
    unsafe { std::env::remove_var("INK_SPEC_W"); }
    worker.join().expect("inkling worker join")?;
    Ok(())
}

#[test]
fn tp2_inkling_eval_logits_batch_segmented_invariants() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    let opts = CudaOpts::fast(false);
    let mut eng = CudaEngine::open_hf_tp2_simulated_on_single_gpu(
        dir.path(),
        Device::get(0)?,
        256,
        32,
        opts,
        1,
    )?;

    let prefix: [u32; 20] = [1, 7, 13, 29, 41, 53, 67, 83, 97, 101, 5, 19, 31, 43, 59, 71, 79, 89, 103, 107];
    let s0: [u32; 3] = [11, 22, 33];
    let s1: [u32; 5] = [44, 55, 66, 77, 88];
    let s2: [u32; 2] = [99, 105];
    let suffixes: [&[u32]; 3] = [&s0, &s1, &s2];

    let mut eng_tp1 = cuda::InklingCuda::open(dir.path(), 256, 32, false)?;
    let (fwd_tp1, _) = eng_tp1.eval_logits_batch(&prefix, &suffixes)?;

    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for suf in &suffixes {
        eng.reset()?;
        let mut full = prefix.to_vec();
        full.extend_from_slice(suf);
        let (l, _) = eng.eval_logits(&full)?;
        seq_ref.push(l);
    }

    eng.reset()?;
    let (fwd, hit_fwd) = eng.eval_logits_batch(&prefix, &suffixes)?;
    assert_eq!(fwd.len(), suffixes.len());
    assert_eq!(hit_fwd, 2 * prefix.len());

    let rev_sufs: [&[u32]; 3] = [&s2, &s1, &s0];
    let (rev, hit_rev) = eng.eval_logits_batch(&prefix, &rev_sufs)?;
    assert!(hit_rev >= prefix.len());

    let mut max_seq_diff = 0.0f32;
    let mut max_rev_diff = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut min_tp_cos = 1.0f64;
    for (i, (g_l, r_l)) in fwd.iter().zip(&seq_ref).enumerate() {
        let rev_l = &rev[suffixes.len() - 1 - i];
        let tp1_l = &fwd_tp1[i];
        let d_seq = g_l.iter().zip(r_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_rev = g_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cos = |u: &[f32], v: &[f32]| -> f64 {
            let dot: f64 = u.iter().zip(v).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let na = u.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb = v.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        min_cos = min_cos.min(cos(g_l, r_l));
        min_tp_cos = min_tp_cos.min(cos(g_l, tp1_l));
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
    }
    eprintln!(
        "Inkling TP=2 segmented eval_logits_batch: min_cos={min_cos:.6}, min_tp2_vs_tp1_cos={min_tp_cos:.6}, max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
    );
    assert!(min_cos > 0.97, "Inkling TP=2 min_cos={min_cos:.6}");
    assert!(min_tp_cos > 0.98, "Inkling TP=2 vs TP=1 batch cos={min_tp_cos:.6}");
    assert_eq!(max_rev_diff, 0.0, "Inkling TP=2 order_rev_diff={max_rev_diff:.6}");

    let mut full0 = prefix.to_vec();
    full0.extend_from_slice(&s0);
    let (after, hit_after) = eng.eval_logits(&full0)?;
    assert_eq!(hit_after, prefix.len());
    let dot: f64 = after.iter().zip(&seq_ref[0]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let na = after.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb = seq_ref[0].iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    assert!(dot / (na * nb) > 0.97, "Inkling TP=2 post-batch cos={:.6}", dot / (na * nb));
    Ok(())
}

