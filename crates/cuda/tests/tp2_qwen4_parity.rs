#![cfg(feature = "cuda")]
//! End-to-end synthetic `qwen4exp` (Qwen4) GGUF + shard-2 PLE test verifying:
//! 1. `TP=1 (HostPread) == TP=2 (HostPread) == TP=2 (VramSharded)` teacher-forced logits & argmax.
//! 2. Bit-exact `plain M=1 == MTP speculative (n_draft=1)` across CUDA Graph capture & replay + early sink stop.
//! 3. Multi-turn GPU `PrefixSlot` snapshot & restore parity vs cold prefill.

use anyhow::Result;
use cuda::qwen4::PleModePref;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use half::f16;
use std::path::Path;
mod common;
use common::{build_toy_qwen4, build_toy_qwen4_parameterized};

#[test]
fn tp1_and_tp2_qwen4_hostpread_vramsharded_mtp_and_prefix_cache_match() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req {
            panic!("CUDA device required");
        }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng_tp1 = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&shard2),
        PleModePref::CpuPread,
        1,
        Some("0"),
    )?;
    assert!(
        matches!(eng_tp1.ple_mode_label(), "HostMmap" | "HostPread"),
        "unexpected host PLE label {}",
        eng_tp1.ple_mode_label()
    );

    let mut eng_tp1_gpu = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&shard2),
        PleModePref::GpuVram,
        1,
        Some("0"),
    )?;
    assert_eq!(eng_tp1_gpu.ple_mode_label(), "VramSharded");

    let mut eng_tp2_cpu = if count >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&shard2), PleModePref::CpuPread, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1, Some(&shard2), PleModePref::CpuPread)?
    };
    assert!(
        matches!(eng_tp2_cpu.ple_mode_label(), "HostMmap" | "HostPread"),
        "unexpected host PLE label {}",
        eng_tp2_cpu.ple_mode_label()
    );

    let mut eng_tp2_gpu = if count >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&shard2), PleModePref::GpuVram, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1, Some(&shard2), PleModePref::GpuVram)?
    };
    assert_eq!(eng_tp2_gpu.ple_mode_label(), "VramSharded");

    // 1. Teacher-forced logits parity across 22 tokens (crosses sparse QSA threshold `top_k=16`!)
    let prompt: Vec<u32> = (0..22).map(|i| ((i * 7 + 5) % 90 + 2) as u32).collect();
    let (l_tp1, _) = eng_tp1.eval_logits(&prompt)?;
    let (l_tp1_gpu, _) = eng_tp1_gpu.eval_logits(&prompt)?;
    let (l_tp2_cpu, _) = eng_tp2_cpu.eval_logits(&prompt)?;
    let (l_tp2_gpu, _) = eng_tp2_gpu.eval_logits(&prompt)?;
    assert_eq!(l_tp1.len(), 96);
    assert_eq!(l_tp1_gpu.len(), 96);
    assert_eq!(l_tp2_cpu.len(), 96);
    assert_eq!(l_tp2_gpu.len(), 96);

    let check_cos = |label: &str, a: &[f32], b: &[f32]| {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        let max_d = a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(cos > 0.999 && max_d < 0.05, "{label}: cos={cos:.6} max_diff={max_d:.5}");
    };
    check_cos("TP1(HostPread) vs TP1(VramSharded)", &l_tp1, &l_tp1_gpu);
    check_cos("TP1 vs TP2(HostPread)", &l_tp1, &l_tp2_cpu);
    check_cos("TP1 vs TP2(VramSharded)", &l_tp1, &l_tp2_gpu);

    // 2. Plain M=1 vs MTP speculative greedy parity (and TP=1 vs TP=2 VramSharded) across CUDA Graph capture & replay
    eng_tp1.reset()?;
    let (p1_plain, _) = eng_tp1.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    eng_tp1.reset()?;
    let (p1_mtp, st1) = eng_tp1.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(p1_plain, p1_mtp, "TP=1 plain vs MTP mismatch");
    assert!(st1.drafted > 0);

    eng_tp1_gpu.reset()?;
    let (p1_gpu_plain, _) = eng_tp1_gpu.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    assert_eq!(p1_plain, p1_gpu_plain, "TP=1 HostPread vs VramSharded greedy token mismatch");

    eng_tp2_gpu.reset()?;
    let (p2_plain, _) = eng_tp2_gpu.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    eng_tp2_gpu.reset()?;
    let (p2_mtp, st2) = eng_tp2_gpu.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(p2_plain, p2_mtp, "TP=2(VramSharded) plain vs MTP mismatch");
    assert_eq!(p1_plain, p2_plain, "TP=1 vs TP=2(VramSharded) greedy token mismatch");
    assert!(st2.drafted > 0);

    // 3. Multi-turn PrefixSlot cache hit + bit-exact parity vs cold run on TP=2(VramSharded)
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&p2_mtp);
    turn2.extend_from_slice(&[11, 22, 33, 44]);
    let hit = eng_tp2_gpu.restore_prefix_or_reset(&turn2, true)?;
    assert_eq!(hit, prompt.len() + p2_mtp.len() - 1, "expected full turn1 processed prefix cache hit");
    let (cached_out, _) = eng_tp2_gpu.generate_stream(&turn2[hit..], 8, None, &mut |_| true)?;

    eng_tp2_gpu.reset()?;
    let (cold_out, _) = eng_tp2_gpu.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(cached_out, cold_out, "TP=2 prefix-cache turn2 vs cold mismatch");

    // 4. Early client-disconnect synchronization check on TP=2 (stops after 3 tokens, then serves a follow-up cleanly!)
    eng_tp2_gpu.reset()?;
    let mut seen = 0usize;
    let (early, _) = eng_tp2_gpu.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 3
    })?;
    assert_eq!(early.len(), 3);
    // Subsequent full request must not deadlock or lose Rank-0/Rank-1 lockstep!
    let (after_early, _) = eng_tp2_gpu.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&after_early[..6], &p2_plain[..6]);

    // 5. Multi-chunk prefill (`prompt = 52` tokens across `chunk = 16` -> 4 chunks!) + `n_draft = 2` MTP
    //    vs single-chunk (`chunk = 64`): directly tests pinned-DMA staging synchronization (`ev_stage_dma` / `ev_mtp_dma`)!
    let long_prompt: Vec<u32> = (0..52).map(|i| ((i * 11 + 3) % 90 + 2) as u32).collect();
    let mut eng_single = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 64, 2, Some(&shard2), PleModePref::CpuPread, 1, Some("0"))?;
    let mut eng_multi = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 16, 2, Some(&shard2), PleModePref::CpuPread, 1, Some("0"))?;
    let (l_single, _) = eng_single.eval_logits(&long_prompt)?;
    for rep in 0..3 {
        eng_multi.reset()?;
        let (l_multi, _) = eng_multi.eval_logits(&long_prompt)?;
        check_cos(&format!("multi-chunk eval_logits rep={rep}"), &l_single, &l_multi);
    }
    eng_single.reset()?;
    let (tok_single, _) = eng_single.generate_stream(&long_prompt, 12, None, &mut |_| true)?;
    for rep in 0..3 {
        eng_multi.reset()?;
        let (tok_multi, st_m) = eng_multi.generate_stream(&long_prompt, 12, None, &mut |_| true)?;
        assert_eq!(tok_multi, tok_single, "multi-chunk MTP mismatch vs single-chunk at rep={rep}");
        assert!(st_m.drafted > 0);
    }

    // 6. Standalone `.gguf_file` PLE override (e.g. `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file` via `--ple`)!
    let standalone_ple = tmp.path().join("Swift-Qwen4-ngram-Q8_0.gguf_file");
    std::fs::copy(&shard2, &standalone_ple)?;
    let mut eng_ple_ov = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&standalone_ple),
        PleModePref::CpuPread,
        1,
        Some("0"),
    )?;
    let (l_ov, _) = eng_ple_ov.eval_logits(&prompt)?;
    check_cos("TP1 standalone .gguf_file --ple override", &l_tp1, &l_ov);

    Ok(())
}

#[test]
fn tp1_and_tp4_qwen4_vramsharded_mtp_prefix_cache_and_sampling_match() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req {
            panic!("CUDA device required");
        }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4_parameterized(tmp.path(), true)?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng_tp1 = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 1, Some("0"))?;
    let mut eng_tp4 = if count >= 4 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 4, None)?
    } else {
        CudaEngine::open_qwen4_tp4_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 2, Some(&shard2), PleModePref::GpuVram)?
    };
    assert_eq!(eng_tp4.ple_mode_label(), "VramSharded");

    let prompt: Vec<u32> = (0..22).map(|i| ((i * 7 + 5) % 120 + 2) as u32).collect();
    let (l1, _) = eng_tp1.eval_logits(&prompt)?;
    let (l4, _) = eng_tp4.eval_logits(&prompt)?;
    assert_eq!(l1.len(), 128);
    assert_eq!(l4.len(), 128);
    let dot: f64 = l1.iter().zip(&l4).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = l1.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = l4.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (na * nb);
    let max_d = l1.iter().zip(&l4).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.999 && max_d < 0.05, "TP=1 vs TP=4 eval_logits: cos={cos:.6} max_diff={max_d:.5}");

    eng_tp1.reset()?;
    let (p1_plain, _) = eng_tp1.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
    eng_tp4.reset()?;
    let (p4_plain, _) = eng_tp4.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
    eng_tp4.reset()?;
    let (p4_mtp, st4) = eng_tp4.generate_stream(&prompt, 8, None, &mut |_| true)?;
    assert_eq!(p4_plain, p4_mtp, "TP=4(VramSharded) plain vs MTP mismatch");
    assert_eq!(p1_plain, p4_plain, "TP=1 vs TP=4(VramSharded) greedy token mismatch");
    assert!(st4.drafted > 0);

    // Multi-turn prefix cache on TP=4
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&p4_mtp);
    turn2.extend_from_slice(&[11, 22, 33, 44]);
    let hit4 = eng_tp4.restore_prefix_or_reset(&turn2, true)?;
    assert_eq!(hit4, prompt.len() + p4_mtp.len() - 1);
    let (cached4, _) = eng_tp4.generate_stream(&turn2[hit4..], 6, None, &mut |_| true)?;
    eng_tp4.reset()?;
    let (cold4, _) = eng_tp4.generate_stream(&turn2, 6, None, &mut |_| true)?;
    assert_eq!(cached4, cold4, "TP=4 prefix-cache turn2 vs cold mismatch");

    // Early client disconnect + sampled (`T > 0`) 4-rank decode + clean follow-up greedy check
    eng_tp4.reset()?;
    let mut seen4 = 0usize;
    let (early4, _) = eng_tp4.generate_stream(&prompt, 8, None, &mut |_| {
        seen4 += 1;
        seen4 < 3
    })?;
    assert_eq!(early4.len(), 3);
    let samp = cuda::runner::CudaSampleCfg {
        temp: 0.7,
        top_p: 0.9,
        top_k: 8,
        min_p: 0.05,
        presence_penalty: 0.0,
    };
    let (sampled4, _) = eng_tp4.chat_stream(&prompt, 6, Some((&samp, 42)), &mut |_| true)?;
    assert_eq!(sampled4.len(), 6);
    assert!(sampled4.iter().all(|&t| (t as usize) < 128));
    let (after_sampled4, _) = eng_tp4.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&after_sampled4[..6], &p4_plain[..6]);

    Ok(())
}

#[test]
fn auto_vram_ple_tp2_policy_protects_24gib_on_bf16_and_q8_and_enables_iq4nl() {
    use cuda::qwen4::should_auto_vram_ple_tp2;
    const GIB: usize = 1 << 30;
    let sharded_iq4xs = 18_500_000_000u64;
    let replicated_iq4xs = 1_000_000_000u64;
    let ple_iq4nl = 12_370_000_000u64;      // ~11.52 GiB (Swift IQ4_NL / UD-IQ4_XS)
    let ple_q8 = 23_360_000_000u64;         // ~21.76 GiB (Swift Q6_K / Q8_0)
    let ple_bf16 = 43_980_000_000u64;       // ~40.96 GiB (Swift GSQ-RCO BF16)

    // 2x RTX 3090 (24 GiB, ~23.2 GiB free): IQ4_XS + 11.52 GiB IQ4_NL PLE @ 128K fits (~18.7 GiB/card) -> VramSharded!
    assert!(should_auto_vram_ple_tp2(23 * GIB, sharded_iq4xs, replicated_iq4xs, ple_iq4nl, 131_072));
    // 2x RTX 3090 + GSQ-RCO-IQ3_S (16.6 GB trunk) + 40.96 GB BF16 PLE -> safe HostPread (would OOM at ~29 GiB/card!)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 15_500_000_000, 1_100_000_000, ple_bf16, 32_768));
    // 2x RTX 3090 + Q6_K (27.2 GiB trunk) + 21.76 GiB Q8_0 PLE -> safe HostPread (would OOM at ~27 GiB/card!)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 26_000_000_000, 1_200_000_000, ple_q8, 32_768));
    // 2x RTX 3090 + Q8_0 (35.61 GiB trunk, 38.23 GB) + 20.27 GiB Q8_0 PLE (21.76 GB) -> safe HostPread (~29.1 GiB/card otherwise)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 36_600_000_000, 1_600_000_000, 21_760_000_000, 32_768));
    // 2x RTX A6000 (48 GiB, ~47 GiB free): BOTH GSQ-RCO BF16 PLE and Q8_0 + Q8_0 PLE fit -> VramSharded!
    assert!(should_auto_vram_ple_tp2(47 * GIB, 15_500_000_000, 1_100_000_000, ple_bf16, 131_072));
    assert!(should_auto_vram_ple_tp2(47 * GIB, 34_000_000_000, 1_600_000_000, ple_q8, 131_072));
}

#[test]
fn auto_vram_ple_tp4_policy_enables_qwen4_q8_on_4x_3090() {
    use cuda::qwen4::should_auto_vram_ple_tp4;
    const GIB: usize = 1 << 30;
    let sharded_q8 = 36_600_000_000u64;
    let replicated_q8 = 1_600_000_000u64;
    let ple_q8 = 21_760_487_616u64; // ~20.27 GiB Q8_0 PLE -> ~5.07 GiB/card across 4 GPUs!
    // 4x RTX 3090 (24 GiB, ~23 GiB free): Q8_0 trunk (~9.6 GiB/card) + Q8_0 PLE/4 (~5.07 GiB/card) @ 128K -> VramSharded (~16.0 GiB/card)!
    assert!(should_auto_vram_ple_tp4(23 * GIB, sharded_q8, replicated_q8, ple_q8, 131_072));
    // Even 40.96 GiB BF16 PLE (~10.24 GiB/card) + IQ4_XS trunk (~5.6 GiB/card) fits on 4x 24 GiB GPUs!
    assert!(should_auto_vram_ple_tp4(23 * GIB, 18_500_000_000, 1_000_000_000, 43_980_000_000, 131_072));
    // Guard against hypothetical 60 GiB trunk + 60 GiB PLE overflowing 24 GiB cards.
    assert!(!should_auto_vram_ple_tp4(23 * GIB, 60_000_000_000, 2_000_000_000, 60_000_000_000, 131_072));
}

#[test]
fn pp_tp_distributed_vram_ple_policy_covers_qwen4_q8_on_2x_and_4x_3090() {
    use cuda::qwen4::should_auto_vram_ple_pp;
    const GIB: usize = 1 << 30;
    // Measured `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0`: 35.61 GiB trunk shard-1 + 20.27 GiB shard-2 Q8_0 PLE.
    let trunk_q8 = 38_232_743_776u64;
    let ple_q8 = 21_760_487_616u64;
    // 4x RTX 3090 `--pp 2 --tp 2` (world 4): per-card trunk ~10.6 GiB + PLE/4 ~5.07 GiB @ 128K Q8 KV -> VramSharded!
    let per_card_trunk_4x = trunk_q8 / 4 + 1_500_000_000;
    assert!(should_auto_vram_ple_pp(23 * GIB, per_card_trunk_4x, ple_q8, 400_000_000, 4));
    // 4x RTX 3090 `--pp 4 --tp 1` (world 4): ~9.6 GiB trunk/card + 5.07 GiB PLE -> VramSharded
    assert!(should_auto_vram_ple_pp(23 * GIB, trunk_q8 / 4 + 700_000_000, ple_q8, 400_000_000, 4));
    // 2x RTX 3090 `--pp 2 --tp 1` (world 2): 17.8 GiB trunk + 10.15 GiB PLE/card -> HostPread (over 23 GiB)
    assert!(!should_auto_vram_ple_pp(23 * GIB, trunk_q8 / 2 + 1_200_000_000, ple_q8, 400_000_000, 2));
    // Empty PLE table or zero free VRAM never auto-selects VRAM PLE.
    assert!(!should_auto_vram_ple_pp(23 * GIB, per_card_trunk_4x, 0, 400_000_000, 4));
    assert!(!should_auto_vram_ple_pp(0, per_card_trunk_4x, ple_q8, 400_000_000, 4));
}

#[test]
fn auto_vram_ple_tp1_policy_fits_48gib_and_protects_24gib_and_512k() {
    use cuda::qwen4::{effective_auto_ple_free_bytes, should_auto_vram_ple_tp1};
    const GIB: usize = 1 << 30;
    let trunk_iq4xs = 19_500_000_000u64; // ~18.2 GiB shard-1 trunk
    let ple_iq4xs = 12_370_000_000u64;   // ~11.52 GiB shard-2 PLE
    assert!(!should_auto_vram_ple_tp1(24 * GIB, 23 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));  // RTX 3090
    assert!(!should_auto_vram_ple_tp1(32 * GIB, 31 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));  // RTX 5090
    // 32 GiB GPU with small PLE (< 7 GiB) MUST still stay false (`total < 40 GiB` contract)
    assert!(!should_auto_vram_ple_tp1(32 * GIB, 31 * GIB, 18 * GIB as u64, 4 * GIB as u64, 32_768));
    // 48 GiB A6000 with IQ4_XS fits @ 32K & 128K
    assert!(should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));
    assert!(should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 131_072));
    // 48 GiB A6000 @ 512K or with Q8_0 trunk (35 GiB) + Q8_0 PLE (20 GiB) -> safe HostPread fallback (no OOM!)
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 524_288));
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, 35 * GIB as u64, 20 * GIB as u64, 4_096));
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, 24 * GIB as u64, 32_768));
    // Integrated GB10 with 8 GiB raw cuMemGetInfo free (102 GiB page cache) but 110 GiB reclaimable UMA:
    let eff_gb10 = effective_auto_ple_free_bytes(true, 8 * GIB, Some(110 * GIB));
    assert_eq!(eff_gb10, 110 * GIB);
    assert!(should_auto_vram_ple_tp1(121 * GIB, eff_gb10, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Tight cgroup GB10 container (28 GiB reclaimable < 37 + 21 + KV + 2 GiB):
    let eff_tight = effective_auto_ple_free_bytes(true, 24 * GIB, Some(28 * GIB));
    assert_eq!(eff_tight, 28 * GIB);
    assert!(!should_auto_vram_ple_tp1(121 * GIB, eff_tight, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Discrete GPU ignores reclaimable_slot_bytes override and uses raw cuMemGetInfo free:
    assert_eq!(effective_auto_ple_free_bytes(false, 23 * GIB, Some(110 * GIB)), 23 * GIB);
}

#[test]
fn tp2_qwen4_host_kv_bank_pinned_base_and_mode_decoupling_bit_exact() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = if Device::count()? >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 2, Some(&shard2), PleModePref::GpuVram)?
    };

    // Intentionally use non-multiple-of-4 structural offsets (base_end=21, bp=45) to stress idx_pool + idx_tail!
    let base: Vec<u32> = (0..21).map(|i| ((i * 5 + 3) % 88 + 2) as u32).collect();
    let mut prompt_a = base.clone();
    prompt_a.extend((21..62).map(|i| ((i * 7 + 11) % 88 + 2) as u32));
    let mut prompt_a_turn2 = prompt_a.clone();
    prompt_a_turn2.extend([19, 27, 35, 43, 51, 59, 67]);

    // 1. Cold ground truth for prompt_a_turn2 (logits + greedy MTP tokens).
    eng.reset()?;
    let (cold_logits, cold_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert_eq!(cold_hit, 0);

    // 2. Populate Session A with PinnedBase(21) + Structural(45) + PromptEnd(62).
    eng.reset()?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let _ = eng.chat_stream(&prompt_a, 4, None, &mut |_| true)?;
    assert_eq!(eng.last_prefix_hit(), 0);

    // 2b. Live-VRAM restore reference (same chunk splits, need_kv_copy == false!).
    let (live_logits, live_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert!(live_hit >= 62, "expected live restore >= 62, got {live_hit}");
    let (live_toks, _) = eng.chat_stream(&prompt_a_turn2, 10, None, &mut |_| true)?;
    assert!(eng.last_prefix_hit() >= 62);

    // 3. Overwrite ENTIRE live GPU VRAM KV with an 80-token unrelated prompt (forces host KV bank restore!).
    let churn: Vec<u32> = (0..80).map(|i| ((i * 13 + 41) % 88 + 2) as u32).collect();
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(18),
        breakpoints: Vec::new(),
        session_key: Some(202),
        ..Default::default()
    });
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?;

    // 4. Interleave /v1/decisions-style eval_logits (must NOT poison MTP!).
    let dec_prompt: Vec<u32> = (0..24).map(|i| ((i * 3 + 61) % 88 + 2) as u32).collect();
    let _ = eng.eval_logits(&dec_prompt)?;

    // 5. Resume Session A turn 2 -> MUST restore from pinned host KV bank (`hit >= 62`)!
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let (hb_logits, hb_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert!(hb_hit >= 62, "expected host KV bank restore >= 62, got {hb_hit}");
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
    println!("Qwen4 TP=2 host-bank restore: max_diff_vs_live={max_d_live:.6} max_diff_vs_cold={max_d_cold:.6}");
    assert!(max_d_live < 1e-4, "host KV bank vs live VRAM restore must be exact: {max_d_live:.6}");
    assert!(max_d_cold < 0.05, "host KV bank vs cold chunking drift too large: {max_d_cold:.6}");

    // Overwrite live VRAM again, then test greedy MTP generation restored from host KV bank!
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let (hb_toks, _) = eng.chat_stream(&prompt_a_turn2, 10, None, &mut |_| true)?;
    assert!(eng.last_prefix_hit() >= 62, "expected host-bank chat hit >= 62, got {}", eng.last_prefix_hit());
    assert_eq!(hb_toks, live_toks, "host KV bank restored MTP tokens differ from live VRAM restore!");

    // 6. Test non-multiple-of-4 Structural(45) restore from host bank (mutate token 46!):
    //    Compare live-VRAM restore at 45 vs host-bank restore at 45!
    let mut mutated_46 = prompt_a.clone();
    mutated_46[46] = if mutated_46[46] == 70 { 71 } else { 70 };
    eng.reset()?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let _ = eng.chat_stream(&prompt_a, 4, None, &mut |_| true)?;
    let (live_mut_logits, live_mut_hit) = eng.eval_logits(&mutated_46)?;
    assert_eq!(live_mut_hit, 45);
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?; // overwrite VRAM!
    let (mut_logits, mut_hit) = eng.eval_logits(&mutated_46)?;
    assert_eq!(mut_hit, 45, "expected exact Structural(45) anchor hit from host bank, got {mut_hit}");
    let max_d_mut = live_mut_logits
        .iter()
        .zip(&mut_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("Qwen4 TP=2 Structural(45) host-bank vs live: max_diff={max_d_mut:.6}");
    assert!(max_d_mut < 1e-4, "Structural(45) host-bank restore logit drift: max_diff={max_d_mut:.6}");

    // 7. Churn 4 unrelated throwaway sessions -> PinnedBase(21) MUST survive in dedicated base_bank!
    for s in 0..4u32 {
        let u: Vec<u32> = (0..40).map(|i| ((i * (s as usize + 17) + s as usize * 9 + 5) % 88 + 2) as u32).collect();
        eng.set_prompt_hints(prefix_cache::PromptHints {
            base_end: Some(19),
            breakpoints: Vec::new(),
            session_key: Some(300 + s as u64),
            ..Default::default()
        });
        let _ = eng.chat_stream(&u, 3, None, &mut |_| true)?;
    }
    let mut compacted = base.clone();
    compacted.extend([80, 81, 82, 83, 84, 85, 86, 87, 88]);
    let (_, comp_hit) = eng.eval_logits(&compacted)?;
    assert_eq!(comp_hit, 21, "PinnedBase(21) must survive 4 throwaway sessions, got {comp_hit}");
    Ok(())
}


/// Regression test for the DFlash-2 `m = 8` partial-accept sparse-indexer bug:
/// `q4_qsa_idx_prep_par` only populates `idx_raw` for the trailing 4 rows (`m >= a.m - 4`),
/// so running it on speculative verify rounds (`m = 8..16`) leaves rows `0..m-5` unwritten
/// in `idx_raw` and corrupts subsequent 4-token indexer pool blocks once generation enters
/// the sparse attention regime (`pos > top_blk * 4`).
#[test]
fn qwen4_dflash_m8_preserves_idx_raw_across_sparse_boundary() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req { panic!("CUDA required: {e}"); }
        return Ok(());
    }
    if Device::count().unwrap_or(0) == 0 {
        if req { panic!("CUDA device required"); }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Build a minimal block_size=8 DFlash drafter matching `build_toy_qwen4` (h=64, target_layers=[0,1]).
    let df_path = tmp.path().join("dflash-toy-b8.gguf");
    {
        use common::{gen_f32, pack_q8_0, put_kv_bool_arr, put_kv_f32, put_kv_str, put_kv_u32, put_kv_u32_arr, write_gguf, TensorDef};
        let (h, n_ff, nh, nkv, hd) = (64usize, 128usize, 2usize, 1usize, 128usize);
        let target_layers = [0u32, 1u32];
        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
        kv!(put_kv_str(&mut kv, "general.architecture", "dflash"));
        kv!(put_kv_u32(&mut kv, "dflash.block_count", 1));
        kv!(put_kv_u32(&mut kv, "dflash.embedding_length", h as u32));
        kv!(put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.head_count", nh as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.head_count_kv", nkv as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32));
        kv!(put_kv_u32(&mut kv, "dflash.rope.dimension_count", 64));
        kv!(put_kv_f32(&mut kv, "dflash.rope.freq_base", 1_000_000.0));
        kv!(put_kv_u32(&mut kv, "dflash.attention.sliding_window", 64));
        kv!(put_kv_bool_arr(&mut kv, "dflash.attention.sliding_window_pattern", &[true]));
        kv!(put_kv_u32(&mut kv, "dflash.block_size", 8));
        kv!(put_kv_u32_arr(&mut kv, "dflash.target_layers", &target_layers));
        kv!(put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", 3));

        let mut ts = Vec::new();
        let mut sd = 7000u64;
        macro_rules! add_q8 { ($name:expr, $rows:expr, $cols:expr) => {{
            sd += 1;
            let data = pack_q8_0(&gen_f32($rows * $cols, sd, 0.05));
            ts.push(TensorDef { name: $name.into(), dims: vec![$cols as u64, $rows as u64], ty: 8, bytes: data });
        }}; }
        macro_rules! add_f32 { ($name:expr, $n:expr) => {{
            sd += 1;
            let v: Vec<f32> = gen_f32($n, sd, 0.05).into_iter().map(|x| x + 1.0).collect();
            let mut data = Vec::with_capacity($n * 4);
            for x in v { data.extend_from_slice(&x.to_le_bytes()); }
            ts.push(TensorDef { name: $name.into(), dims: vec![$n as u64], ty: 0, bytes: data });
        }}; }
        add_q8!("fc.weight", h, target_layers.len() * h);
        add_f32!("enc.output_norm.weight", h);
        add_f32!("output_norm.weight", h);
        add_f32!("blk.0.attn_norm.weight", h);
        add_f32!("blk.0.ffn_norm.weight", h);
        add_f32!("blk.0.attn_q_norm.weight", hd);
        add_f32!("blk.0.attn_k_norm.weight", hd);
        add_q8!("blk.0.attn_q.weight", nh * hd, h);
        add_q8!("blk.0.attn_k.weight", nkv * hd, h);
        add_q8!("blk.0.attn_v.weight", nkv * hd, h);
        add_q8!("blk.0.attn_output.weight", h, nh * hd);
        add_q8!("blk.0.ffn_gate.weight", n_ff, h);
        add_q8!("blk.0.ffn_up.weight", n_ff, h);
        add_q8!("blk.0.ffn_down.weight", h, n_ff);
        write_gguf(&df_path, &kv, n_kv, &ts)?;
        let g_df = gguf::Gguf::open(&df_path)?;
        sidecar::build(&g_df, &df_path.with_extension("qsc"), 4096)?;
    }

    let prompt: Vec<u32> = (0..3).map(|i| (i * 7 + 4 * 13 + 3) % 90).collect();

    // Plain M=1 greedy reference crossing the toy's dense/sparse boundary (top_blk * 4 = 16).
    let mut plain = cuda::qwen4::Qwen4Cuda::open_on_device(
        Device::get(0)?, &g, &sc, 1024, 32, 1, Some(&shard2), PleModePref::GpuVram, false,
    )?;
    let mut want = Vec::new();
    let mut t = plain.prefill(&prompt, false)?;
    want.push(t);
    for i in 0..31 {
        t = plain.step_m1(t, prompt.len() + i)?;
        want.push(t);
    }

    // DFlash block_size=8 greedy decode over the exact same 32 tokens.
    let mut df_eng = cuda::qwen4::Qwen4Cuda::open_on_device(
        Device::get(0)?, &g, &sc, 1024, 32, 1, Some(&shard2), PleModePref::GpuVram, false,
    )?;
    df_eng.attach_dflash(&df_path, &g, &sc)?;
    let mut got = Vec::new();
    let _ = df_eng.generate_stream_dflash(&prompt, 32, &mut |tok| {
        got.push(tok);
        true
    })?;
    assert_eq!(got, want, "DFlash m=8 partial-accept decode must match plain M=1 across the sparse indexer boundary");
    Ok(())
}

#[test]
fn tp2_qwen4_sampled_dflash_reproducible_and_early_stop() -> Result<()> {
    if Device::count().unwrap_or(0) < 2 {
        return Ok(());
    }
    // This TP suite runs with --test-threads=1. Restore caller flags even on panic.
    let flags = ["LUNATIC_Q4_TP_SAMPLE_TOP64", "LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K", "LUNATIC_Q4_TP_SAMPLE_WARP"];
    struct RestoreFlags(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for RestoreFlags {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                unsafe {
                    if let Some(value) = value { std::env::set_var(key, value); }
                    else { std::env::remove_var(key); }
                }
            }
        }
    }
    let _restore = RestoreFlags(flags.iter().map(|&k| (k, std::env::var_os(k))).collect());
    for key in flags { unsafe { std::env::set_var(key, "0"); } }
    let tmp = tempfile::tempdir()?;
    // >128 local vocabulary entries exercises the compact sampler rather than its tiny-vocab fallback.
    let (shard1, shard2) = common::build_toy_qwen4_with_vocab(tmp.path(), true, 1024)?;
    let g = gguf::Gguf::open(&shard1)?;
    let qsc = shard1.with_extension("qsc");
    sidecar::build(&g, &qsc, 4096)?;

    let df_path = tmp.path().join("dflash-toy-tp2.gguf");
    {
        use common::{gen_f32, pack_q8_0, put_kv_bool_arr, put_kv_f32, put_kv_str, put_kv_u32, put_kv_u32_arr, write_gguf, TensorDef};
        let (h, n_ff, nh, nkv, hd) = (64usize, 128usize, 2usize, 1usize, 128usize);
        let target_layers = [0u32, 1u32];
        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
        kv!(put_kv_str(&mut kv, "general.architecture", "dflash"));
        kv!(put_kv_u32(&mut kv, "dflash.block_count", 1));
        kv!(put_kv_u32(&mut kv, "dflash.embedding_length", h as u32));
        kv!(put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.head_count", nh as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.head_count_kv", nkv as u32));
        kv!(put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32));
        kv!(put_kv_u32(&mut kv, "dflash.rope.dimension_count", 64));
        kv!(put_kv_f32(&mut kv, "dflash.rope.freq_base", 1_000_000.0));
        kv!(put_kv_u32(&mut kv, "dflash.attention.sliding_window", 64));
        kv!(put_kv_bool_arr(&mut kv, "dflash.attention.sliding_window_pattern", &[true]));
        kv!(put_kv_u32(&mut kv, "dflash.block_size", 8));
        kv!(put_kv_u32_arr(&mut kv, "dflash.target_layers", &target_layers));
        kv!(put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", 3));

        let mut ts = Vec::new();
        let mut sd = 7100u64;
        macro_rules! add_q8 { ($name:expr, $rows:expr, $cols:expr) => {{
            sd += 1;
            let data = pack_q8_0(&gen_f32($rows * $cols, sd, 0.05));
            ts.push(TensorDef { name: $name.into(), dims: vec![$cols as u64, $rows as u64], ty: 8, bytes: data });
        }}; }
        macro_rules! add_f32 { ($name:expr, $n:expr) => {{
            sd += 1;
            let v: Vec<f32> = gen_f32($n, sd, 0.05).into_iter().map(|x| x + 1.0).collect();
            let mut data = Vec::with_capacity($n * 4);
            for x in v { data.extend_from_slice(&x.to_le_bytes()); }
            ts.push(TensorDef { name: $name.into(), dims: vec![$n as u64], ty: 0, bytes: data });
        }}; }
        add_q8!("fc.weight", h, target_layers.len() * h);
        add_f32!("enc.output_norm.weight", h);
        add_f32!("output_norm.weight", h);
        add_f32!("blk.0.attn_norm.weight", h);
        add_f32!("blk.0.ffn_norm.weight", h);
        add_f32!("blk.0.attn_q_norm.weight", hd);
        add_f32!("blk.0.attn_k_norm.weight", hd);
        add_q8!("blk.0.attn_q.weight", nh * hd, h);
        add_q8!("blk.0.attn_k.weight", nkv * hd, h);
        add_q8!("blk.0.attn_v.weight", nkv * hd, h);
        add_q8!("blk.0.attn_output.weight", h, nh * hd);
        add_q8!("blk.0.ffn_gate.weight", n_ff, h);
        add_q8!("blk.0.ffn_up.weight", n_ff, h);
        add_q8!("blk.0.ffn_down.weight", h, n_ff);
        write_gguf(&df_path, &kv, n_kv, &ts)?;
        let g_df = gguf::Gguf::open(&df_path)?;
        sidecar::build(&g_df, &df_path.with_extension("qsc"), 4096)?;
    }

    let sc = sidecar::Sidecar::open(&qsc)?;
    for (tp, devices) in [(2, "0,1"), (4, "0,1,2,3")] {
        if Device::count().unwrap_or(0) < tp { continue; }
        for key in flags { unsafe { std::env::set_var(key, "0"); } }
        let mut eng = CudaEngine::open_qwen4_from_loaded(
            &g, &sc, 1024, 32, 1, Some(&shard2), PleModePref::GpuVram, tp, Some(devices),
        )?;
        eng.attach_dflash(&df_path, &g, &sc)?;
        let prompt: Vec<u32> = (0..12u32).map(|i| 1 + (i * 7) % 85).collect();
        // Reuse the engine and candidate buffers while changing requested k;
        // include the implicit cap and an oversized request clamped to 64.
        for top_k in [0, 1, 20, 40, 64, 100] {
            for key in flags { unsafe { std::env::set_var(key, "0"); } }
            let cfg = cuda::CudaSampleCfg {
                temp: 0.6,
                top_p: 0.95,
                top_k,
                min_p: 0.0,
                presence_penalty: 0.0,
            };

            eng.reset()?;
            let (reference, reference_stats) = eng.chat_stream(&prompt, 96, Some((&cfg, 4242)), &mut |_| true)?;
            assert_eq!(reference.len(), 96);
            let mut follow = prompt.clone();
            follow.extend_from_slice(&reference);
            follow.extend_from_slice(&[17, 23, 31]);
            let (reference_follow, _) = eng.chat_stream(&follow, 32, Some((&cfg, 4243)), &mut |_| true)?;
            for key in flags { unsafe { std::env::set_var(key, "1"); } }
            for mode in ["0", "1", "1"] {
                unsafe { std::env::set_var("LUNATIC_Q4_TP_SAMPLE_WARP", mode); }
                eng.reset()?;
                let (optimized, stats) = eng.chat_stream(&prompt, 96, Some((&cfg, 4242)), &mut |_| true)?;
                assert_eq!(optimized, reference, "TP={tp} compact sampler differs after reset or wrap");
                assert_eq!((stats.drafted, stats.accepted), (reference_stats.drafted, reference_stats.accepted));
                let (optimized_follow, _) = eng.chat_stream(&follow, 32, Some((&cfg, 4243)), &mut |_| true)?;
                assert_eq!(optimized_follow, reference_follow, "TP={tp} compact sampler cached follow-up differs");
            }

            eng.reset()?;
            let (toks_a, stats_a) = eng.chat_stream(&prompt, 24, Some((&cfg, 4242)), &mut |_| true)?;
            assert_eq!(toks_a.len(), 24);
            assert!(stats_a.drafted > 0, "expected TP={tp} sampled DFlash to draft tokens, got {stats_a:?}");

            eng.reset()?;
            let (toks_b, _) = eng.chat_stream(&prompt, 24, Some((&cfg, 4242)), &mut |_| true)?;
            assert_eq!(toks_a, toks_b, "TP={tp} sampled DFlash-2 must be reproducible for identical seed");

            // Early stop via sink returning false at 5 tokens.
            eng.reset()?;
            let mut seen = 0usize;
            let (toks_early, _) = eng.chat_stream(&prompt, 24, Some((&cfg, 4242)), &mut |_| {
                seen += 1;
                seen < 5
            })?;
            assert_eq!(toks_early.len(), 5);
            assert_eq!(&toks_early[..], &toks_a[..5]);

            // Follow-up greedy run works cleanly without lingering worker desync.
            eng.reset()?;
            let (toks_greedy, stats_g) = eng.chat_stream(&prompt, 12, None, &mut |_| true)?;
            assert_eq!(toks_greedy.len(), 12);
            assert!(stats_g.drafted > 0);
            eprintln!(
                "Qwen4 TP={tp} k={top_k} compact sampler sampled DFlash-2 (drafted={}, accepted={}) + early-stop PASSED!",
                stats_a.drafted, stats_a.accepted
            );
        }
    }
    Ok(())
}

#[test]
fn tp2_qwen4_eval_logits_batch_segmented_invariants() -> Result<()> {
    let n_dev = match cuda::runtime::Device::count() {
        Ok(n) if n > 0 => n,
        _ => return Ok(()),
    };
    let dir = tempfile::tempdir()?;
    let (shard1, shard2) = common::build_toy_qwen4(dir.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = if n_dev >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 0, Some(&shard2), PleModePref::GpuVram, 2, Some("0,1"))?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0, Some(&shard2), PleModePref::GpuVram)?
    };

    let prefix: [u32; 10] = [1, 7, 13, 29, 41, 53, 67, 83, 97, 101];
    let s0: [u32; 3] = [11, 22, 33];
    let s1: [u32; 5] = [44, 55, 66, 77, 88];
    let s2: [u32; 2] = [99, 105];
    let suffixes: [&[u32]; 3] = [&s0, &s1, &s2];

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
    for (i, (g_l, r_l)) in fwd.iter().zip(&seq_ref).enumerate() {
        let rev_l = &rev[suffixes.len() - 1 - i];
        let d_seq = g_l.iter().zip(r_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_rev = g_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = g_l.iter().zip(r_l).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na = g_l.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb = r_l.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        min_cos = min_cos.min(dot / (na * nb));
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
    }
    eprintln!(
        "Qwen4 TP=2 segmented eval_logits_batch: min_cos={min_cos:.6}, max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
    );
    assert!(min_cos > 0.998, "Qwen4 TP=2 min_cos={min_cos:.6}");
    assert_eq!(max_rev_diff, 0.0, "Qwen4 TP=2 order_rev_diff={max_rev_diff:.6}");

    // Follow-up eval_logits works cleanly after segmented batching.
    let mut full0 = prefix.to_vec();
    full0.extend_from_slice(&s0);
    let (after, _hit_after) = eng.eval_logits(&full0)?;
    let dot: f64 = after.iter().zip(&seq_ref[0]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let na = after.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb = seq_ref[0].iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    assert!(dot / (na * nb) > 0.998, "Qwen4 TP=2 post-batch cos={:.6}", dot / (na * nb));
    Ok(())
}
