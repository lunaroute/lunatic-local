#![cfg(feature = "cuda")]

mod oracle;

use anyhow::Result;
use cuda::config::{Inkling2Config, Inkling2QuantConfig};
use cuda::safetensors::Safetensors;
use cuda::InklingCuda;
use oracle::CpuInkling2;

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

#[test]
fn toy_looped_prefill_decode_and_swa_wrap_match_cpu_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        eprintln!("skipping: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, false)?;
    // Inject an extra unknown vision_config block into config.json to verify loader ignores it cleanly
    let mut cfg_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("config.json"))?)?;
    cfg_json["vision_config"] = serde_json::json!({ "hidden_size": 64, "num_attention_heads": 4 });
    std::fs::write(dir.path().join("config.json"), serde_json::to_string_pretty(&cfg_json)?)?;

    let st = Safetensors::open_dir(dir.path())?;
    let qcfg = Inkling2QuantConfig::load_optional(dir.path(), cfg.text.num_hidden_layers)?;
    let loaded_cfg = Inkling2Config::load(dir.path())?;
    let cpu = CpuInkling2::load(&st, &loaded_cfg, qcfg.as_ref())?;
    let mut cpu_st = cpu.new_state();

    let mut gpu = InklingCuda::open_with_cuda_opts(dir.path(), 128, 16, cuda::CudaOpts::bf16(false))?;
    assert!(!gpu.has_mtp());
    assert!(!gpu.opts().fp8_dense_in);
    assert!(!gpu.kv_fp8());
    assert!(gpu.vram_used_bytes() > 0);

    // 69-token prefill (chunk=16) + token 69 via step_logits crosses sliding_window_size=64 SWA ring wrap & tau!
    let seq: Vec<u32> = (0..76u32).map(|i| (i * 7 + 3) % 240).collect();
    let _ = cpu.forward_tokens(&seq[..69], &mut cpu_st);
    let _ = gpu.prefill(&seq[..69], false)?;

    // Check teacher-forced GPU logits vs CPU 4-bit NVFP4/MXFP8 oracle across pos = 69..75 (post-SWA wrap!)
    let mut eager_preds = Vec::new();
    for pos in 69..76usize {
        let tok = seq[pos];
        let cpu_logits = cpu.forward_tokens(&[tok], &mut cpu_st);
        let (got_tok, got_logits) = gpu.step_logits(tok, pos)?;
        let max_diff = cpu_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let cos = cos_sim(&got_logits, &cpu_logits);
        println!("pos={pos} step_logits cos={cos:.6} max_diff={max_diff:.5} tok={got_tok}");
        assert!(cos > 0.985 && max_diff < 0.45, "pos={pos} diverged: cos={cos} max_diff={max_diff}");
        eager_preds.push(got_tok);
    }

    // Verify reset() + CUDA-graphed step_m1 reproduces eager step_logits bit-identically across warmup & replay!
    gpu.reset()?;
    let _ = gpu.prefill(&seq[..69], false)?;
    let mut graphed_preds = Vec::new();
    for pos in 69..76usize {
        graphed_preds.push(gpu.step_m1(seq[pos], pos)?);
    }
    assert_eq!(graphed_preds, eager_preds, "CUDA-graphed step_m1 diverged from eager step_logits");
    Ok(())
}

#[test]
fn ctx_overflow_returns_err_before_gpu_write() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, false)?;
    let mut gpu = InklingCuda::open(dir.path(), 16, 16, false)?;

    let too_long: Vec<u32> = (0..17u32).collect();
    assert!(gpu.prefill(&too_long, false).is_err());

    gpu.reset()?;
    let fit: Vec<u32> = (0..16u32).collect();
    let tok = gpu.prefill(&fit, false)?;
    assert!(gpu.step_m1(tok, 16).is_err());
    Ok(())
}

#[test]
fn invalid_token_id_returns_err_without_poisoning_cuda_context() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, false)?;
    let mut gpu = InklingCuda::open(dir.path(), 32, 16, false)?;
    let bad = cfg.text.vocab_size as u32;

    assert!(gpu.prefill(&[1, bad, 2], false).is_err());
    assert!(gpu.prefill(&[u32::MAX], false).is_err());
    assert!(gpu.step_m1(bad, 0).is_err());
    assert!(gpu.step_logits(u32::MAX, 0).is_err());

    // Context must remain healthy for subsequent valid work!
    let ok_tok = gpu.prefill(&[1, 2, 3], false)?;
    assert!((ok_tok as usize) < cfg.text.unpadded_vocab_size);
    Ok(())
}

#[test]
fn fp8_global_kv_prefill_tc_and_splitk_decode_match_bf16_kv() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, false)?;

    // 72-token chunk exercises ink2_gqa_prefill_tc (n_rows >= 64) + 14-token tail chunk + 6 decode steps!
    let seq: Vec<u32> = (0..92u32).map(|i| (i * 11 + 5) % 240).collect();

    let mut bf16_gpu = InklingCuda::open_with_opts(dir.path(), 256, 72, false, false, false, false)?;
    assert!(!bf16_gpu.kv_fp8());
    let _ = bf16_gpu.prefill(&seq[..86], false)?;

    let mut fp8_gpu = InklingCuda::open_with_opts(dir.path(), 256, 72, false, false, false, true)?;
    assert!(fp8_gpu.kv_fp8());
    let _ = fp8_gpu.prefill(&seq[..86], false)?;

    let mut fp8_eager_preds = Vec::new();
    for pos in 86..92usize {
        let tok = seq[pos];
        let (_, bf_logits) = bf16_gpu.step_logits(tok, pos)?;
        let (fp_tok, fp_logits) = fp8_gpu.step_logits(tok, pos)?;
        let max_diff = bf_logits
            .iter()
            .zip(&fp_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let cos = cos_sim(&fp_logits, &bf_logits);
        println!("FP8-KV pos={pos} cos={cos:.6} max_diff={max_diff:.5}");
        assert!(cos > 0.99 && max_diff < 0.35, "pos={pos} FP8-KV diverged: cos={cos} max_diff={max_diff}");
        fp8_eager_preds.push(fp_tok);
    }

    // Verify CUDA-graphed step_m1 matches eager step_logits bit-identically under kv_fp8=true!
    fp8_gpu.reset()?;
    let _ = fp8_gpu.prefill(&seq[..86], false)?;
    let mut fp8_graph_preds = Vec::new();
    for pos in 86..92usize {
        fp8_graph_preds.push(fp8_gpu.step_m1(seq[pos], pos)?);
    }
    assert_eq!(fp8_graph_preds, fp8_eager_preds, "FP8-KV CUDA-graphed step_m1 diverged from eager");
    drop(fp8_gpu);
    drop(bf16_gpu);

    // Also test group == 3 (6 Q heads, 2 KV heads) so 32-split ink2_gqa_verify_tc_splitk FP8-KV read is exercised directly!
    let dir_g3 = tempfile::tempdir()?;
    let mut cfg_g3 = cuda::toy_ckpt::toy_inkling2_config(false, false);
    cfg_g3.text.num_attention_heads = 6;
    cfg_g3.text.swa_num_attention_heads = 6;
    cuda::toy_ckpt::write_toy_checkpoint_with_cfg(dir_g3.path(), &cfg_g3)?;
    let mut g3_bf16 = InklingCuda::open_with_opts(dir_g3.path(), 512, 72, false, false, false, false)?;
    let mut g3_fp8 = InklingCuda::open_with_opts(dir_g3.path(), 512, 72, false, false, false, true)?;
    let _ = g3_bf16.prefill(&seq[..86], false)?;
    let _ = g3_fp8.prefill(&seq[..86], false)?;
    // step_logits sets use_pos_ptr = true -> triggers ink2_gqa_verify_tc_splitk with 32 global splits!
    let (_, l_bf) = g3_bf16.step_logits(seq[86], 86)?;
    let (_, l_fp) = g3_fp8.step_logits(seq[86], 86)?;
    let g3_cos = cos_sim(&l_fp, &l_bf);
    println!("FP8-KV group=3 Split-KV (32 splits) cos={g3_cos:.6}");
    assert!(g3_cos > 0.99, "group=3 32-split Split-KV FP8-KV diverged: cos={g3_cos}");
    Ok(())
}

#[test]
fn fast_default_profile_looped_swa_and_modulated_qpack_slices_match_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, false)?;
    let st = Safetensors::open_dir(dir.path())?;
    let qcfg = Inkling2QuantConfig::load_optional(dir.path(), cfg.text.num_hidden_layers)?;
    let loaded_cfg = Inkling2Config::load(dir.path())?;
    let cpu = CpuInkling2::load(&st, &loaded_cfg, qcfg.as_ref())?;
    let mut cpu_st = cpu.new_state();

    let mut gpu = InklingCuda::open(dir.path(), 128, 16, false)?;
    assert!(gpu.opts().fp8_dense_in);
    assert!(gpu.opts().fp8_unembed);
    assert!(gpu.kv_fp8());

    let seq: Vec<u32> = (0..76u32).map(|i| (i * 7 + 3) % 240).collect();
    let _ = cpu.forward_tokens(&seq[..69], &mut cpu_st);
    let _ = gpu.prefill(&seq[..69], false)?;

    for pos in 69..76usize {
        let tok = seq[pos];
        let cpu_logits = cpu.forward_tokens(&[tok], &mut cpu_st);
        let (_, got_logits) = gpu.step_logits(tok, pos)?;
        let max_diff = cpu_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let cos = cos_sim(&got_logits, &cpu_logits);
        println!("Fast-FP8 pos={pos} cos={cos:.6} max_diff={max_diff:.5}");
        assert!(
            cos > 0.975 && max_diff < 0.75,
            "Fast-FP8 pos={pos} diverged: cos={cos} max_diff={max_diff}"
        );
    }
    Ok(())
}

#[test]
fn gqa_g3_12warp_bf16_and_forced_fp8_fa2_match_cpu_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cfg = cuda::toy_ckpt::toy_inkling2_config(true, false);
    cfg.text.num_attention_heads = 6;
    cfg.text.swa_num_attention_heads = 6;
    cuda::toy_ckpt::write_toy_checkpoint_with_cfg(dir.path(), &cfg)?;

    let st = Safetensors::open_dir(dir.path())?;
    let qcfg = Inkling2QuantConfig::load_optional(dir.path(), cfg.text.num_hidden_layers)?;
    let loaded_cfg = Inkling2Config::load(dir.path())?;
    let cpu = CpuInkling2::load(&st, &loaded_cfg, qcfg.as_ref())?;
    let mut cpu_st = cpu.new_state();

    assert_eq!(cuda::runner::FP8_FA_KEY_TILE, 64);

    // 216-token prefill in chunks of 72 (non-multiple of 64, 4 tiles of KT=64 -> tests 2-stage reuse + 127-span s_rp4!)
    let seq: Vec<u32> = (0..220u32).map(|i| (i * 13 + 7) % 240).collect();
    let _ = cpu.forward_tokens(&seq[..216], &mut cpu_st);
    let cpu_216 = cpu.forward_tokens(&[seq[216]], &mut cpu_st);

    // 1. 12-warp 3:1 GQA BF16 FA2 (kv_fp8 = true, <=16K so auto stays on 12-warp BF16 FA2)
    let mut opts_bf_fa = cuda::CudaOpts::bf16(false);
    opts_bf_fa.kv_fp8 = true;
    opts_bf_fa.fp8_prefill_attn_auto = true;
    let mut gpu_bf_fa = InklingCuda::open_with_cuda_opts(dir.path(), 320, 72, opts_bf_fa)?;
    let _ = gpu_bf_fa.prefill(&seq[..216], false)?;
    let (_, got_bf_fa) = gpu_bf_fa.step_logits(seq[216], 216)?;
    let cos_bf = cos_sim(&got_bf_fa, &cpu_216);
    println!("12-warp GQA-3 BF16 FA2 cos={cos_bf:.6}");
    assert!(cos_bf > 0.98, "12-warp GQA-3 BF16 FA2 diverged: cos={cos_bf}");

    // 2. 12-warp 3:1 GQA FP8 QMMA.SF.16832 KT=64 FA2 (forced via force_fp8_prefill_attn_for_test)
    let mut gpu_fp8_fa = InklingCuda::open_with_cuda_opts(dir.path(), 320, 72, opts_bf_fa)?;
    gpu_fp8_fa.set_force_fp8_prefill_attn_for_test(true);
    let _ = gpu_fp8_fa.prefill(&seq[..216], false)?;
    let (_, got_fp8_fa) = gpu_fp8_fa.step_logits(seq[216], 216)?;
    let cos_fp8 = cos_sim(&got_fp8_fa, &cpu_216);
    let cos_bf_vs_fp8 = cos_sim(&got_fp8_fa, &got_bf_fa);
    println!("12-warp GQA-3 FP8 QMMA KT=64 FA2 cos={cos_fp8:.6} (vs BF16 FA2={cos_bf_vs_fp8:.6})");
    assert!(cos_fp8 > 0.98 && cos_bf_vs_fp8 > 0.995, "KT=64 FP8 FA2 diverged: cos={cos_fp8} vs_bf={cos_bf_vs_fp8}");
    Ok(())
}

#[test]
fn mxfp8_wo_in_kernel_splitk_and_aliased_scratch_match_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cfg = cuda::toy_ckpt::toy_inkling2_config(true, false);
    cfg.text.num_attention_heads = 6;
    cfg.text.swa_num_attention_heads = 6;
    cuda::toy_ckpt::write_toy_checkpoint_with_cfg(dir.path(), &cfg)?;

    let st = Safetensors::open_dir(dir.path())?;
    let qcfg = Inkling2QuantConfig::load_optional(dir.path(), cfg.text.num_hidden_layers)?;
    let loaded_cfg = Inkling2Config::load(dir.path())?;
    let cpu = CpuInkling2::load(&st, &loaded_cfg, qcfg.as_ref())?;
    let mut cpu_st = cpu.new_state();

    let mut gpu = InklingCuda::open(dir.path(), 512, 72, false)?;
    assert!(gpu.opts().mxfp8_wo);
    let seq: Vec<u32> = (0..265u32).map(|i| (i * 19 + 3) % 240).collect();
    let _ = cpu.forward_tokens(&seq[..260], &mut cpu_st);
    let _ = gpu.prefill(&seq[..260], false)?;

    for pos in 260..265usize {
        let cpu_l = cpu.forward_tokens(&[seq[pos]], &mut cpu_st);
        let (_, gpu_l) = gpu.step_logits(seq[pos], pos)?;
        let cos = cos_sim(&gpu_l, &cpu_l);
        assert!(cos > 0.960, "pos={pos} MXFP8 Wo + in-kernel Split-K diverged: cos={cos}");
    }
    Ok(())
}
