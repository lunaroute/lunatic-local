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

    let mut gpu = InklingCuda::open(dir.path(), 128, 16, false)?;
    assert!(!gpu.has_mtp());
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
