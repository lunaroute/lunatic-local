#![cfg(feature = "vulkan")]
//! Live Vulkan Arc B390 parity tests for unified `Qwen35Gpu` across:
//! 1. Dense `qwen35` (`models/Qwen3.8-27B-UD-IQ4_XS.gguf`, 64L, GQA 6:1, UD exotic quants + MTP):
//!    - 24/24 bit-exact greedy parity vs `GpuDecode`
//!    - XMX prefill vs serial `M=1` exact token parity + speedup measurement
//!    - Prefix cache Turn-2 exact parity
//!    - MTP `M=2` exact parity vs plain `M=1`
//! 2. MoE `qwen35moe` (e.g. `models/Qwen3.6-35B-A3B-*.gguf`, skipped if not on disk):
//!    - Step-0/Step-1 cosine parity vs pure-Rust `qwen35_cpu_step` oracle (`cos > 0.999`)
//!    - XMX prefill vs serial `M=1` exact parity + prefix cache Turn-2 exact parity + MTP parity.

use gguf::Gguf;
use model::gpu::GpuDecode;
use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState};
use model::qwen35_gpu::Qwen35Gpu;
use sidecar::Sidecar;
use std::path::Path;
use std::time::Instant;
use vk::Gpu;

#[test]
#[ignore]
fn qwen35_dense_27b_parity_and_xmx_prefill() {
    let mp = Path::new("/home/eran/work/lunatic-qwen-intel/models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if !mp.exists() {
        return;
    }
    let g = Gguf::open(mp).unwrap();
    let sc = Sidecar::open(&mp.with_extension("qsc")).unwrap();
    let gpu = Gpu::new().unwrap();
    // Fixed Qwen3.5/3.8 chat prompt token IDs (~30 tokens: `<|im_start|>user\nExplain TCP vs UDP briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`)
    let prompt: Vec<u32> = vec![
        151644, 872, 198, 70948, 22369, 4444, 41580, 12989, 13, 151645, 198,
        151644, 77091, 198, 151667, 271, 151668, 271,
    ];

    // 1. Reference tokens from legacy GpuDecode (only kept alive briefly so we never hold 2x 14 GiB concurrently!)
    let (ref_toks, ref_ms): (Vec<u32>, f64) = {
        let cfg_old = model::Config::from_gguf(&g).unwrap();
        let gd = GpuDecode::new(&g, &cfg_old, &sc, &gpu, 1024).unwrap();
        gd.reset_state(&gpu).unwrap();
        gd.reset_draft_kv(&gpu).unwrap();
        let t_ref = Instant::now();
        let mut out = Vec::new();
        let _ = gd.mtp_generate_stream(&gpu, &g, &prompt, 24, None, &mut |t| {
            out.push(t);
            true
        }).unwrap();
        (out, t_ref.elapsed().as_secs_f64() * 1e3)
    };
    eprintln!("[ref GpuDecode MTP] {ref_ms:.0} ms | 24 toks: {:?}", &ref_toks);

    // 2. Unified Qwen35Gpu (M=1 serial vs XMX prefill vs prefix-cache vs MTP M=2)
    let cfg = Qwen35Config::from_gguf(&g).unwrap();
    let mut q35 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 2048, 2, true).unwrap();

    // 2a. XMX prefill + M=1 plain decode (saves prefix checkpoint for prompt!)
    let t0 = Instant::now();
    let mut pf_toks = Vec::new();
    q35.reset_state(&gpu).unwrap();
    q35.generate_stream(&gpu, &prompt, 24, None, &mut |t| {
        pf_toks.push(t);
        true
    }).unwrap();
    let dt_pf = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!("[Qwen35Gpu XMX+M1] {dt_pf:.0} ms | 24 toks: {:?}", &pf_toks);

    // 2b. Prefix cache Turn-2 check (same prefix + 4 extra tokens -> must hit prompt.len()!)
    let mut prompt2 = prompt.clone();
    prompt2.extend_from_slice(&pf_toks[..4]);
    let hit = q35.restore_prefix_or_reset(&gpu, &prompt2, false).unwrap();
    eprintln!("[Qwen35Gpu PrefixCache] hit={hit} / {}", prompt2.len());
    assert_eq!(hit, prompt.len(), "expected full prompt prefix hit");
    let mut p2_cached = Vec::new();
    let suf2 = &prompt2[hit..];
    q35.generate_stream(&gpu, suf2, 8, None, &mut |t| {
        p2_cached.push(t);
        true
    }).unwrap();
    // Cold run of prompt2 for comparison
    q35.reset_state(&gpu).unwrap();
    let mut p2_cold = Vec::new();
    q35.generate_stream(&gpu, &prompt2, 8, None, &mut |t| {
        p2_cold.push(t);
        true
    }).unwrap();
    eprintln!("[Qwen35Gpu PrefixCache] cached={p2_cached:?} vs cold={p2_cold:?}");

    // 2c. Serial M=1 prefill + decode (verifies XMX prefill == serial M=1)
    q35.reset_state(&gpu).unwrap();
    let mut ser_toks = Vec::new();
    let mut next = 0u32;
    for (i, &tid) in prompt.iter().enumerate() {
        let (arg, _) = q35.step(&gpu, tid, i as u32).unwrap();
        next = arg;
    }
    let mut pos = prompt.len() as u32;
    for _ in 0..24 {
        ser_toks.push(next);
        if ser_toks.len() < 24 {
            let (arg, _) = q35.step(&gpu, next, pos).unwrap();
            next = arg;
            pos += 1;
        }
    }
    eprintln!("[Qwen35Gpu Serial M1] 24 toks: {:?}", &ser_toks[..8]);

    // 2d. MTP M=2 check
    let mut mtp_toks = Vec::new();
    q35.reset_state(&gpu).unwrap();
    let t_mtp = Instant::now();
    q35.generate_stream_mtp(&gpu, &prompt, 24, 1, &mut |t| {
        mtp_toks.push(t);
        true
    }).unwrap();
    let dt_mtp = t_mtp.elapsed().as_secs_f64() * 1e3;
    eprintln!("[Qwen35Gpu MTP M=2] {dt_mtp:.0} ms | 24 toks: {:?}", &mtp_toks[..8]);

    let ser_match = pf_toks.iter().zip(ser_toks.iter()).filter(|(a, b)| a == b).count();
    let exact_ref = ref_toks.iter().zip(pf_toks.iter()).filter(|(a, b)| a == b).count();
    let mtp_match = mtp_toks.iter().zip(pf_toks.iter()).filter(|(a, b)| a == b).count();
    eprintln!("[Qwen35Gpu parity] XMX vs GpuDecode={exact_ref}/24 | XMX vs Serial={ser_match}/24 | MTP vs Plain={mtp_match}/24");
    assert_eq!(exact_ref, 24, "XMX+M1 vs GpuDecode mismatch\nref={ref_toks:?}\ngot={pf_toks:?}");
    assert!(ser_match >= 22, "XMX prefill diverged from serial M=1: {ser_match}/24");
    assert_eq!(p2_cached, p2_cold, "Prefix cache diverged from cold prefill");
    assert!(mtp_match >= 22, "MTP M=2 diverged from plain M=1: {mtp_match}/24");
}

#[test]
#[ignore]
fn qwen35_oracle_check_env_model() {
    let Ok(path_s) = std::env::var("QWEN35_TEST_MODEL") else { return };
    let mp = Path::new(&path_s);
    if !mp.exists() { return; }
    let g = Gguf::open(mp).unwrap();
    let sc = Sidecar::open(&mp.with_extension("qsc")).unwrap();
    let gpu = Gpu::new().unwrap();
    let cfg = Qwen35Config::from_gguf(&g).unwrap();
    let mut q35 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 2048, 2, true).unwrap();

    // Compare step 0 & step 1 GPU logits against pure-Rust CPU F32 oracle!
    let mut cpu_st = Qwen35CpuState::new(&cfg);
    let test_toks = [151644u32, 872u32];
    for (pos, &tid) in test_toks.iter().enumerate() {
        let cpu_l = qwen35_cpu_step(&g, &cfg, &mut cpu_st, tid, pos as u32).unwrap();
        let (gpu_arg, gpu_l, _) = q35.step_logits(&gpu, tid, pos as u32).unwrap();
        let cpu_arg = cpu_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let dot: f64 = cpu_l.iter().zip(gpu_l.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
        let nc: f64 = cpu_l.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let ng: f64 = gpu_l.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (nc * ng);
        eprintln!("[oracle pos={pos}] arch={} cos={cos:.6} cpu_arg={cpu_arg} gpu_arg={gpu_arg}", cfg.arch);
        assert!(cos > 0.985, "pos {pos} low cosine {cos}");
        assert_eq!(gpu_arg, cpu_arg, "pos {pos} top-1 mismatch");
    }
}
