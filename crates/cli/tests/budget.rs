use lunatic_local::budget::{report, report_with_limit, Hparams};

const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

#[test]
fn budget_matches_the_design_table() {
    if !std::path::Path::new(MODEL).exists() {
        return;
    }
    let g = gguf::Gguf::open(std::path::Path::new(MODEL)).unwrap();
    let hp = Hparams::from_model(&g).unwrap();
    let b = report(&hp, 8192, 1);
    assert!((b.total_gib - 14.52).abs() < 0.05, "total {}", b.total_gib);
    assert!(!b.warn, "default config must fit");
    assert!(report(&hp, 32768, 1).warn, "32k single slot is over the soft limit");
    assert!(report(&hp, 8192, 2).warn, "two 8k slots is over the soft limit");
}

#[test]
fn kv_scales_with_context_and_state_with_slots() {
    let hp = Hparams {
        full_attn: 17,
        ssm_layers: 48,
        kv_heads: 4,
        key_len: 256,
        value_len: 256,
        ssm_inner: 6144,
        ssm_state: 128,
        weights_bytes: 14_341_914_624,
    };
    let a = report(&hp, 4096, 1);
    let b = report(&hp, 8192, 1);
    let c = report(&hp, 8192, 2);
    assert!((b.kv_gib - 2.0 * a.kv_gib).abs() < 1e-6, "KV doubles with context");
    assert!((c.state_gib - 2.0 * a.state_gib).abs() < 1e-6, "state scales per slot");
    assert!((c.kv_gib - 2.0 * b.kv_gib).abs() < 1e-6, "KV scales per slot");

    let heavy = Hparams {
        full_attn: 14,
        ssm_layers: 0,
        kv_heads: 4,
        key_len: 128,
        value_len: 128,
        ssm_inner: 0,
        ssm_state: 0,
        weights_bytes: 23_400_000_000,
    };
    assert!(report_with_limit(&heavy, 65536, 1, 24.0).warn);
    let tp2_per_card = Hparams {
        weights_bytes: heavy.weights_bytes / 2,
        kv_heads: heavy.kv_heads / 2,
        ..heavy
    };
    let rtx3090_tp2 = report_with_limit(&tp2_per_card, 65536, 1, 24.0);
    assert!(!rtx3090_tp2.warn);
    assert!(rtx3090_tp2.total_gib < 14.0);
}

#[test]
fn qwen4_tp1_budget_policy_matches_48gib_ple_threshold() {
    use lunatic_local::budget::should_auto_vram_ple_tp1_gib;
    const GIB: u64 = 1 << 30;
    let trunk_iq4xs = 19_500_000_000u64;
    let ple_iq4xs = 12_370_000_000u64;
    assert!(!should_auto_vram_ple_tp1_gib(24.0, trunk_iq4xs, ple_iq4xs, 131_072));
    assert!(!should_auto_vram_ple_tp1_gib(32.0, trunk_iq4xs, ple_iq4xs, 32_768));
    assert!(!should_auto_vram_ple_tp1_gib(32.0, 18 * GIB, 4 * GIB, 32_768));
    assert!(should_auto_vram_ple_tp1_gib(48.0, trunk_iq4xs, ple_iq4xs, 131_072));
    assert!(!should_auto_vram_ple_tp1_gib(48.0, trunk_iq4xs, ple_iq4xs, 524_288));
    assert!(!should_auto_vram_ple_tp1_gib(48.0, 35 * GIB, 20 * GIB, 4_096));
}

#[test]
fn qwen4_tp2_budget_policy_protects_24gib_for_bf16_and_q8_ple() {
    use lunatic_local::budget::should_auto_vram_ple_tp2_gib;
    let ple_iq4nl = 12_370_000_000u64;
    let ple_q8 = 23_360_000_000u64;
    let ple_bf16 = 43_980_000_000u64;
    assert!(should_auto_vram_ple_tp2_gib(24.0, 18_500_000_000, 1_000_000_000, ple_iq4nl, 131_072));
    assert!(!should_auto_vram_ple_tp2_gib(24.0, 15_500_000_000, 1_100_000_000, ple_bf16, 32_768));
    assert!(!should_auto_vram_ple_tp2_gib(24.0, 26_000_000_000, 1_200_000_000, ple_q8, 32_768));
    assert!(should_auto_vram_ple_tp2_gib(48.0, 15_500_000_000, 1_100_000_000, ple_bf16, 131_072));
    assert!(should_auto_vram_ple_tp2_gib(48.0, 34_000_000_000, 1_600_000_000, ple_q8, 131_072));
}

#[test]
fn qwen4_tp2_budget_policy_16gib_rtx5060ti() {
    use lunatic_local::budget::should_auto_vram_ple_tp2_gib;
    const GIB: u64 = 1 << 30;
    let ple_iq4nl = 11_500_000_000u64;
    // 2x 16 GiB RTX 5060 Ti: compact IQ2_S/IQ3_XXS trunk (~12 GiB total -> 6.5 GiB/card) + half IQ4_NL PLE (5.35 GiB) fits!
    assert!(should_auto_vram_ple_tp2_gib(16.0, 11 * GIB, 1 * GIB, ple_iq4nl, 32_768));
    // Larger IQ4_XS trunk (~19 GiB total -> 10 GiB/card) + half IQ4_NL PLE (5.35 GiB) + KV + margin exceeds 16 GiB!
    assert!(!should_auto_vram_ple_tp2_gib(16.0, 18 * GIB, 1 * GIB, ple_iq4nl, 32_768));
    assert!(!should_auto_vram_ple_tp2_gib(0.0, 10 * GIB, 1 * GIB, ple_iq4nl, 8_192));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn diag_real_gguf_vs_cpu_oracle_tok0() {
    unsafe { std::env::set_var("INK_NO_WARMUP", "1"); }
    let gg_path = std::path::Path::new("/home/eran/work/lunatic-local/models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let ds_path = std::path::Path::new("/home/eran/work/lunatic-local/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    let g = gguf::Gguf::open(gg_path).unwrap();
    let cpu_cfg = model::inkling::InklingConfig::from_gguf(&g).unwrap();
    let mut cpu_st = model::inkling::InklingCpuState::new(&cpu_cfg);

    let mut engine = cuda::CudaEngine::open_auto(
        gg_path,
        Some(ds_path),
        128,
        64,
        cuda::runner::CudaOpts::bf16(true),
        1,
        1,
        Some("2"),
    )
    .unwrap();

    let cos_fn = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
        let n = a.len().min(b.len());
        let dot: f64 = (0..n).map(|i| a[i] as f64 * b[i] as f64).sum();
        let na: f64 = (0..n).map(|i| (a[i] as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = (0..n).map(|i| (b[i] as f64).powi(2)).sum::<f64>().sqrt();
        (dot / (na * nb), na, nb)
    };

    let (cpu_taps, cpu_logits) = model::inkling::forward_token_cpu_with_taps(&g, &cpu_cfg, &mut cpu_st, 100, 0).unwrap();
    let (_pred, gpu_logits) = engine.step_logits(100, 0).unwrap();
    let gpu_taps = engine.debug_read_captured_taps(0).unwrap();
    for ti in 0..4 {
        let (c, na, nb) = cos_fn(&cpu_taps[ti], &gpu_taps[ti]);
        println!("tap[{ti}] cos={c:.6} norm_cpu={na:.3} norm_gpu={nb:.3} cpu0..3={:?} gpu0..3={:?}", &cpu_taps[ti][..3], &gpu_taps[ti][..3]);
    }
    let (cl, nla, nlb) = cos_fn(&cpu_logits, &gpu_logits);
    println!("logits cos={cl:.6} norm_cpu={nla:.3} norm_gpu={nlb:.3}");
    assert!(cl > 0.995, "real GGUF CUDA vs CPU oracle cosine {cl} < 0.995");
}
