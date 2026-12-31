use anyhow::Result;

#[test]
fn toy_checkpoint_roundtrips_and_validates_shapes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), true, true)?;
    assert_eq!(cfg.model_type, "inkling2_loop");
    assert_eq!(cfg.text.num_visits(), 8);

    let loaded = cuda::config::Inkling2Config::load(dir.path())?;
    assert_eq!(loaded, cfg);
    let qcfg = cuda::config::Inkling2QuantConfig::load_optional(dir.path(), cfg.text.num_hidden_layers)?
        .expect("hf_quant_config.json written");
    assert_eq!(qcfg.expert_precision(0), cuda::config::ExpertPrecision::Nvfp4);
    assert_eq!(qcfg.expert_precision(4), cuda::config::ExpertPrecision::Mxfp8);

    let st = cuda::safetensors::Safetensors::open_dir(dir.path())?;
    let h = cfg.text.hidden_size;
    let inter = cfg.text.intermediate_size;
    let n_exp = cfg.text.n_routed_experts;
    // L0 is NVFP4: w13_weight [n_exp, 2*inter, h/2] U8, w13_weight_scale [n_exp, 2*inter, h/16] F8E4M3
    let b0 = st.get(
        "model.llm.layers.0.mlp.experts.w13_weight",
        cuda::safetensors::Dtype::U8,
        &[n_exp, 2 * inter, h / 2],
    )?;
    assert_eq!(b0.len(), n_exp * 2 * inter * (h / 2));
    let s0 = st.get(
        "model.llm.layers.0.mlp.experts.w13_weight_scale",
        cuda::safetensors::Dtype::F8E4M3,
        &[n_exp, 2 * inter, h / 16],
    )?;
    assert_eq!(s0.len(), n_exp * 2 * inter * (h / 16));
    // L4 is MXFP8: w13_weight [n_exp, 2*inter, h] F8E4M3, w13_weight_scale [n_exp, 2*inter, h/32] U8
    let b4 = st.get(
        "model.llm.layers.4.mlp.experts.w13_weight",
        cuda::safetensors::Dtype::F8E4M3,
        &[n_exp, 2 * inter, h],
    )?;
    assert_eq!(b4.len(), n_exp * 2 * inter * h);

    let mtp = cuda::safetensors::Safetensors::open_file(&dir.path().join("mtp.safetensors"))?;
    assert!(mtp.has("fuse_weight"));
    Ok(())
}

#[test]
fn safetensors_rejects_truncated_and_oob_offsets() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p_short = dir.path().join("short.safetensors");
    std::fs::write(&p_short, b"123")?;
    assert!(cuda::safetensors::Safetensors::open_file(&p_short).is_err());

    let p_oob = dir.path().join("oob.safetensors");
    let hdr = br#"{"x":{"dtype":"F32","shape":[256],"data_offsets":[0,1024]}}"#;
    let mut padded = hdr.to_vec();
    while !padded.len().is_multiple_of(8) {
        padded.push(b' ');
    }
    let mut raw = Vec::new();
    raw.extend_from_slice(&(padded.len() as u64).to_le_bytes());
    raw.extend_from_slice(&padded);
    raw.extend_from_slice(&[0u8; 4]);
    std::fs::write(&p_oob, &raw)?;
    assert!(cuda::safetensors::Safetensors::open_file(&p_oob).is_err());
    Ok(())
}

#[test]
fn sm121a_capabilities_and_cgroup_budget_guards() {
    use cuda::host::{
        cgroup_v2_available_memory, integrated_available_memory, parse_unbounded_cgroup_v2, Sm,
    };

    let sm86 = Sm::from_cc((8, 6));
    assert_eq!(sm86, Sm::Sm86);
    assert_eq!(sm86.arch_name(), "sm_86");
    assert!(sm86.has_cp_async() && sm86.has_imma_s8());
    assert!(!sm86.has_fp8_hw() && !sm86.has_pdl() && !sm86.has_clusters() && !sm86.has_nvfp4_hw());

    let sm120 = Sm::from_cc((12, 0));
    assert!(sm120.has_fp8_hw() && sm120.has_pdl() && sm120.has_clusters() && sm120.has_nvfp4_hw());

    let gb10 = Sm::from_cc((12, 1));
    assert_eq!(gb10, Sm::Sm121a);
    assert_eq!(gb10.cc_num(), 121);
    assert_eq!(gb10.arch_name(), "sm_121a");
    assert!(gb10.has_cp_async() && gb10.has_imma_s8() && gb10.has_fp8_hw()
        && gb10.has_pdl() && gb10.has_clusters() && gb10.has_nvfp4_hw());

    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("cgroup.controllers"), "cpu memory\n").unwrap();
    std::fs::create_dir_all(tmp.path().join("user.slice/sub")).unwrap();
    std::fs::write(tmp.path().join("memory.max"), "max\n").unwrap();
    std::fs::write(tmp.path().join("user.slice/memory.max"), "max\n").unwrap();
    std::fs::write(tmp.path().join("user.slice/sub/memory.max"), "max\n").unwrap();
    assert!(parse_unbounded_cgroup_v2("0::/user.slice/sub\n", tmp.path()));

    // Numeric container limit anywhere in the chain rejects unbounded check,
    // and fails closed (`None`) when `memory.current` is absent.
    std::fs::write(tmp.path().join("user.slice/memory.max"), "125433806848\n").unwrap();
    assert!(!parse_unbounded_cgroup_v2("0::/user.slice/sub\n", tmp.path()));
    assert!(!parse_unbounded_cgroup_v2("1:name=systemd:/\n", tmp.path()));
    assert_eq!(cgroup_v2_available_memory("0::/user.slice/sub\n", tmp.path()), None);

    // Full-machine Docker/Vast.ai container (`125.4 GB` cap, `90 GB` current, `89 GB` reclaimable file+slab)
    // reclaims page cache (`125.4 - (90 - 89) = 124.4 GB`), bounded by host `MemAvailable` (`122.7 GB`).
    std::fs::write(tmp.path().join("user.slice/memory.current"), "90000000000\n").unwrap();
    std::fs::write(
        tmp.path().join("user.slice/memory.stat"),
        "anon 1000000000\nfile 88500000000\ninactive_file 88000000000\nslab_reclaimable 1000000000\n",
    )
    .unwrap();
    assert_eq!(
        cgroup_v2_available_memory("0::/user.slice/sub\n", tmp.path()),
        Some(124_433_806_848),
    );
    assert_eq!(
        integrated_available_memory(122_756_388_000, "0::/user.slice/sub\n", tmp.path()),
        Some(122_756_388_000),
    );

    // Tighter nested container (`16 GiB` cap, `6 GB` current, `2 GB` inactive_file -> `16 GiB - 4 GB`)
    // strictly caps integrated headroom below host `MemAvailable`.
    std::fs::write(tmp.path().join("user.slice/sub/memory.max"), "17179869184\n").unwrap();
    std::fs::write(tmp.path().join("user.slice/sub/memory.current"), "6000000000\n").unwrap();
    std::fs::write(tmp.path().join("user.slice/sub/memory.stat"), "inactive_file 2000000000\n").unwrap();
    assert_eq!(
        integrated_available_memory(122_756_388_000, "0::/user.slice/sub\n", tmp.path()),
        Some(13_179_869_184),
    );
}

#[test]
fn qwen4_device_ple_headroom_policy_requires_16gib_reserve() {
    use cuda::host::should_upload_device_ple;
    let ple_20g = 21usize << 30;
    // Default (opt-in unset) stays on instant zero-copy mmap startup.
    assert!(!should_upload_device_ple(95usize << 30, ple_20g, 1, 1, false));
    // 32 GiB RTX 5090 (~13 GiB free after trunk): stays on mmap PLE even when requested.
    assert!(!should_upload_device_ple(13usize << 30, ple_20g, 1, 1, true));
    // 128 GiB GB10 (~95 GiB reclaimable UMA free after trunk) with LUNATIC_DEVICE_PLE=1: uploads PLE!
    assert!(should_upload_device_ple(95usize << 30, ple_20g, 1, 1, true));
    // Exact boundary: ple_bytes + 16 GiB passes, 1 byte less rejects.
    assert!(should_upload_device_ple(ple_20g + (16usize << 30), ple_20g, 1, 1, true));
    assert!(!should_upload_device_ple(ple_20g + (16usize << 30) - 1, ple_20g, 1, 1, true));
    // Multi-slot (e.g. 64-slot continuous batching on 96 GiB RTX PRO 6000) uploads PLE when >=16 GiB reserve remains;
    // n_slots == 0, TP>1, or empty table rejects.
    assert!(should_upload_device_ple(95usize << 30, ple_20g, 64, 1, true));
    assert!(!should_upload_device_ple(95usize << 30, ple_20g, 0, 1, true));
    assert!(!should_upload_device_ple(95usize << 30, ple_20g, 1, 2, true));
    assert!(!should_upload_device_ple(95usize << 30, 0, 1, 1, true));
}

#[test]
fn inkling_sample_seed_is_bijective_across_positions() {
    use cuda::host::inkling_sample_seed;
    use std::collections::HashSet;
    let seeds: HashSet<u64> = (0..1024).map(|pos| inkling_sample_seed(42, pos)).collect();
    assert_eq!(seeds.len(), 1024);
    assert_ne!(inkling_sample_seed(42, 0), 42);
    assert_ne!(inkling_sample_seed(42, 7), inkling_sample_seed(43, 7));
}

#[test]
fn burst_cap_never_commits_past_max_new_or_ctx() {
    use cuda::host::max_burst_draft_tokens;
    // Emitted 1 of max_new=1 -> 0 draft tokens allowed (must stop immediately).
    assert_eq!(max_burst_draft_tokens(1, 1, 10, 128), 0);
    // Emitted 10 of max_new=12 -> at most 1 draft token (`batch = [cur, d0]`, m=2 -> emits d0 + bonus = 12).
    assert_eq!(max_burst_draft_tokens(10, 12, 10, 128), 1);
    // Plenary room -> caps at 3 (`m = 4`).
    assert_eq!(max_burst_draft_tokens(1, 64, 10, 128), 3);
    // Near ctx_cap (`pos = 125`, `ctx_cap = 128`) -> `ctx_cap - pos - 1 = 2` -> at most 2 draft tokens (`pos0 + 3 <= 128`).
    assert_eq!(max_burst_draft_tokens(1, 64, 125, 128), 2);
    assert_eq!(max_burst_draft_tokens(1, 64, 127, 128), 0);
}

#[test]
fn nemochonk_params_parses_72_sublayers_into_40_blocks_and_mtp() -> Result<()> {
    use cuda::nemochonk_config::{NemoChonkConfig, NemoFfnKind, NemoMixerKind};

    let raw_params = r#"{
      "dim": 3072,
      "n_layers": 72,
      "head_dim": 256,
      "hidden_dim": 12288,
      "n_heads": 16,
      "n_kv_heads": 1,
      "rope_theta": 10000.0,
      "norm_eps": 1e-05,
      "vocab_size": 262144,
      "tied_embeddings": false,
      "max_position_embeddings": 1048576,
      "nope": "nope",
      "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": true,
        "norm_eps": 1e-06,
        "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": true,
        "shortcut_moe_pos1": true,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": true,
        "router_bias_space": "score"
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "norm_strategy": "megatron",
        "is_moe": true,
        "nope": "nope",
        "shortcut_moe": true,
        "dsa": {
          "topk": 2048,
          "n_heads": 4,
          "head_dim": 128,
          "norm_eps": 1e-06,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      },
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
      "ffn_type": "squared_relu",
      "squared_relu_tanh_clamp_scale": 16.0,
      "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "num_householder": 3
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 3,
          "retention": {
            "init": 0.999,
            "max_forget": 0.1
          }
        }
      }
    }"#;

    let cfg = NemoChonkConfig::from_params_json_str(raw_params)?;
    assert_eq!(cfg.blocks.len(), 40);
    assert_eq!(cfg.num_gdp_blocks(), 32);
    assert_eq!(cfg.num_dsa_blocks(), 8);
    assert_eq!(cfg.blocks[0].mixer, NemoMixerKind::Gdp);
    assert_eq!(cfg.blocks[0].ffn, NemoFfnKind::Dense);
    assert_eq!(cfg.blocks[0].mixer_sublayer, 0);
    assert_eq!(cfg.blocks[0].ffn_sublayer, Some(1));
    assert_eq!(cfg.blocks[2].mixer, NemoMixerKind::Gdp);
    assert_eq!(cfg.blocks[2].ffn, NemoFfnKind::None);
    assert_eq!(cfg.blocks[2].ffn_sublayer, None);
    assert_eq!(cfg.blocks[3].mixer, NemoMixerKind::Dsa { has_indexer: true });
    assert_eq!(cfg.blocks[3].ffn, NemoFfnKind::LatentMoE);
    assert_eq!(cfg.blocks[3].mixer_sublayer, 5);
    assert_eq!(cfg.blocks[3].ffn_sublayer, Some(6));
    assert_eq!(cfg.blocks[39].mixer_sublayer, 70);
    assert_eq!(cfg.blocks[39].ffn_sublayer, Some(71));
    assert_eq!(cfg.mtp_depth, 3);
    assert_eq!(cfg.gdp_conv_dim(), 3072 + 3 * (3072 + 1536));
    Ok(())
}

#[test]
fn nemochonk_mxfp8_conversion_and_cpu_reference_oracles_match_spec() -> Result<()> {
    use cuda::nemochonk_config::{
        cpu_clamped_relu2, cpu_gdp_h3_step_and_gated_norm, cpu_sigmoid_bias_topk,
        cpu_wide_write_read_rmsnorm, quantize_bf16_qscale_to_mxfp8_cpu,
    };
    use half::bf16;

    // 1. BF16 + power-of-two F32 qscale_weight [1, 2] -> MXFP8 E4M3 [1, 64] + UE8M0 [1, 2]
    let mut bf16_row = vec![0u8; 64 * 2];
    for i in 0..32 {
        let b = bf16::from_f32(1.5).to_le_bytes();
        bf16_row[2 * i..2 * i + 2].copy_from_slice(&b);
    }
    for i in 32..64 {
        let b = bf16::from_f32(-6.0).to_le_bytes();
        bf16_row[2 * i..2 * i + 2].copy_from_slice(&b);
    }
    let scales_f32 = [0.5f32, 2.0f32]; // 2^-1 (exp=126), 2^1 (exp=128) -> scaled values +3.0 and -3.0
    let (codes, e8m0) = quantize_bf16_qscale_to_mxfp8_cpu(&bf16_row, bytemuck::cast_slice(&scales_f32), 1, 64)?;
    assert_eq!(e8m0, vec![126u8, 128u8]);
    assert_eq!(codes.len(), 64);

    // 2. Clamped squared ReLU: negative -> 0, huge positive -> saturates at 16^2 = 256
    assert_eq!(cpu_clamped_relu2(-5.0, 16.0), 0.0);
    assert!((cpu_clamped_relu2(1000.0, 16.0) - 256.0).abs() < 1e-3);

    // 3. Score-space sigmoid router with load-balancing bias & routed_scale = 3.16
    let logits = [0.0f32, -2.0, 2.0, 0.1]; // sigmoids: [0.5, 0.1192, 0.8808, 0.5250]
    let bias = [0.5f32, 0.0, -0.5, 0.0];   // keys:     [1.0, 0.1192, 0.3808, 0.5250] -> top-2 ids = [0, 3]!
    let (ids, wts) = cpu_sigmoid_bias_topk(&logits, &bias, 2, 3.16);
    assert_eq!(ids, vec![0, 3]);
    assert!((wts.iter().sum::<f32>() - 3.16).abs() < 1e-5);

    // 4. WideResidual BF16 read-factor rounding & dual update
    let mut streams = vec![bf16::from_f32(1.0); 3 * 4];
    let update = vec![bf16::from_f32(0.5); 4];
    let extra = vec![bf16::from_f32(0.5); 4];
    let norm_w = vec![bf16::from_f32(1.0); 4];
    let w_l = [bf16::from_f32(0.0); 3];
    let r_l = [bf16::from_f32(0.0); 3];
    let rd_l = [bf16::from_f32(0.0); 3];
    let out = cpu_wide_write_read_rmsnorm(
        &mut streams,
        Some(&update),
        Some(&extra),
        Some(&w_l),
        Some(&r_l),
        0.1,
        &rd_l,
        &norm_w,
        1e-5,
        1,
        4,
    );
    assert_eq!(out.len(), 4);

    // 5. 3-Householder GDP single-decay + post-gate RMSNorm (`norm_before_gate = False`)
    let mut state = vec![0.0f32; 2 * 4 * 8]; // 2 heads, V=4, K=8
    let q = vec![1.0f32; 2 * 8];
    let k = vec![0.5f32; 2 * 3 * 8];
    let v = vec![2.0f32; 2 * 3 * 4];
    let gate = vec![1.0f32; 2 * 4];
    let o_norm_w = vec![1.0f32; 2 * 4];
    let out_gdp = cpu_gdp_h3_step_and_gated_norm(
        &mut state,
        &q,
        &k,
        &v,
        &[0.1, -0.2],
        &[0.0; 6],
        &[0.0, 0.0],
        &[0.0, 0.0],
        &gate,
        &o_norm_w,
        1e-5,
        2,
        3,
        8,
        4,
    );
    assert_eq!(out_gdp.len(), 8);
    assert!(out_gdp.iter().all(|x| x.is_finite() && x.abs() > 0.0));
    Ok(())
}

#[test]
fn nemochonk_toy_checkpoint_roundtrips_consolidated_safetensors_and_tekken() -> Result<()> {
    use cuda::nemochonk_config::{cpu_nemochonk_forward_logits, write_toy_nemochonk_checkpoint, NemoChonkConfig};

    let dir = tempfile::tempdir()?;
    let cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    assert!(NemoChonkConfig::is_nemochonk_dir(dir.path()));
    let loaded = NemoChonkConfig::from_dir(dir.path())?;
    assert_eq!(loaded.blocks.len(), cfg.blocks.len());

    let tok = tokenizer::Tokenizer::from_hf_dir(dir.path())?;
    assert!(tok.is_tekken());
    let st = cuda::safetensors::Safetensors::open_dir(dir.path())?;
    assert!(st.has("tok_embeddings.weight"));
    assert!(st.has("mtp_linear.weight"));

    let logits = cpu_nemochonk_forward_logits(dir.path(), &[1, 1001, 1002, 1003])?;
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn df2_candidate_prior_excludes_padding_and_orders_equal_norms_by_id() {
    use half::bf16;
    let values = [3.0f32, 4.0, 0.0, 5.0, 6.0, 0.0, 100.0, 100.0];
    let bytes: Vec<_> = values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
    assert_eq!(cuda::host::markov_top_ids(&bytes, 2, 3, 2), [0, 2]);
    assert_eq!(cuda::host::markov_top_ids(&bytes, 2, 3, 3), [0, 1, 2]);
}

#[test]
fn qwen_prior_populates_every_projection_row() {
    use std::collections::HashSet;
    for static_len in [36_864usize, 57_344usize] {
        let dyn_len = 4_096usize;
        let total_len = static_len + dyn_len;
        let mut scored: Vec<_> = (1..=total_len as u32).map(|id| (id as f32, id)).collect();
        let ids = cuda::host::finish_qwen_prior(vec![0], &mut scored, static_len, dyn_len);
        assert_eq!(ids.len(), total_len);
        assert_eq!(ids[0], 0);
        assert!(ids[1..static_len].iter().copied().eq(dyn_len as u32 + 2..=total_len as u32));
        assert!(ids[static_len..].iter().copied().eq(2..=dyn_len as u32 + 1));

        for row in &mut scored {
            row.0 = 1.0;
        }
        let ids = cuda::host::finish_qwen_prior(vec![0], &mut scored, static_len, dyn_len);
        assert_eq!(ids.len(), total_len);
        assert_eq!(ids.iter().copied().collect::<HashSet<_>>().len(), total_len);
    }
}

#[test]
fn native_qwen4_batch_hc_preserves_default_reduction_and_covers_active_slots() {
    use cuda::host::{hc_down_splits, hc_split_limit, verification_rows};
    for slots in 1..=64usize {
        assert_eq!(verification_rows(slots, false), 64);
        let capacity = verification_rows(slots, true);
        assert_eq!(capacity, 64.max(slots * 16));
        for active in 1..=slots {
            for width in [8, 16] {
                assert!(active * width <= capacity);
            }
        }
    }
    for slots in 2..=64usize {
        for draft in [false, true] {
            let rows = verification_rows(slots, draft);
            let widths: &[usize] = if draft { &[1, 8, 16] } else { &[1] };
            for chunk in [64, 65, 2048, 4096] {
                assert_eq!(hc_split_limit(chunk, rows, false), chunk);
                let limit = hc_split_limit(chunk, rows, true);
                for m in 1..=chunk {
                    let splits = hc_down_splits(m, limit);
                    assert_eq!(splits, hc_down_splits(m, 2048), "prefill m={m}, chunk={chunk}");
                    assert!(m * splits as usize <= chunk.max(rows).max(limit));
                }
                for active in 1..=slots {
                    for &width in widths {
                        let m = active * width;
                        let splits = hc_down_splits(m, limit);
                        assert_eq!(splits, hc_down_splits(m, 2048), "m={m}, chunk={chunk}");
                        assert!(m * splits as usize <= chunk.max(rows).max(limit));
                    }
                }
            }
        }
    }
}

#[test]
fn verification_never_crosses_the_dense_attention_boundary() {
    use cuda::host::verify_span;
    let budget = 2048usize;
    for width in [4, 8, 12, 16] {
        for left in 0..=width {
            let pos = budget - left;
            let (w, dense) = verify_span(pos, width, budget);
            assert!((1..=width).contains(&w));
            assert!((pos..pos + w).all(|row| (row < budget) == dense));
            assert!(w == width || pos + w == budget);
        }
    }
}

#[test]
fn qwen4_periodic_proposals_keep_anchor_and_stay_in_vocabulary() {
    use cuda::host::propose_periodic_history;
    let mut hist = Vec::new();
    let mut block = [99u32; 32];
    for n in 0..3u32 {
        let mut record = std::array::from_fn::<_, 16, _>(|i| i as u32);
        record[1] = 40 + n;
        record[7] = 50 + n % 2;
        record[8] = 60 + 2 * n;
        record[9] = 70 - 3 * n;
        hist.extend_from_slice(&record);
        if n < 2 {
            assert!(!propose_periodic_history(&hist, &mut block, 100));
        }
    }
    block[0] = 15;
    assert!(propose_periodic_history(&hist, &mut block, 100));
    assert_eq!(&block[..16], &[15, 0, 99, 2, 3, 4, 5, 6, 51, 66, 61, 10, 11, 12, 13, 14]);
    assert!(block[16..].iter().all(|&v| v == 99));

    let mut hist2 = Vec::new();
    for n in 0..3u32 {
        let mut record = [1u32; 16];
        record[7] = 2 - n;
        record[8] = 13 + n;
        hist2.extend_from_slice(&record);
    }
    let mut block2 = [1u32; 32];
    assert!(propose_periodic_history(&hist2, &mut block2, 16));
    assert_eq!(&block2[8..10], &[0, 15]);
}

#[test]
fn native_qwen4_prefix_tracks_only_live_tokens() {
    use cuda::host::PromptCacheKeys;
    let mut cache = PromptCacheKeys::default();
    let ids = [1u32, 2, 3, 4];
    assert_eq!(cache.lookup(&ids, false, true), None);
    cache.boundary.extend_from_slice(&ids[..3]);
    cache.end.extend_from_slice(&ids);
    assert_eq!(cache.lookup(&ids, false, true), Some((false, 4)));
    assert_eq!(cache.lookup(&[1, 2, 3, 4, 5], false, true), Some((true, 3)));
    assert_eq!(cache.lookup(&ids, false, true), Some((true, 3)));
    assert_eq!(cache.lookup(&[1, 2, 9], false, true), None);
    assert_eq!(cache.lookup(&ids, false, true), None);
    cache.boundary.extend_from_slice(&ids);
    assert_eq!(cache.lookup(&ids, true, false), None);
    cache.boundary.extend_from_slice(&ids);
    assert_eq!(cache.lookup(&ids, true, true), None);
}

#[cfg(feature = "cuda")]
#[test]
fn embedded_cubins_match_the_build_targets() {
    use cuda::runtime::cubins_for_arch;

    let archs: Vec<_> = cuda::CUBIN_TABLES.iter().map(|&(name, _)| name).collect();
    if let Some(list) = option_env!("CUDA_ARCHS").filter(|s| s.split(',').any(|v| !v.trim().is_empty())) {
        assert_eq!(archs, list.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>());
    } else if option_env!("CUDA_SM").is_none() && option_env!("CUDA_EXTRA_ARCH").is_none() {
        if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
            assert_eq!(archs, ["sm_121a"]);
        } else {
            assert_eq!(archs, ["sm_120a", "sm_86"]);
        }
    }
    assert_eq!(cuda::BUILD_SM, archs[0]);
    for (arch, table) in cuda::CUBIN_TABLES {
        assert_eq!(cubins_for_arch(arch).unwrap().0, *arch);
        assert_eq!(table.len(), cuda::CUBINS.len());
    }
}

#[cfg(feature = "cuda")]
#[test]
fn embedded_cubins_expose_all_required_elf_entrypoints_without_gpu() -> Result<()> {
    assert!(cuda::CUBINS.len() >= 9, "expected >= 9 compiled cubin modules");
    let mut all_names = std::collections::HashSet::new();
    let required = [
        "ink2_rms_norm_bf16",
        "ink2_ctrl_fused_cluster8",
        "ink2_moe_prep_fused",
        "ink2_nvfp4_w13_swiglu",
        "ink2_nvfp4_w2",
        "ink2_mxfp8_w13_swiglu",
        "ink2_mxfp8_w2",
        "ink2_gqa_prefill_tc",
        "ink2_gqa_prefill_fp8_tc",
        "ink2_gqa_verify_tc_splitk",
        "ink2_sconv_2d_fwd",
        "ink2_sconv_commit_batched",
        "ink2_df2_pack_taps",
        "ink2_mtp_mix_rmsnorm",
        "ink2_mtp_rnn_fused_step",
        "ink2_mtp_base_max",
        "ink2_bf16_tc_gemm_64x64",
        "ink2_mxfp8_gemv_m1",
        "ink2_w8a16_warp_ring_m8",
        "ink2_qmma_warp_ring_m8",
        "ink2_fp8_tc_gemm_128x128",
        "ink2_rows_gemm",
        "ink2_vocab_argmax_stage2",
        "ink2_nvfp4_mlp_persistent",
        "ink2_mxfp8_mlp_persistent",
        "ink2_loop_bank_msgs_pass",
        "ink2_ctrl_cluster8_fp8",
        "ink2_ctrl_fused_fp8_nocluster",
        "ink2_ctrl_down_rows8_fp8",
        "ink2_ctrl_up_rows8_fp8",
        "ink2_attn_res_rmsnorm_2304",
        "ink2_attn_res_dual_2304",
        "ink2_res_rmsnorm_bf16",
        "ink2_l2_prefetch_paced",
        "ink2_mslot_bind_step",
        "ink2_gather_rows_bf16",
        "ink2_sconv_commit_ragged",
        "ink2_sample_rows_f32",
        "qsc_gemv_nvfp4_2r_m2_pf",
        "qsc_gemv_nvfp4_2r_m3_pf",
        "qsc_gemv_nvfp4_2r_m4_pf",
        "qsc_gemv_nvfp4_m8_coal",
        "qsc_gemv_nvfp4_m16_coal",
        "qsc_moe_w13_nvfp4_o1_16_lpt",
        "nt_moe_up_relu2_nvfp4_batch",
    ];
    for &(arch, table) in cuda::CUBIN_TABLES {
        all_names.clear();
        for &(stem, bytes) in table {
            let names = cuda::runtime::cubin_kernel_names(bytes)?;
            assert!(!names.is_empty(), "{arch} cubin {stem} had no .text.* kernels");
            all_names.extend(names);
        }
        for req in required {
            assert!(all_names.contains(req), "{arch} ELF cubins missing {req}");
        }
    }
    Ok(())
}

#[test]
fn sm86_simd_e4m3x2_and_e2m1x4_bit_formulas_are_exhaustive_exact() {
    use cuda::toy_ckpt::{e2m1_to_f32, e4m3_to_f32};
    use half::{bf16, f16};

    fn prmt_b32(a: u32, b: u32, sel: u32) -> u32 {
        let bytes = [
            (a & 0xff) as u8,
            ((a >> 8) & 0xff) as u8,
            ((a >> 16) & 0xff) as u8,
            ((a >> 24) & 0xff) as u8,
            (b & 0xff) as u8,
            ((b >> 8) & 0xff) as u8,
            ((b >> 16) & 0xff) as u8,
            ((b >> 24) & 0xff) as u8,
        ];
        let mut out = 0u32;
        for i in 0..4 {
            let ctl = (sel >> (4 * i)) & 0xf;
            let v = bytes[(ctl & 7) as usize];
            let res = if (ctl & 8) != 0 {
                if (v & 0x80) != 0 { 0xffu8 } else { 0x00u8 }
            } else {
                v
            };
            out |= (res as u32) << (8 * i);
        }
        out
    }

    fn sub_rn_f16x2(a: u32, b: u32) -> u32 {
        let a0 = f16::from_bits((a & 0xffff) as u16).to_f32();
        let a1 = f16::from_bits((a >> 16) as u16).to_f32();
        let b0 = f16::from_bits((b & 0xffff) as u16).to_f32();
        let b1 = f16::from_bits((b >> 16) as u16).to_f32();
        let r0 = f16::from_f32(a0 - b0).to_bits() as u32;
        let r1 = f16::from_f32(a1 - b1).to_bits() as u32;
        r0 | (r1 << 16)
    }

    fn sim_e4m3x2_to_f16x2(pair: u16) -> u32 {
        let w = prmt_b32(pair as u32, 0, 0x5140);
        let s = (w & 0x0080_0080) << 8;
        let u = w & 0x007f_007f;
        let nz = (((u & 0x0078_0078) + 0x0078_0078) >> 7) & 0x0001_0001;
        let ez = 0x0001_0001 - nz;
        let raw = (u << 7) + 0x2000_2000 + (ez << 10);
        let sub = ez * 0x2400;
        let mut mag = sub_rn_f16x2(raw, sub);
        let is_nan = ((u + 0x0001_0001) >> 7) & 0x0001_0001;
        mag |= is_nan * 0x7e00;
        s | mag
    }

    fn sim_e4m3x2_to_bf16x2(pair: u16) -> u32 {
        let h2 = sim_e4m3x2_to_f16x2(pair);
        let s = h2 & 0x8000_8000;
        let m = h2 & 0x7fff_7fff;
        let nz = ((m + 0x7fff_7fff) & 0x8000_8000) >> 15;
        let bf = (m >> 3) + (nz * 0x3800);
        let is_nan = (((m & 0x7c00_7c00) + 0x0400_0400) >> 15) & 0x0001_0001;
        s | (bf | (is_nan * 0x7fc0))
    }

    // Verify all 256 E4M3 codes in both low and high lanes (including cross-lane carry checks!)
    for hi in 0..=255u16 {
        for lo in 0..=255u16 {
            let pair = lo | (hi << 8);
            let f16x2 = sim_e4m3x2_to_f16x2(pair);
            let bf16x2 = sim_e4m3x2_to_bf16x2(pair);
            for (lane, c) in [(0, lo as u8), (1, hi as u8)] {
                let h_bits = ((f16x2 >> (16 * lane)) & 0xffff) as u16;
                let b_bits = ((bf16x2 >> (16 * lane)) & 0xffff) as u16;
                let h_val = f16::from_bits(h_bits).to_f32();
                let b_val = bf16::from_bits(b_bits).to_f32();
                if (c & 0x7f) == 0x7f {
                    assert!(h_val.is_nan(), "expected f16 NaN for E4M3 0x{c:02x}, got 0x{h_bits:04x}");
                    assert!(b_val.is_nan(), "expected bf16 NaN for E4M3 0x{c:02x}, got 0x{b_bits:04x}");
                } else {
                    let want = e4m3_to_f32(c);
                    assert_eq!(h_val.to_bits(), want.to_bits(), "f16 mismatch for E4M3 0x{c:02x} in pair 0x{pair:04x}");
                    assert_eq!(b_val.to_bits(), want.to_bits(), "bf16 mismatch for E4M3 0x{c:02x} in pair 0x{pair:04x}");
                }
            }
        }
    }

    // Verify all 65,536 4-nibble E2M1 patterns unpack to exact `2 * e2m1` signed int8 bytes
    for nib4 in 0..=0xffffu32 {
        let mag = nib4 & 0x7777;
        let pos = prmt_b32(0x0302_0100, 0x0c08_0604, mag);
        let neg = prmt_b32(0xfdfe_ff00, 0xf4f8_fafc, mag);
        let sgn = nib4 & 0x8888;
        let ctl = sgn | ((sgn ^ 0x8888) >> 3);
        let msk = prmt_b32(0x0000_0080, 0, ctl);
        let packed_s8 = (pos & !msk) | (neg & msk);
        for i in 0..4 {
            let nib = ((nib4 >> (4 * i)) & 0xf) as u8;
            let got_s8 = ((packed_s8 >> (8 * i)) & 0xff) as u8 as i8;
            let want = (e2m1_to_f32(nib) * 2.0) as i8;
            assert_eq!(got_s8, want, "E2M1 nibble 0x{nib:x} in 0x{nib4:04x}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cubins_load_all_ink2_kernels_on_device() -> Result<()> {
    use cuda::params::{Ink2MoeMxfp8Args, Ink2MoeNvfp4Args, Ink2MoePrepFusedArgs, Ink2RmsNormArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Graph, Kernels, LaunchConfig, Sm, Stream};
    use half::bf16;

    assert!(!cuda::CUBINS.is_empty(), "primary cubins must be embedded");
    if !cuda::runtime::has_cuda_gpu() {
        eprintln!("skipping CUDA device launch in kernels_smoke: no CUDA GPU");
        return Ok(());
    }

    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    println!("Testing on GPU {:?} ({:?})", dev.name()?, sm);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    for req in [
        "ink2_rms_norm_bf16",
        "ink2_moe_prep_fused",
        "ink2_nvfp4_w13_swiglu",
        "ink2_nvfp4_w2",
        "ink2_mxfp8_w13_swiglu",
        "ink2_mxfp8_w2",
        "ink2_gqa_prefill_tc",
        "ink2_gqa_decode_g3_splitk",
        "ink2_sconv_2d_fwd",
        "ink2_df2_pack_taps",
        "ink2_mtp_mix_rmsnorm",
    ] {
        assert!(kernels.has(req), "missing kernel {req}");
    }

    // 1. RMSNorm + CUDA Graph capture/replay parity check
    let dim = 256usize;
    let x_host: Vec<u16> = (0..dim).map(|i| bf16::from_f32((i as f32 + 1.0) * 0.01).to_bits()).collect();
    let w_host: Vec<u16> = vec![bf16::from_f32(1.5).to_bits(); dim];
    let d_x = DeviceBuffer::alloc(&ctx, dim * 2)?;
    let d_w = DeviceBuffer::alloc(&ctx, dim * 2)?;
    let d_out = DeviceBuffer::alloc(&ctx, dim * 2)?;
    d_x.write(0, bytemuck::cast_slice(&x_host))?;
    d_w.write(0, bytemuck::cast_slice(&w_host))?;

    let mut args = Ink2RmsNormArgs {
        x: d_x.ptr(),
        weight: d_w.ptr(),
        out: d_out.ptr(),
        rows: 1,
        dim: dim as i32,
        eps: 1e-6,
        input_is_f32: 0,
    };
    let lcfg = LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream);
    let cap = Graph::begin_capture_relaxed(&stream)?;
    unsafe { kernels.launch("ink2_rms_norm_bf16", &lcfg, &mut args)? };
    let graph = cap.end()?;
    let exec = graph.instantiate(0)?;
    exec.upload(&stream)?;
    exec.launch(&stream)?;
    stream.synchronize()?;

    let mut out_raw = vec![0u16; dim];
    d_out.read(0, bytemuck::cast_slice_mut(&mut out_raw))?;
    let ss: f32 = x_host.iter().map(|&b| { let v = bf16::from_bits(b).to_f32(); v * v }).sum();
    let rstd = (ss / dim as f32 + 1e-6).sqrt().recip();
    for i in 0..dim {
        let got = bf16::from_bits(out_raw[i]).to_f32();
        let want = bf16::from_f32(bf16::from_bits(x_host[i]).to_f32() * rstd * 1.5).to_f32();
        assert!((got - want).abs() <= 1e-2, "idx {i}: got {got} want {want}");
    }

    // 2. Smoke-launch fused router + NVFP4 w13_swiglu + MXFP8 w13_swiglu on toy checkpoint tensors!
    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, false)?;
    let st = cuda::safetensors::Safetensors::open_dir(dir.path())?;
    let h = cfg.text.hidden_size;
    let inter = cfg.text.intermediate_size;
    let n_exp = cfg.text.n_routed_experts;
    let top_k = cfg.text.num_experts_per_tok;

    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&ctx, bytes.len())?;
        b.write(0, bytes)?;
        Ok(b)
    };
    let d_gw = upload(st.get("model.llm.layers.0.mlp.gate.weight", cuda::safetensors::Dtype::Bf16, &[n_exp, h])?)?;
    let d_gb = upload(st.get("model.llm.layers.0.mlp.gate.bias", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_w13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 2])?)?;
    let d_s13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h / 16])?)?;
    let d_a13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_amax", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_d13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", cuda::safetensors::Dtype::F32, &[1])?)?;

    let d_logits = DeviceBuffer::alloc(&ctx, n_exp * 4)?;
    let d_ids = DeviceBuffer::alloc(&ctx, top_k * 4)?;
    let d_wts = DeviceBuffer::alloc(&ctx, top_k * 4)?;
    let d_dst2src = DeviceBuffer::alloc(&ctx, top_k * 4)?;
    let d_eoff = DeviceBuffer::alloc(&ctx, (n_exp + 4) * 4)?;
    d_eoff.zero()?;
    let d_xq = DeviceBuffer::alloc(&ctx, h)?;
    let d_xs = DeviceBuffer::alloc(&ctx, h / 16)?;
    let d_xa = DeviceBuffer::alloc(&ctx, 4)?;
    let d_mid_bf = DeviceBuffer::alloc(&ctx, top_k * inter * 2)?;

    let mut prep_nv = Ink2MoePrepFusedArgs {
        x: d_out.ptr(),
        gate_w: d_gw.ptr(),
        bias: d_gb.ptr(),
        logits_scratch: d_logits.ptr(),
        out_ids: d_ids.ptr(),
        out_weights: d_wts.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        x_q: d_xq.ptr(),
        x_scale: d_xs.ptr(),
        x_amax: d_xa.ptr(),
        tokens: 1,
        hidden: h as i32,
        n_experts: n_exp as i32,
        top_k: top_k as i32,
        route_scale: cfg.text.route_scale,
        is_mxfp8: 0,
    };
    let route_ctas = n_exp.div_ceil(8) as u32;
    unsafe { kernels.launch("ink2_moe_prep_fused", &LaunchConfig::new([1 + route_ctas, 1, 1], [256, 1, 1], &stream), &mut prep_nv)? };

    let mut nv_args = Ink2MoeNvfp4Args {
        x: d_out.ptr(),
        ids: d_ids.ptr(),
        weights: d_wts.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        w13: d_w13_nv.ptr(),
        w13_scale: d_s13_nv.ptr(),
        w13_amax: d_a13_nv.ptr(),
        w13_denom: d_d13_nv.ptr(),
        x_q: d_xq.ptr(),
        x_scale: d_xs.ptr(),
        x_amax: d_xa.ptr(),
        mid_bf16: d_mid_bf.ptr(),
        tokens: 1,
        hidden: h as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: n_exp as i32,
        gate_cap: cfg.text.mlp_gate_softcap,
        up_cap: cfg.text.mlp_up_softcap,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "ink2_nvfp4_w13_swiglu",
            &LaunchConfig::new([(inter / 64) as u32, ((top_k + 7) / 8 + n_exp) as u32, 1], [128, 1, 1], &stream),
            &mut nv_args,
        )?;
    }
    stream.synchronize()?;
    let mut mid_nv = vec![0u16; top_k * inter];
    d_mid_bf.read(0, bytemuck::cast_slice_mut(&mut mid_nv))?;
    assert!(mid_nv.iter().any(|&v| bf16::from_bits(v).to_f32().abs() > 1e-5), "NVFP4 w13 output all zero");
    assert!(mid_nv.iter().all(|&v| bf16::from_bits(v).to_f32().is_finite()), "NVFP4 w13 NaN/Inf");

    // MXFP8 layer 4 smoke check
    let d_w13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h])?)?;
    let d_s13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 32])?)?;
    d_eoff.zero()?;
    let mut prep_mx = Ink2MoePrepFusedArgs { is_mxfp8: 1, ..prep_nv };
    unsafe { kernels.launch("ink2_moe_prep_fused", &LaunchConfig::new([1 + route_ctas, 1, 1], [256, 1, 1], &stream), &mut prep_mx)? };
    d_mid_bf.zero()?;
    let mut mx_args = Ink2MoeMxfp8Args {
        x: d_out.ptr(),
        ids: d_ids.ptr(),
        weights: d_wts.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        w13: d_w13_mx.ptr(),
        w13_scale: d_s13_mx.ptr(),
        x_q: d_xq.ptr(),
        x_scale: d_xs.ptr(),
        mid_bf16: d_mid_bf.ptr(),
        tokens: 1,
        hidden: h as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: n_exp as i32,
        gate_cap: cfg.text.mlp_gate_softcap,
        up_cap: cfg.text.mlp_up_softcap,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "ink2_mxfp8_w13_swiglu",
            &LaunchConfig::new([(inter / 64) as u32, ((top_k + 7) / 8 + n_exp) as u32, 1], [128, 1, 1], &stream),
            &mut mx_args,
        )?;
    }
    stream.synchronize()?;
    let mut mid_mx = vec![0u16; top_k * inter];
    d_mid_bf.read(0, bytemuck::cast_slice_mut(&mut mid_mx))?;
    assert!(mid_mx.iter().any(|&v| bf16::from_bits(v).to_f32().abs() > 1e-5), "MXFP8 w13 output all zero");
    assert!(mid_mx.iter().all(|&v| bf16::from_bits(v).to_f32().is_finite()), "MXFP8 w13 NaN/Inf");

    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn inkling_clips_scaled_queries_and_relative_vectors() -> Result<()> {
    use cuda::params::{Ink2AttnPrepArgs, Ink2QkClipArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
    use half::bf16;

    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let upload = |v: &[f32]| -> Result<DeviceBuffer> {
        let buf = DeviceBuffer::alloc(&ctx, v.len() * 2)?;
        let bits: Vec<_> = v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
        buf.write(0, bytemuck::cast_slice(&bits))?;
        Ok(buf)
    };
    let vectors = |dim: usize| {
        let mut x = vec![0.; 2 * dim];
        let mut scale = vec![1.; 2 * dim];
        x[0] = 1.5;
        x[dim - 1] = 2.;
        x[dim] = 6.;
        x[2 * dim - 1] = 8.;
        scale[0] = -4.;
        scale[dim - 1] = 4.;
        scale[dim] = 0.5;
        scale[2 * dim - 1] = 0.25;
        (x, scale)
    };
    let hd = 128;
    let (q, qs) = vectors(hd);
    let q_scale = upload(&qs)?;
    for dr in [16, 64] {
        let (r, rs) = vectors(dr);
        let r_scale = upload(&rs)?;
        let mut row = [q.as_slice(), &r].concat();
        row.resize(2 * q.len() + r.len() + 2, 0.);
        let packed = upload(&row.repeat(2))?;
        let gate = DeviceBuffer::alloc(&ctx, q.len() * 4)?;
        let sink = DeviceBuffer::alloc(&ctx, 2 * 2 * 2)?;
        let qo = DeviceBuffer::alloc(&ctx, q.len() * 4)?;
        let ro = DeviceBuffer::alloc(&ctx, r.len() * 4)?;
        let mut prep = Ink2AttnPrepArgs {
            qpack: packed.ptr(),
            q_scale: q_scale.ptr(),
            rel_scale: r_scale.ptr(),
            q_clipped: qo.ptr(),
            r_clipped: ro.ptr(),
            gate_out: gate.ptr(),
            sink_out: sink.ptr(),
            tokens: 2,
            n_heads: 2,
            head_dim: hd as i32,
            d_rel: dr as i32,
            log_floor: 1,
            log_alpha: 1.,
            qk_clip: 5.,
            rel_clip: 5.,
            clip_eps: 1e-6,
            ..Default::default()
        };
        let cfg = LaunchConfig::new([2, 2, 1], [128, 1, 1], &stream);
        unsafe { kernels.launch("ink2_attn_prep_fused", &cfg, &mut prep)? };
        stream.synchronize()?;
        for (x, scale, sc, out, dim) in [(&q, &qs, &q_scale, &qo, hd), (&r, &rs, &r_scale, &ro, dr)] {
            let check = |name: &str| -> Result<()> {
                let mut actual = vec![0u16; 2 * x.len()];
                out.read(0, bytemuck::cast_slice_mut(&mut actual))?;
                for (t, tau) in [1., 1. + 2.0f32.ln()].into_iter().enumerate() {
                    for h in 0..2 {
                        let range = h * dim..(h + 1) * dim;
                        let want = model::inkling::l2_clip(&x[range.clone()], Some(&scale[range]), 5.);
                        for (j, y) in want.into_iter().enumerate() {
                            let got = bf16::from_bits(actual[(2 * t + h) * dim + j]).to_f32();
                            assert_eq!(got, bf16::from_f32(y * tau).to_f32(), "{name} dim={dim} t={t} head={h} j={j}");
                        }
                    }
                }
                Ok(())
            };
            check("fused")?;
            let raw = upload(&x.repeat(2))?;
            let mut args = Ink2QkClipArgs {
                x: raw.ptr(), scale: sc.ptr(), out: out.ptr(),
                tokens: 2, n_heads: 2, dim: dim as i32,
                log_floor: 1, log_alpha: 1., threshold: 5., eps: 1e-6,
                ..Default::default()
            };
            let cfg = LaunchConfig::new([4, 1, 1], [128, 1, 1], &stream);
            unsafe { kernels.launch("ink2_qk_l2_clip", &cfg, &mut args)? };
            stream.synchronize()?;
            check("standalone")?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn w8a16_gemv_m16_and_fp8_tc_128x128_match_cpu_reference() -> Result<()> {
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, Sm, Stream};
    use cuda::weights::LinearWeight;
    use half::bf16;

    let mut all_names = std::collections::HashSet::new();
    for &(_, bytes) in cuda::CUBINS {
        all_names.extend(cuda::runtime::cubin_kernel_names(bytes)?);
    }
    for req in [
        "ink2_w8a16_gemv_m1",
        "ink2_w8a16_gemm_m16",
        "ink2_qmma_warp_ring_m8",
        "ink2_mxfp8_gemv_m1",
        "ink2_fp8_tc_gemm_128x128",
        "ink2_gqa_prefill_fp8_tc",
    ] {
        assert!(all_names.contains(req), "{} cubins missing {req}", cuda::BUILD_SM);
    }
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }

    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    };

    for &(m, n, k) in &[
        (1usize, 150usize, 256usize),
        (1, 24, 64),
        (7, 150, 192),
        (8, 150, 256),
        (8, 150, 512),  // exercises split_k = 4 + ink2_w8a16_splitk_reduce!
        (8, 3100, 512), // exercises split_k = 2 + ink2_w8a16_splitk_reduce!
        (8, 4120, 192),
        (69, 150, 192),
        (69, 150, 384),
    ] {
        let x_f32: Vec<f32> = (0..m * k).map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.03).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| (((i * 19 + 3) % 89) as f32 - 44.0) * 0.025).collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let mut cpu_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += bf16::from_bits(x_bf16[r * k + kk]).to_f32() * bf16::from_bits(w_bf16[c * k + kk]).to_f32();
                }
                cpu_ref[r * n + c] = acc;
            }
        }

        let d_x = DeviceBuffer::alloc(&ctx, (m * k * 2).max(16))?;
        d_x.write(0, bytemuck::cast_slice(&x_bf16))?;
        let d_w_bf16 = DeviceBuffer::alloc(&ctx, (n * k * 2).max(16))?;
        d_w_bf16.write(0, bytemuck::cast_slice(&w_bf16))?;
        let lw_fp8 = LinearWeight::quantize_from_bf16(&ctx, &stream, &kernels, d_w_bf16, n, k)?;

        let d_xq = DeviceBuffer::alloc(&ctx, (m * k).max(4 * 16 * 4608 * 4 + 4096).max(64))?;
        d_xq.zero()?;
        let d_xs = DeviceBuffer::alloc(&ctx, (m * (k / 16).max(4)).max(64))?;

        // mode 0: BF16 output
        let d_out_bf = DeviceBuffer::alloc(&ctx, (m * n * 2).max(16))?;
        lw_fp8.as_ref().gemm_bf16_ex(
            &kernels,
            &stream,
            d_x.ptr(),
            d_out_bf.ptr(),
            m,
            n,
            k,
            Some((d_xq.ptr(), d_xs.ptr())),
        )?;
        stream.synchronize()?;
        let mut got_bf_raw = vec![0u16; m * n];
        d_out_bf.read(0, bytemuck::cast_slice_mut(&mut got_bf_raw))?;
        let got_bf: Vec<f32> = got_bf_raw.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let cos0 = cos_sim(&got_bf, &cpu_ref);
        assert!(cos0 > 0.998, "mode=0 ({m},{n},{k}) cos={cos0}");

        // mode 1: F32 output
        let d_out_f32 = DeviceBuffer::alloc(&ctx, (m * n * 4).max(16))?;
        lw_fp8.as_ref().gemm_f32_ex(
            &kernels,
            &stream,
            d_x.ptr(),
            d_out_f32.ptr(),
            m,
            n,
            k,
            Some((d_xq.ptr(), d_xs.ptr())),
        )?;
        stream.synchronize()?;
        let mut got_f32 = vec![0.0f32; m * n];
        d_out_f32.read(0, bytemuck::cast_slice_mut(&mut got_f32))?;
        let cos1 = cos_sim(&got_f32, &cpu_ref);
        assert!(cos1 > 0.998, "mode=1 ({m},{n},{k}) cos={cos1}");

        // Also test MXFP8 weight quantization + warp-ring / 128x128 TC GEMM when k % 32 == 0!
        if k.is_multiple_of(32) {
            let d_w_mx_src = DeviceBuffer::alloc(&ctx, (n * k * 2).max(16))?;
            d_w_mx_src.write(0, bytemuck::cast_slice(&w_bf16))?;
            let lw_mx = LinearWeight::quantize_mxfp8_from_bf16(&ctx, &stream, &kernels, d_w_mx_src, n, k)?;
            d_out_bf.zero()?;
            lw_mx.as_ref().gemm_bf16_ex(
                &kernels,
                &stream,
                d_x.ptr(),
                d_out_bf.ptr(),
                m,
                n,
                k,
                Some((d_xq.ptr(), d_xs.ptr())),
            )?;
            stream.synchronize()?;
            d_out_bf.read(0, bytemuck::cast_slice_mut(&mut got_bf_raw))?;
            let got_mx: Vec<f32> = got_bf_raw.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let cos_mx = cos_sim(&got_mx, &cpu_ref);
            assert!(cos_mx > 0.998, "MXFP8 mode=0 ({m},{n},{k}) cos={cos_mx}");
        }

        // mode 2: softcap + unpadded_n tail -INFINITY
        if n >= 150 {
            let unpad = 140usize;
            let softcap = 30.0f32;
            d_out_f32.zero()?;
            let fused = lw_fp8.as_ref().gemm_softcap_f32_ex(
                &kernels,
                &stream,
                d_x.ptr(),
                d_out_f32.ptr(),
                m,
                n,
                k,
                softcap,
                unpad,
                Some((d_xq.ptr(), d_xs.ptr())),
            )?;
            assert!(fused);
            stream.synchronize()?;
            d_out_f32.read(0, bytemuck::cast_slice_mut(&mut got_f32))?;
            for r in 0..m {
                for c in unpad..n {
                    assert_eq!(got_f32[r * n + c], f32::NEG_INFINITY, "row {r} col {c} must be -INF");
                }
            }
            let want_sc: Vec<f32> = (0..m)
                .flat_map(|r| (0..unpad).map({
                    let cref = &cpu_ref;
                    move |c| softcap * (cref[r * n + c] / softcap).tanh()
                }))
                .collect();
            let got_sc: Vec<f32> = (0..m).flat_map(|r| got_f32[r * n..r * n + unpad].iter().copied()).collect();
            let cos2 = cos_sim(&got_sc, &want_sc);
            assert!(cos2 > 0.998, "mode=2 ({m},{n},{k}) cos={cos2}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn moe_64tok_staged_prefill_matches_decode_path() -> Result<()> {
    use cuda::params::{Ink2MoeBuildOffsetsArgs, Ink2MoeMxfp8Args, Ink2MoeNvfp4Args, Ink2RouteArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
    use half::bf16;

    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, false)?;
    let st = cuda::safetensors::Safetensors::open_dir(dir.path())?;
    let h = cfg.text.hidden_size;
    let inter = cfg.text.intermediate_size;
    let n_exp = cfg.text.n_routed_experts;
    let top_k = cfg.text.num_experts_per_tok;
    let tokens = 220usize; // ~55..75 tokens/expert across 8 experts -> crosses 64-tok chunk boundary!
    let pairs = tokens * top_k;

    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&ctx, bytes.len().max(16))?;
        b.write(0, bytes)?;
        Ok(b)
    };

    let x_host: Vec<u16> = (0..tokens * h)
        .map(|i| bf16::from_f32((((i * 23 + 5) % 101) as f32 - 50.0) * 0.02).to_bits())
        .collect();
    let rlog_host: Vec<f32> = (0..tokens * n_exp)
        .map(|i| {
            // Bias first 150 tokens toward expert 0 & 1 so expert 0 exceeds 80 routed tokens (> 64)!
            let r = i / n_exp;
            let e = i % n_exp;
            if r < 90 && e < 2 { 4.0 } else { (((i * 7 + 1) % 31) as f32 - 15.0) * 0.1 }
        })
        .collect();

    let d_x = upload(bytemuck::cast_slice(&x_host))?;
    let d_rlog = upload(bytemuck::cast_slice(&rlog_host))?;
    let d_ids = DeviceBuffer::alloc(&ctx, pairs * 4)?;
    let d_wts = DeviceBuffer::alloc(&ctx, pairs * 4)?;
    let d_dst2src = DeviceBuffer::alloc(&ctx, pairs * 4)?;
    let d_eoff = DeviceBuffer::alloc(&ctx, (n_exp + 4) * 4)?;

    let mut rtr = Ink2RouteArgs {
        logits: d_rlog.ptr(),
        bias: 0,
        out_ids: d_ids.ptr(),
        out_weights: d_wts.ptr(),
        tokens: tokens as i32,
        n_experts: n_exp as i32,
        top_k: top_k as i32,
        logits_is_bf16: 0,
        route_scale: cfg.text.route_scale,
        _pad: 0,
    };
    unsafe { kernels.launch("ink2_route_topk8", &LaunchConfig::new([tokens as u32, 1, 1], [64, 1, 1], &stream), &mut rtr)? };
    let mut bo = Ink2MoeBuildOffsetsArgs {
        ids: d_ids.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        total_pairs: pairs as i32,
        n_experts: n_exp as i32,
    };
    unsafe { kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &stream), &mut bo)? };

    let d_xq = DeviceBuffer::alloc(&ctx, tokens * h)?;
    let d_xs = DeviceBuffer::alloc(&ctx, tokens * (h / 16))?;
    let d_xa = DeviceBuffer::alloc(&ctx, tokens * 4)?;
    let d_mbf = DeviceBuffer::alloc(&ctx, pairs * inter * 2)?;
    let d_mq = DeviceBuffer::alloc(&ctx, pairs * inter)?;
    let d_ms = DeviceBuffer::alloc(&ctx, pairs * (inter / 16))?;
    let d_ma = DeviceBuffer::alloc(&ctx, pairs * 4)?;
    let d_part_batched = DeviceBuffer::alloc(&ctx, pairs * h * 4)?;
    let d_out_batched = DeviceBuffer::alloc(&ctx, tokens * h * 2)?;
    let d_out_single = DeviceBuffer::alloc(&ctx, tokens * h * 2)?;

    // 1. NVFP4 (layer 0): compare tokens=220 (64-tok smem prefill path) vs 220 x tokens=1 (decode path)
    let d_w13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 2])?)?;
    let d_s13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h / 16])?)?;
    let d_a13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_amax", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_d13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", cuda::safetensors::Dtype::F32, &[1])?)?;
    let d_w2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight", cuda::safetensors::Dtype::U8, &[n_exp, h, inter / 2])?)?;
    let d_s2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_scale", cuda::safetensors::Dtype::F8E4M3, &[n_exp, h, inter / 16])?)?;
    let d_a2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_amax", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_d2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", cuda::safetensors::Dtype::F32, &[1])?)?;

    let m13_blocks = ((2 * inter) as u32).div_ceil(64);
    let m2_blocks = (h as u32).div_ceil(64);
    let mut nv = Ink2MoeNvfp4Args {
        x: d_x.ptr(),
        ids: d_ids.ptr(),
        weights: d_wts.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        w13: d_w13_nv.ptr(),
        w13_scale: d_s13_nv.ptr(),
        w13_amax: d_a13_nv.ptr(),
        w13_denom: d_d13_nv.ptr(),
        w2: d_w2_nv.ptr(),
        w2_scale: d_s2_nv.ptr(),
        w2_amax: d_a2_nv.ptr(),
        w2_denom: d_d2_nv.ptr(),
        x_q: d_xq.ptr(),
        x_scale: d_xs.ptr(),
        x_amax: d_xa.ptr(),
        mid_bf16: d_mbf.ptr(),
        mid_q: d_mq.ptr(),
        mid_scale: d_ms.ptr(),
        mid_amax: d_ma.ptr(),
        partials: d_part_batched.ptr(),
        out: d_out_batched.ptr(),
        tokens: tokens as i32,
        hidden: h as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: n_exp as i32,
        gate_cap: cfg.text.mlp_gate_softcap,
        up_cap: cfg.text.mlp_up_softcap,
        _pad: 0,
    };
    unsafe {
        kernels.launch("ink2_nvfp4_quant_x", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
        kernels.launch("ink2_nvfp4_w13_swiglu", &LaunchConfig::new([4, m13_blocks, 1], [128, 1, 1], &stream), &mut nv)?;
        kernels.launch("ink2_nvfp4_quant_mid", &LaunchConfig::new([pairs as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
        kernels.launch("ink2_nvfp4_w2", &LaunchConfig::new([4, m2_blocks, 1], [128, 1, 1], &stream), &mut nv)?;
        kernels.launch("ink2_moe_combine_partials", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
    }

    // Compare against 22 chunks of 10 tokens (tokens=10 <= 16 -> uses small-batch n_sb<=1 reference path!)
    for c0 in (0..tokens).step_by(10) {
        let sub_t = 10usize;
        let sub_p = sub_t * top_k;
        let mut bo_sub = Ink2MoeBuildOffsetsArgs {
            ids: d_ids.ptr() + (c0 * top_k * 4) as u64,
            dst2src: d_dst2src.ptr(),
            expert_offsets: d_eoff.ptr(),
            total_pairs: sub_p as i32,
            n_experts: n_exp as i32,
        };
        unsafe { kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &stream), &mut bo_sub)? };
        let mut nv_s = Ink2MoeNvfp4Args {
            x: d_x.ptr() + (c0 * h * 2) as u64,
            ids: d_ids.ptr() + (c0 * top_k * 4) as u64,
            weights: d_wts.ptr() + (c0 * top_k * 4) as u64,
            out: d_out_single.ptr() + (c0 * h * 2) as u64,
            tokens: sub_t as i32,
            ..nv
        };
        unsafe {
            kernels.launch("ink2_nvfp4_quant_x", &LaunchConfig::new([sub_t as u32, 1, 1], [256, 1, 1], &stream), &mut nv_s)?;
            kernels.launch("ink2_nvfp4_w13_swiglu", &LaunchConfig::new([64, m13_blocks, 1], [128, 1, 1], &stream), &mut nv_s)?;
            kernels.launch("ink2_nvfp4_quant_mid", &LaunchConfig::new([sub_p as u32, 1, 1], [256, 1, 1], &stream), &mut nv_s)?;
            kernels.launch("ink2_nvfp4_w2", &LaunchConfig::new([64, m2_blocks, 1], [128, 1, 1], &stream), &mut nv_s)?;
            kernels.launch("ink2_moe_combine_partials", &LaunchConfig::new([sub_t as u32, 1, 1], [256, 1, 1], &stream), &mut nv_s)?;
        }
    }
    stream.synchronize()?;
    let mut got_nv = vec![0u16; tokens * h];
    let mut ref_nv = vec![0u16; tokens * h];
    d_out_batched.read(0, bytemuck::cast_slice_mut(&mut got_nv))?;
    d_out_single.read(0, bytemuck::cast_slice_mut(&mut ref_nv))?;
    assert_eq!(got_nv, ref_nv, "NVFP4 64-tok staged prefill must be bit-identical to small-batch path");

    // 2. MXFP8 (layer 4): compare tokens=220 vs 22 x tokens=10
    unsafe { kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &stream), &mut bo)? };
    let d_w13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h])?)?;
    let d_s13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 32])?)?;
    let d_w2_mx = upload(st.get("model.llm.layers.4.mlp.experts.w2_weight", cuda::safetensors::Dtype::F8E4M3, &[n_exp, h, inter])?)?;
    let d_s2_mx = upload(st.get("model.llm.layers.4.mlp.experts.w2_weight_scale", cuda::safetensors::Dtype::U8, &[n_exp, h, inter / 32])?)?;
    let mut mx = Ink2MoeMxfp8Args {
        x: d_x.ptr(),
        ids: d_ids.ptr(),
        weights: d_wts.ptr(),
        dst2src: d_dst2src.ptr(),
        expert_offsets: d_eoff.ptr(),
        w13: d_w13_mx.ptr(),
        w13_scale: d_s13_mx.ptr(),
        w2: d_w2_mx.ptr(),
        w2_scale: d_s2_mx.ptr(),
        x_q: d_xq.ptr(),
        x_scale: d_xs.ptr(),
        mid_bf16: d_mbf.ptr(),
        mid_q: d_mq.ptr(),
        mid_scale: d_ms.ptr(),
        partials: d_part_batched.ptr(),
        out: d_out_batched.ptr(),
        tokens: tokens as i32,
        hidden: h as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: n_exp as i32,
        gate_cap: cfg.text.mlp_gate_softcap,
        up_cap: cfg.text.mlp_up_softcap,
        _pad: 0,
    };
    unsafe {
        kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([tokens as u32, 1, 1], [128, 1, 1], &stream), &mut mx)?;
        kernels.launch("ink2_mxfp8_w13_swiglu", &LaunchConfig::new([4, m13_blocks, 1], [128, 1, 1], &stream), &mut mx)?;
        kernels.launch("ink2_mxfp8_quant_mid", &LaunchConfig::new([pairs as u32, 1, 1], [128, 1, 1], &stream), &mut mx)?;
        kernels.launch("ink2_mxfp8_w2", &LaunchConfig::new([4, m2_blocks, 1], [128, 1, 1], &stream), &mut mx)?;
        kernels.launch("ink2_mxfp8_combine_partials", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut mx)?;
    }
    for c0 in (0..tokens).step_by(10) {
        let sub_t = 10usize;
        let sub_p = sub_t * top_k;
        let mut bo_sub = Ink2MoeBuildOffsetsArgs {
            ids: d_ids.ptr() + (c0 * top_k * 4) as u64,
            dst2src: d_dst2src.ptr(),
            expert_offsets: d_eoff.ptr(),
            total_pairs: sub_p as i32,
            n_experts: n_exp as i32,
        };
        unsafe { kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &stream), &mut bo_sub)? };
        let mut mx_s = Ink2MoeMxfp8Args {
            x: d_x.ptr() + (c0 * h * 2) as u64,
            ids: d_ids.ptr() + (c0 * top_k * 4) as u64,
            weights: d_wts.ptr() + (c0 * top_k * 4) as u64,
            out: d_out_single.ptr() + (c0 * h * 2) as u64,
            tokens: sub_t as i32,
            ..mx
        };
        unsafe {
            kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([sub_t as u32, 1, 1], [128, 1, 1], &stream), &mut mx_s)?;
            kernels.launch("ink2_mxfp8_w13_swiglu", &LaunchConfig::new([64, m13_blocks, 1], [128, 1, 1], &stream), &mut mx_s)?;
            kernels.launch("ink2_mxfp8_quant_mid", &LaunchConfig::new([sub_p as u32, 1, 1], [128, 1, 1], &stream), &mut mx_s)?;
            kernels.launch("ink2_mxfp8_w2", &LaunchConfig::new([64, m2_blocks, 1], [128, 1, 1], &stream), &mut mx_s)?;
            kernels.launch("ink2_mxfp8_combine_partials", &LaunchConfig::new([sub_t as u32, 1, 1], [256, 1, 1], &stream), &mut mx_s)?;
        }
    }
    stream.synchronize()?;
    let mut got_mx = vec![0u16; tokens * h];
    let mut ref_mx = vec![0u16; tokens * h];
    d_out_batched.read(0, bytemuck::cast_slice_mut(&mut got_mx))?;
    d_out_single.read(0, bytemuck::cast_slice_mut(&mut ref_mx))?;
    assert_eq!(got_mx, ref_mx, "MXFP8 64-tok staged prefill must be bit-identical to small-batch path");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn moe_repacked_mma_layout_is_bit_exact_for_decode_and_prefill() -> Result<()> {
    use cuda::params::{Ink2MoeBuildOffsetsArgs, Ink2MoeMxfp8Args, Ink2MoeNvfp4Args, Ink2MoeRepackArgs, Ink2RouteArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
    use half::bf16;

    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let dir = tempfile::tempdir()?;
    let cfg = cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, false)?;
    let st = cuda::safetensors::Safetensors::open_dir(dir.path())?;
    let h = cfg.text.hidden_size;
    let inter = cfg.text.intermediate_size;
    let n_exp = cfg.text.n_routed_experts;
    let top_k = cfg.text.num_experts_per_tok;

    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&ctx, bytes.len().max(16))?;
        b.write(0, bytes)?;
        Ok(b)
    };
    let repack = |kname: &str, src: &DeviceBuffer, rows: usize, row_bytes: usize, div: usize| -> Result<DeviceBuffer> {
        let dst = DeviceBuffer::alloc(&ctx, (n_exp * rows * row_bytes).max(16))?;
        let mut rp = Ink2MoeRepackArgs {
            src: src.ptr(),
            dst: dst.ptr(),
            n_experts: n_exp as i32,
            rows: rows as i32,
            row_bytes: row_bytes as i32,
            _pad: 0,
        };
        let grid = [((rows / 16) * (row_bytes / div)) as u32, n_exp as u32, 1];
        unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [32, 1, 1], &stream), &mut rp)? };
        Ok(dst)
    };

    // NVFP4 raw + repacked
    let d_w13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 2])?)?;
    let d_s13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h / 16])?)?;
    let d_a13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_amax", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_d13_nv = upload(st.get("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", cuda::safetensors::Dtype::F32, &[1])?)?;
    let d_w2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight", cuda::safetensors::Dtype::U8, &[n_exp, h, inter / 2])?)?;
    let d_s2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_scale", cuda::safetensors::Dtype::F8E4M3, &[n_exp, h, inter / 16])?)?;
    let d_a2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_amax", cuda::safetensors::Dtype::F32, &[n_exp])?)?;
    let d_d2_nv = upload(st.get("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", cuda::safetensors::Dtype::F32, &[1])?)?;

    let d_w13_nv_r = repack("ink2_repack_moe_codes_mma", &d_w13_nv, 2 * inter, h / 2, 32)?;
    let d_s13_nv_r = repack("ink2_repack_nvfp4_scales_mma", &d_s13_nv, 2 * inter, h / 16, 4)?;
    let d_w2_nv_r = repack("ink2_repack_moe_codes_mma", &d_w2_nv, h, inter / 2, 32)?;
    let d_s2_nv_r = repack("ink2_repack_nvfp4_scales_mma", &d_s2_nv, h, inter / 16, 4)?;

    // MXFP8 raw + repacked
    let d_w13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight", cuda::safetensors::Dtype::F8E4M3, &[n_exp, 2 * inter, h])?)?;
    let d_s13_mx = upload(st.get("model.llm.layers.4.mlp.experts.w13_weight_scale", cuda::safetensors::Dtype::U8, &[n_exp, 2 * inter, h / 32])?)?;
    let d_w2_mx = upload(st.get("model.llm.layers.4.mlp.experts.w2_weight", cuda::safetensors::Dtype::F8E4M3, &[n_exp, h, inter])?)?;
    let d_s2_mx = upload(st.get("model.llm.layers.4.mlp.experts.w2_weight_scale", cuda::safetensors::Dtype::U8, &[n_exp, h, inter / 32])?)?;

    let d_w13_mx_r = repack("ink2_repack_moe_codes_mma", &d_w13_mx, 2 * inter, h, 32)?;
    let d_s13_mx_r = repack("ink2_repack_mxfp8_scales_mma", &d_s13_mx, 2 * inter, h / 32, 2)?;
    let d_w2_mx_r = repack("ink2_repack_moe_codes_mma", &d_w2_mx, h, inter, 32)?;
    let d_s2_mx_r = repack("ink2_repack_mxfp8_scales_mma", &d_s2_mx, h, inter / 32, 2)?;

    let max_toks = 220usize;
    let max_pairs = max_toks * top_k;
    let x_host: Vec<u16> = (0..max_toks * h).map(|i| bf16::from_f32((((i * 29 + 3) % 97) as f32 - 48.0) * 0.02).to_bits()).collect();
    let rlog_host: Vec<f32> = (0..max_toks * n_exp).map(|i| if (i / n_exp) < 90 && (i % n_exp) < 2 { 4.0 } else { ((i % 23) as f32 - 11.0) * 0.1 }).collect();
    let d_x = upload(bytemuck::cast_slice(&x_host))?;
    let d_rlog = upload(bytemuck::cast_slice(&rlog_host))?;
    let d_ids = DeviceBuffer::alloc(&ctx, max_pairs * 4)?;
    let d_wts = DeviceBuffer::alloc(&ctx, max_pairs * 4)?;
    let d_dst2src = DeviceBuffer::alloc(&ctx, max_pairs * 4)?;
    let d_eoff = DeviceBuffer::alloc(&ctx, (n_exp + 4) * 4)?;
    let d_xq = DeviceBuffer::alloc(&ctx, max_toks * h)?;
    let d_xs = DeviceBuffer::alloc(&ctx, max_toks * (h / 16))?;
    let d_xa = DeviceBuffer::alloc(&ctx, max_toks * 4)?;
    let d_mbf = DeviceBuffer::alloc(&ctx, max_pairs * inter * 2)?;
    let d_mq = DeviceBuffer::alloc(&ctx, max_pairs * inter)?;
    let d_ms = DeviceBuffer::alloc(&ctx, max_pairs * (inter / 16))?;
    let d_ma = DeviceBuffer::alloc(&ctx, max_pairs * 4)?;
    let d_part = DeviceBuffer::alloc(&ctx, max_pairs * h * 4)?;
    let d_out_raw = DeviceBuffer::alloc(&ctx, max_toks * h * 2)?;
    let d_out_rep = DeviceBuffer::alloc(&ctx, max_toks * h * 2)?;

    let m13_blocks = ((2 * inter) as u32).div_ceil(64);
    let m2_blocks = (h as u32).div_ceil(64);

    for &tokens in &[1usize, 8, 220] {
        let pairs = tokens * top_k;
        let mut rtr = Ink2RouteArgs {
            logits: d_rlog.ptr(),
            bias: 0,
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            tokens: tokens as i32,
            n_experts: n_exp as i32,
            top_k: top_k as i32,
            logits_is_bf16: 0,
            route_scale: cfg.text.route_scale,
            _pad: 0,
        };
        unsafe { kernels.launch("ink2_route_topk8", &LaunchConfig::new([tokens as u32, 1, 1], [64, 1, 1], &stream), &mut rtr)? };
        let mut bo = Ink2MoeBuildOffsetsArgs {
            ids: d_ids.ptr(),
            dst2src: d_dst2src.ptr(),
            expert_offsets: d_eoff.ptr(),
            total_pairs: pairs as i32,
            n_experts: n_exp as i32,
        };
        unsafe { kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &stream), &mut bo)? };

        let gb = if tokens > 16 { 4u32 } else { 16u32 };
        // NVFP4 raw vs repacked
        for (rep, w13p, s13p, w2p, s2p, outp) in [
            (0i32, d_w13_nv.ptr(), d_s13_nv.ptr(), d_w2_nv.ptr(), d_s2_nv.ptr(), d_out_raw.ptr()),
            (1i32, d_w13_nv_r.ptr(), d_s13_nv_r.ptr(), d_w2_nv_r.ptr(), d_s2_nv_r.ptr(), d_out_rep.ptr()),
        ] {
            let mut nv = Ink2MoeNvfp4Args {
                x: d_x.ptr(),
                ids: d_ids.ptr(),
                weights: d_wts.ptr(),
                dst2src: d_dst2src.ptr(),
                expert_offsets: d_eoff.ptr(),
                w13: w13p,
                w13_scale: s13p,
                w13_amax: d_a13_nv.ptr(),
                w13_denom: d_d13_nv.ptr(),
                w2: w2p,
                w2_scale: s2p,
                w2_amax: d_a2_nv.ptr(),
                w2_denom: d_d2_nv.ptr(),
                x_q: d_xq.ptr(),
                x_scale: d_xs.ptr(),
                x_amax: d_xa.ptr(),
                mid_bf16: d_mbf.ptr(),
                mid_q: d_mq.ptr(),
                mid_scale: d_ms.ptr(),
                mid_amax: d_ma.ptr(),
                partials: d_part.ptr(),
                out: outp,
                tokens: tokens as i32,
                hidden: h as i32,
                inter: inter as i32,
                top_k: top_k as i32,
                n_experts: n_exp as i32,
                gate_cap: cfg.text.mlp_gate_softcap,
                up_cap: cfg.text.mlp_up_softcap,
                _pad: rep,
            };
            unsafe {
                kernels.launch("ink2_nvfp4_quant_x", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
                kernels.launch("ink2_nvfp4_w13_swiglu", &LaunchConfig::new([gb, m13_blocks, 1], [128, 1, 1], &stream), &mut nv)?;
                kernels.launch("ink2_nvfp4_quant_mid", &LaunchConfig::new([pairs as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
                kernels.launch("ink2_nvfp4_w2", &LaunchConfig::new([gb, m2_blocks, 1], [128, 1, 1], &stream), &mut nv)?;
                kernels.launch("ink2_moe_combine_partials", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut nv)?;
            }
        }
        stream.synchronize()?;
        let mut raw_v = vec![0u16; tokens * h];
        let mut rep_v = vec![0u16; tokens * h];
        d_out_raw.read(0, bytemuck::cast_slice_mut(&mut raw_v))?;
        d_out_rep.read(0, bytemuck::cast_slice_mut(&mut rep_v))?;
        assert_eq!(rep_v, raw_v, "NVFP4 repacked diverged at tokens={tokens}");

        // MXFP8 raw vs repacked
        for (rep, w13p, s13p, w2p, s2p, outp) in [
            (0i32, d_w13_mx.ptr(), d_s13_mx.ptr(), d_w2_mx.ptr(), d_s2_mx.ptr(), d_out_raw.ptr()),
            (1i32, d_w13_mx_r.ptr(), d_s13_mx_r.ptr(), d_w2_mx_r.ptr(), d_s2_mx_r.ptr(), d_out_rep.ptr()),
        ] {
            let mut mx = Ink2MoeMxfp8Args {
                x: d_x.ptr(),
                ids: d_ids.ptr(),
                weights: d_wts.ptr(),
                dst2src: d_dst2src.ptr(),
                expert_offsets: d_eoff.ptr(),
                w13: w13p,
                w13_scale: s13p,
                w2: w2p,
                w2_scale: s2p,
                x_q: d_xq.ptr(),
                x_scale: d_xs.ptr(),
                mid_bf16: d_mbf.ptr(),
                mid_q: d_mq.ptr(),
                mid_scale: d_ms.ptr(),
                partials: d_part.ptr(),
                out: outp,
                tokens: tokens as i32,
                hidden: h as i32,
                inter: inter as i32,
                top_k: top_k as i32,
                n_experts: n_exp as i32,
                gate_cap: cfg.text.mlp_gate_softcap,
                up_cap: cfg.text.mlp_up_softcap,
                _pad: rep,
            };
            unsafe {
                kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut mx)?;
                kernels.launch("ink2_mxfp8_w13_swiglu", &LaunchConfig::new([gb, m13_blocks, 1], [128, 1, 1], &stream), &mut mx)?;
                kernels.launch("ink2_mxfp8_quant_mid", &LaunchConfig::new([pairs as u32, 1, 1], [256, 1, 1], &stream), &mut mx)?;
                kernels.launch("ink2_mxfp8_w2", &LaunchConfig::new([gb, m2_blocks, 1], [128, 1, 1], &stream), &mut mx)?;
                kernels.launch("ink2_mxfp8_combine_partials", &LaunchConfig::new([tokens as u32, 1, 1], [256, 1, 1], &stream), &mut mx)?;
            }
        }
        stream.synchronize()?;
        d_out_raw.read(0, bytemuck::cast_slice_mut(&mut raw_v))?;
        d_out_rep.read(0, bytemuck::cast_slice_mut(&mut rep_v))?;
        assert_eq!(rep_v, raw_v, "MXFP8 repacked diverged at tokens={tokens}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn bf16_small_m_gemv_and_gemm_m16_match_cpu_and_pass_racecheck() -> Result<()> {
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, Sm, Stream};
    use cuda::weights::{launch_bf16_linear, launch_bf16_linear_f32, LinearWeight};
    use half::bf16;

    // Pure host unit checks for `pick_adaptive_verify_width` + `FP8_PREFILL_ATTN_KEY_THRESHOLD`:
    assert_eq!(cuda::runner::FP8_PREFILL_ATTN_KEY_THRESHOLD, 2_048);
    // Very low-confidence prose (`conf = 0.02`) -> picks `w = 1` (`bucket 0`, 8 routed experts!)
    assert_eq!(cuda::runner::pick_adaptive_verify_width(&[0.02; 7], 64, 1024), (0, 1));
    // Single-token remaining budget -> clamps cleanly to `(0, 1)`!
    assert_eq!(cuda::runner::pick_adaptive_verify_width(&[0.95; 7], 1, 1024), (0, 1));
    // Moderate 1-3 token confidence (`[0.65, 0.50, 0.35, 0.05, ...]`) -> picks mid width `2..=4`!
    let (_, w_mid) = cuda::runner::pick_adaptive_verify_width(&[0.65, 0.50, 0.35, 0.05, 0.02, 0.02, 0.02], 64, 1024);
    assert!((2..=4).contains(&w_mid), "expected mid width 2..=4, got {w_mid}");
    // High-confidence code (`conf = 0.90`) -> picks full `w = 8` (`bucket 5`)!
    assert_eq!(cuda::runner::pick_adaptive_verify_width(&[0.90; 7], 64, 1024), (5, 8));
    // Clamps cleanly to remaining token budget (`rem_toks = 3` -> `w <= 3`)!
    let (_, w_clamped) = cuda::runner::pick_adaptive_verify_width(&[0.99; 7], 3, 1024);
    assert!(w_clamped <= 3, "expected clamped width <= 3, got {w_clamped}");

    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    };

    for &(m, n, k) in &[
        (1usize, 150usize, 256usize),
        (1, 24, 64),
        (8, 150, 192),  // n_steps = 3 (reuses 2-stage smem buffer!)
        (8, 150, 320),  // n_steps = 5
        (8, 24, 72),    // K % 64 != 0 scalar fallback
        (72, 150, 192), // M > 16 pure-cubin ink2_bf16_tc_gemm_64x64 (replaces cuBLAS!)
        (72, 24, 72),   // M > 16 & K % 64 != 0 fallback in ink2_bf16_tc_gemm_64x64!
    ] {
        let x_bf16: Vec<u16> = (0..m * k)
            .map(|i| bf16::from_f32((((i * 17 + 5) % 97) as f32 - 48.0) * 0.03).to_bits())
            .collect();
        let w_bf16: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32((((i * 23 + 11) % 89) as f32 - 44.0) * 0.025).to_bits())
            .collect();

        let mut cpu_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += bf16::from_bits(x_bf16[r * k + kk]).to_f32() * bf16::from_bits(w_bf16[c * k + kk]).to_f32();
                }
                cpu_ref[r * n + c] = acc;
            }
        }

        let d_x = DeviceBuffer::alloc(&ctx, (m * k * 2).max(16))?;
        d_x.write(0, bytemuck::cast_slice(&x_bf16))?;
        let d_w = DeviceBuffer::alloc(&ctx, (n * k * 2).max(16))?;
        d_w.write(0, bytemuck::cast_slice(&w_bf16))?;
        let d_out = DeviceBuffer::alloc(&ctx, (m * n * 2).max(16))?;

        launch_bf16_linear(&kernels, &stream, d_x.ptr(), d_w.ptr(), d_out.ptr(), m, n, k)?;
        stream.synchronize()?;

        let mut got_raw = vec![0u16; m * n];
        d_out.read(0, bytemuck::cast_slice_mut(&mut got_raw))?;
        let got_f32: Vec<f32> = got_raw.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let cos = cos_sim(&got_f32, &cpu_ref);
        assert!(cos > 0.9995, "BF16 linear ({m},{n},{k}) cos={cos}");

        let d_out_f32 = DeviceBuffer::alloc(&ctx, (m * n * 4).max(16))?;
        launch_bf16_linear_f32(&kernels, &stream, d_x.ptr(), d_w.ptr(), d_out_f32.ptr(), m, n, k)?;
        stream.synchronize()?;
        let mut got_f32_direct = vec![0.0f32; m * n];
        d_out_f32.read(0, bytemuck::cast_slice_mut(&mut got_f32_direct))?;
        let cos_f32 = cos_sim(&got_f32_direct, &cpu_ref);
        assert!(cos_f32 > 0.9995, "BF16->F32 linear ({m},{n},{k}) cos={cos_f32}");
    }

    // Also verify unaligned mxfp8_scratch pointer (xq_ptr + 2) falls back cleanly instead of misaligned cp.async
    let (m, n, k) = (68usize, 64usize, 128usize);
    let x_bf16: Vec<u16> = (0..m * k).map(|i| bf16::from_f32(((i % 41) as f32 - 20.0) * 0.03).to_bits()).collect();
    let w_bf16: Vec<u16> = (0..n * k).map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.03).to_bits()).collect();
    let d_x = DeviceBuffer::alloc(&ctx, m * k * 2)?;
    d_x.write(0, bytemuck::cast_slice(&x_bf16))?;
    let d_w_bf = DeviceBuffer::alloc(&ctx, n * k * 2)?;
    d_w_bf.write(0, bytemuck::cast_slice(&w_bf16))?;
    let lw = LinearWeight::quantize_from_bf16(&ctx, &stream, &kernels, d_w_bf, n, k)?;
    let d_xq_unaligned = DeviceBuffer::alloc(&ctx, m * k + 32)?;
    let d_xs = DeviceBuffer::alloc(&ctx, m * (k / 16) + 32)?;
    let d_out = DeviceBuffer::alloc(&ctx, m * n * 2)?;
    lw.as_ref().gemm_bf16_ex(&kernels, &stream, d_x.ptr(), d_out.ptr(), m, n, k, Some((d_xq_unaligned.ptr() + 2, d_xs.ptr())))?;
    stream.synchronize()?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn device_embed_policy_respects_vram_headroom_and_overrides() {
    use cuda::runtime::should_prefer_device_embed;
    const GIB: usize = 1 << 30;
    let emb = 1_500_000_000usize; // ~1.4 GiB token_embd

    // 24 GiB RTX 3090 and 32 GiB RTX 5090 stay HostMapped by default
    assert!(!should_prefer_device_embed(24 * GIB, 23 * GIB, emb, false, false));
    assert!(!should_prefer_device_embed(32 * GIB, 31 * GIB, emb, false, false));

    // 48 GiB RTX A6000 clean (47 GiB free) AND after 11.5 GiB Qwen4 PLE (35 GiB free) -> VRAM
    assert!(should_prefer_device_embed(48 * GIB, 47 * GIB, emb, false, false));
    assert!(should_prefer_device_embed(48 * GIB, 35 * GIB, emb, false, false));

    // 48 GiB A6000 heavily occupied (< 24 GiB + emb free) -> safe HostMapped fallback
    assert!(!should_prefer_device_embed(48 * GIB, 20 * GIB, emb, false, false));

    // Explicit env overrides win
    assert!(should_prefer_device_embed(24 * GIB, 23 * GIB, emb, true, false));
    assert!(!should_prefer_device_embed(48 * GIB, 47 * GIB, emb, false, true));
    assert!(!should_prefer_device_embed(48 * GIB, 47 * GIB, emb, true, true)); // force_host wins
}

#[cfg(feature = "cuda")]
#[test]
fn prefill_split_k_uses_dynamic_sm_count() {
    use cuda::qsc_cuda::compute_prefill_split_k;
    assert_eq!(compute_prefill_split_k(7, 4, 4, 82, 1), 3);
    assert_eq!(compute_prefill_split_k(21, 2, 4, 84, 1), 2);
    assert_eq!(compute_prefill_split_k(21, 1, 4, 84, 1), 4);
    assert_eq!(compute_prefill_split_k(41, 1, 4, 82, 1), 2);
    assert_eq!(compute_prefill_split_k(41, 1, 4, 84, 1), 3); // 84 SMs splits 41 tiles 3-way, 82 SMs splits 2-way
    assert_eq!(compute_prefill_split_k(7, 4, 4, 84, 0), 1);  // non-F32 mode never split-K
    assert_eq!(compute_prefill_split_k(8, 8, 4, 84, 1), 1);  // gn*gm > 42 stays split_k=1
}

#[cfg(feature = "cuda")]
#[test]
fn vram_aware_prefill_chunk_and_prefix_slot_defaults() {
    use cuda::runtime::{default_prefill_chunk, default_prefix_slots};
    const GIB: usize = 1 << 30;
    // Sub-20 GiB GPUs (e.g. 16 GiB RTX 5060 Ti) keep 512 at TP=1, 1024 at TP=2
    assert_eq!(default_prefill_chunk(1, 16 * GIB), 512);
    assert_eq!(default_prefill_chunk(2, 16 * GIB), 1024);
    // 20+ GiB GPUs (RTX 3090 / 5090 / A6000) unlock 2048 chunk (clamped by finish_open free_now >= 4 GiB)
    assert_eq!(default_prefill_chunk(1, 24 * GIB), 2048);
    assert_eq!(default_prefill_chunk(1, 32 * GIB), 2048);
    assert_eq!(default_prefill_chunk(2, 24 * GIB), 2048);
    assert_eq!(default_prefill_chunk(1, 48 * GIB), 2048);
    assert_eq!(default_prefill_chunk(2, 48 * GIB), 2048);

    // Prefix slots scale up to 4 on 48 GiB cards up to 128K ctx while keeping 24 GiB unchanged
    assert_eq!(default_prefix_slots(24 * GIB, 32_768), 3);
    assert_eq!(default_prefix_slots(24 * GIB, 131_072), 2);
    assert_eq!(default_prefix_slots(48 * GIB, 32_768), 4);
    assert_eq!(default_prefix_slots(48 * GIB, 131_072), 4);
    assert_eq!(default_prefix_slots(48 * GIB, 262_144), 2);
}

#[cfg(feature = "cuda")]
#[test]
fn device_total_mem_queries_without_context_creation() {
    use cuda::runtime::{min_device_total_vram_bytes, Device};
    if cuda::runtime::has_cuda_gpu() {
        let d0 = Device::get(0).expect("device 0");
        let tot = d0.total_mem().expect("cuDeviceTotalMem_v2");
        assert!(tot > 0);
        assert_eq!(min_device_total_vram_bytes(1, Some("0")), tot);
    }
    // Invalid device spec returns 0 safely instead of panicking or touching GPU 0
    assert_eq!(min_device_total_vram_bytes(1, Some("999")), 0);
}

#[cfg(feature = "cuda")]
#[test]
fn rtx5060ti_16gib_and_36sm_policies() {
    const GIB: usize = 1 << 30;
    const GIB64: u64 = 1 << 30;
    // 1. Split-K on 36-SM RTX 5060 Ti must NOT trigger when 24..36 tiles already saturate SMs,
    //    while 82-SM (3090) and 170-SM (5090) keep existing Split-K behavior.
    assert_eq!(cuda::qsc_cuda::compute_prefill_split_k(8, 4, 4, 36, 1), 1); // 32 tiles on 36 SMs -> 1
    assert_eq!(cuda::qsc_cuda::compute_prefill_split_k(4, 2, 4, 36, 1), 4); // 8 tiles on 36 SMs -> 4
    assert_eq!(cuda::qsc_cuda::compute_prefill_split_k(8, 4, 4, 82, 1), 3); // 32 tiles on 82 SMs -> 3
    assert_eq!(cuda::qsc_cuda::compute_prefill_split_k(16, 4, 4, 170, 1), 3); // 64 tiles on 170 SMs -> 3

    // 2. Prefix slots: 16 GiB uses 1 slot (>4K) or 2 (<=4K); 24/32 GiB unchanged (3 <=64K, 2 >64K); 48 GiB = 4.
    assert_eq!(cuda::runtime::default_prefix_slots(16 * GIB, 32_768), 1);
    assert_eq!(cuda::runtime::default_prefix_slots(16 * GIB, 4_096), 2);
    assert_eq!(cuda::runtime::default_prefix_slots(24 * GIB, 32_768), 3);
    assert_eq!(cuda::runtime::default_prefix_slots(48 * GIB, 131_072), 4);
    assert_eq!(cuda::runtime::default_prefix_slots(0, 32_768), 2);

    // 3. TP=2 VRAM PLE on 2x 16 GiB: YES for compact IQ2_S/IQ3_XXS, NO for IQ4_XS, NO for 0 free.
    assert!(cuda::qwen4::should_auto_vram_ple_tp2(
        15 * GIB + (400 << 20), 11 * GIB64, 1 * GIB64, 11_500_000_000, 32_768
    ));
    assert!(!cuda::qwen4::should_auto_vram_ple_tp2(
        15 * GIB + (400 << 20), 18 * GIB64, 1 * GIB64, 11_500_000_000, 32_768
    ));
    assert!(!cuda::qwen4::should_auto_vram_ple_tp2(0, 10 * GIB64, 1 * GIB64, 11_500_000_000, 8_192));

    // 4. Auto Q8/FP8 KV & GDN FP16 on < 20 GiB
    assert!(cuda::qwen4::default_qwen4_kv_q8(16 * GIB, 4_096));
    assert!(!cuda::qwen4::default_qwen4_kv_q8(24 * GIB, 4_096));
    assert!(cuda::qwen35::default_qwen35_kv_q8(16 * GIB, 4_096));
    assert!(cuda::qwen35::default_qwen35_gdn_fp16(16 * GIB, 2 * GIB, 1));
    assert!(!cuda::qwen35::default_qwen35_gdn_fp16(24 * GIB, 6 * GIB, 1));

    // 5. Inkling L2 prefetch enabled on Blackwell GPUs with >= 32 MiB L2 (live A/B: +4.3% decode on 5060 Ti),
    // disabled on < 32 MiB L2 or non-cluster GPUs unless forced
    assert!(cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm120a, 36, 32 << 20, false, false));
    assert!(!cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm120a, 36, 16 << 20, false, false));
    assert!(!cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm120a, 36, 32 << 20, false, true));
    assert!(cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm120a, 170, 96 << 20, false, false));
    assert!(!cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm89, 128, 72 << 20, false, false));
    assert!(cuda::runner::should_enable_l2_prefetch(cuda::runtime::Sm::Sm89, 128, 72 << 20, true, false));
    assert!(cuda::runner::should_auto_fp8_kv(16 * GIB, 1, 32_768));
    assert!(!cuda::runner::should_auto_fp8_kv(32 * GIB, 1, 32_768));
}



#[cfg(feature = "cuda")]
#[test]
fn glimmer_q4k_enables_64x128_prefill_and_tree_verify_on_blackwell_sm120a() {
    use cuda::runtime::Sm;
    assert_eq!(cuda::glimmer_q4k::glimmer_tree_inv_temp_for(Sm::Sm120a, 16, 1, false), Some(0.55));
    assert_eq!(cuda::glimmer_q4k::glimmer_tree_inv_temp_for(Sm::Sm120a, 16, 2, false), Some(0.575));
    assert_eq!(cuda::glimmer_q4k::glimmer_tree_inv_temp_for(Sm::Sm120a, 8, 4, false), Some(0.575));
    assert_eq!(cuda::glimmer_q4k::glimmer_tree_inv_temp_for(Sm::Sm120a, 16, 2, true), None);
    assert!(cuda::glimmer_q4k::glimmer_use_64x128_prefill(Sm::Sm120a, 2048, 40, 6656, 1));
    assert!(cuda::glimmer_q4k::glimmer_use_64x128_prefill(Sm::Sm86, 2048, 512, 6656, 0));
    assert!(cuda::glimmer_q4k::glimmer_use_64x128_prefill(Sm::Sm89, 2048, 512, 6656, 0));
    assert!(!cuda::glimmer_q4k::glimmer_use_64x128_prefill(Sm::Sm120a, 2000, 40, 6656, 1));
}

#[cfg(feature = "cuda")]
#[test]
fn rtxpro6000_96gib_policies() {
    const GIB: usize = 1 << 30;
    // Both discrete and integrated UMA GPUs auto-allow device PLE when reclaimable headroom permits (`LUNATIC_NO_DEVICE_PLE=1` opts out).
    assert!(cuda::host::device_ple_enabled(false, false, false));
    assert!(!cuda::host::device_ple_enabled(false, false, true));
    assert!(cuda::host::device_ple_enabled(true, false, false));
    assert!(cuda::host::device_ple_enabled(true, true, false));
    assert!(!cuda::host::device_ple_enabled(true, false, true));
    assert!(!cuda::host::device_ple_enabled(true, true, true));
    let ple_20b_fp8 = 20 * GIB;
    assert!(!cuda::host::should_upload_device_ple(30 * GIB, ple_20b_fp8, 1, 1, cuda::host::device_ple_enabled(true, false, false)));
    assert!(cuda::host::should_upload_device_ple(80 * GIB, ple_20b_fp8, 1, 1, cuda::host::device_ple_enabled(true, false, false)));
    assert_eq!(cuda::host::clamp_gpu_sample_top_k_f32(0), 0.0);
    assert_eq!(cuda::host::clamp_gpu_sample_top_k_f32(20), 20.0);
    assert_eq!(cuda::host::clamp_gpu_sample_top_k_f32(u32::MAX as usize), 16_777_216.0);
    assert!((cuda::host::clamp_gpu_sample_top_k_f32(usize::MAX) + 0.5) < (i32::MAX as f32));

    // 80+ GiB GPUs (e.g. 96 GiB RTX PRO 6000) unlock chunk=4096 while keeping 48 GiB at 2048.
    assert_eq!(cuda::runtime::default_prefill_chunk(1, 96 * GIB), 4096);
    assert_eq!(cuda::runtime::default_prefill_chunk(1, 48 * GIB), 2048);

    // 80+ GiB GPUs keep fast lossless FP16 KV up to 128K context on Qwen4 GGUF and Qwen3.5.
    assert!(!cuda::qwen4::default_qwen4_kv_q8(96 * GIB, 32_768));
    assert!(!cuda::qwen4::default_qwen4_kv_q8(96 * GIB, 131_072));
    assert!(cuda::qwen4::default_qwen4_kv_q8(96 * GIB, 262_144));
    assert!(cuda::qwen4::default_qwen4_kv_q8(32 * GIB, 32_768));

    assert!(!cuda::qwen35::default_qwen35_kv_q8(96 * GIB, 32_768));
    assert!(!cuda::qwen35::default_qwen35_kv_q8(96 * GIB, 131_072));
    assert!(cuda::qwen35::default_qwen35_kv_q8(96 * GIB, 262_144));
    assert!(cuda::qwen35::default_qwen35_kv_q8(32 * GIB, 32_768));
}

/// Real-checkpoint 5-invariant test + Q=8 speedup benchmark for `InklingCuda::eval_logits_batch`.
/// Run with: `INK_TEST_DIR=models/Inkling-2-Mini cargo test --release --locked --no-default-features --features cuda -p cuda --test kernels_smoke inkling_real_eval_logits_batch_invariants -- --ignored --nocapture`
#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn inkling_real_eval_logits_batch_invariants() -> Result<()> {
    let dir = std::env::var("INK_TEST_DIR").expect("set INK_TEST_DIR");
    let mut runner = cuda::runner::InklingCuda::open_with_cuda_opts(
        std::path::Path::new(&dir),
        8192,
        512,
        cuda::runner::CudaOpts::fast(false),
    )?;

    let prefix: Vec<u32> = (100u32..400u32).collect(); // 300 > sliding_window_size (256) -> exercises SWA wrap!
    let sufs: Vec<Vec<u32>> = (0..8)
        .map(|q| (0..18 + (q % 5) * 4).map(|i| 500 + (q as u32) * 37 + (i as u32)).collect())
        .collect();
    let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();

    let _ = runner.prime_prefix_ephemeral(&prefix)?;
    let t_seq = std::time::Instant::now();
    let mut seq_logits = Vec::with_capacity(sufs.len());
    for s in &suf_refs {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        let (l, _) = runner.eval_logits(&full)?;
        seq_logits.push(l);
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;

    let _ = runner.prime_prefix_ephemeral(&prefix)?;
    let t_bat = std::time::Instant::now();
    let (bat_logits, cached) = runner.eval_logits_batch(&prefix, &suf_refs)?;
    let bat_ms = t_bat.elapsed().as_secs_f64() * 1000.0;

    let rev_refs: Vec<&[u32]> = suf_refs.iter().copied().rev().collect();
    let (rev_logits, _) = runner.eval_logits_batch(&prefix, &rev_refs)?;

    let mut max_seq_diff = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut max_rev_diff = 0.0f32;
    let mut argmax_match = 0usize;
    for i in 0..sufs.len() {
        let ri = sufs.len() - 1 - i;
        let d_seq = bat_logits[i].iter().zip(&seq_logits[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in bat_logits[i].iter().zip(&seq_logits[i]) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt()));
        let d_rev = bat_logits[i].iter().zip(&rev_logits[ri]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
        let am_s = seq_logits[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let am_b = bat_logits[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if am_s == am_b {
            argmax_match += 1;
        }
    }
    eprintln!(
        "Inkling Q=8 eval_logits_batch (prefix=300 > SWA 256): seq={seq_ms:.1} ms | batch={bat_ms:.1} ms ({:.2}x) | cached={cached} | min_cos={min_cos:.6} | max|bat-seq|={max_seq_diff:.4} | max|bat-rev|={max_rev_diff:.6} | argmax={argmax_match}/{}",
        seq_ms / bat_ms,
        sufs.len()
    );
    assert!(max_rev_diff < 1e-4, "order invariance failed: {max_rev_diff}");
    assert!(min_cos > 0.99, "sequential cosine parity failed: {min_cos}");
    assert_eq!(argmax_match, sufs.len(), "argmax mismatch: {argmax_match}/{}", sufs.len());

    // Edge cases
    assert!(runner.eval_logits_batch(&prefix, &[])?.0.is_empty());
    assert!(runner.eval_logits_batch(&prefix, &[&[]]).is_err());
    assert!(runner.eval_logits_batch(&prefix, &[&vec![1u32; 9000]]).is_err());
    let (q1, _) = runner.eval_logits_batch(&prefix, &[suf_refs[0]])?;
    let d_q1 = q1[0].iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_q1 < 1e-3, "Q=1 mismatch: {d_q1}");

    // Post-batch prefix immutability
    let mut full0 = prefix.clone();
    full0.extend_from_slice(suf_refs[0]);
    let (after_logits, after_hit) = runner.eval_logits(&full0)?;
    assert_eq!(after_hit, prefix.len(), "prefix should remain cached after batch");
    let d_after = after_logits.iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_after < 1e-3, "post-batch eval_logits mismatch: {d_after}");

    Ok(())
}
