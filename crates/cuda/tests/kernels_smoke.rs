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

#[cfg(feature = "cuda")]
#[test]
fn embedded_sm120a_cubins_expose_all_required_elf_entrypoints_without_gpu() -> Result<()> {
    assert_eq!(cuda::BUILD_SM, "sm_120a");
    assert_eq!(cuda::CUBINS.len(), 5, "expected 5 compiled sm_120a cubin modules");
    let mut all_names = std::collections::HashSet::new();
    for &(stem, bytes) in cuda::CUBINS {
        let names = cuda::runtime::cubin_kernel_names(bytes)?;
        assert!(!names.is_empty(), "cubin {stem} had no .text.* kernels");
        all_names.extend(names);
    }
    for req in [
        "ink2_rms_norm_bf16",
        "ink2_moe_prep_fused",
        "ink2_nvfp4_w13_swiglu",
        "ink2_nvfp4_w2",
        "ink2_mxfp8_w13_swiglu",
        "ink2_mxfp8_w2",
        "ink2_gqa_prefill_tc",
        "ink2_gqa_verify_tc_splitk",
        "ink2_sconv_2d_fwd",
        "ink2_sconv_commit_batched",
        "ink2_mtp_mix_rmsnorm",
        "ink2_mtp_rnn_fused_step",
    ] {
        assert!(all_names.contains(req), "sm_120a ELF cubins missing {req}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cubins_compile_for_sm120a_and_load_all_ink2_kernels_on_device() -> Result<()> {
    use cuda::params::{Ink2MoeMxfp8Args, Ink2MoeNvfp4Args, Ink2MoePrepFusedArgs, Ink2RmsNormArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Graph, Kernels, LaunchConfig, Sm, Stream};
    use half::bf16;

    assert_eq!(cuda::BUILD_SM, "sm_120a");
    assert!(!cuda::CUBINS.is_empty(), "sm_120a cubins must be embedded");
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
fn w8a16_gemv_m16_and_fp8_tc_128x128_match_cpu_reference() -> Result<()> {
    use cuda::cublas::Blas;
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, Sm, Stream};
    use cuda::weights::LinearWeight;
    use half::bf16;

    let mut all_names = std::collections::HashSet::new();
    for &(_, bytes) in cuda::CUBINS {
        all_names.extend(cuda::runtime::cubin_kernel_names(bytes)?);
    }
    for req in ["ink2_w8a16_gemv_m1", "ink2_w8a16_gemm_m16", "ink2_fp8_tc_gemm_128x128"] {
        assert!(all_names.contains(req), "sm_120a cubins missing {req}");
    }
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }

    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let blas = Blas::new(&ctx, &stream)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    };

    for &(m, n, k) in &[(1usize, 150usize, 256usize), (1, 24, 64), (7, 150, 192), (8, 150, 256), (69, 150, 192)] {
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

        let d_xq = DeviceBuffer::alloc(&ctx, (m * k).max(64))?;
        let d_xs = DeviceBuffer::alloc(&ctx, (m * (k / 16).max(4)).max(64))?;

        // mode 0: BF16 output
        let d_out_bf = DeviceBuffer::alloc(&ctx, (m * n * 2).max(16))?;
        lw_fp8.as_ref().gemm_bf16_ex(
            &blas,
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
        lw_fp8.as_ref().gemm_f32(&blas, &kernels, &stream, d_x.ptr(), d_out_f32.ptr(), m, n, k)?;
        stream.synchronize()?;
        let mut got_f32 = vec![0.0f32; m * n];
        d_out_f32.read(0, bytemuck::cast_slice_mut(&mut got_f32))?;
        let cos1 = cos_sim(&got_f32, &cpu_ref);
        assert!(cos1 > 0.998, "mode=1 ({m},{n},{k}) cos={cos1}");

        // mode 2: softcap + unpadded_n tail -INFINITY
        if n >= 150 {
            let unpad = 140usize;
            let softcap = 30.0f32;
            d_out_f32.zero()?;
            let fused = lw_fp8.as_ref().gemm_softcap_f32_ex(
                &blas,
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
