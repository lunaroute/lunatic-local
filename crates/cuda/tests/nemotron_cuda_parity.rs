//! Unit, CPU-oracle parity, and `compute-sanitizer` tests for native zero-cuBLAS CUDA
//! Nemotron 3.5 Decision 8B (`mistral3` bidirectional) and Nemotron 3/3.5 Hybrid (`nemotron_h` / `nemotron_h_moe`).
#![cfg(feature = "cuda")]

use cuda::params::AsrOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};

fn test_device() -> Option<Device> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    match Device::get(ord) {
        Ok(dev) => Some(dev),
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA device {ord} required: {e}"),
        Err(_) => None,
    }
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn nemotron_decision_cubin_is_embedded_for_each_build_target() {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(sm, cubins) in cuda::CUBIN_TABLES {
        let found = cubins.iter().find(|&&(name, _)| name == "nemotron_decision");
        assert!(found.is_some(), "nemotron_decision cubin missing for {sm:?}");
        assert!(found.unwrap().1.len() > 1024);
    }
}

#[test]
fn nd_rope_and_seg_fa_hmma_d128_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Test multi-segment bidirectional GQA (shared state [0..37) + 2 questions [37..71) and [71..115))
    // with non-multiple-of-32/64 lengths AND 2-span attention ([0..37) U [q_start..q_end))!
    let (n_tok, nh, nkv, hd) = (115usize, 8usize, 2usize, 128usize);
    let segs = [
        model::nemotron_decision::DecisionSegment::new(0, 37, 0, 37, 0, 0),
        model::nemotron_decision::DecisionSegment::new(37, 71, 0, 37, 37, 71),
        model::nemotron_decision::DecisionSegment::new(71, 115, 0, 37, 71, 115),
    ];
    let mut pos_ids = Vec::with_capacity(n_tok);
    pos_ids.extend(0..37u32);
    pos_ids.extend(37..71u32);
    pos_ids.extend(37..(37 + 44u32));

    let q_f32 = det_f32(101, n_tok * nh * hd, 0.5);
    let k_f32 = det_f32(202, n_tok * nkv * hd, 0.5);
    let v_f32 = det_f32(303, n_tok * nkv * hd, 0.5);
    let inv_freq: Vec<f32> = (0..hd / 2)
        .map(|k| 5_000_000.0f64.powf(-(2.0 * k as f64) / hd as f64) as f32)
        .collect();
    let beta = 0.1f32;
    let orig_ctx = 16u32; // trigger Llama-4 temp scaling at pos >= 16!
    let attn_factor = 1.08f32;

    let inv_off = (n_tok * 4).next_multiple_of(256);
    let d_pos_inv = DeviceBuffer::alloc(&ctx, inv_off + inv_freq.len() * 4).unwrap();
    d_pos_inv.write(0, bytemuck::cast_slice(&pos_ids)).unwrap();
    d_pos_inv.write(inv_off, bytemuck::cast_slice(&inv_freq)).unwrap();

    let up_f32 = |v: &[f32]| {
        let b = DeviceBuffer::alloc(&ctx, v.len() * 4).unwrap();
        b.write(0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let dq = up_f32(&q_f32);
    let dk = up_f32(&k_f32);
    let dv = up_f32(&v_f32);
    let dqf = DeviceBuffer::alloc(&ctx, n_tok * nh * hd * 2).unwrap();
    let dkf = DeviceBuffer::alloc(&ctx, n_tok * nkv * hd * 2).unwrap();
    let dvf = DeviceBuffer::alloc(&ctx, n_tok * nkv * hd * 2).unwrap();
    let dsegs = DeviceBuffer::alloc(&ctx, segs.len() * 32).unwrap();
    dsegs.write(0, bytemuck::cast_slice(&segs)).unwrap();
    let dout = DeviceBuffer::alloc(&ctx, n_tok * nh * hd * 4).unwrap();

    let mut rp = AsrOpArgs {
        b0: dq.ptr(),
        b1: dk.ptr(),
        b2: dv.ptr(),
        b3: dqf.ptr(),
        b4: dkf.ptr(),
        b5: dvf.ptr(),
        b6: d_pos_inv.ptr(),
        a0: n_tok as u32,
        a1: (nh as u32) | ((nkv as u32) << 16),
        a2: (hd as u32) | (((hd / 2) as u32) << 16),
        a3: orig_ctx,
        a5: inv_off as u32,
        f0: beta,
        f1: attn_factor,
        ..Default::default()
    };
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut fa = AsrOpArgs {
        b0: dqf.ptr(),
        b1: dkf.ptr(),
        b2: dvf.ptr(),
        b3: dout.ptr(),
        b4: dsegs.ptr(),
        a0: n_tok as u32,
        a1: nh as u32,
        a2: nkv as u32,
        a3: segs.len() as u32,
        f0: scale,
        ..Default::default()
    };
    unsafe {
        kernels.launch("nd_rope_qk_f16", &LaunchConfig::new([n_tok as u32, (nh + 2 * nkv) as u32, 1], [64, 1, 1], &stream), &mut rp).unwrap();
        kernels.launch("nd_seg_fa_hmma_d128", &LaunchConfig::new([1, nh as u32, segs.len() as u32], [128, 1, 1], &stream), &mut fa).unwrap();
    }
    stream.synchronize().unwrap();

    let mut gpu_out = vec![0.0f32; n_tok * nh * hd];
    dout.read(0, bytemuck::cast_slice_mut(&mut gpu_out)).unwrap();

    // CPU reference
    let mut qr = q_f32.clone();
    let mut kr = k_f32.clone();
    for t in 0..n_tok {
        let pos = pos_ids[t];
        let qs = 1.0f32 + beta * (1.0f32 + (pos / orig_ctx) as f32).ln();
        for h in 0..nh {
            let sl = &mut qr[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            for k in 0..hd / 2 {
                let ang = pos as f32 * inv_freq[k];
                let (s, c) = ang.sin_cos();
                let (x0, x1) = (sl[2 * k], sl[2 * k + 1]);
                sl[2 * k] = (x0 * c - x1 * s) * attn_factor * qs;
                sl[2 * k + 1] = (x0 * s + x1 * c) * attn_factor * qs;
            }
        }
        for h in 0..nkv {
            let sl = &mut kr[(t * nkv + h) * hd..(t * nkv + h + 1) * hd];
            for k in 0..hd / 2 {
                let ang = pos as f32 * inv_freq[k];
                let (s, c) = ang.sin_cos();
                let (x0, x1) = (sl[2 * k], sl[2 * k + 1]);
                sl[2 * k] = (x0 * c - x1 * s) * attn_factor;
                sl[2 * k + 1] = (x0 * s + x1 * c) * attn_factor;
            }
        }
    }
    let mut cpu_out = vec![0.0f32; n_tok * nh * hd];
    let gqa = nh / nkv;
    for seg in &segs {
        let mut ks = Vec::new();
        ks.extend(seg.k0_start as usize..seg.k0_end as usize);
        ks.extend(seg.k1_start as usize..seg.k1_end as usize);
        for qt in seg.q_start as usize..seg.q_end as usize {
            for h in 0..nh {
                let kvh = h / gqa;
                let qv = &qr[(qt * nh + h) * hd..(qt * nh + h + 1) * hd];
                let mut scores = Vec::with_capacity(ks.len());
                let mut mx = f32::NEG_INFINITY;
                for &kt in &ks {
                    let kv = &kr[(kt * nkv + kvh) * hd..(kt * nkv + kvh + 1) * hd];
                    let dot: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    scores.push(dot);
                    mx = mx.max(dot);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                let dst = &mut cpu_out[(qt * nh + h) * hd..(qt * nh + h + 1) * hd];
                for (&kt, &w) in ks.iter().zip(&scores) {
                    let vv = &v_f32[(kt * nkv + kvh) * hd..(kt * nkv + kvh + 1) * hd];
                    let p = w / denom;
                    for d in 0..hd {
                        dst[d] += p * vv[d];
                    }
                }
            }
        }
    }
    let cos = cosine(&cpu_out, &gpu_out);
    let max_err = cpu_out.iter().zip(&gpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.9999 && max_err < 0.005, "nd_seg_fa_hmma_d128 mismatch: cos={cos:.6} max_err={max_err:.5}");

    // Also verify BF16 inputs + K/V-only / Q-only RoPE + `prune_last` (`N_q < N_kv`) + BF16 FA output!
    let ro_rows = [15usize, 31usize, 47usize];
    let n_ro = ro_rows.len();
    let to_bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect() };
    let up_u16 = |v: &[u16]| {
        let b = DeviceBuffer::alloc(&ctx, v.len() * 2).unwrap();
        b.write(0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let q_ro_f32: Vec<f32> = ro_rows
        .iter()
        .flat_map(|&r| q_f32[r * nh * hd..(r + 1) * nh * hd].iter().copied())
        .collect();
    let dq_ro_bf = up_u16(&to_bf(&q_ro_f32));
    let dk_bf = up_u16(&to_bf(&k_f32));
    let dv_bf = up_u16(&to_bf(&v_f32));
    let dqf_ro = DeviceBuffer::alloc(&ctx, n_ro * nh * hd * 2).unwrap();
    let pos_last: Vec<u32> = ro_rows.iter().map(|&r| pos_ids[r]).collect();
    let inv_off_ro = (n_ro * 4).next_multiple_of(256);
    let d_pos_ro = DeviceBuffer::alloc(&ctx, inv_off_ro + inv_freq.len() * 4).unwrap();
    d_pos_ro.write(0, bytemuck::cast_slice(&pos_last)).unwrap();
    d_pos_ro.write(inv_off_ro, bytemuck::cast_slice(&inv_freq)).unwrap();
    let segs_ro: Vec<model::nemotron_decision::DecisionSegment> = ro_rows
        .iter()
        .enumerate()
        .map(|(ri, &r)| {
            let own = segs.iter().find(|s| (r as u32) >= s.q_start && (r as u32) < s.q_end).unwrap();
            model::nemotron_decision::DecisionSegment::new(
                ri as u32,
                (ri + 1) as u32,
                own.k0_start,
                own.k0_end,
                own.k1_start,
                own.k1_end,
            )
        })
        .collect();
    let dsegs_ro = DeviceBuffer::alloc(&ctx, segs_ro.len() * 32).unwrap();
    dsegs_ro.write(0, bytemuck::cast_slice(&segs_ro)).unwrap();
    let dout_ro_bf = DeviceBuffer::alloc(&ctx, n_ro * nh * hd * 2).unwrap();

    let mut rp_kv = AsrOpArgs {
        b0: 0, b1: dk_bf.ptr(), b2: dv_bf.ptr(), b3: 0, b4: dkf.ptr(), b5: dvf.ptr(),
        b6: d_pos_inv.ptr(), a0: n_tok as u32, a1: (nh as u32) | ((nkv as u32) << 16),
        a2: (hd as u32) | (((hd / 2) as u32) << 16), a3: orig_ctx, a4: 1 | 2, a5: inv_off as u32,
        f0: beta, f1: attn_factor, ..Default::default()
    };
    let mut rp_q = AsrOpArgs {
        b0: dq_ro_bf.ptr(), b1: 0, b2: 0, b3: dqf_ro.ptr(), b4: 0, b5: 0,
        b6: d_pos_ro.ptr(), a0: n_ro as u32, a1: (nh as u32) | ((nkv as u32) << 16),
        a2: (hd as u32) | (((hd / 2) as u32) << 16), a3: orig_ctx, a4: 1, a5: inv_off_ro as u32,
        f0: beta, f1: attn_factor, ..Default::default()
    };
    let mut fa_ro = AsrOpArgs {
        b0: dqf_ro.ptr(), b1: dkf.ptr(), b2: dvf.ptr(), b3: dout_ro_bf.ptr(), b4: dsegs_ro.ptr(),
        a0: n_tok as u32, a1: nh as u32, a2: nkv as u32, a3: n_ro as u32, a4: n_ro as u32, a5: 1,
        f0: scale, ..Default::default()
    };
    unsafe {
        kernels.launch("nd_rope_qk_f16", &LaunchConfig::new([n_tok as u32, (2 * nkv) as u32, 1], [64, 1, 1], &stream), &mut rp_kv).unwrap();
        kernels.launch("nd_rope_qk_f16", &LaunchConfig::new([n_ro as u32, nh as u32, 1], [64, 1, 1], &stream), &mut rp_q).unwrap();
        kernels.launch("nd_seg_fa_hmma_d128", &LaunchConfig::new([1, nh as u32, n_ro as u32], [128, 1, 1], &stream), &mut fa_ro).unwrap();
    }
    stream.synchronize().unwrap();
    let mut ro_bits = vec![0u16; n_ro * nh * hd];
    dout_ro_bf.read(0, bytemuck::cast_slice_mut(&mut ro_bits)).unwrap();
    let mut max_ro_err = 0.0f32;
    for (ri, &r) in ro_rows.iter().enumerate() {
        for j in 0..nh * hd {
            let got = half::bf16::from_bits(ro_bits[ri * nh * hd + j]).to_f32();
            let want = cpu_out[r * nh * hd + j];
            max_ro_err = max_ro_err.max((got - want).abs());
        }
    }
    assert!(max_ro_err < 0.015, "nd_seg_fa_hmma_d128 prune_last BF16 mismatch: max_err={max_ro_err:.5}");
}

#[test]
fn nh_mamba2_4bank_and_nope_attn_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // 1. Test 4-bank Mamba-2 Conv1D + SSM scan with P=80 (Nano-4B!) and ring_save=1 rollback!
    let (h_cnt, p_dim, g_cnt, d_state, t_len) = (8usize, 80usize, 2usize, 128usize, 4usize);
    let d_inner = h_cnt * p_dim;
    let d_xbc = d_inner + 2 * g_cnt * d_state;
    let d_in = d_inner + d_xbc + h_cnt;

    let inp = det_f32(3001, t_len * d_in, 0.3);
    let conv_w = det_f32(3002, d_xbc * 4, 0.2);
    let conv_b = det_f32(3003, d_xbc, 0.1);
    let dt_b = det_f32(3004, h_cnt, 0.3);
    let ssm_a: Vec<f32> = (0..h_cnt).map(|i| -0.5 - 0.1 * i as f32).collect();
    let ssm_d = det_f32(3005, h_cnt, 0.5);
    let mut pcat = Vec::with_capacity(3 * h_cnt);
    pcat.extend_from_slice(&dt_b);
    pcat.extend_from_slice(&ssm_a);
    pcat.extend_from_slice(&ssm_d);

    let up_f32 = |v: &[f32]| {
        let b = DeviceBuffer::alloc(&ctx, v.len() * 4).unwrap();
        b.write(0, bytemuck::cast_slice(v)).unwrap();
        b
    };
    let d_in_b = up_f32(&inp);
    let d_cw = up_f32(&conv_w);
    let d_cb = up_f32(&conv_b);
    let d_pcat = up_f32(&pcat);
    let d_cst = DeviceBuffer::alloc(&ctx, 4 * d_xbc * 3 * 4).unwrap();
    let d_sst = DeviceBuffer::alloc(&ctx, 4 * d_inner * d_state * 4).unwrap();
    d_cst.zero().unwrap();
    d_sst.zero().unwrap();
    let d_xbc_b = DeviceBuffer::alloc(&ctx, t_len * d_xbc * 4).unwrap();
    let d_y_batch = DeviceBuffer::alloc(&ctx, t_len * d_inner * 4).unwrap();
    let d_fr = DeviceBuffer::alloc(&ctx, 32).unwrap();

    // Run T=4 with ring_save=1 from src_bank=0 -> banks 1,2,3,0 hold states after tok 0,1,2,3!
    let fr: [u32; 8] = [0, 0, 0, 1, 3, 1, 0, 0];
    d_fr.write(0, bytemuck::cast_slice(&fr)).unwrap();
    let mut cv = AsrOpArgs {
        b0: d_in_b.ptr(),
        b1: d_cw.ptr(),
        b2: d_cb.ptr(),
        b3: d_cst.ptr(),
        b4: d_xbc_b.ptr(),
        b5: d_fr.ptr(),
        b6: 0,
        a0: t_len as u32,
        a1: d_inner as u32,
        a2: d_xbc as u32,
        a3: d_in as u32,
        a4: 0,
        ..Default::default()
    };
    let mut sc = AsrOpArgs {
        b0: d_in_b.ptr(),
        b1: d_xbc_b.ptr(),
        b2: d_pcat.ptr(),
        b3: d_sst.ptr(),
        b4: d_y_batch.ptr(),
        b5: d_fr.ptr(),
        b6: 0,
        a0: t_len as u32,
        a1: d_inner as u32,
        a2: (h_cnt as u32) | ((p_dim as u32) << 16),
        a3: g_cnt as u32,
        a4: (d_xbc as u32) | ((d_in as u32) << 16),
        ..Default::default()
    };
    unsafe {
        kernels.launch("nh_mamba2_conv1d_silu_bank", &LaunchConfig::new([(d_xbc as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut cv).unwrap();
        kernels.launch("nh_mamba2_ssm_scan_bank_f32", &LaunchConfig::new([h_cnt as u32, (p_dim as u32).div_ceil(8), 1], [256, 1, 1], &stream), &mut sc).unwrap();
    }
    stream.synchronize().unwrap();
    let mut y_ring = vec![0.0f32; t_len * d_inner];
    d_y_batch.read(0, bytemuck::cast_slice_mut(&mut y_ring)).unwrap();

    // Now simulate rollback to bank 2 (state after tok 0,1) and step tok 2 and tok 3 one-by-one!
    let mut y_step23 = vec![0.0f32; 2 * d_inner];
    let d_y1 = DeviceBuffer::alloc(&ctx, d_inner * 4).unwrap();
    let d_xbc1 = DeviceBuffer::alloc(&ctx, d_xbc * 4).unwrap();
    for step in 0..2usize {
        let tok_idx = 2 + step;
        let fr1: [u32; 8] = [0, 2, 2, 0, 3, 1, 0, 0];
        d_fr.write(0, bytemuck::cast_slice(&fr1)).unwrap();
        cv.b0 = d_in_b.ptr() + (tok_idx * d_in * 4) as u64;
        cv.b4 = d_xbc1.ptr();
        cv.a0 = 1;
        sc.b0 = d_in_b.ptr() + (tok_idx * d_in * 4) as u64;
        sc.b1 = d_xbc1.ptr();
        sc.b4 = d_y1.ptr();
        sc.a0 = 1;
        unsafe {
            kernels.launch("nh_mamba2_conv1d_silu_bank", &LaunchConfig::new([(d_xbc as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut cv).unwrap();
            kernels.launch("nh_mamba2_ssm_scan_bank_f32", &LaunchConfig::new([h_cnt as u32, (p_dim as u32).div_ceil(8), 1], [256, 1, 1], &stream), &mut sc).unwrap();
        }
        stream.synchronize().unwrap();
        d_y1.read(0, bytemuck::cast_slice_mut(&mut y_step23[step * d_inner..(step + 1) * d_inner])).unwrap();
    }
    let rb_err = y_ring[2 * d_inner..]
        .iter()
        .zip(&y_step23)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(rb_err < 1e-6, "4-bank Mamba-2 rollback error={rb_err}");

    // 2. Test Causal NoPE TC FA2 prefill vs Split-K decode at T=73!
    let (nt, nh, nkv, ctx_len) = (73usize, 8usize, 2usize, 128usize);
    let q_all = det_f32(4001, nt * nh * 128, 0.5);
    let k_all = det_f32(4002, nt * nkv * 128, 0.5);
    let v_all = det_f32(4003, nt * nkv * 128, 0.5);
    let dq = up_f32(&q_all);
    let dk = up_f32(&k_all);
    let dv = up_f32(&v_all);
    let dkv = DeviceBuffer::alloc(&ctx, ctx_len * 2 * nkv * 128 * 2).unwrap();
    let dout_tc = DeviceBuffer::alloc(&ctx, nt * nh * 128 * 4).unwrap();
    let fr0: [u32; 8] = [0; 8];
    d_fr.write(0, bytemuck::cast_slice(&fr0)).unwrap();
    let scale = 1.0f32 / 128.0f32.sqrt();
    let mut kvs = AsrOpArgs {
        b0: dk.ptr(), b1: dv.ptr(), b2: dkv.ptr(), b3: d_fr.ptr(),
        a0: 0, a1: ctx_len as u32, a2: nkv as u32, ..Default::default()
    };
    let mut fa = AsrOpArgs {
        b0: dq.ptr(), b1: dkv.ptr(), b2: dout_tc.ptr(), b3: d_fr.ptr(), b4: 0,
        a0: nt as u32, a1: (nh as u32) | ((nkv as u32) << 16), a2: 0, a3: ctx_len as u32, f0: scale, ..Default::default()
    };
    unsafe {
        kernels.launch("nh_kv_store_f16_frame", &LaunchConfig::new([nt as u32, nkv as u32, 1], [128, 1, 1], &stream), &mut kvs).unwrap();
        kernels.launch("nh_attn_nope_prefill_tc_d128", &LaunchConfig::new([(nt as u32).div_ceil(64), nh as u32, 1], [128, 1, 1], &stream), &mut fa).unwrap();
    }
    stream.synchronize().unwrap();
    let mut tc_out = vec![0.0f32; nt * nh * 128];
    dout_tc.read(0, bytemuck::cast_slice_mut(&mut tc_out)).unwrap();

    // Compare last token (pos=72) against Split-K decode!
    let d_po = DeviceBuffer::alloc(&ctx, nh * 8 * 128 * 4).unwrap();
    let d_pml = DeviceBuffer::alloc(&ctx, nh * 8 * 8).unwrap();
    let d_bf = DeviceBuffer::alloc(&ctx, nh * 128 * 2).unwrap();
    let d_q8 = DeviceBuffer::alloc(&ctx, nh * 128).unwrap();
    let d_ds = DeviceBuffer::alloc(&ctx, nh * 8 * 8).unwrap();
    let fr_last: [u32; 8] = [(nt - 1) as u32, 0, 0, 0, 0, 0, 0, 0];
    d_fr.write(0, bytemuck::cast_slice(&fr_last)).unwrap();
    let mut p1 = AsrOpArgs {
        b0: dq.ptr() + ((nt - 1) * nh * 128 * 4) as u64,
        b1: dkv.ptr(), b2: d_po.ptr(), b3: d_pml.ptr(), b4: d_fr.ptr(),
        a0: (nh as u32) | ((nkv as u32) << 16), a1: 0, a2: ctx_len as u32, a3: 8, f0: scale, ..Default::default()
    };
    let mut p2 = AsrOpArgs {
        b0: d_po.ptr(), b1: d_pml.ptr(), b2: d_bf.ptr(), b3: d_q8.ptr(), b4: d_ds.ptr(),
        a0: nh as u32, a1: 8, ..Default::default()
    };
    unsafe {
        kernels.launch("nh_attn_nope_decode_part_d128", &LaunchConfig::new([nh as u32, 8, 1], [128, 1, 1], &stream), &mut p1).unwrap();
        kernels.launch("nh_attn_nope_decode_reduce_q8", &LaunchConfig::new([nh as u32, 1, 1], [128, 1, 1], &stream), &mut p2).unwrap();
    }
    stream.synchronize().unwrap();
    let mut bf_raw = vec![0u16; nh * 128];
    d_bf.read(0, bytemuck::cast_slice_mut(&mut bf_raw)).unwrap();
    let dec_out: Vec<f32> = bf_raw.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    let cos_attn = cosine(&tc_out[(nt - 1) * nh * 128..], &dec_out);
    assert!(cos_attn > 0.9999, "NoPE TC prefill vs Split-K decode cos={cos_attn:.6}");
}

#[test]
fn nh_ssd_chunked_vs_sequential_parity() {
    let Some(dev) = test_device() else { return };
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, dev.sm().unwrap()).unwrap();
    if !kernels.sm.has_imma_s8() {
        return;
    }

    for &p_dim in &[64usize, 80usize] {
        let h_dim = 8usize;
        let g_dim = 2usize;
        let n_dim = 128usize;
        let d_inner = h_dim * p_dim;
        let xbc_dim = d_inner + 2 * g_dim * n_dim;
        let in_dim = d_inner + xbc_dim + h_dim;
        let t_len = 150usize; // 2 full 64-token chunks + 22-token tail!
        let n_chunks = t_len.div_ceil(64);

        let inp: Vec<f32> = (0..t_len * in_dim)
            .map(|i| (((i * 73 + 11) % 257) as f32 - 128.0) * 0.008)
            .collect();
        let xbc: Vec<f32> = (0..t_len * xbc_dim)
            .map(|i| (((i * 101 + 19) % 251) as f32 - 125.0) * 0.008)
            .collect();
        let mut pcat = vec![0.0f32; 3 * h_dim];
        for h in 0..h_dim {
            pcat[h] = -0.4 + 0.1 * (h as f32);          // dt_bias
            pcat[h_dim + h] = -0.35 - 0.05 * (h as f32); // ssm_a < 0
            pcat[2 * h_dim + h] = 0.5 + 0.05 * (h as f32); // ssm_d
        }
        let init_st: Vec<f32> = (0..d_inner * n_dim)
            .map(|i| (((i * 37 + 5) % 199) as f32 - 99.0) * 0.004)
            .collect();

        let d_inp = DeviceBuffer::alloc(&ctx, inp.len() * 4).unwrap();
        let d_xbc = DeviceBuffer::alloc(&ctx, xbc.len() * 4).unwrap();
        let d_pcat = DeviceBuffer::alloc(&ctx, pcat.len() * 4).unwrap();
        let d_st_seq = DeviceBuffer::alloc(&ctx, 4 * d_inner * n_dim * 4).unwrap();
        let d_st_ssd = DeviceBuffer::alloc(&ctx, 4 * d_inner * n_dim * 4).unwrap();
        let d_y_seq = DeviceBuffer::alloc(&ctx, t_len * d_inner * 4).unwrap();
        let d_y_ssd = DeviceBuffer::alloc(&ctx, t_len * d_inner * 4).unwrap();
        let d_cs = DeviceBuffer::alloc(&ctx, n_chunks * d_inner * n_dim * 4).unwrap();
        let d_da = DeviceBuffer::alloc(&ctx, n_chunks * h_dim * 4).unwrap();
        let d_fr = DeviceBuffer::alloc(&ctx, 32).unwrap();

        d_inp.write(0, bytemuck::cast_slice(&inp)).unwrap();
        d_xbc.write(0, bytemuck::cast_slice(&xbc)).unwrap();
        d_pcat.write(0, bytemuck::cast_slice(&pcat)).unwrap();
        d_st_seq.zero().unwrap();
        d_st_ssd.zero().unwrap();
        d_st_seq.write(0, bytemuck::cast_slice(&init_st)).unwrap();
        d_st_ssd.write(0, bytemuck::cast_slice(&init_st)).unwrap();
        let fr: [u32; 8] = [0, 0, 1, 0, 3, 1, 0, 0]; // src_bank=0 -> dst_mode=1
        d_fr.write(0, bytemuck::cast_slice(&fr)).unwrap();

        // 1. Sequential FP32 reference
        let mut sc = AsrOpArgs {
            b0: d_inp.ptr(), b1: d_xbc.ptr(), b2: d_pcat.ptr(),
            b3: d_st_seq.ptr(), b4: d_y_seq.ptr(), b5: d_fr.ptr(), b6: 0,
            a0: t_len as u32, a1: d_inner as u32,
            a2: (h_dim as u32) | ((p_dim as u32) << 16),
            a3: g_dim as u32,
            a4: (xbc_dim as u32) | ((in_dim as u32) << 16),
            ..Default::default()
        };
        // 2. Tensor-Core BF16 Chunked SSD
        let mut p1 = AsrOpArgs {
            b0: d_inp.ptr(), b1: d_xbc.ptr(), b2: d_pcat.ptr(),
            b3: d_cs.ptr(), b4: d_da.ptr(),
            a0: t_len as u32, a1: d_inner as u32,
            a2: (h_dim as u32) | ((p_dim as u32) << 16),
            a3: g_dim as u32,
            a4: (xbc_dim as u32) | ((in_dim as u32) << 16),
            ..Default::default()
        };
        let mut p2 = AsrOpArgs {
            b0: d_cs.ptr(), b1: d_da.ptr(), b2: d_st_ssd.ptr(), b3: d_fr.ptr(),
            a0: n_chunks as u32, a1: d_inner as u32,
            a2: (h_dim as u32) | ((p_dim as u32) << 16), a3: 0,
            ..Default::default()
        };
        let mut p3 = AsrOpArgs {
            b0: d_inp.ptr(), b1: d_xbc.ptr(), b2: d_pcat.ptr(),
            b3: d_cs.ptr(), b4: d_y_ssd.ptr(),
            a0: t_len as u32, a1: d_inner as u32,
            a2: (h_dim as u32) | ((p_dim as u32) << 16),
            a3: g_dim as u32,
            a4: (xbc_dim as u32) | ((in_dim as u32) << 16),
            ..Default::default()
        };
        let k_out = if p_dim <= 64 { "nh_ssd_chunk_output_p64_bf16" } else { "nh_ssd_chunk_output_p80_bf16" };
        unsafe {
            kernels.launch("nh_mamba2_ssm_scan_bank_f32", &LaunchConfig::new([h_dim as u32, (p_dim as u32).div_ceil(8), 1], [256, 1, 1], &stream), &mut sc).unwrap();
            kernels.launch("nh_ssd_chunk_states_bf16", &LaunchConfig::new([h_dim as u32, n_chunks as u32, 1], [128, 1, 1], &stream), &mut p1).unwrap();
            kernels.launch("nh_ssd_state_pass_f32", &LaunchConfig::new([h_dim as u32, (p_dim as u32).div_ceil(8), 1], [256, 1, 1], &stream), &mut p2).unwrap();
            kernels.launch(k_out, &LaunchConfig::new([h_dim as u32, n_chunks as u32, 1], [128, 1, 1], &stream), &mut p3).unwrap();
        }
        stream.synchronize().unwrap();

        let mut y_seq = vec![0.0f32; t_len * d_inner];
        let mut y_ssd = vec![0.0f32; t_len * d_inner];
        let mut s_seq = vec![0.0f32; d_inner * n_dim];
        let mut s_ssd = vec![0.0f32; d_inner * n_dim];
        d_y_seq.read(0, bytemuck::cast_slice_mut(&mut y_seq)).unwrap();
        d_y_ssd.read(0, bytemuck::cast_slice_mut(&mut y_ssd)).unwrap();
        d_st_seq.read(d_inner * n_dim * 4, bytemuck::cast_slice_mut(&mut s_seq)).unwrap();
        d_st_ssd.read(d_inner * n_dim * 4, bytemuck::cast_slice_mut(&mut s_ssd)).unwrap();

        let cos_y = cosine(&y_seq, &y_ssd);
        let cos_s = cosine(&s_seq, &s_ssd);
        let mad_y = y_seq.iter().zip(&y_ssd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mad_s = s_seq.iter().zip(&s_ssd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("Chunked SSD P={p_dim} T={t_len}: y cos={cos_y:.6} mad={mad_y:.5} | final_state cos={cos_s:.6} mad={mad_s:.5}");
        assert!(cos_y > 0.9999 && cos_s > 0.9999, "SSD parity fail P={p_dim}: y={cos_y:.6} s={cos_s:.6}");
    }
}

#[test]
#[ignore]
fn real_nemotron_3_nano_4b_cuda_vs_cpu_and_bench() {
    let path = std::path::Path::new("/home/eran/models/nemotron-3-nano-4b/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf");
    if !path.exists() {
        return;
    }
    let g = gguf::Gguf::open(path).unwrap();
    let cfg = model::nemotron_h::NemotronHConfig::from_gguf(&g).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let sc_path = path.with_extension("qsc");
    if !sc_path.exists() {
        sidecar::build(&g, &sc_path, 4096).unwrap();
    }
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let mut eng = cuda::NemotronHCuda::open_default(&g, &sc, 8192, 512, None, true, None).unwrap();

    // 1. CPU F32 oracle parity on 8-token prompt (both prefill & step-by-step M=1!)
    let prompt = tok.encode("<|im_start|>user\nExplain 2+2 briefly.<|im_end|>\n<|im_start|>assistant\n<think></think>").unwrap();
    let short = &prompt[..prompt.len().min(8)];
    let cpu = model::nemotron_h::NemotronHCpu::new(cfg.clone());
    let (cpu_logits, _, _) = cpu.eval_sequence(&g, None, short, None).unwrap();
    let (pf_logits, _) = eng.eval_logits(short).unwrap();
    eng.reset().unwrap();
    let mut st_logits = Vec::new();
    for (i, &tid) in short.iter().enumerate() {
        st_logits = eng.step_logits(tid, i).unwrap().1;
    }
    let cos_pf = cosine(&cpu_logits, &pf_logits);
    let cos_st = cosine(&cpu_logits, &st_logits);
    let cpu_top = model::sample::argmax(&cpu_logits);
    let pf_top = model::sample::argmax(&pf_logits);
    let st_top = model::sample::argmax(&st_logits);
    eprintln!(
        "Nemotron-3-Nano-4B CPU parity (n={}): prefill cos={cos_pf:.6} top1={pf_top} | step cos={cos_st:.6} top1={st_top} (cpu top1={cpu_top})",
        short.len()
    );
    assert!(cos_pf > 0.999 && cos_st > 0.999, "Nano-4B parity fail: pf={cos_pf:.6} st={cos_st:.6}");
    assert_eq!(pf_top, cpu_top);
    assert_eq!(st_top, cpu_top);

    // 2. Segmented eval_logits_batch vs sequential eval_logits parity!
    let pfx = &prompt[..prompt.len().min(12)];
    let s1 = tok.encode(" Yes").unwrap();
    let s2 = tok.encode(" No, maybe later").unwrap();
    let (bat, _) = eng.eval_logits_batch(pfx, &[s1.as_slice(), s2.as_slice()]).unwrap();
    let mut full1 = pfx.to_vec(); full1.extend_from_slice(&s1);
    let mut full2 = pfx.to_vec(); full2.extend_from_slice(&s2);
    let (seq1, _) = eng.eval_logits(&full1).unwrap();
    let (seq2, _) = eng.eval_logits(&full2).unwrap();
    let cb1 = cosine(&bat[0], &seq1);
    let cb2 = cosine(&bat[1], &seq2);
    eprintln!("Nano-4B eval_logits_batch parity: s1 cos={cb1:.6} | s2 cos={cb2:.6}");
    assert!(cb1 > 0.9995 && cb2 > 0.9995);
    assert_eq!(model::sample::argmax(&bat[0]), model::sample::argmax(&seq1));
    assert_eq!(model::sample::argmax(&bat[1]), model::sample::argmax(&seq2));

    // 3. Plain vs ShadowBurst bit-exact generation + speed benchmark (`pp512` & `tg128`)!
    let (gen_plain, st_plain) = eng.generate_stream(&prompt, 128, None, false, &mut |_| true).unwrap();
    let (gen_burst, st_burst) = eng.generate_stream(&prompt, 128, None, true, &mut |_| true).unwrap();
    assert_eq!(gen_plain, gen_burst, "ShadowBurst must be 100% bit-identical to plain M=1!");
    let txt = tok.decode(&gen_plain[..gen_plain.len().min(48)]).unwrap_or_default();
    eprintln!(
        "Nano-4B tg128: plain={:.1} tok/s | burst={:.1} tok/s (acc {}/{}) | text={:?}",
        (gen_plain.len().saturating_sub(1)) as f64 / st_plain.verify_secs.max(1e-6),
        (gen_burst.len().saturating_sub(1)) as f64 / st_burst.verify_secs.max(1e-6),
        st_burst.accepted,
        st_burst.drafted,
        txt
    );

    let pp512: Vec<u32> = (0..512).map(|i| prompt[i % prompt.len()]).collect();
    eng.reset().unwrap();
    let t0 = std::time::Instant::now();
    let _ = eng.prefill(&pp512, false).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("Nano-4B pp512: {:.1} tok/s ({:.2} ms)", 512.0 / dt, dt * 1e3);
}

#[test]
#[ignore]
fn real_nemotron_decision_8b_cuda_vs_cpu_and_bat_invariance() {
    let path = std::path::Path::new("/home/eran/models/nemotron-3.5-decision-8b/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf");
    if !path.exists() {
        return;
    }
    let g = gguf::Gguf::open(path).unwrap();
    let cfg = model::nemotron_decision::NemotronDecisionConfig::from_gguf(&g).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let sc_path = path.with_extension("qsc");
    if !sc_path.exists() {
        sidecar::build(&g, &sc_path, 4096).unwrap();
    }
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let label_ids: Vec<u32> = cfg
        .labels
        .iter()
        .map(|l| tok.encode_no_special(l).unwrap()[0])
        .collect();

    let mut eng = cuda::NemotronDecisionCuda::open_default(&g, &sc, label_ids.clone(), None).unwrap();

    // Short 1-question CPU oracle parity + BAT=0.0 multi-question invariance test!
    let state = tok.encode_no_special("Customer ticket: server is completely down in prod!").unwrap();
    let mut suf1 = tok.encode_no_special(" Is this urgent? A=No B=Yes ").unwrap();
    suf1.push(cfg.readout_token_id);
    let mut suf2 = tok.encode_no_special(" Department? A=Billing B=Infra C=Sales ").unwrap();
    suf2.push(cfg.readout_token_id);

    let (ids1, pos1, segs1, ro1) = model::nemotron_decision::pack_decision_batch(
        model::nemotron_decision::DecisionAttnLayoutKind::StateSeesOwnQuestion,
        &state,
        &[suf1.as_slice()],
    );
    let (ids2, pos2, segs2, ro2) = model::nemotron_decision::pack_decision_batch(
        model::nemotron_decision::DecisionAttnLayoutKind::StateSeesOwnQuestion,
        &state,
        &[suf1.as_slice(), suf2.as_slice()],
    );

    let gpu_h1 = eng.eval_readout_hidden(&ids1, &pos1, &segs1, &ro1).unwrap();
    let gpu_l1 = eng.eval_readout_candidate_logits(&ids1, &pos1, &segs1, &ro1).unwrap();
    let gpu_l2 = eng.eval_readout_candidate_logits(&ids2, &pos2, &segs2, &ro2).unwrap();

    // Verify BAT=0.0 invariance (Q=1 logits == Q=2 logits[0])!
    let bat_diff = gpu_l1[0]
        .iter()
        .zip(&gpu_l2[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("Decision-8B BAT diff (Q=1 vs Q=2): {bat_diff:.7}");

    // Verify against CPU F32 oracle on Q=1!
    let cpu = model::nemotron_decision::NemotronDecisionCpu::new(cfg.clone());
    let cand_slice = &label_ids[..16];
    let cpu_l1 = cpu.eval_readouts(&g, &ids1, &pos1, &segs1, &ro1, Some(&[cand_slice])).unwrap();
    let cos_l = cosine(&cpu_l1[0], &gpu_l1[0][..16]);
    let max_l = cpu_l1[0].iter().zip(&gpu_l1[0][..16]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let gpu_top = gpu_l1[0][..2].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let cpu_top = cpu_l1[0][..2].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let _ = gpu_h1;
    eprintln!(
        "Decision-8B CPU-vs-CUDA parity: logits[0..16] cos={cos_l:.6} max_err={max_l:.4} | cpu[A,B]={:?} gpu[A,B]={:?} (top={}/{}) | q2[A,B,C]={:?}",
        &cpu_l1[0][..2],
        &gpu_l1[0][..2],
        cfg.labels[cpu_top],
        cfg.labels[gpu_top],
        &gpu_l2[1][..3]
    );
    assert!(cos_l > 0.999, "Decision-8B CPU vs CUDA cos={cos_l:.6}");
    assert_eq!(cpu_top, gpu_top);
    assert!(bat_diff < 1e-4, "Decision-8B BAT invariance drift={bat_diff}");

    // Benchmark 3-question batch latency on RTX 3090
    let t0 = std::time::Instant::now();
    for _ in 0..10 {
        let _ = eng.eval_readout_candidate_logits(&ids2, &pos2, &segs2, &ro2).unwrap();
    }
    eprintln!("Decision-8B 2-Q batch ({} tokens) avg: {:.2} ms", ids2.len(), t0.elapsed().as_secs_f64() * 100.0);
}

#[test]
fn nh_moe_up_relu2_nvfp4_sm120_matches_batch_reference() {
    let Some(dev) = test_device() else { return };
    let sm = cuda::runtime::Sm::from_cc(dev.compute_capability().unwrap());
    if !sm.has_nvfp4_hw() {
        return;
    }
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Test ungated ReLU^2 `up_exps` + `qsc_moe_w2_nvfp4_sm120` across `m = 136` (>128 tile boundary).
    let (m, n_exp, k_exp, hidden, inter) = (136usize, 4usize, 2usize, 128usize, 128usize);
    let total_pairs = m * k_exp;
    // Exact E2M1-representable inputs (`{0, ±1, ±2}`) make `W4A4` exact so any indexing/scale bug
    // shows up immediately instead of being masked by 4-bit activation rounding squared by ReLU^2.
    let vals = [0.5f32, 1.0, 1.5, 2.0, 0.5, 1.0, 1.5, 2.0];
    let x_f32: Vec<f32> = (0..m * hidden).map(|i| vals[(i * 7 + (i >> 4)) & 7]).collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
    // Positive E2M1 nibbles (`1..=7`) in `w_up` so `ReLU^2` is strictly active on every row.
    let w_up_c: Vec<u8> = (0..n_exp * inter * (hidden / 2))
        .map(|i| ((1 + ((i * 29 + 7) % 7)) | ((1 + ((i * 17 + 3) % 7)) << 4)) as u8)
        .collect();
    // Use realistic scale bytes (`0x28` = 0.125) and mixed-sign `w_up` with positive bias so
    // `ReLU^2` outputs are moderate (`~1..20`) without huge `±2e5` cancellation in `w_dn`.
    let w_up_p: Vec<u8> = (0..n_exp * inter * (hidden / 16)).map(|i| (0x24 + (i % 5)) as u8).collect();
    let w_dn_c: Vec<u8> = (0..n_exp * hidden * (inter / 2))
        .map(|i| ((1 + ((i * 13 + 5) % 7)) | ((1 + ((i * 31 + 11) % 7)) << 4)) as u8)
        .collect();
    let w_dn_p: Vec<u8> = (0..n_exp * hidden * (inter / 16)).map(|i| (0x24 + (i % 5)) as u8).collect();

    let mut counts = vec![0i32; n_exp];
    let mut top_ids = Vec::with_capacity(total_pairs);
    let mut top_wts = Vec::with_capacity(total_pairs);
    for p in 0..total_pairs {
        let eid = if p % 3 == 0 { 0 } else { p % n_exp };
        counts[eid] += 1;
        top_ids.push(eid as i32);
        top_wts.push(0.5f32);
    }
    let mut eoff = vec![0i32; n_exp + 1];
    for e in 0..n_exp {
        eoff[e + 1] = eoff[e] + counts[e];
    }
    let mut cur = eoff[..n_exp].to_vec();
    let mut dst2src = vec![0i32; total_pairs];
    for (p, &eid) in top_ids.iter().enumerate() {
        let slot = cur[eid as usize] as usize;
        dst2src[slot] = p as i32;
        cur[eid as usize] += 1;
    }

    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf16.len() * 2).unwrap();
    d_xbf.write(0, bytemuck::cast_slice(&x_bf16)).unwrap();
    let d_xq8 = DeviceBuffer::alloc(&ctx, m * hidden).unwrap();
    let d_xds = DeviceBuffer::alloc(&ctx, m * (hidden / 16) * 8).unwrap();
    let mut qx = cuda::params::QscQuantXArgs {
        x_bf16: d_xbf.ptr(),
        x_q8: d_xq8.ptr(),
        x_ds: d_xds.ptr(),
        rows: m as i32,
        cols: hidden as i32,
    };
    unsafe {
        kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qx).unwrap();
    }

    let d_wuc = DeviceBuffer::alloc(&ctx, w_up_c.len()).unwrap();
    d_wuc.write(0, &w_up_c).unwrap();
    let d_wup = DeviceBuffer::alloc(&ctx, w_up_p.len()).unwrap();
    d_wup.write(0, &w_up_p).unwrap();
    let d_wdc = DeviceBuffer::alloc(&ctx, w_dn_c.len()).unwrap();
    d_wdc.write(0, &w_dn_c).unwrap();
    let d_wdp = DeviceBuffer::alloc(&ctx, w_dn_p.len()).unwrap();
    d_wdp.write(0, &w_dn_p).unwrap();
    let d_eoff = DeviceBuffer::alloc(&ctx, eoff.len() * 4).unwrap();
    d_eoff.write(0, bytemuck::cast_slice(&eoff)).unwrap();
    let d_dst = DeviceBuffer::alloc(&ctx, dst2src.len() * 4).unwrap();
    d_dst.write(0, bytemuck::cast_slice(&dst2src)).unwrap();
    let d_wts = DeviceBuffer::alloc(&ctx, top_wts.len() * 4).unwrap();
    d_wts.write(0, bytemuck::cast_slice(&top_wts)).unwrap();
    let d_mid_q8_ref = DeviceBuffer::alloc(&ctx, total_pairs * inter).unwrap();
    let d_mid_ds_ref = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8).unwrap();
    let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter).unwrap();
    let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8).unwrap();
    let d_part_ref = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4).unwrap();
    let d_part_sm = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4).unwrap();

    let mut ma_ref = cuda::params::QscMoeArgs {
        w13_codes: d_wuc.ptr(),
        w13_params: d_wup.ptr(),
        w2_codes: d_wdc.ptr(),
        w2_params: d_wdp.ptr(),
        w13_exp_scale: 0,
        w2_exp_scale: 0,
        x_bf16: d_xbf.ptr(),
        x_q8: d_xq8.ptr(),
        x_ds: d_xds.ptr(),
        dst2src: d_dst.ptr(),
        expert_offsets: d_eoff.ptr(),
        weights: d_wts.ptr(),
        mid_q8: d_mid_q8_ref.ptr(),
        mid_ds: d_mid_ds_ref.ptr(),
        partials: d_part_ref.ptr(),
        tokens: m as i32,
        top_k: k_exp as i32,
        n_experts: n_exp as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        w13_fmt: 7,
        w2_fmt: 7,
        act_kind: 0,
        gate_cap: 0.0,
        up_cap: 0.0,
        w3_codes: 0,
        w3_params: 0,
        w3_fmt: -1,
        _pad_w3: 0,
    };
    let grid_b = (total_pairs.clamp(32, 256)) as u32;
    unsafe {
        kernels.launch("nt_moe_up_relu2_nvfp4_batch", &LaunchConfig::new([(inter / 32) as u32, grid_b, 1], [256, 1, 1], &stream), &mut ma_ref).unwrap();
        kernels.launch("qsc_moe_w2_nvfp4_hmma", &LaunchConfig::new([grid_b, (hidden as u32).div_ceil(64), 1], [128, 1, 1], &stream), &mut ma_ref).unwrap();
    }
    let mut ma_sm = cuda::params::QscMoeArgs {
        mid_q8: d_mid_q8.ptr(),
        mid_ds: d_mid_ds.ptr(),
        partials: d_part_sm.ptr(),
        ..ma_ref
    };
    let m_pad8 = (m + 7) & !7;
    let fp4_bytes = (m_pad8 * (hidden / 2) + 255) & !255;
    let mut qa = cuda::params::QscQuantXArgs {
        x_bf16: d_xbf.ptr(),
        x_q8: d_part_sm.ptr(),
        x_ds: d_part_sm.ptr() + fp4_bytes as u64,
        rows: m as i32,
        cols: hidden as i32,
    };
    unsafe {
        kernels.launch("qsc_quant_x_nvfp4_sm120", &LaunchConfig::new([m_pad8 as u32, 1, 1], [128, 1, 1], &stream), &mut qa).unwrap();
        kernels.launch("nh_moe_up_relu2_nvfp4_sm120", &LaunchConfig::new([(inter as u32).div_ceil(64), grid_b, 1], [256, 1, 1], &stream), &mut ma_sm).unwrap();
    }
    stream.synchronize().unwrap();
    let mut mq_ref = vec![0i8; total_pairs * inter];
    let mut mq_sm = vec![0i8; total_pairs * inter];
    let mut md_ref = vec![0.0f32; total_pairs * (inter / 16) * 2];
    let mut md_sm = vec![0.0f32; total_pairs * (inter / 16) * 2];
    d_mid_q8_ref.read(0, bytemuck::cast_slice_mut(&mut mq_ref)).unwrap();
    d_mid_q8.read(0, bytemuck::cast_slice_mut(&mut mq_sm)).unwrap();
    d_mid_ds_ref.read(0, bytemuck::cast_slice_mut(&mut md_ref)).unwrap();
    d_mid_ds.read(0, bytemuck::cast_slice_mut(&mut md_sm)).unwrap();
    let mid_ref_f: Vec<f32> = (0..total_pairs * inter).map(|i| (mq_ref[i] as f32) * md_ref[(i / 16) * 2]).collect();
    let mid_sm_f: Vec<f32> = (0..total_pairs * inter).map(|i| (mq_sm[i] as f32) * md_sm[(i / 16) * 2]).collect();
    let cos_up = cosine(&mid_ref_f, &mid_sm_f);
    assert!(cos_up > 0.999, "nh_moe_up_relu2_nvfp4_sm120 vs batch cos={cos_up:.6}");
    unsafe {
        kernels.launch("qsc_quant_mid_q8_to_nvfp4_sm120", &LaunchConfig::new([total_pairs as u32, 1, 1], [32, 1, 1], &stream), &mut ma_sm).unwrap();
        kernels.launch("qsc_moe_w2_nvfp4_sm120", &LaunchConfig::new([(hidden as u32).div_ceil(64), grid_b, 1], [256, 1, 1], &stream), &mut ma_sm).unwrap();
    }
    stream.synchronize().unwrap();
    let mut ref_out = vec![0.0f32; total_pairs * hidden];
    let mut sm_out = vec![0.0f32; total_pairs * hidden];
    d_part_ref.read(0, bytemuck::cast_slice_mut(&mut ref_out)).unwrap();
    d_part_sm.read(0, bytemuck::cast_slice_mut(&mut sm_out)).unwrap();
    let cos = cosine(&ref_out, &sm_out);
    assert!(
        cos > 0.99,
        "nh_moe_up_relu2_nvfp4_sm120 + w2_sm120 vs batch/hmma cos={cos:.6} ref={:?} sm={:?}",
        &ref_out[..8],
        &sm_out[..8]
    );
}

/// Build a 3-layer (`mamba`, `attention`, `mlp`) + inline MTP (`nextn`) toy `nemotron_h` GGUF
/// satisfying NemotronHCuda TP=1/2 constraints (`hd=128`, `d_state=128`, `d_conv=4`, `vocab%64==0`).
fn write_toy_nemotron_h_gguf(gguf_path: &std::path::Path) -> anyhow::Result<()> {
    fn put_s(v: &mut Vec<u8>, s: &str) {
        v.extend_from_slice(&(s.len() as u64).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
    }
    fn kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
        put_s(v, k);
        v.extend_from_slice(&8u32.to_le_bytes());
        put_s(v, val);
    }
    fn kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
        put_s(v, k);
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
        put_s(v, k);
        v.extend_from_slice(&6u32.to_le_bytes());
        v.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_str_arr(v: &mut Vec<u8>, k: &str, vals: &[&str]) {
        put_s(v, k);
        v.extend_from_slice(&9u32.to_le_bytes());
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            put_s(v, s);
        }
    }
    fn f32_b(xs: &[f32]) -> Vec<u8> {
        bytemuck::cast_slice(xs).to_vec()
    }
    fn q8_mat(ne: usize, seed: u64, scale: f32) -> Vec<u8> {
        assert_eq!(ne % 32, 0);
        let xs = det_f32(seed, ne, scale);
        let mut out = Vec::with_capacity((ne / 32) * 34);
        for blk in xs.chunks_exact(32) {
            let amax = blk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &x in blk {
                out.push((x * id).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    }

    let e = 256u64;
    let vocab = 512u64;
    let n_ff = 512u64;
    let n_head = 4u64;
    let n_kv = 2u64;
    let hd = 128u64;
    let n_head_ssm = 8u64;
    let hd_ssm = 64u64;
    let d_inner = n_head_ssm * hd_ssm; // 512
    let d_state = 128u64;
    let n_grp = 2u64;
    let d_xbc = d_inner + 2 * n_grp * d_state; // 1024
    let d_in = d_inner + d_xbc + n_head_ssm;   // 1544
    let norm_vec = |seed: u64, n: usize| -> Vec<u8> {
        let v: Vec<f32> = det_f32(seed, n, 0.1).into_iter().map(|x| x + 1.0).collect();
        f32_b(&v)
    };

    // (name, dims, ggml_ty: 0=F32, 8=Q8_0, bytes)
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    tensors.push(("token_embd.weight".into(), vec![e, vocab], 0, f32_b(&det_f32(100, (e * vocab) as usize, 0.4))));

    // Layer 0: Mamba-2
    tensors.push(("blk.0.attn_norm.weight".into(), vec![e], 0, norm_vec(201, e as usize)));
    tensors.push(("blk.0.ssm_in.weight".into(), vec![e, d_in], 8, q8_mat((e * d_in) as usize, 202, 0.08)));
    tensors.push(("blk.0.ssm_conv1d.weight".into(), vec![4, d_xbc], 0, f32_b(&det_f32(203, (4 * d_xbc) as usize, 0.2))));
    tensors.push(("blk.0.ssm_conv1d.bias".into(), vec![d_xbc], 0, f32_b(&det_f32(204, d_xbc as usize, 0.05))));
    tensors.push(("blk.0.ssm_dt.bias".into(), vec![n_head_ssm], 0, f32_b(&vec![-0.5f32; n_head_ssm as usize])));
    tensors.push(("blk.0.ssm_a".into(), vec![n_head_ssm], 0, f32_b(&vec![-1.2f32; n_head_ssm as usize])));
    tensors.push(("blk.0.ssm_d".into(), vec![n_head_ssm], 0, f32_b(&vec![0.5f32; n_head_ssm as usize])));
    tensors.push(("blk.0.ssm_norm.weight".into(), vec![d_inner], 0, norm_vec(208, d_inner as usize)));
    tensors.push(("blk.0.ssm_out.weight".into(), vec![d_inner, e], 8, q8_mat((d_inner * e) as usize, 209, 0.08)));

    // Layer 1: Attention
    tensors.push(("blk.1.attn_norm.weight".into(), vec![e], 0, norm_vec(301, e as usize)));
    tensors.push(("blk.1.attn_q.weight".into(), vec![e, n_head * hd], 8, q8_mat((e * n_head * hd) as usize, 302, 0.08)));
    tensors.push(("blk.1.attn_k.weight".into(), vec![e, n_kv * hd], 8, q8_mat((e * n_kv * hd) as usize, 303, 0.08)));
    tensors.push(("blk.1.attn_v.weight".into(), vec![e, n_kv * hd], 8, q8_mat((e * n_kv * hd) as usize, 304, 0.08)));
    tensors.push(("blk.1.attn_output.weight".into(), vec![n_head * hd, e], 8, q8_mat((n_head * hd * e) as usize, 305, 0.08)));

    // Layer 2: Dense MLP
    tensors.push(("blk.2.attn_norm.weight".into(), vec![e], 0, norm_vec(401, e as usize)));
    tensors.push(("blk.2.ffn_up.weight".into(), vec![e, n_ff], 8, q8_mat((e * n_ff) as usize, 402, 0.08)));
    tensors.push(("blk.2.ffn_down.weight".into(), vec![n_ff, e], 8, q8_mat((n_ff * e) as usize, 403, 0.08)));

    // Layer 3: Inline MTP (nextn)
    tensors.push(("blk.3.nextn.enorm.weight".into(), vec![e], 0, norm_vec(501, e as usize)));
    tensors.push(("blk.3.nextn.hnorm.weight".into(), vec![e], 0, norm_vec(502, e as usize)));
    tensors.push(("blk.3.nextn.eh_proj.weight".into(), vec![2 * e, e], 8, q8_mat((2 * e * e) as usize, 503, 0.08)));
    tensors.push(("blk.3.attn_norm.weight".into(), vec![e], 0, norm_vec(504, e as usize)));
    tensors.push(("blk.3.attn_q.weight".into(), vec![e, n_head * hd], 8, q8_mat((e * n_head * hd) as usize, 505, 0.08)));
    tensors.push(("blk.3.attn_k.weight".into(), vec![e, n_kv * hd], 8, q8_mat((e * n_kv * hd) as usize, 506, 0.08)));
    tensors.push(("blk.3.attn_v.weight".into(), vec![e, n_kv * hd], 8, q8_mat((e * n_kv * hd) as usize, 507, 0.08)));
    tensors.push(("blk.3.attn_output.weight".into(), vec![n_head * hd, e], 8, q8_mat((n_head * hd * e) as usize, 508, 0.08)));
    tensors.push(("blk.3.post_attention_norm.weight".into(), vec![e], 0, norm_vec(509, e as usize)));
    tensors.push(("blk.3.ffn_up.weight".into(), vec![e, n_ff], 8, q8_mat((e * n_ff) as usize, 510, 0.08)));
    tensors.push(("blk.3.ffn_down.weight".into(), vec![n_ff, e], 8, q8_mat((n_ff * e) as usize, 511, 0.08)));
    tensors.push(("blk.3.nextn.shared_head_norm.weight".into(), vec![e], 0, norm_vec(512, e as usize)));

    tensors.push(("output_norm.weight".into(), vec![e], 0, norm_vec(601, e as usize)));
    tensors.push(("output.weight".into(), vec![e, vocab], 8, q8_mat((e * vocab) as usize, 602, 0.12)));

    let mut kv = Vec::new();
    let mut n_kv_ent = 0u64;
    let align = 32usize;
    kv_u32(&mut kv, "general.alignment", align as u32); n_kv_ent += 1;
    kv_str(&mut kv, "general.architecture", "nemotron_h"); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.block_count", 4); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.embedding_length", e as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.vocab_size", vocab as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.context_length", 1024); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.attention.head_count", n_head as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.attention.head_count_kv", n_kv as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.attention.key_length", hd as u32); n_kv_ent += 1;
    kv_f32(&mut kv, "nemotron_h.attention.layer_norm_rms_epsilon", 1e-5); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.feed_forward_length", n_ff as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.inner_size", d_inner as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.state_size", d_state as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.group_count", n_grp as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.time_step_rank", n_head_ssm as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.head_dim", hd_ssm as u32); n_kv_ent += 1;
    kv_u32(&mut kv, "nemotron_h.ssm.conv_kernel", 4); n_kv_ent += 1;
    kv_str_arr(&mut kv, "nemotron_h.hybrid.layer_type", &["mamba", "attention", "mlp", "nextn"]); n_kv_ent += 1;

    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&n_kv_ent.to_le_bytes());
        buf.extend_from_slice(&kv);
        let mut rel_off = 0u64;
        for (name, dims, ty, data) in &tensors {
            put_s(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
            rel_off += data.len().next_multiple_of(align) as u64;
        }
        let pad = buf.len().next_multiple_of(align) - buf.len();
        buf.resize(buf.len() + pad, 0);
        for (_, _, _, data) in &tensors {
            buf.extend_from_slice(data);
            let p = data.len().next_multiple_of(align) - data.len();
            buf.resize(buf.len() + p, 0);
        }
        std::fs::write(gguf_path, &buf)?;
    }
    Ok(())
}

#[test]
fn nemotron_h_cuda_kv_snapshot_round_trip() -> anyhow::Result<()> {
    let Some(dev) = test_device() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy_nh_snap.gguf");
    write_toy_nemotron_h_gguf(&gguf_path)?;
    let g = gguf::Gguf::open(&gguf_path)?;
    let sc_path = gguf_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let snap = tmp.path().join("nh.kv");
    let prompt: Vec<u32> = vec![3, 7, 15, 29, 41, 63, 97, 131, 17, 25, 33, 49, 55, 61, 73, 89, 101, 113];

    let mut s1 = cuda::NemotronHCuda::open_on_device(dev.clone(), &g, &sc, 256, 64, None, true)?;
    s1.set_kv_snapshot_path(Some(snap.clone()))?;
    let (_t1, _) = s1.generate_stream(&prompt, 6, None, true, &mut |_| true)?;
    let saved_hist = s1.tok_hist().to_vec();
    assert!(s1.save_kv_snapshot()?);

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&[5, 11, 17, 23]);
    let (ref_t2, st1) = s1.generate_stream(&turn2, 8, None, true, &mut |_| true)?;
    assert!(
        st1.cached_tokens >= prompt.len(),
        "NemotronHCuda Turn-2 MTP should hit PromptEnd anchor (>= {}), got {}",
        prompt.len(),
        st1.cached_tokens
    );

    // Cold Turn-2 MTP reference must match warm-prefix Turn-2 MTP bit-exact!
    s1.reset()?;
    let (cold_t2, st_cold) = s1.generate_stream(&turn2, 8, None, true, &mut |_| true)?;
    assert_eq!(st_cold.cached_tokens, 0);
    assert_eq!(ref_t2, cold_t2, "NemotronHCuda warm-prefix Turn-2 MTP diverged from cold MTP");
    drop(s1);

    let mut s2 = cuda::NemotronHCuda::open_on_device(dev.clone(), &g, &sc, 256, 64, None, true)?;
    s2.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(s2.restore_kv_snapshot()?);
    assert_eq!(s2.tok_hist(), saved_hist.as_slice());

    let (got_t2, st2) = s2.generate_stream(&turn2, 8, None, true, &mut |_| true)?;
    assert_eq!(st2.cached_tokens, st1.cached_tokens);
    assert_eq!(got_t2, ref_t2, "NemotronHCuda restored Turn-2 MTP output must be bit-exact");

    let mut s_bad = cuda::NemotronHCuda::open_on_device(dev.clone(), &g, &sc, 512, 64, None, true)?;
    s_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!s_bad.restore_kv_snapshot()?);
    assert!(s_bad.tok_hist().is_empty());

    std::fs::write(&snap, b"QKC1short")?;
    assert!(!s2.restore_kv_snapshot()?);
    assert!(s2.tok_hist().is_empty());
    eprintln!("NemotronHCuda KV snapshot round-trip (hit={}, 8/8 bit-exact) PASSED!", saved_hist.len());
    Ok(())
}

#[test]
fn nemotron_h_cluster_rdma_tp2_matches_tp1() -> anyhow::Result<()> {
    if !cuda::runtime::has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("[skip] nemotron_h_cluster_rdma_tp2_matches_tp1: no CUDA/RoCEv2");
        return Ok(());
    }
    let Some(dev) = test_device() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy_nemotron_h_cluster.gguf");
    write_toy_nemotron_h_gguf(&gguf_path)?;
    let g = gguf::Gguf::open(&gguf_path)?;
    let sc_path = gguf_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = vec![3, 7, 15, 29, 41, 63, 97, 131];
    let mut tp1 = cuda::NemotronHRunner::open_default(&g, &sc, 256, 64, None, true, Some(dev.ordinal()))?;
    let (l1, _) = tp1.eval_logits(&prompt)?;
    let (bat1, _) = tp1.eval_logits_batch(&prompt[..4], &[&prompt[4..6], &prompt[6..8]])?;
    tp1.reset()?;
    let (ref_gen, _) = tp1.generate_stream(&prompt, 12, None, true, &mut |_| true)?;
    drop(tp1);

    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let worker = std::thread::spawn(move || {
        cuda::engine::run_cluster_worker_with_listener(listener, true, dev.ordinal())
    });
    let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
    let mut eng = cuda::NemotronHRunner::open_cluster(dev, &g, &sc, 256, 64, None, true, &peer)?;
    assert!(eng.is_cluster());
    assert!(eng.has_mtp);

    let (l2, _) = eng.eval_logits(&prompt)?;
    let cos = cosine(&l1, &l2);
    assert!(cos > 0.999, "Nemotron-H cluster eval_logits cos={cos:.6}");

    let (bat2, _) = eng.eval_logits_batch(&prompt[..4], &[&prompt[4..6], &prompt[6..8]])?;
    assert_eq!(bat2.len(), 2);
    for q in 0..2 {
        let c = cosine(&bat1[q], &bat2[q]);
        assert!(c > 0.999, "Nemotron-H cluster eval_logits_batch[{q}] cos={c:.6}");
    }

    // Greedy MTP generation over RDMA TP=2 vs plain M=1 and TP=1
    eng.reset()?;
    let (mtp_gen, _) = eng.generate_stream(&prompt, 12, None, true, &mut |_| true)?;
    eng.reset()?;
    let (plain_gen, _) = eng.generate_stream(&prompt, 12, None, false, &mut |_| true)?;
    assert_eq!(mtp_gen, plain_gen, "Nemotron-H cluster MTP vs plain mismatch");
    assert_eq!(plain_gen, ref_gen, "Nemotron-H cluster greedy vs TP=1 mismatch");

    // Sampled replay determinism + SharedVocabGather::ClusterMaster/Worker
    let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 32, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset()?;
    let (sa, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), false, &mut |_| true)?;
    eng.reset()?;
    let (sb, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), false, &mut |_| true)?;
    assert_eq!(sa, sb, "Nemotron-H cluster sampled replay diverged");

    // Early client cancel must unblock Rank 1 via TpTokenGate without desync
    eng.reset()?;
    let mut seen = 0usize;
    let (short_out, _) = eng.generate_stream(&prompt, 12, None, true, &mut |_| {
        seen += 1;
        seen < 4
    })?;
    assert_eq!(short_out, ref_gen[..4]);

    eng.reset()?;
    let (after_cancel, _) = eng.generate_stream(&prompt, 6, None, true, &mut |_| true)?;
    assert_eq!(after_cancel, ref_gen[..6]);

    // Non-MTP BurstEdit over RDMA TP=2 (`NH_NO_MTP=1` synced from Rank 0 -> Rank 1, SpecGovernor
    // bypassed on TP=2 so local wall-clock jitter never diverges verify_batch vs step_m1).
    let prev_no_mtp = std::env::var("NH_NO_MTP").ok();
    unsafe { std::env::set_var("NH_NO_MTP", "1") };
    eng.reset()?;
    let burst_res = eng.generate_stream_with_burst(
        &prompt,
        12,
        None,
        true,
        Some(&ref_gen),
        &[],
        &mut |_| true,
    );
    match prev_no_mtp {
        Some(v) => unsafe { std::env::set_var("NH_NO_MTP", v) },
        None => unsafe { std::env::remove_var("NH_NO_MTP") },
    }
    let (burst_gen, burst_st) = burst_res?;
    assert_eq!(burst_gen, ref_gen, "Nemotron-H cluster non-MTP burst mismatch");
    assert!(burst_st.drafted > 0 && burst_st.accepted > 0, "expected non-MTP burst to draft/accept tokens (got {burst_st:?})");

    eng.shutdown_cluster();
    drop(eng);
    worker.join().expect("nemotron-h worker join")?;
    Ok(())
}
