#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{FlintAttnArgs, FlintElemArgs, FlintMoeArgs};
use cuda::runtime::{cubins_for_arch, init, kernel_names_from_elf, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use half::bf16;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return None;
    }
    let dev = match Device::get(0) {
        Ok(d) => d,
        Err(e) => {
            if req {
                panic!("Device(0) required: {e}");
            }
            return None;
        }
    };
    let sm = Sm::from_cc(dev.compute_capability().unwrap());
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();
    Some((dev, ctx, stream, kernels))
}

#[test]
fn flint_ops_cubin_is_embedded_for_both_sm86_and_sm120a() -> Result<()> {
    let expected = [
        "fl_embed_lookup",
        "fl_res_add_rmsnorm_q8",
        "fl_qk_norm_rope_kv",
        "fl_attn_splitk_part",
        "fl_attn_reduce_sink_q8",
        "fl_router_topk",
        "fl_swiglu_q8",
        "fl_moe_shexp_combine",
    ];
    for arch in ["sm_86", "sm_120a"] {
        let (_a, tbl) = cubins_for_arch(arch).unwrap_or_else(|| panic!("missing cubins for {arch}"));
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "flint_ops")
            .unwrap_or_else(|| panic!("missing flint_ops in {arch}"));
        let syms = kernel_names_from_elf(elf)?;
        for &k in &expected {
            assert!(syms.iter().any(|s| s == k), "{arch} flint_ops missing symbol {k}");
        }
    }
    Ok(())
}

#[test]
fn flint_attn_sink_rope_swa_and_sigmoid_router_match_cpu_reference() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    // 1. Learned attn_sinks + SWA-ring + NeoX RoPE + Q8_0 KV test
    {
        let (nh, nkv, hd, n_swa, kv_len, sk) = (8usize, 1usize, 128usize, 6usize, 16usize, 4usize);
        let seq_len = 10usize; // crosses SWA-6!
        let qk_norms = vec![1.0f32; 2 * hd];
        let sinks: Vec<f32> = (0..nh).map(|i| -0.5 + 0.3 * i as f32).collect();

        let d_qkn = DeviceBuffer::alloc(&ctx, qk_norms.len() * 4)?;
        d_qkn.write(0, bytemuck::cast_slice(&qk_norms))?;
        let d_sinks = DeviceBuffer::alloc(&ctx, sinks.len() * 4)?;
        d_sinks.write(0, bytemuck::cast_slice(&sinks))?;
        let d_q = DeviceBuffer::alloc(&ctx, nh * hd * 4)?;
        let d_k = DeviceBuffer::alloc(&ctx, nkv * hd * 4)?;
        let d_v = DeviceBuffer::alloc(&ctx, nkv * hd * 4)?;
        let d_kv = DeviceBuffer::alloc(&ctx, kv_len * 2 * nkv * 34 * 4)?;
        d_kv.zero()?;
        let d_po = DeviceBuffer::alloc(&ctx, sk * nh * hd * 4)?;
        let d_pml = DeviceBuffer::alloc(&ctx, sk * nh * 8)?;
        let d_obf = DeviceBuffer::alloc(&ctx, nh * hd * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, nh * hd)?;
        let d_ods = DeviceBuffer::alloc(&ctx, nh * (hd / 16) * 8)?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;

        let mut k_hist = Vec::<Vec<f32>>::new();
        let mut v_hist = Vec::<Vec<f32>>::new();
        let mut last_q = Vec::<f32>::new();

        let apply_rope = |vec: &mut [f32], pos: usize| {
            for i in 0..64 {
                let freq = 10_000.0f32.powf(-2.0 * i as f32 / 128.0);
                let (s, c) = (pos as f32 * freq).sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + 64];
                vec[i] = x0 * c - x1 * s;
                vec[i + 64] = x0 * s + x1 * c;
            }
        };

        for pos in 0..seq_len {
            let mut q_h: Vec<f32> = (0..nh * hd).map(|i| ((pos * 19 + i) as f32 * 0.09).sin()).collect();
            let mut k_h: Vec<f32> = (0..nkv * hd).map(|i| ((pos * 13 + i) as f32 * 0.07).cos()).collect();
            let v_h: Vec<f32> = (0..nkv * hd).map(|i| ((pos * 11 + i) as f32 * 0.05).sin()).collect();
            d_q.write_async(0, bytemuck::cast_slice(&q_h), &stream)?;
            d_k.write_async(0, bytemuck::cast_slice(&k_h), &stream)?;
            d_v.write_async(0, bytemuck::cast_slice(&v_h), &stream)?;
            d_fr.write_async(0, bytemuck::cast_slice(&[pos as u32, 0, 0, 0]), &stream)?;

            // CPU mirror
            for h in 0..nh {
                let sl = &mut q_h[h * hd..(h + 1) * hd];
                let sc = (sl.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt().recip();
                for v in sl.iter_mut() { *v *= sc; }
                apply_rope(sl, pos);
            }
            {
                let sc = (k_h.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt().recip();
                for v in k_h.iter_mut() { *v *= sc; }
                apply_rope(&mut k_h, pos);
            }
            k_hist.push(k_h);
            v_hist.push(v_h);
            last_q = q_h;

            let mut aa = FlintAttnArgs {
                q: d_q.ptr(),
                k_in: d_k.ptr(),
                v_in: d_v.ptr(),
                qk_norms: d_qkn.ptr(),
                sinks: d_sinks.ptr(),
                kv_cache: d_kv.ptr(),
                part_o: d_po.ptr(),
                part_ml: d_pml.ptr(),
                out_bf16: d_obf.ptr(),
                out_q8: d_oq8.ptr(),
                out_ds: d_ods.ptr(),
                frame: d_fr.ptr(),
                m: 1,
                layer_slot: 0,
                kv_len: kv_len as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa: n_swa as i32,
                split_k_and_flags: (sk as i32) | 0x10000 | 0x20000, // Q8_0 KV + RoPE
                eps: 1e-6,
                rope_base: 10_000.0,
                kq_scale: (hd as f32).sqrt().recip(),
            };
            unsafe {
                kernels.launch("fl_qk_norm_rope_kv", &LaunchConfig::new([(nh + nkv) as u32, 1, 1], [128, 1, 1], &stream), &mut aa)?;
                kernels.launch("fl_attn_splitk_part", &LaunchConfig::new([nh as u32, sk as u32, 1], [128, 1, 1], &stream), &mut aa)?;
                kernels.launch("fl_attn_reduce_sink_q8", &LaunchConfig::new([nh as u32, 1, 1], [128, 1, 1], &stream), &mut aa)?;
            }
        }
        stream.synchronize()?;

        let mut got_bf = vec![0u16; nh * hd];
        d_obf.read(0, bytemuck::cast_slice_mut(&mut got_bf))?;
        let k_min = seq_len - n_swa;
        let kq_sc = (hd as f32).sqrt().recip();
        for h in 0..nh {
            let qh = &last_q[h * hd..(h + 1) * hd];
            let mut logits = Vec::new();
            let mut mx = sinks[h];
            for p in k_min..seq_len {
                let s: f32 = qh.iter().zip(&k_hist[p]).map(|(a, b)| a * b).sum::<f32>() * kq_sc;
                mx = mx.max(s);
                logits.push(s);
            }
            let mut denom = (sinks[h] - mx).exp();
            let mut out = vec![0.0f32; hd];
            for (idx, &s) in logits.iter().enumerate() {
                let w = (s - mx).exp();
                denom += w;
                for d in 0..hd {
                    out[d] += w * v_hist[k_min + idx][d];
                }
            }
            for d in 0..hd {
                let want = out[d] / denom;
                let got = bf16::from_bits(got_bf[h * hd + d]).to_f32();
                assert!((got - want).abs() < 2e-2, "flint attn sink/SWA mismatch h={h} d={d}: got={got} want={want}");
            }
        }
    }

    // 2. Sigmoid top-6 router + sum-norm parity
    {
        let (m, ne, k_sel) = (3usize, 256usize, 6usize);
        let rlog: Vec<f32> = (0..m * ne).map(|i| ((i as f32) * 0.29).sin() * 2.5).collect();
        let d_rl = DeviceBuffer::alloc(&ctx, rlog.len() * 4)?;
        d_rl.write(0, bytemuck::cast_slice(&rlog))?;
        let d_ids = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_wts = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_eoff = DeviceBuffer::alloc(&ctx, (ne + 1) * 4)?;
        let d_d2s = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let mut ma = FlintMoeArgs {
            router_logits: d_rl.ptr(),
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_eoff.ptr(),
            dst2src: d_d2s.ptr(),
            m: m as i32,
            n_experts: ne as i32,
            top_k: k_sel as i32,
            gating_and_flags: 2 | 0x100, // sigmoid + sum-norm
            route_scale: 1.0,
            ..Default::default()
        };
        unsafe {
            kernels.launch("fl_router_topk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut ma)?;
        }
        stream.synchronize()?;

        let mut got_ids = vec![0i32; m * k_sel];
        let mut got_wts = vec![0.0f32; m * k_sel];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
        d_wts.read(0, bytemuck::cast_slice_mut(&mut got_wts))?;
        for mi in 0..m {
            let sl = &rlog[mi * ne..(mi + 1) * ne];
            let sigs: Vec<f32> = sl.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| sigs[b].total_cmp(&sigs[a]).then(a.cmp(&b)));
            order.truncate(k_sel);
            let wsum: f32 = order.iter().map(|&i| sigs[i]).sum::<f32>().max(6.103515625e-5);
            for r in 0..k_sel {
                assert_eq!(got_ids[mi * k_sel + r] as usize, order[r]);
                assert!((got_wts[mi * k_sel + r] - sigs[order[r]] / wsum).abs() < 1e-5);
            }
        }
    }

    // 3. Residual add + RMSNorm parity
    {
        let (m, dim) = (2usize, 64usize);
        let h_in: Vec<f32> = (0..m * dim).map(|i| ((i as f32) * 0.17).sin()).collect();
        let sub_in: Vec<f32> = (0..m * dim).map(|i| ((i as f32) * 0.13).cos() * 0.5).collect();
        let nw: Vec<f32> = vec![1.25f32; dim];
        let d_h = DeviceBuffer::alloc(&ctx, h_in.len() * 4)?;
        d_h.write(0, bytemuck::cast_slice(&h_in))?;
        let d_s = DeviceBuffer::alloc(&ctx, sub_in.len() * 4)?;
        d_s.write(0, bytemuck::cast_slice(&sub_in))?;
        let d_nw = DeviceBuffer::alloc(&ctx, nw.len() * 4)?;
        d_nw.write(0, bytemuck::cast_slice(&nw))?;
        let d_obf = DeviceBuffer::alloc(&ctx, m * dim * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, m * dim)?;
        let d_ods = DeviceBuffer::alloc(&ctx, m * (dim / 16) * 8)?;
        let mut ea = FlintElemArgs {
            h: d_h.ptr(),
            sub_in: d_s.ptr(),
            norm_w: d_nw.ptr(),
            out_bf16: d_obf.ptr(),
            out_q8: d_oq8.ptr(),
            out_ds: d_ods.ptr(),
            m: m as i32,
            dim: dim as i32,
            flags: 0,
            eps: 1e-6,
            ..Default::default()
        };
        unsafe {
            kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream), &mut ea)?;
        }
        stream.synchronize()?;
        let mut got_bf = vec![0u16; m * dim];
        d_obf.read(0, bytemuck::cast_slice_mut(&mut got_bf))?;
        for mi in 0..m {
            let sum_v: Vec<f32> = (0..dim).map(|c| h_in[mi * dim + c] + sub_in[mi * dim + c]).collect();
            let sc = (sum_v.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6).sqrt().recip();
            for c in 0..dim {
                let want = bf16::from_f32(sum_v[c] * sc * 1.25).to_f32();
                let got = bf16::from_bits(got_bf[mi * dim + c]).to_f32();
                assert!((got - want).abs() < 1e-4);
            }
        }
    }

    Ok(())
}
