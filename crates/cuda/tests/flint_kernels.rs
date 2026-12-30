#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{FlintAttnArgs, FlintElemArgs, FlintMoeArgs};
use cuda::runtime::{init, kernel_names_from_elf, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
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
fn flint_ops_cubin_is_embedded_for_each_build_target() -> Result<()> {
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
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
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

/// Direct kernel test for segmented `fl_qk_norm_rope_kv` + `fl_attn_prefill_tc` (`0x80000`)
/// covering both SWA (wrapping past `n_swa`) and Global NoPE: verifies exact parity vs
/// unsegmented sequential attention and zero cross-segment leakage (order invariance).
#[test]
fn flint_segmented_attn_kernel_parity() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let pos0 = 40usize;
    let suf_lens = [5usize, 11usize, 3usize, 9usize];
    let sub_n: usize = suf_lens.iter().sum();

    for &(n_swa, use_rope) in &[(32usize, true), (0usize, false)] {
        let kv_len = if n_swa > 0 { n_swa + 64 } else { pos0 + sub_n + 16 };
        let q_pre: Vec<f32> = (0..pos0 * nh * hd).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let k_pre: Vec<f32> = (0..pos0 * nkv * hd).map(|i| ((i as f32) * 0.023).cos() * 0.5).collect();
        let v_pre: Vec<f32> = (0..pos0 * nkv * hd).map(|i| ((i as f32) * 0.017).sin() * 0.4).collect();
        let q_suf: Vec<f32> = (0..sub_n * nh * hd).map(|i| ((i as f32) * 0.041 + 1.0).sin() * 0.5).collect();
        let k_suf: Vec<f32> = (0..sub_n * nkv * hd).map(|i| ((i as f32) * 0.029 + 2.0).cos() * 0.5).collect();
        let v_suf: Vec<f32> = (0..sub_n * nkv * hd).map(|i| ((i as f32) * 0.019 + 3.0).sin() * 0.4).collect();
        let qk_norms: Vec<f32> = (0..2 * hd).map(|i| 0.8 + 0.003 * (i as f32)).collect();
        let sinks: Vec<f32> = (0..nh).map(|h| -1.5 + 0.2 * (h as f32)).collect();

        let d_norms = DeviceBuffer::alloc(&ctx, qk_norms.len() * 4)?;
        d_norms.write(0, bytemuck::cast_slice(&qk_norms))?;
        let d_sinks = DeviceBuffer::alloc(&ctx, sinks.len() * 4)?;
        d_sinks.write(0, bytemuck::cast_slice(&sinks))?;
        let kv_bytes = kv_len * 2 * nkv * 64 * 4;
        let d_kv = DeviceBuffer::alloc(&ctx, kv_bytes)?;
        let d_q = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd * 4)?;
        let d_k = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nkv * hd * 4)?;
        let d_v = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nkv * hd * 4)?;
        let d_obf = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd)?;
        let d_ods = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * 8 * 8)?;
        let d_frame = DeviceBuffer::alloc(&ctx, (4 + sub_n + 2 * suf_lens.len()) * 4)?;

        let run_unseg_prefix = |d_kv: &DeviceBuffer| -> Result<()> {
            d_kv.zero()?;
            d_q.write(0, bytemuck::cast_slice(&q_pre))?;
            d_k.write(0, bytemuck::cast_slice(&k_pre))?;
            d_v.write(0, bytemuck::cast_slice(&v_pre))?;
            let frame = [0u32, 0, 0, pos0 as u32];
            d_frame.write(0, bytemuck::cast_slice(&frame))?;
            let mut aa = FlintAttnArgs {
                q: d_q.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(),
                qk_norms: d_norms.ptr(), sinks: d_sinks.ptr(), kv_cache: d_kv.ptr(),
                part_o: 0, part_ml: 0,
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(),
                frame: d_frame.ptr(),
                m: pos0 as i32, layer_slot: 0, kv_len: kv_len as i32,
                n_head: nh as i32, n_kv: nkv as i32, n_swa: n_swa as i32,
                split_k_and_flags: 1 | if use_rope { 0x20000 } else { 0 },
                eps: 1e-6, rope_base: 10000.0, kq_scale: (hd as f32).sqrt().recip(),
            };
            unsafe {
                kernels.launch("fl_qk_norm_rope_kv", &LaunchConfig::new([(nh + nkv) as u32, pos0 as u32, 1], [128, 1, 1], &stream), &mut aa)?;
            }
            stream.synchronize()
        };

        // 1. Sequential reference: each segment runs alone after prefix.
        let mut seq_outs: Vec<Vec<u16>> = Vec::new();
        let mut off = 0usize;
        for &slen in &suf_lens {
            run_unseg_prefix(&d_kv)?;
            d_q.write(0, bytemuck::cast_slice(&q_suf[off * nh * hd..(off + slen) * nh * hd]))?;
            d_k.write(0, bytemuck::cast_slice(&k_suf[off * nkv * hd..(off + slen) * nkv * hd]))?;
            d_v.write(0, bytemuck::cast_slice(&v_suf[off * nkv * hd..(off + slen) * nkv * hd]))?;
            let frame = [pos0 as u32, 0, 0, slen as u32];
            d_frame.write(0, bytemuck::cast_slice(&frame))?;
            let mut aa = FlintAttnArgs {
                q: d_q.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(),
                qk_norms: d_norms.ptr(), sinks: d_sinks.ptr(), kv_cache: d_kv.ptr(),
                part_o: 0, part_ml: 0,
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(),
                frame: d_frame.ptr(),
                m: slen as i32, layer_slot: 0, kv_len: kv_len as i32,
                n_head: nh as i32, n_kv: nkv as i32, n_swa: n_swa as i32,
                split_k_and_flags: 1 | if use_rope { 0x20000 } else { 0 },
                eps: 1e-6, rope_base: 10000.0, kq_scale: (hd as f32).sqrt().recip(),
            };
            let toks_per_cta = (128 / (nh / nkv)).max(1);
            unsafe {
                kernels.launch("fl_qk_norm_rope_kv", &LaunchConfig::new([(nh + nkv) as u32, slen as u32, 1], [128, 1, 1], &stream), &mut aa)?;
                kernels.launch("fl_attn_prefill_tc", &LaunchConfig::new([(slen as u32).div_ceil(toks_per_cta as u32), nkv as u32, 1], [256, 1, 1], &stream), &mut aa)?;
            }
            stream.synchronize()?;
            let mut got = vec![0u16; slen * nh * hd];
            d_obf.read(0, bytemuck::cast_slice_mut(&mut got))?;
            seq_outs.push(got);
            off += slen;
        }

        // 2. Segmented batch (forward order AND reversed order).
        for rev in [false, true] {
            run_unseg_prefix(&d_kv)?;
            let order: Vec<usize> = if rev { (0..suf_lens.len()).rev().collect() } else { (0..suf_lens.len()).collect() };
            let mut q_pack = Vec::with_capacity(sub_n * nh * hd);
            let mut k_pack = Vec::with_capacity(sub_n * nkv * hd);
            let mut v_pack = Vec::with_capacity(sub_n * nkv * hd);
            let mut frame = vec![0u32; 4 + sub_n + 2 * suf_lens.len()];
            let stab = 4 + sub_n;
            frame[0] = pos0 as u32;
            frame[2] = stab as u32;
            frame[3] = sub_n as u32;
            let mut cur_off = 0usize;
            let mut max_slen = 0usize;
            let mut seg_starts = vec![0usize; suf_lens.len()];
            for (s, &idx) in order.iter().enumerate() {
                let src_off: usize = suf_lens[..idx].iter().sum();
                let slen = suf_lens[idx];
                q_pack.extend_from_slice(&q_suf[src_off * nh * hd..(src_off + slen) * nh * hd]);
                k_pack.extend_from_slice(&k_suf[src_off * nkv * hd..(src_off + slen) * nkv * hd]);
                v_pack.extend_from_slice(&v_suf[src_off * nkv * hd..(src_off + slen) * nkv * hd]);
                for lt in 0..slen {
                    frame[4 + cur_off + lt] = (pos0 + lt) as u32;
                }
                frame[stab + 2 * s] = cur_off as u32;
                frame[stab + 2 * s + 1] = slen as u32;
                seg_starts[idx] = cur_off;
                max_slen = max_slen.max(slen);
                cur_off += slen;
            }
            d_q.write(0, bytemuck::cast_slice(&q_pack))?;
            d_k.write(0, bytemuck::cast_slice(&k_pack))?;
            d_v.write(0, bytemuck::cast_slice(&v_pack))?;
            d_frame.write(0, bytemuck::cast_slice(&frame))?;
            let mut aa = FlintAttnArgs {
                q: d_q.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(),
                qk_norms: d_norms.ptr(), sinks: d_sinks.ptr(), kv_cache: d_kv.ptr(),
                part_o: 0, part_ml: 0,
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(),
                frame: d_frame.ptr(),
                m: sub_n as i32, layer_slot: 0, kv_len: kv_len as i32,
                n_head: nh as i32, n_kv: nkv as i32, n_swa: n_swa as i32,
                split_k_and_flags: 1 | if use_rope { 0x20000 } else { 0 } | 0x80000,
                eps: 1e-6, rope_base: 10000.0, kq_scale: (hd as f32).sqrt().recip(),
            };
            let toks_per_cta = (128 / (nh / nkv)).max(1);
            unsafe {
                kernels.launch("fl_qk_norm_rope_kv", &LaunchConfig::new([(nh + nkv) as u32, sub_n as u32, 1], [128, 1, 1], &stream), &mut aa)?;
                kernels.launch("fl_attn_prefill_tc", &LaunchConfig::new([(max_slen as u32).div_ceil(toks_per_cta as u32), nkv as u32, suf_lens.len() as u32], [256, 1, 1], &stream), &mut aa)?;
            }
            stream.synchronize()?;
            let mut got_all = vec![0u16; sub_n * nh * hd];
            d_obf.read(0, bytemuck::cast_slice_mut(&mut got_all))?;
            for (idx, &slen) in suf_lens.iter().enumerate() {
                let s0 = seg_starts[idx] * nh * hd;
                let s1 = s0 + slen * nh * hd;
                assert_eq!(
                    &got_all[s0..s1],
                    seq_outs[idx].as_slice(),
                    "segmented attn mismatch (n_swa={n_swa}, rev={rev}, seg={idx})"
                );
            }
        }
    }
    Ok(())
}

/// Real-checkpoint 5-invariant test + Q=8 speedup benchmark for `FlintCuda::eval_logits_batch`.
/// Run with: `FLINT_TEST_GGUF=~/models/flint-gb10/Flint-v1.1-NVFP4.gguf cargo test --release --locked --no-default-features --features cuda -p cuda --test flint_kernels flint_real_eval_logits_batch_invariants -- --ignored --nocapture`
#[test]
#[ignore]
fn flint_real_eval_logits_batch_invariants() -> Result<()> {
    let path = std::env::var("FLINT_TEST_GGUF").expect("set FLINT_TEST_GGUF");
    init()?;
    let dev = Device::get(0)?;
    let g = gguf::Gguf::open(std::path::Path::new(&path))?;
    let sc = sidecar::Sidecar::open(&std::path::Path::new(&path).with_extension("qsc"))?;
    let mut runner = cuda::flint::FlintCuda::open_on_device(dev, &g, &sc, 8192, 512)?;

    let prefix: Vec<u32> = (100u32..700u32).collect(); // 600 > n_swa (512) -> exercises SWA ring wrap!
    let sufs: Vec<Vec<u32>> = (0..8)
        .map(|q| (0..18 + (q % 5) * 4).map(|i| 500 + (q as u32) * 37 + (i as u32)).collect())
        .collect();
    let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();

    // 1. Sequential reference (primed prefix + 8 sequential eval_local_logits)
    let _ = runner.prime_prefix(&prefix)?;
    let t_seq = std::time::Instant::now();
    let mut seq_logits = Vec::with_capacity(sufs.len());
    for s in &suf_refs {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        let (l, _) = runner.eval_local_logits(&full)?;
        seq_logits.push(l);
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;

    // 2. Batched forward & reversed (warm prefix)
    let _ = runner.prime_prefix(&prefix)?;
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
        "Flint Q=8 eval_logits_batch (prefix=600 > SWA 512): seq={seq_ms:.1} ms | batch={bat_ms:.1} ms ({:.2}x) | cached={cached} | min_cos={min_cos:.6} | max|bat-seq|={max_seq_diff:.4} | max|bat-rev|={max_rev_diff:.6} | argmax={argmax_match}/{}",
        seq_ms / bat_ms,
        sufs.len()
    );
    assert!(max_rev_diff < 1e-4, "order invariance failed: {max_rev_diff}");
    assert!(min_cos > 0.998, "sequential cosine parity failed: {min_cos}");
    assert!(argmax_match >= sufs.len() - 2, "argmax mismatch: {argmax_match}/{}", sufs.len());

    // 3. Edge cases: empty suffixes, empty suffix error, Q=1, ctx overflow
    assert!(runner.eval_logits_batch(&prefix, &[])?.0.is_empty());
    assert!(runner.eval_logits_batch(&prefix, &[&[]]).is_err());
    assert!(runner.eval_logits_batch(&prefix, &[&vec![1u32; 9000]]).is_err());
    let (q1, _) = runner.eval_logits_batch(&prefix, &[suf_refs[0]])?;
    let d_q1 = q1[0].iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_q1 < 1e-4, "Q=1 mismatch: {d_q1}");

    // 4. Prefix immutability + follow-up sequential eval_local_logits
    let mut full0 = prefix.clone();
    full0.extend_from_slice(suf_refs[0]);
    let (after_logits, after_hit) = runner.eval_local_logits(&full0)?;
    assert_eq!(after_hit, prefix.len(), "prefix should remain cached after batch");
    let d_after = after_logits.iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_after < 1e-4, "post-batch eval_local_logits mismatch: {d_after}");

    Ok(())
}
