#![cfg(feature = "cuda")]

use cuda::params::AsrOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, HostMappedBuffer, Kernels, LaunchConfig, Stream};

fn test_device() -> Option<Device> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let ord = std::env::var("LUNATIC_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    match Device::get(ord) {
        Ok(dev) => Some(dev),
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA device {ord} required: {e}"),
        Err(_) => None,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[test]
fn dflash_ops_cubin_is_embedded_for_each_build_target() {
    for &(sm, cubins) in cuda::CUBIN_TABLES {
        let found = cubins.iter().find(|&&(name, _)| name == "dflash_ops");
        assert!(found.is_some(), "dflash_ops cubin missing for {sm:?}");
        assert!(!found.unwrap().1.is_empty(), "empty dflash_ops cubin for {sm:?}");
    }
}

#[test]
fn df_shortlist_refresh_updates_canonical_and_tiled_rows() -> anyhow::Result<()> {
    let Some(dev) = test_device() else { return Ok(()) };
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let upload = |words: &[u32]| -> anyhow::Result<DeviceBuffer> {
        let buf = DeviceBuffer::alloc(&ctx, words.len() * 4)?;
        buf.write(0, bytemuck::cast_slice(words))?;
        Ok(buf)
    };
    // Two adjacent slots on opposite sides of a tile boundary, and one
    // near the end of the second tile. Leave other rows as sentinels.
    let pairs = [63u32, 2, 64, 0, 126, 1];
    let map = upload(&pairs)?;
    let blocks = 26;
    let data = |words| (0..3 * blocks * words).map(|i| i as u32 + 1).collect::<Vec<_>>();
    let codes = data(32);
    let params = data(4);
    let c = upload(&codes)?;
    let p = upload(&params)?;
    let empty = |words| upload(&vec![0; 128 * blocks * words]);
    let (dc, dp, tc, tp) = (empty(32)?, empty(4)?, empty(32)?, empty(4)?);
    let mut ga = AsrOpArgs {
        b0: c.ptr(), b1: dc.ptr(), b2: p.ptr(), b3: dp.ptr(), b4: map.ptr(),
        b5: tc.ptr(), b6: tp.ptr(), a0: (blocks * 128) as u32, a1: (blocks * 16) as u32,
        ..Default::default()
    };
    unsafe {
        kernels.launch("df_gather_shortlist_rows",
            &LaunchConfig::new([3, 1, 1], [256, 1, 1], &stream), &mut ga)?;
    }
    stream.synchronize()?;
    for (src, linear, tiled, words) in [(&codes, dc, tc, 32), (&params, dp, tp, 4)] {
        let mut plain = vec![0u32; 128 * blocks * words];
        let mut packed = plain.clone();
        linear.read(0, bytemuck::cast_slice_mut(&mut plain))?;
        tiled.read(0, bytemuck::cast_slice_mut(&mut packed))?;
        for row in 0..128 {
            let pair = pairs.chunks_exact(2).find(|pair| pair[0] == row as u32);
            for b in 0..blocks {
                let offset = (row * blocks + b) * words;
                let tile = ((row / 64 * blocks + b) * 64 + row % 64) * words;
                for i in 0..words {
                    let want = pair.map_or(0, |pair| src[(pair[1] as usize * blocks + b) * words + i]);
                    assert_eq!(plain[offset + i], want);
                    assert_eq!(packed[tile + i], want);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn df_conv_op_kv_commit_and_block_attn_match_cpu() {
    let Some(dev) = test_device() else { return };
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, dev.sm().unwrap()).unwrap();

    // 1. Grouped Dynamic Causal Conv (`side=0` prepare & `side=1` finish+residual)
    let b = 8usize;
    let h = 672usize; // multiple CTAs per token, with a partial last CTA
    let kern = 2usize;
    let gsz = 16usize;
    let ng = h / gsz;
    let dyn_dim = 2 * kern * ng;

    let x_f32: Vec<f32> = (0..b * h).map(|i| (((i * 37 + 13) % 199) as f32 - 99.0) * 0.02).collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
    let x_bf_ref: Vec<f32> = x_bf16.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
    let base_k: Vec<f32> = (0..2 * kern * h).map(|i| (((i * 53 + 7) % 101) as f32 - 50.0) * 0.015).collect();
    let dyn_k: Vec<f32> = (0..b * dyn_dim).map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.01).collect();
    let res_init: Vec<f32> = (0..b * h).map(|i| (((i * 41 + 3) % 127) as f32 - 63.0) * 0.03).collect();

    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf16.len() * 2).unwrap();
    let d_xf32 = DeviceBuffer::alloc(&ctx, x_f32.len() * 4).unwrap();
    let d_base = DeviceBuffer::alloc(&ctx, base_k.len() * 4).unwrap();
    let d_dyn = DeviceBuffer::alloc(&ctx, dyn_k.len() * 4).unwrap();
    let d_res = DeviceBuffer::alloc(&ctx, res_init.len() * 4).unwrap();
    let d_obf = DeviceBuffer::alloc(&ctx, b * h * 2).unwrap();
    let d_oq8 = DeviceBuffer::alloc(&ctx, b * h).unwrap();
    let d_ods = DeviceBuffer::alloc(&ctx, b * (h / 16) * 8).unwrap();

    d_xbf.write(0, bytemuck::cast_slice(&x_bf16)).unwrap();
    d_xf32.write(0, bytemuck::cast_slice(&x_f32)).unwrap();
    d_base.write(0, bytemuck::cast_slice(&base_k)).unwrap();
    d_dyn.write(0, bytemuck::cast_slice(&dyn_k)).unwrap();
    d_res.write(0, bytemuck::cast_slice(&res_init)).unwrap();

    let mut c0 = AsrOpArgs {
        b0: d_xbf.ptr(), b1: d_base.ptr(), b2: d_dyn.ptr(),
        b4: d_obf.ptr(), b5: d_oq8.ptr(), b6: d_ods.ptr(),
        a0: h as u32, a1: (kern as u32) | ((gsz as u32) << 16), a2: 0,
        ..Default::default()
    };
    let mut c1 = AsrOpArgs {
        b0: d_xf32.ptr(), b1: d_base.ptr(), b2: d_dyn.ptr(), b3: d_res.ptr(),
        a0: h as u32, a1: (kern as u32) | ((gsz as u32) << 16), a2: 1,
        ..Default::default()
    };
    unsafe {
        let grid = [b as u32, h.div_ceil(256) as u32, 1];
        kernels.launch("df_conv_op_q8", &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut c0).unwrap();
        kernels.launch("df_conv_op_q8", &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut c1).unwrap();
    }
    stream.synchronize().unwrap();

    let mut gpu_c0_raw = vec![0u16; b * h];
    let mut gpu_res = vec![0.0f32; b * h];
    d_obf.read(0, bytemuck::cast_slice_mut(&mut gpu_c0_raw)).unwrap();
    d_res.read(0, bytemuck::cast_slice_mut(&mut gpu_res)).unwrap();
    let gpu_c0: Vec<f32> = gpu_c0_raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();

    let mut cpu_c0 = vec![0.0f32; b * h];
    let mut cpu_res = res_init.clone();
    for t in 0..b {
        for c in 0..h {
            let grp = c / gsz;
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            for tap in 0..kern {
                if t >= tap {
                    let w0 = base_k[tap * h + c] + dyn_k[t * dyn_dim + tap * ng + grp];
                    acc0 = w0.mul_add(x_bf_ref[(t - tap) * h + c], acc0);
                    let w1 = base_k[(kern + tap) * h + c] + dyn_k[t * dyn_dim + (kern + tap) * ng + grp];
                    acc1 += w1 * x_f32[(t - tap) * h + c];
                }
            }
            cpu_c0[t * h + c] = acc0;
            cpu_res[t * h + c] += acc1;
        }
    }
    assert!(cosine(&cpu_c0, &gpu_c0) > 0.9999, "df_conv_op side=0 cos={}", cosine(&cpu_c0, &gpu_c0));
    assert!(cosine(&cpu_res, &gpu_res) > 0.99999, "df_conv_op side=1 cos={}", cosine(&cpu_res, &gpu_res));

    // Requantize the CPU oracle using the same 32-wide scale, and verify
    // each half-warp's signed sum. Use fused multiply-add like the GPU.
    let mut gpu_codes = vec![0i8; b * h];
    let mut gpu_ds = vec![[0f32; 2]; b * h / 16];
    d_oq8.read(0, bytemuck::cast_slice_mut(&mut gpu_codes)).unwrap();
    d_ods.read(0, bytemuck::cast_slice_mut(&mut gpu_ds)).unwrap();
    for (group, xs) in cpu_c0.chunks_exact(32).enumerate() {
        let peak = xs.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
        for (half, row) in xs.chunks_exact(16).enumerate() {
            let i = 2 * group + half;
            let mut sum = 0.0;
            for (lane, x) in row.iter().enumerate() {
                let code = (x * inv).round_ties_even().clamp(-127.0, 127.0);
                assert_eq!(gpu_codes[i * 16 + lane], code as i8);
                sum += code;
            }
            let d = peak / 127.0;
            assert_eq!(gpu_ds[i], [d, d * sum]);
        }
    }
    // 2. KV Commit (with ring wrap!) + QK Prep + Block Attention (both causal+SWA and non-causal+full!)
    let nh = 8usize;
    let nkv = 2usize;
    let hd = 128usize;
    let ctx_len = 22usize;
    let ring_cap = 16usize; // forces wrap-around at pos 16..21!
    let eps = 1e-6f32;
    let rope_base = 10_000.0f32;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let ctx_k: Vec<f32> = (0..ctx_len * nkv * hd).map(|i| (((i * 61 + 5) % 211) as f32 - 105.0) * 0.02).collect();
    let ctx_v: Vec<f32> = (0..ctx_len * nkv * hd).map(|i| (((i * 47 + 17) % 197) as f32 - 98.0) * 0.02).collect();
    let q_in: Vec<f32> = (0..b * nh * hd).map(|i| (((i * 71 + 9) % 223) as f32 - 111.0) * 0.02).collect();
    let nk_in: Vec<f32> = (0..b * nkv * hd).map(|i| (((i * 83 + 3) % 193) as f32 - 96.0) * 0.02).collect();
    let nv_in: Vec<f32> = (0..b * nkv * hd).map(|i| (((i * 59 + 19) % 181) as f32 - 90.0) * 0.02).collect();
    let q_nw: Vec<f32> = (0..hd).map(|i| 0.8 + 0.003 * (i as f32)).collect();
    let k_nw: Vec<f32> = (0..hd).map(|i| 0.9 + 0.002 * (i as f32)).collect();

    let norm_rope = |vec: &[f32], nw: &[f32], pos: usize| -> Vec<f32> {
        let ss: f32 = vec.iter().map(|&v| v * v).sum();
        let rrms = 1.0 / (ss / hd as f32 + eps).sqrt();
        let mut s: Vec<f32> = vec.iter().zip(nw).map(|(&v, &w)| v * rrms * w).collect();
        let half = hd / 2;
        for i in 0..half {
            let ang = (pos as f32) * rope_base.powf(-2.0 * i as f32 / hd as f32);
            let (si, co) = ang.sin_cos();
            let (x0, x1) = (s[i], s[i + half]);
            s[i] = x0 * co - x1 * si;
            s[i + half] = x0 * si + x1 * co;
        }
        s
    };

    for &(causal, swa_win, cap) in &[(true, 12usize, ring_cap), (false, 0usize, 64usize)] {
        let d_ck = DeviceBuffer::alloc(&ctx, ctx_k.len() * 4).unwrap();
        let d_cv = DeviceBuffer::alloc(&ctx, ctx_v.len() * 4).unwrap();
        let d_kr = DeviceBuffer::alloc(&ctx, cap * nkv * hd * 2).unwrap();
        let d_vr = DeviceBuffer::alloc(&ctx, cap * nkv * hd * 2).unwrap();
        let d_q = DeviceBuffer::alloc(&ctx, q_in.len() * 4).unwrap();
        let d_nk = DeviceBuffer::alloc(&ctx, nk_in.len() * 4).unwrap();
        let d_nv = DeviceBuffer::alloc(&ctx, nv_in.len() * 4).unwrap();
        let d_qnw = DeviceBuffer::alloc(&ctx, hd * 4).unwrap();
        let d_knw = DeviceBuffer::alloc(&ctx, hd * 4).unwrap();
        let d_kvn = DeviceBuffer::alloc(&ctx, 2 * b * nkv * hd * 2).unwrap();
        let d_out_bf = DeviceBuffer::alloc(&ctx, b * nh * hd * 2).unwrap();
        let d_out_q8 = DeviceBuffer::alloc(&ctx, b * nh * hd).unwrap();
        let d_out_ds = DeviceBuffer::alloc(&ctx, b * nh * (hd / 16) * 8).unwrap();

        d_ck.write(0, bytemuck::cast_slice(&ctx_k)).unwrap();
        d_cv.write(0, bytemuck::cast_slice(&ctx_v)).unwrap();
        d_q.write(0, bytemuck::cast_slice(&q_in)).unwrap();
        d_nk.write(0, bytemuck::cast_slice(&nk_in)).unwrap();
        d_nv.write(0, bytemuck::cast_slice(&nv_in)).unwrap();
        d_qnw.write(0, bytemuck::cast_slice(&q_nw)).unwrap();
        d_knw.write(0, bytemuck::cast_slice(&k_nw)).unwrap();

        let mut kc = AsrOpArgs {
            b0: d_ck.ptr(), b1: d_cv.ptr(), b2: d_knw.ptr(), b3: d_kr.ptr(), b4: d_vr.ptr(),
            a0: (nkv as u32) | ((hd as u32) << 16), a1: hd as u32, a2: 0, a3: cap as u32,
            f0: eps, f1: rope_base, ..Default::default()
        };
        let mut qp = AsrOpArgs {
            b0: d_q.ptr(), b1: d_nk.ptr(), b2: d_nv.ptr(), b3: d_qnw.ptr(), b4: d_knw.ptr(),
            b5: d_kvn.ptr(), b6: d_kvn.ptr() + (b * nkv * hd * 2) as u64,
            a0: (nh as u32) | ((nkv as u32) << 16), a1: (hd as u32) | ((hd as u32) << 16),
            a2: ctx_len as u32, f0: eps, f1: rope_base, ..Default::default()
        };
        let mut att = AsrOpArgs {
            b0: d_q.ptr(), b1: d_kr.ptr(), b2: d_vr.ptr(), b3: d_kvn.ptr(),
            b4: d_out_bf.ptr(), b5: d_out_q8.ptr(), b6: d_out_ds.ptr(),
            a0: (nh as u32) | ((nkv as u32) << 16), a1: ctx_len as u32, a2: cap as u32,
            a3: (b as u32) | (u32::from(causal) << 16), a4: swa_win as u32, f0: scale,
            ..Default::default()
        };
        unsafe {
            kernels.launch("df_kv_commit_f16", &LaunchConfig::new([nkv as u32, ctx_len as u32, 1], [128, 1, 1], &stream), &mut kc).unwrap();
            kernels.launch("df_attn_qk_prep_f16", &LaunchConfig::new([(nh + nkv) as u32, b as u32, 1], [128, 1, 1], &stream), &mut qp).unwrap();
            kernels.launch("df_attn_attend_d128_q8", &LaunchConfig::new([nh as u32, b as u32, 1], [256, 1, 1], &stream), &mut att).unwrap();
        }
        stream.synchronize().unwrap();
        let mut gpu_raw = vec![0u16; b * nh * hd];
        d_out_bf.read(0, bytemuck::cast_slice_mut(&mut gpu_raw)).unwrap();
        let gpu_out: Vec<f32> = gpu_raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();

        // CPU F32 oracle
        let mut all_k = vec![vec![0.0f32; hd]; (ctx_len + b) * nkv];
        let mut all_v = vec![vec![0.0f32; hd]; (ctx_len + b) * nkv];
        for p in 0..ctx_len {
            for kh in 0..nkv {
                let off = (p * nkv + kh) * hd;
                all_k[p * nkv + kh] = norm_rope(&ctx_k[off..off + hd], &k_nw, p);
                all_v[p * nkv + kh] = ctx_v[off..off + hd].to_vec();
            }
        }
        for t in 0..b {
            for kh in 0..nkv {
                let off = (t * nkv + kh) * hd;
                all_k[(ctx_len + t) * nkv + kh] = norm_rope(&nk_in[off..off + hd], &k_nw, ctx_len + t);
                all_v[(ctx_len + t) * nkv + kh] = nv_in[off..off + hd].to_vec();
            }
        }
        let mut cpu_out = vec![0.0f32; b * nh * hd];
        for t in 0..b {
            let end = if causal { ctx_len + t + 1 } else { ctx_len + b };
            let start = if swa_win > 0 && ctx_len + t + 1 > swa_win { ctx_len + t + 1 - swa_win } else { 0 };
            for h_i in 0..nh {
                let kh = h_i / (nh / nkv);
                let qoff = (t * nh + h_i) * hd;
                let qv = norm_rope(&q_in[qoff..qoff + hd], &q_nw, ctx_len + t);
                let mut scores = Vec::with_capacity(end - start);
                let mut mx = f32::NEG_INFINITY;
                for p in start..end {
                    let s: f32 = qv.iter().zip(&all_k[p * nkv + kh]).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let z: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut sum = 0.0f32;
                    for (idx, p) in (start..end).enumerate() {
                        sum += (exps[idx] / z) * all_v[p * nkv + kh][d];
                    }
                    cpu_out[qoff + d] = sum;
                }
            }
        }
        let c = cosine(&cpu_out, &gpu_out);
        assert!(c > 0.9998, "df_attn causal={causal} swa={swa_win} cos={c:.6}");
    }
}

#[test]
fn df_top2_softmax_topk16_and_selector_walk_match_cpu() {
    let Some(dev) = test_device() else { return };
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, dev.sm().unwrap()).unwrap();

    let steps = 7usize;
    let vocab = 12_345usize;
    let k = 16usize;
    let rank = 256usize;
    let full_vocab = 20_000usize;
    let logit_scale = 0.85f32;

    let logits: Vec<f32> = (0..steps * vocab)
        .map(|i| (((i * 97 + 13) % 997) as f32 - 500.0) * 0.015)
        .collect();
    let sl_ids: Vec<i32> = (0..vocab).map(|i| ((i * 7 + 5) % full_vocab) as i32).collect();

    let d_logits = DeviceBuffer::alloc(&ctx, logits.len() * 4).unwrap();
    let d_sl = DeviceBuffer::alloc(&ctx, sl_ids.len() * 4).unwrap();
    d_logits.write(0, bytemuck::cast_slice(&logits)).unwrap();
    d_sl.write(0, bytemuck::cast_slice(&sl_ids)).unwrap();

    // 1. DFlash v1 Top-2 + Softmax
    let d_pf = DeviceBuffer::alloc(&ctx, steps * 32 * 3 * 4).unwrap();
    let d_pi = DeviceBuffer::alloc(&ctx, steps * 32 * 2 * 4).unwrap();
    let d_out = DeviceBuffer::alloc(&ctx, 4 * steps * 4).unwrap();
    let mut a1 = AsrOpArgs {
        b0: d_logits.ptr(), b1: d_pf.ptr(), b2: d_pi.ptr(),
        a0: vocab as u32, a1: vocab as u32, a2: steps as u32, ..Default::default()
    };
    let mut a2 = AsrOpArgs {
        b0: d_pf.ptr(), b1: d_pi.ptr(), b2: d_sl.ptr(), b3: d_out.ptr(),
        a0: 32, a1: steps as u32, ..Default::default()
    };
    unsafe {
        kernels.launch("df_top2_softmax_stage1", &LaunchConfig::new([32, steps as u32, 1], [256, 1, 1], &stream), &mut a1).unwrap();
        kernels.launch("df_top2_softmax_stage2", &LaunchConfig::new([steps as u32, 1, 1], [32, 1, 1], &stream), &mut a2).unwrap();
    }
    stream.synchronize().unwrap();
    let mut raw = vec![0u32; 4 * steps];
    d_out.read(0, bytemuck::cast_slice_mut(&mut raw)).unwrap();
    for s in 0..steps {
        let row = &logits[s * vocab..(s + 1) * vocab];
        let mut ord: Vec<(f32, usize)> = row.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        ord.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let m = ord[0].0;
        let z: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        let cpu_t1 = sl_ids[ord[0].1] as u32;
        let cpu_t2 = sl_ids[ord[1].1] as u32;
        let cpu_p1 = 1.0 / z;
        let cpu_p2 = (ord[1].0 - m).exp() / z;
        assert_eq!(raw[s], cpu_t1);
        assert_eq!(raw[2 * steps + s], cpu_t2);
        assert!((f32::from_bits(raw[steps + s]) - cpu_p1).abs() < 1e-4);
        assert!((f32::from_bits(raw[3 * steps + s]) - cpu_p2).abs() < 1e-4);
    }

    // 2. DFlash 2 Top-16 + Single-CTA Bilinear Markov Selector over HostMappedBuffer BF16 codebooks!
    // Force tied winners in the same stage-1 chunk, including multiple
    // candidates per lane. Ties must be broken by raw column, not token ID.
    let mut logits = logits;
    for i in 0..k {
        logits[i] = 9.0;
        logits[i + 256] = 9.0;
    }
    d_logits.write(0, bytemuck::cast_slice(&logits)).unwrap();
    let pred_f: Vec<f32> = (0..full_vocab * rank).map(|i| (((i * 23 + 7) % 131) as f32 - 65.0) * 0.01).collect();
    let succ_f: Vec<f32> = (0..full_vocab * rank).map(|i| (((i * 31 + 11) % 137) as f32 - 68.0) * 0.01).collect();
    let h_proj: Vec<f32> = (0..steps * rank).map(|i| (((i * 43 + 5) % 149) as f32 - 74.0) * 0.02).collect();
    let pred_bf: Vec<u16> = pred_f.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
    let succ_bf: Vec<u16> = succ_f.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();

    let h_pred = HostMappedBuffer::from_bytes(&ctx, bytemuck::cast_slice(&pred_bf)).unwrap();
    let h_succ = HostMappedBuffer::from_bytes(&ctx, bytemuck::cast_slice(&succ_bf)).unwrap();
    let d_hp = DeviceBuffer::alloc(&ctx, h_proj.len() * 4).unwrap();
    d_hp.write(0, bytemuck::cast_slice(&h_proj)).unwrap();
    let d_pv = DeviceBuffer::alloc(&ctx, steps * 32 * k * 4).unwrap();
    let d_pidx = DeviceBuffer::alloc(&ctx, steps * 32 * k * 4).unwrap();
    let d_tv = DeviceBuffer::alloc(&ctx, steps * k * 4).unwrap();
    let d_ti = DeviceBuffer::alloc(&ctx, steps * k * 4).unwrap();
    let d_ot = DeviceBuffer::alloc(&ctx, (steps + 1) * 4).unwrap();
    let d_op = DeviceBuffer::alloc(&ctx, steps * 4).unwrap();

    let anchor_tok = 42u32;
    let mut tk1 = AsrOpArgs {
        b0: d_logits.ptr(), b1: d_pv.ptr(), b2: d_pidx.ptr(),
        a0: vocab as u32, a1: vocab as u32, a2: k as u32, ..Default::default()
    };
    let mut tk2 = AsrOpArgs {
        b0: d_pv.ptr(), b1: d_pidx.ptr(), b2: d_sl.ptr(), b3: d_tv.ptr(), b4: d_ti.ptr(),
        a0: (32 * k) as u32, a1: k as u32, f0: logit_scale, ..Default::default()
    };
    let mut walk = AsrOpArgs {
        b0: d_tv.ptr(), b1: d_ti.ptr(), b2: d_hp.ptr(),
        b3: h_pred.ptr(), b4: h_succ.ptr(), b5: d_ot.ptr(), b6: d_op.ptr(),
        a0: anchor_tok, a1: steps as u32, a2: k as u32, a3: rank as u32, ..Default::default()
    };
    unsafe {
        kernels.launch("df_topk_stage1", &LaunchConfig::new([32, steps as u32, 1], [256, 1, 1], &stream), &mut tk1).unwrap();
        kernels.launch("df_topk_stage2", &LaunchConfig::new([steps as u32, 1, 1], [256, 1, 1], &stream), &mut tk2).unwrap();
        kernels.launch("df_selector_walk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut walk).unwrap();
    }
    stream.synchronize().unwrap();
    let mut gpu_top = vec![0i32; steps * k];
    d_ti.read(0, bytemuck::cast_slice_mut(&mut gpu_top)).unwrap();
    let mut gpu_toks = vec![0i32; steps + 1];
    d_ot.read(0, bytemuck::cast_slice_mut(&mut gpu_toks)).unwrap();

    // CPU oracle path walk
    let mut pred = anchor_tok as usize;
    assert_eq!(gpu_toks[0], anchor_tok as i32);
    for s in 0..steps {
        let row = &logits[s * vocab..(s + 1) * vocab];
        let mut ord: Vec<(f32, usize)> = row.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        ord.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for j in 0..k {
            assert_eq!(gpu_top[s * k + j], sl_ids[ord[j].1], "top-{j} at step {s}");
        }
        let mut best_s = f32::NEG_INFINITY;
        let mut best_tok = 0usize;
        for &(val, raw_col) in &ord[..k] {
            let cand = sl_ids[raw_col] as usize;
            let mut dot = 0.0f32;
            for r in 0..rank {
                let pv = half::bf16::from_bits(pred_bf[pred * rank + r]).to_f32();
                let sv = half::bf16::from_bits(succ_bf[cand * rank + r]).to_f32();
                dot += (pv * h_proj[s * rank + r]) * sv;
            }
            let sc = val * logit_scale + dot;
            if sc > best_s {
                best_s = sc;
                best_tok = cand;
            }
        }
        assert_eq!(gpu_toks[1 + s] as usize, best_tok, "selector mismatch at step {s}");
        pred = best_tok;
    }

    // Tree ranking uses the same lattice, but expands the best pending
    // edge across all parents. A sibling uses the parent's depth, not its
    // physical row, to address both logits and projected features.
    walk.f0 = 0.55;
    unsafe {
        kernels.launch("df_selector_tree", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut walk).unwrap();
    }
    stream.synchronize().unwrap();
    let mut parents = vec![0u32; steps];
    let mut scores = vec![0f32; steps * k];
    d_op.read(0, bytemuck::cast_slice_mut(&mut parents)).unwrap();
    d_ot.read(0, bytemuck::cast_slice_mut(&mut gpu_toks)).unwrap();
    d_tv.read(0, bytemuck::cast_slice_mut(&mut scores)).unwrap();
    let mut nodes = vec![(anchor_tok as usize, 0usize, 0f32)];
    let mut pending = Vec::new();
    for i in 0..steps {
        let (prev, depth, base) = nodes[i];
        let mut logits = Vec::new();
        for col in depth * k..(depth + 1) * k {
            let tok = gpu_top[col] as usize;
            let mut v = scores[col];
            for r in 0..rank {
                let p = half::bf16::from_bits(pred_bf[prev * rank + r]).to_f32();
                let s = half::bf16::from_bits(succ_bf[tok * rank + r]).to_f32();
                v += p * h_proj[depth * rank + r] * s;
            }
            logits.push((tok, v * walk.f0));
        }
        let max = logits.iter().map(|e| e.1).fold(f32::NEG_INFINITY, f32::max);
        let norm = max + logits.iter().map(|e| (e.1 - max).exp()).sum::<f32>().ln();
        for (tok, logit) in logits {
            pending.push((i, tok, base + logit - norm));
        }
        let mut best = 0;
        for j in 1..pending.len() {
            if pending[j].2 > pending[best].2 { best = j; }
        }
        let (parent, tok, score) = pending.remove(best);
        assert_eq!(parents[i] as usize, parent, "parent of node {}", i + 1);
        assert_eq!(gpu_toks[i + 1] as usize, tok, "token at node {}", i + 1);
        nodes.push((tok, nodes[parent].1 + 1, score));
    }
    assert!(parents.iter().enumerate().any(|(i, &p)| (p as usize) < i));

    // Calibrated edge scoring (`0x8000_0000` flag bit): verify `(beta0, beta_deep, gamma)` including explicit `0.0`.
    for &(beta0, beta_deep, gamma, inv_temp) in &[
        (0.5f32, 0.25f32, 0.9f32, 0.6667f32),
        (0.0f32, 0.0f32, 1.0f32, 0.55f32),
    ] {
        let mut cal = walk;
        cal.a1 = 0x8000_0000u32 | (steps as u32);
        cal.a2 = (k as u32) | ((half::f16::from_f32(beta0).to_bits() as u32) << 16);
        cal.a3 = (rank as u32) | ((half::f16::from_f32(beta_deep).to_bits() as u32) << 16);
        cal.f0 = inv_temp;
        cal.f1 = gamma.ln();
        unsafe {
            kernels.launch("df_selector_tree", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut cal).unwrap();
        }
        stream.synchronize().unwrap();
        d_op.read(0, bytemuck::cast_slice_mut(&mut parents)).unwrap();
        d_ot.read(0, bytemuck::cast_slice_mut(&mut gpu_toks)).unwrap();

        let b0_eff = half::f16::from_f32(beta0).to_f32();
        let bd_eff = half::f16::from_f32(beta_deep).to_f32();
        let log_g = gamma.ln();
        let mut nodes_c = vec![(anchor_tok as usize, 0usize, 0f32)];
        let mut pending_c = Vec::new();
        for i in 0..steps {
            let (prev, depth, base) = nodes_c[i];
            let beta = if depth == 0 { b0_eff } else { bd_eff };
            let mut logits_c = Vec::new();
            for col in depth * k..(depth + 1) * k {
                let tok = gpu_top[col] as usize;
                let mut dot = 0f32;
                for r in 0..rank {
                    let p = half::bf16::from_bits(pred_bf[prev * rank + r]).to_f32();
                    let s = half::bf16::from_bits(succ_bf[tok * rank + r]).to_f32();
                    dot += p * h_proj[depth * rank + r] * s;
                }
                logits_c.push((tok, (scores[col] + beta * dot) * inv_temp));
            }
            let max = logits_c.iter().map(|e| e.1).fold(f32::NEG_INFINITY, f32::max);
            let norm = max + logits_c.iter().map(|e| (e.1 - max).exp()).sum::<f32>().ln();
            for (tok, logit) in logits_c {
                pending_c.push((i, tok, base + logit - norm + log_g));
            }
            let mut best = 0;
            for j in 1..pending_c.len() {
                if pending_c[j].2 > pending_c[best].2 { best = j; }
            }
            let (parent, tok, score) = pending_c.remove(best);
            assert_eq!(parents[i] as usize, parent, "cal({beta0},{beta_deep},{gamma}) parent of node {}", i + 1);
            assert_eq!(gpu_toks[i + 1] as usize, tok, "cal({beta0},{beta_deep},{gamma}) token at node {}", i + 1);
            nodes_c.push((tok, nodes_c[parent].1 + 1, score));
        }
    }
}
