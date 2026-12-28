//! GPU-vs-CPU parity test for `vit_ops.comp` (`qwen3vl` d_head=72 & `inkling2v` d_head=64 ViT ops).

use kernels::qwen4::q4_op_push;
use kernels::vision::*;
use vk::{Gpu, Item};

/// `f32::max` ignores NaN, so a kernel that writes NaN everywhere would score zero
/// error and pass. This preserves NaN so assertions fail loudly.
fn nan_max(acc: f32, e: f32) -> f32 {
    if acc.is_nan() || e.is_nan() {
        f32::NAN
    } else {
        acc.max(e)
    }
}

#[test]
fn vit_ops_qwen3vl_and_inkling2v_parity() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return,
    };
    let dummy = gpu.alloc(16).unwrap();

    // 1. Qwen3VL (d_head=72, H=4, E=288, N=24) fused QKV + Vision M-RoPE + Tiled Bidirectional Attention!
    {
        let (n, h, d) = (24usize, 4usize, 72usize);
        let e = h * d;
        let qkv: Vec<f32> = (0..n * 3 * e).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let bias: Vec<f32> = (0..3 * e).map(|i| ((i as f32) * 0.07).cos() * 0.1).collect();
        let mut pos_yx = vec![0u32; n * 2];
        for i in 0..n {
            pos_yx[i * 2] = (i / 6) as u32;
            pos_yx[i * 2 + 1] = (i % 6) as u32;
        }
        let b_qkv = gpu.alloc((qkv.len() * 4) as u64).unwrap(); gpu.write_buf(&b_qkv, bytemuck::cast_slice(&qkv)).unwrap();
        let b_b = gpu.alloc((bias.len() * 4) as u64).unwrap(); gpu.write_buf(&b_b, bytemuck::cast_slice(&bias)).unwrap();
        let b_pos = gpu.alloc((pos_yx.len() * 4) as u64).unwrap(); gpu.write_buf(&b_pos, bytemuck::cast_slice(&pos_yx)).unwrap();
        let b_q = gpu.alloc((h * n * d * 4) as u64).unwrap();
        let b_k = gpu.alloc((h * n * d * 4) as u64).unwrap();
        let b_v = gpu.alloc((h * n * d * 4) as u64).unwrap();
        let b_out = gpu.alloc((n * e * 2) as u64).unwrap();

        let p_rope = pipe_vit_op(&gpu, VIT_OP_BIAS_ROPE_QKV, &b_qkv, &b_b, &b_pos, &dummy, &b_q, &b_k, &b_v, &dummy).unwrap();
        let sc = 1.0 / (d as f32).sqrt();
        let push_r = q4_op_push(VIT_OP_BIAS_ROPE_QKV, n as u32, h as u32, d as u32, e as u32, 0, 10000.0, 0.0);
        // Wave32 RoPE writes padded FP16 heads, not the compact FP32
        // buffers consumed by the generic attention shader.
        let (p_attn, push_a, tile) = if use_vit_wmma(&gpu) {
            use kernels::cohere_asr::{cohere_push, pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
            let pipe = pipe_cohere_op_spec(&gpu, COHERE_OP_ENC_ATTN, d.next_multiple_of(32) as u32, 64,
                &b_q, &b_k, &b_v, &b_out, &dummy, &dummy, &dummy).unwrap();
            (pipe, cohere_push(n as u32, h as u32, d as u32, 0, 0, 0, sc, 0.0), 32)
        } else {
            let pipe = pipe_vit_op(&gpu, VIT_OP_ATTN_BIDIR_F16, &b_q, &b_k, &b_v, &b_out, &dummy, &dummy, &dummy, &dummy).unwrap();
            (pipe, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n as u32, h as u32, d as u32, 0, 0, sc, 0.0), 8)
        };
        gpu.run_items(&[
            Item::Dispatch2(&p_rope, &push_r, h as u32, n as u32, false),
            Item::Dispatch2(&p_attn, &push_a, (n as u32).div_ceil(tile), h as u32, true),
        ], 1).unwrap();

        let mut got_u16 = vec![0u16; n * e];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got_u16)).unwrap();

        // Exact CPU reference
        let mut q_ref = vec![0.0f32; h * n * d];
        let mut k_ref = vec![0.0f32; h * n * d];
        let mut v_ref = vec![0.0f32; h * n * d];
        for tok in 0..n {
            let py = pos_yx[tok * 2] as f32;
            let px = pos_yx[tok * 2 + 1] as f32;
            for hi in 0..h {
                let dst = (hi * n + tok) * d;
                let qb = tok * 3 * e + hi * d;
                let kb = qb + e;
                let vb = qb + 2 * e;
                for i in 0..d { v_ref[dst + i] = qkv[vb + i] + bias[2 * e + hi * d + i]; }
                for ic in 0..d / 2 {
                    let (p, j) = if ic < d / 4 { (py, ic) } else { (px, ic - d / 4) };
                    let ang = p * 10000.0f32.powf(-2.0 * j as f32 / (d / 2) as f32);
                    let (s, c) = ang.sin_cos();
                    let q0 = qkv[qb + ic] + bias[hi * d + ic];
                    let q1 = qkv[qb + ic + d / 2] + bias[hi * d + ic + d / 2];
                    q_ref[dst + ic] = q0 * c - q1 * s;
                    q_ref[dst + ic + d / 2] = q0 * s + q1 * c;
                    let k0 = qkv[kb + ic] + bias[e + hi * d + ic];
                    let k1 = qkv[kb + ic + d / 2] + bias[e + hi * d + ic + d / 2];
                    k_ref[dst + ic] = k0 * c - k1 * s;
                    k_ref[dst + ic + d / 2] = k0 * s + k1 * c;
                }
            }
        }
        let mut max_err = 0.0f32;
        for hi in 0..h {
            for qt in 0..n {
                let mut scores = vec![0.0f32; n];
                let mut mx = f32::NEG_INFINITY;
                for kt in 0..n {
                    let s: f32 = (0..d).map(|i| q_ref[(hi * n + qt) * d + i] * k_ref[(hi * n + kt) * d + i]).sum::<f32>() * sc;
                    scores[kt] = s;
                    mx = mx.max(s);
                }
                let sum: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
                for i in 0..d {
                    let exp_v: f32 = (0..n).map(|kt| ((scores[kt] - mx).exp() / sum) * v_ref[(hi * n + kt) * d + i]).sum();
                    let got_v = half::f16::from_bits(got_u16[qt * e + hi * d + i]).to_f32();
                    max_err = nan_max(max_err, (got_v - exp_v).abs());
                }
            }
        }
        eprintln!("vit_ops Qwen3VL (d_head=72, N=24) RoPE+BidirAttn max_abs={max_err:.6}");
        assert!(max_err < 1e-3, "Qwen3VL ViT attn failed: {max_err}");
    }

    // 2. Inkling2v (d_head=64, H=4, E=256, 4x4 grid + CLS = 17) 2D RoPE + LS+Res+LN + GELU_ERF + 2x2 Merge!
    {
        let (nx, ny, h, d) = (4usize, 4usize, 4usize, 64usize);
        let n = nx * ny + 1;
        let e = h * d;
        let x: Vec<f32> = (0..n * e).map(|i| ((i as f32) * 0.043).sin() * 1.2).collect();
        let sub: Vec<f32> = (0..n * e).map(|i| ((i as f32) * 0.029).cos() * 0.4).collect();
        let bias: Vec<f32> = (0..e).map(|i| (i as f32) * 0.001).collect();
        let ls: Vec<f32> = (0..e).map(|i| 0.25 + ((i % 7) as f32) * 0.1).collect();
        let lnw: Vec<f32> = (0..e).map(|i| 0.8 + ((i % 5) as f32) * 0.05).collect();
        let lnb: Vec<f32> = (0..e).map(|i| -0.1 + ((i % 3) as f32) * 0.05).collect();

        let b_h = gpu.alloc((x.len() * 4) as u64).unwrap(); gpu.write_buf(&b_h, bytemuck::cast_slice(&x)).unwrap();
        let b_sub = gpu.alloc((sub.len() * 4) as u64).unwrap(); gpu.write_buf(&b_sub, bytemuck::cast_slice(&sub)).unwrap();
        let b_b = gpu.alloc((bias.len() * 4) as u64).unwrap(); gpu.write_buf(&b_b, bytemuck::cast_slice(&bias)).unwrap();
        let b_ls = gpu.alloc((ls.len() * 4) as u64).unwrap(); gpu.write_buf(&b_ls, bytemuck::cast_slice(&ls)).unwrap();
        let b_lw = gpu.alloc((lnw.len() * 4) as u64).unwrap(); gpu.write_buf(&b_lw, bytemuck::cast_slice(&lnw)).unwrap();
        let b_lb = gpu.alloc((lnb.len() * 4) as u64).unwrap(); gpu.write_buf(&b_lb, bytemuck::cast_slice(&lnb)).unwrap();
        let b_xn = gpu.alloc((n * e * 2) as u64).unwrap();
        let b_mrg = gpu.alloc(((nx / 2) * (ny / 2) * 4 * e * 2) as u64).unwrap();

        let p_ls = pipe_vit_op(&gpu, VIT_OP_BIAS_LS_RES_LN_F16, &b_h, &b_sub, &b_b, &b_ls, &b_lw, &b_lb, &b_xn, &dummy).unwrap();
        let p_mrg = pipe_vit_op(&gpu, VIT_OP_MERGE_F16, &b_h, &b_mrg, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let push_ls = q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e as u32, 1, 1, 1, 0, 1e-5, 0.0);
        let push_mrg = q4_op_push(VIT_OP_MERGE_F16, e as u32, nx as u32, (nx / 2) as u32, 1, 0, 0.0, 0.0);
        gpu.run_items(&[
            Item::Dispatch2(&p_ls, &push_ls, 1, n as u32, false),
            Item::Dispatch2(&p_mrg, &push_mrg, ((4 * e / 2) as u32).div_ceil(256), ((nx / 2) * (ny / 2)) as u32, true),
        ], 1).unwrap();

        let mut got_xn = vec![0u16; n * e];
        let mut got_mrg = vec![0u16; (nx / 2) * (ny / 2) * 4 * e];
        gpu.read_buf(&b_xn, bytemuck::cast_slice_mut(&mut got_xn)).unwrap();
        gpu.read_buf(&b_mrg, bytemuck::cast_slice_mut(&mut got_mrg)).unwrap();

        let mut h_ref = vec![0.0f32; n * e];
        let mut max_ln_err = 0.0f32;
        for tok in 0..n {
            for i in 0..e { h_ref[tok * e + i] = x[tok * e + i] + (sub[tok * e + i] + bias[i]) * ls[i]; }
            let mean: f32 = h_ref[tok * e..(tok + 1) * e].iter().sum::<f32>() / e as f32;
            let var: f32 = h_ref[tok * e..(tok + 1) * e].iter().map(|v| (v - mean).powi(2)).sum::<f32>() / e as f32;
            let inv = (var + 1e-5).sqrt().recip();
            for i in 0..e {
                let ref_y = (h_ref[tok * e + i] - mean) * inv * lnw[i] + lnb[i];
                let got_y = half::f16::from_bits(got_xn[tok * e + i]).to_f32();
                max_ln_err = nan_max(max_ln_err, (ref_y - got_y).abs());
            }
        }
        let mut max_mrg_err = 0.0f32;
        for ty in 0..ny / 2 {
            for tx in 0..nx / 2 {
                let ot = ty * (nx / 2) + tx;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let st = 1 + (ty * 2 + dy) * nx + (tx * 2 + dx);
                        let sub_i = dy * 2 + dx;
                        for i in 0..e {
                            let ref_v = h_ref[st * e + i];
                            let got_v = half::f16::from_bits(got_mrg[ot * 4 * e + sub_i * e + i]).to_f32();
                            max_mrg_err = nan_max(max_mrg_err, (ref_v - got_v).abs());
                        }
                    }
                }
            }
        }
        eprintln!("vit_ops Inkling2v LS+Res+LN max_abs={max_ln_err:.6} | 2x2 Merge max_abs={max_mrg_err:.6}");
        assert!(max_ln_err < 2e-3 && max_mrg_err < 2e-3);
    }

    // 3. Hardware XMX Bidirectional FlashAttention-2 (`vit_fa_xmx.comp`) vs CPU f64 oracle!
    // Tests BOTH D=72 (Qwen3VL, non-multiple of 16!) and D=64 (Inkling2v) with non-multiple N=77!
    // Intel XMX / Metal tile shape only (8x16x16); RDNA Wave32 WMMA (f16_m == 16) is tested in `vision_wmma.rs`.
    if gpu.coopmat.supported && gpu.coopmat.f16_m == 8 {
        for &(nh, dh) in &[(4usize, 72usize), (4usize, 64usize)] {
            let n = 77usize;
            let scale = (dh as f32).sqrt().recip();
            let q: Vec<f32> = (0..nh * n * dh).map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.03).collect();
            let k: Vec<f32> = (0..nh * n * dh).map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03).collect();
            let v: Vec<f32> = (0..nh * n * dh).map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) * 0.03).collect();
            let b_q = gpu.alloc((q.len() * 4) as u64).unwrap();
            let b_k = gpu.alloc((k.len() * 4) as u64).unwrap();
            let b_v = gpu.alloc((v.len() * 4) as u64).unwrap();
            let b_o = gpu.alloc((n * nh * dh * 2) as u64).unwrap();
            gpu.write_buf(&b_q, bytemuck::cast_slice(&q)).unwrap();
            gpu.write_buf(&b_k, bytemuck::cast_slice(&k)).unwrap();
            gpu.write_buf(&b_v, bytemuck::cast_slice(&v)).unwrap();
            let p_fa = pipe_vit_fa_xmx(&gpu, &b_q, &b_k, &b_v, &b_o).unwrap();
            let push = q4_op_push(VIT_OP_ATTN_BIDIR_F16, n as u32, nh as u32, dh as u32, 0, 0, scale, 0.0);
            gpu.run_items(&[Item::Dispatch3(&p_fa, &push, (n as u32).div_ceil(64), nh as u32, 1, false)], 1).unwrap();
            let mut got_u16 = vec![0u16; n * nh * dh];
            gpu.read_buf(&b_o, bytemuck::cast_slice_mut(&mut got_u16)).unwrap();

            let mut max_err = 0.0f32;
            for h in 0..nh {
                for qi in 0..n {
                    let mut scores = vec![0.0f64; n];
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..n {
                        let mut d = 0.0f64;
                        for j in 0..dh {
                            d += q[(h * n + qi) * dh + j] as f64 * k[(h * n + ki) * dh + j] as f64;
                        }
                        scores[ki] = d * scale as f64;
                        mx = mx.max(scores[ki]);
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    for j in 0..dh {
                        let mut acc = 0.0f64;
                        for ki in 0..n {
                            acc += (scores[ki] / denom) * v[(h * n + ki) * dh + j] as f64;
                        }
                        let got = half::f16::from_bits(got_u16[(qi * nh + h) * dh + j]).to_f32();
                        max_err = nan_max(max_err, (acc as f32 - got).abs());
                    }
                }
            }
            eprintln!("vit_fa_xmx N={n} H={nh} D={dh} max_abs={max_err:.6}");
            assert!(max_err < 2e-3, "vit_fa_xmx D={dh} err {max_err}");
        }
    }
}

/// Regression (#59): ViT FFN `gelu_tanh` must stay finite for large activations.
/// Fast-math `tanh` evaluates (e^2v - 1)/(e^2v + 1) and overflows to inf/inf = NaN above |v| ~ 44
/// (|x| ~ 10.2), poisoning the entire ViT residual stream on real images.
#[test]
fn vit_gelu_tanh_is_finite_for_large_activations() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return,
    };
    let m = 4320usize;
    let n = 1usize;
    let vals: Vec<f32> = vec![
        -65504.0, -1000.0, -111.5, -50.0, -10.5, -9.0, -1.0, 0.0, 1.0, 9.0, 10.0, 10.5, 50.0, 102.68, 111.2,
        1000.0, 65504.0,
    ];
    let mut x = vec![0f32; n * m];
    for (i, v) in vals.iter().enumerate() {
        x[i] = *v;
    }
    let dummy = gpu.alloc(16).unwrap();
    let b_x = gpu.alloc((n * m * 4) as u64).unwrap();
    let b_out = gpu.alloc((n * m * 2) as u64).unwrap();
    gpu.write_buf(&b_x, bytemuck::cast_slice(&x)).unwrap();
    gpu.write_buf(&b_out, &vec![0u8; n * m * 2]).unwrap();
    let p = pipe_vit_op(&gpu, VIT_OP_BIAS_GELU_F16, &b_x, &dummy, &b_out, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    let push = q4_op_push(VIT_OP_BIAS_GELU_F16, m as u32, 0, 0, 0, 0, 0.0, 0.0);
    gpu.run_items(&[Item::Dispatch2(&p, &push, ((m / 2) as u32).div_ceil(256), n as u32, false)], 1).unwrap();
    let mut got = vec![0u16; n * m];
    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got)).unwrap();
    let mut worst = 0.0f32;
    for (i, v) in vals.iter().enumerate() {
        let g = half::f16::from_bits(got[i]).to_f32();
        let arg = 0.7978845608028654f32 * v * (1.0 + 0.044715 * v * v);
        let r = 0.5 * v * (1.0 + arg.tanh());
        assert!(g.is_finite(), "gelu_tanh({v}) = {g} is not finite");
        worst = nan_max(worst, (g - r).abs() / r.abs().max(1.0));
    }
    eprintln!("vit_ops GELU tanh large-activation worst_rel={worst:.6}");
    assert!(worst < 2e-3, "worst_rel={worst}");
}

/// Muse Glimmer channel-major 2x2 pixel shuffle through the window-tile inverse permutation.
#[test]
fn vit_ops_glimmer_pixel_shuffle() {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let (e, gh, gw, wh, ww) = (192usize, 6usize, 10usize, 3usize, 4usize);
    let (n, out_w) = (gh * gw, gw / 2);
    let mut perm = Vec::new();
    for wr in (0..gh).step_by(wh) {
        for wc in (0..gw).step_by(ww) {
            for r in wr..(wr + wh).min(gh) {
                for c in wc..(wc + ww).min(gw) {
                    perm.push((r * gw + c) as u32);
                }
            }
        }
    }
    let mut inv_perm = vec![0u32; n];
    for (p, &orig) in perm.iter().enumerate() {
        inv_perm[orig as usize] = p as u32;
    }
    let src: Vec<u16> = (0..n * e).map(|i| half::f16::from_f32(((i % 97) as f32 - 48.0) * 0.25).to_bits()).collect();
    let b_src = gpu.alloc((src.len() * 2) as u64).unwrap();
    gpu.write_buf(&b_src, bytemuck::cast_slice(&src)).unwrap();
    let b_inv = gpu.alloc((n * 4) as u64).unwrap();
    gpu.write_buf(&b_inv, bytemuck::cast_slice(&inv_perm)).unwrap();
    let b_out = gpu.alloc(((n / 4) * 4 * e * 2) as u64).unwrap();
    let pipe = pipe_vit_op(&gpu, VIT_OP_PIXSHUFFLE_F16, &b_src, &b_out, &b_inv, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    let push = q4_op_push(VIT_OP_PIXSHUFFLE_F16, e as u32, gw as u32, out_w as u32, 0, 0, 0.0, 0.0);
    gpu.run_items(&[Item::Dispatch2(&pipe, &push, (e as u32).div_ceil(256), (n / 4) as u32, true)], 1).unwrap();
    let mut got = vec![0u16; (n / 4) * 4 * e];
    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got)).unwrap();
    let mut max_err = 0.0f32;
    for y in 0..n / 4 {
        let (ty, tx) = (y / out_w, y % out_w);
        for c in 0..e {
            for (s, (dy, dx)) in [(0, 0), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
                let raster_row = (2 * ty + dy) * gw + 2 * tx + dx;
                let want = half::f16::from_bits(src[inv_perm[raster_row] as usize * e + c]).to_f32();
                let have = half::f16::from_bits(got[y * 4 * e + c * 4 + s]).to_f32();
                max_err = max_err.max((want - have).abs());
            }
        }
    }
    eprintln!("vit_ops Glimmer pixel shuffle max_abs={max_err}");
    assert_eq!(max_err, 0.0);
}
