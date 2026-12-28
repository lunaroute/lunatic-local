//! Exercise the fused Qwen and separate Inkling projections through the
//! head-padded RoPE -> WMMA -> unpadded projection boundary, without weights.
#![cfg(not(target_os = "macos"))]
use anyhow::Result;
use half::f16;
use kernels::cohere_asr::{cohere_push, pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
use kernels::qwen4::q4_op_push;
use kernels::vision::{pipe_vit_op, use_vit_wmma, VIT_OP_BIAS_ROPE_QKV};
use vk::{Gpu, Item};

#[test]
fn vision_rope_attention_matches_cpu() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
        Err(_) => return Ok(()),
    };
    if !use_vit_wmma(&gpu) {
        return Ok(());
    }
    let upload = |bytes: &[u8]| -> Result<_> {
        let buf = gpu.alloc(bytes.len() as u64)?;
        gpu.write_buf(&buf, bytes)?;
        Ok(buf)
    };
    for (split, d, n) in [(false, 72usize, 7usize), (false, 72, 33), (true, 64, 19)] {
        let e = 2 * d;
        let stride = d.next_multiple_of(32);
        let make = |l, seed: usize| {
            (0..l)
                .map(|i: usize| ((i * seed + i / 11) % 127) as f32 / 90.0 - 0.7)
                .collect::<Vec<_>>()
        };
        let q = make(n * e, 7);
        let k = make(n * e, 13);
        let v = make(n * e, 31);
        let bias = make(3 * e, 17);
        let pos: Vec<u32> = (0..2 * n).map(|i| (i % 9) as u32).collect();
        let mut fused = Vec::new();
        for t in 0..n {
            for src in [&q, &k, &v] {
                fused.extend_from_slice(&src[t * e..(t + 1) * e]);
            }
        }
        let qb = upload(bytemuck::cast_slice(if split { &q } else { &fused }))?;
        let kb = upload(bytemuck::cast_slice(&k))?;
        let vb = upload(bytemuck::cast_slice(&v))?;
        let bb = upload(bytemuck::cast_slice(&bias))?;
        let pb = upload(bytemuck::cast_slice(&pos))?;
        let alloc = || gpu.alloc((2 * n * stride * 2) as u64);
        let (x, y, z) = (alloc()?, alloc()?, alloc()?);
        let out = gpu.alloc((n * e * 2) as u64)?;
        let rope = pipe_vit_op(
            &gpu,
            VIT_OP_BIAS_ROPE_QKV,
            &qb,
            if split { &kb } else { &bb },
            if split { &vb } else { &pb },
            &bb,
            &x,
            &y,
            &z,
            &pb,
        )?;
        let att = pipe_cohere_op_spec(
            &gpu,
            COHERE_OP_ENC_ATTN,
            stride as u32,
            64,
            &x,
            &y,
            &z,
            &out,
            &pb,
            &pb,
            &pb,
        )?;
        let scale = 1.0 / (d as f32).sqrt();
        let rp = q4_op_push(
            VIT_OP_BIAS_ROPE_QKV,
            n as u32,
            2,
            d as u32,
            e as u32,
            split as u32,
            10000.0,
            0.0,
        );
        let ap = cohere_push(n as u32, 2, d as u32, 0, 0, 0, scale, 0.0);
        gpu.run_items(
            &[
                Item::Dispatch2(&rope, &rp, 2, n as u32, false),
                Item::Dispatch2(&att, &ap, n.div_ceil(32) as u32, 2, true),
            ],
            1,
        )?;
        let mut got = vec![0u16; n * e];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
        let half = |x: f32| f16::from_f32(x).to_f32();
        for h in 0..2 {
            let rot = |src: &[f32], off: usize, t: usize| {
                let mut r = vec![0f32; d];
                let f = |i| src[t * e + h * d + i] + bias[off + h * d + i];
                for i in 0..d / 2 {
                    let (a, b) = if split {
                        (2 * i, 2 * i + 1)
                    } else {
                        (i, i + d / 2)
                    };
                    let angle = pos[2 * t + usize::from(i >= d / 4)] as f32
                        / 10000f32.powf((i % (d / 4)) as f32 / (d / 4) as f32);
                    let (s, c) = angle.sin_cos();
                    r[a] = half(f(a) * c - f(b) * s);
                    r[b] = half(f(a) * s + f(b) * c);
                }
                r
            };
            for t in 0..n {
                let query = rot(&q, 0, t);
                let mut sum = vec![0f32; d];
                let mut norm = 0.0;
                for p in 0..n {
                    let key = rot(&k, e, p);
                    let w = (scale * query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>()).exp();
                    norm += w;
                    for i in 0..d {
                        sum[i] += w * half(v[p * e + h * d + i] + bias[2 * e + h * d + i]);
                    }
                }
                for i in 0..d {
                    let actual = f16::from_bits(got[t * e + h * d + i]).to_f32();
                    assert!(
                        (actual - sum[i] / norm).abs() < 0.002,
                        "d={d} n={n} h={h} t={t} i={i}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Muse Glimmer ViT: `Dh = 96` attention restricted to each query's contiguous window
/// (`[seg_start, seg_end)` key range, rows pre-permuted into window-tile order) on both the
/// Wave32 WMMA kernel (`pc.a4 = 1`, bounds in b4) and the scalar fallback (`pc.a3 = 1`).
#[test]
fn glimmer_windowed_attention_matches_cpu() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
        Err(_) => return Ok(()),
    };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    let (nh, d, gh, gw, wh, ww) = (2usize, 96usize, 5usize, 8usize, 2usize, 2usize);
    let n = gh * gw;
    // Window-tile permutation + `[seg_start, seg_end)` per permuted row.
    let mut perm = Vec::new();
    let mut seg = vec![(0usize, 0usize); n];
    for wr in (0..gh).step_by(wh) {
        for wc in (0..gw).step_by(ww) {
            let start = perm.len();
            for r in wr..(wr + wh).min(gh) {
                for c in wc..(wc + ww).min(gw) {
                    perm.push(r * gw + c);
                }
            }
            for s in &mut seg[start..perm.len()] {
                *s = (start, perm.len());
            }
        }
    }
    let make = |seed: usize| (0..nh * n * d).map(|i| (((i * 7 + seed) % 251) as f32 - 125.0) * 0.02).collect::<Vec<f32>>();
    let (q, k, v) = (make(3), make(5), make(9));
    let scale = 1.0 / (d as f32).sqrt();

    // CPU oracle (F16 inputs, matching what both kernels read).
    let f16q: Vec<f16> = q.iter().map(|x| f16::from_f32(*x)).collect();
    let f16k: Vec<f16> = k.iter().map(|x| f16::from_f32(*x)).collect();
    let f16v: Vec<f16> = v.iter().map(|x| f16::from_f32(*x)).collect();
    let mut oracle = vec![0f32; n * nh * d];
    for h in 0..nh {
        for t in 0..n {
            let (ks, ke) = seg[t];
            let mut acc = vec![0f32; d];
            let mut norm = 0f32;
            for p in ks..ke {
                let dot: f32 = (0..d).map(|i| f16q[(h * n + t) * d + i].to_f32() * f16k[(h * n + p) * d + i].to_f32()).sum();
                let w = (scale * dot).exp();
                norm += w;
                for i in 0..d {
                    acc[i] += w * f16v[(h * n + p) * d + i].to_f32();
                }
            }
            for i in 0..d {
                oracle[(t * nh + h) * d + i] = acc[i] / norm;
            }
        }
    }
    let seg_u32: Vec<u32> = seg.iter().flat_map(|(s, e)| [*s as u32, *e as u32]).collect();
    let b_seg = gpu.alloc((seg_u32.len() * 4) as u64)?;
    gpu.write_buf(&b_seg, bytemuck::cast_slice(&seg_u32))?;
    let mut out = vec![0u16; n * nh * d];

    if use_vit_wmma(&gpu) {
        let upload = |b: &[u16]| -> Result<_> {
            let buf = gpu.alloc((b.len() * 2) as u64)?;
            gpu.write_buf(&buf, bytemuck::cast_slice(b))?;
            Ok(buf)
        };
        let bits = |b: &[f16]| b.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (bq, bk, bv) = (upload(&bits(&f16q))?, upload(&bits(&f16k))?, upload(&bits(&f16v))?);
        let dummy = gpu.alloc(16)?;
        let bo = gpu.alloc((out.len() * 2) as u64)?;
        let att = pipe_cohere_op_spec(&gpu, COHERE_OP_ENC_ATTN, d as u32, 64, &bq, &bk, &bv, &bo, &b_seg, &dummy, &dummy)?;
        let ap = cohere_push(n as u32, nh as u32, d as u32, 0, 1, 0, scale, 0.0);
        gpu.run_items(&[Item::Dispatch2(&att, &ap, n.div_ceil(32) as u32, nh as u32, true)], 1)?;
        gpu.read_buf(&bo, bytemuck::cast_slice_mut(&mut out))?;
    } else {
        let upload = |b: &[f32]| -> Result<_> {
            let buf = gpu.alloc((b.len() * 4) as u64)?;
            gpu.write_buf(&buf, bytemuck::cast_slice(b))?;
            Ok(buf)
        };
        let (bq, bk, bv) = (upload(&q)?, upload(&k)?, upload(&v)?);
        let dummy = gpu.alloc(16)?;
        let bo = gpu.alloc((out.len() * 2) as u64)?;
        let att = pipe_vit_op(&gpu, kernels::vision::VIT_OP_ATTN_BIDIR_F16, &bq, &bk, &bv, &bo, &b_seg, &dummy, &dummy, &dummy)?;
        let ap = q4_op_push(kernels::vision::VIT_OP_ATTN_BIDIR_F16, n as u32, nh as u32, d as u32, 1, 0, scale, 0.0);
        gpu.run_items(&[Item::Dispatch2(&att, &ap, n.div_ceil(8) as u32, nh as u32, true)], 1)?;
        gpu.read_buf(&bo, bytemuck::cast_slice_mut(&mut out))?;
    }
    let mut max_err = 0f32;
    for i in 0..out.len() {
        let got = f16::from_bits(out[i]).to_f32();
        max_err = max_err.max((got - oracle[i]).abs());
    }
    eprintln!("glimmer windowed attention (Dh=96, N={n}, {} windows) max_abs={max_err:.6}", (gh / wh + 1) * (gw / ww));
    assert!(max_err < 5e-3, "windowed attention error {max_err}");
    Ok(())
}
