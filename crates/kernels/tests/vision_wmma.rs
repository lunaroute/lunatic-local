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
