//! Wave32 and XMX ASR regression tests without checkpoints. Nemotron specializes IDs
//! 0 and 2 (not 1), exercising the Vulkan specialization-data offsets too.
#![cfg(not(target_os = "macos"))]

use anyhow::Result;
use half::f16;
use kernels::nemotron_asr::*;
use vk::{Gpu, Item};

fn asr_gpu() -> Result<Option<Gpu>> {
    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
        Err(_) => return Ok(None),
    };
    if !gpu.supports_asr() {
        anyhow::ensure!(std::env::var_os("LUNATIC_REQUIRE_GPU").is_none(), "ASR unsupported on this device");
        return Ok(None);
    }
    Ok(Some(gpu))
}

#[test]
fn asr_tiled_q41_matches_row_major() -> Result<()> {
    use kernels::qwen4::{pipe_q4_mm_acc, PcQ4Mm, Q4_MM_Q4_1, Q4_MM_Q4_1_TILE};
    let Some(gpu) = asr_gpu()? else { return Ok(()) };
    // Include both a partial row tile and a partial time tile.
    let (m, n, k) = (96usize, 35usize, 128usize);
    let x = gpu.alloc((n*k*2) as u64)?;
    let input: Vec<_> = (0..n*k).map(|i| f16::from_f32((i%31) as f32/32.0).to_bits()).collect();
    gpu.write_buf(&x, bytemuck::cast_slice(&input))?;
    let run = |fmt| -> Result<Vec<u16>> {
        let mut codes = vec![0u8; m*k/2];
        let mut params = vec![0u16; m*k/16];
        for r in 0..m {
            for b in 0..k/32 {
                let i = r*(k/32) + b;
                let j = if fmt == Q4_MM_Q4_1 { i } else { (r/32)*k + b*32 + r%32 };
                params[2*j] = f16::from_f32((i%13+1) as f32/256.0).to_bits();
                params[2*j+1] = f16::from_f32(-((i%7) as f32)/32.0).to_bits();
                for a in 0..16 { codes[j*16+a] = (i*71+a*29) as u8; }
            }
        }
        let c = gpu.alloc(codes.len() as u64)?;
        let p = gpu.alloc((params.len()*2) as u64)?;
        gpu.write_buf(&c, &codes)?;
        gpu.write_buf(&p, bytemuck::cast_slice(&params))?;
        let y = gpu.alloc((m*n*2) as u64)?;
        let pipe = pipe_q4_mm_acc(&gpu, fmt, true, 1, 64, 64, false, &c, &p, &x, &y, &x, &x)?;
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 2, 1, false)], 1)?;
        let mut out = vec![0u16; m*n];
        gpu.read_buf(&y, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    };
    let expected = run(Q4_MM_Q4_1)?;
    assert!(expected.iter().any(|&x| x != 0));
    assert_eq!(run(Q4_MM_Q4_1_TILE)?, expected);
    Ok(())
}

#[test]
fn asr_bidirectional_attention_matches_cpu() -> Result<()> {
    use kernels::cohere_asr::{cohere_push, pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
    let Some(gpu) = asr_gpu()? else { return Ok(()) };
    // Tiny clips, exact tiles, and both types of overlapping tail tile.
    for d in [64usize, 96, 160] {
        for n in [1usize, 7, 8, 9, 15, 16, 17, 32, 33, 63, 129] {
            let len = 2*n*d;
            let make = |seed: usize| -> Result<_> {
                let bits: Vec<u16> = (0..len).map(|i| {
                    let v = ((i*seed + i/13) % 127) as f32 / 63.0 - 1.0;
                    f16::from_f32(v).to_bits()
                }).collect();
                let data: Vec<f32> = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let buf = gpu.alloc((len*2) as u64)?;
                gpu.write_buf(&buf, bytemuck::cast_slice(&bits))?;
                Ok((data, buf))
            };
            let (q, qb) = make(13)?;
            let (k, kb) = make(37)?;
            let (v, vb) = make(47)?;
            let out = gpu.alloc((len*2) as u64)?;
            let pipe = pipe_cohere_op_spec(&gpu, COHERE_OP_ENC_ATTN, d as u32, 64,
                &qb, &kb, &vb, &out, &qb, &qb, &qb)?;
            let scale = 1.0 / (d as f32).sqrt();
            let pc = cohere_push(n as u32, 2, d as u32, 0, 0, 0, scale, 0.0);
            gpu.run_items(&[Item::Dispatch2(&pipe, &pc, n.div_ceil(32) as u32, 2, false)], 1)?;
            let mut got = vec![0u16; len];
            gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
            for h in 0..2 {
                for t in 0..n {
                    let q0 = (h*n+t)*d;
                    let mut sum = vec![0.0; d];
                    let mut z = 0.0;
                    for p in 0..n {
                        let k0 = (h*n+p)*d;
                        let score: f32 = (0..d).map(|j| q[q0+j]*k[k0+j]).sum();
                        let w = (score*scale).exp();
                        z += w;
                        for j in 0..d { sum[j] += w*v[k0+j]; }
                    }
                    for j in 0..d {
                        let actual = f16::from_bits(got[(2*t+h)*d+j]).to_f32();
                        assert!((actual - sum[j]/z).abs() < 0.001, "d={d} n={n} h={h} t={t} j={j}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn whisper_cross_attention_matches_cpu() -> Result<()> {
    use kernels::whisper::{pipe_whisp_op, whisp_push, WHISP_OP_DEC_CROSS_ATTN_D64};
    let Some(gpu) = asr_gpu()? else { return Ok(()) };
    let upload = |data: &[u8]| -> Result<_> {
        let b = gpu.alloc(data.len() as u64)?;
        gpu.write_buf(&b, data)?;
        Ok(b)
    };
    let q: Vec<f32> = (0..128).map(|i| (i%13) as f32 / 6.0 - 1.0).collect();
    let qb = upload(bytemuck::cast_slice(&q))?;
    let out = gpu.alloc(128*4)?;
    for n in [3usize, 37, 1500] {
        let make = |seed| (0..128*n).map(|i| {
            f16::from_f32(((i*seed+i/7)%101usize) as f32 / 50.0 - 1.0).to_bits()
        }).collect::<Vec<_>>();
        let (k,v) = (make(17usize),make(43usize));
        let kb = upload(bytemuck::cast_slice(&k))?;
        let vb = upload(bytemuck::cast_slice(&v))?;
        let state = upload(bytemuck::cast_slice(&[0u32,0,n as u32,0]))?;
        let pipe = pipe_whisp_op(&gpu, WHISP_OP_DEC_CROSS_ATTN_D64, 256,
            &qb, &kb, &vb, &state, &out, &qb, &qb)?;
        let pc = whisp_push(128,0,0,0,0,0,0.125,0.0);
        gpu.run_items(&[Item::Dispatch2(&pipe,&pc,2,1,false)],1)?;
        let mut got = [0f32;128];
        gpu.read_buf(&out,bytemuck::cast_slice_mut(&mut got))?;
        for h in 0..2 {
            let mut sum = [0f32;64];
            let mut z = 0.0;
            for t in 0..n {
                let base = (h*n+t)*64;
                let s: f32 = (0..64).map(|i| q[h*64+i]*f16::from_bits(k[base+i]).to_f32()).sum();
                let w = (s*0.125).exp();
                z += w;
                for i in 0..64 { sum[i] += w*f16::from_bits(v[base+i]).to_f32(); }
            }
            for i in 0..64 { assert!((got[h*64+i]-sum[i]/z).abs() < 1e-5); }
        }
    }
    Ok(())
}

#[test]
fn nemotron_chunk_attention_and_joint_argmax() -> Result<()> {
    let Some(gpu) = asr_gpu()? else { return Ok(()) };
    let upload = |bytes: &[u8]| -> Result<vk::Buf> {
        let buf = gpu.alloc(bytes.len() as u64)?;
        gpu.write_buf(&buf, bytes)?;
        Ok(buf)
    };
    // A zero content score and a log(2) relative bias for the current
    // position give that frame double weight. Include a partial final chunk.
    const T: usize = 7;
    const D: usize = 128;
    let mut qkv = vec![0u16; T * 3 * D];
    for t in 0..T {
        qkv[(3 * t + 2) * D..(3 * t + 3) * D].fill(f16::from_f32(t as f32).to_bits());
    }
    let mut rel = vec![0u16; 7 * D];
    rel[3 * D] = f16::ONE.to_bits();
    let mut bias = [0.0f32; D];
    let u = upload(bytemuck::cast_slice(&bias))?;
    bias[0] = std::f32::consts::LN_2;
    let v = upload(bytemuck::cast_slice(&bias))?;
    let qkv = upload(bytemuck::cast_slice(&qkv))?;
    let rel = upload(bytemuck::cast_slice(&rel))?;
    let out = gpu.alloc((T * D * 2) as u64)?;
    let attn = pipe_nem_op(&gpu, NEM_OP_REL_ATTN, 128, &qkv, &rel, &u, &v, &out, &u, &u)?;
    let pc = nem_push(T as u32, 1, 2, 1, 3, 0, 1.0, 0.0);
    gpu.run_items(&[Item::Dispatch2(&attn, &pc, T as u32, 1, false)], 1)?;
    let mut got = vec![0u16; T * D];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
    for (t, row) in got.chunks_exact(D).enumerate() {
        let start = (t / 2).saturating_sub(1) * 2;
        let end = T.min((t / 2 + 1) * 2);
        let expected = ((start..end).sum::<usize>() + t) as f32 / (end - start + 1) as f32;
        assert!(row.iter().all(|&x| (f16::from_bits(x).to_f32() - expected).abs() < 0.003), "frame {t}");
    }

    // A partial vocabulary group and nonzero frame offset exercise the
    // shared joint activation, including the final short batch. Q4_1 codes
    // 1 and 3, with d=0.5 and m=-0.5, select the upper half of each block.
    let codes = upload(&[0x31; 9 * 320])?;
    let params = upload(bytemuck::cast_slice(&[0xb8003800u32; 9 * 20]))?;
    let bias: Vec<f32> = (0..9).map(|i| i as f32).collect();
    let bias = upload(bytemuck::cast_slice(&bias))?;
    let frames: Vec<f32> = (0..5).flat_map(|i| std::iter::repeat_n(i as f32, 640)).collect();
    let frames = upload(bytemuck::cast_slice(&frames))?;
    let pred = upload(bytemuck::cast_slice(&[-1.5f32; 640]))?;
    let state = upload(bytemuck::cast_slice(&[1u32, 4, 0, 0]))?;
    let output = gpu.alloc(4 * 9 * 4)?;
    let joint = pipe_nem_op(&gpu, NEM_OP_JOINT_HEAD_Q4_1, 256,
        &codes, &params, &bias, &frames, &pred, &output, &state)?;
    for count in 1..=4u32 {
        gpu.write_buf(&state, bytemuck::cast_slice(&[1, count, 0, 0]))?;
        let mut logits = [-1.0f32; 36];
        gpu.write_buf(&output, bytemuck::cast_slice(&logits))?;
        gpu.run(&joint, &nem_push(9, 640, 0, 0, 0, 0, 0.0, 0.0), 2, 1)?;
        gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut logits))?;
        for (i, &value) in logits.iter().enumerate() {
            let f = i / 9;
            let expected = (f as f32 - 0.5).max(0.0) * 320.0 + (i % 9) as f32;
            assert_eq!(value, if f < count as usize { expected } else { -1.0 });
        }
    }

    // Two valid frames in an eight-group dispatch. Tie-break by token ID,
    // and don't overwrite the slots beyond the active part of the batch.
    let mut logits = [-10.0f32; 2 * 513];
    logits[512] = 1.0;
    logits[31] = 1.0;
    logits[513 + 501] = 2.0;
    let logits = upload(bytemuck::cast_slice(&logits))?;
    let state = upload(bytemuck::cast_slice(&[0u32, 2, 0, 0]))?;
    let mut ids = [u32::MAX; 8];
    let tokens = upload(bytemuck::cast_slice(&ids))?;
    let argmax = pipe_nem_op(&gpu, NEM_OP_JOINT_ARGMAX, 256, &logits, &tokens, &state, &u, &u, &u, &u)?;
    gpu.run(&argmax, &nem_push(513, 0, 0, 0, 0, 0, 0.0, 0.0), 8, 1)?;
    gpu.read_buf(&tokens, bytemuck::cast_slice_mut(&mut ids))?;
    assert_eq!(ids[..2], [31, 501]);
    assert_eq!(ids[2..], [u32::MAX; 6]);
    Ok(())
}
