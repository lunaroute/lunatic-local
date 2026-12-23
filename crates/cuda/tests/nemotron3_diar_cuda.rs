//! CUDA kernel parity and live model tests for NVIDIA Nemotron-3-Diarization.
//!
//! GPU tests auto-select a supported CUDA device (or `LUNATIC_CUDA_DEVICE`) and skip cleanly on
//! hosts without a supported `sm_86`/`sm_120`/`sm_121` GPU unless `LUNATIC_REQUIRE_GPU=1`.

#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::AsrOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use half::f16;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    let require = matches!(std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref(), Some("1" | "true" | "TRUE"));
    let explicit = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse::<usize>().ok());
    let dev = if let Some(ord) = explicit {
        Device::get(ord).ok()
    } else {
        let count = Device::count().unwrap_or(0);
        (0..count)
            .filter_map(|i| Device::get(i).ok())
            .find(|d| matches!(d.compute_capability().ok(), Some((12, 0 | 1) | (8, 6))))
    };
    let Some(dev) = dev else {
        if require {
            panic!("LUNATIC_REQUIRE_GPU=1 but no supported CUDA GPU (sm_86/sm_120/sm_121) found");
        }
        eprintln!("skip: no supported CUDA GPU (sm_86/sm_120/sm_121)");
        return None;
    };
    let sm = dev.sm().ok()?;
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, sm) {
        Ok(k) => k,
        Err(e) => {
            if require {
                panic!("LUNATIC_REQUIRE_GPU=1 but Kernels::load_auto failed: {e}");
            }
            eprintln!("skip: {e}");
            return None;
        }
    };
    Some((dev, ctx, stream, kernels))
}

fn gen_f32(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i.wrapping_add(seed)).wrapping_mul(2654435761) >> 16;
            ((x as i16) as f32 / 32768.0) * scale
        })
        .collect()
}

#[test]
fn diar_gather_ln_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (n_enc, l, d) = (4usize, 5usize, 512usize);
    let eps = 1e-5f32;
    // Include large offsets (+500) so single-pass E[x^2] - E[x]^2 would lose precision vs two-pass.
    let embeds_f32: Vec<f32> = gen_f32(n_enc * d, 11, 2.0)
        .into_iter()
        .enumerate()
        .map(|(i, v)| v + if (i / d) == 2 { 500.0 } else { 0.0 })
        .collect();
    let embeds_f16: Vec<u16> = embeds_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let embeds_q: Vec<f32> = embeds_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let silence: Vec<f32> = gen_f32(d, 73, 3.0).into_iter().map(|v| v - 250.0).collect();
    let ln_w = gen_f32(d, 101, 1.5);
    let ln_b = gen_f32(d, 211, 0.5);
    let src: [i32; 5] = [2, -1, 0, -1, 1];

    let mut ref_h = vec![0.0f32; l * d];
    for (t, &s) in src.iter().enumerate() {
        let row: &[f32] = if s >= 0 {
            let idx = s as usize;
            &embeds_q[idx * d..(idx + 1) * d]
        } else {
            &silence
        };
        let mean: f64 = row.iter().map(|&x| x as f64).sum::<f64>() / d as f64;
        let var: f64 = row.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for i in 0..d {
            ref_h[t * d + i] = ((row[i] as f64 - mean) * inv * ln_w[i] as f64 + ln_b[i] as f64) as f32;
        }
    }

    let d_embeds = DeviceBuffer::alloc(&ctx, embeds_f16.len() * 2)?;
    d_embeds.write(0, bytemuck::cast_slice(&embeds_f16))?;
    let d_sil = DeviceBuffer::alloc(&ctx, silence.len() * 4)?;
    d_sil.write(0, bytemuck::cast_slice(&silence))?;
    let d_src = DeviceBuffer::alloc(&ctx, src.len() * 4)?;
    d_src.write(0, bytemuck::cast_slice(&src))?;
    let d_w = DeviceBuffer::alloc(&ctx, ln_w.len() * 4)?;
    d_w.write(0, bytemuck::cast_slice(&ln_w))?;
    let d_b = DeviceBuffer::alloc(&ctx, ln_b.len() * 4)?;
    d_b.write(0, bytemuck::cast_slice(&ln_b))?;
    let d_h = DeviceBuffer::alloc(&ctx, l * d * 4)?;

    let mut args = AsrOpArgs {
        b0: d_embeds.ptr(),
        b1: d_sil.ptr(),
        b2: d_src.ptr(),
        b3: d_w.ptr(),
        b4: d_b.ptr(),
        b5: d_h.ptr(),
        a0: l as u32,
        a1: d as u32,
        f0: eps,
        ..Default::default()
    };
    unsafe {
        kernels.launch("diar_gather_ln_f32", &LaunchConfig::new([l as u32, 1, 1], [128, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;

    let mut got = vec![0.0f32; l * d];
    d_h.read(0, bytemuck::cast_slice_mut(&mut got))?;
    let max_abs = got.iter().zip(&ref_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_abs < 2e-3, "diar_gather_ln_f32 max_abs={max_abs}");
    Ok(())
}

#[test]
fn diar_head_out_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (l, hd, n_spk) = (7usize, 192usize, 8usize);
    let dense_f32 = gen_f32(8 * l * hd, 17, 2.5);
    let dense_f16: Vec<u16> = dense_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let dense_q: Vec<f32> = dense_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let dense_b = gen_f32(hd, 29, 0.5);
    let out_w = gen_f32(n_spk * hd, 43, 0.25);
    let out_b = gen_f32(n_spk, 59, 0.4);

    let mut ref_logits = vec![0.0f32; 8 * l * n_spk];
    let mut ref_probs = vec![0.0f32; l * n_spk];
    for t in 0..l {
        let mut psum = [0.0f64; 8];
        for s in 0..8 {
            let r = 8 * t + s;
            for j in 0..n_spk {
                let mut acc = out_b[j] as f64;
                for k in 0..hd {
                    let v = (dense_q[r * hd + k] as f64 + dense_b[k] as f64).max(0.0);
                    acc += v * out_w[j * hd + k] as f64;
                }
                ref_logits[r * n_spk + j] = acc as f32;
                psum[j] += 1.0 / (1.0 + (-acc).exp());
            }
        }
        for j in 0..n_spk {
            ref_probs[t * n_spk + j] = (psum[j] / 8.0) as f32;
        }
    }

    let d_dense = DeviceBuffer::alloc(&ctx, dense_f16.len() * 2)?;
    d_dense.write(0, bytemuck::cast_slice(&dense_f16))?;
    let d_db = DeviceBuffer::alloc(&ctx, dense_b.len() * 4)?;
    d_db.write(0, bytemuck::cast_slice(&dense_b))?;
    let d_ow = DeviceBuffer::alloc(&ctx, out_w.len() * 4)?;
    d_ow.write(0, bytemuck::cast_slice(&out_w))?;
    let d_ob = DeviceBuffer::alloc(&ctx, out_b.len() * 4)?;
    d_ob.write(0, bytemuck::cast_slice(&out_b))?;
    let d_lg = DeviceBuffer::alloc(&ctx, ref_logits.len() * 4)?;
    let d_pr = DeviceBuffer::alloc(&ctx, ref_probs.len() * 4)?;

    let mut args = AsrOpArgs {
        b0: d_dense.ptr(),
        b1: d_db.ptr(),
        b2: d_ow.ptr(),
        b3: d_ob.ptr(),
        b4: d_lg.ptr(),
        b5: d_pr.ptr(),
        a0: l as u32,
        a1: hd as u32,
        ..Default::default()
    };
    unsafe {
        kernels.launch("diar_head_out_f32", &LaunchConfig::new([l as u32, 1, 1], [256, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;

    let mut got_lg = vec![0.0f32; ref_logits.len()];
    let mut got_pr = vec![0.0f32; ref_probs.len()];
    d_lg.read(0, bytemuck::cast_slice_mut(&mut got_lg))?;
    d_pr.read(0, bytemuck::cast_slice_mut(&mut got_pr))?;
    let err_lg = got_lg.iter().zip(&ref_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_pr = got_pr.iter().zip(&ref_probs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_lg < 2e-3, "diar_head_out_f32 logits max_abs={err_lg}");
    assert!(err_pr < 2e-3, "diar_head_out_f32 probs max_abs={err_pr}");
    Ok(())
}

#[test]
fn asr_whisp_enc_attn_d64_key_mask_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (t_len, h_heads, dh) = (67usize, 8usize, 64usize);
    let scale = 1.0 / (dh as f32).sqrt();
    let q_f32 = gen_f32(h_heads * t_len * dh, 5, 0.8);
    let mut k_f32 = gen_f32(h_heads * t_len * dh, 13, 0.8);
    let mut v_f32 = gen_f32(h_heads * t_len * dh, 23, 0.8);
    // Poison the final key/value frame (index 66) so leakage would be unmistakable.
    for h in 0..h_heads {
        for d in 0..dh {
            k_f32[(h * t_len + (t_len - 1)) * dh + d] = 50.0;
            v_f32[(h * t_len + (t_len - 1)) * dh + d] = -50.0;
        }
    }
    let to_f16 = |src: &[f32]| -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = src.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let q: Vec<f32> = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        (bits, q)
    };
    let (q_bits, q_q) = to_f16(&q_f32);
    let (k_bits, k_q) = to_f16(&k_f32);
    let (v_bits, v_q) = to_f16(&v_f32);

    let dq = DeviceBuffer::alloc(&ctx, q_bits.len() * 2)?;
    dq.write(0, bytemuck::cast_slice(&q_bits))?;
    let dk = DeviceBuffer::alloc(&ctx, k_bits.len() * 2)?;
    dk.write(0, bytemuck::cast_slice(&k_bits))?;
    let dv = DeviceBuffer::alloc(&ctx, v_bits.len() * 2)?;
    dv.write(0, bytemuck::cast_slice(&v_bits))?;
    let dout = DeviceBuffer::alloc(&ctx, t_len * h_heads * dh * 2)?;

    let cpu_attn = |k_limit: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * h_heads * dh];
        for h in 0..h_heads {
            for qi in 0..t_len {
                let mut scores = vec![0.0f64; k_limit];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..k_limit {
                    let mut dot = 0.0f64;
                    for d in 0..dh {
                        dot += q_q[(h * t_len + qi) * dh + d] as f64 * k_q[(h * t_len + ki) * dh + d] as f64;
                    }
                    let s = dot * scale as f64;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0f64;
                    for ki in 0..k_limit {
                        acc += (scores[ki] / sum) * v_q[(h * t_len + ki) * dh + d] as f64;
                    }
                    out[qi * (h_heads * dh) + h * dh + d] = acc as f32;
                }
            }
        }
        out
    };

    for (a3, k_limit) in [(t_len as u32 - 1, t_len - 1), (0u32, t_len)] {
        let mut args = AsrOpArgs {
            b0: dq.ptr(),
            b1: dk.ptr(),
            b2: dv.ptr(),
            b3: dout.ptr(),
            a0: t_len as u32,
            a1: h_heads as u32,
            a3,
            f0: scale,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "asr_whisp_enc_attn_d64",
                &LaunchConfig::new([t_len.div_ceil(64) as u32, h_heads as u32, 1], [128, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;
        let mut got_u16 = vec![0u16; t_len * h_heads * dh];
        dout.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
        let got: Vec<f32> = got_u16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let ref_o = cpu_attn(k_limit);
        let max_err = got.iter().zip(&ref_o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 3e-3, "asr_whisp_enc_attn_d64 a3={a3} max_err={max_err}");
    }
    Ok(())
}
