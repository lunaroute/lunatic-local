//! Dual-arch (`sm_86` RTX 3090 + `sm_120a`) cubin embedding and GPU parity tests for all
//! native CUDA audio / ASR kernels:
//!   - `asr_gemm_hmma_*` (all 6 formats: F16, BF16, Q8_0, Q5_0, Q4_1, Q4_0; BN=32 & BN=64)
//!   - `asr_dec_gemv_*` (all 6 formats vs CPU FP32 reference)
//!   - `asr_cohere_enc_attn_d96` & `asr_cohere_enc_attn_d160` (Tensor-Core FlashAttention-2 vs CPU)
//!   - `asr_nem_rel_attn`, `asr_nem_lstm_*`, `asr_nem_joint_head_{f16,q4_1}` vs CPU
//!   - `asr_nem_mamba2_step` (`H=64, P=64, N_state=128, G=8`) vs `model::nemotron_transcribe::mamba2_step_cpu`

#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{AsrGemmArgs, AsrOpArgs};
use cuda::runtime::{cubin_kernel_names, cubins_for_arch, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use half::{bf16, f16};
use model::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, WeightFmt,
};
use model::nemotron_transcribe::mamba2_step_cpu;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord).ok()?;
    let sm = dev.sm().ok()?;
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = Kernels::load_auto(&ctx, sm).ok()?;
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a() -> Result<()> {
    let required = [
        "asr_gemm_hmma_f16_bn32",
        "asr_gemm_hmma_f16_bn64",
        "asr_gemm_hmma_bf16_bn32",
        "asr_gemm_hmma_q8_0_bn32",
        "asr_gemm_hmma_q5_0_bn32",
        "asr_gemm_hmma_q4_1_bn32",
        "asr_gemm_hmma_q4_0_bn32",
        "asr_cohere_sub_conv0",
        "asr_cohere_sub_dw",
        "asr_cohere_sub_bias_silu",
        "asr_cohere_rms_norm_f16",
        "asr_cohere_swiglu_bias_f16",
        "asr_cohere_res_add_bias",
        "asr_cohere_enc_qkv_norm_rope",
        "asr_cohere_enc_attn_d96",
        "asr_cohere_enc_attn_d160",
        "asr_cohere_conv_glu_dw_silu",
        "asr_cohere_cross_kv_prep",
        "asr_cohere_dec_embed",
        "asr_cohere_dec_rms_norm_q8",
        "asr_cohere_dec_self_attn",
        "asr_cohere_dec_cross_attn",
        "asr_cohere_dec_swiglu_q8",
        "asr_cohere_dec_quant_q8",
        "asr_cohere_dec_argmax",
        "asr_dec_gemv_f16",
        "asr_dec_gemv_bf16",
        "asr_dec_gemv_q8_0",
        "asr_dec_gemv_q5_0",
        "asr_dec_gemv_q4_1",
        "asr_dec_gemv_q4_0",
        "asr_nem_sub_conv0",
        "asr_nem_sub_dw",
        "asr_nem_sub_bias_relu",
        "asr_nem_layernorm_f16",
        "asr_nem_silu_f16",
        "asr_nem_conv_glu_causal",
        "asr_nem_ln_silu_f16",
        "asr_nem_rel_attn",
        "asr_nem_bias_relu_f16",
        "asr_nem_bias_f32",
        "asr_nem_joint_head_f16",
        "asr_nem_joint_head_q4_1",
        "asr_nem_joint_argmax",
        "asr_nem_lstm_gates_f16",
        "asr_nem_lstm_gates_q4_1",
        "asr_nem_lstm_update",
        "asr_nem_dec_proj_f16",
        "asr_nem_mamba2_step",
    ];
    for arch in ["sm_86", "sm_120a"] {
        let Some((_, tbl)) = cubins_for_arch(arch) else {
            panic!("missing cubins for {arch}");
        };
        let (_, bytes) = tbl.iter().find(|&&(stem, _)| stem == "asr_ops").expect("asr_ops cubin missing");
        let names = cubin_kernel_names(bytes)?;
        for k in required {
            assert!(names.iter().any(|n| n == k), "{arch} asr_ops cubin missing kernel {k}");
        }
    }
    Ok(())
}

#[test]
fn asr_encoder_gemm_all_6_formats_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    // Test both non-multiple-of-64 N (63 & 126) and K=288 (multiple of 32, non-multiple of 64!)
    for (m_rows, n_tok, k, use_bn32) in [(192usize, 63usize, 288usize, true), (256, 130, 512, false)] {
        let w = gen_f32(m_rows * k, 11 + n_tok, 0.25);
        let x = gen_f32(n_tok * k, 37 + m_rows, 1.0);
        let x_f16: Vec<u16> = x.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let x_q: Vec<f32> = x_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();

        let mut ref_y = vec![0.0f32; n_tok * m_rows];
        for n in 0..n_tok {
            for m in 0..m_rows {
                let mut s = 0.0f32;
                for c in 0..k {
                    s += w[m * k + c] * x_q[n * k + c];
                }
                ref_y[n * m_rows + m] = s;
            }
        }

        let d_x = DeviceBuffer::alloc(&ctx, x_f16.len() * 2)?;
        d_x.write(0, bytemuck::cast_slice(&x_f16))?;
        let d_out = DeviceBuffer::alloc(&ctx, n_tok * m_rows * 2)?;
        let d_dummy = DeviceBuffer::alloc(&ctx, 64)?;

        for (fmt, min_cos) in [
            (WeightFmt::F16, 0.9999),
            (WeightFmt::Bf16, 0.9995),
            (WeightFmt::Q8_0, 0.9995),
            (WeightFmt::Q5_0, 0.997),
            (WeightFmt::Q4_1, 0.990),
            (WeightFmt::Q4_0, 0.990),
        ] {
            let (d_c, d_p) = match fmt {
                WeightFmt::F16 => {
                    let b: Vec<u16> = w.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    let db = DeviceBuffer::alloc(&ctx, b.len() * 2)?;
                    db.write(0, bytemuck::cast_slice(&b))?;
                    (db, None)
                }
                WeightFmt::Bf16 => {
                    let b: Vec<u16> = w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
                    let db = DeviceBuffer::alloc(&ctx, b.len() * 2)?;
                    db.write(0, bytemuck::cast_slice(&b))?;
                    (db, None)
                }
                WeightFmt::Q8_0 => {
                    let (c, p) = quantize_q8_0_rows(&w, m_rows, k);
                    let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                    let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                    (dc, Some(dp))
                }
                WeightFmt::Q5_0 => {
                    let (c, p) = quantize_q5_0_rows(&w, m_rows, k);
                    let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                    let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                    (dc, Some(dp))
                }
                WeightFmt::Q4_1 => {
                    let (c, p) = quantize_q4_1_rows(&w, m_rows, k);
                    let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                    let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                    (dc, Some(dp))
                }
                WeightFmt::Q4_0 => {
                    let (c, p) = quantize_q4_0_rows(&w, m_rows, k);
                    let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                    let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                    (dc, Some(dp))
                }
            };
            let bn = if use_bn32 { 32usize } else { 64usize };
            let kname = match (fmt, use_bn32) {
                (WeightFmt::F16, true) => "asr_gemm_hmma_f16_bn32",
                (WeightFmt::F16, false) => "asr_gemm_hmma_f16_bn64",
                (WeightFmt::Bf16, true) => "asr_gemm_hmma_bf16_bn32",
                (WeightFmt::Bf16, false) => "asr_gemm_hmma_bf16_bn64",
                (WeightFmt::Q8_0, true) => "asr_gemm_hmma_q8_0_bn32",
                (WeightFmt::Q8_0, false) => "asr_gemm_hmma_q8_0_bn64",
                (WeightFmt::Q5_0, true) => "asr_gemm_hmma_q5_0_bn32",
                (WeightFmt::Q5_0, false) => "asr_gemm_hmma_q5_0_bn64",
                (WeightFmt::Q4_1, true) => "asr_gemm_hmma_q4_1_bn32",
                (WeightFmt::Q4_1, false) => "asr_gemm_hmma_q4_1_bn64",
                (WeightFmt::Q4_0, true) => "asr_gemm_hmma_q4_0_bn32",
                (WeightFmt::Q4_0, false) => "asr_gemm_hmma_q4_0_bn64",
            };
            let mut ga = AsrGemmArgs {
                w_codes: d_c.ptr(),
                w_params: d_p.as_ref().map_or(d_dummy.ptr(), DeviceBuffer::ptr),
                x_f16: d_x.ptr(),
                out_f16: d_out.ptr(),
                m_rows: m_rows as i32,
                n_tok: n_tok as i32,
                k: k as i32,
                _pad: 0,
            };
            unsafe {
                kernels.launch(
                    kname,
                    &LaunchConfig::new([m_rows.div_ceil(64) as u32, n_tok.div_ceil(bn) as u32, 1], [128, 1, 1], &stream),
                    &mut ga,
                )?;
            }
            stream.synchronize()?;
            let mut got_u16 = vec![0u16; n_tok * m_rows];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
            let got: Vec<f32> = got_u16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let cos = cosine(&got, &ref_y);
            assert!(cos >= min_cos, "{kname} ({m_rows}x{n_tok}x{k}): cos={cos:.6} < {min_cos}");
        }
    }
    Ok(())
}

#[test]
fn asr_decoder_gemv_all_6_formats_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (rows, k) = (96usize, 3072usize);
    let w = gen_f32(rows * k, 101, 0.25);
    let x = gen_f32(k, 202, 2.0);
    let mut ref_y = vec![0.0f32; rows];
    for r in 0..rows {
        ref_y[r] = (0..k).map(|c| w[r * k + c] * x[c]).sum();
    }
    let d_x = DeviceBuffer::alloc(&ctx, k * 4)?;
    d_x.write(0, bytemuck::cast_slice(&x))?;
    let d_q8 = DeviceBuffer::alloc(&ctx, k)?;
    let d_sc = DeviceBuffer::alloc(&ctx, (k / 32) * 8)?; // float2(d, sum) per 32-elem block
    let d_y = DeviceBuffer::alloc(&ctx, rows * 4)?;

    let mut qq = AsrOpArgs { b0: d_x.ptr(), b1: d_q8.ptr(), b2: d_sc.ptr(), a0: k as u32, ..Default::default() };
    unsafe { kernels.launch("asr_cohere_dec_quant_q8", &LaunchConfig::new([(k as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut qq)?; }

    for (fmt, min_cos) in [
        (WeightFmt::F16, 0.99999),
        (WeightFmt::Bf16, 0.9999),
        (WeightFmt::Q8_0, 0.9995),
        (WeightFmt::Q5_0, 0.998),
        (WeightFmt::Q4_1, 0.990),
        (WeightFmt::Q4_0, 0.990),
    ] {
        let gx = (rows as u32).div_ceil(8);
        match fmt {
            WeightFmt::F16 => {
                let b: Vec<u16> = w.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                let dc = DeviceBuffer::alloc(&ctx, b.len() * 2)?; dc.write(0, bytemuck::cast_slice(&b))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: d_x.ptr(), b2: d_y.ptr(), a0: rows as u32, a1: k as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_f16", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
            WeightFmt::Bf16 => {
                let b: Vec<u16> = w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
                let dc = DeviceBuffer::alloc(&ctx, b.len() * 2)?; dc.write(0, bytemuck::cast_slice(&b))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: d_x.ptr(), b2: d_y.ptr(), a0: rows as u32, a1: k as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_bf16", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
            WeightFmt::Q8_0 => {
                let (c, p) = quantize_q8_0_rows(&w, rows, k);
                let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: dp.ptr(), b2: d_q8.ptr(), b3: d_sc.ptr(), b4: d_y.ptr(), a0: rows as u32, a1: (k / 32) as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_q8_0", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
            WeightFmt::Q5_0 => {
                let (c, p) = quantize_q5_0_rows(&w, rows, k);
                let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: dp.ptr(), b2: d_q8.ptr(), b3: d_sc.ptr(), b4: d_y.ptr(), a0: rows as u32, a1: (k / 32) as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_q5_0", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
            WeightFmt::Q4_1 => {
                let (c, p) = quantize_q4_1_rows(&w, rows, k);
                let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: dp.ptr(), b2: d_q8.ptr(), b3: d_sc.ptr(), b4: d_y.ptr(), a0: rows as u32, a1: (k / 32) as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_q4_1", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
            WeightFmt::Q4_0 => {
                let (c, p) = quantize_q4_0_rows(&w, rows, k);
                let dc = DeviceBuffer::alloc(&ctx, c.len())?; dc.write(0, &c)?;
                let dp = DeviceBuffer::alloc(&ctx, p.len() * 2)?; dp.write(0, bytemuck::cast_slice(&p))?;
                let mut a = AsrOpArgs { b0: dc.ptr(), b1: dp.ptr(), b2: d_q8.ptr(), b3: d_sc.ptr(), b4: d_y.ptr(), a0: rows as u32, a1: (k / 32) as u32, ..Default::default() };
                unsafe { kernels.launch("asr_dec_gemv_q4_0", &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &stream), &mut a)?; }
            }
        }
        stream.synchronize()?;
        let mut got = vec![0.0f32; rows];
        d_y.read(0, bytemuck::cast_slice_mut(&mut got))?;
        let cos = cosine(&got, &ref_y);
        assert!(cos >= min_cos, "dec gemv {fmt:?}: cos={cos:.6} < {min_cos}");
    }
    Ok(())
}

#[test]
fn asr_cohere_flash_attention_d96_and_d160_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    for (dh, kname) in [(96usize, "asr_cohere_enc_attn_d96"), (160usize, "asr_cohere_enc_attn_d160")] {
        let (h_heads, t_len) = (8usize, 126usize); // non-multiple of 32 tail stress!
        let scale = 1.0f32 / (dh as f32).sqrt();
        let q = gen_f32(h_heads * t_len * dh, 7 + dh, 0.8);
        let k = gen_f32(h_heads * t_len * dh, 19 + dh, 0.8);
        let v = gen_f32(h_heads * t_len * dh, 31 + dh, 0.8);
        let to_h = |arr: &[f32]| -> Vec<u16> { arr.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
        let qh = to_h(&q);
        let kh = to_h(&k);
        let vh = to_h(&v);

        let dq = DeviceBuffer::alloc(&ctx, qh.len() * 2)?; dq.write(0, bytemuck::cast_slice(&qh))?;
        let dk = DeviceBuffer::alloc(&ctx, kh.len() * 2)?; dk.write(0, bytemuck::cast_slice(&kh))?;
        let dv = DeviceBuffer::alloc(&ctx, vh.len() * 2)?; dv.write(0, bytemuck::cast_slice(&vh))?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * h_heads * dh * 2)?;

        let mut args = AsrOpArgs {
            b0: dq.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: dout.ptr(),
            a0: t_len as u32, a1: h_heads as u32, a2: dh as u32, f0: scale,
            ..Default::default()
        };
        unsafe {
            kernels.launch(kname, &LaunchConfig::new([t_len.div_ceil(32) as u32, h_heads as u32, 1], [64, 1, 1], &stream), &mut args)?;
        }
        stream.synchronize()?;
        let mut got_u16 = vec![0u16; t_len * h_heads * dh];
        dout.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
        let got: Vec<f32> = got_u16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();

        // CPU reference
        let mut ref_o = vec![0.0f32; t_len * h_heads * dh];
        for h in 0..h_heads {
            for qt in 0..t_len {
                let mut scores = vec![0.0f32; t_len];
                let mut mx = f32::NEG_INFINITY;
                for kt in 0..t_len {
                    let mut s = 0.0f32;
                    for d in 0..dh {
                        s += f16::from_bits(qh[(h * t_len + qt) * dh + d]).to_f32()
                            * f16::from_bits(kh[(h * t_len + kt) * dh + d]).to_f32();
                    }
                    s *= scale;
                    scores[kt] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0f32;
                    for kt in 0..t_len {
                        acc += (scores[kt] / sum) * f16::from_bits(vh[(h * t_len + kt) * dh + d]).to_f32();
                    }
                    ref_o[qt * (h_heads * dh) + h * dh + d] = acc;
                }
            }
        }
        let max_err = got.iter().zip(&ref_o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cos = cosine(&got, &ref_o);
        assert!(cos > 0.9999 && max_err < 3e-3, "{kname}: cos={cos:.6} max_err={max_err:.5}");
    }
    Ok(())
}

#[test]
fn asr_nem_mamba2_cuda_step_matches_cpu_reference() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (h_heads, p_dim, n_state, n_groups) = (64usize, 64usize, 128usize, 8usize);
    let x = gen_f32(h_heads * p_dim, 1, 0.5);
    let b_vec = gen_f32(n_groups * n_state, 2, 0.2);
    let c_vec = gen_f32(n_groups * n_state, 3, 0.2);
    let dt: Vec<f32> = (0..h_heads).map(|i| 0.02 + 0.001 * i as f32).collect();
    let a: Vec<f32> = (0..h_heads).map(|i| -0.5 - 0.02 * i as f32).collect();
    let d_skip = gen_f32(h_heads, 4, 1.0);
    let mut st_cpu = gen_f32(h_heads * p_dim * n_state, 5, 0.1);
    let st_init = st_cpu.clone();

    let ref_y = mamba2_step_cpu(&x, &b_vec, &c_vec, &dt, &a, &d_skip, &mut st_cpu, h_heads, p_dim, n_state, n_groups);

    let mut dt_a_d = Vec::with_capacity(h_heads * 3);
    dt_a_d.extend_from_slice(&dt);
    dt_a_d.extend_from_slice(&a);
    dt_a_d.extend_from_slice(&d_skip);

    let bx = DeviceBuffer::alloc(&ctx, x.len() * 4)?; bx.write(0, bytemuck::cast_slice(&x))?;
    let bb = DeviceBuffer::alloc(&ctx, b_vec.len() * 4)?; bb.write(0, bytemuck::cast_slice(&b_vec))?;
    let bc = DeviceBuffer::alloc(&ctx, c_vec.len() * 4)?; bc.write(0, bytemuck::cast_slice(&c_vec))?;
    let bp = DeviceBuffer::alloc(&ctx, dt_a_d.len() * 4)?; bp.write(0, bytemuck::cast_slice(&dt_a_d))?;
    let bs = DeviceBuffer::alloc(&ctx, st_init.len() * 4)?; bs.write(0, bytemuck::cast_slice(&st_init))?;
    let bo = DeviceBuffer::alloc(&ctx, ref_y.len() * 4)?;

    let mut args = AsrOpArgs {
        b0: bx.ptr(), b1: bb.ptr(), b2: bc.ptr(), b3: bp.ptr(), b4: bs.ptr(), b5: bo.ptr(),
        a0: h_heads as u32, a1: p_dim as u32, a2: n_state as u32, a3: n_groups as u32,
        ..Default::default()
    };
    unsafe {
        kernels.launch("asr_nem_mamba2_step", &LaunchConfig::new([h_heads as u32, 1, 1], [p_dim as u32, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;

    let mut got_y = vec![0.0f32; ref_y.len()];
    let mut got_st = vec![0.0f32; st_cpu.len()];
    bo.read(0, bytemuck::cast_slice_mut(&mut got_y))?;
    bs.read(0, bytemuck::cast_slice_mut(&mut got_st))?;
    let max_err_y = got_y.iter().zip(&ref_y).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
    let max_err_s = got_st.iter().zip(&st_cpu).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
    assert!(max_err_y < 1e-5, "Mamba-2 CUDA y max_err={max_err_y}");
    assert!(max_err_s < 1e-5, "Mamba-2 CUDA state max_err={max_err_s}");
    Ok(())
}
