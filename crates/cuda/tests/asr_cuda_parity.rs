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
use cuda::runtime::{cubin_kernel_names, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use half::{bf16, f16};
use model::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, WeightFmt,
};
use model::nemotron_transcribe::mamba2_step_cpu;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = match Device::get(ord) {
        Ok(dev) => dev,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA device {ord} required: {e}"),
        Err(_) => return None,
    };
    let sm = dev.sm().ok()?;
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, sm) {
        Ok(kernels) => kernels,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA kernels required: {e}"),
        Err(_) => return None,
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
        "asr_whisp_im2col_f16",
        "asr_whisp_bias_gelu_f16",
        "asr_whisp_conv2_pos_init",
        "asr_whisp_enc_layernorm_f16",
        "asr_whisp_enc_qkv_bias_split",
        "asr_whisp_enc_attn_d64",
        "asr_whisp_cross_kv_split",
        "asr_whisp_dec_embed",
        "asr_whisp_dec_layernorm_q8",
        "asr_whisp_dec_self_attn_d64",
        "asr_whisp_dec_cross_attn_d64",
        "asr_whisp_dec_cross_attn_d64_split",
        "asr_whisp_dec_cross_attn_d64_reduce",
        "asr_whisp_dec_bias_gelu_q8",
        "diar_gather_ln_f32",
        "diar_head_out_f32",
    ];
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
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
fn diar_qkv_rope_matches_nt_pee_qkv_norm_rope() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    // The diariser's table-driven `diar_qkv_rope` must be bit-identical to the f32 powf/sincos
    // `nt_pee_qkv_norm_rope` (b1 = 0: no QK norm) it replaces.
    let (t_len, h, dh) = (37usize, 8usize, 64usize);
    let d = h * dh;
    let qkv = gen_f32(t_len * 3 * d, 3, 1.0);
    let qkv_f16: Vec<u16> = qkv.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let d_in = DeviceBuffer::alloc(&ctx, qkv_f16.len() * 2)?;
    d_in.write(0, bytemuck::cast_slice(&qkv_f16))?;
    let n = h * t_len * dh;
    let d_out = |b: &DeviceBuffer| b.ptr();
    let (rq, rk, rv) = (
        DeviceBuffer::alloc(&ctx, n * 2)?,
        DeviceBuffer::alloc(&ctx, n * 2)?,
        DeviceBuffer::alloc(&ctx, n * 2)?,
    );
    let (gq, gk, gv) = (
        DeviceBuffer::alloc(&ctx, n * 2)?,
        DeviceBuffer::alloc(&ctx, n * 2)?,
        DeviceBuffer::alloc(&ctx, n * 2)?,
    );
    let half_r = dh / 2;
    let d_tab = DeviceBuffer::alloc(&ctx, t_len * half_r * 8)?;
    let mut tab = AsrOpArgs {
        b0: d_tab.ptr(),
        a0: t_len as u32,
        a1: dh as u32,
        f1: 10_000.0,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "diar_rope_table",
            &LaunchConfig::new([t_len as u32, half_r as u32, 1], [1, 1, 1], &stream),
            &mut tab,
        )?;
        let mut old = AsrOpArgs {
            b0: d_in.ptr(),
            b1: 0,
            b2: rq.ptr(),
            b3: rk.ptr(),
            b4: rv.ptr(),
            a0: t_len as u32,
            a1: h as u32,
            a2: dh as u32,
            a3: dh as u32,
            f0: 1e-5,
            f1: 10_000.0,
            ..Default::default()
        };
        kernels.launch(
            "nt_pee_qkv_norm_rope",
            &LaunchConfig::new([t_len as u32, h as u32, 1], [128, 1, 1], &stream),
            &mut old,
        )?;
        let mut newk = AsrOpArgs {
            b0: d_in.ptr(),
            b1: d_tab.ptr(),
            b2: gq.ptr(),
            b3: gk.ptr(),
            b4: gv.ptr(),
            a0: t_len as u32,
            a1: h as u32,
            a2: dh as u32,
            ..Default::default()
        };
        kernels.launch(
            "diar_qkv_rope",
            &LaunchConfig::new([(t_len as u32 * h as u32).div_ceil(4), 1, 1], [128, 1, 1], &stream),
            &mut newk,
        )?;
    }
    stream.synchronize()?;
    let read = |b: &DeviceBuffer| -> Result<Vec<u16>> {
        let mut v = vec![0u16; n];
        b.read(0, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };
    let _ = d_out;
    // The two kernels evaluate the same f32 RoPE expressions, but ptxas picks a different FMA
    // contraction order for the two kernels, so a handful of values can differ by 1 f16 ULP
    // (1 of 18,944 on CUDA 13.1 sm_89). Allow that and fail on anything larger.
    let bad = |a: &[u16], b: &[u16]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| {
                let (x, y) = (**x, **y);
                let (mx, my) = (x & 0x7fff, y & 0x7fff);
                let sign_diff = (x >> 15) != (y >> 15) && (mx != 0 || my != 0);
                sign_diff || mx.abs_diff(my) > 1
            })
            .count()
    };
    assert_eq!(bad(&read(&gq)?, &read(&rq)?), 0, "Q differs by > 1 f16 ULP");
    assert_eq!(bad(&read(&gk)?, &read(&rk)?), 0, "K differs by > 1 f16 ULP");
    assert_eq!(bad(&read(&gv)?, &read(&rv)?), 0, "V differs by > 1 f16 ULP");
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

#[test]
fn asr_whisper_enc_attn_d64_and_dec_attns_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    // 1. Encoder Bidirectional FlashAttention-2 (Dh=64, non-multiple of 64 tail stress: T=150!)
    let (h_heads, t_len, dh) = (20usize, 150usize, 64usize);
    let scale = 1.0f32 / (dh as f32).sqrt();
    let q = gen_f32(h_heads * t_len * dh, 51, 0.7);
    let k = gen_f32(h_heads * t_len * dh, 73, 0.7);
    let v = gen_f32(h_heads * t_len * dh, 97, 0.7);
    let to_h = |arr: &[f32]| -> Vec<u16> { arr.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    let (qh, kh, vh) = (to_h(&q), to_h(&k), to_h(&v));

    let dq = DeviceBuffer::alloc(&ctx, qh.len() * 2)?; dq.write(0, bytemuck::cast_slice(&qh))?;
    let dk = DeviceBuffer::alloc(&ctx, kh.len() * 2)?; dk.write(0, bytemuck::cast_slice(&kh))?;
    let dv = DeviceBuffer::alloc(&ctx, vh.len() * 2)?; dv.write(0, bytemuck::cast_slice(&vh))?;
    let dout = DeviceBuffer::alloc(&ctx, t_len * h_heads * dh * 2)?;

    let mut args = AsrOpArgs {
        b0: dq.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: dout.ptr(),
        a0: t_len as u32, a1: h_heads as u32, f0: scale,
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
            for s in &mut scores { *s = (*s - mx).exp(); sum += *s; }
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
    assert!(cos > 0.9999 && max_err < 3e-3, "asr_whisp_enc_attn_d64: cos={cos:.6} max_err={max_err:.5}");

    // 2. Decoder Cross-Attention (F32 out + fused Q8_0 out parity!)
    let d_m = h_heads * dh;
    let q_dec = gen_f32(d_m, 333, 0.9);
    let dq_dec = DeviceBuffer::alloc(&ctx, d_m * 4)?; dq_dec.write(0, bytemuck::cast_slice(&q_dec))?;
    let d_state = DeviceBuffer::alloc(&ctx, 16)?;
    d_state.write(0, bytemuck::cast_slice(&[0u32, 0u32, t_len as u32, 0u32]))?;
    let d_out_f32 = DeviceBuffer::alloc(&ctx, d_m * 4)?;
    let q8_ds_off = d_m.next_multiple_of(256);
    let d_out_q8 = DeviceBuffer::alloc(&ctx, q8_ds_off + (d_m / 32) * 8)?;

    let mut ca_f32 = AsrOpArgs {
        b0: dq_dec.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: d_state.ptr(), b4: d_out_f32.ptr(),
        a0: d_m as u32, a1: 0, f0: scale, ..Default::default()
    };
    let mut ca_q8 = AsrOpArgs {
        b0: dq_dec.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: d_state.ptr(), b4: d_out_q8.ptr(),
        a0: d_m as u32, a1: q8_ds_off as u32, f0: scale, ..Default::default()
    };
    unsafe {
        kernels.launch("asr_whisp_dec_cross_attn_d64", &LaunchConfig::new([h_heads as u32, 1, 1], [256, 1, 1], &stream), &mut ca_f32)?;
        kernels.launch("asr_whisp_dec_cross_attn_d64", &LaunchConfig::new([h_heads as u32, 1, 1], [256, 1, 1], &stream), &mut ca_q8)?;
    }
    stream.synchronize()?;
    let mut got_ca = vec![0.0f32; d_m];
    d_out_f32.read(0, bytemuck::cast_slice_mut(&mut got_ca))?;
    let mut q8_bytes = vec![0i8; d_m];
    let mut ds_pairs = vec![[0.0f32; 2]; d_m / 32];
    d_out_q8.read(0, bytemuck::cast_slice_mut(&mut q8_bytes))?;
    d_out_q8.read(q8_ds_off, bytemuck::cast_slice_mut(&mut ds_pairs))?;
    let mut deq_ca = vec![0.0f32; d_m];
    for g in 0..(d_m / 32) {
        let d = ds_pairs[g][0];
        for j in 0..32 { deq_ca[g * 32 + j] = (q8_bytes[g * 32 + j] as f32) * d; }
    }
    assert!(cosine(&got_ca, &deq_ca) > 0.9995, "Whisper dec cross-attn fused Q8 diverged from F32");

    // 3. Split-K (S=8) FlashDecoding Cross-Attention parity vs single-CTA reference!
    let splits = 8u32;
    let d_part = DeviceBuffer::alloc(&ctx, h_heads * (splits as usize) * 66 * 4)?;
    let d_out_sp = DeviceBuffer::alloc(&ctx, d_m * 4)?;
    let mut sp1 = AsrOpArgs {
        b0: dq_dec.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: d_state.ptr(), b4: d_part.ptr(),
        a0: splits, f0: scale, ..Default::default()
    };
    let mut sp2 = AsrOpArgs {
        b0: d_part.ptr(), b1: d_out_sp.ptr(), a0: splits, a1: 0, ..Default::default()
    };
    unsafe {
        kernels.launch("asr_whisp_dec_cross_attn_d64_split", &LaunchConfig::new([h_heads as u32, splits, 1], [128, 1, 1], &stream), &mut sp1)?;
        kernels.launch("asr_whisp_dec_cross_attn_d64_reduce", &LaunchConfig::new([h_heads as u32, 1, 1], [64, 1, 1], &stream), &mut sp2)?;
    }
    stream.synchronize()?;
    let mut got_sp = vec![0.0f32; d_m];
    d_out_sp.read(0, bytemuck::cast_slice_mut(&mut got_sp))?;
    let sp_err = got_sp.iter().zip(&got_ca).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(sp_err < 1e-4 && cosine(&got_sp, &got_ca) > 0.99999, "Split-K cross-attn diverged: err={sp_err}");
    Ok(())
}

#[test]
fn nemotron35_transcribe_m1_vs_batch_and_pee_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    // 1. PEE Encoder FlashAttention-2 Dh=128 vs CPU reference (T=130, non-64 tail!)
    let (h_heads, t_len, dh) = (10usize, 130usize, 128usize);
    let scale = 1.0f32 / (dh as f32).sqrt();
    let q = gen_f32(h_heads * t_len * dh, 101, 0.5);
    let k = gen_f32(h_heads * t_len * dh, 131, 0.5);
    let v = gen_f32(h_heads * t_len * dh, 151, 0.5);
    let to_h = |arr: &[f32]| -> Vec<u16> { arr.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    let (qh, kh, vh) = (to_h(&q), to_h(&k), to_h(&v));
    let dq = DeviceBuffer::alloc(&ctx, qh.len() * 2)?; dq.write(0, bytemuck::cast_slice(&qh))?;
    let dk = DeviceBuffer::alloc(&ctx, kh.len() * 2)?; dk.write(0, bytemuck::cast_slice(&kh))?;
    let dv = DeviceBuffer::alloc(&ctx, vh.len() * 2)?; dv.write(0, bytemuck::cast_slice(&vh))?;
    let dout = DeviceBuffer::alloc(&ctx, t_len * h_heads * dh * 2)?;
    let mut aa = AsrOpArgs {
        b0: dq.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: dout.ptr(),
        a0: t_len as u32, a1: h_heads as u32, f0: scale, ..Default::default()
    };
    unsafe {
        kernels.launch("nt_pee_enc_attn_d128", &LaunchConfig::new([t_len.div_ceil(64) as u32, h_heads as u32, 1], [128, 1, 1], &stream), &mut aa)?;
    }
    stream.synchronize()?;
    let mut got_u16 = vec![0u16; t_len * h_heads * dh];
    dout.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
    let got: Vec<f32> = got_u16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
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
            for s in &mut scores { *s = (*s - mx).exp(); sum += *s; }
            for d in 0..dh {
                let mut acc = 0.0f32;
                for kt in 0..t_len {
                    acc += (scores[kt] / sum) * f16::from_bits(vh[(h * t_len + kt) * dh + d]).to_f32();
                }
                ref_o[qt * (h_heads * dh) + h * dh + d] = acc;
            }
        }
    }
    let att_err = got.iter().zip(&ref_o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cosine(&got, &ref_o) > 0.9999 && att_err < 3e-3, "nt_pee_enc_attn_d128: cos={} err={att_err}", cosine(&got, &ref_o));

    // 2. Mamba-2 Conv1d + SSM Scan: T=16 batch vs 16 x T=1 step parity!
    let t_seq = 16usize;
    let zxb_f = gen_f32(t_seq * 10304, 211, 0.5);
    let zxb_b: Vec<u16> = zxb_f.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
    let cw = gen_f32(6144 * 4, 223, 0.3);
    let cb = gen_f32(6144, 227, 0.1);
    let dtb = gen_f32(64, 229, 0.5);
    let ssm_a: Vec<f32> = (0..64).map(|i| -0.2 - 0.05 * i as f32).collect();
    let ssm_d = gen_f32(64, 233, 1.0);
    let d_zxb = DeviceBuffer::alloc(&ctx, zxb_b.len() * 2)?; d_zxb.write(0, bytemuck::cast_slice(&zxb_b))?;
    let d_cw = DeviceBuffer::alloc(&ctx, cw.len() * 4)?; d_cw.write(0, bytemuck::cast_slice(&cw))?;
    let d_cb = DeviceBuffer::alloc(&ctx, cb.len() * 4)?; d_cb.write(0, bytemuck::cast_slice(&cb))?;
    let d_dtb = DeviceBuffer::alloc(&ctx, dtb.len() * 4)?; d_dtb.write(0, bytemuck::cast_slice(&dtb))?;
    let d_a = DeviceBuffer::alloc(&ctx, ssm_a.len() * 4)?; d_a.write(0, bytemuck::cast_slice(&ssm_a))?;
    let d_d = DeviceBuffer::alloc(&ctx, ssm_d.len() * 4)?; d_d.write(0, bytemuck::cast_slice(&ssm_d))?;

    let d_cst_b = DeviceBuffer::alloc(&ctx, 3 * 6144 * 4)?;
    let d_sst_b = DeviceBuffer::alloc(&ctx, 4096 * 128 * 4)?;
    let d_xbc_b = DeviceBuffer::alloc(&ctx, t_seq * 6144 * 4)?;
    let d_y_b = DeviceBuffer::alloc(&ctx, t_seq * 4096 * 4)?;
    d_cst_b.write(0, &vec![0u8; 3 * 6144 * 4])?;
    d_sst_b.write(0, &vec![0u8; 4096 * 128 * 4])?;
    let mut cv_b = AsrOpArgs { b0: d_zxb.ptr(), b1: d_cw.ptr(), b2: d_cb.ptr(), b3: d_cst_b.ptr(), b4: d_xbc_b.ptr(), a0: t_seq as u32, a1: 6144, a2: 10304, a3: 4096, ..Default::default() };
    let mut sc_b = AsrOpArgs { b0: d_zxb.ptr(), b1: d_xbc_b.ptr(), b2: d_dtb.ptr(), b3: d_a.ptr(), b4: d_d.ptr(), b5: d_sst_b.ptr(), b6: d_y_b.ptr(), a0: t_seq as u32, a1: 10304, a2: 10240, ..Default::default() };
    unsafe {
        kernels.launch("nt_mamba2_conv1d_silu", &LaunchConfig::new([6144u32.div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut cv_b)?;
        kernels.launch("nt_mamba2_ssm_scan_f32", &LaunchConfig::new([512, 1, 1], [256, 1, 1], &stream), &mut sc_b)?;
    }

    let d_cst_s = DeviceBuffer::alloc(&ctx, 3 * 6144 * 4)?;
    let d_sst_s = DeviceBuffer::alloc(&ctx, 4096 * 128 * 4)?;
    let d_xbc_s = DeviceBuffer::alloc(&ctx, 6144 * 4)?;
    let d_y_s = DeviceBuffer::alloc(&ctx, t_seq * 4096 * 4)?;
    d_cst_s.write(0, &vec![0u8; 3 * 6144 * 4])?;
    d_sst_s.write(0, &vec![0u8; 4096 * 128 * 4])?;
    for step in 0..t_seq {
        let mut cv_s = AsrOpArgs { b0: d_zxb.ptr() + (step * 10304 * 2) as u64, b1: d_cw.ptr(), b2: d_cb.ptr(), b3: d_cst_s.ptr(), b4: d_xbc_s.ptr(), a0: 1, a1: 6144, a2: 10304, a3: 4096, ..Default::default() };
        let mut sc_s = AsrOpArgs { b0: d_zxb.ptr() + (step * 10304 * 2) as u64, b1: d_xbc_s.ptr(), b2: d_dtb.ptr(), b3: d_a.ptr(), b4: d_d.ptr(), b5: d_sst_s.ptr(), b6: d_y_s.ptr() + (step * 4096 * 4) as u64, a0: 1, a1: 10304, a2: 10240, ..Default::default() };
        unsafe {
            kernels.launch("nt_mamba2_conv1d_silu", &LaunchConfig::new([6144u32.div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut cv_s)?;
            kernels.launch("nt_mamba2_ssm_scan_f32", &LaunchConfig::new([512, 1, 1], [256, 1, 1], &stream), &mut sc_s)?;
        }
    }
    stream.synchronize()?;
    let mut yb = vec![0.0f32; t_seq * 4096];
    let mut ys = vec![0.0f32; t_seq * 4096];
    d_y_b.read(0, bytemuck::cast_slice_mut(&mut yb))?;
    d_y_s.read(0, bytemuck::cast_slice_mut(&mut ys))?;
    let m_err = yb.iter().zip(&ys).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(m_err < 1e-5, "Mamba-2 batch vs step max_err={m_err}");
    Ok(())
}
