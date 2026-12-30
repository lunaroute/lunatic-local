//! Per-operator GPU parity tests and end-to-end toy checkpoint parity tests
//! for `NemoChonkMetal`, mirroring `crates/cuda/tests/nemochonk_kernels.rs`
//! and `crates/cuda/tests/nemochonk_parity.rs`.

use super::*;
use crate::nemochonk_config::{
    cpu_clamped_relu2, cpu_gdp_h3_step_and_gated_norm, cpu_layernorm_bf16,
    cpu_nemochonk_forward_logits, cpu_pack_dsa_indexer_key_row, cpu_pack_dsa_mqa_kv_row,
    cpu_rmsnorm_bf16, cpu_sigmoid_bias_topk, cpu_silu, cpu_wide_write_read_rmsnorm,
    e4m3_to_f32, f32_to_e4m3_rtne, mxfp4_e2m1_to_f32, quantize_bf16_qscale_to_mxfp8_cpu,
    round_bf16_f32, ue8m0_to_f32, write_toy_nemochonk_checkpoint,
};
use half::bf16;

fn maybe_gpu() -> Option<Gpu> {
    Gpu::new().ok()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn read_bf16_as_f32(gpu: &Gpu, buf: &Buf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 2];
    gpu.read_buf_at(buf, 0, &mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect())
}

fn read_f32(gpu: &Gpu, buf: &Buf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0.0f32; n];
    gpu.read_buf_at(buf, 0, bytemuck::cast_slice_mut(&mut raw))?;
    Ok(raw)
}

fn read_i32(gpu: &Gpu, buf: &Buf, n: usize) -> Result<Vec<i32>> {
    let mut raw = vec![0i32; n];
    gpu.read_buf_at(buf, 0, bytemuck::cast_slice_mut(&mut raw))?;
    Ok(raw)
}

fn alloc_nan_bf16(gpu: &Gpu, n: usize) -> Result<Buf> {
    let b = gpu.alloc(((n * 2).max(16) as u64 + 15) & !15)?;
    let nan = vec![0x7FC0u16; n];
    gpu.write_buf(&b, bytemuck::cast_slice(&nan))?;
    Ok(b)
}

fn alloc_nan_f32(gpu: &Gpu, n: usize) -> Result<Buf> {
    let b = gpu.alloc(((n * 4).max(16) as u64 + 15) & !15)?;
    let nan = vec![f32::NAN; n];
    gpu.write_buf(&b, bytemuck::cast_slice(&nan))?;
    Ok(b)
}

fn make_frame(gpu: &Gpu, f: NcFrame) -> Result<Buf> {
    let b = gpu.alloc(std::mem::size_of::<NcFrame>() as u64)?;
    gpu.write_buf(&b, bytes_of(&f))?;
    Ok(b)
}

fn upload(gpu: &Gpu, data: &[u8]) -> Result<Buf> {
    let b = gpu.alloc((data.len().max(16) as u64 + 15) & !15)?;
    if !data.is_empty() {
        gpu.write_buf(&b, data)?;
    }
    Ok(b)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn validate_metal_config_rejects_unsupported_profiles_and_allows_valid_flags() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let cfg = write_toy_nemochonk_checkpoint(tmp.path())?;
    validate_metal_config(&cfg)?;

    // Config-driven feature flags that the Metal path supports must remain accepted.
    let mut alt = cfg.clone();
    alt.moe_shortcut = false;
    alt.dsa_fp8_kv_cache = false;
    validate_metal_config(&alt)?;

    let mut bad = cfg.clone();
    bad.mtp_n_layers = 2;
    assert!(validate_metal_config(&bad).is_err(), "mtp_n_layers > 1 must be rejected");

    let mut bad = cfg.clone();
    bad.mtp_is_moe = false;
    assert!(validate_metal_config(&bad).is_err(), "dense MTP must be rejected");

    let mut bad = cfg.clone();
    bad.head_dim = 128;
    assert!(validate_metal_config(&bad).is_err(), "FP8 KV with head_dim != 256 must be rejected");

    let mut bad = cfg.clone();
    bad.moe_latent_rms_norm = false;
    assert!(validate_metal_config(&bad).is_err(), "disabled latent RMSNorm must be rejected");

    let mut bad = cfg.clone();
    bad.dsa_fp8_indexer = false;
    assert!(validate_metal_config(&bad).is_err(), "non-FP8 indexer must be rejected");
    Ok(())
}

#[test]
fn op_wide_residual_write_dual_read_rmsnorm_matches_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (m, dim, n_res) = (3usize, 128usize, 3usize);
    let max_forget = 0.1f32;
    let eps = 1e-5f32;

    let mut rng = 0x1234_5678u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let streams_f: Vec<f32> = (0..m * n_res * dim).map(|_| rnd()).collect();
    let upd_f: Vec<f32> = (0..m * dim).map(|_| rnd()).collect();
    let ext_f: Vec<f32> = (0..m * dim).map(|_| rnd()).collect();
    let wl: Vec<f32> = vec![-0.4, 0.2, 0.7];
    let rl: Vec<f32> = vec![0.1, -0.5, 0.9];
    let rd1: Vec<f32> = vec![0.3, -0.2, 0.8];
    let rd2: Vec<f32> = vec![-0.6, 0.5, 0.1];
    let nw1: Vec<f32> = (0..dim).map(|_| 0.8 + 0.4 * rnd()).collect();
    let nw2: Vec<f32> = (0..dim).map(|_| 0.8 + 0.4 * rnd()).collect();

    let mut cpu_streams1: Vec<bf16> = streams_f.iter().map(|&v| bf16::from_f32(v)).collect();
    let mut cpu_streams2 = cpu_streams1.clone();
    let cpu_upd: Vec<bf16> = upd_f.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_ext: Vec<bf16> = ext_f.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_wl: Vec<bf16> = wl.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_rl: Vec<bf16> = rl.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_rd1: Vec<bf16> = rd1.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_rd2: Vec<bf16> = rd2.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_nw1: Vec<bf16> = nw1.iter().map(|&v| bf16::from_f32(v)).collect();
    let cpu_nw2: Vec<bf16> = nw2.iter().map(|&v| bf16::from_f32(v)).collect();

    let cpu_o1 = cpu_wide_write_read_rmsnorm(
        &mut cpu_streams1,
        Some(&cpu_upd),
        Some(&cpu_ext),
        Some(&cpu_wl),
        Some(&cpu_rl),
        max_forget,
        &cpu_rd1,
        &cpu_nw1,
        eps,
        m,
        dim,
    );
    let cpu_o2 = cpu_wide_write_read_rmsnorm(
        &mut cpu_streams2,
        Some(&cpu_upd),
        Some(&cpu_ext),
        Some(&cpu_wl),
        Some(&cpu_rl),
        max_forget,
        &cpu_rd2,
        &cpu_nw2,
        eps,
        m,
        dim,
    );
    let cpu_streams = cpu_streams1;

    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_streams = upload(&gpu, &bf16_bytes(&streams_f))?;
    let d_upd = upload(&gpu, &bf16_bytes(&upd_f))?;
    let d_ext = upload(&gpu, &bf16_bytes(&ext_f))?;
    let d_wl = upload(&gpu, &bf16_bytes(&wl))?;
    let d_rl = upload(&gpu, &bf16_bytes(&rl))?;
    let d_rd1 = upload(&gpu, &bf16_bytes(&rd1))?;
    let d_nw1 = upload(&gpu, &bf16_bytes(&nw1))?;
    let d_o1 = alloc_nan_bf16(&gpu, m * dim)?;
    let d_rd2 = upload(&gpu, &bf16_bytes(&rd2))?;
    let d_nw2 = upload(&gpu, &bf16_bytes(&nw2))?;
    let d_o2 = alloc_nan_bf16(&gpu, m * dim)?;

    let pipe = compile_op(&gpu, 2, &[&frame, &d_streams, &d_upd, &d_ext, &d_wl, &d_rl, &d_rd1, &d_nw1, &d_o1, &d_rd2, &d_nw2, &d_o2], 32, 256)?;
    let pc = wide_pc(dim, n_res, 1 | 2 | 4 | 8, max_forget, eps);
    gpu.run_items(&[Item::Dispatch(&pipe, &pc, m as u32)], 1)?;

    let got_st = read_bf16_as_f32(&gpu, &d_streams, m * n_res * dim)?;
    let ref_st: Vec<f32> = cpu_streams.iter().map(|v| v.to_f32()).collect();
    assert!(max_abs_diff(&got_st, &ref_st) <= 1e-2, "streams diff");

    let got_o1 = read_bf16_as_f32(&gpu, &d_o1, m * dim)?;
    let ref_o1: Vec<f32> = cpu_o1.iter().map(|v| v.to_f32()).collect();
    assert!(max_abs_diff(&got_o1, &ref_o1) <= 2e-2, "o1 diff {}", max_abs_diff(&got_o1, &ref_o1));

    let got_o2 = read_bf16_as_f32(&gpu, &d_o2, m * dim)?;
    let ref_o2: Vec<f32> = cpu_o2.iter().map(|v| v.to_f32()).collect();
    assert!(max_abs_diff(&got_o2, &ref_o2) <= 2e-2, "o2 diff {}", max_abs_diff(&got_o2, &ref_o2));
    Ok(())
}

#[test]
fn op_clamped_relu2_and_layernorm_match_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let vals: Vec<f32> = (-128..128).map(|i| i as f32 * 0.5).collect();
    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: 1, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_in = upload(&gpu, &bf16_bytes(&vals))?;
    let d_out = alloc_nan_bf16(&gpu, vals.len())?;
    let pipe = compile_op(&gpu, 3, &[&frame, &d_in, &d_out], 16, 256)?;
    let pc: [u8; 16] = *bytemuck::bytes_of(&[vals.len() as i32, 16.0f32.to_bits() as i32, 0, 0]).first_chunk::<16>().unwrap();
    gpu.run_items(&[Item::Dispatch(&pipe, &pc, 1)], 1)?;
    let got = read_bf16_as_f32(&gpu, &d_out, vals.len())?;
    let want: Vec<f32> = vals.iter().map(|&v| cpu_clamped_relu2(bf16::from_f32(v).to_f32(), 16.0)).collect();
    assert!(max_abs_diff(&got, &want) <= 1e-1, "relu2 max diff {}", max_abs_diff(&got, &want));

    // LayerNorm
    let (rows, dim) = (3usize, 128usize);
    let ln_in: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.13).sin() * 2.0).collect();
    let ln_w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32 * 0.01)).collect();
    let ln_b: Vec<f32> = (0..dim).map(|i| -0.2 + (i as f32 * 0.005)).collect();
    let frame_ln = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: rows as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_lni = upload(&gpu, &bf16_bytes(&ln_in))?;
    let d_lnw = upload(&gpu, &bf16_bytes(&ln_w))?;
    let d_lnb = upload(&gpu, &bf16_bytes(&ln_b))?;
    let d_lno = alloc_nan_bf16(&gpu, rows * dim)?;
    let ln_pipe = compile_op(&gpu, 4, &[&frame_ln, &d_lni, &d_lnw, &d_lnb, &d_lno], 16, 256)?;
    let ln_pc: [u8; 16] = *bytemuck::bytes_of(&[dim as i32, 1e-6f32.to_bits() as i32, 0, 0]).first_chunk::<16>().unwrap();
    gpu.run_items(&[Item::Dispatch(&ln_pipe, &ln_pc, rows as u32)], 1)?;
    let got_ln = read_bf16_as_f32(&gpu, &d_lno, rows * dim)?;
    let mut want_ln = Vec::with_capacity(rows * dim);
    let bw: Vec<bf16> = ln_w.iter().map(|&v| bf16::from_f32(v)).collect();
    let bb: Vec<bf16> = ln_b.iter().map(|&v| bf16::from_f32(v)).collect();
    for r in 0..rows {
        let bx: Vec<bf16> = ln_in[r * dim..(r + 1) * dim].iter().map(|&v| bf16::from_f32(v)).collect();
        want_ln.extend(cpu_layernorm_bf16(&bx, &bw, &bb, 1e-6).into_iter().map(|v| v.to_f32()));
    }
    assert!(max_abs_diff(&got_ln, &want_ln) <= 2e-2, "layernorm diff {}", max_abs_diff(&got_ln, &want_ln));
    Ok(())
}

#[test]
fn op_mxfp8_and_bf16_gemm_mpp_and_simd_match_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (m, n, k) = (72usize, 80usize, 64usize);
    let mut rng = 0xCAFE_BABEu32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let x_f: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let w_f: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
    let pow2_scales = [0.03125f32, 0.0625f32, 0.125f32, 0.25f32];
    let qs_f: Vec<f32> = (0..n * (k / 32))
        .map(|i| pow2_scales[(i * 3 + i / (k / 32)) % pow2_scales.len()])
        .collect();
    let w_b = bf16_bytes(&w_f);
    let qs_b: Vec<u8> = bytemuck::cast_slice(&qs_f).to_vec();
    let (codes, scales) = quantize_bf16_qscale_to_mxfp8_cpu(&w_b, &qs_b, n, k)?;

    // CPU ref
    let mut want = vec![0.0f32; m * n];
    for t in 0..m {
        for r in 0..n {
            let mut acc = 0.0f32;
            for c in 0..k {
                let xv = round_bf16_f32(x_f[t * k + c]);
                let wv = e4m3_to_f32(codes[r * k + c]) * ue8m0_to_f32(scales[r * (k / 32) + c / 32]);
                acc += xv * wv;
            }
            want[t * n + r] = acc;
        }
    }

    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_x = upload(&gpu, &bf16_bytes(&x_f))?;
    let d_wc = upload(&gpu, &codes)?;
    let d_ws = upload(&gpu, &scales)?;
    let d_wb = upload(&gpu, &w_b)?;
    let d_ob = alloc_nan_bf16(&gpu, m * n)?;
    let pc: [u8; 16] = *bytemuck::bytes_of(&[n as i32, k as i32, 1i32, 0i32]).first_chunk::<16>().unwrap();

    for mpp in [0, 1] {
        let d_of = alloc_nan_f32(&gpu, m * n)?;
        let pipe = compile_op_mpp_strict(&gpu, 10, &[&frame, &d_x, &d_wc, &d_ws, &d_ob, &d_of], 16, 256, mpp)?;
        gpu.run_items(&[Item::Dispatch2(&pipe, &pc, ceil_div(n, 64), ceil_div(m, 64), true)], 1)?;
        let got = read_f32(&gpu, &d_of, m * n)?;
        let err = max_abs_diff(&got, &want);
        assert!(err <= 1e-3, "mxfp8 gemm mpp={mpp} err={err}");

        // BF16 GEMM
        let mut want_bf = vec![0.0f32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += round_bf16_f32(x_f[t * k + c]) * round_bf16_f32(w_f[r * k + c]);
                }
                want_bf[t * n + r] = acc;
            }
        }
        let d_of2 = alloc_nan_f32(&gpu, m * n)?;
        let pipe2 = compile_op_mpp_strict(&gpu, 12, &[&frame, &d_x, &d_wb, &d_ob, &d_of2], 16, 128, mpp)?;
        gpu.run_items(&[Item::Dispatch2(&pipe2, &pc, ceil_div(n, 32), ceil_div(m, 32), true)], 1)?;
        let got2 = read_f32(&gpu, &d_of2, m * n)?;
        let err2 = max_abs_diff(&got2, &want_bf);
        assert!(err2 <= 1e-3, "bf16 gemm mpp={mpp} err={err2}");
    }

    // Also test M=3 GEMV (OP 9 & OP 11)
    let m_gemv = 3usize;
    let frame3 = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m_gemv as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_of3 = alloc_nan_f32(&gpu, m_gemv * n)?;
    let p9 = compile_op(&gpu, 9, &[&frame3, &d_x, &d_wc, &d_ws, &d_ob, &d_of3], 16, 128)?;
    gpu.run_items(&[Item::Dispatch(&p9, &pc, ceil_div(n, 8))], 1)?;
    let got3 = read_f32(&gpu, &d_of3, m_gemv * n)?;
    assert!(max_abs_diff(&got3, &want[..m_gemv * n]) <= 1e-3, "mxfp8 gemv m=3 diff");

    let d_of4 = alloc_nan_f32(&gpu, m_gemv * n)?;
    let p11 = compile_op(&gpu, 11, &[&frame3, &d_x, &d_wb, &d_ob, &d_of4], 16, 128)?;
    gpu.run_items(&[Item::Dispatch(&p11, &pc, ceil_div(n, 8))], 1)?;
    let got4 = read_f32(&gpu, &d_of4, m_gemv * n)?;
    let mut want4 = vec![0.0f32; m_gemv * n];
    for t in 0..m_gemv {
        for r in 0..n {
            let mut acc = 0.0f32;
            for c in 0..k { acc += round_bf16_f32(x_f[t * k + c]) * round_bf16_f32(w_f[r * k + c]); }
            want4[t * n + r] = acc;
        }
    }
    assert!(max_abs_diff(&got4, &want4) <= 1e-3, "bf16 gemv m=3 diff");
    Ok(())
}

#[test]
fn op_gdp_conv1d_and_h3_recur_match_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (h, m) = (2usize, 4usize);
    let (k_dim, v_dim, u) = (128usize, 64usize, 3usize);
    let q_tot = h * k_dim;
    let k_tot = h * u * k_dim;
    let v_tot = h * u * v_dim;
    let conv_dim = q_tot + k_tot + v_tot;
    let o_dim = h * v_dim;
    let proj_stride = conv_dim + o_dim + h + h * u;

    let mut rng = 0x55AA_1234u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 0.6 - 0.3
    };
    let proj_all: Vec<f32> = (0..m * proj_stride).map(|_| rnd()).collect();
    let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| rnd()).collect();
    let a_log: Vec<f32> = (0..h).map(|i| -0.5 + 0.1 * i as f32).collect();
    let dt_bias: Vec<f32> = (0..h).map(|_| rnd()).collect();
    let o_norm_w: Vec<f32> = (0..o_dim).map(|_| 0.9 + 0.2 * rnd()).collect();

    // CPU reference
    let mut cpu_conv_st = vec![0.0f32; conv_dim * 3];
    let mut cpu_qkv = vec![bf16::from_f32(0.0); m * conv_dim];
    for t in 0..m {
        for c in 0..conv_dim {
            let x = round_bf16_f32(proj_all[t * proj_stride + c]);
            let acc = cpu_conv_st[c * 3] * round_bf16_f32(conv_w[c * 4])
                + cpu_conv_st[c * 3 + 1] * round_bf16_f32(conv_w[c * 4 + 1])
                + cpu_conv_st[c * 3 + 2] * round_bf16_f32(conv_w[c * 4 + 2])
                + x * round_bf16_f32(conv_w[c * 4 + 3]);
            cpu_qkv[t * conv_dim + c] = bf16::from_f32(cpu_silu(acc));
            cpu_conv_st[c * 3] = cpu_conv_st[c * 3 + 1];
            cpu_conv_st[c * 3 + 1] = cpu_conv_st[c * 3 + 2];
            cpu_conv_st[c * 3 + 2] = x;
        }
    }
    let mut cpu_state = vec![0.0f32; h * v_dim * k_dim];
    let mut want_o = Vec::with_capacity(m * o_dim);
    let a_f: Vec<f32> = a_log.iter().map(|&v| round_bf16_f32(v)).collect();
    let dt_f: Vec<f32> = dt_bias.iter().map(|&v| round_bf16_f32(v)).collect();
    let on_f: Vec<f32> = o_norm_w.iter().map(|&v| round_bf16_f32(v)).collect();
    for t in 0..m {
        let qkvt: Vec<f32> = cpu_qkv[t * conv_dim..(t + 1) * conv_dim].iter().map(|v| v.to_f32()).collect();
        let gate_f: Vec<f32> = proj_all[t * proj_stride + conv_dim..t * proj_stride + conv_dim + o_dim]
            .iter().map(|&v| round_bf16_f32(v)).collect();
        let dec_f: Vec<f32> = proj_all[t * proj_stride + conv_dim + o_dim..t * proj_stride + conv_dim + o_dim + h]
            .iter().map(|&v| round_bf16_f32(v)).collect();
        let beta_f: Vec<f32> = proj_all[t * proj_stride + conv_dim + o_dim + h..t * proj_stride + proj_stride]
            .iter().map(|&v| round_bf16_f32(v)).collect();
        let out_t = cpu_gdp_h3_step_and_gated_norm(
            &mut cpu_state,
            &qkvt[..q_tot],
            &qkvt[q_tot..q_tot + k_tot],
            &qkvt[q_tot + k_tot..],
            &dec_f,
            &beta_f,
            &a_f,
            &dt_f,
            &gate_f,
            &on_f,
            1e-5,
            h,
            u,
            k_dim,
            v_dim,
        );
        want_o.extend(out_t);
    }

    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m as i32, tok_slot: 0, save_ckpts: 1, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_proj = upload(&gpu, &bf16_bytes(&proj_all))?;
    let d_cw = upload(&gpu, &bf16_bytes(&conv_w))?;
    let d_cs = alloc_zeroed(&gpu, (conv_dim * 3 * 2) as u64)?;
    let d_cck = alloc_zeroed(&gpu, ((m - 1) * conv_dim * 3 * 2) as u64)?;
    let d_qkv = alloc_nan_bf16(&gpu, m * conv_dim)?;
    let d_al = upload(&gpu, &bf16_bytes(&a_log))?;
    let d_dt = upload(&gpu, &bf16_bytes(&dt_bias))?;
    let d_on = upload(&gpu, &bf16_bytes(&o_norm_w))?;
    let d_pqk = alloc_nan_f32(&gpu, m * h * 4 * k_dim)?;
    let d_pgb = alloc_nan_f32(&gpu, m * h * 4)?;
    let d_st = alloc_zeroed(&gpu, (h * 8 * 32 * 32 * 4) as u64)?;
    let d_sck = alloc_zeroed(&gpu, ((m - 1) * h * 8 * 32 * 32 * 4) as u64)?;
    let d_oraw = alloc_nan_f32(&gpu, m * o_dim)?;
    let d_out = alloc_nan_bf16(&gpu, m * o_dim)?;

    let p_conv = compile_op(&gpu, 13, &[&frame, &d_proj, &d_cw, &d_cs, &d_qkv, &d_cck], 16, 256)?;
    let p_prep = compile_op(&gpu, 14, &[&frame, &d_qkv, &d_proj, &d_al, &d_dt, &d_pqk, &d_pgb], 16, 128)?;
    let p_rec = compile_op(&gpu, 15, &[&frame, &d_qkv, &d_proj, &d_pqk, &d_pgb, &d_st, &d_oraw, &d_sck], 16, 32)?;
    let p_gn = compile_op(&gpu, 16, &[&frame, &d_oraw, &d_on, &d_out], 16, 256)?;
    let pc_conv: [u8; 16] = *bytemuck::bytes_of(&[conv_dim as i32, proj_stride as i32, 0, 0]).first_chunk::<16>().unwrap();
    let pc_hr: [u8; 16] = *bytemuck::bytes_of(&[h as i32, proj_stride as i32, 0, 0]).first_chunk::<16>().unwrap();
    let pc_gn: [u8; 16] = *bytemuck::bytes_of(&[h as i32, 1e-5f32.to_bits() as i32, 0, 0]).first_chunk::<16>().unwrap();

    gpu.run_items(&[
        Item::Dispatch(&p_conv, &pc_conv, ceil_div(conv_dim, 256)),
        Item::Dispatch2(&p_prep, &pc_hr, h as u32, m as u32, true),
        Item::Dispatch2(&p_rec, &pc_hr, h as u32, 8, true),
        Item::Dispatch(&p_gn, &pc_gn, m as u32),
    ], 1)?;

    let got = read_bf16_as_f32(&gpu, &d_out, m * o_dim)?;
    let err = max_abs_diff(&got, &want_o);
    assert!(err <= 2e-2, "gdp out err={err}");
    Ok(())
}

#[test]
fn op_dsa_fp8_indexer_topk_and_sparse_mqa_match_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (seq, topk, n_heads, hd, dsa_h, dsa_hd) = (320usize, 64usize, 16usize, 256usize, 4usize, 128usize);
    let qkv_stride = (n_heads + 2) * hd;

    let mut rng = 0x7711_9922u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let kv_f: Vec<f32> = (0..seq * 2 * hd).map(|_| rnd() * 0.5).collect();
    let mut kv_packed = vec![0u8; seq * (2 * hd + 16)];
    let mut idx_packed = vec![0u8; seq * (dsa_hd + 4)];
    for s in 0..seq {
        let k_row = &kv_f[s * 2 * hd..s * 2 * hd + hd];
        let v_row = &kv_f[s * 2 * hd + hd..(s + 1) * 2 * hd];
        let packed = cpu_pack_dsa_mqa_kv_row(k_row, v_row);
        kv_packed[s * (2 * hd + 16)..(s + 1) * (2 * hd + 16)].copy_from_slice(&packed);
        let ik: Vec<f32> = (0..dsa_hd).map(|_| rnd() * 0.5).collect();
        let ip = cpu_pack_dsa_indexer_key_row(&ik);
        idx_packed[s * (dsa_hd + 4)..(s + 1) * (dsa_hd + 4)].copy_from_slice(&ip);
    }

    let iq_raw: Vec<u8> = (0..dsa_h * dsa_hd).map(|_| f32_to_e4m3_rtne(rnd())).collect();
    let iw_s: Vec<f32> = (0..dsa_h).map(|_| 0.1 + rnd().abs()).collect();
    let qkv_cur: Vec<f32> = (0..qkv_stride).map(|_| rnd() * 0.5).collect();

    // CPU scores + topk
    let mut scores_cpu = vec![0u16; seq];
    for s in 0..seq {
        let row = &idx_packed[s * (dsa_hd + 4)..(s + 1) * (dsa_hd + 4)];
        let ks = f32::from_le_bytes(row[dsa_hd..dsa_hd + 4].try_into().unwrap());
        let mut tot = 0.0f32;
        for h in 0..dsa_h {
            let mut dot = 0.0f32;
            for d in 0..dsa_hd {
                dot += e4m3_to_f32(iq_raw[h * dsa_hd + d]) * e4m3_to_f32(row[d]);
            }
            tot += iw_s[h] * dot.max(0.0);
        }
        let b = bf16::from_f32(ks * tot).to_bits();
        scores_cpu[s] = if (b & 0x8000) != 0 { !b } else { b | 0x8000 };
    }
    let mut order: Vec<usize> = (0..seq).collect();
    order.sort_by(|&a, &b| scores_cpu[b].cmp(&scores_cpu[a]).then(a.cmp(&b)));
    let want_topk: Vec<i32> = order[..topk].iter().map(|&i| i as i32).collect();

    let frame = make_frame(&gpu, NcFrame { base_pos: (seq - 1) as i32, num_tokens: 1, tok_slot: 0, save_ckpts: 0, topk: topk as i32, max_seq_kv: seq as i32, num_splits: 4, pad0: 0 })?;
    let d_kv = upload(&gpu, &kv_packed)?;
    let d_idx = upload(&gpu, &idx_packed)?;
    let d_iq = upload(&gpu, &iq_raw)?;
    let d_iw = upload(&gpu, bytemuck::cast_slice(&iw_s))?;
    let d_sc = alloc_zeroed(&gpu, (seq * 2) as u64)?;
    let d_tk = alloc_zeroed(&gpu, (topk * 4) as u64)?;
    let d_qkv = upload(&gpu, &bf16_bytes(&qkv_cur))?;
    let d_out = alloc_nan_bf16(&gpu, n_heads * hd)?;
    let d_sacc = alloc_zeroed(&gpu, (n_heads * 4 * hd * 4) as u64)?;
    let d_slse = alloc_zeroed(&gpu, (n_heads * 4 * 2 * 4) as u64)?;

    let p_sc = compile_op(&gpu, 18, &[&frame, &d_iq, &d_iw, &d_idx, &d_sc], 16, 128)?;
    let p_tk = compile_op(&gpu, 19, &[&frame, &d_sc, &d_tk], 16, 256)?;
    let p_mqa = compile_op(&gpu, 20, &[&frame, &d_qkv, &d_kv, &d_tk, &d_out, &d_sacc, &d_slse], 16, 128)?;
    let p_mrg = compile_op(&gpu, 21, &[&frame, &d_sacc, &d_slse, &d_out], 16, 128)?;

    let pc_sc: [u8; 16] = *bytemuck::bytes_of(&[dsa_h as i32, dsa_hd as i32, 0, 0]).first_chunk::<16>().unwrap();
    let pc_tk: [u8; 16] = [0u8; 16];
    let pc_mqa: [u8; 16] = *bytemuck::bytes_of(&[n_heads as i32, hd as i32, 1, 0]).first_chunk::<16>().unwrap();
    let pc_mrg: [u8; 16] = *bytemuck::bytes_of(&[n_heads as i32, hd as i32, 0, 0]).first_chunk::<16>().unwrap();

    gpu.run_items(&[
        Item::Dispatch2(&p_sc, &pc_sc, ceil_div(seq, 128), 1, true),
        Item::Dispatch(&p_tk, &pc_tk, 1),
        Item::Dispatch3(&p_mqa, &pc_mqa, 1, 1, 4, true),
        Item::Dispatch2(&p_mrg, &pc_mrg, n_heads as u32, 1, true),
    ], 1)?;

    let got_tk = read_i32(&gpu, &d_tk, topk)?;
    // OP 19 emits all (score > thresh) in ascending index order, then (score == thresh) in ascending index order.
    let thresh = scores_cpu[want_topk[topk - 1] as usize];
    let mut want_gt: Vec<i32> = (0..seq)
        .filter(|&i| scores_cpu[i] > thresh)
        .map(|i| i as i32)
        .collect();
    let mut want_eq: Vec<i32> = (0..seq)
        .filter(|&i| scores_cpu[i] == thresh)
        .map(|i| i as i32)
        .take(topk - want_gt.len())
        .collect();
    want_gt.append(&mut want_eq);
    assert_eq!(got_tk, want_gt, "DSA topk set/order/tie-break mismatch");

    // Verify sparse MQA against CPU reference
    let mut want_mqa = vec![0.0f32; n_heads * hd];
    let scale = 1.0f32 / (hd as f32).sqrt();
    for h in 0..n_heads {
        let mut att = vec![0.0f32; topk];
        let mut mx = f32::NEG_INFINITY;
        for (j, &s_i) in want_topk.iter().enumerate() {
            let row = &kv_packed[s_i as usize * (2 * hd + 16)..(s_i as usize + 1) * (2 * hd + 16)];
            let sk0 = f32::from_le_bytes(row[2 * hd..2 * hd + 4].try_into().unwrap());
            let sk1 = f32::from_le_bytes(row[2 * hd + 4..2 * hd + 8].try_into().unwrap());
            let mut dot = 0.0f32;
            for d in 0..hd {
                let sk = if d < hd / 2 { sk0 } else { sk1 };
                dot += round_bf16_f32(qkv_cur[h * hd + d]) * scale * e4m3_to_f32(row[d]) * sk;
            }
            att[j] = dot;
            if dot > mx { mx = dot; }
        }
        let mut sum = 0.0f32;
        for a in &mut att { *a = (*a - mx).exp(); sum += *a; }
        for d in 0..hd {
            let mut acc = 0.0f32;
            for (j, &s_i) in want_topk.iter().enumerate() {
                let row = &kv_packed[s_i as usize * (2 * hd + 16)..(s_i as usize + 1) * (2 * hd + 16)];
                let sv = f32::from_le_bytes(row[2 * hd + (if d < hd / 2 { 8 } else { 12 })..2 * hd + (if d < hd / 2 { 12 } else { 16 })].try_into().unwrap());
                acc += (att[j] / sum) * e4m3_to_f32(row[hd + d]) * sv;
            }
            want_mqa[h * hd + d] = acc;
        }
    }
    let got_mqa = read_bf16_as_f32(&gpu, &d_out, n_heads * hd)?;
    let err = max_abs_diff(&got_mqa, &want_mqa);
    assert!(err <= 2e-2, "sparse MQA err={err}");
    Ok(())
}

#[test]
fn op_dsa_tiled_indexer_m32_matches_op18_and_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (seq, m, base_pos, topk, dsa_h, dsa_hd) = (320usize, 32usize, 288usize, 64usize, 4usize, 128usize);
    let mut rng = 0x1357_2468u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let mut idx_packed = vec![0u8; seq * (dsa_hd + 4)];
    for s in 0..seq {
        let ik: Vec<f32> = (0..dsa_hd).map(|_| rnd() * 0.5).collect();
        let ip = cpu_pack_dsa_indexer_key_row(&ik);
        idx_packed[s * (dsa_hd + 4)..(s + 1) * (dsa_hd + 4)].copy_from_slice(&ip);
    }
    let iq_raw: Vec<u8> = (0..m * dsa_h * dsa_hd).map(|_| f32_to_e4m3_rtne(rnd())).collect();
    // Signed head weights exercise cancellation across heads (regression for M2).
    let iw_s: Vec<f32> = (0..m * dsa_h).map(|_| rnd() * 0.5).collect();

    let frame = make_frame(&gpu, NcFrame {
        base_pos: base_pos as i32,
        num_tokens: m as i32,
        tok_slot: 0,
        save_ckpts: 0,
        topk: topk as i32,
        max_seq_kv: seq as i32,
        num_splits: 1,
        pad0: 0,
    })?;
    let d_idx = upload(&gpu, &idx_packed)?;
    let d_iq = upload(&gpu, &iq_raw)?;
    let d_iw = upload(&gpu, bytemuck::cast_slice(&iw_s))?;
    let d_sc18 = alloc_zeroed(&gpu, (m * seq * 2) as u64)?;
    let d_sc30 = alloc_zeroed(&gpu, (m * seq * 2) as u64)?;

    let p18 = compile_op(&gpu, 18, &[&frame, &d_iq, &d_iw, &d_idx, &d_sc18], 16, 128)?;
    let p30 = compile_op(&gpu, 30, &[&frame, &d_iq, &d_iw, &d_idx, &d_sc30], 16, 128)?;
    let pc: [u8; 16] = *bytemuck::bytes_of(&[dsa_h as i32, dsa_hd as i32, 0, 0]).first_chunk::<16>().unwrap();

    gpu.run_items(&[
        Item::Dispatch2(&p18, &pc, ceil_div(seq, 128), m as u32, true),
        Item::Dispatch2(&p30, &pc, ceil_div(seq, 32), ceil_div(m, 32), true),
    ], 1)?;

    let mut sc18_b = vec![0u8; m * seq * 2];
    let mut sc30_b = vec![0u8; m * seq * 2];
    gpu.read_buf_at(&d_sc18, 0, &mut sc18_b)?;
    gpu.read_buf_at(&d_sc30, 0, &mut sc30_b)?;
    let sc18: &[u16] = bytemuck::cast_slice(&sc18_b);
    let sc30: &[u16] = bytemuck::cast_slice(&sc30_b);
    for q in 0..m {
        let mc = base_pos + q;
        for s in 0..seq {
            let a = sc18[q * seq + s];
            let b = sc30[q * seq + s];
            if s > mc {
                assert_eq!(b, 0x007Fu16, "OP 30 non-causal sentinel mismatch at q={q} s={s}");
            } else {
                let diff = a.abs_diff(b);
                assert!(diff <= 2, "OP 30 vs OP 18 mismatch at q={q} s={s}: op18={a:#x} op30={b:#x} diff={diff}");
            }
        }
    }
    // Verify nonzero strip offset (m_offset=8, m_strip=20 -> partial tail tile).
    let d_sc18s = alloc_zeroed(&gpu, (20 * seq * 2) as u64)?;
    let d_sc30s = alloc_zeroed(&gpu, (20 * seq * 2) as u64)?;
    let p18s = compile_op(&gpu, 18, &[&frame, &d_iq, &d_iw, &d_idx, &d_sc18s], 16, 128)?;
    let p30s = compile_op(&gpu, 30, &[&frame, &d_iq, &d_iw, &d_idx, &d_sc30s], 16, 128)?;
    let pcs: [u8; 16] = *bytemuck::bytes_of(&[dsa_h as i32, dsa_hd as i32, 8, 20]).first_chunk::<16>().unwrap();
    gpu.run_items(&[
        Item::Dispatch2(&p18s, &pcs, ceil_div(seq, 128), 20, true),
        Item::Dispatch2(&p30s, &pcs, ceil_div(seq, 32), 1, true),
    ], 1)?;
    let mut a_b = vec![0u8; 20 * seq * 2];
    let mut b_b = vec![0u8; 20 * seq * 2];
    gpu.read_buf_at(&d_sc18s, 0, &mut a_b)?;
    gpu.read_buf_at(&d_sc30s, 0, &mut b_b)?;
    let a_s: &[u16] = bytemuck::cast_slice(&a_b);
    let b_s: &[u16] = bytemuck::cast_slice(&b_b);
    for q in 0..20 {
        for s in 0..seq {
            if s > base_pos + 8 + q {
                assert_eq!(b_s[q * seq + s], 0x007Fu16);
            } else {
                assert!(a_s[q * seq + s].abs_diff(b_s[q * seq + s]) <= 2);
            }
        }
    }
    // Verify downstream OP 19 top-k matches on the partial-strip scores too (M2).
    // OP 19 writes rows [m_offset .. m_offset + m_strip) into topk_out.
    let d_tk18 = alloc_zeroed(&gpu, (m * topk * 4) as u64)?;
    let d_tk30 = alloc_zeroed(&gpu, (m * topk * 4) as u64)?;
    let p_tk18 = compile_op(&gpu, 19, &[&frame, &d_sc18s, &d_tk18], 16, 256)?;
    let p_tk30 = compile_op(&gpu, 19, &[&frame, &d_sc30s, &d_tk30], 16, 256)?;
    let pc_tk: [u8; 16] = *bytemuck::bytes_of(&[8i32, 20i32, 0, 0]).first_chunk::<16>().unwrap();
    gpu.run_items(&[
        Item::Dispatch(&p_tk18, &pc_tk, 20),
        Item::Dispatch(&p_tk30, &pc_tk, 20),
    ], 1)?;
    let tk18 = read_i32(&gpu, &d_tk18, m * topk)?;
    let tk30 = read_i32(&gpu, &d_tk30, m * topk)?;
    // Near-ties within 2 ordered BF16 codes can swap only boundary-tied keys;
    // verify high overlap and valid causal indices across all 20 queries.
    for q in 0..20 {
        let off = (8 + q) * topk;
        let s18: std::collections::BTreeSet<i32> = tk18[off..off + topk].iter().copied().collect();
        let s30: std::collections::BTreeSet<i32> = tk30[off..off + topk].iter().copied().collect();
        let overlap = s18.intersection(&s30).count();
        assert!(overlap >= topk - 2, "OP 30 topk diverged at q={q}: overlap={overlap}/{topk}");
        assert!(s30.iter().all(|&i| i >= 0 && i <= (base_pos + 8 + q) as i32));
    }
    Ok(())
}

#[test]
fn op_latent_mxfp4_moe_router_decode_and_grouped_match_cpu() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (m, n_exp, lat, hid, k) = (2usize, 8usize, 64usize, 64usize, 3usize);
    let routed_scale = 3.16f32;
    let clamp_scale = 16.0f32;
    let mut rng = 0x9988_7766u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let gd: Vec<f32> = (0..m * (n_exp + lat)).map(|_| rnd()).collect();
    let biases: Vec<f32> = (0..n_exp).map(|_| rnd() * 0.2).collect();
    let w1: Vec<u8> = (0..n_exp * hid * (lat / 2)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    let w1s: Vec<u8> = vec![125u8; n_exp * hid * (lat / 32)];
    let w2: Vec<u8> = (0..n_exp * lat * (hid / 2)).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
    let w2s: Vec<u8> = vec![125u8; n_exp * lat * (hid / 32)];
    let norm_w: Vec<f32> = (0..lat).map(|_| 0.9 + 0.2 * rnd()).collect();

    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_gd = upload(&gpu, &bf16_bytes(&gd))?;
    let d_rb = upload(&gpu, bytemuck::cast_slice(&biases))?;
    let d_z = alloc_nan_f32(&gpu, m * lat)?;
    let d_ids = alloc_zeroed(&gpu, (m * k * 4) as u64)?;
    let d_wts = alloc_nan_f32(&gpu, m * k)?;
    let d_w1 = upload(&gpu, &w1)?;
    let d_w1s = upload(&gpu, &w1s)?;
    let d_w2 = upload(&gpu, &w2)?;
    let d_w2s = upload(&gpu, &w2s)?;
    let d_inter = alloc_nan_f32(&gpu, m * k * hid)?;
    let d_part = alloc_nan_f32(&gpu, m * k * lat)?;
    let d_nw = upload(&gpu, &bf16_bytes(&norm_w))?;
    let d_out = alloc_nan_bf16(&gpu, m * lat)?;

    let p_rtr = compile_op(&gpu, 22, &[&frame, &d_gd, &d_rb, &d_z, &d_ids, &d_wts], 16, 256)?;
    let p_w1 = compile_op(&gpu, 23, &[&frame, &d_z, &d_w1, &d_w1s, &d_ids, &d_inter], 32, 128)?;
    let p_w2 = compile_op(&gpu, 23, &[&frame, &d_inter, &d_w2, &d_w2s, &d_ids, &d_part], 32, 128)?;
    let p_red = compile_op(&gpu, 27, &[&frame, &d_part, &d_wts, &d_nw, &d_out], 16, 128)?;

    let pc_rtr: [u8; 16] = *bytemuck::bytes_of(&[n_exp as i32, lat as i32, k as i32, routed_scale.to_bits() as i32]).first_chunk::<16>().unwrap();
    let pc_w1: [u8; 32] = *bytemuck::bytes_of(&[k as i32, hid as i32, lat as i32, 1i32, clamp_scale.to_bits() as i32, 0, 0, 0]).first_chunk::<32>().unwrap();
    let pc_w2: [u8; 32] = *bytemuck::bytes_of(&[k as i32, lat as i32, hid as i32, 0i32, 0, 0, 0, 0]).first_chunk::<32>().unwrap();
    let pc_red: [u8; 16] = *bytemuck::bytes_of(&[k as i32, lat as i32, 1e-5f32.to_bits() as i32, 0]).first_chunk::<16>().unwrap();

    gpu.run_items(&[
        Item::Dispatch(&p_rtr, &pc_rtr, m as u32),
        Item::Dispatch2(&p_w1, &pc_w1, ceil_div(hid, 32), (m * k) as u32, true),
        Item::Dispatch2(&p_w2, &pc_w2, ceil_div(lat, 32), (m * k) as u32, true),
        Item::Dispatch(&p_red, &pc_red, m as u32),
    ], 1)?;

    // CPU reference
    let got_ids = read_i32(&gpu, &d_ids, m * k)?;
    let got_wts = read_f32(&gpu, &d_wts, m * k)?;
    let mut want_out = Vec::with_capacity(m * lat);
    for t in 0..m {
        let logits_t: Vec<f32> = gd[t * (n_exp + lat)..t * (n_exp + lat) + n_exp].iter().map(|&v| round_bf16_f32(v)).collect();
        let (top_ids, top_wts) = cpu_sigmoid_bias_topk(&logits_t, &biases, k, routed_scale);
        let want_ids: Vec<i32> = top_ids.iter().map(|&e| e as i32).collect();
        assert_eq!(&got_ids[t * k..(t + 1) * k], &want_ids[..], "router topk ids mismatch");
        assert!(max_abs_diff(&got_wts[t * k..(t + 1) * k], &top_wts) <= 1e-5, "router weights mismatch");

        let z_t: Vec<f32> = gd[t * (n_exp + lat) + n_exp..(t + 1) * (n_exp + lat)].iter().map(|&v| round_bf16_f32(v)).collect();
        let mut sum_lat = vec![0.0f32; lat];
        for (&eid, &wt) in top_ids.iter().zip(top_wts.iter()) {
            let mut h1 = vec![0.0f32; hid];
            for r in 0..hid {
                let mut acc = 0.0f32;
                for c in 0..lat {
                    let b = w1[(eid * hid + r) * (lat / 2) + c / 2];
                    let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                    acc += mxfp4_e2m1_to_f32(nib) * ue8m0_to_f32(w1s[(eid * hid + r) * (lat / 32) + c / 32]) * z_t[c];
                }
                h1[r] = cpu_clamped_relu2(acc, clamp_scale);
            }
            for r in 0..lat {
                let mut acc = 0.0f32;
                for c in 0..hid {
                    let b = w2[(eid * lat + r) * (hid / 2) + c / 2];
                    let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                    acc += mxfp4_e2m1_to_f32(nib) * ue8m0_to_f32(w2s[(eid * lat + r) * (hid / 32) + c / 32]) * h1[c];
                }
                sum_lat[r] += wt * acc;
            }
        }
        let sb: Vec<bf16> = sum_lat.iter().map(|&v| bf16::from_f32(v)).collect();
        let nwb: Vec<bf16> = norm_w.iter().map(|&v| bf16::from_f32(v)).collect();
        want_out.extend(cpu_rmsnorm_bf16(&sb, &nwb, 1e-5).into_iter().map(|v| v.to_f32()));
    }
    let got_out = read_bf16_as_f32(&gpu, &d_out, m * lat)?;
    assert!(max_abs_diff(&got_out, &want_out) <= 5e-2, "moe out err={}", max_abs_diff(&got_out, &want_out));

    // Also verify dedup verify (OP 24 + OP 25) and grouped prefill (OP 28 + OP 26) match decode bit-for-bit!
    let d_ue = alloc_zeroed(&gpu, 64 * 4)?;
    let d_uc = alloc_zeroed(&gpu, 64 * 4)?;
    let d_up = alloc_zeroed(&gpu, 64 * 4 * 4)?;
    let d_nu = alloc_zeroed(&gpu, 16)?;
    let d_out_dd = alloc_nan_bf16(&gpu, m * lat)?;
    let d_inter_dd = alloc_nan_f32(&gpu, m * k * hid)?;
    let d_part_dd = alloc_nan_f32(&gpu, m * k * lat)?;
    let p_pk = compile_op(&gpu, 24, &[&frame, &d_ids, &d_ue, &d_uc, &d_up, &d_nu], 16, 32)?;
    let p_w1d = compile_op(&gpu, 25, &[&frame, &d_z, &d_w1, &d_w1s, &d_ue, &d_uc, &d_up, &d_nu, &d_inter_dd], 32, 128)?;
    let p_w2d = compile_op(&gpu, 25, &[&frame, &d_inter_dd, &d_w2, &d_w2s, &d_ue, &d_uc, &d_up, &d_nu, &d_part_dd], 32, 128)?;
    let p_red_dd = compile_op(&gpu, 27, &[&frame, &d_part_dd, &d_wts, &d_nw, &d_out_dd], 16, 128)?;
    let pc_pk: [u8; 16] = *bytemuck::bytes_of(&[k as i32, 0, 0, 0]).first_chunk::<16>().unwrap();
    gpu.run_items(&[
        Item::Dispatch(&p_pk, &pc_pk, 1),
        Item::Dispatch2(&p_w1d, &pc_w1, ceil_div(hid, 32), (m * k) as u32, true),
        Item::Dispatch2(&p_w2d, &pc_w2, ceil_div(lat, 32), (m * k) as u32, true),
        Item::Dispatch(&p_red_dd, &pc_red, m as u32),
    ], 1)?;
    let got_dd = read_bf16_as_f32(&gpu, &d_out_dd, m * lat)?;
    assert!(max_abs_diff(&got_dd, &got_out) <= 1e-3, "dedup vs decode diff");

    let d_off = alloc_zeroed(&gpu, ((n_exp + 1) * 4) as u64)?;
    let d_srt = alloc_zeroed(&gpu, (m * k * 4) as u64)?;
    let d_tm = alloc_zeroed(&gpu, ((m * k + n_exp) * 8) as u64)?;
    let d_nt = alloc_zeroed(&gpu, 16)?;
    let d_inter_g = alloc_nan_f32(&gpu, m * k * hid)?;
    let d_part_g = alloc_nan_f32(&gpu, m * k * lat)?;
    let d_out_g = alloc_nan_bf16(&gpu, m * lat)?;
    let p_bt = compile_op(&gpu, 28, &[&frame, &d_ids, &d_off, &d_srt, &d_tm, &d_nt], 16, 256)?;
    let p_w1g = compile_op(&gpu, 26, &[&frame, &d_z, &d_w1, &d_w1s, &d_srt, &d_off, &d_tm, &d_nt, &d_inter_g], 32, 128)?;
    let p_w2g = compile_op(&gpu, 26, &[&frame, &d_inter_g, &d_w2, &d_w2s, &d_srt, &d_off, &d_tm, &d_nt, &d_part_g], 32, 128)?;
    let p_red_g = compile_op(&gpu, 27, &[&frame, &d_part_g, &d_wts, &d_nw, &d_out_g], 16, 128)?;
    let pc_bt: [u8; 16] = *bytemuck::bytes_of(&[n_exp as i32, k as i32, 0, 0]).first_chunk::<16>().unwrap();
    gpu.run_items(&[
        Item::Dispatch(&p_bt, &pc_bt, 1),
        Item::Dispatch2(&p_w1g, &pc_w1, ceil_div(hid, 64), (m * k + n_exp) as u32, true),
        Item::Dispatch2(&p_w2g, &pc_w2, ceil_div(lat, 64), (m * k + n_exp) as u32, true),
        Item::Dispatch(&p_red_g, &pc_red, m as u32),
    ], 1)?;
    let got_g = read_bf16_as_f32(&gpu, &d_out_g, m * lat)?;
    assert!(max_abs_diff(&got_g, &got_out) <= 5e-2, "grouped vs decode diff");

    // Verify OP 26 simdgroup_float8x8 tensor-core path (valid_m >= 3) at m = 8!
    let m8 = 8usize;
    let gd8: Vec<f32> = (0..m8 * (n_exp + lat)).map(|_| rnd()).collect();
    let frame8 = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m8 as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_gd8 = upload(&gpu, &bf16_bytes(&gd8))?;
    let d_z8 = alloc_nan_f32(&gpu, m8 * lat)?;
    let d_ids8 = alloc_zeroed(&gpu, (m8 * k * 4) as u64)?;
    let d_wts8 = alloc_nan_f32(&gpu, m8 * k)?;
    let d_inter8_d = alloc_nan_f32(&gpu, m8 * k * hid)?;
    let d_part8_d = alloc_nan_f32(&gpu, m8 * k * lat)?;
    let d_out8_d = alloc_nan_bf16(&gpu, m8 * lat)?;
    let d_off8 = alloc_zeroed(&gpu, ((n_exp + 1) * 4) as u64)?;
    let d_srt8 = alloc_zeroed(&gpu, (m8 * k * 4) as u64)?;
    let d_tm8 = alloc_zeroed(&gpu, ((m8 * k + n_exp) * 8) as u64)?;
    let d_nt8 = alloc_zeroed(&gpu, 16)?;
    let d_inter8_g = alloc_nan_f32(&gpu, m8 * k * hid)?;
    let d_part8_g = alloc_nan_f32(&gpu, m8 * k * lat)?;
    let d_out8_g = alloc_nan_bf16(&gpu, m8 * lat)?;

    let p8_rtr = compile_op(&gpu, 22, &[&frame8, &d_gd8, &d_rb, &d_z8, &d_ids8, &d_wts8], 16, 256)?;
    let p8_w1d = compile_op(&gpu, 23, &[&frame8, &d_z8, &d_w1, &d_w1s, &d_ids8, &d_inter8_d], 32, 128)?;
    let p8_w2d = compile_op(&gpu, 23, &[&frame8, &d_inter8_d, &d_w2, &d_w2s, &d_ids8, &d_part8_d], 32, 128)?;
    let p8_red_d = compile_op(&gpu, 27, &[&frame8, &d_part8_d, &d_wts8, &d_nw, &d_out8_d], 16, 128)?;
    let p8_bt = compile_op(&gpu, 28, &[&frame8, &d_ids8, &d_off8, &d_srt8, &d_tm8, &d_nt8], 16, 256)?;
    let p8_w1g = compile_op(&gpu, 26, &[&frame8, &d_z8, &d_w1, &d_w1s, &d_srt8, &d_off8, &d_tm8, &d_nt8, &d_inter8_g], 32, 128)?;
    let p8_w2g = compile_op(&gpu, 26, &[&frame8, &d_inter8_g, &d_w2, &d_w2s, &d_srt8, &d_off8, &d_tm8, &d_nt8, &d_part8_g], 32, 128)?;
    let p8_red_g = compile_op(&gpu, 27, &[&frame8, &d_part8_g, &d_wts8, &d_nw, &d_out8_g], 16, 128)?;
    gpu.run_items(&[
        Item::Dispatch(&p8_rtr, &pc_rtr, m8 as u32),
        Item::Dispatch2(&p8_w1d, &pc_w1, ceil_div(hid, 32), (m8 * k) as u32, true),
        Item::Dispatch2(&p8_w2d, &pc_w2, ceil_div(lat, 32), (m8 * k) as u32, true),
        Item::Dispatch(&p8_red_d, &pc_red, m8 as u32),
        Item::Dispatch(&p8_bt, &pc_bt, 1),
        Item::Dispatch2(&p8_w1g, &pc_w1, ceil_div(hid, 64), (m8 * k + n_exp) as u32, true),
        Item::Dispatch2(&p8_w2g, &pc_w2, ceil_div(lat, 64), (m8 * k + n_exp) as u32, true),
        Item::Dispatch(&p8_red_g, &pc_red, m8 as u32),
    ], 1)?;
    let got8_d = read_bf16_as_f32(&gpu, &d_out8_d, m8 * lat)?;
    let got8_g = read_bf16_as_f32(&gpu, &d_out8_g, m8 * lat)?;
    let err8 = max_abs_diff(&got8_g, &got8_d);
    assert!(err8 <= 5e-2, "grouped m=8 tensor-core vs decode diff={err8}");
    Ok(())
}

#[test]
fn e2e_toy_prefill_eval_logits_and_prefix_cache_match_cpu() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    let prompt = [2u32, 7, 13, 19, 23, 5, 11];
    let cpu_logits = cpu_nemochonk_forward_logits(tmp.path(), &prompt)?;

    let mut eng = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let gpu_logits = eng.eval_logits(&prompt)?;
    let err = max_abs_diff(&gpu_logits, &cpu_logits);
    assert!(err <= 0.15, "toy e2e eval_logits max diff {err}");
    assert_eq!(greedy_argmax(&gpu_logits), greedy_argmax(&cpu_logits), "toy greedy argmax mismatch");

    // Prefix cache hit
    let gpu_logits_cached = eng.eval_logits(&prompt)?;
    assert_eq!(eng.last_prefix_hit(), prompt.len());
    assert!(max_abs_diff(&gpu_logits_cached, &gpu_logits) <= 1e-5);
    Ok(())
}

#[test]
fn e2e_toy_non_shortcut_moe_and_bf16_kv_match_cpu() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    let params = tmp.path().join("params.json");
    let txt = std::fs::read_to_string(&params)?;
    let txt = txt
        .replace("\"shortcut_moe_pos1\": true", "\"shortcut_moe_pos1\": false")
        .replace("\"fp8_kv_cache\": true", "\"fp8_kv_cache\": false");
    std::fs::write(&params, txt)?;

    let prompt = [2u32, 7, 13, 19, 23, 5, 11];
    let cpu_logits = cpu_nemochonk_forward_logits(tmp.path(), &prompt)?;
    let mut eng = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let gpu_logits = eng.eval_logits(&prompt)?;
    let err = max_abs_diff(&gpu_logits, &cpu_logits);
    assert!(err <= 0.15, "non-shortcut/BF16-KV toy max diff {err}");
    assert_eq!(greedy_argmax(&gpu_logits), greedy_argmax(&cpu_logits));
    Ok(())
}

#[test]
fn e2e_toy_plain_recorded_and_mtp_are_bit_exact() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    let prompt = [1u32, 5, 9, 13, 17];

    let mut plain = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: false, use_recorded: false },
    )?;
    let mut toks_plain = Vec::new();
    plain.generate_stream(&prompt, 12, None, &mut |t| { toks_plain.push(t); true })?;

    let mut rec = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: true },
    )?;
    let mut toks_mtp = Vec::new();
    let st = rec.generate_stream(&prompt, 12, None, &mut |t| { toks_mtp.push(t); true })?;
    assert_eq!(toks_mtp, toks_plain, "plain vs recorded+MTP token mismatch (drafted={})", st.drafted);

    // Prediction burst
    let mut toks_pred = Vec::new();
    rec.reset()?;
    rec.chat_stream_with_prediction(&prompt, 12, None, Some(&toks_plain), &mut |t| { toks_pred.push(t); true })?;
    assert_eq!(toks_pred, toks_plain, "prediction burst token mismatch");
    Ok(())
}

#[test]
fn e2e_toy_seeded_temp_and_multiturn_snapback() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    let prompt = [3u32, 8, 12, 16, 20];
    let scfg = NemoSampleCfg { temp: 0.8, top_p: 0.9, top_k: 8, min_p: 0.0, rep_penalty: 1.0, presence_penalty: 0.0 };

    let mut plain = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: false, use_recorded: false },
    )?;
    let mut a = Vec::new();
    plain.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |t| { a.push(t); true })?;
    let mut b = Vec::new();
    plain.reset()?;
    plain.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |t| { b.push(t); true })?;
    assert_eq!(a, b, "seeded T>0 sampling not reproducible");

    // Multi-turn append & LCP snapback
    let turn1 = [1u32, 2, 3, 4, 35, 6, 7];
    let turn2 = [1u32, 2, 3, 4, 35, 8, 9, 10];
    let l1 = plain.eval_logits(&turn1)?;
    let _ = l1;
    let l2 = plain.eval_logits(&turn2)?;
    plain.clear_prefix_cache();
    plain.reset()?;
    let l2_fresh = plain.eval_logits(&turn2)?;
    assert!(max_abs_diff(&l2, &l2_fresh) <= 1e-4, "multiturn LCP snapback mismatch");

    // eval_logits_batch parity
    let p_a: &[u32] = &[2, 4, 6, 8];
    let p_b: &[u32] = &[3, 5, 7, 9, 11];
    let batch = plain.eval_logits_batch(&[p_a, p_b])?;
    plain.clear_prefix_cache();
    plain.reset()?;
    let ref_a = plain.eval_logits(p_a)?;
    plain.reset()?;
    let ref_b = plain.eval_logits(p_b)?;
    assert!(max_abs_diff(&batch[0], &ref_a) <= 1e-4);
    assert!(max_abs_diff(&batch[1], &ref_b) <= 1e-4);

    // Multi-strip m=160 prefill vs chunk=16
    let long_p: Vec<u32> = (0..160).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    let mut eng_16 = NemoChonkMetal::open(
        tmp.path(),
        256,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let mut eng_128 = NemoChonkMetal::open(
        tmp.path(),
        256,
        128,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let l16 = eng_16.eval_logits(&long_p)?;
    let l128 = eng_128.eval_logits(&long_p)?;
    assert!(max_abs_diff(&l16, &l128) <= 0.1, "multi-strip m=160 prefill diff {}", max_abs_diff(&l16, &l128));
    Ok(())
}

#[test]
fn e2e_toy_prefill_crosses_splitk_threshold_without_oob() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    // max_ctx >= 512 enables max_splits = 8; chunk=16 > MAX_SPEC_W (4) exercises
    // the exact base_pos + m >= 512 boundary that previously overflowed dsa_split_*.
    let prompt: Vec<u32> = (0..540).map(|i| ((i * 11 + 5) % 64) as u32).collect();

    let mut eng_chunk16 = NemoChonkMetal::open(
        tmp.path(),
        576,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let mut eng_chunk4 = NemoChonkMetal::open(
        tmp.path(),
        576,
        4,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let l16 = eng_chunk16.eval_logits(&prompt)?;
    let l4 = eng_chunk4.eval_logits(&prompt)?;
    assert!(max_abs_diff(&l16, &l4) <= 0.15, "split-K boundary prefill diff {}", max_abs_diff(&l16, &l4));

    // Also verify strip-mined chunk=256 > DSA_SCORE_STRIP_M (128) matches chunk=16!
    let mut eng_chunk256 = NemoChonkMetal::open(
        tmp.path(),
        576,
        256,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: false },
    )?;
    let l256 = eng_chunk256.eval_logits(&prompt)?;
    let err256 = max_abs_diff(&l256, &l16);
    assert!(err256 <= 0.15, "strip-mined chunk=256 vs chunk=16 diff {err256}");
    Ok(())
}

#[test]
fn f32_to_e4m3_rtne_fast_matches_reference_all_bf16() {
    for bits in 0..=u16::MAX {
        let v = bf16::from_bits(bits).to_f32();
        let want = f32_to_e4m3_rtne(v);
        let got = weights::f32_to_e4m3_rtne_fast(v);
        assert_eq!(got, want, "bf16 bits=0x{bits:04x} v={v}: got 0x{got:02x} != want 0x{want:02x}");
    }
}

#[test]
fn op_router_all_nan_never_indexes_oob() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (m, n_exp, lat, k) = (1usize, 8usize, 64usize, 3usize);
    let mut gd = vec![f32::NAN; m * (n_exp + lat)];
    for i in n_exp..(n_exp + lat) { gd[i] = 0.0; }
    let biases = vec![0.0f32; n_exp];
    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: 1, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let d_gd = upload(&gpu, &bf16_bytes(&gd))?;
    let d_rb = upload(&gpu, bytemuck::cast_slice(&biases))?;
    let d_z = alloc_nan_f32(&gpu, m * lat)?;
    let d_ids = alloc_zeroed(&gpu, (m * k * 4) as u64)?;
    let d_wts = alloc_nan_f32(&gpu, m * k)?;
    let p_rtr = compile_op(&gpu, 22, &[&frame, &d_gd, &d_rb, &d_z, &d_ids, &d_wts], 16, 256)?;
    let pc_rtr: [u8; 16] = *bytemuck::bytes_of(&[n_exp as i32, lat as i32, k as i32, 3.16f32.to_bits() as i32]).first_chunk::<16>().unwrap();
    gpu.run_items(&[Item::Dispatch(&p_rtr, &pc_rtr, 1)], 1)?;
    let ids = read_i32(&gpu, &d_ids, k)?;
    let wts = read_f32(&gpu, &d_wts, k)?;
    for &id in &ids {
        assert!((0..n_exp as i32).contains(&id), "router returned OOB expert id {id}");
    }
    assert!(wts.iter().all(|w| w.is_finite()), "router returned non-finite weight {wts:?}");
    Ok(())
}

#[test]
fn e2e_toy_ctx_boundary_and_prime_prefix_partial_hit() -> Result<()> {
    let Some(_) = maybe_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    write_toy_nemochonk_checkpoint(tmp.path())?;
    let mut eng = NemoChonkMetal::open(
        tmp.path(),
        32,
        16,
        NemoChonkMetalOpts { fp8_weights: false, kv_fp8: true, load_mtp: true, use_recorded: true },
    )?;
    // Exercise final 4 context positions with speculative MTP enabled (regression for C1).
    let prompt: Vec<u32> = (0..28).map(|i| (i % 32) as u32 + 1).collect();
    let mut out = Vec::new();
    eng.generate_stream(&prompt, 8, None, &mut |t| { out.push(t); true })?;
    // Prefill emits 1 token from prompt[27], then 4 decode positions (28..32) fill KV to max_ctx = 32.
    assert_eq!(out.len(), 5, "should emit tok0 + (max_ctx - prompt.len()) = 5 tokens");

    // Partial-hit prime_prefix (regression for H2): prime 10, then prime 13 extension.
    eng.clear_prefix_cache();
    eng.reset()?;
    let p10: Vec<u32> = (0..10).map(|i| (i * 3 + 1) as u32).collect();
    let p13: Vec<u32> = (0..13).map(|i| (i * 3 + 1) as u32).collect();
    eng.prime_prefix(&p10)?;
    eng.prime_prefix(&p13)?;
    let l_cached = eng.eval_logits(&p13)?;
    assert_eq!(eng.last_prefix_hit(), 13);
    eng.clear_prefix_cache();
    eng.reset()?;
    let l_fresh = eng.eval_logits(&p13)?;
    assert!(max_abs_diff(&l_cached, &l_fresh) <= 1e-4, "prime_prefix partial-hit logits mismatch");

    // Shared-prefix eval_logits_batch reversed-order isolation (regression for M14).
    let a: &[u32] = &[1, 2, 3, 4, 5, 6, 7];
    let b: &[u32] = &[1, 2, 3, 4, 5, 9, 10];
    let fwd = eng.eval_logits_batch(&[a, b])?;
    let rev = eng.eval_logits_batch(&[b, a])?;
    assert!(max_abs_diff(&fwd[0], &rev[1]) <= 1e-4);
    assert!(max_abs_diff(&fwd[1], &rev[0]) <= 1e-4);
    Ok(())
}

#[test]
fn mxfp8_qscale_exp254_and_scaled_fma_overflow_and_14bit_spread_are_exact() -> Result<()> {
    // L1: max accepted exponent 254 (2^127) must produce reciprocal 2^-127, not 0.0.
    let w_val = f32::from_bits(254u32 << 23); // 2^127 (exact in BF16)
    let w_b = bf16_bytes(&vec![w_val; 32]);
    let qs_b: Vec<u8> = bytemuck::cast_slice(&[w_val]).to_vec();
    let (codes_ref, scales_ref) = quantize_bf16_qscale_to_mxfp8_cpu(&w_b, &qs_b, 1, 32)?;
    let (codes_par, scales_par) = weights::quantize_bf16_qscale_parallel(&w_b, &qs_b, 1, 32)?;
    assert_eq!(scales_ref[0], 254);
    assert_eq!(scales_par[0], 254);
    assert_eq!(e4m3_to_f32(codes_ref[0]), 1.0, "exp=254 CPU ref encoded 2^127 as {}", e4m3_to_f32(codes_ref[0]));
    assert_eq!(e4m3_to_f32(codes_par[0]), 1.0, "exp=254 par encoded 2^127 as {}", e4m3_to_f32(codes_par[0]));

    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (m, n, k) = (16usize, 16usize, 32usize);
    let frame = make_frame(&gpu, NcFrame { base_pos: 0, num_tokens: m as i32, tok_slot: 0, save_ckpts: 0, topk: 0, max_seq_kv: 0, num_splits: 1, pad0: 0 })?;
    let pc: [u8; 16] = *bytemuck::bytes_of(&[n as i32, k as i32, 1i32, 0i32]).first_chunk::<16>().unwrap();

    // M1 overflow-safe nc_apply_scaled_fma: dw=2^120, sa=2^8, dp=2^-9 -> exact finite 2^119
    // (naive dw * sa overflows to +inf).
    let mut x_ovf = vec![0.0f32; m * k];
    x_ovf[0] = 2.0f32.powi(8);
    let mut wc_ovf = vec![0u8; n * k];
    wc_ovf[0] = f32_to_e4m3_rtne(2.0f32.powi(-9));
    let ws_ovf = vec![247u8; n * (k / 32)]; // 2^(247-127) = 2^120
    let d_xo = upload(&gpu, &bf16_bytes(&x_ovf))?;
    let d_wco = upload(&gpu, &wc_ovf)?;
    let d_wso = upload(&gpu, &ws_ovf)?;
    let d_obo = alloc_nan_bf16(&gpu, m * n)?;
    let d_ofo = alloc_nan_f32(&gpu, m * n)?;
    let p_ovf = compile_op(&gpu, 10, &[&frame, &d_xo, &d_wco, &d_wso, &d_obo, &d_ofo], 16, 256)?;
    gpu.run_items(&[Item::Dispatch2(&p_ovf, &pc, 1, 1, true)], 1)?;
    let got_o = read_f32(&gpu, &d_ofo, m * n)?;
    let want_o = 2.0f32.powi(119);
    assert!(got_o[0].is_finite() && got_o[0] == want_o, "OP 10 dw*sa overflowed: got {} want {want_o}", got_o[0]);

    // M1 14-bit exponent spread: block [1.0, 2^-14] with weight selecting only 2^-14 -> exact 2^-14.
    let mut x_f = vec![0.0f32; m * k];
    x_f[0] = 1.0;
    x_f[1] = 2.0f32.powi(-14);
    let mut w_codes = vec![0u8; n * k];
    w_codes[1] = f32_to_e4m3_rtne(1.0);
    let w_scales = vec![127u8; n * (k / 32)];
    let d_x = upload(&gpu, &bf16_bytes(&x_f))?;
    let d_wc = upload(&gpu, &w_codes)?;
    let d_ws = upload(&gpu, &w_scales)?;
    let d_ob = alloc_nan_bf16(&gpu, m * n)?;
    let d_of = alloc_nan_f32(&gpu, m * n)?;
    let p10 = compile_op(&gpu, 10, &[&frame, &d_x, &d_wc, &d_ws, &d_ob, &d_of], 16, 256)?;
    gpu.run_items(&[Item::Dispatch2(&p10, &pc, 1, 1, true)], 1)?;
    let got = read_f32(&gpu, &d_of, m * n)?;
    assert_eq!(got[0], 2.0f32.powi(-14), "OP 10 lost precision across 14-bit spread: got {}", got[0]);
    Ok(())
}

#[test]
fn op_moe_grouped_deterministic_17_and_18_pairs() -> Result<()> {
    let Some(gpu) = maybe_gpu() else { return Ok(()); };
    let (n_exp, out_dim, in_dim, top_k) = (16usize, 80usize, 96usize, 2usize);
    let clamp_scale = 16.0f32;
    let mut rng = 0x2468_1357u32;
    let mut rnd = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let weights: Vec<u8> = (0..n_exp * out_dim * (in_dim / 2))
        .map(|i| ((i * 73 + 19) & 0xFF) as u8)
        .collect();
    let scales: Vec<u8> = (0..n_exp * out_dim * (in_dim / 32))
        .map(|i| (124 + (i % 4)) as u8)
        .collect();
    let d_w = upload(&gpu, &weights)?;
    let d_s = upload(&gpu, &scales)?;

    for target_count in [17usize, 18usize] {
        // Interleave expert 3 across token pairs (with other experts mixed in)
        // so tile 0 has 16 pairs and tile 1 has valid_m == 1 or 2.
        let n_tokens = 24usize;
        let total_pairs = n_tokens * top_k;
        let mut top_ids = vec![0i32; total_pairs];
        let mut assigned = 0usize;
        for pid in 0..total_pairs {
            if pid % 2 == 1 && assigned < target_count {
                top_ids[pid] = 3;
                assigned += 1;
            } else {
                let other = ((pid * 5 + 1) % n_exp) as i32;
                top_ids[pid] = if other == 3 { 4 } else { other };
            }
        }
        assert_eq!(assigned, target_count);

        let inp_w1: Vec<f32> = (0..n_tokens * in_dim).map(|_| rnd()).collect();
        let inp_w2: Vec<f32> = (0..total_pairs * in_dim).map(|_| rnd()).collect();
        let frame = make_frame(
            &gpu,
            NcFrame {
                base_pos: 0,
                num_tokens: n_tokens as i32,
                tok_slot: 0,
                save_ckpts: 0,
                topk: 0,
                max_seq_kv: 0,
                num_splits: 1,
                pad0: 0,
            },
        )?;
        let d_ids = upload(&gpu, bytemuck::cast_slice(&top_ids))?;
        let d_eoff = alloc_zeroed(&gpu, ((n_exp + 1) * 4) as u64)?;
        let d_sp = alloc_zeroed(&gpu, (total_pairs * 4) as u64)?;
        let max_tiles = total_pairs + n_exp;
        let d_tm = alloc_zeroed(&gpu, (max_tiles * 8) as u64)?;
        let d_nt = alloc_zeroed(&gpu, 16)?;
        let p28 = compile_op(&gpu, 28, &[&frame, &d_ids, &d_eoff, &d_sp, &d_tm, &d_nt], 16, 256)?;
        let pc28: [u8; 16] = *bytemuck::bytes_of(&[n_exp as i32, top_k as i32, 0, 0]).first_chunk::<16>().unwrap();

        for (is_w1, inp) in [(1i32, &inp_w1), (0i32, &inp_w2)] {
            let d_inp = upload(&gpu, bytemuck::cast_slice(inp))?;
            let d_out = alloc_nan_f32(&gpu, total_pairs * out_dim)?;
            let p26 = compile_op(
                &gpu,
                26,
                &[&frame, &d_inp, &d_w, &d_s, &d_sp, &d_eoff, &d_tm, &d_nt, &d_out],
                32,
                128,
            )?;
            let pc26: [u8; 32] = *bytemuck::bytes_of(&[
                top_k as i32,
                out_dim as i32,
                in_dim as i32,
                is_w1,
                clamp_scale.to_bits() as i32,
                0,
                0,
                0,
            ])
            .first_chunk::<32>()
            .unwrap();

            // CPU reference
            let mut want = vec![0.0f32; total_pairs * out_dim];
            for pid in 0..total_pairs {
                let eid = top_ids[pid] as usize;
                let act_row = if is_w1 != 0 { pid / top_k } else { pid };
                for r in 0..out_dim {
                    let mut acc = 0.0f32;
                    for c in 0..in_dim {
                        let b = weights[(eid * out_dim + r) * (in_dim / 2) + c / 2];
                        let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                        let sc = ue8m0_to_f32(scales[(eid * out_dim + r) * (in_dim / 32) + c / 32]);
                        acc += mxfp4_e2m1_to_f32(nib) * sc * inp[act_row * in_dim + c];
                    }
                    want[pid * out_dim + r] = if is_w1 != 0 {
                        cpu_clamped_relu2(acc, clamp_scale)
                    } else {
                        acc
                    };
                }
            }

            let mut ref_bits: Option<Vec<u32>> = None;
            for run in 0..10 {
                gpu.run_items(
                    &[
                        Item::Dispatch(&p28, &pc28, 1),
                        Item::Dispatch2(&p26, &pc26, ceil_div(out_dim, 64), max_tiles as u32, true),
                    ],
                    1,
                )?;
                let eoff = read_i32(&gpu, &d_eoff, n_exp + 1)?;
                let sp = read_i32(&gpu, &d_sp, total_pairs)?;
                for e in 0..n_exp {
                    let slice = &sp[eoff[e] as usize..eoff[e + 1] as usize];
                    assert!(
                        slice.windows(2).all(|w| w[0] < w[1]),
                        "OP 28 sorted_pairs not strictly ascending for e={e} count={target_count} run={run}: {slice:?}"
                    );
                }
                let got = read_f32(&gpu, &d_out, total_pairs * out_dim)?;
                let (mut worst_err, mut worst_idx, mut worst_rel, mut worst_tol) = (0.0f32, 0usize, 0.0f32, 0.0f32);
                let mut failed = false;
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    let e = (g - w).abs();
                    // is_w1 rounds both c=bf16(scale*tanh) and out=bf16(c*c), so 1 BF16 ULP
                    // near a midpoint gives ~1% relative step (e.g. 53.0 vs 53.5).
                    let tol = if is_w1 != 0 { (1e-2f32).max(w.abs() * 0.02) } else { 1e-2f32 };
                    if e > worst_err {
                        worst_err = e;
                        worst_idx = i;
                        worst_rel = e / w.abs().max(1.0);
                        worst_tol = tol;
                    }
                    if e > tol {
                        failed = true;
                    }
                }
                let wp = worst_idx / out_dim;
                let wr = worst_idx % out_dim;
                assert!(
                    !failed,
                    "OP 26 mismatch count={target_count} is_w1={is_w1} run={run}: max_err={worst_err} tol={worst_tol} rel={worst_rel} at pid={wp}(eid={}) r={wr} got={} want={}",
                    top_ids[wp], got[worst_idx], want[worst_idx]
                );
                let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                if let Some(ref first) = ref_bits {
                    assert_eq!(
                        &bits, first,
                        "OP 26 nondeterministic across runs count={target_count} is_w1={is_w1} run={run}"
                    );
                } else {
                    ref_bits = Some(bits);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_gguf_qsc_and_nvme_streaming_shortcut_moe_match_cpu_and_persist_profile() -> Result<()> {
    use crate::nemochonk_config::{cpu_nemochonk_gguf_forward_logits, write_toy_nemochonk_gguf};

    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy-nemochonk.gguf");
    let _cfg = write_toy_nemochonk_gguf(&gguf_path)?;
    let g = gguf::Gguf::open(&gguf_path)?;

    let prompt_short: Vec<u32> = vec![1, 3, 9, 4]; // M = 4 (GEMV prefill)
    let prompt_wide: Vec<u32> = vec![1, 3, 7, 8, 9, 10, 11, 12, 13, 14, 4]; // M = 11 (CoopMat/simdgroup_matrix prefill!)
    let cpu_short = cpu_nemochonk_gguf_forward_logits(&g, &prompt_short)?;
    let cpu_wide = cpu_nemochonk_gguf_forward_logits(&g, &prompt_wide)?;

    // 1. 100%-resident `.qsc` mode (`RecordedCmd` active)
    let sc_v1_path = gguf_path.with_extension("qsc");
    sidecar::build(&g, &sc_v1_path, 16_384)?;
    let sc_v1 = sidecar::Sidecar::open(&sc_v1_path)?;
    let Some(gpu0) = maybe_gpu() else {
        return Ok(());
    };
    let opts = NemoChonkMetalOpts::default();
    let mut res_eng = NemoChonkMetal::open_gguf_with_sidecar(
        gpu0,
        &g,
        &sc_v1,
        None,
        256,
        64,
        opts,
    )?;
    assert!(res_eng.moe_stream_stats().is_none());

    let gpu_m1 = res_eng.eval_logits(&[1])?;
    let cpu_m1 = cpu_nemochonk_gguf_forward_logits(&g, &[1])?;
    let scale_m1 = cpu_m1.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let rel_m1 = gpu_m1.iter().zip(cpu_m1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale_m1;
    assert!(rel_m1 < 2e-3, "GGUF resident M=1 rel_err={rel_m1}");

    res_eng.clear_prefix_cache();
    let gpu_short = res_eng.eval_logits(&prompt_short)?;
    let scale_short = cpu_short.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let rel_short = gpu_short
        .iter()
        .zip(cpu_short.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale_short;
    assert!(
        rel_short < 2e-3,
        "GGUF resident M=4 logits vs CPU rel_err={rel_short}"
    );

    res_eng.clear_prefix_cache();
    let gpu_wide = res_eng.eval_logits(&prompt_wide)?;
    let scale_wide = cpu_wide.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let rel_wide = gpu_wide
        .iter()
        .zip(cpu_wide.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale_wide;
    assert!(rel_wide < 2e-3, "GGUF resident M=11 prefill rel_err={rel_wide}");
    let prompt_80: Vec<u32> = (0..80).map(|i| 7 + ((i * 5 + 3) % 50) as u32).collect();
    let cpu_80 = cpu_nemochonk_gguf_forward_logits(&g, &prompt_80)?;
    res_eng.clear_prefix_cache();
    let gpu_80 = res_eng.eval_logits(&prompt_80)?;
    let scale_80 = cpu_80.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let rel_80 = gpu_80
        .iter()
        .zip(cpu_80.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale_80;
    assert!(rel_80 < 2e-3, "GGUF resident M=80 prefill rel_err={rel_80}");

    let mut res_gen = Vec::new();
    res_eng.clear_prefix_cache();
    res_eng.generate_stream(&prompt_wide, 12, None, &mut |t| {
        res_gen.push(t);
        true
    })?;
    assert_eq!(res_gen.len(), 12);

    // BurstEdit (`M = 2..4` verify) on resident `.qsc` must match plain `M = 1` 100% token-exact!
    let mut pred_seed = vec![res_gen[0]];
    pred_seed.extend_from_slice(&res_gen[..8]);
    let mut res_burst = Vec::new();
    res_eng.clear_prefix_cache();
    let bst = res_eng.chat_stream_with_prediction(&prompt_wide, 12, None, Some(&pred_seed), &mut |t| {
        res_burst.push(t);
        true
    })?;
    assert_eq!(res_burst, res_gen, "resident BurstEdit must match M=1");
    assert!(bst.accepted > 0, "expected BurstEdit speculative acceptances");

    // 2. Overlapped Shortcut-MoE NVMe Streaming: test BOTH bundled `.moe.qsc` AND `direct_gguf = true`!
    // Force `LUNATIC_MOE_CACHE_SLOTS=3` (equal to `top_k = 3`, smaller than `8` experts/layer!)
    // so every layer triggers `SplitHitMiss` evictions and micro-staged prefill chunks!
    unsafe { std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "3") };
    for direct_gguf in [false, true] {
        let moe_sc_path = tmp.path().join(if direct_gguf {
            "toy-direct.moe.qsc"
        } else {
            "toy-bundled.moe.qsc"
        });
        sidecar::build_moe_streaming(
            &g,
            &moe_sc_path,
            16_384,
            sidecar::MoeBundleOpts {
                pin_params: Some(false),
                disk_orders: None,
                direct_gguf,
            },
        )?;
        let sc_moe = sidecar::Sidecar::open(&moe_sc_path)?;
        let mut st_eng = NemoChonkMetal::open_gguf_with_sidecar(
            Gpu::new()?,
            &g,
            &sc_moe,
            None,
            256,
            64,
            opts,
        )?;
        assert!(st_eng.moe_stream_stats().is_some(), "streaming engine must activate ModelMoeStreamer");

        let st_wide = st_eng.eval_logits(&prompt_wide)?;
        let pf_diff = st_wide
            .iter()
            .zip(gpu_wide.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            pf_diff < 1e-5,
            "streaming (direct_gguf={direct_gguf}) M=11 prefill vs resident max_diff={pf_diff}"
        );

        let mut st_gen = Vec::new();
        st_eng.clear_prefix_cache();
        st_eng.generate_stream(&prompt_wide, 12, None, &mut |t| {
            st_gen.push(t);
            true
        })?;
        assert_eq!(
            st_gen, res_gen,
            "streaming (direct_gguf={direct_gguf}) M=1 decode must match resident token-for-token"
        );

        let mut st_burst = Vec::new();
        st_eng.clear_prefix_cache();
        let st_bst = st_eng.chat_stream_with_prediction(&prompt_wide, 12, None, Some(&pred_seed), &mut |t| {
            st_burst.push(t);
            true
        })?;
        assert_eq!(
            st_burst, res_gen,
            "streaming (direct_gguf={direct_gguf}) BurstEdit M=2..4 verify must match resident token-for-token"
        );
        assert!(st_bst.accepted > 0);
        let stats = st_eng.moe_stream_stats().unwrap();
        assert!(stats.misses > 0 && stats.bytes_read > 0, "expected real disk reads under tight 3-slot pool");
        drop(st_eng);
    }
    unsafe { std::env::remove_var("LUNATIC_MOE_CACHE_SLOTS") };

    let prof_path = Path::new(&format!("{}.moe.prof", gguf_path.display())).to_path_buf();
    assert!(prof_path.is_file(), "expected persistent routing profile {}", prof_path.display());
    Ok(())
}
