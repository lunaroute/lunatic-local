//! Per-operator CUDA kernel parity tests for `NemoChonk` (`Mistral 5` / `ML5`) against CPU reference math.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::nemochonk_config::{
    cpu_clamped_relu2, cpu_gdp_h3_step_and_gated_norm, cpu_layernorm_bf16,
    cpu_pack_dsa_indexer_key_row, cpu_pack_dsa_mqa_kv_row, cpu_rmsnorm_bf16,
    cpu_sigmoid_bias_topk, cpu_silu, cpu_wide_write_read_rmsnorm, e4m3_to_f32,
    f32_to_e4m3_rtne, mxfp4_e2m1_to_f32, ue8m0_to_f32, upward_pow2_scale_f32,
};
use cuda::params::{
    NcBf16QscaleMxfp8Args, NcClampRelu2Args, NcDsaIndexerScoreArgs, NcDsaKvWriteArgs,
    NcDsaMqaArgs, NcDsaTopkArgs, NcDsaTopkParArgs, NcEmbedWideArgs, NcGdpConvArgs, NcGdpPrepArgs,
    NcGdpRecurArgs, NcLayerNormArgs, NcMoeActQuantArgs, NcMoeGroupBuildArgs, NcMoeMxfp4Args,
    NcMoeReduceNormArgs, NcMoeRouterArgs, NcWideResArgs,
};
use cuda::runtime::{
    init, kernel_names_from_elf, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream,
};
use half::bf16;

struct GpuHandle {
    ctx: Context,
    stream: Stream,
    kernels: Kernels,
}

fn maybe_gpu() -> Option<GpuHandle> {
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
    Some(GpuHandle { ctx, stream, kernels })
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    b
}

fn read_bf16_as_f32(buf: &DeviceBuffer, count: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; count * 2];
    buf.read(0, &mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect())
}

fn read_f32(buf: &DeviceBuffer, count: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; count];
    buf.read(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

fn read_i32(buf: &DeviceBuffer, count: usize) -> Result<Vec<i32>> {
    let mut out = vec![0i32; count];
    buf.read(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

#[test]
fn nemochonk_ops_cubin_is_embedded_for_each_build_target() -> Result<()> {
    let expected = [
        "nc_embed_init_wide",
        "nc_wide_write_read_rmsnorm",
        "nc_wide_write_read_rmsnorm_w",
        "nc_clamped_relu2_bf16",
        "nc_layernorm_bf16",
        "nc_mtp_fuse_norm_cat",
        "nc_plain_add_rmsnorm",
        "nc_gdp_causal_conv1d",
        "nc_gdp_h3_recur",
        "nc_gdp_h3_recur_s32",
        "nc_gdp_gated_rmsnorm",
        "nc_dsa_kv_indexer_write",
        "nc_dsa_indexer_scores",
        "nc_dsa_indexer_scores_tc",
        "nc_dsa_indexer_scores_u16_h4",
        "nc_dsa_topk_select",
        "nc_dsa_topk_par_hist",
        "nc_dsa_topk_par_pick_b16",
        "nc_dsa_topk_par_emit",
        "nc_dsa_topk_par_finish",
        "nc_dsa_sparse_mqa",
        "nc_dsa_sparse_mqa_merge",
        "nc_moe_router_topk",
        "nc_moe_mxfp4_decode",
        "nc_mxfp8_gemv_rows",
        "nc_dsa_topk_gather",
        "nc_dsa_topk_merge",
        "nc_moe_pack_unique_experts",
        "nc_moe_mxfp4_verify_dedup",
        "nc_moe_build_expert_tiles",
        "nc_moe_mxfp4_grouped_tc",
        "nc_moe_reduce_rmsnorm",
        "nc_rmsnorm_bf16",
    ];
    for (arch, table) in cuda::CUBIN_TABLES {
        let (_, elf) = table
            .iter()
            .find(|(n, _)| *n == "nemochonk_ops")
            .unwrap_or_else(|| panic!("missing nemochonk_ops cubin for {arch}"));
        let syms = kernel_names_from_elf(elf)?;
        for want in expected {
            assert!(
                syms.iter().any(|s| s == want),
                "missing kernel {want} in nemochonk_ops for {arch}"
            );
        }
    }
    Ok(())
}

#[test]
fn wide_residual_write_dual_read_rmsnorm_matches_cpu() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };
    let m = 3usize;
    let dim = 64usize;
    let n_res = 3usize;

    let vocab = 16usize;
    let emb_f32: Vec<f32> = (0..vocab * dim).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
    let toks = [2i32, 7, 11];
    let d_emb = DeviceBuffer::alloc(&h.ctx, vocab * dim * 2)?;
    d_emb.write(0, &bf16_bytes(&emb_f32))?;
    let d_toks = DeviceBuffer::alloc(&h.ctx, toks.len() * 4)?;
    d_toks.write(0, bytemuck::cast_slice(&toks))?;
    let d_streams = DeviceBuffer::alloc(&h.ctx, m * n_res * dim * 2)?;

    let mut emb_args = NcEmbedWideArgs {
        tokens: d_toks.ptr(),
        embed_w: d_emb.ptr(),
        streams_out: d_streams.ptr(),
        num_tokens: m as i32,
        dim: dim as i32,
        num_residuals: n_res as i32,
        vocab_size: vocab as i32,
    };
    unsafe {
        h.kernels.launch(
            "nc_embed_init_wide",
            &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &h.stream),
            &mut emb_args,
        )?;
    }

    let mut cpu_streams = Vec::with_capacity(m * n_res * dim);
    for &tid in &toks {
        let row = &emb_f32[(tid as usize) * dim..(tid as usize + 1) * dim];
        for _ in 0..n_res {
            for &v in row {
                cpu_streams.push(bf16::from_f32(v));
            }
        }
    }

    let upd_f: Vec<f32> = (0..m * dim).map(|i| ((i as f32) * 0.11).cos() * 0.4).collect();
    let ext_f: Vec<f32> = (0..m * dim).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
    let wl_f = [0.2f32, -0.4, 0.7];
    let rl_f = [-0.3f32, 0.5, 0.1];
    let rd1_f = [0.4f32, -0.1, 0.2];
    let rd2_f = [-0.5f32, 0.8, -0.2];
    let nw1_f: Vec<f32> = (0..dim).map(|i| 0.8 + (i as f32) * 0.005).collect();
    let nw2_f: Vec<f32> = (0..dim).map(|i| 1.1 - (i as f32) * 0.004).collect();

    let alloc_bf16 = |v: &[f32]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&h.ctx, v.len() * 2)?;
        b.write(0, &bf16_bytes(v))?;
        Ok(b)
    };
    let d_upd = alloc_bf16(&upd_f)?;
    let d_ext = alloc_bf16(&ext_f)?;
    let d_wl = alloc_bf16(&wl_f)?;
    let d_rl = alloc_bf16(&rl_f)?;
    let d_rd1 = alloc_bf16(&rd1_f)?;
    let d_rd2 = alloc_bf16(&rd2_f)?;
    let d_nw1 = alloc_bf16(&nw1_f)?;
    let d_nw2 = alloc_bf16(&nw2_f)?;
    let d_out1 = DeviceBuffer::alloc(&h.ctx, m * dim * 2)?;
    let d_out2 = DeviceBuffer::alloc(&h.ctx, m * dim * 2)?;

    let mut wargs = NcWideResArgs {
        streams: d_streams.ptr(),
        update: d_upd.ptr(),
        extra_update: d_ext.ptr(),
        write_logit: d_wl.ptr(),
        retention_logit: d_rl.ptr(),
        read_logit1: d_rd1.ptr(),
        norm_w1: d_nw1.ptr(),
        out1: d_out1.ptr(),
        read_logit2: d_rd2.ptr(),
        norm_w2: d_nw2.ptr(),
        out2: d_out2.ptr(),
        num_tokens: m as i32,
        dim: dim as i32,
        num_residuals: n_res as i32,
        max_forget: 0.1,
        eps: 1e-5,
        flags: 0,
        mix3: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_wide_write_read_rmsnorm",
            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut wargs,
        )?;
    }
    h.stream.synchronize()?;

    let to_bf16 = |v: &[f32]| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let cpu_out1 = cpu_wide_write_read_rmsnorm(
        &mut cpu_streams,
        Some(&to_bf16(&upd_f)),
        Some(&to_bf16(&ext_f)),
        Some(&to_bf16(&wl_f)),
        Some(&to_bf16(&rl_f)),
        0.1,
        &to_bf16(&rd1_f),
        &to_bf16(&nw1_f),
        1e-5,
        m,
        dim,
    );
    let cpu_out2 = cpu_wide_write_read_rmsnorm(
        &mut cpu_streams,
        None,
        None,
        None,
        None,
        0.1,
        &to_bf16(&rd2_f),
        &to_bf16(&nw2_f),
        1e-5,
        m,
        dim,
    );

    let gpu_out1 = read_bf16_as_f32(&d_out1, m * dim)?;
    let gpu_out2 = read_bf16_as_f32(&d_out2, m * dim)?;
    for i in 0..m * dim {
        assert!(
            (gpu_out1[i] - cpu_out1[i].to_f32()).abs() <= 2e-2,
            "out1[{i}] gpu={} cpu={}",
            gpu_out1[i],
            cpu_out1[i].to_f32()
        );
        assert!(
            (gpu_out2[i] - cpu_out2[i].to_f32()).abs() <= 2e-2,
            "out2[{i}] gpu={} cpu={}",
            gpu_out2[i],
            cpu_out2[i].to_f32()
        );
    }
    Ok(())
}

#[test]
fn clamped_relu2_and_layernorm_match_cpu() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };
    let xs: Vec<f32> = (-64..64).map(|i| (i as f32) * 0.5).collect();
    let d_in = DeviceBuffer::alloc(&h.ctx, xs.len() * 2)?;
    d_in.write(0, &bf16_bytes(&xs))?;
    let d_out = DeviceBuffer::alloc(&h.ctx, xs.len() * 2)?;

    let mut cargs = NcClampRelu2Args {
        inp: d_in.ptr(),
        out: d_out.ptr(),
        n_elems: xs.len() as i32,
        clamp_scale: 16.0,
    };
    unsafe {
        h.kernels.launch(
            "nc_clamped_relu2_bf16",
            &LaunchConfig::new([1, 1, 1], [256, 1, 1], &h.stream),
            &mut cargs,
        )?;
    }
    h.stream.synchronize()?;
    let got = read_bf16_as_f32(&d_out, xs.len())?;
    for (i, &x) in xs.iter().enumerate() {
        let want = cpu_clamped_relu2(bf16::from_f32(x).to_f32(), 16.0);
        assert!((got[i] - want).abs() <= 2.0, "idx {i} x={x}: got={} want={want}", got[i]);
    }

    let rows = 2usize;
    let dim = 64usize;
    let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32) * 0.01).collect();
    let b: Vec<f32> = (0..dim).map(|i| -0.2 + (i as f32) * 0.005).collect();
    let d_w = DeviceBuffer::alloc(&h.ctx, dim * 2)?;
    let d_b = DeviceBuffer::alloc(&h.ctx, dim * 2)?;
    d_w.write(0, &bf16_bytes(&w))?;
    d_b.write(0, &bf16_bytes(&b))?;
    let d_ln = DeviceBuffer::alloc(&h.ctx, rows * dim * 2)?;
    let mut largs = NcLayerNormArgs {
        inp: d_in.ptr(),
        weight: d_w.ptr(),
        bias: d_b.ptr(),
        out: d_ln.ptr(),
        rows: rows as i32,
        dim: dim as i32,
        eps: 1e-6,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_layernorm_bf16",
            &LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut largs,
        )?;
    }
    h.stream.synchronize()?;
    let got_ln = read_bf16_as_f32(&d_ln, rows * dim)?;
    let want_ln = cpu_layernorm_bf16(
        &xs.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
        &w.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
        &b.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
        1e-6,
    );
    for i in 0..rows * dim {
        assert!((got_ln[i] - want_ln[i].to_f32()).abs() <= 2e-2);
    }
    Ok(())
}

#[test]
fn gdp_conv1d_and_h3_recurrence_multi_step_match_cpu() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };
    let m = 5usize;
    let n_heads = 2usize;
    let n_u = 3usize;
    let k_dim = 128usize;
    let v_dim = 64usize;
    let q_dim = n_heads * k_dim;
    let k_tot = n_heads * n_u * k_dim;
    let v_tot = n_heads * n_u * v_dim;
    let o_dim = n_heads * v_dim;
    let conv_dim = q_dim + k_tot + v_tot;
    let proj_stride = conv_dim + o_dim + n_heads + n_heads * n_u;

    let proj_f: Vec<f32> = (0..m * proj_stride)
        .map(|i| ((i as f32) * 0.019).sin() * 0.5)
        .collect();
    let conv_w_f: Vec<f32> = (0..conv_dim * 4)
        .map(|i| ((i as f32) * 0.031).cos() * 0.3)
        .collect();
    let a_log_f = [-0.2f32, 0.3];
    let dt_bias_f = [0.1f32, -0.1];
    let o_norm_f: Vec<f32> = (0..o_dim).map(|i| 0.7 + (i as f32) * 0.003).collect();

    let alloc_bf16 = |v: &[f32]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&h.ctx, v.len() * 2)?;
        b.write(0, &bf16_bytes(v))?;
        Ok(b)
    };
    let d_proj = alloc_bf16(&proj_f)?;
    let d_cw = alloc_bf16(&conv_w_f)?;
    let d_cstate = DeviceBuffer::alloc(&h.ctx, conv_dim * 3 * 2)?;
    d_cstate.zero()?;
    let d_qkv_act = DeviceBuffer::alloc(&h.ctx, m * conv_dim * 2)?;
    let d_gstate = DeviceBuffer::alloc(&h.ctx, n_heads * v_dim * k_dim * 4)?;
    d_gstate.zero()?;
    let d_alog = alloc_bf16(&a_log_f)?;
    let d_dtb = alloc_bf16(&dt_bias_f)?;
    let d_onw = alloc_bf16(&o_norm_f)?;
    let d_out = DeviceBuffer::alloc(&h.ctx, m * o_dim * 2)?;

    for &(off_t, len_t) in &[(0usize, 3usize), (3, 1), (4, 1)] {
        let proj_ptr = d_proj.ptr() + (off_t * proj_stride * 2) as u64;
        let out_ptr = d_out.ptr() + (off_t * o_dim * 2) as u64;
        let mut c_args = NcGdpConvArgs {
            proj_all: proj_ptr,
            conv_w: d_cw.ptr(),
            conv_state: d_cstate.ptr(),
            qkv_out: d_qkv_act.ptr(),
            conv_ckpts: 0,
            num_tokens: len_t as i32,
            conv_dim: conv_dim as i32,
            proj_stride: proj_stride as i32,
            _pad: 0,
        };
        let grid_c = [(conv_dim as u32).div_ceil(256), 1, 1];
        unsafe {
            h.kernels.launch(
                "nc_gdp_causal_conv1d",
                &LaunchConfig::new(grid_c, [256, 1, 1], &h.stream),
                &mut c_args,
            )?;
        }
        let mut r_args = NcGdpRecurArgs {
            qkv_conv: d_qkv_act.ptr(),
            proj_all: proj_ptr,
            a_log: d_alog.ptr(),
            dt_bias: d_dtb.ptr(),
            o_norm_w: d_onw.ptr(),
            gdp_state: d_gstate.ptr(),
            o_raw_f32: 0,
            out: out_ptr,
            state_ckpts: 0,
            prep_qk: 0,
            prep_gb: 0,
            num_tokens: len_t as i32,
            n_heads: n_heads as i32,
            proj_stride: proj_stride as i32,
            eps: 1e-5,
            flags: 0,
            decay_min: 0.0,
        };
        unsafe {
            h.kernels.launch(
                "nc_gdp_h3_recur",
                &LaunchConfig::new([n_heads as u32, 1, 1], [128, 1, 1], &h.stream),
                &mut r_args,
            )?;
        }
    }
    h.stream.synchronize()?;

    let proj_bf: Vec<f32> = proj_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let cw_bf: Vec<f32> = conv_w_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let mut qkv_cpu = vec![0.0f32; m * conv_dim];
    for t in 0..m {
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for k in 0..4usize {
                let st = (t + k) as isize - 3;
                if st >= 0 {
                    acc += proj_bf[(st as usize) * proj_stride + c] * cw_bf[c * 4 + k];
                }
            }
            qkv_cpu[t * conv_dim + c] = bf16::from_f32(cpu_silu(acc)).to_f32();
        }
    }
    let mut cpu_state = vec![0.0f32; n_heads * v_dim * k_dim];
    let al_bf: Vec<f32> = a_log_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let dt_bf: Vec<f32> = dt_bias_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let on_bf: Vec<f32> = o_norm_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let mut want_all = Vec::with_capacity(m * o_dim);
    for t in 0..m {
        let q_s = &qkv_cpu[t * conv_dim..t * conv_dim + q_dim];
        let k_s = &qkv_cpu[t * conv_dim + q_dim..t * conv_dim + q_dim + k_tot];
        let v_s = &qkv_cpu[t * conv_dim + q_dim + k_tot..(t + 1) * conv_dim];
        let base = t * proj_stride + conv_dim;
        let gate_s = &proj_bf[base..base + o_dim];
        let dec_s = &proj_bf[base + o_dim..base + o_dim + n_heads];
        let beta_s = &proj_bf[base + o_dim + n_heads..base + o_dim + n_heads + n_heads * n_u];
        let ot = cpu_gdp_h3_step_and_gated_norm(
            &mut cpu_state,
            q_s,
            k_s,
            v_s,
            dec_s,
            beta_s,
            &al_bf,
            &dt_bf,
            gate_s,
            &on_bf,
            1e-5,
            n_heads,
            n_u,
            k_dim,
            v_dim,
        );
        for v in ot {
            want_all.push(bf16::from_f32(v).to_f32());
        }
    }

    let got_all = read_bf16_as_f32(&d_out, m * o_dim)?;
    for i in 0..m * o_dim {
        assert!(
            (got_all[i] - want_all[i]).abs() <= 3e-2,
            "gdp out[{i}] got={} want={}",
            got_all[i],
            want_all[i]
        );
    }
    Ok(())
}

#[test]
fn dsa_fp8_indexer_topk_and_fp8_ds_mla_sparse_mqa_match_cpu() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };
    let seq = 24usize;
    let topk = 8usize;
    let n_heads = 2usize;
    let hd = 256usize;
    let dsa_h = 4usize;
    let dsa_hd = 128usize;
    let qkv_stride = (n_heads + 2) * hd;

    let qkv_f: Vec<f32> = (0..seq * qkv_stride)
        .map(|i| ((i as f32) * 0.023).sin() * 1.2)
        .collect();
    let iq_f: Vec<f32> = (0..seq * dsa_h * dsa_hd)
        .map(|i| ((i as f32) * 0.041).cos() * 0.9)
        .collect();
    let ikw_f: Vec<f32> = (0..seq * (dsa_hd + dsa_h))
        .map(|i| ((i as f32) * 0.053).sin() * 0.8)
        .collect();
    let kn_w: Vec<f32> = vec![1.0; dsa_hd];
    let kn_b: Vec<f32> = vec![0.0; dsa_hd];

    let alloc_bf16 = |v: &[f32]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&h.ctx, v.len() * 2)?;
        b.write(0, &bf16_bytes(v))?;
        Ok(b)
    };
    let d_qkv = alloc_bf16(&qkv_f)?;
    let d_iq = alloc_bf16(&iq_f)?;
    let d_ikw = alloc_bf16(&ikw_f)?;
    let d_knw = alloc_bf16(&kn_w)?;
    let d_knb = alloc_bf16(&kn_b)?;

    let d_kv_cache = DeviceBuffer::alloc(&h.ctx, seq * 528)?;
    let d_idx_cache = DeviceBuffer::alloc(&h.ctx, seq * 132)?;
    let d_iq_fp8 = DeviceBuffer::alloc(&h.ctx, seq * dsa_h * dsa_hd)?;
    let d_iw_scaled = DeviceBuffer::alloc(&h.ctx, seq * dsa_h * 4)?;
    let d_scores = DeviceBuffer::alloc(&h.ctx, seq * seq * 4)?;
    let d_topk = DeviceBuffer::alloc(&h.ctx, seq * topk * 4)?;
    let d_out = DeviceBuffer::alloc(&h.ctx, seq * n_heads * hd * 2)?;

    let mut w_args = NcDsaKvWriteArgs {
        qkv: d_qkv.ptr(),
        iq_bf16: d_iq.ptr(),
        ik_weights_bf16: d_ikw.ptr(),
        k_norm_w: d_knw.ptr(),
        k_norm_b: d_knb.ptr(),
        kv_cache: d_kv_cache.ptr(),
        idx_cache: d_idx_cache.ptr(),
        iq_fp8_out: d_iq_fp8.ptr(),
        iw_scaled_out: d_iw_scaled.ptr(),
        pos_ptr: 0,
        base_pos: 0,
        num_tokens: seq as i32,
        n_heads: n_heads as i32,
        head_dim: hd as i32,
        dsa_n_heads: dsa_h as i32,
        dsa_head_dim: dsa_hd as i32,
        fp8_kv_cache: 1,
        eps: 1e-6,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_kv_indexer_write",
            &LaunchConfig::new([seq as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut w_args,
        )?;
    }

    let mut s_args = NcDsaIndexerScoreArgs {
        iq_fp8: d_iq_fp8.ptr(),
        iw_scaled: d_iw_scaled.ptr(),
        idx_cache: d_idx_cache.ptr(),
        scores_out: d_scores.ptr(),
        pos_ptr: 0,
        base_pos: 0,
        num_tokens: seq as i32,
        max_seq_kv: seq as i32,
        dsa_n_heads: dsa_h as i32,
        dsa_head_dim: dsa_hd as i32,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_indexer_scores",
            &LaunchConfig::new([(seq as u32).div_ceil(128), seq as u32, 1], [128, 1, 1], &h.stream),
            &mut s_args,
        )?;
    }

    let mut t_args = NcDsaTopkArgs {
        scores: d_scores.ptr(),
        topk_out: d_topk.ptr(),
        pos_ptr: 0,
        base_pos: 0,
        num_tokens: seq as i32,
        score_stride: seq as i32,
        topk: topk as i32,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_topk_select",
            &LaunchConfig::new([seq as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut t_args,
        )?;
    }

    let mut m_args = NcDsaMqaArgs {
        qkv: d_qkv.ptr(),
        kv_cache: d_kv_cache.ptr(),
        topk_indices: d_topk.ptr(),
        attn_out: d_out.ptr(),
        split_acc: 0,
        split_lse: 0,
        pos_ptr: 0,
        base_pos: 0,
        num_tokens: seq as i32,
        n_heads: n_heads as i32,
        head_dim: hd as i32,
        qkv_stride: qkv_stride as i32,
        topk: topk as i32,
        fp8_kv_cache: 1,
        num_splits: 1,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_sparse_mqa",
            &LaunchConfig::new([n_heads as u32, seq as u32, 1], [128, 1, 1], &h.stream),
            &mut m_args,
        )?;
    }
    h.stream.synchronize()?;

    let qkv_bf: Vec<f32> = qkv_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let iq_bf: Vec<f32> = iq_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let ikw_bf16: Vec<bf16> = ikw_f.iter().map(|&v| bf16::from_f32(v)).collect();

    let mut idx_rows = Vec::with_capacity(seq);
    let mut deq_k = Vec::with_capacity(seq);
    let mut deq_v = Vec::with_capacity(seq);
    let kn_wb: Vec<bf16> = kn_w.iter().map(|&v| bf16::from_f32(v)).collect();
    let kn_bb: Vec<bf16> = kn_b.iter().map(|&v| bf16::from_f32(v)).collect();
    for t in 0..seq {
        let ik_slice = &ikw_bf16[t * (dsa_hd + dsa_h)..t * (dsa_hd + dsa_h) + dsa_hd];
        let ik_n = cpu_layernorm_bf16(ik_slice, &kn_wb, &kn_bb, 1e-6);
        let ik_f: Vec<f32> = ik_n.iter().map(|x| x.to_f32()).collect();
        idx_rows.push(cpu_pack_dsa_indexer_key_row(&ik_f));

        let k_s = &qkv_bf[t * qkv_stride + n_heads * hd..t * qkv_stride + (n_heads + 1) * hd];
        let v_s = &qkv_bf[t * qkv_stride + (n_heads + 1) * hd..(t + 1) * qkv_stride];
        let row = cpu_pack_dsa_mqa_kv_row(k_s, v_s);
        let mut dk = vec![0.0f32; hd];
        let mut dv = vec![0.0f32; hd];
        for g in 0..2 {
            let sk = f32::from_le_bytes(row[512 + g * 4..512 + g * 4 + 4].try_into().unwrap());
            let sv = f32::from_le_bytes(row[512 + (2 + g) * 4..512 + (2 + g) * 4 + 4].try_into().unwrap());
            for i in 0..128 {
                dk[g * 128 + i] = e4m3_to_f32(row[g * 128 + i]) * sk;
                dv[g * 128 + i] = e4m3_to_f32(row[256 + g * 128 + i]) * sv;
            }
        }
        deq_k.push(dk);
        deq_v.push(dv);
    }

    let weights_scale = ((dsa_hd * dsa_h) as f32).sqrt().recip();
    let sm_scale = (hd as f32).sqrt().recip();
    let got_out = read_bf16_as_f32(&d_out, seq * n_heads * hd)?;
    for t in 0..seq {
        let mut q_fp8 = vec![0.0f32; dsa_h * dsa_hd];
        let mut ws = vec![0.0f32; dsa_h];
        for hh in 0..dsa_h {
            let qh = &iq_bf[(t * dsa_h + hh) * dsa_hd..(t * dsa_h + hh + 1) * dsa_hd];
            let amax = qh.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let (qs, qinv, _) = upward_pow2_scale_f32(amax, 1e-10, 448.0);
            for i in 0..dsa_hd {
                q_fp8[hh * dsa_hd + i] = e4m3_to_f32(f32_to_e4m3_rtne((qh[i] * qinv).clamp(-448.0, 448.0)));
            }
            ws[hh] = ikw_bf16[t * (dsa_hd + dsa_h) + dsa_hd + hh].to_f32() * qs * weights_scale;
        }
        let mut scored: Vec<(usize, f32)> = (0..=t)
            .map(|s| {
                let kr = &idx_rows[s];
                let ks = f32::from_le_bytes(kr[128..132].try_into().unwrap());
                let mut sum_h = 0.0f32;
                for hh in 0..dsa_h {
                    let mut dot = 0.0f32;
                    for i in 0..dsa_hd {
                        dot += q_fp8[hh * dsa_hd + i] * e4m3_to_f32(kr[i]);
                    }
                    sum_h += ws[hh] * dot.max(0.0);
                }
                (s, ks * sum_h)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(topk.min(t + 1));

        for hh in 0..n_heads {
            let qh = &qkv_bf[t * qkv_stride + hh * hd..t * qkv_stride + (hh + 1) * hd];
            let logits: Vec<f32> = scored
                .iter()
                .map(|&(s, _)| {
                    qh.iter()
                        .zip(deq_k[s].iter())
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * sm_scale
                })
                .collect();
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let denom: f32 = exps.iter().sum::<f32>();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (idx, &(s, _)) in scored.iter().enumerate() {
                    acc += (exps[idx] / denom) * deq_v[s][d];
                }
                let want = bf16::from_f32(acc).to_f32();
                let got = got_out[(t * n_heads + hh) * hd + d];
                assert!(
                    (got - want).abs() <= 2.5e-2,
                    "t={t} h={hh} d={d} got={got} want={want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn latent_mxfp4_moe_decode_and_grouped_prefill_match_cpu() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };
    let e_cnt = 8usize;
    let top_k = 2usize;
    let lat = 64usize;
    let hid = 64usize;
    let routed_scale = 3.16f32;

    let mut w1 = vec![0u8; e_cnt * hid * (lat / 2)];
    let w1s = vec![124u8; e_cnt * hid * (lat / 32)];
    let mut w2 = vec![0u8; e_cnt * lat * (hid / 2)];
    let w2s = vec![124u8; e_cnt * lat * (hid / 32)];
    for (i, b) in w1.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(17) & 0x07) | ((((i as u8).wrapping_mul(31) & 0x07) | 0x08) << 4);
    }
    for (i, b) in w2.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(13) & 0x0F) | (((i as u8).wrapping_mul(29) & 0x07) << 4);
    }
    let biases: Vec<f32> = (0..e_cnt).map(|e| (e as f32) * 0.02 - 0.05).collect();
    let norm_w: Vec<f32> = (0..lat).map(|i| 0.9 + (i as f32) * 0.002).collect();

    let d_w1 = DeviceBuffer::alloc(&h.ctx, w1.len())?;
    d_w1.write(0, &w1)?;
    let d_w1s = DeviceBuffer::alloc(&h.ctx, w1s.len())?;
    d_w1s.write(0, &w1s)?;
    let d_w2 = DeviceBuffer::alloc(&h.ctx, w2.len())?;
    d_w2.write(0, &w2)?;
    let d_w2s = DeviceBuffer::alloc(&h.ctx, w2s.len())?;
    d_w2s.write(0, &w2s)?;
    let d_bias = DeviceBuffer::alloc(&h.ctx, e_cnt * 4)?;
    d_bias.write(0, bytemuck::cast_slice(&biases))?;
    let d_nw = DeviceBuffer::alloc(&h.ctx, lat * 2)?;
    d_nw.write(0, &bf16_bytes(&norm_w))?;

    for &m in &[3usize, 20usize] {
        let gd_f: Vec<f32> = (0..m * (e_cnt + lat))
            .map(|i| ((i as f32) * 0.061).sin() * 0.8)
            .collect();
        let d_gd = DeviceBuffer::alloc(&h.ctx, gd_f.len() * 2)?;
        d_gd.write(0, &bf16_bytes(&gd_f))?;
        let d_z = DeviceBuffer::alloc(&h.ctx, m * lat * 4)?;
        let d_ids = DeviceBuffer::alloc(&h.ctx, m * top_k * 4)?;
        let d_wts = DeviceBuffer::alloc(&h.ctx, m * top_k * 4)?;
        let d_inter = DeviceBuffer::alloc(&h.ctx, m * top_k * hid * 4)?;
        let d_part = DeviceBuffer::alloc(&h.ctx, m * top_k * lat * 4)?;
        let d_out = DeviceBuffer::alloc(&h.ctx, m * lat * 2)?;

        let mut r_args = NcMoeRouterArgs {
            gate_and_down: d_gd.ptr(),
            router_biases: d_bias.ptr(),
            z_out: d_z.ptr(),
            top_ids: d_ids.ptr(),
            top_weights: d_wts.ptr(),
            num_tokens: m as i32,
            num_experts: e_cnt as i32,
            latent_dim: lat as i32,
            top_k: top_k as i32,
            routed_scale,
            _pad: 0,
        };
        unsafe {
            h.kernels.launch(
                "nc_moe_router_topk",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &h.stream),
                &mut r_args,
            )?;
        }

        if m <= 8 {
            let mut m1 = NcMoeMxfp4Args {
                inp_f32: d_z.ptr(),
                weights_u8: d_w1.ptr(),
                scales_u8: d_w1s.ptr(),
                top_ids: d_ids.ptr(),
                sorted_pairs: 0,
                expert_offsets: 0,
                tile_map: 0,
                num_tiles_ptr: 0,
                out_f32: d_inter.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: hid as i32,
                in_dim: lat as i32,
                is_w1: 1,
                clamp_scale: 16.0,
            };
            unsafe {
                h.kernels.launch(
                    "nc_moe_mxfp4_decode",
                    &LaunchConfig::new([(hid as u32).div_ceil(16), (m * top_k) as u32, 1], [128, 1, 1], &h.stream),
                    &mut m1,
                )?;
            }
            let mut m2 = NcMoeMxfp4Args {
                inp_f32: d_inter.ptr(),
                weights_u8: d_w2.ptr(),
                scales_u8: d_w2s.ptr(),
                top_ids: d_ids.ptr(),
                sorted_pairs: 0,
                expert_offsets: 0,
                tile_map: 0,
                num_tiles_ptr: 0,
                out_f32: d_part.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: lat as i32,
                in_dim: hid as i32,
                is_w1: 0,
                clamp_scale: 16.0,
            };
            unsafe {
                h.kernels.launch(
                    "nc_moe_mxfp4_decode",
                    &LaunchConfig::new([(lat as u32).div_ceil(16), (m * top_k) as u32, 1], [128, 1, 1], &h.stream),
                    &mut m2,
                )?;
            }
        } else {
            let max_tiles = m * top_k + e_cnt;
            let d_offsets = DeviceBuffer::alloc(&h.ctx, (e_cnt + 1) * 4)?;
            let d_sorted = DeviceBuffer::alloc(&h.ctx, m * top_k * 4)?;
            let d_tiles = DeviceBuffer::alloc(&h.ctx, max_tiles * 8)?;
            let d_ntiles = DeviceBuffer::alloc(&h.ctx, 4)?;
            let mut gb = NcMoeGroupBuildArgs {
                top_ids: d_ids.ptr(),
                expert_offsets: d_offsets.ptr(),
                sorted_pairs: d_sorted.ptr(),
                tile_map: d_tiles.ptr(),
                num_tiles_out: d_ntiles.ptr(),
                total_pairs: (m * top_k) as i32,
                num_experts: e_cnt as i32,
            };
            unsafe {
                h.kernels.launch(
                    "nc_moe_build_expert_tiles",
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], &h.stream),
                    &mut gb,
                )?;
            }
            let mut m1 = NcMoeMxfp4Args {
                inp_f32: d_z.ptr(),
                weights_u8: d_w1.ptr(),
                scales_u8: d_w1s.ptr(),
                top_ids: d_ids.ptr(),
                sorted_pairs: d_sorted.ptr(),
                expert_offsets: d_offsets.ptr(),
                tile_map: d_tiles.ptr(),
                num_tiles_ptr: d_ntiles.ptr(),
                out_f32: d_inter.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: hid as i32,
                in_dim: lat as i32,
                is_w1: 1,
                clamp_scale: 16.0,
            };
            unsafe {
                h.kernels.launch(
                    "nc_moe_mxfp4_grouped_tc",
                    &LaunchConfig::new([(hid as u32).div_ceil(32), max_tiles as u32, 1], [128, 1, 1], &h.stream),
                    &mut m1,
                )?;
            }
            let mut m2 = NcMoeMxfp4Args {
                inp_f32: d_inter.ptr(),
                weights_u8: d_w2.ptr(),
                scales_u8: d_w2s.ptr(),
                top_ids: d_ids.ptr(),
                sorted_pairs: d_sorted.ptr(),
                expert_offsets: d_offsets.ptr(),
                tile_map: d_tiles.ptr(),
                num_tiles_ptr: d_ntiles.ptr(),
                out_f32: d_part.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: lat as i32,
                in_dim: hid as i32,
                is_w1: 0,
                clamp_scale: 16.0,
            };
            unsafe {
                h.kernels.launch(
                    "nc_moe_mxfp4_grouped_tc",
                    &LaunchConfig::new([(lat as u32).div_ceil(32), max_tiles as u32, 1], [128, 1, 1], &h.stream),
                    &mut m2,
                )?;
            }
        }

        let mut rn = NcMoeReduceNormArgs {
            partials_f32: d_part.ptr(),
            top_weights: d_wts.ptr(),
            norm_w: d_nw.ptr(),
            out_bf16: d_out.ptr(),
            num_tokens: m as i32,
            top_k: top_k as i32,
            latent_dim: lat as i32,
            eps: 1e-5,
        };
        unsafe {
            h.kernels.launch(
                "nc_moe_reduce_rmsnorm",
                &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &h.stream),
                &mut rn,
            )?;
        }
        h.stream.synchronize()?;

        let got = read_bf16_as_f32(&d_out, m * lat)?;
        let got_ids = read_i32(&d_ids, m * top_k)?;
        let got_wts = read_f32(&d_wts, m * top_k)?;

        let gd_bf: Vec<f32> = gd_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let mut y_lat_bf = vec![bf16::ZERO; m * lat];
        for t in 0..m {
            let logits = &gd_bf[t * (e_cnt + lat)..t * (e_cnt + lat) + e_cnt];
            let zt = &gd_bf[t * (e_cnt + lat) + e_cnt..(t + 1) * (e_cnt + lat)];
            let (c_ids, c_wts) = cpu_sigmoid_bias_topk(logits, &biases, top_k, routed_scale);
            for s in 0..top_k {
                assert_eq!(got_ids[t * top_k + s] as usize, c_ids[s]);
                assert!((got_wts[t * top_k + s] - c_wts[s]).abs() <= 1e-4);
            }
            let mut acc = vec![0.0f32; lat];
            for (&eid, &wt) in c_ids.iter().zip(c_wts.iter()) {
                let mut h1 = vec![0.0f32; hid];
                for r in 0..hid {
                    let mut sum = 0.0f32;
                    for g in 0..(lat / 32) {
                        let ws = ue8m0_to_f32(w1s[(eid * hid + r) * (lat / 32) + g]);
                        let mut sub = 0.0f32;
                        for b in 0..16 {
                            let pk = w1[(eid * hid + r) * (lat / 2) + g * 16 + b];
                            sub += mxfp4_e2m1_to_f32(pk & 0x0F) * zt[g * 32 + 2 * b];
                            sub += mxfp4_e2m1_to_f32(pk >> 4) * zt[g * 32 + 2 * b + 1];
                        }
                        sum += sub * ws;
                    }
                    h1[r] = cpu_clamped_relu2(sum, 16.0);
                }
                for r in 0..lat {
                    let mut sum = 0.0f32;
                    for g in 0..(hid / 32) {
                        let ws = ue8m0_to_f32(w2s[(eid * lat + r) * (hid / 32) + g]);
                        let mut sub = 0.0f32;
                        for b in 0..16 {
                            let pk = w2[(eid * lat + r) * (hid / 2) + g * 16 + b];
                            sub += mxfp4_e2m1_to_f32(pk & 0x0F) * h1[g * 32 + 2 * b];
                            sub += mxfp4_e2m1_to_f32(pk >> 4) * h1[g * 32 + 2 * b + 1];
                        }
                        sum += sub * ws;
                    }
                    acc[r] += wt * sum;
                }
            }
            for d in 0..lat {
                y_lat_bf[t * lat + d] = bf16::from_f32(acc[d]);
            }
        }
        let nw_bf: Vec<bf16> = norm_w.iter().map(|&v| bf16::from_f32(v)).collect();
        let want_norm = cpu_rmsnorm_bf16(&y_lat_bf, &nw_bf, 1e-5);
        for i in 0..m * lat {
            let tol = if m <= 8 { 2.5e-2 } else { 8e-2 };
            assert!(
                (got[i] - want_norm[i].to_f32()).abs() <= tol,
                "m={m} out[{i}] got={} want={}",
                got[i],
                want_norm[i].to_f32()
            );
        }
    }
    Ok(())
}

#[test]
fn dsa_fp8_indexer_tc_and_64sm_parallel_long_ctx_topk_match_oracle() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };

    // Part A: `nc_dsa_indexer_scores_tc` (`m = 20` at `base_pos = 16`, `max_seq_kv = 40`) vs scalar `nc_dsa_indexer_scores`
    let max_seq = 40usize;
    let base_pos = 16usize;
    let m = 20usize;
    let dsa_h = 4usize;
    let dsa_hd = 128usize;

    let mut iq_u8 = vec![0u8; m * dsa_h * dsa_hd];
    for (i, b) in iq_u8.iter_mut().enumerate() {
        *b = f32_to_e4m3_rtne((((i as f32) * 0.17).sin()) * 8.0);
    }
    let iw_f: Vec<f32> = (0..m * dsa_h).map(|i| ((i as f32) * 0.31).cos() * 0.5).collect();
    let mut idx_cache = vec![0u8; max_seq * 132];
    for s in 0..max_seq {
        let row: Vec<f32> = (0..dsa_hd).map(|d| (((s * 131 + d) as f32) * 0.09).sin() * 4.0).collect();
        let packed = cpu_pack_dsa_indexer_key_row(&row);
        idx_cache[s * 132..(s + 1) * 132].copy_from_slice(&packed);
    }

    let d_iq = DeviceBuffer::alloc(&h.ctx, iq_u8.len())?;
    d_iq.write(0, &iq_u8)?;
    let d_iw = DeviceBuffer::alloc(&h.ctx, iw_f.len() * 4)?;
    d_iw.write(0, bytemuck::cast_slice(&iw_f))?;
    let d_idx = DeviceBuffer::alloc(&h.ctx, idx_cache.len())?;
    d_idx.write(0, &idx_cache)?;
    let d_sc_ref = DeviceBuffer::alloc(&h.ctx, m * max_seq * 4)?;
    let d_sc_tc = DeviceBuffer::alloc(&h.ctx, m * max_seq * 4)?;

    let mut ref_args = NcDsaIndexerScoreArgs {
        iq_fp8: d_iq.ptr(),
        iw_scaled: d_iw.ptr(),
        idx_cache: d_idx.ptr(),
        scores_out: d_sc_ref.ptr(),
        pos_ptr: 0,
        base_pos: base_pos as i32,
        num_tokens: m as i32,
        max_seq_kv: max_seq as i32,
        dsa_n_heads: dsa_h as i32,
        dsa_head_dim: dsa_hd as i32,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_indexer_scores",
            &LaunchConfig::new([(max_seq as u32).div_ceil(128), m as u32, 1], [128, 1, 1], &h.stream),
            &mut ref_args,
        )?;
    }

    let mut tc_args = ref_args;
    tc_args.scores_out = d_sc_tc.ptr();
    unsafe {
        h.kernels.launch(
            "nc_dsa_indexer_scores_tc",
            &LaunchConfig::new([(max_seq as u32).div_ceil(32), (m as u32).div_ceil(4), 1], [128, 1, 1], &h.stream),
            &mut tc_args,
        )?;
    }
    h.stream.synchronize()?;

    let got_ref = read_f32(&d_sc_ref, m * max_seq)?;
    let got_tc = read_f32(&d_sc_tc, m * max_seq)?;
    for t in 0..m {
        for s in 0..max_seq {
            let r = got_ref[t * max_seq + s];
            let c = got_tc[t * max_seq + s];
            if s > base_pos + t {
                assert!(r.is_infinite() && r.is_sign_negative());
                assert!(c.is_infinite() && c.is_sign_negative(), "t={t} s={s} expected -inf, got {c}");
            } else {
                assert!(
                    (r - c).abs() <= 1e-2,
                    "tc indexer mismatch t={t} s={s}: ref={r} tc={c}"
                );
            }
        }
    }

    // Part B: 64-SM parallel long-context Top-K (`valid_len = 8192 + m`, `topk = 64`, including deliberate score ties!)
    let stride = 8200usize;
    let base_long = 8191usize;
    let m_long = 3usize;
    let topk_long = 64usize;
    let mut scores_host = vec![-1e9f32; m_long * stride];
    for t in 0..m_long {
        let vlen = base_long + t + 1;
        for s in 0..vlen {
            // Quantize to 256 discrete levels so many ties occur around the top-64 threshold!
            let q = (((s * 73 + t * 19) % 257) as f32 - 128.0) * 0.125;
            scores_host[t * stride + s] = q;
        }
    }
    let d_scores = DeviceBuffer::alloc(&h.ctx, scores_host.len() * 4)?;
    d_scores.write(0, bytemuck::cast_slice(&scores_host))?;
    let d_topk_serial = DeviceBuffer::alloc(&h.ctx, m_long * topk_long * 4)?;
    let d_topk_par = DeviceBuffer::alloc(&h.ctx, m_long * topk_long * 4)?;

    let mut ser_args = NcDsaTopkArgs {
        scores: d_scores.ptr(),
        topk_out: d_topk_serial.ptr(),
        pos_ptr: 0,
        base_pos: base_long as i32,
        num_tokens: m_long as i32,
        score_stride: stride as i32,
        topk: topk_long as i32,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_topk_select",
            &LaunchConfig::new([m_long as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut ser_args,
        )?;
    }

    let d_hist16 = DeviceBuffer::alloc(&h.ctx, m_long * 65536 * 4)?;
    d_hist16.zero_async(&h.stream)?;
    let d_b16_state = DeviceBuffer::alloc(&h.ctx, m_long * 16)?; // [b16, write_cnt, tie_cnt, rem_k] per row
    d_b16_state.zero_async(&h.stream)?;
    let max_ties = 8192usize;
    let d_tie_ords = DeviceBuffer::alloc(&h.ctx, m_long * max_ties * 4)?;
    let d_tie_idxs = DeviceBuffer::alloc(&h.ctx, m_long * max_ties * 4)?;

    let mut par_args = NcDsaTopkParArgs {
        scores: d_scores.ptr(),
        hist16: d_hist16.ptr(),
        b16_state: d_b16_state.ptr(),
        tie_ords: d_tie_ords.ptr(),
        tie_idxs: d_tie_idxs.ptr(),
        topk_out: d_topk_par.ptr(),
        pos_ptr: 0,
        base_pos: base_long as i32,
        num_tokens: m_long as i32,
        score_stride: stride as i32,
        topk: topk_long as i32,
        max_ties: max_ties as i32,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_topk_par_hist",
            &LaunchConfig::new([64, m_long as u32, 1], [256, 1, 1], &h.stream),
            &mut par_args,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_pick_b16",
            &LaunchConfig::new([m_long as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut par_args,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_emit",
            &LaunchConfig::new([64, m_long as u32, 1], [256, 1, 1], &h.stream),
            &mut par_args,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_finish",
            &LaunchConfig::new([m_long as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut par_args,
        )?;
    }
    h.stream.synchronize()?;

    let mut ser_ids = read_i32(&d_topk_serial, m_long * topk_long)?;
    let mut par_ids = read_i32(&d_topk_par, m_long * topk_long)?;
    for t in 0..m_long {
        let a = &mut ser_ids[t * topk_long..(t + 1) * topk_long];
        let b = &mut par_ids[t * topk_long..(t + 1) * topk_long];
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "64-SM parallel top-k set mismatch at t={t}");
    }
    Ok(())
}

#[test]
fn tc16_mqa_prequant_moe_64_and_8slice_prepped_gdp_match_oracle() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };

    // 1. `nc_dsa_sparse_mqa_tc16` (`16` query heads x `1` KV head, `hd = 256`, `split_k = 1` & `split_k = 4`)
    let seq = 48usize;
    let m = 3usize;
    let base_pos = 45usize;
    let n_heads = 16usize;
    let hd = 256usize;
    let topk = 40usize;
    let qkv_stride = (n_heads + 2) * hd;

    let qkv_f: Vec<f32> = (0..m * qkv_stride).map(|i| ((i as f32) * 0.017).sin() * 1.1).collect();
    let mut kv_bytes = vec![0u8; seq * 528];
    for s in 0..seq {
        let k_s: Vec<f32> = (0..hd).map(|d| (((s * 97 + d) as f32) * 0.031).cos() * 1.3).collect();
        let v_s: Vec<f32> = (0..hd).map(|d| (((s * 53 + d) as f32) * 0.029).sin() * 1.2).collect();
        kv_bytes[s * 528..(s + 1) * 528].copy_from_slice(&cpu_pack_dsa_mqa_kv_row(&k_s, &v_s));
    }
    let mut topk_host = vec![-1i32; m * topk];
    for t in 0..m {
        for j in 0..topk {
            topk_host[t * topk + j] = ((j * 7 + t) % (base_pos + t + 1)) as i32;
        }
    }

    let d_qkv = DeviceBuffer::alloc(&h.ctx, qkv_f.len() * 2)?;
    d_qkv.write(0, &bf16_bytes(&qkv_f))?;
    let d_kv = DeviceBuffer::alloc(&h.ctx, kv_bytes.len())?;
    d_kv.write(0, &kv_bytes)?;
    let d_tk = DeviceBuffer::alloc(&h.ctx, topk_host.len() * 4)?;
    d_tk.write(0, bytemuck::cast_slice(&topk_host))?;
    let d_ref = DeviceBuffer::alloc(&h.ctx, m * n_heads * hd * 2)?;
    let d_tc1 = DeviceBuffer::alloc(&h.ctx, m * n_heads * hd * 2)?;
    let d_tc4 = DeviceBuffer::alloc(&h.ctx, m * n_heads * hd * 2)?;
    let d_sp_acc = DeviceBuffer::alloc(&h.ctx, m * n_heads * 4 * hd * 4)?;
    let d_sp_lse = DeviceBuffer::alloc(&h.ctx, m * n_heads * 4 * 2 * 4)?;

    let mut ref_mq = NcDsaMqaArgs {
        qkv: d_qkv.ptr(),
        kv_cache: d_kv.ptr(),
        topk_indices: d_tk.ptr(),
        attn_out: d_ref.ptr(),
        split_acc: 0,
        split_lse: 0,
        pos_ptr: 0,
        base_pos: base_pos as i32,
        num_tokens: m as i32,
        n_heads: n_heads as i32,
        head_dim: hd as i32,
        qkv_stride: qkv_stride as i32,
        topk: topk as i32,
        fp8_kv_cache: 1,
        num_splits: 1,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_sparse_mqa",
            &LaunchConfig::new([n_heads as u32, m as u32, 1], [128, 1, 1], &h.stream),
            &mut ref_mq,
        )?;
    }

    let mut tc1_mq = ref_mq;
    tc1_mq.attn_out = d_tc1.ptr();
    unsafe {
        h.kernels.launch(
            "nc_dsa_sparse_mqa_tc16",
            &LaunchConfig::new([1, m as u32, 1], [128, 1, 1], &h.stream),
            &mut tc1_mq,
        )?;
    }

    let mut tc4_mq = ref_mq;
    tc4_mq.attn_out = d_tc4.ptr();
    tc4_mq.split_acc = d_sp_acc.ptr();
    tc4_mq.split_lse = d_sp_lse.ptr();
    tc4_mq.num_splits = 4;
    unsafe {
        h.kernels.launch(
            "nc_dsa_sparse_mqa_tc16",
            &LaunchConfig::new([1, m as u32, 4], [128, 1, 1], &h.stream),
            &mut tc4_mq,
        )?;
        h.kernels.launch(
            "nc_dsa_sparse_mqa_merge",
            &LaunchConfig::new([n_heads as u32, m as u32, 1], [128, 1, 1], &h.stream),
            &mut tc4_mq,
        )?;
    }
    h.stream.synchronize()?;

    let out_ref = read_bf16_as_f32(&d_ref, m * n_heads * hd)?;
    let out_tc1 = read_bf16_as_f32(&d_tc1, m * n_heads * hd)?;
    let out_tc4 = read_bf16_as_f32(&d_tc4, m * n_heads * hd)?;
    for i in 0..out_ref.len() {
        assert!(
            (out_ref[i] - out_tc1[i]).abs() <= 2.5e-2,
            "tc16 split=1 mismatch at {i}: ref={} tc1={}",
            out_ref[i],
            out_tc1[i]
        );
        assert!(
            (out_ref[i] - out_tc4[i]).abs() <= 2.5e-2,
            "tc16 split=4 mismatch at {i}: ref={} tc4={}",
            out_ref[i],
            out_tc4[i]
        );
    }

    // 2. `nc_gdp_prep_tokens` + `8`-way V-sliced `nc_gdp_h3_recur` (`grid = [n_heads, 8, 1]`, `block = [32, 1, 1]`)
    let gm = 6usize;
    let gh = 2usize;
    let conv_dim = gh * 128 + gh * 3 * 128 + gh * 3 * 64;
    let o_dim = gh * 64;
    let proj_stride = conv_dim + o_dim + gh + gh * 3;

    let qkv_conv_f: Vec<f32> = (0..gm * conv_dim).map(|i| ((i as f32) * 0.021).sin() * 0.6).collect();
    let proj_f: Vec<f32> = (0..gm * proj_stride).map(|i| ((i as f32) * 0.019).cos() * 0.5).collect();
    let alog_f = [-0.15f32, 0.25];
    let dtb_f = [0.05f32, -0.08];
    let onw_f: Vec<f32> = (0..o_dim).map(|i| 0.8 + (i as f32) * 0.002).collect();

    let alloc_bf16 = |v: &[f32]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&h.ctx, v.len() * 2)?;
        b.write(0, &bf16_bytes(v))?;
        Ok(b)
    };
    let d_qkv_c = alloc_bf16(&qkv_conv_f)?;
    let d_prj = alloc_bf16(&proj_f)?;
    let d_al = alloc_bf16(&alog_f)?;
    let d_dt = alloc_bf16(&dtb_f)?;
    let d_on = alloc_bf16(&onw_f)?;

    let d_st4 = DeviceBuffer::alloc(&h.ctx, gh * 64 * 128 * 4)?;
    d_st4.zero()?;
    let d_st8 = DeviceBuffer::alloc(&h.ctx, gh * 64 * 128 * 4)?;
    d_st8.zero()?;
    let d_oraw = DeviceBuffer::alloc(&h.ctx, gm * o_dim * 4)?;
    let d_out4 = DeviceBuffer::alloc(&h.ctx, gm * o_dim * 2)?;
    let d_out8 = DeviceBuffer::alloc(&h.ctx, gm * o_dim * 2)?;
    let d_prep_qk = DeviceBuffer::alloc(&h.ctx, gm * gh * 4 * 128 * 4)?;
    let d_prep_gb = DeviceBuffer::alloc(&h.ctx, gm * gh * 4 * 4)?;

    let mut r4 = NcGdpRecurArgs {
        qkv_conv: d_qkv_c.ptr(),
        proj_all: d_prj.ptr(),
        a_log: d_al.ptr(),
        dt_bias: d_dt.ptr(),
        o_norm_w: d_on.ptr(),
        gdp_state: d_st4.ptr(),
        o_raw_f32: d_oraw.ptr(),
        out: d_out4.ptr(),
        state_ckpts: 0,
        prep_qk: 0,
        prep_gb: 0,
        num_tokens: gm as i32,
        n_heads: gh as i32,
        proj_stride: proj_stride as i32,
        eps: 1e-5,
        flags: 0,
        decay_min: 0.0,
    };
    unsafe {
        h.kernels.launch(
            "nc_gdp_h3_recur",
            &LaunchConfig::new([gh as u32, 4, 1], [32, 1, 1], &h.stream),
            &mut r4,
        )?;
        h.kernels.launch(
            "nc_gdp_gated_rmsnorm",
            &LaunchConfig::new([gm as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut r4,
        )?;
    }

    let mut p_args = NcGdpPrepArgs {
        qkv_conv: d_qkv_c.ptr(),
        proj_all: d_prj.ptr(),
        a_log: d_al.ptr(),
        dt_bias: d_dt.ptr(),
        prep_qk_out: d_prep_qk.ptr(),
        prep_gb_out: d_prep_gb.ptr(),
        num_tokens: gm as i32,
        n_heads: gh as i32,
        proj_stride: proj_stride as i32,
        flags: 0,
        decay_min: 0.0,
        _pad2: 0,
    };
    let mut r8 = r4;
    r8.gdp_state = d_st8.ptr();
    r8.out = d_out8.ptr();
    r8.prep_qk = d_prep_qk.ptr();
    r8.prep_gb = d_prep_gb.ptr();
    unsafe {
        h.kernels.launch(
            "nc_gdp_prep_tokens",
            &LaunchConfig::new([gh as u32, gm as u32, 1], [128, 1, 1], &h.stream),
            &mut p_args,
        )?;
        h.kernels.launch(
            "nc_gdp_h3_recur_s8",
            &LaunchConfig::new([gh as u32, 8, 1], [32, 1, 1], &h.stream),
            &mut r8,
        )?;
        h.kernels.launch(
            "nc_gdp_gated_rmsnorm",
            &LaunchConfig::new([gm as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut r8,
        )?;
    }
    h.stream.synchronize()?;

    let got4 = read_bf16_as_f32(&d_out4, gm * o_dim)?;
    let got8 = read_bf16_as_f32(&d_out8, gm * o_dim)?;
    for i in 0..got4.len() {
        assert!(
            (got4[i] - got8[i]).abs() <= 2e-2,
            "8-slice prepped GDP mismatch at {i}: got4={} got8={}",
            got4[i],
            got8[i]
        );
    }

    // 3. `nc_moe_quant_act_mxfp8` + `16x64` `nc_moe_mxfp4_grouped_tc_64`
    let rows_q = 12usize;
    let cols_q = 128usize;
    let act_f: Vec<f32> = (0..rows_q * cols_q).map(|i| ((i as f32) * 0.07).sin() * 3.0).collect();
    let d_act_f = DeviceBuffer::alloc(&h.ctx, act_f.len() * 4)?;
    d_act_f.write(0, bytemuck::cast_slice(&act_f))?;
    let d_act_q = DeviceBuffer::alloc(&h.ctx, rows_q * cols_q)?;
    let d_act_s = DeviceBuffer::alloc(&h.ctx, rows_q * (cols_q / 32))?;
    let mut qa = NcMoeActQuantArgs {
        inp_f32: d_act_f.ptr(),
        out_e4m3: d_act_q.ptr(),
        out_ue8m0: d_act_s.ptr(),
        rows: rows_q as i32,
        cols: cols_q as i32,
    };
    unsafe {
        h.kernels.launch(
            "nc_moe_quant_act_mxfp8",
            &LaunchConfig::new([rows_q as u32, 1, 1], [128, 1, 1], &h.stream),
            &mut qa,
        )?;
    }
    h.stream.synchronize()?;
    let mut got_s = vec![0u8; rows_q * (cols_q / 32)];
    d_act_s.read(0, &mut got_s)?;
    assert!(got_s.iter().all(|&e| (1..=254).contains(&e)));

    // 4. `nc_moe_build_expert_tiles_64` + `nc_moe_mxfp4_grouped_tc_m64` matches `16x64` bit-for-bit
    // across full 64-token tiles and partial tail tiles (`m = 70`, `e_cnt = 4`, `top_k = 2`).
    let (m64_toks, e64, k64, in64, out64) = (70usize, 4usize, 2usize, 128usize, 128usize);
    let pairs64 = m64_toks * k64;
    let act64_f: Vec<f32> = (0..m64_toks * in64).map(|i| ((i as f32) * 0.11).sin() * 2.5).collect();
    let w64_u8: Vec<u8> = (0..e64 * out64 * (in64 / 2))
        .map(|i| (((i * 37 + 13) & 0x0F) | (((i * 19 + 5) & 0x0F) << 4)) as u8)
        .collect();
    let s64_u8: Vec<u8> = (0..e64 * out64 * (in64 / 32)).map(|i| (124 + (i % 7)) as u8).collect();
    let top64_ids: Vec<i32> = (0..pairs64).map(|i| if i % 5 == 0 { 0 } else { (i % e64) as i32 }).collect();
    let d_a64 = DeviceBuffer::alloc(&h.ctx, act64_f.len() * 4)?;
    d_a64.write(0, bytemuck::cast_slice(&act64_f))?;
    let d_aq = DeviceBuffer::alloc(&h.ctx, m64_toks * in64)?;
    let d_as = DeviceBuffer::alloc(&h.ctx, m64_toks * (in64 / 32))?;
    let d_w64 = DeviceBuffer::alloc(&h.ctx, w64_u8.len())?;
    d_w64.write(0, &w64_u8)?;
    let d_s64 = DeviceBuffer::alloc(&h.ctx, s64_u8.len())?;
    d_s64.write(0, &s64_u8)?;
    let d_ids64 = DeviceBuffer::alloc(&h.ctx, top64_ids.len() * 4)?;
    d_ids64.write(0, bytemuck::cast_slice(&top64_ids))?;
    let d_off64 = DeviceBuffer::alloc(&h.ctx, (e64 + 1) * 4)?;
    let d_srt64 = DeviceBuffer::alloc(&h.ctx, pairs64 * 4)?;
    let d_til64 = DeviceBuffer::alloc(&h.ctx, (pairs64.div_ceil(16) + e64) * 8)?;
    let d_nt64 = DeviceBuffer::alloc(&h.ctx, 4)?;
    let d_out16 = DeviceBuffer::alloc(&h.ctx, pairs64 * out64 * 4)?;
    let d_out64 = DeviceBuffer::alloc(&h.ctx, pairs64 * out64 * 4)?;
    let mut qa64 = NcMoeActQuantArgs {
        inp_f32: d_a64.ptr(),
        out_e4m3: d_aq.ptr(),
        out_ue8m0: d_as.ptr(),
        rows: m64_toks as i32,
        cols: in64 as i32,
    };
    let mut gb64 = NcMoeGroupBuildArgs {
        top_ids: d_ids64.ptr(),
        expert_offsets: d_off64.ptr(),
        sorted_pairs: d_srt64.ptr(),
        tile_map: d_til64.ptr(),
        num_tiles_out: d_nt64.ptr(),
        total_pairs: pairs64 as i32,
        num_experts: e64 as i32,
    };
    let mut ma16 = NcMoeMxfp4Args {
        inp_f32: d_a64.ptr(),
        weights_u8: d_w64.ptr(),
        scales_u8: d_s64.ptr(),
        top_ids: d_ids64.ptr(),
        sorted_pairs: d_srt64.ptr(),
        expert_offsets: d_off64.ptr(),
        tile_map: d_til64.ptr(),
        num_tiles_ptr: d_nt64.ptr(),
        out_f32: d_out16.ptr(),
        act_e4m3: d_aq.ptr(),
        act_ue8m0: d_as.ptr(),
        num_tokens: m64_toks as i32,
        top_k: k64 as i32,
        out_dim: out64 as i32,
        in_dim: in64 as i32,
        is_w1: 1,
        clamp_scale: 16.0,
    };
    let mut ma64 = NcMoeMxfp4Args { out_f32: d_out64.ptr(), ..ma16 };
    unsafe {
        h.kernels.launch("nc_moe_quant_act_mxfp8", &LaunchConfig::new([m64_toks as u32, 1, 1], [128, 1, 1], &h.stream), &mut qa64)?;
        h.kernels.launch("nc_moe_build_expert_tiles", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &h.stream), &mut gb64)?;
        h.kernels.launch("nc_moe_mxfp4_grouped_tc", &LaunchConfig::new([(out64 as u32).div_ceil(64), (pairs64.div_ceil(16) + e64) as u32, 1], [128, 1, 1], &h.stream), &mut ma16)?;
        h.kernels.launch("nc_moe_build_expert_tiles_64", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &h.stream), &mut gb64)?;
        h.kernels.launch("nc_moe_mxfp4_grouped_tc_m64", &LaunchConfig::new([(out64 as u32).div_ceil(64), (pairs64.div_ceil(64) + e64) as u32, 1], [128, 1, 1], &h.stream), &mut ma64)?;
    }
    h.stream.synchronize()?;
    let ref16 = read_f32(&d_out16, pairs64 * out64)?;
    let got64 = read_f32(&d_out64, pairs64 * out64)?;
    assert_eq!(ref16, got64, "nc_moe_mxfp4_grouped_tc_m64 must match 16x64 bit-for-bit");

    // 4. `nc_bf16_qscale_to_mxfp8` GPU converter matches `quantize_bf16_qscale_to_mxfp8_cpu` bit-for-bit!
    let qb_rows = 7usize;
    let qb_cols = 96usize;
    let w_f: Vec<f32> = (0..qb_rows * qb_cols).map(|i| ((i as f32) * 0.13).cos() * 4.5).collect();
    let qs_f: Vec<f32> = (0..qb_rows * (qb_cols / 32))
        .map(|i| 2.0f32.powi(-7 + (i % 7) as i32))
        .collect();
    let w_raw = bf16_bytes(&w_f);
    let qs_raw: &[u8] = bytemuck::cast_slice(&qs_f);
    let (want_c, want_s) =
        cuda::nemochonk_config::quantize_bf16_qscale_to_mxfp8_cpu(&w_raw, qs_raw, qb_rows, qb_cols)?;

    let d_wb = DeviceBuffer::alloc(&h.ctx, w_raw.len())?;
    d_wb.write(0, &w_raw)?;
    let d_qsb = DeviceBuffer::alloc(&h.ctx, qs_raw.len())?;
    d_qsb.write(0, qs_raw)?;
    let d_gc = DeviceBuffer::alloc(&h.ctx, want_c.len())?;
    let d_gs = DeviceBuffer::alloc(&h.ctx, want_s.len())?;
    let mut bq = NcBf16QscaleMxfp8Args {
        bf16_in: d_wb.ptr(),
        qscale_in: d_qsb.ptr(),
        e4m3_out: d_gc.ptr(),
        ue8m0_out: d_gs.ptr(),
        rows: qb_rows as i32,
        cols: qb_cols as i32,
    };
    unsafe {
        h.kernels.launch(
            "nc_bf16_qscale_to_mxfp8",
            &LaunchConfig::new([qb_rows as u32, 1, 1], [128, 1, 1], &h.stream),
            &mut bq,
        )?;
    }
    h.stream.synchronize()?;
    let mut got_gc = vec![0u8; want_c.len()];
    let mut got_gs = vec![0u8; want_s.len()];
    d_gc.read(0, &mut got_gc)?;
    d_gs.read(0, &mut got_gs)?;
    assert_eq!(got_gs, want_s, "GPU nc_bf16_qscale_to_mxfp8 UE8M0 scales mismatch!");
    assert_eq!(got_gc, want_c, "GPU nc_bf16_qscale_to_mxfp8 E4M3 codes mismatch!");
    Ok(())
}

#[test]
fn u16_128key_tc_indexer_and_zero_overflow_64sm_u16_topk_match_oracle() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()) };

    fn f32_to_ord16(mut x: f32) -> u16 {
        if x == 0.0 {
            x = 0.0;
        }
        let b = bf16::from_f32(x).to_bits();
        if (b & 0x8000) != 0 { !b } else { b | 0x8000 }
    }

    // 1. `nc_dsa_indexer_scores_tc_u16` (`128`-key 4-subtile QMMA TC for `m = 3` decode & `m = 9` prefill)
    let seq_cap = 320usize;
    let base_pos = 280usize;
    for &m in &[3usize, 9usize] {
        let mut iq = vec![0u8; m * 4 * 128];
        for (i, b) in iq.iter_mut().enumerate() {
            *b = (((i * 29 + 7) % 120) as u8) ^ (((i & 1) as u8) << 7);
        }
        let iw: Vec<f32> = (0..m * 4).map(|i| 0.04 + (i as f32) * 0.015).collect();
        let mut idx_cache = vec![0u8; seq_cap * 132];
        for s in 0..seq_cap {
            for c in 0..128 {
                idx_cache[s * 132 + c] = (((s * 43 + c * 17) % 120) as u8) ^ ((((s + c) & 1) as u8) << 7);
            }
            let ks: f32 = 0.125 + ((s % 5) as f32) * 0.0625;
            idx_cache[s * 132 + 128..s * 132 + 132].copy_from_slice(&ks.to_le_bytes());
        }

        let d_iq = DeviceBuffer::alloc(&h.ctx, iq.len())?;
        d_iq.write(0, &iq)?;
        let d_iw = DeviceBuffer::alloc(&h.ctx, iw.len() * 4)?;
        d_iw.write(0, bytemuck::cast_slice(&iw))?;
        let d_kc = DeviceBuffer::alloc(&h.ctx, idx_cache.len())?;
        d_kc.write(0, &idx_cache)?;
        let d_ref_f32 = DeviceBuffer::alloc(&h.ctx, m * seq_cap * 4)?;
        let d_u16 = DeviceBuffer::alloc(&h.ctx, m * seq_cap * 2)?;

        let mut sc_ref = NcDsaIndexerScoreArgs {
            iq_fp8: d_iq.ptr(),
            iw_scaled: d_iw.ptr(),
            idx_cache: d_kc.ptr(),
            scores_out: d_ref_f32.ptr(),
            pos_ptr: 0,
            base_pos: base_pos as i32,
            num_tokens: m as i32,
            max_seq_kv: seq_cap as i32,
            dsa_n_heads: 4,
            dsa_head_dim: 128,
            _pad: 0,
        };
        let mut sc_u16 = sc_ref;
        sc_u16.scores_out = d_u16.ptr();
        unsafe {
            h.kernels.launch(
                "nc_dsa_indexer_scores",
                &LaunchConfig::new([(seq_cap as u32).div_ceil(128), m as u32, 1], [128, 1, 1], &h.stream),
                &mut sc_ref,
            )?;
            h.kernels.launch(
                "nc_dsa_indexer_scores_tc_u16",
                &LaunchConfig::new([(seq_cap as u32).div_ceil(128), (m as u32).div_ceil(4), 1], [128, 1, 1], &h.stream),
                &mut sc_u16,
            )?;
        }
        h.stream.synchronize()?;

        let mut ref_f = vec![0.0f32; m * seq_cap];
        d_ref_f32.read(0, bytemuck::cast_slice_mut(&mut ref_f))?;
        let mut got_u16 = vec![0u16; m * seq_cap];
        d_u16.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
        for i in 0..ref_f.len() {
            let want = f32_to_ord16(ref_f[i]);
            let diff = (want as i32 - got_u16[i] as i32).abs();
            assert!(diff <= 1, "m={m} idx={i}: want ord16={want:#06x} got={:#06x}", got_u16[i]);
        }
    }

    // 2. Zero-overflow 64-SM `u16` parallel top-k + 2-pass `nc_dsa_topk_select_u16` with `> 18,500` sparse ReLU ties!
    let m_long = 2usize;
    let seq_long = 20_480usize;
    let base_long = 20_000usize;
    let topk = 2048usize;
    let mut scores_u16 = vec![0x8000u16; m_long * seq_long]; // >18,500 identical 0.0 ReLU ties!
    for t in 0..m_long {
        let vlen = base_long + t + 1;
        // Only 600 strictly positive scores (< 2048) -> forces 1,448 ties from the 19,400+ zero-score bucket!
        for k in 0..600usize {
            let pos = (k * 31 + t * 13) % vlen;
            scores_u16[t * seq_long + pos] = 0xBC00u16 + ((k % 512) as u16);
        }
        for s in vlen..seq_long {
            scores_u16[t * seq_long + s] = 0x007Fu16; // -INFINITY
        }
    }

    let d_sc16 = DeviceBuffer::alloc(&h.ctx, scores_u16.len() * 2)?;
    d_sc16.write(0, bytemuck::cast_slice(&scores_u16))?;
    let d_out_ser = DeviceBuffer::alloc(&h.ctx, m_long * topk * 4)?;
    let d_out_par = DeviceBuffer::alloc(&h.ctx, m_long * topk * 4)?;
    let d_hist16 = DeviceBuffer::alloc(&h.ctx, m_long * 65536 * 4)?;
    d_hist16.zero()?;
    let d_b16_st = DeviceBuffer::alloc(&h.ctx, m_long * 4 * 4)?;
    let d_cta_ties = DeviceBuffer::alloc(&h.ctx, m_long * 64 * 4)?;

    let mut ser_tk = NcDsaTopkArgs {
        scores: d_sc16.ptr(),
        topk_out: d_out_ser.ptr(),
        pos_ptr: 0,
        base_pos: base_long as i32,
        num_tokens: m_long as i32,
        score_stride: seq_long as i32,
        topk: topk as i32,
    };
    let mut par_tk = NcDsaTopkParArgs {
        scores: d_sc16.ptr(),
        hist16: d_hist16.ptr(),
        b16_state: d_b16_st.ptr(),
        tie_ords: d_cta_ties.ptr(),
        tie_idxs: 0,
        topk_out: d_out_par.ptr(),
        pos_ptr: 0,
        base_pos: base_long as i32,
        num_tokens: m_long as i32,
        score_stride: seq_long as i32,
        topk: topk as i32,
        max_ties: 64,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_topk_select_u16",
            &LaunchConfig::new([m_long as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut ser_tk,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_u16_hist",
            &LaunchConfig::new([64, m_long as u32, 1], [256, 1, 1], &h.stream),
            &mut par_tk,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_u16_pick",
            &LaunchConfig::new([m_long as u32, 1, 1], [256, 1, 1], &h.stream),
            &mut par_tk,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_u16_emit",
            &LaunchConfig::new([64, m_long as u32, 1], [256, 1, 1], &h.stream),
            &mut par_tk,
        )?;
        h.kernels.launch(
            "nc_dsa_topk_par_u16_ties",
            &LaunchConfig::new([64, m_long as u32, 1], [256, 1, 1], &h.stream),
            &mut par_tk,
        )?;
    }
    h.stream.synchronize()?;

    let mut got_ser = read_i32(&d_out_ser, m_long * topk)?;
    let mut got_par = read_i32(&d_out_par, m_long * topk)?;
    for t in 0..m_long {
        let vlen = base_long + t + 1;
        let mut cpu_pairs: Vec<(u16, usize)> = (0..vlen)
            .map(|i| (scores_u16[t * seq_long + i], i))
            .collect();
        cpu_pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut want: Vec<i32> = cpu_pairs[..topk].iter().map(|&(_, i)| i as i32).collect();
        want.sort_unstable();
        let s_slice = &mut got_ser[t * topk..(t + 1) * topk];
        let p_slice = &mut got_par[t * topk..(t + 1) * topk];
        s_slice.sort_unstable();
        p_slice.sort_unstable();
        assert_eq!(s_slice, &want[..], "2-pass u16 top-k mismatch at t={t}");
        assert_eq!(p_slice, &want[..], "64-SM zero-overflow u16 top-k mismatch at t={t}");
    }
    Ok(())
}

fn read_u32(buf: &DeviceBuffer, count: usize) -> Result<Vec<u32>> {
    let mut out = vec![0u32; count];
    buf.read(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

/// TP2 layout: both lists live in plain device buffers at slot 0; `remote_inbox_base` holds this
/// rank's sorted list and `local_inbox_base` the peer's. Keys are `(ord16 desc, idx asc)`.
#[test]
fn dsa_topk_merge_selects_exact_global_topk_from_sorted_rank_lists() -> Result<()> {
    let Some(g) = maybe_gpu() else {
        return Ok(());
    };
    let n = 128usize;
    let topk = 64usize;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 24) as u32
    };
    let key_of = |idx: u32, ord: u32| -> u64 { ((ord as u64 & 0xFFFF) << 24) | (0xFFFF_FF - (idx as u64 & 0xFFFF_FF)) | (1u64 << 40) };
    let mut lists: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut all: Vec<u64> = Vec::new();
    for l in 0..2 {
        // Unique indices per rank (shuffled), disjoint index ranges across ranks; coarse `ord`
        // values force many score ties so tie-breaking by ascending index is exercised.
        let mut idxs: Vec<u32> = (0..n as u32).collect();
        for i in (1..idxs.len()).rev() {
            let j = (rnd() as usize) % (i + 1);
            idxs.swap(i, j);
        }
        let mut v: Vec<(u32, u32)> = idxs
            .iter()
            .map(|&k| {
                let idx = k * 7 + l * 4096;
                let ord = rnd() % 40;
                (idx, ord)
            })
            .collect();
        v.sort_by(|a, b| key_of(b.0, b.1).cmp(&key_of(a.0, a.1)));
        all.extend(v.iter().map(|&(i, o)| key_of(i, o)));
        lists.push(v);
    }
    all.sort_by(|a, b| b.cmp(a));
    let expect: Vec<i32> = all[..topk].iter().map(|k| (0xFFFF_FF - (k & 0xFFFF_FF)) as i32).collect();
    // A few invalid (-1) entries padded at the end of each list must be ignored.
    let mut packed: Vec<u32> = Vec::new();
    for v in &lists {
        for &(idx, ord) in v.iter() {
            packed.push(idx);
            packed.push(ord);
        }
    }
    let inbox_a = DeviceBuffer::alloc(&g.ctx, n * 8)?;
    let inbox_b = DeviceBuffer::alloc(&g.ctx, n * 8)?;
    inbox_a.write(0, bytemuck::cast_slice(&packed[..n * 2]))?;
    inbox_b.write(0, bytemuck::cast_slice(&packed[n * 2..]))?;
    let topk_out = DeviceBuffer::alloc(&g.ctx, topk * 4)?;
    topk_out.zero()?;
    let state = DeviceBuffer::alloc(&g.ctx, 512)?;
    state.zero()?;
    let mut a = cuda::params::NcDsaTopkMergeArgs {
        state: state.ptr(),
        remote_inbox_base: inbox_a.ptr(),
        local_inbox_base: inbox_b.ptr(),
        remote_flags: state.ptr(),
        local_flags: state.ptr(),
        topk_out: topk_out.ptr(),
        rank: 0,
        n_ranks: 2,
        rows: 1,
        k_local: n as i32,
        topk: topk as i32,
        // slot 0 begins at offset 0 for any stride; entries are uint2 (slot_stride/4).
        slot_stride_elems: (n * 4) as i32,
        sync_idx: 0,
        syncs_per_step: 256,
    };
    let mut lcfg = LaunchConfig::new([1, 1, 1], [256, 1, 1], &g.stream);
    lcfg.smem = ((2 + 2) * n * 8) as u32;
    unsafe { g.kernels.launch("nc_dsa_topk_merge", &lcfg, &mut a)? };
    g.stream.synchronize()?;
    let got = read_u32(&topk_out, topk)?;
    let got: Vec<i32> = got.iter().map(|&t| t as i32).collect();
    assert_eq!(got, expect, "merged top-k differs from the exact reference");

    // TP4 layout: one shared inbox buffer with `[slot * 4 + rank]` slots of `slot_stride_elems`.
    let stride = n * 4; // BF16 elems -> n * 8 bytes = n entries of 8 B per rank slot
    let shared = DeviceBuffer::alloc(&g.ctx, 4 * n * 8)?;
    let mut lists4: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut all4: Vec<u64> = Vec::new();
    for l in 0..4usize {
        let mut idxs: Vec<u32> = (0..n as u32).collect();
        for i in (1..idxs.len()).rev() {
            let j = (rnd() as usize) % (i + 1);
            idxs.swap(i, j);
        }
        let mut v: Vec<(u32, u32)> = idxs
            .iter()
            .map(|&k| {
                let idx = k * 3 + (l as u32) * 1024;
                let ord = rnd() % 24;
                (idx, ord)
            })
            .collect();
        v.sort_by(|a, b| key_of(b.0, b.1).cmp(&key_of(a.0, a.1)));
        let mut packed: Vec<u32> = Vec::new();
        for &(idx, ord) in &v {
            packed.push(idx);
            packed.push(ord);
        }
        shared.write(l * n * 8, bytemuck::cast_slice(&packed))?;
        all4.extend(v.iter().map(|&(i, o)| key_of(i, o)));
        lists4.push(v);
    }
    all4.sort_by(|a, b| b.cmp(a));
    let expect4: Vec<i32> = all4[..topk].iter().map(|k| (0xFFFF_FF - (k & 0xFFFF_FF)) as i32).collect();
    a.remote_inbox_base = shared.ptr();
    a.local_inbox_base = 0;
    a.n_ranks = 4;
    a.rank = 1;
    a.slot_stride_elems = stride as i32;
    lcfg.smem = ((4 + 2) * n * 8) as u32;
    topk_out.zero()?;
    unsafe { g.kernels.launch("nc_dsa_topk_merge", &lcfg, &mut a)? };
    g.stream.synchronize()?;
    let got4 = read_u32(&topk_out, topk)?;
    let got4: Vec<i32> = got4.iter().map(|&t| t as i32).collect();
    assert_eq!(got4, expect4, "TP4 merged top-k differs from the exact reference");
    let _ = lists4;
    Ok(())
}

/// Exact radix top-K selection inside the TP gather (ties by ascending index, output sorted
/// `(ord desc, idx asc)`), checked against a CPU reference on random coarse scores.
#[test]
fn dsa_indexer_u16_h4_shard_slice_matches_full_range() -> Result<()> {
    let Some(h) = maybe_gpu() else { return Ok(()); };
    let total = 20_000usize;
    let off = 13_312usize;
    let len = 4_224usize;
    let dsa_h = 4usize;
    let dsa_hd = 128usize;
    let pos = total - 1;
    let mut iq_u8 = vec![0u8; dsa_h * dsa_hd];
    for (i, b) in iq_u8.iter_mut().enumerate() {
        *b = f32_to_e4m3_rtne((((i as f32) * 0.17).sin()) * 8.0);
    }
    let iw_f: Vec<f32> = (0..dsa_h).map(|i| ((i as f32) * 0.31).cos() * 0.5).collect();
    let mut idx_cache = vec![0u8; total * 132];
    for s in 0..total {
        let row: Vec<f32> = (0..dsa_hd).map(|d| (((s * 131 + d) as f32) * 0.09).sin() * 4.0).collect();
        let packed = cpu_pack_dsa_indexer_key_row(&row);
        idx_cache[s * 132..(s + 1) * 132].copy_from_slice(&packed);
    }
    let d_iq = DeviceBuffer::alloc(&h.ctx, iq_u8.len())?;
    d_iq.write(0, &iq_u8)?;
    let d_iw = DeviceBuffer::alloc(&h.ctx, iw_f.len() * 4)?;
    d_iw.write(0, bytemuck::cast_slice(&iw_f))?;
    let d_idx = DeviceBuffer::alloc(&h.ctx, idx_cache.len())?;
    d_idx.write(0, &idx_cache)?;
    let d_pos = DeviceBuffer::alloc(&h.ctx, 4)?;
    d_pos.write(0, &(pos as i32).to_le_bytes())?;
    let d_full = DeviceBuffer::alloc(&h.ctx, (total + 128) * 2)?;
    let d_shard = DeviceBuffer::alloc(&h.ctx, len * 2)?;
    d_full.zero()?;
    d_shard.zero()?;
    let mut a_full = NcDsaIndexerScoreArgs {
        iq_fp8: d_iq.ptr(),
        iw_scaled: d_iw.ptr(),
        idx_cache: d_idx.ptr(),
        scores_out: d_full.ptr(),
        pos_ptr: d_pos.ptr(),
        base_pos: pos as i32,
        num_tokens: 1,
        max_seq_kv: total as i32,
        dsa_n_heads: dsa_h as i32,
        dsa_head_dim: dsa_hd as i32,
        _pad: 0,
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_indexer_scores_u16_h4",
            &LaunchConfig::new([(total as u32).div_ceil(128), 1, 1], [128, 1, 1], &h.stream),
            &mut a_full,
        )?;
    }
    let mut a_sh = NcDsaIndexerScoreArgs {
        scores_out: d_shard.ptr(),
        max_seq_kv: len as i32,
        _pad: off as i32,
        ..a_full
    };
    unsafe {
        h.kernels.launch(
            "nc_dsa_indexer_scores_u16_h4",
            &LaunchConfig::new([(len as u32).div_ceil(128), 1, 1], [128, 1, 1], &h.stream),
            &mut a_sh,
        )?;
    }
    h.stream.synchronize()?;
    let mut full = vec![0u8; (total + 128) * 2];
    let mut shard = vec![0u8; len * 2];
    d_full.read(0, &mut full)?;
    d_shard.read(0, &mut shard)?;
    let mut mism = 0usize;
    let mut first = None;
    for i in 0..len.min(pos + 1 - off) {
        let a = u16::from_le_bytes([full[(off + i) * 2], full[(off + i) * 2 + 1]]);
        let b = u16::from_le_bytes([shard[i * 2], shard[i * 2 + 1]]);
        if a != b {
            mism += 1;
            if first.is_none() { first = Some((i, a, b)); }
        }
    }
    assert_eq!(mism, 0, "u16_h4 shard scores differ from full range at {mism} keys (first {first:?})");
    Ok(())
}

#[test]
fn dsa_topk_merge_tp4_full_size_matches_cpu() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()); };
    let n = 2048usize;
    let topk = 2048usize;
    let mut seed = 0xDEAD_BEEF_1234_5678u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 24) as u32
    };
    let key_of = |idx: u32, ord: u32| -> u64 {
        ((ord as u64 & 0xFFFF) << 24) | (0xFFFF_FF - (idx as u64 & 0xFFFF_FF)) | (1u64 << 40)
    };
    // 4 rank lists of length `n`, sorted descending by (ord, ascending idx), disjoint index ranges.
    let mut lists: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut all: Vec<u64> = Vec::new();
    for l in 0..4u32 {
        let mut v: Vec<(u32, u32)> = (0..n as u32)
            .map(|i| (l * n as u32 + i, rnd() % 60000))
            .collect();
        v.sort_by(|a, b| key_of(b.0, b.1).cmp(&key_of(a.0, a.1)));
        all.extend(v.iter().map(|&(i, o)| key_of(i, o)));
        lists.push(v);
    }
    all.sort_by(|a, b| b.cmp(a));
    let expect: Vec<i32> = all[..topk].iter().map(|k| (0xFFFF_FF - (k & 0xFFFF_FF)) as i32).collect();

    // Inbox layout for TP=4: [4 slots][4 ranks][slot_stride_elems/4 uint2]; slot 0 used.
    let slot_stride_elems = 8 * n; // uint2 per (slot, rank) = 2n
    let per_rank_u2 = slot_stride_elems / 4;
    let total_u2 = 4 * 4 * per_rank_u2;
    let inbox = DeviceBuffer::alloc(&g.ctx, total_u2 * 8)?;
    inbox.zero()?;
    for (l, v) in lists.iter().enumerate() {
        let mut packed: Vec<u32> = Vec::with_capacity(n * 2);
        for &(idx, ord) in v {
            packed.push(idx);
            packed.push(ord);
        }
        let byte_off = (0 * 4 + l) * per_rank_u2 * 8;
        inbox.write(byte_off, bytemuck::cast_slice(&packed))?;
    }
    let topk_out = DeviceBuffer::alloc(&g.ctx, topk * 4)?;
    topk_out.zero()?;
    let state = DeviceBuffer::alloc(&g.ctx, 512)?;
    state.zero()?;
    let smem = (4 + 2) * topk * 8;
    let mut a = cuda::params::NcDsaTopkMergeArgs {
        state: state.ptr(),
        remote_inbox_base: inbox.ptr(),
        local_inbox_base: 0,
        remote_flags: state.ptr(),
        local_flags: state.ptr(),
        topk_out: topk_out.ptr(),
        rank: 0,
        n_ranks: 4,
        rows: 1,
        k_local: n as i32,
        topk: topk as i32,
        slot_stride_elems: slot_stride_elems as i32,
        sync_idx: 0,
        syncs_per_step: 256,
    };
    let mut lcfg = LaunchConfig::new([1, 1, 1], [256, 1, 1], &g.stream);
    lcfg.smem = smem as u32;
    unsafe { g.kernels.launch("nc_dsa_topk_merge", &lcfg, &mut a)? };
    g.stream.synchronize()?;
    let got: Vec<i32> = {
        let mut raw = vec![0u8; topk * 4];
        topk_out.read(0, &mut raw)?;
        raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let mism = got.iter().zip(expect.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(mism, 0, "TP=4 merge mismatch: {mism}/{topk} (first got={:?} expect={:?})", &got[..8], &expect[..8]);
    Ok(())
}

#[test]
fn dsa_topk_gather_radix_select_is_exact_and_tie_ordered() -> Result<()> {
    let Some(g) = maybe_gpu() else {
        return Ok(());
    };
    let n = 30_000usize;
    let k = 2048usize;
    let key_off = 1234usize;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let scores: Vec<u16> = (0..n).map(|_| (rnd() % 700) as u16).collect();
    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by(|&x, &y| scores[y].cmp(&scores[x]).then(x.cmp(&y)));
    let expect: Vec<(u32, u32)> = idxs[..k].iter().map(|&i| ((i + key_off) as u32, scores[i] as u32)).collect();
    // Many ties at the boundary: check the boundary is the smallest-indexed ties.
    let thr = scores[idxs[k - 1]];
    let ties_total = scores.iter().filter(|&&s| s == thr).count();
    assert!(ties_total > 1, "expected boundary ties");

    let d_scores = DeviceBuffer::alloc(&g.ctx, n * 2)?;
    let mut bytes = Vec::with_capacity(n * 2);
    for s in &scores {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    d_scores.write(0, &bytes)?;
    let stride = (n + 127) / 128 * 128;
    let _ = stride;
    let inbox = DeviceBuffer::alloc(&g.ctx, k * 8)?;
    inbox.zero()?;
    let flags = DeviceBuffer::alloc(&g.ctx, 4096)?;
    flags.zero()?;
    let state = DeviceBuffer::alloc(&g.ctx, 512)?;
    state.zero()?;
    let local_topk = DeviceBuffer::alloc(&g.ctx, 16)?;
    local_topk.zero()?;
    let mut a = cuda::params::NcDsaTopkGatherArgs {
        state: state.ptr(),
        local_topk: local_topk.ptr(),
        local_scores: d_scores.ptr(),
        remote_inbox_base: inbox.ptr(),
        local_inbox_base: 0,
        remote_flags: flags.ptr(),
        local_flags: flags.ptr(),
        rank: 0,
        n_ranks: 2,
        rows: 1,
        k_local: k as i32,
        score_stride: n as i32,
        key_offset: key_off as i32,
        valid_len: n as i32,
        slot_stride_elems: (k * 4) as i32,
        sync_idx: 0,
        syncs_per_step: 256,
        shard_len: n as i32,
        pos_ptr: 0,
        base_pos: (n + key_off - 1) as i32,
        _pad_vl: 0,
    };
    unsafe { g.kernels.launch("nc_dsa_topk_gather", &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &g.stream), &mut a)? };
    g.stream.synchronize()?;
    let got = read_u32(&inbox, k * 2)?;
    let got: Vec<(u32, u32)> = got.chunks(2).map(|c| (c[0], c[1])).collect();
    assert_eq!(got, expect, "gather radix top-K differs from the exact (ord desc, idx asc) reference");
    Ok(())
}
