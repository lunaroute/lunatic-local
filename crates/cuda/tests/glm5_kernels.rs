//! Per-operator CUDA kernel parity tests for GLM-5.3-Flash (`glm5_ops.cu`) against CPU reference math.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{
    Glm5ClampedSwigluArgs, Glm5DsaScoreTopkArgs, Glm5KdaConvArgs, Glm5KdaForgetArgs,
    Glm5KdaOutNormArgs, Glm5KdaRecurArgs, Glm5KpoolCompressArgs, Glm5MhcCombineArgs,
    Glm5MhcHeadArgs, Glm5MhcPrepArgs, Glm5MlaAbsorbArgs, Glm5MlaAttnArgs, Glm5MoeRouterArgs,
};
use cuda::runtime::{
    Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream,
};
use half::bf16;

struct GpuHandle {
    ctx: Context,
    stream: Stream,
    kernels: Kernels,
}

fn maybe_gpu() -> Option<GpuHandle> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let dev = Device::get(0).ok()?;
    let sm = Sm::from_cc(dev.compute_capability().ok()?);
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, sm) {
        Ok(kernels) => kernels,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA kernels required: {e}"),
        Err(_) => return None,
    };
    Some(GpuHandle { ctx, stream, kernels })
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn upload_bytes(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.len().max(4))?;
    if !bytes.is_empty() {
        b.write(0, bytes)?;
    }
    Ok(b)
}

fn alloc_zeroed(ctx: &Context, bytes: usize) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.max(4))?;
    b.zero()?;
    Ok(b)
}

fn launch_1d<A: cuda::params::KernelArgs>(
    g: &GpuHandle,
    name: &str,
    grid_x: u32,
    block_x: u32,
    mut args: A,
) -> Result<()> {
    let cfg = LaunchConfig::new([grid_x, 1, 1], [block_x, 1, 1], &g.stream);
    unsafe { g.kernels.launch(name, &cfg, &mut args) }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    b
}

fn bf16_round(vals: &[f32]) -> Vec<f32> {
    vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn glm5_mhc_prep_combine_and_head_parity() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()) };
    let t = 3usize;
    let d = 128usize;
    let hc = 4usize;
    let hc_eps = 1e-6f32;
    let rms_eps = 1e-5f32;
    let sinkhorn_iters = 20usize;

    let streams_f = bf16_round(&det_vec(t * hc * d, 11, 0.5));
    let fn_w = det_vec(24 * hc * d, 12, 0.05);
    let base = det_vec(24, 13, 0.3);
    let scale = vec![0.5f32, 0.4, 0.6];
    let ln_w = bf16_round(&det_vec(d, 14, 1.0));
    let sub_out_f = bf16_round(&det_vec(t * d, 15, 0.4));

    // CPU reference: Sinkhorn-20 (col norm first, then 19x row-then-col) and comb.T @ residual
    let mut ref_post = vec![0.0f32; t * hc];
    let mut ref_comb = vec![0.0f32; t * hc * hc];
    let mut ref_normed = vec![0.0f32; t * d];
    let mut ref_streams = streams_f.clone();

    for tok in 0..t {
        let s_off = tok * hc * d;
        let flat = &streams_f[s_off..s_off + hc * d];
        let ss: f32 = flat.iter().map(|&v| v * v).sum::<f32>() / ((hc * d) as f32);
        let inv = 1.0 / (ss + rms_eps).sqrt();
        let normed_flat: Vec<f32> = flat.iter().map(|&v| v * inv).collect();

        let mut proj = [0.0f32; 24];
        for r in 0..24 {
            let mut acc = 0.0f32;
            for c in 0..hc * d {
                acc += normed_flat[c] * fn_w[r * hc * d + c];
            }
            proj[r] = acc;
        }
        let mut pre = [0.0f32; 4];
        let mut post = [0.0f32; 4];
        for i in 0..4 {
            pre[i] = 1.0 / (1.0 + (-(proj[i] * scale[0] + base[i])).exp()) + hc_eps;
            post[i] = 2.0 / (1.0 + (-(proj[4 + i] * scale[1] + base[4 + i])).exp());
            ref_post[tok * 4 + i] = post[i];
        }
        // softmax over last dim (rows of 4x4) + hc_eps
        let mut comb = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let mut mx = f32::NEG_INFINITY;
            for c in 0..4 {
                let v = proj[8 + r * 4 + c] * scale[2] + base[8 + r * 4 + c];
                comb[r][c] = v;
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0.0f32;
            for c in 0..4 {
                comb[r][c] = (comb[r][c] - mx).exp();
                sum += comb[r][c];
            }
            for c in 0..4 {
                comb[r][c] = comb[r][c] / sum + hc_eps;
            }
        }
        // Sinkhorn: col norm first, then 19x (row norm, col norm)
        for c in 0..4 {
            let s: f32 = (0..4).map(|r| comb[r][c]).sum();
            for r in 0..4 {
                comb[r][c] /= s + hc_eps;
            }
        }
        for _ in 0..(sinkhorn_iters - 1) {
            for r in 0..4 {
                let s: f32 = (0..4).map(|c| comb[r][c]).sum();
                for c in 0..4 {
                    comb[r][c] /= s + hc_eps;
                }
            }
            for c in 0..4 {
                let s: f32 = (0..4).map(|r| comb[r][c]).sum();
                for r in 0..4 {
                    comb[r][c] /= s + hc_eps;
                }
            }
        }
        for r in 0..4 {
            for c in 0..4 {
                ref_comb[tok * 16 + r * 4 + c] = comb[r][c];
            }
        }
        // Collapse + RMSNorm
        let mut collapsed = vec![0.0f32; d];
        for j in 0..d {
            let mut acc = 0.0f32;
            for s in 0..4 {
                acc += pre[s] * flat[s * d + j];
            }
            collapsed[j] = bf16::from_f32(acc).to_f32();
        }
        let css: f32 = collapsed.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let cinv = 1.0 / (css + rms_eps).sqrt();
        for j in 0..d {
            ref_normed[tok * d + j] = bf16::from_f32(collapsed[j] * cinv).to_f32() * ln_w[j];
        }
        // Combine: x'[s] = post[s] * sub_out + sum_r comb[r, s] * x[r]
        for s in 0..4 {
            for j in 0..d {
                let mut acc = post[s] * sub_out_f[tok * d + j];
                for r in 0..4 {
                    acc += comb[r][s] * flat[r * d + j];
                }
                ref_streams[s_off + s * d + j] = acc;
            }
        }
    }

    let d_streams = upload_bytes(&g.ctx, &bf16_bytes(&streams_f))?;
    let d_fn = upload_bytes(&g.ctx, bytemuck::cast_slice(&fn_w))?;
    let d_base = upload_bytes(&g.ctx, bytemuck::cast_slice(&base))?;
    let d_scale = upload_bytes(&g.ctx, bytemuck::cast_slice(&scale))?;
    let d_ln = upload_bytes(&g.ctx, &bf16_bytes(&ln_w))?;
    let d_sub = upload_bytes(&g.ctx, &bf16_bytes(&sub_out_f))?;
    let d_post = DeviceBuffer::alloc(&g.ctx, t * 4 * 4)?;
    let d_comb = DeviceBuffer::alloc(&g.ctx, t * 16 * 4)?;
    let d_normed = DeviceBuffer::alloc(&g.ctx, t * d * 2)?;

    launch_1d(
        &g,
        "glm5_mhc_prep_f32",
        t as u32,
        256,
        Glm5MhcPrepArgs {
            streams: d_streams.ptr(),
            fn_w: d_fn.ptr(),
            base: d_base.ptr(),
            scale: d_scale.ptr(),
            ln_w: d_ln.ptr(),
            post_out: d_post.ptr(),
            comb_out: d_comb.ptr(),
            normed_out: d_normed.ptr(),
            num_tokens: t as i32,
            dim: d as i32,
            sinkhorn_iters: sinkhorn_iters as i32,
            _pad: 0,
            hc_eps,
            rms_eps,
        },
    )?;

    launch_1d(
        &g,
        "glm5_mhc_combine_bf16",
        t as u32,
        256,
        Glm5MhcCombineArgs {
            streams: d_streams.ptr(),
            sub_out: d_sub.ptr(),
            post: d_post.ptr(),
            comb: d_comb.ptr(),
            num_tokens: t as i32,
            dim: d as i32,
        },
    )?;

    let d_head_out = DeviceBuffer::alloc(&g.ctx, t * d * 2)?;
    launch_1d(
        &g,
        "glm5_mhc_head_mean_rmsnorm",
        t as u32,
        256,
        Glm5MhcHeadArgs {
            streams: d_streams.ptr(),
            norm_w: d_ln.ptr(),
            out: d_head_out.ptr(),
            num_tokens: t as i32,
            dim: d as i32,
            eps: rms_eps,
            _pad: 0,
        },
    )?;
    g.stream.synchronize()?;

    let got_post = read_f32(&d_post, t * 4)?;
    let got_comb = read_f32(&d_comb, t * 16)?;
    let got_normed = read_bf16_as_f32(&d_normed, t * d)?;
    let got_streams = read_bf16_as_f32(&d_streams, t * hc * d)?;
    let got_head = read_bf16_as_f32(&d_head_out, t * d)?;

    let d_post_err = max_abs_diff(&got_post, &ref_post);
    let d_comb_err = max_abs_diff(&got_comb, &ref_comb);
    let d_norm_err = max_abs_diff(&got_normed, &ref_normed);
    let d_str_err = max_abs_diff(&got_streams, &ref_streams);
    assert!(d_post_err < 1e-4, "post err {d_post_err}");
    assert!(d_comb_err < 1e-4, "comb err {d_comb_err}");
    assert!(d_norm_err < 2e-2, "normed err {d_norm_err}");
    assert!(d_str_err < 2e-2, "streams err {d_str_err}");

    // Check head mean + RMSNorm
    let mut ref_head = vec![0.0f32; t * d];
    for tok in 0..t {
        let mut mean = vec![0.0f32; d];
        for j in 0..d {
            mean[j] = (0..4).map(|s| got_streams[tok * 4 * d + s * d + j]).sum::<f32>() * 0.25;
        }
        let ss: f32 = mean.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0 / (ss + rms_eps).sqrt();
        for j in 0..d {
            ref_head[tok * d + j] = mean[j] * inv * ln_w[j];
        }
    }
    assert!(max_abs_diff(&got_head, &ref_head) < 5e-3);
    Ok(())
}

#[test]
fn glm5_kda_conv_forget_recur_and_out_norm_parity() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()) };
    let t = 5usize;
    let h = 2usize;
    let hd = 128usize;
    let qkv = h * hd;
    let eps = 1e-5f32;
    let lb = -5.0f32;

    let q_in = bf16_round(&det_vec(t * qkv, 21, 0.5));
    let k_in = bf16_round(&det_vec(t * qkv, 22, 0.5));
    let v_in = bf16_round(&det_vec(t * qkv, 23, 0.5));
    let conv_w = det_vec(3 * qkv * 4, 24, 0.3);
    let fb_in = bf16_round(&det_vec(t * qkv, 25, 0.5));
    let dt_bias = det_vec(qkv, 26, 0.3);
    let a_log = det_vec(h, 27, 0.5);
    let b_in = bf16_round(&det_vec(t * h, 28, 0.5));
    let gate_in = bf16_round(&det_vec(t * qkv, 29, 0.5));
    let o_norm_w = det_vec(hd, 30, 1.0);

    // CPU reference
    let mut ref_conv_state = vec![0.0f32; 3 * qkv * 3];
    let mut ref_q = vec![0.0f32; t * qkv];
    let mut ref_k = vec![0.0f32; t * qkv];
    let mut ref_v = vec![0.0f32; t * qkv];
    for tok in 0..t {
        for part in 0..3 {
            let src = match part {
                0 => &q_in,
                1 => &k_in,
                _ => &v_in,
            };
            let dst = match part {
                0 => &mut ref_q,
                1 => &mut ref_k,
                _ => &mut ref_v,
            };
            for c in 0..qkv {
                let ch = part * qkv + c;
                let x = src[tok * qkv + c];
                let w = &conv_w[ch * 4..ch * 4 + 4];
                let st = &mut ref_conv_state[ch * 3..ch * 3 + 3];
                let acc = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3];
                st[0] = st[1];
                st[1] = st[2];
                st[2] = x;
                dst[tok * qkv + c] = acc / (1.0 + (-acc).exp()); // SiLU
            }
        }
    }

    let mut ref_g = vec![0.0f32; t * qkv];
    let mut ref_beta = vec![0.0f32; t * h];
    for tok in 0..t {
        for hi in 0..h {
            ref_beta[tok * h + hi] = 1.0 / (1.0 + (-b_in[tok * h + hi]).exp());
            let decay = a_log[hi].exp();
            for j in 0..hd {
                let idx = hi * hd + j;
                let raw = fb_in[tok * qkv + idx] + dt_bias[idx];
                ref_g[tok * qkv + idx] = lb / (1.0 + (-(decay * raw)).exp());
            }
        }
    }

    let mut ref_state = vec![0.0f32; h * hd * hd];
    let mut ref_out = vec![0.0f32; t * qkv];
    let scale = 1.0 / (hd as f32).sqrt();
    for tok in 0..t {
        for hi in 0..h {
            let off = tok * qkv + hi * hd;
            let mut qh = ref_q[off..off + hd].to_vec();
            let mut kh = ref_k[off..off + hd].to_vec();
            let vh = &ref_v[off..off + hd];
            let gh = &ref_g[off..off + hd];
            let qn = (qh.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
            let kn = (kh.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
            for j in 0..hd {
                qh[j] = (qh[j] / qn) * scale;
                kh[j] /= kn;
            }
            let beta = ref_beta[tok * h + hi];
            let s = &mut ref_state[hi * hd * hd..(hi + 1) * hd * hd];
            // Per-k_dim decay: S[k, v] *= exp(g[k])
            for k in 0..hd {
                let e = gh[k].exp();
                for v in 0..hd {
                    s[k * hd + v] *= e;
                }
            }
            let mut delta = vec![0.0f32; hd];
            for v in 0..hd {
                let mut kv_mem = 0.0f32;
                for k in 0..hd {
                    kv_mem += s[k * hd + v] * kh[k];
                }
                delta[v] = (vh[v] - kv_mem) * beta;
            }
            for k in 0..hd {
                for v in 0..hd {
                    s[k * hd + v] += kh[k] * delta[v];
                }
            }
            for v in 0..hd {
                let mut acc = 0.0f32;
                for k in 0..hd {
                    acc += s[k * hd + v] * qh[k];
                }
                ref_out[off + v] = acc;
            }
        }
    }

    let mut ref_gated = vec![0.0f32; t * qkv];
    for tok in 0..t {
        for hi in 0..h {
            let off = tok * qkv + hi * hd;
            let ss = ref_out[off..off + hd].iter().map(|&v| v * v).sum::<f32>() / (hd as f32);
            let inv = 1.0 / (ss + eps).sqrt();
            for j in 0..hd {
                let sig = 1.0 / (1.0 + (-gate_in[off + j]).exp());
                ref_gated[off + j] = ref_out[off + j] * inv * o_norm_w[j] * sig;
            }
        }
    }

    // GPU execution
    let d_qin = upload_bytes(&g.ctx, &bf16_bytes(&q_in))?;
    let d_kin = upload_bytes(&g.ctx, &bf16_bytes(&k_in))?;
    let d_vin = upload_bytes(&g.ctx, &bf16_bytes(&v_in))?;
    let d_cw = upload_bytes(&g.ctx, bytemuck::cast_slice(&conv_w))?;
    let d_cst = alloc_zeroed(&g.ctx, 3 * qkv * 3 * 4)?;
    let d_qout = DeviceBuffer::alloc(&g.ctx, t * qkv * 4)?;
    let d_kout = DeviceBuffer::alloc(&g.ctx, t * qkv * 4)?;
    let d_vout = DeviceBuffer::alloc(&g.ctx, t * qkv * 4)?;

    launch_1d(
        &g,
        "glm5_kda_conv_silu",
        ((3 * qkv) as u32).div_ceil(256),
        256,
        Glm5KdaConvArgs {
            q_in: d_qin.ptr(),
            k_in: d_kin.ptr(),
            v_in: d_vin.ptr(),
            conv_w: d_cw.ptr(),
            conv_state: d_cst.ptr(),
            q_out: d_qout.ptr(),
            k_out: d_kout.ptr(),
            v_out: d_vout.ptr(),
            num_tokens: t as i32,
            qkv_local: qkv as i32,
        },
    )?;

    let d_fb = upload_bytes(&g.ctx, &bf16_bytes(&fb_in))?;
    let d_dt = upload_bytes(&g.ctx, bytemuck::cast_slice(&dt_bias))?;
    let d_alog = upload_bytes(&g.ctx, bytemuck::cast_slice(&a_log))?;
    let d_bin = upload_bytes(&g.ctx, &bf16_bytes(&b_in))?;
    let d_gout = DeviceBuffer::alloc(&g.ctx, t * qkv * 4)?;
    let d_bout = DeviceBuffer::alloc(&g.ctx, t * h * 4)?;

    launch_1d(
        &g,
        "glm5_kda_forget_gate",
        (t * h) as u32,
        hd as u32,
        Glm5KdaForgetArgs {
            fb_in: d_fb.ptr(),
            dt_bias: d_dt.ptr(),
            a_log: d_alog.ptr(),
            b_in: d_bin.ptr(),
            g_out: d_gout.ptr(),
            beta_out: d_bout.ptr(),
            num_tokens: t as i32,
            n_heads: h as i32,
            head_dim: hd as i32,
            lower_bound: lb,
        },
    )?;

    let d_state = alloc_zeroed(&g.ctx, h * hd * hd * 4)?;
    let d_rout = DeviceBuffer::alloc(&g.ctx, t * qkv * 4)?;
    launch_1d(
        &g,
        "glm5_kda_prefill",
        h as u32,
        hd as u32,
        Glm5KdaRecurArgs {
            q: d_qout.ptr(),
            k: d_kout.ptr(),
            v: d_vout.ptr(),
            g: d_gout.ptr(),
            beta: d_bout.ptr(),
            state: d_state.ptr(),
            out: d_rout.ptr(),
            num_tokens: t as i32,
            n_heads: h as i32,
            head_dim: hd as i32,
            _pad: 0,
        },
    )?;

    let d_gate = upload_bytes(&g.ctx, &bf16_bytes(&gate_in))?;
    let d_onw = upload_bytes(&g.ctx, bytemuck::cast_slice(&o_norm_w))?;
    let d_gated = DeviceBuffer::alloc(&g.ctx, t * qkv * 2)?;
    launch_1d(
        &g,
        "glm5_kda_out_norm_gate",
        (t * h) as u32,
        hd as u32,
        Glm5KdaOutNormArgs {
            x: d_rout.ptr(),
            gate: d_gate.ptr(),
            norm_w: d_onw.ptr(),
            out: d_gated.ptr(),
            num_tokens: t as i32,
            n_heads: h as i32,
            head_dim: hd as i32,
            eps,
        },
    )?;
    g.stream.synchronize()?;

    assert!(max_abs_diff(&read_f32(&d_qout, t * qkv)?, &ref_q) < 1e-4);
    assert!(max_abs_diff(&read_f32(&d_gout, t * qkv)?, &ref_g) < 1e-4);
    assert!(max_abs_diff(&read_f32(&d_rout, t * qkv)?, &ref_out) < 1e-4);
    assert!(max_abs_diff(&read_f32(&d_state, h * hd * hd)?, &ref_state) < 1e-4);
    assert!(max_abs_diff(&read_bf16_as_f32(&d_gated, t * qkv)?, &ref_gated) < 5e-3);
    Ok(())
}

#[test]
fn glm5_kpool_compression_and_mla_attention_parity() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()) };
    // Test chunked kpool=4 compression across chunks of 3 + 2 + 4 = 9 tokens (2 complete groups + 1 tail token)
    let hd = 128usize;
    let total = 9usize;
    let k_all = bf16_round(&det_vec(total * hd, 41, 0.5));
    let g_all = bf16_round(&det_vec(total * hd, 42, 0.5));
    let ape = det_vec(4 * hd, 43, 0.2);

    // CPU ref for 2 complete groups [0..4) and [4..8)
    let mut ref_pool = vec![0.0f32; 2 * hd];
    for grp in 0..2 {
        for j in 0..hd {
            let mut logits = [0.0f32; 4];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..4 {
                logits[i] = g_all[(grp * 4 + i) * hd + j] + ape[i * hd + j];
                if logits[i] > mx {
                    mx = logits[i];
                }
            }
            let mut sum = 0.0f32;
            for i in 0..4 {
                logits[i] = (logits[i] - mx).exp();
                sum += logits[i];
            }
            let mut acc = 0.0f32;
            for i in 0..4 {
                acc += (logits[i] / sum) * k_all[(grp * 4 + i) * hd + j];
            }
            ref_pool[grp * hd + j] = acc;
        }
    }

    let d_ape = upload_bytes(&g.ctx, bytemuck::cast_slice(&ape))?;
    let d_tail_k = alloc_zeroed(&g.ctx, 3 * hd * 4)?;
    let d_tail_g = alloc_zeroed(&g.ctx, 3 * hd * 4)?;
    let d_pool = alloc_zeroed(&g.ctx, 4 * hd * 2)?;

    let mut pos = 0usize;
    for &chunk in &[3usize, 2, 4] {
        let dk = upload_bytes(&g.ctx, &bf16_bytes(&k_all[pos * hd..(pos + chunk) * hd]))?;
        let dg = upload_bytes(&g.ctx, &bf16_bytes(&g_all[pos * hd..(pos + chunk) * hd]))?;
        launch_1d(
            &g,
            "glm5_dsa_kpool_compress",
            1,
            hd as u32,
            Glm5KpoolCompressArgs {
                k_in: dk.ptr(),
                gate_in: dg.ptr(),
                ape: d_ape.ptr(),
                tail_k: d_tail_k.ptr(),
                tail_g: d_tail_g.ptr(),
                k_pool: d_pool.ptr(),
                pos_ptr: 0,
                start_pos: pos as i32,
                num_tokens: chunk as i32,
                head_dim: hd as i32,
                _pad: 0,
            },
        )?;
        g.stream.synchronize()?;
        pos += chunk;
    }
    let got_pool = read_bf16_as_f32(&d_pool, 2 * hd)?;
    assert!(max_abs_diff(&got_pool, &ref_pool) < 5e-3);

    // Test DSA score + topk (topk_tokens = 4 -> 1 group + 1 tail token = 5 selected tokens)
    let q_idx = bf16_round(&det_vec(32 * hd, 44, 0.5));
    let w_idx = bf16_round(&det_vec(32, 45, 0.5));
    let d_qidx = upload_bytes(&g.ctx, &bf16_bytes(&q_idx))?;
    let d_widx = upload_bytes(&g.ctx, &bf16_bytes(&w_idx))?;
    let d_scores = DeviceBuffer::alloc(&g.ctx, 4 * 4)?;
    let d_topk = DeviceBuffer::alloc(&g.ctx, 8 * 4)?;
    let d_cnt = DeviceBuffer::alloc(&g.ctx, 4)?;
    launch_1d(
        &g,
        "glm5_dsa_score_topk",
        1,
        256,
        Glm5DsaScoreTopkArgs {
            q_idx: d_qidx.ptr(),
            weights_in: d_widx.ptr(),
            k_pool: d_pool.ptr(),
            scores_scratch: d_scores.ptr(),
            topk_out: d_topk.ptr(),
            sel_counts: d_cnt.ptr(),
            pos_ptr: 0,
            start_pos: 8,
            num_tokens: 1,
            n_heads: 32,
            head_dim: hd as i32,
            topk_tokens: 4,
            max_groups: 4,
            always_select_tail: 1,
            _pad: 0,
        },
    )?;
    g.stream.synchronize()?;
    let cnt = read_i32(&d_cnt, 1)?[0];
    let sel = read_i32(&d_topk, cnt as usize)?;
    assert_eq!(cnt, 5, "1 top group (4 tokens) + 1 tail token = 5");
    assert!(sel.contains(&8), "tail token 8 must always be selected");

    // Test NoPE MLA absorb + decode MQA + project_v
    let nh = 2usize;
    let q_dim = 32usize;
    let kv_rank = 64usize;
    let q_nope = bf16_round(&det_vec(nh * q_dim, 51, 0.5));
    let w_uk = bf16_round(&det_vec(nh * kv_rank * q_dim, 52, 0.2));
    let c_kv = bf16_round(&det_vec(9 * kv_rank, 53, 0.4));
    let w_uv = bf16_round(&det_vec(nh * q_dim * kv_rank, 54, 0.2));

    let d_qn = upload_bytes(&g.ctx, &bf16_bytes(&q_nope))?;
    let d_wuk = upload_bytes(&g.ctx, &bf16_bytes(&w_uk))?;
    let d_qabs = DeviceBuffer::alloc(&g.ctx, nh * kv_rank * 2)?;
    let d_ckv = upload_bytes(&g.ctx, &bf16_bytes(&c_kv))?;
    let d_olat = DeviceBuffer::alloc(&g.ctx, nh * kv_rank * 2)?;
    let d_wuv = upload_bytes(&g.ctx, &bf16_bytes(&w_uv))?;
    let d_ohead = DeviceBuffer::alloc(&g.ctx, nh * q_dim * 2)?;

    launch_1d(
        &g,
        "glm5_mla_absorb_q",
        (nh * kv_rank) as u32,
        32,
        Glm5MlaAbsorbArgs {
            inp: d_qn.ptr(),
            w: d_wuk.ptr(),
            out: d_qabs.ptr(),
            num_tokens: 1,
            n_heads: nh as i32,
            in_dim: q_dim as i32,
            out_dim: kv_rank as i32,
        },
    )?;
    launch_1d(
        &g,
        "glm5_mla_decode_mqa",
        nh as u32,
        128,
        Glm5MlaAttnArgs {
            q_abs: d_qabs.ptr(),
            c_kv: d_ckv.ptr(),
            topk_idx: d_topk.ptr(),
            sel_counts: d_cnt.ptr(),
            out_lat: d_olat.ptr(),
            pos_ptr: 0,
            start_pos: 8,
            num_tokens: 1,
            n_heads: nh as i32,
            kv_rank: kv_rank as i32,
            max_sel: 8,
            scale: 1.0 / (q_dim as f32).sqrt(),
        },
    )?;
    launch_1d(
        &g,
        "glm5_mla_project_v",
        (nh * q_dim) as u32,
        32,
        Glm5MlaAbsorbArgs {
            inp: d_olat.ptr(),
            w: d_wuv.ptr(),
            out: d_ohead.ptr(),
            num_tokens: 1,
            n_heads: nh as i32,
            in_dim: kv_rank as i32,
            out_dim: q_dim as i32,
        },
    )?;
    g.stream.synchronize()?;

    // CPU ref for absorbed NoPE MLA over `sel`
    let mut ref_ohead = vec![0.0f32; nh * q_dim];
    let attn_scale = 1.0 / (q_dim as f32).sqrt();
    for hi in 0..nh {
        let mut qa = vec![0.0f32; kv_rank];
        for r in 0..kv_rank {
            let mut acc = 0.0f32;
            for j in 0..q_dim {
                acc += q_nope[hi * q_dim + j] * w_uk[(hi * kv_rank + r) * q_dim + j];
            }
            qa[r] = bf16::from_f32(acc).to_f32();
        }
        let mut scores = Vec::with_capacity(sel.len());
        let mut mx = f32::NEG_INFINITY;
        for &idx in &sel {
            let mut dot = 0.0f32;
            for r in 0..kv_rank {
                dot += qa[r] * c_kv[(idx as usize) * kv_rank + r];
            }
            let s = dot * attn_scale;
            scores.push(s);
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let mut ol = vec![0.0f32; kv_rank];
        for (&idx, &w) in sel.iter().zip(scores.iter()) {
            let p = w / sum;
            for r in 0..kv_rank {
                ol[r] += p * c_kv[(idx as usize) * kv_rank + r];
            }
        }
        for r in 0..kv_rank {
            ol[r] = bf16::from_f32(ol[r]).to_f32();
        }
        for j in 0..q_dim {
            let mut acc = 0.0f32;
            for r in 0..kv_rank {
                acc += ol[r] * w_uv[(hi * q_dim + j) * kv_rank + r];
            }
            ref_ohead[hi * q_dim + j] = acc;
        }
    }
    let got_ohead = read_bf16_as_f32(&d_ohead, nh * q_dim)?;
    assert!(max_abs_diff(&got_ohead, &ref_ohead) < 5e-3);
    Ok(())
}

#[test]
fn glm5_clamped_swiglu_and_moe_router_parity() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()) };
    // Clamped SwiGLU at extreme values [-15, 0, 5, 15]
    let gate_in = bf16_round(&[-15.0, -2.0, 0.0, 5.0, 10.0, 15.0, 20.0, -10.5]);
    let up_in = bf16_round(&[-15.0, 15.0, 3.0, -12.0, 8.0, 12.0, -20.0, 4.0]);
    let limit = 10.0f32;
    let ref_swi: Vec<f32> = gate_in
        .iter()
        .zip(up_in.iter())
        .map(|(&ga, &u)| {
            let gc = ga.min(limit);
            let uc = u.clamp(-limit, limit);
            (gc / (1.0 + (-gc).exp())) * uc
        })
        .collect();

    let d_g = upload_bytes(&g.ctx, &bf16_bytes(&gate_in))?;
    let d_u = upload_bytes(&g.ctx, &bf16_bytes(&up_in))?;
    let d_o = DeviceBuffer::alloc(&g.ctx, gate_in.len() * 2)?;
    launch_1d(
        &g,
        "glm5_clamped_swiglu",
        1,
        32,
        Glm5ClampedSwigluArgs {
            gate: d_g.ptr(),
            up: d_u.ptr(),
            out: d_o.ptr(),
            n_elems: gate_in.len() as i32,
            limit,
        },
    )?;

    // Sigmoid MoE router with e_score_correction_bias
    let n_exp = 288usize;
    let top_k = 8usize;
    let logits = det_vec(2 * n_exp, 61, 2.0);
    let bias = det_vec(n_exp, 62, 0.5);
    let d_logits = upload_bytes(&g.ctx, bytemuck::cast_slice(&logits))?;
    let d_bias = upload_bytes(&g.ctx, bytemuck::cast_slice(&bias))?;
    let d_tidx = DeviceBuffer::alloc(&g.ctx, 2 * top_k * 4)?;
    let d_tw = DeviceBuffer::alloc(&g.ctx, 2 * top_k * 4)?;
    launch_1d(
        &g,
        "glm5_moe_router_topk",
        2,
        256,
        Glm5MoeRouterArgs {
            logits: d_logits.ptr(),
            bias: d_bias.ptr(),
            topk_idx: d_tidx.ptr(),
            topk_w: d_tw.ptr(),
            num_tokens: 2,
            n_experts: n_exp as i32,
            top_k: top_k as i32,
            norm_topk_prob: 1,
            scaling_factor: 2.5,
            _pad: 0,
        },
    )?;
    g.stream.synchronize()?;

    let got_swi = read_bf16_as_f32(&d_o, gate_in.len())?;
    assert!(max_abs_diff(&got_swi, &ref_swi) < 0.1);

    let got_idx = read_i32(&d_tidx, 2 * top_k)?;
    let got_w = read_f32(&d_tw, 2 * top_k)?;
    for tok in 0..2 {
        let mut scored: Vec<(usize, f32, f32)> = (0..n_exp)
            .map(|e| {
                let s = 1.0 / (1.0 + (-logits[tok * n_exp + e]).exp());
                (e, s + bias[e], s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top = &scored[..top_k];
        let denom: f32 = top.iter().map(|x| x.2).sum::<f32>() + 1e-20;
        let sum_w: f32 = got_w[tok * top_k..(tok + 1) * top_k].iter().sum();
        assert!((sum_w - 2.5).abs() < 1e-4, "sum_w={sum_w}");
        for k in 0..top_k {
            assert_eq!(got_idx[tok * top_k + k] as usize, top[k].0);
            let want_w = (top[k].2 / denom) * 2.5;
            assert!((got_w[tok * top_k + k] - want_w).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn glm5_qsc_bf16_nvfp4_and_moe_dot_parity() -> Result<()> {
    let Some(g) = maybe_gpu() else { return Ok(()) };
    use cuda::params::{Glm5MoeDownArgs, Glm5MoeGateUpArgs};
    use cuda::qsc_cuda::QscLinear;
    use quant::Canonical;

    // 1. Test QscLinear Canonical::Bf16 (m=1 mode=0 bf16, m=1 mode=1 f32)
    let rows = 64usize;
    let cols = 128usize;
    let w_f = bf16_round(&det_vec(rows * cols, 101, 0.3));
    let x_f = bf16_round(&det_vec(8 * cols, 102, 0.4));
    let q_bf16 = QscLinear::from_host_streams(&g.ctx, Canonical::Bf16, &bf16_bytes(&w_f), &[], rows, cols, None)?;
    let d_x = upload_bytes(&g.ctx, &bf16_bytes(&x_f))?;
    let d_out_bf16 = DeviceBuffer::alloc(&g.ctx, 8 * rows * 2)?;
    let d_out_f32 = DeviceBuffer::alloc(&g.ctx, rows * 4)?;
    let d_sk = DeviceBuffer::alloc(&g.ctx, 4 * 1024 * 1024)?;

    q_bf16.launch_prequant_ex(&g.kernels, &g.stream, d_x.ptr(), 0, 0, d_out_bf16.ptr(), 1, 0, 0.0, 0, Some((d_sk.ptr(), d_sk.len())))?;
    q_bf16.launch_prequant_ex(&g.kernels, &g.stream, d_x.ptr(), 0, 0, d_out_f32.ptr(), 1, 1, 0.0, 0, Some((d_sk.ptr(), d_sk.len())))?;
    g.stream.synchronize()?;

    let mut ref_m1 = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += x_f[c] * w_f[r * cols + c];
        }
        ref_m1[r] = acc;
    }
    let got_m1_bf16 = read_bf16_as_f32(&d_out_bf16, rows)?;
    let got_m1_f32 = read_f32(&d_out_f32, rows)?;
    let e0 = max_abs_diff(&got_m1_bf16, &ref_m1);
    let e1 = max_abs_diff(&got_m1_f32, &ref_m1);
    assert!(e0 < 2e-2, "QscLinear Bf16 m=1 mode=0 err {e0}");
    assert!(e1 < 1e-3, "QscLinear Bf16 m=1 mode=1 err {e1}");

    // 2. Test QscLinear Canonical::Nvfp4 + enable_nvfp4_rep_sm120 with scale_2 = 5e-5
    let scale_2 = 5.23e-5f32;
    let mut w_raw = vec![0u8; rows * (cols / 2)];
    let mut s_raw = vec![0u8; rows * (cols / 16)];
    for (i, b) in w_raw.iter_mut().enumerate() {
        *b = (((i * 7 + 3) % 16) as u8) | ((((i * 11 + 5) % 16) as u8) << 4);
    }
    for (i, b) in s_raw.iter_mut().enumerate() {
        *b = ((5 + (i % 6)) as u8) << 3 | ((i % 7) as u8);
    }
    let lut: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let fp8_to_f32 = |bits: u8| -> f32 {
        let e = ((bits >> 3) & 15) as i32;
        let m = (bits & 7) as f32;
        let v = if e == 0 { m * 2.0f32.powi(-9) } else { (1.0 + m * 0.125) * 2.0f32.powi(e - 7) };
        if (bits >> 7) != 0 { -v } else { v }
    };
    let mut ref_nv = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for g_i in 0..(cols / 16) {
            let sc = fp8_to_f32(s_raw[r * (cols / 16) + g_i]) * scale_2;
            let pg = &w_raw[r * (cols / 2) + g_i * 8..r * (cols / 2) + g_i * 8 + 8];
            let mut gd = 0.0f32;
            for i in 0..8 {
                gd += x_f[g_i * 16 + 2 * i] * lut[(pg[i] & 0x0F) as usize];
                gd += x_f[g_i * 16 + 2 * i + 1] * lut[(pg[i] >> 4) as usize];
            }
            acc += gd * sc;
        }
        ref_nv[r] = acc;
    }

    let bpr = cols / 64;
    let mut codes = vec![0u8; rows * bpr * 32];
    let mut params = vec![0u8; rows * bpr * 4];
    for r in 0..rows {
        for g_i in 0..(cols / 16) {
            let b = r * bpr + g_i / 4;
            let gg = g_i % 4;
            params[b * 4 + gg] = s_raw[r * (cols / 16) + g_i] & 0x7F;
            let pg = &w_raw[r * (cols / 2) + g_i * 8..r * (cols / 2) + g_i * 8 + 8];
            let dst = &mut codes[b * 32 + gg * 8..b * 32 + gg * 8 + 8];
            for j in 0..8 {
                let sh = (j & 1) * 4;
                let e_lo = (pg[j / 2] >> sh) & 0x0F;
                let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
                dst[j] = e_lo | (e_hi << 4);
            }
        }
    }
    let mut q_nv = QscLinear::from_host_streams(&g.ctx, Canonical::Nvfp4, &codes, &params, rows, cols, Some(scale_2))?;
    let _ = q_nv.enable_nvfp4_rep_sm120(&g.ctx, &g.kernels, &g.stream)?;
    let (d_xq8, d_xds) = if !q_nv.nvfp4_rep_sm120 {
        let xq8 = DeviceBuffer::alloc(&g.ctx, cols)?;
        let xds = DeviceBuffer::alloc(&g.ctx, (cols / 16) * 4)?;
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_x.ptr(),
            x_q8: xq8.ptr(),
            x_ds: xds.ptr(),
            rows: 1,
            cols: cols as i32,
        };
        unsafe {
            g.kernels.launch(
                "qsc_quant_x_q8_1_16",
                &cuda::runtime::LaunchConfig::new([1, 1, 1], [128, 1, 1], &g.stream),
                &mut qa,
            )?;
        }
        (Some(xq8), Some(xds))
    } else {
        (None, None)
    };
    q_nv.launch_prequant_ex(
        &g.kernels,
        &g.stream,
        d_x.ptr(),
        d_xq8.as_ref().map_or(0, |b| b.ptr()),
        d_xds.as_ref().map_or(0, |b| b.ptr()),
        d_out_f32.ptr(),
        1,
        1,
        0.0,
        0,
        Some((d_sk.ptr(), d_sk.len())),
    )?;
    g.stream.synchronize()?;
    let got_nv = read_f32(&d_out_f32, rows)?;
    let e_nv = max_abs_diff(&got_nv, &ref_nv);
    assert!(e_nv < 5e-4, "QscLinear Nvfp4 rep err {e_nv} (got[0]={} ref[0]={})", got_nv[0], ref_nv[0]);

    // 3. Test glm5_moe_gate_up_swiglu (NVFP4)
    let d_wc = upload_bytes(&g.ctx, &w_raw)?;
    let d_wp = upload_bytes(&g.ctx, &s_raw)?;
    let d_ws = upload_bytes(&g.ctx, bytemuck::cast_slice(&[scale_2]))?;
    let d_tidx = upload_bytes(&g.ctx, bytemuck::cast_slice(&[0i32]))?;
    let d_mid = DeviceBuffer::alloc(&g.ctx, rows * 2)?;
    launch_1d(
        &g,
        "glm5_moe_gate_up_swiglu",
        (rows as u32).div_ceil(4),
        128,
        Glm5MoeGateUpArgs {
            x: d_x.ptr(),
            topk_idx: d_tidx.ptr(),
            gate_codes: d_wc.ptr(),
            gate_params: d_wp.ptr(),
            gate_scales: d_ws.ptr(),
            up_codes: d_wc.ptr(),
            up_params: d_wp.ptr(),
            up_scales: d_ws.ptr(),
            mid_out: d_mid.ptr(),
            num_tokens: 1,
            top_k: 1,
            dim: cols as i32,
            inter_local: rows as i32,
            is_nvfp4: 1,
            limit: 10.0,
        },
    )?;
    g.stream.synchronize()?;
    let got_mid = read_bf16_as_f32(&d_mid, rows)?;
    let ref_mid: Vec<f32> = ref_nv
        .iter()
        .map(|&v| {
            let g_c = v.min(10.0);
            let u_c = v.clamp(-10.0, 10.0);
            (g_c / (1.0 + (-g_c).exp())) * u_c
        })
        .collect();
    let e_moe = max_abs_diff(&got_mid, &ref_mid);
    assert!(e_moe < 1e-4, "glm5_moe_gate_up_swiglu NVFP4 err {e_moe} (got[0]={} ref[0]={})", got_mid[0], ref_mid[0]);
    let _ = Glm5MoeDownArgs::default();
    Ok(())
}
