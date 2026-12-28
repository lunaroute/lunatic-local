//! Unit parity tests for Qwen4 (`qwen4exp`) Vulkan shaders against CPU reference math:
//! HC norm+quant, HC lo+silu+inject, HC gate-mix, HC combine, PLE gate+norm+dilated-conv,
//! GDN conv+silu+L2-norm+gb+deltarule+sigmoid-norm-quant (M=1 and M=4 snapshots),
//! QSA prep+dense/sparse attention (crossing pos=2050!), router top-8 + dedup, SwiGLU,
//! fused MoE+ShExp+HC combine, BF16 GEMV (M=1 & M=4), and MTP prep.

use kernels::qwen4::*;
use vk::Gpu;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn upload_f32(gpu: &Gpu, v: &[f32]) -> vk::Buf {
    let b = gpu.alloc((v.len().max(1) * 4) as u64).unwrap();
    if !v.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
    }
    b
}

fn zero_buf(gpu: &Gpu, b: &vk::Buf) {
    let z = vec![0u8; b.size as usize];
    gpu.write_buf(b, &z).unwrap();
}

fn read_f32(gpu: &Gpu, b: &vk::Buf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn read_u32(gpu: &Gpu, b: &vk::Buf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_pipelined_attention_matches_serial() {
    let Ok(gpu) = Gpu::new() else { return };
    if gpu.props.vendor_id != 0x8086 || gpu.required_subgroup_size != Some(32) { return; }
    let data = |i: usize| ((i * 37 % 103) as f32 - 51.) / 31.;
    let q = upload_f32(&gpu, &(0..8 * 4096).map(data).collect::<Vec<_>>());
    let out = gpu.alloc(8 * 4096 * 4).unwrap();
    let kv = gpu.alloc(4096 * 256 * 4).unwrap();
    let values: Vec<_> = (0..4096 * 512).map(|i| half::f16::from_f32(data(i)).to_bits()).collect();
    gpu.write_buf(&kv, bytemuck::cast_slice(&values)).unwrap();
    let frame = gpu.alloc(8).unwrap();
    let op = |id| gpu.new_pipe(kernels::GLIMMER_SPV, &[&q, &q, &out, &q, &kv, &q, &frame], 12, 128, &[(0, id)]).unwrap();
    let (serial, pipelined) = (op(6), op(11));
    for (pos, n, ring, local) in [(0u32, 1u32, 4096u32, 0u32), (128, 1, 4096, 0), (509, 4, 4096, 0), (2349, 8, 2303, 1)] {
        gpu.write_buf(&frame, bytemuck::bytes_of(&[pos, n])).unwrap();
        let pc = [4096, ring, local];
        let run = |pipe: &vk::Pipe| {
            zero_buf(&gpu, &out);
            gpu.run_items(&[vk::Item::Dispatch2(pipe, bytemuck::bytes_of(&pc), 8, n, true)], 1).unwrap();
            read_u32(&gpu, &out, 4096 * n as usize)
        };
        let expected = run(&serial);
        assert!(expected.iter().any(|&v| v != 0));
        let got = run(&pipelined);
        assert_eq!(got.iter().zip(expected).filter(|(a, b)| **a != *b).count(), 0, "position {pos}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn glimmer_xmx_input_rounding() {
    let Ok(gpu) = Gpu::new() else { return };
    if gpu.props.vendor_id != 0x8086 || gpu.required_subgroup_size != Some(32) { return; }
    let x: Vec<_> = (0..512).map(|i| ((i%71) as f32 - 22.)/321.).collect();
    let input = upload_f32(&gpu, &x);
    let packed = gpu.alloc(1024).unwrap();
    zero_buf(&gpu, &packed);
    let dummy = upload_f32(&gpu, &[0.;4]);
    let pipe = gpu.new_pipe(kernels::GLIMMER_SPV, &[&input, &packed, &dummy, &dummy, &dummy, &dummy, &dummy], 12, 128, &[(0,10)]).unwrap();
    let pc = [128u32,0,0];
    gpu.run_items(&[vk::Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 1, 4, true)], 1).unwrap();
    for (i,pair) in read_u32(&gpu, &packed, 256).iter().enumerate() {
        let expected = half::f16::from_f32(x[2*i]).to_bits() as u32 | ((half::f16::from_f32(x[2*i+1]).to_bits() as u32)<<16);
        assert_eq!(*pair,expected);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn df2_glimmer_noise_planes() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coopmat.supported || gpu.coopmat.f16_m != 8 { return; }
    let zeros = upload_f32(&gpu, &[0.; 16 * 128]);
    let ones = upload_f32(&gpu, &[1.; 16 * 128]);
    let noise = gpu.alloc(16 * 128 * 4).unwrap();
    let query = upload_f32(&gpu, &[0.; 16 * 128]);
    let pipe = pipe_q4_op(&gpu, Q4_OP_DF2_ATTN_PREP, 1, &query, &zeros, &ones, &ones, &noise, &zeros).unwrap();
    for n in [8, 16] {
        let push = q4_op_push(Q4_OP_DF2_ATTN_PREP, 1, 1, 128, 1, n, 1e-5, 500000.);
        zero_buf(&gpu, &noise);
        gpu.run_items(&[vk::Item::Dispatch2(&pipe, &push, 2, n, true)], 1).unwrap();
        let data = read_u32(&gpu, &noise, n as usize * 128);
        assert!(data[data.len()/2..].iter().all(|&v| v == 0x3c003c00), "missing V rows for block {n}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn df2_split_ring() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coopmat.supported || gpu.coopmat.f16_m != 8 { return; }
    let packed = |n: usize, seed: usize| {
        let vals: Vec<_> = (0..n).map(|i| {
            let x = ((i * 7919 + seed) % 65537) as f32 / 32768.0 - 1.0;
            half::f16::from_f32(x).to_bits()
        }).collect();
        let buf = gpu.alloc(2 * n as u64).unwrap();
        gpu.write_buf(&buf, bytemuck::cast_slice(&vals)).unwrap();
        buf
    };
    let n = 8 * 32 * 128;
    let q = upload_f32(&gpu, &(0..n).map(|i| (i as f32 * 0.15).sin()).collect::<Vec<_>>());
    let k = packed(2048 * 8 * 128, 315);
    let v = packed(2048 * 8 * 128, 41971);
    let noise = packed(2 * 8 * 8 * 128, 0);
    let pc = q4_op_push(Q4_OP_DF2_ATTN_RING, 32, 8, 128, 2048, 8, 1.0, 0.0);
    for ctx in [0u32, 123, 2563] {
        let frame = upload_f32(&gpu, &[f32::from_bits(ctx), 0.0, 0.0, 0.0]);
        let run = |split, heads| {
            let output = upload_f32(&gpu, &vec![f32::NAN; n / 2]);
            let pipe = pipe_q4_op(&gpu, Q4_OP_DF2_ATTN_RING, split, &q, &k, &v, &noise, &output, &frame).unwrap();
            let items = [vk::Item::Dispatch2(&pipe, &pc, heads, 8, false)];
            gpu.run_items(&items, 1).unwrap();
            read_u32(&gpu, &output, n / 2)
        };
        let serial = run(1, 8);
        // One split workgroup owns just one query head, not a full GQA group.
        assert_eq!(run(8, 1)[64], f32::NAN.to_bits());
        let split = run(8, 32);
        let a = bytemuck::cast_slice::<_, u16>(&serial);
        let b = bytemuck::cast_slice::<_, u16>(&split);
        let unpack = |bits| half::f16::from_bits(bits).to_f32();
        for (&x, &y) in a.iter().zip(b) {
            assert!((unpack(x) - unpack(y)).abs() <= 0.0005, "ctx={ctx}: {} != {}", unpack(x), unpack(y));
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn df2_block_visibility() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coopmat.supported || gpu.coopmat.f16_m != 8 { return; }
    // Zero scores give equal weights. Only the last V row contains 8.0 (packed FP16).
    let zero = upload_f32(&gpu, &[0.0; 128]);
    let mut kv = [0.0; 8 * 128];
    kv[15 * 64..].fill(f32::from_bits(0x48004800));
    let noise = upload_f32(&gpu, &kv);
    let output = gpu.alloc(256).unwrap();
    let pipe = pipe_q4_op(&gpu, Q4_OP_DF2_ATTN_RING, 1, &zero, &zero, &zero, &noise, &output, &zero).unwrap();
    for (full_block, expected) in [(0.0, 0), (1.0, 0x3c003c00)] {
        let pc = q4_op_push(Q4_OP_DF2_ATTN_RING, 1, 1, 128, 2048, 8, full_block, 0.0);
        gpu.run(&pipe, &pc, 1, 1).unwrap();
        assert_eq!(read_u32(&gpu, &output, 64), vec![expected; 64]);
    }
}

#[test]
fn qwen4_hc_ple_router_bf16_gdn_qsa_parity() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return, // skip on headless CI without Vulkan GPU
    };
    let dummy = gpu.alloc(16).unwrap();

    // ---- 1. HC_NORM_Q + HC_LO_SILU_Q + HC_GATE_MIX_Q + HC_COMBINE (M=2) ----
    {
        let (m, hc, n, lr, eps) = (2usize, 4usize, 256usize, 64usize, 1e-6f32);
        let res_hc: Vec<f32> = (0..m * hc * n).map(|i| ((i as f32) * 0.037).sin() * 1.5).collect();
        let w_norm: Vec<f32> = (0..hc * n).map(|i| 0.8 + 0.4 * ((i as f32) * 0.019).cos()).collect();
        let b_res = upload_f32(&gpu, &res_hc);
        let b_wn = upload_f32(&gpu, &w_norm);
        let b_xn = gpu.alloc((m * hc * n * 4) as u64).unwrap();
        let b_q8 = gpu.alloc((m * hc * n) as u64).unwrap();
        let b_sa = gpu.alloc((m * hc * n / 32 * 4) as u64).unwrap();

        let p = pipe_q4_op(&gpu, Q4_OP_HC_NORM_Q, m as u32, &b_res, &b_wn, &b_xn, &b_q8, &b_sa, &dummy).unwrap();
        let push = q4_op_push(Q4_OP_HC_NORM_Q, n as u32, hc as u32, 0, 0, 0, eps, 0.0);
        gpu.run_items(&[vk::Item::Dispatch2(&p, &push, hc as u32, m as u32, false)], 1).unwrap();
        let got_xn = read_f32(&gpu, &b_xn, m * hc * n);

        let mut exp_xn = vec![0.0f32; m * hc * n];
        for tm in 0..m {
            for s in 0..hc {
                let base = (tm * hc + s) * n;
                let ss: f32 = res_hc[base..base + n].iter().map(|x| x * x).sum();
                let sc = 1.0 / (ss / n as f32 + eps).sqrt();
                for i in 0..n {
                    exp_xn[base + i] = res_hc[base + i] * sc * w_norm[s * n + i];
                }
            }
        }
        assert!(max_diff(&got_xn, &exp_xn) < 1e-5, "HC_NORM_Q diff {}", max_diff(&got_xn, &exp_xn));

        // HC_LO_SILU_Q
        let stride = lr + hc;
        let lo_in: Vec<f32> = (0..m * stride).map(|i| ((i as f32) * 0.13).sin() * 4.0).collect();
        let b_lo = upload_f32(&gpu, &lo_in);
        let b_iw = gpu.alloc((m * hc * 4) as u64).unwrap();
        let b_lq8 = gpu.alloc((m * lr) as u64).unwrap();
        let b_lsa = gpu.alloc((m * lr / 32 * 4) as u64).unwrap();
        let p2 = pipe_q4_op(&gpu, Q4_OP_HC_LO_SILU_Q, m as u32, &b_lo, &b_iw, &dummy, &b_lq8, &b_lsa, &dummy).unwrap();
        let push2 = q4_op_push(Q4_OP_HC_LO_SILU_Q, lr as u32, stride as u32, hc as u32, 0, 0, 1.0 / hc as f32, 0.0);
        gpu.run_items(&[vk::Item::Dispatch2(&p2, &push2, 1, m as u32, false)], 1).unwrap();
        let got_iw = read_f32(&gpu, &b_iw, m * hc);
        let mut exp_iw = vec![0.0f32; m * hc];
        for tm in 0..m {
            for s in 0..hc {
                exp_iw[tm * hc + s] = 2.0 * sigmoid(lo_in[tm * stride + lr + s] / hc as f32);
            }
        }
        assert!(max_diff(&got_iw, &exp_iw) < 1e-5, "HC_LO_SILU_Q inject diff");

        // HC_GATE_MIX_Q
        let gate: Vec<f32> = (0..m * hc * n).map(|i| ((i as f32) * 0.071).cos() * 2.0).collect();
        let b_gate = upload_f32(&gpu, &gate);
        let b_cur = gpu.alloc((m * n * 4) as u64).unwrap();
        let b_cq8 = gpu.alloc((m * n) as u64).unwrap();
        let b_csa = gpu.alloc((m * n / 32 * 4) as u64).unwrap();
        let p3 = pipe_q4_op(&gpu, Q4_OP_HC_GATE_MIX_Q, m as u32, &b_xn, &b_gate, &b_cur, &b_cq8, &b_csa, &dummy).unwrap();
        let push3 = q4_op_push(Q4_OP_HC_GATE_MIX_Q, n as u32, hc as u32, 0, 0, 0, 1.0 / hc as f32, 0.0);
        gpu.run_items(&[vk::Item::Dispatch2(&p3, &push3, (n / 256) as u32, m as u32, false)], 1).unwrap();
        let got_cur = read_f32(&gpu, &b_cur, m * n);
        let mut exp_cur = vec![0.0f32; m * n];
        for tm in 0..m {
            for i in 0..n {
                let mut s = 0.0;
                for c in 0..hc {
                    let idx = (tm * hc + c) * n + i;
                    s += exp_xn[idx] * sigmoid(gate[idx]);
                }
                exp_cur[tm * n + i] = s / hc as f32;
            }
        }
        assert!(max_diff(&got_cur, &exp_cur) < 1e-5, "HC_GATE_MIX_Q diff");
    }

    // ---- 2. PLE gate + norm + dilated causal conv (dil=3, kern=4, hist=9) across 12 steps (M=1 vs M=4) ----
    {
        let (hc, n, hc_dim, eps) = (4usize, 256usize, 1024usize, 1e-6f32);
        let w_norms: Vec<f32> = (0..3 * hc_dim).map(|i| 0.7 + 0.3 * ((i as f32) * 0.03).sin()).collect();
        let conv_w: Vec<f32> = (0..hc_dim * 4).map(|i| ((i as f32) * 0.05).cos() * 0.5).collect();
        let b_wn = upload_f32(&gpu, &w_norms);
        let b_cw = upload_f32(&gpu, &conv_w);
        let b_state = gpu.alloc((hc_dim * 9 * 4) as u64).unwrap();
        zero_buf(&gpu, &b_state);

        let b_ple_frame = gpu.alloc(64).unwrap(); // the shaders also read the mode/tree words past `fr[3]`
        zero_buf(&gpu, &b_ple_frame);
        gpu.write_buf(&b_ple_frame, bytemuck::cast_slice(&[0u32, 0u32, 1u32, 0u32])).unwrap();
        let mut cpu_hist = vec![0.0f32; hc_dim * 9];
        for step in 0..12usize {
            let res_in: Vec<f32> = (0..hc_dim).map(|i| ((i + step * 7) as f32 * 0.023).sin()).collect();
            let key_in: Vec<f32> = (0..hc_dim).map(|i| ((i + step * 11) as f32 * 0.031).cos()).collect();
            let val_in: Vec<f32> = (0..n).map(|i| ((i + step * 13) as f32 * 0.041).sin()).collect();

            let b_key = upload_f32(&gpu, &key_in);
            let b_res = upload_f32(&gpu, &res_in);
            let b_val = upload_f32(&gpu, &val_in);
            let b_gated = gpu.alloc((hc_dim * 4) as u64).unwrap();
            let b_normed = gpu.alloc((hc_dim * 4) as u64).unwrap();

            let p1 = pipe_q4_op(&gpu, Q4_OP_PLE_GATE_NORM, 1, &b_key, &b_res, &b_val, &b_wn, &b_gated, &b_normed).unwrap();
            let push1 = q4_op_push(Q4_OP_PLE_GATE_NORM, n as u32, hc as u32, 0, 0, 0, eps, 0.0);
            let p2 = pipe_q4_op(&gpu, Q4_OP_PLE_CONV_ADD, 1, &b_normed, &b_cw, &b_state, &b_gated, &b_res, &b_ple_frame).unwrap();
            let push2 = q4_op_push(Q4_OP_PLE_CONV_ADD, hc_dim as u32, (hc_dim * 9) as u32, 0, 0, 0, 0.0, 0.0);
            gpu.run_items(&[
                vk::Item::Dispatch2(&p1, &push1, hc as u32, 1, false),
                vk::Item::Dispatch2(&p2, &push2, (hc_dim / 256) as u32, 1, true),
            ], 1).unwrap();

            let got = read_f32(&gpu, &b_res, hc_dim);
            // CPU reference
            let mut exp = res_in.clone();
            let mut gated_cpu = vec![0.0f32; hc_dim];
            for s in 0..hc {
                let base = s * n;
                let ssk: f32 = key_in[base..base + n].iter().map(|x| x * x).sum();
                let ssq: f32 = res_in[base..base + n].iter().map(|x| x * x).sum();
                let sck = 1.0 / (ssk / n as f32 + eps).sqrt();
                let scq = 1.0 / (ssq / n as f32 + eps).sqrt();
                let dot: f32 = (0..n)
                    .map(|i| (key_in[base + i] * sck * w_norms[base + i]) * (res_in[base + i] * scq * w_norms[hc_dim + base + i]))
                    .sum::<f32>() / (n as f32).sqrt();
                let sgn = if dot > 0.0 { 1.0 } else if dot < 0.0 { -1.0 } else { 0.0 };
                let g = sigmoid(sgn * dot.abs().max(1e-6).sqrt());
                for i in 0..n { gated_cpu[base + i] = val_in[i] * g; }
            }
            let mut normed_cpu = vec![0.0f32; hc_dim];
            for s in 0..hc {
                let base = s * n;
                let ssg: f32 = gated_cpu[base..base + n].iter().map(|x| x * x).sum();
                let scg = 1.0 / (ssg / n as f32 + eps).sqrt();
                for i in 0..n { normed_cpu[base + i] = gated_cpu[base + i] * scg * w_norms[2 * hc_dim + base + i]; }
            }
            for c in 0..hc_dim {
                let hs = &mut cpu_hist[c * 9..(c + 1) * 9];
                let ws = &conv_w[c * 4..(c + 1) * 4];
                let x = normed_cpu[c];
                let acc = hs[0] * ws[0] + hs[3] * ws[1] + hs[6] * ws[2] + x * ws[3];
                exp[c] += gated_cpu[c] + silu(acc);
                hs.copy_within(1..9, 0);
                hs[8] = x;
            }
            assert!(max_diff(&got, &exp) < 1e-4, "PLE step {step} diff {}", max_diff(&got, &exp));
        }
    }

    // ---- 3. Softmax router + dedup (M=4): 256 experts top-8, and 512 experts top-10 (Qwen3.8-Flash-Next; Metal only) ----
    for (ne, k) in [(256usize, 8usize), (512, 10)] {
        if ne > 256 && !cfg!(target_os = "macos") { continue; }
        let m = 4usize;
        let logits: Vec<f32> = (0..m * ne).map(|i| ((i as f32) * 0.173).sin() * 3.0).collect();
        let b_log = upload_f32(&gpu, &logits);
        let b_ids = gpu.alloc((m * k * 4) as u64).unwrap();
        let b_rw = gpu.alloc((m * k * 4) as u64).unwrap();
        let b_ded = gpu.alloc(((1 + m * k * (2 + m)) * 4) as u64).unwrap();

        let pr = pipe_q4_op(&gpu, Q4_OP_ROUTER_TOP8, m as u32, &b_log, &dummy, &dummy, &b_ids, &b_rw, &dummy).unwrap();
        let pd = pipe_q4_op(&gpu, Q4_OP_ROUTER_DEDUP, m as u32, &b_ids, &b_ded, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[
            vk::Item::Dispatch2(&pr, &q4_op_push(Q4_OP_ROUTER_TOP8, ne as u32, k as u32, 0, 0, 0, 1.0, 0.0), 1, m as u32, false),
            vk::Item::Dispatch2(&pd, &q4_op_push(Q4_OP_ROUTER_DEDUP, (m * k) as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true),
        ], 1).unwrap();

        let got_ids = read_u32(&gpu, &b_ids, m * k);
        let got_rw = read_f32(&gpu, &b_rw, m * k);
        for tm in 0..m {
            let sl = &logits[tm * ne..(tm + 1) * ne];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
            let s: f32 = exps.iter().sum();
            for p in &mut exps { *p /= s; }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]).then(a.cmp(&b)));
            idx.truncate(k);
            let wsum: f32 = idx.iter().map(|&i| exps[i]).sum::<f32>().max(6.103515625e-5);
            for r in 0..k {
                assert_eq!(got_ids[tm * k + r], idx[r] as u32, "router id mismatch tm={tm} r={r}");
                assert!((got_rw[tm * k + r] - exps[idx[r]] / wsum).abs() < 1e-5, "router rw mismatch");
            }
        }
        let ded = read_u32(&gpu, &b_ded, 1 + m * k * (2 + m));
        let uniq = ded[0] as usize;
        assert!(uniq >= k && uniq <= m * k);
        let mut seen = vec![false; m * k];
        for u in 0..uniq {
            let ub = 1 + u * (2 + m);
            let eid = ded[ub];
            let cnt = ded[ub + 1] as usize;
            assert!(cnt >= 1 && cnt <= m);
            for c in 0..cnt {
                let slot = ded[ub + 2 + c] as usize;
                assert_eq!(got_ids[slot], eid);
                assert!(!seen[slot]);
                seen[slot] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
    }

    // ---- 4. BF16 GEMV (M=4) ----
    {
        let (m, rows, k) = (4usize, 64usize, 256usize);
        let w_f32: Vec<f32> = (0..rows * k).map(|i| {
            let v = ((i as f32) * 0.043).sin();
            f32::from_bits(v.to_bits() & 0xFFFF_0000) // exact bf16
        }).collect();
        let w_u32: Vec<u32> = w_f32.chunks_exact(2).map(|c| {
            let lo = c[0].to_bits() >> 16;
            let hi = c[1].to_bits() >> 16;
            lo | (hi << 16)
        }).collect();
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.029).cos()).collect();
        let b_w = gpu.alloc((w_u32.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_w, bytemuck::cast_slice(&w_u32)).unwrap();
        let b_x = upload_f32(&gpu, &x);
        let b_o = gpu.alloc((m * rows * 4) as u64).unwrap();
        let pb = pipe_q4_op(&gpu, Q4_OP_GEMV_BF16, m as u32, &b_w, &b_x, &b_o, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[vk::Item::Dispatch2(&pb, &q4_op_push(Q4_OP_GEMV_BF16, rows as u32, k as u32, 0, 0, 0, 0.0, 0.0), (rows / 8) as u32, 1, false)], 1).unwrap();
        let got = read_f32(&gpu, &b_o, m * rows);
        let mut exp = vec![0.0f32; m * rows];
        for tm in 0..m {
            for r in 0..rows {
                exp[tm * rows + r] = (0..k).map(|j| w_f32[r * k + j] * x[tm * k + j]).sum();
            }
        }
        assert!(max_diff(&got, &exp) < 1e-4, "BF16 GEMV diff {}", max_diff(&got, &exp));
    }

    // ---- 5. GDN deltarule M=1 vs M=4 snapshot parity ----
    {
        let (nv, nk, s, conv_dim) = (4usize, 2usize, 128usize, 2 * 2 * 128 + 4 * 128);
        let state_len = nv * s * s;
        let qkv: Vec<f32> = (0..4 * conv_dim).map(|i| ((i as f32) * 0.017).sin() * 0.1).collect();
        let gb: Vec<f32> = (0..4 * 2 * nv).map(|i| {
            let h = i % (2 * nv);
            if h < nv { -0.2 * softplus(((i as f32) * 0.1).sin()) } else { sigmoid(((i as f32) * 0.2).cos()) }
        }).collect();

        // Run M=1 four times
        let b_fr1 = gpu.alloc(64).unwrap(); // the shaders also read the mode/tree words past `fr[3]`
        gpu.write_buf(&b_fr1, bytemuck::cast_slice(&[0u32, 0, 1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])).unwrap();
        let b_st1 = gpu.alloc((state_len * 4) as u64).unwrap();
        zero_buf(&gpu, &b_st1);
        let b_qkv1 = gpu.alloc((conv_dim * 4) as u64).unwrap();
        let b_gb1 = gpu.alloc((2 * nv * 4) as u64).unwrap();
        let b_o1 = gpu.alloc((nv * s * 4) as u64).unwrap();
        let p1 = pipe_q4_gdn(&gpu, 1, &b_qkv1, &b_gb1, &b_st1, &b_o1, &b_fr1).unwrap();
        let pc1 = PcQ4Gdn { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, s_v: s as u32, conv_dim: conv_dim as u32, snap_stride: state_len as u32 };
        let mut outs_m1 = Vec::new();
        for tm in 0..4usize {
            gpu.write_buf(&b_qkv1, bytemuck::cast_slice(&qkv[tm * conv_dim..(tm + 1) * conv_dim])).unwrap();
            gpu.write_buf(&b_gb1, bytemuck::cast_slice(&gb[tm * 2 * nv..(tm + 1) * 2 * nv])).unwrap();
            gpu.run_items(&[vk::Item::Dispatch2(&p1, bytemuck::bytes_of(&pc1), nv as u32, 4, false)], 1).unwrap();
            outs_m1.extend(read_f32(&gpu, &b_o1, nv * s));
        }
        let st_m1 = read_f32(&gpu, &b_st1, state_len);

        // Run M=4 once (testing ring wrap-around with live_slot=2, n_slots=5!)
        let b_fr4 = gpu.alloc(64).unwrap(); // the shaders also read the mode/tree words past `fr[3]`
        gpu.write_buf(&b_fr4, bytemuck::cast_slice(&[0u32, 0, 5u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])).unwrap();
        let b_st4 = gpu.alloc((5 * state_len * 4) as u64).unwrap();
        zero_buf(&gpu, &b_st4);
        let b_qkv4 = upload_f32(&gpu, &qkv);
        let b_gb4 = upload_f32(&gpu, &gb);
        let b_o4 = gpu.alloc((4 * nv * s * 4) as u64).unwrap();
        let p4 = pipe_q4_gdn(&gpu, 4, &b_qkv4, &b_gb4, &b_st4, &b_o4, &b_fr4).unwrap();
        gpu.run_items(&[vk::Item::Dispatch2(&p4, bytemuck::bytes_of(&pc1), nv as u32, 4, false)], 1).unwrap();
        let outs_m4 = read_f32(&gpu, &b_o4, 4 * nv * s);
        let st_all = read_f32(&gpu, &b_st4, 5 * state_len);
        assert!(max_diff(&outs_m1, &outs_m4) < 1e-6, "GDN M=4 out mismatch");
        assert!(max_diff(&st_m1, &st_all[4 * state_len..5 * state_len]) < 1e-6, "GDN M=4 final state mismatch");
        assert!(st_all[..state_len].iter().all(|&x| x == 0.0), "GDN slot 0 must stay untouched!");
    }

    // ---- 6. QSA sparse indexer + attention parity (dense vs sparse at small top_blk=4) ----
    {
        let (ctx, n_head, n_kv, hd, n_rot, top_blk, idx_h, idx_hd) = (32u32, 4u32, 2u32, 256u32, 64u32, 2u32, 4u32, 128u32);
        let max_pool = (ctx / 4) as usize;
        let b_qg = gpu.alloc((n_head * 2 * hd * 4) as u64).unwrap();
        let b_ki = gpu.alloc((n_kv * hd * 4) as u64).unwrap();
        let b_vi = gpu.alloc((n_kv * hd * 4) as u64).unwrap();
        let b_qkn = upload_f32(&gpu, &vec![1.0f32; (2 * hd) as usize]);
        let b_q = gpu.alloc((n_head * hd * 4) as u64).unwrap();
        let b_g = gpu.alloc((n_head * hd * 4) as u64).unwrap();
        let b_kv = gpu.alloc((ctx * 2 * n_kv * hd * 2) as u64).unwrap();
        let b_frame = gpu.alloc(64).unwrap(); // the shaders also read the mode/tree words past `fr[3]`
        zero_buf(&gpu, &b_frame);

        let b_iq = gpu.alloc((idx_h * idx_hd * 4) as u64).unwrap();
        let b_ik = gpu.alloc((idx_hd * 4) as u64).unwrap();
        let b_in = upload_f32(&gpu, &vec![1.0f32; (2 * idx_hd) as usize]);
        let b_iraw = gpu.alloc((ctx * idx_hd * 2) as u64).unwrap();
        let b_ipool = gpu.alloc((max_pool * idx_hd as usize * 2) as u64).unwrap();
        let b_iscore = gpu.alloc((max_pool * 4) as u64).unwrap();
        let b_isel = gpu.alloc((top_blk * 4) as u64).unwrap();
        let b_oq8 = gpu.alloc((n_head * hd) as u64).unwrap();
        let b_osa = gpu.alloc((n_head * hd / 32 * 4) as u64).unwrap();

        let p_prep = pipe_q4_qsa(&gpu, QSA_OP_PREP, 1, &b_qg, &b_ki, &b_vi, &b_qkn, &b_q, &b_g, &b_kv, &b_frame).unwrap();
        let p_iprep = pipe_q4_qsa(&gpu, QSA_OP_IDX_PREP, 1, &b_iq, &b_ik, &b_in, &b_iraw, &b_ipool, &dummy, &dummy, &b_frame).unwrap();
        let p_iscore = pipe_q4_qsa(&gpu, QSA_OP_IDX_SCORE, 1, &b_iq, &b_ipool, &b_iscore, &dummy, &dummy, &dummy, &dummy, &b_frame).unwrap();
        let p_itopk = pipe_q4_qsa(&gpu, QSA_OP_IDX_TOPK, 1, &b_iscore, &b_isel, &dummy, &dummy, &dummy, &dummy, &dummy, &b_frame).unwrap();
        let p_attn = pipe_q4_qsa(&gpu, QSA_OP_ATTN_GATE_Q, 1, &b_q, &b_g, &b_kv, &b_isel, &dummy, &b_frame, &b_oq8, &b_osa).unwrap();

        let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk, f0: 1e-6, f1: 1e7 };
        let pc_ip = PcQ4Qsa { op: QSA_OP_IDX_PREP, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 1e-6, f1: 1e7 };
        let pc_is = PcQ4Qsa { op: QSA_OP_IDX_SCORE, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 0.0, f1: 1.0 / (idx_hd as f32).sqrt() };
        let pc_it = PcQ4Qsa { op: QSA_OP_IDX_TOPK, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 0.0, f1: 0.0 };
        let pc_at = PcQ4Qsa { op: QSA_OP_ATTN_GATE_Q, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk, f0: 1.0 / (hd as f32).sqrt(), f1: 0.0 };

        // Step across 14 positions (crosses top_blk=2 -> n_pool=3 at pos=11, plus tail at pos=12,13!)
        for pos in 0..14u32 {
            let qg: Vec<f32> = (0..(n_head * 2 * hd) as usize).map(|i| ((i + pos as usize * 3) as f32 * 0.02).sin()).collect();
            let ki: Vec<f32> = (0..(n_kv * hd) as usize).map(|i| ((i + pos as usize * 5) as f32 * 0.03).cos()).collect();
            let vi: Vec<f32> = (0..(n_kv * hd) as usize).map(|i| ((i + pos as usize * 7) as f32 * 0.04).sin()).collect();
            let iq: Vec<f32> = (0..(idx_h * idx_hd) as usize).map(|i| ((i + pos as usize * 11) as f32 * 0.05).sin()).collect();
            let ik: Vec<f32> = (0..idx_hd as usize).map(|i| ((i + pos as usize * 13) as f32 * 0.06).cos()).collect();
            gpu.write_buf(&b_qg, bytemuck::cast_slice(&qg)).unwrap();
            gpu.write_buf(&b_ki, bytemuck::cast_slice(&ki)).unwrap();
            gpu.write_buf(&b_vi, bytemuck::cast_slice(&vi)).unwrap();
            gpu.write_buf(&b_iq, bytemuck::cast_slice(&iq)).unwrap();
            gpu.write_buf(&b_ik, bytemuck::cast_slice(&ik)).unwrap();
            gpu.write_buf(&b_frame, bytemuck::bytes_of(&[pos, 0u32, 0u32, 0u32])).unwrap();
            gpu.run_items(&[
                vk::Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), n_head + n_kv, 1, false),
                vk::Item::Dispatch2(&p_iprep, bytemuck::bytes_of(&pc_ip), idx_h + 1, 1, false),
                vk::Item::Dispatch2(&p_iscore, bytemuck::bytes_of(&pc_is), (max_pool as u32).div_ceil(8), 1, true),
                vk::Item::Dispatch2(&p_itopk, bytemuck::bytes_of(&pc_it), 1, 1, true),
                vk::Item::Dispatch2(&p_attn, bytemuck::bytes_of(&pc_at), n_head, 1, true),
            ], 1).unwrap();
            if pos >= 11 {
                let sel = read_u32(&gpu, &b_isel, top_blk as usize);
                let n_pool = (pos + 1) / 4;
                assert!(sel[0] < n_pool && sel[1] < n_pool && sel[0] != sel[1], "QSA sel invalid at pos={pos}: {sel:?}");
            }
            let sa = read_f32(&gpu, &b_osa, (n_head * hd / 32) as usize);
            assert!(sa.iter().all(|x| x.is_finite() && *x > 0.0), "QSA attn output non-finite/zero at pos={pos}");
        }
    }

    // ---- 7. K-quants (Q4_K, Q5_K, Q6_K) gemv_kq M=1 vs M=4 (k=2048, rows=64) vs CPU gemv_ref ----
    use quant::{segments, Canonical, STREAM_CODES};
    let mut cases = vec![(Canonical::Q4K, 64usize, 2048usize, 4usize), (Canonical::Q5K, 64, 2048, 4), (Canonical::Q6K, 64, 2048, 4)];
    if cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8 {
        cases.extend([1, 2, 4, 8].map(|m| (Canonical::Q6K, 8192, 256, m)));
    }
    for (canon, rows, k, m) in cases {
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = vec![0u8; rows * nb * bb];
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * bb;
                for j in 0..bb {
                    raw[off + j] = ((r * 37 + b * 17 + j * 13) & 0xFF) as u8;
                }
                let d = half::f16::from_f32(0.05 + 0.01 * ((r + b) % 5) as f32).to_le_bytes();
                let dm = half::f16::from_f32(0.02 + 0.01 * ((r + 2 * b) % 3) as f32).to_le_bytes();
                if canon == Canonical::Q6K {
                    raw[off + 208..off + 210].copy_from_slice(&d);
                } else {
                    raw[off..off + 2].copy_from_slice(&d);
                    raw[off + 2..off + 4].copy_from_slice(&dm);
                }
            }
        }
        let mut codes = Vec::new();
        let mut params = Vec::new();
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(canon) {
                let seg = &blk[st as usize..(st + ln) as usize];
                if s == STREAM_CODES { codes.extend_from_slice(seg); } else { params.extend_from_slice(seg); }
            }
        }
        let xs: Vec<Vec<f32>> = (0..m).map(|mi| (0..k).map(|i| ((i + mi * 31) as f32 * 0.017).sin() * 1.5).collect()).collect();
        let mut q8 = vec![0u32; m * k / 4];
        let mut sa = vec![0.0f32; m * k / 32];
        for (mi, x) in xs.iter().enumerate() {
            let (q, s) = quant::quantize_acts(x);
            for (i, &v) in q.iter().enumerate() {
                q8[mi * k / 4 + i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
            }
            sa[mi * k / 32..(mi + 1) * k / 32].copy_from_slice(&s);
        }
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let bq = gpu.alloc((q8.len() * 4) as u64).unwrap(); gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
        let bs = gpu.alloc((sa.len() * 4) as u64).unwrap(); gpu.write_buf(&bs, bytemuck::cast_slice(&sa)).unwrap();
        let bo1 = gpu.alloc((rows * 4) as u64).unwrap();
        let bo4 = gpu.alloc((m * rows * 4) as u64).unwrap();

        let (fmt, cb, pb) = match canon {
            Canonical::Q4K => (5u32, 128u32, 16u32),
            Canonical::Q5K => (6, 160, 16),
            _ => (7, 192, 18),
        };
        let p1 = gpu.new_pipe(kernels::KQ_SPV, &[&bc, &bp, &bq, &bs, &bo1], 8, 256, &[(0, fmt), (1, cb), (2, pb)]).unwrap();
        let p4 = kernels::inkling::pipe_kq_contig_m(&gpu, canon, m as u32, &bc, &bp, &bq, &bs, &bo4).unwrap();
        let pc = kernels::PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
        gpu.run_items(&[vk::Item::Dispatch(&p1, bytemuck::bytes_of(&pc), (rows / 8) as u32)], 1).unwrap();
        gpu.run_items(&[vk::Item::Dispatch(&p4, bytemuck::bytes_of(&pc), (rows / 8) as u32)], 1).unwrap();
        let y1 = read_f32(&gpu, &bo1, rows);
        let y4 = read_f32(&gpu, &bo4, m * rows);
        if k == 256 {
            let packed = gpu.new_pipe(kernels::KQ_SPV, &[&bc, &bp, &bq, &bs, &bo4], 8, 256,
                &[(0, fmt), (1, cb), (2, pb), (3, m as u32), (4, 1), (5, 0), (6, 1)]).unwrap();
            zero_buf(&gpu, &bo4);
            gpu.run_items(&[vk::Item::Dispatch(&packed, bytemuck::bytes_of(&pc), (rows / 32) as u32)], 1).unwrap();
            let got = read_f32(&gpu, &bo4, m * rows);
            if let Some(i) = got.iter().zip(&y4).position(|(a, b)| a != b) {
                panic!("packed Q6K HC up M={m} at {i}: {} != {}, max diff {}", got[i], y4[i], max_diff(&got, &y4));
            }
            continue;
        }
        let ref0 = quant::gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[0]);
        eprintln!("{:?} k=2048: d(y1, ref0)={:.6}, d(y4[0], ref0)={:.6}, d(y1, y4[0])={:.6} (y1[0]={:.3}, y4[0]={:.3})",
            canon, max_diff(&y1, &ref0), max_diff(&y4[..rows], &ref0), max_diff(&y1, &y4[..rows]), y1[0], y4[0]);
        assert!(max_diff(&y1, &ref0) < 0.1, "{canon:?} M=1 vs ref");
        assert!(max_diff(&y1, &y4[..rows]) < 1e-4, "{canon:?} M=4 vs M=1");
        for mi in 1..m {
            let refm = quant::gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[mi]);
            assert!(max_diff(&y4[mi * rows..(mi + 1) * rows], &refm) < 0.1, "{canon:?} M=4 tok {mi} vs ref");
        }
    }
}

/// `PF_OP_MOE_SORT_TILES` with 512 experts (Qwen3.8-Flash-Next): tiles are expert-ascending, each at most `bn`
/// slots, with contiguous positions; sorted slots and the inverse map agree with the CPU reference.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_pf_moe_sort_tiles_512_experts() {
    let Ok(gpu) = Gpu::new() else { return }; // no hardware Metal GPU (paravirtualized CI runner)
    for (n_slots, seed) in [(40usize, 1u32), (80, 2), (2048, 3), (4100, 4), (41, 5)] {
        let n_exp = 512usize;
        let mut x = seed.wrapping_mul(2654435761u32);
        let ids: Vec<u32> = (0..n_slots).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x % 64) * 8 + (x >> 8) % 8 }).collect(); // 64 hot experts
        for bn in [8u32, 16, 32] {
            let up = |b: &[u32]| { let g = gpu.alloc((b.len() * 4) as u64).unwrap(); gpu.write_buf(&g, bytemuck::cast_slice(b)).unwrap(); g };
            let (b_eids, b_sslots, b_inv) = (up(&ids), up(&vec![0u32; n_slots]), up(&vec![0u32; n_slots]));
            let ttab_words = 1 + 3 * n_slots;
            let (b_ttab, b_ind) = (up(&vec![0u32; ttab_words]), up(&[0u32; 8]));
            let dummy = up(&[0u32; 4]);
            let p = pipe_q4_pf_op(&gpu, PF_OP_MOE_SORT_TILES, &b_eids, &b_sslots, &b_inv, &b_ttab, &b_ind, &dummy).unwrap();
            let push = q4_op_push(PF_OP_MOE_SORT_TILES, n_slots as u32, n_exp as u32, bn, 0, 3 | (7 << 16), 0.0, 0.0);
            gpu.run_items(&[vk::Item::Dispatch3(&p, &push, 1, 1, 1, false)], 1).unwrap();
            let mut sslots = vec![0u32; n_slots]; let mut inv = vec![0u32; n_slots]; let mut ttab = vec![0u32; ttab_words]; let mut ind = [0u32; 8];
            gpu.read_buf(&b_sslots, bytemuck::cast_slice_mut(&mut sslots)).unwrap();
            gpu.read_buf(&b_inv, bytemuck::cast_slice_mut(&mut inv)).unwrap();
            gpu.read_buf(&b_ttab, bytemuck::cast_slice_mut(&mut ttab)).unwrap();
            gpu.read_buf(&b_ind, bytemuck::cast_slice_mut(&mut ind)).unwrap();
            // CPU reference
            let mut by_e: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
            for s in 0..n_slots { by_e[ids[s] as usize].push(s as u32); }
            let (mut exp_slots, mut exp_ttab) = (Vec::new(), vec![0u32]);
            for (e, sl) in by_e.iter().enumerate() {
                for chunk in sl.chunks(bn as usize) { exp_ttab.extend([e as u32, exp_slots.len() as u32, chunk.len() as u32]); exp_slots.extend_from_slice(chunk); }
            }
            exp_ttab[0] = ((exp_ttab.len() - 1) / 3) as u32;
            assert_eq!(ttab[0], exp_ttab[0], "tile count (n_slots {n_slots} bn {bn})");
            assert_eq!(&ttab[1..1 + exp_ttab.len() - 1], &exp_ttab[1..], "tile table (n_slots {n_slots} bn {bn})");
            assert_eq!(sslots, exp_slots, "sorted slots (n_slots {n_slots} bn {bn})");
            let exp_inv: Vec<u32> = exp_slots.iter().enumerate().map(|(pos, s)| (*s, pos as u32)).fold(vec![0; n_slots], |mut v, (s, p)| { v[s as usize] = p; v });
            assert_eq!(inv, exp_inv, "inverse map (n_slots {n_slots} bn {bn})");
            assert_eq!(&ind[..3], &[3, exp_ttab[0], 1]); assert_eq!(&ind[4..7], &[7, exp_ttab[0], 1]);
        }
    }
}

/// Fused router top-k + static-grid dedup (`Q4_OP_ROUTER_TOP8` with `a2 = fuse_dedup`, grid (1,1,1)),
/// m = 2..8, matching the per-token top-k and a CPU dedup of the m * k slots.
#[test]
fn router_fused_dedup_matches_per_token_topk_and_cpu_dedup() {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let (n_exp, k) = (256usize, 8usize);
    for m in [2usize, 4, 8] {
        let logits: Vec<f32> = (0..m * n_exp).map(|i| ((i as f32) * 0.173).sin() * 3.0).collect();
        let b_log = upload_f32(&gpu, &logits);
        let b_ids = gpu.alloc((m * k * 4) as u64).unwrap();
        let b_rw = gpu.alloc((m * k * 4) as u64).unwrap();
        let b_ded = gpu.alloc(((1 + m * k * (2 + m)) * 4) as u64).unwrap();
        let pr = pipe_q4_op(&gpu, Q4_OP_ROUTER_TOP8, m as u32, &b_log, &dummy, &dummy, &b_ids, &b_rw, &b_ded).unwrap();
        gpu.run_items(&[vk::Item::Dispatch2(
            &pr,
            &q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k as u32, 1, 0, 4, 1.0, 0.0),
            1,
            1,
            true,
        )], 1).unwrap();
        let got_ids = read_u32(&gpu, &b_ids, m * k);
        let got_rw = read_f32(&gpu, &b_rw, m * k);
        let got_ded = read_u32(&gpu, &b_ded, 1 + m * k * (2 + m));
        // CPU reference top-k
        let mut exp_ids = Vec::new();
        let mut exp_rw = Vec::new();
        for tm in 0..m {
            let sl = &logits[tm * n_exp..(tm + 1) * n_exp];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
            let s: f32 = exps.iter().sum();
            for p in &mut exps { *p /= s; }
            let mut idx: Vec<usize> = (0..n_exp).collect();
            idx.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]).then(a.cmp(&b)));
            idx.truncate(k);
            let wsum: f32 = idx.iter().map(|&i| exps[i]).sum::<f32>().max(6.103515625e-5);
            for &i in &idx {
                exp_ids.push(i as u32);
                exp_rw.push(exps[i] / wsum);
            }
        }
        assert_eq!(got_ids, exp_ids, "fused router ids m={m}");
        let rw_err = exp_rw.iter().zip(&got_rw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(rw_err < 1e-5, "fused router rw m={m}: err {rw_err}");
        // CPU dedup over the m*k slots
        let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
        for (s, &e) in exp_ids.iter().enumerate() {
            match groups.iter_mut().find(|(ge, _)| *ge == e) {
                Some((_, v)) => v.push(s as u32),
                None => groups.push((e, vec![s as u32])),
            }
        }
        let stride = 2 + m;
        assert_eq!(got_ded[0] as usize, groups.len(), "uniq count m={m}");
        for (u, (e, slots)) in groups.iter().enumerate() {
            let ub = 1 + u * stride;
            assert_eq!(got_ded[ub], *e, "dedup eid m={m} u={u}");
            assert_eq!(got_ded[ub + 1] as usize, slots.len(), "dedup cnt m={m} u={u}");
            let mut gs: Vec<u32> = got_ded[ub + 2..ub + 2 + slots.len()].to_vec();
            let mut es = slots.clone();
            gs.sort_unstable();
            es.sort_unstable();
            assert_eq!(gs, es, "dedup slots m={m} u={u}");
        }
    }
}
