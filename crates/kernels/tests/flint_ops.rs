//! GPU-vs-CPU parity tests for Flint (`flint`) Vulkan kernels:
//! 1. Dense NVFP4 XMX CoopMat (`qwen4_mm` FMT=7 + `w_scale`) vs exact CPU dequant
//! 2. Grouped MoE NVFP4 XMX CoopMat (`qwen4_moe_mm` FMT=3 + `exp_scales`) vs exact CPU dequant
//! 3. Flint SWA-513 + learned `attn_sinks` + NoPE global XMX attention (decode Split-K & prefill FA2, F16 & Q8_0 KV!)

use kernels::flint::*;
use kernels::qwen4::*;
use quant::{dequant_row, segments, Canonical, STREAM_CODES};
use vk::{Gpu, Item};

fn make_nvfp4_tensor(rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let be = Canonical::Nvfp4.block_elems() as usize; // 64
    let bb = Canonical::Nvfp4.block_bytes() as usize; // 36
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            // UE4M3 scales in realistic range (0x18..0x58)
            for s in 0..4 {
                raw[off + s] = (0x20 + ((r * 7 + b * 13 + s * 11) % 48)) as u8;
            }
            for j in 4..bb {
                raw[off + j] = ((r * 37 + b * 19 + j * 13) & 0xFF) as u8;
            }
        }
    }
    let mut codes = Vec::new();
    let mut params = Vec::new();
    for blk in raw.chunks_exact(bb) {
        for &(s, st, ln) in segments(Canonical::Nvfp4) {
            let seg = &blk[st as usize..(st + ln) as usize];
            if s == STREAM_CODES { codes.extend_from_slice(seg); } else { params.extend_from_slice(seg); }
        }
    }
    let mut w_f32 = vec![0.0f32; rows * k];
    for r in 0..rows {
        dequant_row(Canonical::Nvfp4, &raw[r * nb * bb..(r + 1) * nb * bb], &mut w_f32[r * k..(r + 1) * k]);
    }
    (codes, params, w_f32)
}

#[cfg(target_os = "linux")]
#[test]
fn flint_pair_combines_experts_in_scalar_order() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coopmat.supported || gpu.coopmat.f16_m != 8 { return; }
    let n = 2048usize;
    let input = |size, seed: f32| {
        let row: Vec<_> = (0..size).map(|i| (seed * (i + 1) as f32).sin()).collect();
        let buf = gpu.alloc((size * 8) as u64).unwrap();
        gpu.write_buf(&buf, bytemuck::cast_slice(&row.repeat(2))).unwrap();
        buf
    };
    let experts = input(6 * n, 0.023);
    let shared = input(n, 0.127);
    let residual = input(n, 0.039);
    let norm = input(n, 0.3);
    let q8 = gpu.alloc((2 * n) as u64).unwrap();
    let scales = gpu.alloc((2 * n / 8) as u64).unwrap();
    let op = FL_OP_MOE_SHEXP_ADD_NORM_Q;
    let pipe = pipe_flint_op(&gpu, op, false, &experts, &shared, &residual, &norm, &norm, &norm, &q8, &scales).unwrap();
    let pc = q4_op_push(op, n as u32, 6, 1, 0, 0, 1e-6, 0.0);
    gpu.run_items(&[Item::Dispatch2(&pipe, &pc, 1, 2, true)], 1).unwrap();
    // Even tiny changes in scale rounding can flip a router decision several layers later.
    for (buf, size) in [(&residual, 4 * n), (&q8, n), (&scales, n / 8)] {
        let mut bytes = vec![0u8; 2 * size];
        gpu.read_buf(buf, &mut bytes).unwrap();
        assert!(bytes[..size] == bytes[size..]);
    }
}

#[test]
fn flint_nvfp4_xmx_and_attn_parity() {
    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return,
    };
    let dummy = gpu.alloc(16).unwrap();

    // ---- 1. Dense NVFP4 XMX CoopMat (`qwen4_mm` FMT=7 + small w_scale=1.1e-5!) ----
    {
        let (m, n, k) = (140usize, 70usize, 512usize);
        let (codes, params, w_f32) = make_nvfp4_tensor(m, k);
        let w_scale = 1.11716e-5f32;
        let x: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017).sin() * 0.8).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let bx = gpu.alloc((x_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx, bytemuck::cast_slice(&x_f16)).unwrap();
        let bws = gpu.alloc(16).unwrap(); gpu.write_buf(&bws, bytemuck::bytes_of(&w_scale)).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let p = pipe_q4_mm(&gpu, Q4_MM_NVFP4, true, 0, 64, 64, &bc, &bp, &bx, &by, &bws, &dummy).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, false)], 1).unwrap();
        let mut got = vec![0.0f32; n * m];
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_rel = 0.0f32;
        for t in 0..n {
            for r in 0..m {
                let mut ref_v = 0.0f32;
                let mut l1 = 0.0f32;
                for j in 0..k {
                    let pv = w_f32[r * k + j] * x[t * k + j];
                    ref_v += pv;
                    l1 += pv.abs();
                }
                ref_v *= w_scale;
                let diff = (got[t * m + r] - ref_v).abs();
                max_rel = max_rel.max(diff / (l1 * w_scale).max(1e-6));
            }
        }
        eprintln!("flint NVFP4 dense XMX (140x70x512, w_scale=1.1e-5): max_l1_rel={max_rel:.6}");
        assert!(max_rel < 2e-3, "NVFP4 dense XMX failed: {max_rel}");

        // Also test F16_ACC=true BM=128, BN=256 (WG=512) with small N=9 (hardware coopMatStore + w_scale*32!)
        let p_big = pipe_q4_mm_acc(&gpu, Q4_MM_NVFP4, true, 0, 128, 256, true, &bc, &bp, &bx, &by, &bws, &dummy).unwrap();
        let pc_sm = PcQ4Mm { m: m as u32, n: 9, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch3(&p_big, bytemuck::bytes_of(&pc_sm), (m as u32).div_ceil(128), 1, 1, false)], 1).unwrap();
        let mut got_sm = vec![0.0f32; 9 * m];
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut got_sm)).unwrap();
        let mut max_rel2 = 0.0f32;
        for t in 0..9 {
            for r in 0..m {
                let mut ref_v = 0.0f32;
                let mut l1 = 0.0f32;
                for j in 0..k { let pv = w_f32[r * k + j] * x[t * k + j]; ref_v += pv; l1 += pv.abs(); }
                ref_v *= w_scale;
                max_rel2 = max_rel2.max((got_sm[t * m + r] - ref_v).abs() / (l1 * w_scale).max(1e-6));
            }
        }
        eprintln!("flint NVFP4 dense XMX F16_ACC BM=128 BN=256 N=9: max_l1_rel={max_rel2:.6}");
        assert!(max_rel2 < 2e-3, "NVFP4 F16_ACC BM=128 BN=256 N=9 failed: {max_rel2}");
    }

    // ---- 2. Grouped MoE NVFP4 XMX (`qwen4_moe_mm` FMT=3 + per-expert scales!) ----
    {
        let (n_exp, n_tok, k_exp, n_ff, n_embd) = (8usize, 32usize, 6usize, 256usize, 512usize);
        let (gc, gp, g_f32) = make_nvfp4_tensor(n_exp * n_ff, n_embd);
        let (uc, up, u_f32) = make_nvfp4_tensor(n_exp * n_ff, n_embd);
        let (dc, dp, d_f32) = make_nvfp4_tensor(n_exp * n_embd, n_ff);
        let g_sc: Vec<f32> = (0..n_exp).map(|e| (2.5 + 0.4 * e as f32) * 1e-2).collect();
        let u_sc: Vec<f32> = (0..n_exp).map(|e| (3.1 + 0.3 * e as f32) * 1e-2).collect();
        let d_sc: Vec<f32> = (0..n_exp).map(|e| (4.2 + 0.5 * e as f32) * 1e-2).collect();
        let x: Vec<f32> = (0..n_tok * n_embd).map(|i| ((i as f32) * 0.019).sin() * 0.5).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let mut exp_ids = vec![0u32; n_tok * k_exp];
        let mut rw = vec![0.0f32; n_tok * k_exp];
        for t in 0..n_tok {
            for r in 0..k_exp {
                exp_ids[t * k_exp + r] = ((t * 3 + r) % n_exp) as u32;
                rw[t * k_exp + r] = 1.0 / k_exp as f32;
            }
        }
        let mut by_e: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
        for (s, &e) in exp_ids.iter().enumerate() { by_e[e as usize].push(s as u32); }
        let bn = 64u32;
        let mut sslots = Vec::new();
        let mut ttab = vec![0u32];
        for (e, v) in by_e.iter().enumerate() {
            let mut off = 0usize;
            while off < v.len() {
                let c = (v.len() - off).min(bn as usize);
                ttab.push(e as u32); ttab.push((sslots.len() + off) as u32); ttab.push(c as u32);
                off += c;
            }
            sslots.extend_from_slice(v);
        }
        let n_tiles = ((ttab.len() - 1) / 3) as u32;
        ttab[0] = n_tiles;

        let bgc = gpu.alloc(gc.len() as u64).unwrap(); gpu.write_buf(&bgc, &gc).unwrap();
        let bgp = gpu.alloc(gp.len() as u64).unwrap(); gpu.write_buf(&bgp, &gp).unwrap();
        let buc = gpu.alloc(uc.len() as u64).unwrap(); gpu.write_buf(&buc, &uc).unwrap();
        let bup = gpu.alloc(up.len() as u64).unwrap(); gpu.write_buf(&bup, &up).unwrap();
        let bdc = gpu.alloc(dc.len() as u64).unwrap(); gpu.write_buf(&bdc, &dc).unwrap();
        let bdp = gpu.alloc(dp.len() as u64).unwrap(); gpu.write_buf(&bdp, &dp).unwrap();
        let bgs = gpu.alloc((g_sc.len() * 4) as u64).unwrap(); gpu.write_buf(&bgs, bytemuck::cast_slice(&g_sc)).unwrap();
        let bus = gpu.alloc((u_sc.len() * 4) as u64).unwrap(); gpu.write_buf(&bus, bytemuck::cast_slice(&u_sc)).unwrap();
        let bds = gpu.alloc((d_sc.len() * 4) as u64).unwrap(); gpu.write_buf(&bds, bytemuck::cast_slice(&d_sc)).unwrap();
        let bx = gpu.alloc((x_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx, bytemuck::cast_slice(&x_f16)).unwrap();
        let bsl = gpu.alloc((sslots.len() * 4) as u64).unwrap(); gpu.write_buf(&bsl, bytemuck::cast_slice(&sslots)).unwrap();
        let btt = gpu.alloc((ttab.len() * 4) as u64).unwrap(); gpu.write_buf(&btt, bytemuck::cast_slice(&ttab)).unwrap();
        let brw = gpu.alloc((rw.len() * 4) as u64).unwrap(); gpu.write_buf(&brw, bytemuck::cast_slice(&rw)).unwrap();
        let bgate = gpu.alloc((n_tok * k_exp * n_ff * 2) as u64).unwrap();
        let bmid = gpu.alloc((n_tok * k_exp * n_ff * 2) as u64).unwrap();
        let bout = gpu.alloc((n_tok * k_exp * n_embd * 4) as u64).unwrap();

        let p_g = pipe_q4_moe_mm_ws_acc(&gpu, 0, Q4_MOE_NVFP4, bn, true, true, &bgc, &bgp, &bx, &bsl, &btt, &dummy, &bgate, &bgs).unwrap();
        let p_u = pipe_q4_moe_mm_ws_acc(&gpu, 1, Q4_MOE_NVFP4, bn, true, true, &buc, &bup, &bx, &bsl, &btt, &bgate, &bmid, &bus).unwrap();
        let p_d = pipe_q4_moe_mm_ws_acc(&gpu, 2, Q4_MOE_NVFP4, bn, false, true, &bdc, &bdp, &bmid, &bsl, &btt, &brw, &bout, &bds).unwrap();
        let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: n_embd as u32, k_exp: k_exp as u32 };
        let pc_dn = PcQ4MoeMm { m: n_embd as u32, k: n_ff as u32, k_exp: k_exp as u32 };
        gpu.run_items(&[
            Item::Dispatch2(&p_g, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(128), n_tiles, false),
            Item::Dispatch2(&p_u, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(128), n_tiles, true),
            Item::Dispatch2(&p_d, bytemuck::bytes_of(&pc_dn), (n_embd as u32).div_ceil(128), n_tiles, true),
        ], 1).unwrap();
        let mut got = vec![0.0f32; n_tok * k_exp * n_embd];
        gpu.read_buf(&bout, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_rel = 0.0f32;
        for (sidx, &s_u32) in sslots.iter().enumerate() {
            let s = s_u32 as usize;
            let t = s / k_exp;
            let e = exp_ids[s] as usize;
            let mut mid = vec![0.0f32; n_ff];
            for r in 0..n_ff {
                let gv: f32 = (0..n_embd).map(|j| g_f32[(e * n_ff + r) * n_embd + j] * x[t * n_embd + j]).sum::<f32>() * g_sc[e];
                let uv: f32 = (0..n_embd).map(|j| u_f32[(e * n_ff + r) * n_embd + j] * x[t * n_embd + j]).sum::<f32>() * u_sc[e];
                mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for r in 0..n_embd {
                let mut acc = 0.0f32;
                let mut l1 = 0.0f32;
                for j in 0..n_ff {
                    let pv = d_f32[(e * n_embd + r) * n_ff + j] * mid[j];
                    acc += pv;
                    l1 += pv.abs();
                }
                acc *= d_sc[e] * rw[s];
                let diff = (got[sidx * n_embd + r] - acc).abs();
                max_rel = max_rel.max(diff / (l1 * d_sc[e] * rw[s]).max(1e-5));
            }
        }
        eprintln!("flint NVFP4 MoE XMX (BN=64, 3-stage gate+up*SiLU+down): max_l1_rel={max_rel:.6}");
        // Debug first mismatch if any
        if max_rel >= 3e-3 {
            let mut got_g = vec![0u16; n_tok * k_exp * n_ff];
            let mut got_m = vec![0u16; n_tok * k_exp * n_ff];
            gpu.read_buf(&bgate, bytemuck::cast_slice_mut(&mut got_g)).unwrap();
            gpu.read_buf(&bmid, bytemuck::cast_slice_mut(&mut got_m)).unwrap();
            let s0 = sslots[0] as usize;
            let t0 = s0 / k_exp;
            let e0 = exp_ids[s0] as usize;
            let gv0: f32 = (0..n_embd).map(|j| g_f32[(e0 * n_ff + 0) * n_embd + j] * x[t0 * n_embd + j]).sum::<f32>() * g_sc[e0];
            let uv0: f32 = (0..n_embd).map(|j| u_f32[(e0 * n_ff + 0) * n_embd + j] * x[t0 * n_embd + j]).sum::<f32>() * u_sc[e0];
            let mv0 = (gv0 / (1.0 + (-gv0).exp())) * uv0;
            eprintln!("  sidx=0 (e={e0} t={t0}) r=0: ref_g={gv0:.5} got_g={:.5} | ref_m={mv0:.5} got_m={:.5}",
                half::f16::from_bits(got_g[0]).to_f32(), half::f16::from_bits(got_m[0]).to_f32());
            let gv1: f32 = (0..n_embd).map(|j| g_f32[(e0 * n_ff + 1) * n_embd + j] * x[t0 * n_embd + j]).sum::<f32>() * g_sc[e0];
            eprintln!("  sidx=0 (e={e0} t={t0}) r=1: ref_g={gv1:.5} got_g={:.5}", half::f16::from_bits(got_g[1]).to_f32());
        }
        assert!(max_rel < 6e-3, "NVFP4 MoE XMX failed: {max_rel}");
    }

    // ---- 3. Flint Attention (hd=128, GQA-8 32Q/4KV, learned attn_sinks, SWA-513 wrap at pos0=500, Q8_0 KV!) ----
    {
        let (n_head, n_kv, hd, n_swa, pos0, n_tok) = (32usize, 4usize, 128usize, 513usize, 500usize, 77usize);
        let total_pos = pos0 + n_tok; // wraps past 513!
        let sc = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..n_tok * n_head * hd).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
        let sinks: Vec<f32> = (0..n_head).map(|h| -1.5 + 0.15 * h as f32).collect();
        let mut k_f32 = vec![0.0f32; total_pos * n_kv * hd];
        let mut v_f32 = vec![0.0f32; total_pos * n_kv * hd];
        let mut kv_q8 = vec![0u32; n_swa * 2 * n_kv * 34];
        for p in 0..total_pos {
            let slot = p % n_swa;
            for h in 0..n_kv {
                let mut kh = vec![0.0f32; hd];
                let mut vh = vec![0.0f32; hd];
                for d in 0..hd {
                    kh[d] = ((p * 17 + h * 31 + d * 7) as f32 * 0.023).sin() * 0.5;
                    vh[d] = ((p * 13 + h * 19 + d * 11) as f32 * 0.029).cos() * 0.5;
                    k_f32[(p * n_kv + h) * hd + d] = kh[d];
                    v_f32[(p * n_kv + h) * hd + d] = vh[d];
                }
                let q8_enc = |src: &[f32], dst: &mut [u32]| {
                    let mut scs = [0u16; 4];
                    for b in 0..4 {
                        let sl = &src[b * 32..(b + 1) * 32];
                        let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        scs[b] = half::f16::from_f32(amax / 127.0).to_bits();
                        for w in 0..8 {
                            let mut pk = 0u32;
                            for j in 0..4 { pk |= ((sl[w * 4 + j] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32) << (j * 8); }
                            dst[2 + b * 8 + w] = pk;
                        }
                    }
                    dst[0] = (scs[0] as u32) | ((scs[1] as u32) << 16);
                    dst[1] = (scs[2] as u32) | ((scs[3] as u32) << 16);
                };
                let base = slot * 2 * n_kv * 34;
                q8_enc(&kh, &mut kv_q8[base + h * 34..base + (h + 1) * 34]);
                q8_enc(&vh, &mut kv_q8[base + (n_kv + h) * 34..base + (n_kv + h + 1) * 34]);
            }
        }

        let b_q = gpu.alloc((q.len() * 4) as u64).unwrap(); gpu.write_buf(&b_q, bytemuck::cast_slice(&q)).unwrap();
        let b_kv = gpu.alloc((kv_q8.len() * 4) as u64).unwrap(); gpu.write_buf(&b_kv, bytemuck::cast_slice(&kv_q8)).unwrap();
        let b_snk = gpu.alloc((sinks.len() * 4) as u64).unwrap(); gpu.write_buf(&b_snk, bytemuck::cast_slice(&sinks)).unwrap();
        let b_out = gpu.alloc((n_tok * n_head * hd * 2) as u64).unwrap();
        let b_fr = gpu.alloc(16).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&[pos0 as u32, 0u32, 0u32, n_tok as u32])).unwrap();

        // Prefill FA2 (OP 2)
        let p_pf = pipe_flint_attn(&gpu, 2, true, &b_q, &b_kv, &b_snk, &b_out, &b_fr).unwrap();
        let pc_pf = PcFlintAttn { layer: 0, kv_len: n_swa as u32, n_head: n_head as u32, n_kv: n_kv as u32, n_swa: n_swa as u32, split_k: n_tok as u32, scale: sc };
        gpu.run_items(&[Item::Dispatch2(&p_pf, bytemuck::bytes_of(&pc_pf), (n_tok as u32).div_ceil(32), n_head as u32, false)], 1).unwrap();
        let mut got_pf = vec![0u16; n_tok * n_head * hd];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got_pf)).unwrap();

        // Decode Split-K=2 on last token (q_pos = pos0 + n_tok - 1 = 576 -> SWA window 64..=576!)
        let last_t = n_tok - 1;
        let b_q1 = gpu.alloc((n_head * hd * 4) as u64).unwrap();
        gpu.write_buf(&b_q1, bytemuck::cast_slice(&q[last_t * n_head * hd..(last_t + 1) * n_head * hd])).unwrap();
        let b_po = gpu.alloc((2 * n_head * hd * 4) as u64).unwrap();
        let b_pml = gpu.alloc((2 * n_head * 2 * 4) as u64).unwrap();
        let b_dq8 = gpu.alloc((n_head * hd) as u64).unwrap();
        let b_dsa = gpu.alloc((n_head * 4 * 4) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&[(pos0 + last_t) as u32, 0u32, 0u32, 1u32])).unwrap();
        let p_d0 = pipe_flint_attn(&gpu, 0, true, &b_q1, &b_kv, &b_po, &b_pml, &b_fr).unwrap();
        let p_d1 = pipe_flint_attn(&gpu, 1, true, &b_snk, &b_po, &b_pml, &b_dq8, &b_dsa).unwrap();
        let pc_d = PcFlintAttn { layer: 0, kv_len: n_swa as u32, n_head: n_head as u32, n_kv: n_kv as u32, n_swa: n_swa as u32, split_k: 2, scale: sc };
        gpu.run_items(&[
            Item::Dispatch2(&p_d0, bytemuck::bytes_of(&pc_d), 2, n_kv as u32, false),
            Item::Dispatch2(&p_d1, bytemuck::bytes_of(&pc_d), n_head as u32, 1, true),
        ], 1).unwrap();
        let mut dq8 = vec![0i8; n_head * hd];
        let mut dsa = vec![0.0f32; n_head * 4];
        gpu.read_buf(&b_dq8, bytemuck::cast_slice_mut(&mut dq8)).unwrap();
        gpu.read_buf(&b_dsa, bytemuck::cast_slice_mut(&mut dsa)).unwrap();

        // Check CPU oracle on token last_t (wrapped SWA-513 ring + learned sink!)
        let qpos = pos0 + last_t;
        let kmin = qpos + 1 - n_swa;
        let mut max_pf_d = 0.0f32;
        let mut max_dc_d = 0.0f32;
        for h in [0usize, 7, 15, 31] {
            let kvh = h / (n_head / n_kv);
            let mut scores = Vec::with_capacity(n_swa);
            let mut mx = sinks[h];
            for p in kmin..=qpos {
                let s: f32 = (0..hd).map(|d| q[(last_t * n_head + h) * hd + d] * k_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() * sc;
                scores.push(s);
                mx = mx.max(s);
            }
            let mut l = (sinks[h] - mx).exp();
            for s in &mut scores { *s = (*s - mx).exp(); l += *s; }
            for d in 0..hd {
                let exp_v: f32 = (kmin..=qpos).zip(&scores).map(|(p, &w)| w * v_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() / l;
                let pf_v = half::f16::from_bits(got_pf[(last_t * n_head + h) * hd + d]).to_f32();
                let dc_v = (dq8[h * hd + d] as f32) * dsa[h * 4 + d / 32];
                max_pf_d = max_pf_d.max((pf_v - exp_v).abs());
                max_dc_d = max_dc_d.max((dc_v - exp_v).abs());
            }
        }
        eprintln!("flint SWA-513+sink+Q8_0 KV (pos=576 wrap): prefill max_abs={max_pf_d:.5}, decode max_abs={max_dc_d:.5}");
        assert!(max_pf_d < 5e-3 && max_dc_d < 5e-3, "flint attn parity failed: pf={max_pf_d} dc={max_dc_d}");
    }
}
