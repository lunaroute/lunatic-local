//! Parity + speed benchmark for Chunkwise Parallel Gated DeltaNet (`qwen4_gdn_chunk.comp`)
//! against exact serial `qwen4_gdn.comp` on N=77 (non-multiple of 32) and N=512 (32 heads, 30L speed!).

use kernels::qwen4::*;
use vk::{Gpu, Item};

// Single-slot frame. Both GDN and split-K attention read the mode in word 6.
fn frame(pos: usize, n_tok: usize) -> [u32; 8] {
    [pos as u32, 0, 1, n_tok as u32, 0, 0, 0, 0]
}

#[test]
fn qwen4_gdn_chunk_parity_and_speed() {
    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return,
    };

    // 1. Exact parity on N=77 (crosses 2 full chunks + 13-token tail, starting from non-zero initial state!)
    {
        let (nv, nk, s, n_tok) = (4usize, 2usize, 128usize, 77usize);
        let conv_dim = 2 * nk * s + nv * s;
        let state_len = nv * s * s;

        // Realistic L2-normalized Q/K (unit norm per 128-dim head), bounded V, g <= 0, beta in (0, 1)
        let mut qkv = vec![0.0f32; n_tok * conv_dim];
        for t in 0..n_tok {
            for h in 0..nk {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for i in 0..s {
                    let qv = ((t * 17 + h * 31 + i * 7) as f32 * 0.13).sin();
                    let kv = ((t * 23 + h * 19 + i * 11) as f32 * 0.17).cos();
                    qkv[t * conv_dim + h * s + i] = qv;
                    qkv[t * conv_dim + nk * s + h * s + i] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
                let iq = 1.0 / (sq + 1e-6).sqrt();
                let ik = 1.0 / (sk + 1e-6).sqrt();
                for i in 0..s {
                    qkv[t * conv_dim + h * s + i] *= iq;
                    qkv[t * conv_dim + nk * s + h * s + i] *= ik;
                }
            }
            for h in 0..nv {
                for j in 0..s {
                    qkv[t * conv_dim + 2 * nk * s + h * s + j] = ((t * 13 + h * 29 + j * 5) as f32 * 0.11).sin() * 0.5;
                }
            }
        }
        let mut gb = vec![0.0f32; n_tok * 2 * nv];
        for t in 0..n_tok {
            for h in 0..nv {
                gb[t * 2 * nv + h] = -0.05 - 0.15 * (((t * 7 + h * 13) as f32 * 0.3).sin().abs());
                gb[t * 2 * nv + nv + h] = 0.1 + 0.6 * (((t * 11 + h * 17) as f32 * 0.2).cos().abs());
            }
        }
        let init_st: Vec<f32> = (0..state_len).map(|i| ((i as f32) * 0.013).sin() * 0.05).collect();

        // Serial reference via qwen4_gdn (M=1)
        let fr = frame(0, n_tok);
        let b_fr = gpu.alloc(std::mem::size_of_val(&fr) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&fr)).unwrap();
        let b_st_ser = gpu.alloc((state_len * 4) as u64).unwrap();
        gpu.write_buf(&b_st_ser, bytemuck::cast_slice(&init_st)).unwrap();
        let b_qkv1 = gpu.alloc((conv_dim * 4) as u64).unwrap();
        let b_gb1 = gpu.alloc((2 * nv * 4) as u64).unwrap();
        let b_o1 = gpu.alloc((nv * s * 4) as u64).unwrap();
        let p_ser = pipe_q4_gdn(&gpu, 1, &b_qkv1, &b_gb1, &b_st_ser, &b_o1, &b_fr).unwrap();
        let pc_ser = PcQ4Gdn { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, s_v: s as u32, conv_dim: conv_dim as u32, snap_stride: state_len as u32 };
        let mut out_ser = vec![0.0f32; n_tok * nv * s];
        for t in 0..n_tok {
            gpu.write_buf(&b_qkv1, bytemuck::cast_slice(&qkv[t * conv_dim..(t + 1) * conv_dim])).unwrap();
            gpu.write_buf(&b_gb1, bytemuck::cast_slice(&gb[t * 2 * nv..(t + 1) * 2 * nv])).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p_ser, bytemuck::bytes_of(&pc_ser), nv as u32, 4, false)], 1).unwrap();
            gpu.read_buf(&b_o1, bytemuck::cast_slice_mut(&mut out_ser[t * nv * s..(t + 1) * nv * s])).unwrap();
        }
        let mut st_ser = vec![0.0f32; state_len];
        gpu.read_buf(&b_st_ser, bytemuck::cast_slice_mut(&mut st_ser)).unwrap();

        // Chunkwise CoopMat GDN (1 dispatch!)
        let b_qkv = gpu.alloc((qkv.len() * 4) as u64).unwrap(); gpu.write_buf(&b_qkv, bytemuck::cast_slice(&qkv)).unwrap();
        let b_gb = gpu.alloc((gb.len() * 4) as u64).unwrap(); gpu.write_buf(&b_gb, bytemuck::cast_slice(&gb)).unwrap();
        let b_st_ch = gpu.alloc((state_len * 4) as u64).unwrap(); gpu.write_buf(&b_st_ch, bytemuck::cast_slice(&init_st)).unwrap();
        let b_out = gpu.alloc((n_tok * nv * s * 4) as u64).unwrap();
        let p_ch = pipe_q4_gdn_chunk(&gpu, &b_qkv, &b_gb, &b_st_ch, &b_out, &b_fr).unwrap();
        let pc_ch = PcQ4GdnChunk { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, conv_dim: conv_dim as u32, snap_stride: state_len as u32, n_tokens: n_tok as u32 };
        let gy = kernels::Q4_GDN_CHUNK_GY;
        gpu.run_items(&[Item::Dispatch2(&p_ch, bytemuck::bytes_of(&pc_ch), nv as u32, gy, false)], 1).unwrap();
        let mut out_ch = vec![0.0f32; n_tok * nv * s];
        let mut st_ch = vec![0.0f32; state_len];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut out_ch)).unwrap();
        gpu.read_buf(&b_st_ch, bytemuck::cast_slice_mut(&mut st_ch)).unwrap();

        let d_out = out_ser.iter().zip(&out_ch).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_st = st_ser.iter().zip(&st_ch).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("GDN chunkwise (N=77, non-zero init): max_out_diff={d_out:.6}, max_state_diff={d_st:.6}");
        assert!(d_out < 5e-3, "GDN chunkwise out diff {d_out}");
        assert!(d_st < 5e-3, "GDN chunkwise state diff {d_st}");
    }

    // 2. Real Qwen4-35B single-layer N=512 benchmark (nv=32, nk=16, conv_dim=8192 -> compare vs llama.cpp's 2,764 us / 82.9 ms!)
    {
        let (nv, nk, s, n_tok) = (32usize, 16usize, 128usize, 512usize);
        let conv_dim = 2 * nk * s + nv * s;
        let state_len = nv * s * s;
        let fr = frame(0, n_tok);
        let b_fr = gpu.alloc(std::mem::size_of_val(&fr) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&fr)).unwrap();
        let b_qkv = gpu.alloc((n_tok * conv_dim * 4) as u64).unwrap();
        let b_gb = gpu.alloc((n_tok * 2 * nv * 4) as u64).unwrap();
        let b_st = gpu.alloc((state_len * 4) as u64).unwrap();
        let b_out = gpu.alloc((n_tok * nv * s * 4) as u64).unwrap();
        let p_ch = pipe_q4_gdn_chunk(&gpu, &b_qkv, &b_gb, &b_st, &b_out, &b_fr).unwrap();
        let pc_ch = PcQ4GdnChunk { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, conv_dim: conv_dim as u32, snap_stride: state_len as u32, n_tokens: n_tok as u32 };
        let gy = kernels::Q4_GDN_CHUNK_GY;
        gpu.run_items(&[Item::Dispatch2(&p_ch, bytemuck::bytes_of(&pc_ch), nv as u32, gy, false)], 3).unwrap();
        let secs = gpu.run_items(&[Item::Dispatch2(&p_ch, bytemuck::bytes_of(&pc_ch), nv as u32, gy, false)], 15).unwrap();
        eprintln!("BENCH GDN chunkwise N=512 (32 heads): {:7.1} us/layer -> 30L = {:.2} ms (vs llama.cpp 82.9 ms!)",
            secs * 1e6, secs * 30e3);
    }

    // 3. QSA CoopMat FlashAttention-2 parity (N=77, pos0=15) + N=512 speed benchmark!
    {
        let (ctx, n_head, n_kv, hd, pos0, n_tok) = (128usize, 16usize, 2usize, 256usize, 15usize, 77usize);
        let total_kv = pos0 + n_tok;
        let q: Vec<f32> = (0..n_tok * n_head * hd).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let gate: Vec<f32> = (0..n_tok * n_head * hd).map(|i| ((i as f32) * 0.017).cos()).collect();
        let mut kv_u16 = vec![0u16; ctx * 2 * n_kv * hd];
        let mut k_f32 = vec![0.0f32; total_kv * n_kv * hd];
        let mut v_f32 = vec![0.0f32; total_kv * n_kv * hd];
        for p in 0..total_kv {
            for h in 0..n_kv {
                for d in 0..hd {
                    let kf = half::f16::from_f32(((p * 17 + h * 31 + d * 7) as f32 * 0.023).sin() * 0.5);
                    let vf = half::f16::from_f32(((p * 13 + h * 19 + d * 11) as f32 * 0.029).cos() * 0.5);
                    k_f32[(p * n_kv + h) * hd + d] = kf.to_f32();
                    v_f32[(p * n_kv + h) * hd + d] = vf.to_f32();
                    kv_u16[(p * 2 * n_kv + h) * hd + d] = kf.to_bits();
                    kv_u16[(p * 2 * n_kv + n_kv + h) * hd + d] = vf.to_bits();
                }
            }
        }
        let b_q = gpu.alloc((q.len() * 4) as u64).unwrap(); gpu.write_buf(&b_q, bytemuck::cast_slice(&q)).unwrap();
        let b_g = gpu.alloc((gate.len() * 4) as u64).unwrap(); gpu.write_buf(&b_g, bytemuck::cast_slice(&gate)).unwrap();
        let b_kv = gpu.alloc((kv_u16.len() * 2) as u64).unwrap(); gpu.write_buf(&b_kv, bytemuck::cast_slice(&kv_u16)).unwrap();
        let b_out = gpu.alloc((n_tok * n_head * hd * 2) as u64).unwrap();
        let fr = frame(pos0, n_tok);
        let b_fr = gpu.alloc(std::mem::size_of_val(&fr) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&fr)).unwrap();
        let p_fa = pipe_q4_qsa_fa(&gpu, &b_q, &b_g, &b_kv, &b_out, &b_fr).unwrap();
        let pc_fa = PcQ4QsaFa { layer: 0, ctx: ctx as u32, n_head: n_head as u32, n_kv: n_kv as u32, n_tokens: n_tok as u32, scale: 1.0 / (hd as f32).sqrt(), mask_stride: 0, tmask_stride: 0 };
        gpu.run_items(&[Item::Dispatch2(&p_fa, bytemuck::bytes_of(&pc_fa), (n_tok as u32).div_ceil(32), n_head as u32, false)], 1).unwrap();
        let mut got_u16 = vec![0u16; n_tok * n_head * hd];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got_u16)).unwrap();

        let mut max_d = 0.0f32;
        let sc = 1.0 / (hd as f32).sqrt();
        for t in [0usize, 15, 31, 32, 76] {
            let qpos = pos0 + t;
            for h in [0usize, 7, 8, 15] {
                let kvh = h / (n_head / n_kv);
                let mut scores = vec![0.0f32; qpos + 1];
                let mut mx = f32::NEG_INFINITY;
                for p in 0..=qpos {
                    let s: f32 = (0..hd).map(|d| q[(t * n_head + h) * hd + d] * k_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() * sc;
                    scores[p] = s;
                    mx = mx.max(s);
                }
                let mut l = 0.0f32;
                for s in &mut scores { *s = (*s - mx).exp(); l += *s; }
                for d in 0..hd {
                    let av: f32 = (0..=qpos).map(|p| scores[p] * v_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() / l;
                    let gv = gate[(t * n_head + h) * hd + d];
                    let exp_v = av / (1.0 + (-gv).exp());
                    let got_v = half::f16::from_bits(got_u16[(t * n_head + h) * hd + d]).to_f32();
                    max_d = max_d.max((got_v - exp_v).abs());
                }
            }
        }
        eprintln!("QSA FlashAttention-2 (N=77, pos0=15): max_abs_diff={max_d:.6}");
        assert!(max_d < 2e-3, "QSA FA2 diff {max_d}");

        // Bench N=512 (10 layers vs llama.cpp 7.3 ms)
        let (ctx2, n2) = (512usize, 512usize);
        let b_q2 = gpu.alloc((n2 * n_head * hd * 4) as u64).unwrap();
        let b_g2 = gpu.alloc((n2 * n_head * hd * 4) as u64).unwrap();
        let b_kv2 = gpu.alloc((ctx2 * 2 * n_kv * hd * 2) as u64).unwrap();
        let b_o2 = gpu.alloc((n2 * n_head * hd * 2) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&frame(0, n2))).unwrap();
        let p_fa2 = pipe_q4_qsa_fa(&gpu, &b_q2, &b_g2, &b_kv2, &b_o2, &b_fr).unwrap();
        let pc_fa2 = PcQ4QsaFa { layer: 0, ctx: ctx2 as u32, n_head: n_head as u32, n_kv: n_kv as u32, n_tokens: n2 as u32, scale: sc, mask_stride: 0, tmask_stride: 0 };
        gpu.run_items(&[Item::Dispatch2(&p_fa2, bytemuck::bytes_of(&pc_fa2), (n2 as u32).div_ceil(32), n_head as u32, false)], 3).unwrap();
        let secs = gpu.run_items(&[Item::Dispatch2(&p_fa2, bytemuck::bytes_of(&pc_fa2), (n2 as u32).div_ceil(32), n_head as u32, false)], 20).unwrap();
        eprintln!("BENCH QSA FlashAttention-2 N=512 (16H/2KVH, hd=256): {:6.1} us/layer -> 10L = {:.2} ms (vs llama.cpp 7.3 ms!)",
            secs * 1e6, secs * 10e3);
    }

    // 4. Q8_0 KV Cache + XMX Sparse QSA Prefill (qwen4_qsa_idx + qwen4_qsa_fa SPARSE=1) parity at pos0=2500, N=77!
    {
        let (ctx, n_head, n_kv, hd, idx_h, idx_hd, pos0, n_tok) = (4096usize, 16usize, 2usize, 256usize, 4usize, 128usize, 2500usize, 77usize);
        let max_pool = ctx / 4;
        let total_kv = pos0 + n_tok;
        let top_blk = 512usize;
        let sc = 1.0 / (hd as f32).sqrt();
        let idx_sc = 1.0 / (idx_hd as f32).sqrt();

        // Build random Q, gate, K, V, idx_q, idx_pool
        let q: Vec<f32> = (0..n_tok * n_head * hd).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
        let gate: Vec<f32> = (0..n_tok * n_head * hd).map(|i| ((i as f32) * 0.017).cos()).collect();
        let mut kv_f16 = vec![0u16; ctx * 2 * n_kv * hd];
        let mut kv_q8 = vec![0u32; ctx * 2 * n_kv * 68];
        let mut k_f32 = vec![0.0f32; total_kv * n_kv * hd];
        let mut v_f32 = vec![0.0f32; total_kv * n_kv * hd];
        let quant_head_q8 = |src: &[f32], dst: &mut [u32]| {
            let mut scales = [0u16; 8];
            for b in 0..8 {
                let sl = &src[b * 32..(b + 1) * 32];
                let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 127.0;
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                scales[b] = half::f16::from_f32(d).to_bits();
                for w in 0..8 {
                    let mut p = 0u32;
                    for j in 0..4 {
                        let qv = (sl[w * 4 + j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                        p |= (qv as u32) << (j * 8);
                    }
                    dst[4 + b * 8 + w] = p;
                }
            }
            for s2 in 0..4 {
                dst[s2] = (scales[s2 * 2] as u32) | ((scales[s2 * 2 + 1] as u32) << 16);
            }
        };
        for p in 0..total_kv {
            for h in 0..n_kv {
                let mut kh_v = vec![0.0f32; hd];
                let mut vh_v = vec![0.0f32; hd];
                for d in 0..hd {
                    let kf = half::f16::from_f32(((p * 17 + h * 31 + d * 7) as f32 * 0.023).sin() * 0.5);
                    let vf = half::f16::from_f32(((p * 13 + h * 19 + d * 11) as f32 * 0.029).cos() * 0.5);
                    kh_v[d] = kf.to_f32();
                    vh_v[d] = vf.to_f32();
                    k_f32[(p * n_kv + h) * hd + d] = kf.to_f32();
                    v_f32[(p * n_kv + h) * hd + d] = vf.to_f32();
                    kv_f16[(p * 2 * n_kv + h) * hd + d] = kf.to_bits();
                    kv_f16[(p * 2 * n_kv + n_kv + h) * hd + d] = vf.to_bits();
                }
                let base_q8 = p * 2 * n_kv * 68;
                quant_head_q8(&kh_v, &mut kv_q8[base_q8 + h * 68..base_q8 + (h + 1) * 68]);
                quant_head_q8(&vh_v, &mut kv_q8[base_q8 + (n_kv + h) * 68..base_q8 + (n_kv + h + 1) * 68]);
            }
        }
        // Build idx_q_f16 [n_tok, 4, 128] and idx_pool [max_pool, 128] with distinct scores (no ambiguous ties)
        let mut iq_f32 = vec![0.0f32; n_tok * idx_h * idx_hd];
        let mut iq_u16 = vec![0u16; n_tok * idx_h * idx_hd];
        for i in 0..iq_f32.len() {
            let v = half::f16::from_f32((((i * 37 + 13) as f32) * 0.017).sin() * 0.7);
            iq_f32[i] = v.to_f32();
            iq_u16[i] = v.to_bits();
        }
        let mut kp_f32 = vec![0.0f32; max_pool * idx_hd];
        let mut kp_u16 = vec![0u16; max_pool * idx_hd];
        for b in 0..max_pool {
            for d in 0..idx_hd {
                let amp = 0.2 + 0.8 * ((b * 97 % 643) as f32 / 643.0);
                let v = half::f16::from_f32((((b * 23 + d * 19) as f32) * 0.031).cos() * amp);
                kp_f32[b * idx_hd + d] = v.to_f32();
                kp_u16[b * idx_hd + d] = v.to_bits();
            }
        }

        let b_q = gpu.alloc((q.len() * 4) as u64).unwrap(); gpu.write_buf(&b_q, bytemuck::cast_slice(&q)).unwrap();
        let b_g = gpu.alloc((gate.len() * 4) as u64).unwrap(); gpu.write_buf(&b_g, bytemuck::cast_slice(&gate)).unwrap();
        let b_kv_f16 = gpu.alloc((kv_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&b_kv_f16, bytemuck::cast_slice(&kv_f16)).unwrap();
        let b_kv_q8 = gpu.alloc((kv_q8.len() * 4) as u64).unwrap(); gpu.write_buf(&b_kv_q8, bytemuck::cast_slice(&kv_q8)).unwrap();
        let b_iq = gpu.alloc((iq_u16.len() * 2) as u64).unwrap(); gpu.write_buf(&b_iq, bytemuck::cast_slice(&iq_u16)).unwrap();
        let b_kp = gpu.alloc((kp_u16.len() * 2) as u64).unwrap(); gpu.write_buf(&b_kp, bytemuck::cast_slice(&kp_u16)).unwrap();
        let b_sc = gpu.alloc(((n_tok * max_pool * 2).max(n_tok.div_ceil(4) * 2049 * 4)) as u64).unwrap();
        let b_sel = gpu.alloc((n_tok * top_blk * 4) as u64).unwrap();
        let b_out = gpu.alloc((n_tok * n_head * hd * 2) as u64).unwrap();
        let fr = frame(pos0, n_tok);
        let b_fr = gpu.alloc(std::mem::size_of_val(&fr) as u64).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&fr)).unwrap();

        let p_sc    = pipe_q4_qsa_idx(&gpu, 0, &b_iq, &b_kp, &b_sc, &b_sel, &b_fr).unwrap();
        let p_top   = pipe_q4_qsa_idx(&gpu, 1, &b_iq, &b_kp, &b_sc, &b_sel, &b_fr).unwrap();
        let p_union = pipe_q4_qsa_idx(&gpu, 2, &b_iq, &b_kp, &b_sc, &b_sel, &b_fr).unwrap();
        let max_valid_pool = (pos0 + n_tok) / 4;
        let n_qblks = n_tok.div_ceil(32);
        let n_grp = n_tok.div_ceil(4);
        let pc_idx = PcQ4QsaIdx { layer: 0, max_pool: max_pool as u32, q_off: 0, q_cnt: n_tok as u32, top_blk: top_blk as u32, scale: idx_sc };
        let pc_sp = PcQ4QsaFaSparse { layer: 0, ctx: ctx as u32, n_head: n_head as u32, n_kv: n_kv as u32, n_tokens: n_tok as u32, top_blk: top_blk as u32, scale: sc };

        // Also allocate Split-K (SK=8) GQA-8 XMX decode buffers to verify decode attention parity on tok 0..2!
        let b_po = gpu.alloc((2 * 8 * n_head * hd * 4) as u64).unwrap();
        let b_pml = gpu.alloc((2 * 8 * n_head * 2 * 4) as u64).unwrap();
        let b_dq8 = gpu.alloc((2 * n_head * hd) as u64).unwrap();
        let b_dsa = gpu.alloc((2 * n_head * 8 * 4) as u64).unwrap();

        if use_qsa_wave32(&gpu) {
            // Exercise dense Q8 (including the opt-in INT8 QK shader) over
            // the same keys and every causal boundary, including tail rows.
            let pc = PcQ4QsaFa { layer: 0, ctx: ctx as u32, n_head: n_head as u32,
                n_kv: n_kv as u32, n_tokens: n_tok as u32, scale: sc, mask_stride: 0, tmask_stride: 0 };
            let dense = |q8, kv: &vk::Buf| {
                let pipe = pipe_q4_qsa_fa_opt(&gpu, q8, false, &b_q, &b_g, kv, &b_out, &b_fr, &b_fr, &b_fr).unwrap();
                gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), n_qblks as u32, n_head as u32, false)], 1).unwrap();
                let mut bits = vec![0u16; n_tok * n_head * hd];
                gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut bits)).unwrap();
                bits.into_iter().map(|x| half::f16::from_bits(x).to_f32()).collect::<Vec<_>>()
            };
            let reference = dense(false, &b_kv_f16);
            let packed = dense(true, &b_kv_q8);
            for (i, (x, y)) in reference.iter().zip(packed).enumerate() {
                assert!((x - y).abs() < 0.002, "dense Q8 index={i}: {x} vs {y}");
            }
        }
        for (kv_q8_flag, b_kv_ref, tol) in [(false, &b_kv_f16, 3e-3f32), (true, &b_kv_q8, 1.5e-2f32)] {
            let p_fa_sp = pipe_q4_qsa_fa_sparse(&gpu, kv_q8_flag, &b_q, &b_g, b_kv_ref, &b_out, &b_fr, &b_sc).unwrap();
            let p_dec0 = pipe_q4_qsa_dec_xmx(&gpu, 0, kv_q8_flag, &b_q, b_kv_ref, &b_sel, &b_po, &b_pml, &b_fr).unwrap();
            let p_dec1 = pipe_q4_qsa_dec_xmx(&gpu, 1, kv_q8_flag, &b_g, &b_po, &b_pml, &b_dq8, &b_dsa, &b_fr).unwrap();
            let pc_dec = PcQ4QsaDecXmx { layer: 0, ctx: ctx as u32, n_head: n_head as u32, n_kv: n_kv as u32, top_blk: top_blk as u32, split_k: 8, scale: sc };
            gpu.run_items(&[
                Item::Dispatch2(&p_sc,    bytemuck::bytes_of(&pc_idx), n_qblks as u32, max_valid_pool.div_ceil(32) as u32, false),
                Item::Dispatch2(&p_top,   bytemuck::bytes_of(&pc_idx), n_tok as u32, 1, true),
                Item::Dispatch2(&p_union, bytemuck::bytes_of(&pc_idx), n_grp as u32, 1, true),
                Item::Dispatch2(&p_fa_sp, bytemuck::bytes_of(&pc_sp),  n_grp as u32, n_kv as u32, true),
                Item::Dispatch2(&p_dec0,  bytemuck::bytes_of(&pc_dec), 8, (2 * n_kv) as u32, true),
                Item::Dispatch2(&p_dec1,  bytemuck::bytes_of(&pc_dec), n_head as u32, 2, true),
            ], 1).unwrap();
            let mut got_u16 = vec![0u16; n_tok * n_head * hd];
            gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got_u16)).unwrap();
            let mut got_sel = vec![0u32; n_tok * top_blk];
            gpu.read_buf(&b_sel, bytemuck::cast_slice_mut(&mut got_sel)).unwrap();
            let mut got_dq8 = vec![0i8; 2 * n_head * hd];
            let mut got_dsa = vec![0.0f32; 2 * n_head * 8];
            gpu.read_buf(&b_dq8, bytemuck::cast_slice_mut(&mut got_dq8)).unwrap();
            gpu.read_buf(&b_dsa, bytemuck::cast_slice_mut(&mut got_dsa)).unwrap();
            let mut max_dec_d = 0.0f32;
            for t in 0..2 {
                for h in 0..n_head {
                    for d in 0..hd {
                        let ref_v = half::f16::from_bits(got_u16[(t * n_head + h) * hd + d]).to_f32();
                        let dec_v = (got_dq8[(t * n_head + h) * hd + d] as f32) * got_dsa[(t * n_head + h) * 8 + d / 32];
                        max_dec_d = max_dec_d.max((dec_v - ref_v).abs());
                    }
                }
            }
            eprintln!("QSA Split-K=8 GQA-8 XMX Decode (pos0=2500, M=2, kv_q8={kv_q8_flag}): max_abs_vs_prefill={max_dec_d:.5}");
            assert!(max_dec_d < 5e-3, "Split-K GQA-8 XMX decode diff {max_dec_d}");

            // Check exact 512 unique blocks per query AND attention output vs CPU sparse oracle!
            let mut max_d = 0.0f32;
            for t in [0usize, 15, 31, 32, 76] {
                let qpos = pos0 + t;
                let np = (qpos + 1) / 4;
                let sel_row = &got_sel[t * top_blk..(t + 1) * top_blk];
                let uniq: std::collections::HashSet<u32> = sel_row.iter().copied().collect();
                assert_eq!(uniq.len(), top_blk, "expected {top_blk} unique blocks for tok {t}, got {}", uniq.len());

                let mut active_pos = Vec::with_capacity(top_blk * 4 + 4);
                for &b in sel_row {
                    assert!((b as usize) < np, "out-of-range block {b} >= {np}");
                    for s in 0..4 { active_pos.push(b as usize * 4 + s); }
                }
                for p in (np * 4)..=qpos { active_pos.push(p); }

                let mut cpu_sc: Vec<(f32, usize)> = (0..np).map(|b| {
                    let mut sum = 0.0f32;
                    for h in 0..idx_h {
                        let d: f32 = (0..idx_hd).map(|j| iq_f32[(t * idx_h + h) * idx_hd + j] * kp_f32[b * idx_hd + j]).sum();
                        sum += d.max(0.0);
                    }
                    (half::f16::from_f32(sum * idx_sc).to_f32(), b)
                }).collect();
                cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0));
                let kth_score = cpu_sc[top_blk - 1].0;
                for &(s_b, b) in &cpu_sc {
                    if s_b > kth_score + 1e-2 { assert!(uniq.contains(&(b as u32)), "missed strictly top block {b}"); }
                }

                for h in [0usize, 7, 15] {
                    let kvh = h / (n_head / n_kv);
                    let mut scores = Vec::with_capacity(active_pos.len());
                    let mut mx = f32::NEG_INFINITY;
                    for &p in &active_pos {
                        let s: f32 = (0..hd).map(|d| q[(t * n_head + h) * hd + d] * k_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() * sc;
                        scores.push(s);
                        mx = mx.max(s);
                    }
                    let mut l = 0.0f32;
                    for s in &mut scores { *s = (*s - mx).exp(); l += *s; }
                    for d in 0..hd {
                        let av: f32 = active_pos.iter().zip(&scores).map(|(&p, &w)| w * v_f32[(p * n_kv + kvh) * hd + d]).sum::<f32>() / l;
                        let gv = gate[(t * n_head + h) * hd + d];
                        let exp_v = av / (1.0 + (-gv).exp());
                        let got_v = half::f16::from_bits(got_u16[(t * n_head + h) * hd + d]).to_f32();
                        assert!(got_v.is_finite() && exp_v.is_finite());
                        max_d = max_d.max((got_v - exp_v).abs());
                    }
                }
            }
            eprintln!("QSA GQA-8 Gather SPARSE XMX Prefill (pos0=2500, N=77, kv_q8={kv_q8_flag}): exact 512/512 blocks, max_abs_diff={max_d:.6}");
            assert!(max_d < tol, "Sparse GQA-8 FA2 kv_q8={kv_q8_flag} diff {max_d} >= {tol}");
        }
    }
}
