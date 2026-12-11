//! GPU-vs-CPU bit-exact parity & Arc B390 speed benchmark for Vulkan `q6kp_screen.comp`
//! (Planar `Q6KP` hi4+lo2 zero-extra-VRAM screened exact `lm_head` vs full `Q6_K` `gemv_kq.comp`).

use kernels::qwen4::*;
use quant::{dequant_row, quantize_acts, segments, Canonical, STREAM_CODES};
use vk::{Gpu, Item};

fn make_q6k_matrix(rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let nb = k / 256;
    let bb = 210usize;
    let mut raw = vec![0u8; rows * nb * bb];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = (((i.wrapping_mul(37) + 13) ^ (i >> 4)) & 0xFF) as u8;
    }
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            let s = half::f16::from_f32(0.0004 + ((r * nb + b) % 9) as f32 * 0.0001).to_bits().to_le_bytes();
            raw[off + 208..off + 210].copy_from_slice(&s);
        }
    }
    let segs = segments(Canonical::Q6K);
    let mut codes = Vec::with_capacity(rows * nb * 192);
    let mut params = Vec::with_capacity(rows * nb * 18);
    for blk in raw.chunks_exact(bb) {
        for &(stream, src, len) in segs {
            let (src, len) = (src as usize, len as usize);
            if stream == STREAM_CODES {
                codes.extend_from_slice(&blk[src..src + len]);
            } else {
                params.extend_from_slice(&blk[src..src + len]);
            }
        }
    }
    let mut w_f32 = vec![0.0f32; rows * k];
    for r in 0..rows {
        dequant_row(Canonical::Q6K, &raw[r * nb * bb..(r + 1) * nb * bb], &mut w_f32[r * k..(r + 1) * k]);
    }
    (codes, params, w_f32)
}

#[test]
fn q6kp_screened_lm_head_bit_exact_and_speed() {
    let Ok(gpu) = Gpu::new() else { return; };
    let dummy = gpu.alloc(64).unwrap();

    // 1. Exactness test on `rows=4096, k=2048` across M=1, M=2, and M=4 (including CPU vs GPU repack parity!)
    for m in [1usize, 2usize, 4usize] {
        let (rows, k) = (4096usize, 2048usize);
        let nb = k / 256;
        let (codes, mut params, w_f32) = make_q6k_matrix(rows, k);
        params.resize(params.len().next_multiple_of(4), 0);
        // Build peaked hidden states pointing toward specific real rows (with noise)
        let mut x_q8_all = Vec::with_capacity(m * k);
        let mut x_sa_all = Vec::with_capacity(m * (k / 32));
        for t in 0..m {
            let tgt_row = [1337, 2901, 412, 3899][t];
            let x: Vec<f32> = (0..k).map(|j| {
                let sig = w_f32[tgt_row * k + j] * 8.0;
                let n = (((t * 997 + j * 19 + 5) % 61) as f32 - 30.0) * 0.015;
                sig + n
            }).collect();
            let (q8, sa) = quantize_acts(&x);
            x_q8_all.extend_from_slice(&q8);
            x_sa_all.extend_from_slice(&sa);
        }

        let b_src = gpu.alloc(codes.len() as u64).unwrap();
        let b_q6p = gpu.alloc(codes.len() as u64).unwrap();
        let b_par = gpu.alloc(params.len() as u64).unwrap();
        let b_q8  = gpu.alloc(x_q8_all.len() as u64).unwrap();
        let b_sa  = gpu.alloc((x_sa_all.len() * 4) as u64).unwrap();
        let b_xm  = gpu.alloc((m * (k / 16) * 4 * 4) as u64).unwrap();
        let b_up  = gpu.alloc((m * rows * 4) as u64).unwrap();
        let b_met = gpu.alloc(2200 * 4).unwrap();
        let b_am  = gpu.alloc((m * 4) as u64).unwrap();
        let b_lg  = gpu.alloc((m * rows * 4) as u64).unwrap();
        gpu.write_buf(&b_src, &codes).unwrap();
        gpu.write_buf(&b_par, &params).unwrap();
        gpu.write_buf(&b_q8, bytemuck::cast_slice(&x_q8_all)).unwrap();
        gpu.write_buf(&b_sa, bytemuck::cast_slice(&x_sa_all)).unwrap();

        let pc = PcQ6kp { n_rows: rows as u32, k: k as u32, lo2_off_u32: (rows * nb * 32) as u32, pad: 0 };
        let pcb = bytemuck::bytes_of(&pc);
        let p_repack = pipe_q6kp_op(&gpu, Q6KP_OP_REPACK, 1, &b_q6p, &b_src, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let p_xm     = pipe_q6kp_op(&gpu, Q6KP_OP_XMETA, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
        let p_scr    = pipe_q6kp_op(&gpu, Q6KP_OP_SCREEN, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
        let p_seed   = pipe_q6kp_op(&gpu, Q6KP_OP_SEED, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
        let p_resc   = pipe_q6kp_op(&gpu, Q6KP_OP_RESCORE, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
        let p_fin    = pipe_q6kp_op(&gpu, Q6KP_OP_FINALIZE, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
        let p_full   = pipe_q6kp_op(&gpu, Q6KP_OP_FULL_LOGITS, m as u32, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_lg).unwrap();

        gpu.run_items(&[
            Item::Dispatch3(&p_repack, pcb, (rows * nb * 16).div_ceil(128) as u32, 1, 1, false),
            Item::Dispatch3(&p_xm, pcb, m as u32, 1, 1, true),
            Item::Dispatch3(&p_scr, pcb, 128, 1, 1, true),
            Item::Dispatch3(&p_seed, pcb, m as u32, 1, 1, true),
            Item::Dispatch3(&p_resc, pcb, 64, m as u32, 1, true),
            Item::Dispatch3(&p_fin, pcb, m as u32, 1, 1, true),
            Item::Dispatch3(&p_full, pcb, rows.div_ceil(4) as u32, 1, 1, true),
        ], 1).unwrap();

        if m == 1 {
            let (cpu_planar, cpu_lo2) = repack_q6k_to_q6kp_cpu(&codes, rows, k);
            assert_eq!(cpu_lo2, pc.lo2_off_u32);
            let mut gpu_planar = vec![0u8; cpu_planar.len()];
            gpu.read_buf(&b_q6p, &mut gpu_planar).unwrap();
            assert_eq!(cpu_planar, gpu_planar, "repack_q6k_to_q6kp_cpu must match Q6KP_OP_REPACK byte-for-byte");
        }

        let mut got_am = vec![0u32; m];
        let mut got_lg = vec![0.0f32; m * rows];
        gpu.read_buf(&b_am, bytemuck::cast_slice_mut(&mut got_am)).unwrap();
        gpu.read_buf(&b_lg, bytemuck::cast_slice_mut(&mut got_lg)).unwrap();

        for t in 0..m {
            let mut max_err = 0.0f32;
            let mut best_r = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for r in 0..rows {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    let xq = x_q8_all[t * k + j] as f64 * x_sa_all[t * (k / 32) + j / 32] as f64;
                    ref_v += w_f32[r * k + j] as f64 * xq;
                }
                let gv = got_lg[t * rows + r];
                max_err = max_err.max((ref_v as f32 - gv).abs());
                if gv > best_v { best_v = gv; best_r = r; }
            }
            let max_ref = got_lg[t * rows..(t + 1) * rows].iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            eprintln!("Q6KP M={m} tok={t}: full max_abs={max_err:.6} (rel={:.2e}) | full_argmax={best_r} screened_argmax={}", max_err / max_ref, got_am[t]);
            assert!(max_err / max_ref < 1e-5, "Q6KP full_logits rel err {}", max_err / max_ref);
            assert_eq!(got_am[t], best_r as u32, "Q6KP screened argmax mismatch!");
        }
    }
}

#[test]
#[ignore]
fn q6kp_vs_kq_248k_interleaved_bench() {
    let Ok(gpu) = Gpu::new() else { return; };
    let dummy = gpu.alloc(64).unwrap();
    let (rows, k) = (248_320usize, 2048usize);
    let nb = k / 256;
    // Fast synthetic Q6_K rows (417 MB!)
    let mut codes = vec![0u8; rows * nb * 192];
    let mut params = vec![0u8; (rows * nb * 18).next_multiple_of(4)];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(2654435761) >> 24) & 0xFF) as u8;
    }
    let sc_h = half::f16::from_f32(0.0005).to_bits().to_le_bytes();
    for r in 0..rows {
        for b in 0..nb {
            let po = (r * nb + b) * 18;
            for j in 0..16 {
                params[po + j] = (((r * 13 + b * 7 + j * 5) % 63) as i8 - 31) as u8;
            }
            params[po + 16] = sc_h[0];
            params[po + 17] = sc_h[1];
        }
    }
    // Realistic peaked hidden state pointing along row 42000 (typical logit gap ~5 over rest of vocab)
    let mut row42 = vec![0.0f32; k];
    {
        let mut raw_r = vec![0u8; nb * 210];
        for b in 0..nb {
            let co = (42000 * nb + b) * 192;
            let po = (42000 * nb + b) * 18;
            raw_r[b * 210..b * 210 + 192].copy_from_slice(&codes[co..co + 192]);
            raw_r[b * 210 + 192..b * 210 + 210].copy_from_slice(&params[po..po + 18]);
        }
        dequant_row(Canonical::Q6K, &raw_r, &mut row42);
    }
    let x: Vec<f32> = (0..k).map(|j| row42[j] * 40.0 + (((j * 17 + 3) % 41) as f32 - 20.0) * 0.02).collect();
    let (q8, sa) = quantize_acts(&x);

    let b_src = gpu.alloc(codes.len() as u64).unwrap();
    let b_q6p = gpu.alloc(codes.len() as u64).unwrap();
    let b_par = gpu.alloc(params.len() as u64).unwrap();
    let b_q8  = gpu.alloc(q8.len() as u64).unwrap();
    let b_sa  = gpu.alloc((sa.len() * 4) as u64).unwrap();
    let b_xm  = gpu.alloc(((k / 16) * 4 * 4) as u64).unwrap();
    let b_up  = gpu.alloc((rows * 4) as u64).unwrap();
    let b_met = gpu.alloc(2100 * 4).unwrap();
    let b_am  = gpu.alloc(16).unwrap();
    let b_lg  = gpu.alloc((rows * 4) as u64).unwrap();
    gpu.write_buf(&b_src, &codes).unwrap();
    gpu.write_buf(&b_par, &params).unwrap();
    gpu.write_buf(&b_q8, bytemuck::cast_slice(&q8)).unwrap();
    gpu.write_buf(&b_sa, bytemuck::cast_slice(&sa)).unwrap();

    let pc = PcQ6kp { n_rows: rows as u32, k: k as u32, lo2_off_u32: (rows * nb * 32) as u32, pad: 0 };
    let pcb = bytemuck::bytes_of(&pc);
    let p_repack = pipe_q6kp_op(&gpu, Q6KP_OP_REPACK, 1, &b_q6p, &b_src, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    gpu.run_items(&[Item::Dispatch3(&p_repack, pcb, (rows * nb * 16).div_ceil(128) as u32, 1, 1, false)], 1).unwrap();

    // Baseline: gemv_kq (Q6_K) + 2-stage argmax
    let p_kq = gpu.new_pipe(kernels::KQ_SPV, &[&b_src, &b_par, &b_q8, &b_sa, &b_lg], 8, 256, &[(0, 7), (1, 192), (2, 18)]).unwrap();
    let pc_kq = kernels::PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
    let kq_items = [Item::Dispatch3(&p_kq, bytemuck::bytes_of(&pc_kq), (rows as u32).div_ceil(8), 1, 1, false)];

    // Screened Q6KP M=1
    let p_xm   = pipe_q6kp_op(&gpu, Q6KP_OP_XMETA, 1, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
    let p_scr  = pipe_q6kp_op(&gpu, Q6KP_OP_SCREEN, 1, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
    let p_seed = pipe_q6kp_op(&gpu, Q6KP_OP_SEED, 1, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
    let p_resc = pipe_q6kp_op(&gpu, Q6KP_OP_RESCORE, 1, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
    let p_fin  = pipe_q6kp_op(&gpu, Q6KP_OP_FINALIZE, 1, &b_q6p, &b_par, &b_q8, &b_sa, &b_xm, &b_up, &b_met, &b_am).unwrap();
    let scr_items = [
        Item::Dispatch3(&p_xm, pcb, 1, 1, 1, false),
        Item::Dispatch3(&p_scr, pcb, 128, 1, 1, true),
        Item::Dispatch3(&p_seed, pcb, 1, 1, 1, true),
        Item::Dispatch3(&p_resc, pcb, 64, 1, 1, true),
        Item::Dispatch3(&p_fin, pcb, 1, 1, 1, true),
    ];

    // Warmup + verify argmax parity
    let _ = gpu.run_items(&kq_items, 3).unwrap();
    let _ = gpu.run_items(&scr_items, 3).unwrap();
    let mut lg = vec![0.0f32; rows];
    let mut am = [0u32; 1];
    gpu.read_buf(&b_lg, bytemuck::cast_slice_mut(&mut lg)).unwrap();
    gpu.read_buf(&b_am, bytemuck::cast_slice_mut(&mut am)).unwrap();
    let kq_arg = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    assert_eq!(am[0], kq_arg, "248K screened argmax != kq argmax!");

    // Interleaved A-B-B-A benchmark (10 iters each!)
    let t_a1 = gpu.run_items(&kq_items, 10).unwrap() * 1e3;
    let t_b1 = gpu.run_items(&scr_items, 10).unwrap() * 1e3;
    let t_b2 = gpu.run_items(&scr_items, 10).unwrap() * 1e3;
    let t_a2 = gpu.run_items(&kq_items, 10).unwrap() * 1e3;
    let avg_a = 0.5 * (t_a1 + t_a2);
    let avg_b = 0.5 * (t_b1 + t_b2);
    eprintln!(
        "248K x 2048 Q6_K LM head (A-B-B-A, argmax={kq_arg}):\n  gemv_kq (full 417 MB): {:.3} / {:.3} ms (avg {:.3} ms = {:.1} GB/s)\n  Q6KP screened (290 MB): {:.3} / {:.3} ms (avg {:.3} ms, {:.2}x speedup, saved {:.3} ms/tok!)",
        t_a1, t_a2, avg_a, 417.17 / avg_a,
        t_b1, t_b2, avg_b, avg_a / avg_b, avg_a - avg_b
    );
}
