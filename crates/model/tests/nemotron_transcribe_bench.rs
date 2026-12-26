//! Apple Silicon Metal microbenchmark for exact **Nemotron 3.5 Transcribe 30B-A4B** shapes:
//! - Batched GPU timing (16 dispatches per `RecordedCmd`) to eliminate ~0.18 ms Metal host round-trip
//! - Bucket 1: LLM `IQ4_NL` dense + MoE `M=1` / `M=4` decode (vs `Q4_0` ceiling) & `BF16` LM head
//! - Bucket 2: LLM `IQ4_NL` dense prefill (`64x64` MPP vs `64x128`/`128x64`) & grouped MoE prefill (`196`/`392` tok)
//! - Bucket 3: PEE 63L encoder F16 GEMM + `pee_attn_d128` + `nemotron_pee_ops` (`126f`/`322f`)
//!
//! Run: `cargo test --release --locked --features metal -p model --test nemotron_transcribe_bench -- --ignored --nocapture`
#![cfg(all(feature = "vulkan", target_os = "macos"))]

use kernels::inkling::{pipe_id_misc_m_tab_rows, PcIdMisc, MISC_IQ4_NL, MISC_Q4_0};
use kernels::nemotron3_diar::{diar_push, pipe_diar_op, DIAR_OP_BIAS_GELU_ERF_F16, DIAR_WG_ELEMENTWISE};
use kernels::nemotron_h::{nh_op_push, pipe_nh_moe_mm, pipe_nh_ssd_chunk, PcNhMoeMm, NH_MOE_BM, NH_OP_MAMBA2_SSM_SCAN};
use kernels::nemotron_pee::{
    pee_push, pipe_pee_attn, pipe_pee_op, PEE_ATTN_ROWS, PEE_OP_FUSE_INPLACE_F16, PEE_OP_QKV_NORM_ROPE,
};
use kernels::qwen4::{
    pipe_q4_mm_acc, pipe_q4_mm_q8, pipe_q4_op, q4_op_push, PcQ4Mm, Q4_MM_F16, Q4_MM_IQ4NL, Q4_MOE_IQ4NL, Q4_OP_GEMV_BF16,
};
use kernels::whisper::whisp_push;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe};

fn alloc_zero(gpu: &Gpu, bytes: usize) -> Buf {
    let b = gpu.alloc((bytes.max(16) as u64).next_multiple_of(16)).unwrap();
    let z = vec![0u8; bytes.min(64 << 20)];
    if !z.is_empty() && z.len() == bytes {
        gpu.write_buf(&b, &z).unwrap();
    }
    b
}

/// Time a single dispatch amortized over `reps` back-to-back dispatches inside one `RecordedCmd`.
fn time_op(gpu: &Gpu, pipe: &Pipe, push: &[u8], gx: u32, gy: u32, reps: usize, iters: usize) -> f64 {
    let items: Vec<Item> = (0..reps)
        .map(|i| Item::Dispatch3(pipe, push, gx, gy, 1, i > 0))
        .collect();
    let cmd = gpu.record_items(&items).unwrap();
    for _ in 0..3 {
        gpu.submit_recorded(&cmd).unwrap();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        gpu.submit_recorded(&cmd).unwrap();
        times.push((t0.elapsed().as_secs_f64() * 1e3) / reps as f64);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

#[test]
#[ignore = "Apple Silicon Metal M4 microbenchmark for Nemotron 3.5 Transcribe 30B-A4B shapes"]
fn bench_nemotron_transcribe_30b_metal() {
    let gpu = Gpu::new().expect("Metal GPU");
    let dm = alloc_zero(&gpu, 64);

    println!("\n=== BUCKET 1: LLM IQ4_NL Decode & MTP Verify (M=1, M=4) + Q4_0 fast-path ref + BF16 LM Head ===");
    let w_codes = gpu.alloc(128 * 1024 * 1024).unwrap();
    let w_params = gpu.alloc(16 * 1024 * 1024).unwrap();
    let q8_act = alloc_zero(&gpu, 4 * 6 * 4096);
    let sa_act = alloc_zero(&gpu, 4 * 6 * 128 * 4);
    let out_buf = alloc_zero(&gpu, 4 * 6 * 8384 * 4);
    let zero_id = alloc_zero(&gpu, 4);
    let one_f32 = gpu.alloc(64 * 4).unwrap();
    gpu.write_buf(&one_f32, bytemuck::cast_slice(&[1.0f32; 64])).unwrap();
    // Exact `gemv_id_misc` M=4 dedup layout: [n_unique=1, eid=0, cnt=4, sl0=0, sl1=1, sl2=2, sl3=3]
    let dense_dedup4 = gpu.alloc(64).unwrap();
    gpu.write_buf(&dense_dedup4, bytemuck::cast_slice(&[1u32, 0, 4, 0, 1, 2, 3])).unwrap();

    for &(label, rows, k) in &[
        ("ssm_in  8384x2688", 8384u32, 2688u32),
        ("ssm_out 2688x4096", 2688u32, 4096u32),
        ("sh_up   3712x2688", 3712u32, 2688u32),
        ("sh_down 2688x3712", 2688u32, 3712u32),
    ] {
        let bytes_w = (rows as f64) * (k as f64) * (18.0 / 32.0);
        for m in [1u32, 4u32] {
            let ids = if m == 1 { &zero_id } else { &dense_dedup4 };
            let pc = PcIdMisc {
                n_rows: rows,
                n_blocks: k / 32,
                act_stride_u32: if m > 1 { k / 4 } else { 0 },
                sa_stride: if m > 1 { k / 32 } else { 0 },
                apply_rw: u32::from(m > 1),
            };
            let p1 = pipe_id_misc_m_tab_rows(&gpu, MISC_IQ4_NL, m, false, &w_codes, &w_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let p2 = pipe_id_misc_m_tab_rows(&gpu, MISC_IQ4_NL, m, true, &w_codes, &w_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let pq4 = pipe_id_misc_m_tab_rows(&gpu, MISC_Q4_0, m, true, &w_codes, &w_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let ms1 = time_op(&gpu, &p1, bytemuck::bytes_of(&pc), rows.div_ceil(8), 1, 16, 15);
            let ms2 = time_op(&gpu, &p2, bytemuck::bytes_of(&pc), rows.div_ceil(16), 1, 16, 15);
            let msq = time_op(&gpu, &pq4, bytemuck::bytes_of(&pc), rows.div_ceil(16), 1, 16, 15);
            if m == 4 {
                let pm32 = pipe_q4_mm_q8(&gpu, Q4_MM_IQ4NL, 0, 32, 8, &w_codes, &w_params, &q8_act, &out_buf, &dm, &sa_act).unwrap();
                let pm64 = pipe_q4_mm_q8(&gpu, Q4_MM_IQ4NL, 0, 64, 8, &w_codes, &w_params, &q8_act, &out_buf, &dm, &sa_act).unwrap();
                let pc_mm = PcQ4Mm { m: rows, n: 4, k, split_k: 1, hc: 1 };
                let mm32 = time_op(&gpu, &pm32, bytemuck::bytes_of(&pc_mm), rows.div_ceil(32), 1, 16, 15);
                let mm64 = time_op(&gpu, &pm64, bytemuck::bytes_of(&pc_mm), rows.div_ceil(64), 1, 16, 15);
                println!(
                    "  dense {label} M=4: iq4_2r={ms2:.3}ms({:.1}GB/s) | mm_q8_32x8={mm32:.3}ms({:.1}GB/s) | mm_q8_64x8={mm64:.3}ms({:.1}GB/s)",
                    bytes_w / (ms2 * 1e6), bytes_w / (mm32 * 1e6), bytes_w / (mm64 * 1e6)
                );
            } else {
                println!(
                    "  dense {label} M={m}: iq4_1r={ms1:.3}ms({:.1}GB/s) | iq4_2r={ms2:.3}ms({:.1}GB/s) | q4_0_2r={msq:.3}ms({:.1}GB/s)",
                    bytes_w / (ms1 * 1e6), bytes_w / (ms2 * 1e6), bytes_w / (msq * 1e6)
                );
            }
        }
    }

    // MoE IQ4_NL decode (128E top-6): M=1 (6 active experts) and M=4 (24 slots -> 18 unique experts, stride 2+M=6)
    let moe_ids1 = gpu.alloc(64).unwrap();
    gpu.write_buf(&moe_ids1, bytemuck::cast_slice(&[0u32, 17, 35, 64, 91, 120])).unwrap();
    let mut dedup_m4 = vec![0u32; 1 + 24 * 6];
    dedup_m4[0] = 18; // n_unique = 18
    for i in 0..18u32 {
        let base = 1 + (i * 6) as usize;
        dedup_m4[base] = (i * 7) % 128; // eid
        if i < 6 {
            dedup_m4[base + 1] = 2; // cnt = 2
            dedup_m4[base + 2] = i;
            dedup_m4[base + 3] = 6 + i;
        } else {
            dedup_m4[base + 1] = 1; // cnt = 1
            dedup_m4[base + 2] = 6 + i;
        }
    }
    let moe_dedup4 = gpu.alloc((dedup_m4.len() * 4) as u64).unwrap();
    gpu.write_buf(&moe_dedup4, bytemuck::cast_slice(&dedup_m4)).unwrap();

    let moe_codes = gpu.alloc(128 * 1856 * (2688 / 32) * 16).unwrap();
    let moe_params = gpu.alloc(128 * 1856 * (2688 / 32) * 2).unwrap();
    for &(label, rows, k, is_down) in &[
        ("moe_up   1856x2688", 1856u32, 2688u32, false),
        ("moe_down 2688x1856", 2688u32, 1856u32, true),
    ] {
        for m in [1u32, 4u32] {
            let n_exp_read = if m == 1 { 6.0 } else { 18.0 };
            let bytes_w = n_exp_read * (rows as f64) * (k as f64) * (18.0 / 32.0);
            let ids = if m == 1 { &moe_ids1 } else { &moe_dedup4 };
            let apply_rw = u32::from(is_down || m > 1) | (6u32 << 24);
            let pc = PcIdMisc {
                n_rows: rows,
                n_blocks: k / 32,
                act_stride_u32: if (apply_rw & 0xFF) != 0 { k / 4 } else { 0 },
                sa_stride: if (apply_rw & 0xFF) != 0 { k / 32 } else { 0 },
                apply_rw,
            };
            let p1 = pipe_id_misc_m_tab_rows(&gpu, MISC_IQ4_NL, m, false, &moe_codes, &moe_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let p2 = pipe_id_misc_m_tab_rows(&gpu, MISC_IQ4_NL, m, true, &moe_codes, &moe_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let pq4 = pipe_id_misc_m_tab_rows(&gpu, MISC_Q4_0, m, true, &moe_codes, &moe_params, &q8_act, &sa_act, ids, &one_f32, &out_buf, &dm).unwrap();
            let ms1 = time_op(&gpu, &p1, bytemuck::bytes_of(&pc), rows.div_ceil(8), m * 6, 8, 15);
            let ms2 = time_op(&gpu, &p2, bytemuck::bytes_of(&pc), rows.div_ceil(16), m * 6, 8, 15);
            let msq = time_op(&gpu, &pq4, bytemuck::bytes_of(&pc), rows.div_ceil(16), m * 6, 8, 15);
            println!(
                "  {label} M={m} ({n_exp_read:.0}E): iq4_1r={ms1:.3}ms({:.1}GB/s) | iq4_2r={ms2:.3}ms({:.1}GB/s) | q4_0_2r={msq:.3}ms({:.1}GB/s) [23L={:.1}ms->{:.1}ms]",
                bytes_w / (ms1 * 1e6), bytes_w / (ms2 * 1e6), bytes_w / (msq * 1e6), ms1 * 23.0, msq * 23.0
            );
        }
    }

    let head_w = gpu.alloc(131_072 * 2688 * 2).unwrap();
    let head_x = alloc_zero(&gpu, 4 * 2688 * 4);
    let head_y = alloc_zero(&gpu, 4 * 131_072 * 4);
    for m in [1u32, 4u32] {
        let p = pipe_q4_op(&gpu, Q4_OP_GEMV_BF16, m, &head_w, &head_x, &head_y, &dm, &dm, &dm).unwrap();
        let push = q4_op_push(Q4_OP_GEMV_BF16, 131_072, 2688, 0, 0, 0, 0.0, 0.0);
        let ms = time_op(&gpu, &p, &push, 131_072u32.div_ceil(8), 1, 4, 9);
        let bw = (131_072.0 * 2688.0 * 2.0) / (ms * 1e6);
        println!("  lm_head BF16 131072x2688 M={m}: {ms:.3} ms ({bw:.1} GB/s)");
    }
    drop((head_w, head_x, head_y));

    println!("\n=== BUCKET 2: LLM IQ4_NL Prefill (N=196, N=392) & Grouped MoE Prefill ===");
    let x_f16 = alloc_zero(&gpu, 512 * 5120 * 2);
    let y_f32 = alloc_zero(&gpu, 512 * 8384 * 4);
    for n in [196u32, 392u32] {
        for &(label, m, k) in &[
            ("ssm_in  8384x2688", 8384u32, 2688u32),
            ("ssm_out 2688x4096", 2688u32, 4096u32),
            ("sh_up   3712x2688", 3712u32, 2688u32),
        ] {
            let p = pipe_q4_mm_acc(&gpu, Q4_MM_IQ4NL, true, 0, 64, 64, false, &w_codes, &w_params, &x_f16, &y_f32, &dm, &dm).unwrap();
            let pc = PcQ4Mm { m, n, k, split_k: 1, hc: 1 };
            let ms = time_op(&gpu, &p, bytemuck::bytes_of(&pc), m.div_ceil(64), n.div_ceil(64), 4, 9);
            let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (ms * 1e9);
            println!("  dense IQ4_NL {label} N={n} (64x64 MPP): {ms:.3} ms ({tflops:.2} TFLOPS, 23L={:.1} ms)", ms * 23.0);
        }
    }

    let sslots = alloc_zero(&gpu, 512 * 6 * 4);
    let moe_rw = gpu.alloc(512 * 6 * 4).unwrap();
    gpu.write_buf(&moe_rw, bytemuck::cast_slice(&vec![0.16f32; 512 * 6])).unwrap();
    let moe_pf_x = alloc_zero(&gpu, 512 * 6 * 2688 * 2);
    let moe_pf_out = alloc_zero(&gpu, 512 * 6 * 2688 * 4);
    for (n_tok, avg_cnt) in [(196u32, 9u32), (392u32, 18u32)] {
        let mut ttab = vec![0u32; 1 + 128 * 3];
        ttab[0] = 128;
        let mut cur = 0u32;
        for e in 0..128u32 {
            ttab[1 + e as usize * 3] = e;
            ttab[1 + e as usize * 3 + 1] = cur;
            ttab[1 + e as usize * 3 + 2] = avg_cnt;
            cur = (cur + avg_cnt) % (n_tok * 6 - avg_cnt);
        }
        let b_ttab = gpu.alloc((ttab.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_ttab, bytemuck::cast_slice(&ttab)).unwrap();
        for &(label, mode, out_f16, m, k) in &[
            ("moe_up   1856x2688", 0u32, 1u32, 1856u32, 2688u32),
            ("moe_down 2688x1856", 1u32, 0u32, 2688u32, 1856u32),
        ] {
            let p = pipe_nh_moe_mm(&gpu, mode, Q4_MOE_IQ4NL, out_f16, [&moe_codes, &moe_params, &moe_pf_x, &sslots, &b_ttab, &moe_rw, &moe_pf_out, &dm]).unwrap();
            let pc = PcNhMoeMm { m, k, k_exp: 6 };
            let ms = time_op(&gpu, &p, bytemuck::bytes_of(&pc), m.div_ceil(NH_MOE_BM), 128, 3, 9);
            let bw = (128.0 * m as f64 * k as f64 * (18.0 / 32.0)) / (ms * 1e6);
            println!("  grouped {label} N={n_tok} (128E x cnt={avg_cnt}): {ms:.3} ms ({bw:.1} GB/s, 23L={:.1} ms)", ms * 23.0);
        }
    }

    // Mamba-2 SSD chunk prefill (H=64, P=64, N=128, G=8, 23 layers)
    let (h_ssm, p_ssm, n_ssm, g_ssm) = (64usize, 64usize, 128usize, 8usize);
    let d_inner = h_ssm * p_ssm;
    let d_xbc = d_inner + 2 * g_ssm * n_ssm;
    let d_in = d_inner + d_xbc + h_ssm;
    let b_zxbc = alloc_zero(&gpu, 512 * d_in * 4);
    let b_xbc = alloc_zero(&gpu, 512 * d_xbc * 4);
    let b_prm = alloc_zero(&gpu, 3 * h_ssm * 4);
    let b_st = alloc_zero(&gpu, d_inner * n_ssm * 4);
    let b_sy = alloc_zero(&gpu, 512 * d_inner * 4);
    let p_ssd = pipe_nh_ssd_chunk(&gpu, [&b_zxbc, &b_xbc, &b_prm, &b_st, &b_sy, &dm]).unwrap();
    for n_tok in [196u32, 392u32] {
        let a1 = (h_ssm as u32) | ((p_ssm as u32) << 16);
        let a2 = (n_ssm as u32) | ((g_ssm as u32) << 16);
        let meta = 1u32 << 12;
        let pc = nh_op_push(NH_OP_MAMBA2_SSM_SCAN, d_inner as u32, a1, a2, n_tok, meta, 0.0, 0.0);
        let ms = time_op(&gpu, &p_ssd, bytemuck::bytes_of(&pc), h_ssm as u32, 1, 8, 15);
        println!("  mamba2_ssd_chunk N={n_tok} (H=64,P=64,N=128): {ms:.3} ms (23L={:.1} ms)", ms * 23.0);
    }

    println!("\n=== BUCKET 3: PEE 63L Encoder Amortized GPU Times (126f = 10s, 322f = 25.7s) ===");
    let f16_w = gpu.alloc(5120 * 1280 * 2).unwrap();
    let f16_y = alloc_zero(&gpu, 640 * 5120 * 2);
    for t_enc in [126u32, 322u32] {
        let mut total_mm = 0.0f64;
        for &(label, m, k, count) in &[
            ("ASR qkv  3840x1280", 3840u32, 1280u32, 32usize),
            ("ASR out  1280x1280", 1280u32, 1280u32, 32),
            ("ASR fc1  5120x1280", 5120u32, 1280u32, 32),
            ("ASR fc2  1280x5120", 1280u32, 5120u32, 32),
            ("Diar qkv 1536x512 ", 1536u32, 512u32, 31),
            ("Diar out 512x512  ", 512u32, 512u32, 31),
            ("Diar fc1 2048x512 ", 2048u32, 512u32, 31),
            ("Diar fc2 512x2048 ", 512u32, 2048u32, 31),
        ] {
            let p = pipe_q4_mm_acc(&gpu, Q4_MM_F16, true, 1, 64, 64, false, &f16_w, &dm, &x_f16, &f16_y, &dm, &dm).unwrap();
            let pc = PcQ4Mm { m, n: t_enc, k, split_k: 1, hc: 1 };
            let ms = time_op(&gpu, &p, bytemuck::bytes_of(&pc), m.div_ceil(64), t_enc.div_ceil(64), 8, 11);
            total_mm += ms * count as f64;
            println!("  PEE {label} T={t_enc} (x{count}): {ms:.3} ms ({:.1} ms)", ms * count as f64);
        }
        let bq = alloc_zero(&gpu, t_enc as usize * 10 * 128 * 2);
        let bk = alloc_zero(&gpu, t_enc as usize * 10 * 128 * 2);
        let bv = alloc_zero(&gpu, t_enc as usize * 10 * 128 * 2);
        let bo = alloc_zero(&gpu, t_enc as usize * 10 * 128 * 2);
        let p_attn = pipe_pee_attn(&gpu, &bq, &bk, &bv, &bo).unwrap();
        let ms_attn = time_op(&gpu, &p_attn, &whisp_push(t_enc, 10, 0, 0, 0, 0, 1.0 / 128.0f32.sqrt(), 0.0), t_enc.div_ceil(PEE_ATTN_ROWS), 10, 16, 15);
        let b_ln = alloc_zero(&gpu, 4 * 128 * 4);
        let b_rope = alloc_zero(&gpu, t_enc as usize * 32 * 2 * 4);
        let p_qkv = pipe_pee_op(&gpu, PEE_OP_QKV_NORM_ROPE, 128, &f16_y, &b_ln, &bq, &bk, &bv, &b_rope, &dm).unwrap();
        let ms_qkv = time_op(&gpu, &p_qkv, &pee_push(t_enc, 10, 128, 64, 1, 0, 1e-5, 0.0), t_enc, 10, 16, 15);
        let b_bias = alloc_zero(&gpu, 5120 * 4);
        let p_gelu = pipe_diar_op(&gpu, DIAR_OP_BIAS_GELU_ERF_F16, DIAR_WG_ELEMENTWISE, &f16_y, &b_bias, &dm, &dm, &dm, &dm, &dm).unwrap();
        let ms_gelu = time_op(&gpu, &p_gelu, &diar_push(5120, t_enc, 0, 0, 0, 0, 0.0, 0.0), (5120u32 / 4).div_ceil(DIAR_WG_ELEMENTWISE), t_enc, 16, 15);
        let b_spks = alloc_zero(&gpu, t_enc as usize * 8 * 8 * 2);
        let b_p24 = alloc_zero(&gpu, 24 * 4);
        let b_dk = alloc_zero(&gpu, 8 * 1280 * 4);
        let b_aw = alloc_zero(&gpu, 1280 * 4);
        let p_fuse = pipe_pee_op(&gpu, PEE_OP_FUSE_INPLACE_F16, 256, &b_spks, &b_p24, &b_dk, &b_aw, &b_aw, &bo, &dm).unwrap();
        let ms_fuse = time_op(&gpu, &p_fuse, &pee_push(t_enc * 8, 1280, 8, 0, 0, 0, 0.5, 1e-5), t_enc, 1, 16, 15);
        println!(
            "  PEE T={t_enc} totals: GEMMs={total_mm:.1}ms | attn_d128={ms_attn:.3}ms(32L={:.1}ms) | qkv_rope={ms_qkv:.3}ms(32L={:.1}ms) | gelu={ms_gelu:.3}ms(32L={:.1}ms) | fuse={ms_fuse:.3}ms",
            ms_attn * 32.0, ms_qkv * 32.0, ms_gelu * 32.0
        );
    }
}
