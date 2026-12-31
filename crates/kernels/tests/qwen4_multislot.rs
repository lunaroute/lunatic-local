//! Multislot decode (`frame[6]` bit `0x04000000`, Vulkan & macOS Metal) parity tests.
//!
//! With the bit set each row `m` of a batched decode pass is an independent sequence: its logical
//! position is `frame[16 + m]`, its KV/index/state slot is `frame[24 + m]`, and `frame[13..16]` hold
//! the per-slot KV / index-pool / raw-ring row strides. Every kernel must then match a per-row
//! single-sequence run (`frame[0] = pos`, `frame[1] = slot`) exactly, while ignoring rows `m >=
//! frame[6] & 0xFF` (`m_lim`).

use kernels::qwen4::*;
use vk::{Gpu, Item};

const MS: u32 = 0x0400_0000;

fn upload_f32(gpu: &Gpu, v: &[f32]) -> vk::Buf {
    let b = gpu.alloc((v.len().max(1) * 4) as u64).unwrap();
    gpu.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
    b
}

fn zero_buf(gpu: &Gpu, b: &vk::Buf) {
    gpu.write_buf(b, &vec![0u8; b.size as usize]).unwrap();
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

fn ms_frame_words(rows: usize, kv_stride: u32, pool_stride: u32, raw_stride: u32, pos: &[u32], slots: &[u32]) -> [u32; 32] {
    assert!(rows <= 8 && pos.len() == rows && slots.len() == rows);
    let mut f = [0u32; 32];
    f[6] = MS | rows as u32;
    f[13] = kv_stride;
    f[14] = pool_stride;
    f[15] = raw_stride;
    for m in 0..rows {
        f[16 + m] = pos[m];
        f[24 + m] = slots[m];
    }
    f
}

fn ms_frame(gpu: &Gpu, rows: usize, kv_stride: u32, pool_stride: u32, raw_stride: u32, pos: &[u32], slots: &[u32]) -> vk::Buf {
    let f = ms_frame_words(rows, kv_stride, pool_stride, raw_stride, pos, slots);
    let b = gpu.alloc(32 * 4).unwrap();
    gpu.write_buf(&b, bytemuck::cast_slice(&f)).unwrap();
    b
}

fn plain_frame(gpu: &Gpu, pos0: u32, live_slot: u32, n_slots: u32) -> vk::Buf {
    let mut f = [0u32; 32];
    f[0] = pos0;
    f[1] = live_slot;
    f[2] = n_slots;
    let b = gpu.alloc(32 * 4).unwrap();
    gpu.write_buf(&b, bytemuck::cast_slice(&f)).unwrap();
    b
}

#[test]
fn multislot_state_ops_match_single_sequence_runs() {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let dim = 256usize;

    // ---- GDN conv1d (Q4_OP_GDN_CONV_SILU): 2 rows, 2 state slots ----
    {
        let x: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.013).sin()).collect();
        let w: Vec<f32> = (0..dim * 4).map(|i| ((i as f32) * 0.05).cos() * 0.5).collect();
        let init: Vec<f32> = (0..2 * dim * 3).map(|i| ((i as f32) * 0.007).cos() * 0.25).collect();
        let push = q4_op_push(Q4_OP_GDN_CONV_SILU, dim as u32, 0, dim as u32, (dim * 3) as u32, 0, 0.0, 0.0);
        let b_w = upload_f32(&gpu, &w);

        // Baseline: one single-row pass per slot (frame[1] = slot, BATCH_M = 1).
        let b_st1 = upload_f32(&gpu, &init);
        let mut outs1 = Vec::new();
        for slot in 0..2usize {
            let b_x = upload_f32(&gpu, &x[slot * dim..(slot + 1) * dim]);
            let b_o = gpu.alloc((dim * 4) as u64).unwrap();
            let fr = plain_frame(&gpu, 0, slot as u32, 2);
            let p = pipe_q4_op(&gpu, Q4_OP_GDN_CONV_SILU, 1, &b_x, &b_w, &b_st1, &b_o, &dummy, &fr).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
            outs1.extend(read_f32(&gpu, &b_o, dim));
        }
        let st1 = read_f32(&gpu, &b_st1, 2 * dim * 3);

        // Multislot: BATCH_M = 2, state slot per row from frame[24 + m].
        let b_st = upload_f32(&gpu, &init);
        let b_x = upload_f32(&gpu, &x);
        let b_o = gpu.alloc((2 * dim * 4) as u64).unwrap();
        let fr = ms_frame(&gpu, 2, 0, 0, 0, &[0, 0], &[0, 1]);
        let p = pipe_q4_op(&gpu, Q4_OP_GDN_CONV_SILU, 2, &b_x, &b_w, &b_st, &b_o, &dummy, &fr).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
        let outs = read_f32(&gpu, &b_o, 2 * dim);
        let st = read_f32(&gpu, &b_st, 2 * dim * 3);
        assert!(max_diff(&outs, &outs1) < 1e-6, "GDN conv multislot output mismatch");
        assert!(max_diff(&st, &st1) < 1e-6, "GDN conv multislot state mismatch");

        // m_lim = 1 must leave the second row's state untouched.
        let b_st = upload_f32(&gpu, &init);
        let fr = ms_frame(&gpu, 1, 0, 0, 0, &[0], &[0]);
        let p = pipe_q4_op(&gpu, Q4_OP_GDN_CONV_SILU, 2, &b_x, &b_w, &b_st, &b_o, &dummy, &fr).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
        let st = read_f32(&gpu, &b_st, 2 * dim * 3);
        assert!(max_diff(&st[dim * 3..], &init[dim * 3..]) == 0.0, "m_lim=1 wrote row 1 state");
        assert!(max_diff(&st[..dim * 3], &st1[..dim * 3]) < 1e-6, "m_lim=1 row 0 state");
    }

    // ---- PLE dilated conv (Q4_OP_PLE_CONV_ADD): 2 rows, 2 state slots ----
    {
        let hist = 9usize;
        let normed: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.011).cos()).collect();
        let w: Vec<f32> = (0..dim * 4).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let gated: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.017).sin() * 0.3).collect();
        let res: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.019).cos() * 0.5).collect();
        let init: Vec<f32> = (0..2 * dim * hist).map(|i| ((i as f32) * 0.003).sin() * 0.2).collect();
        let push = q4_op_push(Q4_OP_PLE_CONV_ADD, dim as u32, (dim * hist) as u32, 0, 0, 0, 0.0, 0.0);

        let b_w = upload_f32(&gpu, &w);
        let b_st1 = upload_f32(&gpu, &init);
        let mut res1 = Vec::new();
        for slot in 0..2usize {
            let b_n = upload_f32(&gpu, &normed[slot * dim..(slot + 1) * dim]);
            let b_g = upload_f32(&gpu, &gated[slot * dim..(slot + 1) * dim]);
            let b_r = upload_f32(&gpu, &res[slot * dim..(slot + 1) * dim]);
            let fr = plain_frame(&gpu, 0, slot as u32, 2);
            let p = pipe_q4_op(&gpu, Q4_OP_PLE_CONV_ADD, 1, &b_n, &b_w, &b_st1, &b_g, &b_r, &fr).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
            res1.extend(read_f32(&gpu, &b_r, dim));
        }
        let st1 = read_f32(&gpu, &b_st1, 2 * dim * hist);

        let b_st = upload_f32(&gpu, &init);
        let b_n = upload_f32(&gpu, &normed);
        let b_g = upload_f32(&gpu, &gated);
        let b_r = upload_f32(&gpu, &res);
        let fr = ms_frame(&gpu, 2, 0, 0, 0, &[0, 0], &[0, 1]);
        let p = pipe_q4_op(&gpu, Q4_OP_PLE_CONV_ADD, 2, &b_n, &b_w, &b_st, &b_g, &b_r, &fr).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, &push, 1, 1, false)], 1).unwrap();
        let res_ms = read_f32(&gpu, &b_r, 2 * dim);
        let st = read_f32(&gpu, &b_st, 2 * dim * hist);
        assert!(max_diff(&res_ms, &res1) < 1e-6, "PLE conv multislot residual mismatch");
        assert!(max_diff(&st, &st1) < 1e-6, "PLE conv multislot state mismatch");
    }

    // ---- GDN recurrence (qwen4_gdn.comp): 2 rows, 2 state slots ----
    {
        let (nv, nk, s) = (4usize, 2usize, 128usize);
        let conv_dim = 2 * nk * s + nv * s;
        let state_len = nv * s * s;
        let qkv: Vec<f32> = (0..2 * conv_dim).map(|i| ((i as f32) * 0.017).sin() * 0.1).collect();
        let gb: Vec<f32> = (0..2 * 2 * nv).map(|i| {
            let h = i % (2 * nv);
            if h < nv { -0.2 * ((i as f32) * 0.1).sin().abs() } else { 0.5 }
        }).collect();
        let init: Vec<f32> = (0..2 * state_len).map(|i| ((i as f32) * 0.001).sin() * 0.3).collect();
        let pc = PcQ4Gdn { block: 0, n_v_heads: nv as u32, n_k_heads: nk as u32, s_v: s as u32, conv_dim: conv_dim as u32, snap_stride: state_len as u32 };

        let b_st1 = upload_f32(&gpu, &init);
        let mut outs1 = Vec::new();
        for slot in 0..2usize {
            let b_qkv = upload_f32(&gpu, &qkv[slot * conv_dim..(slot + 1) * conv_dim]);
            let b_gb = upload_f32(&gpu, &gb[slot * 2 * nv..(slot + 1) * 2 * nv]);
            let b_o = gpu.alloc((nv * s * 4) as u64).unwrap();
            let fr = plain_frame(&gpu, 0, slot as u32, 2);
            let p = pipe_q4_gdn(&gpu, 1, &b_qkv, &b_gb, &b_st1, &b_o, &fr).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), nv as u32, 4, false)], 1).unwrap();
            outs1.extend(read_f32(&gpu, &b_o, nv * s));
        }
        let st1 = read_f32(&gpu, &b_st1, 2 * state_len);

        let b_st = upload_f32(&gpu, &init);
        let b_qkv = upload_f32(&gpu, &qkv);
        let b_gb = upload_f32(&gpu, &gb);
        let b_o = gpu.alloc((2 * nv * s * 4) as u64).unwrap();
        let fr = ms_frame(&gpu, 2, 0, 0, 0, &[0, 0], &[0, 1]);
        let p = pipe_q4_gdn(&gpu, 2, &b_qkv, &b_gb, &b_st, &b_o, &fr).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), nv as u32, 4, false)], 1).unwrap();
        let outs = read_f32(&gpu, &b_o, 2 * nv * s);
        let st = read_f32(&gpu, &b_st, 2 * state_len);
        assert!(max_diff(&outs, &outs1) < 1e-6, "GDN recurrence multislot output mismatch: {}", max_diff(&outs, &outs1));
        assert!(max_diff(&st, &st1) < 1e-6, "GDN recurrence multislot state mismatch: {}", max_diff(&st, &st1));
    }
}

fn row_data(seed: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 13 + seed * 29 + 7) % 97) as f32 - 48.0) * 0.01).collect()
}

/// Two sequences of `steps` tokens in slots 0 and 1, driven through QSA prep / indexer / attention as
/// one multislot pass and compared with per-sequence single-row runs.
fn multislot_qsa_case(top_blk: u32, kv_q8: bool) {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let (ctx, n_head, n_kv, hd, n_rot) = (16u32, 8u32, 2u32, 256u32, 64u32);
    let (idx_h, idx_hd) = (4u32, 128u32);
    let max_pool = (ctx / 4) as usize;
    let slot_stride = (2 * n_kv * if kv_q8 { 68 } else { hd / 2 }) as usize;
    let hd2 = (idx_hd / 2) as usize;
    let raw_ring = 4096usize;
    let steps = 12usize;
    let kv_region = ctx as usize * slot_stride;
    let raw_region = raw_ring * hd2;
    let pool_region = max_pool * hd2;
    // Dense attention (`top_blk = i32::MAX`) never reads or writes `sel`.
    let dense = top_blk == 0x7FFF_FFFF;
    let top = if dense { 1 } else { top_blk as usize };

    let b_kv = gpu.alloc((2 * kv_region * 4) as u64).unwrap();
    let b_raw = gpu.alloc((2 * raw_region * 4) as u64).unwrap();
    let b_pool = gpu.alloc((2 * pool_region * 4) as u64).unwrap();
    let b_scores = gpu.alloc((2 * max_pool * 4) as u64).unwrap();
    let b_sel = gpu.alloc((2 * top * 4) as u64).unwrap();
    let b_qg = gpu.alloc((2 * n_head as usize * 2 * hd as usize * 4) as u64).unwrap();
    let b_ki = gpu.alloc((2 * n_kv as usize * hd as usize * 4) as u64).unwrap();
    let b_vi = gpu.alloc((2 * n_kv as usize * hd as usize * 4) as u64).unwrap();
    let b_qkn = upload_f32(&gpu, &vec![1.0f32; 2 * hd as usize]);
    let b_q = gpu.alloc((2 * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_gate = gpu.alloc((2 * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_iq = gpu.alloc((2 * idx_h as usize * idx_hd as usize * 4) as u64).unwrap();
    let b_ik = gpu.alloc((2 * idx_hd as usize * 4) as u64).unwrap();
    let b_in = upload_f32(&gpu, &vec![1.0f32; 2 * idx_hd as usize]);
    let b_oq8 = gpu.alloc((2 * n_head as usize * hd as usize) as u64).unwrap();
    let b_osa = gpu.alloc((2 * n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
    for b in [&b_kv, &b_raw, &b_pool, &b_scores, &b_sel, &b_qg, &b_ki, &b_vi, &b_q, &b_gate, &b_iq, &b_ik, &b_oq8, &b_osa] {
        zero_buf(&gpu, b);
    }

    let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk, f0: 1e-6, f1: 1e7 };
    let pc_ip = PcQ4Qsa { op: QSA_OP_IDX_PREP, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 1e-6, f1: 1e7 };
    let pc_is = PcQ4Qsa { op: QSA_OP_IDX_SCORE, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 0.0, f1: 1.0 / (idx_hd as f32).sqrt() };
    let pc_it = PcQ4Qsa { op: QSA_OP_IDX_TOPK, layer: 0, ctx, n_head: idx_h, n_kv: 1, hd: idx_hd, n_rot, top_blk, f0: 0.0, f1: 0.0 };
    let pc_at = PcQ4Qsa { op: QSA_OP_ATTN_GATE_Q, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk, f0: 1.0 / (hd as f32).sqrt(), f1: 0.0 };

    let fr_ms = ms_frame(&gpu, 2, ctx, max_pool as u32, raw_ring as u32, &[0, 0], &[0, 1]);
    let p_prep = pipe_q4_qsa_kv(&gpu, QSA_OP_PREP, 2, kv_q8, &b_qg, &b_ki, &b_vi, &b_qkn, &b_q, &b_gate, &b_kv, &fr_ms).unwrap();
    let p_iprep = pipe_q4_qsa(&gpu, QSA_OP_IDX_PREP, 2, &b_iq, &b_ik, &b_in, &b_raw, &b_pool, &dummy, &dummy, &fr_ms).unwrap();
    let p_iscore = pipe_q4_qsa(&gpu, QSA_OP_IDX_SCORE, 2, &b_iq, &b_pool, &b_scores, &dummy, &dummy, &dummy, &dummy, &fr_ms).unwrap();
    let p_itopk = pipe_q4_qsa(&gpu, QSA_OP_IDX_TOPK, 2, &b_scores, &b_sel, &dummy, &dummy, &dummy, &dummy, &dummy, &fr_ms).unwrap();
    let p_attn = pipe_q4_qsa_kv(&gpu, QSA_OP_ATTN_GATE_Q, 2, kv_q8, &b_q, &b_gate, &b_kv, &b_sel, &dummy, &fr_ms, &b_oq8, &b_osa).unwrap();

    // Two single-row baselines (own KV/raw/pool/scores/sel buffers; layer 0 = their only slot).
    let mut base = Vec::with_capacity(2);
    for _ in 0..2 {
        let kv = gpu.alloc((kv_region * 4) as u64).unwrap();
        let raw = gpu.alloc((raw_region * 4) as u64).unwrap();
        let pool = gpu.alloc((pool_region * 4) as u64).unwrap();
        let scores = gpu.alloc((max_pool * 4) as u64).unwrap();
        let sel = gpu.alloc((top * 4) as u64).unwrap();
        let qg = gpu.alloc((n_head as usize * 2 * hd as usize * 4) as u64).unwrap();
        let ki = gpu.alloc((n_kv as usize * hd as usize * 4) as u64).unwrap();
        let vi = gpu.alloc((n_kv as usize * hd as usize * 4) as u64).unwrap();
        let q = gpu.alloc((n_head as usize * hd as usize * 4) as u64).unwrap();
        let gate = gpu.alloc((n_head as usize * hd as usize * 4) as u64).unwrap();
        let iq = gpu.alloc((idx_h as usize * idx_hd as usize * 4) as u64).unwrap();
        let ik = gpu.alloc((idx_hd as usize * 4) as u64).unwrap();
        let oq8 = gpu.alloc((n_head as usize * hd as usize) as u64).unwrap();
        let osa = gpu.alloc((n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
        let fr = plain_frame(&gpu, 0, 0, 1);
        for b in [&kv, &raw, &pool, &scores, &sel, &oq8, &osa] {
            zero_buf(&gpu, b);
        }
        let p_prep = pipe_q4_qsa_kv(&gpu, QSA_OP_PREP, 1, kv_q8, &qg, &ki, &vi, &b_qkn, &q, &gate, &kv, &fr).unwrap();
        let p_iprep = pipe_q4_qsa(&gpu, QSA_OP_IDX_PREP, 1, &iq, &ik, &b_in, &raw, &pool, &dummy, &dummy, &fr).unwrap();
        let p_iscore = pipe_q4_qsa(&gpu, QSA_OP_IDX_SCORE, 1, &iq, &pool, &scores, &dummy, &dummy, &dummy, &dummy, &fr).unwrap();
        let p_itopk = pipe_q4_qsa(&gpu, QSA_OP_IDX_TOPK, 1, &scores, &sel, &dummy, &dummy, &dummy, &dummy, &dummy, &fr).unwrap();
        let p_attn = pipe_q4_qsa_kv(&gpu, QSA_OP_ATTN_GATE_Q, 1, kv_q8, &q, &gate, &kv, &sel, &dummy, &fr, &oq8, &osa).unwrap();
        base.push((kv, raw, pool, scores, sel, qg, ki, vi, q, gate, iq, ik, oq8, osa, fr, p_prep, p_iprep, p_iscore, p_itopk, p_attn));
    }

    for p in 0..steps {
        let qg: Vec<f32> = [row_data(p * 2, n_head as usize * 2 * hd as usize), row_data(p * 2 + 1, n_head as usize * 2 * hd as usize)].concat();
        let ki: Vec<f32> = [row_data(p * 2 + 100, n_kv as usize * hd as usize), row_data(p * 2 + 101, n_kv as usize * hd as usize)].concat();
        let vi: Vec<f32> = [row_data(p * 2 + 200, n_kv as usize * hd as usize), row_data(p * 2 + 201, n_kv as usize * hd as usize)].concat();
        let iq: Vec<f32> = [row_data(p * 2 + 300, idx_h as usize * idx_hd as usize), row_data(p * 2 + 301, idx_h as usize * idx_hd as usize)].concat();
        let ik: Vec<f32> = [row_data(p * 2 + 400, idx_hd as usize), row_data(p * 2 + 401, idx_hd as usize)].concat();
        let gate_data: Vec<f32> = [row_data(p * 2 + 500, n_head as usize * hd as usize), row_data(p * 2 + 501, n_head as usize * hd as usize)].concat();

        gpu.write_buf(&b_qg, bytemuck::cast_slice(&qg)).unwrap();
        gpu.write_buf(&b_ki, bytemuck::cast_slice(&ki)).unwrap();
        gpu.write_buf(&b_vi, bytemuck::cast_slice(&vi)).unwrap();
        gpu.write_buf(&b_iq, bytemuck::cast_slice(&iq)).unwrap();
        gpu.write_buf(&b_ik, bytemuck::cast_slice(&ik)).unwrap();
        gpu.write_buf(&b_gate, bytemuck::cast_slice(&gate_data)).unwrap();
        let frs = ms_frame_words(2, ctx, max_pool as u32, raw_ring as u32, &[p as u32, p as u32], &[0, 1]);
        gpu.write_buf(&fr_ms, bytemuck::cast_slice(&frs)).unwrap();
        gpu.run_items(&[
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), n_head + n_kv, 2, false),
            Item::Dispatch2(&p_iprep, bytemuck::bytes_of(&pc_ip), idx_h + 1, 1, false),
            Item::Dispatch2(&p_iscore, bytemuck::bytes_of(&pc_is), (max_pool as u32).div_ceil(8), 1, true),
            Item::Dispatch2(&p_itopk, bytemuck::bytes_of(&pc_it), 1, 2, true),
            Item::Dispatch2(&p_attn, bytemuck::bytes_of(&pc_at), n_head, 2, true),
        ], 1).unwrap();
        let oq8_ms = read_u32(&gpu, &b_oq8, 2 * (n_head * hd / 4) as usize);
        let osa_ms = read_f32(&gpu, &b_osa, 2 * (n_head * (hd / 32)) as usize);
        let gate_ms = read_f32(&gpu, &b_gate, 2 * (n_head * hd) as usize);

        let mut oq8_base = Vec::new();
        let mut osa_base = Vec::new();
        let mut gate_base = Vec::new();
        for s in 0..2usize {
            let (kv, raw, pool, scores, sel, qg_b, ki_b, vi_b, _q_b, gate_b, iq_b, ik_b, oq8_b, osa_b, fr_b, p_prep, p_iprep, p_iscore, p_itopk, p_attn) = &base[s];
            gpu.write_buf(qg_b, bytemuck::cast_slice(&qg[s * (n_head as usize * 2 * hd as usize)..(s + 1) * (n_head as usize * 2 * hd as usize)])).unwrap();
            gpu.write_buf(ki_b, bytemuck::cast_slice(&ki[s * (n_kv as usize * hd as usize)..(s + 1) * (n_kv as usize * hd as usize)])).unwrap();
            gpu.write_buf(vi_b, bytemuck::cast_slice(&vi[s * (n_kv as usize * hd as usize)..(s + 1) * (n_kv as usize * hd as usize)])).unwrap();
            gpu.write_buf(iq_b, bytemuck::cast_slice(&iq[s * (idx_h as usize * idx_hd as usize)..(s + 1) * (idx_h as usize * idx_hd as usize)])).unwrap();
            gpu.write_buf(ik_b, bytemuck::cast_slice(&ik[s * idx_hd as usize..(s + 1) * idx_hd as usize])).unwrap();
            gpu.write_buf(gate_b, bytemuck::cast_slice(&gate_data[s * (n_head as usize * hd as usize)..(s + 1) * (n_head as usize * hd as usize)])).unwrap();
            let frw = plain_frame(&gpu, 0, 0, 1); // placeholder; overwritten below
            let mut f = [0u32; 32];
            f[0] = p as u32;
            f[2] = 1;
            gpu.write_buf(fr_b, bytemuck::cast_slice(&f)).unwrap();
            drop(frw);
            gpu.run_items(&[
                Item::Dispatch2(p_prep, bytemuck::bytes_of(&pc_prep), n_head + n_kv, 1, false),
                Item::Dispatch2(p_iprep, bytemuck::bytes_of(&pc_ip), idx_h + 1, 1, false),
                Item::Dispatch2(p_iscore, bytemuck::bytes_of(&pc_is), (max_pool as u32).div_ceil(8), 1, true),
                Item::Dispatch2(p_itopk, bytemuck::bytes_of(&pc_it), 1, 1, true),
                Item::Dispatch2(p_attn, bytemuck::bytes_of(&pc_at), n_head, 1, true),
            ], 1).unwrap();
            oq8_base.extend(read_u32(&gpu, oq8_b, (n_head * hd / 4) as usize));
            osa_base.extend(read_f32(&gpu, osa_b, (n_head * (hd / 32)) as usize));
            gate_base.extend(read_f32(&gpu, gate_b, (n_head * hd) as usize));
            let _ = (kv, raw, pool, scores, sel);
        }
        if !dense && p == 11 {
            // pos 11 gives n_pool = 3 > top_blk = 2: IDX_SCORE/IDX_TOPK and sparse attention ran.
            let sel11 = read_u32(&gpu, &b_sel, 2 * top);
            for s in 0..2usize {
                let row = &sel11[s * top..(s + 1) * top];
                assert!(row.iter().all(|&b| b < 3), "sparse sel out of range at pos {p}: {row:?}");
                assert!(row[0] != row[1], "sparse sel duplicate at pos {p}: {row:?}");
            }
        }
        assert_eq!(oq8_ms, oq8_base, "multislot attention q8 differs at pos {p} (top_blk {top_blk})");
        assert_eq!(osa_ms, osa_base, "multislot attention scales differ at pos {p} (top_blk {top_blk})");
        let gd = max_diff(&gate_ms, &gate_base);
        assert!(gd < 1e-5, "multislot attention gate differs at pos {p} (top_blk {top_blk}): {gd}");

        // KV / indexer buffer regions: each multislt slot region equals its single-row sequence's buffers.
        let kv_all = read_u32(&gpu, &b_kv, 2 * kv_region);
        let raw_all = read_u32(&gpu, &b_raw, 2 * raw_region);
        let pool_all = read_u32(&gpu, &b_pool, 2 * pool_region);
        let scores_all = read_f32(&gpu, &b_scores, 2 * max_pool);
        let sel_all = read_u32(&gpu, &b_sel, 2 * top);
        for s in 0..2usize {
            let (kv, raw, pool, scores, sel, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _) = &base[s];
            assert_eq!(&kv_all[s * kv_region..(s + 1) * kv_region], &read_u32(&gpu, kv, kv_region)[..], "KV slot {s} differs at pos {p}");
            assert_eq!(&raw_all[s * raw_region..(s + 1) * raw_region], &read_u32(&gpu, raw, raw_region)[..], "idx_raw slot {s} differs at pos {p}");
            assert_eq!(&pool_all[s * pool_region..(s + 1) * pool_region], &read_u32(&gpu, pool, pool_region)[..], "idx_pool slot {s} differs at pos {p}");
            assert_eq!(&scores_all[s * max_pool..(s + 1) * max_pool], &read_f32(&gpu, scores, max_pool)[..], "idx_scores slot {s} differs at pos {p}");
            if !dense {
                assert_eq!(&sel_all[s * top..(s + 1) * top], &read_u32(&gpu, sel, top)[..], "idx_sel slot {s} differs at pos {p}");
            }
        }
    }
}

#[test]
fn multislot_qsa_dense_and_sparse_match_single_sequence_runs() {
    for kv_q8 in [false, true] {
        multislot_qsa_case(0x7FFF_FFFF, kv_q8);
        multislot_qsa_case(2, kv_q8);
    }
}

/// Split-K decode attention (`qwen4_qsa_dec_wave32` on RDNA / `qwen4_qsa_dec_xmx` on XMX):
/// two independent rows in two KV slots at different positions match single-row runs.
fn quant_q8_row(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut codes = Vec::with_capacity(x.len());
    let mut params = Vec::with_capacity(x.len() / 32 * 2);
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        params.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for &v in blk {
            codes.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    (codes, params)
}

#[test]
fn multislot_splitk_decode_attention_matches_single_rows() {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let (ctx, n_head, n_kv, hd) = (32u32, 8u32, 2u32, 256u32);
    let scale = 1.0 / (hd as f32).sqrt();
    let sk = if use_qsa_wave32(&gpu) { 32usize } else { 8usize };
    let gqa = (n_head / n_kv) as usize;
    let q_blks = gqa.div_ceil(8);
    let positions = [5u32, 9u32];
    for kv_q8 in [false, true] {
    let head_u32 = if kv_q8 { 68usize } else { (hd / 2) as usize };
    let slot_stride = 2 * n_kv as usize * head_u32;
    let region = ctx as usize * slot_stride;

    // Deterministic KV per slot (values need not come from QSA_PREP).
    let mut kv = vec![0u32; 2 * region];
    let val = |row: usize, i: usize, s: usize, salt: usize| {
        (((row * 31 + i * 7 + s * 101 + salt * 17) % 61) as f32 / 64.0) - 0.45
    };
    for s in 0..2usize {
        for row in 0..=positions[s] as usize {
            if !kv_q8 {
                for i in 0..slot_stride {
                    let p = row * slot_stride + i;
                    kv[s * region + p] = half::f16::from_f32(val(row, 2 * i, s, 0)).to_bits() as u32
                        | ((half::f16::from_f32(val(row, 2 * i + 1, s, 1)).to_bits() as u32) << 16);
                }
            } else {
                for kh in 0..n_kv as usize {
                    for (is_v, salt) in [(0usize, 0usize), (1usize, 2usize)] {
                        let values: Vec<f32> = (0..hd as usize).map(|i| val(row, i, s, salt + kh)).collect();
                        let (codes, params) = quant_q8_row(&values);
                        let base = s * region + row * slot_stride + (is_v * n_kv as usize + kh) * head_u32;
                        let p_u32: &[u32] = bytemuck::cast_slice(&params);
                        let c_u32: &[u32] = bytemuck::cast_slice(&codes);
                        kv[base..base + 4].copy_from_slice(p_u32);
                        kv[base + 4..base + 68].copy_from_slice(c_u32);
                    }
                }
            }
        }
    }
    let b_kv = gpu.alloc((kv.len() * 4) as u64).unwrap();
    gpu.write_buf(&b_kv, bytemuck::cast_slice(&kv)).unwrap();

    let q: Vec<f32> = (0..2 * n_head as usize * hd as usize).map(|i| (((i % 89) as f32 - 44.0) * 0.02).sin()).collect();
    let gate: Vec<f32> = (0..2 * n_head as usize * hd as usize).map(|i| (((i % 71) as f32 - 35.0) * 0.03).cos()).collect();
    let b_q = upload_f32(&gpu, &q);
    let b_gate = upload_f32(&gpu, &gate);
    let b_po = gpu.alloc((2 * sk * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_pml = gpu.alloc((2 * sk * n_head as usize * 2 * 4) as u64).unwrap();
    let b_oq8 = gpu.alloc((2 * n_head as usize * hd as usize) as u64).unwrap();
    let b_osa = gpu.alloc((2 * n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
    for b in [&b_po, &b_pml, &b_oq8, &b_osa] {
        zero_buf(&gpu, b);
    }

    let pc = PcQ4QsaDecXmx { layer: 0, ctx, n_head, n_kv, top_blk: 0x7FFF_FFFF, split_k: sk as u32, scale };
    let fr_ms = ms_frame(&gpu, 2, ctx, ctx / 4, 4096, &positions, &[0, 1]);
    let p0 = pipe_q4_qsa_dec_xmx(&gpu, 0, kv_q8, &b_q, &b_kv, &dummy, &b_po, &b_pml, &fr_ms).unwrap();
    let p1 = pipe_q4_qsa_dec_xmx(&gpu, 1, kv_q8, &b_gate, &b_po, &b_pml, &b_oq8, &b_osa, &fr_ms).unwrap();
    gpu.run_items(&[
        Item::Dispatch2(&p0, bytemuck::bytes_of(&pc), sk as u32, (2 * (n_kv as usize * q_blks)) as u32, false),
        Item::Dispatch2(&p1, bytemuck::bytes_of(&pc), n_head, 2, true),
    ], 1).unwrap();
    let oq8_ms = read_u32(&gpu, &b_oq8, 2 * (n_head as usize * hd as usize) / 4);
    let osa_ms = read_f32(&gpu, &b_osa, 2 * n_head as usize * (hd as usize / 32));

    let mut oq8_base = Vec::new();
    let mut osa_base = Vec::new();
    let b_po1 = gpu.alloc((sk * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_pml1 = gpu.alloc((sk * n_head as usize * 2 * 4) as u64).unwrap();
    let b_oq8_1 = gpu.alloc((n_head as usize * hd as usize) as u64).unwrap();
    let b_osa1 = gpu.alloc((n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
    for s in 0..2usize {
        // Each sequence's KV goes into a single-slot buffer at layer-0 rows (its own region).
        let mut kv_s = vec![0u32; region];
        kv_s.copy_from_slice(&kv[s * region..(s + 1) * region]);
        let b_kv_s = gpu.alloc((region * 4) as u64).unwrap();
        gpu.write_buf(&b_kv_s, bytemuck::cast_slice(&kv_s)).unwrap();
        let fr1 = plain_frame(&gpu, positions[s], 0, 1);
        let q_s = upload_f32(&gpu, &q[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]);
        let g_s = upload_f32(&gpu, &gate[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]);
        zero_buf(&gpu, &b_oq8_1);
        zero_buf(&gpu, &b_osa1);
        let p0s = pipe_q4_qsa_dec_xmx(&gpu, 0, kv_q8, &q_s, &b_kv_s, &dummy, &b_po1, &b_pml1, &fr1).unwrap();
        let p1s = pipe_q4_qsa_dec_xmx(&gpu, 1, kv_q8, &g_s, &b_po1, &b_pml1, &b_oq8_1, &b_osa1, &fr1).unwrap();
        gpu.run_items(&[
            Item::Dispatch2(&p0s, bytemuck::bytes_of(&pc), sk as u32, (n_kv as usize * q_blks) as u32, false),
            Item::Dispatch2(&p1s, bytemuck::bytes_of(&pc), n_head, 1, true),
        ], 1).unwrap();
        oq8_base.extend(read_u32(&gpu, &b_oq8_1, (n_head as usize * hd as usize) / 4));
        osa_base.extend(read_f32(&gpu, &b_osa1, n_head as usize * (hd as usize / 32)));
    }
    assert_eq!(oq8_ms, oq8_base, "split-K decode multislot q8 mismatch (kv_q8={kv_q8})");
    assert_eq!(osa_ms, osa_base, "split-K decode multislot scale mismatch (kv_q8={kv_q8})");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn multislot_qsa_nvfp4_kv_matches_single_sequence_runs() {
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let (ctx, n_head, n_kv, hd, n_rot, sk) = (32u32, 8u32, 1u32, 256u32, 64u32, 8usize);
    let head_u32 = Qwen4KvFmt::Nvfp4.head_u32(hd as usize); // 36
    let slot_stride = 2 * n_kv as usize * head_u32;
    let kv_region = ctx as usize * slot_stride;
    let q_blks = (n_head as usize / n_kv as usize).div_ceil(8);
    let scale = 1.0f32 / (hd as f32).sqrt();

    let norms: Vec<f32> = (0..2 * hd as usize).map(|i| 0.8 + 0.001 * i as f32).collect();
    let b_norms = upload_f32(&gpu, &norms);

    // 3 slots (2 active at different lengths + 1 inactive), writing via QSA_OP_PREP (NVFP4 KV)
    // and reading via both QSA_OP_ATTN_GATE_Q and pipe_q4_qsa_dec_xmx (NVFP4 KV).
    let b_kv_ms = gpu.alloc((3 * kv_region * 4) as u64).unwrap();
    zero_buf(&gpu, &b_kv_ms);
    let b_qg = gpu.alloc((3 * n_head as usize * 2 * hd as usize * 4) as u64).unwrap();
    let b_ki = gpu.alloc((3 * n_kv as usize * hd as usize * 4) as u64).unwrap();
    let b_vi = gpu.alloc((3 * n_kv as usize * hd as usize * 4) as u64).unwrap();
    let b_q = gpu.alloc((3 * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_gate = gpu.alloc((3 * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_oq8 = gpu.alloc((3 * n_head as usize * hd as usize) as u64).unwrap();
    let b_osa = gpu.alloc((3 * n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
    let b_po = gpu.alloc((3 * sk * n_head as usize * hd as usize * 4) as u64).unwrap();
    let b_pml = gpu.alloc((3 * sk * n_head as usize * 2 * 4) as u64).unwrap();
    let b_fr = gpu.alloc(32 * 4).unwrap();

    let p_prep_ms = pipe_q4_qsa_kv(&gpu, QSA_OP_PREP, 3, Qwen4KvFmt::Nvfp4, &b_qg, &b_ki, &b_vi, &b_norms, &b_q, &b_gate, &b_kv_ms, &b_fr).unwrap();
    let p_attn_ms = pipe_q4_qsa_kv(&gpu, QSA_OP_ATTN_GATE_Q, 3, Qwen4KvFmt::Nvfp4, &b_q, &b_gate, &b_kv_ms, &dummy, &dummy, &b_fr, &b_oq8, &b_osa).unwrap();
    let p_dec0_ms = pipe_q4_qsa_dec_xmx(&gpu, 0, Qwen4KvFmt::Nvfp4, &b_q, &b_kv_ms, &dummy, &b_po, &b_pml, &b_fr).unwrap();
    let p_dec1_ms = pipe_q4_qsa_dec_xmx(&gpu, 1, Qwen4KvFmt::Nvfp4, &b_gate, &b_po, &b_pml, &b_oq8, &b_osa, &b_fr).unwrap();

    let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk: 0, f0: 1e-6, f1: 10000.0 };
    let pc_attn = PcQ4Qsa { op: QSA_OP_ATTN_GATE_Q, layer: 0, ctx, n_head, n_kv, hd, n_rot, top_blk: 0x7FFF_FFFF, f0: scale, f1: 0.0 };
    let pc_dec = PcQ4QsaDecXmx { layer: 0, ctx, n_head, n_kv, top_blk: 0x7FFF_FFFF, split_k: sk as u32, scale };

    // Populate slot 0 (positions 0..6) and slot 1 (positions 0..10) with active m_lim = 2 (row 2 inactive).
    let mut kv_ref = [vec![0u32; kv_region], vec![0u32; kv_region]];
    let mut oq8_attn_ref = Vec::new();
    let mut oq8_dec_ref = Vec::new();
    let mut q_final = vec![0.0f32; 3 * n_head as usize * hd as usize];
    let mut g_final = vec![0.0f32; 3 * n_head as usize * hd as usize];

    for step in 0..10u32 {
        let active = if step < 6 { 2usize } else { 1usize };
        let positions: Vec<u32> = if active == 2 { vec![step, step] } else { vec![step] };
        let slots: Vec<u32> = if active == 2 { vec![0, 1] } else { vec![1] };
        let mut qg = vec![0.0f32; 3 * n_head as usize * 2 * hd as usize];
        let mut ki = vec![0.0f32; 3 * n_kv as usize * hd as usize];
        let mut vi = vec![0.0f32; 3 * n_kv as usize * hd as usize];
        for r in 0..3 {
            let salt = (step as usize * 17 + r * 53) as f32;
            for i in 0..n_head as usize * 2 * hd as usize {
                qg[r * n_head as usize * 2 * hd as usize + i] = ((i as f32 + salt) * 0.017).sin();
            }
            for i in 0..n_kv as usize * hd as usize {
                ki[r * n_kv as usize * hd as usize + i] = ((i as f32 + salt) * 0.023).cos();
                vi[r * n_kv as usize * hd as usize + i] = ((i as f32 + salt) * 0.031).sin();
            }
        }
        gpu.write_buf(&b_qg, bytemuck::cast_slice(&qg)).unwrap();
        gpu.write_buf(&b_ki, bytemuck::cast_slice(&ki)).unwrap();
        gpu.write_buf(&b_vi, bytemuck::cast_slice(&vi)).unwrap();
        let fw = ms_frame_words(active, ctx, ctx / 4, 4096, &positions, &slots);
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&fw)).unwrap();
        gpu.run_items(&[
            Item::Dispatch2(&p_prep_ms, bytemuck::bytes_of(&pc_prep), n_head + n_kv, 3, false),
        ], 1).unwrap();

        // Mirror the exact same writes into single-sequence buffers for slots 0 and 1.
        for (r, &sl) in slots.iter().enumerate() {
            let s = sl as usize;
            let b_kv1 = gpu.alloc((kv_region * 4) as u64).unwrap();
            gpu.write_buf(&b_kv1, bytemuck::cast_slice(&kv_ref[s])).unwrap();
            let b_qg1 = upload_f32(&gpu, &qg[r * n_head as usize * 2 * hd as usize..(r + 1) * n_head as usize * 2 * hd as usize]);
            let b_ki1 = upload_f32(&gpu, &ki[r * n_kv as usize * hd as usize..(r + 1) * n_kv as usize * hd as usize]);
            let b_vi1 = upload_f32(&gpu, &vi[r * n_kv as usize * hd as usize..(r + 1) * n_kv as usize * hd as usize]);
            let b_q1 = gpu.alloc((n_head as usize * hd as usize * 4) as u64).unwrap();
            let b_g1 = gpu.alloc((n_head as usize * hd as usize * 4) as u64).unwrap();
            let fr1 = plain_frame(&gpu, positions[r], 0, 1);
            let p1 = pipe_q4_qsa_kv(&gpu, QSA_OP_PREP, 1, Qwen4KvFmt::Nvfp4, &b_qg1, &b_ki1, &b_vi1, &b_norms, &b_q1, &b_g1, &b_kv1, &fr1).unwrap();
            gpu.run_items(&[Item::Dispatch2(&p1, bytemuck::bytes_of(&pc_prep), n_head + n_kv, 1, false)], 1).unwrap();
            kv_ref[s] = read_u32(&gpu, &b_kv1, kv_region);
            if (s == 0 && step == 5) || (s == 1 && step == 9) {
                q_final[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]
                    .copy_from_slice(&read_f32(&gpu, &b_q1, n_head as usize * hd as usize));
                g_final[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]
                    .copy_from_slice(&read_f32(&gpu, &b_g1, n_head as usize * hd as usize));
            }
        }
    }

    // Slot 2 (inactive) must remain untouched (all zeros); slots 0 & 1 must match single-seq KV bit-for-bit.
    let kv_all = read_u32(&gpu, &b_kv_ms, 3 * kv_region);
    assert_eq!(&kv_all[0..kv_region], &kv_ref[0][..], "NVFP4 KV slot 0 mismatch");
    assert_eq!(&kv_all[kv_region..2 * kv_region], &kv_ref[1][..], "NVFP4 KV slot 1 mismatch");
    assert!(kv_all[2 * kv_region..3 * kv_region].iter().all(|&w| w == 0), "NVFP4 KV inactive slot 2 mutated");

    // Now run both QSA_OP_ATTN_GATE_Q and pipe_q4_qsa_dec_xmx at different positions (5 and 9) in one multislot wave.
    gpu.write_buf(&b_q, bytemuck::cast_slice(&q_final)).unwrap();
    gpu.write_buf(&b_gate, bytemuck::cast_slice(&g_final)).unwrap();
    let fw = ms_frame_words(2, ctx, ctx / 4, 4096, &[5, 9], &[0, 1]);
    gpu.write_buf(&b_fr, bytemuck::cast_slice(&fw)).unwrap();
    zero_buf(&gpu, &b_oq8);
    zero_buf(&gpu, &b_osa);
    gpu.run_items(&[Item::Dispatch2(&p_attn_ms, bytemuck::bytes_of(&pc_attn), n_head, 3, false)], 1).unwrap();
    let oq8_attn_ms = read_u32(&gpu, &b_oq8, 2 * (n_head as usize * hd as usize) / 4);

    zero_buf(&gpu, &b_oq8);
    zero_buf(&gpu, &b_osa);
    gpu.run_items(&[
        Item::Dispatch2(&p_dec0_ms, bytemuck::bytes_of(&pc_dec), sk as u32, (3 * n_kv as usize * q_blks) as u32, false),
        Item::Dispatch2(&p_dec1_ms, bytemuck::bytes_of(&pc_dec), n_head, 3, true),
    ], 1).unwrap();
    let oq8_dec_ms = read_u32(&gpu, &b_oq8, 2 * (n_head as usize * hd as usize) / 4);

    for (s, pos) in [(0usize, 5u32), (1usize, 9u32)] {
        let b_kv1 = gpu.alloc((kv_region * 4) as u64).unwrap();
        gpu.write_buf(&b_kv1, bytemuck::cast_slice(&kv_ref[s])).unwrap();
        let b_q1 = upload_f32(&gpu, &q_final[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]);
        let b_g1 = upload_f32(&gpu, &g_final[s * n_head as usize * hd as usize..(s + 1) * n_head as usize * hd as usize]);
        let b_oq8_1 = gpu.alloc((n_head as usize * hd as usize) as u64).unwrap();
        let b_osa_1 = gpu.alloc((n_head as usize * (hd as usize / 32) * 4) as u64).unwrap();
        let b_po1 = gpu.alloc((sk * n_head as usize * hd as usize * 4) as u64).unwrap();
        let b_pml1 = gpu.alloc((sk * n_head as usize * 2 * 4) as u64).unwrap();
        let fr1 = plain_frame(&gpu, pos, 0, 1);

        let pa = pipe_q4_qsa_kv(&gpu, QSA_OP_ATTN_GATE_Q, 1, Qwen4KvFmt::Nvfp4, &b_q1, &b_g1, &b_kv1, &dummy, &dummy, &fr1, &b_oq8_1, &b_osa_1).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pa, bytemuck::bytes_of(&pc_attn), n_head, 1, false)], 1).unwrap();
        oq8_attn_ref.extend(read_u32(&gpu, &b_oq8_1, (n_head as usize * hd as usize) / 4));

        let pd0 = pipe_q4_qsa_dec_xmx(&gpu, 0, Qwen4KvFmt::Nvfp4, &b_q1, &b_kv1, &dummy, &b_po1, &b_pml1, &fr1).unwrap();
        let pd1 = pipe_q4_qsa_dec_xmx(&gpu, 1, Qwen4KvFmt::Nvfp4, &b_g1, &b_po1, &b_pml1, &b_oq8_1, &b_osa_1, &fr1).unwrap();
        gpu.run_items(&[
            Item::Dispatch2(&pd0, bytemuck::bytes_of(&pc_dec), sk as u32, (n_kv as usize * q_blks) as u32, false),
            Item::Dispatch2(&pd1, bytemuck::bytes_of(&pc_dec), n_head, 1, true),
        ], 1).unwrap();
        oq8_dec_ref.extend(read_u32(&gpu, &b_oq8_1, (n_head as usize * hd as usize) / 4));
    }
    assert_eq!(oq8_attn_ms, oq8_attn_ref, "NVFP4 KV multislot QSA_OP_ATTN_GATE_Q mismatch");
    assert_eq!(oq8_dec_ms, oq8_dec_ref, "NVFP4 KV multislot split-K decode mismatch");
}
