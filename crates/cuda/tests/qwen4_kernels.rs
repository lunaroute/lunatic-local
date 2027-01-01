#![cfg(feature = "cuda")]

mod common;

use anyhow::Result;
use cuda::params::{
    Q4ArgmaxArgs, Q4GdnArgs, Q4HcArgs, Q4HcMixArgs, Q4MoeArgs, Q4PleDevGatherArgs, Q4QsaArgs,
    Q4QscPleArgs,
};
use cuda::runtime::{init, kernel_names_from_elf, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use half::bf16;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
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
    Some((dev, ctx, stream, kernels))
}

#[test]
fn qwen4_ops_cubin_is_embedded_for_each_build_target() -> Result<()> {
    let expected = [
        "q4_embed_broadcast_hc",
        "q4_hc_norm_q8",
        "q4_hc_lo_silu_q8",
        "q4_hc_gate_mix_q8",
        "q4_hc_combine",
        "q4_hc_combine_norm_q8",
        "q4_mtp_prep_q8",
        "q4_ple_gather_vram",
        "q4_qsc_ple_gate_norm",
        "q4_qsc_ple_conv_add",
        "q4_gdn_conv_silu",
        "q4_gdn_qk_norm_gb",
        "q4_gdn_state_step",
        "q4_gdn_norm_gate_q8",
        "q4_qsa_prep",
        "q4_qsa_idx_prep",
        "q4_qsa_idx_score",
        "q4_qsa_idx_score_tc",
        "q4_qsa_idx_topk",
        "q4_qsa_attn_splitk_part",
        "q4_qsa_sparse_prefill_tc",
        "q4_qsa_attn_reduce_gate_q8",
        "q4_router_top8_softmax",
        "q4_swiglu_q8",
        "q4_moe_shexp_combine",
        "q4_argmax_stage1",
        "q4_argmax_stage2",
    ];
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qwen4_ops")
            .unwrap_or_else(|| panic!("missing qwen4_ops in {arch}"));
        let syms = kernel_names_from_elf(elf)?;
        for &k in &expected {
            assert!(syms.iter().any(|s| s == k), "{arch} qwen4_ops missing symbol {k}");
        }
    }
    Ok(())
}

#[test]
fn qwen4_draft_ring_respects_causal_window_and_physical_slots() -> Result<()> {
    check_draft_ring::<16, 2>("q4_df2_attn_ring_g8", true)
}

#[test]
fn qwen4_draft_ring_inkling_sees_all_noise_rows() -> Result<()> {
    check_draft_ring::<32, 8>("q4_df2_attn_ring_g4", false)
}

fn check_draft_ring<const H: usize, const KV: usize>(name: &str, causal: bool) -> Result<()> {
    use cuda::params::Q4Df2AttnArgs;
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()) };
    const W: usize = 2048;
    const T: usize = 8;
    const D: usize = 128;
    let upload = |data: &[u8]| -> Result<DeviceBuffer> {
        let buf = DeviceBuffer::alloc(&ctx, data.len())?;
        buf.write(0, data)?;
        Ok(buf)
    };
    let positions = [W as i32, 0];
    let slots = [1i32, 0];
    let pos = upload(bytemuck::cast_slice(&positions))?;
    let ids = upload(bytemuck::cast_slice(&slots))?;
    let query = |h: usize| (h + 1) as f32 / H as f32;
    let q: Vec<_> = (0..2 * T * H * D).map(|i| {
        bf16::from_f32(if i % D == 0 { query(i / D % H) } else { 0.0 }).to_bits()
    }).collect();
    let q = upload(bytemuck::cast_slice(&q))?;
    let kv = |n: usize| -> Result<(DeviceBuffer, DeviceBuffer)> {
        let mut k = vec![0u16; 2 * n * KV * D];
        let mut v = k.clone();
        for row in 0..2 * n {
            for kh in 0..KV {
                let offset = (row * KV + kh) * D;
                let hot = row % n < T;
                k[offset] = bf16::from_f32(if hot { 128.0 } else { 0.0 }).to_bits();
                let value = (1 + row / n + 2 * kh + if hot { row % n } else { 0 }) as f32;
                v[offset..offset + D].fill(bf16::from_f32(value).to_bits());
            }
        }
        Ok((upload(bytemuck::cast_slice(&k))?, upload(bytemuck::cast_slice(&v))?))
    };
    let (k, v) = kv(W)?;
    let (kn, vn) = kv(T)?;
    let out = DeviceBuffer::alloc(&ctx, 2 * T * H * D * 2)?;
    let mut args = Q4Df2AttnArgs {
        q_raw: q.ptr(), k_ring: k.ptr(), v_ring: v.ptr(), k_noise: kn.ptr(), v_noise: vn.ptr(),
        d_pos: pos.ptr(), d_slot_ids: ids.ptr(), out_bf16: out.ptr(), count: T as i32,
        nh: H as i32, nkv: KV as i32, hd: D as i32, win: W as i32, causal: causal as i32, ..Default::default()
    };
    let cfg = LaunchConfig::new([(H / 2) as u32, T as u32, 2], [256, 1, 1], &stream);
    unsafe { kernels.launch(name, &cfg, &mut args)?; }
    stream.synchronize()?;
    let mut got = vec![0u16; 2 * T * H * D];
    out.read(0, bytemuck::cast_slice_mut(&mut got))?;
    for b in 0..2 {
        for t in 0..T {
            for h in 0..H {
                let noise = (1 + b + 2 * (h / (H / KV))) as f64;
                let visible = if causal { t + 1 } else { T };
                let mut sum = (0..visible).map(|r| noise + r as f64).sum::<f64>();
                let mut mass = visible as f64;
                if b == 0 {
                    let cold = (W - T) as f64 * (-(query(h) as f64) * (D as f64).sqrt()).exp();
                    sum += (t + 1..T).map(|r| noise + 1.0 + r as f64).sum::<f64>() + cold * (noise + 1.0);
                    mass += (T - t - 1) as f64 + cold;
                }
                let expected = bf16::from_f32((sum / mass) as f32).to_bits();
                let offset = ((b * T + t) * H + h) * D;
                for &bits in &got[offset..offset + D] {
                    assert!(bits.abs_diff(expected) <= 1, "b={b} t={t} h={h}: {bits} vs {expected}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cuda_row_sampling_handles_global_maxima_dense_bins_and_cutoff_ties() -> Result<()> {
    use cuda::params::Ink2VocabRedArgs;
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()) };
    const V: usize = 2 * 4 * 256;
    let mut rows = vec![vec![-100.0f32; V], vec![0.75; V], vec![0.0; V], vec![0.0; V], vec![-1.0; V]];
    rows[4][V / 2..].fill(0.0);
    rows[4][V / 2 + 1] = -0.0;
    rows[0][V - 2] = 10.0;
    rows[0][V - 1] = 9.0;
    rows[1][0] = 1.0;
    rows[1][V - 1] = 0.99;
    rows[3][V - 1] = 1.0;
    let inputs = rows.concat();
    let mut params = vec![[1.0f32, 1.0, 0.0, 2.0]; rows.len()];
    params[3][2] = 0.75;
    let logits = DeviceBuffer::alloc(&ctx, inputs.len() * 4)?;
    let settings = DeviceBuffer::alloc(&ctx, rows.len() * 16)?;
    let seeds = DeviceBuffer::alloc(&ctx, rows.len() * 8)?;
    let picks = DeviceBuffer::alloc(&ctx, rows.len() * 4)?;
    logits.write(0, bytemuck::cast_slice(&inputs))?;
    settings.write(0, bytemuck::cast_slice(&params))?;
    seeds.zero_async(&stream)?;
    let mut args = Ink2VocabRedArgs {
        logits: logits.ptr(), out_tok: picks.ptr(), temp_ptr: settings.ptr(), rng_ptr: seeds.ptr(),
        rows: rows.len() as i32, vocab_size: V as i32, unpadded_vocab: V as i32,
        ..Default::default()
    };
    let config = LaunchConfig::new([rows.len() as u32, 1, 1], [256, 1, 1], &stream);
    unsafe { kernels.launch("ink2_sample_rows_f32", &config, &mut args)?; }
    stream.synchronize()?;
    let mut got = vec![0u32; rows.len()];
    picks.read(0, bytemuck::cast_slice_mut(&mut got))?;
    let last = V as u32 - 1;
    assert_eq!(got, [last, last, 1, last, (V / 2 + 1) as u32]);
    Ok(())
}

#[test]
fn qwen4_indexer_decode_respects_rank_ties_and_partial_pools() -> Result<()> {
    use cuda::params::Q4QsaAttendArgs;

    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()) };
    const M: usize = 8;
    const K: usize = 4;
    const TOP: usize = 512;
    const STRIDE: usize = K * (TOP + 1);
    const CAP: usize = 2048 + M / K;
    let q = DeviceBuffer::alloc(&ctx, M * 4 * 128 * 2)?;
    let pool = DeviceBuffer::alloc(&ctx, CAP * (128 + 2))?;
    let pos = DeviceBuffer::alloc(&ctx, 4)?;
    let scores = DeviceBuffer::alloc(&ctx, M * CAP * 4)?;
    let selected = DeviceBuffer::alloc(&ctx, M * STRIDE * 4)?;
    let counts = DeviceBuffer::alloc(&ctx, M * 4)?;
    q.write(0, bytemuck::cast_slice(&vec![bf16::from_f32(1.0).to_bits(); M * 4 * 128]))?;
    pool.write(CAP * 128, bytemuck::cast_slice(&[half::f16::from_f32(1.0).to_bits(); CAP]))?;
    for (start, period, device_pos) in [(2047usize, 8, false), (8191, 4, true), (8191, 8, true)] {
        let key = |p: usize| if p % period == 0 { 0x40u8 } else { 0x38u8 };
        let keys: Vec<_> = (0..CAP * 128).map(|i| key(i / 128)).collect();
        pool.write(0, &keys)?;
        pos.write(0, &(start as i32).to_le_bytes())?;
        selected.write(0, &vec![0xff; M * STRIDE * 4])?;
        counts.write(0, &[0; M * 4])?;
        let mut a = Q4QsaAttendArgs {
            idx_q_in: q.ptr(), idx_k_pool: pool.ptr(), idx_k_pscale: pool.ptr() + (CAP * 128) as u64,
            pool_scores: scores.ptr(), sel_indices: selected.ptr(), sel_counts: counts.ptr(),
            d_pos: if device_pos { pos.ptr() } else { 0 }, start_pos: if device_pos { 0 } else { start as i32 },
            m: M as i32, idx_nh: 4, idx_hd: 128, kpool: K as i32, top_pools: TOP as i32,
            scores_stride: CAP as i32, sel_stride: STRIDE as i32, ..Default::default()
        };
        let score = LaunchConfig::new([1, M as u32, 1], [256, 1, 1], &stream);
        let select = LaunchConfig::new([M as u32, 1, 1], [256, 1, 1], &stream);
        unsafe {
            kernels.launch("q4_qsa_indexer_score_decode", &score, &mut a)?;
            kernels.launch("q4_qsa_indexer_topk_decode", &select, &mut a)?;
        }
        stream.synchronize()?;
        let mut sizes = [0i32; M];
        let mut ids = vec![-1i32; M * STRIDE];
        counts.read(0, bytemuck::cast_slice_mut(&mut sizes))?;
        selected.read(0, bytemuck::cast_slice_mut(&mut ids))?;
        for (m, &size) in sizes.iter().enumerate() {
            let len = start + m + 1;
            let n = len / K;
            let mut expected = vec![-1i32; STRIDE];
            if n <= TOP {
                assert_eq!(size, -1);
            } else {
                let mut pools: Vec<_> = (0..n).collect();
                pools.sort_by_key(|&p| std::cmp::Reverse(key(p)));
                pools.truncate(TOP);
                pools.sort_unstable();
                let tokens = pools.into_iter().flat_map(|p| p * K..(p + 1) * K).chain(n * K..len);
                for (dest, token) in expected.iter_mut().zip(tokens) { *dest = token as i32; }
                assert_eq!(size as usize, TOP * K + len % K);
            }
            assert_eq!(&ids[m * STRIDE..(m + 1) * STRIDE], expected, "len={len}, period={period}");
        }
    }
    Ok(())
}

#[test]
fn qwen4_indexer_pools_survive_prefill_and_overlapping_verification() -> Result<()> {
    use cuda::params::Q4QsaPrepArgs;

    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()) };
    const D: usize = 128;
    const K: usize = 4;
    const W: usize = 16;
    const CAP: usize = W + K - 1;
    const POOLS: usize = 64;
    let tail = DeviceBuffer::alloc(&ctx, CAP * D * 4)?;
    let pool = DeviceBuffer::alloc(&ctx, POOLS * (D + 2))?;
    let keys = DeviceBuffer::alloc(&ctx, W * D * 2)?;
    let positions = DeviceBuffer::alloc(&ctx, W * 4)?;
    let slots = DeviceBuffer::alloc(&ctx, W * 8 * 8)?;
    let norm = DeviceBuffer::alloc(&ctx, D * 4)?;
    norm.write(0, bytemuck::cast_slice(&[1.0f32; D]))?;
    let slot = [0u64, 0, 0, tail.ptr(), pool.ptr(), 0, 0, 0];
    slots.write(0, bytemuck::cast_slice(&[slot; W]))?;

    let run = |pos: usize, rows: usize, keep: usize, batched: bool| -> Result<()> {
        let mut raw = vec![0u16; rows * D];
        for t in 0..rows {
            raw[t * D + 64 + pos + t + if t < keep { 0 } else { 32 }] = bf16::from_f32(1.0).to_bits();
        }
        keys.write(0, bytemuck::cast_slice(&raw))?;
        let offsets: Vec<_> = (pos..pos + rows).map(|p| p as i32).collect();
        positions.write(0, bytemuck::cast_slice(&offsets))?;
        let mut a = Q4QsaPrepArgs {
            qkv_idx: keys.ptr(), idx_k_norm: norm.ptr(), idx_k_tail: tail.ptr(),
            idx_k_pool: pool.ptr(), idx_k_pscale: pool.ptr() + (POOLS * D) as u64,
            d_pos: if batched { positions.ptr() } else { 0 }, slot_kv_base: slots.ptr(),
            m: rows as i32, start_pos: pos as i32, idx_hd: D as i32, rotary_dim: 64,
            kpool: K as i32, tail_cap: CAP as i32, batched: i32::from(batched),
            rope_theta: 1e7, eps: 1e-6, ..Default::default()
        };
        let prep = LaunchConfig::new([1, rows as u32, 1], [256, 1, 1], &stream);
        let update = LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], &stream);
        unsafe {
            kernels.launch("q4_qsa_prep_append", &prep, &mut a)?;
            kernels.launch("q4_qsa_pool_update", &update, &mut a)?;
        }
        stream.synchronize()
    };
    let read = || -> Result<Vec<u8>> {
        let mut bytes = vec![0; pool.len()];
        pool.read(0, &mut bytes)?;
        Ok(bytes)
    };
    pool.zero()?;
    for pos in 0..24 {
        run(pos, 1, 1, false)?;
    }
    let reference = read()?;
    for p in 0..6 {
        let active: Vec<_> = (0..D).filter(|&j| reference[p * D + j] & 0x7f != 0).collect();
        assert_eq!(active, (64 + K * p..64 + K * (p + 1)).collect::<Vec<_>>());
        assert_ne!(&reference[POOLS * D + 2 * p..][..2], &[0, 0]);
    }
    for batched in [false, true] {
        pool.zero()?;
        tail.zero()?;
        run(0, 3, 3, false)?;
        run(3, W, 6, batched)?;
        run(9, 15, 15, batched)?;
        let actual = read()?;
        let first = actual.iter().zip(&reference).position(|(a, b)| a != b);
        assert_eq!(first, None, "indexer pool byte mismatch, batched={batched}");
    }
    Ok(())
}

#[test]
fn qwen4_hc_verification_preserves_each_decode_partial() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()) };
    const K: usize = 8192;
    const MAX_M: usize = 32;
    const N: usize = 260;
    let x: Vec<u16> = (0..MAX_M * K).map(|i| bf16::from_f32((i as f32 * 0.017).sin()).to_bits()).collect();
    let codes: Vec<u8> = (0..N * K).map(|i| ((i * 37 + i / K) % 0x7f) as u8).collect();
    let scales: Vec<f32> = (0..N).map(|i| 1.0 / (1 + i) as f32).collect();
    let dx = DeviceBuffer::alloc(&ctx, x.len() * 2)?;
    let dw = DeviceBuffer::alloc(&ctx, codes.len())?;
    let ds = DeviceBuffer::alloc(&ctx, N * 4)?;
    let dy = DeviceBuffer::alloc(&ctx, 2 * MAX_M * N * 4)?;
    dx.write(0, bytemuck::cast_slice(&x))?;
    dw.write(0, &codes)?;
    ds.write(0, bytemuck::cast_slice(&scales))?;
    for n in [256usize, N] {
        let run = |first: usize, m: usize, tile: usize| -> Result<Vec<u32>> {
            let mut args = Q4HcMixArgs {
                xn_bf16: dx.ptr() + (first * K * 2) as u64,
                w_down_codes: dw.ptr(), w_down_scales: ds.ptr(), part_buf: dy.ptr(),
                m: m as i32, hidden: 2048, hc: 4, lr: 256, has_inject: i32::from(n == N),
                ..Default::default()
            };
            let (kernel, grid) = if tile == 2 {
                ("q4_hc_down_2x2_fp8", [(n as u32).div_ceil(8), 2, (m / 2) as u32])
            } else if tile == 4 {
                ("q4_hc_down_4x2_fp8", [(n as u32).div_ceil(8), 2, (m / 4) as u32])
            } else {
                ("q4_hc_down_m1_fp8", [(n as u32).div_ceil(4), 2, m as u32])
            };
            let cfg = LaunchConfig::new(grid, [128, 1, 1], &stream);
            dy.write(0, &vec![0xff; 2 * m * n * 4])?;
            unsafe { kernels.launch(kernel, &cfg, &mut args)?; }
            stream.synchronize()?;
            let mut bits = vec![0u32; 2 * m * n];
            dy.read(0, bytemuck::cast_slice_mut(&mut bits))?;
            Ok(bits)
        };
        let plain = (0..MAX_M).map(|i| run(i, 1, 1)).collect::<Result<Vec<_>>>()?;
        assert_ne!(plain[0], plain[1]);
        for m in [4, 8, 12, 16, MAX_M] {
            let verified = run(0, m, 1)?;
            for tile in [2, 4] {
                let tiled = run(0, m, tile)?;
                assert!(tiled.iter().all(|&v| f32::from_bits(v).is_finite()));
                assert_eq!(tiled, verified, "tile={tile} HC partials, m={m}, n={n}");
            }
            for sk in 0..2 {
                for (i, row) in plain.iter().take(m).enumerate() {
                    let start = (sk * m + i) * n;
                    assert_eq!(&verified[start..start + n], &row[sk * n..(sk + 1) * n], "m={m}, token={i}, split={sk}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qwen4_hc_ple_gdn_qsa_router_kernels_match_cpu_reference() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    // 1. Hyper-Connection norm + gate mix + combine parity (`M = 2, hc = 4, n_embd = 64, lr = 32`)
    {
        let (m, hc, n, lr) = (2usize, 4usize, 64usize, 32usize);
        let vocab = 16usize;
        let emb_bf16: Vec<u16> = (0..vocab * n)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).sin()).to_bits())
            .collect();
        let norm_w: Vec<f32> = (0..hc * n).map(|i| 0.75 + 0.5 * ((i as f32) * 0.07).cos()).collect();
        let gate_f32: Vec<f32> = (0..m * hc * n).map(|i| ((i as f32) * 0.11).sin() * 1.5).collect();
        let lo_in: Vec<f32> = (0..m * (lr + hc)).map(|i| ((i as f32) * 0.19).cos()).collect();
        let toks = [3i32, 9i32];

        let d_toks = DeviceBuffer::alloc(&ctx, 8)?;
        d_toks.write(0, bytemuck::cast_slice(&toks))?;
        let d_emb = DeviceBuffer::alloc(&ctx, emb_bf16.len() * 2)?;
        d_emb.write(0, bytemuck::cast_slice(&emb_bf16))?;
        let d_res = DeviceBuffer::alloc(&ctx, m * hc * n * 4)?;
        let d_nw = DeviceBuffer::alloc(&ctx, norm_w.len() * 4)?;
        d_nw.write(0, bytemuck::cast_slice(&norm_w))?;
        let d_xn = DeviceBuffer::alloc(&ctx, m * hc * n * 4)?;
        let d_xn_bf = DeviceBuffer::alloc(&ctx, m * hc * n * 2)?;
        let d_xn_q8 = DeviceBuffer::alloc(&ctx, m * hc * n)?;
        let d_xn_ds = DeviceBuffer::alloc(&ctx, m * hc * (n / 16) * 8)?;
        let d_lo = DeviceBuffer::alloc(&ctx, lo_in.len() * 4)?;
        d_lo.write(0, bytemuck::cast_slice(&lo_in))?;
        let d_inj = DeviceBuffer::alloc(&ctx, m * hc * 4)?;
        let d_lo_bf = DeviceBuffer::alloc(&ctx, m * lr * 2)?;
        let d_lo_q8 = DeviceBuffer::alloc(&ctx, m * lr)?;
        let d_lo_ds = DeviceBuffer::alloc(&ctx, m * (lr / 16) * 8)?;
        let d_gate = DeviceBuffer::alloc(&ctx, gate_f32.len() * 4)?;
        d_gate.write(0, bytemuck::cast_slice(&gate_f32))?;
        let d_cur = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let d_cur_bf = DeviceBuffer::alloc(&ctx, m * n * 2)?;
        let d_cur_q8 = DeviceBuffer::alloc(&ctx, m * n)?;
        let d_cur_ds = DeviceBuffer::alloc(&ctx, m * (n / 16) * 8)?;

        let mut emb_args = Q4HcArgs {
            tokens: d_toks.ptr(),
            embed_w: d_emb.ptr(),
            res_hc: d_res.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream), &mut emb_args)?;
        }

        let mut hn = Q4HcArgs {
            res_hc: d_res.ptr(),
            norm_w: d_nw.ptr(),
            out_f32: d_xn.ptr(),
            out_bf16: d_xn_bf.ptr(),
            out_q8: d_xn_q8.ptr(),
            out_ds: d_xn_ds.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            eps: 1e-6,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_norm_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &stream), &mut hn)?;
        }

        let mut hlo = Q4HcArgs {
            sub_in: d_lo.ptr(),
            inject_w: d_inj.ptr(),
            out_bf16: d_lo_bf.ptr(),
            out_q8: d_lo_q8.ptr(),
            out_ds: d_lo_ds.ptr(),
            m: m as i32,
            hc: hc as i32,
            low_rank: lr as i32,
            stride: (lr + hc) as i32,
            flags: 1,
            inv_hc: 0.25,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_lo_silu_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut hlo)?;
        }

        let mut hgm = Q4HcArgs {
            res_hc: d_xn.ptr(),
            sub_in: d_gate.ptr(),
            out_f32: d_cur.ptr(),
            out_bf16: d_cur_bf.ptr(),
            out_q8: d_cur_q8.ptr(),
            out_ds: d_cur_ds.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            inv_hc: 0.25,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_gate_mix_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut hgm)?;
        }
        stream.synchronize()?;

        let mut got_cur = vec![0.0f32; m * n];
        d_cur.read(0, bytemuck::cast_slice_mut(&mut got_cur))?;
        for mi in 0..m {
            let tok = toks[mi] as usize;
            let row_f: Vec<f32> = (0..n).map(|i| bf16::from_bits(emb_bf16[tok * n + i]).to_f32()).collect();
            let ss: f32 = row_f.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / n as f32 + 1e-6).sqrt();
            for i in 0..n {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let xn_v = row_f[i] * sc * norm_w[s * n + i];
                    let gv = gate_f32[(mi * hc + s) * n + i];
                    acc += xn_v / (1.0 + (-gv).exp());
                }
                let want = acc * 0.25;
                assert!((got_cur[mi * n + i] - want).abs() < 1e-4, "hc cur mismatch at m={mi}, i={i}");
            }
        }
    }

    // 2. Gated DeltaNet (`nk=2, nv=4, d_state=128`): verify `M=4` single-pass == `4 x M=1` sequential steps!
    {
        let (m, nk, nv, ds) = (4usize, 2usize, 4usize, 128usize);
        let conv_dim = (2 * nk + nv) * ds; // 1024
        let qkvz_dim = conv_dim + nv * ds; // 1536
        let qkvz: Vec<f32> = (0..m * qkvz_dim).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let ba: Vec<f32> = (0..m * 2 * nv).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|i| ((i as f32) * 0.05).sin() * 0.25).collect();
        let ssm_dt: Vec<f32> = (0..nv).map(|i| -1.0 + 0.1 * i as f32).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|i| -0.5 - 0.05 * i as f32).collect();
        let ssm_norm: Vec<f32> = vec![1.0f32; ds];

        let run_gdn = |step_by_step: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            let d_qkvz = DeviceBuffer::alloc(&ctx, qkvz.len() * 4)?;
            d_qkvz.write(0, bytemuck::cast_slice(&qkvz))?;
            let d_ba = DeviceBuffer::alloc(&ctx, ba.len() * 4)?;
            d_ba.write(0, bytemuck::cast_slice(&ba))?;
            let d_cw = DeviceBuffer::alloc(&ctx, conv_w.len() * 4)?;
            d_cw.write(0, bytemuck::cast_slice(&conv_w))?;
            let d_cs = DeviceBuffer::alloc(&ctx, conv_dim * 3 * 4)?;
            d_cs.zero()?;
            let d_dt = DeviceBuffer::alloc(&ctx, nv * 4)?;
            d_dt.write(0, bytemuck::cast_slice(&ssm_dt))?;
            let d_sa = DeviceBuffer::alloc(&ctx, nv * 4)?;
            d_sa.write(0, bytemuck::cast_slice(&ssm_a))?;
            let d_sn = DeviceBuffer::alloc(&ctx, ds * 4)?;
            d_sn.write(0, bytemuck::cast_slice(&ssm_norm))?;
            let d_qs = DeviceBuffer::alloc(&ctx, m * conv_dim * 4)?;
            let d_gb = DeviceBuffer::alloc(&ctx, m * 2 * nv * 4)?;
            let d_st = DeviceBuffer::alloc(&ctx, nv * ds * ds * 4)?;
            d_st.zero()?;
            let d_do = DeviceBuffer::alloc(&ctx, m * nv * ds * 4)?;
            let d_obf = DeviceBuffer::alloc(&ctx, m * nv * ds * 2)?;
            let d_oq8 = DeviceBuffer::alloc(&ctx, m * nv * ds)?;
            let d_ods = DeviceBuffer::alloc(&ctx, m * nv * (ds / 16) * 8)?;
            let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
            d_fr.write(0, bytemuck::cast_slice(&[0u32, 0u32, 1u32, 0u32]))?;

            if step_by_step {
                for t in 0..m {
                    let mut ga = Q4GdnArgs {
                        qkvz: d_qkvz.ptr() + (t * qkvz_dim * 4) as u64,
                        ba: d_ba.ptr() + (t * 2 * nv * 4) as u64,
                        conv_w: d_cw.ptr(),
                        conv_state: d_cs.ptr(),
                        ssm_dt: d_dt.ptr(),
                        ssm_a: d_sa.ptr(),
                        ssm_norm: d_sn.ptr(),
                        qkv_silu: d_qs.ptr() + (t * conv_dim * 4) as u64,
                        gb: d_gb.ptr() + (t * 2 * nv * 4) as u64,
                        gdn_state: d_st.ptr(),
                        delta_out: d_do.ptr() + (t * nv * ds * 4) as u64,
                        out_bf16: d_obf.ptr() + (t * nv * ds * 2) as u64,
                        out_q8: d_oq8.ptr() + (t * nv * ds) as u64,
                        out_ds: d_ods.ptr() + (t * nv * (ds / 16) * 8) as u64,
                        frame: d_fr.ptr(),
                        m: 1,
                        gdn_idx: 0,
                        n_gdn: 1,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: ds as i32,
                        flags: 0,
                        eps: 1e-6,
                        ..Default::default()
                    };
                    unsafe {
                        kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, 1, 1], [128, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, 1, 1], [128, 1, 1], &stream), &mut ga)?;
                    }
                }
            } else {
                let mut ga = Q4GdnArgs {
                    qkvz: d_qkvz.ptr(),
                    ba: d_ba.ptr(),
                    conv_w: d_cw.ptr(),
                    conv_state: d_cs.ptr(),
                    ssm_dt: d_dt.ptr(),
                    ssm_a: d_sa.ptr(),
                    ssm_norm: d_sn.ptr(),
                    qkv_silu: d_qs.ptr(),
                    gb: d_gb.ptr(),
                    gdn_state: d_st.ptr(),
                    delta_out: d_do.ptr(),
                    out_bf16: d_obf.ptr(),
                    out_q8: d_oq8.ptr(),
                    out_ds: d_ods.ptr(),
                    frame: d_fr.ptr(),
                    m: m as i32,
                    gdn_idx: 0,
                    n_gdn: 1,
                    n_k_heads: nk as i32,
                    n_v_heads: nv as i32,
                    d_state: ds as i32,
                    flags: 0,
                    eps: 1e-6,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                }
            }
            stream.synchronize()?;
            let mut dout = vec![0.0f32; m * nv * ds];
            d_do.read(0, bytemuck::cast_slice_mut(&mut dout))?;
            let mut st = vec![0.0f32; nv * ds * ds];
            d_st.read(0, bytemuck::cast_slice_mut(&mut st))?;
            Ok((dout, st))
        };

        let (do_seq, st_seq) = run_gdn(true)?;
        let (do_bat, st_bat) = run_gdn(false)?;
        for i in 0..do_seq.len() {
            assert!((do_seq[i] - do_bat[i]).abs() < 1e-6, "GDN M=4 vs 4xM=1 delta_out diff at {i}");
        }
        for i in 0..st_seq.len() {
            assert!((st_seq[i] - st_bat[i]).abs() < 1e-6, "GDN M=4 vs 4xM=1 state diff at {i}");
        }
    }

    // 3. QSA + Lightning Indexer + 3-pass Radix Top-K (`top_blk = 4`, `seq_len = 26` -> `n_pool = 6 > 4` sparse regime!)
    {
        let (n_head, n_kv, hd, n_rot, idx_nh, idx_hd, top_blk, ctx_cap, sk) = (4usize, 1usize, 256usize, 64usize, 4usize, 128usize, 4usize, 64usize, 4usize);
        let seq_len = 26usize;
        let qk_norms = vec![1.0f32; 2 * hd];
        let idx_norms = vec![1.0f32; 2 * idx_hd];
        let d_qkn = DeviceBuffer::alloc(&ctx, qk_norms.len() * 4)?;
        d_qkn.write(0, bytemuck::cast_slice(&qk_norms))?;
        let d_in = DeviceBuffer::alloc(&ctx, idx_norms.len() * 4)?;
        d_in.write(0, bytemuck::cast_slice(&idx_norms))?;

        let d_qg = DeviceBuffer::alloc(&ctx, n_head * 2 * hd * 4)?;
        let d_k = DeviceBuffer::alloc(&ctx, n_kv * hd * 4)?;
        let d_v = DeviceBuffer::alloc(&ctx, n_kv * hd * 4)?;
        let d_qo = DeviceBuffer::alloc(&ctx, n_head * hd * 4)?;
        let d_go = DeviceBuffer::alloc(&ctx, n_head * hd * 4)?;
        let d_kv = DeviceBuffer::alloc(&ctx, ctx_cap * 2 * n_kv * 68 * 4)?;
        d_kv.zero()?;
        let d_iq = DeviceBuffer::alloc(&ctx, idx_nh * idx_hd * 4)?;
        let d_ik = DeviceBuffer::alloc(&ctx, idx_hd * 4)?;
        let d_iraw = DeviceBuffer::alloc(&ctx, 4096 * (idx_hd / 2) * 4)?;
        d_iraw.zero()?;
        let d_ipool = DeviceBuffer::alloc(&ctx, (ctx_cap / 4) * (idx_hd / 2) * 4)?;
        d_ipool.zero()?;
        let d_isc = DeviceBuffer::alloc(&ctx, (ctx_cap / 4) * 4)?;
        d_isc.zero()?;
        let d_isel = DeviceBuffer::alloc(&ctx, top_blk * 4)?;
        d_isel.zero()?;
        let d_po = DeviceBuffer::alloc(&ctx, sk * n_head * hd * 4)?;
        let d_pml = DeviceBuffer::alloc(&ctx, sk * n_head * 8)?;
        let d_obf = DeviceBuffer::alloc(&ctx, n_head * hd * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, n_head * hd)?;
        let d_ods = DeviceBuffer::alloc(&ctx, n_head * (hd / 16) * 8)?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;

        for pos in 0..seq_len {
            let qg_h: Vec<f32> = (0..n_head * 2 * hd).map(|i| ((pos * 31 + i) as f32 * 0.07).sin()).collect();
            let k_h: Vec<f32> = (0..n_kv * hd).map(|i| ((pos * 17 + i) as f32 * 0.09).cos()).collect();
            let v_h: Vec<f32> = (0..n_kv * hd).map(|i| ((pos * 13 + i) as f32 * 0.05).sin()).collect();
            let iq_h: Vec<f32> = (0..idx_nh * idx_hd).map(|i| ((pos * 23 + i) as f32 * 0.11).cos()).collect();
            let ik_h: Vec<f32> = (0..idx_hd).map(|i| ((pos * 19 + i) as f32 * 0.13).sin()).collect();
            d_qg.write(0, bytemuck::cast_slice(&qg_h))?;
            d_k.write(0, bytemuck::cast_slice(&k_h))?;
            d_v.write(0, bytemuck::cast_slice(&v_h))?;
            d_iq.write(0, bytemuck::cast_slice(&iq_h))?;
            d_ik.write(0, bytemuck::cast_slice(&ik_h))?;
            d_fr.write(0, bytemuck::cast_slice(&[pos as u32, 0, 1, 0]))?;

            let mut qa = Q4QsaArgs {
                q_gate: d_qg.ptr(),
                k_in: d_k.ptr(),
                v_in: d_v.ptr(),
                qk_norms: d_qkn.ptr(),
                q_out: d_qo.ptr(),
                gate_out: d_go.ptr(),
                kv_cache: d_kv.ptr(),
                idx_q: d_iq.ptr(),
                idx_k_in: d_ik.ptr(),
                idx_norms: d_in.ptr(),
                idx_raw: d_iraw.ptr(),
                idx_pool: d_ipool.ptr(),
                idx_scores: d_isc.ptr(),
                idx_sel: d_isel.ptr(),
                part_o: d_po.ptr(),
                part_ml: d_pml.ptr(),
                out_bf16: d_obf.ptr(),
                out_q8: d_oq8.ptr(),
                out_ds: d_ods.ptr(),
                frame: d_fr.ptr(),
                m: 1,
                layer: 0,
                ctx: ctx_cap as i32,
                n_head: n_head as i32,
                n_kv: n_kv as i32,
                hd: hd as i32,
                n_rot: n_rot as i32,
                idx_n_head: idx_nh as i32,
                idx_hd: idx_hd as i32,
                top_blk: top_blk as i32,
                split_k_and_flags: (sk as i32) | 0x10000, // Q8_0 KV!
                eps: 1e-6,
                rope_base: 10_000_000.0,
                kq_scale: (hd as f32).sqrt().recip(),
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_qsa_prep", &LaunchConfig::new([(n_head + n_kv) as u32, 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_prep", &LaunchConfig::new([(idx_nh + 1) as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_score", &LaunchConfig::new([((ctx_cap / 4) as u32).div_ceil(8), 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_topk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([n_head as u32, sk as u32, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([n_head as u32, 1, 1], [256, 1, 1], &stream), &mut qa)?;
            }
        }
        stream.synchronize()?;
        let mut sel = vec![0u32; top_blk];
        d_isel.read(0, bytemuck::cast_slice_mut(&mut sel))?;
        for &b in &sel {
            assert!(b < 6, "selected block {b} out of range 0..6");
        }
        let mut out_bf = vec![0u16; n_head * hd];
        d_obf.read(0, bytemuck::cast_slice_mut(&mut out_bf))?;
        assert!(out_bf.iter().all(|&u| bf16::from_bits(u).to_f32().is_finite()));
    }

    // 4. 256-expert Softmax top-8 router + 2-stage Argmax parity
    {
        let (m, ne, k_sel) = (3usize, 256usize, 8usize);
        let rlog: Vec<f32> = (0..m * ne).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        let d_rl = DeviceBuffer::alloc(&ctx, rlog.len() * 4)?;
        d_rl.write(0, bytemuck::cast_slice(&rlog))?;
        let d_ids = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_wts = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_eoff = DeviceBuffer::alloc(&ctx, (ne + 1) * 4)?;
        let d_d2s = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;

        let mut ma = Q4MoeArgs {
            router_logits: d_rl.ptr(),
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_eoff.ptr(),
            dst2src: d_d2s.ptr(),
            m: m as i32,
            n_experts: ne as i32,
            top_k: k_sel as i32,
            route_scale: 1.5,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_router_top8_softmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut ma)?;
        }

        let vocab = 5000usize;
        let logits: Vec<f32> = (0..m * vocab).map(|i| if i == 4321 { 99.0 } else { ((i as f32) * 0.13).cos() }).collect();
        let d_lg = DeviceBuffer::alloc(&ctx, logits.len() * 4)?;
        d_lg.write(0, bytemuck::cast_slice(&logits))?;
        let d_pv = DeviceBuffer::alloc(&ctx, m * 64 * 4)?;
        let d_pi = DeviceBuffer::alloc(&ctx, m * 64 * 4)?;
        let d_ot = DeviceBuffer::alloc(&ctx, m * 4)?;
        let mut aa = Q4ArgmaxArgs {
            logits: d_lg.ptr(),
            part_vals: d_pv.ptr(),
            part_idxs: d_pi.ptr(),
            out_toks: d_ot.ptr(),
            m: m as i32,
            vocab: vocab as i32,
            num_parts: 64,
            _pad: 0,
        };
        unsafe {
            kernels.launch("q4_argmax_stage1", &LaunchConfig::new([64, m as u32, 1], [256, 1, 1], &stream), &mut aa)?;
            kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, m as u32, 1], [64, 1, 1], &stream), &mut aa)?;
        }
        stream.synchronize()?;

        let mut got_ids = vec![0i32; m * k_sel];
        let mut got_wts = vec![0.0f32; m * k_sel];
        let mut got_eoff = vec![0i32; ne + 1];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
        d_wts.read(0, bytemuck::cast_slice_mut(&mut got_wts))?;
        d_eoff.read(0, bytemuck::cast_slice_mut(&mut got_eoff))?;
        assert_eq!(got_eoff[ne] as usize, m * k_sel);
        for mi in 0..m {
            let sl = &rlog[mi * ne..(mi + 1) * ne];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            order.truncate(k_sel);
            let wsum: f32 = order.iter().map(|&i| probs[i]).sum::<f32>().max(6.103515625e-5);
            for r in 0..k_sel {
                assert_eq!(got_ids[mi * k_sel + r] as usize, order[r]);
                let want_w = probs[order[r]] / wsum * 1.5;
                assert!((got_wts[mi * k_sel + r] - want_w).abs() < 1e-5);
            }
        }

        let mut got_toks = vec![0i32; m];
        d_ot.read(0, bytemuck::cast_slice_mut(&mut got_toks))?;
        assert_eq!(got_toks[0], 4321);
    }

    // 5. VramSharded PLE gather (`q4_ple_gather_vram` F32) + `q4_ple_gate_norm` + `q4_ple_conv_add`
    {
        let (m, hc, n, lh, hd) = (2usize, 4usize, 32usize, 2usize, 16usize);
        let hc_dim = hc * n;
        let ple_rows = 8usize;
        let ple_table_f32: Vec<f32> = (0..ple_rows * hd).map(|i| ((i as f32) * 0.21).sin()).collect();
        let row_idx = [3i32, 5, 4, 7]; // row_offset = 2 -> local rows [1, 3, 2, 5]
        let d_ri = DeviceBuffer::alloc(&ctx, row_idx.len() * 4)?;
        d_ri.write(0, bytemuck::cast_slice(&row_idx))?;
        let d_pc = DeviceBuffer::alloc(&ctx, ple_table_f32.len() * 4)?;
        d_pc.write(0, bytemuck::cast_slice(&ple_table_f32))?;
        let d_pbf = DeviceBuffer::alloc(&ctx, m * lh * hd * 2)?;
        let d_pq8 = DeviceBuffer::alloc(&ctx, m * lh * hd)?;
        let d_pds = DeviceBuffer::alloc(&ctx, m * lh * (hd / 16) * 8)?;
        let d_pk = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let pk_h: Vec<f32> = (0..m * hc_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        d_pk.write(0, bytemuck::cast_slice(&pk_h))?;
        let d_pv = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let pv_h: Vec<f32> = (0..m * n).map(|i| ((i as f32) * 0.11).sin()).collect();
        d_pv.write(0, bytemuck::cast_slice(&pv_h))?;
        let d_res = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let res_h: Vec<f32> = (0..m * hc_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        d_res.write(0, bytemuck::cast_slice(&res_h))?;
        let d_nc = DeviceBuffer::alloc(&ctx, 3 * hc_dim * 4)?;
        d_nc.write(0, bytemuck::cast_slice(&vec![1.0f32; 3 * hc_dim]))?;
        let d_cw = DeviceBuffer::alloc(&ctx, hc_dim * 4 * 4)?;
        d_cw.write(0, bytemuck::cast_slice(&vec![0.25f32; hc_dim * 4]))?;
        let d_cs = DeviceBuffer::alloc(&ctx, hc_dim * 9 * 4)?;
        d_cs.zero()?;
        let d_gt = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let d_nm = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;

        let mut pa = Q4QscPleArgs {
            row_indices: d_ri.ptr(),
            ple_codes: d_pc.ptr(),
            ple_params: 0,
            out_bf16: d_pbf.ptr(),
            out_q8: d_pq8.ptr(),
            out_ds: d_pds.ptr(),
            ple_key: d_pk.ptr(),
            ple_val: d_pv.ptr(),
            res_hc: d_res.ptr(),
            norms_cat: d_nc.ptr(),
            conv_w: d_cw.ptr(),
            conv_state: d_cs.ptr(),
            gated: d_gt.ptr(),
            normed: d_nm.ptr(),
            frame: d_fr.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            local_heads: lh as i32,
            head_dim: hd as i32,
            row_offset: 2,
            fmt_and_flags: 0, // QSC_FMT_F32 = 0
            _pad: 0,
            scale: 2.0,
            eps: 1e-6,
        };
        unsafe {
            kernels.launch("q4_ple_gather_vram", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream), &mut pa)?;
            kernels.launch("q4_qsc_ple_gate_norm", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &stream), &mut pa)?;
            kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut pa)?;
        }
        stream.synchronize()?;

        let mut got_pbf = vec![0u16; m * lh * hd];
        d_pbf.read(0, bytemuck::cast_slice_mut(&mut got_pbf))?;
        for mi in 0..m {
            for h_i in 0..lh {
                let r_loc = (row_idx[mi * lh + h_i] - 2) as usize;
                for c in 0..hd {
                    let want = bf16::from_f32(ple_table_f32[r_loc * hd + c] * 2.0).to_f32();
                    let got = bf16::from_bits(got_pbf[(mi * lh + h_i) * hd + c]).to_f32();
                    assert!((got - want).abs() < 1e-6, "PLE gather mismatch");
                }
            }
        }
    }

    // 6. Two-pass Chunk-32 WY Tensor-Core GDN (`q4_gdn_wy32_prep` + `scan_ns2` / `scan_ns4`) vs exact `q4_gdn_state_step` (`M = 77`)
    {
        let (m, nk, nv, ds) = (77usize, 2usize, 4usize, 128usize);
        let key_dim = nk * ds;
        let val_dim = nv * ds;
        let conv_dim = 2 * key_dim + val_dim;
        let n_chunks = m.div_ceil(32);

        // Normalized Q/K and random V + realistic g <= 0, beta in (0, 1)
        let mut qkv = vec![0.0f32; m * conv_dim];
        for t in 0..m {
            for kh in 0..nk {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for d in 0..ds {
                    let qv = (((t * 17 + kh * 31 + d * 7) as f32) * 0.13).sin();
                    let kv = (((t * 19 + kh * 23 + d * 11) as f32) * 0.11).cos();
                    qkv[t * conv_dim + kh * ds + d] = qv;
                    qkv[t * conv_dim + key_dim + kh * ds + d] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
                let iq = 1.0 / (sq + 1e-6).sqrt();
                let ik = 1.0 / (sk + 1e-6).sqrt();
                for d in 0..ds {
                    qkv[t * conv_dim + kh * ds + d] *= iq;
                    qkv[t * conv_dim + key_dim + kh * ds + d] *= ik;
                }
            }
            for vh in 0..nv {
                for d in 0..ds {
                    qkv[t * conv_dim + 2 * key_dim + vh * ds + d] = (((t * 13 + vh * 29 + d * 5) as f32) * 0.09).sin() * 0.5;
                }
            }
        }
        let mut gb = vec![0.0f32; m * 2 * nv];
        for t in 0..m {
            for vh in 0..nv {
                gb[t * 2 * nv + vh] = -0.05 - 0.12 * (((t * 7 + vh * 13) as f32) * 0.21).sin().abs();
                gb[t * 2 * nv + nv + vh] = 0.2 + 0.5 * (((t * 11 + vh * 17) as f32) * 0.19).cos().abs();
            }
        }
        let init_st: Vec<f32> = (0..nv * ds * ds).map(|i| ((i as f32) * 0.017).sin() * 0.1).collect();

        let d_qkv = DeviceBuffer::alloc(&ctx, qkv.len() * 4)?;
        d_qkv.write(0, bytemuck::cast_slice(&qkv))?;
        let d_gb = DeviceBuffer::alloc(&ctx, gb.len() * 4)?;
        d_gb.write(0, bytemuck::cast_slice(&gb))?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;
        let d_st_ref = DeviceBuffer::alloc(&ctx, init_st.len() * 4)?;
        d_st_ref.write(0, bytemuck::cast_slice(&init_st))?;
        let d_out_ref = DeviceBuffer::alloc(&ctx, m * val_dim * 4)?;
        let d_ws = DeviceBuffer::alloc(&ctx, nv * n_chunks * 9408 * 2)?;

        let mut ga = Q4GdnArgs {
            qkvz: 0, ba: 0, conv_w: 0, conv_state: 0, ssm_dt: 0, ssm_a: 0, ssm_norm: 0,
            qkv_silu: d_qkv.ptr(),
            gb: d_gb.ptr(),
            gdn_state: d_st_ref.ptr(),
            delta_out: d_out_ref.ptr(),
            out_bf16: d_ws.ptr(),
            out_q8: 0, out_ds: 0,
            frame: d_fr.ptr(),
            m: m as i32, gdn_idx: 0, n_gdn: 1,
            n_k_heads: nk as i32, n_v_heads: nv as i32, d_state: ds as i32,
            flags: 0, eps: 1e-6,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
        }
        stream.synchronize()?;
        let mut ref_out = vec![0.0f32; m * val_dim];
        let mut ref_st = vec![0.0f32; init_st.len()];
        d_out_ref.read(0, bytemuck::cast_slice_mut(&mut ref_out))?;
        d_st_ref.read(0, bytemuck::cast_slice_mut(&mut ref_st))?;

        for (scan_name, ns, nthreads) in [("q4_gdn_wy32_scan_ns2", 2u32, 256u32), ("q4_gdn_wy32_scan_ns4", 4u32, 128u32)] {
            let d_st = DeviceBuffer::alloc(&ctx, init_st.len() * 4)?;
            d_st.write(0, bytemuck::cast_slice(&init_st))?;
            let d_out = DeviceBuffer::alloc(&ctx, m * val_dim * 4)?;
            d_out.zero()?;
            ga.gdn_state = d_st.ptr();
            ga.delta_out = d_out.ptr();
            unsafe {
                kernels.launch("q4_gdn_wy32_prep", &LaunchConfig::new([nv as u32, n_chunks as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                kernels.launch(scan_name, &LaunchConfig::new([nv as u32, ns, 1], [nthreads, 1, 1], &stream), &mut ga)?;
            }
            stream.synchronize()?;
            let mut got_out = vec![0.0f32; m * val_dim];
            let mut got_st = vec![0.0f32; init_st.len()];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got_out))?;
            d_st.read(0, bytemuck::cast_slice_mut(&mut got_st))?;
            let max_o = ref_out.iter().zip(&got_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_s = ref_st.iter().zip(&got_st).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_o < 5e-3, "{scan_name} output max_err={max_o}");
            assert!(max_s < 5e-3, "{scan_name} state max_err={max_s}");
        }
    }

    Ok(())
}

#[test]
fn qwen4_qsa_idx_topk_deterministic_ties_and_sorted() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let n_pool = 1024usize;
    let top_blk = 128usize;
    let ctx_len = n_pool * 4;
    let m = 2usize;

    // Row 0: 60 strictly above pivot (2.0), 300 exact ties at pivot (1.0), rest 0.0
    // Row 1: 40 strictly above pivot (3.5), rest ALL 0.0 (zero-pivot tie case!)
    let mut scores = vec![0.0f32; m * n_pool];
    let mut want0 = Vec::new();
    for i in 0..60usize {
        let b = (i * 17 + 5) % n_pool;
        scores[b] = 2.0;
        want0.push(b as u32);
    }
    let mut ties0 = Vec::new();
    for b in 0..n_pool {
        if scores[b] == 0.0 && b % 3 == 0 && ties0.len() < 300 {
            scores[b] = 1.0;
            ties0.push(b as u32);
        }
    }
    want0.extend_from_slice(&ties0[..(top_blk - want0.len())]);
    want0.sort_unstable();

    let mut want1 = Vec::new();
    for i in 0..40usize {
        let b = (i * 23 + 11) % n_pool;
        scores[n_pool + b] = 3.5;
        want1.push(b as u32);
    }
    for b in 0..n_pool {
        if want1.len() >= top_blk {
            break;
        }
        if scores[n_pool + b] == 0.0 {
            want1.push(b as u32);
        }
    }
    want1.sort_unstable();

    let d_scores = DeviceBuffer::alloc(&ctx, scores.len() * 4)?;
    d_scores.write(0, bytemuck::cast_slice(&scores))?;
    let d_sel = DeviceBuffer::alloc(&ctx, m * top_blk * 4)?;
    let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
    let frame = [(ctx_len - 2) as u32, 0u32, 1u32, 0u32];
    d_frame.write(0, bytemuck::cast_slice(&frame))?;

    let mut qa = Q4QsaArgs {
        idx_scores: d_scores.ptr(),
        idx_sel: d_sel.ptr(),
        frame: d_frame.ptr(),
        m: m as i32,
        ctx: ctx_len as i32,
        top_blk: top_blk as i32,
        ..Default::default()
    };

    let packed: Vec<u16> = scores.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
    for kernel in ["q4_qsa_idx_topk", "q4_qsa_idx_topk_fp16"] {
        if kernel == "q4_qsa_idx_topk_fp16" {
            d_scores.write(0, bytemuck::cast_slice(&packed))?;
        }
        for rep in 0..10 {
            d_sel.zero()?;
            unsafe {
                kernels.launch(kernel, &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut qa)?;
            }
            stream.synchronize()?;
            let mut got = vec![0u32; m * top_blk];
            d_sel.read(0, bytemuck::cast_slice_mut(&mut got))?;
            let r0 = &got[..top_blk];
            let r1 = &got[top_blk..];
            assert_eq!(r0, want0.as_slice(), "{kernel} rep {rep} row 0 non-deterministic or unsorted");
            assert_eq!(r1, want1.as_slice(), "{kernel} rep {rep} row 1 (zero-pivot ties) non-deterministic or unsorted");
        }
    }
    Ok(())
}

#[test]
fn qwen4_qsa_idx_par_topk_matches_serial_at_long_ctx() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let (m, n_pool, top_blk, ctx_cap) = (4usize, 20_000usize, 512usize, 81_920usize);
    let max_pool = ctx_cap / 4;
    let mut scores_f16 = vec![0u16; m * max_pool];
    let mut g_sc_host = vec![0u32; m * 392];
    for row in 0..m {
        for j in 0..n_pool {
            let v = if row == 3 && j % 7 == 0 {
                0.0f32
            } else {
                let h = ((j as u32).wrapping_mul(2654435761) ^ ((row as u32 + 1).wrapping_mul(40503))) & 0xFFFF;
                let x = (h as f32) * (1.0 / 65536.0) * 12.0 - 2.0;
                if x > 0.0 { x } else { 0.0 }
            };
            let h16 = half::f16::from_f32(v).to_bits() & 0x7FFF;
            scores_f16[row * max_pool + j] = h16;
            if h16 != 0 {
                g_sc_host[row * 392 + ((h16 >> 7) as usize)] += 1;
            }
        }
    }
    let d_scores = DeviceBuffer::alloc(&ctx, (m + 1) * max_pool * 4)?;
    d_scores.zero()?;
    d_scores.write(0, bytemuck::cast_slice(&scores_f16))?;
    d_scores.write(m * max_pool * 4, bytemuck::cast_slice(&g_sc_host))?;

    let frame = [(n_pool * 4) as u32, 0, 0, 0];
    let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
    d_frame.write(0, bytemuck::cast_slice(&frame))?;
    let d_sel_ser = DeviceBuffer::alloc(&ctx, m * top_blk * 4)?;
    let d_sel_par = DeviceBuffer::alloc(&ctx, m * top_blk * 4)?;

    let mut qa_ser = Q4QsaArgs {
        frame: d_frame.ptr(),
        idx_scores: d_scores.ptr(),
        idx_sel: d_sel_ser.ptr(),
        m: m as i32,
        ctx: ctx_cap as i32,
        top_blk: top_blk as i32,
        ..Default::default()
    };
    let mut qa_par = Q4QsaArgs {
        frame: d_frame.ptr(),
        idx_scores: d_scores.ptr(),
        idx_sel: d_sel_par.ptr(),
        m: m as i32,
        ctx: ctx_cap as i32,
        top_blk: top_blk as i32,
        ..Default::default()
    };

    unsafe {
        kernels.launch("q4_qsa_idx_topk_fp16", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut qa_ser)?;
        kernels.launch("q4_qsa_idx_topk_stage1", &LaunchConfig::new([32, m as u32, 1], [256, 1, 1], &stream), &mut qa_par)?;
        kernels.launch("q4_qsa_idx_topk_stage2", &LaunchConfig::new([32, m as u32, 1], [256, 1, 1], &stream), &mut qa_par)?;
    }
    stream.synchronize()?;

    let mut ser = vec![0u32; m * top_blk];
    let mut par = vec![0u32; m * top_blk];
    d_sel_ser.read(0, bytemuck::cast_slice_mut(&mut ser))?;
    d_sel_par.read(0, bytemuck::cast_slice_mut(&mut par))?;
    for row in 0..m {
        // Verify exact score multiset equality (ties at the boundary pivot may choose different indices).
        let mut s_scores: Vec<u16> = ser[row * top_blk..(row + 1) * top_blk]
            .iter()
            .map(|&idx| scores_f16[row * max_pool + idx as usize])
            .collect();
        let mut p_scores: Vec<u16> = par[row * top_blk..(row + 1) * top_blk]
            .iter()
            .map(|&idx| scores_f16[row * max_pool + idx as usize])
            .collect();
        s_scores.sort_unstable();
        p_scores.sort_unstable();
        assert_eq!(p_scores, s_scores, "row {row}: 32-CTA par FP16 topk score multiset diverged from serial");
        // Verify all 512 selected indices are distinct and in-bounds `< n_pool`.
        let mut p_idx = par[row * top_blk..(row + 1) * top_blk].to_vec();
        p_idx.sort_unstable();
        p_idx.dedup();
        assert_eq!(p_idx.len(), top_blk, "row {row}: duplicate selected indices in par topk");
        assert!(*p_idx.last().unwrap() < n_pool as u32, "row {row}: out-of-bounds index");
    }
    Ok(())
}

#[test]
fn qwen4_qsa_idx_score_fast_tc_matches_scalar_fast() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    if !kernels.sm.has_imma_s8() {
        return Ok(());
    }
    let (ctx_cap, top_blk, idx_h, idx_hd) = (81_920usize, 512usize, 4usize, 128usize);
    let max_pool = ctx_cap / 4;
    let n_pool = 10_013usize; // odd non-multiple-of-32 tail stress!
    let pos0 = n_pool * 4 - 1;
    let mut pool_f16 = vec![0u16; max_pool * idx_hd];
    for b in 0..max_pool {
        for d in 0..idx_hd {
            let v = (((b * 131 + d * 17) as f32) * 0.031).sin() * 0.6;
            pool_f16[b * idx_hd + d] = half::f16::from_f32(v).to_bits();
        }
    }
    let d_pool = DeviceBuffer::alloc(&ctx, pool_f16.len() * 2)?;
    d_pool.write(0, bytemuck::cast_slice(&pool_f16))?;

    for m in [1usize, 2, 3, 4] {
        let mut q_f32 = vec![0.0f32; m * idx_h * idx_hd];
        for i in 0..q_f32.len() {
            q_f32[i] = ((i as f32) * 0.073 + m as f32).cos() * 0.8;
        }
        let d_q = DeviceBuffer::alloc(&ctx, q_f32.len() * 4)?;
        d_q.write(0, bytemuck::cast_slice(&q_f32))?;
        let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
        d_frame.write(0, bytemuck::cast_slice(&[pos0 as u32, 0u32, 0u32, 0u32]))?;
        let d_sc_ref = DeviceBuffer::alloc(&ctx, (m + 1) * max_pool * 4)?;
        let d_sc_tc = DeviceBuffer::alloc(&ctx, (m + 1) * max_pool * 4)?;
        d_sc_ref.zero()?;
        d_sc_tc.zero()?;

        let mut qa_ref = Q4QsaArgs {
            frame: d_frame.ptr(),
            idx_q: d_q.ptr(),
            idx_pool: d_pool.ptr(),
            idx_scores: d_sc_ref.ptr(),
            m: m as i32,
            ctx: ctx_cap as i32,
            idx_n_head: idx_h as i32,
            idx_hd: idx_hd as i32,
            top_blk: top_blk as i32,
            ..Default::default()
        };
        let mut qa_tc = qa_ref;
        qa_tc.idx_scores = d_sc_tc.ptr();
        unsafe {
            kernels.launch("q4_qsa_idx_score_fast", &LaunchConfig::new([256, 1, 1], [256, 1, 1], &stream), &mut qa_ref)?;
            kernels.launch("q4_qsa_idx_score_fast_tc", &LaunchConfig::new([256, 1, 1], [128, 1, 1], &stream), &mut qa_tc)?;
        }
        stream.synchronize()?;

        let mut s_ref = vec![0u16; m * max_pool];
        let mut s_tc = vec![0u16; m * max_pool];
        d_sc_ref.read(0, bytemuck::cast_slice_mut(&mut s_ref))?;
        d_sc_tc.read(0, bytemuck::cast_slice_mut(&mut s_tc))?;
        let mut max_err = 0.0f32;
        for row in 0..m {
            let np = (pos0 + row + 1) / 4;
            for j in 0..np {
                let r = half::f16::from_bits(s_ref[row * max_pool + j]).to_f32();
                let t = half::f16::from_bits(s_tc[row * max_pool + j]).to_f32();
                max_err = max_err.max((r - t).abs());
            }
        }
        assert!(max_err < 1e-2, "m={m}: q4_qsa_idx_score_fast_tc max_err={max_err}");

        // Verify histogram sum equals exact count of non-zero scores in s_tc!
        let mut g_tc = vec![0u32; m * 392];
        d_sc_tc.read(m * max_pool * 4, bytemuck::cast_slice_mut(&mut g_tc))?;
        for row in 0..m {
            let np = (pos0 + row + 1) / 4;
            let nz_expect = s_tc[row * max_pool..row * max_pool + np].iter().filter(|&&h| h != 0).count() as u32;
            let nz_hist: u32 = g_tc[row * 392..row * 392 + 256].iter().sum();
            assert_eq!(nz_hist, nz_expect, "m={m} row={row}: histogram count mismatch");
        }
    }
    Ok(())
}

#[test]
fn qwen4_batched_mtp_prefill_matches_serial_m1() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let (m, hc, n, vocab) = (7usize, 4usize, 64usize, 32usize);
    let toks: Vec<i32> = (0..m).map(|i| ((i * 5 + 3) % vocab) as i32).collect();
    let emb_bf16: Vec<u16> = (0..vocab * n)
        .map(|i| bf16::from_f32(((i as f32) * 0.11).sin() * 0.9).to_bits())
        .collect();
    let h_prev: Vec<f32> = (0..hc * n).map(|i| ((i as f32) * 0.07).cos() * 0.8).collect();
    let res_hc: Vec<f32> = (0..m * hc * n).map(|i| ((i as f32) * 0.13).sin() * 1.1).collect();
    let enorm_hnorm: Vec<f32> = (0..(1 + hc) * n).map(|i| 0.7 + 0.4 * ((i as f32) * 0.05).cos()).collect();

    let d_toks = DeviceBuffer::alloc(&ctx, m * 4)?;
    d_toks.write(0, bytemuck::cast_slice(&toks))?;
    let d_emb = DeviceBuffer::alloc(&ctx, emb_bf16.len() * 2)?;
    d_emb.write(0, bytemuck::cast_slice(&emb_bf16))?;
    let d_hprev = DeviceBuffer::alloc(&ctx, h_prev.len() * 4)?;
    d_hprev.write(0, bytemuck::cast_slice(&h_prev))?;
    let d_res = DeviceBuffer::alloc(&ctx, res_hc.len() * 4)?;
    d_res.write(0, bytemuck::cast_slice(&res_hc))?;
    let d_nw = DeviceBuffer::alloc(&ctx, enorm_hnorm.len() * 4)?;
    d_nw.write(0, bytemuck::cast_slice(&enorm_hnorm))?;

    let eh_elems = m * hc * 2 * n;
    let d_b_bf16 = DeviceBuffer::alloc(&ctx, eh_elems * 2)?;
    let d_b_q8 = DeviceBuffer::alloc(&ctx, eh_elems)?;
    let d_b_ds = DeviceBuffer::alloc(&ctx, (eh_elems / 16) * 8)?;

    let mut mp_batched = Q4HcArgs {
        tokens: d_toks.ptr(),
        embed_w: d_emb.ptr(),
        res_hc: d_res.ptr(),
        sub_in: d_hprev.ptr(),
        norm_w: d_nw.ptr(),
        out_bf16: d_b_bf16.ptr(),
        out_q8: d_b_q8.ptr(),
        out_ds: d_b_ds.ptr(),
        m: m as i32,
        n_embd: n as i32,
        hc: hc as i32,
        flags: 2, // batched MTP prep
        eps: 1e-6,
        ..Default::default()
    };
    unsafe {
        kernels.launch("q4_mtp_prep_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &stream), &mut mp_batched)?;
    }
    stream.synchronize()?;
    let mut got_bf16 = vec![0u16; eh_elems];
    let mut got_q8 = vec![0i8; eh_elems];
    d_b_bf16.read(0, bytemuck::cast_slice_mut(&mut got_bf16))?;
    d_b_q8.read(0, bytemuck::cast_slice_mut(&mut got_q8))?;

    // Compare bit-for-bit against serial M=1 (`q4_embed_broadcast_hc` + `q4_mtp_prep_q8` flags=0)
    let d_tok1 = DeviceBuffer::alloc(&ctx, 4)?;
    let d_te = DeviceBuffer::alloc(&ctx, n * 4)?;
    let d_s_bf16 = DeviceBuffer::alloc(&ctx, hc * 2 * n * 2)?;
    let d_s_q8 = DeviceBuffer::alloc(&ctx, hc * 2 * n)?;
    let d_s_ds = DeviceBuffer::alloc(&ctx, (hc * 2 * n / 16) * 8)?;
    for mi in 0..m {
        d_tok1.write(0, &toks[mi].to_le_bytes())?;
        let mut emb = Q4HcArgs {
            tokens: d_tok1.ptr(),
            embed_w: d_emb.ptr(),
            out_f32: d_te.ptr(),
            m: 1,
            n_embd: n as i32,
            hc: hc as i32,
            ..Default::default()
        };
        let h_ptr = if mi == 0 {
            d_hprev.ptr()
        } else {
            d_res.ptr() + ((mi - 1) * hc * n * 4) as u64
        };
        let mut mp1 = Q4HcArgs {
            res_hc: h_ptr,
            sub_in: d_te.ptr(),
            norm_w: d_nw.ptr(),
            out_bf16: d_s_bf16.ptr(),
            out_q8: d_s_q8.ptr(),
            out_ds: d_s_ds.ptr(),
            m: 1,
            n_embd: n as i32,
            hc: hc as i32,
            flags: 0,
            eps: 1e-6,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut emb)?;
            kernels.launch("q4_mtp_prep_q8", &LaunchConfig::new([hc as u32, 1, 1], [256, 1, 1], &stream), &mut mp1)?;
        }
        stream.synchronize()?;
        let mut ref_bf16 = vec![0u16; hc * 2 * n];
        let mut ref_q8 = vec![0i8; hc * 2 * n];
        d_s_bf16.read(0, bytemuck::cast_slice_mut(&mut ref_bf16))?;
        d_s_q8.read(0, bytemuck::cast_slice_mut(&mut ref_q8))?;
        let off = mi * hc * 2 * n;
        assert_eq!(&got_bf16[off..off + hc * 2 * n], &ref_bf16[..], "batched MTP prep bf16 mismatch at mi={mi}");
        assert_eq!(&got_q8[off..off + hc * 2 * n], &ref_q8[..], "batched MTP prep q8 mismatch at mi={mi}");
    }
    Ok(())
}

#[test]
fn qwen4_qsa_sparse_prefill_tc_and_idx_score_tc_parity() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    // 1. `q4_qsa_idx_score_tc` vs scalar `q4_qsa_idx_score` (`m = 48, n_pool = 320, idx_nh = 4, idx_hd = 128`)
    {
        let (m, n_pool, idx_nh, idx_hd, top_blk) = (48usize, 320usize, 4usize, 128usize, 16usize);
        let ctx_len = n_pool * 4;
        let pos0 = ctx_len - m;
        let idx_q: Vec<f32> = (0..m * idx_nh * idx_hd)
            .map(|i| ((i as f32) * 0.037).sin() * 0.7)
            .collect();
        let idx_pool_f16: Vec<u16> = (0..n_pool * idx_hd)
            .map(|i| half::f16::from_f32(((i as f32) * 0.053).cos() * 0.6).to_bits())
            .collect();
        let d_iq = DeviceBuffer::alloc(&ctx, idx_q.len() * 4)?;
        d_iq.write(0, bytemuck::cast_slice(&idx_q))?;
        let d_ip = DeviceBuffer::alloc(&ctx, idx_pool_f16.len() * 2)?;
        d_ip.write(0, bytemuck::cast_slice(&idx_pool_f16))?;
        let d_sc_ref = DeviceBuffer::alloc(&ctx, m * n_pool * 4)?;
        let d_sc_tc = DeviceBuffer::alloc(&ctx, m * n_pool * 4)?;
        d_sc_ref.zero()?;
        d_sc_tc.zero()?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[pos0 as u32, 0, 1, 0]))?;

        let mut qa = Q4QsaArgs {
            idx_q: d_iq.ptr(),
            idx_pool: d_ip.ptr(),
            idx_scores: d_sc_ref.ptr(),
            frame: d_fr.ptr(),
            m: m as i32,
            layer: 0,
            ctx: ctx_len as i32,
            idx_n_head: idx_nh as i32,
            idx_hd: idx_hd as i32,
            top_blk: top_blk as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_qsa_idx_score", &LaunchConfig::new([(n_pool as u32).div_ceil(8), 1, 1], [256, 1, 1], &stream), &mut qa)?;
        }
        qa.idx_scores = d_sc_tc.ptr();
        unsafe {
            kernels.launch(
                "q4_qsa_idx_score_tc",
                &LaunchConfig::new([(n_pool as u32).div_ceil(64), (m as u32).div_ceil(32), 1], [128, 1, 1], &stream),
                &mut qa,
            )?;
        }
        stream.synchronize()?;
        let mut r_ref = vec![0.0f32; m * n_pool];
        let mut r_tc = vec![0.0f32; m * n_pool];
        d_sc_ref.read(0, bytemuck::cast_slice_mut(&mut r_ref))?;
        d_sc_tc.read(0, bytemuck::cast_slice_mut(&mut r_tc))?;
        let mut max_err = 0.0f32;
        for mi in 0..m {
            let np = (pos0 + mi + 1) >> 2;
            for p in 0..np {
                let err = (r_ref[mi * n_pool + p] - r_tc[mi * n_pool + p]).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 2e-2, "q4_qsa_idx_score_tc max_err={max_err}");
    }

    // 2. `q4_qsa_sparse_prefill_tc` vs scalar `q4_qsa_attn_splitk_part + reduce` across dense->sparse boundary!
    //    `top_blk = 16` -> threshold 64 tokens. `pos0 = 48, m = 32` -> tokens 0..15 dense, 16..31 sparse + tail!
    for &kv_q8 in &[false, true] {
        let (nh, nkv, hd, top_blk) = (8usize, 1usize, 256usize, 16usize);
        let (ctx_len, pos0, m) = (128usize, 48usize, 32usize);
        let split_k = 4usize;

        let q_out: Vec<f32> = (0..m * nh * hd).map(|i| ((i as f32) * 0.041).sin() * 0.5).collect();
        let gate_out: Vec<f32> = (0..m * nh * hd).map(|i| ((i as f32) * 0.029).cos() * 0.8).collect();
        let k_all: Vec<f32> = (0..ctx_len * nkv * hd).map(|i| ((i as f32) * 0.031).cos() * 0.6).collect();
        let v_all: Vec<f32> = (0..ctx_len * nkv * hd).map(|i| ((i as f32) * 0.019).sin() * 0.6).collect();

        let head_u32 = if kv_q8 { 68usize } else { 128usize };
        let slot_stride = 2 * nkv * head_u32;
        let mut kv_raw = vec![0u32; ctx_len * slot_stride];
        for p in 0..ctx_len {
            for kh in 0..nkv {
                for is_v in 0..2usize {
                    let src = if is_v == 0 {
                        &k_all[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd]
                    } else {
                        &v_all[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd]
                    };
                    let dst = &mut kv_raw[p * slot_stride + (is_v * nkv + kh) * head_u32..p * slot_stride + (is_v * nkv + kh + 1) * head_u32];
                    if !kv_q8 {
                        for j in 0..128 {
                            let h0 = half::f16::from_f32(src[2 * j]).to_bits() as u32;
                            let h1 = half::f16::from_f32(src[2 * j + 1]).to_bits() as u32;
                            dst[j] = h0 | (h1 << 16);
                        }
                    } else {
                        let mut scs = [0u16; 8];
                        for blk in 0..8 {
                            let sl = &src[blk * 32..(blk + 1) * 32];
                            let amax = sl.iter().fold(0.0f32, |mx, &v| mx.max(v.abs()));
                            let d = amax / 127.0;
                            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                            scs[blk] = half::f16::from_f32(d).to_bits();
                            for w in 0..8 {
                                let mut pk = 0u32;
                                for b in 0..4 {
                                    let q = (sl[w * 4 + b] * inv).round().clamp(-127.0, 127.0) as i8;
                                    pk |= ((q as u8) as u32) << (8 * b);
                                }
                                dst[4 + blk * 8 + w] = pk;
                            }
                        }
                        for pair in 0..4 {
                            dst[pair] = (scs[2 * pair] as u32) | ((scs[2 * pair + 1] as u32) << 16);
                        }
                    }
                }
            }
        }

        // Valid sorted sparse selection blocks for every token `m`
        let mut idx_sel = vec![0u32; m * top_blk];
        for mi in 0..m {
            let np = ((pos0 + mi + 1) >> 2).max(top_blk);
            for bi in 0..top_blk {
                idx_sel[mi * top_blk + bi] = ((bi * (np - 1)) / top_blk) as u32;
            }
        }

        let d_q = DeviceBuffer::alloc(&ctx, q_out.len() * 4)?;
        d_q.write(0, bytemuck::cast_slice(&q_out))?;
        let d_g = DeviceBuffer::alloc(&ctx, gate_out.len() * 4)?;
        d_g.write(0, bytemuck::cast_slice(&gate_out))?;
        let d_kv = DeviceBuffer::alloc(&ctx, kv_raw.len() * 4)?;
        d_kv.write(0, bytemuck::cast_slice(&kv_raw))?;
        let d_sel = DeviceBuffer::alloc(&ctx, idx_sel.len() * 4)?;
        d_sel.write(0, bytemuck::cast_slice(&idx_sel))?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[pos0 as u32, 0, 1, 0]))?;
        let d_po = DeviceBuffer::alloc(&ctx, m * split_k * nh * hd * 4)?;
        let d_pml = DeviceBuffer::alloc(&ctx, m * split_k * nh * 8)?;
        let d_ref_bf = DeviceBuffer::alloc(&ctx, m * nh * hd * 2)?;
        let d_ref_q8 = DeviceBuffer::alloc(&ctx, m * nh * hd)?;
        let d_ref_ds = DeviceBuffer::alloc(&ctx, m * nh * (hd / 16) * 8)?;
        let d_tc_bf = DeviceBuffer::alloc(&ctx, m * nh * hd * 2)?;
        let d_tc_q8 = DeviceBuffer::alloc(&ctx, m * nh * hd)?;
        let d_tc_ds = DeviceBuffer::alloc(&ctx, m * nh * (hd / 16) * 8)?;

        let sk_flags = (split_k as i32) | if kv_q8 { 0x10000 } else { 0 };
        let mut qa = Q4QsaArgs {
            q_out: d_q.ptr(),
            gate_out: d_g.ptr(),
            kv_cache: d_kv.ptr(),
            idx_sel: d_sel.ptr(),
            part_o: d_po.ptr(),
            part_ml: d_pml.ptr(),
            out_bf16: d_ref_bf.ptr(),
            out_q8: d_ref_q8.ptr(),
            out_ds: d_ref_ds.ptr(),
            frame: d_fr.ptr(),
            m: m as i32,
            layer: 0,
            ctx: ctx_len as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            hd: hd as i32,
            top_blk: top_blk as i32,
            split_k_and_flags: sk_flags,
            kq_scale: (hd as f32).sqrt().recip(),
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([nh as u32, split_k as u32, m as u32], [256, 1, 1], &stream), &mut qa)?;
            kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &stream), &mut qa)?;
        }
        qa.out_bf16 = d_tc_bf.ptr();
        qa.out_q8 = d_tc_q8.ptr();
        qa.out_ds = d_tc_ds.ptr();
        unsafe {
            kernels.launch("q4_qsa_sparse_prefill_tc", &LaunchConfig::new([nkv as u32, m as u32, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        stream.synchronize()?;

        let mut ref_u16 = vec![0u16; m * nh * hd];
        let mut tc_u16 = vec![0u16; m * nh * hd];
        d_ref_bf.read(0, bytemuck::cast_slice_mut(&mut ref_u16))?;
        d_tc_bf.read(0, bytemuck::cast_slice_mut(&mut tc_u16))?;
        let max_err = ref_u16
            .iter()
            .zip(&tc_u16)
            .map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "q4_qsa_sparse_prefill_tc kv_q8={kv_q8} max_err={max_err}");
    }
    Ok(())
}

#[test]
fn qwen4_32gib_chunk_and_qsa_splitk_policies() {
    use cuda::qwen4::{default_qsa_split_k, default_qwen4_prefill_chunk};
    const GIB: usize = 1 << 30;
    assert_eq!(default_qwen4_prefill_chunk(1, 16 * GIB, 32_768), 512);
    assert_eq!(default_qwen4_prefill_chunk(2, 16 * GIB, 32_768), 1024);
    assert_eq!(default_qwen4_prefill_chunk(1, 24 * GIB, 32_768), 512);
    assert_eq!(default_qwen4_prefill_chunk(2, 24 * GIB, 32_768), 2048);
    assert_eq!(default_qwen4_prefill_chunk(1, 32 * GIB, 32_768), 2048);
    assert_eq!(default_qwen4_prefill_chunk(1, 32 * GIB, 65_536), 2048);
    assert_eq!(default_qwen4_prefill_chunk(1, 32 * GIB, 131_072), 1024);
    assert_eq!(default_qwen4_prefill_chunk(2, 32 * GIB, 32_768), 2048);
    assert_eq!(default_qwen4_prefill_chunk(1, 48 * GIB, 131_072), 2048);
    // GB10 / 96 GB parts double the chunk so grouped MoE tiles fill (measured +10% pp8192 on Q8_0).
    assert_eq!(default_qwen4_prefill_chunk(1, 96 * GIB, 32_768), 4096);
    assert_eq!(default_qwen4_prefill_chunk(1, 128 * GIB, 131_072), 4096);
    assert_eq!(default_qsa_split_k(82), 8);
    assert_eq!(default_qsa_split_k(84), 8);
    assert_eq!(default_qsa_split_k(128), 32);
    assert_eq!(default_qsa_split_k(170), 32);
}

#[test]
fn qwen4_host_mmap_ple_matches_pread() -> Result<()> {
    use cuda::qwen4::{PleMmapTable, PlePreadTable, Qwen4CudaConfig};
    let tmp = tempfile::tempdir()?;

    let write_ple_gguf = |path: &std::path::Path, ty_id: u32, row_elems: u64, n_rows: u64, raw: &[u8], scale: Option<f32>| {
        const ALIGN: u64 = 32;
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let n_tensors: u64 = if scale.is_some() { 2 } else { 1 };
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&n_tensors.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        put_str(&mut buf, "per_layer_token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&row_elems.to_le_bytes());
        buf.extend_from_slice(&n_rows.to_le_bytes());
        buf.extend_from_slice(&ty_id.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let off1 = (raw.len() as u64).div_ceil(ALIGN) * ALIGN;
        if scale.is_some() {
            put_str(&mut buf, "per_layer_token_embd.scale");
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&off1.to_le_bytes());
        }
        let pad = (ALIGN as usize - (buf.len() % ALIGN as usize)) % ALIGN as usize;
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len();
        buf.extend_from_slice(raw);
        if let Some(sc) = scale {
            buf.resize(data_start + off1 as usize, 0);
            buf.extend_from_slice(&sc.to_le_bytes());
        }
        std::fs::write(path, &buf).unwrap();
    };

    // Case 1: Q8_0 (ty_id = 8, block_elems = 32, block_bytes = 34), row_elems = 160 (5 blocks/row), n_rows = 256, scale = 1.25
    {
        let (row_elems, n_rows) = (160usize, 256usize);
        let mut raw = Vec::with_capacity(n_rows * 5 * 34);
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..(n_rows * 5) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let d = half::f16::from_f32((((rng >> 40) & 0xFF) as f32 - 128.0) * 0.002);
            raw.extend_from_slice(&d.to_bits().to_le_bytes());
            for _ in 0..32 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw.push(((rng >> 56) as i8).clamp(-127, 127) as u8);
            }
        }
        let path = tmp.path().join("ple_q8.gguf");
        write_ple_gguf(&path, 8, row_elems as u64, n_rows as u64, &raw, Some(1.25));
        let mut pread = PlePreadTable::open(&path, 1)?;
        let mmap = PleMmapTable::open(&path)?;

        for &m in &[1usize, 64usize] {
            let rows: Vec<u32> = (0..(m * 8)).map(|i| ((i * 37 + 13) % n_rows) as u32).collect();
            let mut out_pread = vec![0u16; rows.len() * row_elems];
            let mut out_mmap = vec![0u16; rows.len() * row_elems];
            pread.gather_into_bf16(&rows, &mut out_pread)?;
            mmap.gather_into_bf16(&rows, &mut out_mmap)?;
            assert_eq!(out_mmap, out_pread, "HostMmap Q8_0 PLE mismatch vs HostPread at m={m}");
        }
    }

    // Case 2: IQ4_XS (ty_id = 23, block_elems = 256, block_bytes = 136), row_elems = 256, n_rows = 128, scale = None
    {
        let (row_elems, n_rows) = (256usize, 128usize);
        let mut raw = Vec::with_capacity(n_rows * 136);
        let mut rng = 0xfeed_face_cafe_babeu64;
        for _ in 0..n_rows {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let d = half::f16::from_f32(0.05);
            raw.extend_from_slice(&d.to_bits().to_le_bytes());
            raw.extend_from_slice(&((rng >> 32) as u16).to_le_bytes());
            for _ in 0..132 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw.push((rng >> 56) as u8);
            }
        }
        let path = tmp.path().join("ple_iq4xs.gguf");
        write_ple_gguf(&path, 23, row_elems as u64, n_rows as u64, &raw, None);
        let mut pread = PlePreadTable::open(&path, 1)?;
        let mmap = PleMmapTable::open(&path)?;

        for &m in &[1usize, 64usize] {
            let rows: Vec<u32> = (0..(m * 8)).map(|i| ((i * 19 + 7) % n_rows) as u32).collect();
            let mut out_pread = vec![0u16; rows.len() * row_elems];
            let mut out_mmap = vec![0u16; rows.len() * row_elems];
            pread.gather_into_bf16(&rows, &mut out_pread)?;
            mmap.gather_into_bf16(&rows, &mut out_mmap)?;
            assert_eq!(out_mmap, out_pread, "HostMmap IQ4_XS PLE mismatch vs HostPread at m={m}");
        }
    }

    // Case 3: `ple_row_indices_into` matches `ple_row_indices` with zero heap allocation
    let cfg = Qwen4CudaConfig {
        n_embd: 2048,
        block_count: 40,
        nextn_layers: 0,
        n_ff_exp: 512,
        n_ff_shexp: 512,
        n_expert: 256,
        n_expert_used: 8,
        expert_weights_scale: 1.0,
        head_count: 16,
        head_count_kv: 2,
        head_dim: 256,
        rms_eps: 1e-6,
        rope_dims: 64,
        rope_base: 10_000_000.0,
        d_inner: 4096,
        d_state: 128,
        conv_kernel: 4,
        n_group: 16,
        dt_rank: 32,
        hc_mult: 4,
        hc_low_rank: 256,
        idx_n_head: 4,
        idx_head_dim: 128,
        idx_top_k: 2048,
        idx_kpool: 4,
        is_recr: vec![true; 40],
        compress_ratios: vec![4; 40],
        ple_layer: Some(1),
        ple_ngram_size: 3,
        ple_heads_per_ngram: 4,
        ple_n_heads: 8,
        ple_head_dim: 160,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248044,
        ple_image_token_id: 248056,
        ple_layer_multipliers: vec![1_000_003, 1_000_033, 1_000_037],
        ple_head_offsets: (0..8).map(|i| i * 1000).collect(),
        ple_head_vocab_sizes: vec![997; 8],
        vocab_size: 248320,
        ctx_len: 32768,
    };
    let mut out_buf = [0u32; 8];
    for &(tok, prev) in &[
        (42u32, &[][..]),
        (99, &[42][..]),
        (777, &[10, 42, 99][..]),
        (5, &[248044, 99][..]),
    ] {
        let want = cfg.ple_row_indices(tok, prev);
        cfg.ple_row_indices_into(tok, prev, &mut out_buf);
        assert_eq!(out_buf.as_slice(), want.as_slice());
    }
    Ok(())
}

#[test]
fn qwen4_hc_splitk_merged_swiglu_kv_and_multi_cta_combine_parity() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    // 1. `q4_hc_lo_silu_q8` with `split_k = 2` (`flags = 1 | (2 << 8)`) matches summed single-plane `split_k = 1`
    {
        let (lr, hc, stride) = (64usize, 4usize, 68usize);
        let p0: Vec<f32> = (0..stride).map(|i| ((i as f32) * 0.13).sin()).collect();
        let p1: Vec<f32> = (0..stride).map(|i| ((i as f32) * 0.17).cos()).collect();
        let sum: Vec<f32> = p0.iter().zip(&p1).map(|(a, b)| a + b).collect();
        let mut both = p0.clone();
        both.extend_from_slice(&p1);

        let d_sum = DeviceBuffer::alloc(&ctx, stride * 4)?;
        d_sum.write(0, bytemuck::cast_slice(&sum))?;
        let d_both = DeviceBuffer::alloc(&ctx, 2 * stride * 4)?;
        d_both.write(0, bytemuck::cast_slice(&both))?;
        let d_inj_ref = DeviceBuffer::alloc(&ctx, hc * 4)?;
        let d_bf_ref = DeviceBuffer::alloc(&ctx, lr * 2)?;
        let d_q8_ref = DeviceBuffer::alloc(&ctx, lr)?;
        let d_ds_ref = DeviceBuffer::alloc(&ctx, (lr / 16) * 8)?;
        let d_inj_sk = DeviceBuffer::alloc(&ctx, hc * 4)?;
        let d_bf_sk = DeviceBuffer::alloc(&ctx, lr * 2)?;
        let d_q8_sk = DeviceBuffer::alloc(&ctx, lr)?;
        let d_ds_sk = DeviceBuffer::alloc(&ctx, (lr / 16) * 8)?;

        let mut a_ref = Q4HcArgs {
            sub_in: d_sum.ptr(),
            inject_w: d_inj_ref.ptr(),
            out_bf16: d_bf_ref.ptr(),
            out_q8: d_q8_ref.ptr(),
            out_ds: d_ds_ref.ptr(),
            m: 1,
            hc: hc as i32,
            low_rank: lr as i32,
            stride: stride as i32,
            flags: 1,
            inv_hc: 0.25,
            ..Default::default()
        };
        let mut a_sk = Q4HcArgs {
            sub_in: d_both.ptr(),
            inject_w: d_inj_sk.ptr(),
            out_bf16: d_bf_sk.ptr(),
            out_q8: d_q8_sk.ptr(),
            out_ds: d_ds_sk.ptr(),
            flags: 1 | (2 << 8),
            ..a_ref
        };
        unsafe {
            kernels.launch("q4_hc_lo_silu_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut a_ref)?;
            kernels.launch("q4_hc_lo_silu_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut a_sk)?;
        }
        stream.synchronize()?;
        let (mut r_bf, mut s_bf) = (vec![0u16; lr], vec![0u16; lr]);
        let (mut r_inj, mut s_inj) = (vec![0.0f32; hc], vec![0.0f32; hc]);
        d_bf_ref.read(0, bytemuck::cast_slice_mut(&mut r_bf))?;
        d_bf_sk.read(0, bytemuck::cast_slice_mut(&mut s_bf))?;
        d_inj_ref.read(0, bytemuck::cast_slice_mut(&mut r_inj))?;
        d_inj_sk.read(0, bytemuck::cast_slice_mut(&mut s_inj))?;
        assert_eq!(r_bf, s_bf, "split_k=2 q4_hc_lo_silu_q8 bf16 mismatch");
        assert_eq!(r_inj, s_inj, "split_k=2 q4_hc_lo_silu_q8 inject_w mismatch");
    }

    // 2. Merged `[gate|up]` `q4_swiglu_q8` (`sh_up = 0`) matches separate `(sh_gate, sh_up)`
    {
        let (m, sh_inter) = (3usize, 128usize);
        let gate: Vec<f32> = (0..m * sh_inter).map(|i| ((i as f32) * 0.09).sin()).collect();
        let up: Vec<f32> = (0..m * sh_inter).map(|i| ((i as f32) * 0.11).cos()).collect();
        let mut merged = Vec::with_capacity(m * 2 * sh_inter);
        for mi in 0..m {
            merged.extend_from_slice(&gate[mi * sh_inter..(mi + 1) * sh_inter]);
            merged.extend_from_slice(&up[mi * sh_inter..(mi + 1) * sh_inter]);
        }
        let d_g = DeviceBuffer::alloc(&ctx, gate.len() * 4)?;
        d_g.write(0, bytemuck::cast_slice(&gate))?;
        let d_u = DeviceBuffer::alloc(&ctx, up.len() * 4)?;
        d_u.write(0, bytemuck::cast_slice(&up))?;
        let d_mg = DeviceBuffer::alloc(&ctx, merged.len() * 4)?;
        d_mg.write(0, bytemuck::cast_slice(&merged))?;
        let d_bf_ref = DeviceBuffer::alloc(&ctx, m * sh_inter * 2)?;
        let d_q8_ref = DeviceBuffer::alloc(&ctx, m * sh_inter)?;
        let d_ds_ref = DeviceBuffer::alloc(&ctx, m * (sh_inter / 16) * 8)?;
        let d_bf_m = DeviceBuffer::alloc(&ctx, m * sh_inter * 2)?;
        let d_q8_m = DeviceBuffer::alloc(&ctx, m * sh_inter)?;
        let d_ds_m = DeviceBuffer::alloc(&ctx, m * (sh_inter / 16) * 8)?;
        let mut ma_ref = Q4MoeArgs {
            sh_gate: d_g.ptr(),
            sh_up: d_u.ptr(),
            sh_bf16: d_bf_ref.ptr(),
            sh_q8: d_q8_ref.ptr(),
            sh_ds: d_ds_ref.ptr(),
            m: m as i32,
            sh_inter: sh_inter as i32,
            ..Default::default()
        };
        let mut ma_m = Q4MoeArgs {
            sh_gate: d_mg.ptr(),
            sh_up: 0,
            sh_bf16: d_bf_m.ptr(),
            sh_q8: d_q8_m.ptr(),
            sh_ds: d_ds_m.ptr(),
            ..ma_ref
        };
        unsafe {
            kernels.launch("q4_swiglu_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut ma_ref)?;
            kernels.launch("q4_swiglu_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut ma_m)?;
        }
        stream.synchronize()?;
        let (mut r_bf, mut m_bf) = (vec![0u16; m * sh_inter], vec![0u16; m * sh_inter]);
        d_bf_ref.read(0, bytemuck::cast_slice_mut(&mut r_bf))?;
        d_bf_m.read(0, bytemuck::cast_slice_mut(&mut m_bf))?;
        assert_eq!(r_bf, m_bf, "merged q4_swiglu_q8 mismatch");
    }

    // 3. Merged `[k|v]` `q4_qsa_prep` (`v_in = 0`) matches separate `(k_in, v_in)`
    {
        let (m, nh, nkv, hd, ctx_len) = (2usize, 4usize, 2usize, 256usize, 16usize);
        let qg: Vec<f32> = (0..m * nh * 2 * hd).map(|i| ((i as f32) * 0.05).sin()).collect();
        let k: Vec<f32> = (0..m * nkv * hd).map(|i| ((i as f32) * 0.07).cos()).collect();
        let v: Vec<f32> = (0..m * nkv * hd).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut kv_merged = Vec::with_capacity(m * 2 * nkv * hd);
        for mi in 0..m {
            kv_merged.extend_from_slice(&k[mi * nkv * hd..(mi + 1) * nkv * hd]);
            kv_merged.extend_from_slice(&v[mi * nkv * hd..(mi + 1) * nkv * hd]);
        }
        let qk_norms: Vec<f32> = (0..2 * hd).map(|i| 0.8 + 0.2 * ((i as f32) * 0.03).cos()).collect();
        let d_qg = DeviceBuffer::alloc(&ctx, qg.len() * 4)?;
        d_qg.write(0, bytemuck::cast_slice(&qg))?;
        let d_k = DeviceBuffer::alloc(&ctx, k.len() * 4)?;
        d_k.write(0, bytemuck::cast_slice(&k))?;
        let d_v = DeviceBuffer::alloc(&ctx, v.len() * 4)?;
        d_v.write(0, bytemuck::cast_slice(&v))?;
        let d_kvm = DeviceBuffer::alloc(&ctx, kv_merged.len() * 4)?;
        d_kvm.write(0, bytemuck::cast_slice(&kv_merged))?;
        let d_n = DeviceBuffer::alloc(&ctx, qk_norms.len() * 4)?;
        d_n.write(0, bytemuck::cast_slice(&qk_norms))?;
        let d_qo = DeviceBuffer::alloc(&ctx, m * nh * hd * 4)?;
        let d_go = DeviceBuffer::alloc(&ctx, m * nh * hd * 4)?;
        let d_kv1 = DeviceBuffer::alloc(&ctx, ctx_len * 2 * nkv * 128 * 4)?;
        let d_kv2 = DeviceBuffer::alloc(&ctx, ctx_len * 2 * nkv * 128 * 4)?;
        d_kv1.zero()?;
        d_kv2.zero()?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[2u32, 0, 1, 0]))?;
        let mut qa1 = Q4QsaArgs {
            q_gate: d_qg.ptr(),
            k_in: d_k.ptr(),
            v_in: d_v.ptr(),
            qk_norms: d_n.ptr(),
            q_out: d_qo.ptr(),
            gate_out: d_go.ptr(),
            kv_cache: d_kv1.ptr(),
            frame: d_fr.ptr(),
            m: m as i32,
            layer: 0,
            ctx: ctx_len as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            hd: hd as i32,
            n_rot: 64,
            eps: 1e-6,
            rope_base: 10_000_000.0,
            ..Default::default()
        };
        let mut qa2 = Q4QsaArgs {
            k_in: d_kvm.ptr(),
            v_in: 0,
            kv_cache: d_kv2.ptr(),
            ..qa1
        };
        unsafe {
            kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &stream), &mut qa1)?;
            kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &stream), &mut qa2)?;
        }
        stream.synchronize()?;
        let (mut kv1, mut kv2) = (vec![0u32; ctx_len * 2 * nkv * 128], vec![0u32; ctx_len * 2 * nkv * 128]);
        d_kv1.read(0, bytemuck::cast_slice_mut(&mut kv1))?;
        d_kv2.read(0, bytemuck::cast_slice_mut(&mut kv2))?;
        assert_eq!(kv1, kv2, "merged [k|v] q4_qsa_prep mismatch");
    }

    // 4. Multi-CTA `q4_moe_shexp_combine` (`grid = [4, 1, 1], block = [128, 1, 1]`) matches 1-CTA `[1, 1, 1], [512, 1, 1]`
    {
        let (e, hc, top_k) = (2048usize, 4usize, 8usize);
        let cur: Vec<f32> = (0..e).map(|i| ((i as f32) * 0.03).sin()).collect();
        let gw: Vec<f32> = (0..e).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
        let sh: Vec<f32> = (0..e).map(|i| ((i as f32) * 0.07).sin()).collect();
        let ep: Vec<f32> = (0..top_k * e).map(|i| ((i as f32) * 0.11).cos() * 0.2).collect();
        let inj = [0.5f32, 1.1, 0.8, 1.3];
        let res0: Vec<f32> = (0..hc * e).map(|i| ((i as f32) * 0.02).sin()).collect();

        let d_cur = DeviceBuffer::alloc(&ctx, e * 4)?;
        d_cur.write(0, bytemuck::cast_slice(&cur))?;
        let d_gw = DeviceBuffer::alloc(&ctx, e * 4)?;
        d_gw.write(0, bytemuck::cast_slice(&gw))?;
        let d_sh = DeviceBuffer::alloc(&ctx, e * 4)?;
        d_sh.write(0, bytemuck::cast_slice(&sh))?;
        let d_ep = DeviceBuffer::alloc(&ctx, ep.len() * 4)?;
        d_ep.write(0, bytemuck::cast_slice(&ep))?;
        let d_inj = DeviceBuffer::alloc(&ctx, hc * 4)?;
        d_inj.write(0, bytemuck::cast_slice(&inj))?;
        let d_r1 = DeviceBuffer::alloc(&ctx, res0.len() * 4)?;
        d_r1.write(0, bytemuck::cast_slice(&res0))?;
        let d_r4 = DeviceBuffer::alloc(&ctx, res0.len() * 4)?;
        d_r4.write(0, bytemuck::cast_slice(&res0))?;

        let mut ma1 = Q4MoeArgs {
            exp_partials: d_ep.ptr(),
            sh_down: d_sh.ptr(),
            cur_f32: d_cur.ptr(),
            shexp_gate_w: d_gw.ptr(),
            inject_w: d_inj.ptr(),
            res_hc_or_bf16: d_r1.ptr(),
            m: 1,
            n_embd: e as i32,
            top_k: top_k as i32,
            hc: hc as i32,
            write_bf16_partial: 0,
            ..Default::default()
        };
        let mut ma4 = Q4MoeArgs { res_hc_or_bf16: d_r4.ptr(), ..ma1 };
        unsafe {
            kernels.launch("q4_moe_shexp_combine", &LaunchConfig::new([1, 1, 1], [512, 1, 1], &stream), &mut ma1)?;
            kernels.launch("q4_moe_shexp_combine", &LaunchConfig::new([4, 1, 1], [128, 1, 1], &stream), &mut ma4)?;
        }
        stream.synchronize()?;
        let (mut out1, mut out4) = (vec![0.0f32; res0.len()], vec![0.0f32; res0.len()]);
        d_r1.read(0, bytemuck::cast_slice_mut(&mut out1))?;
        d_r4.read(0, bytemuck::cast_slice_mut(&mut out4))?;
        let max_err = out1.iter().zip(&out4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "multi-CTA q4_moe_shexp_combine max_err={max_err}");
    }
    Ok(())
}

#[test]
fn qwen4_pageable_stage_guarantees_8byte_alignment_and_pdl_pairing() {
    let mut stage = cuda::qwen4::PinnedStage::pageable(20);
    assert_eq!(stage.as_ptr() as usize % 8, 0, "pageable staging buffer must be 8-byte aligned");
    let words: &mut [i32] = bytemuck::cast_slice_mut(&mut stage.as_mut_slice()[..20]);
    words.copy_from_slice(&[1, 2, 3, 4, 5]);
    assert_eq!(words, &[1, 2, 3, 4, 5]);

    // Verify `sm_120a` cubins have PDL `griddepcontrol` wait+launch pairing in `q4_qsa_attn_splitk_part` & `qsc_gemv_dp4a`
    let q4_src = include_str!("../cu/qwen4_ops.cu");
    let sp_idx = q4_src.find("LF_KERNEL(q4_qsa_attn_splitk_part").unwrap();
    let sp_end = q4_src[sp_idx..].find("// Warp-coalesced 256-dim").unwrap();
    let sp_body = &q4_src[sp_idx..sp_idx + sp_end];
    assert!(sp_body.contains("lf_pdl_wait();"), "q4_qsa_attn_splitk_part missing lf_pdl_wait()");
    assert!(sp_body.matches("lf_pdl_launch();").count() >= 2, "q4_qsa_attn_splitk_part missing lf_pdl_launch()");

    let gemv_src = include_str!("../cu/qsc_gemv.cu");
    let dp_idx = gemv_src.find("void qsc_gemv_dp4a_impl").unwrap();
    let dp_end = gemv_src[dp_idx..].find("void qsc_gemv_q8_m4").unwrap();
    let dp_body = &gemv_src[dp_idx..dp_idx + dp_end];
    assert!(dp_body.matches("lf_pdl_launch();").count() >= 4, "qsc_gemv_dp4a_impl missing lf_pdl_launch() on scalar early return");
}

#[test]
fn qwen4_device_ple_gather_matches_cpu_across_shards_and_eos() -> Result<()> {
    for &(arch, cubins) in cuda::CUBIN_TABLES {
        let (_, bytes) = cubins
            .iter()
            .copied()
            .find(|&(name, _)| name == "qwen4_hc_ple")
            .unwrap_or_else(|| panic!("missing qwen4_hc_ple cubin for {arch}"));
        let syms = kernel_names_from_elf(bytes)?;
        for req in ["q4_ple_ngram_gather_dev", "q4_ple_advance_prev"] {
            assert!(syms.iter().any(|s| s == req), "missing {req} in qwen4_hc_ple ({arch})");
        }
    }

    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    let ngram_size = 3usize;
    let heads_per_ngram = 8usize;
    let n_heads = (ngram_size - 1) * heads_per_ngram; // 16
    let head_dim = 128usize;
    let embed_dim = n_heads * head_dim; // 2048
    let eos = 151_645u32;
    let multipliers = [0x9E37_79B9_7F4A_7C15u64, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB];
    let shard_lens = [97usize, 131, 113]; // total = 341 rows across 3 non-power-of-2 shards
    let prefix_rows_vec = [0u32, 97, 228];
    let total_rows: usize = shard_lens.iter().sum();

    let mut head_offsets = [0u32; 32];
    let mut head_vocab_sizes = [0u32; 32];
    for h in 0..n_heads {
        head_offsets[h] = ((h * 19) % (total_rows - 40)) as u32;
        head_vocab_sizes[h] = 37;
    }

    let scale = 0.375f32;
    let mut fp8_lut = [0u16; 256];
    for c in 0..256usize {
        let s = (c as u32 & 0x80) << 24;
        let e = (c as u32 >> 3) & 0x0F;
        let m = (c as u32) & 0x07;
        let f = if e == 15 && m == 7 {
            0.0
        } else if e == 0 {
            let v = (m as f32) * (1.0 / 512.0);
            if s != 0 { -v } else { v }
        } else {
            f32::from_bits(s | ((e + 120) << 23) | (m << 20))
        };
        fp8_lut[c] = bf16::from_f32(f * scale).to_bits();
    }

    // Exercise every byte value 0..=255 (including 0x7F/0xFF NaN -> 0.0 and subnormals)
    let mut raw_fp8_all = vec![0u8; total_rows * head_dim];
    for (i, b) in raw_fp8_all.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    let mut raw_bf16_all = vec![0u16; total_rows * head_dim];
    for (i, w) in raw_bf16_all.iter_mut().enumerate() {
        *w = fp8_lut[raw_fp8_all[i] as usize];
    }

    let toks: [u32; 10] = [17, 42, eos, 99, 105, 8, eos, eos, 31, 77];
    let init_prev = [Some(501u32), Some(eos)];

    // CPU reference matching Qwen4PleTable::compute_rows + gather_token_bf16
    let mut cpu_out = vec![0u16; toks.len() * embed_dim];
    let mut cpu_prev = init_prev;
    for (ti, &tok) in toks.iter().enumerate() {
        let mut ctx_toks = [0u64; 8];
        ctx_toks[0] = tok as u64;
        let mut cut = false;
        for s in 1..ngram_size {
            let pt = if cut { None } else { cpu_prev[s - 1] };
            match pt {
                Some(t) if t != eos => ctx_toks[s] = t as u64,
                _ => {
                    cut = true;
                    ctx_toks[s] = eos as u64;
                }
            }
        }
        for n in 2..=ngram_size {
            let mut mixed = ctx_toks[0].wrapping_mul(multipliers[0]);
            for j in 1..n {
                mixed ^= ctx_toks[j].wrapping_mul(multipliers[j]);
            }
            let base = (n - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let hi = base + g;
                let r = ((mixed % (head_vocab_sizes[hi] as u64)) as usize) + head_offsets[hi] as usize;
                cpu_out[ti * embed_dim + hi * head_dim..ti * embed_dim + (hi + 1) * head_dim]
                    .copy_from_slice(&raw_bf16_all[r * head_dim..(r + 1) * head_dim]);
            }
        }
        cpu_prev = [Some(tok), cpu_prev[0]];
    }

    let d_lut = DeviceBuffer::alloc(&ctx, 512)?;
    d_lut.write(0, bytemuck::cast_slice(&fp8_lut))?;
    let toks_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
    let d_toks = DeviceBuffer::alloc(&ctx, toks_i32.len() * 4)?;
    d_toks.write(0, bytemuck::cast_slice(&toks_i32))?;
    let d_acc = DeviceBuffer::alloc(&ctx, 4)?;
    let acc_val = [7i32]; // produced=7 (`q4_df2_accept_advance` writes `produced = n_acc + 1`) -> advance by 7 tokens (toks[0..7], ending at toks[6]=eos, toks[5]=8)
    d_acc.write(0, bytemuck::cast_slice(&acc_val))?;

    for is_fp8 in [true, false] {
        let mut dev_shards = Vec::new();
        let mut shard_ptrs = Vec::new();
        let mut prefix_rows = Vec::new();
        for (si, &nrows) in shard_lens.iter().enumerate() {
            let r0 = prefix_rows_vec[si] as usize;
            prefix_rows.push(prefix_rows_vec[si]);
            let buf = if is_fp8 {
                let slice = &raw_fp8_all[r0 * head_dim..(r0 + nrows) * head_dim];
                let b = DeviceBuffer::alloc(&ctx, slice.len())?;
                b.write(0, slice)?;
                b
            } else {
                let slice = &raw_bf16_all[r0 * head_dim..(r0 + nrows) * head_dim];
                let b = DeviceBuffer::alloc(&ctx, slice.len() * 2)?;
                b.write(0, bytemuck::cast_slice(slice))?;
                b
            };
            shard_ptrs.push(buf.ptr());
            dev_shards.push(buf);
        }
        let d_shard_ptrs = DeviceBuffer::alloc(&ctx, shard_ptrs.len() * 8)?;
        d_shard_ptrs.write(0, bytemuck::cast_slice(&shard_ptrs))?;
        let d_prefix_rows = DeviceBuffer::alloc(&ctx, prefix_rows.len() * 4)?;
        d_prefix_rows.write(0, bytemuck::cast_slice(&prefix_rows))?;

        let d_prev = DeviceBuffer::alloc(&ctx, 32)?;
        let init_prev_i32 = [501i32, eos as i32, -1, -1, -1, -1, -1, -1];
        d_prev.write(0, bytemuck::cast_slice(&init_prev_i32))?;
        let d_out = DeviceBuffer::alloc(&ctx, cpu_out.len() * 2)?;
        d_out.zero()?;

        let mut mult_arr = [0u64; 8];
        mult_arr[..3].copy_from_slice(&multipliers);
        let mut args = Q4PleDevGatherArgs {
            multipliers: mult_arr,
            shard_ptrs: d_shard_ptrs.ptr(),
            prefix_rows: d_prefix_rows.ptr(),
            tok_ids: d_toks.ptr(),
            d_prev: d_prev.ptr(),
            fp8_lut: if is_fp8 { d_lut.ptr() } else { 0 },
            out_bf16: d_out.ptr(),
            d_accepted: d_acc.ptr(),
            head_offsets,
            head_vocab_sizes,
            m: toks.len() as i32,
            n_shards: shard_lens.len() as i32,
            ngram_size: ngram_size as i32,
            heads_per_ngram: heads_per_ngram as i32,
            n_heads: n_heads as i32,
            head_dim: head_dim as i32,
            eos_token_id: eos,
            is_fp8: i32::from(is_fp8),
        };
        unsafe {
            kernels.launch(
                "q4_ple_ngram_gather_dev",
                &LaunchConfig::new([toks.len() as u32, 1, 1], [256, 1, 1], &stream),
                &mut args,
            )?;
            kernels.launch(
                "q4_ple_advance_prev",
                &LaunchConfig::new([1, 1, 1], [1, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;

        let mut got = vec![0u16; cpu_out.len()];
        d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got, cpu_out, "device PLE gather mismatch (is_fp8={is_fp8})");

        let mut got_prev = [0i32; 2];
        d_prev.read(0, bytemuck::cast_slice_mut(&mut got_prev))?;
        assert_eq!(got_prev, [eos as i32, 8], "q4_ple_advance_prev mismatch (is_fp8={is_fp8})");
    }
    Ok(())
}

#[test]
fn ink2_sample_rows_f32_multi_row_matches_single_row_position_seeds() -> Result<()> {
    let qwen_def = cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    assert!(cuda::qwen4::can_gpu_row_sample(true, 1, &qwen_def));
    assert!(!cuda::qwen4::can_gpu_row_sample(false, 1, &qwen_def));

    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let rows = 8usize;
    let vocab = 4096usize;
    let h_logits: Vec<f32> = (0..rows * vocab)
        .map(|i| {
            let r = (i / vocab) as f32;
            let c = (i % vocab) as f32;
            ((c * 0.173 + r * 1.91).sin() * 3.5) + ((c * 0.031 - r * 0.77).cos() * 1.8)
        })
        .collect();
    let d_logits = DeviceBuffer::alloc(&ctx, h_logits.len() * 4)?;
    d_logits.write(0, bytemuck::cast_slice(&h_logits))?;
    let d_temps = DeviceBuffer::alloc(&ctx, rows * 16)?;
    let d_seeds = DeviceBuffer::alloc(&ctx, rows * 8)?;
    let d_out_batch = DeviceBuffer::alloc(&ctx, rows * 4)?;
    let d_out_single = DeviceBuffer::alloc(&ctx, 4)?;

    let base_seed = 7_632_647_173_703_958_409u64;
    for params in [
        [0.6f32, 0.95, 0.0, 20.0],
        [0.8f32, 0.90, 0.05, 0.0],
    ] {
        let temps_vec: Vec<[f32; 4]> = vec![params; rows];
        let seeds_vec: Vec<u64> = (0..rows)
            .map(|j| cuda::host::inkling_sample_seed(base_seed, j))
            .collect();
        d_temps.write(0, bytemuck::cast_slice(&temps_vec))?;
        d_seeds.write(0, bytemuck::cast_slice(&seeds_vec))?;
        d_out_batch.zero()?;
        let mut ba = cuda::params::Ink2VocabRedArgs {
            logits: d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: d_out_batch.ptr(),
            temp_ptr: d_temps.ptr(),
            rng_ptr: d_seeds.ptr(),
            rows: rows as i32,
            vocab_size: vocab as i32,
            unpadded_vocab: vocab as i32,
            num_parts: 0,
        };
        unsafe {
            kernels.launch("ink2_sample_rows_f32", &LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], &stream), &mut ba)?;
        }
        stream.synchronize()?;
        let mut batch_ids = vec![0i32; rows];
        d_out_batch.read(0, bytemuck::cast_slice_mut(&mut batch_ids))?;

        for j in 0..rows {
            d_temps.write(0, bytemuck::cast_slice(&[params]))?;
            d_seeds.write(0, bytemuck::cast_slice(&[cuda::host::inkling_sample_seed(base_seed, j)]))?;
            d_out_single.zero()?;
            let mut sa = cuda::params::Ink2VocabRedArgs {
                logits: d_logits.ptr() + (j * vocab * 4) as u64,
                draft_logits: 0,
                anchor_tok: 0,
                part_vals: 0,
                part_idxs: 0,
                out_tok: d_out_single.ptr(),
                temp_ptr: d_temps.ptr(),
                rng_ptr: d_seeds.ptr(),
                rows: 1,
                vocab_size: vocab as i32,
                unpadded_vocab: vocab as i32,
                num_parts: 0,
            };
            unsafe {
                kernels.launch("ink2_sample_rows_f32", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut sa)?;
            }
            stream.synchronize()?;
            let mut single_id = [0i32; 1];
            d_out_single.read(0, bytemuck::cast_slice_mut(&mut single_id))?;
            assert_eq!(batch_ids[j], single_id[0], "row {j} mismatch for params {params:?}");
        }
    }
    Ok(())
}

fn hc_put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn hc_ggml_type_id(c: quant::Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

fn hc_make_gguf(path: &std::path::Path, tensors: &[(&str, &[u64], u32, Vec<u8>)]) {
    const ALIGN: u64 = 32;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for (_, _, _, data) in tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    hc_put_str(&mut buf, "general.alignment");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(ALIGN as u32).to_le_bytes());
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        hc_put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims.iter() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf).unwrap();
}

#[test]
fn qwen4_fused_hc_up_mix_q6k_and_m16_match_unfused_reference() -> Result<()> {
    let req_syms = [
        "q4_hc_down_q8_m16",
        "q4_hc_up_mix_q8_m16",
        "q4_hc_up_mix_q6k_m1",
        "q4_hc_up_mix_q6k_m2",
        "q4_hc_up_mix_q6k_m3",
        "q4_hc_up_mix_q6k_m4",
        "q4_hc_up_mix_q6k_m8",
        "q4_hc_up_mix_q6k_m16",
    ];
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf) = tbl
            .iter()
            .find(|&&(n, _)| n == "qwen4_ops")
            .expect("qwen4_ops in table");
        let names = kernel_names_from_elf(elf)?;
        for s in req_syms {
            assert!(
                names.iter().any(|k| k == s),
                "qwen4_ops ({arch}) missing symbol {s}"
            );
        }
    }

    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    let hc = 4usize;
    let e = 256usize;
    let lr = 256usize;
    let down_rows = lr + hc; // 260
    let down_cols = hc * e; // 1024
    let up_rows = hc * e; // 1024
    let up_cols = lr; // 256
    let max_m = 16usize;

    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("hc_mix.gguf");
    let qsc_path = tmp.path().join("hc_mix.qsc");
    hc_make_gguf(
        &gguf_path,
        &[
            (
                "w_down.weight",
                &[down_cols as u64, down_rows as u64],
                hc_ggml_type_id(quant::Canonical::Q8),
                common::finite_quant_blocks(quant::Canonical::Q8, down_rows * (down_cols / 32), 41),
            ),
            (
                "w_up_q6k.weight",
                &[up_cols as u64, up_rows as u64],
                hc_ggml_type_id(quant::Canonical::Q6K),
                common::finite_quant_blocks(quant::Canonical::Q6K, up_rows * (up_cols / 256), 73),
            ),
            (
                "w_up_q8.weight",
                &[up_cols as u64, up_rows as u64],
                hc_ggml_type_id(quant::Canonical::Q8),
                common::finite_quant_blocks(quant::Canonical::Q8, up_rows * (up_cols / 32), 97),
            ),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;
    let w_down = cuda::qsc_cuda::QscLinear::upload_full(&ctx, &sc, "w_down.weight", Some(1.0 / 32.0), false)?;
    let w_up_q6k = cuda::qsc_cuda::QscLinear::upload_full(&ctx, &sc, "w_up_q6k.weight", Some(1.0 / 256.0), false)?;
    let w_up_q8 = cuda::qsc_cuda::QscLinear::upload_full(&ctx, &sc, "w_up_q8.weight", Some(1.0 / 16.0), false)?;

    let res_host: Vec<f32> = (0..max_m * hc * e)
        .map(|i| ((i as f32) * 0.037).sin() * 1.15 + ((i as f32) * 0.011).cos() * 0.45)
        .collect();
    let norm_host: Vec<f32> = (0..hc * e)
        .map(|i| 0.75 + 0.5 * ((i as f32) * 0.019).cos().abs())
        .collect();
    let d_res = DeviceBuffer::alloc(&ctx, res_host.len() * 4)?;
    d_res.write(0, bytemuck::cast_slice(&res_host))?;
    let d_norm = DeviceBuffer::alloc(&ctx, norm_host.len() * 4)?;
    d_norm.write(0, bytemuck::cast_slice(&norm_host))?;

    let d_xn_f32 = DeviceBuffer::alloc(&ctx, max_m * hc * e * 4)?;
    let d_xn_bf16 = DeviceBuffer::alloc(&ctx, max_m * hc * e * 2)?;
    let d_xn_q8 = DeviceBuffer::alloc(&ctx, max_m * hc * e)?;
    let d_xn_ds = DeviceBuffer::alloc(&ctx, max_m * ((hc * e) / 16) * 8)?;

    let d_lo_ref = DeviceBuffer::alloc(&ctx, max_m * down_rows * 4)?;
    let d_lo_fus = DeviceBuffer::alloc(&ctx, max_m * down_rows * 4)?;
    let d_inj_ref = DeviceBuffer::alloc(&ctx, max_m * hc * 4)?;
    let d_inj_fus = DeviceBuffer::alloc(&ctx, max_m * hc * 4)?;
    let d_lo_bf16 = DeviceBuffer::alloc(&ctx, max_m * lr * 2)?;
    let d_lo_q8 = DeviceBuffer::alloc(&ctx, max_m * lr)?;
    let d_lo_ds = DeviceBuffer::alloc(&ctx, max_m * (lr / 16) * 8)?;
    let d_gate = DeviceBuffer::alloc(&ctx, max_m * hc * e * 4)?;

    let d_out_f32_ref = DeviceBuffer::alloc(&ctx, max_m * e * 4)?;
    let d_out_bf16_ref = DeviceBuffer::alloc(&ctx, max_m * e * 2)?;
    let d_out_q8_ref = DeviceBuffer::alloc(&ctx, max_m * e)?;
    let d_out_ds_ref = DeviceBuffer::alloc(&ctx, max_m * (e / 16) * 8)?;

    let d_out_f32_fus = DeviceBuffer::alloc(&ctx, max_m * e * 4)?;
    let d_out_bf16_fus = DeviceBuffer::alloc(&ctx, max_m * e * 2)?;
    let d_out_q8_fus = DeviceBuffer::alloc(&ctx, max_m * e)?;
    let d_out_ds_fus = DeviceBuffer::alloc(&ctx, max_m * (e / 16) * 8)?;

    let inv_hc = 1.0f32 / hc as f32;
    for (is_q6k, w_up) in [(true, &w_up_q6k), (false, &w_up_q8)] {
        let mut m1_row0_f32: Option<Vec<f32>> = None;
        for &m in &[1usize, 2, 3, 4, 8, 12, 16] {
            let mut hn = Q4HcArgs {
                res_hc: d_res.ptr(),
                norm_w: d_norm.ptr(),
                out_f32: d_xn_f32.ptr(),
                out_bf16: d_xn_bf16.ptr(),
                out_q8: d_xn_q8.ptr(),
                out_ds: d_xn_ds.ptr(),
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                flags: 0,
                eps: 1e-6,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "q4_hc_norm_q8_v4",
                    &LaunchConfig::new([hc as u32, m as u32, 1], [(e / 4) as u32, 1, 1], &stream),
                    &mut hn,
                )?;
            }

            // Reference unfused pipeline
            w_down.launch_prequant(
                &kernels,
                &stream,
                d_xn_bf16.ptr(),
                d_xn_q8.ptr(),
                d_xn_ds.ptr(),
                d_lo_ref.ptr(),
                m,
                1,
                0.0,
                0,
            )?;
            let mut hlo = Q4HcArgs {
                sub_in: d_lo_ref.ptr(),
                inject_w: d_inj_ref.ptr(),
                out_bf16: d_lo_bf16.ptr(),
                out_q8: d_lo_q8.ptr(),
                out_ds: d_lo_ds.ptr(),
                m: m as i32,
                hc: hc as i32,
                low_rank: lr as i32,
                stride: down_rows as i32,
                flags: 1,
                inv_hc,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "q4_hc_lo_silu_q8",
                    &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream),
                    &mut hlo,
                )?;
            }
            w_up.launch_prequant(
                &kernels,
                &stream,
                d_lo_bf16.ptr(),
                d_lo_q8.ptr(),
                d_lo_ds.ptr(),
                d_gate.ptr(),
                m,
                1,
                0.0,
                0,
            )?;
            let mut hgm = Q4HcArgs {
                res_hc: d_xn_f32.ptr(),
                sub_in: d_gate.ptr(),
                out_f32: d_out_f32_ref.ptr(),
                out_bf16: d_out_bf16_ref.ptr(),
                out_q8: d_out_q8_ref.ptr(),
                out_ds: d_out_ds_ref.ptr(),
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                flags: 0,
                inv_hc,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "q4_hc_gate_mix_q8_v4",
                    &LaunchConfig::new([1, m as u32, 1], [(e / 4) as u32, 1, 1], &stream),
                    &mut hgm,
                )?;
            }

            // Fused pipeline (including null out_f32 check on m == 12)
            let dn_k = match m {
                1 => "q4_hc_down_q8_m1",
                2 => "q4_hc_down_q8_m2",
                3 => "q4_hc_down_q8_m3",
                4 => "q4_hc_down_q8_m4",
                5..=8 => "q4_hc_down_q8_m8",
                _ => "q4_hc_down_q8_m16",
            };
            let up_k = match (is_q6k, m) {
                (true, 1) => "q4_hc_up_mix_q6k_m1",
                (true, 2) => "q4_hc_up_mix_q6k_m2",
                (true, 3) => "q4_hc_up_mix_q6k_m3",
                (true, 4) => "q4_hc_up_mix_q6k_m4",
                (true, 5..=8) => "q4_hc_up_mix_q6k_m8",
                (true, _) => "q4_hc_up_mix_q6k_m16",
                (false, 1) => "q4_hc_up_mix_q8_m1",
                (false, 2) => "q4_hc_up_mix_q8_m2",
                (false, 3) => "q4_hc_up_mix_q8_m3",
                (false, 4) => "q4_hc_up_mix_q8_m4",
                (false, 5..=8) => "q4_hc_up_mix_q8_m8",
                (false, _) => "q4_hc_up_mix_q8_m16",
            };
            let mut hd = Q4HcArgs {
                tokens: w_down.codes.ptr(),
                embed_w: w_down.params.as_ref().unwrap().ptr(),
                norm_w: w_down.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                inject_w: d_inj_fus.ptr(),
                out_f32: d_lo_fus.ptr(),
                out_q8: d_xn_q8.ptr(),
                out_ds: d_xn_ds.ptr(),
                m: m as i32,
                n_embd: (hc * e) as i32,
                hc: hc as i32,
                low_rank: lr as i32,
                stride: down_rows as i32,
                flags: 1,
                inv_hc,
                ..Default::default()
            };
            d_out_f32_fus.zero()?;
            d_out_bf16_fus.zero()?;
            d_out_q8_fus.zero()?;
            let mut hu = Q4HcArgs {
                tokens: w_up.codes.ptr(),
                embed_w: w_up.params.as_ref().unwrap().ptr(),
                res_hc: d_xn_f32.ptr(),
                sub_in: d_lo_fus.ptr(),
                norm_w: w_up.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                out_f32: if m == 12 { 0 } else { d_out_f32_fus.ptr() },
                out_bf16: d_out_bf16_fus.ptr(),
                out_q8: d_out_q8_fus.ptr(),
                out_ds: d_out_ds_fus.ptr(),
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                low_rank: lr as i32,
                stride: down_rows as i32,
                inv_hc,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    dn_k,
                    &LaunchConfig::new([down_rows as u32, 1, 1], [256, 1, 1], &stream),
                    &mut hd,
                )?;
                kernels.launch(
                    up_k,
                    &LaunchConfig::new([(e / 32) as u32, 1, 1], [256, 1, 1], &stream),
                    &mut hu,
                )?;
            }
            stream.synchronize()?;

            let mut inj_r = vec![0.0f32; m * hc];
            let mut inj_f = vec![0.0f32; m * hc];
            d_inj_ref.read(0, bytemuck::cast_slice_mut(&mut inj_r))?;
            d_inj_fus.read(0, bytemuck::cast_slice_mut(&mut inj_f))?;
            for i in 0..m * hc {
                assert!(
                    (inj_r[i] - inj_f[i]).abs() < 5e-5,
                    "inject_w mismatch is_q6k={is_q6k} m={m} idx={i}: {} vs {}",
                    inj_r[i],
                    inj_f[i]
                );
            }

            if m != 12 {
                let mut f_r = vec![0.0f32; m * e];
                let mut f_f = vec![0.0f32; m * e];
                d_out_f32_ref.read(0, bytemuck::cast_slice_mut(&mut f_r))?;
                d_out_f32_fus.read(0, bytemuck::cast_slice_mut(&mut f_f))?;
                let tol = if is_q6k { 2e-4 } else { 3e-3 };
                for i in 0..m * e {
                    assert!(
                        (f_r[i] - f_f[i]).abs() < tol,
                        "out_f32 mismatch is_q6k={is_q6k} m={m} idx={i}: {} vs {}",
                        f_r[i],
                        f_f[i]
                    );
                }
                if m == 1 {
                    m1_row0_f32 = Some(f_f[..e].to_vec());
                } else if let Some(ref r0) = m1_row0_f32 {
                    assert_eq!(&f_f[..e], r0.as_slice(), "M=1 vs M={m} row-0 drift (is_q6k={is_q6k})");
                }
            }

            let mut bf_r = vec![0u16; m * e];
            let mut bf_f = vec![0u16; m * e];
            d_out_bf16_ref.read(0, bytemuck::cast_slice_mut(&mut bf_r))?;
            d_out_bf16_fus.read(0, bytemuck::cast_slice_mut(&mut bf_f))?;
            for i in 0..m * e {
                let vr = bf16::from_bits(bf_r[i]).to_f32();
                let vf = bf16::from_bits(bf_f[i]).to_f32();
                assert!(
                    (vr - vf).abs() <= 0.02,
                    "out_bf16 mismatch is_q6k={is_q6k} m={m} idx={i}: {vr} vs {vf}"
                );
            }

            let mut q8_r = vec![0i8; m * e];
            let mut q8_f = vec![0i8; m * e];
            d_out_q8_ref.read(0, bytemuck::cast_slice_mut(&mut q8_r))?;
            d_out_q8_fus.read(0, bytemuck::cast_slice_mut(&mut q8_f))?;
            let q8_tol = if is_q6k { 1 } else { 3 };
            for i in 0..m * e {
                assert!(
                    (q8_r[i] as i32 - q8_f[i] as i32).abs() <= q8_tol,
                    "out_q8 mismatch is_q6k={is_q6k} m={m} idx={i}: {} vs {}",
                    q8_r[i],
                    q8_f[i]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn dflash_device_round_args_and_graphed_propose_match_ungraphed() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let h = 256usize;
    let bs = 4usize;
    let n_toks = 8usize;
    let emb_bf16: Vec<u16> = (0..n_toks * h)
        .map(|i| bf16::from_f32((((i * 37 + 11) % 257) as f32 - 128.0) * 0.03).to_bits())
        .collect();
    let mask_f32: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.05).cos() * 0.7).collect();
    let d_emb = DeviceBuffer::alloc(&ctx, emb_bf16.len() * 2)?;
    d_emb.write(0, bytemuck::cast_slice(&emb_bf16))?;
    let d_mask = DeviceBuffer::alloc(&ctx, h * 4)?;
    d_mask.write(0, bytemuck::cast_slice(&mask_f32))?;
    let d_h_ref = DeviceBuffer::alloc(&ctx, bs * h * 4)?;
    let d_h_grp = DeviceBuffer::alloc(&ctx, bs * h * 4)?;
    let d_ra = DeviceBuffer::alloc(&ctx, 16)?;

    let nh = 2usize;
    let nkv = 1usize;
    let hd = 128usize;
    let q_init: Vec<f32> = (0..bs * nh * hd).map(|i| ((i as f32) * 0.07).sin()).collect();
    let k_init: Vec<f32> = (0..bs * nkv * hd).map(|i| ((i as f32) * 0.09).cos()).collect();
    let v_init: Vec<f32> = (0..bs * nkv * hd).map(|i| ((i as f32) * 0.03).sin() * 0.5).collect();
    let nw: Vec<f32> = (0..hd).map(|i| 0.8 + 0.2 * ((i as f32) * 0.1).cos().abs()).collect();
    let d_q_ref = DeviceBuffer::alloc(&ctx, q_init.len() * 4)?;
    let d_q_grp = DeviceBuffer::alloc(&ctx, q_init.len() * 4)?;
    let d_k = DeviceBuffer::alloc(&ctx, k_init.len() * 4)?;
    let d_v = DeviceBuffer::alloc(&ctx, v_init.len() * 4)?;
    let d_nw = DeviceBuffer::alloc(&ctx, hd * 4)?;
    let d_kvn_ref = DeviceBuffer::alloc(&ctx, 2 * bs * nkv * hd * 2)?;
    let d_kvn_grp = DeviceBuffer::alloc(&ctx, 2 * bs * nkv * hd * 2)?;
    d_k.write(0, bytemuck::cast_slice(&k_init))?;
    d_v.write(0, bytemuck::cast_slice(&v_init))?;
    d_nw.write(0, bytemuck::cast_slice(&nw))?;

    let ra_ptr = d_ra.ptr();
    let launch_indirect = |s: &Stream| -> Result<()> {
        let mut init = cuda::params::AsrOpArgs {
            b0: d_emb.ptr(),
            b1: d_mask.ptr(),
            b2: d_h_grp.ptr(),
            b3: ra_ptr,
            a0: h as u32,
            a1: 1u32 | 2u32,
            ..Default::default()
        };
        let mut qp = cuda::params::AsrOpArgs {
            b0: d_q_grp.ptr(),
            b1: d_k.ptr(),
            b2: d_v.ptr(),
            b3: d_nw.ptr(),
            b4: d_nw.ptr(),
            b5: d_kvn_grp.ptr(),
            b6: d_kvn_grp.ptr() + (bs * nkv * hd * 2) as u64,
            a0: (nh as u32) | ((nkv as u32) << 16),
            a1: (hd as u32) | (64u32 << 16),
            a2: 0,
            a4: ra_ptr as u32,
            a5: (ra_ptr >> 32) as u32,
            f0: 1e-6,
            f1: 10000.0,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_init_block_f32",
                &LaunchConfig::new([(h as u32).div_ceil(256), bs as u32, 1], [256, 1, 1], s),
                &mut init,
            )?;
            kernels.launch(
                "df_attn_qk_prep_f16",
                &LaunchConfig::new([(nh + nkv) as u32, bs as u32, 1], [128, 1, 1], s),
                &mut qp,
            )?;
        }
        Ok(())
    };

    // Warm & capture CUDA Graph
    d_ra.write(0, bytemuck::cast_slice(&[1u32, 4u32]))?;
    d_q_grp.write(0, bytemuck::cast_slice(&q_init))?;
    launch_indirect(&stream)?;
    stream.synchronize()?;
    let cap = cuda::runtime::Graph::begin_capture_relaxed(&stream)?;
    launch_indirect(&stream)?;
    let graph = cap.end()?;
    let ge = graph.instantiate(0)?;

    for &(tok, pos0) in &[(3u32, 17u32), (5u32, 29u32)] {
        d_q_ref.write(0, bytemuck::cast_slice(&q_init))?;
        d_q_grp.write(0, bytemuck::cast_slice(&q_init))?;
        d_k.write(0, bytemuck::cast_slice(&k_init))?;
        d_ra.write_async(0, bytemuck::cast_slice(&[tok, pos0]), &stream)?;
        ge.launch(&stream)?;

        d_k.write_async(0, bytemuck::cast_slice(&k_init), &stream)?;
        let mut init_ref = cuda::params::AsrOpArgs {
            b0: d_emb.ptr() + (tok as usize * h * 2) as u64,
            b1: d_mask.ptr(),
            b2: d_h_ref.ptr(),
            a0: h as u32,
            a1: 1u32,
            ..Default::default()
        };
        let mut qp_ref = cuda::params::AsrOpArgs {
            b0: d_q_ref.ptr(),
            b1: d_k.ptr(),
            b2: d_v.ptr(),
            b3: d_nw.ptr(),
            b4: d_nw.ptr(),
            b5: d_kvn_ref.ptr(),
            b6: d_kvn_ref.ptr() + (bs * nkv * hd * 2) as u64,
            a0: (nh as u32) | ((nkv as u32) << 16),
            a1: (hd as u32) | (64u32 << 16),
            a2: pos0,
            f0: 1e-6,
            f1: 10000.0,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_init_block_f32",
                &LaunchConfig::new([(h as u32).div_ceil(256), bs as u32, 1], [256, 1, 1], &stream),
                &mut init_ref,
            )?;
            kernels.launch(
                "df_attn_qk_prep_f16",
                &LaunchConfig::new([(nh + nkv) as u32, bs as u32, 1], [128, 1, 1], &stream),
                &mut qp_ref,
            )?;
        }
        stream.synchronize()?;

        let mut h_r = vec![0.0f32; bs * h];
        let mut h_g = vec![0.0f32; bs * h];
        d_h_ref.read(0, bytemuck::cast_slice_mut(&mut h_r))?;
        d_h_grp.read(0, bytemuck::cast_slice_mut(&mut h_g))?;
        assert_eq!(h_r, h_g, "df_init_block_f32 indirect graph mismatch for tok={tok}");

        let mut q_r = vec![0.0f32; q_init.len()];
        let mut q_g = vec![0.0f32; q_init.len()];
        d_q_ref.read(0, bytemuck::cast_slice_mut(&mut q_r))?;
        d_q_grp.read(0, bytemuck::cast_slice_mut(&mut q_g))?;
        assert_eq!(q_r, q_g, "df_attn_qk_prep_f16 indirect graph mismatch for pos0={pos0}");
    }
    Ok(())
}




#[test]
fn batch_slots_policy_accepts_and_rejects() {
    use cuda::qwen4_slots::batch_slots_policy;
    assert_eq!(batch_slots_policy(8, 1, 1, false, false, false, 128).unwrap(), 8);
    assert_eq!(batch_slots_policy(8, 2, 1, false, false, false, 128).unwrap(), 8);
    assert_eq!(batch_slots_policy(8, 4, 1, false, false, false, 128).unwrap(), 8);
    assert_eq!(batch_slots_policy(1, 1, 1, false, true, true, 64).unwrap(), 1, "slots=1 never needs the batched arena");
    for (args, needle) in [
        ((8usize, 3usize, 1usize, false, false, false, 128usize), "--tp"),
        ((8, 1, 2, false, false, false, 128), "--pp"),
        ((8, 1, 1, true, false, false, 128), "--moe-stream"),
        ((8, 1, 1, false, true, false, 128), "--host-kv"),
        ((8, 1, 1, false, false, true, 128), "--ple"),
        ((8, 1, 1, false, false, false, 64), "d_state"),
        ((65, 1, 1, false, false, false, 128), "--slots 65"),
    ] {
        let e = batch_slots_policy(args.0, args.1, args.2, args.3, args.4, args.5, args.6).unwrap_err().to_string();
        assert!(e.contains(needle), "wanted {needle} in: {e}");
    }
}

#[test]
fn batched_arena_bytes_matches_kernel_strides() {
    use cuda::qwen4_slots::batched_arena_bytes;
    // Real-checkpoint shapes: 10 QSA layers, 2 KV heads, hd 256, 30 GDN layers, 32 v-heads,
    // d_state 128, conv_dim 8192, hc_dim 8192, idx_hd 128, ple_hist 9.
    let b = batched_arena_bytes(10, 2, 256, 30, 32, 128, 8192, 8192, 128, 9, 1024, 4, false, true);
    assert_eq!(b.kv, 4 * 10 * 1024 * 2 * 2 * 128 * 4u64);
    assert_eq!(b.gdn_state, 4 * 30 * 32 * 128 * 128 * 2u64);
    assert_eq!(b.idx_pool, 4 * 10 * 256 * 64 * 4u64);
    assert_eq!(b.idx_raw, (4 * 10 * cuda::qwen4_slots::IDX_RAW_RING * 64 * 4) as u64);
    let q8 = batched_arena_bytes(10, 2, 256, 30, 32, 128, 8192, 8192, 128, 9, 1000, 1, true, false);
    assert_eq!(q8.kv, 10 * 1024 * 2 * 2 * 68 * 4u64, "ctx rounds up to a multiple of 32; Q8_0 rows are 68 u32");
    assert_eq!(b.total, b.kv + b.gdn_state + b.gdn_conv + b.idx_raw + b.idx_pool + b.ple_hist);
}

#[test]
fn scratch_row_caps_cover_slots() {
    assert_eq!(cuda::qwen4::scratch_row_caps(2048, 1), (16, 16));
    assert_eq!(cuda::qwen4::scratch_row_caps(4096, 64), (64, 64));
    assert_eq!(cuda::qwen4::scratch_row_caps(16, 32), (32, 32));
}

/// `q4_qsc_ple_conv_add_tree`: read-only tree-aware PLE conv1d + residual injection. For a chain
/// tree its `res_hc` rows equal the sequential `q4_qsc_ple_conv_add`; for a branched tree every
/// root-to-leaf path equals the sequential rows of that path, and `conv_state` is never written.
#[test]
fn q4_qsc_ple_conv_add_tree_matches_sequential_along_paths() -> Result<()> {
    if !init().is_ok() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping q4_qsc_ple_conv_add_tree test: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let (n, hc) = (64usize, 4usize);
    let ch = n * hc;
    let rows = 16usize;
    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut next = move || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 40) as f32 / 2.0f32.powi(24)) - 2.0
    };
    let normed: Vec<f32> = (0..rows * ch).map(|_| next()).collect();
    let gated: Vec<f32> = (0..rows * ch).map(|_| next()).collect();
    let cw: Vec<f32> = (0..ch * 4).map(|_| next()).collect();
    let cs: Vec<f32> = (0..2 * ch * 9).map(|_| next()).collect();
    let res0: Vec<f32> = vec![0f32; rows * ch]; // zero base so rows compare across different node orders
    let d = |v: &[f32]| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::alloc(&ctx, v.len() * 4)?;
        b.write(0, bytemuck::cast_slice(v))?;
        Ok(b)
    };
    let d_nm = d(&normed)?;
    let d_gt = d(&gated)?;
    let d_cw = d(&cw)?;
    let d_cs = d(&cs)?;
    let d_res_seq = d(&res0)?;
    let d_res_tree = d(&res0)?;
    let d_fr = DeviceBuffer::alloc(&ctx, 256)?;
    let run = |k: &'static str, res: u64, frame: Vec<u32>, m: usize| -> Result<()> {
        d_fr.write(0, bytemuck::cast_slice(&frame))?;
        let mut pa = Q4QscPleArgs {
            row_indices: 0, ple_codes: 0, ple_params: 0, out_bf16: 0, out_q8: 0, out_ds: 0, ple_key: 0, ple_val: 0,
            res_hc: res, norms_cat: 0, conv_w: d_cw.ptr(), conv_state: d_cs.ptr(), gated: d_gt.ptr(), normed: d_nm.ptr(),
            frame: d_fr.ptr(), m: m as i32, n_embd: n as i32, hc: hc as i32, local_heads: 0, head_dim: 0,
            row_offset: 0, fmt_and_flags: 0, _pad: 0, scale: 1.0, eps: 1e-6,
        };
        unsafe {
            kernels.launch(k, &LaunchConfig::new([(ch as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut pa)?;
        }
        stream.synchronize()?;
        Ok(())
    };
    let read = |b: &DeviceBuffer, n: usize| -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        b.read(0, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };
    // Chain tree of 8 nodes: parents i-1, root -1.
    let mut fr = vec![0u32; 64];
    fr[3] = 2; // commit bit only (sequential writes slot 1; tree kernel ignores writes)
    fr[4] = u32::MAX;
    for i in 1..8 {
        fr[4 + i] = (i - 1) as u32;
    }
    run("q4_qsc_ple_conv_add_tree", d_res_tree.ptr(), fr.clone(), 8)?;
    let cs_after = read(&d_cs, 2 * ch * 9)?;
    assert_eq!(cs_after, cs, "tree kernel must never write conv_state");
    run("q4_qsc_ple_conv_add", d_res_seq.ptr(), vec![0u32, 0, 1, 0, 0, 0, 0, 0], 8)?;
    let seq = read(&d_res_seq, 8 * ch)?;
    let tree = read(&d_res_tree, 8 * ch)?;
    let first_diff = seq.iter().zip(&tree).enumerate().find(|(_, (a, b))| a != b).map(|(i, _)| i);
    assert!(first_diff.is_none(), "chain tree rows must be bitwise equal to the sequential conv-add; first diff at {first_diff:?} of {} (row {})", seq.len(), first_diff.map(|i| i / ch).unwrap_or(0));
    // Branched tree: node 1 -> 2 -> 3 (path A), node 1 -> 4 -> 5 (path B), node 0 -> 6 (path C).
    let mut fr2 = vec![0u32; 64];
    fr2[4] = u32::MAX;
    fr2[5] = 0; // node1 <- 0
    fr2[6] = 1; // node2 <- 1
    fr2[7] = 2; // node3 <- 2
    fr2[8] = 1; // node4 <- 1
    fr2[9] = 4; // node5 <- 4
    fr2[10] = 0; // node6 <- 0
    let d_res_b = d(&res0)?;
    d_cs.write(0, bytemuck::cast_slice(&cs))?; // the chain reference above advanced slot 0 in place
    run("q4_qsc_ple_conv_add_tree", d_res_b.ptr(), fr2, 7)?;
    // Sequential references for each path: rows (0,1,2,3), (0,1,4,5), (0,6) in path order.
    let path_ref = |path: &[usize]| -> Result<Vec<f32>> {
        let mut nm = Vec::new();
        let mut gt = Vec::new();
        for &r in path {
            nm.extend_from_slice(&normed[r * ch..(r + 1) * ch]);
            gt.extend_from_slice(&gated[r * ch..(r + 1) * ch]);
        }
        let d_nm_p = d(&nm)?;
        let d_gt_p = d(&gt)?;
        let d_cs_p = d(&cs)?;
        let d_res_p = d(&res0[..path.len() * ch])?;
        d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0, 0, 0, 0, 0]))?;
        let mut pa = Q4QscPleArgs {
            row_indices: 0, ple_codes: 0, ple_params: 0, out_bf16: 0, out_q8: 0, out_ds: 0, ple_key: 0, ple_val: 0,
            res_hc: d_res_p.ptr(), norms_cat: 0, conv_w: d_cw.ptr(), conv_state: d_cs_p.ptr(), gated: d_gt_p.ptr(),
            normed: d_nm_p.ptr(), frame: d_fr.ptr(), m: path.len() as i32, n_embd: n as i32, hc: hc as i32,
            local_heads: 0, head_dim: 0, row_offset: 0, fmt_and_flags: 0, _pad: 0, scale: 1.0, eps: 1e-6,
        };
        unsafe {
            kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(ch as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut pa)?;
        }
        stream.synchronize()?;
        read(&d_res_p, path.len() * ch)
    };
    let branched = read(&d_res_b, 7 * ch)?;
    for (path, nodes) in [(&[0usize, 1, 2, 3][..], &[0usize, 1, 2, 3][..]), (&[0, 1, 4, 5][..], &[0, 1, 4, 5][..]), (&[0, 6][..], &[0, 6][..])] {
        let want = path_ref(path)?;
        for (k, &node) in nodes.iter().enumerate() {
            let got_row = &branched[node * ch..(node + 1) * ch];
            if got_row != &want[k * ch..(k + 1) * ch] {
                panic!("node {node} on path {path:?}: got {:?} want {:?}", &got_row[..4], &want[k * ch..k * ch + 4]);
            }
        }
    }
    Ok(())
}

/// Direct kernel test for segmented (`frame[3] = 16`) `q4_gdn_conv_silu_par`, `q4_gdn_chunk16_tc`,
/// `q4_qsa_prep`, and `q4_qsa_prefill_tc`: verifies bit-exact parity vs unsegmented sequential runs,
/// order invariance, and strict read-only preservation of `conv_state` and `gdn_state`.
#[test]
fn q4_segmented_gdn_and_qsa_kernel_parity() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };
    let suf_lens = [5usize, 19usize, 3usize, 17usize];
    let sub_n: usize = suf_lens.iter().sum();

    // --- 1. GDN segmented conv + chunk16_tc ---
    {
        let (nk, nv, ds) = (2usize, 4usize, 128usize);
        let key_dim = nk * ds;
        let val_dim = nv * ds;
        let conv_dim = 2 * key_dim + val_dim;
        let qkvz_dim = conv_dim + val_dim;

        let conv_state0: Vec<f32> = (0..conv_dim * 3).map(|i| ((i as f32) * 0.013).sin() * 0.3).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|i| ((i as f32) * 0.019).cos() * 0.25).collect();
        let gdn_state0: Vec<f32> = (0..nv * ds * ds).map(|i| ((i as f32) * 0.007).sin() * 0.1).collect();
        let qkvz_all: Vec<f32> = (0..sub_n * qkvz_dim).map(|i| ((i as f32) * 0.023 + 0.5).sin() * 0.4).collect();
        let gb_all: Vec<f32> = (0..sub_n * 2 * nv).map(|i| {
            let is_b = (i % (2 * nv)) >= nv;
            if is_b { 0.1 + 0.05 * ((i as f32) * 0.11).sin().abs() } else { -0.2 - 0.1 * ((i as f32) * 0.07).cos().abs() }
        }).collect();

        let d_cw = DeviceBuffer::alloc(&ctx, conv_w.len() * 4)?;
        d_cw.write(0, bytemuck::cast_slice(&conv_w))?;
        let d_cs = DeviceBuffer::alloc(&ctx, conv_state0.len() * 4)?;
        let d_gs = DeviceBuffer::alloc(&ctx, gdn_state0.len() * 4)?;
        let d_qkvz = DeviceBuffer::alloc(&ctx, sub_n * qkvz_dim * 4)?;
        let d_silu = DeviceBuffer::alloc(&ctx, sub_n * conv_dim * 4)?;
        let d_gb = DeviceBuffer::alloc(&ctx, sub_n * 2 * nv * 4)?;
        let d_out = DeviceBuffer::alloc(&ctx, sub_n * val_dim * 4)?;
        let d_fr = DeviceBuffer::alloc(&ctx, (4 + sub_n + 2 * suf_lens.len()) * 4)?;

        // Sequential reference per segment
        let mut seq_outs: Vec<Vec<f32>> = Vec::new();
        let mut off = 0usize;
        for &slen in &suf_lens {
            d_cs.write(0, bytemuck::cast_slice(&conv_state0))?;
            d_gs.write(0, bytemuck::cast_slice(&gdn_state0))?;
            d_qkvz.write(0, bytemuck::cast_slice(&qkvz_all[off * qkvz_dim..(off + slen) * qkvz_dim]))?;
            d_gb.write(0, bytemuck::cast_slice(&gb_all[off * 2 * nv..(off + slen) * 2 * nv]))?;
            d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;
            let mut ga = Q4GdnArgs {
                qkvz: d_qkvz.ptr(), conv_w: d_cw.ptr(), conv_state: d_cs.ptr(),
                qkv_silu: d_silu.ptr(), gb: d_gb.ptr(), gdn_state: d_gs.ptr(),
                delta_out: d_out.ptr(), frame: d_fr.ptr(),
                m: slen as i32, gdn_idx: 0, n_gdn: 1,
                n_k_heads: nk as i32, n_v_heads: nv as i32, d_state: ds as i32,
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), (slen as u32).div_ceil(16), 1], [256, 1, 1], &stream), &mut ga)?;
                kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
            }
            stream.synchronize()?;
            let mut got = vec![0.0f32; slen * val_dim];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
            seq_outs.push(got);
            off += slen;
        }

        // Segmented forward & reversed
        for rev in [false, true] {
            d_cs.write(0, bytemuck::cast_slice(&conv_state0))?;
            d_gs.write(0, bytemuck::cast_slice(&gdn_state0))?;
            let order: Vec<usize> = if rev { (0..suf_lens.len()).rev().collect() } else { (0..suf_lens.len()).collect() };
            let mut qkvz_p = Vec::with_capacity(sub_n * qkvz_dim);
            let mut gb_p = Vec::with_capacity(sub_n * 2 * nv);
            let stab = 4 + sub_n;
            let mut frame = vec![0u32; stab + 2 * suf_lens.len()];
            frame[0] = 0; frame[1] = 0; frame[2] = stab as u32; frame[3] = 16;
            let mut cur = 0usize;
            let mut max_s = 0usize;
            let mut starts = vec![0usize; suf_lens.len()];
            for (s, &idx) in order.iter().enumerate() {
                let src_off: usize = suf_lens[..idx].iter().sum();
                let slen = suf_lens[idx];
                qkvz_p.extend_from_slice(&qkvz_all[src_off * qkvz_dim..(src_off + slen) * qkvz_dim]);
                gb_p.extend_from_slice(&gb_all[src_off * 2 * nv..(src_off + slen) * 2 * nv]);
                frame[stab + 2 * s] = cur as u32;
                frame[stab + 2 * s + 1] = slen as u32;
                starts[idx] = cur;
                max_s = max_s.max(slen);
                cur += slen;
            }
            d_qkvz.write(0, bytemuck::cast_slice(&qkvz_p))?;
            d_gb.write(0, bytemuck::cast_slice(&gb_p))?;
            d_fr.write(0, bytemuck::cast_slice(&frame))?;
            let mut ga = Q4GdnArgs {
                qkvz: d_qkvz.ptr(), conv_w: d_cw.ptr(), conv_state: d_cs.ptr(),
                qkv_silu: d_silu.ptr(), gb: d_gb.ptr(), gdn_state: d_gs.ptr(),
                delta_out: d_out.ptr(), frame: d_fr.ptr(),
                m: sub_n as i32, gdn_idx: 0, n_gdn: 1,
                n_k_heads: nk as i32, n_v_heads: nv as i32, d_state: ds as i32,
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), (max_s as u32).div_ceil(16), suf_lens.len() as u32], [256, 1, 1], &stream), &mut ga)?;
                kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, suf_lens.len() as u32], [128, 1, 1], &stream), &mut ga)?;
            }
            stream.synchronize()?;
            let mut got_all = vec![0.0f32; sub_n * val_dim];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got_all))?;
            for (idx, &slen) in suf_lens.iter().enumerate() {
                assert_eq!(
                    &got_all[starts[idx] * val_dim..(starts[idx] + slen) * val_dim],
                    seq_outs[idx].as_slice(),
                    "GDN segmented mismatch (rev={rev}, seg={idx})"
                );
            }
            // Verify conv_state and gdn_state stayed strictly read-only!
            let mut cs_after = vec![0.0f32; conv_state0.len()];
            let mut gs_after = vec![0.0f32; gdn_state0.len()];
            d_cs.read(0, bytemuck::cast_slice_mut(&mut cs_after))?;
            d_gs.read(0, bytemuck::cast_slice_mut(&mut gs_after))?;
            assert_eq!(cs_after, conv_state0, "conv_state mutated in segmented mode");
            assert_eq!(gs_after, gdn_state0, "gdn_state mutated in segmented mode");
        }
    }

    // --- 2. QSA segmented prep + prefill_tc ---
    {
        let (nh, nkv, hd, ctx_cap, pos0) = (4usize, 2usize, 256usize, 128usize, 24usize);
        let qg_pre: Vec<f32> = (0..pos0 * nh * 512).map(|i| ((i as f32) * 0.017).sin() * 0.4).collect();
        let k_pre: Vec<f32> = (0..pos0 * nkv * hd).map(|i| ((i as f32) * 0.019).cos() * 0.4).collect();
        let v_pre: Vec<f32> = (0..pos0 * nkv * hd).map(|i| ((i as f32) * 0.023).sin() * 0.3).collect();
        let qg_suf: Vec<f32> = (0..sub_n * nh * 512).map(|i| ((i as f32) * 0.029 + 1.0).sin() * 0.4).collect();
        let k_suf: Vec<f32> = (0..sub_n * nkv * hd).map(|i| ((i as f32) * 0.031 + 2.0).cos() * 0.4).collect();
        let v_suf: Vec<f32> = (0..sub_n * nkv * hd).map(|i| ((i as f32) * 0.037 + 3.0).sin() * 0.3).collect();
        let norms: Vec<f32> = (0..2 * hd).map(|i| 0.8 + 0.001 * (i as f32)).collect();

        let d_norms = DeviceBuffer::alloc(&ctx, norms.len() * 4)?;
        d_norms.write(0, bytemuck::cast_slice(&norms))?;
        let d_kv = DeviceBuffer::alloc(&ctx, ctx_cap * 2 * nkv * 128 * 4)?;
        let d_qg = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * 512 * 4)?;
        let d_k = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nkv * hd * 4)?;
        let d_v = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nkv * hd * 4)?;
        let d_qo = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd * 4)?;
        let d_go = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd * 4)?;
        let d_obf = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * hd)?;
        let d_ods = DeviceBuffer::alloc(&ctx, pos0.max(sub_n) * nh * 16 * 8)?;
        let d_fr = DeviceBuffer::alloc(&ctx, (4 + sub_n + 2 * suf_lens.len()) * 4)?;

        let prime_kv = || -> Result<()> {
            d_kv.zero()?;
            d_qg.write(0, bytemuck::cast_slice(&qg_pre))?;
            d_k.write(0, bytemuck::cast_slice(&k_pre))?;
            d_v.write(0, bytemuck::cast_slice(&v_pre))?;
            d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;
            let mut qa = Q4QsaArgs {
                q_gate: d_qg.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(), qk_norms: d_norms.ptr(),
                q_out: d_qo.ptr(), gate_out: d_go.ptr(), kv_cache: d_kv.ptr(),
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(), frame: d_fr.ptr(),
                m: pos0 as i32, layer: 0, ctx: ctx_cap as i32, n_head: nh as i32, n_kv: nkv as i32,
                hd: hd as i32, n_rot: 64, top_blk: i32::MAX, split_k_and_flags: 1,
                eps: 1e-6, rope_base: 1000000.0, kq_scale: (hd as f32).sqrt().recip(),
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, pos0 as u32, 1], [256, 1, 1], &stream), &mut qa)?;
            }
            stream.synchronize()
        };

        let mut seq_outs: Vec<Vec<u16>> = Vec::new();
        let mut off = 0usize;
        for &slen in &suf_lens {
            prime_kv()?;
            d_qg.write(0, bytemuck::cast_slice(&qg_suf[off * nh * 512..(off + slen) * nh * 512]))?;
            d_k.write(0, bytemuck::cast_slice(&k_suf[off * nkv * hd..(off + slen) * nkv * hd]))?;
            d_v.write(0, bytemuck::cast_slice(&v_suf[off * nkv * hd..(off + slen) * nkv * hd]))?;
            d_fr.write(0, bytemuck::cast_slice(&[pos0 as u32, 0, 1, 0]))?;
            let mut qa = Q4QsaArgs {
                q_gate: d_qg.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(), qk_norms: d_norms.ptr(),
                q_out: d_qo.ptr(), gate_out: d_go.ptr(), kv_cache: d_kv.ptr(),
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(), frame: d_fr.ptr(),
                m: slen as i32, layer: 0, ctx: ctx_cap as i32, n_head: nh as i32, n_kv: nkv as i32,
                hd: hd as i32, n_rot: 64, top_blk: i32::MAX, split_k_and_flags: 1,
                eps: 1e-6, rope_base: 1000000.0, kq_scale: (hd as f32).sqrt().recip(),
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, slen as u32, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(slen as u32).div_ceil(32), nh as u32, 1], [128, 1, 1], &stream), &mut qa)?;
            }
            stream.synchronize()?;
            let mut got = vec![0u16; slen * nh * hd];
            d_obf.read(0, bytemuck::cast_slice_mut(&mut got))?;
            seq_outs.push(got);
            off += slen;
        }

        for rev in [false, true] {
            prime_kv()?;
            let order: Vec<usize> = if rev { (0..suf_lens.len()).rev().collect() } else { (0..suf_lens.len()).collect() };
            let mut qg_p = Vec::with_capacity(sub_n * nh * 512);
            let mut k_p = Vec::with_capacity(sub_n * nkv * hd);
            let mut v_p = Vec::with_capacity(sub_n * nkv * hd);
            let stab = 4 + sub_n;
            let mut frame = vec![0u32; stab + 2 * suf_lens.len()];
            frame[0] = pos0 as u32; frame[1] = 0; frame[2] = stab as u32; frame[3] = 16;
            let mut cur = 0usize;
            let mut max_s = 0usize;
            let mut starts = vec![0usize; suf_lens.len()];
            for (s, &idx) in order.iter().enumerate() {
                let src_off: usize = suf_lens[..idx].iter().sum();
                let slen = suf_lens[idx];
                qg_p.extend_from_slice(&qg_suf[src_off * nh * 512..(src_off + slen) * nh * 512]);
                k_p.extend_from_slice(&k_suf[src_off * nkv * hd..(src_off + slen) * nkv * hd]);
                v_p.extend_from_slice(&v_suf[src_off * nkv * hd..(src_off + slen) * nkv * hd]);
                for lt in 0..slen { frame[4 + cur + lt] = (pos0 + lt) as u32; }
                frame[stab + 2 * s] = cur as u32;
                frame[stab + 2 * s + 1] = slen as u32;
                starts[idx] = cur;
                max_s = max_s.max(slen);
                cur += slen;
            }
            d_qg.write(0, bytemuck::cast_slice(&qg_p))?;
            d_k.write(0, bytemuck::cast_slice(&k_p))?;
            d_v.write(0, bytemuck::cast_slice(&v_p))?;
            d_fr.write(0, bytemuck::cast_slice(&frame))?;
            let mut qa = Q4QsaArgs {
                q_gate: d_qg.ptr(), k_in: d_k.ptr(), v_in: d_v.ptr(), qk_norms: d_norms.ptr(),
                q_out: d_qo.ptr(), gate_out: d_go.ptr(), kv_cache: d_kv.ptr(),
                out_bf16: d_obf.ptr(), out_q8: d_oq8.ptr(), out_ds: d_ods.ptr(), frame: d_fr.ptr(),
                m: sub_n as i32, layer: 0, ctx: ctx_cap as i32, n_head: nh as i32, n_kv: nkv as i32,
                hd: hd as i32, n_rot: 64, top_blk: i32::MAX, split_k_and_flags: 1,
                eps: 1e-6, rope_base: 1000000.0, kq_scale: (hd as f32).sqrt().recip(),
                ..Default::default()
            };
            unsafe {
                kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, sub_n as u32, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(max_s as u32).div_ceil(32), nh as u32, suf_lens.len() as u32], [128, 1, 1], &stream), &mut qa)?;
            }
            stream.synchronize()?;
            let mut got_all = vec![0u16; sub_n * nh * hd];
            d_obf.read(0, bytemuck::cast_slice_mut(&mut got_all))?;
            for (idx, &slen) in suf_lens.iter().enumerate() {
                assert_eq!(
                    &got_all[starts[idx] * nh * hd..(starts[idx] + slen) * nh * hd],
                    seq_outs[idx].as_slice(),
                    "QSA segmented mismatch (rev={rev}, seg={idx})"
                );
            }
        }
    }
    Ok(())
}

/// Real-checkpoint 5-invariant test + Q=8 speedup benchmark for `Qwen35Cuda::eval_logits_batch`.
/// Run with: `Q35_TEST_GGUF=~/models/qwen3x-gb10/ggml-org-Qwen3.5-4B/Qwen3.5-4B-Q8_0.gguf cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels qwen35_real_eval_logits_batch_invariants -- --ignored --nocapture`
#[test]
#[ignore]
fn qwen35_real_eval_logits_batch_invariants() -> Result<()> {
    let path = std::env::var("Q35_TEST_GGUF").expect("set Q35_TEST_GGUF");
    init()?;
    let dev = Device::get(0)?;
    let g = gguf::Gguf::open(std::path::Path::new(&path))?;
    let sc = sidecar::Sidecar::open(&std::path::Path::new(&path).with_extension("qsc"))?;
    let mut runner = cuda::qwen35::Qwen35Cuda::open_on_device(dev, &g, &sc, 8192, 512, false)?;

    let prefix: Vec<u32> = (100u32..360u32).collect();
    let sufs: Vec<Vec<u32>> = (0..8)
        .map(|q| (0..18 + (q % 5) * 4).map(|i| 500 + (q as u32) * 37 + (i as u32)).collect())
        .collect();
    let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();

    let _ = runner.prime_prefix(&prefix)?;
    let t_seq = std::time::Instant::now();
    let mut seq_logits = Vec::with_capacity(sufs.len());
    for s in &suf_refs {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        let (l, _) = runner.eval_local_logits(&full)?;
        seq_logits.push(l);
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;

    let _ = runner.prime_prefix(&prefix)?;
    let t_bat = std::time::Instant::now();
    let (bat_logits, cached) = runner.eval_logits_batch(&prefix, &suf_refs)?;
    let bat_ms = t_bat.elapsed().as_secs_f64() * 1000.0;

    let rev_refs: Vec<&[u32]> = suf_refs.iter().copied().rev().collect();
    let (rev_logits, _) = runner.eval_logits_batch(&prefix, &rev_refs)?;

    let mut max_seq_diff = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut max_rev_diff = 0.0f32;
    let mut argmax_match = 0usize;
    for i in 0..sufs.len() {
        let ri = sufs.len() - 1 - i;
        let d_seq = bat_logits[i].iter().zip(&seq_logits[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in bat_logits[i].iter().zip(&seq_logits[i]) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt()));
        let d_rev = bat_logits[i].iter().zip(&rev_logits[ri]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
        let am_s = seq_logits[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let am_b = bat_logits[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if am_s == am_b {
            argmax_match += 1;
        }
    }
    eprintln!(
        "Qwen35 Q=8 eval_logits_batch: seq={seq_ms:.1} ms | batch={bat_ms:.1} ms ({:.2}x) | cached={cached} | min_cos={min_cos:.6} | max|bat-seq|={max_seq_diff:.4} | max|bat-rev|={max_rev_diff:.6} | argmax={argmax_match}/{}",
        seq_ms / bat_ms,
        sufs.len()
    );
    assert!(max_rev_diff < 1e-4, "order invariance failed: {max_rev_diff}");
    assert!(min_cos > 0.999, "sequential cosine parity failed: {min_cos}");
    assert!(max_seq_diff < 0.5, "sequential max diff too large: {max_seq_diff}");
    assert!(argmax_match >= sufs.len() - 1, "argmax mismatch: {argmax_match}/{}", sufs.len());

    // Edge cases
    assert!(runner.eval_logits_batch(&prefix, &[])?.0.is_empty());
    assert!(runner.eval_logits_batch(&prefix, &[&[]]).is_err());
    assert!(runner.eval_logits_batch(&prefix, &[&vec![1u32; 9000]]).is_err());
    let (q1, _) = runner.eval_logits_batch(&prefix, &[suf_refs[0]])?;
    let d_q1 = q1[0].iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_q1 < 1e-4, "Q=1 mismatch: {d_q1}");

    // Post-batch prefix immutability
    let mut full0 = prefix.clone();
    full0.extend_from_slice(suf_refs[0]);
    let (after_logits, after_hit) = runner.eval_local_logits(&full0)?;
    assert_eq!(after_hit, prefix.len(), "prefix should remain cached after batch");
    let d_after = after_logits.iter().zip(&seq_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_after < 1e-4, "post-batch eval_local_logits mismatch: {d_after}");

    Ok(())
}
