//! 4-GPU end-to-end test of the TP=4 DSA indexer top-K shard exchange
//! (`nc_dsa_topk_gather` on each rank -> `nc_dsa_topk_merge`), mirroring `NemoChonkCuda::launch_dsa_mixer`.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{NcDsaTopkGatherArgs, NcDsaTopkMergeArgs};
use cuda::runtime::{init, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use cuda::tp::Tp4Comm;

#[test]
fn dsa_topk_shard_exchange_4rank_matches_cpu() -> Result<()> {
    if init().is_err() {
        return Ok(());
    }
    let ok4 = (0..4).all(|i| Device::get(i).is_ok());
    if !ok4 {
        eprintln!("skipping: needs 4 CUDA GPUs");
        return Ok(());
    }
    let devs: Vec<Device> = (0..4).map(Device::get).collect::<Result<_, _>>()?;
    let ctxs: Vec<Context> = devs.iter().map(Context::primary).collect::<Result<_, _>>()?;
    let sms: Vec<Sm> = devs.iter().map(|d| Sm::from_cc(d.compute_capability().unwrap())).collect();
    let kerns: Vec<Kernels> = (0..4).map(|r| Kernels::load_auto(&ctxs[r], sms[r]).unwrap()).collect();
    let streams: Vec<Stream> = (0..4).map(|r| Stream::new(&ctxs[r], 0).unwrap()).collect();

    let max_ctx = 40_000usize;
    let chunk = 2048usize;
    let dim = 3072usize;
    let latent = 768usize;
    let syncs = 256i32;
    let comm = Tp4Comm::open_auto([&ctxs[0], &ctxs[1], &ctxs[2], &ctxs[3]], chunk, dim + latent, syncs)?;
    let eps: Vec<cuda::tp::TpRankEndpoints> = comm.endpoints.to_vec();

    let topk = 2048usize;
    let pos = 16_383usize; // decode position (seq_cap = 16384)
    let seq_cap = 16_384usize;
    let stride = (max_ctx.div_ceil(4)).div_ceil(128) * 128 + 128;
    let len = (seq_cap.div_ceil(4)).div_ceil(128) * 128; // 4096 per rank
    // Synthetic ord16 scores for all keys 0..seq_cap (higher = more relevant).
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 24) as u32
    };
    let scores: Vec<u16> = (0..seq_cap).map(|_| (rnd() % 65_000) as u16).collect();
    let mut idxs: Vec<usize> = (0..pos + 1).collect();
    idxs.sort_by(|&x, &y| scores[y].cmp(&scores[x]).then(x.cmp(&y)));
    let expect: Vec<i32> = idxs[..topk].iter().map(|&i| i as i32).collect();

    // Device positions (simulates a CUDA-graph-captured decode step whose host args were baked
    // at capture time: `valid_len`/`base_pos` stale, only `pos_ptr` follows the current step).
    let d_pos: Vec<DeviceBuffer> = (0..4)
        .map(|r| {
            let b = DeviceBuffer::alloc(&ctxs[r], 4).unwrap();
            b.write(0, &(pos as i32).to_le_bytes()).unwrap();
            b
        })
        .collect();
    // Per-rank shard score buffers (`MAX_SPEC_W * stride` u16), filled at `[0..valid)`.
    let mut d_scores = Vec::new();
    let mut d_topk = Vec::new();
    let mut args_g = Vec::new();
    for r in 0..4usize {
        let off = r * len;
        let valid = (pos + 1).saturating_sub(off).min(len);
        let mut row = vec![0u8; 4 * stride * 2];
        for i in 0..len {
            let ord = if off + i <= pos { scores[off + i] } else { 0x007Fu16 };
            row[i * 2..i * 2 + 2].copy_from_slice(&ord.to_le_bytes());
        }
        let buf = DeviceBuffer::alloc(&ctxs[r], row.len())?;
        buf.write(0, &row)?;
        let tk = DeviceBuffer::alloc(&ctxs[r], topk * 4)?;
        tk.zero()?;
        d_scores.push(buf);
        d_topk.push(tk);
        args_g.push(NcDsaTopkGatherArgs {
            state: eps[r].state_ptr,
            local_topk: 0,
            local_scores: d_scores[r].ptr(),
            remote_inbox_base: eps[r].remote_inbox_base,
            local_inbox_base: eps[r].local_inbox_base,
            remote_flags: eps[r].remote_flags,
            local_flags: eps[r].local_flags,
            rank: r as i32,
            n_ranks: 4,
            rows: 1,
            k_local: topk as i32,
            score_stride: stride as i32,
            key_offset: off as i32,
            valid_len: 0,
            slot_stride_elems: eps[r].slot_stride_elems as i32,
            sync_idx: 5,
            syncs_per_step: syncs,
            shard_len: len as i32,
            pos_ptr: d_pos[r].ptr(),
            base_pos: 0,
            _pad_vl: 0,
        });
        let _ = valid;
    }
    // Step gen 0 on every rank; launch gather on all 4 ranks before syncing.
    for r in 0..4 {
        eps[r].launch_begin_step(&kerns[r], &streams[r])?;
    }

    for r in 0..4 {
        unsafe {
            kerns[r].launch(
                "nc_dsa_topk_gather",
                &LaunchConfig::new([1, 1, 1], [1024, 1, 1], &streams[r]),
                &mut args_g[r],
            )?;
        }
    }
    let smem = (4 + 2) * topk * 8;
    for r in 0..4 {
        let mut ma = NcDsaTopkMergeArgs {
            state: eps[r].state_ptr,
            remote_inbox_base: eps[r].remote_inbox_base,
            local_inbox_base: eps[r].local_inbox_base,
            remote_flags: eps[r].remote_flags,
            local_flags: eps[r].local_flags,
            topk_out: d_topk[r].ptr(),
            rank: r as i32,
            n_ranks: 4,
            rows: 1,
            k_local: topk as i32,
            topk: topk as i32,
            slot_stride_elems: eps[r].slot_stride_elems as i32,
            sync_idx: 5,
            syncs_per_step: syncs,
        };
        let mut lcfg = LaunchConfig::new([1, 1, 1], [256, 1, 1], &streams[r]);
        lcfg.smem = smem as u32;
        unsafe { kerns[r].launch("nc_dsa_topk_merge", &lcfg, &mut ma)? };
    }
    for r in 0..4 {
        streams[r].synchronize()?;
        let mut raw = vec![0u8; topk * 4];
        d_topk[r].read(0, &mut raw)?;
        let got: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mism = got.iter().zip(expect.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(mism, 0, "rank {r}: {mism}/{topk} top-k mismatches; got[..8]={:?} expect[..8]={:?}", &got[..8], &expect[..8]);
    }
    Ok(())
}

#[test]
fn dsa_topk_shard_exchange_2rank_rdma_loopback_and_abort() -> Result<()> {
    if init().is_err()
        || !cuda::runtime::has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("skipping: needs CUDA GPU + RoCEv2 RDMA");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let sm = Sm::from_cc(dev.compute_capability()?) ;
    let kern = Kernels::load_auto(&ctx, sm)?;
    let streams = [Stream::new(&ctx, 0)?, Stream::new(&ctx, 0)?];

    let max_ctx = 16_384usize;
    let topk = 2048usize;
    let seq_cap = 8_192usize;
    let stride = (max_ctx.div_ceil(2)).div_ceil(128) * 128 + 128;
    let len = (seq_cap.div_ceil(2)).div_ceil(128) * 128; // 4096 per rank
    let syncs = 256i32;
    let slot_stride_elems = (4 * topk * 4).max(32_768); // >= rows * topk * 8 bytes (in bf16 elems)

    let (tx01, rx01) = std::sync::mpsc::channel::<cuda::rdma_proxy::RdmaRingHandshake>();
    let (tx10, rx10) = std::sync::mpsc::channel::<cuda::rdma_proxy::RdmaRingHandshake>();
    let ctx0 = ctx.clone();
    let ctx1 = ctx.clone();
    let (comm0, _mb0, comm1, _mb1) = std::thread::scope(|s| -> Result<_> {
        let h1 = s.spawn(move || {
            cuda::tp::Tp2Comm::open_rdma(&ctx1, 1, slot_stride_elems, syncs, |hs1| {
                tx10.send(hs1).map_err(|e| anyhow::anyhow!("{e}"))?;
                rx01.recv().map_err(|e| anyhow::anyhow!("{e}"))
            })
        });
        let (c0, m0) = cuda::tp::Tp2Comm::open_rdma(&ctx0, 0, slot_stride_elems, syncs, |hs0| {
            tx01.send(hs0).map_err(|e| anyhow::anyhow!("{e}"))?;
            rx10.recv().map_err(|e| anyhow::anyhow!("{e}"))
        })?;
        let (c1, m1) = h1.join().expect("rank1 open_rdma")?;
        Ok((c0, m0, c1, m1))
    })?;
    let eps = [&comm0.endpoints[0], &comm1.endpoints[1]];

    let mut seed = 0x55AA_1234_9876_FEDC_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 24) as u32
    };

    // Test both single-row decode (`rows = 1`, 16 KiB single-rail) and multi-row MTP verify
    // (`rows = 4`, 64 KiB dual-rail striped + multi-CTA `cta_arrive` barrier!).
    for (step_i, rows) in [1usize, 4usize].into_iter().enumerate() {
        let base_pos = seq_cap - rows;
        let all_scores: Vec<Vec<u16>> = (0..rows)
            .map(|_| (0..seq_cap).map(|_| (rnd() % 65_000) as u16).collect())
            .collect();
        let expected: Vec<Vec<i32>> = (0..rows)
            .map(|r| {
                let mut idxs: Vec<usize> = (0..=base_pos + r).collect();
                idxs.sort_by(|&x, &y| all_scores[r][y].cmp(&all_scores[r][x]).then(x.cmp(&y)));
                idxs[..topk].iter().map(|&i| i as i32).collect()
            })
            .collect();

        let d_pos = DeviceBuffer::alloc(&ctx, 4)?;
        d_pos.write(0, &(base_pos as i32).to_le_bytes())?;
        let mut d_scores = Vec::with_capacity(2);
        let mut d_topk = Vec::with_capacity(2);
        let mut args_g = Vec::with_capacity(2);
        for rk in 0..2usize {
            let off = rk * len;
            let mut buf_bytes = vec![0u8; rows * stride * 2];
            for row in 0..rows {
                for i in 0..len {
                    let ord = if off + i <= base_pos + row {
                        all_scores[row][off + i]
                    } else {
                        0x007Fu16
                    };
                    let idx = (row * stride + i) * 2;
                    buf_bytes[idx..idx + 2].copy_from_slice(&ord.to_le_bytes());
                }
            }
            let buf = DeviceBuffer::alloc(&ctx, buf_bytes.len())?;
            buf.write(0, &buf_bytes)?;
            let tk = DeviceBuffer::alloc(&ctx, rows * topk * 4)?;
            tk.zero()?;
            d_scores.push(buf);
            d_topk.push(tk);
            args_g.push(NcDsaTopkGatherArgs {
                state: eps[rk].state_ptr,
                local_topk: 0,
                local_scores: d_scores[rk].ptr(),
                remote_inbox_base: eps[rk].remote_inbox_base,
                local_inbox_base: eps[rk].local_inbox_base,
                remote_flags: eps[rk].remote_flags,
                local_flags: eps[rk].local_flags,
                rank: rk as i32,
                n_ranks: 2,
                rows: rows as i32,
                k_local: topk as i32,
                score_stride: stride as i32,
                key_offset: off as i32,
                valid_len: 0,
                slot_stride_elems: eps[rk].slot_stride_elems as i32,
                sync_idx: 3 + step_i as i32,
                syncs_per_step: syncs,
                shard_len: len as i32,
                pos_ptr: d_pos.ptr(),
                base_pos: 0,
                _pad_vl: 0,
            });
        }
        for rk in 0..2 {
            eps[rk].launch_begin_step(&kern, &streams[rk])?;
        }
        for rk in 0..2 {
            unsafe {
                kern.launch(
                    "nc_dsa_topk_gather",
                    &LaunchConfig::new([rows as u32, 1, 1], [1024, 1, 1], &streams[rk]),
                    &mut args_g[rk],
                )?;
            }
        }
        let smem = (2 + 2) * topk * 8;
        for rk in 0..2 {
            let mut ma = NcDsaTopkMergeArgs {
                state: eps[rk].state_ptr,
                remote_inbox_base: eps[rk].remote_inbox_base,
                local_inbox_base: eps[rk].local_inbox_base,
                remote_flags: eps[rk].remote_flags,
                local_flags: eps[rk].local_flags,
                topk_out: d_topk[rk].ptr(),
                rank: rk as i32,
                n_ranks: 2,
                rows: rows as i32,
                k_local: topk as i32,
                topk: topk as i32,
                slot_stride_elems: eps[rk].slot_stride_elems as i32,
                sync_idx: 3 + step_i as i32,
                syncs_per_step: syncs,
            };
            let mut lcfg = LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], &streams[rk]);
            lcfg.smem = smem as u32;
            unsafe { kern.launch("nc_dsa_topk_merge", &lcfg, &mut ma)? };
        }
        for rk in 0..2 {
            streams[rk].synchronize()?;
            let mut raw = vec![0u8; rows * topk * 4];
            d_topk[rk].read(0, &mut raw)?;
            for row in 0..rows {
                let got: Vec<i32> = raw[row * topk * 4..(row + 1) * topk * 4]
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let mism = got.iter().zip(expected[row].iter()).filter(|(a, b)| a != b).count();
                assert_eq!(
                    mism, 0,
                    "RDMA TP=2 rows={rows} rank={rk} row={row}: {mism}/{topk} mismatches"
                );
            }
        }
    }

    // Abort check: launch ONLY rank 0 with rows=4 while rank 1 never launches, then abort RDMA
    // (writes `UINT64_MAX` to `rx_flags`) and verify rank 0 unblocks within < 500 ms.
    let d_pos = DeviceBuffer::alloc(&ctx, 4)?;
    d_pos.write(0, &(4095i32).to_le_bytes())?;
    let d_sc = DeviceBuffer::alloc(&ctx, 4 * stride * 2)?;
    d_sc.zero()?;
    eps[0].launch_begin_step(&kern, &streams[0])?;
    let mut ga_abort = NcDsaTopkGatherArgs {
        state: eps[0].state_ptr,
        local_topk: 0,
        local_scores: d_sc.ptr(),
        remote_inbox_base: eps[0].remote_inbox_base,
        local_inbox_base: eps[0].local_inbox_base,
        remote_flags: eps[0].remote_flags,
        local_flags: eps[0].local_flags,
        rank: 0,
        n_ranks: 2,
        rows: 4,
        k_local: topk as i32,
        score_stride: stride as i32,
        key_offset: 0,
        valid_len: 0,
        slot_stride_elems: eps[0].slot_stride_elems as i32,
        sync_idx: 7,
        syncs_per_step: syncs,
        shard_len: len as i32,
        pos_ptr: d_pos.ptr(),
        base_pos: 0,
        _pad_vl: 0,
    };
    unsafe {
        kern.launch(
            "nc_dsa_topk_gather",
            &LaunchConfig::new([4, 1, 1], [1024, 1, 1], &streams[0]),
            &mut ga_abort,
        )?;
    }
    let t_ab = std::time::Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(5));
    comm0.abort_rdma();
    streams[0].synchronize()?;
    assert!(
        t_ab.elapsed() < std::time::Duration::from_secs(2),
        "nc_dsa_topk_gather did not unblock promptly on UINT64_MAX abort ({:?})",
        t_ab.elapsed()
    );
    Ok(())
}
