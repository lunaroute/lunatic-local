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
