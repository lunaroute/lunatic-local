#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::runtime::{cubin_kernel_names, cubins_for_arch, has_cuda_gpu, Context, Device, DeviceBuffer, Graph, Kernels, Sm, Stream};
use cuda::tp::{pcie_pair_affinity_score, pick_best_pcie_pair, Tp2Comm};
use half::bf16;
use std::collections::HashSet;

#[test]
fn tp2_comm_kernels_are_embedded_for_both_sm86_and_sm120a() -> Result<()> {
    for arch in ["sm_86", "sm_120a"] {
        let (matched, tbl) = cubins_for_arch(arch).expect("arch cubins embedded");
        assert_eq!(matched, arch);
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in ["tp2_begin_step", "tp2_push_sum_bf16", "tp2_vocab_argmax_reduce"] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }
    Ok(())
}

#[test]
fn pcie_topology_picker_pairs_co_quadrant_epyc_3090_cards() {
    // Exact 8x RTX 3090 AMD EPYC 7262 PCIe bus map (`01/02`, `46/47`, `81/82`, `c1/c2`)
    let epyc_8x3090 = vec![
        (0, "0000:01:00.0".to_string()),
        (1, "0000:46:00.0".to_string()),
        (2, "0000:81:00.0".to_string()),
        (3, "0000:c1:00.0".to_string()),
        (4, "0000:02:00.0".to_string()),
    ];
    // Even if ordinal 4 is `02:00.0` while 1..3 are in distant quadrants, picker pairs `01:00.0` (0) + `02:00.0` (4)!
    assert_eq!(pick_best_pcie_pair(&epyc_8x3090), Some([0, 4]));
    assert!(
        pcie_pair_affinity_score("0000:46:00.0", "0000:47:00.0")
            > pcie_pair_affinity_score("0000:02:00.0", "0000:46:00.0")
    );
}

#[test]
fn tp2_graphed_allreduce_and_vocab_argmax_match_cpu_reference() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping tp2 GPU test: no CUDA GPU");
        return Ok(());
    }
    let count = Device::count()?;
    let (dev0, dev1) = if count >= 2 {
        (Device::get(0)?, Device::get(1)?)
    } else {
        // Test concurrent 2-stream execution on GPU 0 via `HostMappedPush` / `PeerBarPush` when only 1 GPU is present!
        (Device::get(0)?, Device::get(0)?)
    };
    let ctx0 = Context::primary(&dev0)?;
    let ctx1 = Context::primary(&dev1)?;
    let k0 = Kernels::load_auto(&ctx0, Sm::from_cc(dev0.compute_capability()?))?;
    let k1 = Kernels::load_auto(&ctx1, Sm::from_cc(dev1.compute_capability()?))?;

    let rows = 4usize;
    let hidden = 256usize;
    let local_vocab = 128usize;
    let comm = Tp2Comm::open_auto(&ctx0, &ctx1, &k0, &k1, rows, hidden, 32)?;

    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    };
    let x0: Vec<f32> = (0..rows * hidden).map(|i| ((i as f32) * 0.11).sin()).collect();
    let x1: Vec<f32> = (0..rows * hidden).map(|i| ((i as f32) * 0.07).cos()).collect();
    let d_in0 = DeviceBuffer::alloc(&ctx0, rows * hidden * 2)?;
    let d_in1 = DeviceBuffer::alloc(&ctx1, rows * hidden * 2)?;
    let d_out0 = DeviceBuffer::alloc(&ctx0, rows * hidden * 2)?;
    let d_out1 = DeviceBuffer::alloc(&ctx1, rows * hidden * 2)?;
    d_in0.write(0, &to_bf16_bytes(&x0))?;
    d_in1.write(0, &to_bf16_bytes(&x1))?;

    let mut l0 = vec![-1.0f32; rows * local_vocab];
    let mut l1 = vec![-1.0f32; rows * local_vocab];
    l0[0 * local_vocab + 17] = 5.5;
    l1[1 * local_vocab + 42] = 7.25; // global id = 128 + 42 = 170
    l0[2 * local_vocab + 9] = 3.0;
    l1[2 * local_vocab + 5] = 3.4;   // within spec_margin=0.5 of draft_tok=9 (3.0)!
    l1[3 * local_vocab + 99] = 9.0;  // global id = 128 + 99 = 227

    let drafts = [0i32, 10i32, 9i32, 5i32];
    let d_log0 = DeviceBuffer::alloc(&ctx0, l0.len() * 4)?;
    let d_log1 = DeviceBuffer::alloc(&ctx1, l1.len() * 4)?;
    d_log0.write(0, bytemuck::cast_slice(&l0))?;
    d_log1.write(0, bytemuck::cast_slice(&l1))?;
    let d_dft0 = DeviceBuffer::alloc(&ctx0, 16)?;
    let d_dft1 = DeviceBuffer::alloc(&ctx1, 16)?;
    d_dft0.write(0, bytemuck::cast_slice(&drafts))?;
    d_dft1.write(0, bytemuck::cast_slice(&drafts))?;
    let d_tok0 = DeviceBuffer::alloc(&ctx0, 16)?;
    let d_tok1 = DeviceBuffer::alloc(&ctx1, 16)?;

    let s0 = Stream::new(&ctx0, 0)?;
    let s1 = Stream::new(&ctx1, 0)?;

    // Capture a CUDA Graph on each rank containing multiple back-to-back AllReduces + Vocab Reduce, and replay 10 times!
    let cap0 = Graph::begin_capture_relaxed(&s0)?;
    comm.endpoints[0].launch_begin_step(&k0, &s0)?;
    for sync_i in 0..5 {
        comm.endpoints[0].launch_allreduce_bf16(&k0, &s0, sync_i, d_in0.ptr(), 0, 0, d_out0.ptr(), 0, 0, 0, rows, hidden, 1e-6)?;
    }
    comm.endpoints[0].launch_vocab_argmax(&k0, &s0, 5, d_log0.ptr(), d_dft0.ptr(), d_tok0.ptr(), rows, local_vocab, 0, 250, 0.5)?;
    let g0 = cap0.end()?.instantiate(0)?;

    let cap1 = Graph::begin_capture_relaxed(&s1)?;
    comm.endpoints[1].launch_begin_step(&k1, &s1)?;
    for sync_i in 0..5 {
        comm.endpoints[1].launch_allreduce_bf16(&k1, &s1, sync_i, d_in1.ptr(), 0, 0, d_out1.ptr(), 0, 0, 0, rows, hidden, 1e-6)?;
    }
    comm.endpoints[1].launch_vocab_argmax(&k1, &s1, 5, d_log1.ptr(), d_dft1.ptr(), d_tok1.ptr(), rows, local_vocab, local_vocab, 250, 0.5)?;
    let g1 = cap1.end()?.instantiate(0)?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            for _ in 0..10 {
                g1.launch(&s1)?;
            }
            s1.synchronize()
        });
        for _ in 0..10 {
            g0.launch(&s0)?;
        }
        s0.synchronize()?;
        h1.join().unwrap()
    })?;

    let mut out0_b = vec![0u8; rows * hidden * 2];
    let mut out1_b = vec![0u8; rows * hidden * 2];
    d_out0.read(0, &mut out0_b)?;
    d_out1.read(0, &mut out1_b)?;
    assert_eq!(out0_b, out1_b, "rank 0 and rank 1 AllReduce outputs must be bit-identical");
    for i in 0..(rows * hidden) {
        let got = bf16::from_bits(u16::from_le_bytes([out0_b[i * 2], out0_b[i * 2 + 1]])).to_f32();
        let want = bf16::from_f32(bf16::from_f32(x0[i]).to_f32() + bf16::from_f32(x1[i]).to_f32()).to_f32();
        assert_eq!(got.to_bits(), want.to_bits(), "elem {i}");
    }

    let mut t0_b = [0u8; 16];
    let mut t1_b = [0u8; 16];
    d_tok0.read(0, &mut t0_b)?;
    d_tok1.read(0, &mut t1_b)?;
    let toks0: &[i32] = bytemuck::cast_slice(&t0_b);
    let toks1: &[i32] = bytemuck::cast_slice(&t1_b);
    assert_eq!(toks0, &[17, 170, 9, 227]);
    assert_eq!(toks0, toks1);

    // Also verify Hardware Copy-Engine DMA FP8 E4M3 prefill AllReduce (`total >= 65,536`, 6 ring wraps)!
    let pf_rows = 64usize;
    let pf_hidden = 2048usize;
    let pf_total = pf_rows * pf_hidden;
    let pf_comm = Tp2Comm::open_auto(&ctx0, &ctx1, &k0, &k1, pf_rows, pf_hidden, 16)?;
    let px0: Vec<f32> = (0..pf_total).map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.05).collect();
    let px1: Vec<f32> = (0..pf_total).map(|i| (((i * 29 + 11) % 37) as f32 - 18.0) * 0.05).collect();
    let d_px0 = DeviceBuffer::alloc(&ctx0, pf_total * 2)?;
    let d_px1 = DeviceBuffer::alloc(&ctx1, pf_total * 2)?;
    d_px0.write(0, &to_bf16_bytes(&px0))?;
    d_px1.write(0, &to_bf16_bytes(&px1))?;
    let d_po0 = DeviceBuffer::alloc(&ctx0, pf_total * 2)?;
    let d_po1 = DeviceBuffer::alloc(&ctx1, pf_total * 2)?;
    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            pf_comm.endpoints[1].launch_begin_step(&k1, &s1)?;
            for si in 0..6 {
                pf_comm.endpoints[1].launch_allreduce_bf16(&k1, &s1, si, d_px1.ptr(), 0, 0, d_po1.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5)?;
            }
            s1.synchronize()
        });
        pf_comm.endpoints[0].launch_begin_step(&k0, &s0)?;
        for si in 0..6 {
            pf_comm.endpoints[0].launch_allreduce_bf16(&k0, &s0, si, d_px0.ptr(), 0, 0, d_po0.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5)?;
        }
        s0.synchronize()?;
        h1.join().unwrap()
    })?;
    let mut po0_b = vec![0u8; pf_total * 2];
    let mut po1_b = vec![0u8; pf_total * 2];
    d_po0.read(0, &mut po0_b)?;
    d_po1.read(0, &mut po1_b)?;
    assert_eq!(
        po0_b, po1_b,
        "rank 0 and rank 1 DMA FP8 prefill AllReduce outputs must be bit-identical"
    );
    let mut dot = 0.0f64;
    let mut n_got = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut max_err = 0.0f32;
    for i in 0..pf_total {
        let g0 = bf16::from_bits(u16::from_le_bytes([po0_b[i * 2], po0_b[i * 2 + 1]])).to_f32();
        let g1 = bf16::from_bits(u16::from_le_bytes([po1_b[i * 2], po1_b[i * 2 + 1]])).to_f32();
        let want = px0[i] + px1[i];
        dot += (g0 as f64) * (want as f64);
        n_got += (g0 as f64) * (g0 as f64);
        n_ref += (want as f64) * (want as f64);
        max_err = max_err.max((g0 - want).abs()).max((g1 - want).abs());
    }
    let cos = dot / (n_got.sqrt() * n_ref.sqrt());
    assert!(cos > 0.999 && max_err < 0.15, "DMA FP8 prefill AR mismatch: cos={cos:.6} max_err={max_err:.5}");
    Ok(())
}

#[test]
fn bulk_mode_picker_preserves_dma_for_pcie_p2p_and_host_mapped() {
    use cuda::tp::{pick_bulk_mode, TpBulkMode, TpTransportMode};
    // HostMapped always uses HostDma unless disabled
    assert_eq!(pick_bulk_mode(TpTransportMode::HostMappedPush, false, false, None, 100.0), TpBulkMode::HostDmaFp8);
    assert_eq!(pick_bulk_mode(TpTransportMode::HostMappedPush, false, true, None, 100.0), TpBulkMode::HostDmaBf16);
    assert_eq!(pick_bulk_mode(TpTransportMode::HostMappedPush, true, false, None, 100.0), TpBulkMode::DirectPush);

    // PeerBarPush picks PeerDma when bulk peer DMA beats SM DirectPush (typical PCIe P2P BAR),
    // and keeps DirectPush when direct push is faster (e.g. NVLink) or DMA disabled.
    assert_eq!(pick_bulk_mode(TpTransportMode::PeerBarPush, false, false, Some(22.0), 45.0), TpBulkMode::PeerDmaFp8);
    assert_eq!(pick_bulk_mode(TpTransportMode::PeerBarPush, false, true, Some(22.0), 45.0), TpBulkMode::PeerDmaBf16);
    assert_eq!(pick_bulk_mode(TpTransportMode::PeerBarPush, false, false, Some(15.0), 12.0), TpBulkMode::DirectPush);
    assert_eq!(pick_bulk_mode(TpTransportMode::PeerBarPush, true, false, Some(10.0), 50.0), TpBulkMode::DirectPush);
}

#[test]
fn bulk_bench_shape_and_ring_sync_idx_respect_dma_min_and_ring_slots() {
    use cuda::tp::{bench_ring_sync_idx, bulk_bench_shape};
    // Ring slot cycling prevents consecutive-iteration slot 0 races
    let seq: Vec<i32> = (0..6).map(bench_ring_sync_idx).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 0, 1]);

    // Bulk bench payload always meets or exceeds `dma_min_elems` when slot capacity allows
    assert_eq!(bulk_bench_shape(2_097_152, 65_536), Some((128, 2048)));
    assert_eq!(bulk_bench_shape(2_097_152, 524_288), Some((256, 2048)));
    assert_eq!(bulk_bench_shape(131_072, 65_536), Some((64, 2048)));
    assert_eq!(bulk_bench_shape(131_072, 262_144), None);
}

#[test]
fn tp2_pair_picker_prefers_nvlink_rank_over_pcie_bus_and_3way_peer_bulk_selector() {
    use cuda::tp::{pick_best_tp2_pair, pick_peer_bulk_mode, TpBulkMode};
    // 4x A6000 where (0,1) share PCIe quadrant (`01`/`02`) with NO NVLink, while (2,3) have NVLink (rank 0)!
    let cards = vec![
        (0usize, "0000:01:00.0".to_string()),
        (1usize, "0000:02:00.0".to_string()),
        (2usize, "0000:41:00.0".to_string()),
        (3usize, "0000:81:00.0".to_string()),
    ];
    // Without P2P ranks -> falls back identically to PCIe affinity (0, 1)
    assert_eq!(pick_best_tp2_pair(&cards, &[]), Some([0, 1]));
    // With NVLink (rank 0) between (2, 3) and PCIe P2P (rank 3) between (0, 1) -> picks NVLink pair [2, 3]!
    assert_eq!(pick_best_tp2_pair(&cards, &[(0, 1, 3), (2, 3, 0)]), Some([2, 3]));
    // Equal P2P ranks break ties by PCIe affinity
    assert_eq!(pick_best_tp2_pair(&cards, &[(0, 1, 1), (2, 3, 1)]), Some([0, 1]));

    // 3-way PeerBarPush bulk selector: DirectPush vs PeerDmaBf16 vs PeerDmaFp8
    // NVLink: DirectPush fastest -> keeps exact BF16 DirectPush
    assert_eq!(pick_peer_bulk_mode(false, false, 14.0, Some(18.0), Some(20.0)), TpBulkMode::DirectPush);
    // NVLink: PeerDmaBf16 faster than DirectPush and within 0.5 us of FP8 -> exact BF16 PeerDmaBf16!
    assert_eq!(pick_peer_bulk_mode(false, false, 24.0, Some(15.2), Some(15.0)), TpBulkMode::PeerDmaBf16);
    // PCIe P2P BAR: PeerDmaFp8 clearly fastest -> PeerDmaFp8
    assert_eq!(pick_peer_bulk_mode(false, false, 80.0, Some(48.0), Some(27.0)), TpBulkMode::PeerDmaFp8);
    // Explicit BF16 DMA flag avoids FP8 even when FP8 is faster
    assert_eq!(pick_peer_bulk_mode(false, true, 80.0, Some(48.0), Some(27.0)), TpBulkMode::PeerDmaBf16);
    // Explicit NO_DMA always picks DirectPush
    assert_eq!(pick_peer_bulk_mode(true, false, 80.0, Some(48.0), Some(27.0)), TpBulkMode::DirectPush);
}

#[test]
fn tp2_peer_dma_bulk_allreduce_matches_cpu_reference() -> Result<()> {
    use cuda::tp::TpBulkMode;
    if !has_cuda_gpu() {
        return Ok(());
    }
    let count = Device::count()?;
    let (dev0, dev1) = if count >= 2 {
        (Device::get(0)?, Device::get(1)?)
    } else {
        (Device::get(0)?, Device::get(0)?)
    };
    let ctx0 = Context::primary(&dev0)?;
    let ctx1 = Context::primary(&dev1)?;
    if count >= 2 && !(ctx0.enable_peer_access(&ctx1)? && ctx1.enable_peer_access(&ctx0)?) {
        eprintln!("skipping PeerDma GPU test: PCIe P2P unavailable between GPU 0 and GPU 1");
        return Ok(());
    }
    let k0 = Kernels::load_auto(&ctx0, Sm::from_cc(dev0.compute_capability()?))?;
    let k1 = Kernels::load_auto(&ctx1, Sm::from_cc(dev1.compute_capability()?))?;
    let s0 = Stream::new(&ctx0, 0)?;
    let s1 = Stream::new(&ctx1, 0)?;

    let pf_rows = 64usize;
    let pf_hidden = 2048usize;
    let pf_total = pf_rows * pf_hidden;
    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect()
    };

    for &(bulk_mode, min_cos, max_err_tol) in &[
        (TpBulkMode::PeerDmaFp8, 0.999f64, 0.15f32),
        (TpBulkMode::PeerDmaBf16, 0.9999f64, 0.02f32),
    ] {
        let mut comm = Tp2Comm::open_peer_for_test(&ctx0, &ctx1, pf_rows, pf_hidden, 16, bulk_mode)?;
        comm.endpoints[0].dma_min_elems = 65_536;
        comm.endpoints[1].dma_min_elems = 65_536;
        let px0: Vec<f32> = (0..pf_total).map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.05).collect();
        let px1: Vec<f32> = (0..pf_total).map(|i| (((i * 31 + 7) % 37) as f32 - 18.0) * 0.05).collect();
        let d_px0 = DeviceBuffer::alloc(&ctx0, pf_total * 2)?;
        let d_px1 = DeviceBuffer::alloc(&ctx1, pf_total * 2)?;
        d_px0.write(0, &to_bf16_bytes(&px0))?;
        d_px1.write(0, &to_bf16_bytes(&px1))?;
        let d_po0 = DeviceBuffer::alloc(&ctx0, pf_total * 2)?;
        let d_po1 = DeviceBuffer::alloc(&ctx1, pf_total * 2)?;
        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                comm.endpoints[1].launch_begin_step(&k1, &s1)?;
                for si in 0..6 {
                    comm.endpoints[1].launch_allreduce_bf16(&k1, &s1, si, d_px1.ptr(), 0, 0, d_po1.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5)?;
                }
                s1.synchronize()
            });
            comm.endpoints[0].launch_begin_step(&k0, &s0)?;
            for si in 0..6 {
                comm.endpoints[0].launch_allreduce_bf16(&k0, &s0, si, d_px0.ptr(), 0, 0, d_po0.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5)?;
            }
            s0.synchronize()?;
            h1.join().unwrap()
        })?;
        let mut po0_b = vec![0u8; pf_total * 2];
        let mut po1_b = vec![0u8; pf_total * 2];
        d_po0.read(0, &mut po0_b)?;
        d_po1.read(0, &mut po1_b)?;
        assert_eq!(
            po0_b, po1_b,
            "rank 0 and rank 1 {bulk_mode:?} prefill AllReduce outputs must be bit-identical"
        );
        let mut dot = 0.0f64;
        let mut n_got = 0.0f64;
        let mut n_ref = 0.0f64;
        let mut max_err = 0.0f32;
        for i in 0..pf_total {
            let g0 = bf16::from_bits(u16::from_le_bytes([po0_b[i * 2], po0_b[i * 2 + 1]])).to_f32();
            let g1 = bf16::from_bits(u16::from_le_bytes([po1_b[i * 2], po1_b[i * 2 + 1]])).to_f32();
            let want = px0[i] + px1[i];
            dot += (g0 as f64) * (want as f64);
            n_got += (g0 as f64) * (g0 as f64);
            n_ref += (want as f64) * (want as f64);
            max_err = max_err.max((g0 - want).abs()).max((g1 - want).abs());
        }
        let cos = dot / (n_got.sqrt() * n_ref.sqrt());
        assert!(
            cos > min_cos && max_err < max_err_tol,
            "{bulk_mode:?} prefill AR mismatch: cos={cos:.6} max_err={max_err:.5}"
        );
    }
    Ok(())
}

#[test]
fn tp2_fp8_allreduce_with_residual_is_bit_identical_across_ranks() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let count = Device::count()?;
    let (dev0, dev1) = if count >= 2 { (Device::get(0)?, Device::get(1)?) } else { (Device::get(0)?, Device::get(0)?) };
    let ctx0 = Context::primary(&dev0)?;
    let ctx1 = Context::primary(&dev1)?;
    let k0 = Kernels::load_auto(&ctx0, Sm::from_cc(dev0.compute_capability()?))?;
    let k1 = Kernels::load_auto(&ctx1, Sm::from_cc(dev1.compute_capability()?))?;
    let s0 = Stream::new(&ctx0, 0)?;
    let s1 = Stream::new(&ctx1, 0)?;

    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect()
    };

    // Cover both non-pipelined (31 * 2304 = 71,424 >= 65,536) and 4-slice pipelined (64 * 2304 = 147,456 >= 131,072).
    let hidden = 2304usize;
    let max_rows = 64usize;
    let comm = Tp2Comm::open_auto(&ctx0, &ctx1, &k0, &k1, max_rows, hidden, 16)?;
    for &rows in &[31usize, 64usize] {
        let total = rows * hidden;
        let x0: Vec<f32> = (0..total).map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.04).collect();
        let x1: Vec<f32> = (0..total).map(|i| (((i * 29 + 11) % 47) as f32 - 23.0) * 0.04).collect();
        let res: Vec<f32> = (0..total).map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03).collect();
        let d_x0 = DeviceBuffer::alloc(&ctx0, total * 2)?;
        let d_x1 = DeviceBuffer::alloc(&ctx1, total * 2)?;
        let d_r0 = DeviceBuffer::alloc(&ctx0, total * 2)?;
        let d_r1 = DeviceBuffer::alloc(&ctx1, total * 2)?;
        let d_o0 = DeviceBuffer::alloc(&ctx0, total * 2)?;
        let d_o1 = DeviceBuffer::alloc(&ctx1, total * 2)?;
        d_x0.write(0, &to_bf16_bytes(&x0))?;
        d_x1.write(0, &to_bf16_bytes(&x1))?;
        d_r0.write(0, &to_bf16_bytes(&res))?;
        d_r1.write(0, &to_bf16_bytes(&res))?;

        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                comm.endpoints[1].launch_begin_step(&k1, &s1)?;
                for si in 0..4 {
                    comm.endpoints[1].launch_allreduce_bf16(&k1, &s1, si, d_x1.ptr(), d_r1.ptr(), 0, d_o1.ptr(), 0, 0, 0, rows, hidden, 1e-6)?;
                }
                s1.synchronize()
            });
            comm.endpoints[0].launch_begin_step(&k0, &s0)?;
            for si in 0..4 {
                comm.endpoints[0].launch_allreduce_bf16(&k0, &s0, si, d_x0.ptr(), d_r0.ptr(), 0, d_o0.ptr(), 0, 0, 0, rows, hidden, 1e-6)?;
            }
            s0.synchronize()?;
            h1.join().unwrap()
        })?;

        let mut o0 = vec![0u8; total * 2];
        let mut o1 = vec![0u8; total * 2];
        d_o0.read(0, &mut o0)?;
        d_o1.read(0, &mut o1)?;
        assert_eq!(o0, o1, "rows={rows} residual AllReduce must be bit-identical across rank 0 and rank 1");
    }
    Ok(())
}

#[test]
fn tp_inkling_draft_sync_roundtrip_and_abort() {
    use cuda::runner::{TpInklingDraftSync, MAX_SPEC_WIDTH};
    use std::sync::Arc;

    let sync = Arc::new(TpInklingDraftSync::new());
    let s1 = Arc::clone(&sync);
    let h = std::thread::spawn(move || {
        let mut buf = [0u32; MAX_SPEC_WIDTH];
        let r1 = s1.wait_round(1, &mut buf).expect("round 1");
        assert_eq!(r1, (2, 12, 4));
        assert_eq!(&buf[..12], &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]);
        let r2 = s1.wait_round(2, &mut buf).expect("round 2");
        assert_eq!(r2, (0, 0, 0));
        assert_eq!(s1.wait_round(3, &mut buf), None);
    });
    sync.publish_round(1, 2, 12, 4, &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]);
    sync.publish_round(2, 0, 0, 0, &[]);
    sync.abort();
    h.join().unwrap();
}

