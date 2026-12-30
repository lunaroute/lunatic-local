#![cfg(feature = "cuda")]

use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cuda::rdma::{
    discover_roce_rails, IbvLib, RdmaAllocKind, RdmaHostBuffer, RdmaRail, RdmaRailInfo, RdmaWc,
    RdmaWriteOp,
};
use cuda::runtime::{
    copy_dtoh_raw_async, copy_htod_raw_async, has_cuda_gpu, Context, Device, Stream,
};

fn require_cuda_and_rdma(test_name: &str) -> Option<(Arc<IbvLib>, Vec<RdmaRailInfo>)> {
    if !has_cuda_gpu() {
        eprintln!("[skip] {test_name}: no CUDA GPU available");
        return None;
    }
    let lib = match IbvLib::load() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[skip] {test_name}: libibverbs unavailable ({e})");
            return None;
        }
    };
    let rails = match discover_roce_rails(None) {
        Ok(r) if !r.is_empty() => r,
        Ok(_) => {
            eprintln!("[skip] {test_name}: no active RoCEv2 rails");
            return None;
        }
        Err(e) => {
            eprintln!("[skip] {test_name}: RoCEv2 rail discovery unavailable ({e})");
            return None;
        }
    };
    Some((lib, rails))
}

#[test]
fn rdma_discover_filters_inactive_ports() -> anyhow::Result<()> {
    let Some((_lib, rails)) = require_cuda_and_rdma("rdma_discover_filters_inactive_ports") else {
        return Ok(());
    };

    for r in &rails {
        assert!(r.port_num >= 1, "invalid port_num for {}", r.dev_name);
        assert_ne!(r.gid, [0u8; 16], "GID must be non-zero for {}", r.dev_name);
        assert!(
            r.ipv4.is_some(),
            "expected IPv4-mapped RoCEv2 GID for {}",
            r.dev_name
        );
        assert!(!r.netdev.is_empty(), "netdev must be populated for {}", r.dev_name);
        assert!(r.active_mtu >= 256, "active_mtu must be valid for {}", r.dev_name);
        let state = std::fs::read_to_string(format!(
            "/sys/class/infiniband/{}/ports/{}/state",
            r.dev_name, r.port_num
        ))?;
        assert!(
            state.contains("ACTIVE"),
            "discovered port {}:{} is not ACTIVE: {state}",
            r.dev_name,
            r.port_num
        );
        eprintln!(
            "[test] rail {}: port={} gid_idx={} ipv4={:?} netdev={} mtu={}",
            r.dev_name, r.port_num, r.gid_index, r.ipv4, r.netdev, r.active_mtu
        );
    }

    // Assert DGX Spark dual-rail specifics only when those rails are present.
    let has_spark_rails = rails.iter().any(|r| r.dev_name == "rocep1s0f1")
        && rails.iter().any(|r| r.dev_name == "roceP2p1s0f1");
    if has_spark_rails {
        assert_eq!(
            rails.len(),
            2,
            "expected exactly 2 active RoCEv2 rails on DGX Spark, got: {rails:?}"
        );
        assert!(
            !rails.iter().any(|r| r.dev_name.ends_with("f0")),
            "inactive *f0 ports must be filtered out: {rails:?}"
        );
        assert_eq!(rails[0].dev_name, "rocep1s0f1");
        assert_eq!(rails[1].dev_name, "roceP2p1s0f1");

        let rails_101 = discover_roce_rails(Some(Ipv4Addr::new(192, 168, 101, 11)))?;
        assert_eq!(rails_101[0].dev_name, "roceP2p1s0f1");
        assert_eq!(rails_101[1].dev_name, "rocep1s0f1");

        let rails_100 = discover_roce_rails(Some(Ipv4Addr::new(192, 168, 100, 11)))?;
        assert_eq!(rails_100[0].dev_name, "rocep1s0f1");
        assert_eq!(rails_100[1].dev_name, "roceP2p1s0f1");
    } else if rails.len() >= 2 {
        if let (Some(ip0), Some(ip1)) = (rails[0].ipv4, rails[1].ipv4) {
            if ip0.octets()[..3] != ip1.octets()[..3] {
                let reordered = discover_roce_rails(Some(ip1))?;
                assert_eq!(reordered[0].dev_name, rails[1].dev_name);
            }
        }
    }
    Ok(())
}

#[test]
fn rdma_discovers_dual_rails_and_loopback_writes_gpu_uma() -> anyhow::Result<()> {
    let Some((lib, rails)) =
        require_cuda_and_rdma("rdma_discovers_dual_rails_and_loopback_writes_gpu_uma")
    else {
        return Ok(());
    };
    assert!(
        rails.iter().all(|r| r.gid != [0u8; 16]),
        "each rail must resolve a non-zero RoCEv2 GID"
    );

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let rail = RdmaRail::open(&lib, &rails[0])?;

    let tx = RdmaHostBuffer::alloc_zeroed(&ctx, 64 * 1024)?;
    let rx = RdmaHostBuffer::alloc_zeroed(&ctx, 64 * 1024)?;
    eprintln!("[test] RdmaHostBuffer alloc_kind = {:?}", tx.alloc_kind());
    let tx_mr = rail.reg_mr(&tx)?;
    let rx_mr = rail.reg_mr(&rx)?;

    // Self-connect two QPs on rail 0 to test real NIC DMA out of & into GPU-visible UMA
    let qp_a = rail.create_qp(64, 256)?;
    let qp_b = rail.create_qp(64, 256)?;
    rail.connect_qp(&qp_a, &qp_b.local_info())?;
    rail.connect_qp(&qp_b, &qp_a.local_info())?;

    // 1) Signaled RDMA WRITE: CUDA HtoD -> tx.dev_ptr() -> RDMA WRITE -> rx -> CUDA DtoH
    let pat: Vec<u32> = (0..1024u32).map(|i| 0xA500_0000 ^ i).collect();
    let bytes = bytemuck::cast_slice::<u32, u8>(&pat);
    unsafe {
        copy_htod_raw_async(tx.dev_ptr(), bytes.as_ptr(), bytes.len(), &stream)?;
    }
    stream.synchronize()?;

    rail.post_rdma_write_signaled(
        &qp_a,
        tx.host_ptr() as u64,
        tx_mr.lkey(),
        bytes.len() as u32,
        rx.host_ptr() as u64,
        rx_mr.rkey(),
        1,
        false,
    )?;
    let wc = rail.wait_cq_one(&qp_a, Duration::from_secs(2))?;
    assert_eq!(wc.wr_id, 1);
    assert!(wc.is_ok(), "unexpected WC status: {wc:?}");

    let mut out = vec![0u32; 1024];
    unsafe {
        copy_dtoh_raw_async(
            bytemuck::cast_slice_mut(&mut out).as_mut_ptr(),
            rx.dev_ptr(),
            bytes.len(),
            &stream,
        )?;
    }
    stream.synchronize()?;
    assert_eq!(out, pat);

    // 2) Linked 2-WR post_write_with_flag (inline payload <= 256B + 8B inline flag) + non-blocking poll_cq
    let small_off: usize = 8192;
    let flag_off: usize = 16384;
    let small_pat: Vec<u32> = (0..32u32).map(|i| 0x5A00_0000 ^ (i * 17)).collect(); // 128 B (inline)
    let small_bytes = bytemuck::cast_slice::<u32, u8>(&small_pat);
    unsafe {
        copy_htod_raw_async(
            tx.dev_ptr() + small_off as u64,
            small_bytes.as_ptr(),
            small_bytes.len(),
            &stream,
        )?;
    }
    stream.synchronize()?;

    let seq: u64 = 42;
    rail.post_write_with_flag(
        &qp_a,
        tx.host_ptr() as u64 + small_off as u64,
        tx_mr.lkey(),
        small_bytes.len() as u32,
        rx.host_ptr() as u64 + small_off as u64,
        rx_mr.rkey(),
        seq,
        rx.host_ptr() as u64 + flag_off as u64,
        rx_mr.rkey(),
        2,
        true,
    )?;

    let mut wcs = [RdmaWc::default(); 4];
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut got = 0usize;
    while Instant::now() < deadline {
        got = rail.poll_cq(&qp_a, &mut wcs)?;
        if got > 0 {
            break;
        }
        std::hint::spin_loop();
    }
    assert_eq!(got, 1, "expected 1 signaled WC from post_write_with_flag");
    assert_eq!(wcs[0].wr_id, 2);
    assert!(wcs[0].is_ok(), "unexpected WC status: {:?}", wcs[0]);

    let mut small_out = vec![0u32; 32];
    let mut flag_out = 0u64;
    unsafe {
        copy_dtoh_raw_async(
            bytemuck::cast_slice_mut(&mut small_out).as_mut_ptr(),
            rx.dev_ptr() + small_off as u64,
            small_bytes.len(),
            &stream,
        )?;
        copy_dtoh_raw_async(
            &mut flag_out as *mut u64 as *mut u8,
            rx.dev_ptr() + flag_off as u64,
            8,
            &stream,
        )?;
    }
    stream.synchronize()?;
    assert_eq!(small_out, small_pat);
    assert_eq!(flag_out, seq);

    // 3) Linked post_write_chain (non-inline 4096 B + inline 8 B flag)
    let big_off: usize = 24576;
    let big_flag_off: usize = 32768;
    let big_pat: Vec<u32> = (0..1024u32).map(|i| 0xDEAD_0000 ^ i).collect();
    let big_bytes = bytemuck::cast_slice::<u32, u8>(&big_pat);
    let big_seq: u64 = 99;
    unsafe {
        copy_htod_raw_async(
            tx.dev_ptr() + big_off as u64,
            big_bytes.as_ptr(),
            big_bytes.len(),
            &stream,
        )?;
    }
    stream.synchronize()?;

    rail.post_write_chain(
        &qp_a,
        &[
            RdmaWriteOp {
                local_addr: tx.host_ptr() as u64 + big_off as u64,
                lkey: tx_mr.lkey(),
                len: big_bytes.len() as u32,
                remote_addr: rx.host_ptr() as u64 + big_off as u64,
                rkey: rx_mr.rkey(),
                wr_id: 30,
                inline: false,
                signaled: false,
            },
            RdmaWriteOp {
                local_addr: &big_seq as *const u64 as u64,
                lkey: 0,
                len: 8,
                remote_addr: rx.host_ptr() as u64 + big_flag_off as u64,
                rkey: rx_mr.rkey(),
                wr_id: 31,
                inline: true,
                signaled: true,
            },
        ],
    )?;
    let wc3 = rail.wait_cq_one(&qp_a, Duration::from_secs(2))?;
    assert_eq!(wc3.wr_id, 31);
    assert!(wc3.is_ok(), "unexpected WC status: {wc3:?}");

    let mut big_out = vec![0u32; 1024];
    let mut big_flag_out = 0u64;
    unsafe {
        copy_dtoh_raw_async(
            bytemuck::cast_slice_mut(&mut big_out).as_mut_ptr(),
            rx.dev_ptr() + big_off as u64,
            big_bytes.len(),
            &stream,
        )?;
        copy_dtoh_raw_async(
            &mut big_flag_out as *mut u64 as *mut u8,
            rx.dev_ptr() + big_flag_off as u64,
            8,
            &stream,
        )?;
    }
    stream.synchronize()?;
    assert_eq!(big_out, big_pat);
    assert_eq!(big_flag_out, big_seq);

    Ok(())
}

#[test]
fn rdma_loopback_both_rails_and_mmap_fallback() -> anyhow::Result<()> {
    let Some((lib, rails)) =
        require_cuda_and_rdma("rdma_loopback_both_rails_and_mmap_fallback")
    else {
        return Ok(());
    };

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;

    // Explicitly exercise the mmap + mlock + cuMemHostRegister fallback buffer across both rails.
    let tx = RdmaHostBuffer::alloc_zeroed_with_kind(&ctx, 64 * 1024, RdmaAllocKind::MmapRegistered)?;
    let rx = RdmaHostBuffer::alloc_zeroed_with_kind(&ctx, 64 * 1024, RdmaAllocKind::MmapRegistered)?;
    assert_eq!(tx.alloc_kind(), RdmaAllocKind::MmapRegistered);

    for (ri, rinfo) in rails.iter().enumerate() {
        let rail = RdmaRail::open(&lib, rinfo)?;
        let tx_mr = rail.reg_mr(&tx)?;
        let rx_mr = rail.reg_mr(&rx)?;
        let qp_a = rail.create_qp(64, 256)?;
        let qp_b = rail.create_qp(64, 256)?;
        rail.connect_qp(&qp_a, &qp_b.local_info())?;
        rail.connect_qp(&qp_b, &qp_a.local_info())?;

        let pat: Vec<u32> = (0..512u32).map(|i| ((ri as u32 + 1) << 24) ^ i).collect();
        let bytes = bytemuck::cast_slice::<u32, u8>(&pat);
        unsafe {
            copy_htod_raw_async(tx.dev_ptr(), bytes.as_ptr(), bytes.len(), &stream)?;
        }
        stream.synchronize()?;

        rail.post_rdma_write_signaled(
            &qp_a,
            tx.host_ptr() as u64,
            tx_mr.lkey(),
            bytes.len() as u32,
            rx.host_ptr() as u64,
            rx_mr.rkey(),
            100 + ri as u64,
            false,
        )?;
        let wc = rail.wait_cq_one(&qp_a, Duration::from_secs(2))?;
        assert!(wc.is_ok(), "rail {} failed: {wc:?}", rinfo.dev_name);

        let mut out = vec![0u32; 512];
        unsafe {
            copy_dtoh_raw_async(
                bytemuck::cast_slice_mut(&mut out).as_mut_ptr(),
                rx.dev_ptr(),
                bytes.len(),
                &stream,
            )?;
        }
        stream.synchronize()?;
        assert_eq!(out, pat, "mismatch on rail {}", rinfo.dev_name);
    }

    Ok(())
}
