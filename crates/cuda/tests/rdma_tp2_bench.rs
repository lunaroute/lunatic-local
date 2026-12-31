#![cfg(feature = "cuda")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{bail, Context as _, Result};
use cuda::glimmer_q4k::GlimmerTpComm;
use cuda::rdma::{discover_roce_rails, IbvLib, RdmaRailInfo};
use cuda::rdma_proxy::{RdmaMailbox, RdmaRingHandshake};
use cuda::runtime::{
    has_cuda_gpu, Context, Device, DeviceBuffer, Graph, Kernels, Sm, Stream,
};
use cuda::tp::{Tp2Comm, TpBulkMode, TpTransportMode};
use half::bf16;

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

fn open_loopback_pair(
    ctx: &Context,
    slot_stride_elems: usize,
    syncs_per_step: i32,
) -> Result<(Tp2Comm, Arc<RdmaMailbox>, Tp2Comm, Arc<RdmaMailbox>)> {
    let (tx01, rx01) = mpsc::channel::<RdmaRingHandshake>();
    let (tx10, rx10) = mpsc::channel::<RdmaRingHandshake>();

    let ctx0 = ctx.clone();
    let ctx1 = ctx.clone();
    std::thread::scope(|s| {
        let h1 = s.spawn(move || {
            Tp2Comm::open_rdma(&ctx1, 1, slot_stride_elems, syncs_per_step, |hs1| {
                tx10.send(hs1).map_err(|e| anyhow::anyhow!("send hs1: {e}"))?;
                rx01.recv().map_err(|e| anyhow::anyhow!("recv hs0: {e}"))
            })
        });
        let r0 = Tp2Comm::open_rdma(&ctx0, 0, slot_stride_elems, syncs_per_step, |hs0| {
            tx01.send(hs0).map_err(|e| anyhow::anyhow!("send hs0: {e}"))?;
            rx10.recv().map_err(|e| anyhow::anyhow!("recv hs1: {e}"))
        })?;
        let r1 = h1.join().map_err(|_| anyhow::anyhow!("rank1 open_rdma panicked"))??;
        Ok((r0.0, r0.1, r1.0, r1.1))
    })
}

fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SampleCfg {
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: i32,
    rng: u64,
    _pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SampleVerifyCfg {
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: i32,
    rng: u64,
    drafts: [i32; 4],
}

#[test]
fn rdma_proxy_loopback_allreduce_small_and_dual_rail_odd_sizes() -> Result<()> {
    let Some((_lib, rails)) =
        require_cuda_and_rdma("rdma_proxy_loopback_allreduce_small_and_dual_rail_odd_sizes")
    else {
        return Ok(());
    };
    eprintln!(
        "[test] loopback RDMA proxy over {} rail(s): {:?}",
        rails.len(),
        rails.iter().map(|r| &r.dev_name).collect::<Vec<_>>()
    );

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;

    // Capacity for 16 MiB BF16 payload = 8_388_608 elements
    let max_elems = 8 * 1024 * 1024;
    let (comm0, _mb0, comm1, _mb1) = open_loopback_pair(&ctx, max_elems, 64)?;
    assert_eq!(comm0.mode, TpTransportMode::RdmaProxy);
    assert_eq!(comm1.mode, TpTransportMode::RdmaProxy);

    let s0 = Stream::new(&ctx, 0)?;
    let s1 = Stream::new(&ctx, 0)?;

    // 1) AllReduce BF16 across small, threshold, odd dual-rail, and 16 MiB payloads
    let shapes: &[(usize, usize, &str)] = &[
        (1, 8, "16B"),
        (1, 4096, "8192B (M=1, H=4096)"),
        (8, 2048, "32768B (dual-rail threshold)"),
        (5, 3277, "32770B (odd BF16 dual-rail)"),
        (16, 2048, "65536B"),
        (1024, 2048, "4MiB"),
        (4096, 2048, "16MiB"),
    ];

    let d_in0 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_in1 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_out0 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_out1 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;

    let ep0 = &comm0.endpoints[0];
    let ep1 = &comm1.endpoints[1];

    for (idx, &(rows, hidden, label)) in shapes.iter().enumerate() {
        let total = rows * hidden;
        let x0: Vec<f32> = (0..total)
            .map(|i| (((i.wrapping_mul(17).wrapping_add(idx * 3 + 1)) % 251) as f32 - 125.0) * 0.02)
            .collect();
        let x1: Vec<f32> = (0..total)
            .map(|i| (((i.wrapping_mul(31).wrapping_add(idx * 7 + 5)) % 241) as f32 - 120.0) * 0.02)
            .collect();
        d_in0.write(0, &to_bf16_bytes(&x0))?;
        d_in1.write(0, &to_bf16_bytes(&x1))?;
        d_out0.zero()?;
        d_out1.zero()?;

        comm0.wake_rdma();
        comm1.wake_rdma();

        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                ep1.launch_begin_step(&kernels, &s1)?;
                ep1.launch_allreduce_bf16(
                    &kernels,
                    &s1,
                    (idx as i32) & 3,
                    d_in1.ptr(),
                    0,
                    0,
                    d_out1.ptr(),
                    0,
                    0,
                    0,
                    rows,
                    hidden,
                    1e-6,
                )?;
                s1.synchronize()
            });
            ep0.launch_begin_step(&kernels, &s0)?;
            ep0.launch_allreduce_bf16(
                &kernels,
                &s0,
                (idx as i32) & 3,
                d_in0.ptr(),
                0,
                0,
                d_out0.ptr(),
                0,
                0,
                0,
                rows,
                hidden,
                1e-6,
            )?;
            s0.synchronize()?;
            h1.join().unwrap()
        })?;

        let mut out0_b = vec![0u8; total * 2];
        let mut out1_b = vec![0u8; total * 2];
        d_out0.read(0, &mut out0_b)?;
        d_out1.read(0, &mut out1_b)?;
        assert_eq!(out0_b, out1_b, "{label}: rank0 != rank1");

        // Verify every element (including first, middle around split boundary, and trailing odd tail)
        for i in 0..total {
            let got = bf16::from_bits(u16::from_le_bytes([out0_b[i * 2], out0_b[i * 2 + 1]]));
            let want = bf16::from_f32(bf16::from_f32(x0[i]).to_f32() + bf16::from_f32(x1[i]).to_f32());
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label}: elem {i}/{total} mismatch (got={}, want={})",
                got.to_f32(),
                want.to_f32()
            );
        }
        eprintln!("[test] AllReduce {label} ({} B): EXACT PASS", total * 2);
    }

    // 2) CUDA-Graphed multi-sync AllReduce + tp2_vocab_argmax_reduce
    let rows = 4usize;
    let local_vocab = 128usize;
    let mut l0 = vec![-2.0f32; rows * local_vocab];
    let mut l1 = vec![-2.0f32; rows * local_vocab];
    l0[0 * local_vocab + 17] = 5.5;
    l1[1 * local_vocab + 42] = 7.25; // global 170
    l0[2 * local_vocab + 9] = 3.0;
    l1[2 * local_vocab + 5] = 3.4; // within spec_margin=0.5 of draft 9
    l1[3 * local_vocab + 99] = 9.0; // global 227

    let drafts = [0i32, 10i32, 9i32, 5i32];
    let d_log0 = DeviceBuffer::alloc(&ctx, l0.len() * 4)?;
    let d_log1 = DeviceBuffer::alloc(&ctx, l1.len() * 4)?;
    d_log0.write(0, bytemuck::cast_slice(&l0))?;
    d_log1.write(0, bytemuck::cast_slice(&l1))?;
    let d_dft0 = DeviceBuffer::alloc(&ctx, 16)?;
    let d_dft1 = DeviceBuffer::alloc(&ctx, 16)?;
    d_dft0.write(0, bytemuck::cast_slice(&drafts))?;
    d_dft1.write(0, bytemuck::cast_slice(&drafts))?;
    let d_tok0 = DeviceBuffer::alloc(&ctx, 32)?;
    let d_tok1 = DeviceBuffer::alloc(&ctx, 32)?;

    let cap0 = Graph::begin_capture_relaxed(&s0)?;
    ep0.launch_begin_step(&kernels, &s0)?;
    for si in 0..5 {
        ep0.launch_allreduce_bf16(
            &kernels, &s0, si, d_in0.ptr(), 0, 0, d_out0.ptr(), 0, 0, 0, 1, 256, 1e-6,
        )?;
    }
    ep0.launch_vocab_argmax(
        &kernels, &s0, 5, d_log0.ptr(), d_dft0.ptr(), d_tok0.ptr(), rows, local_vocab, 0, 250, 0.5,
    )?;
    let g0 = cap0.end()?.instantiate(0)?;

    let cap1 = Graph::begin_capture_relaxed(&s1)?;
    ep1.launch_begin_step(&kernels, &s1)?;
    for si in 0..5 {
        ep1.launch_allreduce_bf16(
            &kernels, &s1, si, d_in1.ptr(), 0, 0, d_out1.ptr(), 0, 0, 0, 1, 256, 1e-6,
        )?;
    }
    ep1.launch_vocab_argmax(
        &kernels,
        &s1,
        5,
        d_log1.ptr(),
        d_dft1.ptr(),
        d_tok1.ptr(),
        rows,
        local_vocab,
        local_vocab,
        250,
        0.5,
    )?;
    let g1 = cap1.end()?.instantiate(0)?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            for _ in 0..8 {
                g1.launch(&s1)?;
            }
            s1.synchronize()
        });
        for _ in 0..8 {
            g0.launch(&s0)?;
        }
        s0.synchronize()?;
        h1.join().unwrap()
    })?;

    let mut t0_b = [0u8; 16];
    let mut t1_b = [0u8; 16];
    d_tok0.read(0, &mut t0_b)?;
    d_tok1.read(0, &mut t1_b)?;
    assert_eq!(bytemuck::cast_slice::<u8, i32>(&t0_b), &[17, 170, 9, 227]);
    assert_eq!(t0_b, t1_b);
    eprintln!("[test] Graphed AllReduce + tp2_vocab_argmax_reduce: EXACT PASS");

    // 3) tp2_sample_reduce (top_k=1 deterministic argmax via 1024B pkt exchange)
    let d_stage0 = DeviceBuffer::alloc(&ctx, rows * 512 * 4)?;
    let d_stage1 = DeviceBuffer::alloc(&ctx, rows * 512 * 4)?;
    let d_scfg = DeviceBuffer::alloc(&ctx, std::mem::size_of::<SampleCfg>())?;
    let scfg = SampleCfg {
        inv_temp: 1.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 1,
        rng: 0x1234_5678,
        _pad: 0,
    };
    let scfg_bytes = unsafe {
        std::slice::from_raw_parts(
            &scfg as *const SampleCfg as *const u8,
            std::mem::size_of::<SampleCfg>(),
        )
    };
    d_scfg.write(0, scfg_bytes)?;

    // Row 0 has global winner 17 on rank 0; put higher logit 12.0 on rank 1 token 50 -> global 178
    let mut sl0 = vec![-1.0f32; local_vocab];
    let mut sl1 = vec![-1.0f32; local_vocab];
    sl0[17] = 5.5;
    sl1[50] = 12.0;
    d_log0.write(0, bytemuck::cast_slice(&sl0))?;
    d_log1.write(0, bytemuck::cast_slice(&sl1))?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            ep1.launch_begin_step(&kernels, &s1)?;
            ep1.launch_vocab_sample(
                &kernels,
                &s1,
                0,
                d_log1.ptr(),
                d_stage1.ptr(),
                d_scfg.ptr(),
                d_tok1.ptr(),
                local_vocab,
                local_vocab,
                250,
            )?;
            s1.synchronize()
        });
        ep0.launch_begin_step(&kernels, &s0)?;
        ep0.launch_vocab_sample(
            &kernels,
            &s0,
            0,
            d_log0.ptr(),
            d_stage0.ptr(),
            d_scfg.ptr(),
            d_tok0.ptr(),
            local_vocab,
            0,
            250,
        )?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;
    let mut st0 = [0u8; 4];
    let mut st1 = [0u8; 4];
    d_tok0.read(0, &mut st0)?;
    d_tok1.read(0, &mut st1)?;
    assert_eq!(i32::from_le_bytes(st0), 178);
    assert_eq!(st0, st1);
    eprintln!("[test] tp2_sample_reduce: EXACT PASS");

    // 4) tp2_sample_verify_reduce (2 rows, 1024B inbox exchange)
    let mut vl0 = vec![-10.0f32; 2 * local_vocab];
    let mut vl1 = vec![-10.0f32; 2 * local_vocab];
    vl0[0 * local_vocab + 11] = 20.0; // row 0 peaked at token 11 (matches draft[0]=11 -> accept!)
    vl1[1 * local_vocab + 33] = 20.0; // row 1 bonus peaked at token 128+33=161
    d_log0.write(0, bytemuck::cast_slice(&vl0))?;
    d_log1.write(0, bytemuck::cast_slice(&vl1))?;
    let vcfg = SampleVerifyCfg {
        inv_temp: 1.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 1,
        rng: 0xABCD_EF01,
        drafts: [11, 0, 0, 0],
    };
    let d_vcfg = DeviceBuffer::alloc(&ctx, std::mem::size_of::<SampleVerifyCfg>())?;
    let vcfg_bytes = unsafe {
        std::slice::from_raw_parts(
            &vcfg as *const SampleVerifyCfg as *const u8,
            std::mem::size_of::<SampleVerifyCfg>(),
        )
    };
    d_vcfg.write(0, vcfg_bytes)?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            ep1.launch_begin_step(&kernels, &s1)?;
            ep1.launch_vocab_sample_verify(
                &kernels,
                &s1,
                1,
                d_log1.ptr(),
                d_stage1.ptr(),
                d_vcfg.ptr(),
                d_tok1.ptr(),
                2,
                local_vocab,
                local_vocab,
                250,
            )?;
            s1.synchronize()
        });
        ep0.launch_begin_step(&kernels, &s0)?;
        ep0.launch_vocab_sample_verify(
            &kernels,
            &s0,
            1,
            d_log0.ptr(),
            d_stage0.ptr(),
            d_vcfg.ptr(),
            d_tok0.ptr(),
            2,
            local_vocab,
            0,
            250,
        )?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;
    let mut vt0 = [0u8; 12];
    let mut vt1 = [0u8; 12];
    d_tok0.read(0, &mut vt0)?;
    d_tok1.read(0, &mut vt1)?;
    assert_eq!(bytemuck::cast_slice::<u8, i32>(&vt0), &[11, 161, 1]);
    assert_eq!(vt0, vt1);
    eprintln!("[test] tp2_sample_verify_reduce: EXACT PASS");

    // 5) tp2_q8p_sync_thr (16B pkt exchange of 4 rows' threshold floats)
    let mut meta0 = [0u64; 16];
    let mut meta1 = [0u64; 16];
    let thr0 = [1.5f32, 8.25, -3.0, 4.0];
    let thr1 = [6.0f32, 2.5, -1.25, 4.0];
    for r in 0..4 {
        meta0[r * 4 + 3] = thr0[r].to_bits() as u64;
        meta1[r * 4 + 3] = thr1[r].to_bits() as u64;
    }
    let d_meta0 = DeviceBuffer::alloc(&ctx, 16 * 8)?;
    let d_meta1 = DeviceBuffer::alloc(&ctx, 16 * 8)?;
    d_meta0.write(0, bytemuck::cast_slice(&meta0))?;
    d_meta1.write(0, bytemuck::cast_slice(&meta1))?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            ep1.launch_begin_step(&kernels, &s1)?;
            ep1.launch_sync_q8p_thr(&kernels, &s1, 2, d_meta1.ptr(), 4)?;
            s1.synchronize()
        });
        ep0.launch_begin_step(&kernels, &s0)?;
        ep0.launch_sync_q8p_thr(&kernels, &s0, 2, d_meta0.ptr(), 4)?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;

    let mut m0_out = [0u64; 16];
    let mut m1_out = [0u64; 16];
    d_meta0.read(0, bytemuck::cast_slice_mut(&mut m0_out))?;
    d_meta1.read(0, bytemuck::cast_slice_mut(&mut m1_out))?;
    let expected = [6.0f32, 8.25, -1.25, 4.0];
    for r in 0..4 {
        assert_eq!(f32::from_bits(m0_out[r * 4 + 3] as u32), expected[r]);
        assert_eq!(f32::from_bits(m1_out[r * 4 + 3] as u32), expected[r]);
    }
    eprintln!("[test] tp2_q8p_sync_thr: EXACT PASS");

    Ok(())
}

#[test]
fn rdma_proxy_abort_unblocks_spinning_gpu_kernel() -> Result<()> {
    let Some((_lib, _rails)) =
        require_cuda_and_rdma("rdma_proxy_abort_unblocks_spinning_gpu_kernel")
    else {
        return Ok(());
    };

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let (comm0, _mb0, _comm1, _mb1) = open_loopback_pair(&ctx, 8192, 64)?;

    let s0 = Stream::new(&ctx, 0)?;
    let d_in0 = DeviceBuffer::alloc(&ctx, 4096 * 2)?;
    let d_out0 = DeviceBuffer::alloc(&ctx, 4096 * 2)?;
    d_in0.zero()?;

    // Launch AllReduce on Rank 0 ONLY (Rank 1 never runs -> Rank 0 GPU spins in ld.acquire.sys)
    comm0.endpoints[0].launch_begin_step(&kernels, &s0)?;
    comm0.endpoints[0].launch_allreduce_bf16(
        &kernels,
        &s0,
        0,
        d_in0.ptr(),
        0,
        0,
        d_out0.ptr(),
        0,
        0,
        0,
        1,
        4096,
        1e-6,
    )?;

    std::thread::sleep(Duration::from_millis(10));
    let t_abort = Instant::now();
    comm0.abort_rdma();
    s0.synchronize()?;
    let elapsed = t_abort.elapsed();
    eprintln!(
        "[test] abort unblocked spinning tp2_push_sum_bf16 in {:.2} ms",
        elapsed.as_secs_f64() * 1e3
    );
    assert!(
        elapsed < Duration::from_millis(50),
        "expected GPU kernel unblock < 50 ms after abort, got {:?}",
        elapsed
    );
    Ok(())
}

#[test]
fn rdma_mailbox_inline_and_large_roundtrip() -> Result<()> {
    let Some((_lib, _rails)) =
        require_cuda_and_rdma("rdma_mailbox_inline_and_large_roundtrip")
    else {
        return Ok(());
    };

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let (_comm0, mb0, _comm1, mb1) = open_loopback_pair(&ctx, 4096, 32)?;

    // 1) 16 B inline payloads wrapping the 4-slot ring multiple times
    for seq in 1..=16u64 {
        let msg: [u8; 16] = std::array::from_fn(|i| ((seq as u8).wrapping_mul(13)).wrapping_add(i as u8));
        mb0.send_bytes(seq, &msg)?;
        let got = mb1.recv_bytes(seq).context("expected 16B message on mb1")?;
        assert_eq!(got.as_slice(), &msg);

        let reply: [u8; 16] = std::array::from_fn(|i| 0xA0u8 ^ (seq as u8) ^ (i as u8));
        mb1.send_bytes(seq, &reply)?;
        let got_reply = mb0.recv_bytes(seq).context("expected 16B reply on mb0")?;
        assert_eq!(got_reply.as_slice(), &reply);
    }

    // 2) 512 B DraftTree-sized non-inline payloads wrapping the ring twice
    for seq in 17..=24u64 {
        let msg: Vec<u8> = (0..512)
            .map(|i| ((seq as usize * 37 + i * 11) & 0xFF) as u8)
            .collect();
        mb0.send_bytes(seq, &msg)?;
        let got = mb1.recv_bytes(seq).context("expected 512B message on mb1")?;
        assert_eq!(got, msg);
    }

    // 3) Abort unblocks a waiting recv_bytes immediately with None
    let mb1_bg = Arc::clone(&mb1);
    let wait_thread = std::thread::spawn(move || {
        let t0 = Instant::now();
        let res = mb1_bg.recv_bytes(25);
        (res, t0.elapsed())
    });
    std::thread::sleep(Duration::from_millis(10));
    let t_abort = Instant::now();
    mb1.abort();
    let (res, _total) = wait_thread.join().unwrap();
    let after_abort = t_abort.elapsed();
    assert!(res.is_none(), "expected None after abort(), got {res:?}");
    assert!(
        after_abort < Duration::from_millis(50),
        "expected mailbox recv unblock < 50 ms after abort, got {:?}",
        after_abort
    );
    eprintln!(
        "[test] RdmaMailbox 16B inline + 512B large + abort ({:.2} ms): PASS",
        after_abort.as_secs_f64() * 1e3
    );
    Ok(())
}

/// Regression test for Critical 1: `tp2_release_desc` writes the RDMA descriptor to word `[7]`
/// (byte offset 56), leaving words `[1..3]` completely untouched for single-host `HostMappedPush`
/// 4-slice pipelined `HostDmaFp8` (`tp2_dma_signal_sub` / `tp2_dma_wait_sub`).
#[test]
fn host_mapped_vocab_argmax_does_not_corrupt_pipelined_dma_slice_flags() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("[skip] host_mapped_vocab_argmax_does_not_corrupt_pipelined_dma_slice_flags: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let s0 = Stream::new(&ctx, 0)?;
    let s1 = Stream::new(&ctx, 0)?;

    let pf_rows = 128usize;
    let pf_hidden = 2048usize;
    let pf_total = pf_rows * pf_hidden; // 262_144 >= 131_072 -> triggers 4-slice pipelined HostDmaFp8!
    let comm = Tp2Comm::open_host_for_test(&ctx, &ctx, pf_rows, pf_hidden, 32, TpBulkMode::HostDmaFp8)?;
    assert_eq!(comm.mode, TpTransportMode::HostMappedPush);
    assert_eq!(comm.bulk_mode, TpBulkMode::HostDmaFp8);

    // 1) Run tp2_vocab_argmax_reduce on slot 0 (writes descriptor to rem_flag[7], MUST NOT touch [1..3])
    let local_vocab = 128usize;
    let mut l0 = vec![-1.0f32; 4 * local_vocab];
    let mut l1 = vec![-1.0f32; 4 * local_vocab];
    l0[17] = 6.0;
    l1[local_vocab + 42] = 8.0;
    l0[2 * local_vocab + 5] = 4.0;
    l1[3 * local_vocab + 99] = 9.0;
    let d_l0 = DeviceBuffer::alloc(&ctx, l0.len() * 4)?;
    let d_l1 = DeviceBuffer::alloc(&ctx, l1.len() * 4)?;
    d_l0.write(0, bytemuck::cast_slice(&l0))?;
    d_l1.write(0, bytemuck::cast_slice(&l1))?;
    let d_t0 = DeviceBuffer::alloc(&ctx, 16)?;
    let d_t1 = DeviceBuffer::alloc(&ctx, 16)?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            comm.endpoints[1].launch_begin_step(&kernels, &s1)?;
            comm.endpoints[1].launch_vocab_argmax(
                &kernels, &s1, 0, d_l1.ptr(), 0, d_t1.ptr(), 4, local_vocab, local_vocab, 256, 0.0,
            )?;
            s1.synchronize()
        });
        comm.endpoints[0].launch_begin_step(&kernels, &s0)?;
        comm.endpoints[0].launch_vocab_argmax(
            &kernels, &s0, 0, d_l0.ptr(), 0, d_t0.ptr(), 4, local_vocab, 0, 256, 0.0,
        )?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;

    // Verify flag words [1..4] on slot 0 are STILL zero (untouched by tp2_release_desc)!
    let mut f0_words = [0u64; 16];
    let mut f1_words = [0u64; 16];
    unsafe {
        cuda::runtime::copy_dtoh_raw_async(
            f0_words.as_mut_ptr() as *mut u8,
            comm.endpoints[0].local_flags,
            128,
            &s0,
        )?;
        cuda::runtime::copy_dtoh_raw_async(
            f1_words.as_mut_ptr() as *mut u8,
            comm.endpoints[1].local_flags,
            128,
            &s1,
        )?;
    }
    s0.synchronize()?;
    s1.synchronize()?;
    assert_eq!(f0_words[1], 0, "loc_flag[1] corrupted by tp2_release_desc: {f0_words:?}");
    assert_eq!(f0_words[2], 0, "loc_flag[2] corrupted by tp2_release_desc: {f0_words:?}");
    assert_eq!(f0_words[3], 0, "loc_flag[3] corrupted by tp2_release_desc: {f0_words:?}");
    assert_eq!(f1_words[1], 0, "rank1 loc_flag[1] corrupted by tp2_release_desc: {f1_words:?}");
    assert_eq!(f0_words[7], (1u64 << 56) | 64u64, "expected pkt descriptor in word [7]");

    // 2) Immediately run a 262,144-elem 4-slice pipelined HostDmaFp8 AllReduce reusing slot 0
    let px0: Vec<f32> = (0..pf_total)
        .map(|i| (((i.wrapping_mul(19).wrapping_add(5)) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let px1: Vec<f32> = (0..pf_total)
        .map(|i| (((i.wrapping_mul(29).wrapping_add(11)) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let d_px0 = DeviceBuffer::alloc(&ctx, pf_total * 2)?;
    let d_px1 = DeviceBuffer::alloc(&ctx, pf_total * 2)?;
    let d_po0 = DeviceBuffer::alloc(&ctx, pf_total * 2)?;
    let d_po1 = DeviceBuffer::alloc(&ctx, pf_total * 2)?;
    d_px0.write(0, &to_bf16_bytes(&px0))?;
    d_px1.write(0, &to_bf16_bytes(&px1))?;

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            comm.endpoints[1].launch_begin_step(&kernels, &s1)?;
            comm.endpoints[1].launch_allreduce_bf16(
                &kernels, &s1, 0, d_px1.ptr(), 0, 0, d_po1.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5,
            )?;
            s1.synchronize()
        });
        comm.endpoints[0].launch_begin_step(&kernels, &s0)?;
        comm.endpoints[0].launch_allreduce_bf16(
            &kernels, &s0, 0, d_px0.ptr(), 0, 0, d_po0.ptr(), 0, 0, 0, pf_rows, pf_hidden, 1e-5,
        )?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;

    let mut po0_b = vec![0u8; pf_total * 2];
    let mut po1_b = vec![0u8; pf_total * 2];
    d_po0.read(0, &mut po0_b)?;
    d_po1.read(0, &mut po1_b)?;
    assert_eq!(po0_b, po1_b, "pipelined HostDmaFp8 rank0 != rank1");
    let mut max_err = 0.0f32;
    for i in 0..pf_total {
        let g = bf16::from_bits(u16::from_le_bytes([po0_b[i * 2], po0_b[i * 2 + 1]])).to_f32();
        let want = px0[i] + px1[i];
        max_err = max_err.max((g - want).abs());
    }
    assert!(max_err < 0.15, "pipelined HostDmaFp8 max_err={max_err:.5}");
    eprintln!(
        "[test] HostMappedPush vocab_argmax -> 262144-elem pipelined HostDmaFp8 (max_err={max_err:.4}): PASS"
    );
    Ok(())
}

/// Validates peer MR size checks and `/24` subnet-aware rail matching when peer rails arrive in
/// reversed order.
#[test]
fn rdma_open_validates_peer_mrs_and_matches_swapped_rails() -> Result<()> {
    let Some((_lib, rails)) =
        require_cuda_and_rdma("rdma_open_validates_peer_mrs_and_matches_swapped_rails")
    else {
        return Ok(());
    };
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;

    // 1) Undersized peer rx_inbox MR must be rejected before connecting QPs
    let bad_res = Tp2Comm::open_rdma(&ctx, 0, 4096, 32, |mut hs| {
        hs.rails[0].rx_inbox.len = 64;
        Ok(hs)
    });
    assert!(bad_res.is_err(), "expected undersized peer rx_inbox MR to fail");

    // 2) Reversed peer rail order on a 2-rail host must still pair matching /24 subnets cleanly
    if rails.len() >= 2 {
        let (tx01, rx01) = mpsc::channel::<RdmaRingHandshake>();
        let (tx10, rx10) = mpsc::channel::<RdmaRingHandshake>();
        let ctx0 = ctx.clone();
        let ctx1 = ctx.clone();
        let (comm0, mb0, comm1, mb1) = std::thread::scope(|s| -> Result<_> {
            let h1 = s.spawn(move || {
                Tp2Comm::open_rdma(&ctx1, 1, 32768, 32, |mut hs1| {
                    // Simulate Rank 1 reporting rails in reverse order
                    hs1.rails.reverse();
                    tx10.send(hs1).map_err(|e| anyhow::anyhow!("send hs1: {e}"))?;
                    rx01.recv().map_err(|e| anyhow::anyhow!("recv hs0: {e}"))
                })
            });
            let r0 = Tp2Comm::open_rdma(&ctx0, 0, 32768, 32, |hs0| {
                tx01.send(hs0).map_err(|e| anyhow::anyhow!("send hs0: {e}"))?;
                rx10.recv().map_err(|e| anyhow::anyhow!("recv hs1: {e}"))
            })?;
            let r1 = h1.join().map_err(|_| anyhow::anyhow!("rank1 panicked"))??;
            Ok((r0.0, r0.1, r1.0, r1.1))
        })?;

        // Dual-rail 64 KiB AllReduce + mailbox roundtrip across swapped rail handshake
        let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
        let s0 = Stream::new(&ctx, 0)?;
        let s1 = Stream::new(&ctx, 0)?;
        let total = 32768usize; // 65536 B -> dual-rail
        let x0: Vec<f32> = (0..total).map(|i| (i % 97) as f32 * 0.05).collect();
        let x1: Vec<f32> = (0..total).map(|i| (i % 89) as f32 * 0.05).collect();
        let d_in0 = DeviceBuffer::alloc(&ctx, total * 2)?;
        let d_in1 = DeviceBuffer::alloc(&ctx, total * 2)?;
        let d_out0 = DeviceBuffer::alloc(&ctx, total * 2)?;
        let d_out1 = DeviceBuffer::alloc(&ctx, total * 2)?;
        d_in0.write(0, &to_bf16_bytes(&x0))?;
        d_in1.write(0, &to_bf16_bytes(&x1))?;

        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                comm1.endpoints[1].launch_begin_step(&kernels, &s1)?;
                comm1.endpoints[1].launch_allreduce_bf16(
                    &kernels, &s1, 0, d_in1.ptr(), 0, 0, d_out1.ptr(), 0, 0, 0, 16, 2048, 1e-6,
                )?;
                s1.synchronize()
            });
            comm0.endpoints[0].launch_begin_step(&kernels, &s0)?;
            comm0.endpoints[0].launch_allreduce_bf16(
                &kernels, &s0, 0, d_in0.ptr(), 0, 0, d_out0.ptr(), 0, 0, 0, 16, 2048, 1e-6,
            )?;
            s0.synchronize()?;
            h1.join().unwrap()
        })?;
        let mut o0 = vec![0u8; total * 2];
        let mut o1 = vec![0u8; total * 2];
        d_out0.read(0, &mut o0)?;
        d_out1.read(0, &mut o1)?;
        assert_eq!(o0, o1);

        mb0.send_bytes(1, b"swapped-rail-ok")?;
        assert_eq!(mb1.recv_bytes(1).as_deref(), Some(b"swapped-rail-ok".as_slice()));
        eprintln!("[test] RDMA peer MR validation + swapped-rail /24 matching: PASS");
    }
    Ok(())
}

fn tcp_exchange_handshake(
    role: &str,
    addr: &str,
    local: RdmaRingHandshake,
) -> Result<(TcpStream, RdmaRingHandshake)> {
    let mut stream = if role == "rank0" {
        let listener = TcpListener::bind(addr)
            .with_context(|| format!("rank0 failed to bind {addr}"))?;
        eprintln!("[bench] rank0 listening on {addr}");
        let (s, peer) = listener.accept()?;
        eprintln!("[bench] rank0 accepted connection from {peer}");
        s
    } else {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match TcpStream::connect(addr) {
                Ok(s) => {
                    eprintln!("[bench] rank1 connected to {addr}");
                    break s;
                }
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => bail!("rank1 failed to connect to {addr}: {e}"),
            }
        }
    };
    stream.set_nodelay(true)?;

    let tx = serde_json::to_vec(&local)?;
    let tx_len = (tx.len() as u32).to_le_bytes();
    stream.write_all(&tx_len)?;
    stream.write_all(&tx)?;
    stream.flush()?;

    let mut rx_len_b = [0u8; 4];
    stream.read_exact(&mut rx_len_b)?;
    let rx_len = u32::from_le_bytes(rx_len_b) as usize;
    let mut rx = vec![0u8; rx_len];
    stream.read_exact(&mut rx)?;
    let peer: RdmaRingHandshake = serde_json::from_slice(&rx)?;
    Ok((stream, peer))
}

fn tcp_barrier(stream: &mut TcpStream) -> Result<()> {
    stream.write_all(&[0x5Au8])?;
    stream.flush()?;
    let mut b = [0u8; 1];
    stream.read_exact(&mut b)?;
    if b[0] != 0x5Au8 {
        bail!("tcp_barrier mismatch: got 0x{:02x}", b[0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires two DGX Sparks with LUNATIC_RDMA_BENCH_ROLE=rank0|rank1 and LUNATIC_RDMA_BENCH_ADDR=<ip:port>"]
fn rdma_two_node_spark_bench() -> Result<()> {
    let role = std::env::var("LUNATIC_RDMA_BENCH_ROLE")
        .context("set LUNATIC_RDMA_BENCH_ROLE=rank0|rank1")?;
    let addr = std::env::var("LUNATIC_RDMA_BENCH_ADDR")
        .context("set LUNATIC_RDMA_BENCH_ADDR=<ip:port>")?;
    let rank = match role.as_str() {
        "rank0" => 0usize,
        "rank1" => 1usize,
        other => bail!("invalid LUNATIC_RDMA_BENCH_ROLE `{other}`"),
    };

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let stream = Stream::new(&ctx, 0)?;

    let max_elems = 2 * 1024 * 1024; // 4 MiB BF16
    let mut ctrl_stream: Option<TcpStream> = None;
    let (comm, mb) = Tp2Comm::open_rdma(&ctx, rank, max_elems, 256, |local_hs| {
        let (s, peer_hs) = tcp_exchange_handshake(&role, &addr, local_hs)?;
        ctrl_stream = Some(s);
        Ok(peer_hs)
    })?;
    let mut ctrl = ctrl_stream.unwrap();
    let ep = &comm.endpoints[rank];

    // 1) Parity check across 16B, 8192B, 32770B (odd dual-rail), 4 MiB
    let d_in = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_out = DeviceBuffer::alloc(&ctx, max_elems * 2)?;

    let parity_shapes: &[(usize, usize, &str)] = &[
        (1, 8, "16B"),
        (1, 4096, "8192B"),
        (5, 3277, "32770B-odd"),
        (1024, 2048, "4MiB"),
    ];
    for (idx, &(rows, hidden, label)) in parity_shapes.iter().enumerate() {
        let total = rows * hidden;
        let my_x: Vec<f32> = (0..total)
            .map(|i| {
                let base = if rank == 0 {
                    ((i.wrapping_mul(17).wrapping_add(idx + 1)) % 251) as f32 - 125.0
                } else {
                    ((i.wrapping_mul(31).wrapping_add(idx + 5)) % 241) as f32 - 120.0
                };
                base * 0.02
            })
            .collect();
        let peer_x: Vec<f32> = (0..total)
            .map(|i| {
                let base = if rank == 1 {
                    ((i.wrapping_mul(17).wrapping_add(idx + 1)) % 251) as f32 - 125.0
                } else {
                    ((i.wrapping_mul(31).wrapping_add(idx + 5)) % 241) as f32 - 120.0
                };
                base * 0.02
            })
            .collect();
        d_in.write(0, &to_bf16_bytes(&my_x))?;
        d_out.zero()?;

        tcp_barrier(&mut ctrl)?;
        comm.wake_rdma();
        ep.launch_begin_step(&kernels, &stream)?;
        ep.launch_allreduce_bf16(
            &kernels,
            &stream,
            (idx as i32) & 3,
            d_in.ptr(),
            0,
            0,
            d_out.ptr(),
            0,
            0,
            0,
            rows,
            hidden,
            1e-6,
        )?;
        stream.synchronize()?;

        let mut out_b = vec![0u8; total * 2];
        d_out.read(0, &mut out_b)?;
        for i in 0..total {
            let got = bf16::from_bits(u16::from_le_bytes([out_b[i * 2], out_b[i * 2 + 1]]));
            let want =
                bf16::from_f32(bf16::from_f32(my_x[i]).to_f32() + bf16::from_f32(peer_x[i]).to_f32());
            assert_eq!(got.to_bits(), want.to_bits(), "{role} {label} elem {i} mismatch");
        }
        if rank == 0 {
            eprintln!("[bench] parity {label}: EXACT PASS");
        }
    }

    // 2) Benchmark M=1 decode AllReduce (8 KiB BF16 = 1 x 4096) inside a CUDA Graph (64 syncs/graph)
    const SYNCS_PER_GRAPH: i32 = 64;
    let cap = Graph::begin_capture_relaxed(&stream)?;
    ep.launch_begin_step(&kernels, &stream)?;
    for si in 0..SYNCS_PER_GRAPH {
        ep.launch_allreduce_bf16(
            &kernels,
            &stream,
            si,
            d_in.ptr(),
            0,
            0,
            d_out.ptr(),
            0,
            0,
            0,
            1,
            4096,
            1e-6,
        )?;
    }
    let graph_m1 = cap.end()?.instantiate(0)?;

    tcp_barrier(&mut ctrl)?;
    comm.wake_rdma();
    for _ in 0..20 {
        graph_m1.launch(&stream)?;
    }
    stream.synchronize()?;

    let mut m1_samples_us = Vec::with_capacity(31);
    for _ in 0..31 {
        tcp_barrier(&mut ctrl)?;
        let t0 = Instant::now();
        for _ in 0..10 {
            graph_m1.launch(&stream)?;
        }
        stream.synchronize()?;
        let per_ar_us = t0.elapsed().as_secs_f64() * 1e6 / (10.0 * SYNCS_PER_GRAPH as f64);
        m1_samples_us.push(per_ar_us);
    }
    m1_samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m1_med_us = m1_samples_us[m1_samples_us.len() / 2];

    // 3) Benchmark 4 MiB Dual-Rail AllReduce (1024 x 2048 BF16 = 4_194_304 B)
    let bulk_rows = 1024usize;
    let bulk_hidden = 2048usize;
    let bulk_bytes = (bulk_rows * bulk_hidden * 2) as f64;

    tcp_barrier(&mut ctrl)?;
    comm.wake_rdma();
    for iter in 0..10 {
        ep.launch_begin_step(&kernels, &stream)?;
        ep.launch_allreduce_bf16(
            &kernels,
            &stream,
            (iter as i32) & 3,
            d_in.ptr(),
            0,
            0,
            d_out.ptr(),
            0,
            0,
            0,
            bulk_rows,
            bulk_hidden,
            1e-6,
        )?;
    }
    stream.synchronize()?;

    let mut bulk_samples_us = Vec::with_capacity(15);
    for _ in 0..15 {
        tcp_barrier(&mut ctrl)?;
        let t0 = Instant::now();
        for iter in 0..20 {
            ep.launch_begin_step(&kernels, &stream)?;
            ep.launch_allreduce_bf16(
                &kernels,
                &stream,
                (iter as i32) & 3,
                d_in.ptr(),
                0,
                0,
                d_out.ptr(),
                0,
                0,
                0,
                bulk_rows,
                bulk_hidden,
                1e-6,
            )?;
        }
        stream.synchronize()?;
        let per_ar_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
        bulk_samples_us.push(per_ar_us);
    }
    bulk_samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bulk_med_us = bulk_samples_us[bulk_samples_us.len() / 2];
    let bulk_unidir_gbs = (bulk_bytes / (bulk_med_us * 1e-6)) / 1e9;

    // 4) Benchmark RdmaMailbox 16B ping-pong one-way latency
    tcp_barrier(&mut ctrl)?;
    let ping_msg = [0x42u8; 16];
    let mb_iters = 500u64;
    let t_mb = Instant::now();
    for seq in 1..=mb_iters {
        if rank == 0 {
            mb.send_bytes(seq, &ping_msg)?;
            let got = mb.recv_bytes(seq).context("rank0 mailbox recv failed")?;
            assert_eq!(got.len(), 16);
        } else {
            let got = mb.recv_bytes(seq).context("rank1 mailbox recv failed")?;
            assert_eq!(got.len(), 16);
            mb.send_bytes(seq, &ping_msg)?;
        }
    }
    let mb_oneway_us = t_mb.elapsed().as_secs_f64() * 1e6 / (2.0 * mb_iters as f64);

    tcp_barrier(&mut ctrl)?;
    if rank == 0 {
        eprintln!(
            "[bench] 2-Spark M=1 (8 KiB BF16) AllReduce median: {:.2} us (min={:.2} us, p90={:.2} us)",
            m1_med_us,
            m1_samples_us[0],
            m1_samples_us[m1_samples_us.len() * 9 / 10],
        );
        eprintln!(
            "[bench] 2-Spark 4 MiB Dual-Rail AllReduce median: {:.1} us => {:.2} GB/s unidirectional ({:.2} GB/s bidir)",
            bulk_med_us,
            bulk_unidir_gbs,
            bulk_unidir_gbs * 2.0,
        );
        eprintln!("[bench] 2-Spark RdmaMailbox 16B one-way latency: {:.2} us", mb_oneway_us);
    }

    Ok(())
}

#[test]
fn glimmer_tp_rdma() -> Result<()> {
    let Some((_lib, rails)) = require_cuda_and_rdma("glimmer_tp_rdma") else {
        return Ok(());
    };
    eprintln!(
        "[test] glimmer_tp_rdma over {} rail(s): {:?}",
        rails.len(),
        rails.iter().map(|r| &r.dev_name).collect::<Vec<_>>()
    );

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;

    let small_slot_elems = 16 * 4096; // 65_536 f32 elems (256 KiB per slot)
    let bulk_slot_elems = 1024 * 4096; // 4_194_304 bf16 elems (8 MiB per slot)
    let syncs_per_step = 64;

    let (tx01, rx01) = mpsc::channel::<RdmaRingHandshake>();
    let (tx10, rx10) = mpsc::channel::<RdmaRingHandshake>();
    let ctx0 = ctx.clone();
    let ctx1 = ctx.clone();
    let (comm0, mb0, comm1, mb1) = std::thread::scope(|s| -> Result<_> {
        let h1 = s.spawn(move || {
            GlimmerTpComm::open_rdma(&ctx1, 1, small_slot_elems, bulk_slot_elems, syncs_per_step, |hs1| {
                tx10.send(hs1).map_err(|e| anyhow::anyhow!("send hs1: {e}"))?;
                rx01.recv().map_err(|e| anyhow::anyhow!("recv hs0: {e}"))
            })
        });
        let r0 = GlimmerTpComm::open_rdma(&ctx0, 0, small_slot_elems, bulk_slot_elems, syncs_per_step, |hs0| {
            tx01.send(hs0).map_err(|e| anyhow::anyhow!("send hs0: {e}"))?;
            rx10.recv().map_err(|e| anyhow::anyhow!("recv hs1: {e}"))
        })?;
        let r1 = h1.join().map_err(|_| anyhow::anyhow!("rank1 open_rdma panicked"))??;
        Ok((r0.0, r0.1, r1.0, r1.1))
    })?;
    assert!(comm0.is_rdma && comm1.is_rdma);

    let s0 = Stream::new(&ctx, 0)?;
    let s1 = Stream::new(&ctx, 0)?;
    let ep0 = &comm0.endpoints[0];
    let ep1 = &comm1.endpoints[1];

    // 1) tpn_push_sum_f32 (small single-rail + >32KiB dual-rail + odd dual-rail byte length)
    let f32_shapes: &[(usize, usize)] = &[(1, 1024), (4, 4096), (3, 2731)];
    for (idx, &(rows, hidden)) in f32_shapes.iter().enumerate() {
        let n = rows * hidden;
        let x0: Vec<f32> = (0..n).map(|i| ((i * 13 + idx * 7) % 199) as f32 * 0.01 - 1.0).collect();
        let x1: Vec<f32> = (0..n).map(|i| ((i * 29 + idx * 5) % 193) as f32 * 0.01 - 1.0).collect();
        let d_in0 = DeviceBuffer::alloc(&ctx, n * 4)?;
        let d_in1 = DeviceBuffer::alloc(&ctx, n * 4)?;
        let d_out0 = DeviceBuffer::alloc(&ctx, n * 4)?;
        let d_out1 = DeviceBuffer::alloc(&ctx, n * 4)?;
        d_in0.write(0, bytemuck::cast_slice(&x0))?;
        d_in1.write(0, bytemuck::cast_slice(&x1))?;
        comm0.wake_rdma();
        comm1.wake_rdma();
        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                ep1.begin_step(&kernels, &s1)?;
                ep1.allreduce_f32(&kernels, &s1, (idx as i32) & 3, d_in1.ptr(), d_out1.ptr(), rows, hidden)?;
                s1.synchronize()
            });
            ep0.begin_step(&kernels, &s0)?;
            ep0.allreduce_f32(&kernels, &s0, (idx as i32) & 3, d_in0.ptr(), d_out0.ptr(), rows, hidden)?;
            s0.synchronize()?;
            h1.join().unwrap()
        })?;
        let mut o0 = vec![0f32; n];
        let mut o1 = vec![0f32; n];
        d_out0.read(0, bytemuck::cast_slice_mut(&mut o0))?;
        d_out1.read(0, bytemuck::cast_slice_mut(&mut o1))?;
        for i in 0..n {
            let exp = x0[i] + x1[i];
            assert!((o0[i] - exp).abs() < 1e-5, "f32 r0 mismatch at {i}: {} vs {exp}", o0[i]);
            assert!((o1[i] - exp).abs() < 1e-5, "f32 r1 mismatch at {i}: {} vs {exp}", o1[i]);
        }
    }

    // 2) tpn_push_sum_bf16 (small single-rail, odd dual-rail) + bulk FP8 DMA (tpn_bulk_release_wait, >96 KiB)
    let bf16_shapes: &[(usize, usize, bool)] = &[
        (1, 4096, false),   // 8 KiB single-rail push_sum_bf16
        (5, 3277, false),   // 32770 B odd dual-rail push_sum_bf16 (not %32 -> stays push_sum_bf16)
        (64, 4096, true),   // 512 KiB bf16 -> 272 KiB packed FP8 dual-rail tpn_bulk_release_wait
        (97, 1024, true),   // odd-row 97*1024 = 99328 elems -> 105536 B FP8 packed dual-rail
    ];
    for (idx, &(rows, hidden, is_fp8)) in bf16_shapes.iter().enumerate() {
        let n = rows * hidden;
        let x0: Vec<f32> = (0..n).map(|i| (((i * 17 + idx) % 211) as f32 - 105.0) * 0.02).collect();
        let x1: Vec<f32> = (0..n).map(|i| (((i * 23 + idx) % 223) as f32 - 111.0) * 0.02).collect();
        let d_in0 = DeviceBuffer::alloc(&ctx, n * 2)?;
        let d_in1 = DeviceBuffer::alloc(&ctx, n * 2)?;
        let d_out0 = DeviceBuffer::alloc(&ctx, n * 4)?;
        let d_out1 = DeviceBuffer::alloc(&ctx, n * 4)?;
        d_in0.write(0, &to_bf16_bytes(&x0))?;
        d_in1.write(0, &to_bf16_bytes(&x1))?;
        comm0.wake_rdma();
        comm1.wake_rdma();
        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                ep1.begin_step(&kernels, &s1)?;
                ep1.allreduce_bf16(&kernels, &s1, (idx as i32) & 3, d_in1.ptr(), d_out1.ptr(), rows, hidden)?;
                s1.synchronize()
            });
            ep0.begin_step(&kernels, &s0)?;
            ep0.allreduce_bf16(&kernels, &s0, (idx as i32) & 3, d_in0.ptr(), d_out0.ptr(), rows, hidden)?;
            s0.synchronize()?;
            h1.join().unwrap()
        })?;
        let mut o0 = vec![0f32; n];
        let mut o1 = vec![0f32; n];
        d_out0.read(0, bytemuck::cast_slice_mut(&mut o0))?;
        d_out1.read(0, bytemuck::cast_slice_mut(&mut o1))?;
        let tol = if is_fp8 { 0.25 } else { 1e-4 };
        for i in 0..n {
            let exp = bf16::from_f32(x0[i]).to_f32() + bf16::from_f32(x1[i]).to_f32();
            assert!((o0[i] - exp).abs() <= tol, "bf16(fp8={is_fp8}) r0 mismatch at {i}: {} vs {exp}", o0[i]);
            assert!((o1[i] - exp).abs() <= tol, "bf16(fp8={is_fp8}) r1 mismatch at {i}: {} vs {exp}", o1[i]);
        }
    }

    // 3) tpn_vocab_argmax (region_id = 1)
    let rows = 16usize;
    let local_vocab = 2048usize;
    let full_vocab = local_vocab * 2;
    let mut logits0 = vec![-10.0f32; rows * local_vocab];
    let mut logits1 = vec![-10.0f32; rows * local_vocab];
    let mut expected_toks = vec![0i32; rows];
    for r in 0..rows {
        if r % 2 == 0 {
            let c = (r * 73 + 11) % local_vocab;
            logits0[r * local_vocab + c] = 5.0;
            logits1[r * local_vocab + ((c + 5) % local_vocab)] = 2.0;
            expected_toks[r] = c as i32;
        } else {
            let c = (r * 97 + 19) % local_vocab;
            logits0[r * local_vocab + ((c + 3) % local_vocab)] = 2.0;
            logits1[r * local_vocab + c] = 7.5;
            expected_toks[r] = (local_vocab + c) as i32;
        }
    }
    let d_l0 = DeviceBuffer::alloc(&ctx, logits0.len() * 4)?;
    let d_l1 = DeviceBuffer::alloc(&ctx, logits1.len() * 4)?;
    let d_t0 = DeviceBuffer::alloc(&ctx, rows * 4)?;
    let d_t1 = DeviceBuffer::alloc(&ctx, rows * 4)?;
    d_l0.write(0, bytemuck::cast_slice(&logits0))?;
    d_l1.write(0, bytemuck::cast_slice(&logits1))?;
    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            ep1.begin_step(&kernels, &s1)?;
            ep1.vocab_argmax(&kernels, &s1, 0, d_l1.ptr(), d_t1.ptr(), rows, local_vocab, local_vocab, full_vocab)?;
            s1.synchronize()
        });
        ep0.begin_step(&kernels, &s0)?;
        ep0.vocab_argmax(&kernels, &s0, 0, d_l0.ptr(), d_t0.ptr(), rows, local_vocab, 0, full_vocab)?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;
    let mut got0 = vec![0i32; rows];
    let mut got1 = vec![0i32; rows];
    d_t0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    d_t1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    assert_eq!(got0, expected_toks, "tpn_vocab_argmax rank0 mismatch");
    assert_eq!(got1, expected_toks, "tpn_vocab_argmax rank1 mismatch");

    // 3b) tpn_vocab_argmax_parts (region_id = 1, 64 partials/row)
    let np = 64usize;
    let mut pv0 = vec![-10.0f32; rows * np];
    let mut pi0 = vec![0i32; rows * np];
    let mut pv1 = vec![-10.0f32; rows * np];
    let mut pi1 = vec![0i32; rows * np];
    for r in 0..rows {
        let p = r % np;
        if r % 2 == 0 {
            pv0[r * np + p] = 6.0;
            pi0[r * np + p] = expected_toks[r];
            pv1[r * np + p] = 1.0;
            pi1[r * np + p] = 3;
        } else {
            pv0[r * np + p] = 1.0;
            pi0[r * np + p] = 5;
            pv1[r * np + p] = 8.0;
            pi1[r * np + p] = expected_toks[r] - local_vocab as i32;
        }
    }
    let d_pv0 = DeviceBuffer::alloc(&ctx, pv0.len() * 4)?;
    let d_pi0 = DeviceBuffer::alloc(&ctx, pi0.len() * 4)?;
    let d_pv1 = DeviceBuffer::alloc(&ctx, pv1.len() * 4)?;
    let d_pi1 = DeviceBuffer::alloc(&ctx, pi1.len() * 4)?;
    d_pv0.write(0, bytemuck::cast_slice(&pv0))?;
    d_pi0.write(0, bytemuck::cast_slice(&pi0))?;
    d_pv1.write(0, bytemuck::cast_slice(&pv1))?;
    d_pi1.write(0, bytemuck::cast_slice(&pi1))?;
    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            ep1.begin_step(&kernels, &s1)?;
            ep1.vocab_argmax_parts(&kernels, &s1, 1, d_pv1.ptr(), d_pi1.ptr(), d_t1.ptr(), rows, np, local_vocab, local_vocab, full_vocab)?;
            s1.synchronize()
        });
        ep0.begin_step(&kernels, &s0)?;
        ep0.vocab_argmax_parts(&kernels, &s0, 1, d_pv0.ptr(), d_pi0.ptr(), d_t0.ptr(), rows, np, local_vocab, 0, full_vocab)?;
        s0.synchronize()?;
        h1.join().unwrap()
    })?;
    d_t0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    d_t1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    assert_eq!(got0, expected_toks, "tpn_vocab_argmax_parts rank0 mismatch");
    assert_eq!(got1, expected_toks, "tpn_vocab_argmax_parts rank1 mismatch");

    // 4) RdmaMailbox ping-pong sanity
    mb0.send_bytes(1, b"glimmer-ok")?;
    assert_eq!(mb1.recv_bytes(1).context("mb1 recv failed")?, b"glimmer-ok");

    // 5) UINT64_MAX abort unblocks a spinning tpn_push_sum_bf16 on Rank 0 within < 50 ms
    let n_ab = 4096usize;
    let d_ab_in = DeviceBuffer::alloc(&ctx, n_ab * 2)?;
    let d_ab_out = DeviceBuffer::alloc(&ctx, n_ab * 4)?;
    d_ab_in.zero()?;
    d_ab_out.zero()?;
    ep0.begin_step(&kernels, &s0)?;
    ep0.allreduce_bf16(&kernels, &s0, 1, d_ab_in.ptr(), d_ab_out.ptr(), 1, n_ab)?;
    std::thread::sleep(Duration::from_millis(5));
    let t0 = Instant::now();
    comm0.abort_rdma();
    s0.synchronize()?;
    let abort_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(abort_ms < 50.0, "GlimmerTpComm RDMA abort took {abort_ms:.2} ms (limit 50 ms)");
    assert!(comm0.is_rdma_aborted());
    eprintln!("[test] glimmer_tp_rdma PASSED (abort unblocked in {abort_ms:.2} ms)");
    Ok(())
}

/// Verifies that setting `LUNATIC_RDMA_FP8=1` on Rank 0 alone synchronizes `rdma_fp8=true` to
/// Rank 1 via `RdmaRingHandshake`, caches it on `TpRankEndpoints` (no env var required during
/// `launch_allreduce_bf16`), and passes exact Rank0==Rank1 FP8 AllReduce parity across small BF16
/// and large dual-rail FP8 payloads.
#[test]
fn rdma_fp8_handshake_sync_rank0_only_and_parity() -> Result<()> {
    let Some((_lib, rails)) =
        require_cuda_and_rdma("rdma_fp8_handshake_sync_rank0_only_and_parity")
    else {
        return Ok(());
    };
    eprintln!(
        "[test] rdma_fp8_handshake_sync_rank0_only_and_parity over {} rail(s)",
        rails.len()
    );

    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => unsafe { std::env::set_var("LUNATIC_RDMA_FP8", v) },
                None => unsafe { std::env::remove_var("LUNATIC_RDMA_FP8") },
            }
        }
    }
    let _guard = EnvGuard(std::env::var("LUNATIC_RDMA_FP8").ok());

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;

    let max_elems = 512 * 1024; // 1 MiB BF16 capacity
    let (go_r1_tx, go_r1_rx) = mpsc::channel::<()>();
    let (tx01, rx01) = mpsc::channel::<RdmaRingHandshake>();
    let (tx10, rx10) = mpsc::channel::<RdmaRingHandshake>();

    // Enable LUNATIC_RDMA_FP8=1 ONLY while Rank 0 constructs its handshake, then clear it BEFORE
    // Rank 1 enters `Tp2Comm::open_rdma`.
    unsafe { std::env::set_var("LUNATIC_RDMA_FP8", "1") };

    let ctx0 = ctx.clone();
    let ctx1 = ctx.clone();
    let (comm0, _mb0, comm1, _mb1) = std::thread::scope(|s| -> Result<_> {
        let h1 = s.spawn(move || -> Result<_> {
            go_r1_rx
                .recv()
                .map_err(|e| anyhow::anyhow!("rank1 wait go_r1: {e}"))?;
            assert!(
                std::env::var("LUNATIC_RDMA_FP8").is_err(),
                "LUNATIC_RDMA_FP8 must be unset before Rank 1 opens RDMA"
            );
            Tp2Comm::open_rdma(&ctx1, 1, max_elems, 32, |hs1| {
                assert!(
                    !hs1.rdma_fp8,
                    "Rank 1 local handshake should report rdma_fp8=false when env is unset"
                );
                tx10.send(hs1).map_err(|e| anyhow::anyhow!("send hs1: {e}"))?;
                rx01.recv().map_err(|e| anyhow::anyhow!("recv hs0: {e}"))
            })
        });
        let r0 = Tp2Comm::open_rdma(&ctx0, 0, max_elems, 32, |hs0| {
            assert!(
                hs0.rdma_fp8,
                "Rank 0 local handshake should report rdma_fp8=true when LUNATIC_RDMA_FP8=1"
            );
            unsafe { std::env::remove_var("LUNATIC_RDMA_FP8") };
            go_r1_tx
                .send(())
                .map_err(|e| anyhow::anyhow!("signal rank1: {e}"))?;
            tx01.send(hs0).map_err(|e| anyhow::anyhow!("send hs0: {e}"))?;
            rx10.recv().map_err(|e| anyhow::anyhow!("recv hs1: {e}"))
        })?;
        let r1 = h1.join().map_err(|_| anyhow::anyhow!("rank1 panicked"))??;
        Ok((r0.0, r0.1, r1.0, r1.1))
    })?;

    assert!(
        std::env::var("LUNATIC_RDMA_FP8").is_err(),
        "LUNATIC_RDMA_FP8 must remain unset during AllReduce execution"
    );
    assert!(
        comm0.endpoints[0].rdma_fp8,
        "Rank 0 endpoint must cache rdma_fp8=true"
    );
    assert!(
        comm1.endpoints[1].rdma_fp8,
        "Rank 1 endpoint must inherit rdma_fp8=true from Rank 0 handshake"
    );

    let s0 = Stream::new(&ctx, 0)?;
    let s1 = Stream::new(&ctx, 0)?;
    let d_in0 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_in1 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_out0 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;
    let d_out1 = DeviceBuffer::alloc(&ctx, max_elems * 2)?;

    let ep0 = &comm0.endpoints[0];
    let ep1 = &comm1.endpoints[1];

    // Small payload (< 16_384 elems) stays exact BF16; >= 16_384 elems uses synchronized FP8 E4M3.
    let shapes: &[(usize, usize, bool, &str)] = &[
        (1, 4096, false, "8KiB exact BF16"),
        (16, 2048, true, "64KiB->34KiB FP8"),
        (256, 2048, true, "1MiB->544KiB dual-rail FP8"),
    ];

    for (idx, &(rows, hidden, is_fp8, label)) in shapes.iter().enumerate() {
        let total = rows * hidden;
        let x0: Vec<f32> = (0..total)
            .map(|i| (((i.wrapping_mul(17).wrapping_add(idx * 3 + 1)) % 251) as f32 - 125.0) * 0.02)
            .collect();
        let x1: Vec<f32> = (0..total)
            .map(|i| (((i.wrapping_mul(31).wrapping_add(idx * 7 + 5)) % 241) as f32 - 120.0) * 0.02)
            .collect();
        d_in0.write(0, &to_bf16_bytes(&x0))?;
        d_in1.write(0, &to_bf16_bytes(&x1))?;
        d_out0.zero()?;
        d_out1.zero()?;

        comm0.wake_rdma();
        comm1.wake_rdma();

        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<()> {
                ep1.launch_begin_step(&kernels, &s1)?;
                ep1.launch_allreduce_bf16(
                    &kernels,
                    &s1,
                    (idx as i32) & 3,
                    d_in1.ptr(),
                    0,
                    0,
                    d_out1.ptr(),
                    0,
                    0,
                    0,
                    rows,
                    hidden,
                    1e-6,
                )?;
                s1.synchronize()
            });
            ep0.launch_begin_step(&kernels, &s0)?;
            ep0.launch_allreduce_bf16(
                &kernels,
                &s0,
                (idx as i32) & 3,
                d_in0.ptr(),
                0,
                0,
                d_out0.ptr(),
                0,
                0,
                0,
                rows,
                hidden,
                1e-6,
            )?;
            s0.synchronize()?;
            h1.join().unwrap()
        })?;

        let mut out0_b = vec![0u8; total * 2];
        let mut out1_b = vec![0u8; total * 2];
        d_out0.read(0, &mut out0_b)?;
        d_out1.read(0, &mut out1_b)?;
        assert_eq!(out0_b, out1_b, "{label}: rank0 != rank1");

        let mut max_err = 0.0f32;
        for i in 0..total {
            let g0 = bf16::from_bits(u16::from_le_bytes([out0_b[i * 2], out0_b[i * 2 + 1]]));
            let want = bf16::from_f32(bf16::from_f32(x0[i]).to_f32() + bf16::from_f32(x1[i]).to_f32());
            if !is_fp8 {
                assert_eq!(g0.to_bits(), want.to_bits(), "{label}: exact BF16 mismatch at {i}");
            } else {
                max_err = max_err.max((g0.to_f32() - want.to_f32()).abs());
            }
        }
        if is_fp8 {
            assert!(
                max_err < 0.25,
                "{label}: FP8 AllReduce max_err={max_err:.5} exceeded 0.25"
            );
            eprintln!("[test] synced RDMA FP8 {label}: EXACT RANK0==RANK1 PASS (max_err={max_err:.4})");
        } else {
            eprintln!("[test] synced RDMA FP8 {label}: EXACT PASS");
        }
    }
    Ok(())
}
