#![cfg(target_os = "macos")]
//! Multi-ticket chained async Metal submission tests (isolated in their own test binary so
//! concurrent tests in `runs.rs` on `SHARED_METAL_DEV` cannot drain in-flight timing assertions).
use std::time::{Duration, Instant};
use vk::{Item, Run};

#[test]
fn chained_async_wait_returns_before_tail_completes() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };

    const DELAY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Push {
    uint iters;
    uint add_val;
};
kernel void main0(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant Push& pc [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint acc = src[tid];
    for (uint i = 0; i < pc.iters; ++i) {
        acc = acc * 1664525u + 1013904223u;
    }
    dst[tid] = acc + pc.add_val;
}
"#;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Push {
        iters: u32,
        add_val: u32,
    }
    fn cpu_lcg(mut x: u32, iters: u32, add_val: u32) -> u32 {
        for _ in 0..iters {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        x.wrapping_add(add_val)
    }

    let seed_buf = gpu.alloc(16)?;
    let mid_buf = gpu.alloc(16)?;
    let out_buf = gpu.alloc(16)?;
    let fast_pipe = gpu.native_pipe(DELAY_MSL, &[&seed_buf, &mid_buf], 8, 1)?;
    let slow_pipe = gpu.native_pipe(DELAY_MSL, &[&mid_buf, &out_buf], 8, 1)?;

    // Calibrate the slow tail kernel so it runs ~45 ms on this GPU.
    let probe_iters = 1_000_000u32;
    gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[7u32; 4]))?;
    let probe_pc = Push { iters: probe_iters, add_val: 0 };
    let _ = gpu.run(&slow_pipe, bytemuck::bytes_of(&probe_pc), 1, 1)?;
    let probe_secs = gpu.run(&slow_pipe, bytemuck::bytes_of(&probe_pc), 1, 1)?;
    let slow_iters = if probe_secs > 1e-6 {
        ((probe_iters as f64) * (0.045 / probe_secs)).clamp(500_000.0, 120_000_000.0) as u32
    } else {
        20_000_000
    };
    let fast_pc = Push { iters: 16, add_val: 0x11 };
    let slow_pc = Push { iters: slow_iters, add_val: 0x22 };

    let fast_cmd = gpu.record_items(&[Item::Dispatch(&fast_pipe, bytemuck::bytes_of(&fast_pc), 1)])?;
    let slow_cmd = gpu.record_items(&[Item::Dispatch(&slow_pipe, bytemuck::bytes_of(&slow_pc), 1)])?;

    let sync_slow_secs = gpu.submit_runs(&[Run::whole(&slow_cmd)])?;
    assert!(
        sync_slow_secs >= 0.020,
        "calibrated slow kernel too fast ({sync_slow_secs:.4}s, iters={slow_iters})"
    );

    for round in 0u32..3 {
        let seed = 0x1000_0000u32 + round;
        gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[seed, 0, 0, 0]))?;
        gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[0u32; 4]))?;
        gpu.write_buf(&out_buf, bytemuck::cast_slice(&[0u32; 4]))?;

        let t0 = Instant::now();
        let tk_first = gpu.submit_runs_async(&[Run::whole(&fast_cmd)])?;
        let tk_second = gpu.submit_runs_async(&[Run::whole(&slow_cmd)])?;
        assert_ne!(tk_first, tk_second, "distinct async submissions must get distinct tickets");

        let secs_first = gpu.wait_cmd(tk_first)?;
        let after_first = t0.elapsed();

        let mut mid = [0u32; 4];
        gpu.read_buf(&mid_buf, bytemuck::cast_slice_mut(&mut mid))?;
        let expected_mid = cpu_lcg(seed, fast_pc.iters, fast_pc.add_val);
        assert_eq!(mid[0], expected_mid, "round {round}: tk_first output not visible after wait_cmd(tk_first)");

        let secs_second = gpu.wait_cmd(tk_second)?;
        let after_second = t0.elapsed();

        let mut out = [0u32; 4];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut out))?;
        let expected_out = cpu_lcg(expected_mid, slow_pc.iters, slow_pc.add_val);
        assert_eq!(out[0], expected_out, "round {round}: tk_second did not observe tk_first GPU output");
        assert!(secs_first > 0.0, "round {round}: tk_first timing lost ({secs_first})");
        assert!(secs_second > 0.0, "round {round}: tk_second timing lost ({secs_second})");

        let gap = after_second.saturating_sub(after_first);
        assert!(
            gap >= Duration::from_millis(15) && after_first < after_second / 2,
            "round {round}: wait_cmd(tk_first) waited for tk_second! after_first={after_first:?} after_second={after_second:?} gap={gap:?} (metal4={})",
            gpu.has_metal4()
        );
    }

    // Ring wrap-around (> 4 concurrent tickets) with ~5 ms per submission so slots 0..3 stay
    // genuinely in-flight on GPU simultaneously while slots 4 & 5 wrap and push constants remain isolated.
    let ring_iters = (slow_iters / 8).max(50_000);
    let mut ring_bufs = Vec::new();
    let mut ring_pipes = Vec::new();
    for _ in 0..6 {
        let b = gpu.alloc(16)?;
        gpu.write_buf(&b, bytemuck::cast_slice(&[0u32; 4]))?;
        let p = gpu.native_pipe(DELAY_MSL, &[&seed_buf, &b], 8, 1)?;
        ring_bufs.push(b);
        ring_pipes.push(p);
    }
    gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[0x42u32, 0, 0, 0]))?;
    let mut tickets = Vec::new();
    for (i, pipe) in ring_pipes.iter().enumerate() {
        let pc = Push { iters: ring_iters, add_val: 0x100 + i as u32 };
        let tk = gpu.run_items_async(&[Item::Dispatch(pipe, bytemuck::bytes_of(&pc), 1)])?;
        tickets.push(tk);
    }
    for (i, tk) in tickets.into_iter().enumerate() {
        let secs = gpu.wait_cmd(tk)?;
        assert!(secs > 0.0, "ring ticket {i} lost timing ({secs})");
        let mut got = [0u32; 4];
        gpu.read_buf(&ring_bufs[i], bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got[0], cpu_lcg(0x42, ring_iters, 0x100 + i as u32), "ring ticket {i} push/output mismatch");
    }

    // Verify `settle_async` drains an un-waited speculative tail cleanly and preserves its cached result,
    // AND verify `completed_cache` reuses free slots without evicting a live unconsumed ticket.
    gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[0x99u32, 0, 0, 0]))?;
    gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[0u32; 4]))?;
    gpu.write_buf(&out_buf, bytemuck::cast_slice(&[0u32; 4]))?;
    let tk_main = gpu.submit_runs_async(&[Run::whole(&fast_cmd)])?;
    let tk_tail = gpu.submit_runs_async(&[Run::whole(&slow_cmd)])?;
    let _ = gpu.wait_cmd(tk_main)?;
    gpu.settle_async()?;
    let mut out = [0u32; 4];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut out))?;
    let expected_mid = cpu_lcg(0x99, fast_pc.iters, fast_pc.add_val);
    assert_eq!(out[0], cpu_lcg(expected_mid, slow_pc.iters, slow_pc.add_val), "settle_async did not drain tail");

    // Cycle 20 additional cached + consumed tickets while `tk_tail` remains live in `completed_cache`.
    for _ in 0..20 {
        let tk = gpu.submit_runs_async(&[Run::whole(&fast_cmd)])?;
        gpu.settle_async()?;
        assert!(gpu.wait_cmd(tk)? > 0.0);
    }
    let cached_tail_secs = gpu.wait_cmd(tk_tail)?;
    assert!(
        cached_tail_secs > 0.0,
        "live unconsumed tk_tail was prematurely evicted from completed_cache while free slots existed"
    );
    assert!(gpu.wait_cmd(vk::GpuCmdTicket(u64::MAX)).is_err(), "bogus future ticket must fail");

    Ok(())
}
