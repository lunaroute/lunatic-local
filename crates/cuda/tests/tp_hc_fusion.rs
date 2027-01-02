#![cfg(feature = "cuda")]

//! Opt-in, two-physical-GPU bitwise regression for the row-parallel HC8 path.
//! Run explicitly with an external timeout (a broken peer handshake can spin forever):
//! `timeout 300s cargo test -p cuda --features cuda --test tp_hc_fusion -- --ignored --nocapture`
//! No CPU approximation: the oracle is BF16 transport + q4_hc_combine + q4_hc_norm_q8_v4.

use anyhow::{ensure, Result};
use cuda::params::Q4HcArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Graph, Kernels, LaunchConfig, Sm, Stream};
use cuda::tp::{Tp2Comm, TpBulkMode, TpRankEndpoints, TpTransportMode, TP2_RING_SLOTS};
use half::bf16;

const EPS: f32 = 1e-6;
const PAIRS: usize = 6; // 12 collectives/step: three complete ring wraps.
const SYNCS: i32 = 32;

// This integration binary has a single test. Change flags only on its main thread,
// before submitting work, and restore the caller's environment even on failure.
struct Env(Vec<(&'static str, Option<std::ffi::OsString>)>);
impl Env {
    fn new() -> Self {
        Self(
            [
                "LUNATIC_FUSED_AR_HC",
                "LUNATIC_Q4_FUSED_AR_HC8",
                "LUNATIC_TP_FP8_AR",
                "LUNATIC_AR_FAST_FENCE",
                "LUNATIC_TP2_MULTICTA_PUSH",
            ]
            .into_iter()
            .map(|k| (k, std::env::var_os(k)))
            .collect(),
        )
    }
    fn set(key: &str, value: Option<&str>) {
        unsafe {
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}
impl Drop for Env {
    fn drop(&mut self) {
        for (k, v) in &self.0 {
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Output {
    Combine,
    F32,
    Q8,
    Both,
}
impl Output {
    fn norm(self) -> bool {
        !matches!(self, Self::Combine)
    }
    fn f32(self) -> bool {
        matches!(self, Self::F32 | Self::Both)
    }
    fn q8(self) -> bool {
        matches!(self, Self::Q8 | Self::Both)
    }
}

fn upload(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.len())?;
    b.write(0, bytes)?;
    Ok(b)
}
fn bytes(b: &DeviceBuffer) -> Result<Vec<u8>> {
    let mut v = vec![0; b.len()];
    b.read(0, &mut v)?;
    Ok(v)
}

struct Outputs {
    res: DeviceBuffer,
    f32: DeviceBuffer,
    q8: DeviceBuffer,
    ds: DeviceBuffer,
}
impl Outputs {
    fn new(ctx: &Context, rows: usize, hidden: usize) -> Result<Self> {
        let n = rows * 4 * hidden;
        let res: Vec<f32> = (0..n)
            .map(|i| {
                if i < 4 * hidden {
                    0.0
                } else {
                    ((i * 13 % 101) as f32 - 50.0) * 0.03125
                }
            })
            .collect();
        Ok(Self {
            res: upload(ctx, bytemuck::cast_slice(&res))?,
            f32: upload(ctx, &vec![0x5a; n * 4])?,
            q8: upload(ctx, &vec![0x5a; n])?,
            ds: upload(ctx, &vec![0x5a; n / 16 * 8])?,
        })
    }
    fn buffers(&self) -> [&DeviceBuffer; 4] {
        [&self.res, &self.f32, &self.q8, &self.ds]
    }
    fn snapshot(&self) -> Result<Vec<Vec<u8>>> {
        self.buffers().into_iter().map(bytes).collect()
    }
}

struct RankData {
    inputs: Vec<DeviceBuffer>,
    inject: DeviceBuffer,
    norm: DeviceBuffer,
    sum: DeviceBuffer,
    fused: Outputs,
    separate: Outputs,
}
impl RankData {
    fn new(ctx: &Context, rows: usize, hidden: usize) -> Result<Self> {
        let inject: Vec<f32> = (0..rows * 4)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.0625)
            .collect();
        let norm: Vec<f32> = (0..4 * hidden)
            .map(|i| 0.75 + (i % 31) as f32 * 0.015625)
            .collect();
        Ok(Self {
            inputs: (0..PAIRS)
                .map(|_| DeviceBuffer::alloc(ctx, rows * hidden * 2))
                .collect::<Result<_>>()?,
            inject: upload(ctx, bytemuck::cast_slice(&inject))?,
            norm: upload(ctx, bytemuck::cast_slice(&norm))?,
            sum: DeviceBuffer::alloc(ctx, rows * hidden * 2)?,
            fused: Outputs::new(ctx, rows, hidden)?,
            separate: Outputs::new(ctx, rows, hidden)?,
        })
    }
    fn update_inputs(&self, rank: usize, rows: usize, hidden: usize, epoch: usize) -> Result<()> {
        for (pair, input) in self.inputs.iter().enumerate() {
            let v: Vec<u16> = (0..rows * hidden)
                .map(|i| {
                    let x = if i < hidden {
                        // Zero signs plus BF16 subnormal sums; keep normalization's
                        // reciprocal finite while exercising gradual underflow.
                        if epoch % 2 == 0 {
                            0.0
                        } else {
                            match i % 4 {
                                1 => {
                                    if rank == 0 {
                                        f32::from_bits(0x00400000)
                                    } else {
                                        f32::from_bits(0x80200000)
                                    }
                                }
                                2 if rank == 0 => -0.0,
                                _ => 0.0,
                            }
                        }
                    } else if i % 17 == 0 {
                        // Half-ULP ties must round to BF16 *before* the HC FMA.
                        if rank == 0 {
                            1.0
                        } else {
                            1.0 / 256.0
                        }
                    } else if i % 17 == 1 {
                        if rank == 0 {
                            -1.0
                        } else {
                            -1.0 / 256.0
                        }
                    } else {
                        let seed = i * (19 + 10 * rank) + 37 * pair + 53 * epoch;
                        ((seed % 257) as f32 - 128.0) * 0.0078125
                    };
                    bf16::from_f32(x).to_bits()
                })
                .collect();
            input.write(0, bytemuck::cast_slice(&v))?;
        }
        Ok(())
    }
}

fn fused(
    ep: &TpRankEndpoints,
    k: &Kernels,
    s: &Stream,
    d: &RankData,
    rows: usize,
    hidden: usize,
    output: Output,
    sync: i32,
    input: u64,
) -> Result<bool> {
    ep.launch_allreduce_hc_combine_norm_q8(
        k,
        s,
        sync,
        input,
        d.inject.ptr(),
        d.fused.res.ptr(),
        if output.norm() { d.norm.ptr() } else { 0 },
        if output.f32() { d.fused.f32.ptr() } else { 0 },
        0,
        if output.q8() { d.fused.q8.ptr() } else { 0 },
        if output.q8() { d.fused.ds.ptr() } else { 0 },
        rows,
        hidden,
        4,
        EPS,
    )
}

fn enqueue(
    ep: &TpRankEndpoints,
    k: &Kernels,
    s: &Stream,
    d: &RankData,
    rows: usize,
    hidden: usize,
    output: Output,
) -> Result<()> {
    ep.launch_begin_step(k, s)?;
    // Each path visits every slot and wraps within the step; they also reuse each
    // other's slots, with different CTA counts but the same state/sequence protocol.
    for (i, input) in d.inputs.iter().enumerate() {
        ensure!(
            fused(ep, k, s, d, rows, hidden, output, i as i32, input.ptr())?,
            "fused dispatch rejected rows={rows}, hidden={hidden}"
        );
    }
    for (i, input) in d.inputs.iter().enumerate() {
        // Exact DirectPush transport, not FP8/DMA and not a serial fused-HC oracle.
        ep.launch_allreduce_bf16(
            k,
            s,
            (PAIRS + i) as i32,
            input.ptr(),
            0,
            0,
            d.sum.ptr(),
            0,
            0,
            0,
            rows,
            hidden,
            EPS,
        )?;
        let mut a = Q4HcArgs {
            res_hc: d.separate.res.ptr(),
            sub_in: d.sum.ptr(),
            inject_w: d.inject.ptr(),
            norm_w: d.norm.ptr(),
            out_f32: if output.f32() {
                d.separate.f32.ptr()
            } else {
                0
            },
            out_q8: if output.q8() { d.separate.q8.ptr() } else { 0 },
            out_ds: if output.q8() { d.separate.ds.ptr() } else { 0 },
            m: rows as i32,
            n_embd: hidden as i32,
            hc: 4,
            flags: 1,
            eps: EPS,
            ..Default::default()
        };
        unsafe {
            k.launch(
                "q4_hc_combine",
                &LaunchConfig::new(
                    [(4 * hidden).div_ceil(256) as u32, rows as u32, 1],
                    [256, 1, 1],
                    s,
                ),
                &mut a,
            )?;
            if output.norm() {
                // This original kernel has __launch_bounds__(640, 2); do not launch it
                // at hidden=4096 despite its broader device-side shape check.
                ensure!(hidden <= 2560);
                k.launch(
                    "q4_hc_norm_q8_v4",
                    &LaunchConfig::new([4, rows as u32, 1], [(hidden / 4) as u32, 1, 1], s),
                    &mut a,
                )?;
            }
        }
    }
    Ok(())
}

fn compare(data: &[RankData; 2], label: &str) -> Result<()> {
    let mut rank0: Option<Vec<Vec<u8>>> = None;
    for (rank, d) in data.iter().enumerate() {
        let got = d.fused.snapshot()?;
        let want = d.separate.snapshot()?;
        for (j, name) in ["residual F32", "norm F32", "Q8 codes", "Q8 scales/sums"]
            .iter()
            .enumerate()
        {
            let mismatch = got[j].iter().zip(&want[j]).position(|(a, b)| a != b);
            assert!(
                mismatch.is_none(),
                "{label}: rank={rank} {name}, first differing byte={mismatch:?}"
            );
            if let Some(ref first) = rank0 {
                assert!(got[j] == first[j], "{label}: ranks differ in {name}");
            }
        }
        rank0 = Some(got);
    }
    Ok(())
}

// Capture rejected calls rather than executing them: a dispatch regression must
// fail an assertion, not launch a null-pointer collective and hang waiting for a peer.
fn rejected(
    ep: &TpRankEndpoints,
    k: &Kernels,
    s: &Stream,
    rows: usize,
    hidden: usize,
    hc: usize,
    out_bf16: u64,
) -> Result<()> {
    let capture = Graph::begin_capture_relaxed(s)?;
    let launched = ep.launch_allreduce_hc_combine_norm_q8(
        k, s, 0, 0, 0, 0, 0, 0, out_bf16, 0, 0, rows, hidden, hc, EPS,
    )?;
    let _graph = capture.end()?;
    assert!(
        !launched,
        "unexpected dispatch rows={rows} hidden={hidden} hc={hc}"
    );
    Ok(())
}

fn check_gates(ep: &TpRankEndpoints, k: &Kernels, s: &Stream) -> Result<()> {
    Env::set("LUNATIC_FUSED_AR_HC", None);
    Env::set("LUNATIC_Q4_FUSED_AR_HC8", None);
    for rows in 1..=9 {
        rejected(ep, k, s, rows, 256, 4, 0)?;
    }
    for rows in 5..=8 {
        let capture = Graph::begin_capture_relaxed(s)?;
        let launched = ep.launch_allreduce_hc_combine_norm_q8(
            k, s, 0, 0, 0, 0, 0, 0, 0, 0, 0, rows, 2048, 4, EPS,
        )?;
        let _graph = capture.end()?;
        assert_eq!(
            launched,
            k.sm == Sm::Sm86
                && k.sm_count >= rows as u32
                && ep.mode == TpTransportMode::HostMappedPush
        );
    }
    for mode in [TpTransportMode::PeerBarPush, TpTransportMode::RdmaProxy] {
        let mut other = ep.clone();
        other.mode = mode;
        rejected(&other, k, s, 8, 2048, 4, 0)?;
    }
    Env::set("LUNATIC_Q4_FUSED_AR_HC8", Some("0"));
    rejected(ep, k, s, 8, 2048, 4, 0)?;
    Env::set("LUNATIC_FUSED_AR_HC", Some("1"));
    for flag in [None, Some("0"), Some("true")] {
        Env::set("LUNATIC_Q4_FUSED_AR_HC8", flag);
        for rows in 5..=8 {
            rejected(ep, k, s, rows, 256, 4, 0)?;
        }
    }
    Env::set("LUNATIC_FUSED_AR_HC", Some("0"));
    Env::set("LUNATIC_Q4_FUSED_AR_HC8", Some("1"));
    for rows in 1..=4 {
        rejected(ep, k, s, rows, 256, 4, 0)?;
    }
    Env::set("LUNATIC_FUSED_AR_HC", Some("1"));
    for (rows, hidden, hc, bf) in [
        (0, 256, 4, 0),
        (9, 256, 4, 0),
        (8, 0, 4, 0),
        (8, 129, 4, 0),
        (8, 4224, 4, 0),
        (8, 256, 3, 0),
        (8, 256, 4, 1),
        (usize::MAX, 256, 4, 0),
    ] {
        rejected(ep, k, s, rows, hidden, hc, bf)?;
    }
    for hidden in [2688, 4096] {
        let capture = Graph::begin_capture_relaxed(s)?;
        let launched = ep.launch_allreduce_hc_combine_norm_q8(
            k, s, 0, 0, 0, 0, 1, 0, 0, 0, 0, 8, hidden, 4, EPS,
        )?;
        let _graph = capture.end()?;
        assert!(
            !launched,
            "norm fusion must not change the reduction tree above hidden=2560"
        );
    }
    let mut small = ep.clone();
    small.slot_stride_elems = 8 * 256 - 1;
    rejected(&small, k, s, 8, 256, 4, 0)?;
    small = ep.clone();
    small.n_ranks = 4;
    rejected(&small, k, s, 8, 256, 4, 0)
}

fn check_abort(ctx: &Context, k: &Kernels, s: &Stream, ep: &TpRankEndpoints) -> Result<()> {
    let (rows, hidden) = (8, 256);
    let d = RankData::new(ctx, rows, hidden)?;
    d.update_inputs(0, rows, hidden, 0)?;
    let before = d.fused.snapshot()?;
    // Isolated local stand-in for a peer: never overwrite a live communicator's flags.
    let state = upload(ctx, &[0; 128])?;
    let inbox = DeviceBuffer::alloc(ctx, TP2_RING_SLOTS * rows * hidden * 2)?;
    let remote_flags = upload(ctx, &[0; TP2_RING_SLOTS * 128])?;
    let aborted_flags = upload(ctx, &[0xff; TP2_RING_SLOTS * 128])?;
    let mut aborted = ep.clone();
    aborted.state_ptr = state.ptr();
    aborted.slot_stride_elems = rows * hidden;
    aborted.remote_inbox_base = inbox.ptr();
    aborted.local_inbox_base = inbox.ptr();
    aborted.remote_flags = remote_flags.ptr();
    aborted.local_flags = aborted_flags.ptr();
    aborted.launch_begin_step(k, s)?;
    // Wrap every slot twice, and also exercise the abort path under graph replay.
    let capture = Graph::begin_capture_relaxed(s)?;
    aborted.launch_begin_step(k, s)?;
    for sync in 0..8 {
        ensure!(fused(
            &aborted,
            k,
            s,
            &d,
            rows,
            hidden,
            Output::Both,
            sync,
            d.inputs[0].ptr()
        )?);
    }
    let graph = capture.end()?.instantiate(0)?;
    for _ in 0..3 {
        graph.launch(s)?;
    }
    s.synchronize()?;
    assert_eq!(
        d.fused.snapshot()?,
        before,
        "abort must leave every HC output untouched"
    );
    let state = bytes(&state)?;
    // Tp2State ABI: step_gen@0, cta_arrive[4]@8, padding@24, cta_done_seq[4]@32.
    assert_eq!(
        &state[8..24],
        &[0; 16],
        "arrival counters must reset after abort"
    );
    assert_eq!(
        &state[32..64],
        &[0xff; 32],
        "abort must fan out to sibling CTAs"
    );
    Ok(())
}

#[test]
#[ignore = "requires two physical CUDA GPUs; run explicitly with an external timeout"]
fn tp2_hc_row_parallel_matches_separate_kernels() -> Result<()> {
    let _env = Env::new();
    ensure!(
        Device::count()? >= 2,
        "requires two physical GPUs (no same-GPU residency shortcut)"
    );
    let dev = [Device::get(0)?, Device::get(1)?];
    let ctx = [Context::primary(&dev[0])?, Context::primary(&dev[1])?];
    let kernels = [
        Kernels::load_auto(&ctx[0], Sm::from_cc(dev[0].compute_capability()?))?,
        Kernels::load_auto(&ctx[1], Sm::from_cc(dev[1].compute_capability()?))?,
    ];
    ensure!(
        kernels.iter().all(|k| k.sm_count >= 8),
        "requires >=8 SMs per GPU"
    );
    let streams = [Stream::new(&ctx[0], 0)?, Stream::new(&ctx[1], 0)?];
    Env::set("LUNATIC_TP_FP8_AR", Some("0"));
    Env::set("LUNATIC_AR_FAST_FENCE", Some("0"));
    Env::set("LUNATIC_TP2_MULTICTA_PUSH", Some("1"));
    let peer = ctx[0].enable_peer_access(&ctx[1])? && ctx[1].enable_peer_access(&ctx[0])?;
    for use_peer in [false, true] {
        if use_peer && !peer {
            eprintln!("PeerBarPush unavailable; HostMappedPush still tested");
            continue;
        }
        let comm = if use_peer {
            Tp2Comm::open_peer_for_test(&ctx[0], &ctx[1], 8, 4096, SYNCS, TpBulkMode::DirectPush)?
        } else {
            Tp2Comm::open_host_for_test(&ctx[0], &ctx[1], 8, 4096, SYNCS, TpBulkMode::DirectPush)?
        };
        check_gates(&comm.endpoints[0], &kernels[0], &streams[0])?;
        // Old-path boundaries plus all new rows, short/partial-warps reduction and production widths.
        for (rows, hidden) in [
            (1, 256),
            (4, 2048),
            (5, 128),
            (5, 2048),
            (6, 2304),
            (7, 2560),
            (8, 2048),
            (8, 2560),
            (8, 4096),
        ] {
            for output in [Output::Combine, Output::F32, Output::Q8, Output::Both] {
                if hidden > 2560 && output.norm() {
                    continue;
                }
                // Prove the HC8 flag is independent of the legacy rows<=4 flag,
                // and exercise the measured geometry with the new flag unset.
                Env::set(
                    "LUNATIC_Q4_FUSED_AR_HC8",
                    if rows >= 5
                        && hidden == 2048
                        && kernels.iter().all(|k| k.sm == Sm::Sm86)
                        && comm.endpoints[0].mode == TpTransportMode::HostMappedPush
                    {
                        None
                    } else {
                        Some("1")
                    },
                );
                Env::set(
                    "LUNATIC_FUSED_AR_HC",
                    Some(if rows <= 4 { "1" } else { "0" }),
                );
                let data = [
                    RankData::new(&ctx[0], rows, hidden)?,
                    RankData::new(&ctx[1], rows, hidden)?,
                ];
                let label =
                    format!("peer={use_peer} rows={rows} hidden={hidden} output={output:?}");
                for epoch in 0..2 {
                    for rank in 0..2 {
                        data[rank].update_inputs(rank, rows, hidden, epoch)?;
                    }
                    // Submit both ranks before synchronizing either stream.
                    for rank in 0..2 {
                        enqueue(
                            &comm.endpoints[rank],
                            &kernels[rank],
                            &streams[rank],
                            &data[rank],
                            rows,
                            hidden,
                            output,
                        )?;
                    }
                    for s in &streams {
                        s.synchronize()?;
                    }
                    compare(&data, &label)?;
                }
                let mut graphs = Vec::new();
                for rank in 0..2 {
                    let capture = Graph::begin_capture_relaxed(&streams[rank])?;
                    enqueue(
                        &comm.endpoints[rank],
                        &kernels[rank],
                        &streams[rank],
                        &data[rank],
                        rows,
                        hidden,
                        output,
                    )?;
                    graphs.push(capture.end()?.instantiate(0)?);
                }
                for epoch in 2..14 {
                    // Change payloads at fixed captured addresses; stale ring data cannot pass
                    // merely because every replay sees the same BF16 inputs.
                    for rank in 0..2 {
                        data[rank].update_inputs(rank, rows, hidden, epoch)?;
                    }
                    for rank in 0..2 {
                        graphs[rank].launch(&streams[rank])?;
                    }
                    for s in &streams {
                        s.synchronize()?;
                    }
                    compare(&data, &label)?;
                }
            }
        }
        check_abort(&ctx[0], &kernels[0], &streams[0], &comm.endpoints[0])?;
    }
    Ok(())
}
