//! Bitwise parity and component timings for exact Qwen4 TP1 M8 kernels.
//! Run the ignored event benchmark alone, with --test-threads=1 --nocapture.
//! Timings are warm-cache direct launches, not end-to-end or promotion evidence.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{KernelArgs, Q4HcArgs, QscLinearArgs};
use cuda::runtime::{
    Context, Device, DeviceBuffer, Event, Graph, Kernels, LaunchConfig, Sm, Stream, has_cuda_gpu,
};
use half::f16;

const M: usize = 8;
const K: usize = 2048;
const N: usize = 12288;
const E: usize = 2048;
const HC: usize = 4;
const LR: usize = 256;
const Q5_OLD: &str = "qsc_gemv_q5k_m8_coal";
const Q5_NEW: [&str; 1] = ["qsc_gemv_q5k_m8_k2048_coal"];
const HC_OLD: &str = "q4_hc_up_mix_q6k_m8";
const HC_NEW: [&str; 1] = ["q4_hc_up_mix_q6k_m8_exact"];
const GUARD: usize = 64;

fn gpu() -> Result<Option<(Context, Stream, Kernels)>> {
    if !has_cuda_gpu() {
        // Also reject FORCE_NO_GPU + REQUIRE_GPU, rather than silently succeeding.
        assert_ne!(
            std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref(),
            Some("1"),
            "CUDA required but unavailable/disabled"
        );
        eprintln!("skipping M8 exact experiment: no CUDA GPU");
        return Ok(None);
    }
    let ordinal = std::env::var("LUNATIC_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let dev = Device::get(ordinal)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    Ok(Some((ctx, stream, kernels)))
}

fn upload(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.len())?;
    b.write(0, bytes)?;
    Ok(b)
}

// Deterministic non-cryptographic fixture bytes; exercise every packed bit plane.
fn bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            match i % 19 {
                0 => 0,
                1 => 255,
                2 => 0x55,
                3 => 0xaa,
                _ => (x >> 24) as u8,
            }
        })
        .collect()
}

fn half_at(p: &mut [u8], off: usize, value: f32) {
    p[off..off + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}

// Finite values around BF16 boundaries, cancellation, signed zero, large and tiny
// magnitudes. Case 2 additionally exercises all-zero activation/output warps.
fn finite(i: usize, case: usize) -> f32 {
    match case {
        0 => ((i * 37 % 1009) as f32 - 504.0) / 127.0,
        1 => [
            0.0,
            -0.0,
            1.00390625,
            -1.00390625,
            1.0039064,
            -1.0039064,
            128.0,
            -128.0,
            0.0000009536743,
            -0.0000009536743,
            1.0e-24,
            -1.0e-24,
            0.5,
            -0.5,
            31.875,
            -31.875,
        ][(i ^ (i / 32)) % 16],
        _ => 0.0,
    }
}

struct Output {
    buffer: DeviceBuffer,
    len: usize,
}
impl Output {
    fn new(ctx: &Context, len: usize) -> Result<Self> {
        Ok(Self {
            buffer: DeviceBuffer::alloc(ctx, len + GUARD)?,
            len,
        })
    }
    fn poison(&self, byte: u8) -> Result<()> {
        self.buffer.write(0, &vec![byte; self.len + GUARD])
    }
    fn snapshot(&self, enabled: bool, byte: u8) -> Result<Vec<u8>> {
        let mut data = vec![0; self.len + GUARD];
        self.buffer.read(0, &mut data)?;
        let untouched = if enabled { self.len } else { 0 };
        assert!(
            data[untouched..].iter().all(|&v| v == byte),
            "output guard/disabled output overwritten"
        );
        data.truncate(if enabled { self.len } else { 0 });
        Ok(data)
    }
}

struct Experiment<A> {
    // Retain all allocations referenced by args for the entire experiment.
    _inputs: Vec<DeviceBuffer>,
    args: A,
    outputs: Vec<Output>,
    grid: [u32; 3],
    block: [u32; 3],
}
impl<A: KernelArgs> Experiment<A> {
    fn launch(&self, name: &str, kernels: &Kernels, stream: &Stream) -> Result<()> {
        let mut args = self.args;
        unsafe {
            kernels.launch(
                name,
                &LaunchConfig::new(self.grid, self.block, stream),
                &mut args,
            )?;
        }
        Ok(())
    }
    fn run(
        &self,
        name: &str,
        kernels: &Kernels,
        stream: &Stream,
        enabled: &[bool],
        poison: u8,
    ) -> Result<Vec<Vec<u8>>> {
        assert_eq!(enabled.len(), self.outputs.len());
        for o in &self.outputs {
            o.poison(poison)?;
        }
        self.launch(name, kernels, stream)?;
        stream.synchronize()?;
        self.outputs
            .iter()
            .zip(enabled)
            .map(|(o, &on)| o.snapshot(on, poison))
            .collect()
    }
    fn differential(
        &self,
        old: &str,
        new: &str,
        kernels: &Kernels,
        stream: &Stream,
        enabled: &[bool],
        label: &str,
    ) -> Result<()> {
        // Different poison prevents two missing stores from falsely passing.
        let expected = self.run(old, kernels, stream, enabled, 0xa5)?;
        let actual = self.run(new, kernels, stream, enabled, 0x5a)?;
        for (rep, (a, b)) in expected.iter().zip(&actual).enumerate() {
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                panic!(
                    "{label} {old} vs {new}, representation {rep}, byte {i}: {:02x} != {:02x}",
                    a[i], b[i]
                );
            }
        }
        Ok(())
    }
}

fn q5(ctx: &Context, case: usize) -> Result<Experiment<QscLinearArgs>> {
    let blocks = N * K / 256;
    let codes = upload(ctx, &bytes(blocks * 160, 0x5123 + case as u32))?;
    let mut params = bytes(blocks * 16, 0x9137);
    for b in 0..blocks {
        let d = [
            0.0,
            1.0 / 1024.0,
            -1.0 / 64.0,
            0.5,
            65504.0,
            1.0 / 16777216.0,
        ][b % 6];
        half_at(&mut params, b * 16, d);
        half_at(&mut params, b * 16 + 2, [0.0, 0.03125, -0.0625, 0.5][b % 4]);
    }
    let params = upload(ctx, &params)?;
    let mut x = vec![0i8; M * K];
    let mut ds = vec![[0.0f32; 2]; M * K / 16];
    for p in 0..M {
        for b in 0..K / 32 {
            // Equal d in each pair of 16s, as produced by qsc_quant_x_q8_1_16.
            let d = if case == 2 || p == 0 {
                0.0
            } else {
                [1.0 / 128.0, 1.0 / 65536.0, 32.0, 1.0e-24][(b + p) % 4]
            };
            for j in 0..32 {
                x[p * K + b * 32 + j] = if d == 0.0 {
                    0
                } else if case == 1 {
                    [-127, 127, -1, 1, 0, 126, -126, 0][(j + b + p) % 8]
                } else {
                    (((j * 71 + b * 13 + p * 19) % 255) as i16 - 127) as i8
                };
            }
            for half in 0..2 {
                let off = p * K + b * 32 + half * 16;
                let sum: i32 = x[off..off + 16].iter().map(|&v| v as i32).sum();
                ds[p * (K / 16) + b * 2 + half] = [d, d * sum as f32];
            }
        }
    }
    let x = upload(ctx, bytemuck::cast_slice(&x))?;
    let ds = upload(ctx, bytemuck::cast_slice(&ds))?;
    let scale = upload(ctx, bytemuck::bytes_of(&1.0f32))?;
    let output = Output::new(ctx, M * N * 4)?;
    let args = QscLinearArgs {
        codes: codes.ptr(),
        params: params.ptr(),
        x: x.ptr(),
        x_q8_ds: ds.ptr(),
        out: output.buffer.ptr(),
        m: M as i32,
        n: N as i32,
        k: K as i32,
        fmt: 6,
        mode: 1,
        x_is_q8: 1,
        ..Default::default()
    };
    Ok(Experiment {
        _inputs: vec![codes, params, x, ds, scale],
        args,
        outputs: vec![output],
        grid: [(N / 4) as u32, 1, 1],
        block: [128, 1, 1],
    })
}

fn hc(ctx: &Context, case: usize) -> Result<Experiment<Q4HcArgs>> {
    let rows = HC * E;
    let codes = upload(ctx, &bytes(rows * 192, 0x6123 + case as u32))?;
    let mut params = bytes(rows * 18, 0x1713);
    for r in 0..rows {
        half_at(
            &mut params,
            r * 18 + 16,
            [0.0, 1.0 / 1024.0, -1.0 / 64.0, 0.5, 1.0 / 16777216.0][r % 5],
        );
    }
    let params = upload(ctx, &params)?;
    // Real down-projection stride includes the four injection columns.
    let stride = LR + HC;
    let lo: Vec<f32> = (0..M * stride).map(|i| finite(i, case)).collect();
    let res: Vec<f32> = (0..M * HC * E)
        .map(|i| {
            let v = finite(i, case);
            if case == 1 && i % E < 32 {
                v * 65536.0
            } else {
                v
            }
        })
        .collect();
    let lo = upload(ctx, bytemuck::cast_slice(&lo))?;
    let res = upload(ctx, bytemuck::cast_slice(&res))?;
    let scale = upload(ctx, bytemuck::bytes_of(&1.0f32))?;
    let outputs = [M * E * 4, M * E * 2, M * E, M * (E / 16) * 8]
        .into_iter()
        .map(|len| Output::new(ctx, len))
        .collect::<Result<Vec<_>>>()?;
    let args = Q4HcArgs {
        tokens: codes.ptr(),
        embed_w: params.ptr(),
        sub_in: lo.ptr(),
        res_hc: res.ptr(),
        out_f32: outputs[0].buffer.ptr(),
        out_bf16: outputs[1].buffer.ptr(),
        out_q8: outputs[2].buffer.ptr(),
        out_ds: outputs[3].buffer.ptr(),
        m: M as i32,
        n_embd: E as i32,
        hc: HC as i32,
        low_rank: LR as i32,
        stride: stride as i32,
        inv_hc: 0.25,
        ..Default::default()
    };
    Ok(Experiment {
        _inputs: vec![codes, params, lo, res, scale],
        args,
        outputs,
        grid: [64, 1, 1],
        block: [256, 1, 1],
    })
}

fn set_scale<A>(exp: &Experiment<A>, scale: Option<f32>) -> Result<u64> {
    let buf = exp._inputs.last().unwrap();
    if let Some(value) = scale {
        buf.write(0, bytemuck::bytes_of(&value))?;
        Ok(buf.ptr())
    } else {
        Ok(0)
    }
}

#[test]
fn q5k_m8_k2048_exact_bitwise() -> Result<()> {
    let Some((ctx, stream, kernels)) = gpu()? else {
        return Ok(());
    };
    for case in 0..3 {
        let mut exp = q5(&ctx, case)?;
        for scale in [
            None,
            Some(1.0),
            Some(0.0),
            Some(-0.03125),
            Some(1.0 / 256.0),
        ] {
            exp.args.tensor_sc = set_scale(&exp, scale)?;
            for (mode, cap, unpadded) in [
                (0, 0.0, 0),
                (1, 0.0, 0),
                (1, 0.0, N - 3),
                (2, 30.0, 0),
                (2, 30.0, N - 3),
                (2, 0.0, 0),
            ] {
                exp.args.mode = mode;
                exp.args.softcap = cap;
                exp.args.unpadded_n = unpadded as i32;
                exp.outputs[0].len = M * N * if mode == 0 { 2 } else { 4 };
                for name in Q5_NEW {
                    exp.differential(
                        Q5_OLD,
                        name,
                        &kernels,
                        &stream,
                        &[true],
                        &format!(
                            "case={case} scale={scale:?} mode={mode} cap={cap} unpadded={unpadded}"
                        ),
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn hc_q6k_m8_exact_bitwise_all_outputs() -> Result<()> {
    let Some((ctx, stream, kernels)) = gpu()? else {
        return Ok(());
    };
    for case in 0..3 {
        let mut exp = hc(&ctx, case)?;
        for scale in [
            None,
            Some(1.0),
            Some(0.0),
            Some(-0.03125),
            Some(1.0 / 256.0),
        ] {
            exp.args.norm_w = set_scale(&exp, scale)?;
            // All nonempty combinations of f32, BF16 and paired Q8 + float2(d,s).
            for mask in 1..8 {
                let enabled = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 4 != 0];
                let ptr = |i: usize| {
                    if enabled[i] {
                        exp.outputs[i].buffer.ptr()
                    } else {
                        0
                    }
                };
                exp.args.out_f32 = ptr(0);
                exp.args.out_bf16 = ptr(1);
                exp.args.out_q8 = ptr(2);
                exp.args.out_ds = ptr(3);
                for name in HC_NEW {
                    exp.differential(
                        HC_OLD,
                        name,
                        &kernels,
                        &stream,
                        &enabled,
                        &format!("case={case} scale={scale:?} output-mask={mask}"),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn graph_replay<A: KernelArgs>(
    exp: &Experiment<A>,
    old: &str,
    new: &str,
    kernels: &Kernels,
    stream: &Stream,
    enabled: &[bool],
    change: impl Fn(usize) -> Result<()>,
) -> Result<()> {
    exp.launch(new, kernels, stream)?;
    stream.synchronize()?;
    let capture = Graph::begin_capture_relaxed(stream)?;
    exp.launch(new, kernels, stream)?;
    let graph = capture.end()?.instantiate(0)?;
    for replay in 0..4 {
        change(replay)?;
        let expected = exp.run(old, kernels, stream, enabled, 0xa5)?;
        for out in &exp.outputs {
            out.poison(0x5a)?;
        }
        graph.launch(stream)?;
        stream.synchronize()?;
        for ((out, &on), want) in exp.outputs.iter().zip(enabled).zip(&expected) {
            assert_eq!(
                &out.snapshot(on, 0x5a)?,
                want,
                "{new} graph replay {replay}"
            );
        }
    }
    Ok(())
}

#[test]
fn exact_m8_graph_replays_read_updated_inputs() -> Result<()> {
    let Some((ctx, stream, kernels)) = gpu()? else {
        return Ok(());
    };
    let q = q5(&ctx, 0)?;
    let x = q._inputs.iter().find(|b| b.ptr() == q.args.x).unwrap();
    let ds = q
        ._inputs
        .iter()
        .find(|b| b.ptr() == q.args.x_q8_ds)
        .unwrap();
    graph_replay(
        &q,
        Q5_OLD,
        Q5_NEW[0],
        &kernels,
        &stream,
        &[true],
        |replay| {
            let value = [0i8, -127, 7, 63][replay];
            x.write(0, bytemuck::cast_slice(&vec![value; M * K]))?;
            ds.write(
                0,
                bytemuck::cast_slice(&vec![[0.125f32, 2.0 * value as f32]; M * K / 16]),
            )
        },
    )?;
    let h = hc(&ctx, 0)?;
    let lo = h._inputs.iter().find(|b| b.ptr() == h.args.sub_in).unwrap();
    graph_replay(
        &h,
        HC_OLD,
        HC_NEW[0],
        &kernels,
        &stream,
        &[true; 4],
        |replay| {
            let input: Vec<f32> = (0..M * (LR + HC))
                .map(|i| finite(i + replay * 17, replay))
                .collect();
            lo.write(0, bytemuck::cast_slice(&input))
        },
    )?;
    Ok(())
}

#[test]
fn exact_exports_reject_incompatible_shapes_without_writes() -> Result<()> {
    let Some((ctx, stream, kernels)) = gpu()? else {
        return Ok(());
    };
    let mut q = q5(&ctx, 0)?;
    let good = q.args;
    for (m, n, k, fmt, x_is_q8) in [
        (0, N, K, 6, 1),
        (7, N, K, 6, 1),
        (9, N, K, 6, 1),
        (8, N - 4, K, 6, 1),
        (8, N, 1024, 6, 1),
        (8, N, 4096, 6, 1),
        (8, N, K, 5, 1),
        (8, N, K, 6, 0),
    ] {
        q.args = QscLinearArgs {
            m,
            n: n as i32,
            k: k as i32,
            fmt,
            x_is_q8,
            ..good
        };
        for name in Q5_NEW {
            q.run(name, &kernels, &stream, &[false], 0xa5)?;
        }
    }
    let mut h = hc(&ctx, 0)?;
    for m in [0, 1, 7, 9, 16] {
        h.args.m = m;
        for name in HC_NEW {
            h.run(name, &kernels, &stream, &[false; 4], 0xa5)?;
        }
    }
    Ok(())
}

fn bench<A: KernelArgs>(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    exp: &Experiment<A>,
    names: &[&str],
    enabled: &[bool],
    label: &str,
) -> Result<()> {
    const WARMUP: usize = 40;
    const REPEATS: usize = 10;
    const ITERS: usize = 200;
    for &name in &names[1..] {
        exp.differential(names[0], name, kernels, stream, enabled, label)?;
    }
    for _ in 0..WARMUP {
        for &name in names {
            exp.launch(name, kernels, stream)?;
        }
    }
    stream.synchronize()?;
    let start = Event::new_timed(ctx)?;
    let stop = Event::new_timed(ctx)?;
    let mut samples = vec![Vec::new(); names.len()];
    // Paired AB/BA controls: baseline is remeasured for each variant in every
    // round. No device allocations, copies or correctness checks in event ranges.
    // Direct-launch timing can include host submission gaps; inspect that floor
    // before interpreting small differences as kernel speedups.
    for round in 0..REPEATS {
        for variant in 1..names.len() {
            let order = if round % 2 == 0 {
                [0, variant]
            } else {
                [variant, 0]
            };
            let mut pair = [0.0f32; 2];
            for idx in order {
                start.record(stream)?;
                for _ in 0..ITERS {
                    exp.launch(names[idx], kernels, stream)?;
                }
                stop.record(stream)?;
                stop.synchronize()?;
                let us = stop.elapsed_ms(&start)? * 1000.0 / ITERS as f32;
                samples[idx].push(us);
                pair[usize::from(idx != 0)] = us;
            }
            eprintln!(
                "{label} round={round} variant={} control_us={:.3} candidate_us={:.3} ratio={:.4}",
                names[variant],
                pair[0],
                pair[1],
                pair[1] / pair[0]
            );
        }
    }
    for (&name, times) in names.iter().zip(&mut samples) {
        times.sort_by(f32::total_cmp);
        eprintln!(
            "{label} {name}: min/median/max={:.3}/{:.3}/{:.3} us ({} samples, {ITERS} launches/sample)",
            times[0],
            times[times.len() / 2],
            times[times.len() - 1],
            times.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "serial CUDA-event microbench; parent controls GPU scheduling and promotion"]
fn tp1_m8_exact_cuda_event_microbench() -> Result<()> {
    let Some((ctx, stream, kernels)) = gpu()? else {
        return Ok(());
    };
    let mut q = q5(&ctx, 0)?;
    q.args.tensor_sc = set_scale(&q, Some(1.0 / 256.0))?;
    q.args.mode = 0; // Benchmark the BF16 projection destination.
    q.outputs[0].len = M * N * 2;
    bench(
        &ctx,
        &stream,
        &kernels,
        &q,
        &[Q5_OLD, Q5_NEW[0]],
        &[true],
        "Q5K N12288 K2048 M8 grid3072 block128 BF16",
    )?;
    q.args.mode = 1; // Actual Qwen4 fused GDN QKV+gate destination is F32.
    q.outputs[0].len = M * N * 4;
    bench(
        &ctx,
        &stream,
        &kernels,
        &q,
        &[Q5_OLD, Q5_NEW[0]],
        &[true],
        "Q5K N12288 K2048 M8 grid3072 block128 F32",
    )?;
    let mut h = hc(&ctx, 0)?;
    h.args.norm_w = set_scale(&h, Some(1.0 / 256.0))?;
    h.args.out_f32 = 0; // Benchmark BF16 and Q8 + float2(d,s), without optional f32.
    bench(
        &ctx,
        &stream,
        &kernels,
        &h,
        &[HC_OLD, HC_NEW[0]],
        &[false, true, true, true],
        "HC Q6K E2048 HC4 LR256 M8 grid64 block256",
    )?;
    Ok(())
}
