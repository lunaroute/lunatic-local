//! Differential tests for Qwen4's narrowly gated TP1 compact GPU sampler.
//! The oracle is the original dense ink2_sample_rows_f32 specialization.
//! Checked selection, unsafe-row fallback, and original-ID mapping all run on
//! GPU. Host reads only validate results or deliberately poison unsafe packets;
//! no host eligibility decision or candidate-ID mapping feeds sampling.
//! The ignored benchmark times the COMPLETE GPU pipeline, not the older
//! optimistic two-unchecked-selections + sampler estimate, nor end-to-end work.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{AsrOpArgs, Ink2VocabRedArgs};
use cuda::runtime::{
    Context, Device, DeviceBuffer, Event, Graph, Kernels, LaunchConfig, Stream, has_cuda_gpu,
};

const CAP: usize = 64;
const PARTS: usize = 64;
const PART_WIDTH: usize = PARTS * CAP;
const PACKET_STRIDE: usize = 2 * CAP; // 64 value words, then 64 original-ID words.
const SELECT: &str = "tp_vocab_top64_warp";
const CHECKED_SELECT: &str = "tp_vocab_top64_warp_checked";
const SAMPLE: &str = "ink2_sample_rows_f32";
const COMPACT_SAMPLE: &str = "ink2_sample_rows_compact_f32";
const BASE_SEEDS: [u64; 3] = [0, 7_632_647_173_703_958_409, u64::MAX];
// temperature, top_p, min_p; top_k is appended unchanged for BOTH samplers.
const CONFIGS: [[f32; 3]; 8] = [
    [1.0, 1.0, 0.0],
    [0.6, 0.95, 0.0],
    [0.8, 0.90, 0.05],
    [0.35, 0.5, 0.7],
    [1.0, 0.5, 1.0], // Inclusive min_p boundary, including signed-zero maxima.
    [1.0, f32::from_bits(0x3f7fffff), f32::MIN_POSITIVE],
    [1.0e-6, 1.0, 0.0], // Original temperature greedy guard still maps IDs.
    [f32::MAX, 1.0, 1.0],
];

struct Gpu {
    ctx: Context,
    kernels: Kernels,
    stream: Stream,
}

impl Gpu {
    fn new() -> Result<Option<Self>> {
        // Match tp_topk_warp.rs: has_cuda_gpu honors LUNATIC_REQUIRE_GPU=1
        // (panic on missing GPU) and the explicit LUNATIC_FORCE_NO_GPU override.
        // Once available, device/context/module/launch failures must NOT skip.
        if !has_cuda_gpu() {
            eprintln!("skipping compact-sampling differential tests: no CUDA GPU");
            return Ok(None);
        }
        let ordinal = std::env::var("LUNATIC_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let dev = Device::get(ordinal)?;
        let ctx = Context::primary(&dev)?;
        let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
        let stream = Stream::new(&ctx, 0)?;
        Ok(Some(Self {
            ctx,
            kernels,
            stream,
        }))
    }
}

struct Pipeline {
    // Keep all argument pointers alive across the asynchronous launches.
    dense: DeviceBuffer,
    _partial: DeviceBuffer,
    packet: DeviceBuffer,
    flags: DeviceBuffer,
    settings: DeviceBuffer,
    seeds: DeviceBuffer,
    full_out: DeviceBuffer,
    compact_out: DeviceBuffer,
    first: AsrOpArgs,
    second: AsrOpArgs,
    full: Ink2VocabRedArgs,
    compact: Ink2VocabRedArgs,
    rows: usize,
    width: usize,
    valid: usize,
    offset: u32,
}

impl Pipeline {
    fn new(
        gpu: &Gpu,
        input: &[f32],
        rows: usize,
        width: usize,
        valid: usize,
        offset: u32,
    ) -> Result<Self> {
        assert_eq!(input.len(), rows * width);
        assert!((CAP..=width).contains(&valid) && width <= 262_144);
        let vocab = offset.checked_add(valid as u32).unwrap();
        let dense = DeviceBuffer::alloc(&gpu.ctx, input.len() * 4)?;
        dense.write(0, bytemuck::cast_slice(input))?;
        let partial = DeviceBuffer::alloc(&gpu.ctx, rows * PART_WIDTH * 8)?;
        let packet = DeviceBuffer::alloc(&gpu.ctx, rows * PACKET_STRIDE * 4)?;
        packet.write(0, &vec![0xa5; packet.len()])?;
        let flags = DeviceBuffer::alloc(&gpu.ctx, rows * PARTS * 4)?;
        flags.write(0, &vec![0xa5; flags.len()])?;
        let settings = DeviceBuffer::alloc(&gpu.ctx, rows * 16)?;
        let seeds = DeviceBuffer::alloc(&gpu.ctx, rows * 8)?;
        let full_out = DeviceBuffer::alloc(&gpu.ctx, rows * 4)?;
        let compact_out = DeviceBuffer::alloc(&gpu.ctx, rows * 4)?;
        let first = AsrOpArgs {
            b0: dense.ptr(),
            b1: partial.ptr(),
            b2: flags.ptr(),
            a0: width as u32,
            a1: offset,
            a2: vocab,
            ..Default::default()
        };
        let second = AsrOpArgs {
            b0: partial.ptr(),
            b1: packet.ptr(),
            a0: PART_WIDTH as u32,
            a1: offset,
            a2: vocab,
            a3: 1,
            ..Default::default()
        };
        let full = Ink2VocabRedArgs {
            logits: dense.ptr(),
            out_tok: full_out.ptr(),
            temp_ptr: settings.ptr(),
            rng_ptr: seeds.ptr(),
            rows: rows as i32,
            vocab_size: width as i32,
            unpadded_vocab: valid as i32,
            ..Default::default()
        };
        let compact = Ink2VocabRedArgs {
            out_tok: compact_out.ptr(),
            // Keep full logits/geometry for GPU fallback. New entrypoint alone
            // interprets these unused fields as packet, flags, and logical k.
            part_vals: packet.ptr(),
            part_idxs: flags.ptr(),
            ..full
        };
        Ok(Self {
            dense,
            _partial: partial,
            packet,
            flags,
            settings,
            seeds,
            full_out,
            compact_out,
            first,
            second,
            full,
            compact,
            rows,
            width,
            valid,
            offset,
        })
    }

    fn configure(&self, k: usize, cfg: [f32; 3], base_seed: u64) -> Result<()> {
        assert!((2..=CAP).contains(&k));
        let params = vec![[cfg[0], cfg[1], cfg[2], k as f32]; self.rows];
        let seeds: Vec<_> = (0..self.rows)
            .map(|row| cuda::host::inkling_sample_seed(base_seed, row))
            .collect();
        // Both paths use these exact same buffers; neither sampler mutates RNG.
        self.settings.write(0, bytemuck::cast_slice(&params))?;
        self.seeds.write(0, bytemuck::cast_slice(&seeds))?;
        Ok(())
    }

    fn select(&self, gpu: &Gpu, k: usize) -> Result<()> {
        let mut first = AsrOpArgs {
            a4: k as u32,
            ..self.first
        };
        let mut second = AsrOpArgs {
            a4: k as u32,
            ..self.second
        };
        unsafe {
            gpu.kernels.launch(
                CHECKED_SELECT,
                &LaunchConfig::new(
                    [PARTS as u32, self.rows as u32, 1],
                    [256, 1, 1],
                    &gpu.stream,
                ),
                &mut first,
            )?;
            gpu.kernels.launch(
                SELECT,
                &LaunchConfig::new([1, self.rows as u32, 1], [256, 1, 1], &gpu.stream),
                &mut second,
            )?;
        }
        Ok(())
    }

    fn sample(&self, gpu: &Gpu, k: usize, compact: bool) -> Result<()> {
        let mut args = if compact {
            Ink2VocabRedArgs {
                num_parts: k as i32,
                ..self.compact
            }
        } else {
            self.full
        };
        unsafe {
            gpu.kernels.launch(
                if compact { COMPACT_SAMPLE } else { SAMPLE },
                &LaunchConfig::new([self.rows as u32, 1, 1], [256, 1, 1], &gpu.stream),
                &mut args,
            )?;
        }
        Ok(())
    }

    fn read_packet(&self) -> Result<Vec<u32>> {
        let mut words = vec![0u32; self.rows * PACKET_STRIDE];
        self.packet.read(0, bytemuck::cast_slice_mut(&mut words))?;
        Ok(words)
    }

    fn check_flags(&self, input: &[f32]) -> Result<Vec<u32>> {
        let mut flags = vec![u32::MAX; self.rows * PARTS];
        self.flags.read(0, bytemuck::cast_slice_mut(&mut flags))?;
        for row in 0..self.rows {
            for part in 0..PARTS {
                let begin = part * self.width / PARTS;
                let end = ((part + 1) * self.width / PARTS).min(self.valid);
                let expected = (begin..end).any(|col| {
                    let bits = input[row * self.width + col].to_bits();
                    let exponent = bits & 0x7f800000;
                    exponent == 0x7f800000 || (exponent == 0 && bits & 0x007fffff != 0)
                });
                assert_eq!(
                    flags[row * PARTS + part],
                    u32::from(expected),
                    "row={row} partition={part}: eligibility (including losing values, excluding padding)"
                );
            }
        }
        Ok(flags)
    }

    fn check_samples(&self, label: &str) -> Result<()> {
        let mut full = vec![-1i32; self.rows];
        let mut compact = full.clone();
        self.full_out.read(0, bytemuck::cast_slice_mut(&mut full))?;
        self.compact_out
            .read(0, bytemuck::cast_slice_mut(&mut compact))?;
        for row in 0..self.rows {
            assert!(
                (0..self.valid as i32).contains(&full[row]),
                "{label} row={row}: full pick {}",
                full[row]
            );
            // The GPU already mapped the selected rank to the original ID.
            // Nonzero offsets are safe-row-only synthetic vocabulary relabels;
            // the actual TP1 dispatch and all unsafe-row tests use offset zero.
            assert_eq!(
                compact[row] as u32,
                self.offset + full[row] as u32,
                "{label} row={row}: mapped GPU output"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Finite,
    Ties,
    SignedZeros,
    Concentrated,
    ExtremeNegative,
}

fn logits(rows: usize, width: usize, valid: usize, shape: Shape) -> Vec<f32> {
    let mut input = vec![f32::MAX; rows * width];
    // Exceptional padding must neither set flags nor enter selection/sampling.
    let padding = [
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x807fffff),
    ];
    for row in 0..rows {
        for col in valid..width {
            input[row * width + col] = padding[(row + col) % padding.len()];
        }
    }
    for row in 0..rows {
        let values = &mut input[row * width..row * width + valid];
        for (col, value) in values.iter_mut().enumerate() {
            *value = match shape {
                Shape::Finite => {
                    let h = (col as u32).wrapping_mul(2_654_435_761)
                        ^ (row as u32 + 1).wrapping_mul(40_503);
                    ((h % 65_521) as f32 - 32_760.0) / 4096.0 + 0.0001220703125
                }
                Shape::Ties => 0.75,
                Shape::SignedZeros if col < valid / 2 => -1.0,
                Shape::SignedZeros => {
                    if (col + row) % 2 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                Shape::Concentrated => -10.0,
                Shape::ExtremeNegative => -f32::MAX,
            };
        }
        match shape {
            Shape::Finite => {
                values[valid - 1] = 12.0;
                values[valid - 2] = 11.0;
            }
            Shape::Ties => {
                // Keep the cutoff ties close enough to the maximum to be drawn.
                values[valid - 1] = 1.0;
                values[valid - 2] = 0.99;
            }
            Shape::Concentrated => {
                // More than k winners in one partition, with rank != input ID.
                let start = 37 * width / PARTS;
                for i in 0..96 {
                    values[start + i] = 4.0 + ((i * 37 + row * 13) % 96) as f32 / 32.0;
                }
            }
            Shape::SignedZeros => {}
            Shape::ExtremeNegative => {
                values[valid - 17] = -1.0e30; // Inclusive original greedy guard.
                values[valid - 3] = -1.0e30; // Tie must pick the smaller ORIGINAL ID.
            }
        }
    }
    input
}

fn expected_order(input: &[f32], width: usize, valid: usize) -> Vec<Vec<usize>> {
    input
        .chunks_exact(width)
        .map(|row| {
            let mut ids: Vec<_> = (0..valid).collect();
            // Numeric comparison deliberately equates +/-0; retain source bits.
            ids.sort_unstable_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            ids.truncate(CAP);
            ids
        })
        .collect()
}

fn differential(
    gpu: &Gpu,
    rows: usize,
    width: usize,
    valid: usize,
    offset: u32,
    shape: Shape,
    keeps: &[usize],
) -> Result<()> {
    let input = logits(rows, width, valid, shape);
    let order = expected_order(&input, width, valid);
    let pipeline = Pipeline::new(gpu, &input, rows, width, valid, offset)?;
    for &k in keeps {
        pipeline.select(gpu, k)?;
        gpu.stream.synchronize()?;
        let packet = pipeline.read_packet()?;
        pipeline.check_flags(&input)?;
        let label = format!("{shape:?} M={rows} width={width} valid={valid} offset={offset} k={k}");
        for row in 0..rows {
            for rank in 0..CAP {
                let (bits, id) = if rank < k {
                    let col = order[row][rank];
                    (input[row * width + col].to_bits(), offset + col as u32)
                } else {
                    (f32::NEG_INFINITY.to_bits(), u32::MAX)
                };
                let base = row * PACKET_STRIDE;
                assert_eq!(
                    packet[base + rank],
                    bits,
                    "{label} row={row} rank={rank}: value bits"
                );
                assert_eq!(
                    packet[base + CAP + rank],
                    id,
                    "{label} row={row} rank={rank}: global ID/padding"
                );
            }
        }
        for cfg in CONFIGS {
            for seed in BASE_SEEDS {
                pipeline.configure(k, cfg, seed)?;
                // Poison picks so a kernel early-return cannot look like parity.
                pipeline.full_out.write(0, &vec![0xff; rows * 4])?;
                pipeline.compact_out.write(0, &vec![0xff; rows * 4])?;
                pipeline.sample(gpu, k, false)?;
                pipeline.sample(gpu, k, true)?;
                gpu.stream.synchronize()?;
                pipeline.check_samples(&format!("{label} cfg={cfg:?} seed={seed}"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn compact_sampler_matches_tp1_every_k_with_ties_zeros_and_padding() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    let keeps: Vec<_> = (2..=CAP).collect();
    for rows in [1, 8, 16] {
        for shape in [
            Shape::Finite,
            Shape::Ties,
            Shape::SignedZeros,
            Shape::Concentrated,
            Shape::ExtremeNegative,
        ] {
            // Uneven partitions and unaligned dense row strides; large finite
            // padded logits must never enter the retained packet or the sample.
            differential(&gpu, rows, 8193, 8193 - 37, 90_001, shape, &keeps)?;
        }
    }
    Ok(())
}

#[test]
fn compact_sampler_exception_flags_fallback_and_buffer_reuse() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    const WIDTH: usize = 8193;
    const VALID: usize = WIDTH - 37;
    // Both signs of subnormals, infinities and quiet/signaling NaNs. Most of
    // these lose selection: checking only the final packet would be incorrect.
    let exceptions = [
        0x7fc00001, 0x7f800001, 0xffc00001, 0x7f800000, 0xff800000, 1, 0x80000001, 0x007fffff,
        0x807fffff,
    ];
    for rows in [1, 8, 16] {
        let clean = logits(rows, WIDTH, VALID, Shape::Finite);
        let pipeline = Pipeline::new(&gpu, &clean, rows, WIDTH, VALID, 0)?;
        // Alternate exceptional -> clean without clearing flags/packet. Include
        // all-NaN / all--inf rows (dense greedy fallback), and every partition.
        for case in 0..exceptions.len() + 3 {
            for dirty in [true, false] {
                let mut input = clean.clone();
                if dirty {
                    for row in 0..rows {
                        if rows > 1 && (row + case) % 3 == 0 {
                            continue;
                        }
                        let values = &mut input[row * WIDTH..row * WIDTH + VALID];
                        if case < exceptions.len() {
                            let col = (row * 977 + case * 1021) % VALID;
                            values[col] = f32::from_bits(exceptions[case]);
                        } else if case == exceptions.len() {
                            values.fill(f32::NAN);
                        } else if case == exceptions.len() + 1 {
                            values.fill(f32::NEG_INFINITY);
                        } else {
                            for part in 0..PARTS {
                                values[part * WIDTH / PARTS] = f32::from_bits(1);
                            }
                        }
                    }
                }
                pipeline.dense.write(0, bytemuck::cast_slice(&input))?;
                // Cross both selector specializations and shrink reused packets.
                for k in [64, 2, 33, 32, 20] {
                    pipeline.select(&gpu, k)?;
                    gpu.stream.synchronize()?;
                    let flags = pipeline.check_flags(&input)?;
                    let mut packet = pipeline.read_packet()?;
                    for row in 0..rows {
                        if flags[row * PARTS..(row + 1) * PARTS]
                            .iter()
                            .any(|&f| f != 0)
                        {
                            // A flagged row must ignore even a completely invalid
                            // packet. Safe rows in the same launch still compact.
                            packet[row * PACKET_STRIDE..(row + 1) * PACKET_STRIDE].fill(u32::MAX);
                        }
                    }
                    pipeline.packet.write(0, bytemuck::cast_slice(&packet))?;
                    for cfg in [CONFIGS[0], CONFIGS[2], CONFIGS[4], CONFIGS[6]] {
                        for seed in BASE_SEEDS {
                            pipeline.configure(k, cfg, seed)?;
                            pipeline.full_out.write(0, &vec![0xff; rows * 4])?;
                            pipeline.compact_out.write(0, &vec![0xff; rows * 4])?;
                            pipeline.sample(&gpu, k, false)?;
                            pipeline.sample(&gpu, k, true)?;
                            gpu.stream.synchronize()?;
                            pipeline.check_samples(&format!(
                                "fallback/reuse M={rows} case={case} dirty={dirty} k={k} cfg={cfg:?} seed={seed}"))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn compact_sampler_early_exits_do_not_reuse_safe_flags_or_touch_outputs() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    const ROWS: usize = 8;
    const WIDTH: usize = 8193;
    let input = logits(ROWS, WIDTH, WIDTH, Shape::Finite);
    let pipeline = Pipeline::new(&gpu, &input, ROWS, WIDTH, WIDTH, 0)?;
    pipeline.configure(20, CONFIGS[1], BASE_SEEDS[1])?;
    for rejected in 0..4 {
        // Establish safe flags, then reject a first pass before any input load.
        pipeline.select(&gpu, 20)?;
        let mut first = AsrOpArgs {
            a4: 20,
            ..pipeline.first
        };
        let mut block = [256, 1, 1];
        match rejected {
            0 => first.a4 = 65,
            1 => first.a3 = 1,
            2 => first.a0 = 262145,
            _ => block = [128, 1, 1],
        }
        unsafe {
            gpu.kernels.launch(
                CHECKED_SELECT,
                &LaunchConfig::new([PARTS as u32, ROWS as u32, 1], block, &gpu.stream),
                &mut first,
            )?;
        }
        gpu.stream.synchronize()?;
        let mut flags = vec![0u32; ROWS * PARTS];
        pipeline
            .flags
            .read(0, bytemuck::cast_slice_mut(&mut flags))?;
        assert!(
            flags.iter().all(|&flag| flag == 1),
            "rejected launch {rejected}"
        );
        pipeline
            .packet
            .write(0, &vec![0xff; pipeline.packet.len()])?;
        pipeline.sample(&gpu, 20, false)?;
        pipeline.sample(&gpu, 20, true)?;
        gpu.stream.synchronize()?;
        pipeline.check_samples("rejected selector falls back, not stale safe packet")?;
    }
    // Original row/empty-vocabulary exits occur BEFORE metadata dereference and
    // do not write an output. Null metadata here catches accidental movement.
    for kernel in [SAMPLE, COMPACT_SAMPLE] {
        for empty_rows in [false, true] {
            pipeline.compact_out.write(0, &vec![0xa5; ROWS * 4])?;
            let mut args = Ink2VocabRedArgs {
                rows: if empty_rows { 0 } else { ROWS as i32 },
                unpadded_vocab: if empty_rows { WIDTH as i32 } else { 0 },
                out_tok: pipeline.compact_out.ptr(),
                ..Default::default()
            };
            unsafe {
                gpu.kernels.launch(
                    kernel,
                    &LaunchConfig::new([ROWS as u32, 1, 1], [256, 1, 1], &gpu.stream),
                    &mut args,
                )?;
            }
            gpu.stream.synchronize()?;
            let mut output = vec![0u8; ROWS * 4];
            pipeline.compact_out.read(0, &mut output)?;
            assert!(
                output.iter().all(|&v| v == 0xa5),
                "{kernel} empty_rows={empty_rows}"
            );
        }
    }
    Ok(())
}

#[test]
fn compact_sampler_filter_boundaries_and_extreme_arithmetic() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    const WIDTH: usize = 65536;
    for rows in [1, 8, 16] {
        let mut input = vec![-20.0f32; rows * WIDTH];
        let pipeline = Pipeline::new(&gpu, &input, rows, WIDTH, WIDTH, 0)?;
        for extreme in [false, true] {
            for row in 0..rows {
                let values = &mut input[row * WIDTH..(row + 1) * WIDTH];
                values.fill(if extreme { -f32::MAX } else { -20.0 });
                for rank in 0..64 {
                    // Reversed, nontrivial original IDs. Neighboring cutoff
                    // floats exercise logf rounding and inclusive admission.
                    values[WIDTH - 19 - rank * 37] = if extreme {
                        f32::from_bits(f32::MAX.to_bits() - rank as u32)
                    } else if rank < 2 {
                        if rank == row % 2 { -0.0 } else { 0.0 }
                    } else {
                        -f32::from_bits(std::f32::consts::LN_2.to_bits() + (rank % 3) as u32 - 1)
                    };
                }
            }
            pipeline.dense.write(0, bytemuck::cast_slice(&input))?;
            for k in [2, 20, 32, 33, 64] {
                pipeline.select(&gpu, k)?;
                gpu.stream.synchronize()?;
                pipeline.check_flags(&input)?;
                for p in [
                    f32::from_bits(0x3effffff),
                    0.5,
                    f32::from_bits(0x3f000001),
                    1.0,
                ] {
                    for min_p in [
                        f32::from_bits(0x3effffff),
                        0.5,
                        f32::from_bits(0x3f000001),
                        1.0,
                    ] {
                        for seed in BASE_SEEDS {
                            pipeline.configure(k, [1.0, p, min_p], seed)?;
                            pipeline.sample(&gpu, k, false)?;
                            pipeline.sample(&gpu, k, true)?;
                            gpu.stream.synchronize()?;
                            pipeline.check_samples(&format!(
                                "boundaries M={rows} extreme={extreme} k={k} p={p} min_p={min_p} seed={seed}"))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn compact_sampler_matches_tp1_at_qwen4_vocab() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    for rows in [1, 8, 16] {
        differential(
            &gpu,
            rows,
            248_320,
            248_320,
            0,
            Shape::Finite,
            &[20, 40, 64],
        )?;
    }
    Ok(())
}

#[test]
fn compact_sampler_graph_replay_refreshes_flags_and_ids() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    for (width, valid) in [(248320, 248320), (65537, 65536)] {
        let rows = 8;
        let initial = logits(rows, width, valid, Shape::Ties);
        let pipe = Pipeline::new(&gpu, &initial, rows, width, valid, 0)?;
        for k in [20, 40, 64] {
            pipe.configure(k, CONFIGS[1], BASE_SEEDS[0])?;
            pipe.sample(&gpu, k, false)?;
            pipe.select(&gpu, k)?;
            pipe.sample(&gpu, k, true)?;
            gpu.stream.synchronize()?;
            let capture = Graph::begin_capture_relaxed(&gpu.stream)?;
            pipe.sample(&gpu, k, false)?;
            pipe.select(&gpu, k)?;
            pipe.sample(&gpu, k, true)?;
            let graph = capture.end()?.instantiate(0)?;
            for replay in 0..4 {
                let mut input = initial.clone();
                if replay % 2 == 1 {
                    for (row, value) in [
                        f32::NAN,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::from_bits(1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        input[row * width + valid - 17] = value;
                    }
                }
                // Padding must stay irrelevant even when it contains NaNs.
                for row in 0..rows {
                    input[row * width + valid..(row + 1) * width].fill(f32::NAN);
                }
                pipe.dense.write(0, bytemuck::cast_slice(&input))?;
                pipe.flags.write(0, &vec![0xa5; pipe.flags.len()])?;
                pipe.configure(k, CONFIGS[replay], BASE_SEEDS[replay % BASE_SEEDS.len()])?;
                graph.launch(&gpu.stream)?;
                gpu.stream.synchronize()?;
                pipe.check_flags(&input)?;
                pipe.check_samples(&format!("graph width={width} k={k} replay={replay}"))?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual COMPLETE GPU pipeline microbenchmark; not end-to-end; run with --ignored --nocapture"]
fn compact_sampler_event_microbench_complete_pipeline() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    const V: usize = 248_320;
    const REPS: usize = 200;
    eprintln!(
        "COMPLETE GPU PIPELINE: checked selection + second selection + eligibility/fallback + sampling + GPU ID mapping. Unlike the older optimistic component estimate, all GPU stages are timed. Allocations, transfers, CPU validation and engine overhead excluded; NOT end-to-end or a production performance claim."
    );
    for rows in [1, 8] {
        let input = logits(rows, V, V, Shape::Finite);
        let pipeline = Pipeline::new(&gpu, &input, rows, V, V, 0)?;
        for k in [20, 40, 64] {
            pipeline.configure(k, [0.6, 0.95, 0.0], BASE_SEEDS[1])?;
            // Warm BOTH paths and check mapped outputs outside event regions.
            for _ in 0..8 {
                pipeline.sample(&gpu, k, false)?;
                pipeline.select(&gpu, k)?;
                pipeline.sample(&gpu, k, true)?;
            }
            gpu.stream.synchronize()?;
            pipeline.check_flags(&input)?;
            pipeline.check_samples("benchmark warmup")?;
            for compact in [false, true] {
                let start = Event::new_timed(&gpu.ctx)?;
                let end = Event::new_timed(&gpu.ctx)?;
                start.record(&gpu.stream)?;
                for _ in 0..REPS {
                    if compact {
                        // Time BOTH passes each iteration, not a cached packet.
                        pipeline.select(&gpu, k)?;
                    }
                    pipeline.sample(&gpu, k, compact)?;
                }
                end.record(&gpu.stream)?;
                end.synchronize()?;
                let us = end.elapsed_ms(&start)? * 1000.0 / REPS as f32;
                let path = if compact {
                    "checked selection + selection + eligibility/sampling/GPU ID mapping"
                } else {
                    "full TP1 GPU sampler"
                };
                eprintln!(
                    "COMPLETE GPU PIPELINE V={V} M={rows} k={k}: {path}: {us:.3} us/iteration"
                );
            }
        }
    }
    Ok(())
}
