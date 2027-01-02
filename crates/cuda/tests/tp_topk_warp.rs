//! Exact warp-selector parity, including each intermediate packet, not just the
//! final IDs. Requires tp_topk_warp.cu to be included in the embedded cubins.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::AsrOpArgs;
use cuda::runtime::{
    cubin_kernel_names, has_cuda_gpu, Context, Device, DeviceBuffer, Event, Kernels, LaunchConfig,
    Stream,
};

const K: usize = 64;
const PARTS: usize = 64;
const WIDTH2: usize = PARTS * K;
const OLD: &str = "tp_vocab_top64";
const NEW: &str = "tp_vocab_top64_warp";
const INVALID: (u32, u32) = (0xff800000, u32::MAX);
const KEEPS: [u32; 12] = [0, 1, 2, 8, 16, 20, 31, 32, 33, 40, 63, 64];

// Integer-only oracle: host FTZ and float sorting must not hide device errors.
// Both zero signs compare equal, but the selected input's bits are retained.
fn key(bits: u32) -> u32 {
    if bits & 0x7fffffff == 0 {
        0x80000000
    } else if bits >> 31 != 0 {
        !bits
    } else {
        bits ^ 0x80000000
    }
}

fn topk(input: impl IntoIterator<Item = (u32, u32)>, vocab: u32, keep: u32) -> Vec<(u32, u32)> {
    let mut items: Vec<_> = input
        .into_iter()
        .filter(|&(bits, id)| bits & 0x7f800000 != 0x7f800000 && id < vocab)
        .collect();
    items.sort_unstable_by(|&(a, ai), &(b, bi)| key(b).cmp(&key(a)).then(ai.cmp(&bi)));
    items.truncate(if keep == 0 { K } else { keep as usize });
    items.resize(K, INVALID);
    items
}

fn put_packet(output: &mut [u32], width: usize, start: usize, packet: &[(u32, u32)]) {
    for (rank, &(bits, id)) in packet.iter().enumerate() {
        output[start + rank] = bits;
        output[width + start + rank] = id;
    }
}

fn assert_words(actual: &[u32], expected: &[u32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual, expected,
            "{label}: word {i}, actual={actual:#010x}, expected={expected:#010x}"
        );
    }
}

fn random_bits(len: usize, mut state: u64) -> Vec<u32> {
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32 // Includes subnormals and nonfinite bit patterns.
        })
        .collect()
}

struct Gpu {
    ctx: Context,
    kernels: Kernels,
    stream: Stream,
}

impl Gpu {
    fn new() -> Result<Option<Self>> {
        if !has_cuda_gpu() {
            eprintln!("skipping experimental warp top-k: no CUDA GPU");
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

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        name: &str,
        input: &[u32],
        rows: usize,
        width: usize,
        offset: u32,
        vocab: u32,
        mode: u32,
        keep: u32,
    ) -> Result<Vec<u32>> {
        assert_eq!(input.len(), rows * width * if mode == 0 { 1 } else { 2 });
        let parts = if mode == 0 { PARTS } else { 1 };
        let words = rows * parts * K * 2;
        let dense = DeviceBuffer::alloc(&self.ctx, (input.len() * 4).max(4))?;
        if !input.is_empty() {
            dense.write(0, bytemuck::cast_slice(input))?;
        }
        // Poison all output slots and guard both ends of the destination.
        let output = DeviceBuffer::alloc(&self.ctx, (words + 32) * 4)?;
        output.write(0, &vec![0xa5; (words + 32) * 4])?;
        let mut args = AsrOpArgs {
            b0: dense.ptr(),
            b1: output.ptr() + 16 * 4,
            a0: width as u32,
            a1: offset,
            a2: vocab,
            a3: mode,
            a4: keep,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                name,
                &LaunchConfig::new([parts as u32, rows as u32, 1], [256, 1, 1], &self.stream),
                &mut args,
            )?;
        }
        self.stream.synchronize()?;
        let mut result = vec![0u32; words + 32];
        output.read(0, bytemuck::cast_slice_mut(&mut result))?;
        assert!(
            result[..16]
                .iter()
                .chain(&result[16 + words..])
                .all(|&x| x == 0xa5a5a5a5),
            "{name} mode={mode}: output guard overwritten"
        );
        Ok(result[16..16 + words].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_dense(
        &self,
        input: &[u32],
        rows: usize,
        width: usize,
        offset: u32,
        vocab: u32,
        keep: u32,
    ) -> Result<()> {
        assert!(width <= 262144);
        assert_eq!(input.len(), rows * width);
        let mut expected1 = vec![0; rows * WIDTH2 * 2];
        let mut expected2 = vec![0; rows * K * 2];
        for row in 0..rows {
            let candidates = |begin: usize, end: usize| {
                (begin..end).filter_map(|c| {
                    offset
                        .checked_add(c as u32)
                        .map(|id| (input[row * width + c], id))
                })
            };
            for part in 0..PARTS {
                let packet = topk(
                    candidates(part * width / PARTS, (part + 1) * width / PARTS),
                    vocab,
                    keep,
                );
                put_packet(
                    &mut expected1[row * WIDTH2 * 2..(row + 1) * WIDTH2 * 2],
                    WIDTH2,
                    part * K,
                    &packet,
                );
            }
            let packet = topk(candidates(0, width), vocab, keep);
            put_packet(
                &mut expected2[row * K * 2..(row + 1) * K * 2],
                K,
                0,
                &packet,
            );
        }
        let mut old: Option<(Vec<u32>, Vec<u32>)> = None;
        for name in [OLD, NEW] {
            let first = self.run(name, input, rows, width, offset, vocab, 0, keep)?;
            let second = self.run(name, &first, rows, WIDTH2, offset, vocab, 1, keep)?;
            let label =
                format!("{name} width={width} rows={rows} k={keep} offset={offset} vocab={vocab}");
            assert_words(&first, &expected1, &format!("{label} pass 1 vs CPU"));
            assert_words(&second, &expected2, &format!("{label} pass 2 vs CPU"));
            if let Some((ref old1, ref old2)) = old {
                assert_words(&first, old1, &format!("{label} pass 1 vs existing"));
                assert_words(&second, old2, &format!("{label} pass 2 vs existing"));
            } else {
                old = Some((first, second));
            }
        }
        Ok(())
    }
}

#[test]
fn integer_oracle_preserves_zero_signs_and_subnormals() {
    let input = [
        (0x80000000, 3),
        (0, 4),
        (1, 9),
        (0x80000001, 0),
        (0x7f800000, 1),
        (0xff800000, 2),
        (0x7fc01234, 5),
        (0x7f7fffff, 10), // Padding despite a very large finite value.
    ];
    let packet = topk(input, 10, 0);
    assert_eq!(
        &packet[..4],
        &[(1, 9), (0x80000000, 3), (0, 4), (0x80000001, 0)]
    );
    assert!(packet[4..].iter().all(|&x| x == INVALID));
}

#[test]
fn warp_top64_export_is_embedded_for_every_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, table) in cuda::CUBIN_TABLES {
        let mut found = false;
        for &(_, bytes) in table {
            found |= cubin_kernel_names(bytes)?.iter().any(|name| name == NEW);
        }
        assert!(
            found,
            "{arch} missing {NEW}; integrate tp_topk_warp.cu in the cubin build"
        );
    }
    Ok(())
}

#[test]
fn every_requested_k_has_exact_fixed_stride_packets() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    let width = 4097;
    let mut input = random_bits(3 * width, 0x123456789abcdef);
    for c in 0..width {
        input[width + c] = [
            0, 0x80000000, 1, 0x80000001, 0x7fc00001, 0x7f800000, 0xff800000,
        ][c % 7];
        input[2 * width + c] = if c < 43 {
            (c as f32).to_bits()
        } else {
            0x7fc00000
        };
    }
    for keep in 0..=64 {
        gpu.check_dense(&input, 3, width, 65, (65 + width - 19) as u32, keep)?;
    }
    Ok(())
}

#[test]
fn empty_uneven_and_maximum_rows_match_both_references() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    for width in [
        0, 1, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097, 16383, 16385, 65539, 124032,
        262144,
    ] {
        let input = random_bits(2 * width, 0xabcdef123456789 ^ width as u64);
        for keep in [1, 20, 64] {
            gpu.check_dense(
                &input,
                2,
                width,
                90001,
                90001 + (width - width / 7) as u32,
                keep,
            )?;
        }
    }
    let input = random_bits(16 * 124160, 0x309016);
    for keep in [20, 32, 33, 64] {
        gpu.check_dense(&input, 16, 124160, 0, 124160, keep)?;
    }
    Ok(())
}

#[test]
fn concentrated_winners_ties_and_all_bit_patterns() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    let width = 262144;
    let rows = 7;
    let start = 37 * (width / PARTS);
    let mut input = vec![(-1000.0f32).to_bits(); rows * width];
    // All 64 winners in one partition, across the first two 32-entry halves.
    for i in 0..64 {
        input[start + i] = (2000.0 - i as f32).to_bits();
    }
    // All 16 original thread-strided candidates matter (top-4/top-8 fail).
    for i in 0..16 {
        input[width + start + 7 + i * 256] = (4000.0 - i as f32).to_bits();
    }
    for i in 0..48 {
        input[width + start + 64 + i] = (3000.0 - i as f32).to_bits();
    }
    // All 64 winners in one experimental warp, across ALL eight input batches.
    // Each of eight lanes contributes eight winners; a short lane queue fails.
    for i in 0..64 {
        input[2 * width + start + (i / 8) * 512 + i % 8] = (5000.0 + i as f32).to_bits();
    }
    input[3 * width..4 * width].fill(7.25f32.to_bits());
    for (i, bits) in input[4 * width..5 * width].iter_mut().enumerate() {
        *bits = [
            0x7fc01234, 0xffc05678, 0x7f800001, 0xff800001, 0x7f800000, 0xff800000,
        ][i % 6];
    }
    input[5 * width..6 * width].fill(0x7fc00000);
    for (i, bits) in [
        0x80000000, 0, 1, 0x80000001, 0x7f7fffff, 0xff7fffff, 0x00800000, 0x80800000, 0x007fffff,
        0x807fffff, 2, 0x80000002,
    ]
    .into_iter()
    .enumerate()
    {
        input[5 * width + start + i * 257] = bits;
    }
    // Numeric zero ties must use IDs, not the sign bit, including at rank 64.
    for (i, bits) in input[6 * width..].iter_mut().enumerate() {
        *bits = if i % 2 == 0 { 0x80000000 } else { 0 };
    }
    for keep in KEEPS {
        gpu.check_dense(&input, rows, width, 12345, 12345 + width as u32, keep)?;
    }
    Ok(())
}

#[test]
fn dense_padding_and_id_overflow_do_not_wrap_into_valid_tokens() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    let width = 8193;
    let mut input = random_bits(2 * width, 0xdeadbeef12345678);
    for row in input.chunks_mut(width) {
        row[width - 123..].fill(f32::MAX.to_bits());
        // If global-ID addition wraps, these high values would win incorrectly.
        row[101..165].fill(f32::MAX.to_bits());
    }
    for keep in KEEPS {
        gpu.check_dense(&input, 2, width, 90000, 90000 + width as u32 - 123, keep)?;
        gpu.check_dense(&input, 2, width, 90000, 90000, keep)?;
        gpu.check_dense(&input, 2, width, u32::MAX - 100, u32::MAX, keep)?;
    }
    Ok(())
}

#[test]
fn candidate_mode_accepts_unsorted_global_ids_and_ignores_offset() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    let rows = 4;
    let mut input = random_bits(rows * WIDTH2 * 2, 0xabcdef0123456789);
    for row in 0..rows {
        let base = row * WIDTH2 * 2;
        for c in 0..WIDTH2 {
            let permutation = (c * 2053) % WIDTH2; // Unique, not input-position order.
            input[base + WIDTH2 + c] = 12345 + permutation as u32;
            if row == 1 {
                input[base + c] = if c % 2 == 0 { 0x80000000 } else { 0 };
            } else if row == 2 {
                input[base + c] = [1, 0x80000001, 0, 0x80000000, 0x007fffff, 0x807fffff][c % 6];
                input[base + WIDTH2 + c] = if c < 255 {
                    0xffffff00 + c as u32
                } else {
                    u32::MAX
                };
            } else if row == 3 {
                input[base + c] = if c % 2 == 0 {
                    f32::MAX.to_bits()
                } else {
                    0x7fc00001
                };
                if c % 2 == 0 {
                    input[base + WIDTH2 + c] = u32::MAX;
                }
            }
        }
    }
    for keep in KEEPS {
        for vocab in [13000, u32::MAX] {
            let mut expected = vec![0; rows * K * 2];
            for row in 0..rows {
                let base = row * WIDTH2 * 2;
                let packet = topk(
                    (0..WIDTH2).map(|c| (input[base + c], input[base + WIDTH2 + c])),
                    vocab,
                    keep,
                );
                put_packet(&mut expected[row * K * 2..(row + 1) * K * 2], K, 0, &packet);
            }
            for name in [OLD, NEW] {
                for offset in [0, u32::MAX] {
                    let actual = gpu.run(name, &input, rows, WIDTH2, offset, vocab, 1, keep)?;
                    assert_words(
                        &actual,
                        &expected,
                        &format!(
                            "{name} unsorted candidates k={keep} vocab={vocab} offset={offset}"
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

// Event timings include launches but no allocation/transfers/CPU reference work.
// No speed threshold: this is experimental, and small k may favor the old kernel.
#[test]
#[ignore = "manual CUDA event microbenchmark; run with --ignored --nocapture"]
fn warp_topk_event_microbench() -> Result<()> {
    let Some(gpu) = Gpu::new()? else {
        return Ok(());
    };
    for rows in [1, 8] {
        for width in [124160, 262144] {
            let input = random_bits(rows * width, 0x123456789abcdef);
            let dense = DeviceBuffer::alloc(&gpu.ctx, input.len() * 4)?;
            dense.write(0, bytemuck::cast_slice(&input))?;
            let partial = DeviceBuffer::alloc(&gpu.ctx, rows * WIDTH2 * 8)?;
            let compact = DeviceBuffer::alloc(&gpu.ctx, rows * K * 8)?;
            for keep in KEEPS {
                for name in [OLD, NEW] {
                    let mut first = AsrOpArgs {
                        b0: dense.ptr(),
                        b1: partial.ptr(),
                        a0: width as u32,
                        a2: width as u32,
                        a4: keep,
                        ..Default::default()
                    };
                    let mut second = AsrOpArgs {
                        b0: partial.ptr(),
                        b1: compact.ptr(),
                        a0: WIDTH2 as u32,
                        a2: width as u32,
                        a3: 1,
                        a4: keep,
                        ..Default::default()
                    };
                    let config1 =
                        LaunchConfig::new([PARTS as u32, rows as u32, 1], [256, 1, 1], &gpu.stream);
                    let config2 = LaunchConfig::new([1, rows as u32, 1], [256, 1, 1], &gpu.stream);
                    // Prepopulate pass-2 inputs and warm up both exports.
                    for _ in 0..8 {
                        unsafe {
                            gpu.kernels.launch(name, &config1, &mut first)?;
                            gpu.kernels.launch(name, &config2, &mut second)?;
                        }
                    }
                    gpu.stream.synchronize()?;
                    for pass in [0, 1, 2] {
                        let start = Event::new_timed(&gpu.ctx)?;
                        let end = Event::new_timed(&gpu.ctx)?;
                        start.record(&gpu.stream)?;
                        for _ in 0..200 {
                            unsafe {
                                if pass != 2 {
                                    gpu.kernels.launch(name, &config1, &mut first)?;
                                }
                                if pass != 1 {
                                    gpu.kernels.launch(name, &config2, &mut second)?;
                                }
                            }
                        }
                        end.record(&gpu.stream)?;
                        end.synchronize()?;
                        let us = end.elapsed_ms(&start)? * 1000.0 / 200.0;
                        eprintln!("{name} rows={rows} width={width} k={keep} pass={pass} (0=both): {us:.3} us");
                    }
                }
            }
        }
    }
    Ok(())
}
