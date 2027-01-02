#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::AsrOpArgs;
use cuda::runtime::{
    cubin_kernel_names, has_cuda_gpu, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream,
};

const K: usize = 64;
const PARTS: usize = 64;
const CANDIDATES: usize = PARTS * K;
type Candidate = (f32, u32);

// Numeric equality includes +/-0; retain the selected input's original bits.
fn cpu_top64(input: impl IntoIterator<Item = Candidate>, vocab: u32) -> Vec<Candidate> {
    cpu_topk(input, vocab, 0)
}

fn cpu_topk(input: impl IntoIterator<Item = Candidate>, vocab: u32, keep: u32) -> Vec<Candidate> {
    let mut candidates: Vec<_> = input
        .into_iter()
        .filter(|&(v, id)| v.is_finite() && id < vocab)
        .collect();
    candidates.sort_unstable_by(|&(a, ai), &(b, bi)| {
        b.partial_cmp(&a).unwrap().then_with(|| ai.cmp(&bi))
    });
    candidates.truncate(if keep == 0 { K } else { keep as usize });
    candidates.resize(K, (f32::NEG_INFINITY, u32::MAX));
    candidates
}

fn assert_packet(words: &[u32], width: usize, start: usize, expected: &[Candidate]) {
    for (rank, &(value, id)) in expected.iter().enumerate() {
        assert_eq!(words[width + start + rank], id, "ID at {start}+{rank}");
        assert_eq!(
            words[start + rank],
            value.to_bits(),
            "float bits at {start}+{rank}, ID {id}"
        );
    }
}

fn random_logits(len: usize, mut state: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            // Deterministic, dependency-free random finite normal float bits.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = state as u32;
            f32::from_bits((bits & 0x807fffff) | ((120 + ((bits >> 24) % 15)) << 23))
        })
        .collect()
}

fn check_two_pass(
    ctx: &Context,
    kernels: &Kernels,
    stream: &Stream,
    input: &[f32],
    rows: usize,
    width: usize,
    offset: u32,
    vocab: u32,
) -> Result<Vec<Vec<Candidate>>> {
    check_two_pass_k(ctx, kernels, stream, input, rows, width, offset, vocab, 0)
}

fn check_two_pass_k(
    ctx: &Context,
    kernels: &Kernels,
    stream: &Stream,
    input: &[f32],
    rows: usize,
    width: usize,
    offset: u32,
    vocab: u32,
    keep: u32,
) -> Result<Vec<Vec<Candidate>>> {
    assert_eq!(input.len(), rows * width);
    assert!(width <= 262144);
    let dense = DeviceBuffer::alloc(ctx, (input.len() * 4).max(4))?;
    if !input.is_empty() {
        dense.write(0, bytemuck::cast_slice(input))?;
    }
    let partial = DeviceBuffer::alloc(ctx, rows * CANDIDATES * 8)?;
    let compact = DeviceBuffer::alloc(ctx, rows * K * 8)?;
    // Poison all outputs so missing writes, including sentinel tails, fail.
    partial.write(0, &vec![0xa5; rows * CANDIDATES * 8])?;
    compact.write(0, &vec![0xa5; rows * K * 8])?;
    let mut first = AsrOpArgs {
        b0: dense.ptr(),
        b1: partial.ptr(),
        a0: width as u32,
        a1: offset,
        a2: vocab,
        a3: 0,
        a4: keep,
        ..Default::default()
    };
    let mut second = AsrOpArgs {
        b0: partial.ptr(),
        b1: compact.ptr(),
        a0: CANDIDATES as u32,
        a1: offset, // Must not be added again to candidate global IDs.
        a2: vocab,
        a3: 1,
        a4: keep,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "tp_vocab_top64",
            &LaunchConfig::new([PARTS as u32, rows as u32, 1], [256, 1, 1], stream),
            &mut first,
        )?;
        kernels.launch(
            "tp_vocab_top64",
            &LaunchConfig::new([1, rows as u32, 1], [256, 1, 1], stream),
            &mut second,
        )?;
    }
    stream.synchronize()?;
    let mut stage1 = vec![0u32; rows * CANDIDATES * 2];
    let mut stage2 = vec![0u32; rows * K * 2];
    partial.read(0, bytemuck::cast_slice_mut(&mut stage1))?;
    compact.read(0, bytemuck::cast_slice_mut(&mut stage2))?;
    let mut result = Vec::new();
    for row in 0..rows {
        let logits = &input[row * width..(row + 1) * width];
        let dense_candidates = |begin: usize, end: usize| {
            (begin..end).filter_map(move |c| {
                // Do not let overflowing global IDs wrap into valid tokens.
                offset.checked_add(c as u32).map(|id| (logits[c], id))
            })
        };
        let packet = &stage1[row * CANDIDATES * 2..(row + 1) * CANDIDATES * 2];
        for part in 0..PARTS {
            let expected = cpu_topk(
                dense_candidates(part * width / PARTS, (part + 1) * width / PARTS),
                vocab,
                keep,
            );
            assert_packet(packet, CANDIDATES, part * K, &expected);
        }
        let expected = cpu_topk(dense_candidates(0, width), vocab, keep);
        let packet = &stage2[row * K * 2..(row + 1) * K * 2];
        assert_packet(packet, K, 0, &expected);
        result.push(
            (0..K)
                .map(|i| (f32::from_bits(packet[i]), packet[K + i]))
                .collect(),
        );
    }
    Ok(result)
}

#[test]
fn requested_topk_matches_cpu_with_fixed_packet_stride() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping top-k GPU test: no CUDA GPU");
        return Ok(());
    }
    let ordinal = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ordinal)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    for width in [129, 4097, 124032, 262144] {
        let mut input = random_logits(5 * width, 42);
        for i in 0..width {
            // Ties, signed zeros/subnormals, nonfinite values and padded IDs.
            input[width + i] = [0.0, -0.0, f32::from_bits(1), f32::from_bits(0x80000001),
                f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 7];
        }
        // Winners concentrated both in one partition and in one thread's registers.
        for i in 0..64.min(width / PARTS) { input[i] = 10000.0 + i as f32; }
        for i in (0..width / PARTS).step_by(256) { input[2 * width + i] = 10000.0 + i as f32; }
        input[3 * width..].fill(f32::NEG_INFINITY);
        input[3 * width] = 1.0;
        input[3 * width + 1] = 2.0; // Fewer than k valid values; final row has none.
        for keep in [0, 1, 2, 20, 40, 63, 64] {
            check_two_pass_k(&ctx, &kernels, &stream, &input, 5, width, 65, (65 + width - 19) as u32, keep)?;
        }
    }
    Ok(())
}

#[test]
fn top64_export_is_embedded_for_every_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, table) in cuda::CUBIN_TABLES {
        let mut found = false;
        for &(_, bytes) in table {
            found |= cubin_kernel_names(bytes)?
                .iter()
                .any(|name| name == "tp_vocab_top64");
        }
        assert!(found, "{arch} missing tp_vocab_top64");
    }
    Ok(())
}

#[test]
fn exact_top64_two_pass_matches_cpu() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping top64 GPU test: no CUDA GPU");
        return Ok(());
    }
    let ordinal = std::env::var("LUNATIC_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let dev = Device::get(ordinal)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;

    // Empty/tiny/uneven partitions, both sides of a thread-stride boundary,
    // typical shard sizes, and the maximum register-bounded local vocabulary.
    for width in [0, 1, 31, 63, 64, 65, 4097, 16383, 16385, 65539, 262144] {
        let rows = 3;
        let input = random_logits(rows * width, 0x123456789abcdef ^ width as u64);
        for shard in 0..2 {
            let offset = (shard * width) as u32;
            let vocab = (2 * width).saturating_sub(width / 7) as u32;
            check_two_pass(&ctx, &kernels, &stream, &input, rows, width, offset, vocab)?;
        }
    }

    let width = 262144;
    let rows = 5;
    let mut input = vec![-1000.0; rows * width];
    // All 64 global winners in ONE contiguous partition: top-4 compaction fails.
    let start = 37 * (width / PARTS);
    for i in 0..64 {
        input[start + i] = 2000.0 - i as f32;
    }
    // Sixteen winners owned by ONE thread, then more winners in its partition.
    // A per-thread top-4 (or even top-8) implementation loses exact winners.
    for j in 0..16 {
        input[width + start + 7 + j * 256] = 4000.0 - j as f32;
    }
    for j in 0..48 {
        input[width + start + 64 + j] = 3000.0 - j as f32;
    }
    // Ties span threads, warps, partitions, and the 64th-place boundary.
    input[2 * width..3 * width].fill(7.25);
    // No finite candidates: every entry, in both passes, must be the sentinel.
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xffc01234),
    ];
    for (i, v) in input[3 * width..4 * width].iter_mut().enumerate() {
        *v = special[i % special.len()];
    }
    // Fewer than 64 finite values; exercise subnormals and signed-zero bit preservation.
    input[4 * width..].fill(f32::NAN);
    for (i, bits) in [
        0x80000000, 0, 1, 0x80000001, 0x7f7fffff, 0xff7fffff, 0x00800000, 0x80800000, 0x007fffff,
        0x807fffff,
    ]
    .into_iter()
    .enumerate()
    {
        input[4 * width + start + i * 257] = f32::from_bits(bits);
    }
    check_two_pass(
        &ctx,
        &kernels,
        &stream,
        &input,
        rows,
        width,
        12345,
        12345 + width as u32,
    )?;

    // Nonfinite high values and very large finite padding must never win.
    let width = 8193;
    let offset = 90000;
    let vocab = offset + width as u32 - 123;
    let mut input = random_logits(width * 3, 0xabcdef0123456789);
    for row in input.chunks_mut(width) {
        for (i, value) in row.iter_mut().enumerate() {
            if i >= width - 123 {
                *value = f32::MAX;
            } else if i % 11 < 4 {
                *value = special[i % 4];
            }
        }
    }
    check_two_pass(&ctx, &kernels, &stream, &input, 3, width, offset, vocab)?;
    check_two_pass(&ctx, &kernels, &stream, &input, 3, width, vocab, vocab)?;
    check_two_pass(
        &ctx,
        &kernels,
        &stream,
        &input,
        3,
        width,
        u32::MAX - 100,
        u32::MAX,
    )?;

    // Simulate shards on one GPU; merging their compact outputs must equal the
    // full-vocabulary reference, including equal values at shard boundaries.
    let width = 10003;
    let rows = 3;
    let vocab = (width * 3 - 71) as u32;
    let mut merged = vec![Vec::new(); rows];
    let mut full = vec![Vec::new(); rows];
    for shard in 0..3 {
        let offset = (shard * width) as u32;
        let mut input = random_logits(rows * width, 0xdeadbeef + shard as u64);
        for row in 0..rows {
            for c in 0..width {
                if c % 137 == 0 {
                    input[row * width + c] = 4096.0;
                }
                full[row].push((input[row * width + c], offset + c as u32));
            }
        }
        let compact = check_two_pass(&ctx, &kernels, &stream, &input, rows, width, offset, vocab)?;
        for (dst, src) in merged.iter_mut().zip(compact) {
            dst.extend(src);
        }
    }
    for (compact, dense) in merged.into_iter().zip(full) {
        let bits = |items: Vec<Candidate>| {
            items
                .into_iter()
                .map(|(v, id)| (v.to_bits(), id))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(cpu_top64(compact, vocab)),
            bits(cpu_top64(dense, vocab))
        );
    }
    Ok(())
}
