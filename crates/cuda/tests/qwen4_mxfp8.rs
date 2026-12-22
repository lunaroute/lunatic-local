//! Issue #101: Qwen routes the down projection, not the input to MXFP8 mid quantization.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::Ink2MoeMxfp8Args;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream, has_cuda_gpu};
use cuda::toy_ckpt::{e4m3_from_f32, e4m3_to_f32, e8m0_to_f32, pow2ceil};
use half::bf16;

const EXPERTS: usize = 3;
const TOP_K: usize = 2;

fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// CPU activation quantization, returning the values seen by the next dot product.
fn round_mx(row: &mut [f32]) {
    for block in row.chunks_exact_mut(32) {
        let max = block.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
        if max > 0.0 {
            let scale = pow2ceil(max / 448.0);
            for x in block {
                *x = e4m3_to_f32(e4m3_from_f32(*x / scale)) * scale;
            }
        }
    }
}

fn decode(q: &[u8], scales: &[u8]) -> Vec<f32> {
    q.iter()
        .enumerate()
        .map(|(i, &v)| e4m3_to_f32(v) * e8m0_to_f32(scales[i / 32]))
        .collect()
}

fn dot(matrix: &[f32], row: usize, x: &[f32]) -> f32 {
    let w = &matrix[row * x.len()..(row + 1) * x.len()];
    bf(w.iter().zip(x).map(|(w, x)| w * x).sum())
}

// Sparse dyadic products keep the tensor-core sums exact. Every K block contributes,
// with different lanes, signs, E4M3 codes and UE8M0 scales across rows and experts.
fn matrix(rows: usize, cols: usize, down: bool) -> (Vec<u8>, Vec<u8>) {
    let mut codes = vec![0; rows * cols];
    let mut scales = vec![0; codes.len() / 32];
    for (i, (block, scale)) in codes.chunks_exact_mut(32).zip(&mut scales).enumerate() {
        let row = i / (cols / 32);
        let lane = (11 * i + 7 * row) % 32;
        let sign = if (i * 13 + row) % 7 < 3 { -1.0 } else { 1.0 };
        *scale = if down { 116 } else { 118 } + ((i + row) % 2) as u8;
        block[lane] = e4m3_from_f32(sign * if i % 3 == 0 { 256.0 } else { 128.0 });
        if down {
            block[(lane + 13) % 32] = e4m3_from_f32(-sign * 176.0);
        }
    }
    (codes, scales)
}

fn check(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    tokens: usize,
    h: usize,
    inter: usize,
    m8: bool,
) -> Result<()> {
    let pairs = tokens * TOP_K;
    let x: Vec<u16> = (0..tokens * h)
        .map(|i| {
            let t = i / h;
            let v = [1.0, -1.5, 1.5, -1.0, 1.0, -1.5, -1.0][(i + 3 * t) % 7];
            bf16::from_f32(if (i / 32 + t) % 2 == 0 { v } else { v * 0.5 }).to_bits()
        })
        .collect();
    let (w13, s13) = matrix(EXPERTS * 2 * inter, h, false);
    let (w2, s2) = matrix(EXPERTS * h, inter, true);

    // Expert 0 sees all tokens, alternating route slots. The other two split the batch.
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for t in 0..tokens {
        ids.extend(if t % 2 == 0 { [0i32, 1] } else { [2, 0] });
        let p = [0.19_f32, 0.37, 0.73][t % 3];
        weights.extend([p, 1.0 - p]);
    }
    let mut order: Vec<i32> = (0..pairs as i32).collect();
    order.sort_by_key(|&pid| ids[pid as usize]);
    // m8 reads packed (expert, first sorted pair, count) descriptors after the offsets.
    let desc = EXPERTS + 16;
    let mut offsets = vec![0i32; desc + 1];
    for e in 0..EXPERTS {
        let start = offsets[e];
        let end = start + ids.iter().filter(|&&id| id == e as i32).count() as i32;
        offsets[e + 1] = end;
        for pos in (start..end).step_by(8) {
            offsets.push(e as i32 | (pos << 10) | ((end - pos).min(8) << 20));
            offsets[desc] += 1;
        }
    }

    let alloc = |bytes| DeviceBuffer::alloc(ctx, bytes);
    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let d = alloc(bytes.len())?;
        d.write(0, bytes)?;
        Ok(d)
    };
    let dx = upload(bytemuck::cast_slice(&x))?;
    let dids = upload(bytemuck::cast_slice(&ids))?;
    let dw = upload(bytemuck::cast_slice(&weights))?;
    let dorder = upload(bytemuck::cast_slice(&order))?;
    let doff = upload(bytemuck::cast_slice(&offsets))?;
    let dw13 = upload(&w13)?;
    let ds13 = upload(&s13)?;
    let dw2 = upload(&w2)?;
    let ds2 = upload(&s2)?;
    let xq = alloc(tokens * h)?;
    let xs = alloc(tokens * h / 32)?;
    let mid = alloc(pairs * inter * 2)?;
    let mq = alloc(pairs * inter)?;
    let ms = alloc(pairs * inter / 32)?;
    let partials = alloc(pairs * h * 4)?;
    let out = alloc(tokens * h * 2)?;
    let mut args = Ink2MoeMxfp8Args {
        x: dx.ptr(),
        ids: dids.ptr(),
        weights: dw.ptr(),
        dst2src: dorder.ptr(),
        expert_offsets: doff.ptr(),
        w13: dw13.ptr(),
        w13_scale: ds13.ptr(),
        w2: dw2.ptr(),
        w2_scale: ds2.ptr(),
        x_q: xq.ptr(),
        x_scale: xs.ptr(),
        mid_bf16: mid.ptr(),
        mid_q: mq.ptr(),
        mid_scale: ms.ptr(),
        partials: partials.ptr(),
        out: out.ptr(),
        tokens: tokens as i32,
        hidden: h as i32,
        inter: inter as i32,
        top_k: TOP_K as i32,
        n_experts: EXPERTS as i32,
        gate_cap: 0.0,
        up_cap: 0.0,
        _pad: 4,
    };
    let mut launch = |name: &str, nx: usize, ny: usize| unsafe {
        kernels.launch(
            name,
            &LaunchConfig::new([nx as u32, ny as u32, 1], [128, 1, 1], stream),
            &mut args,
        )
    };
    launch("ink2_mxfp8_quant_x", tokens, 1)?;
    if m8 {
        let batches = offsets[desc] as usize;
        launch("ink2_mxfp8_w13_m8", batches, inter / 32)?; // fused mid quantization
        launch("ink2_mxfp8_w2_m8", batches, h.div_ceil(64))?;
    } else {
        launch("ink2_mxfp8_w13_swiglu", EXPERTS, inter / 32)?;
        launch("ink2_mxfp8_quant_mid", pairs, 1)?;
        launch("ink2_mxfp8_w2", EXPERTS, h.div_ceil(64))?;
    }
    launch("ink2_mxfp8_combine_partials", tokens, 1)?;
    stream.synchronize()?;

    let mut q = vec![0; pairs * inter];
    let mut scales = vec![0; q.len() / 32];
    let mut got_partial = vec![0.0_f32; pairs * h];
    let mut got_out = vec![0u16; tokens * h];
    mq.read(0, &mut q)?;
    ms.read(0, &mut scales)?;
    partials.read(0, bytemuck::cast_slice_mut(&mut got_partial))?;
    out.read(0, bytemuck::cast_slice_mut(&mut got_out))?;
    let got_mid = decode(&q, &scales);
    let w13 = decode(&w13, &s13);
    let w2 = decode(&w2, &s2);
    let case = format!("m8={m8} tokens={tokens} h={h} inter={inter}");
    for (t, row) in x.chunks_exact(h).enumerate() {
        let mut input: Vec<_> = row.iter().map(|&v| bf16::from_bits(v).to_f32()).collect();
        round_mx(&mut input);
        let mut sum = vec![0.0; h];
        for pid in t * TOP_K..(t + 1) * TOP_K {
            let expert = ids[pid] as usize;
            let mut act: Vec<_> = (0..inter)
                .map(|c| {
                    let gate_row = 2 * (expert * inter + c);
                    let g = dot(&w13, gate_row, &input);
                    let u = dot(&w13, gate_row + 1, &input);
                    bf(g / (1.0 + (-g).exp()) * u)
                })
                .collect();
            round_mx(&mut act);
            for (c, &value) in act.iter().enumerate() {
                assert_eq!(
                    got_mid[pid * inter + c],
                    value,
                    "{case} unweighted mid pair={pid} c={c}"
                );
            }
            for (c, s) in sum.iter_mut().enumerate() {
                let weighted = dot(&w2, expert * h + c, &act) * weights[pid];
                assert_eq!(got_partial[pid * h + c], weighted, "{case} post-W2 pair={pid} c={c}");
                *s += weighted;
            }
        }
        for (c, value) in sum.into_iter().enumerate() {
            assert_eq!(
                bf16::from_bits(got_out[t * h + c]).to_f32(),
                bf(value),
                "{case} combined t={t} c={c}"
            );
        }
    }
    Ok(())
}

#[test]
fn qwen4_mxfp8_routes_after_w2() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    // Full and tail m8 descriptors, general small-batch, staged 64 and unstaged 32 + tails.
    for (tokens, h, inter, m8) in [
        (11, 128, 64, true),
        (11, 128, 64, false),
        (67, 128, 64, false),
        (35, 96, 96, false),
    ] {
        check(&ctx, &stream, &kernels, tokens, h, inter, m8)?;
    }
    Ok(())
}

#[test]
fn qwen4_shexp_overlap_policy_and_persistent_mxfp8_e2e_parity() -> Result<()> {
    // 1. Overlap policy: persistent MXFP8 always disables aux stream (co-resident grid-sync),
    //    2-queue integrated GB10 defaults aux stream off unless forced on, discrete defaults on unless forced off.
    use cuda::qwen4_runner::{should_overlap_shexp_aux, should_run_persistent_mxfp8};
    assert!(!should_run_persistent_mxfp8(true, true, 8, 8, 256, 512, 144, false)); // opt-in off by default (discrete & integrated)
    assert!(should_run_persistent_mxfp8(true, true, 8, 8, 256, 512, 144, true));   // opt-in on
    assert!(!should_run_persistent_mxfp8(true, true, 16, 10, 256, 512, 144, true)); // m * top_k = 160 > 128 s_beid cap
    assert!(!should_run_persistent_mxfp8(true, true, 8, 8, 512, 512, 144, true));  // n_experts > 256 s_off cap
    assert!(should_overlap_shexp_aux(false, 8, false, false, false, false));
    assert!(!should_overlap_shexp_aux(false, 32, false, false, false, false)); // m > 16
    assert!(!should_overlap_shexp_aux(false, 8, true, false, false, false));   // has_mxfp8_scratch
    assert!(!should_overlap_shexp_aux(false, 8, false, true, true, false));    // run_persist_mxfp8 overrides force_on
    assert!(!should_overlap_shexp_aux(false, 8, false, false, false, true));   // force_off
    assert!(should_overlap_shexp_aux(true, 8, false, false, false, false));    // 2-queue integrated GB10 won +3% in live A/B
    assert!(!should_overlap_shexp_aux(true, 8, false, false, false, true));    // integrated force_off

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let persist_ctas = kernels.persistent_cta_grid("ink2_mxfp8_mlp_persistent", 128, 3)?;
    assert!(persist_ctas > 0);

    // 2. Verify `ink2_mxfp8_mlp_persistent` matches `ink2_mxfp8_w13_m8 + ink2_mxfp8_w2_m8` bit-exactly
    //    at m = 1 and m = 8 across two consecutive launches sharing the same `arrive_and_epoch` words.
    for tokens in [1usize, 8] {
        let (h, inter) = (128usize, 64usize);
        let pairs = tokens * TOP_K;
        let x: Vec<u16> = (0..tokens * h)
            .map(|i| bf16::from_f32([1.0, -1.5, 0.5, -1.0, 1.5][(i + tokens) % 5]).to_bits())
            .collect();
        let (w13, s13) = matrix(EXPERTS * 2 * inter, h, false);
        let (w2, s2) = matrix(EXPERTS * h, inter, true);
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for t in 0..tokens {
            ids.extend(if t % 2 == 0 { [0i32, 1] } else { [2, 0] });
            let p = [0.25_f32, 0.625][t % 2];
            weights.extend([p, 1.0 - p]);
        }
        let mut order: Vec<i32> = (0..pairs as i32).collect();
        order.sort_by_key(|&pid| ids[pid as usize]);

        let desc = EXPERTS + 16;
        let mut offsets_m8 = vec![0i32; desc + 1];
        for e in 0..EXPERTS {
            let start = offsets_m8[e];
            let end = start + ids.iter().filter(|&&id| id == e as i32).count() as i32;
            offsets_m8[e + 1] = end;
            for pos in (start..end).step_by(8) {
                offsets_m8.push(e as i32 | (pos << 10) | ((end - pos).min(8) << 20));
                offsets_m8[desc] += 1;
            }
        }
        let mut offsets_persist = vec![0i32; EXPERTS + 16 + pairs];
        offsets_persist[..=EXPERTS].copy_from_slice(&offsets_m8[..=EXPERTS]);

        let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
            let d = DeviceBuffer::alloc(&ctx, bytes.len())?;
            d.write(0, bytes)?;
            Ok(d)
        };
        let dx = upload(bytemuck::cast_slice(&x))?;
        let dids = upload(bytemuck::cast_slice(&ids))?;
        let dw = upload(bytemuck::cast_slice(&weights))?;
        let dorder = upload(bytemuck::cast_slice(&order))?;
        let doff_m8 = upload(bytemuck::cast_slice(&offsets_m8))?;
        let doff_p = upload(bytemuck::cast_slice(&offsets_persist))?;
        let dw13 = upload(&w13)?;
        let ds13 = upload(&s13)?;
        let dw2 = upload(&w2)?;
        let ds2 = upload(&s2)?;
        let xq = DeviceBuffer::alloc(&ctx, tokens * h)?;
        let xs = DeviceBuffer::alloc(&ctx, tokens * h / 32)?;
        let mid = DeviceBuffer::alloc(&ctx, pairs * inter * 2)?;
        let mq = DeviceBuffer::alloc(&ctx, pairs * inter)?;
        let ms = DeviceBuffer::alloc(&ctx, pairs * inter / 32)?;
        let part_ref = DeviceBuffer::alloc(&ctx, pairs * h * 4)?;
        let part_got = DeviceBuffer::alloc(&ctx, pairs * h * 4)?;
        let out_buf = DeviceBuffer::alloc(&ctx, tokens * h * 2)?;

        let mut args_m8 = Ink2MoeMxfp8Args {
            x: dx.ptr(), ids: dids.ptr(), weights: dw.ptr(), dst2src: dorder.ptr(),
            expert_offsets: doff_m8.ptr(), w13: dw13.ptr(), w13_scale: ds13.ptr(),
            w2: dw2.ptr(), w2_scale: ds2.ptr(), x_q: xq.ptr(), x_scale: xs.ptr(),
            mid_bf16: mid.ptr(), mid_q: mq.ptr(), mid_scale: ms.ptr(),
            partials: part_ref.ptr(), out: out_buf.ptr(),
            tokens: tokens as i32, hidden: h as i32, inter: inter as i32,
            top_k: TOP_K as i32, n_experts: EXPERTS as i32,
            gate_cap: 0.0, up_cap: 0.0, _pad: 4,
        };
        let batches = offsets_m8[desc] as u32;
        unsafe {
            kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([tokens as u32, 1, 1], [128, 1, 1], &stream), &mut args_m8)?;
            kernels.launch("ink2_mxfp8_w13_m8", &LaunchConfig::new([batches, (inter / 32) as u32, 1], [128, 1, 1], &stream), &mut args_m8)?;
            kernels.launch("ink2_mxfp8_w2_m8", &LaunchConfig::new([batches, h.div_ceil(64) as u32, 1], [128, 1, 1], &stream), &mut args_m8)?;
        }
        stream.synchronize()?;
        let mut ref_p = vec![0.0f32; pairs * h];
        part_ref.read(0, bytemuck::cast_slice_mut(&mut ref_p))?;

        let mut args_p = Ink2MoeMxfp8Args {
            expert_offsets: doff_p.ptr(),
            partials: part_got.ptr(),
            ..args_m8
        };
        for round in 0..2 {
            // Reset only work-queue counters [EXPERTS + 2 .. EXPERTS + 4], keeping epoch [EXPERTS + 4 .. EXPERTS + 6] live!
            doff_p.write(((EXPERTS + 2) * 4) as usize, bytemuck::cast_slice(&[0i32, 0i32]))?;
            part_got.zero()?;
            unsafe {
                kernels.launch("ink2_mxfp8_mlp_persistent", &LaunchConfig::new([persist_ctas, 1, 1], [128, 1, 1], &stream), &mut args_p)?;
            }
            stream.synchronize()?;
            let mut got_p = vec![0.0f32; pairs * h];
            part_got.read(0, bytemuck::cast_slice_mut(&mut got_p))?;
            assert_eq!(got_p, ref_p, "persistent MXFP8 mismatch at tokens={tokens} round={round}");
        }
    }
    Ok(())
}
