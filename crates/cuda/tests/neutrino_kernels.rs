//! Scalar-reference tests for the rewritten Neutrino-2 CUDA kernels.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::*;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};

fn dev() -> Result<Option<(Device, Context, Stream, Kernels)>> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(None);
    }
    cuda::runtime::init()?;
    let d = Device::get(0)?;
    let sm = Sm::from_cc(d.compute_capability()?);
    let ctx = Context::primary(&d)?;
    let stream = Stream::new(&ctx, 0)?;
    let k = Kernels::load_auto(&ctx, sm)?;
    (Ok(Some((d, ctx, stream, k))))
}

fn up(buf: &DeviceBuffer, data: &[u8]) -> Result<()> {
    buf.write(0, data)
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32v(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn h16s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
}
fn h16v(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::f16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32())
        .collect()
}

const D: usize = 2304;
const STRIDE: usize = 9216;

#[test]
fn depth_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let rows = 2usize;
    let nb = 2usize;
    let mut cur = vec![0f32; rows * STRIDE];
    let mut blocks = vec![0f32; rows * STRIDE];
    let mut q = vec![0f32; 4 * D];
    for i in 0..cur.len() {
        cur[i] = ((i % 17) as f32 - 8.0) * 0.01;
        blocks[i] = ((i % 13) as f32 - 6.0) * 0.02;
    }
    for (i, v) in q.iter_mut().enumerate() {
        *v = ((i % 7) as f32 - 3.0) * 0.03;
    }
    let cur_b = DeviceBuffer::alloc(&ctx, cur.len() * 4)?;
    let blocks_b = DeviceBuffer::alloc(&ctx, blocks.len() * 4)?;
    let q_b = DeviceBuffer::alloc(&ctx, q.len() * 4)?;
    let out_b = DeviceBuffer::alloc(&ctx, rows * STRIDE * 4)?;
    up(&cur_b, &f32s(&cur))?;
    up(&blocks_b, &f32s(&blocks))?;
    up(&q_b, &f32s(&q))?;
    // store mode
    let mut a = NeuDepthArgs {
        cur: cur_b.ptr(),
        blocks: blocks_b.ptr(),
        q: q_b.ptr(),
        out: blocks_b.ptr(),
        n_blocks: 0,
        q_group: 0,
        store: 1 + 2 * D as i32,
        rows: rows as i32,
        groups: 1,
    };
    unsafe {
        k.launch("neu_depth", &LaunchConfig::new([1, rows as u32, 1], [256, 1, 1], &stream), &mut a)?;
    }
    stream.synchronize()?;
    let mut got = vec![0f32; rows * STRIDE];
    blocks_b.read(0, unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) })?;
    for r in 0..rows {
        let c = &cur[r * STRIDE..r * STRIDE + D];
        let ss: f32 = c.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / D as f32 + 1e-6).sqrt();
        for j in 0..D {
            let want = c[j] * sc;
            assert!((got[r * STRIDE + 2 * D + j] - want).abs() < 1e-5, "store r{r} j{j}");
        }
    }
    // mix mode
    let mut a2 = NeuDepthArgs { store: 0, n_blocks: nb as i32, ..a };
    a2.out = out_b.ptr();
    blocks_b.write(0, &f32s(&blocks))?;
    unsafe {
        k.launch("neu_depth", &LaunchConfig::new([1, rows as u32, 1], [256, 1, 1], &stream), &mut a2)?;
    }
    stream.synchronize()?;
    let mut out = vec![0f32; rows * STRIDE];
    out_b.read(0, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) })?;
    for r in 0..rows {
        let c = &cur[r * STRIDE..r * STRIDE + D];
        let ss: f32 = c.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / D as f32 + 1e-6).sqrt();
        let mut scores = vec![0f32; nb + 1];
        for kk in 0..=nb {
            let st: Vec<f32> = if kk == nb {
                c.iter().map(|v| v * sc).collect()
            } else {
                blocks[r * STRIDE + kk * D..r * STRIDE + (kk + 1) * D].to_vec()
            };
            let dot: f32 = (0..D).map(|j| q[j] * st[j]).sum();
            scores[kk] = dot / 48.0;
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let den: f32 = w.iter().sum();
        for j in 0..D {
            let mut v = 0f32;
            for kk in 0..=nb {
                let st = if kk == nb { c[j] * sc } else { blocks[r * STRIDE + kk * D + j] };
                v += w[kk] * st;
            }
            let want = v / den;
            let diff = (out[r * STRIDE + j] - want).abs();
            assert!(diff < 2e-5, "mix r{r} j{j}: got {} want {} diff {diff}", out[r * STRIDE + j], want);
        }
    }
    Ok(())
}

#[test]
fn rotate_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let rows = 1usize;
    let mut x_w = vec![0f32; rows * STRIDE];
    let mut obuf = vec![0f32; rows * STRIDE];
    let mut sg = vec![0f32; D];
    let mut norm = vec![0f32; D];
    let mut qv = vec![0f32; 81];
    for i in 0..x_w.len() {
        x_w[i] = (((i * 37) % 23) as f32 - 11.0) * 0.02;
        obuf[i] = (((i * 11) % 5) as f32 - 2.0) * 0.1;
    }
    for i in 0..D {
        sg[i] = if i % 3 == 0 { -1.0 } else { 0.7 + (i % 5) as f32 * 0.05 };
        norm[i] = 0.9 + (i % 7) as f32 * 0.02;
    }
    for (i, v) in qv.iter_mut().enumerate() {
        *v = ((i * 13 % 11) as f32 - 5.0) * 0.04;
    }
    let x_b = DeviceBuffer::alloc(&ctx, x_w.len() * 4)?;
    let norm_b = DeviceBuffer::alloc(&ctx, norm.len() * 4)?;
    let sg_b = DeviceBuffer::alloc(&ctx, sg.len() * 4)?;
    let q_b = DeviceBuffer::alloc(&ctx, qv.len() * 4)?;
    let rot_b = DeviceBuffer::alloc(&ctx, rows * STRIDE * 2)?;
    let normed_b = DeviceBuffer::alloc(&ctx, rows * STRIDE * 4)?;
    up(&x_b, &f32s(&x_w))?;
    up(&norm_b, &f32s(&norm))?;
    up(&sg_b, &f32s(&sg))?;
    up(&q_b, &f32s(&qv))?;
    // Up rotate: group_rows 1, groups 9, block 256.
    for kk in 0..9usize {
        let mut a = NeuRotateArgs {
            rw: 0,
            x: x_b.ptr(),
            norm: norm_b.ptr(),
            signs: sg_b.ptr(),
            q: q_b.ptr(),
            rot: rot_b.ptr(),
            normed: normed_b.ptr(),
            size: 256,
            multi: 0,
            down: 0,
            rows: 1,
            norm_rows: 0,
            _pad: 0,
        };
        let _ = &mut a;
        // Launch all 9 groups like the engine does (grid x = 9).
        if kk == 0 {
            unsafe {
                k.launch(
                    "neu_rotate",
                    &LaunchConfig::new([9, 1, 1], [256, 1, 1], &stream),
                    &mut a,
                )?;
            }
        }
    }
    stream.synchronize()?;
    let mut rot = vec![0u16; rows * STRIDE];
    rot_b.read(0, unsafe {
        std::slice::from_raw_parts_mut(rot.as_mut_ptr() as *mut u8, rot.len() * 2)
    })?;
    let rotf: Vec<f32> = rot.iter().map(|b| half::f16::from_bits(*b).to_f32()).collect();
    let mut normed = vec![0f32; rows * STRIDE];
    normed_b.read(0, unsafe {
        std::slice::from_raw_parts_mut(normed.as_mut_ptr() as *mut u8, normed.len() * 4)
    })?;
    let c = &x_w[..D];
    let ss: f32 = c.iter().map(|v| v * v).sum();
    let sc = 1.0 / (ss / D as f32 + 1e-6).sqrt();
    let mut gated = vec![0f32; D];
    for j in 0..D {
        gated[j] = c[j] * sc * norm[j];
        assert!((normed[j] - gated[j]).abs() < 1e-5, "normed j{j}");
    }
    for kk in 0..9usize {
        let mut v = vec![0f32; 256];
        for t in 0..256usize {
            let mut acc = 0f32;
            for h in 0..9usize {
                let j = h * 256 + t;
                acc += gated[j] * sg[j] * qv[kk * 9 + h];
            }
            v[t] = acc;
        }
        // FWHT 256
        let mut s = 1usize;
        while s < 256 {
            let mut i = 0;
            while i < 256 {
                for j in 0..s {
                    let (a0, b0) = (v[i + j], v[i + j + s]);
                    v[i + j] = a0 + b0;
                    v[i + j + s] = a0 - b0;
                }
                i += 2 * s;
            }
            s *= 2;
        }
        for t in 0..256usize {
            let want = v[t] / 16.0;
            let got = rotf[kk * 256 + t];
            assert!((got - want).abs() < 2e-3, "up rot k{kk} t{t}: got {got} want {want}");
        }
    }
    Ok(())
}

#[test]
fn nf4_fast_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    const NF4: [f32; 16] = [
        -2.732589483, -2.069017172, -1.618046403, -1.256231189, -0.942340493, -0.656759083,
        -0.388048291, -0.128395006, 0.128395006, 0.388048291, 0.656759083, 0.942340493,
        1.256231189, 1.618046403, 2.069017172, 2.732589483,
    ];
    let n_rows = 64usize;
    let k_cols = 256usize;
    let kg = k_cols / 128;
    let pay_len = n_rows * k_cols / 2;
    let mut pay = vec![0u8; pay_len];
    for (i, b) in pay.iter_mut().enumerate() {
        *b = ((i * 73 + 11) % 256) as u8;
    }
    let sc_vals: Vec<f32> = (0..n_rows * kg)
        .map(|i| half::f16::from_f32(0.25 + (i % 5) as f32 * 0.125).to_f32())
        .collect();
    let mut x = vec![0f32; STRIDE];
    for i in 0..KX_D {
        x[i] = half::f16::from_f32((((i * 29) % 17) as f32 - 8.0) * 0.05).to_f32();
    }
    let pay_b = DeviceBuffer::alloc(&ctx, pay.len())?;
    let sc_b = DeviceBuffer::alloc(&ctx, sc_vals.len() * 2)?;
    let mut x2 = vec![0f32; STRIDE * 2];
    x2[..STRIDE].copy_from_slice(&x);
    let x_b = DeviceBuffer::alloc(&ctx, STRIDE * 2 * 2)?;
    let y_b = DeviceBuffer::alloc(&ctx, STRIDE * 4 * 2)?;
    up(&pay_b, &pay)?;
    up(&sc_b, &h16s(&sc_vals))?;
    up(&x_b, &h16s(&x2))?;
    let a = NeuNf4Args {
        pay: pay_b.ptr(),
        sc: sc_b.ptr(),
        x: x_b.ptr(),
        y: y_b.ptr(),
        k_groups: kg as i32,
        x_off_h4: 0,
        x_row_stride_h4: 2304,
        out_row_stride: 9216,
        out_off: 0,
        n_rows: n_rows as i32,
        rows: 1,
    };
    for (rows, label) in [(1usize, "fast"), (2usize, "multi")] {
    let mut a = a;
    a.rows = rows as i32;
    unsafe {
        k.launch(
            "neu_nf4",
            &LaunchConfig::new([(n_rows / 32) as u32, 1, 1], [512, 1, 1], &stream),
            &mut a,
        )?;
    }
    stream.synchronize()?;
    let mut y = vec![0f32; STRIDE * 2];
    y_b.read(0, unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) })?;
    y.truncate(STRIDE);
    // Scalar reference for each of the 64 rows.
    for row in 0..n_rows {
        let rg = row / 32;
        let lane = row % 32;
        let mut total = 0f32;
        for cg in 0..kg {
            let group = rg * kg + cg;
            let s = sc_vals[group * 32 + lane];
            let base_u4 = group * 128;
            // decode: chunks w=0..4, each 32 columns = 8 words.
            let mut gsum = 0f32;
            for w in 0..4usize {
                let u = &pay[(base_u4 + w * 32 + lane) * 16..][..16];
                for kk in 0..8usize {
                    let word = u16::from_le_bytes([u[kk * 2], u[kk * 2 + 1]]);
                    for c in 0..4usize {
                        let idx = ((word >> (4 * c)) & 15) as usize;
                        let xv = x[cg * 128 + w * 32 + kk * 4 + c];
                        gsum += NF4[idx] * s * xv;
                    }
                }
            }
            total += gsum;
        }
        let diff = (y[row] - total).abs();
        assert!(diff < 1e-4 * total.abs().max(1.0), "{label} row {row}: got {} want {total} diff {diff}", y[row]);
    }
    }
    Ok(())
}
const KX_D: usize = 256;

#[test]
fn route_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let rows = 3usize;
    let mut scores = vec![0f32; rows * STRIDE];
    let mut bias = vec![0f32; 24 * 128];
    for i in 0..rows * STRIDE {
        scores[i] = (((i * 131) % 997) as f32 - 500.0) * 0.01;
    }
    for (i, b) in bias.iter_mut().enumerate() {
        *b = ((i * 17 % 41) as f32 - 20.0) * 0.002;
    }
    let s_b = DeviceBuffer::alloc(&ctx, scores.len() * 4)?;
    let b_b = DeviceBuffer::alloc(&ctx, bias.len() * 4)?;
    let ids_b = DeviceBuffer::alloc(&ctx, rows * 8 * 4)?;
    let rw_b = DeviceBuffer::alloc(&ctx, rows * 8 * 4)?;
    up(&s_b, &f32s(&scores))?;
    up(&b_b, &f32s(&bias))?;
    let mut a = NeuRouteArgs {
        scores: s_b.ptr(),
        bias: b_b.ptr(),
        ids: ids_b.ptr(),
        rw: rw_b.ptr(),
        layer: 3,
        rows: rows as i32,
        _pad: 0,
        _pad2: 0,
    };
    unsafe {
        k.launch("neu_route", &LaunchConfig::new([rows as u32, 1, 1], [32, 1, 1], &stream), &mut a)?;
    }
    stream.synchronize()?;
    let mut ids = vec![0u32; rows * 8];
    let mut rw = vec![0f32; rows * 8];
    ids_b.read(0, unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, ids.len() * 4) })?;
    rw_b.read(0, unsafe { std::slice::from_raw_parts_mut(rw.as_mut_ptr() as *mut u8, rw.len() * 4) })?;
    for r in 0..rows {
        let row = &scores[r * STRIDE..r * STRIDE + 128];
        let a_: Vec<f32> = row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut b_: Vec<f32> = (0..128).map(|i| a_[i] + bias[3 * 128 + i]).collect();
        let mut tot = 0f32;
        for j in 0..8 {
            let mut mx = f32::NEG_INFINITY;
            let mut id = 127usize;
            for i in 0..128 {
                if b_[i] > mx {
                    mx = b_[i];
                    id = i;
                }
            }
            tot += a_[id];
            assert_eq!(ids[r * 8 + j] as usize, id, "row {r} slot {j}");
            let want = a_[id] * 8.0 / (tot + 0.0); // normalized after loop; checked below
            let _ = want;
            b_[id] = f32::NEG_INFINITY;
        }
        // check weights normalization ratio
        let mut tot2 = 0f32;
        for j in 0..8 {
            let id = ids[r * 8 + j] as usize;
            tot2 += a_[id];
        }
        let mul = 8.0 / (tot2 + 1e-20);
        for j in 0..8 {
            let id = ids[r * 8 + j] as usize;
            let want = a_[id] * mul;
            assert!((rw[r * 8 + j] - want).abs() < 1e-5, "rw row {r} slot {j}: {} vs {want}", rw[r * 8 + j]);
        }
    }
    let _ = tot_unused(0.0);
    Ok(())
}
fn tot_unused(x: f32) -> f32 { x }

#[test]
fn dense_and_correction_match_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let n_rows = 12usize;
    let kk = 256usize;
    let mut w = vec![0f32; n_rows * kk];
    let mut x = vec![0f32; STRIDE];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (((i * 19) % 31) as f32 - 15.0) * 0.03;
    }
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 23) % 29) as f32 - 14.0) * 0.04;
    }
    let w_b = DeviceBuffer::alloc(&ctx, w.len() * 2)?;
    let x_b = DeviceBuffer::alloc(&ctx, x.len() * 4)?;
    let y_b = DeviceBuffer::alloc(&ctx, STRIDE * 4)?;
    up(&w_b, &h16s(&w))?;
    up(&x_b, &f32s(&x))?;
    let mut a = NeuDenseArgs {
        w: w_b.ptr(),
        x: x_b.ptr(),
        y: y_b.ptr(),
        k: kk as i32,
        x_off: 0,
        x_row_stride: 9216,
        y_row_stride: 9216,
        y_off: 0,
        n_rows: n_rows as i32,
        rows: 1,
        _pad: 0,
        _pad2: 0,
    };
    unsafe {
        k.launch("neu_dense_h", &LaunchConfig::new([n_rows as u32, 1, 1], [128, 1, 1], &stream), &mut a)?;
    }
    stream.synchronize()?;
    let mut y = vec![0f32; STRIDE];
    y_b.read(0, unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) })?;
    for r in 0..n_rows {
        let want: f32 = (0..kk).map(|j| half::f16::from_f32(w[r * kk + j]).to_f32() * x[j]).sum();
        assert!((y[r] - want).abs() < 1e-4, "row {r}: got {} want {want}", y[r]);
    }
    // Correction: y += w[i, 0..rank] . low[0..rank] (rank 32)
    let rank = 32usize;
    let n_rows2 = 16usize;
    let mut w2 = vec![0f32; n_rows2 * rank];
    let mut low = vec![0f32; STRIDE];
    for (i, v) in w2.iter_mut().enumerate() {
        *v = (((i * 7) % 11) as f32 - 5.0) * 0.05;
    }
    for i in 0..rank {
        low[i] = (((i * 5) % 9) as f32 - 4.0) * 0.07;
    }
    let w2_b = DeviceBuffer::alloc(&ctx, w2.len() * 2)?;
    let low_b = DeviceBuffer::alloc(&ctx, low.len() * 4)?;
    let y2_b = DeviceBuffer::alloc(&ctx, STRIDE * 4)?;
    up(&w2_b, &h16s(&w2))?;
    up(&low_b, &f32s(&low))?;
    y2_b.zero()?;
    let mut c = NeuCorrectionArgs {
        w: w2_b.ptr(),
        x: low_b.ptr(),
        y: y2_b.ptr(),
        rank: rank as i32,
        x_row_stride: 9216,
        y_row_stride: 9216,
        y_off: 0,
        n_rows: n_rows2 as i32,
        rows: 1,
        _pad: 0,
        _pad2: 0,
        _pad3: 0,
    };
    unsafe {
        k.launch(
            "neu_correction",
            &LaunchConfig::new([(n_rows2 as u32 + 3) / 4, 1, 1], [128, 1, 1], &stream),
            &mut c,
        )?;
    }
    stream.synchronize()?;
    let mut y2 = vec![0f32; STRIDE];
    y2_b.read(0, unsafe { std::slice::from_raw_parts_mut(y2.as_mut_ptr() as *mut u8, y2.len() * 4) })?;
    for r in 0..n_rows2 {
        let want: f32 = (0..rank)
            .map(|j| half::f16::from_f32(w2[r * rank + j]).to_f32() * low[j])
            .sum();
        assert!((y2[r] - want).abs() < 1e-4, "corr row {r}: got {} want {want}", y2[r]);
    }
    Ok(())
}

#[test]
fn nf5_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    const NF5: [f32; 16] = [
        0.065979, 0.19836426, 0.3317871, 0.46728516, 0.60546875, 0.7480469, 0.8955078, 1.0498047,
        1.2128906, 1.3876953, 1.5771484, 1.7880859, 2.0292969, 2.3183594, 2.6914062, 3.2617188,
    ];
    let n_rows = 64usize;
    let k_cols = 2304usize;
    let col_blocks = k_cols / 64; // 36
    let mut pay = vec![0u8; n_rows * k_cols * 5 / 8];
    for (i, b) in pay.iter_mut().enumerate() {
        *b = ((i * 37 + 5) % 251) as u8;
    }
    let sc_vals: Vec<f32> = (0..n_rows * col_blocks)
        .map(|i| half::f16::from_f32(0.2 + (i % 7) as f32 * 0.05).to_f32())
        .collect();
    let mut x = vec![0f32; STRIDE];
    for i in 0..k_cols {
        x[i] = half::f16::from_f32((((i * 29) % 17) as f32 - 8.0) * 0.04).to_f32();
    }
    let pay_b = DeviceBuffer::alloc(&ctx, pay.len())?;
    let sc_b = DeviceBuffer::alloc(&ctx, sc_vals.len() * 2)?;
    let x_b = DeviceBuffer::alloc(&ctx, STRIDE * 2)?;
    let y_b = DeviceBuffer::alloc(&ctx, STRIDE * 4)?;
    up(&pay_b, &pay)?;
    up(&sc_b, &h16s(&sc_vals))?;
    up(&x_b, &h16s(&x))?;
    let mut a = NeuNf5Args {
        pay: pay_b.ptr(),
        sc: sc_b.ptr(),
        x: x_b.ptr(),
        y: y_b.ptr(),
        x_off_h4: 0,
        x_row_stride_h4: 2304,
        out_row_stride: 9216,
        out_off: 0,
        n_rows: n_rows as i32,
        rows: 1,
        _pad: 0,
        _pad2: 0,
    };
    unsafe {
        k.launch(
            "neu_nf5",
            &LaunchConfig::new([(n_rows / 32) as u32, 1, 1], [256, 1, 1], &stream),
            &mut a,
        )?;
    }
    stream.synchronize()?;
    let mut y = vec![0f32; STRIDE];
    y_b.read(0, unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) })?;
    for row in 0..n_rows {
        let rg = row / 32;
        let lane = row % 32;
        let mut total = 0f32;
        for cg in 0..col_blocks {
            let group = rg * col_blocks + cg;
            let s = sc_vals[group * 32 + lane];
            let gbytes = &pay[group * 80 * 16..][..80 * 16];
            // hi: uint2 at (gbytes+64*16)[lane]
            let hi0 = u32::from_le_bytes(gbytes[64 * 16 + lane * 8..][..4].try_into().unwrap());
            let hi1 = u32::from_le_bytes(gbytes[64 * 16 + lane * 8 + 4..][..4].try_into().unwrap());
            for w in 0..2usize {
                let lo = &gbytes[(w * 32 + lane) * 16..][..16];
                let hbits = if w == 0 { hi0 } else { hi1 };
                for kk in 0..8usize {
                    let word = u16::from_le_bytes([lo[kk * 2], lo[kk * 2 + 1]]);
                    let qb = (hbits >> (4 * kk)) & 0xf;
                    for c in 0..4usize {
                        let idx = ((word >> (4 * c)) & 15) as usize;
                        let v = if (qb >> c) & 1 != 0 { NF5[idx] } else { -NF5[15 - idx] };
                        let xv = x[cg * 64 + w * 32 + kk * 4 + c];
                        total += v * s * xv;
                    }
                }
            }
        }
        let diff = (y[row] - total).abs();
        assert!(diff < 1e-4 * total.abs().max(1.0), "row {row}: got {} want {total} diff {diff}", y[row]);
    }
    Ok(())
}

#[test]
fn rotate_out_matches_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let mut x = vec![0f32; STRIDE];
    let mut sg = vec![0f32; 3072];
    let mut q = vec![0f32; 9];
    for i in 0..x.len() {
        x[i] = (((i * 31) % 19) as f32 - 9.0) * 0.03;
    }
    for i in 0..3072 {
        sg[i] = 0.8 + ((i % 5) as f32) * 0.03;
    }
    for i in 0..9 {
        q[i] = ((i % 3) as f32 - 1.0) * 0.2 + 0.5;
    }
    let x_b = DeviceBuffer::alloc(&ctx, x.len() * 4)?;
    let sg_b = DeviceBuffer::alloc(&ctx, sg.len() * 4)?;
    let q_b = DeviceBuffer::alloc(&ctx, q.len() * 4)?;
    let y_b = DeviceBuffer::alloc(&ctx, STRIDE * 2)?;
    up(&x_b, &f32s(&x))?;
    up(&sg_b, &f32s(&sg))?;
    up(&q_b, &f32s(&q))?;
    let mut a = NeuRotOutArgs { x: x_b.ptr(), sg: sg_b.ptr(), q: q_b.ptr(), y: y_b.ptr(), rows: 1, out_f32: 0 };
    unsafe {
        k.launch("neu_rotate_out", &LaunchConfig::new([3, 1, 1], [256, 1, 1], &stream), &mut a)?;
    }
    stream.synchronize()?;
    let mut y = vec![0u16; STRIDE];
    y_b.read(0, unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 2) })?;
    let yf: Vec<f32> = y.iter().map(|b| half::f16::from_bits(*b).to_f32()).collect();
    for g in 0..3usize {
        let mut ah = vec![vec![0f32; 256]; 4];
        for h in 0..4usize {
            for t in 0..256usize {
                let z = t + h * 256;
                let mut v = 0f32;
                for b in 0..3usize {
                    v += q[3 * g + b] * sg[b * 1024 + z] * x[b * 1024 + z];
                }
                ah[h][t] = v;
            }
            let mut s = 1usize;
            while s < 256 {
                let mut i = 0;
                while i < 256 {
                    for j in 0..s {
                        let (a0, b0) = (ah[h][i + j], ah[h][i + j + s]);
                        ah[h][i + j] = a0 + b0;
                        ah[h][i + j + s] = a0 - b0;
                    }
                    i += 2 * s;
                }
                s *= 2;
            }
        }
        for hp in 0..4usize {
            for t in 0..256usize {
                let v = ah[0][t] + (if hp & 1 != 0 { -ah[1][t] } else { ah[1][t] })
                    + (if hp & 2 != 0 { -ah[2][t] } else { ah[2][t] })
                    + (if hp == 1 || hp == 2 { -ah[3][t] } else { ah[3][t] });
                let want = v / 32.0;
                let got = yf[g * 1024 + hp * 256 + t];
                assert!((got - want).abs() < 2e-3, "g{g} hp{hp} t{t}: got {got} want {want}");
            }
        }
    }
    Ok(())
}

#[test]
fn normalize_pair_and_gate_match_scalar() -> Result<()> {
    let Some((_d, ctx, stream, k)) = dev()? else { return Ok(()) };
    let mut a = vec![0f32; STRIDE];
    let mut b = vec![0f32; STRIDE];
    for i in 0..STRIDE {
        a[i] = (((i * 17) % 13) as f32 - 6.0) * 0.02;
        b[i] = (((i * 19) % 11) as f32 - 5.0) * 0.03;
    }
    let a_b = DeviceBuffer::alloc(&ctx, a.len() * 4)?;
    let b_b = DeviceBuffer::alloc(&ctx, b.len() * 4)?;
    let z_b = DeviceBuffer::alloc(&ctx, STRIDE * 4)?;
    up(&a_b, &f32s(&a))?;
    up(&b_b, &f32s(&b))?;
    let mut p = NeuNormPairArgs {
        a: a_b.ptr(),
        b: b_b.ptr(),
        z: z_b.ptr(),
        a_off: 1,
        b_off: 2,
        reuse: 0,
        rows: 1,
        _pad: 0,
    };
    unsafe {
        k.launch(
            "neu_normalize_pair",
            &LaunchConfig::new([2, 1, 1], [128, 1, 1], &stream),
            &mut p,
        )?;
    }
    stream.synchronize()?;
    let mut z = vec![0f32; STRIDE];
    z_b.read(0, unsafe { std::slice::from_raw_parts_mut(z.as_mut_ptr() as *mut u8, z.len() * 4) })?;
    for side in 0..2usize {
        let src = if side == 0 { &a[D..2 * D] } else { &b[2 * D..3 * D] };
        let ss: f32 = src.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / D as f32 + 1e-6).sqrt();
        for j in 0..D {
            let want = src[j] * sc;
            let got = z[side * D + j];
            assert!((got - want).abs() < 1e-5, "pair side {side} j{j}: {got} vs {want}");
        }
    }
    // MessageGate
    let mut gain = vec![0f32; D * 64];
    let mut forget = vec![0f32; D * 64];
    for i in 0..D * 64 {
        gain[i] = half::f16::from_f32((((i * 7) % 11) as f32 - 5.0) * 0.03).to_f32();
        forget[i] = half::f16::from_f32((((i * 5) % 13) as f32 - 6.0) * 0.02).to_f32();
    }
    let mut low = vec![0f32; STRIDE];
    let mut mixed = vec![0f32; STRIDE];
    let mut msg = vec![0f32; STRIDE];
    for i in 0..STRIDE {
        low[i] = if i < 64 { (((i * 3) % 7) as f32 - 3.0) * 0.1 } else { 0.0 };
        mixed[i] = (((i * 11) % 5) as f32 - 2.0) * 0.05;
        msg[i] = (((i * 13) % 7) as f32 - 3.0) * 0.04;
    }
    let g_b = DeviceBuffer::alloc(&ctx, gain.len() * 2)?;
    let f_b = DeviceBuffer::alloc(&ctx, forget.len() * 2)?;
    let low_b = DeviceBuffer::alloc(&ctx, low.len() * 4)?;
    let mix_b = DeviceBuffer::alloc(&ctx, mixed.len() * 4)?;
    let msg_b = DeviceBuffer::alloc(&ctx, msg.len() * 4)?;
    let out_b = DeviceBuffer::alloc(&ctx, STRIDE * 4)?;
    up(&g_b, &h16s(&gain))?;
    up(&f_b, &h16s(&forget))?;
    up(&low_b, &f32s(&low))?;
    up(&mix_b, &f32s(&mixed))?;
    up(&msg_b, &f32s(&msg))?;
    let mut mg = NeuMsgGateArgs {
        gain: g_b.ptr(),
        forget: f_b.ptr(),
        low: low_b.ptr(),
        mixed: mix_b.ptr(),
        msg: msg_b.ptr(),
        out: out_b.ptr(),
        x_ch: 1,
        y_ch: 2,
        z_ch: 3,
        rows: 1,
    };
    unsafe {
        k.launch(
            "neu_message_gate",
            &LaunchConfig::new([(D as u32 + 7) / 8, 1, 1], [256, 1, 1], &stream),
            &mut mg,
        )?;
    }
    stream.synchronize()?;
    let mut out = vec![0f32; STRIDE];
    out_b.read(0, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) })?;
    for i in 0..D {
        let ag: f32 = (0..64).map(|j| gain[i * 64 + j] * low[j]).sum();
        let af: f32 = (0..64).map(|j| forget[i * 64 + j] * low[j]).sum();
        let gt = ag.tanh();
        let ft = af.tanh();
        let want = mixed[D + i] * (1.0 - ft) + msg[2 * D + i] * gt;
        let got = out[3 * D + i];
        assert!((got - want).abs() < 1e-4, "gate i{i}: got {got} want {want}");
    }
    Ok(())
}

/// TP=2 host-mapped exchange kernel round trip on 2 GPUs (fast single-token path).
#[test]
fn tp2_exchange_fast_roundtrip() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    cuda::runtime::init()?;
    let Ok(d0) = Device::get(0) else { return Ok(()) };
    let Ok(d1) = Device::get(1) else { return Ok(()) };
    let c0 = Context::primary(&d0)?;
    let c1 = Context::primary(&d1)?;
    let s0 = Stream::new(&c0, 0)?;
    let s1 = Stream::new(&c1, 0)?;
    let k0 = Kernels::load_auto(&c0, Sm::from_cc(d0.compute_capability()?))?;
    let k1 = Kernels::load_auto(&c1, Sm::from_cc(d1.compute_capability()?))?;
    let inbox_bytes = 4 * 256 * D * 4;
    let inbox0 = cuda::runtime::HostMappedBuffer::alloc_zeroed_wc(&c0, inbox_bytes)?;
    let inbox1 = cuda::runtime::HostMappedBuffer::alloc_zeroed_wc(&c0, inbox_bytes)?;
    let flags0 = cuda::runtime::HostMappedBuffer::alloc_zeroed(&c0, 4 * 16 * 8)?;
    let flags1 = cuda::runtime::HostMappedBuffer::alloc_zeroed(&c0, 4 * 16 * 8)?;
    let st0 = DeviceBuffer::alloc(&c0, 512)?;
    st0.zero()?;
    let st1 = DeviceBuffer::alloc(&c1, 512)?;
    st1.zero()?;
    let a: Vec<f32> = (0..D).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..D).map(|i| -(i as f32) * 0.25 + 3.0).collect();
    let src0 = DeviceBuffer::alloc(&c0, D * 4)?;
    src0.write(0, bytemuck::cast_slice(&a))?;
    let src1 = DeviceBuffer::alloc(&c1, D * 4)?;
    src1.write(0, bytemuck::cast_slice(&b))?;
    let dst0 = DeviceBuffer::alloc(&c0, D * 4)?;
    let dst1 = DeviceBuffer::alloc(&c1, D * 4)?;
    let args = |r: usize| -> Result<NeuXchgArgs> { Ok(NeuXchgArgs {
        state: if r == 0 { st0.ptr() } else { st1.ptr() },
        src: if r == 0 { src0.ptr() } else { src1.ptr() },
        dst: if r == 0 { dst0.ptr() } else { dst1.ptr() },
        peer_inbox: if r == 0 { inbox1.device_ptr_for(&c0)? } else { inbox0.device_ptr_for(&c1)? },
        local_inbox: if r == 0 { inbox0.device_ptr_for(&c0)? } else { inbox1.device_ptr_for(&c1)? },
        remote_flag: if r == 0 { flags1.device_ptr_for(&c0)? } else { flags0.device_ptr_for(&c1)? },
        local_flag: if r == 0 { flags0.device_ptr_for(&c0)? } else { flags1.device_ptr_for(&c1)? },
        pack: 0,
        peer_inbox_host: 0,
        elems: D as i32,
        d: D as i32,
        src_off: 0,
        dst_off: 0,
        add_local: 1,
        row_stride: 0,
        slot_stride: (256 * D) as i32,
        sync_idx: 0,
        syncs_per_step: 1,
        rows: 1,
    }) };
    for iter in 0..5 {
        c0.bind()?;
        let mut b0 = NeuXchgArgs { ..args(0)? };
        unsafe { k0.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], &s0), &mut b0)? };
        c1.bind()?;
        let mut b1 = NeuXchgArgs { ..args(1)? };
        unsafe { k1.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], &s1), &mut b1)? };
        c0.bind()?;
        let mut x0 = args(0)?;
        unsafe { k0.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &s0), &mut x0)? };
        c1.bind()?;
        let mut x1 = args(1)?;
        unsafe { k1.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &s1), &mut x1)? };
        s0.synchronize()?;
        s1.synchronize()?;
        let mut o0 = vec![0f32; D];
        let mut o1 = vec![0f32; D];
        dst0.read(0, bytemuck::cast_slice_mut(&mut o0))?;
        dst1.read(0, bytemuck::cast_slice_mut(&mut o1))?;
        for i in 0..D {
            let want = a[i] + b[i];
            assert!((o0[i] - want).abs() < 1e-4, "iter {iter} rank0 idx {i}: {} vs {want}", o0[i]);
            assert!((o1[i] - want).abs() < 1e-4, "iter {iter} rank1 idx {i}: {} vs {want}", o1[i]);
        }
    }
    Ok(())
}

/// Graph-captured TP=2 fast exchange latency floor (cycle through `n` ring sync indices).
#[test]
fn tp2_exchange_graph_latency() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    cuda::runtime::init()?;
    let Ok(d0) = Device::get(0) else { return Ok(()) };
    let Ok(d1) = Device::get(1) else { return Ok(()) };
    let c0 = Context::primary(&d0)?;
    let c1 = Context::primary(&d1)?;
    let s0 = Stream::new(&c0, 0)?;
    let s1 = Stream::new(&c1, 0)?;
    let k0 = Kernels::load_auto(&c0, Sm::from_cc(d0.compute_capability()?))?;
    let k1 = Kernels::load_auto(&c1, Sm::from_cc(d1.compute_capability()?))?;
    let inbox_bytes = 4 * 512 * D * 4;
    let inbox0 = cuda::runtime::HostMappedBuffer::alloc_zeroed_wc(&c0, inbox_bytes)?;
    let inbox1 = cuda::runtime::HostMappedBuffer::alloc_zeroed_wc(&c0, inbox_bytes)?;
    let flags0 = cuda::runtime::HostMappedBuffer::alloc_zeroed(&c0, 4 * 16 * 8)?;
    let flags1 = cuda::runtime::HostMappedBuffer::alloc_zeroed(&c0, 4 * 16 * 8)?;
    let st0 = DeviceBuffer::alloc(&c0, 512)?; st0.zero()?;
    let st1 = DeviceBuffer::alloc(&c1, 512)?; st1.zero()?;
    let src0 = DeviceBuffer::alloc(&c0, D * 4)?;
    let src1 = DeviceBuffer::alloc(&c1, D * 4)?;
    let dst0 = DeviceBuffer::alloc(&c0, D * 4)?;
    let dst1 = DeviceBuffer::alloc(&c1, D * 4)?;
    let mk = |r: usize, sync_idx: i32| -> Result<NeuXchgArgs> {
        Ok(NeuXchgArgs {
            state: if r == 0 { st0.ptr() } else { st1.ptr() },
            src: if r == 0 { src0.ptr() } else { src1.ptr() },
            dst: if r == 0 { dst0.ptr() } else { dst1.ptr() },
            peer_inbox: if r == 0 { inbox1.device_ptr_for(&c0)? } else { inbox0.device_ptr_for(&c1)? },
            local_inbox: if r == 0 { inbox0.device_ptr_for(&c0)? } else { inbox1.device_ptr_for(&c1)? },
            remote_flag: if r == 0 { flags1.device_ptr_for(&c0)? } else { flags0.device_ptr_for(&c1)? },
            local_flag: if r == 0 { flags0.device_ptr_for(&c0)? } else { flags1.device_ptr_for(&c1)? },
            pack: 0, peer_inbox_host: 0,
            elems: D as i32, d: D as i32, src_off: 0, dst_off: 0, add_local: 1,
            row_stride: 0, slot_stride: (512 * D) as i32,
            sync_idx, syncs_per_step: 16, rows: 1,
        })
    };
    // Fixed-slot variant: keep slot 0 only (sync_idx 0 repeated with same seq? seq must increase).
    // Use 16 exchanges per step with sync_idx 0..15 cycling the 4 ring slots.
    let cap0 = {
        c0.bind()?;
        let cap = cuda::runtime::Graph::begin_capture_relaxed(&s0)?;
        let mut b = mk(0, 0)?;
        unsafe { k0.launch("neu_xchg_begin", &LaunchConfig::new([1,1,1],[1,1,1],&s0), &mut b)?; }
        for i in 0..16i32 {
            let mut a = mk(0, i)?;
            unsafe { k0.launch("neu_xchg_fast", &LaunchConfig::new([1,1,1],[256,1,1],&s0), &mut a)?; }
        }
        cap.end()?
    };
    let cap1 = {
        c1.bind()?;
        let cap = cuda::runtime::Graph::begin_capture_relaxed(&s1)?;
        let mut b = mk(1, 0)?;
        unsafe { k1.launch("neu_xchg_begin", &LaunchConfig::new([1,1,1],[1,1,1],&s1), &mut b)?; }
        for i in 0..16i32 {
            let mut a = mk(1, i)?;
            unsafe { k1.launch("neu_xchg_fast", &LaunchConfig::new([1,1,1],[256,1,1],&s1), &mut a)?; }
        }
        cap.end()?
    };
    let g0 = cap0.instantiate(0)?; g0.upload(&s0)?;
    let g1 = cap1.instantiate(0)?; g1.upload(&s1)?;
    let iters = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        c0.bind()?;
        g0.launch(&s0)?;
        c1.bind()?;
        g1.launch(&s1)?;
        s0.synchronize()?;
        s1.synchronize()?;
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("exchange graph: {} replays x16 = {:.2} us/exchange (incl host launch+sync)", dt, dt * 1e6 / (iters as f64 * 16.0));
    Ok(())
}
