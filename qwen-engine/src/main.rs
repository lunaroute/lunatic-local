mod compute;
mod reference;
mod vk;

use anyhow::Result;

const GIB: f64 = (1u64 << 30) as f64;

fn include_spv(name: &str) -> &'static [u8] {
    match name {
        "bw_read" => include_bytes!(concat!(env!("OUT_DIR"), "/bw_read.spv")),
        "gemv_iq4xs" => include_bytes!(concat!(env!("OUT_DIR"), "/gemv_iq4xs.spv")),
        "quantize_q8" => include_bytes!(concat!(env!("OUT_DIR"), "/quantize_q8.spv")),
        "quantize_q8n" => include_bytes!(concat!(env!("OUT_DIR"), "/quantize_q8n.spv")),
        "gemv_iq4xs_v2" => include_bytes!(concat!(env!("OUT_DIR"), "/gemv_iq4xs_v2.spv")),
        "gemv_iq4xs_v3" => include_bytes!(concat!(env!("OUT_DIR"), "/gemv_iq4xs_v3.spv")),
        other => panic!("unknown shader {other}"),
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPc {
    n_rows: u32,
    n_blocks: u32,
    n_sub: u32,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("info");

    let gpu = vk::Gpu::new()?;
    match cmd {
        "info" => print!("{}", gpu.info()),
        "bw" => bw(&gpu, &args[2..])?,
        "gemv" => gemv(&gpu, &args[2..])?,
        "gemv2" => gemv2(&gpu, &args[2..])?,
        "gemv3" => gemv3(&gpu, &args[2..])?,
        other => anyhow::bail!("unknown command {other} (info|bw|gemv)"),
    }
    Ok(())
}

fn bw(gpu: &vk::Gpu, args: &[String]) -> Result<()> {
    let size_gib: f64 = args.first().map(|s| s.parse().unwrap()).unwrap_or(3.9);
    let bytes = (size_gib * GIB) as u64 & !15;
    let local_size: u32 = 256;

    println!("streaming-read probe: {:.2} GiB", bytes as f64 / GIB);

    let src = gpu.alloc(bytes)?;
    let n_vec4 = bytes / 16;

    unsafe {
        let s = src.as_slice_mut(bytes as usize);
        let mut x: u64 = 0x243F6A8885A308D3;
        for chunk in s.chunks_exact_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }

    for &threads in &[65_536u32, 262_144, 1_048_576, 2_097_152] {
        let out = gpu.alloc((threads as u64) * 4)?;
        let pipe = gpu.new_pipe(include_spv("bw_read"), &[&src, &out], 8, local_size, &[(0, local_size)])?;
        let groups = threads / local_size;
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Pc {
            n_vec4: u32,
            n_threads: u32,
        }
        let pc = Pc { n_vec4: n_vec4 as u32, n_threads: threads };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 1)?;
        let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 5)?;
        println!(
            "  {:>9} threads ({:>5} wg): {:>8.1} GB/s   ({:.2} ms)",
            threads,
            groups,
            bytes as f64 / secs / 1e9,
            secs * 1e3
        );
    }
    Ok(())
}

/// Build a weight buffer of `rows * n_blocks * 34` u32 filled with pseudo-random
/// bytes. Random payload keeps scale values sane enough for timing purposes;
/// numerical correctness is checked separately by `self_check`.
fn fill_random_weights(gpu: &vk::Gpu, rows: u32, n_blocks: u32) -> Result<compute::Buf> {
    let u32s = rows as u64 * n_blocks as u64 * 34;
    let buf = gpu.alloc(u32s * 4)?;
    unsafe {
        let s = buf.as_slice_mut((u32s * 4) as usize);
        let mut x: u64 = 0x9E3779B97F4A7C15;
        for chunk in s.chunks_exact_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }
    Ok(buf)
}

fn gemv(gpu: &vk::Gpu, args: &[String]) -> Result<()> {
    let rows: u32 = args.first().map(|s| s.parse().unwrap()).unwrap_or(17408);
    let k: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(5120);

    if !self_check(gpu)? {
        anyhow::bail!("GEMV correctness check FAILED");
    }
    println!("correctness: OK");

    let local_size: u32 = 256; // 8 warps per workgroup
    let n_blocks = k / 256;
    let n_sub = k / 32;
    let wbuf = fill_random_weights(gpu, rows, n_blocks)?;

    // activations: k f32 values
    let xbuf = gpu.alloc(k as u64 * 4)?;
    unsafe {
        let s = xbuf.as_slice_mut(k as usize * 4);
        let vals: &mut [f32] = bytemuck::cast_slice_mut(s);
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin() * 2.5) + 0.1;
        }
    }
    let q8buf = gpu.alloc(n_sub as u64 * 8 * 4)?;
    let scbuf = gpu.alloc(n_sub as u64 * 4)?;
    let obuf = gpu.alloc(rows as u64 * 4)?;

    // quantize activations once
    {
        let pipe = gpu.new_pipe(include_spv("quantize_q8"), &[&xbuf, &q8buf, &scbuf], 4, 64, &[(0, 64)])?;
        gpu.run(&pipe, bytemuck::bytes_of(&n_sub), n_sub.div_ceil(64), 1)?;
    }

    let pipe = gpu.new_pipe(
        include_spv("gemv_iq4xs"),
        &[&wbuf, &q8buf, &scbuf, &obuf],
        12,
        local_size,
        &[(0, local_size)],
    )?;
    let pc = GemvPc { n_rows: rows, n_blocks, n_sub };
    let groups = rows.div_ceil(local_size / 32);

    gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 1)?;
    let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 5)?;

    let bytes = rows as f64 * (n_blocks as f64 * 136.0);
    let gbs = bytes / secs / 1e9;
    println!(
        "gemv {}x{} : {:.1} MB, {:.2} ms, {:.1} GB/s  ({:.2} GiB streamed)",
        rows,
        k,
        bytes / 1e6,
        secs * 1e3,
        gbs,
        bytes / GIB
    );
    // projected single-token decode rate if the whole 13.36 GiB model streamed at this rate
    let model_bytes = 14_341_914_624.0;
    println!(
        "  extrapolated full-model decode: {:.2} tok/s   (ceiling at 101.8 GB/s: {:.2})",
        gbs * 1e9 / model_bytes,
        101.8e9 / model_bytes
    );
    Ok(())
}

/// Validate the dp4a kernel against an f32 reference on a small matrix.
fn self_check(gpu: &vk::Gpu) -> Result<bool> {
    let rows = 8u32;
    let k = 512u32;
    let n_blocks = k / 256;
    let n_sub = k / 32;

    // deterministic weights + activations
    let w_u32s = rows as u64 * n_blocks as u64 * 34;
    let mut w_bytes = vec![0u8; (w_u32s * 4) as usize];
    let mut x: u64 = 0xDEADBEEF12345678;
    for b in w_bytes.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    // force benign fp16 scales: rewrite d for each block
    for r in 0..rows as u64 {
        for b in 0..n_blocks as u64 {
            let base = ((r * n_blocks as u64 + b) * 136) as usize;
            let d = half::f16::from_f32(0.013 + 0.001 * (r as f32 + b as f32));
            w_bytes[base..base + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
    }
    let acts: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.21).sin() * 1.7 + 0.05).collect();

    let wbuf = gpu.alloc(w_u32s * 4)?;
    gpu.write_buf(&wbuf, &w_bytes)?;
    let xbuf = gpu.alloc(k as u64 * 4)?;
    gpu.write_buf(&xbuf, bytemuck::cast_slice(&acts))?;
    let q8buf = gpu.alloc(n_sub as u64 * 8 * 4)?;
    let scbuf = gpu.alloc(n_sub as u64 * 4)?;
    let obuf = gpu.alloc(rows as u64 * 4)?;

    {
        let pipe = gpu.new_pipe(include_spv("quantize_q8"), &[&xbuf, &q8buf, &scbuf], 4, 64, &[(0, 64)])?;
        gpu.run(&pipe, bytemuck::bytes_of(&n_sub), n_sub.div_ceil(64), 1)?;
    }
    let pipe = gpu.new_pipe(
        include_spv("gemv_iq4xs"),
        &[&wbuf, &q8buf, &scbuf, &obuf],
        12,
        256,
        &[(0, 256)],
    )?;
    let pc = GemvPc { n_rows: rows, n_blocks, n_sub };
    gpu.run(&pipe, bytemuck::bytes_of(&pc), rows.div_ceil(8), 1)?;

    let mut gpu_out = vec![0f32; rows as usize];
    gpu.read_buf(&obuf, bytemuck::cast_slice_mut(&mut gpu_out))?;

    // reference: same int8 activation quantization, exact f32 weights
    let reference = reference::gemv_iq4xs_ref(&w_bytes, &acts, rows, k);

    let mut ok = true;
    for r in 0..rows as usize {
        let (g, e) = (gpu_out[r], reference[r]);
        let rel = if e.abs() > 1e-6 { (g - e).abs() / e.abs() } else { (g - e).abs() };
        if rel > 2e-3 {
            println!("  row {r}: gpu={g:.6} ref={e:.6} rel={rel:.2e}  MISMATCH");
            ok = false;
        }
    }
    if ok {
        println!("  (8x512 spot check, rel err < 2e-3)");
    }
    Ok(ok)
}

/// Split plain IQ4_XS blocks (136 B) into the v2 SoA layout.
fn repack(w_bytes: &[u8], blocks: u64) -> (Vec<u8>, Vec<u8>) {
    let mut qs = vec![0u8; blocks as usize * 128];
    let mut sc = vec![0u8; blocks as usize * 8];
    for b in 0..blocks as usize {
        let src = b * 136;
        sc[b * 8..b * 8 + 8].copy_from_slice(&w_bytes[src..src + 8]);
        qs[b * 128..b * 128 + 128].copy_from_slice(&w_bytes[src + 8..src + 136]);
    }
    (qs, sc)
}

fn self_check_v2(gpu: &vk::Gpu) -> Result<bool> {
    let rows = 8u32;
    let k = 1024u32;
    let n_blocks = k / 256;
    let n_sub = k / 32;

    let mut w_bytes = vec![0u8; rows as usize * n_blocks as usize * 136];
    let mut x: u64 = 0x1BADB002F00DBEEF;
    for b in w_bytes.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    for r in 0..rows {
        for b in 0..n_blocks {
            let base = (r as usize * n_blocks as usize + b as usize) * 136;
            let d = half::f16::from_f32(0.011 + 0.0007 * (r + b) as f32);
            w_bytes[base..base + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
    }
    let acts: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.17).cos() * 2.1 - 0.3).collect();

    let (qs, sc) = repack(&w_bytes, rows as u64 * n_blocks as u64);
    let qsb = gpu.alloc(qs.len() as u64)?;
    gpu.write_buf(&qsb, &qs)?;
    let scb = gpu.alloc(sc.len() as u64)?;
    gpu.write_buf(&scb, &sc)?;
    let xbuf = gpu.alloc(k as u64 * 4)?;
    gpu.write_buf(&xbuf, bytemuck::cast_slice(&acts))?;
    let q8buf = gpu.alloc(n_sub as u64 * 8 * 4)?;
    let scbuf = gpu.alloc(n_sub as u64 * 4)?;
    let obuf = gpu.alloc(rows as u64 * 4)?;

    {
        let pipe = gpu.new_pipe(include_spv("quantize_q8n"), &[&xbuf, &q8buf, &scbuf], 4, 64, &[(0, 64)])?;
        gpu.run(&pipe, bytemuck::bytes_of(&n_sub), n_sub.div_ceil(64), 1)?;
    }
    let pipe = gpu.new_pipe(
        include_spv("gemv_iq4xs_v2"),
        &[&qsb, &scb, &q8buf, &scbuf, &obuf],
        8,
        256,
        &[(0, 256)],
    )?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pc { n_rows: u32, n_blocks: u32 }
    let pc = Pc { n_rows: rows, n_blocks };
    gpu.run(&pipe, bytemuck::bytes_of(&pc), rows.div_ceil(8), 1)?;

    let mut gpu_out = vec![0f32; rows as usize];
    gpu.read_buf(&obuf, bytemuck::cast_slice_mut(&mut gpu_out))?;
    let reference = reference::gemv_iq4xs_ref(&w_bytes, &acts, rows, k);

    let mut ok = true;
    for r in 0..rows as usize {
        let (g, e) = (gpu_out[r], reference[r]);
        let rel = if e.abs() > 1e-6 { (g - e).abs() / e.abs() } else { (g - e).abs() };
        if rel > 3e-3 {
            println!("  v2 row {r}: gpu={g:.6} ref={e:.6} rel={rel:.2e}  MISMATCH");
            ok = false;
        }
    }
    Ok(ok)
}

fn gemv2(gpu: &vk::Gpu, args: &[String]) -> Result<()> {
    let rows: u32 = args.first().map(|s| s.parse().unwrap()).unwrap_or(17408);
    let k: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(5120);
    if k % 1024 != 0 { anyhow::bail!("k must be a multiple of 1024"); }

    if !self_check_v2(gpu)? {
        anyhow::bail!("v2 correctness FAILED");
    }
    println!("v2 correctness: OK");

    let local_size: u32 = 256;
    let n_blocks = k / 256;
    let n_sub = k / 32;

    // repacked streams, straight into the perf buffers
    let qs_bytes = rows as u64 * n_blocks as u64 * 128;
    let qsb = gpu.alloc(qs_bytes)?;
    let scb = gpu.alloc(rows as u64 * n_blocks as u64 * 8)?;
    unsafe {
        let s = qsb.as_slice_mut(qs_bytes as usize);
        let mut x: u64 = 0x9E3779B97F4A7C15;
        for chunk in s.chunks_exact_mut(8) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
        let s2 = scb.as_slice_mut((rows as u64 * n_blocks as u64 * 8) as usize);
        for chunk in s2.chunks_exact_mut(8) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }

    let xbuf = gpu.alloc(k as u64 * 4)?;
    unsafe {
        let s = xbuf.as_slice_mut(k as usize * 4);
        let vals: &mut [f32] = bytemuck::cast_slice_mut(s);
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin() * 2.5) + 0.1;
        }
    }
    let q8buf = gpu.alloc(n_sub as u64 * 8 * 4)?;
    let scbuf = gpu.alloc(n_sub as u64 * 4)?;
    let obuf = gpu.alloc(rows as u64 * 4)?;
    {
        let pipe = gpu.new_pipe(include_spv("quantize_q8n"), &[&xbuf, &q8buf, &scbuf], 4, 64, &[(0, 64)])?;
        gpu.run(&pipe, bytemuck::bytes_of(&n_sub), n_sub.div_ceil(64), 1)?;
    }

    let pipe = gpu.new_pipe(
        include_spv("gemv_iq4xs_v2"),
        &[&qsb, &scb, &q8buf, &scbuf, &obuf],
        8, local_size, &[(0, local_size)],
    )?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pc { n_rows: u32, n_blocks: u32 }
    let pc = Pc { n_rows: rows, n_blocks };
    let groups = rows.div_ceil(local_size / 32);

    gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 1)?;
    let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 5)?;

    let bytes = rows as f64 * (n_blocks as f64 * 136.0);
    let gbs = bytes / secs / 1e9;
    let model_bytes = 14_341_914_624.0;
    println!(
        "gemv2 {}x{} : {:.1} MB, {:.2} ms, {:.1} GB/s   -> {:.2} tok/s projected (ceiling {:.2})",
        rows, k, bytes / 1e6, secs * 1e3, gbs,
        gbs * 1e9 / model_bytes, 101.8e9 / model_bytes
    );
    Ok(())
}

fn gemv3(gpu: &vk::Gpu, args: &[String]) -> Result<()> {
    let rows: u32 = args.first().map(|s| s.parse().unwrap()).unwrap_or(17408);
    let k: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(5120);
    let r_per_warp: u32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(2);
    let local_size: u32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(256);
    if k % 1024 != 0 { anyhow::bail!("k must be a multiple of 1024"); }

    let n_blocks = k / 256;
    let n_sub = k / 32;

    let qs_bytes = rows as u64 * n_blocks as u64 * 128;
    let qsb = gpu.alloc(qs_bytes)?;
    let scb = gpu.alloc(rows as u64 * n_blocks as u64 * 8)?;
    unsafe {
        let s = qsb.as_slice_mut(qs_bytes as usize);
        let mut x: u64 = 0x9E3779B97F4A7C15;
        for chunk in s.chunks_exact_mut(8) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
        let s2 = scb.as_slice_mut((rows as u64 * n_blocks as u64 * 8) as usize);
        for chunk in s2.chunks_exact_mut(8) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }

    let xbuf = gpu.alloc(k as u64 * 4)?;
    unsafe {
        let s = xbuf.as_slice_mut(k as usize * 4);
        let vals: &mut [f32] = bytemuck::cast_slice_mut(s);
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin() * 2.5) + 0.1;
        }
    }
    let q8buf = gpu.alloc(n_sub as u64 * 8 * 4)?;
    let scbuf = gpu.alloc(n_sub as u64 * 4)?;
    let obuf = gpu.alloc(rows as u64 * 4)?;
    {
        let pipe = gpu.new_pipe(include_spv("quantize_q8n"), &[&xbuf, &q8buf, &scbuf], 4, 64, &[(0, 64)])?;
        gpu.run(&pipe, bytemuck::bytes_of(&n_sub), n_sub.div_ceil(64), 1)?;
    }

    let pipe = gpu.new_pipe(
        include_spv("gemv_iq4xs_v3"),
        &[&qsb, &scb, &q8buf, &scbuf, &obuf],
        8, local_size, &[(0, local_size), (1, r_per_warp)],
    )?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pc { n_rows: u32, n_blocks: u32 }
    let pc = Pc { n_rows: rows, n_blocks };
    let warps = local_size / 32;
    let groups = rows.div_ceil(warps * r_per_warp);

    gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 1)?;
    let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), groups, 5)?;

    let bytes = rows as f64 * (n_blocks as f64 * 136.0);
    let gbs = bytes / secs / 1e9;
    let model_bytes = 14_341_914_624.0;
    println!(
        "gemv3 R={} ls={} {}x{} : {:.1} MB, {:.3} ms, {:.1} GB/s -> {:.2} tok/s projected",
        r_per_warp, local_size, rows, k, bytes / 1e6, secs * 1e3, gbs,
        gbs * 1e9 / model_bytes
    );
    Ok(())
}
