//! Micro-benchmarks for the Hy-MT3 (`hunyuan-dense`) CUDA decode kernels on `sm_86` / `sm_120a`.
//!
//! ```text
//! cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_micro -- --ignored --nocapture
//! ```
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{FlintElemArgs, QscLinearArgs};
use cuda::runtime::{Context, Device, DeviceBuffer, Event, Kernels, LaunchConfig, Stream};
use cuda::qsc_cuda::QscLinear;
use std::time::Instant;

fn gpu() -> Option<(usize, Device, Context, Stream, Kernels)> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = match Device::get(ord) {
        Ok(dev) => dev,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA device {ord} required: {e}"),
        Err(_) => return None,
    };
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, dev.sm().ok()?) {
        Ok(kernels) => kernels,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA kernels required: {e}"),
        Err(_) => return None,
    };
    Some((ord, dev, ctx, stream, kernels))
}

fn time_launch(ctx: &Context, stream: &Stream, n: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..8 { f()?; }
    stream.synchronize()?;
    let ev0 = Event::new_timed(ctx)?;
    let ev1 = Event::new_timed(ctx)?;
    ev0.record(stream)?;
    for _ in 0..n { f()?; }
    ev1.record(stream)?;
    ev1.synchronize()?;
    let ms = ev1.elapsed_ms(&ev0)? as f64;
    let _ = Instant::now();
    Ok(ms * 1e3 / n as f64)
}

#[test]
#[ignore]
fn hunyuan_micro_bench() -> Result<()> {
    let Some((_ord, dev, ctx, stream, kernels)) = gpu() else {
        eprintln!("no CUDA device");
        return Ok(());
    };
    println!("device: {} sm {}", dev.name().unwrap_or_default(), dev.sm()?.arch_name());
    let n = 200usize;

    // --- fl_res_add_rmsnorm_q8: m=1 dim=2048 (hidden) and dim=6144 (ffn pre-quant is 2048 too) ---
    for &dim in &[2048usize, 2560, 4096, 5120] {
        for &tpb in &[256u32, 512, 1024] {
            if dim % 32 != 0 { continue; }
            let d_h = DeviceBuffer::alloc(&ctx, dim * 4)?;
            let d_sub = DeviceBuffer::alloc(&ctx, dim * 4)?;
            let d_nw = DeviceBuffer::alloc(&ctx, dim * 4)?;
            let d_bf = DeviceBuffer::alloc(&ctx, dim * 2)?;
            let d_q8 = DeviceBuffer::alloc(&ctx, dim)?;
            let d_ds = DeviceBuffer::alloc(&ctx, (dim / 16) * 8)?;
            let mut a = FlintElemArgs {
                h: d_h.ptr(),
                sub_in: d_sub.ptr(),
                norm_w: d_nw.ptr(),
                out_bf16: d_bf.ptr(),
                out_q8: d_q8.ptr(),
                out_ds: d_ds.ptr(),
                m: 1,
                dim: dim as i32,
                flags: 0,
                eps: 1e-5,
                ..Default::default()
            };
            let us = time_launch(&ctx, &stream, n, || {
                unsafe { kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([1, 1, 1], [tpb, 1, 1], &stream), &mut a) }
            })?;
            let gb = (dim * 4 * 3 + dim * 2 + dim + (dim / 16) * 8) as f64 * n as f64 / 1e9;
            println!("fl_res_add_rmsnorm_q8 m=1 dim={dim} tpb={tpb}: {us:6.2} us  ({:.1} GB/s)", gb / (us * n as f64 / 1e6));
        }
    }

    // --- hy norm vs fl norm correctness at dim 256 (tpb=32) and dim 2048 (tpb=256) ---
    for dim in [256usize, 2048] {
        let n = dim;
        let h: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        let sub: Vec<f32> = (0..n).map(|i| ((i * 13 % 53) as f32 - 26.0) * 0.01).collect();
        let nw: Vec<f32> = (0..n).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
        let mut outs = Vec::new();
        for kname in ["fl_res_add_rmsnorm_q8", "hy_res_add_rmsnorm_q8"] {
            let d_h = DeviceBuffer::alloc(&ctx, n * 4)?;
            let d_sub = DeviceBuffer::alloc(&ctx, n * 4)?;
            let d_nw = DeviceBuffer::alloc(&ctx, n * 4)?;
            let d_bf = DeviceBuffer::alloc(&ctx, n * 2)?;
            let d_q8 = DeviceBuffer::alloc(&ctx, n)?;
            let d_ds = DeviceBuffer::alloc(&ctx, (n / 16) * 8)?;
            d_h.write(0, bytemuck::cast_slice(&h))?;
            d_sub.write(0, bytemuck::cast_slice(&sub))?;
            d_nw.write(0, bytemuck::cast_slice(&nw))?;
            let mut a = FlintElemArgs {
                h: d_h.ptr(), sub_in: d_sub.ptr(), norm_w: d_nw.ptr(),
                out_bf16: d_bf.ptr(), out_q8: d_q8.ptr(), out_ds: d_ds.ptr(),
                m: 1, dim: n as i32, flags: 0, eps: 1e-5, ..Default::default()
            };
            let tpb = if kname.starts_with("hy_") { (n / 8) as u32 } else { 256 };
            unsafe { kernels.launch(kname, &LaunchConfig::new([1, 1, 1], [tpb, 1, 1], &stream), &mut a)? };
            stream.synchronize()?;
            let mut bf = vec![0u16; n];
            d_bf.read(0, bytemuck::cast_slice_mut(&mut bf))?;
            let mut q8 = vec![0i8; n];
            d_q8.read(0, bytemuck::cast_slice_mut(&mut q8))?;
            let mut ds = vec![0f32; (n / 16) * 2];
            d_ds.read(0, bytemuck::cast_slice_mut(&mut ds))?;
            outs.push((bf, q8, ds, h.clone()));
        }
        let (b0, q0, ds0, _) = &outs[0];
        let (b1, q1, ds1, _) = &outs[1];
        let bf_eq = b0 == b1;
        let q8_eq = q0 == q1;
        let ds_max = ds0.iter().zip(ds1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("norm compare dim={dim}: bf16_eq={bf_eq} q8_eq={q8_eq} ds_max={ds_max}");
    }

    // --- empty-kernel launch floor ---
    let d_h = DeviceBuffer::alloc(&ctx, 2048 * 4)?;
    let _d_nw = DeviceBuffer::alloc(&ctx, 2048 * 4)?;
    let d_bf = DeviceBuffer::alloc(&ctx, 2048 * 2)?;
    let d_q8 = DeviceBuffer::alloc(&ctx, 2048)?;
    let d_ds = DeviceBuffer::alloc(&ctx, 128 * 8)?;
    let mut tiny = FlintElemArgs { h: d_h.ptr(), sub_in: 0, norm_w: 0, out_bf16: d_bf.ptr(), out_q8: d_q8.ptr(), out_ds: d_ds.ptr(), m: 1, dim: 2048, flags: 2, eps: 1e-5, ..Default::default() };
    let us = time_launch(&ctx, &stream, n, || unsafe {
        kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut tiny)
    })?;
    println!("fl_res_add_rmsnorm_q8 skip_add+no-norm m=1 dim=2048: {us:6.2} us (launch floor)");

    // --- fl_swiglu_q8 m=1 dim=6144 ---
    let dim = 6144usize;
    let d_gate = DeviceBuffer::alloc(&ctx, 2 * dim * 4)?;
    let d_bf = DeviceBuffer::alloc(&ctx, dim * 2)?;
    let d_q8 = DeviceBuffer::alloc(&ctx, dim)?;
    let d_ds = DeviceBuffer::alloc(&ctx, (dim / 16) * 8)?;
    for &gx in &[24u32, 96] {
        let mut sw = cuda::params::FlintMoeArgs {
            gate_in: d_gate.ptr(),
            up_in: d_gate.ptr() + (dim * 4) as u64,
            sw_bf16: d_bf.ptr(),
            sw_q8: d_q8.ptr(),
            sw_ds: d_ds.ptr(),
            m: 1,
            dim: dim as i32,
            gating_and_flags: 0,
            ..Default::default()
        };
        let us = time_launch(&ctx, &stream, n, || unsafe {
            kernels.launch("fl_swiglu_q8", &LaunchConfig::new([gx, 1, 1], [256, 1, 1], &stream), &mut sw)
        })?;
        println!("fl_swiglu_q8 m=1 dim=6144 gridx={gx}: {us:6.2} us");
    }

    // --- fl_attn_decode_gqa8_part + fl_attn_reduce_sink_q8 for pos=256 (16 heads, 4 kv, hd=128) ---
    let (nh, nkv, hd, kv_len) = (16usize, 4usize, 128usize, 8192usize);
    let d_q = DeviceBuffer::alloc(&ctx, nh * hd * 4)?;
    let d_kv = DeviceBuffer::alloc(&ctx, 32 * kv_len * 2 * nkv * 64 * 4)?;
    let d_po = DeviceBuffer::alloc(&ctx, 4 * 64 * nh * hd * 4)?;
    let d_ml = DeviceBuffer::alloc(&ctx, 4 * 64 * nh * 8)?;
    let d_abf = DeviceBuffer::alloc(&ctx, nh * hd * 2)?;
    let d_aq8 = DeviceBuffer::alloc(&ctx, nh * hd)?;
    let d_ads = DeviceBuffer::alloc(&ctx, (nh * hd / 16) * 8)?;
    let d_sinks = DeviceBuffer::alloc(&ctx, nh * 4)?;
    let sinks_v = vec![-1.0e30f32; nh];
    d_sinks.write(0, bytemuck::cast_slice(&sinks_v))?;
    let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
    for &pos in &[256u32, 1024, 4096] {
        d_frame.write(0, bytemuck::cast_slice(&[pos, 0, 0, 1]))?;
        for &sk in &[1i32, 4, 8, 16, 32, 64] {
            let mut aa = cuda::params::FlintAttnArgs {
                q: d_q.ptr(), k_in: 0, v_in: 0, qk_norms: 0, sinks: d_sinks.ptr(),
                kv_cache: d_kv.ptr(), part_o: d_po.ptr(), part_ml: d_ml.ptr(),
                out_bf16: d_abf.ptr(), out_q8: d_aq8.ptr(), out_ds: d_ads.ptr(),
                frame: d_frame.ptr(), m: 1, layer_slot: 0, kv_len: kv_len as i32,
                n_head: nh as i32, n_kv: nkv as i32, n_swa: 0,
                split_k_and_flags: sk, eps: 1e-5, rope_base: 10_000.0,
                kq_scale: 1.0 / (hd as f32).sqrt(),
            };
            let d_us = time_launch(&ctx, &stream, n, || {
                let mut a2 = aa;
                a2.q = d_q.ptr(); a2.kv_cache = d_kv.ptr();
                unsafe { kernels.launch("fl_attn_decode_gqa8_part", &LaunchConfig::new([nkv as u32, sk as u32, 1], [256, 1, 1], &stream), &mut a2) }
            })?;
            let r_us = time_launch(&ctx, &stream, n, || {
                let mut a2 = aa;
                unsafe { kernels.launch("hy_attn_reduce_sink_q8", &LaunchConfig::new([(nh * 4) as u32, 1, 1], [128, 1, 1], &stream), &mut a2) }
            })?;
            println!("attn m=1 pos={pos:>5} split_k={sk:>2}: decode={d_us:6.2} us  reduce={r_us:6.2} us  total={:6.2} us", d_us + r_us);
            let _ = &mut aa;
        }
    }

    // --- qsc GEMV M=1 on synthetic Q4_K 12288x2048, Q6_K 2048x6144, Q8_0 3072x2048, Q8_0 2048x2048 ---
    let tmp = tempfile::tempdir()?;
    for (name, canon, rows, cols) in [
        ("q4k_12288x2048", quant::Canonical::Q4K, 12288usize, 2048usize),
        ("q6k_2048x6144", quant::Canonical::Q6K, 2048, 6144),
        ("q8_3072x2048", quant::Canonical::Q8, 3072, 2048),
        ("q8_2048x2048", quant::Canonical::Q8, 2048, 2048),
    ] {
        let gg = tmp.path().join(format!("{name}.gguf"));
        let sc_path = gg.with_extension("qsc");
        let n_elems = rows * cols;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let mut bytes = vec![0u8; n_elems / be * bb];
        // deterministic non-zero noise (avoid denormals)
        let mut s = 0x1234_5678u64;
        for b in bytes.iter_mut() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *b = (s >> 24) as u8; }
        // write a tiny GGUF containing just this tensor
        let mut kv = Vec::new();
        autolocal_put_str(&mut kv, "general.architecture");
        kv.extend_from_slice(&8u32.to_le_bytes());
        autolocal_put_str(&mut kv, "test");
        let gguf_type = (0..=50u32).find(|&id| gguf::GgufType::from_u32(id) == Some(canon.ggml())).unwrap();
        let g = write_single(&gg, &kv, &format!("w_{name}.weight"), &[cols as u64, rows as u64], gguf_type, &bytes)?;
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let w = QscLinear::upload_full(&ctx, &sc, &format!("w_{name}.weight"), None, true)?;
        let d_x = DeviceBuffer::alloc(&ctx, cols)?;
        let d_xds = DeviceBuffer::alloc(&ctx, (cols / 16) * 8)?;
        let d_out = DeviceBuffer::alloc(&ctx, rows * 4)?;
        let mut la = QscLinearArgs {
            codes: 0, params: 0, x: d_x.ptr(), x_q8_ds: d_xds.ptr(), tensor_sc: 0,
            out: d_out.ptr(), m: 1, n: rows as i32, k: cols as i32, fmt: 0, mode: 1,
            softcap: 0.0, unpadded_n: 0, x_is_q8: 1,
        };
        let us = time_launch(&ctx, &stream, n, || {
            w.launch_prequant(&kernels, &stream, 0, d_x.ptr(), d_xds.ptr(), d_out.ptr(), 1, 1, 0.0, 0)
        })?;
        let gb = (bytes.len() + cols + (cols / 16) * 8 + rows * 4) as f64 * n as f64 / 1e9;
        println!("gemv m=1 {name}: {us:6.2} us  ({:.1} GB/s of 936.0)", gb / (us * n as f64 / 1e6));
        // Try alternate kernels for m=1 (coal 1-row/warp + 4row variants when available).
        let coal = match canon {
            quant::Canonical::Q4K => Some(("qsc_gemv_q4k_m8_coal", rows.div_ceil(4))),
            quant::Canonical::Q6K => Some(("qsc_gemv_q6k_m8_coal", rows.div_ceil(4))),
            quant::Canonical::Q8 => Some(("qsc_gemv_q8_m8_coal", rows.div_ceil(4))),
            _ => None,
        };
        if let Some((kname, gx)) = coal {
            la.codes = w.codes.ptr();
            la.params = w.params.as_ref().map_or(0, |b| b.ptr());
            la.x = d_x.ptr();
            la.x_q8_ds = d_xds.ptr();
            la.out = d_out.ptr();
            la.m = 1;
            la.x_is_q8 = 1;
            la.mode = 1;
            let us2 = time_launch(&ctx, &stream, n, || unsafe {
                kernels.launch(kname, &LaunchConfig::new([gx as u32, 1, 1], [128, 1, 1], &stream), &mut la)
            })?;
            println!("  {kname}: {us2:6.2} us  ({:.1} GB/s)", gb / (us2 * n as f64 / 1e6));
        }
        // Split-K variant (grid = rows/4 x split_k), deterministic partial planes
        let sk_name = match canon {
            quant::Canonical::Q4K => Some("qsc_gemv_q4k_m1_sk"),
            quant::Canonical::Q6K => Some("qsc_gemv_q6k_m1_sk"),
            quant::Canonical::Q8 => Some("qsc_gemv_q8_m1_sk"),
            _ => None,
        };
        if let Some(kname) = sk_name {
            la.codes = w.codes.ptr();
            la.params = w.params.as_ref().map_or(0, |b| b.ptr());
            la.x = d_x.ptr();
            la.x_q8_ds = d_xds.ptr();
            la.out = d_out.ptr();
            la.m = 1;
            la.x_is_q8 = 1;
            la.mode = 1;
            for sk in [1usize, 2, 4] {
                let need = sk * rows * 4;
                if d_out.len() < need {
                    let b = DeviceBuffer::alloc(&ctx, need)?;
                    la.out = b.ptr();
                    let us3 = time_launch(&ctx, &stream, n, || unsafe {
                        kernels.launch(kname, &LaunchConfig::new([rows.div_ceil(4) as u32, sk as u32, 1], [128, 1, 1], &stream), &mut la)
                    })?;
                    // add a tiny reduce estimate: not needed for relative compare
                    println!("  {kname} sk={sk}: {us3:6.2} us  ({:.1} GB/s)", gb / (us3 * n as f64 / 1e6));
                    la.out = d_out.ptr();
                } else {
                    let us3 = time_launch(&ctx, &stream, n, || unsafe {
                        kernels.launch(kname, &LaunchConfig::new([rows.div_ceil(4) as u32, sk as u32, 1], [128, 1, 1], &stream), &mut la)
                    })?;
                    println!("  {kname} sk={sk}: {us3:6.2} us  ({:.1} GB/s)", gb / (us3 * n as f64 / 1e6));
                }
            }
        }
        let _ = &mut la;
    }
    Ok(())
}

fn autolocal_put_str(v: &mut Vec<u8>, s: &str) {
    v.extend_from_slice(&(s.len() as u64).to_le_bytes());
    v.extend_from_slice(s.as_bytes());
}

fn write_single(
    path: &std::path::Path,
    kvs: &[u8],
    name: &str,
    dims: &[u64],
    ty: u32,
    bytes: &[u8],
) -> Result<gguf::Gguf> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // ntensors
    hdr.extend_from_slice(&1u64.to_le_bytes()); // n_kv
    hdr.extend_from_slice(kvs);
    autolocal_put_str(&mut hdr, name);
    hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
    hdr.extend_from_slice(&ty.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes()); // offset
    let ds = hdr.len().next_multiple_of(32);
    hdr.resize(ds, 0);
    hdr.extend_from_slice(bytes);
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    std::fs::write(path, hdr)?;
    Ok(gguf::Gguf::open(path)?)
}
