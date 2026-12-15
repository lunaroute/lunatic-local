#![cfg(target_os = "macos")]
//! Apple Silicon Metal 4 zero-copy `.qsc` verification, multi-format parity,
//! decode GEMV bandwidth saturation, and 1,200-dispatch/tok `RecordedCmd` latency suite.

use kernels::inkling::{pipe_nvfp4_id, pipe_q8_m, PcNvfp4Id, PcQ8};
use quant::{dequant_row, quantize_acts, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Gpu, Item};

fn build_min_gguf(tensors: &[(&str, u32, &[u64], &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
    // KV: general.architecture = "qwen35"
    let key = b"general.architecture";
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(&8u32.to_le_bytes()); // STRING
    let val = b"qwen35";
    out.extend_from_slice(&(val.len() as u64).to_le_bytes());
    out.extend_from_slice(val);

    let mut cur_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for &(name, ty_id, dims, data) in tensors {
        offsets.push(cur_off);
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty_id.to_le_bytes());
        out.extend_from_slice(&cur_off.to_le_bytes());
        cur_off = (cur_off + data.len() as u64).next_multiple_of(32);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_base = out.len();
    for (i, &(_, _, _, data)) in tensors.iter().enumerate() {
        let target = data_base + offsets[i] as usize;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(data);
    }
    out
}

fn synth_raw_blocks(canon: Canonical, rows: usize, k: usize) -> Vec<u8> {
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    let f16_small = half::f16::from_f32(0.0125).to_le_bytes();
    let f16_min = half::f16::from_f32(0.005).to_le_bytes();
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            for j in 0..bb {
                raw[off + j] = ((r * 37 + b * 19 + j * 13 + 7) & 0xFF) as u8;
            }
            match canon {
                Canonical::F16 | Canonical::Q8 | Canonical::Iq4Nl | Canonical::Iq4Xs
                | Canonical::Iq3Xxs | Canonical::Iq3S | Canonical::Q5_0 => {
                    raw[off..off + 2].copy_from_slice(&f16_small);
                }
                Canonical::Q4K | Canonical::Q5K => {
                    raw[off..off + 2].copy_from_slice(&f16_small);
                    raw[off + 2..off + 4].copy_from_slice(&f16_min);
                }
                Canonical::Q6K => {
                    raw[off + 208..off + 210].copy_from_slice(&f16_small);
                }
                Canonical::Q3K => {
                    raw[off + 108..off + 110].copy_from_slice(&f16_small);
                }
                Canonical::Q2K => {
                    raw[off + 80..off + 82].copy_from_slice(&f16_small);
                    raw[off + 82..off + 84].copy_from_slice(&f16_min);
                }
                Canonical::Nvfp4 => {
                    for s in 0..4 {
                        raw[off + s] = 0x30;
                    }
                }
                Canonical::Bf16 => {
                    for j in (0..bb).step_by(2) {
                        let v = 0.02f32 * (((r + b + j) % 17) as f32 - 8.0);
                        let bits = (v.to_bits() >> 16) as u16;
                        raw[off + j..off + j + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                _ => {}
            }
        }
    }
    raw
}

fn try_metal_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but vk::Gpu::new() failed: {e}");
            }
            eprintln!("skipping live Apple Silicon GPU execution test (headless/paravirtualized runner): {e}");
            None
        }
    }
}

#[test]
fn apple_silicon_metal_shader_manifest_is_valid() {
    // Runs on every macOS PR/CI runner (even virtualized runners without hardware Apple7+ GPU)
    // to verify all 38 hand-written Apple Silicon MSL shaders & LMTL slot contracts.
    let expected_shaders = [
        "attn",
        "bw_read",
        "deltarule",
        "dspark_ops",
        "elementwise",
        "flag",
        "flint_attn",
        "flint_ops",
        "gemm_f32",
        "gemm_kq",
        "gemm_misc_moe",
        "gemm_nvfp4_moe",
        "gemm_q8",
        "gemv",
        "gemv_id_misc",
        "gemv_iq3",
        "gemv_kq",
        "gemv_l4t",
        "gemv_nvfp4_id",
        "gemv_q8",
        "ink_attn",
        "ink_attn_prefill",
        "ink_kv_prep",
        "ink_ops",
        "q6kp_screen",
        "qwen4_gdn",
        "qwen4_gdn_chunk",
        "qwen4_mm",
        "qwen4_moe_mm",
        "qwen4_ops",
        "qwen4_pf_ops",
        "qwen4_qsa",
        "qwen4_qsa_dec_xmx",
        "qwen4_qsa_fa",
        "qwen4_qsa_fa_sparse",
        "qwen4_qsa_idx",
        "vit_fa_xmx",
        "vit_ops",
    ];
    let metal_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk/metal_shaders");
    let mut count = 0usize;
    for entry in std::fs::read_dir(&metal_dir).expect("crates/vk/metal_shaders dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("metal") {
            continue;
        }
        count += 1;
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert!(
            src.contains("#include <metal_stdlib>"),
            "{}: missing `#include <metal_stdlib>`",
            path.display()
        );
        assert!(
            src.contains("kernel void main0"),
            "{}: missing `kernel void main0` entrypoint",
            path.display()
        );
        // Verify every concrete `[[buffer(N)]]` binding fits within Metal's 31-slot argument table (`0..=30`).
        let mut saw_binding = false;
        for line in src.lines() {
            let code = line.split("//").next().unwrap_or("");
            let mut rest = code;
            while let Some(pos) = rest.find("[[buffer(") {
                rest = &rest[pos + 9..];
                if let Some(end) = rest.find(")]]") {
                    let idx: u32 = rest[..end]
                        .trim()
                        .parse()
                        .unwrap_or_else(|_| panic!("{}: non-integer [[buffer(...)]] index in `{line}`", path.display()));
                    assert!(idx <= 30, "{}: [[buffer({idx})]] exceeds Metal 31-buffer argument table", path.display());
                    saw_binding = true;
                }
            }
        }
        assert!(saw_binding, "{}: expected at least one [[buffer(N)]] binding", path.display());
    }
    for stem in expected_shaders {
        let p = metal_dir.join(format!("{stem}.metal"));
        assert!(p.exists(), "missing expected native Apple Silicon shader {}", p.display());
    }
    assert!(count >= expected_shaders.len(), "expected >= {} .metal files, found {count}", expected_shaders.len());
}

#[test]
fn metal4_zero_copy_sidecar_and_bandwidth_benchmarks() {
    let Some(gpu) = try_metal_gpu() else { return };
    eprintln!("\n=== Apple Silicon Metal Runtime ===");
    eprint!("{}", gpu.info());
    if std::env::var("LUNATIC_REQUIRE_METAL4").ok().as_deref() == Some("1") {
        assert!(gpu.has_metal4(), "LUNATIC_REQUIRE_METAL4=1 expected Metal 4 runtime active on macOS 26+");
    }
    assert_eq!(gpu.min_import_align(), 16384);

    // 1. Verify True Zero-Copy 16 KiB `.qsc` Sidecar Import + Multi-Format GEMV Parity
    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("synth.gguf");
    let qsc_path = tmp.path().join("synth.qsc");

    let k = 1024usize;
    let rows = 64usize;
    let formats = [
        ("t_iq4xs", Canonical::Iq4Xs),
        ("t_q4k",   Canonical::Q4K),
        ("t_q5k",   Canonical::Q5K),
        ("t_q6k",   Canonical::Q6K),
        ("t_q3k",   Canonical::Q3K),
        ("t_q2k",   Canonical::Q2K),
        ("t_q8",    Canonical::Q8),
        ("t_iq4nl", Canonical::Iq4Nl),
        ("t_iq3xxs",Canonical::Iq3Xxs),
        ("t_iq3s",  Canonical::Iq3S),
    ];
    let mut raw_blobs = Vec::new();
    for &(_, c) in &formats {
        raw_blobs.push(synth_raw_blocks(c, rows, k));
    }
    let wire_id = |c: Canonical| -> u32 {
        (0..=50u32)
            .find(|&id| gguf::GgufType::from_u32(id) == Some(c.ggml()))
            .expect("wire id")
    };
    let dims = [k as u64, rows as u64];
    let specs: Vec<(&str, u32, &[u64], &[u8])> = formats
        .iter()
        .zip(&raw_blobs)
        .map(|(&(name, c), blob)| (name, wire_id(c), &dims[..], blob.as_slice()))
        .collect();
    std::fs::write(&gguf_path, build_min_gguf(&specs)).unwrap();

    let g = gguf::Gguf::open(&gguf_path).unwrap();
    sidecar::build(&g, &qsc_path, 16384).unwrap();
    let sc = sidecar::Sidecar::open(&qsc_path).unwrap();

    // Assert pointer-exact zero-copy (`buf.ptr == sc.codes(e).as_ptr()`)!
    let e0 = sc.tensor("t_iq4xs").unwrap();
    unsafe { std::env::set_var("LUNATIC_FORCE_NOCOPY", "1") };
    let zc_buf = kernels::upload_sidecar_stream(&gpu, &sc, e0.codes_off, sc.codes(e0)).unwrap();
    unsafe { std::env::remove_var("LUNATIC_FORCE_NOCOPY") };
    assert_eq!(
        zc_buf.ptr as *const u8,
        sc.codes(e0).as_ptr(),
        "expected true zero-copy unified memory pointer (0 bytes copied!)"
    );
    eprintln!("zero-copy .qsc verified: MTLBuffer ptr {:p} == mmap codes ptr {:p} (gpu_addr=0x{:x})",
        zc_buf.ptr, sc.codes(e0).as_ptr(), zc_buf.raw_handle());

    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin() * 1.2 - 0.1).collect();
    for &(name, canon) in &formats {
        let e = sc.tensor(name).unwrap();
        let got = kernels::gemv(&gpu, &sc, name, &x).unwrap();
        let want = if matches!(canon, Canonical::Iq4Xs | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K) {
            quant::gemv_ref(canon, sc.codes(e), sc.params(e), e.rows, k as u64, &x)
        } else {
            quant::gemv_ref_f32(canon, sc.codes(e), sc.params(e), e.rows, k as u64, &x)
        };
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
        let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel = max_err / scale;
        eprintln!("  parity {:<9} ({name}): max_abs={max_err:.3e} rel={rel:.3e}", canon.name());
        assert!(rel < 2e-2, "{name} ({canon:?}) parity failed: rel={rel}");
    }

    // 2. Measure Raw LPDDR5X GPU Ceiling vs Decode GEMV Effective Bandwidth on Realistic LLM Tensors
    let raw_bytes = 512u64 << 20; // 512 MiB (> SLC cache!)
    let raw_secs = vk::probe_bw(&gpu, raw_bytes, 524_288).unwrap();
    let raw_gbs = raw_bytes as f64 / raw_secs / 1e9;
    eprintln!("\n=== Apple M4 Decode GEMV Bandwidth (vs {raw_gbs:.1} GB/s GPU Streaming Ceiling) ===");

    // Large tensor shapes exceeding M4's System Level Cache (SLC) so we measure true DRAM bandwidth!
    let bench_k = 4096usize;
    let bench_rows = 32768usize; // ~72–147 MB per tensor -> exceeds M4 SLC!
    let x_b: Vec<f32> = (0..bench_k).map(|i| ((i as f32) * 0.011).cos()).collect();
    let (q8_i8, sa_f) = quantize_acts(&x_b);
    let mut q8_u32 = vec![0u32; bench_k / 4];
    for (i, &v) in q8_i8.iter().enumerate() {
        q8_u32[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
    }
    let b_q8 = gpu.alloc((q8_u32.len() * 4) as u64).unwrap();
    gpu.write_buf(&b_q8, bytemuck::cast_slice(&q8_u32)).unwrap();
    let b_sa = gpu.alloc((sa_f.len() * 4) as u64).unwrap();
    gpu.write_buf(&b_sa, bytemuck::cast_slice(&sa_f)).unwrap();
    let b_out = gpu.alloc((bench_rows * 4) as u64).unwrap();

    // Benchmark IQ4_XS (`gemv_l4t.metal`), Q4_K (`gemv_kq.metal`), Q8_0 (`gemv_q8.metal`), NVFP4 (`gemv_nvfp4_id.metal`)
    {
        let raw = synth_raw_blocks(Canonical::Iq4Xs, 128, bench_k);
        let bb = Canonical::Iq4Xs.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(Canonical::Iq4Xs) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = bench_rows / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let total_b = (codes.len() + params.len()) as f64;
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let pipe = gpu.new_pipe(kernels::L4T_SPV, &[&bc, &bp, &b_q8, &b_sa, &b_out], 8, 256, &[(0, 1)]).unwrap();
        let pc = kernels::PcL4t { n_rows: bench_rows as u32, n_blocks: (bench_k / 256) as u32 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 2).unwrap();
        let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 10).unwrap();
        let gbs = total_b / secs / 1e9;
        eprintln!("  IQ4_XS  (32768x4096, {:5.1} MB): {:6.2} ms -> {:6.1} GB/s ({:5.1}% of raw GPU ceiling)",
            total_b / 1e6, secs * 1e3, gbs, 100.0 * gbs / raw_gbs);
    }

    {
        let raw = synth_raw_blocks(Canonical::Nvfp4, 128, bench_k);
        let bb = Canonical::Nvfp4.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(Canonical::Nvfp4) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = bench_rows / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let total_b = (codes.len() + params.len()) as f64;
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let b_id = gpu.alloc(4).unwrap(); gpu.write_buf(&b_id, bytemuck::bytes_of(&0u32)).unwrap();
        let b_one = gpu.alloc(4).unwrap(); gpu.write_buf(&b_one, bytemuck::bytes_of(&1.0f32)).unwrap();
        let pipe = pipe_nvfp4_id(&gpu, &bc, &bp, &b_q8, &b_sa, &b_id, &b_one, &b_one, &b_out).unwrap();
        let pc = PcNvfp4Id { n_rows: bench_rows as u32, n_blocks64: (bench_k / 64) as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
        let item = Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 1, false);
        gpu.run_items(&[item], 2).unwrap();
        let item = Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 1, false);
        let secs = gpu.run_items(&[item], 10).unwrap();
        let gbs = total_b / secs / 1e9;
        let _ = dequant_row;
        eprintln!("  NVFP4   (32768x4096, {:5.1} MB): {:6.2} ms -> {:6.1} GB/s ({:5.1}% of raw GPU ceiling)",
            total_b / 1e6, secs * 1e3, gbs, 100.0 * gbs / raw_gbs);
    }

    for &(label, canon, kq_fmt, cb, pb) in &[
        ("Q4_K   ", Canonical::Q4K, 5u32, 128u32, 16u32),
        ("Q5_K   ", Canonical::Q5K, 6u32, 160u32, 16u32),
        ("Q6_K   ", Canonical::Q6K, 7u32, 192u32, 18u32),
    ] {
        let kq_rows = if canon == Canonical::Q6K { 16384usize } else { bench_rows };
        let raw = synth_raw_blocks(canon, 128, bench_k);
        let bb = canon.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(canon) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = kq_rows / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let total_b = (codes.len() + params.len()) as f64;
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let pipe = gpu.new_pipe(kernels::KQ_SPV, &[&bc, &bp, &b_q8, &b_sa, &b_out], 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, 1)]).unwrap();
        let pc = kernels::PcL4t { n_rows: kq_rows as u32, n_blocks: (bench_k / 256) as u32 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (kq_rows as u32).div_ceil(8), 2).unwrap();
        let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), (kq_rows as u32).div_ceil(8), 10).unwrap();
        let gbs = total_b / secs / 1e9;
        eprintln!("  {label} ({kq_rows}x4096, {:5.1} MB): {:6.2} ms -> {:6.1} GB/s ({:5.1}% of raw GPU ceiling)",
            total_b / 1e6, secs * 1e3, gbs, 100.0 * gbs / raw_gbs);
    }

    {
        let raw = synth_raw_blocks(Canonical::Iq3Xxs, 128, bench_k);
        let bb = Canonical::Iq3Xxs.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(Canonical::Iq3Xxs) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = bench_rows / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let total_b = (codes.len() + params.len()) as f64;
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let tabs = kernels::tables_u32();
        let bt = gpu.alloc((tabs.len() * 4) as u64).unwrap(); gpu.write_buf(&bt, bytemuck::cast_slice(&tabs)).unwrap();
        let pipe = gpu.new_pipe(kernels::IQ3_SPV, &[&bc, &bp, &b_q8, &b_sa, &b_out, &bt], 8, 256, &[(0, 18), (1, 96), (2, 2), (3, 1)]).unwrap();
        let pc = kernels::PcL4t { n_rows: bench_rows as u32, n_blocks: (bench_k / 256) as u32 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 2).unwrap();
        let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), (bench_rows as u32).div_ceil(8), 10).unwrap();
        let gbs = total_b / secs / 1e9;
        eprintln!("  IQ3_XXS (32768x4096, {:5.1} MB): {:6.2} ms -> {:6.1} GB/s ({:5.1}% of raw GPU ceiling)",
            total_b / 1e6, secs * 1e3, gbs, 100.0 * gbs / raw_gbs);
    }

    {
        let q8_rows = 16384usize;
        let raw = synth_raw_blocks(Canonical::Q8, 128, bench_k);
        let bb = Canonical::Q8.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(Canonical::Q8) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = q8_rows / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let total_b = (codes.len() + params.len()) as f64;
        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let pipe = pipe_q8_m(&gpu, 1, &bc, &bp, &b_q8, &b_sa, &b_out).unwrap();
        let pc = PcQ8 { n_rows: q8_rows as u32, n_blocks: (bench_k / 32) as u32, mode: 0 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (q8_rows as u32).div_ceil(8), 2).unwrap();
        let secs = gpu.run(&pipe, bytemuck::bytes_of(&pc), (q8_rows as u32).div_ceil(8), 10).unwrap();
        let gbs = total_b / secs / 1e9;
        eprintln!("  Q8_0    (16384x4096, {:5.1} MB): {:6.2} ms -> {:6.1} GB/s ({:5.1}% of raw GPU ceiling)",
            total_b / 1e6, secs * 1e3, gbs, 100.0 * gbs / raw_gbs);
        let _ = STREAM_PARAMS;
    }

    // 3. Measure Metal 4 `RecordedCmd` Dispatch Latency across 1,200 barrier-chained dispatches/token!
    {
        let tiny_c = gpu.alloc(1024).unwrap();
        let tiny_p = gpu.alloc(64).unwrap();
        let tiny_q = gpu.alloc(256).unwrap();
        let tiny_s = gpu.alloc(32).unwrap();
        let tiny_o = gpu.alloc(32).unwrap();
        let pipe = pipe_q8_m(&gpu, 1, &tiny_c, &tiny_p, &tiny_q, &tiny_s, &tiny_o).unwrap();
        let pc = PcQ8 { n_rows: 8, n_blocks: 1, mode: 0 };
        let pc_bytes = bytemuck::bytes_of(&pc);
        let items: Vec<Item<'_>> = (0..1200)
            .map(|_| Item::Dispatch2(&pipe, pc_bytes, 1, 1, true))
            .collect();
        let rec = gpu.record_items(&items).unwrap();
        for _ in 0..3 {
            gpu.submit_recorded(&rec).unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..10 {
            let dt = gpu.submit_recorded(&rec).unwrap();
            best = best.min(dt);
        }
        eprintln!("\n=== Metal 4 RecordedCmd 1,200-Dispatch/Token Graph Overhead ===");
        eprintln!(
            "  1,200 barrier-chained dispatches in {:.3} ms ({:.2} us / dispatch incl. GPU execution + sync!)",
            best * 1e3,
            best * 1e6 / 1200.0
        );
    }

    // 4. Measure `simdgroup_matrix` Prefill GEMM TFLOPS across Tile Geometries (1 WG/core vs 4 staggered WGs/core!)
    eprintln!("\n=== Apple M4 Quantized Prefill GEMM TFLOPS (12288 x 512 x 2048) ===");
    for &(label, fmt, canon, bm, bn) in &[
        ("Q8_0  BM=128 BN=256 (1 WG/core)",  kernels::qwen4::Q4_MM_Q8,   Canonical::Q8,   128u32, 256u32),
        ("Q8_0  BM=128 BN=128 (2 WGs/core)", kernels::qwen4::Q4_MM_Q8,   Canonical::Q8,   128u32, 128u32),
        ("Q8_0  BM=64  BN=128 (2 WGs/core)", kernels::qwen4::Q4_MM_Q8,   Canonical::Q8,    64u32, 128u32),
        ("Q8_0  BM=64  BN=64  (4 WGs/core)", kernels::qwen4::Q4_MM_Q8,   Canonical::Q8,    64u32,  64u32),
        ("Q4_K  BM=64  BN=64  (4 WGs/core)", kernels::qwen4::Q4_MM_Q4K,  Canonical::Q4K,   64u32,  64u32),
        ("Q5_K  BM=64  BN=64  (4 WGs/core)", kernels::qwen4::Q4_MM_Q5K,  Canonical::Q5K,   64u32,  64u32),
        ("BF16  BM=64  BN=64  (4 WGs/core)", kernels::qwen4::Q4_MM_BF16, Canonical::Bf16,  64u32,  64u32),
    ] {
        let (m, n, k_mm) = (12288usize, 512usize, 2048usize);
        let raw = synth_raw_blocks(canon, 128, k_mm);
        let bb = canon.block_bytes() as usize;
        let (mut c1, mut p1) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(canon) {
                let seg = &blk[st as usize..st as usize + ln as usize];
                if s == STREAM_CODES { c1.extend_from_slice(seg); } else { p1.extend_from_slice(seg); }
            }
        }
        let rep = m / 128;
        let mut codes = Vec::with_capacity(c1.len() * rep);
        let mut params = Vec::with_capacity(p1.len() * rep);
        for _ in 0..rep { codes.extend_from_slice(&c1); params.extend_from_slice(&p1); }
        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len().next_multiple_of(4).max(4) as u64).unwrap();
        if !params.is_empty() { gpu.write_buf(&bp, &params).unwrap(); }
        let bx = gpu.alloc((n * k_mm * 2) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let p = kernels::qwen4::pipe_q4_mm_acc(&gpu, fmt, true, 0, bm, bn, false, &bc, &bp, &bx, &by, &dummy, &dummy).unwrap();
        let pc = kernels::qwen4::PcQ4Mm { m: m as u32, n: n as u32, k: k_mm as u32, split_k: 1, hc: 1 };
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), (n as u32).div_ceil(bn), 1, false);
        gpu.run_items(&[item], 2).unwrap();
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), (n as u32).div_ceil(bn), 1, false);
        let secs = gpu.run_items(&[item], 6).unwrap();
        let gflops = 2.0 * (m as f64) * (n as f64) * (k_mm as f64) / secs / 1e9;
        eprintln!("  {label}: {:6.2} ms -> {:7.1} GFLOPS/s ({:.2} TFLOPS/s)", secs * 1e3, gflops, gflops / 1e3);
    }

    // 5. End-to-End Uncached Full-Model Apple M4 Showdown (100% non-aliased per-layer weights > SLC!)
    // Executes every layer's RMSNorm+Q8, Q/K/V/O, RoPE+KV-write, GQA-8 KV-cache / FlashAttention-2,
    // Residual+RMSNorm+Q8, Gate/Up, SwiGLU+Q8, Down, and full Q6_K LM-Head in a single Metal 4 `RecordedCmd`!
    eprintln!("\n=== Apple M4 End-to-End Full-Model Throughput (Non-Aliased Uncached Weights) ===");
    for &(model_name, n_layers, n_embd, n_head, n_kv, head_dim, n_ff, n_vocab) in &[
        ("Llama-3.2-3B-Q4_K_M", 28usize, 3072usize, 24u32, 8u32, 128usize, 8192usize, 128256usize),
        ("Qwen3-8B-Q4_K_M    ", 36usize, 4096usize, 32u32, 8u32, 128usize, 12288usize, 151936usize),
    ] {
        use kernels::flint::{
            pipe_flint_attn, pipe_flint_op, PcFlintAttn,
            FL_OP_QK_NORM_ROPE_KV, FL_OP_RES_ADD_RMSNORM_F16, FL_OP_RES_ADD_RMSNORM_Q,
            FL_OP_SWIGLU_F16, FL_OP_SWIGLU_Q,
        };
        use kernels::qwen4::{pipe_q4_mm_acc, q4_op_push, PcQ4Mm, Q4_MM_Q4K, Q4_MM_Q6K};
        use vk::{Buf, Pipe};

        let q_dim = (n_head as usize) * head_dim;
        let kv_dim = (n_kv as usize) * head_dim;
        let n_pf = 512usize;
        let kv_ctx = 512u32;

        // Allocate ONE contiguous `.qsc`-style backing arena with distinct non-aliased slices per layer
        // so Apple M4's System Level Cache (SLC) cannot reuse weights across layers or tokens!
        let q4k_bytes = |rows: usize, cols: usize| -> (usize, usize) {
            let blks = rows * (cols / 256);
            (blks * 128, blks * 16)
        };
        let q6k_bytes = |rows: usize, cols: usize| -> (usize, usize) {
            let blks = rows * (cols / 256);
            (blks * 192, blks * 18)
        };
        // Fuse QKV (`q_dim + 2*kv_dim`) and Gate+Up (`2*n_ff`) per layer just like production engines,
        // plus distinct `wo` (`n_embd x q_dim`), `w_down` (`n_embd x n_ff`), and `Q6_K` `lm_head` (`n_vocab x n_embd`)!
        let qkv_rows = q_dim + 2 * kv_dim;
        let gu_rows = 2 * n_ff;
        let mut layer_w: Vec<(Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf)> = Vec::with_capacity(n_layers);
        let mut total_weight_bytes = 0usize;

        // Build deterministic template blocks once, then populate distinct GPU buffers per layer
        let mk_q4k_pair = |rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let (cb, pb) = q4k_bytes(rows, cols);
            let bc = gpu.alloc(cb as u64).unwrap();
            let bp = gpu.alloc(pb as u64).unwrap();
            // Touch every 16 KiB page with non-zero bytes so macOS Unified Memory physically wires real DRAM pages!
            let pat_c = vec![0x5Au8; cb];
            let pat_p = vec![0x3Cu8; pb];
            gpu.write_buf(&bc, &pat_c).unwrap();
            gpu.write_buf(&bp, &pat_p).unwrap();
            (bc, bp, cb + pb)
        };
        for _ in 0..n_layers {
            let (cqkv, pqkv, b0) = mk_q4k_pair(qkv_rows, n_embd);
            let (co, po, b1) = mk_q4k_pair(n_embd, q_dim);
            let (cgu, pgu, b2) = mk_q4k_pair(gu_rows, n_embd);
            let (cdn, pdn, b3) = mk_q4k_pair(n_embd, n_ff);
            total_weight_bytes += b0 + b1 + b2 + b3;
            layer_w.push((cqkv, pqkv, co, po, cgu, pgu, cdn, pdn));
        }
        let (clm_sz, plm_sz) = q6k_bytes(n_vocab, n_embd);
        let clm = gpu.alloc(clm_sz.next_multiple_of(4) as u64).unwrap();
        let plm = gpu.alloc(plm_sz.next_multiple_of(4) as u64).unwrap();
        gpu.write_buf(&clm, &vec![0x5Au8; clm_sz]).unwrap();
        gpu.write_buf(&plm, &vec![0x00u8; plm_sz]).unwrap();
        total_weight_bytes += clm_sz + plm_sz;

        // Activation, KV-cache, and norm scratchpads
        let b_h      = gpu.alloc((n_pf * n_embd * 4) as u64).unwrap();
        let b_res    = gpu.alloc((n_pf * n_embd * 4) as u64).unwrap();
        let b_nw     = gpu.alloc((n_embd * 4) as u64).unwrap();
        let b_q8     = gpu.alloc((n_embd.max(n_ff) * 4) as u64).unwrap();
        let b_sa     = gpu.alloc(((n_embd.max(n_ff) / 32) * 4) as u64).unwrap();
        let b_qkv    = gpu.alloc((n_pf * qkv_rows * 4) as u64).unwrap();
        let b_q_f16  = gpu.alloc((n_pf * q_dim * 2) as u64).unwrap();
        let b_k_f16  = gpu.alloc((n_pf * kv_dim * 2) as u64).unwrap();
        let b_v_f16  = gpu.alloc((n_pf * kv_dim * 2) as u64).unwrap();
        let b_kcache = gpu.alloc((2 * (kv_ctx as usize + n_pf) * kv_dim * 2) as u64).unwrap();
        let b_vcache = gpu.alloc((2 * (kv_ctx as usize + n_pf) * kv_dim * 2) as u64).unwrap();
        let b_sinks  = gpu.alloc((n_head as usize * 4) as u64).unwrap();
        let b_attn_o = gpu.alloc((n_pf * q_dim * 4) as u64).unwrap();
        let b_gu     = gpu.alloc((n_pf * gu_rows * 4) as u64).unwrap();
        let b_xn_f16 = gpu.alloc((n_pf * n_embd.max(n_ff) * 2) as u64).unwrap();
        let b_logits = gpu.alloc((n_vocab * 4) as u64).unwrap();
        let b_frame  = gpu.alloc(64).unwrap();
        let dummy    = gpu.alloc(64).unwrap();

        // Shared elementwise & GQA-8 attention pipelines
        let p_norm_q8  = pipe_flint_op(&gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &b_h, &b_res, &b_nw, &b_q8, &b_sa, &dummy, &dummy, &dummy).unwrap();
        let p_qk_rope  = pipe_flint_op(&gpu, FL_OP_QK_NORM_ROPE_KV, false, &b_qkv, &b_qkv, &b_qkv, &b_nw, &b_kcache, &b_vcache, &b_q_f16, &b_frame).unwrap();
        let p_attn_dec = pipe_flint_attn(&gpu, 0, false, &b_q_f16, &b_kcache, &b_vcache, &b_sinks, &b_attn_o).unwrap();
        let p_swiglu_q = pipe_flint_op(&gpu, FL_OP_SWIGLU_Q, false, &b_gu, &b_gu, &b_q8, &b_sa, &dummy, &dummy, &dummy, &dummy).unwrap();

        // Build per-layer Decode GEMV pipelines + LM head pipeline
        let mut dec_pipes: Vec<(Pipe, Pipe, Pipe, Pipe)> = Vec::with_capacity(n_layers);
        for (cqkv, pqkv, co, po, cgu, pgu, cdn, pdn) in &layer_w {
            let pq = gpu.new_pipe(kernels::KQ_SPV, &[cqkv, pqkv, &b_q8, &b_sa, &b_qkv], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            let po_p = gpu.new_pipe(kernels::KQ_SPV, &[co, po, &b_q8, &b_sa, &b_res], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            let pgu_p = gpu.new_pipe(kernels::KQ_SPV, &[cgu, pgu, &b_q8, &b_sa, &b_gu], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            let pdn_p = gpu.new_pipe(kernels::KQ_SPV, &[cdn, pdn, &b_q8, &b_sa, &b_res], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            dec_pipes.push((pq, po_p, pgu_p, pdn_p));
        }
        let p_lm = gpu.new_pipe(kernels::KQ_SPV, &[&clm, &plm, &b_q8, &b_sa, &b_logits], 8, 256, &[(0, 7), (1, 192), (2, 18), (3, 1)]).unwrap();

        let push_norm_e = q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, n_embd as u32, 0, 0, 0, 0, 1e-5, 0.0);
        let push_rope   = q4_op_push(FL_OP_QK_NORM_ROPE_KV, n_head, n_kv, 0, kv_ctx, 0, 1e-5, 1_000_000.0);
        let pc_attn_dec = PcFlintAttn { layer: 0, kv_len: kv_ctx, n_head, n_kv, n_swa: 0, split_k: 1, scale: 1.0 / (head_dim as f32).sqrt() };
        let push_swiglu = q4_op_push(FL_OP_SWIGLU_Q, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0);

        let pc_qkv = kernels::PcL4t { n_rows: qkv_rows as u32, n_blocks: (n_embd / 256) as u32 };
        let pc_wo  = kernels::PcL4t { n_rows: n_embd as u32,   n_blocks: (q_dim / 256) as u32 };
        let pc_gu  = kernels::PcL4t { n_rows: gu_rows as u32,  n_blocks: (n_embd / 256) as u32 };
        let pc_dn  = kernels::PcL4t { n_rows: n_embd as u32,   n_blocks: (n_ff / 256) as u32 };
        let pc_lm  = kernels::PcL4t { n_rows: n_vocab as u32,  n_blocks: (n_embd / 256) as u32 };

        let mut dec_items: Vec<Item<'_>> = Vec::with_capacity(n_layers * 9 + 2);
        for (pq, po_p, pgu_p, pdn_p) in &dec_pipes {
            dec_items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
            dec_items.push(Item::Dispatch2(pq, bytemuck::bytes_of(&pc_qkv), (qkv_rows as u32).div_ceil(8), 1, true));
            dec_items.push(Item::Dispatch2(&p_qk_rope, &push_rope, n_head + n_kv, 1, true));
            dec_items.push(Item::Dispatch2(&p_attn_dec, bytemuck::bytes_of(&pc_attn_dec), n_kv, 1, true));
            dec_items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
            dec_items.push(Item::Dispatch2(po_p, bytemuck::bytes_of(&pc_wo), (n_embd as u32).div_ceil(8), 1, true));
            dec_items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
            dec_items.push(Item::Dispatch2(pgu_p, bytemuck::bytes_of(&pc_gu), (gu_rows as u32).div_ceil(8), 1, true));
            dec_items.push(Item::Dispatch2(&p_swiglu_q, &push_swiglu, (n_ff as u32).div_ceil(256), 1, true));
            dec_items.push(Item::Dispatch2(pdn_p, bytemuck::bytes_of(&pc_dn), (n_embd as u32).div_ceil(8), 1, true));
        }
        dec_items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
        dec_items.push(Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), (n_vocab as u32).div_ceil(8), 1, true));

        let rec_dec = gpu.record_items(&dec_items).unwrap();
        for _ in 0..2 { gpu.submit_recorded(&rec_dec).unwrap(); }
        let n_dec_runs = 8usize;
        let mut total_dec_s = 0.0;
        let mut best_dec_s = f64::MAX;
        for _ in 0..n_dec_runs {
            let dt = gpu.submit_recorded(&rec_dec).unwrap();
            total_dec_s += dt;
            best_dec_s = best_dec_s.min(dt);
        }
        let avg_dec_s = total_dec_s / (n_dec_runs as f64);
        let dec_tok_s = 1.0 / avg_dec_s;
        let peak_dec_tok_s = 1.0 / best_dec_s;
        let eff_bw_gbs = (total_weight_bytes as f64) / avg_dec_s / 1e9;

        // Also benchmark Full-Model `pp512` Prefill (`64x64` `simdgroup_matrix` + FlashAttention-2 + RMSNorm/SwiGLU)!
        let p_norm_f16   = pipe_flint_op(&gpu, FL_OP_RES_ADD_RMSNORM_F16, false, &b_h, &b_res, &b_nw, &b_xn_f16, &dummy, &dummy, &dummy, &dummy).unwrap();
        let p_swiglu_f16 = pipe_flint_op(&gpu, FL_OP_SWIGLU_F16, false, &b_gu, &b_gu, &b_xn_f16, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let p_attn_pf    = pipe_flint_attn(&gpu, 2, false, &b_q_f16, &b_k_f16, &b_v_f16, &b_sinks, &b_xn_f16).unwrap();

        let mut pf_pipes: Vec<(Pipe, Pipe, Pipe, Pipe)> = Vec::with_capacity(n_layers);
        for (cqkv, pqkv, co, po, cgu, pgu, cdn, pdn) in &layer_w {
            let pq   = pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, cqkv, pqkv, &b_xn_f16, &b_qkv, &dummy, &dummy).unwrap();
            let po_p = pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, co, po, &b_xn_f16, &b_res, &dummy, &dummy).unwrap();
            let pgu_p = pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, cgu, pgu, &b_xn_f16, &b_gu, &dummy, &dummy).unwrap();
            let pdn_p = pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, cdn, pdn, &b_xn_f16, &b_res, &dummy, &dummy).unwrap();
            pf_pipes.push((pq, po_p, pgu_p, pdn_p));
        }
        let p_lm_pf = pipe_q4_mm_acc(&gpu, Q4_MM_Q6K, true, 0, 64, 64, false, &clm, &plm, &b_xn_f16, &b_logits, &dummy, &dummy).unwrap();

        let push_norm_f16   = q4_op_push(FL_OP_RES_ADD_RMSNORM_F16, n_embd as u32, 0, 0, 0, 0, 1e-5, 0.0);
        let push_swiglu_f16 = q4_op_push(FL_OP_SWIGLU_F16, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0);
        let pc_attn_pf      = PcFlintAttn { layer: 0, kv_len: n_pf as u32, n_head, n_kv, n_swa: 0, split_k: 0, scale: 1.0 / (head_dim as f32).sqrt() };

        let mm_qkv = PcQ4Mm { m: qkv_rows as u32, n: n_pf as u32, k: n_embd as u32, split_k: 1, hc: 1 };
        let mm_wo  = PcQ4Mm { m: n_embd as u32,   n: n_pf as u32, k: q_dim as u32,  split_k: 1, hc: 1 };
        let mm_gu  = PcQ4Mm { m: gu_rows as u32,  n: n_pf as u32, k: n_embd as u32, split_k: 1, hc: 1 };
        let mm_dn  = PcQ4Mm { m: n_embd as u32,   n: n_pf as u32, k: n_ff as u32,   split_k: 1, hc: 1 };
        let mm_lm  = PcQ4Mm { m: n_vocab as u32,  n: 1,           k: n_embd as u32, split_k: 1, hc: 1 };

        let mut pf_items: Vec<Item<'_>> = Vec::with_capacity(n_layers * 7 + 2);
        for (pq, po_p, pgu_p, pdn_p) in &pf_pipes {
            pf_items.push(Item::Dispatch2(&p_norm_f16, &push_norm_f16, 1, n_pf as u32, true));
            pf_items.push(Item::Dispatch3(pq, bytemuck::bytes_of(&mm_qkv), (qkv_rows as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            pf_items.push(Item::Dispatch3(&p_attn_pf, bytemuck::bytes_of(&pc_attn_pf), (n_pf as u32).div_ceil(32), n_head, 1, true));
            pf_items.push(Item::Dispatch3(po_p, bytemuck::bytes_of(&mm_wo), (n_embd as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            pf_items.push(Item::Dispatch2(&p_norm_f16, &push_norm_f16, 1, n_pf as u32, true));
            pf_items.push(Item::Dispatch3(pgu_p, bytemuck::bytes_of(&mm_gu), (gu_rows as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            pf_items.push(Item::Dispatch2(&p_swiglu_f16, &push_swiglu_f16, (n_ff as u32).div_ceil(256), n_pf as u32, true));
            pf_items.push(Item::Dispatch3(pdn_p, bytemuck::bytes_of(&mm_dn), (n_embd as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
        }
        pf_items.push(Item::Dispatch2(&p_norm_f16, &push_norm_f16, 1, 1, true));
        pf_items.push(Item::Dispatch3(&p_lm_pf, bytemuck::bytes_of(&mm_lm), (n_vocab as u32).div_ceil(64), 1, 1, true));

        let rec_pf = gpu.record_items(&pf_items).unwrap();
        gpu.submit_recorded(&rec_pf).unwrap();
        let mut best_pf_s = f64::MAX;
        for _ in 0..3 {
            best_pf_s = best_pf_s.min(gpu.submit_recorded(&rec_pf).unwrap());
        }
        let pf_tok_s = (n_pf as f64) / best_pf_s;

        eprintln!(
            "  {model_name} ({:.2} GB weights): Decode tg = {:6.2} tok/s (peak {:6.2} tok/s, {:.1} ms/tok, {:.1} GB/s net) | Prefill pp512 = {:6.1} tok/s ({:.1} ms)",
            total_weight_bytes as f64 / 1e9,
            dec_tok_s,
            peak_dec_tok_s,
            avg_dec_s * 1e3,
            eff_bw_gbs,
            pf_tok_s,
            best_pf_s * 1e3,
        );
    }

    // 6. End-to-End Uncached Active-Set MoE Decode Showdown (`gemv_id_misc.metal` + `gemv_l4t` / `gemv_kq` + `flint_attn` + `Q6_K` LM-Head)
    // Allocates distinct non-aliased buffers for every layer's active top-8 experts + shared expert + attention + LM head (>1.78–1.97 GB > SLC!)
    eprintln!("\n=== Apple M4 End-to-End MoE Active-Set Decode Throughput (Non-Aliased Uncached Active Weights) ===");
    for &(moe_name, n_layers, n_embd, q_dim, kv_dim, n_head, n_kv, moe_ff, sh_ff, top_k, exp_fmt, exp_canon, n_vocab) in &[
        // Exact Qwen3-30B-A3B Q4_K_M architecture (BaseRT Table 2 / mlx-lm / llama.cpp MoE benchmark!)
        ("Qwen3-30B-A3B-Q4_K_M    ", 48usize, 2048usize, 4096usize, 512usize, 32u32, 4u32, 768usize, 0usize,   8usize, 3u32, Canonical::Q4K,   151936usize),
        // Exact Qwen4-35B-A3B UD-IQ4_XS architecture (40L, top-8 IQ4_XS experts + 1 shared expert + 248K Q6_K LM head!)
        ("Qwen4-35B-A3B-UD-IQ4_XS ", 40usize, 2048usize, 4096usize, 512usize, 32u32, 4u32, 512usize, 512usize, 8usize, 2u32, Canonical::Iq4Xs, 248320usize),
    ] {
        use kernels::flint::{
            pipe_flint_attn, pipe_flint_op, PcFlintAttn,
            FL_OP_MOE_SHEXP_ADD_NORM_Q, FL_OP_QK_NORM_ROPE_KV, FL_OP_RES_ADD_RMSNORM_Q, FL_OP_SWIGLU_Q,
        };
        use kernels::inkling::{pipe_id_misc_m, PcIdMisc};
        use kernels::qwen4::q4_op_push;
        use vk::{Buf, Pipe};

        let qkv_rows = q_dim + 2 * kv_dim;
        let kv_ctx = 512u32;
        let exp_cb = if exp_canon == Canonical::Iq4Xs { 128usize } else { 128usize };
        let exp_pb = if exp_canon == Canonical::Iq4Xs { 8usize }   else { 16usize };

        let mk_q4k = |rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let blks = rows * (cols / 256);
            let (cb, pb) = (blks * 128, blks * 16);
            let bc = gpu.alloc(cb as u64).unwrap();
            let bp = gpu.alloc(pb as u64).unwrap();
            gpu.write_buf(&bc, &vec![0x5Au8; cb]).unwrap();
            gpu.write_buf(&bp, &vec![0x3Cu8; pb]).unwrap();
            (bc, bp, cb + pb)
        };
        let mk_exp = |n_e: usize, rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let blks = n_e * rows * (cols / 256);
            let (cb, pb) = (blks * exp_cb, blks * exp_pb);
            let bc = gpu.alloc(cb as u64).unwrap();
            let bp = gpu.alloc(pb as u64).unwrap();
            gpu.write_buf(&bc, &vec![0xA5u8; cb]).unwrap();
            gpu.write_buf(&bp, &vec![0x24u8; pb]).unwrap();
            (bc, bp, cb + pb)
        };

        // Allocate `n_pool = 16` distinct experts per layer and route `0..8` so every layer reads distinct uncached DRAM pages!
        let n_pool = 16usize;
        let mut active_bytes = 0usize;
        let mut lyr_bufs = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let (cqkv, pqkv, b0) = mk_q4k(qkv_rows, n_embd);
            let (co, po, b1)     = mk_q4k(n_embd, q_dim);
            // Active expert traffic is `top_k` (=8) out of `n_pool` (=16)
            let (cgu, pgu, b_gu_pool) = mk_exp(n_pool, 2 * moe_ff, n_embd);
            let (cdn, pdn, b_dn_pool) = mk_exp(n_pool, n_embd, moe_ff);
            let sh_pair = if sh_ff > 0 {
                let (csgu, psgu, bs0) = mk_q4k(2 * sh_ff, n_embd);
                let (csdn, psdn, bs1) = mk_q4k(n_embd, sh_ff);
                active_bytes += bs0 + bs1;
                Some((csgu, psgu, csdn, psdn))
            } else {
                None
            };
            active_bytes += b0 + b1 + (b_gu_pool * top_k / n_pool) + (b_dn_pool * top_k / n_pool);
            lyr_bufs.push((cqkv, pqkv, co, po, cgu, pgu, cdn, pdn, sh_pair));
        }
        let lm_blks = n_vocab * (n_embd / 256);
        let (clm_sz, plm_sz) = (lm_blks * 192, lm_blks * 18);
        let clm = gpu.alloc(clm_sz.next_multiple_of(4) as u64).unwrap();
        let plm = gpu.alloc(plm_sz.next_multiple_of(4) as u64).unwrap();
        gpu.write_buf(&clm, &vec![0x5Au8; clm_sz]).unwrap();
        gpu.write_buf(&plm, &vec![0x00u8; plm_sz]).unwrap();
        active_bytes += clm_sz + plm_sz;

        let b_h      = gpu.alloc((n_embd * 4) as u64).unwrap();
        let b_res    = gpu.alloc((n_embd * 4) as u64).unwrap();
        let b_nw     = gpu.alloc((n_embd * 4) as u64).unwrap();
        let b_q8     = gpu.alloc((top_k * n_embd.max(moe_ff) * 4) as u64).unwrap();
        let b_sa     = gpu.alloc((top_k * (n_embd.max(moe_ff) / 32) * 4) as u64).unwrap();
        let b_qkv    = gpu.alloc((qkv_rows * 4) as u64).unwrap();
        let b_q_f16  = gpu.alloc((q_dim * 2) as u64).unwrap();
        let b_kcache = gpu.alloc((2 * (kv_ctx as usize + 16) * kv_dim * 2) as u64).unwrap();
        let b_vcache = gpu.alloc((2 * (kv_ctx as usize + 16) * kv_dim * 2) as u64).unwrap();
        let b_sinks  = gpu.alloc((n_head as usize * 4) as u64).unwrap();
        let b_attn_o = gpu.alloc((q_dim * 4) as u64).unwrap();
        let b_ids    = gpu.alloc(64).unwrap();
        let ids_init: [u32; 8] = [0, 2, 4, 6, 9, 11, 13, 15];
        gpu.write_buf(&b_ids, bytemuck::cast_slice(&ids_init)).unwrap();
        let b_rw     = gpu.alloc(64).unwrap();
        gpu.write_buf(&b_rw, bytemuck::cast_slice(&[0.125f32; 8])).unwrap();
        let b_exp_gu = gpu.alloc((top_k * 2 * moe_ff * 4) as u64).unwrap();
        let b_exp_dn = gpu.alloc((top_k * n_embd * 4) as u64).unwrap();
        let b_sh_gu  = gpu.alloc((2 * sh_ff.max(256) * 4) as u64).unwrap();
        let b_sh_dn  = gpu.alloc((n_embd * 4) as u64).unwrap();
        let b_logits = gpu.alloc((n_vocab * 4) as u64).unwrap();
        let b_frame  = gpu.alloc(64).unwrap();
        let dummy    = gpu.alloc(64).unwrap();

        let p_norm_q8  = pipe_flint_op(&gpu, FL_OP_RES_ADD_RMSNORM_Q, false, &b_h, &b_res, &b_nw, &b_q8, &b_sa, &dummy, &dummy, &dummy).unwrap();
        let p_qk_rope  = pipe_flint_op(&gpu, FL_OP_QK_NORM_ROPE_KV, false, &b_qkv, &b_qkv, &b_qkv, &b_nw, &b_kcache, &b_vcache, &b_q_f16, &b_frame).unwrap();
        let p_attn_dec = pipe_flint_attn(&gpu, 0, false, &b_q_f16, &b_kcache, &b_vcache, &b_sinks, &b_attn_o).unwrap();
        let p_swiglu_q = pipe_flint_op(&gpu, FL_OP_SWIGLU_Q, false, &b_exp_gu, &b_exp_gu, &b_q8, &b_sa, &dummy, &dummy, &dummy, &dummy).unwrap();
        let p_moe_comb = pipe_flint_op(&gpu, FL_OP_MOE_SHEXP_ADD_NORM_Q, false, &b_h, &b_exp_dn, &b_sh_dn, &b_nw, &b_q8, &b_sa, &dummy, &dummy).unwrap();

        let mut lyr_pipes: Vec<(Pipe, Pipe, Pipe, Pipe, Option<(Pipe, Pipe)>)> = Vec::with_capacity(n_layers);
        for (cqkv, pqkv, co, po, cgu, pgu, cdn, pdn, sh_pair) in &lyr_bufs {
            let pq    = gpu.new_pipe(kernels::KQ_SPV, &[cqkv, pqkv, &b_q8, &b_sa, &b_qkv], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            let po_p  = gpu.new_pipe(kernels::KQ_SPV, &[co, po, &b_q8, &b_sa, &b_res], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
            let p_egu = pipe_id_misc_m(&gpu, exp_fmt, 1, cgu, pgu, &b_q8, &b_sa, &b_ids, &b_rw, &b_exp_gu).unwrap();
            let p_edn = pipe_id_misc_m(&gpu, exp_fmt, 1, cdn, pdn, &b_q8, &b_sa, &b_ids, &b_rw, &b_exp_dn).unwrap();
            let sh_p = sh_pair.as_ref().map(|(csgu, psgu, csdn, psdn)| {
                let ps1 = gpu.new_pipe(kernels::KQ_SPV, &[csgu, psgu, &b_q8, &b_sa, &b_sh_gu], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
                let ps2 = gpu.new_pipe(kernels::KQ_SPV, &[csdn, psdn, &b_q8, &b_sa, &b_sh_dn], 8, 256, &[(0, 5), (1, 128), (2, 16), (3, 1)]).unwrap();
                (ps1, ps2)
            });
            lyr_pipes.push((pq, po_p, p_egu, p_edn, sh_p));
        }
        let p_lm = gpu.new_pipe(kernels::KQ_SPV, &[&clm, &plm, &b_q8, &b_sa, &b_logits], 8, 256, &[(0, 7), (1, 192), (2, 18), (3, 1)]).unwrap();

        let push_norm_e = q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, n_embd as u32, 0, 0, 0, 0, 1e-5, 0.0);
        let push_rope   = q4_op_push(FL_OP_QK_NORM_ROPE_KV, n_head, n_kv, 0, kv_ctx, 0, 1e-5, 1_000_000.0);
        let pc_attn_dec = PcFlintAttn { layer: 0, kv_len: kv_ctx, n_head, n_kv, n_swa: 0, split_k: 1, scale: 0.08838835 };
        let push_swiglu = q4_op_push(FL_OP_SWIGLU_Q, (top_k * moe_ff) as u32, 0, 0, 0, 0, 0.0, 0.0);
        let push_comb   = q4_op_push(FL_OP_MOE_SHEXP_ADD_NORM_Q, n_embd as u32, top_k as u32, 1, 0, 0, 1e-5, 0.0);

        let pc_qkv = kernels::PcL4t { n_rows: qkv_rows as u32, n_blocks: (n_embd / 256) as u32 };
        let pc_wo  = kernels::PcL4t { n_rows: n_embd as u32,   n_blocks: (q_dim / 256) as u32 };
        let pc_egu = PcIdMisc { n_rows: (2 * moe_ff) as u32, n_blocks: (n_embd / 256) as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
        let pc_edn = PcIdMisc { n_rows: n_embd as u32,       n_blocks: (moe_ff / 256) as u32, act_stride_u32: (moe_ff / 4) as u32, sa_stride: (moe_ff / 32) as u32, apply_rw: 1 };
        let pc_sgu = kernels::PcL4t { n_rows: (2 * sh_ff) as u32, n_blocks: (n_embd / 256) as u32 };
        let pc_sdn = kernels::PcL4t { n_rows: n_embd as u32,      n_blocks: (sh_ff / 256) as u32 };
        let pc_lm  = kernels::PcL4t { n_rows: n_vocab as u32,     n_blocks: (n_embd / 256) as u32 };

        let mut items: Vec<Item<'_>> = Vec::with_capacity(n_layers * 12 + 2);
        items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
        for (pq, po_p, p_egu, p_edn, sh_p) in &lyr_pipes {
            items.push(Item::Dispatch2(pq, bytemuck::bytes_of(&pc_qkv), (qkv_rows as u32).div_ceil(8), 1, true));
            items.push(Item::Dispatch2(&p_qk_rope, &push_rope, n_head + n_kv, 1, true));
            items.push(Item::Dispatch2(&p_attn_dec, bytemuck::bytes_of(&pc_attn_dec), n_kv, 1, true));
            items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
            items.push(Item::Dispatch2(po_p, bytemuck::bytes_of(&pc_wo), (n_embd as u32).div_ceil(8), 1, true));
            items.push(Item::Dispatch2(&p_norm_q8, &push_norm_e, 1, 1, true));
            items.push(Item::Dispatch2(p_egu, bytemuck::bytes_of(&pc_egu), ((2 * moe_ff) as u32).div_ceil(8), top_k as u32, false));
            if let Some((ps1, _)) = sh_p {
                items.push(Item::Dispatch2(ps1, bytemuck::bytes_of(&pc_sgu), ((2 * sh_ff) as u32).div_ceil(8), 1, false));
            }
            items.push(Item::Dispatch2(&p_swiglu_q, &push_swiglu, ((top_k * moe_ff) as u32).div_ceil(256), 1, true));
            items.push(Item::Dispatch2(p_edn, bytemuck::bytes_of(&pc_edn), (n_embd as u32).div_ceil(8), top_k as u32, false));
            if let Some((_, ps2)) = sh_p {
                items.push(Item::Dispatch2(ps2, bytemuck::bytes_of(&pc_sdn), (n_embd as u32).div_ceil(8), 1, false));
            }
            items.push(Item::Dispatch2(&p_moe_comb, &push_comb, 1, 1, true));
        }
        items.push(Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), (n_vocab as u32).div_ceil(8), 1, true));

        let rec = gpu.record_items(&items).unwrap();
        for _ in 0..2 { gpu.submit_recorded(&rec).unwrap(); }
        let mut sum_s = 0.0;
        let mut best_s = f64::MAX;
        for _ in 0..8 {
            let dt = gpu.submit_recorded(&rec).unwrap();
            sum_s += dt;
            best_s = best_s.min(dt);
        }
        let avg_s = sum_s / 8.0;
        eprintln!(
            "  {moe_name} ({:.2} GB active/tok): Decode tg = {:6.2} tok/s (peak {:6.2} tok/s, {:.1} ms/tok, {:.1} GB/s net)",
            active_bytes as f64 / 1e9,
            1.0 / avg_s,
            1.0 / best_s,
            avg_s * 1e3,
            (active_bytes as f64) / avg_s / 1e9,
        );
    }

    // 7. Full `Qwen4-46B-A3B` (`qwen4exp`) Architecture Benchmark:
    //    - 40 Trunk Layers (30 Gated DeltaNet [qwen4_gdn.metal] + 10 Qwen Sparse Attention [qwen4_qsa.metal / qwen4_qsa_dec_xmx.metal])
    //    - 82 Hyper-Connection Pre-Mixes (`260x8192` + `8192x256` + `qwen4_ops.metal`)
    //    - 256-Expert Top-8 `IQ4_XS` MoE + `Q4_K` Shared Expert + `248,320`-Vocab `Q6_K` LM Head
    //    - `blk.40` MTP Draft Step (`1` layer + 32K `Q4_K` Draft LM Head) + `M=2` Deduplicated 256-Expert MTP Verify!
    eprintln!("\n=== Qwen4-46B-A3B (`qwen4exp` 40L Hybrid GDN/QSA/HC/MoE + blk.40 MTP) Live Apple M4 Showdown ===");
    {
        use kernels::inkling::{pipe_id_misc_m, pipe_kq_contig_m, PcIdMisc};
        use kernels::qwen4::*;
        use vk::{Buf, Pipe};

        let (n_layers, n_embd, hc, hc_lr) = (40usize, 2048usize, 4usize, 256usize);
        let hc_dim = hc * n_embd; // 8192
        let (qkvz_dim, conv_dim, val_dim) = (12288usize, 8192usize, 4096usize);
        let (q_gate_dim, kv_dim, nh, nkv, hd) = (8192usize, 512usize, 16u32, 2u32, 256usize);
        let (moe_ff, sh_ff, top_k, n_pool) = (512usize, 512usize, 8usize, 16usize);
        let (n_vocab, mtp_vocab) = (248320usize, 32768usize);

        let alloc_fill = |sz: usize, byte: u8| -> Buf {
            let b = gpu.alloc(sz.max(4).next_multiple_of(4) as u64).unwrap();
            gpu.write_buf(&b, &vec![byte; sz.max(4)]).unwrap();
            b
        };
        let mk_q8 = |rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let blks = rows * (cols / 32);
            (alloc_fill(blks * 32, 0x37), alloc_fill(blks * 2, 0x2C), blks * 34)
        };
        let mk_q4k = |rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let blks = rows * (cols / 256);
            (alloc_fill(blks * 128, 0x5A), alloc_fill(blks * 16, 0x3C), blks * 144)
        };
        let mk_iq4xs = |rows: usize, cols: usize| -> (Buf, Buf, usize) {
            let blks = rows * (cols / 256);
            (alloc_fill(blks * 128, 0xA5), alloc_fill(blks * 8, 0x24), blks * 136)
        };

        // Allocate distinct non-aliased weights for all 40 trunk layers + 1 MTP layer + 248K Q6_K LM head!
        struct Q4LayerBufs {
            is_gdn: bool,
            c_hcd1: Buf, p_hcd1: Buf, c_hcu1: Buf, p_hcu1: Buf,
            c_hcd2: Buf, p_hcd2: Buf, c_hcu2: Buf, p_hcu2: Buf,
            c_mix_in: Buf, p_mix_in: Buf,
            c_mix_out: Buf, p_mix_out: Buf,
            b_router: Buf,
            c_sgu: Buf, p_sgu: Buf, c_sdn: Buf, p_sdn: Buf,
            c_egu: Buf, p_egu: Buf, c_edn: Buf, p_edn: Buf,
        }
        let mut q4_layers = Vec::with_capacity(n_layers + 1);
        let mut trunk_active_b = 0usize;
        for il in 0..=n_layers {
            let is_gdn = il < n_layers && ((il + 1) % 4 != 0);
            let (c_hcd1, p_hcd1, b1) = mk_q8(hc_lr + hc, hc_dim);
            let (c_hcu1, p_hcu1, b2) = mk_q8(hc_dim, hc_lr);
            let (c_hcd2, p_hcd2, b3) = mk_q8(hc_lr + hc, hc_dim);
            let (c_hcu2, p_hcu2, b4) = mk_q8(hc_dim, hc_lr);
            let mix_in_rows = if is_gdn { qkvz_dim } else { q_gate_dim + 2 * kv_dim + 640 };
            let (c_mix_in, p_mix_in, b5)   = mk_q4k(mix_in_rows, n_embd);
            let (c_mix_out, p_mix_out, b6) = mk_q4k(n_embd, val_dim);
            let b_router = alloc_fill(256 * n_embd * 2, 0x38); // BF16 router
            let b7 = 256 * n_embd * 2;
            let (c_sgu, p_sgu, b8) = mk_q4k(2 * sh_ff, n_embd);
            let (c_sdn, p_sdn, b9) = mk_q4k(n_embd, sh_ff);
            let (c_egu, p_egu, b10_pool) = mk_iq4xs(n_pool * 2 * moe_ff, n_embd);
            let (c_edn, p_edn, b11_pool) = mk_iq4xs(n_pool * n_embd, moe_ff);
            if il < n_layers {
                trunk_active_b += b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9
                    + (b10_pool * top_k / n_pool) + (b11_pool * top_k / n_pool);
            }
            q4_layers.push(Q4LayerBufs {
                is_gdn, c_hcd1, p_hcd1, c_hcu1, p_hcu1, c_hcd2, p_hcd2, c_hcu2, p_hcu2,
                c_mix_in, p_mix_in, c_mix_out, p_mix_out, b_router,
                c_sgu, p_sgu, c_sdn, p_sdn, c_egu, p_egu, c_edn, p_edn,
            });
        }
        let lm_blks = n_vocab * (n_embd / 256);
        let c_lm = alloc_fill(lm_blks * 192, 0x5A);
        let p_lm = alloc_fill(lm_blks * 18, 0x00);
        trunk_active_b += lm_blks * 210;
        let (c_mtp_lm, p_mtp_lm, _) = mk_q4k(mtp_vocab, n_embd);

        // Scratch & recurrent state buffers (30 GDN layers x 32 heads x 128 x 128 x 4B = 62.9 MB live state!)
        let m_max = 4usize;
        let b_res_hc   = alloc_fill(m_max * hc_dim * 4, 0);
        let b_xn       = alloc_fill(m_max * hc_dim * 4, 0);
        let b_xn_q8    = alloc_fill(m_max * hc_dim, 0);
        let b_xn_sa    = alloc_fill(m_max * (hc_dim / 32) * 4, 0);
        let b_lo_inj   = alloc_fill(m_max * (hc_lr + hc) * 4, 0);
        let b_inj_w    = alloc_fill(m_max * hc * 4, 0);
        let b_lo_q8    = alloc_fill(m_max * hc_lr, 0);
        let b_lo_sa    = alloc_fill(m_max * (hc_lr / 32) * 4, 0);
        let b_hc_gate  = alloc_fill(m_max * hc_dim * 4, 0);
        let b_cur      = alloc_fill(m_max * n_embd * 4, 0);
        let b_cur_q8   = alloc_fill(m_max * n_embd, 0);
        let b_cur_sa   = alloc_fill(m_max * (n_embd / 32) * 4, 0);
        let b_norm_w   = alloc_fill(hc_dim * 4, 0x3F);
        let b_qkvz     = alloc_fill(m_max * qkvz_dim * 4, 0);
        let b_qkv_silu = alloc_fill(m_max * conv_dim * 4, 0);
        let b_gb       = alloc_fill(m_max * 64 * 4, 0);
        let b_gdn_conv = alloc_fill(5 * 30 * conv_dim * 3 * 4, 0);
        let b_conv_w   = alloc_fill(conv_dim * 4 * 4, 0);
        let b_gdn_st   = alloc_fill(5 * 30 * 32 * 128 * 128 * 4, 0); // 5-slot zero-copy GDN ring for M<=4!
        let b_delta_o  = alloc_fill(m_max * val_dim * 4, 0);
        let b_attn_q8  = alloc_fill(m_max * val_dim, 0);
        let b_attn_sa  = alloc_fill(m_max * (val_dim / 32) * 4, 0);
        let b_attn_out = alloc_fill(m_max * n_embd * 4, 0);
        let b_kv_cache = alloc_fill(11 * 1024 * 2 * 2 * 128 * 4, 0);
        let b_q_buf    = alloc_fill(m_max * val_dim * 4, 0);
        let b_gate_buf = alloc_fill(m_max * val_dim * 4, 0);
        let b_part_o   = alloc_fill(m_max * 8 * val_dim * 4, 0);
        let b_part_ml  = alloc_fill(m_max * 8 * 16 * 2 * 4, 0);
        let b_router_o = alloc_fill(m_max * 256 * 4, 0);
        let b_exp_ids  = alloc_fill(m_max * top_k * 4, 0);
        let b_exp_rw   = alloc_fill(m_max * top_k * 4, 0);
        let b_dedup_m2 = alloc_fill(256 * 4, 0);
        let b_dedup_m4 = alloc_fill(512 * 4, 0);
        // Realistic M=2 deduplicated expert table: 12 unique experts across 2*8 = 16 slots
        let mut dedup2 = vec![0u32; 1 + 12 * 4];
        dedup2[0] = 12;
        for u in 0..4usize {
            let ub = 1 + u * 4;
            dedup2[ub] = u as u32; dedup2[ub + 1] = 2; dedup2[ub + 2] = u as u32; dedup2[ub + 3] = (8 + u) as u32;
        }
        for u in 4..12usize {
            let ub = 1 + u * 4;
            dedup2[ub] = (u + 2) as u32; dedup2[ub + 1] = 1; dedup2[ub + 2] = if u < 8 { u as u32 } else { (u + 4) as u32 };
        }
        gpu.write_buf(&b_dedup_m2, bytemuck::cast_slice(&dedup2)).unwrap();
        // Realistic M=4 deduplicated expert table: 16 unique experts across 4*8 = 32 slots (stride = 2 + 4 = 6)
        let mut dedup4 = vec![0u32; 1 + 16 * 6];
        dedup4[0] = 16;
        for u in 0..16usize {
            let ub = 1 + u * 6;
            dedup4[ub] = u as u32;
            dedup4[ub + 1] = 2;
            dedup4[ub + 2] = u as u32;
            dedup4[ub + 3] = (16 + u) as u32;
        }
        gpu.write_buf(&b_dedup_m4, bytemuck::cast_slice(&dedup4)).unwrap();
        gpu.write_buf(&b_exp_ids, bytemuck::cast_slice(&[0u32, 1, 2, 3, 6, 7, 8, 9])).unwrap();
        let b_exp_gu   = alloc_fill(m_max * top_k * 2 * moe_ff * 4, 0);
        let b_exp_q8   = alloc_fill(m_max * top_k * moe_ff, 0);
        let b_exp_sa   = alloc_fill(m_max * top_k * (moe_ff / 32) * 4, 0);
        let b_exp_dn   = alloc_fill(m_max * top_k * n_embd * 4, 0);
        let b_sh_gu    = alloc_fill(m_max * 2 * sh_ff * 4, 0);
        let b_sh_q8    = alloc_fill(m_max * sh_ff, 0);
        let b_sh_sa    = alloc_fill(m_max * (sh_ff / 32) * 4, 0);
        let b_sh_dn    = alloc_fill(m_max * n_embd * 4, 0);
        let b_logits   = alloc_fill(m_max * n_vocab * 4, 0);
        let b_frame    = alloc_fill(64, 0);
        gpu.write_buf(&b_frame, bytemuck::cast_slice(&[512u32, 0, 5, 0])).unwrap();
        let dummy      = alloc_fill(64, 0);

        let mut t_m1 = 0.0f64;
        let mut t_m2 = 0.0f64;
        let mut t_m4 = 0.0f64;
        let mut t_draft = 0.0f64;

        // Build M=1 decode, M=2 MTP verify, M=4 chained MTP verify, and M=1 blk.40 MTP draft graphs!
        for &(mode_label, m_step, n_blk_run, is_mtp_draft) in &[
            ("Plain M=1 Decode (40L + 248K LM)", 1u32, 40usize, false),
            ("M=2 MTP Verify   (40L + 248K LM)", 2u32, 40usize, false),
            ("M=4 MTP Verify   (40L + 248K LM)", 4u32, 40usize, false),
            ("blk.40 MTP Draft ( 1L +  32K LM)", 1u32,  1usize, true),
        ] {
            let b_dedup = if m_step == 4 { &b_dedup_m4 } else { &b_dedup_m2 };
            let mut pipes: Vec<Pipe> = Vec::new();
            let mut steps: Vec<(usize, Vec<u8>, u32, u32, bool)> = Vec::new();
            let push_p = |pipes: &mut Vec<Pipe>, p: Pipe| -> usize { pipes.push(p); pipes.len() - 1 };

            let p_hc_norm = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_HC_NORM_Q, m_step, &b_res_hc, &b_norm_w, &b_xn, &b_xn_q8, &b_xn_sa, &dummy).unwrap());
            let p_hc_lo   = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_HC_LO_SILU_Q, m_step, &b_lo_inj, &b_inj_w, &dummy, &b_lo_q8, &b_lo_sa, &dummy).unwrap());
            let p_hc_gm   = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_HC_GATE_MIX_Q, m_step, &b_xn, &b_hc_gate, &b_cur, &b_cur_q8, &b_cur_sa, &dummy).unwrap());
            let p_hc_cn   = push_p(&mut pipes, pipe_q4_op7(&gpu, Q4_OP_HC_COMBINE_NORM_Q, m_step, &b_res_hc, &b_attn_out, &b_inj_w, &b_norm_w, &b_xn, &b_xn_q8, &b_xn_sa).unwrap());
            let p_gdn_cs  = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_GDN_CONV_SILU, m_step, &b_qkvz, &b_conv_w, &b_gdn_conv, &b_qkv_silu, &dummy, &b_frame).unwrap());
            let p_gdn_qk  = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_GDN_QK_NORM_GB, m_step, &b_qkv_silu, &b_gb, &b_norm_w, &b_norm_w, &b_gb, &dummy).unwrap());
            let p_gdn_dr  = push_p(&mut pipes, pipe_q4_gdn(&gpu, m_step, &b_qkv_silu, &b_gb, &b_gdn_st, &b_delta_o, &b_frame).unwrap());
            let p_gdn_ng  = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_GDN_NORM_GATE_Q, m_step, &b_delta_o, &b_qkvz, &b_norm_w, &b_attn_q8, &b_attn_sa, &dummy).unwrap());
            let p_qsa_pr  = push_p(&mut pipes, pipe_q4_qsa_kv(&gpu, QSA_OP_PREP, m_step, false, &b_qkvz, &b_qkvz, &b_qkvz, &b_norm_w, &b_q_buf, &b_gate_buf, &b_kv_cache, &b_frame).unwrap());
            let p_qsa_d0  = push_p(&mut pipes, pipe_q4_qsa_dec_xmx(&gpu, 0, false, &b_q_buf, &b_kv_cache, &dummy, &b_part_o, &b_part_ml, &b_frame).unwrap());
            let p_qsa_d1  = push_p(&mut pipes, pipe_q4_qsa_dec_xmx(&gpu, 1, false, &b_gate_buf, &b_part_o, &b_part_ml, &b_attn_q8, &b_attn_sa, &b_frame).unwrap());
            let p_top8    = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_ROUTER_TOP8, m_step, &b_router_o, &dummy, &dummy, &b_exp_ids, &b_exp_rw, &b_dedup).unwrap());
            let p_sh_sw   = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_SWIGLU_Q, m_step, &b_sh_gu, &b_sh_gu, &dummy, &b_sh_q8, &b_sh_sa, &dummy).unwrap());
            let p_exp_sw  = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_SWIGLU_Q, m_step, &b_exp_gu, &b_exp_gu, &dummy, &b_exp_q8, &b_exp_sa, &dummy).unwrap());
            let p_moe_cb  = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_MOE_SHEXP_COMBINE, m_step, &b_exp_dn, &b_sh_dn, &b_cur, &b_norm_w, &b_inj_w, &b_res_hc).unwrap());

            let start_l = if is_mtp_draft { 40 } else { 0 };
            let mut gdn_i = 0u32;
            let mut qsa_i = 0u32;
            for lb in &q4_layers[start_l..start_l + n_blk_run] {
                let hc_one_row = m_step == 1;
                let hc_gx = if hc_one_row { (hc_lr + hc) as u32 } else { ((hc_lr + hc) as u32).div_ceil(8) };
                // HC Pre-Mix (Attn)
                steps.push((p_hc_norm, q4_op_push(Q4_OP_HC_NORM_Q, n_embd as u32, hc as u32, 0, 0, 0, 1e-6, 0.0), hc as u32, m_step, true));
                let phcd1 = push_p(&mut pipes, pipe_q8_m_opt(&gpu, m_step, hc_one_row, &lb.c_hcd1, &lb.p_hcd1, &b_xn_q8, &b_xn_sa, &b_lo_inj).unwrap());
                steps.push((phcd1, bytemuck::bytes_of(&kernels::inkling::PcQ8 { n_rows: (hc_lr + hc) as u32, n_blocks: (hc_dim / 32) as u32, mode: 0 }).to_vec(), hc_gx, 1, true));
                steps.push((p_hc_lo, q4_op_push(Q4_OP_HC_LO_SILU_Q, hc_lr as u32, (hc_lr + hc) as u32, hc as u32, 0, 0, 0.25, 0.0), 1, m_step, true));
                let phcu1 = push_p(&mut pipes, pipe_q8_m_opt(&gpu, m_step, false, &lb.c_hcu1, &lb.p_hcu1, &b_lo_q8, &b_lo_sa, &b_hc_gate).unwrap());
                steps.push((phcu1, bytemuck::bytes_of(&kernels::inkling::PcQ8 { n_rows: hc_dim as u32, n_blocks: (hc_lr / 32) as u32, mode: 0 }).to_vec(), (hc_dim as u32).div_ceil(8), 1, true));
                steps.push((p_hc_gm, q4_op_push(Q4_OP_HC_GATE_MIX_Q, n_embd as u32, hc as u32, 0, 0, 0, 0.25, 0.0), (n_embd as u32).div_ceil(256), m_step, true));

                // Token Mixer (GDN or QSA)
                let mix_rows = if lb.is_gdn { qkvz_dim } else { q_gate_dim + 2 * kv_dim + 640 };
                let p_min = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q4K, m_step, &lb.c_mix_in, &lb.p_mix_in, &b_cur_q8, &b_cur_sa, &b_qkvz).unwrap());
                steps.push((p_min, bytemuck::bytes_of(&kernels::PcL4t { n_rows: mix_rows as u32, n_blocks: (n_embd / 256) as u32 }).to_vec(), (mix_rows as u32).div_ceil(8), 1, true));
                if lb.is_gdn {
                    let conv_off = gdn_i * (conv_dim as u32) * 3;
                    steps.push((p_gdn_cs, q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, conv_off, qkvz_dim as u32, (30 * conv_dim * 3) as u32, 0, 0.0, 0.0), (conv_dim as u32).div_ceil(256), 1, true));
                    steps.push((p_gdn_qk, q4_op_push(Q4_OP_GDN_QK_NORM_GB, 16, 128, 32, conv_dim as u32, 0, 1e-6, 0.0), 33, m_step, true));
                    let pc_dr = PcQ4Gdn { block: gdn_i, n_v_heads: 32, n_k_heads: 16, s_v: 128, conv_dim: conv_dim as u32, snap_stride: (30 * 32 * 128 * 128) as u32 };
                    steps.push((p_gdn_dr, bytemuck::bytes_of(&pc_dr).to_vec(), 32, 4, true));
                    steps.push((p_gdn_ng, q4_op_push(Q4_OP_GDN_NORM_GATE_Q, 128, 32, conv_dim as u32, qkvz_dim as u32, 0, 1e-6, 0.0), 32, m_step, true));
                    gdn_i += 1;
                } else {
                    let pc_pr = PcQ4Qsa { op: QSA_OP_PREP, layer: qsa_i, ctx: 1024, n_head: nh, n_kv: nkv, hd: hd as u32, n_rot: 64, top_blk: 512, f0: 1e-6, f1: 1e7 };
                    steps.push((p_qsa_pr, bytemuck::bytes_of(&pc_pr).to_vec(), nh + nkv, m_step, true));
                    let pc_dec = PcQ4QsaDecXmx { layer: qsa_i, ctx: 1024, n_head: nh, n_kv: nkv, top_blk: 512, split_k: 8, scale: 0.0625 };
                    steps.push((p_qsa_d0, bytemuck::bytes_of(&pc_dec).to_vec(), 8, m_step * nkv, true));
                    steps.push((p_qsa_d1, bytemuck::bytes_of(&pc_dec).to_vec(), nh, m_step, true));
                    qsa_i += 1;
                }
                let p_mout = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q4K, m_step, &lb.c_mix_out, &lb.p_mix_out, &b_attn_q8, &b_attn_sa, &b_attn_out).unwrap());
                steps.push((p_mout, bytemuck::bytes_of(&kernels::PcL4t { n_rows: n_embd as u32, n_blocks: (val_dim / 256) as u32 }).to_vec(), (n_embd as u32).div_ceil(8), 1, true));

                // Fused HC Combine + FFN Norm + HC Pre-Mix (FFN)
                steps.push((p_hc_cn, q4_op_push(Q4_OP_HC_COMBINE_NORM_Q, n_embd as u32, hc as u32, 0, 0, 0, 1e-6, 0.0), hc as u32, m_step, true));
                let phcd2 = push_p(&mut pipes, pipe_q8_m_opt(&gpu, m_step, hc_one_row, &lb.c_hcd2, &lb.p_hcd2, &b_xn_q8, &b_xn_sa, &b_lo_inj).unwrap());
                steps.push((phcd2, bytemuck::bytes_of(&kernels::inkling::PcQ8 { n_rows: (hc_lr + hc) as u32, n_blocks: (hc_dim / 32) as u32, mode: 0 }).to_vec(), hc_gx, 1, true));
                steps.push((p_hc_lo, q4_op_push(Q4_OP_HC_LO_SILU_Q, hc_lr as u32, (hc_lr + hc) as u32, hc as u32, 0, 0, 0.25, 0.0), 1, m_step, true));
                let phcu2 = push_p(&mut pipes, pipe_q8_m_opt(&gpu, m_step, false, &lb.c_hcu2, &lb.p_hcu2, &b_lo_q8, &b_lo_sa, &b_hc_gate).unwrap());
                steps.push((phcu2, bytemuck::bytes_of(&kernels::inkling::PcQ8 { n_rows: hc_dim as u32, n_blocks: (hc_lr / 32) as u32, mode: 0 }).to_vec(), (hc_dim as u32).div_ceil(8), 1, true));
                steps.push((p_hc_gm, q4_op_push(Q4_OP_HC_GATE_MIX_Q, n_embd as u32, hc as u32, 0, 0, 0, 0.25, 0.0), (n_embd as u32).div_ceil(256), m_step, true));

                // BF16 Router + Shared Expert Gate/Up in parallel
                let prt = push_p(&mut pipes, pipe_q4_op(&gpu, Q4_OP_GEMV_BF16, m_step, &lb.b_router, &b_cur, &b_router_o, &dummy, &dummy, &dummy).unwrap());
                let psgu = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q4K, m_step, &lb.c_sgu, &lb.p_sgu, &b_cur_q8, &b_cur_sa, &b_sh_gu).unwrap());
                steps.push((prt, q4_op_push(Q4_OP_GEMV_BF16, 256, n_embd as u32, 1, 0, 0, 0.0, 0.0), 256, 1, true));
                steps.push((psgu, bytemuck::bytes_of(&kernels::PcL4t { n_rows: (2 * sh_ff) as u32, n_blocks: (n_embd / 256) as u32 }).to_vec(), ((2 * sh_ff) as u32).div_ceil(8), 1, false));
                if m_step == 1 {
                    steps.push((p_top8, q4_op_push(Q4_OP_ROUTER_TOP8, 256, top_k as u32, 0, 0, 0, 1.0, 0.0), 1, 1, true));
                }
                steps.push((p_sh_sw, q4_op_push(Q4_OP_SWIGLU_Q, sh_ff as u32, (sh_ff / 32) as u32, 0, 0, 0, 0.0, 0.0), 1, m_step, m_step > 1));

                // Top-8 IQ4_XS MoE Experts (deduplicated when M=2!) + Shared Expert Down in parallel
                let id_b = if m_step > 1 { b_dedup } else { &b_exp_ids };
                let pegu = push_p(&mut pipes, pipe_id_misc_m(&gpu, 2, m_step, &lb.c_egu, &lb.p_egu, &b_cur_q8, &b_cur_sa, id_b, &b_exp_rw, &b_exp_gu).unwrap());
                let psdn = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q4K, m_step, &lb.c_sdn, &lb.p_sdn, &b_sh_q8, &b_sh_sa, &b_sh_dn).unwrap());
                let pc_egu = PcIdMisc {
                    n_rows: (2 * moe_ff) as u32,
                    n_blocks: (n_embd / 256) as u32,
                    act_stride_u32: if m_step > 1 { (n_embd / 4) as u32 } else { 0 },
                    sa_stride: if m_step > 1 { (n_embd / 32) as u32 } else { 0 },
                    apply_rw: 0,
                };
                steps.push((pegu, bytemuck::bytes_of(&pc_egu).to_vec(), ((2 * moe_ff) as u32).div_ceil(8), m_step * (top_k as u32), true));
                steps.push((psdn, bytemuck::bytes_of(&kernels::PcL4t { n_rows: n_embd as u32, n_blocks: (sh_ff / 256) as u32 }).to_vec(), (n_embd as u32).div_ceil(8), 1, false));
                steps.push((p_exp_sw, q4_op_push(Q4_OP_SWIGLU_Q, moe_ff as u32, (moe_ff / 32) as u32, 0, 0, 0, 0.0, 0.0), 1, m_step * (top_k as u32), true));
                let pedn = push_p(&mut pipes, pipe_id_misc_m(&gpu, 2, m_step, &lb.c_edn, &lb.p_edn, &b_exp_q8, &b_exp_sa, id_b, &b_exp_rw, &b_exp_dn).unwrap());
                let pc_edn = PcIdMisc { n_rows: n_embd as u32, n_blocks: (moe_ff / 256) as u32, act_stride_u32: (moe_ff / 4) as u32, sa_stride: (moe_ff / 32) as u32, apply_rw: 1 };
                steps.push((pedn, bytemuck::bytes_of(&pc_edn).to_vec(), (n_embd as u32).div_ceil(8), m_step * (top_k as u32), true));
                steps.push((p_moe_cb, q4_op_push(Q4_OP_MOE_SHEXP_COMBINE, n_embd as u32, top_k as u32, hc as u32, 0, 0, 0.0, 0.0), 1, m_step, true));
            }

            // Output LM Head (248,320 Q6_K for trunk, 32,768 Q4_K for blk.40 MTP draft!)
            if is_mtp_draft {
                let plm = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q4K, 1, &c_mtp_lm, &p_mtp_lm, &b_cur_q8, &b_cur_sa, &b_logits).unwrap());
                steps.push((plm, bytemuck::bytes_of(&kernels::PcL4t { n_rows: mtp_vocab as u32, n_blocks: (n_embd / 256) as u32 }).to_vec(), (mtp_vocab as u32).div_ceil(8), 1, true));
            } else {
                let plm = push_p(&mut pipes, pipe_kq_contig_m(&gpu, Canonical::Q6K, m_step, &c_lm, &p_lm, &b_cur_q8, &b_cur_sa, &b_logits).unwrap());
                steps.push((plm, bytemuck::bytes_of(&kernels::PcL4t { n_rows: n_vocab as u32, n_blocks: (n_embd / 256) as u32 }).to_vec(), (n_vocab as u32).div_ceil(8), 1, true));
            }

            let items: Vec<Item<'_>> = steps.iter().map(|(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar)).collect();
            let rec = gpu.record_items(&items).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&rec).unwrap(); }
            let mut best = f64::MAX;
            let mut sum = 0.0;
            for _ in 0..6 {
                let dt = gpu.submit_recorded(&rec).unwrap();
                sum += dt;
                best = best.min(dt);
            }
            let avg = sum / 6.0;
            if is_mtp_draft {
                t_draft = avg;
            } else if m_step == 1 {
                t_m1 = avg;
            } else if m_step == 2 {
                t_m2 = avg;
            } else if m_step == 4 {
                t_m4 = avg;
            }
            // Also measure trunk-only vs LM-head-only split for M=2 & M=4 diagnostics!
            let rec_lm = gpu.record_items(&items[items.len() - 1..]).unwrap();
            gpu.submit_recorded(&rec_lm).unwrap();
            let dt_lm = gpu.submit_recorded(&rec_lm).unwrap();
            if !is_mtp_draft && m_step == 1 {
                eprintln!(
                    "  {mode_label} ({:.2} GB active + 63 MB GDN state): {:6.2} ms/step (trunk {:.2} + LM {:.2} ms) -> {:6.2} tok/s (peak {:6.2} tok/s)",
                    trunk_active_b as f64 / 1e9, avg * 1e3, (avg - dt_lm) * 1e3, dt_lm * 1e3, 1.0 / avg, 1.0 / best
                );
            } else {
                eprintln!(
                    "  {mode_label}: {:6.2} ms/step (best {:6.2} ms, trunk {:.2} + LM {:.2} ms), {} dispatches",
                    avg * 1e3, best * 1e3, (avg - dt_lm) * 1e3, dt_lm * 1e3, items.len()
                );
            }
        }
        // Print effective speculative MTP tok/s at 80% and 85% per-step MTP acceptance (K=1 M=2 optimal sweet spot)!
        let _ = (t_m1, t_m4);
        for &alpha in &[0.80f64, 0.85f64] {
            let exp_tok_k1 = 1.0 + alpha;
            let tps_k1 = exp_tok_k1 / (t_m2 + t_draft);
            eprintln!(
                "  -> Effective Qwen4-46B-A3B MTP Decode @ {:.0}% accept (K=1, M=2): {:6.2} tok/s ({:.2}x plain M=1)!",
                alpha * 100.0, tps_k1, tps_k1 * t_m1
            );
        }

        // Also benchmark Full 40-Layer `Qwen4-46B-A3B` `pp512` Hybrid Prefill:
        //   30 Chunkwise GDN layers + 10 QSA FlashAttention-2 layers + 80 HC projections + 40 Grouped MoE + Shared Expert + 248K Q6_K LM Head!
        let n_pf = 512usize;
        let b_pf_x    = alloc_fill(n_pf * hc_dim * 2, 0x3C);
        let b_pf_y    = alloc_fill(n_pf * qkvz_dim * 4, 0);
        let b_pf_gate = alloc_fill(n_pf * top_k * moe_ff * 2, 0);
        let b_pf_mid  = alloc_fill(n_pf * top_k * moe_ff * 2, 0);
        let b_pf_moeo = alloc_fill(n_pf * top_k * n_embd * 4, 0);
        let b_pf_rw   = alloc_fill(n_pf * top_k * 4, 0x3E);
        // Realistic power-law routed 256-expert tile table for N=512 * top-8 = 4,096 token-expert slots (BN=32 -> ~256 tiles)
        let mut sslots = Vec::with_capacity(n_pf * top_k);
        let mut ttab = vec![0u32];
        for e in 0..256u32 {
            let cnt_e = if e < 32 { 48usize } else if e < 128 { 16usize } else { 8usize }; // 32*48 + 96*16 + 128*8 = 4,096 slots!
            let mut rem = cnt_e;
            while rem > 0 {
                let c = rem.min(32);
                ttab.push(e % (n_pool as u32));
                ttab.push(sslots.len() as u32);
                ttab.push(c as u32);
                for i in 0..c { sslots.push(((sslots.len() + i) % (n_pf * top_k)) as u32); }
                rem -= c;
            }
        }
        let n_moe_tiles = ((ttab.len() - 1) / 3) as u32;
        ttab[0] = n_moe_tiles;
        let b_sslots = alloc_fill(sslots.len() * 4, 0);
        gpu.write_buf(&b_sslots, bytemuck::cast_slice(&sslots)).unwrap();
        let b_ttab = alloc_fill(ttab.len() * 4, 0);
        gpu.write_buf(&b_ttab, bytemuck::cast_slice(&ttab)).unwrap();
        gpu.write_buf(&b_frame, bytemuck::cast_slice(&[0u32, 0, 5, n_pf as u32])).unwrap();

        let mut pf_pipes: Vec<Pipe> = Vec::new();
        let mut pf_steps: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        let push_pf = |pipes: &mut Vec<Pipe>, p: Pipe| -> usize { pipes.push(p); pipes.len() - 1 };

        let p_gdn_chk = push_pf(&mut pf_pipes, pipe_q4_gdn_chunk_opt(&gpu, true, &b_pf_x, &b_pf_y, &b_gdn_st, &b_pf_y, &b_frame).unwrap());
        let p_qsa_fa  = push_pf(&mut pf_pipes, pipe_q4_qsa_fa(&gpu, &b_pf_x, &b_pf_x, &b_kv_cache, &b_pf_y, &b_frame).unwrap());
        for (il, lb) in q4_layers[..n_layers].iter().enumerate() {
            // 2x HC down (260x8192) + 2x HC up (8192x256)
            for (cd, pd, cu, pu) in [(&lb.c_hcd1, &lb.p_hcd1, &lb.c_hcu1, &lb.p_hcu1), (&lb.c_hcd2, &lb.p_hcd2, &lb.c_hcu2, &lb.p_hcu2)] {
                let pd_mm = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q8, true, 0, 32, 64, false, cd, pd, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
                let pu_mm = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q8, true, 0, 64, 64, false, cu, pu, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
                let pc_d = PcQ4Mm { m: (hc_lr + hc) as u32, n: n_pf as u32, k: hc_dim as u32, split_k: 1, hc: 1 };
                let pc_u = PcQ4Mm { m: hc_dim as u32,       n: n_pf as u32, k: hc_lr as u32,  split_k: 1, hc: 1 };
                pf_steps.push((pd_mm, bytemuck::bytes_of(&pc_d).to_vec(), ((hc_lr + hc) as u32).div_ceil(32), (n_pf as u32).div_ceil(64), 1, true));
                pf_steps.push((pu_mm, bytemuck::bytes_of(&pc_u).to_vec(), (hc_dim as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            }
            // Mixer input +Chunkwise GDN / QSA FA2 + Mixer output
            let mix_rows = if lb.is_gdn { qkvz_dim } else { q_gate_dim + 2 * kv_dim + 640 };
            let p_min_mm  = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, &lb.c_mix_in, &lb.p_mix_in, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
            let p_mout_mm = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, &lb.c_mix_out, &lb.p_mix_out, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
            let pc_min  = PcQ4Mm { m: mix_rows as u32, n: n_pf as u32, k: n_embd as u32,  split_k: 1, hc: 1 };
            let pc_mout = PcQ4Mm { m: n_embd as u32,   n: n_pf as u32, k: val_dim as u32, split_k: 1, hc: 1 };
            pf_steps.push((p_min_mm, bytemuck::bytes_of(&pc_min).to_vec(), (mix_rows as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            if lb.is_gdn {
                let pc_chk = PcQ4GdnChunk { block: (il * 3 / 4) as u32, n_v_heads: 32, n_k_heads: 16, conv_dim: conv_dim as u32, snap_stride: (30 * 32 * 128 * 128) as u32, n_tokens: n_pf as u32 };
                pf_steps.push((p_gdn_chk, bytemuck::bytes_of(&pc_chk).to_vec(), 32, 2, 1, true));
            } else {
                let pc_fa = PcQ4QsaFa { layer: (il / 4) as u32, ctx: 1024, n_head: nh, n_kv: nkv, n_tokens: n_pf as u32, mask_stride: 0, tmask_stride: 0, scale: 0.0625 };
                pf_steps.push((p_qsa_fa, bytemuck::bytes_of(&pc_fa).to_vec(), (n_pf as u32).div_ceil(16), nh, 1, true));
            }
            pf_steps.push((p_mout_mm, bytemuck::bytes_of(&pc_mout).to_vec(), (n_embd as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));

            // Shared Expert + Grouped 256-Expert Top-8 MoE (`qwen4_moe_mm.metal` BN=32, 2 WGs/core!)
            let p_sgu_mm = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, &lb.c_sgu, &lb.p_sgu, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
            let p_sdn_mm = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q4K, true, 0, 64, 64, false, &lb.c_sdn, &lb.p_sdn, &b_pf_x, &b_pf_y, &dummy, &dummy).unwrap());
            let pc_sgu = PcQ4Mm { m: (2 * sh_ff) as u32, n: n_pf as u32, k: n_embd as u32, split_k: 1, hc: 1 };
            let pc_sdn = PcQ4Mm { m: n_embd as u32,      n: n_pf as u32, k: sh_ff as u32,  split_k: 1, hc: 1 };
            pf_steps.push((p_sgu_mm, bytemuck::bytes_of(&pc_sgu).to_vec(), ((2 * sh_ff) as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, true));
            pf_steps.push((p_sdn_mm, bytemuck::bytes_of(&pc_sdn).to_vec(), (n_embd as u32).div_ceil(64), (n_pf as u32).div_ceil(64), 1, false));

            let p_mg = push_pf(&mut pf_pipes, pipe_q4_moe_mm(&gpu, 0, Q4_MOE_IQ4XS, 32, true, &lb.c_egu, &lb.p_egu, &b_pf_x, &b_sslots, &b_ttab, &dummy, &b_pf_gate).unwrap());
            let p_mu = push_pf(&mut pf_pipes, pipe_q4_moe_mm(&gpu, 1, Q4_MOE_IQ4XS, 32, true, &lb.c_egu, &lb.p_egu, &b_pf_x, &b_sslots, &b_ttab, &b_pf_gate, &b_pf_mid).unwrap());
            let p_md = push_pf(&mut pf_pipes, pipe_q4_moe_mm(&gpu, 2, Q4_MOE_IQ4XS, 32, false, &lb.c_edn, &lb.p_edn, &b_pf_mid, &b_sslots, &b_ttab, &b_pf_rw, &b_pf_moeo).unwrap());
            let pc_mgu = PcQ4MoeMm { m: moe_ff as u32, k: n_embd as u32, k_exp: top_k as u32 };
            let pc_mdn = PcQ4MoeMm { m: n_embd as u32, k: moe_ff as u32, k_exp: top_k as u32 };
            pf_steps.push((p_mg, bytemuck::bytes_of(&pc_mgu).to_vec(), (moe_ff as u32).div_ceil(128), n_moe_tiles, 1, false));
            pf_steps.push((p_mu, bytemuck::bytes_of(&pc_mgu).to_vec(), (moe_ff as u32).div_ceil(128), n_moe_tiles, 1, true));
            pf_steps.push((p_md, bytemuck::bytes_of(&pc_mdn).to_vec(), (n_embd as u32).div_ceil(128), n_moe_tiles, 1, true));
        }
        // Final token LM head (`n = 1`!)
        let p_lm_pf = push_pf(&mut pf_pipes, pipe_q4_mm_acc(&gpu, Q4_MM_Q6K, true, 0, 64, 64, false, &c_lm, &p_lm, &b_pf_x, &b_logits, &dummy, &dummy).unwrap());
        let pc_lm_pf = PcQ4Mm { m: n_vocab as u32, n: 1, k: n_embd as u32, split_k: 1, hc: 1 };
        pf_steps.push((p_lm_pf, bytemuck::bytes_of(&pc_lm_pf).to_vec(), (n_vocab as u32).div_ceil(64), 1, 1, true));

        let pf_items: Vec<Item<'_>> = pf_steps.iter().map(|(pi, push, gx, gy, gz, bar)| Item::Dispatch3(&pf_pipes[*pi], push, *gx, *gy, *gz, *bar)).collect();
        let rec_q4_pf = gpu.record_items(&pf_items).unwrap();
        gpu.submit_recorded(&rec_q4_pf).unwrap();
        let mut best_q4_pf = f64::MAX;
        for _ in 0..3 {
            best_q4_pf = best_q4_pf.min(gpu.submit_recorded(&rec_q4_pf).unwrap());
        }
        eprintln!(
            "  Full 40L Hybrid Prefill pp512 (30 GDN + 10 QSA + 80 HC + 40 MoE + 248K LM): {:6.1} tok/s ({:.1} ms)",
            (n_pf as f64) / best_q4_pf, best_q4_pf * 1e3
        );
    }
}
