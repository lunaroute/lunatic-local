//! CUDA kernel and end-to-end parity tests for Caramel-2 (`cuda::CaramelCuda`).
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::TtsOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};

fn has_cuda_gpu() -> bool {
    Device::count().ok().filter(|&n| n > 0).is_some()
}

fn bf16_bits(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

fn bf16_f32(u: u16) -> f32 {
    half::bf16::from_bits(u).to_f32()
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

fn up_f32(ctx: &Context, v: &[f32]) -> Result<DeviceBuffer> {
    let d = DeviceBuffer::alloc(ctx, (v.len() * 4).max(4))?;
    if !v.is_empty() {
        d.write(0, bytemuck::cast_slice(v))?;
    }
    Ok(d)
}

fn up_u16(ctx: &Context, v: &[u16]) -> Result<DeviceBuffer> {
    let d = DeviceBuffer::alloc(ctx, (v.len() * 2).max(4))?;
    if !v.is_empty() {
        d.write(0, bytemuck::cast_slice(v))?;
    }
    Ok(d)
}

fn read_f32(d: &DeviceBuffer, n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; n];
    d.read(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

/// Non-ignored parity for BF16 GEMV (`M = 1..4`), BF16 Tensor-Core HMMA (`32x64` & `64x64`),
/// and deterministic Split-K reduction on both aligned and unaligned `(M, N, K)` shapes.
#[test]
fn c2_bf16_gemv_hmma_and_splitk_match_cpu() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    let mut rng = Rng(0xC2A1_0001_9E37_79B9);

    // 1. GEMV M = 1..=4 (both f32 and bf16 input, bias + accum, aligned & unaligned K)
    for (m, n, k, flags) in [
        (1usize, 64usize, 64usize, 1u32),
        (4, 131, 77, 3),
        (3, 256, 128, 5),
        (2, 19, 13, 7),
    ] {
        let x_bf16 = (flags & 4) != 0;
        let x_f: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let x_u16: Vec<u16> = x_f.iter().map(|&v| bf16_bits(v)).collect();
        let w_u16: Vec<u16> = (0..n * k).map(|_| bf16_bits(rng.next_f32() * 0.5)).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.next_f32() * 0.25).collect();
        let prev: Vec<f32> = (0..m * n).map(|_| rng.next_f32() * 0.25).collect();

        let dx = if x_bf16 { up_u16(&ctx, &x_u16)? } else { up_f32(&ctx, &x_f)? };
        let dw = up_u16(&ctx, &w_u16)?;
        let db = up_f32(&ctx, &bias)?;
        let dout = up_f32(&ctx, &prev)?;
        let mut args = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: dout.ptr(), b3: db.ptr(),
            a0: k as u32, a1: n as u32, a2: m as u32, a3: flags,
            a4: k as u32, a5: n as u32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "c2_bf16_gemv_m1_4",
                &LaunchConfig::new([(n as u32).div_ceil(4), 1, 1], [128, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;
        let got = read_f32(&dout, m * n)?;
        let mut max_err = 0f32;
        for mm in 0..m {
            for nn in 0..n {
                let mut acc = if flags & 1 != 0 { bias[nn] } else { 0.0 };
                for kk in 0..k {
                    let xv = if x_bf16 { bf16_f32(x_u16[mm * k + kk]) } else { x_f[mm * k + kk] };
                    acc += xv * bf16_f32(w_u16[nn * k + kk]);
                }
                if flags & 2 != 0 { acc += prev[mm * n + nn]; }
                max_err = max_err.max((acc - got[mm * n + nn]).abs());
            }
        }
        eprintln!("c2_bf16_gemv m={m} n={n} k={k} flags={flags}: max_err={max_err:.3e}");
        assert!(max_err < 1e-4, "gemv {m}x{n}x{k}: {max_err:e}");
    }

    // 2. BF16 HMMA (32x32, 32x64, 64x32, 64x64, 96x32, 96x64, and Split-K=2/4)
    for (kname, bm, bn, block, m, n, k, flags, sk) in [
        ("c2_bf16_gemm_32x32", 32usize, 32usize, 128u32, 22usize, 131usize, 77usize, 5u32, 1u32),
        ("c2_bf16_gemm_32x32", 32, 32, 128, 22, 128, 1024, 7, 4),
        ("c2_bf16_gemm_32x64", 32, 64, 128, 22, 256, 512, 5, 1),
        ("c2_bf16_gemm_64x32", 64, 32, 128, 44, 130, 69, 3, 2),
        ("c2_bf16_gemm_64x64", 64, 64, 128, 64, 256, 512, 5, 1),
        ("c2_bf16_gemm_96x32", 96, 32, 192, 88, 128, 1024, 7, 4),
        ("c2_bf16_gemm_96x64", 96, 64, 192, 88, 256, 512, 5, 1),
    ] {
        let x_bf16 = (flags & 4) != 0;
        let x_f: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.4).collect();
        let x_u16: Vec<u16> = x_f.iter().map(|&v| bf16_bits(v)).collect();
        let w_u16: Vec<u16> = (0..n * k).map(|_| bf16_bits(rng.next_f32() * 0.4)).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.next_f32() * 0.25).collect();
        let prev: Vec<f32> = (0..m * n).map(|_| rng.next_f32() * 0.25).collect();

        let dx = if x_bf16 { up_u16(&ctx, &x_u16)? } else { up_f32(&ctx, &x_f)? };
        let dw = up_u16(&ctx, &w_u16)?;
        let db = up_f32(&ctx, &bias)?;
        let dout = up_f32(&ctx, &prev)?;
        let dpart = DeviceBuffer::alloc(&ctx, (sk as usize * m * n * 4).max(4))?;

        let mut args = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(),
            b2: if sk > 1 { dpart.ptr() } else { dout.ptr() },
            b3: db.ptr(),
            a0: k as u32, a1: n as u32, a2: m as u32, a3: flags,
            a4: k as u32, a5: n as u32, a6: sk,
            ..Default::default()
        };
        let grid = [(n as u32).div_ceil(bn as u32), (m as u32).div_ceil(bm as u32), sk];
        unsafe {
            kernels.launch(kname, &LaunchConfig::new(grid, [block, 1, 1], &stream), &mut args)?;
            if sk > 1 {
                let mut rargs = TtsOpArgs {
                    b0: dpart.ptr(), b1: dout.ptr(), b2: db.ptr(),
                    a0: m as u32, a1: n as u32, a2: sk, a3: flags, a4: n as u32,
                    ..Default::default()
                };
                kernels.launch(
                    "c2_splitk_reduce",
                    &LaunchConfig::new([((m * n) as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                    &mut rargs,
                )?;
            }
        }
        stream.synchronize()?;
        let got = read_f32(&dout, m * n)?;
        let mut max_err = 0f32;
        for mm in 0..m {
            for nn in 0..n {
                let mut acc = if flags & 1 != 0 { bias[nn] } else { 0.0 };
                for kk in 0..k {
                    acc += bf16_f32(x_u16[mm * k + kk]) * bf16_f32(w_u16[nn * k + kk]);
                }
                if flags & 2 != 0 { acc += prev[mm * n + nn]; }
                max_err = max_err.max((acc - got[mm * n + nn]).abs());
            }
        }
        eprintln!("{kname} m={m} n={n} k={k} sk={sk}: max_err={max_err:.3e}");
        assert!(max_err < 1e-3, "{kname} {m}x{n}x{k} sk={sk}: {max_err:e}");
    }
    Ok(())
}

/// Non-ignored parity for fused `c2_local_rope_attn`, `c2_lm_rope_kv_attn_decode` (`B=2`, `use_rope=0|1`),
/// `c2_flow_update`, `c2_fsq_inplace`, and vocoder `c2_voc_gemm_32x64` (`ConvTranspose1d`).
#[test]
fn c2_attn_flow_and_vocoder_kernels_match_cpu() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    let mut rng = Rng(0xC2A1_0002_1234_5678);

    // 1. Fused local RoPE + bidirectional GQA-8 attention (R=2, L=11)
    {
        let (r, l) = (2usize, 11usize);
        let qkv: Vec<f32> = (0..r * l * 2560).map(|_| rng.next_f32() * 0.3).collect();
        let (cos, sin) = model::caramel::tables::rope_table(64, 128, 10000.0, &[1.0; 64])?;
        let dqkv = up_f32(&ctx, &qkv)?;
        let dcos = up_f32(&ctx, &cos)?;
        let dsin = up_f32(&ctx, &sin)?;
        let dout = DeviceBuffer::alloc(&ctx, r * l * 2048 * 4)?;
        let mut args = TtsOpArgs {
            b0: dqkv.ptr(), b1: dcos.ptr(), b2: dsin.ptr(), b3: dout.ptr(),
            a0: r as u32, a1: l as u32, a2: 0,
            ..Default::default()
        };
        unsafe {
            kernels.launch("c2_local_rope_attn", &LaunchConfig::new([2, r as u32, 1], [256, 1, 1], &stream), &mut args)?;
        }
        stream.synchronize()?;
        let got = read_f32(&dout, r * l * 2048)?;
        let scale = 1.0f32 / 128.0f32.sqrt();
        let rope = |v: &[f32], pos: usize| -> [f32; 128] {
            let mut o = [0f32; 128];
            for d in 0..64 {
                let (c, s) = (cos[pos * 128 + d], sin[pos * 128 + d]);
                o[d] = v[d] * c - v[d + 64] * s;
                o[d + 64] = v[d + 64] * c + v[d] * s;
            }
            o
        };
        let mut max_err = 0f32;
        for rr in 0..r {
            for qh in 0..16 {
                let kh = qh / 8;
                let ks: Vec<[f32; 128]> = (0..l).map(|t| {
                    let base = (rr * l + t) * 2560 + 2048 + kh * 128;
                    rope(&qkv[base..base + 128], t)
                }).collect();
                for tq in 0..l {
                    let qbase = (rr * l + tq) * 2560 + qh * 128;
                    let q = rope(&qkv[qbase..qbase + 128], tq);
                    let mut sc = vec![0f32; l];
                    let mut mx = f32::NEG_INFINITY;
                    for tk in 0..l {
                        let d: f32 = (0..128).map(|i| q[i] * ks[tk][i]).sum::<f32>() * scale;
                        sc[tk] = d;
                        mx = mx.max(d);
                    }
                    let mut sum = 0f32;
                    for s in &mut sc { *s = (*s - mx).exp(); sum += *s; }
                    for d in 0..128 {
                        let mut want = 0f32;
                        for tk in 0..l {
                            let vbase = (rr * l + tk) * 2560 + 2304 + kh * 128;
                            want += (sc[tk] / sum) * qkv[vbase + d];
                        }
                        let g = got[(rr * l + tq) * 2048 + qh * 128 + d];
                        max_err = max_err.max((want - g).abs());
                    }
                }
            }
        }
        eprintln!("c2_local_rope_attn: max_err={max_err:.3e}");
        assert!(max_err < 1e-5, "c2_local_rope_attn: {max_err:e}");
    }

    // 2. Vocoder repacked ConvTranspose1d (stride=5, L=17, C_in=32, C_out=64) via c2_voc_gemm_32x64
    {
        let (l, c_in, c_out, stride) = (17usize, 32usize, 64usize, 5usize);
        let x_pad: Vec<f32> = (0..(l + 1) * c_in).map(|_| rng.next_f32() * 0.5).collect();
        let up_w: Vec<f32> = (0..c_out * 2 * stride * c_in).map(|_| rng.next_f32() * 0.5).collect();
        let up_b: Vec<f32> = (0..c_out).map(|_| rng.next_f32() * 0.25).collect();
        // Repack [C_out, 2*stride, C_in] -> [stride, C_out, 2*C_in] ([w(ph+stride), w(ph)])
        let mut packed = vec![0f32; stride * c_out * 2 * c_in];
        for ph in 0..stride {
            for o in 0..c_out {
                let dst = (ph * c_out + o) * 2 * c_in;
                let src_prev = (o * 2 * stride + ph + stride) * c_in;
                let src_cur = (o * 2 * stride + ph) * c_in;
                packed[dst..dst + c_in].copy_from_slice(&up_w[src_prev..src_prev + c_in]);
                packed[dst + c_in..dst + 2 * c_in].copy_from_slice(&up_w[src_cur..src_cur + c_in]);
            }
        }
        let dx = up_f32(&ctx, &x_pad)?;
        let dw = up_f32(&ctx, &packed)?;
        let db = up_f32(&ctx, &up_b)?;
        let dout = DeviceBuffer::alloc(&ctx, l * stride * c_out * 4)?;
        let mut args = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: dout.ptr(), b3: db.ptr(),
            a0: (2 * c_in) as u32, a1: c_out as u32, a2: l as u32,
            a3: 1, a4: c_in as u32, a5: stride as u32,
            ..Default::default()
        };
        let grid = [(c_out as u32).div_ceil(64), (l as u32).div_ceil(32), stride as u32];
        unsafe {
            kernels.launch("c2_voc_gemm_32x64", &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut args)?;
        }
        stream.synchronize()?;
        let got = read_f32(&dout, l * stride * c_out)?;
        let mut max_err = 0f32;
        for m in 0..l {
            for ph in 0..stride {
                for o in 0..c_out {
                    let mut want = up_b[o];
                    for k in 0..c_in {
                        want += x_pad[m * c_in + k] * up_w[(o * 2 * stride + ph + stride) * c_in + k];
                        want += x_pad[(m + 1) * c_in + k] * up_w[(o * 2 * stride + ph) * c_in + k];
                    }
                    let g = got[(m * stride + ph) * c_out + o];
                    max_err = max_err.max((want - g).abs());
                }
            }
        }
        eprintln!("c2_voc_gemm_32x64 conv_t: max_err={max_err:.3e}");
        assert!(max_err < 1e-5, "c2_voc_gemm_32x64 conv_t: {max_err:e}");
    }

    // 3. Fused LM decode RoPE + KV write + causal GQA-8 attention (B=2, pos=7, use_rope=1 & 0)
    for use_rope in [0u32, 1u32] {
        let (b, cache_len, pos) = (2usize, 16usize, 7usize);
        let qkv: Vec<f32> = (0..b * 2560).map(|_| rng.next_f32() * 0.3).collect();
        let mut kc: Vec<f32> = (0..b * cache_len * 256).map(|_| rng.next_f32() * 0.3).collect();
        let mut vc: Vec<f32> = (0..b * cache_len * 256).map(|_| rng.next_f32() * 0.3).collect();
        let (cos, sin) = model::caramel::tables::rope_table(32, 128, 10000.0, &[1.0; 64])?;
        let dqkv = up_f32(&ctx, &qkv)?;
        let dkc = up_f32(&ctx, &kc)?;
        let dvc = up_f32(&ctx, &vc)?;
        let dcos = up_f32(&ctx, &cos)?;
        let dsin = up_f32(&ctx, &sin)?;
        let dout = DeviceBuffer::alloc(&ctx, b * 2048 * 4)?;
        let aux = [pos as u32, 0, 0, 0];
        let daux = DeviceBuffer::alloc(&ctx, 16)?;
        daux.write(0, bytemuck::cast_slice(&aux))?;
        let mut args = TtsOpArgs {
            b0: dqkv.ptr(), b1: dkc.ptr(), b2: dvc.ptr(),
            b3: dcos.ptr(), b4: dsin.ptr(), b5: dout.ptr(), b6: daux.ptr(),
            a0: b as u32, a1: cache_len as u32, a2: use_rope, a3: 0,
            ..Default::default()
        };
        unsafe {
            kernels.launch("c2_lm_rope_kv_attn_decode", &LaunchConfig::new([2, b as u32, 1], [256, 1, 1], &stream), &mut args)?;
        }
        stream.synchronize()?;
        let got = read_f32(&dout, b * 2048)?;
        let scale = 1.0f32 / 128.0f32.sqrt();
        let rope = |v: &[f32]| -> [f32; 128] {
            let mut o = [0f32; 128];
            for d in 0..64 {
                if use_rope != 0 {
                    let (c, s) = (cos[pos * 128 + d], sin[pos * 128 + d]);
                    o[d] = v[d] * c - v[d + 64] * s;
                    o[d + 64] = v[d + 64] * c + v[d] * s;
                } else {
                    o[d] = v[d];
                    o[d + 64] = v[d + 64];
                }
            }
            o
        };
        let mut max_err = 0f32;
        for take in 0..b {
            for kh in 0..2 {
                let kbase = take * 2560 + 2048 + kh * 128;
                let vbase = take * 2560 + 2304 + kh * 128;
                let rk = rope(&qkv[kbase..kbase + 128]);
                let dst = (take * cache_len + pos) * 256 + kh * 128;
                kc[dst..dst + 128].copy_from_slice(&rk);
                vc[dst..dst + 128].copy_from_slice(&qkv[vbase..vbase + 128]);
            }
            for qh in 0..16 {
                let kh = qh / 8;
                let q = rope(&qkv[take * 2560 + qh * 128..take * 2560 + (qh + 1) * 128]);
                let mut sc = vec![0f32; pos + 1];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=pos {
                    let ko = (take * cache_len + j) * 256 + kh * 128;
                    let d: f32 = (0..128).map(|i| q[i] * kc[ko + i]).sum::<f32>() * scale;
                    sc[j] = d;
                    mx = mx.max(d);
                }
                let mut sum = 0f32;
                for s in &mut sc { *s = (*s - mx).exp(); sum += *s; }
                for d in 0..128 {
                    let mut want = 0f32;
                    for j in 0..=pos {
                        let vo = (take * cache_len + j) * 256 + kh * 128;
                        want += (sc[j] / sum) * vc[vo + d];
                    }
                    max_err = max_err.max((want - got[take * 2048 + qh * 128 + d]).abs());
                }
            }
        }
        eprintln!("c2_lm_rope_kv_attn_decode use_rope={use_rope}: max_err={max_err:.3e}");
        assert!(max_err < 1e-5, "c2_lm_rope_kv_attn_decode use_rope={use_rope}: {max_err:e}");
    }

    // 4. c2_flow_update & c2_fsq_inplace
    {
        let b = 2usize;
        let x: Vec<f32> = (0..b * 256).map(|_| rng.next_f32()).collect();
        let vel: Vec<f32> = (0..2 * b * 256).map(|_| rng.next_f32()).collect();
        let sched = [1.5f32, 0.1f32];
        let dx = up_f32(&ctx, &x)?;
        let dvel = up_f32(&ctx, &vel)?;
        let dsched = up_f32(&ctx, &sched)?;
        let mut fa = TtsOpArgs { b0: dx.ptr(), b1: dvel.ptr(), b2: dsched.ptr(), a0: b as u32, a1: 0, ..Default::default() };
        unsafe { kernels.launch("c2_flow_update", &LaunchConfig::new([b as u32, 1, 1], [256, 1, 1], &stream), &mut fa)?; }
        stream.synchronize()?;
        let got = read_f32(&dx, b * 256)?;
        let mut max_err = 0f32;
        for take in 0..b {
            let pos = &vel[take * 256..(take + 1) * 256];
            let neg = &vel[(b + take) * 256..(b + take + 1) * 256];
            let pn: f32 = pos.iter().zip(neg).map(|(a, c)| a * c).sum();
            let nn: f32 = neg.iter().map(|c| c * c).sum();
            let st = pn / (nn + 1e-8);
            for i in 0..256 {
                let base = neg[i] * st;
                let want = x[take * 256 + i] - sched[1] * (base + sched[0] * (pos[i] - base));
                max_err = max_err.max((want - got[take * 256 + i]).abs());
            }
        }
        assert!(max_err < 1e-5, "c2_flow_update: {max_err:e}");

        let fx_in: Vec<f32> = (0..512).map(|_| rng.next_f32() * 3.0).collect();
        let dfx = up_f32(&ctx, &fx_in)?;
        let mut qa = TtsOpArgs { b0: dfx.ptr(), a0: 512, f0: 9.0, ..Default::default() };
        unsafe { kernels.launch("c2_fsq_inplace", &LaunchConfig::new([2, 1, 1], [256, 1, 1], &stream), &mut qa)?; }
        stream.synchronize()?;
        let got_q = read_f32(&dfx, 512)?;
        for (&inp, &g) in fx_in.iter().zip(&got_q) {
            let want = model::caramel::tables::rounds_to_bf16(((inp.tanh() * 9.0).round() / 9.0).clamp(-1.0, 1.0));
            assert_eq!(g, want, "c2_fsq_inplace mismatch on {inp}");
        }
    }
    Ok(())
}

fn fixture_dir() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("CARAMEL_FIXTURES") {
        return p.into();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/tests/fixtures/caramel2")
}

fn snr_db(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let sig: f64 = reference.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let err: f64 = got.iter().zip(reference).map(|(&a, &b)| {
        let d = a as f64 - b as f64;
        d * d
    }).sum();
    10.0 * (sig / err.max(1e-30)).log10()
}

/// Real-checkpoint 48 kHz CUDA vocoder parity vs MLX golden fixtures (`take0_patches.npy` -> `take0_wav.npy`)
/// plus bit-exact streaming (`chunk = 8` frames) vs buffered check and RTX 4090 timing.
#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cuda_vocoder_matches_mlx_reference_and_streams_bit_identically() -> Result<()> {
    let dir: std::path::PathBuf = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into();
    let fx = fixture_dir();
    let w = model::caramel::weights::CaramelWeights::open(&dir)?;
    let dev = Device::get(0)?;
    let ctx = std::sync::Arc::new(Context::primary(&dev)?);
    let kernels = std::sync::Arc::new(Kernels::load_auto(&ctx, dev.sm()?)?);
    let voc = cuda::caramel::CaramelVocoderCuda::load(ctx, kernels, &w)?;

    let (_, patches) = model::caramel::fixtures::read_npy(&fx.join("take0_patches.npy"))?;
    let (_, want_wav) = model::caramel::fixtures::read_npy(&fx.join("take0_wav.npy"))?;

    // Warmup + timed buffered decode
    let _ = voc.decode(&patches, false)?;
    let t0 = std::time::Instant::now();
    let buf_wav = voc.decode(&patches, false)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let audio_s = buf_wav.len() as f64 / 48_000.0;
    let snr = snr_db(&buf_wav, &want_wav);
    eprintln!(
        "CUDA vocoder buffered: {:.2}s audio in {:.2} ms ({:.1}x RT), SNR vs MLX = {:.2} dB (vram {:.1} MiB)",
        audio_s, ms, audio_s * 1e3 / ms, snr, voc.vram_bytes() as f64 / (1024.0 * 1024.0)
    );
    assert!(snr > 110.0, "CUDA vocoder SNR {snr:.2} dB < 110 dB");

    // Streaming chunk = 8 frames (l >= pad) AND chunk = 4 frames (exercises l < pad history shift!)
    // must both match buffered decode bit-identically.
    for chunk_frames in [8usize, 4usize] {
        voc.reset_state()?;
        let mut streamed = Vec::with_capacity(buf_wav.len());
        for chunk in patches.chunks(chunk_frames * 64) {
            let part = voc.decode(chunk, true)?;
            streamed.extend_from_slice(&part);
        }
        assert_eq!(streamed.len(), buf_wav.len());
        let max_diff = streamed.iter().zip(&buf_wav).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("CUDA vocoder stream (chunk={chunk_frames}) vs buffered max_diff = {max_diff:.3e}");
        assert_eq!(max_diff, 0.0, "streaming vocoder chunk={chunk_frames} must match buffered bit-identically");
    }
    Ok(())
}

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length {} vs {}", a.len(), b.len());
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n: f32 = b.iter().map(|y| y * y).sum();
    (d / n.max(1e-20)).sqrt()
}

/// Real-checkpoint prefill parity against MLX golden fixtures (`prefill_0_lm_h.npy`, `prefill_0_res_h.npy`).
#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cuda_prefill_matches_mlx_reference() -> Result<()> {
    let dir: std::path::PathBuf = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into();
    let fx = fixture_dir();
    let mut engine = cuda::CaramelCuda::load(&dir, Some(0))?;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx.join("prefill.json"))?)?;
    let mut ids: Vec<u32> = meta["voices"]["caramel-2-female"]["text_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    ids.push(101);
    let (lm_h, res_h) = engine.debug_prefill(&ids, 0)?;
    let (_, lm_ref) = model::caramel::fixtures::read_npy(&fx.join("prefill_0_lm_h.npy"))?;
    let (_, res_ref) = model::caramel::fixtures::read_npy(&fx.join("prefill_0_res_h.npy"))?;
    let (e1, e2) = (rel_rms(&lm_h, &lm_ref), rel_rms(&res_h, &res_ref));
    eprintln!(
        "CUDA prefill: lm_h rel-rms {e1:.2e}, res_h rel-rms {e2:.2e} (vram {:.2} GiB)",
        engine.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert!(e1 < 1e-2 && e2 < 1e-2, "lm_h {e1}, res_h {e2}");
    Ok(())
}

/// Real-checkpoint full take parity vs CPU FP32 oracle (`CaramelModel`), batched `best_of=1` vs `4`,
/// incremental streaming TTFA + early cancellation, determinism, and RTX 4090 throughput!
#[test]
#[ignore = "needs CARAMEL_DIR"]
fn cuda_engine_parity_streaming_and_perf() -> Result<()> {
    use model::caramel::cpu::{self, CaramelRequest};
    let dir: std::path::PathBuf = std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into();
    let mut engine = cuda::CaramelCuda::load(&dir, Some(0))?;

    // 1. Injected-noise parity vs CPU FP32 oracle (2 patches)
    let text = engine.encode("Hey, um... I'm Caramel.", "normal")?;
    let r2p = CaramelRequest {
        text_ids: text.clone(), voice: 0, seed: 697, steps: 16, best_of: 1,
        schedule: "cosine125_180".to_string(), max_patches: 2, chunk_frames: 8,
        deadline: None, cancel: None,
    };
    let plan = model::caramel::config::plan(text.len(), 61, 2, 8192)?;
    let noise = cpu::inject_or_draw_noise(697, 1, plan.cap, None);
    let host = model::caramel::model::CaramelModel::new(std::sync::Arc::new(
        model::caramel::weights::CaramelWeights::open(&dir)?,
    ));
    let takes_cpu = cpu::run_takes(&host, &text, 0, &noise, 16, "cosine125_180", 2, None, None)?;
    // Diagnostic: compare patch-0 AR intermediates (emb, nlm, nlm_q, res_h, stop_logits) against CPU!
    {
        let r1p = CaramelRequest { max_patches: 1, ..r2p.clone() };
        let g1 = engine.debug_run_takes(&r1p, 1, &noise)?;
        let (g_emb, g_nlm, g_nlmq, g_resh, g_stop) = engine.debug_ar_state()?;
        let mut st = host.prefill_with_cap(&text, 0, 1)?;
        let pos0 = st.prefix_len;
        let c_ar = host.ar_step(&mut st, &g1[0].0[..256], pos0)?;
        eprintln!(
            "AR step0 vs CPU: emb={:.3e} nlm_q={:.3e} res_h={:.3e} stop_gpu={:?} stop_cpu={:?} (nlm_norm={:.3})",
            rel_rms(&g_emb, &c_ar.emb), rel_rms(&g_nlmq, &c_ar.nlm_q), rel_rms(&g_resh, &c_ar.res_h),
            g_stop, c_ar.stop_logits, g_nlm.iter().map(|v| v * v).sum::<f32>().sqrt()
        );
    }
    let takes_gpu = engine.debug_run_takes(&r2p, 1, &noise)?;
    for p in 0..2 {
        let e = rel_rms(&takes_gpu[0].0[p * 256..(p + 1) * 256], &takes_cpu[0].patches[p * 256..(p + 1) * 256]);
        eprintln!("CUDA vs CPU patch {p}: rel-rms {e:.3e}");
        assert!(e < 2e-2, "patch {p} diverged: {e}");
    }

    // 2. Determinism across calls
    let a = engine.generate_unmastered(&r2p)?;
    let b = engine.generate_unmastered(&r2p)?;
    assert_eq!(a.pcm, b.pcm, "two identical requests must produce bit-identical audio");

    // 3. Batched best_of=4 take0 matches single take0 on patches 0..2
    let apt = engine.encode("Wait, hold on... you actually got the apartment?", "normal")?;
    let plan_apt = model::caramel::config::plan(apt.len(), 61, 0, 8192)?;
    let noise4 = cpu::inject_or_draw_noise(697, 4, plan_apt.cap, None);
    let r1 = CaramelRequest {
        text_ids: apt.clone(), voice: 0, seed: 697, steps: 16, best_of: 1,
        schedule: "cosine125_180".to_string(), max_patches: 0, chunk_frames: 8,
        deadline: None, cancel: None,
    };
    let single = engine.debug_run_takes(&r1, 1, &noise4)?;
    let r4 = CaramelRequest { best_of: 4, ..r1.clone() };
    let batched = engine.debug_run_takes(&r4, 4, &noise4)?;
    for p in 0..2 {
        let ep = rel_rms(&single[0].0[p * 256..(p + 1) * 256], &batched[0].0[p * 256..(p + 1) * 256]);
        eprintln!("batched(B=4) vs single(B=1) take0 patch {p}: rel-rms {ep:.3e}");
        assert!(ep < 1e-2, "batched patch {p} diverged: {ep}");
    }

    // 4. Incremental streaming TTFA & early consumer cancel
    let hey = engine.encode("Hey, um... I'm Caramel. This is actually my voice.", "normal")?;
    let r_stream = CaramelRequest {
        text_ids: hey.clone(), voice: 0, seed: 697, steps: 7, best_of: 1,
        schedule: "cosine125_180".to_string(), max_patches: 0, chunk_frames: 8,
        deadline: None, cancel: None,
    };
    // Warmup graph capture for (B=1, steps=7)
    let _ = engine.stream(&r_stream, |_| Ok(true))?;
    let mut chunks = 0usize;
    let mut samples = 0usize;
    let t_s = std::time::Instant::now();
    let res_s = engine.stream(&r_stream, |c| {
        chunks += 1;
        samples += c.len();
        Ok(true)
    })?;
    let total_s_ms = t_s.elapsed().as_secs_f64() * 1e3;
    let audio_s = samples as f64 / 48_000.0;
    eprintln!(
        "CUDA stream (B=1, steps=7): {:.2}s audio, {} chunks, TTFA={:.1} ms, total={:.1} ms ({:.2}x RT, flow={:.1} lm={:.1} voc={:.1})",
        audio_s, chunks, res_s.timing.ttfa_ms, total_s_ms, audio_s * 1e3 / total_s_ms,
        res_s.timing.flow_ms, res_s.timing.lm_ms, res_s.timing.vocoder_ms
    );
    assert!(chunks >= 2, "expected multiple incremental chunks, got {chunks}");
    assert!(res_s.timing.ttfa_ms < total_s_ms * 0.6, "TTFA ({:.1}ms) should arrive well before utterance finishes ({:.1}ms)", res_s.timing.ttfa_ms, total_s_ms);

    // Early cancel after chunk 1 must stop immediately (2 patches)
    let mut c_cancel = 0usize;
    let res_c = engine.stream(&r_stream, |_| {
        c_cancel += 1;
        Ok(false)
    })?;
    assert_eq!(c_cancel, 1);
    assert_eq!(res_c.patches, 2);
    assert_eq!(res_c.stop, model::caramel::cpu::CaramelStop::ConsumerClosed);

    // 5. Timed RTX 4090 benchmarks matching the Metal recipe prompts
    for (label, ids, steps, best_of) in [
        ("Hey (B=1, steps=7)", hey.clone(), 7usize, 1usize),
        ("Hey (B=1, steps=16)", hey.clone(), 16, 1),
        ("Apt (B=1, steps=16)", apt.clone(), 16, 1),
        ("Apt (B=4, steps=16)", apt.clone(), 16, 4),
    ] {
        let rq = CaramelRequest {
            text_ids: ids, voice: 0, seed: 697, steps, best_of,
            schedule: "cosine125_180".to_string(), max_patches: 0, chunk_frames: 8,
            deadline: None, cancel: None,
        };
        let _ = engine.generate_unmastered(&rq)?; // warmup graph
        let t0 = std::time::Instant::now();
        let res = engine.generate_unmastered(&rq)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let aud = res.pcm.len() as f64 / 48_000.0;
        eprintln!(
            "BENCH {label}: {:.2}s audio ({} patches) in {:.1} ms (RTF {:.3}, {:.2}x RT) | prep={:.1} flow={:.1} lm={:.1} voc={:.1} score={:.1}",
            aud, res.patches, ms, (ms / 1e3) / aud, aud * 1e3 / ms,
            res.timing.prep_ms, res.timing.flow_ms, res.timing.lm_ms, res.timing.vocoder_ms, res.timing.score_ms
        );
    }
    Ok(())
}
