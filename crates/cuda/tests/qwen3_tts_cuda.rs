//! CUDA kernel & live-model parity tests for Qwen3-TTS-12Hz (`crates/cuda/src/qwen3_tts.rs`).
//!
//! GPU tests auto-select a supported CUDA device (`sm_86`/`sm_120`/`sm_121`) and skip cleanly
//! when none is present or `QWEN3_TTS_DIR` is unset (unless `LUNATIC_REQUIRE_GPU=1` on the kernel test).
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::TtsOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use cuda::Qwen3TtsCuda;
use half::f16;
use model::qwen3_tts::sampling::{apply_talker_masks, sample_logits, TtsRng, TtsSampleParams};
use model::qwen3_tts::{Qwen3TtsCpu, TtsQuant};
use std::path::PathBuf;

fn try_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let require = cuda::runtime::require_gpu_requested();
    let explicit = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse::<usize>().ok());
    let dev = if let Some(ord) = explicit {
        Device::get(ord).ok()
    } else {
        (0..Device::count().unwrap_or(0)).filter_map(|i| Device::get(i).ok()).find(|d| {
            matches!(d.compute_capability().ok(), Some((12, 0 | 1) | (8, 6 | 9)))
        })
    };
    let Some(dev) = dev else {
        if require {
            panic!("CUDA required but no supported CUDA GPU (sm_86/sm_120/sm_121) found");
        }
        eprintln!("skip: no supported CUDA GPU");
        return None;
    };
    let sm = dev.sm().ok()?;
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, sm) {
        Ok(kernels) => kernels,
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA kernels required: {e}"),
        Err(_) => return None,
    };
    Some((dev, ctx, stream, kernels))
}

fn launch(k: &Kernels, stream: &Stream, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut TtsOpArgs) -> Result<()> {
    unsafe { k.launch(name, &LaunchConfig::new(grid, block, stream), args) }
}

fn upload_f32(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, (data.len().max(1) * 4).next_multiple_of(16))?;
    b.write(0, bytemuck::cast_slice(data))?;
    Ok(b)
}

fn upload_f16(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let b = DeviceBuffer::alloc(ctx, (bits.len().max(1) * 2).next_multiple_of(16))?;
    b.write(0, bytemuck::cast_slice(&bits))?;
    Ok(b)
}

fn read_f32(b: &DeviceBuffer, n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    b.read(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_add(seed).wrapping_mul(2654435761) >> 16;
            ((x as i16) as f32 / 32768.0) * 0.5
        })
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn tts_cuda_kernels_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };

    // ---- tts_rmsnorm ----
    {
        let (rows, dim) = (4usize, 128usize);
        let x = rnd(rows * dim, 1);
        let w = rnd(dim, 2);
        let mut ref_out = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let inv = 1.0 / (ms + 1e-5f32).sqrt();
            for i in 0..dim {
                ref_out[r * dim + i] = row[i] * inv * w[i];
            }
        }
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f32(&ctx, &w)?;
        let dout = DeviceBuffer::alloc(&ctx, rows * dim * 4)?;
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: dout.ptr(),
            a0: dim as u32, a1: rows as u32, f0: 1e-5, ..Default::default()
        };
        launch(&kernels, &stream, "tts_rmsnorm", [rows as u32, 1, 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, rows * dim)?;
        assert!(max_abs(&got, &ref_out) < 1e-4, "tts_rmsnorm max_abs={}", max_abs(&got, &ref_out));
    }

    // ---- tts_gemv_f16 + tts_gemm_f16 ----
    {
        let (k_in, out_dim, m) = (256usize, 48usize, 3usize);
        let x = rnd(m * k_in, 3);
        let w = rnd(out_dim * k_in, 4);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; m * out_dim];
        for t in 0..m {
            for o in 0..out_dim {
                let mut acc = 0.0f64;
                for k in 0..k_in {
                    acc += wq[o * k_in + k] as f64 * x[t * k_in + k] as f64;
                }
                ref_out[t * out_dim + o] = acc as f32;
            }
        }
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let dout = DeviceBuffer::alloc(&ctx, m * out_dim * 4)?;
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: 0, b3: dout.ptr(),
            a0: k_in as u32, a1: out_dim as u32, a2: 1, ..Default::default()
        };
        launch(&kernels, &stream, "tts_gemv_f16", [out_dim as u32, 1, 1], [256, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, out_dim)?;
        assert!(max_abs(&got, &ref_out[..out_dim]) < 2e-3, "tts_gemv_f16 max_abs={}", max_abs(&got, &ref_out[..out_dim]));
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: 0, b3: dout.ptr(),
            a0: k_in as u32, a1: out_dim as u32, a2: m as u32, ..Default::default()
        };
        launch(&kernels, &stream, "tts_gemm_f16", [out_dim as u32, m as u32, 1], [256, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, m * out_dim)?;
        assert!(max_abs(&got, &ref_out) < 2e-3, "tts_gemm_f16 max_abs={}", max_abs(&got, &ref_out));
    }

    // ---- tts_attn (GQA 4Q/2KV, window=5, seq=3, hist=4) ----
    {
        let (n_q, n_kv, hd, seq, hist, window) = (4usize, 2usize, 64usize, 3usize, 4usize, 5usize);
        let kv_dim = n_kv * hd;
        let max_pos = hist + seq;
        let q = rnd(seq * n_q * hd, 5);
        let k = rnd(max_pos * kv_dim, 6);
        let v = rnd(max_pos * kv_dim, 7);
        let kq: Vec<f32> = k.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let vq: Vec<f32> = v.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut ref_out = vec![0.0f32; seq * n_q * hd];
        for t in 0..seq {
            let q_vi = hist + t;
            let k_end = q_vi + 1;
            let k_start = if k_end > window { k_end - window } else { 0 };
            for qh in 0..n_q {
                let kvh = qh / (n_q / n_kv);
                let qr = &q[t * n_q * hd + qh * hd..t * n_q * hd + (qh + 1) * hd];
                let mut scores = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for ki in k_start..k_end {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += qr[d] as f64 * kq[ki * kv_dim + kvh * hd + d] as f64;
                    }
                    let s = dot as f32 * scale;
                    scores.push(s);
                    mx = mx.max(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (si, ki) in (k_start..k_end).enumerate() {
                        acc += (exps[si] / sum) * vq[ki * kv_dim + kvh * hd + d];
                    }
                    ref_out[t * n_q * hd + qh * hd + d] = acc;
                }
            }
        }
        let dq = upload_f32(&ctx, &q)?;
        let dk = upload_f16(&ctx, &k)?;
        let dv = upload_f16(&ctx, &v)?;
        let dout = DeviceBuffer::alloc(&ctx, seq * n_q * hd * 4)?;
        let mut a = TtsOpArgs {
            b0: dq.ptr(), b1: dk.ptr(), b2: dv.ptr(), b3: dout.ptr(),
            a0: n_q as u32, a1: n_kv as u32, a2: hd as u32, a3: seq as u32,
            a4: window as u32, a5: hist as u32, f0: scale, ..Default::default()
        };
        launch(&kernels, &stream, "tts_attn", [seq as u32, n_q as u32, 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, seq * n_q * hd)?;
        assert!(max_abs(&got, &ref_out) < 2e-3, "tts_attn max_abs={}", max_abs(&got, &ref_out));
    }

    // ---- tts_causal_conv (k=3, dilation=2, pad=4) ----
    {
        let (in_c, out_c, k_k, dil, t_len) = (8usize, 6usize, 3usize, 2usize, 4usize);
        let pad = (k_k - 1) * dil;
        let hist = rnd(pad * in_c, 8);
        let x = rnd(t_len * in_c, 9);
        let w = rnd(out_c * k_k * in_c, 10);
        let bias = rnd(out_c, 11);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; t_len * out_c];
        for t in 0..t_len {
            for o in 0..out_c {
                let mut acc = bias[o];
                for ki in 0..k_k {
                    let s = t + ki * dil;
                    let row_off = if s < pad { s * in_c } else { (s - pad) * in_c };
                    let src = if s < pad { &hist[..] } else { &x[..] };
                    for ic in 0..in_c {
                        acc += wq[(o * k_k + ki) * in_c + ic] * src[row_off + ic];
                    }
                }
                ref_out[t * out_c + o] = acc;
            }
        }
        let dh = upload_f32(&ctx, &hist)?;
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * out_c * 4)?;
        let mut a = TtsOpArgs {
            b0: dh.ptr(), b1: dx.ptr(), b2: dw.ptr(), b3: db.ptr(), b4: dout.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: k_k as u32, a3: dil as u32,
            a4: t_len as u32, a5: pad as u32, ..Default::default()
        };
        launch(&kernels, &stream, "tts_causal_conv", [t_len as u32, out_c as u32, 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, t_len * out_c)?;
        assert!(max_abs(&got, &ref_out) < 2e-3, "tts_causal_conv max_abs={}", max_abs(&got, &ref_out));
    }

    // ---- tts_causal_conv_tile32 (k=7, t=40, out=40) ----
    {
        let (in_c, out_c, k_k, t_len) = (36usize, 40usize, 7usize, 40usize);
        let pad = k_k - 1;
        let hist = rnd(pad * in_c, 12);
        let x = rnd(t_len * in_c, 13);
        let w = rnd(out_c * k_k * in_c, 14);
        let bias = rnd(out_c, 15);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; t_len * out_c];
        for t in 0..t_len {
            for o in 0..out_c {
                let mut acc = bias[o];
                for ki in 0..k_k {
                    let s = t + ki;
                    for ic in 0..in_c {
                        let xv = if s < pad { hist[s * in_c + ic] } else { x[(s - pad) * in_c + ic] };
                        acc += wq[((o * k_k + ki) * in_c) + ic] * xv;
                    }
                }
                ref_out[t * out_c + o] = acc;
            }
        }
        let dh = upload_f32(&ctx, &hist)?;
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * out_c * 4)?;
        let mut a = TtsOpArgs {
            b0: dh.ptr(), b1: dx.ptr(), b2: dw.ptr(), b3: db.ptr(), b4: dout.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: k_k as u32, a3: 1, a4: t_len as u32, a5: pad as u32,
            ..Default::default()
        };
        launch(&kernels, &stream, "tts_causal_conv_tile32", [(t_len as u32).div_ceil(32), (out_c as u32).div_ceil(32), 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, t_len * out_c)?;
        assert!(max_abs(&got, &ref_out) < 2e-3, "tts_causal_conv_tile32 max_abs={}", max_abs(&got, &ref_out));
    }

    // ---- tts_conv_t_oa_tile32 (k = 2*s, t=40, out=40, s=3) ----
    {
        let (in_c, out_c, s_stride, t_len) = (36usize, 40usize, 3usize, 40usize);
        let k_k = 2 * s_stride;
        let x = rnd(t_len * in_c, 16);
        // weight layout [k, out_c, in_c]
        let w = rnd(k_k * out_c * in_c, 17);
        let bias = rnd(out_c, 18);
        let carry_in = rnd(s_stride * out_c, 19);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; t_len * s_stride * out_c];
        let mut ref_carry = vec![0.0f32; s_stride * out_c];
        for ti in 0..=t_len {
            for rem in 0..s_stride {
                for o in 0..out_c {
                    let mut acc = 0.0f32;
                    let w0 = ((rem * out_c + o) * in_c) as usize;
                    let w1 = (((rem + s_stride) * out_c + o) * in_c) as usize;
                    if ti >= 1 && ti - 1 < t_len {
                        for ic in 0..in_c { acc += wq[w1 + ic] * x[(ti - 1) * in_c + ic]; }
                    }
                    if ti < t_len {
                        for ic in 0..in_c { acc += wq[w0 + ic] * x[ti * in_c + ic]; }
                    }
                    if ti < t_len {
                        let cv = if ti == 0 { carry_in[rem * out_c + o] } else { 0.0 };
                        ref_out[(ti * s_stride + rem) * out_c + o] = acc + bias[o] + cv;
                    } else {
                        ref_carry[rem * out_c + o] = acc;
                    }
                }
            }
        }
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dci = upload_f32(&ctx, &carry_in)?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * s_stride * out_c * 4)?;
        let dco = DeviceBuffer::alloc(&ctx, s_stride * out_c * 4)?;
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: db.ptr(), b3: dci.ptr(), b4: dout.ptr(), b5: dco.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: s_stride as u32, a3: t_len as u32,
            ..Default::default()
        };
        launch(
            &kernels, &stream, "tts_conv_t_oa_tile32",
            [((t_len + 1) as u32).div_ceil(32), (out_c as u32).div_ceil(32), s_stride as u32],
            [128, 1, 1], &mut a,
        )?;
        stream.synchronize()?;
        let got = read_f32(&dout, t_len * s_stride * out_c)?;
        let got_carry = read_f32(&dco, s_stride * out_c)?;
        assert!(max_abs(&got, &ref_out) < 2e-3, "tts_conv_t_oa_tile32 out max_abs={}", max_abs(&got, &ref_out));
        assert!(max_abs(&got_carry, &ref_carry) < 2e-3, "tts_conv_t_oa_tile32 carry max_abs={}", max_abs(&got_carry, &ref_carry));
    }

    // ---- tts_conv_t_oa_hmma_f16 (k = 2*s, t=40, out=40, in=128, s=2; out_c not multiple of 64) ----
    {
        let (in_c, out_c, s_stride, t_len) = (128usize, 40usize, 2usize, 40usize);
        let k_k = 2 * s_stride;
        let x = rnd(t_len * in_c, 21);
        let w = rnd(k_k * out_c * in_c, 22);
        let bias = rnd(out_c, 23);
        let carry_in = rnd(s_stride * out_c, 24);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; t_len * s_stride * out_c];
        let mut ref_carry = vec![0.0f32; s_stride * out_c];
        for ti in 0..=t_len {
            for rem in 0..s_stride {
                for o in 0..out_c {
                    let mut acc = 0.0f32;
                    let w0 = ((rem * out_c + o) * in_c) as usize;
                    let w1 = (((rem + s_stride) * out_c + o) * in_c) as usize;
                    if ti >= 1 && ti - 1 < t_len {
                        for ic in 0..in_c { acc += wq[w1 + ic] * x[(ti - 1) * in_c + ic]; }
                    }
                    if ti < t_len {
                        for ic in 0..in_c { acc += wq[w0 + ic] * x[ti * in_c + ic]; }
                    }
                    if ti < t_len {
                        let cv = if ti == 0 { carry_in[rem * out_c + o] } else { 0.0 };
                        ref_out[(ti * s_stride + rem) * out_c + o] = acc + bias[o] + cv;
                    } else {
                        ref_carry[rem * out_c + o] = acc;
                    }
                }
            }
        }
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dci = upload_f32(&ctx, &carry_in)?;
        let dout = DeviceBuffer::alloc(&ctx, ref_out.len() * 4)?;
        let dco = DeviceBuffer::alloc(&ctx, ref_carry.len() * 4)?;
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: db.ptr(), b3: dci.ptr(), b4: dout.ptr(), b5: dco.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: s_stride as u32, a3: t_len as u32,
            ..Default::default()
        };
        launch(
            &kernels, &stream, "tts_conv_t_oa_hmma_f16",
            [(out_c as u32).div_ceil(64), ((t_len + 1) as u32).div_ceil(32), s_stride as u32],
            [128, 1, 1], &mut a,
        )?;
        stream.synchronize()?;
        let got = read_f32(&dout, t_len * s_stride * out_c)?;
        let got_carry = read_f32(&dco, s_stride * out_c)?;
        assert!(max_abs(&got, &ref_out) < 3e-3, "tts_conv_t_oa_hmma out max_abs={}", max_abs(&got, &ref_out));
        assert!(max_abs(&got_carry, &ref_carry) < 3e-3, "tts_conv_t_oa_hmma carry max_abs={}", max_abs(&got_carry, &ref_carry));
    }

    Ok(())
}

fn env_model_dir() -> Option<PathBuf> {
    let Ok(p) = std::env::var("QWEN3_TTS_DIR") else {
        eprintln!("skip: QWEN3_TTS_DIR unset");
        return None;
    };
    let dir = PathBuf::from(p);
    if dir.join("config.json").is_file() {
        Some(dir)
    } else {
        eprintln!("skip: {} is not a Qwen3-TTS checkpoint directory", dir.display());
        None
    }
}

#[test]
fn qwen3_tts_cuda_matches_cpu_oracle() -> Result<()> {
    let Some(dir) = env_model_dir() else { return Ok(()); };
    if try_gpu().is_none() {
        return Ok(());
    }
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let cpu = Qwen3TtsCpu::load(&dir)?;
    let mut gpu = Qwen3TtsCuda::load(&dir, TtsQuant::F16, None)?;
    println!("CUDA TTS engine resident GPU memory: {:.1} MiB ({})", gpu.gpu_mem_bytes as f64 / (1024.0 * 1024.0), gpu.device_name());
    let chat_ids = tok.encode(&lunatic_tts_chat_text("The quick brown fox jumps over the lazy dog. Unified memory lets every processor share the same pool of fast memory."))?;

    let (prefill, tts_pad, plen) = cpu.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
    let (prefill_g, tts_pad_g, plen_g) = gpu.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
    assert_eq!(plen, plen_g);
    let pad_diff = max_abs(&tts_pad, &tts_pad_g);
    let emb_diff = max_abs(&prefill, &prefill_g);
    println!("prefill embeds CPU-vs-CUDA max diff: {emb_diff:.6} (tts_pad {pad_diff:.6})");
    assert!(pad_diff < 1e-3, "tts_pad diff {pad_diff}");
    assert!(emb_diff < 1e-3, "prefill embed diff {emb_diff}");

    // Talker prefill logits + hidden
    let mut t_cache = cpu.talker.make_cache();
    let (logits_cpu, hidden_cpu) = cpu.talker.forward_embeds(&prefill, plen, &mut t_cache)?;
    let (logits_gpu, hidden_gpu) = gpu.talker_prefill_from(&prefill, plen, 0)?;
    assert!(max_abs(&logits_cpu, &logits_gpu) < 0.05, "prefill logits diff {}", max_abs(&logits_cpu, &logits_gpu));
    assert!(max_abs(&hidden_cpu, &hidden_gpu) < 0.05, "prefill hidden diff {}", max_abs(&hidden_cpu, &hidden_gpu));

    // Greedy c0 + Code Predictor frame
    let params = TtsSampleParams::greedy();
    let mut rng_c = TtsRng::new(42);
    let mut rng_g = TtsRng::new(42);
    let mut masked = logits_cpu.clone();
    apply_talker_masks(&mut masked, cpu.cfg.talker.codec_eos_token_id, &[], 1.0, 64);
    let c0 = sample_logits(&masked, &params, &mut rng_c);
    let c0_g = sample_logits(&logits_gpu, &params, &mut rng_g);
    assert_eq!(c0, c0_g, "greedy talker argmax differs");
    let c0_emb = cpu.talker.codec_embed_row(c0).to_vec();
    let mut cp_cache = cpu.predictor.make_cache();
    let mut cap_c = Vec::new();
    let codes_cpu = cpu.predictor.predict_frame(c0, &hidden_cpu, &c0_emb, &params, &mut rng_c, &mut cp_cache, Some(&mut cap_c))?;
    let mut cap_g = Vec::new();
    let codes_gpu = gpu.predict_frame_capture(c0, &hidden_gpu, &c0_emb, &params, &mut rng_g, Some(&mut cap_g))?;
    assert_eq!(codes_gpu.len(), codes_cpu.len());
    let cp_logits_diff = cap_c.iter().zip(&cap_g).map(|(a, b)| max_abs(a, b)).fold(0.0f32, f32::max);
    assert!(cp_logits_diff < 0.1, "CP logits diff {cp_logits_diff}");
    let matched = codes_cpu.iter().zip(&codes_gpu).filter(|(a, b)| a == b).count();
    assert!(matched >= codes_cpu.len() - 1, "CP greedy code matches {matched}/{}", codes_cpu.len());

    // Vocoder on identical frames
    let frames: Vec<Vec<u32>> = vec![codes_cpu.clone(); 4];
    let mut vstate = cpu.vocoder.make_state();
    let wav_cpu = cpu.vocoder.streaming_step(&frames, &mut vstate)?;
    let wav_gpu = gpu.vocoder_step(&frames)?;
    assert_eq!(wav_gpu.len(), wav_cpu.len());
    let wav_diff = max_abs(&wav_cpu, &wav_gpu);
    assert!(wav_diff < 1e-3, "vocoder CUDA vs CPU diff {wav_diff}");
    Ok(())
}

fn lunatic_tts_chat_text(text: &str) -> String {
    format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")
}

/// Kernel micro-benchmark for the TTS vocoder shapes (ignored; run with `--ignored --nocapture`).
#[test]
#[ignore]
fn tts_kernel_micro_bench() -> Result<()> {
    use cuda::runtime::Event;
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    let time_it = |name: &str, grid: [u32; 3], block: [u32; 3], args: &mut TtsOpArgs, reps: usize| -> Result<f32> {
        for _ in 0..40 { launch(&kernels, &stream, name, grid, block, args)?; }
        stream.synchronize()?;
        let e0 = Event::new_timed(&ctx)?;
        let e1 = Event::new_timed(&ctx)?;
        e0.record(&stream)?;
        for _ in 0..reps { launch(&kernels, &stream, name, grid, block, args)?; }
        e1.record(&stream)?;
        e1.synchronize()?;
        Ok(e1.elapsed_ms(&e0)? / reps as f32)
    };
    // causal conv shapes from the decoder blocks: (t_len, out_c, in_c)
    for (t_len, out_c, in_c) in [(128usize, 768usize, 768usize), (640, 384, 384), (2560, 192, 192), (7680, 96, 96), (32, 1024, 1024)] {
        let k = 7usize;
        let pad = 6usize;
        let dh = DeviceBuffer::alloc(&ctx, pad * in_c * 4)?;
        let dx = DeviceBuffer::alloc(&ctx, t_len * in_c * 4)?;
        let dw = DeviceBuffer::alloc(&ctx, out_c * k * in_c * 2)?;
        let db = DeviceBuffer::alloc(&ctx, out_c * 4)?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * out_c * 4)?;
        let build = || TtsOpArgs {
            b0: dh.ptr(), b1: dx.ptr(), b2: dw.ptr(), b3: db.ptr(), b4: dout.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: k as u32, a3: 1, a4: t_len as u32, a5: pad as u32,
            ..Default::default()
        };
        let reps = if t_len > 2000 { 30 } else { 100 };
        let mut a = build();
        let t_tile = time_it("tts_causal_conv_tile32", [(t_len as u32).div_ceil(32), (out_c as u32).div_ceil(32), 1], [128, 1, 1], &mut a, reps)?;
        let mut a = build();
        let t_old = time_it("tts_causal_conv4", [(t_len as u32).div_ceil(4), out_c as u32, 1], [128, 1, 1], &mut a, reps)?;
        println!("conv k=7 t={t_len} out={out_c} in={in_c}: tile32={t_tile:.3}ms old_conv4={t_old:.3}ms");
    }
    // pointwise gemm shapes: (m, out_dim, K)
    for (m, out_dim, kdim) in [(128usize, 768, 768), (640, 384, 384), (2560, 192, 192), (7680, 96, 96), (32, 4096, 1024), (16, 4096, 1024), (4, 2048, 1024), (16, 2048, 1024)] {
        let dx = DeviceBuffer::alloc(&ctx, m * kdim * 4)?;
        let dw = DeviceBuffer::alloc(&ctx, out_dim * kdim * 2)?;
        let dout = DeviceBuffer::alloc(&ctx, m * out_dim * 4)?;
        let build = || TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: 0, b3: dout.ptr(),
            a0: kdim as u32, a1: out_dim as u32, a2: m as u32, ..Default::default()
        };
        let reps = 100;
        let mut a = build();
        let t_tile = time_it("tts_gemm_f16_tile32", [(out_dim as u32).div_ceil(32), (m as u32).div_ceil(32), 1], [128, 1, 1], &mut a, reps)?;
        let mut a = build();
        let t_old = time_it("tts_gemm_f16", [out_dim as u32, m as u32, 1], [256, 1, 1], &mut a, reps)?;
        println!("gemm m={m} out={out_dim} K={kdim}: tile32={t_tile:.3}ms old={t_old:.3}ms");
    }
    Ok(())
}


#[test]
#[ignore]
fn tts_gemv_micro_bench() -> Result<()> {
    use cuda::runtime::Event;
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    let time_it = |name: &str, grid: [u32; 3], block: [u32; 3], args: &mut TtsOpArgs, reps: usize| -> Result<f32> {
        for _ in 0..40 { launch(&kernels, &stream, name, grid, block, args)?; }
        stream.synchronize()?;
        let e0 = Event::new_timed(&ctx)?;
        let e1 = Event::new_timed(&ctx)?;
        e0.record(&stream)?;
        for _ in 0..reps { launch(&kernels, &stream, name, grid, block, args)?; }
        e1.record(&stream)?;
        e1.synchronize()?;
        Ok(e1.elapsed_ms(&e0)? / reps as f32)
    };
    // Q8 tiled vs simple at small m (talker prefill / CP step 0 shapes)
    for (m, out_dim, k) in [(16usize, 4096usize, 1024usize), (16, 6144, 1024), (16, 1024, 3072), (4, 4096, 1024), (2, 4096, 1024), (8, 4096, 1024)] {
        let dx = DeviceBuffer::alloc(&ctx, m * k * 4)?;
        let dcodes = DeviceBuffer::alloc(&ctx, out_dim * k)?;
        let dscales = DeviceBuffer::alloc(&ctx, out_dim * (k / 32) * 2)?;
        let dout = DeviceBuffer::alloc(&ctx, m * out_dim * 4)?;
        let reps = 100;
        let build = || TtsOpArgs {
            b0: dx.ptr(), b1: dcodes.ptr(), b2: dscales.ptr(), b3: 0, b4: dout.ptr(),
            a0: k as u32, a1: out_dim as u32, a2: m as u32, ..Default::default()
        };
        let mut a = build();
        let t_old = time_it("tts_gemm_q8_0", [out_dim as u32, m as u32, 1], [256, 1, 1], &mut a, reps)?;
        let mut a = build();
        let t_tile = time_it("tts_gemm_q8_0_tile32", [(out_dim as u32).div_ceil(32), (m as u32).div_ceil(32), 1], [128, 1, 1], &mut a, reps)?;
        println!("q8 gemm m={m} out={out_dim} K={k}: old={t_old:.3}ms tile32={t_tile:.3}ms");
    }
    for (out_dim, k) in [(4096usize, 1024usize), (1024, 2048), (6144, 1024), (1024, 3072), (3072, 1024)] {
        let dx = DeviceBuffer::alloc(&ctx, k * 4)?;
        let dcodes = DeviceBuffer::alloc(&ctx, out_dim * k)?;
        let dscales = DeviceBuffer::alloc(&ctx, out_dim * (k / 32) * 2)?;
        let dout = DeviceBuffer::alloc(&ctx, out_dim * 4)?;
        let bytes = out_dim * k;
        let reps = 50;
        let build_q8 = || TtsOpArgs {
            b0: dx.ptr(), b1: dcodes.ptr(), b2: dscales.ptr(), b3: 0, b4: dout.ptr(),
            a0: k as u32, a1: out_dim as u32, ..Default::default()
        };
        let mut a = build_q8();
        let t_old = time_it("tts_gemv_q8_0", [out_dim as u32, 1, 1], [256, 1, 1], &mut a, reps)?;
        let mut a = build_q8();
        let t_warp = time_it("tts_gemv_q8_0_warp", [(out_dim as u32).div_ceil(8), 1, 1], [256, 1, 1], &mut a, reps)?;
        println!(
            "q8 gemv out={out_dim} K={k}: old={t_old:.3}ms warp={t_warp:.3}ms ({:.0} GB/s warp)",
            (bytes as f32 / (t_warp * 1e-3)) / 1e9
        );
        // F16 version
        let dwf16 = DeviceBuffer::alloc(&ctx, out_dim * k * 2)?;
        let build_f16 = || TtsOpArgs {
            b0: dx.ptr(), b1: dwf16.ptr(), b2: 0, b3: dout.ptr(),
            a0: k as u32, a1: out_dim as u32, ..Default::default()
        };
        let mut a = build_f16();
        let t_old = time_it("tts_gemv_f16", [out_dim as u32, 1, 1], [256, 1, 1], &mut a, reps)?;
        let mut a = build_f16();
        let t_warp = time_it("tts_gemv_f16_warp", [(out_dim as u32).div_ceil(8), 1, 1], [256, 1, 1], &mut a, reps)?;
        println!(
            "f16 gemv out={out_dim} K={k}: old={t_old:.3}ms warp={t_warp:.3}ms ({:.0} GB/s warp)",
            (2.0 * bytes as f32 / (t_warp * 1e-3)) / 1e9
        );
    }
    Ok(())
}

#[test]
#[ignore]
fn tts_graph_replay_micro_bench() -> Result<()> {
    let Some(dir) = env_model_dir() else { return Ok(()); };
    if try_gpu().is_none() { return Ok(()); }
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let gpu = Qwen3TtsCuda::load(&dir, TtsQuant::Q8_0, None)?;
    let chat_ids = tok.encode(&lunatic_tts_chat_text("Hello there."))?;
    let (prefill, _tts_pad, plen) = gpu.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
    let (logits, hidden) = gpu.talker_prefill_from(&prefill, plen, 0)?;
    let h = gpu.config().talker.hidden_size;
    let _ = h;
    let params = TtsSampleParams {
        temperature: 0.6,
        top_k: 25,
        top_p: 0.9,
        repetition_penalty: 1.5,
        repetition_window: 64,
    };
    let mut rng = TtsRng::new(42);
    let mut pos = plen;
    // warmup
    for _ in 0..5 {
        let c0 = sample_logits(&logits, &params, &mut rng);
        let c0_emb = gpu.talker_codec_embed_row(c0).to_vec();
        let _codes = gpu.predict_frame(c0, &hidden, &c0_emb, &params, &mut rng)?;
        let (_l, _hd) = gpu.talker_decode_step(pos)?;
        pos += 1;
    }
    let n = 60usize;
    let t0 = std::time::Instant::now();
    let mut cp_time = 0.0f64;
    let mut tk_time = 0.0f64;
    for _ in 0..n {
        let c0 = sample_logits(&logits, &params, &mut rng);
        let c0_emb = gpu.talker_codec_embed_row(c0).to_vec();
        let tt = std::time::Instant::now();
        let _codes = gpu.predict_frame(c0, &hidden, &c0_emb, &params, &mut rng)?;
        cp_time += tt.elapsed().as_secs_f64() * 1e3;
        let tt = std::time::Instant::now();
        let (_l, _hd) = gpu.talker_decode_step(pos)?;
        tk_time += tt.elapsed().as_secs_f64() * 1e3;
        pos = plen + 1 + (pos - plen) % 64;
    }
    println!(
        "avg per iteration: predictor_frame={:.3}ms talker_decode_step={:.3}ms total={:.1}ms",
        cp_time / n as f64,
        tk_time / n as f64,
        t0.elapsed().as_secs_f64() * 1e3 / n as f64
    );
    Ok(())
}

#[test]
fn tts_hmma_kernels_match_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    // ---- tts_gemm_hmma_f16 ----
    for (m, out_dim, kdim, with_bias) in [(5usize, 64usize, 128usize, true), (2, 4096, 1024, true), (2, 4096, 1024, false), (2, 1024, 2048, false), (2, 6144, 1024, false), (2, 1024, 3072, false), (2, 2048, 1024, false), (2, 1024, 1024, false), (14, 4096, 1024, false), (16, 6144, 1024, false), (2, 2048, 2048, false)] {
        let (m, out_dim, kdim) = (m, out_dim, kdim);
        let x = rnd(m * kdim, 21);
        let w = rnd(out_dim * kdim, 22);
        let bias = if with_bias { rnd(out_dim, 23) } else { vec![0.0f32; out_dim] };
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let xq: Vec<f32> = x.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; m * out_dim];
        for n in 0..m {
            for o in 0..out_dim {
                let mut acc = bias[o] as f64;
                for kk in 0..kdim { acc += xq[n * kdim + kk] as f64 * wq[o * kdim + kk] as f64; }
                ref_out[n * out_dim + o] = acc as f32;
            }
        }
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dout = DeviceBuffer::alloc(&ctx, m * out_dim * 4)?;
        let mut a = TtsOpArgs {
            b0: dx.ptr(), b1: dw.ptr(), b2: if with_bias { db.ptr() } else { 0 }, b3: dout.ptr(),
            a0: kdim as u32, a1: out_dim as u32, a2: m as u32, ..Default::default()
        };
        launch(&kernels, &stream, "tts_gemm_hmma_f16", [(out_dim as u32).div_ceil(64), (m as u32).div_ceil(32), 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, m * out_dim)?;
        let err = max_abs(&got, &ref_out);
        if err > 2e-2 {
            for n in 0..m {
                println!("row {n}: got {:?}", &got[n * out_dim..n * out_dim + 4]);
                println!("row {n}: ref {:?}", &ref_out[n * out_dim..n * out_dim + 4]);
            }
        }
        assert!(err < 2e-2, "tts_gemm_hmma_f16 m={m} out={out_dim} K={kdim} max_abs={err}");
    }
    // ---- tts_conv_hmma_f16 ----
    {
        let (t_len, out_c, in_c, k_k) = (40usize, 64usize, 72usize, 3usize);
        let pad = (k_k - 1) * 1;
        let hist = rnd(pad * in_c, 31);
        let x = rnd(t_len * in_c, 32);
        let w = rnd(out_c * k_k * in_c, 33);
        let bias = rnd(out_c, 34);
        let wq: Vec<f32> = w.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let xq: Vec<f32> = x.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let hq: Vec<f32> = hist.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut ref_out = vec![0.0f32; t_len * out_c];
        for t in 0..t_len {
            for o in 0..out_c {
                let mut acc = bias[o] as f64;
                for ki in 0..k_k {
                    for ic in 0..in_c {
                        let s = t + ki;
                        let xv = if s < pad { hq[s * in_c + ic] } else { xq[(s - pad) * in_c + ic] };
                        acc += wq[(o * k_k + ki) * in_c + ic] as f64 * xv as f64;
                    }
                }
                ref_out[t * out_c + o] = acc as f32;
            }
        }
        let dh = upload_f32(&ctx, &hist)?;
        let dx = upload_f32(&ctx, &x)?;
        let dw = upload_f16(&ctx, &w)?;
        let db = upload_f32(&ctx, &bias)?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * out_c * 4)?;
        let mut a = TtsOpArgs {
            b0: dh.ptr(), b1: dx.ptr(), b2: dw.ptr(), b3: db.ptr(), b4: dout.ptr(),
            a0: in_c as u32, a1: out_c as u32, a2: k_k as u32, a3: 1, a4: t_len as u32, a5: pad as u32,
            ..Default::default()
        };
        launch(&kernels, &stream, "tts_conv_hmma_f16", [(out_c as u32).div_ceil(64), (t_len as u32).div_ceil(32), 1], [128, 1, 1], &mut a)?;
        stream.synchronize()?;
        let got = read_f32(&dout, t_len * out_c)?;
        let err = max_abs(&got, &ref_out);
        if err > 2e-2 {
            for t in 0..2 {
                println!("conv row {t}: got {:?}", &got[t * out_c..t * out_c + 3]);
                println!("conv row {t}: ref {:?}", &ref_out[t * out_c..t * out_c + 3]);
            }
        }
        assert!(err < 2e-2, "tts_conv_hmma_f16 max_abs={err}");
    }
    Ok(())
}





#[test]
#[ignore]
fn tts_sample_micro_bench() -> Result<()> {
    use cuda::runtime::Event;
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    let logits = upload_f32(&ctx, &rnd(2048, 5))?;
    let codes = DeviceBuffer::alloc(&ctx, 16 * 4)?;
    let rng = upload_f32(&ctx, &[0.5f32; 16])?;
    // Burn ~50 ms to lift the GPU out of low-power clocks before timing.
    {
        let cfg: [u32; 5] = [0.0f32.to_bits(), 25, 0.9f32.to_bits(), 2048, 0];
        let b = DeviceBuffer::alloc(&ctx, 64)?;
        b.write(0, bytemuck::cast_slice(&cfg))?;
        let mut aw = TtsOpArgs { b0: logits.ptr(), b1: codes.ptr(), b2: rng.ptr(), b3: b.ptr(), a0: 0, a1: 1, ..Default::default() };
        for _ in 0..3000 { launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut aw)?; }
        stream.synchronize()?;
    }
    for (greedy, top_k) in [(1u32, 0u32), (0, 1), (0, 8), (0, 25), (0, 64)] {
        let inv_temp = if greedy == 1 { 0.0f32 } else { 1.0 / 0.6 };
        let cfg: [u32; 5] = [inv_temp.to_bits(), top_k, 0.9f32.to_bits(), 2048, greedy];
        let cfg_b = DeviceBuffer::alloc(&ctx, 64)?;
        cfg_b.write(0, bytemuck::cast_slice(&cfg))?;
        let mut a = TtsOpArgs {
            b0: logits.ptr(), b1: codes.ptr(), b2: rng.ptr(), b3: cfg_b.ptr(),
            a0: 0, a1: 1, ..Default::default()
        };
        for _ in 0..10 { launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut a)?; }
        stream.synchronize()?;
        let e0 = Event::new_timed(&ctx)?;
        let e1 = Event::new_timed(&ctx)?;
        e0.record(&stream)?;
        for _ in 0..400 { launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut a)?; }
        e1.record(&stream)?;
        e1.synchronize()?;
        println!("tts_sample greedy={greedy} top_k={top_k}: {:.2} us", e1.elapsed_ms(&e0)? * 1000.0 / 400.0);
    }
    Ok(())
}


#[test]
fn tts_sample_matches_cpu_semantics() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    let cfg_buf = |inv_temp: f32, top_k: u32, top_p: f32, vocab: u32, greedy: u32| -> Result<DeviceBuffer> {
        let cfg: [u32; 5] = [inv_temp.to_bits(), top_k, top_p.to_bits(), vocab, greedy];
        let b = DeviceBuffer::alloc(&ctx, 32)?;
        b.write(0, bytemuck::cast_slice(&cfg))?;
        Ok(b)
    };
    // 1. greedy: argmax with lowest-index tie-break, including masked (-inf) and NaN entries.
    let mut logits = rnd(2048, 41);
    logits[100] = 5.0;
    logits[1500] = 5.0; // tie -> lower index 100 must win
    logits[7] = f32::NEG_INFINITY;
    logits[9] = f32::NAN;
    let dl = upload_f32(&ctx, &logits)?;
    let codes = DeviceBuffer::alloc(&ctx, 64)?;
    let rng = upload_f32(&ctx, &[0.5f32; 16])?;
    let cfg = cfg_buf(0.0, 0, 1.0, 2048, 1)?;
    let mut a = TtsOpArgs { b0: dl.ptr(), b1: codes.ptr(), b2: rng.ptr(), b3: cfg.ptr(), a0: 0, a1: 0, ..Default::default() };
    launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut a)?;
    stream.synchronize()?;
    let mut out = [0u32; 1];
    codes.read(0, bytemuck::cast_slice_mut(&mut out))?;
    assert_eq!(out[0], 100, "greedy tie-break (lowest index wins)");
    // 2. sampled: top_k truncation + top_p; deterministic and within top-k.
    let mut logits2 = vec![-100.0f32; 2048];
    for i in 0..80 { logits2[i] = if i == 40 { 10.0 } else { -(i as f32) * 0.1 }; }
    logits2[1000] = 20.0;
    let dl2 = upload_f32(&ctx, &logits2)?;
    let cfg2 = cfg_buf(1.0 / 0.7, 25, 0.9, 2048, 0)?;
    let rng2 = upload_f32(&ctx, &[0.25f32; 16])?;
    let mut a2 = TtsOpArgs { b0: dl2.ptr(), b1: codes.ptr(), b2: rng2.ptr(), b3: cfg2.ptr(), a0: 0, a1: 1, ..Default::default() };
    let mut first = 0u32;
    for rep in 0..5 {
        launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut a2)?;
        stream.synchronize()?;
        let mut o = [0u32; 1];
        codes.read(4, bytemuck::cast_slice_mut(&mut o))?;
        if rep == 0 { first = o[0]; } else { assert_eq!(o[0], first, "sampler must be deterministic for fixed rng_u"); }
        // chosen must be among top-k (index 1000 is the clear max; others are 0..24-ish)
        assert!(o[0] == 1000 || (o[0] as usize) < 80, "chosen {} not in top-k", o[0]);
    }
    // 3. top_k=1 degenerates to argmax even at T>0.
    let cfg3 = cfg_buf(1.0 / 0.7, 1, 1.0, 2048, 0)?;
    let mut a3 = TtsOpArgs { b0: dl2.ptr(), b1: codes.ptr(), b2: rng2.ptr(), b3: cfg3.ptr(), a0: 0, a1: 2, ..Default::default() };
    launch(&kernels, &stream, "tts_sample", [1, 1, 1], [256, 1, 1], &mut a3)?;
    stream.synchronize()?;
    let mut o3 = [0u32; 1];
    codes.read(8, bytemuck::cast_slice_mut(&mut o3))?;
    assert_eq!(o3[0], 1000, "top_k=1 must pick the argmax");
    Ok(())
}



#[test]
#[ignore]
fn tts_small_kernel_micro_bench() -> Result<()> {
    use cuda::runtime::Event;
    let Some((_dev, ctx, stream, kernels)) = try_gpu() else { return Ok(()); };
    let time_it = |name: &str, grid: [u32; 3], block: [u32; 3], args: &mut TtsOpArgs, reps: usize| -> Result<f32> {
        for _ in 0..600 { launch(&kernels, &stream, name, grid, block, args)?; }
        stream.synchronize()?;
        let e0 = Event::new_timed(&ctx)?;
        let e1 = Event::new_timed(&ctx)?;
        e0.record(&stream)?;
        for _ in 0..reps { launch(&kernels, &stream, name, grid, block, args)?; }
        e1.record(&stream)?;
        e1.synchronize()?;
        Ok(e1.elapsed_ms(&e0)? * 1000.0 / reps as f32)
    };
    // CP decode shapes (0.6B): q_dim 2048, kv_dim 1024, hd 128, heads 16/8, hidden 1024, inter 3072
    let (n_q, n_kv, hd) = (16u32, 8u32, 128u32);
    let qkv = DeviceBuffer::alloc(&ctx, (n_q + 2 * n_kv) as usize * hd as usize * 4)?;
    qkv.write(0, bytemuck::cast_slice(&vec![0.01f32; (n_q + 2 * n_kv) as usize * hd as usize]))?;
    let q = DeviceBuffer::alloc(&ctx, n_q as usize * hd as usize * 4)?;
    q.write(0, bytemuck::cast_slice(&vec![0.01f32; n_q as usize * hd as usize]))?;
    let qn = upload_f32(&ctx, &vec![1.0f32; hd as usize])?;
    let kc = DeviceBuffer::alloc(&ctx, 2048 * n_kv as usize * hd as usize * 2)?;
    kc.write(0, bytemuck::cast_slice(&vec![0x2000u16; 2048 * n_kv as usize * hd as usize]))?;
    let vc = DeviceBuffer::alloc(&ctx, 2048 * n_kv as usize * hd as usize * 2)?;
    vc.write(0, bytemuck::cast_slice(&vec![0x2000u16; 2048 * n_kv as usize * hd as usize]))?;
    let ao = DeviceBuffer::alloc(&ctx, n_q as usize * hd as usize * 4)?;
    let pos = DeviceBuffer::alloc(&ctx, 16)?;
    pos.write(0, &512u32.to_le_bytes())?;
    let hist = DeviceBuffer::alloc(&ctx, 4)?;
    hist.write(0, &512u32.to_le_bytes())?;
    let mut a = TtsOpArgs {
        b0: qkv.ptr(), b1: q.ptr(), b2: qn.ptr(), b3: qn.ptr(), b4: kc.ptr(), b5: vc.ptr(), b6: pos.ptr(),
        a0: n_q, a1: n_kv, a2: hd, a3: 1, a4: 1, a5: 2048, a6: 0, a7: 0,
        f0: 1e-6, f1: 10000.0, ..Default::default()
    };
    println!("qkv_rope (M=1, device pos): {:.2} us", time_it("tts_qkv_rope", [1, n_q + n_kv, 1], [32, 1, 1], &mut a, 200)?);
    let half = hd as usize / 2;
    let mut tab = vec![0.0f32; 2048 * half * 2];
    for p in 0..2048usize {
        for i in 0..half {
            let freq = 1.0f32 / 10000.0f32.powf((2 * i) as f32 / hd as f32);
            let ang = p as f32 * freq;
            tab[2 * (p * half + i)] = ang.cos();
            tab[2 * (p * half + i) + 1] = ang.sin();
        }
    }
    let rtab = upload_f32(&ctx, &tab)?;
    for hkeys in [8u32, 64, 512] {
        pos.write(0, &(hkeys as u32 - 1).to_le_bytes())?;
        let mut ra = TtsOpArgs {
            b0: qkv.ptr(), b1: qn.ptr(), b2: qn.ptr(), b3: kc.ptr(), b4: vc.ptr(), b5: q.ptr(),
            b6: pos.ptr(), b7: rtab.ptr(),
            a0: n_q, a1: n_kv, a2: hd, a3: 1, a4: 0, a5: 2048, a6: 0, a7: 0,
            f0: 1e-6, f1: 10000.0, f2: 1.0 / (hd as f32).sqrt(), ..Default::default()
        };
        println!("rope_attn (M=1, {} keys, table): {:.2} us", hkeys + 1, time_it("tts_rope_attn", [1, n_q, 1], [256, 1, 1], &mut ra, 400)?);
    }
    {
        pos.write(0, &7u32.to_le_bytes())?;
        let mut ra = TtsOpArgs {
            b0: qkv.ptr(), b1: qn.ptr(), b2: qn.ptr(), b3: kc.ptr(), b4: vc.ptr(), b5: q.ptr(),
            b6: pos.ptr(), b7: 0,
            a0: n_q, a1: n_kv, a2: hd, a3: 1, a4: 0, a5: 2048, a6: 0, a7: 0,
            f0: 1e-6, f1: 10000.0, f2: 1.0 / (hd as f32).sqrt(), ..Default::default()
        };
        println!("rope_attn (M=1, 9 keys, powf fallback): {:.2} us", time_it("tts_rope_attn", [1, n_q, 1], [256, 1, 1], &mut ra, 400)?);
    }
    for hkeys in [8u32, 16, 64, 128, 512, 1023] {
        let mut a = TtsOpArgs {
            b0: q.ptr(), b1: kc.ptr(), b2: vc.ptr(), b3: ao.ptr(),
            a0: n_q, a1: n_kv, a2: hd, a3: 1, a4: 0, a5: hkeys, f0: 1.0 / (hd as f32).sqrt(), ..Default::default()
        };
        println!("attn (M=1, {} keys): {:.2} us", hkeys + 1, time_it("tts_attn", [1, n_q, 1], [256, 1, 1], &mut a, 400)?);
    }
    let _ = &hist;
    let x = DeviceBuffer::alloc(&ctx, 1024 * 4)?;
    let add = DeviceBuffer::alloc(&ctx, 1024 * 4)?;
    let nw = DeviceBuffer::alloc(&ctx, 1024 * 4)?;
    let mut a = TtsOpArgs { b0: x.ptr(), b1: add.ptr(), b2: nw.ptr(), b3: x.ptr(), a0: 1024, a1: 1, f0: 1e-6, ..Default::default() };
    println!("add_rmsnorm (1024, 256t): {:.2} us", time_it("tts_add_rmsnorm", [1, 1, 1], [256, 1, 1], &mut a, 400)?);
    let gu = DeviceBuffer::alloc(&ctx, 6144 * 4)?;
    let swi = DeviceBuffer::alloc(&ctx, 3072 * 4)?;
    let mut a = TtsOpArgs { b0: gu.ptr(), b1: swi.ptr(), a0: 3072, a1: 1, ..Default::default() };
    println!("swiglu (3072): {:.2} us", time_it("tts_swiglu", [12, 1, 1], [256, 1, 1], &mut a, 200)?);
    Ok(())
}
