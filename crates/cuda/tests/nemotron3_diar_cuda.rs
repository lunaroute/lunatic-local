//! CUDA kernel parity and live model tests for NVIDIA Nemotron-3-Diarization.
//!
//! GPU tests auto-select a supported CUDA device (or `LUNATIC_CUDA_DEVICE`) and skip cleanly on
//! hosts without a supported `sm_86`/`sm_120`/`sm_121` GPU unless `LUNATIC_REQUIRE_GPU=1`.

#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::AsrOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use cuda::Nemotron3DiarCuda;
use half::f16;
use model::cohere_audio::{load_wav_16k_mono, mel_frame_count};
use model::nemotron3_diar::parity::{frame_agreement, max_abs_diff};
use model::nemotron3_diar::post::DiarOptions;
use model::nemotron3_diar::refdata::RefDir;
use std::path::{Path, PathBuf};

const BOUND: f32 = 0.02;

fn env_model_dir() -> Option<PathBuf> {
    let Ok(m) = std::env::var("NEMOTRON_DIAR_DIR") else {
        eprintln!("skip: NEMOTRON_DIAR_DIR must be set");
        return None;
    };
    Some(PathBuf::from(m))
}

fn env_dirs() -> Option<(PathBuf, PathBuf)> {
    let (Ok(m), Ok(r)) = (std::env::var("NEMOTRON_DIAR_DIR"), std::env::var("NEMOTRON_DIAR_REF")) else {
        eprintln!("skip: NEMOTRON_DIAR_DIR and NEMOTRON_DIAR_REF must both be set");
        return None;
    };
    Some((PathBuf::from(m), PathBuf::from(r)))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn ref_probs(r: &RefDir, n: usize) -> Vec<[f32; 8]> {
    let (p, shape) = r.f32("probs").unwrap();
    assert_eq!(shape, vec![n + 1, 8], "reference probs shape");
    p.chunks_exact(8).take(n).map(|c| c.try_into().unwrap()).collect()
}

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    let require = matches!(std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref(), Some("1" | "true" | "TRUE"));
    let explicit = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse::<usize>().ok());
    let dev = if let Some(ord) = explicit {
        Device::get(ord).ok()
    } else {
        let count = Device::count().unwrap_or(0);
        (0..count)
            .filter_map(|i| Device::get(i).ok())
            .find(|d| matches!(d.compute_capability().ok(), Some((12, 0 | 1) | (8, 6 | 9))))
    };
    let Some(dev) = dev else {
        if require {
            panic!("LUNATIC_REQUIRE_GPU=1 but no supported CUDA GPU (sm_86/sm_120/sm_121) found");
        }
        eprintln!("skip: no supported CUDA GPU (sm_86/sm_120/sm_121)");
        return None;
    };
    let sm = dev.sm().ok()?;
    let ctx = Context::primary(&dev).ok()?;
    let stream = Stream::new(&ctx, 0).ok()?;
    let kernels = match Kernels::load_auto(&ctx, sm) {
        Ok(k) => k,
        Err(e) => {
            if require {
                panic!("LUNATIC_REQUIRE_GPU=1 but Kernels::load_auto failed: {e}");
            }
            eprintln!("skip: {e}");
            return None;
        }
    };
    Some((dev, ctx, stream, kernels))
}

fn gen_f32(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i.wrapping_add(seed)).wrapping_mul(2654435761) >> 16;
            ((x as i16) as f32 / 32768.0) * scale
        })
        .collect()
}

#[test]
fn diar_gather_ln_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (n_enc, l, d) = (4usize, 5usize, 512usize);
    let eps = 1e-5f32;
    // Include large offsets (+500) so single-pass E[x^2] - E[x]^2 would lose precision vs two-pass.
    let embeds_f32: Vec<f32> = gen_f32(n_enc * d, 11, 2.0)
        .into_iter()
        .enumerate()
        .map(|(i, v)| v + if (i / d) == 2 { 500.0 } else { 0.0 })
        .collect();
    let embeds_f16: Vec<u16> = embeds_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let embeds_q: Vec<f32> = embeds_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let silence: Vec<f32> = gen_f32(d, 73, 3.0).into_iter().map(|v| v - 250.0).collect();
    let ln_w = gen_f32(d, 101, 1.5);
    let ln_b = gen_f32(d, 211, 0.5);
    let src: [i32; 5] = [2, -1, 0, -1, 1];

    let mut ref_h = vec![0.0f32; l * d];
    for (t, &s) in src.iter().enumerate() {
        let row: &[f32] = if s >= 0 {
            let idx = s as usize;
            &embeds_q[idx * d..(idx + 1) * d]
        } else {
            &silence
        };
        let mean: f64 = row.iter().map(|&x| x as f64).sum::<f64>() / d as f64;
        let var: f64 = row.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for i in 0..d {
            ref_h[t * d + i] = ((row[i] as f64 - mean) * inv * ln_w[i] as f64 + ln_b[i] as f64) as f32;
        }
    }

    let d_embeds = DeviceBuffer::alloc(&ctx, embeds_f16.len() * 2)?;
    d_embeds.write(0, bytemuck::cast_slice(&embeds_f16))?;
    let d_sil = DeviceBuffer::alloc(&ctx, silence.len() * 4)?;
    d_sil.write(0, bytemuck::cast_slice(&silence))?;
    let d_src = DeviceBuffer::alloc(&ctx, src.len() * 4)?;
    d_src.write(0, bytemuck::cast_slice(&src))?;
    let d_w = DeviceBuffer::alloc(&ctx, ln_w.len() * 4)?;
    d_w.write(0, bytemuck::cast_slice(&ln_w))?;
    let d_b = DeviceBuffer::alloc(&ctx, ln_b.len() * 4)?;
    d_b.write(0, bytemuck::cast_slice(&ln_b))?;
    let d_h = DeviceBuffer::alloc(&ctx, l * d * 4)?;

    let mut args = AsrOpArgs {
        b0: d_embeds.ptr(),
        b1: d_sil.ptr(),
        b2: d_src.ptr(),
        b3: d_w.ptr(),
        b4: d_b.ptr(),
        b5: d_h.ptr(),
        a0: l as u32,
        a1: d as u32,
        f0: eps,
        ..Default::default()
    };
    unsafe {
        kernels.launch("diar_gather_ln_f32", &LaunchConfig::new([l as u32, 1, 1], [128, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;

    let mut got = vec![0.0f32; l * d];
    d_h.read(0, bytemuck::cast_slice_mut(&mut got))?;
    let max_abs = got.iter().zip(&ref_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_abs < 2e-3, "diar_gather_ln_f32 max_abs={max_abs}");
    Ok(())
}

#[test]
fn diar_head_out_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (l, hd, n_spk) = (7usize, 192usize, 8usize);
    let dense_f32 = gen_f32(8 * l * hd, 17, 2.5);
    let dense_f16: Vec<u16> = dense_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let dense_q: Vec<f32> = dense_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let dense_b = gen_f32(hd, 29, 0.5);
    let out_w = gen_f32(n_spk * hd, 43, 0.25);
    let out_b = gen_f32(n_spk, 59, 0.4);

    let mut ref_logits = vec![0.0f32; 8 * l * n_spk];
    let mut ref_probs = vec![0.0f32; l * n_spk];
    for t in 0..l {
        let mut psum = [0.0f64; 8];
        for s in 0..8 {
            let r = 8 * t + s;
            for j in 0..n_spk {
                let mut acc = out_b[j] as f64;
                for k in 0..hd {
                    let v = (dense_q[r * hd + k] as f64 + dense_b[k] as f64).max(0.0);
                    acc += v * out_w[j * hd + k] as f64;
                }
                ref_logits[r * n_spk + j] = acc as f32;
                psum[j] += 1.0 / (1.0 + (-acc).exp());
            }
        }
        for j in 0..n_spk {
            ref_probs[t * n_spk + j] = (psum[j] / 8.0) as f32;
        }
    }

    let d_dense = DeviceBuffer::alloc(&ctx, dense_f16.len() * 2)?;
    d_dense.write(0, bytemuck::cast_slice(&dense_f16))?;
    let d_db = DeviceBuffer::alloc(&ctx, dense_b.len() * 4)?;
    d_db.write(0, bytemuck::cast_slice(&dense_b))?;
    let d_ow = DeviceBuffer::alloc(&ctx, out_w.len() * 4)?;
    d_ow.write(0, bytemuck::cast_slice(&out_w))?;
    let d_ob = DeviceBuffer::alloc(&ctx, out_b.len() * 4)?;
    d_ob.write(0, bytemuck::cast_slice(&out_b))?;
    let d_lg = DeviceBuffer::alloc(&ctx, ref_logits.len() * 4)?;
    let d_pr = DeviceBuffer::alloc(&ctx, ref_probs.len() * 4)?;

    let mut args = AsrOpArgs {
        b0: d_dense.ptr(),
        b1: d_db.ptr(),
        b2: d_ow.ptr(),
        b3: d_ob.ptr(),
        b4: d_lg.ptr(),
        b5: d_pr.ptr(),
        a0: l as u32,
        a1: hd as u32,
        ..Default::default()
    };
    unsafe {
        kernels.launch("diar_head_out_f32", &LaunchConfig::new([l as u32, 1, 1], [256, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;

    let mut got_lg = vec![0.0f32; ref_logits.len()];
    let mut got_pr = vec![0.0f32; ref_probs.len()];
    d_lg.read(0, bytemuck::cast_slice_mut(&mut got_lg))?;
    d_pr.read(0, bytemuck::cast_slice_mut(&mut got_pr))?;
    let err_lg = got_lg.iter().zip(&ref_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_pr = got_pr.iter().zip(&ref_probs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_lg < 2e-3, "diar_head_out_f32 logits max_abs={err_lg}");
    assert!(err_pr < 2e-3, "diar_head_out_f32 probs max_abs={err_pr}");
    Ok(())
}

#[test]
fn asr_whisp_enc_attn_d64_key_mask_matches_cpu() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else { return Ok(()); };
    let (h_heads, dh) = (8usize, 64usize);
    let scale = 1.0 / (dh as f32).sqrt();

    // Test both intra-tile masking (T=67, a3=66 -> K_len%32=2) and exact BK=32 tile truncation (T=65, a3=64).
    for (t_len, masked_k) in [(67usize, 66usize), (65usize, 64usize)] {
        let q_f32 = gen_f32(h_heads * t_len * dh, 5 + t_len, 0.8);
        let mut k_f32 = gen_f32(h_heads * t_len * dh, 13 + t_len, 0.8);
        let mut v_f32 = gen_f32(h_heads * t_len * dh, 23 + t_len, 0.8);
        // Poison the final key/value frame so any leakage past `a3` is unmistakable.
        for h in 0..h_heads {
            for d in 0..dh {
                k_f32[(h * t_len + masked_k) * dh + d] = 50.0;
                v_f32[(h * t_len + masked_k) * dh + d] = -50.0;
            }
        }
        let to_f16 = |src: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let bits: Vec<u16> = src.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            let q: Vec<f32> = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            (bits, q)
        };
        let (q_bits, q_q) = to_f16(&q_f32);
        let (k_bits, k_q) = to_f16(&k_f32);
        let (v_bits, v_q) = to_f16(&v_f32);

        let dq = DeviceBuffer::alloc(&ctx, q_bits.len() * 2)?;
        dq.write(0, bytemuck::cast_slice(&q_bits))?;
        let dk = DeviceBuffer::alloc(&ctx, k_bits.len() * 2)?;
        dk.write(0, bytemuck::cast_slice(&k_bits))?;
        let dv = DeviceBuffer::alloc(&ctx, v_bits.len() * 2)?;
        dv.write(0, bytemuck::cast_slice(&v_bits))?;
        let dout = DeviceBuffer::alloc(&ctx, t_len * h_heads * dh * 2)?;

        let cpu_attn = |k_limit: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; t_len * h_heads * dh];
            for h in 0..h_heads {
                for qi in 0..t_len {
                    let mut scores = vec![0.0f64; k_limit];
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..k_limit {
                        let mut dot = 0.0f64;
                        for d in 0..dh {
                            dot += q_q[(h * t_len + qi) * dh + d] as f64 * k_q[(h * t_len + ki) * dh + d] as f64;
                        }
                        let s = dot * scale as f64;
                        scores[ki] = s;
                        mx = mx.max(s);
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for d in 0..dh {
                        let mut acc = 0.0f64;
                        for ki in 0..k_limit {
                            acc += (scores[ki] / sum) * v_q[(h * t_len + ki) * dh + d] as f64;
                        }
                        out[qi * (h_heads * dh) + h * dh + d] = acc as f32;
                    }
                }
            }
            out
        };

        // 1. Masked runs (a3 = masked_k) must ignore the poisoned key/value row (< 3e-3 abs err vs CPU over 0..masked_k).
        let run_attn = |k_buf: &DeviceBuffer, v_buf: &DeviceBuffer, a3: u32| -> Result<Vec<u16>> {
            let mut args = AsrOpArgs {
                b0: dq.ptr(),
                b1: k_buf.ptr(),
                b2: v_buf.ptr(),
                b3: dout.ptr(),
                a0: t_len as u32,
                a1: h_heads as u32,
                a3,
                f0: scale,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "asr_whisp_enc_attn_d64",
                    &LaunchConfig::new([t_len.div_ceil(64) as u32, h_heads as u32, 1], [128, 1, 1], &stream),
                    &mut args,
                )?;
            }
            stream.synchronize()?;
            let mut got_u16 = vec![0u16; t_len * h_heads * dh];
            dout.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
            Ok(got_u16)
        };

        let got_masked = run_attn(&dk, &dv, masked_k as u32)?;
        let got_masked_f32: Vec<f32> = got_masked.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let ref_masked = cpu_attn(masked_k);
        let max_abs = got_masked_f32.iter().zip(&ref_masked).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_abs < 3e-3, "asr_whisp_enc_attn_d64 T={t_len} a3={masked_k} max_abs={max_abs}");

        // 2. Unmasked a3=0 must be bit-identical to explicit a3=T (even with poisoned row present),
        //    and match CPU (< 3e-3) on normal-scale K/V.
        let got_zero_poison = run_attn(&dk, &dv, 0)?;
        let got_full_poison = run_attn(&dk, &dv, t_len as u32)?;
        assert_eq!(got_zero_poison, got_full_poison, "T={t_len}: a3=0 must equal a3=T");
        assert_ne!(got_zero_poison, got_masked, "T={t_len}: poisoned row must affect unmasked output");

        // Normal-scale unmasked parity check against CPU.
        let k_clean = gen_f32(h_heads * t_len * dh, 13 + t_len, 0.8);
        let v_clean = gen_f32(h_heads * t_len * dh, 23 + t_len, 0.8);
        let (kc_bits, kc_q) = to_f16(&k_clean);
        let (vc_bits, vc_q) = to_f16(&v_clean);
        dk.write(0, bytemuck::cast_slice(&kc_bits))?;
        dv.write(0, bytemuck::cast_slice(&vc_bits))?;
        let got_clean: Vec<f32> = run_attn(&dk, &dv, 0)?.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let mut ref_clean = vec![0.0f32; t_len * h_heads * dh];
        for h in 0..h_heads {
            for qi in 0..t_len {
                let mut scores = vec![0.0f64; t_len];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..t_len {
                    let mut dot = 0.0f64;
                    for d in 0..dh {
                        dot += q_q[(h * t_len + qi) * dh + d] as f64 * kc_q[(h * t_len + ki) * dh + d] as f64;
                    }
                    scores[ki] = dot * scale as f64;
                    mx = mx.max(scores[ki]);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0f64;
                    for ki in 0..t_len {
                        acc += (scores[ki] / sum) * vc_q[(h * t_len + ki) * dh + d] as f64;
                    }
                    ref_clean[qi * (h_heads * dh) + h * dh + d] = acc as f32;
                }
            }
        }
        let max_clean = got_clean.iter().zip(&ref_clean).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_clean < 3e-3, "asr_whisp_enc_attn_d64 T={t_len} a3=0 clean max_abs={max_clean}");
    }
    Ok(())
}

#[test]
fn teacher_forced_steps_match_reference() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some((model_dir, ref_root)) = env_dirs() else { return Ok(()); };
    let mut eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    let cfg = eng.config().clone();
    let window = cfg.chunk_len + cfg.right_ctx;
    let mut failures = Vec::new();
    for clip in ["memo10s", "lisp2m", "en2002b", "odd27_2s1"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir)?;
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav"))?;
        let info = eng.embed(&pcm)?;
        let n = pcm.len() / 160;
        let n_enc = (n + 1).div_ceil(8);
        assert_eq!((info.n_mel, info.n_mel_valid, info.n_enc), (n + 1, n, n_enc), "{clip}: embed frame counts");
        let last_is_pad = 8 * (n_enc - 1) >= n;

        let (mut worst, mut worst_step, mut worst_row) = (0f32, 0usize, 0usize);
        let (mut worst80, mut worst80_at) = (0f32, (0usize, 0usize));
        let n_steps = r.n_steps();
        for i in 0..n_steps {
            let p = format!("step{i:05}_");
            let (cache, _) = r.i32(&format!("{p}cache_src"))?;
            let (fifo, _) = r.i32(&format!("{p}fifo_src"))?;
            let cs = r.scalar(&format!("{p}chunk_start"))? as usize;
            let (ref_logits, lshape) = r.f32(&format!("{p}logits10"))?;
            let (ref_p80, _) = r.f32(&format!("{p}probs80"))?;
            let mut src: Vec<i32> = cache.iter().chain(&fifo).copied().collect();
            src.extend((cs..(cs + window).min(n_enc)).map(|k| k as i32));
            let l = src.len();
            assert_eq!(l * 8, lshape[0], "{clip} step {i}: step length vs reference logits rows");
            let n_valid = if last_is_pad && *src.last().unwrap() as usize == n_enc - 1 { l - 1 } else { l };

            let out = eng.run_step(&src, n_valid)?;
            assert_eq!((out.logits10.len(), out.probs80.len()), (8 * l, l), "{clip} step {i}: output rows");
            for (row, got) in out.logits10.iter().enumerate() {
                for s in 0..8 {
                    let d = (sigmoid(got[s]) - sigmoid(ref_logits[row * 8 + s])).abs();
                    if !(d <= worst) {
                        (worst, worst_step, worst_row) = (if d.is_nan() { f32::INFINITY } else { d }, i, row);
                    }
                }
            }
            for (t, got) in out.probs80.iter().enumerate().take(n_valid) {
                for s in 0..8 {
                    let d = (got[s] - ref_p80[t * 8 + s]).abs();
                    if !(d <= worst80) {
                        (worst80, worst80_at) = (if d.is_nan() { f32::INFINITY } else { d }, (i, t));
                    }
                }
            }
        }
        println!(
            "{clip}: {n_steps} steps, n_enc {n_enc}, worst |dp| {worst:.4} at step {worst_step} row {worst_row}; \
             probs80 {worst80:.4} at step {} frame {}",
            worst80_at.0, worst80_at.1
        );
        if !(worst <= BOUND) {
            failures.push(format!("{clip}: worst |dp| {worst} at step {worst_step} row {worst_row}"));
        }
        if !(worst80 <= BOUND) {
            failures.push(format!("{clip}: probs80 |dp| {worst80} at step {} frame {}", worst80_at.0, worst80_at.1));
        }
    }
    assert!(failures.is_empty(), "teacher-forced parity over {BOUND}: {failures:?}");
    Ok(())
}

#[test]
fn free_running_diarize_matches_reference() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some((model_dir, ref_root)) = env_dirs() else { return Ok(()); };
    let mut eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    for clip in ["memo10s", "silence5s", "odd27_21s", "odd27_2s1"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir)?;
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav"))?;
        let n = mel_frame_count(pcm.len());
        let want = ref_probs(&r, n);
        let got = eng.diarize(&pcm, &DiarOptions::default())?;
        assert_eq!(got.probs.len(), n, "{clip}: probability rows");
        let d = max_abs_diff(&want, &got.probs)?;
        assert!(d <= BOUND, "{clip}: free-running max |dp| {d} > {BOUND}");
    }
    for clip in ["lisp2m", "en2002b"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir)?;
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav"))?;
        let n = mel_frame_count(pcm.len());
        let want = ref_probs(&r, n);
        let got = eng.diarize(&pcm, &DiarOptions::default())?;
        assert_eq!(got.probs.len(), n, "{clip}: probability rows");
        assert_eq!(got.timing.n_steps, r.n_steps(), "{clip}: steps");
        let (agree, map) = frame_agreement(&want, &got.probs, 0.5)?;
        println!("{clip}: agreement {agree:.5} (map {map:?}), {:.0}x RT", got.timing.rtfx());
        assert!(agree >= 0.98, "{clip}: frame agreement {agree} < 0.98");
    }
    Ok(())
}

#[test]
fn empty_and_short_audio_return_empty_result() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some(model_dir) = env_model_dir() else { return Ok(()); };
    let mut eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    let opts = DiarOptions::default();
    for len in [0usize, 1, 159] {
        let res = eng.diarize(&vec![0.1f32; len], &opts)?;
        assert!(res.probs.is_empty() && res.segments.is_empty(), "{len} samples");
        assert_eq!((res.n_speakers, res.timing.n_steps), (0, 0), "{len} samples");
    }
    let res = eng.diarize(&vec![0.0f32; 80_000], &opts)?;
    assert_eq!(res.probs.len(), mel_frame_count(80_000));
    assert!(res.segments.is_empty() && res.n_speakers == 0);
    Ok(())
}

#[test]
fn run_step_without_embed_and_invalid_source_error() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some(model_dir) = env_model_dir() else { return Ok(()); };
    let mut eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    let err = eng.run_step(&[-1, -1], 2).err().expect("run_step before embed must fail");
    assert!(format!("{err:#}").contains("embed"), "{err:#}");
    let info = eng.embed(&vec![0.0f32; 16_000])?;
    assert_eq!((info.n_mel, info.n_enc, info.n_enc_valid), (101, 13, 13));
    assert_eq!(eng.run_step(&[-1, 0, 12], 3)?.logits10.len(), 24);
    assert!(eng.run_step(&[0, 13], 2).is_err());
    Ok(())
}

#[test]
fn reembed_longer_file_clears_graphs() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some(model_dir) = env_model_dir() else { return Ok(()); };
    let mut eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    let opts = DiarOptions::default();
    let short_pcm: Vec<f32> = (0..80_000).map(|i| 0.2 * (i as f32 * 0.05).sin()).collect();
    let r1 = eng.diarize(&short_pcm, &opts)?;
    assert_eq!(r1.probs.len(), mel_frame_count(short_pcm.len()));
    // 60 s exceeds one chunk_len (340 frames = 27.2 s), forcing embeds buffer reallocation & graph invalidation.
    let long_pcm: Vec<f32> = (0..960_000).map(|i| 0.2 * (i as f32 * 0.03).sin()).collect();
    let r2 = eng.diarize(&long_pcm, &opts)?;
    assert_eq!(r2.probs.len(), mel_frame_count(long_pcm.len()));
    assert!(r2.probs.iter().flatten().all(|p| p.is_finite()));
    Ok(())
}

/// GPU log-mel (`diar_mel_f16`) must match `MelFrontend::extract_raw_frames` in F16.
#[test]
fn gpu_mel_matches_cpu_frontend() -> Result<()> {
    let Some((dev, _, _, _)) = maybe_gpu() else { return Ok(()); };
    let Some(model_dir) = env_model_dir() else { return Ok(()); };
    let eng = Nemotron3DiarCuda::load(&model_dir, Some(dev.ordinal()))?;
    let mel = model::cohere_audio::MelFrontend::new(None, None);
    // 1.5 s deterministic pseudo-speech with silence at the start (exercises centre padding).
    let pcm: Vec<f32> = (0usize..1_600_000usize)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let env = if i < 1_600 || i > 1_590_000 { 0.0 } else { 0.5 };
            env * ((t * 440.0 * 2.0 * std::f32::consts::PI).sin() * 0.6
                + (t * 1_237.0 * 2.0 * std::f32::consts::PI).sin() * 0.3
                + ((i.wrapping_mul(2_654_435_761) >> 16) as i16 as f32 / 32_768.0) * 0.2)
        })
        .collect();
    let cases = [(0usize, 150usize), (0, 34), (340, 200), (1_207, 293), (2_400, 100), (0, 2_720), (2_720, 2_720), (5_440, 2_720), (8_160, 1_000), (9_900, 300)];
    for (f0, rows) in cases {
        let mut cpu_f32 = mel.extract_raw_frames(&pcm, f0, rows);
        cpu_f32.resize(rows * 128, 0.0); // engine pads missing tail rows with zeros
        assert_eq!(cpu_f32.len(), rows * 128, "case f0={f0} rows={rows}");
        let cpu_bits: Vec<u16> = cpu_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let gpu_bits = eng.mel_chunk_f16_gpu(&pcm, f0, rows)?;
        assert_eq!(gpu_bits.len(), cpu_bits.len());
        let mut worst = 0.0f32;
        let mut worst_at = 0usize;
        let mut ndiff = 0usize;
        for (i, (c, g)) in cpu_bits.iter().zip(&gpu_bits).enumerate() {
            let d = (f16::from_bits(*c).to_f32() - f16::from_bits(*g).to_f32()).abs();
            if d > worst {
                worst = d;
                worst_at = i;
            }
            if cpu_bits[i] != gpu_bits[i] { ndiff += 1; }
        }
        println!("mel f0={f0} rows={rows}: max |diff| {worst:.6} at {worst_at} ndiff={ndiff}/{}", cpu_bits.len());
        assert!(worst < 2e-2, "GPU mel vs CPU f0={f0} rows={rows}: max abs diff {worst} at {worst_at}");
    }
    Ok(())
}
