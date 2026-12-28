//! GPU tests for the Nemotron 3.5 Transcribe PEE Vulkan ops (`kernels::nemotron_pee`) and the
//! sub-pixel upsampler pipeline (`WHISP_OP_IM2COL_F16` + F16 GEMM + bias/ReLU), against plain-Rust
//! reference implementations of the CUDA formulas.
#![cfg(feature = "vulkan")]

use half::f16;
use kernels::nemotron3_diar::{
    diar_push, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE,
};
use kernels::nemotron_pee::*;
use kernels::qwen4::PcQ4Mm;
use kernels::whisper::{pipe_whisp_op, whisp_push, WHISP_OP_IM2COL_F16};
use model::nemotron_transcribe_gpu::reorder_conv1d_k3_f16;
use vk::{Buf, Gpu, Item};

#[cfg(target_os = "macos")]
fn pee_gpu_ok(_g: &Gpu) -> bool {
    true
}

#[cfg(not(target_os = "macos"))]
fn pee_gpu_ok(g: &Gpu) -> bool {
    model::nemotron_transcribe_gpu::pee_device_ok(g.supports_asr(), g.coopmat.f16_m)
}

fn try_gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) if pee_gpu_ok(&g) => Some(g),
        Ok(_) => {
            eprintln!("skipping PEE op test: requires Apple Silicon Metal, Intel Arc XMX or AMD RDNA 3/3.5 Wave32 WMMA");
            None
        }
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new() failed: {e}");
            }
            eprintln!("skipping PEE op test: {e}");
            None
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

fn buf_bytes(gpu: &Gpu, bytes: &[u8]) -> Buf {
    let b = gpu.alloc(bytes.len().max(16) as u64).unwrap();
    if !bytes.is_empty() {
        gpu.write_buf(&b, bytes).unwrap();
    }
    b
}
fn buf_f32(gpu: &Gpu, v: &[f32]) -> Buf {
    buf_bytes(gpu, bytemuck::cast_slice(v))
}
fn buf_f16(gpu: &Gpu, v: &[f32]) -> (Buf, Vec<f32>) {
    let bits: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let rounded = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    (buf_bytes(gpu, bytemuck::cast_slice(&bits)), rounded)
}
fn buf_zero(gpu: &Gpu, bytes: usize) -> Buf {
    buf_bytes(gpu, &vec![0u8; bytes])
}
fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut out)).unwrap();
    out
}
fn read_f16(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut bits)).unwrap();
    bits.iter().map(|&x| f16::from_bits(x).to_f32()).collect()
}
fn run(gpu: &Gpu, pipe: &vk::Pipe, push: &[u8], g: (u32, u32, u32)) {
    let cmd = gpu.record_items(&[Item::Dispatch3(pipe, push, g.0, g.1, g.2, false)]).unwrap();
    gpu.submit_recorded(&cmd).unwrap();
}
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb).max(1e-12)
}

/// QKV split + per-head Q/K LayerNorm + partial NeoX RoPE (Dh=128, rot=64).
#[test]
fn pee_qkv_norm_rope_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const T: usize = 37;
    const H: usize = 10;
    const DH: usize = 128;
    const D: usize = H * DH;
    const ROT: usize = 64;
    let mut rng = Rng(11);
    let (b_qkv, qkv) = buf_f16(&gpu, &rng.vec(T * 3 * D, -2.0, 2.0));
    let qk_ln: Vec<f32> = rng.vec(4 * DH, 0.5, 1.5);
    let b_ln = buf_f32(&gpu, &qk_ln);
    let rope = kernels::nemotron3_diar::rope_table(T, ROT, 10_000.0);
    let b_rope = buf_f32(&gpu, &rope);
    let n = H * T * DH;
    let (bq, bk, bv) = (buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2));
    let dm = buf_zero(&gpu, 16);
    let pipe = pipe_pee_op(&gpu, PEE_OP_QKV_NORM_ROPE, 128, &b_qkv, &b_ln, &bq, &bk, &bv, &b_rope, &dm).unwrap();
    run(&gpu, &pipe, &pee_push(T as u32, H as u32, DH as u32, ROT as u32, 1, 0, 1e-5, 0.0), (T as u32, H as u32, 1));
    let (gq, gk, gv) = (read_f16(&gpu, &bq, n), read_f16(&gpu, &bk, n), read_f16(&gpu, &bv, n));

    let ln = |v: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / DH as f64;
        let var = v.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / DH as f64;
        let inv = 1.0 / (var + 1e-5f64).sqrt();
        (0..DH).map(|i| (((v[i] as f64 - mean) * inv) as f32) * w[i] + b[i]).collect()
    };
    let (mut wq, mut wk, mut wv) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    for t in 0..T {
        for h in 0..H {
            let base = t * 3 * D + h * DH;
            let q: Vec<f32> = qkv[base..base + DH].to_vec();
            let k: Vec<f32> = qkv[base + D..base + D + DH].to_vec();
            let qn = ln(&q, &qk_ln[0..DH], &qk_ln[DH..2 * DH]);
            let kn = ln(&k, &qk_ln[2 * DH..3 * DH], &qk_ln[3 * DH..4 * DH]);
            let half = ROT / 2;
            let mut qo = qn.clone();
            let mut ko = kn.clone();
            for i in 0..ROT {
                let j = if i < half { i } else { i - half };
                let cs = rope[(t * half + j) * 2];
                let sn = rope[(t * half + j) * 2 + 1];
                if i < half {
                    qo[i] = qn[i] * cs - qn[i + half] * sn;
                    ko[i] = kn[i] * cs - kn[i + half] * sn;
                } else {
                    qo[i] = qn[j] * sn + qn[i] * cs;
                    ko[i] = kn[j] * sn + kn[i] * cs;
                }
            }
            let dst = (h * T + t) * DH;
            wq[dst..dst + DH].copy_from_slice(&qo);
            wk[dst..dst + DH].copy_from_slice(&ko);
            wv[dst..dst + DH].copy_from_slice(&qkv[base + 2 * D..base + 2 * D + DH]);
        }
    }
    let (eq, ek, ev) = (max_abs(&gq, &wq), max_abs(&gk, &wk), max_abs(&gv, &wv));
    println!("pee_qkv_norm_rope max abs err q {eq:.3e} k {ek:.3e} v {ev:.3e}");
    assert!(eq <= 2e-2 && ek <= 2e-2, "qkv norm+rope err q {eq} k {ek}");
    assert_eq!(ev, 0.0, "V must be copied exactly");
}

/// Bidirectional Wave32 FlashAttention, Dh=128, T=130 (non-tile tail).
#[test]
fn pee_attn_d128_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let (h_heads, t_len, dh) = (10usize, 130usize, 128usize);
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut rng = Rng(21);
    let (bq, q) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let (bk, k) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let (bv, v) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let bout = buf_zero(&gpu, t_len * h_heads * dh * 2);
    let pipe = pipe_pee_attn(&gpu, &bq, &bk, &bv, &bout).unwrap();
    run(&gpu, &pipe, &whisp_push(t_len as u32, h_heads as u32, 0, 0, 0, 0, scale, 0.0), (t_len.div_ceil(32) as u32, h_heads as u32, 1));
    let got = read_f16(&gpu, &bout, t_len * h_heads * dh);
    let mut want = vec![0f32; t_len * h_heads * dh];
    for h in 0..h_heads {
        for qt in 0..t_len {
            let mut scores = vec![0f32; t_len];
            let mut mx = f32::NEG_INFINITY;
            for kt in 0..t_len {
                let mut s = 0f32;
                for d in 0..dh {
                    s += q[(h * t_len + qt) * dh + d] * k[(h * t_len + kt) * dh + d];
                }
                s *= scale;
                scores[kt] = s;
                mx = mx.max(s);
            }
            let mut sum = 0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for d in 0..dh {
                let mut acc = 0f32;
                for kt in 0..t_len {
                    acc += (scores[kt] / sum) * v[(h * t_len + kt) * dh + d];
                }
                want[qt * (h_heads * dh) + h * dh + d] = acc;
            }
        }
    }
    let err = max_abs(&got, &want);
    let cos = cosine(&got, &want);
    println!("pee_attn_d128 err {err:.3e} cos {cos:.6}");
    assert!(cos > 0.9999 && err < 4e-3, "pee_attn_d128 err={err} cos={cos}");
}

/// Edge cases for `pee_attn_d128`: short sequences (`L = 1`, `L = 7`), explicit key count `a3 < L`,
/// and custom output stride `a2 < 128`.
#[test]
fn pee_attn_d128_edge_cases_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const DH: usize = 128;
    let scale = 1.0f32 / (DH as f32).sqrt();
    let mut rng = Rng(23);
    for (h_heads, t_len, keys_arg, d_arg) in [(2usize, 1usize, 0usize, 0usize), (2, 7, 5, 0), (2, 17, 0, 0), (2, 35, 29, 96)] {
        let keys = if keys_arg == 0 { t_len } else { keys_arg };
        let d_out = if d_arg == 0 { DH } else { d_arg };
        let (bq, q) = buf_f16(&gpu, &rng.vec(h_heads * t_len * DH, -0.5, 0.5));
        let (bk, k) = buf_f16(&gpu, &rng.vec(h_heads * t_len * DH, -0.5, 0.5));
        let (bv, v) = buf_f16(&gpu, &rng.vec(h_heads * t_len * DH, -0.5, 0.5));
        let bout = buf_zero(&gpu, t_len * h_heads * d_out * 2);
        let pipe = pipe_pee_attn(&gpu, &bq, &bk, &bv, &bout).unwrap();
        run(
            &gpu,
            &pipe,
            &whisp_push(t_len as u32, h_heads as u32, d_arg as u32, keys_arg as u32, 0, 0, scale, 0.0),
            (t_len.div_ceil(PEE_ATTN_ROWS as usize) as u32, h_heads as u32, 1),
        );
        let got = read_f16(&gpu, &bout, t_len * h_heads * d_out);
        assert!(got.iter().all(|x| x.is_finite()), "NaN/inf for L={t_len} keys={keys} d={d_out}");
        let mut want = vec![0f32; t_len * h_heads * d_out];
        for h in 0..h_heads {
            for qt in 0..t_len {
                let mut scores = vec![0f32; keys];
                let mut mx = f32::NEG_INFINITY;
                for kt in 0..keys {
                    let mut s = 0f32;
                    for d in 0..DH {
                        s += q[(h * t_len + qt) * DH + d] * k[(h * t_len + kt) * DH + d];
                    }
                    s *= scale;
                    scores[kt] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..d_out {
                    let mut acc = 0f32;
                    for kt in 0..keys {
                        acc += (scores[kt] / sum) * v[(h * t_len + kt) * DH + d];
                    }
                    want[(qt * h_heads + h) * d_out + d] = acc;
                }
            }
        }
        let err = max_abs(&got, &want);
        let cos = cosine(&got, &want);
        println!("pee_attn_d128 edge (L={t_len}, keys={keys}, d={d_out}) err {err:.3e} cos {cos:.6}");
        assert!(cos > 0.9999 && err < 4e-3, "L={t_len} keys={keys} d={d_out}: err={err} cos={cos}");
    }
}

/// Bidirectional PEE attention with the oracle's F16 storage points: unnormalized softmax weights
/// rounded to F16 before P@V, normalized by the F32 weight sum, output rounded to F16.
#[test]
fn pee_attn_d128_f16_weights_match_emulation() {
    let Some(gpu) = try_gpu() else { return };
    let (h_heads, t_len, dh) = (10usize, 130usize, 128usize);
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut rng = Rng(29);
    let (bq, q) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let (bk, k) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let (bv, v) = buf_f16(&gpu, &rng.vec(h_heads * t_len * dh, -0.5, 0.5));
    let bout = buf_zero(&gpu, t_len * h_heads * dh * 2);
    let pipe = pipe_pee_attn(&gpu, &bq, &bk, &bv, &bout).unwrap();
    run(&gpu, &pipe, &whisp_push(t_len as u32, h_heads as u32, 0, 0, 0, 0, scale, 0.0), (t_len.div_ceil(32) as u32, h_heads as u32, 1));
    let got = read_f16(&gpu, &bout, t_len * h_heads * dh);
    let mut want = vec![0f32; t_len * h_heads * dh];
    for h in 0..h_heads {
        for qt in 0..t_len {
            let mut scores = vec![0f32; t_len];
            let mut mx = f32::NEG_INFINITY;
            for kt in 0..t_len {
                let mut s = 0f32;
                for d in 0..dh {
                    s += q[(h * t_len + qt) * dh + d] * k[(h * t_len + kt) * dh + d];
                }
                s *= scale;
                scores[kt] = s;
                mx = mx.max(s);
            }
            let mut sum_f32 = 0f32;
            let mut w16 = vec![0f32; t_len];
            for kt in 0..t_len {
                let w = (scores[kt] - mx).exp();
                sum_f32 += w;
                w16[kt] = f16::from_f32(w).to_f32();
            }
            for d in 0..dh {
                let mut acc = 0f32;
                for kt in 0..t_len {
                    acc += w16[kt] * v[(h * t_len + kt) * dh + d];
                }
                want[qt * (h_heads * dh) + h * dh + d] = f16::from_f32(acc / sum_f32).to_f32();
            }
        }
    }
    let err = max_abs(&got, &want);
    let cos = cosine(&got, &want);
    println!("pee_attn_d128 f16-weight emulation err {err:.3e} cos {cos:.6}");
    assert!(cos > 0.9999 && err < 4e-3, "err={err} cos={cos}");
}

/// Generic threadwise F16 GEMM (`pipe_pee_mm_generic`, the `LUNATIC_PEE_MM=generic` fallback)
/// matches an F32 CPU matmul rounded to F16, including token and row tails.
#[test]
fn pee_mm_generic_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(67);
    // The generic shader hard-codes its 64x64 non-swapped tile; the grid must use the same layout.
    let lay = PEE_MM_GENERIC_LAY;
    let dm = buf_zero(&gpu, 16);
    for (m, n, k) in [(1280usize, 64usize, 5120usize), (192, 17, 1280), (64, 1, 512)] {
        let (bw, w) = buf_f16(&gpu, &rng.vec(m * k, -0.5, 0.5));
        let (bx, x) = buf_f16(&gpu, &rng.vec(n * k, -1.5, 1.5));
        let by = buf_zero(&gpu, n * m * 2);
        let pipe = pipe_pee_mm_generic(&gpu, lay, &bw, &bx, &by, &dm).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        run(&gpu, &pipe, bytemuck::bytes_of(&pc), pee_mm_grid(lay, m as u32, n as u32));
        let got = read_f16(&gpu, &by, n * m);
        let mut want = vec![0f32; n * m];
        for t in 0..n {
            for r in 0..m {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += x[t * k + kk] * w[r * k + kk];
                }
                want[t * m + r] = f16::from_f32(acc).to_f32();
            }
        }
        let err = max_abs(&got, &want);
        let cos = cosine(&got, &want);
        println!("pee_mm_generic ({m}x{n}x{k}) max abs err {err:.3e} cos {cos:.6}");
        assert!(cos > 0.99999 && err <= 1e-2, "pee_mm_generic ({m}x{n}x{k}) err={err} cos={cos}");
    }
}

/// Speaker fusion: 8-frame sigmoid pool + threshold + LN(8) + LN(D) + diar kernel injection.
#[test]
fn pee_fuse_inplace_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const T_ENC: usize = 5;
    const T_MEL: usize = 37;
    const D: usize = 1280;
    const N_SPK: usize = 8;
    let mut rng = Rng(31);
    let (b_spk, spk) = buf_f16(&gpu, &rng.vec(T_ENC * 8 * N_SPK, -2.0, 2.0));
    let p24 = rng.vec(24, -0.5, 0.5);
    let b_p24 = buf_f32(&gpu, &p24);
    let dk = rng.vec(N_SPK * D, -0.1, 0.1);
    let b_dk = buf_f32(&gpu, &dk);
    let aw = rng.vec(D, 0.5, 1.5);
    let ab = rng.vec(D, -0.5, 0.5);
    let (b_aw, b_ab) = (buf_f32(&gpu, &aw), buf_f32(&gpu, &ab));
    let (b_asr, asr) = buf_f16(&gpu, &rng.vec(T_ENC * D, -2.0, 2.0));
    let dm = buf_zero(&gpu, 16);
    let thr = 0.5f32;
    let eps = 1e-5f32;
    let pipe = pipe_pee_op(&gpu, PEE_OP_FUSE_INPLACE_F16, 256, &b_spk, &b_p24, &b_dk, &b_aw, &b_ab, &b_asr, &dm).unwrap();
    run(&gpu, &pipe, &pee_push(T_MEL as u32, D as u32, N_SPK as u32, 0, 0, 0, thr, eps), (T_ENC as u32, 1, 1));
    let got = read_f16(&gpu, &b_asr, T_ENC * D);

    let mut want = vec![0f32; T_ENC * D];
    for t in 0..T_ENC {
        let mut ln8 = [0f32; 8];
        for sp in 0..8 {
            let mut num = 0f32;
            let mut den = 0f32;
            for k in 0..8 {
                let mf = t * 8 + k;
                if mf < T_MEL {
                    let logit = spk[mf * N_SPK + sp] + p24[sp];
                    num += 1.0 / (1.0 + (-logit).exp());
                    den += 1.0;
                }
            }
            let p80 = if den > 0.0 { num / den } else { 0.0 };
            ln8[sp] = if p80 > thr { 1.0 } else { 0.0 };
        }
        let mean = ln8.iter().sum::<f32>() / 8.0;
        let var = ln8.iter().map(|v| v * v).sum::<f32>() / 8.0 - mean * mean;
        let inv = 1.0 / (var.max(0.0) + eps).sqrt();
        for j in 0..8 {
            ln8[j] = (ln8[j] - mean) * inv * p24[8 + j] + p24[16 + j];
        }
        let row = &asr[t * D..(t + 1) * D];
        let mean = row.iter().sum::<f32>() / D as f32;
        let var = row.iter().map(|v| v * v).sum::<f32>() / D as f32 - mean * mean;
        let inv = 1.0 / (var.max(0.0) + eps).sqrt();
        for i in 0..D {
            let v = (row[i] - mean) * inv * aw[i] + ab[i];
            let mut inf = 0f32;
            for sp in 0..8 {
                inf += ln8[sp] * dk[sp * D + i];
            }
            want[t * D + i] = v + inf;
        }
    }
    let err = max_abs(&got, &want);
    println!("pee_fuse max abs err {err:.3e}");
    assert!(err <= 3e-3, "pee_fuse err {err}");
}

#[test]
fn pee_f16_bias_to_f32_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const T: usize = 3;
    const D: usize = 777;
    let mut rng = Rng(41);
    let (b_in, input) = buf_f16(&gpu, &rng.vec(T * D, -3.0, 3.0));
    let bias = rng.vec(D, -1.0, 1.0);
    let b_bias = buf_f32(&gpu, &bias);
    let b_out = buf_zero(&gpu, T * D * 4);
    let dm = buf_zero(&gpu, 16);
    let pipe = pipe_pee_op(&gpu, PEE_OP_F16_BIAS_TO_F32, 256, &b_in, &b_bias, &b_out, &dm, &dm, &dm, &dm).unwrap();
    run(&gpu, &pipe, &pee_push(D as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (D.div_ceil(256) as u32, T as u32, 1));
    let got = read_f32(&gpu, &b_out, T * D);
    let want: Vec<f32> = (0..T * D).map(|i| input[i] + bias[i % D]).collect();
    assert_eq!(got, want, "f16+bias -> f32 must be exact");
}

/// Sub-pixel upsampler pipeline: reorder_conv1d_k3_f16 + WHISP_OP_IM2COL_F16 + F16 GEMM + bias/ReLU.
#[test]
fn diar_upsample_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const T: usize = 5;
    const C_IN: usize = 32;
    const C_OUT: usize = 16;
    let mut rng = Rng(51);
    // GGUF layout [c_out][c_in][k=3] F16, k fastest.
    let raw_f: Vec<f32> = rng.vec(C_OUT * C_IN * 3, -0.5, 0.5);
    let (raw_buf, raw) = buf_f16(&gpu, &raw_f);
    let mut raw_bytes = vec![0u8; C_OUT * C_IN * 3 * 2];
    for (i, v) in raw.iter().enumerate() {
        raw_bytes[i * 2..i * 2 + 2].copy_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
    }
    let reordered = reorder_conv1d_k3_f16(&raw_bytes, C_OUT, C_IN).unwrap();
    let w = buf_bytes(&gpu, &reordered);
    let (b_x, x) = buf_f16(&gpu, &rng.vec(T * C_IN, -2.0, 2.0));
    let xbias = rng.vec(C_IN, -0.5, 0.5);
    let b_xbias = buf_f32(&gpu, &xbias);
    let bias = rng.vec(C_OUT, -0.5, 0.5);
    let b_bias = buf_f32(&gpu, &bias);
    let b_im2col = buf_zero(&gpu, T * 3 * C_IN * 2);
    let b_out = buf_zero(&gpu, T * C_OUT * 2);
    let dm = buf_zero(&gpu, 16);
    let xbias_pipe = kernels::nemotron3_diar::pipe_diar_op(
        &gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &b_x, &b_xbias, &dm, &dm, &dm, &dm, &dm,
    )
    .unwrap();
    run(&gpu, &xbias_pipe, &diar_push(C_IN as u32, T as u32, 0, 0, 0, 0, 0.0, 0.0), (1, T as u32, 1));
    let im2col = pipe_whisp_op(&gpu, WHISP_OP_IM2COL_F16, 256, &b_x, &b_im2col, &dm, &dm, &dm, &dm, &dm).unwrap();
    run(&gpu, &im2col, &whisp_push(T as u32, C_IN as u32, 1, 1, 0, 0, 0.0, 0.0), (1, T as u32, 1));
    let lay = pee_mm_layout(&gpu);
    let gemm = pipe_pee_mm(&gpu, lay, &w, &b_im2col, &b_out, &dm).unwrap();
    let pc = PcQ4Mm { m: C_OUT as u32, n: T as u32, k: (3 * C_IN) as u32, split_k: 1, hc: 1 };
    run(&gpu, &gemm, bytemuck::bytes_of(&pc), pee_mm_grid(lay, C_OUT as u32, T as u32));
    let act = kernels::nemotron3_diar::pipe_diar_op(
        &gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &b_out, &b_bias, &dm, &dm, &dm, &dm, &dm,
    )
    .unwrap();
    run(&gpu, &act, &diar_push(C_OUT as u32, T as u32, 1, 0, 0, 0, 0.0, 0.0), (((C_OUT as u32) / 4).div_ceil(DIAR_WG_ELEMENTWISE), T as u32, 1));
    let got = read_f16(&gpu, &b_out, T * C_OUT);

    // CPU reference: x + xbias → Conv1d(k=3, pad=1) → +bias → ReLU.
    let mut xs = vec![0f32; T * C_IN];
    for t in 0..T {
        for c in 0..C_IN {
            xs[t * C_IN + c] = x[t * C_IN + c] + xbias[c];
        }
    }
    let mut want = vec![0f32; T * C_OUT];
    for t in 0..T {
        for o in 0..C_OUT {
            let mut acc = bias[o];
            for c in 0..C_IN {
                for k in 0..3 {
                    let tt = t as isize + k as isize - 1;
                    if tt >= 0 && (tt as usize) < T {
                        acc += raw[(o * C_IN + c) * 3 + k] * xs[tt as usize * C_IN + c];
                    }
                }
            }
            want[t * C_OUT + o] = acc.max(0.0);
        }
    }
    let err = max_abs(&got, &want);
    println!("diar_upsample max abs err {err:.3e}");
    assert!(err <= 2e-2, "diar_upsample err {err}");
    let _ = raw_buf;
}

/// F16 GEMM with RNE F16 output (`pipe_pee_mm`) matches an F32 CPU matmul rounded to F16,
/// including small-M (`M = 8`, matching `diar.head.single_hidden_to_spks`).
#[test]
fn pee_mm_rne_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(61);
    let lay = pee_mm_layout(&gpu);
    let dm = buf_zero(&gpu, 16);
    for (m, n, k) in [(64usize, 20usize, 96usize), (8, 25, 192), (192, 17, 1280), (64, 1, 512)] {
        let (bw, w) = buf_f16(&gpu, &rng.vec(m * k, -0.5, 0.5));
        let (bx, x) = buf_f16(&gpu, &rng.vec(n * k, -1.5, 1.5));
        let by = buf_zero(&gpu, n * m * 2);
        let pipe = pipe_pee_mm(&gpu, lay, &bw, &bx, &by, &dm).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        run(&gpu, &pipe, bytemuck::bytes_of(&pc), pee_mm_grid(lay, m as u32, n as u32));
        let got = read_f16(&gpu, &by, n * m);
        let mut want = vec![0f32; n * m];
        for t in 0..n {
            for r in 0..m {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += x[t * k + kk] * w[r * k + kk];
                }
                want[t * m + r] = f16::from_f32(acc).to_f32();
            }
        }
        let err = max_abs(&got, &want);
        let cos = cosine(&got, &want);
        println!("pee_mm_rne ({m}x{n}x{k}) max abs err {err:.3e} cos {cos:.6}");
        assert!(cos > 0.99999 && err <= 1e-2, "pee_mm_rne ({m}x{n}x{k}) err={err} cos={cos}");
    }
    // Verify `Q4_MM_F16` zero-writes empty `split_k` slices (`k_start >= k_end`, e.g. K=32, split_k=2).
    #[cfg(target_os = "macos")]
    {
        use kernels::qwen4::{pipe_q4_mm_acc, Q4_MM_F16};
        let (m, n, k, sk) = (64usize, 12usize, 32usize, 2u32);
        let (bw, _) = buf_f16(&gpu, &rng.vec(m * k, -0.5, 0.5));
        let (bx, _) = buf_f16(&gpu, &rng.vec(n * k, -0.5, 0.5));
        // Pre-fill output with non-zero sentinel; empty slice sk_id=1 must be overwritten with 0.
        let sentinel = vec![f16::from_f32(7.0).to_bits(); (sk as usize) * n * m];
        let by = buf_bytes(&gpu, bytemuck::cast_slice(&sentinel));
        let pipe = pipe_q4_mm_acc(&gpu, Q4_MM_F16, true, 1, 64, 64, false, &bw, &dm, &bx, &by, &dm, &dm).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: sk, hc: 1 };
        let cmd = gpu.record_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), 1, 1, sk, false)]).unwrap();
        gpu.submit_recorded(&cmd).unwrap();
        let got = read_f16(&gpu, &by, (sk as usize) * n * m);
        assert!(got[n * m..].iter().all(|&v| v == 0.0), "empty split_k slice must be zeroed");
    }
}
