//! CPU GEMV over real sidecar bytes (IQ4_XS first), bit-gated against the
//! GPU's own M=1 kernel, then measured for GB/s at 1..N threads.
//! This is the load-bearing number for a GPU+CPU row-split decode.
use gguf::Gguf;
use half::f16;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::path::Path;
use std::thread;

// per sub-block (32 weights, 16 qs bytes): dl = d*(ls-32); dot with acts
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn subblock_dot_i32(qs: &[u8], acts: &[i8]) -> i32 {
    // exact s8 x s16 dot, AVX2: vpshufb LUT for the nibbles (lo -> w[j],
    // hi -> w[j+16], matching the raw GGUF value order), widen, pmaddwd
    unsafe {
        let mask4 = _mm_set1_epi8(0xF);
        let klut = _mm_loadu_si128(K_LUT.as_ptr() as *const _);
        let q = _mm_loadu_si128(qs.as_ptr() as *const _);
        let wlo = _mm_shuffle_epi8(klut, _mm_and_si128(q, mask4));
        let whi = _mm_shuffle_epi8(klut, _mm_and_si128(_mm_srli_epi16(q, 4), mask4));
        let a0 = _mm_loadu_si128(acts.as_ptr() as *const _);
        let a1 = _mm_loadu_si128(acts.as_ptr().add(16) as *const _);
        let dlo = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(wlo),
            _mm256_cvtepi8_epi16(a0),
        );
        let dhi = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(whi),
            _mm256_cvtepi8_epi16(a1),
        );
        let v = _mm256_add_epi32(dlo, dhi);
        let d = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_cvtsi128_si32(d)
            .wrapping_add(_mm_extract_epi32(d, 1))
            .wrapping_add(_mm_extract_epi32(d, 2))
            .wrapping_add(_mm_extract_epi32(d, 3))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn subblock_dot_i32_neon(qs: &[u8], acts: &[i8]) -> i32 { unsafe {
    let mask4 = vdupq_n_u8(0x0F);
    let klut = vld1q_s8(K_LUT.as_ptr());
    let q = vld1q_u8(qs.as_ptr());
    let wlo = vqtbl1q_s8(klut, vandq_u8(q, mask4));
    let whi = vqtbl1q_s8(klut, vshrq_n_u8::<4>(q));
    let a0 = vld1q_s8(acts.as_ptr());
    let a1 = vld1q_s8(acts.as_ptr().add(16));
    let s0 = vdotq_s32(vdupq_n_s32(0), wlo, a0);
    let s1 = vdotq_s32(s0, whi, a1);
    vaddvq_s32(s1)
}}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn subblock_dot_i32(qs: &[u8], acts: &[i8]) -> i32 {
    unsafe { subblock_dot_i32_neon(qs, acts) }
}

const K_LUT: [i8; 16] = quant::ggml_tables::KVALUES_IQ4NL;

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon,dotprod"))]
unsafe fn main_body() -> anyhow::Result<()> {
    let model = Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let sc_path = model.with_extension("qsc");
    let sc: &'static sidecar::Sidecar = Box::leak(Box::new(sidecar::Sidecar::open(&sc_path)?));
    let name = std::env::args().nth(1).unwrap_or_else(|| "blk.0.attn_qkv.weight".into());
    let e = sc.tensor(&name).ok_or_else(|| anyhow::anyhow!("no {name}"))?;
    anyhow::ensure!(e.canonical == quant::Canonical::Iq4Xs, "IQ4_XS only for now, got {:?}", e.canonical);
    let g = Gguf::open(model)?;
    let _ = &g;
    let rows = e.rows as usize;
    let n_blocks = (e.n_blocks / e.rows) as usize; // blocks per row
    let codes = sc.codes(&e);
    let params: &'static [u8] = sc.params(&e);
    let bb = quant::Canonical::Iq4Xs.block_bytes() as usize; // 136
    let be = quant::Canonical::Iq4Xs.block_elems() as usize; // 256
    let k = n_blocks * be;
    println!("{name}: rows={rows} k={k} codes={} bytes/row={bb}", codes.len());

    // random activation row, quantized exactly like the GPU's plane
    let mut seed = 12345u32;
    let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); ((seed >> 8) as f32) / 16777216.0 * 4.0 - 2.0 };
    let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let (q8, sa): (&'static [i8], &'static [f32]) = {
        let (q, s) = quant::quantize_acts(&x);
        (Box::leak(q.into_boxed_slice()), Box::leak(s.into_boxed_slice()))
    };

    // ---- reference: the GPU's own M=1 kernel (exact same arithmetic) ----
    let gpu = vk::Gpu::new()?;
    let gref = kernels::gemv_m(&gpu, &sc, &name, &[x.clone()])?[0].clone();

    // ---- CPU kernel: parallel over row chunks ----
    let threads: usize = std::env::args().nth(2).and_then(|a| a.parse().ok()).unwrap_or(16);
    let iters: usize = std::env::args().nth(3).and_then(|a| a.parse().ok()).unwrap_or(3);
    let mut out = vec![0f32; rows];
    let chunk = rows.div_ceil(threads);
    let mut worst = 0f32;
    let mut t_best = 0f64;
    for it in 0..iters {
        let t0 = std::time::Instant::now();
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(rows));
                let scalar = std::env::var_os("CPU_GEMV_SCALAR").is_some();
                thread::spawn(move || {
                    let mut partial = vec![0f32; hi - lo];
                    for (ri, r) in (lo..hi).enumerate() {
                        // sidecar layout: codes = 128B of nibbles per block,
                        // params = 2 u32 per block (u0 = d|scales_h<<16, u1 = scales_l)
                        let crow = r * (n_blocks * 128);
                        let prow = r * (n_blocks * 8);
                        let mut acc_f = 0f32;
                        for b in 0..n_blocks {
                            let u0 = u32le(params, prow + b * 8);
                            let u1 = u32le(params, prow + b * 8 + 4);
                            let d = f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
                            let qs = &codes[crow + b * 128..crow + b * 128 + 128];
                            for ib in 0..8 {
                                let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF)
                                    | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
                                let dl = d * (ls as f32 - 32.0);
                                if scalar {
                                    let dot = subblock_scalar(&qs[ib * 16..ib * 16 + 16], &q8[b * be + ib * 32..b * be + ib * 32 + 32]);
                                    acc_f += dl * sa[b * 8 + ib] * dot as f32;
                                } else {
                                    let dot = subblock_dot_i32(&qs[ib * 16..ib * 16 + 16], &q8[b * be + ib * 32..b * be + ib * 32 + 32]);
                                    acc_f += dl * sa[b * 8 + ib] * dot as f32;
                                }
                            }
                        }
                        partial[ri] = acc_f;
                    }
                    partial
                })
            })
            .collect();
        let mut i = 0;
        for h in handles {
            for v in h.join().unwrap() { out[i] = v; i += 1; }
        }
        let dt = t0.elapsed().as_secs_f64();
        t_best = if it > 0 { t_best.min(dt) } else { dt };
        if it == 0 {
            for (a, b) in out.iter().zip(&gref) {
                worst = worst.max((a - b).abs() / (b.abs() + 1.0));
            }
            println!("first pass: worst rel |cpu-gpu| = {worst:.3e}");
            anyhow::ensure!(worst < 1e-5, "CPU kernel diverges from the GPU ({worst:.3e})");
        }
    }
    let gbps = codes.len() as f64 / t_best / 1e9;
    let ms = t_best * 1e3;
    println!("cpu_gemv {threads}t: {gbps:.1} GB/s of sidecar bytes, {ms:.1} ms/row-sweep");
    // single-thread rate for the record
    Ok(())
}

#[inline(always)]
fn half_f16(b: &[u8], off: usize) -> f32 {
    let h = u16::from_le_bytes([b[off], b[off + 1]]);
    f16::from_bits(h).to_f32()
}
#[inline(always)]
fn u32le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn main() -> anyhow::Result<()> {
    unsafe { main_body() }
}

#[inline(always)]
fn subblock_scalar(qs: &[u8], acts: &[i8]) -> i32 {
    let mut acc: i32 = 0;
    for j in 0..16 {
        let b = qs[j];
        acc += K_LUT[(b & 0xF) as usize] as i32 * acts[j] as i32
            + K_LUT[(b >> 4) as usize] as i32 * acts[j + 16] as i32;
    }
    acc
}
