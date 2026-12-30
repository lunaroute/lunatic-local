//! x86_64 SIMD kernels for TinyASR with runtime dispatch & explicit fallback ladder:
//! 1. AVX-512 VNNI (`avx512f,avx512bw,avx512dq,avx512vl,avx512vnni`) — 512-bit `vpdpbusd` + F32 FMA
//! 2. AVX-512 (`avx512f,avx512bw,avx512dq,avx512vl`) — 512-bit `vpmaddubsw`/`vpmaddwd` + F32 FMA
//! 3. AVX2 + AVX-VNNI (`avx2,fma,avxvnni`) — 256-bit `vpdpbusd` + F32 FMA
//! 4. AVX2 + FMA (`avx2,fma`) — 256-bit `vpmaddubsw`/`vpmaddwd` + F32 FMA
//! 5. Portable scalar fallback (exact bit-for-bit match across all tiers).
//!
//! Honors `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` and `LUNATIC_ASR_VNNI=auto|0|1`.

#![cfg(target_arch = "x86_64")]

use super::kernels::{Quant, NR};
use anyhow::{bail, ensure, Result};
use core::arch::x86_64::*;
use std::sync::OnceLock;

/// Output-column tile width for x86_64 `Quant` weight panels (1 ZMM = 16 i32/f32 = 2 YMM).
pub(crate) const NR_Q: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X86Simd {
    Scalar,
    Avx2,
    Avx2Vnni,
    Avx512,
    Avx512Vnni,
}

impl X86Simd {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx2Vnni => "avx2+vnni",
            Self::Avx512 => "avx512",
            Self::Avx512Vnni => "avx512+vnni",
        }
    }

    pub fn has_avx2() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }

    pub fn has_avx_vnni() -> bool {
        Self::has_avx2() && std::is_x86_feature_detected!("avxvnni")
    }

    pub fn has_avx512() -> bool {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
    }

    pub fn has_avx512_vnni() -> bool {
        Self::has_avx512() && std::is_x86_feature_detected!("avx512vnni")
    }

    pub fn resolve(simd_env: Option<&str>, vnni_env: Option<&str>) -> Result<Self> {
        let vnni_raw = vnni_env.unwrap_or("auto").trim().to_ascii_lowercase();
        let allow_vnni = match vnni_raw.as_str() {
            "" | "auto" | "1" | "decoder" | "avx2" => true,
            "0" | "off" | "false" => false,
            other => bail!(
                "invalid LUNATIC_ASR_VNNI value '{other}' (expected auto, 0, 1)"
            ),
        };
        let simd_raw = simd_env.unwrap_or("auto").trim().to_ascii_lowercase();
        match simd_raw.as_str() {
            "" | "auto" => {
                if Self::has_avx512() {
                    Ok(if allow_vnni && Self::has_avx512_vnni() {
                        Self::Avx512Vnni
                    } else {
                        Self::Avx512
                    })
                } else if Self::has_avx2() {
                    Ok(if allow_vnni && Self::has_avx_vnni() {
                        Self::Avx2Vnni
                    } else {
                        Self::Avx2
                    })
                } else {
                    Ok(Self::Scalar)
                }
            }
            "scalar" => Ok(Self::Scalar),
            "avx2" => {
                ensure!(
                    Self::has_avx2(),
                    "LUNATIC_ASR_SIMD=avx2 requested but this CPU lacks AVX2+FMA"
                );
                Ok(if allow_vnni && Self::has_avx_vnni() {
                    Self::Avx2Vnni
                } else {
                    Self::Avx2
                })
            }
            "avx512" => {
                ensure!(
                    Self::has_avx512(),
                    "LUNATIC_ASR_SIMD=avx512 requested but this CPU lacks AVX-512 (F/BW/DQ/VL)"
                );
                Ok(if allow_vnni && Self::has_avx512_vnni() {
                    Self::Avx512Vnni
                } else {
                    Self::Avx512
                })
            }
            other => bail!(
                "unknown LUNATIC_ASR_SIMD value '{other}' (expected auto, scalar, avx2, avx512)"
            ),
        }
    }

    pub fn active() -> Self {
        static ACTIVE: OnceLock<X86Simd> = OnceLock::new();
        *ACTIVE.get_or_init(|| {
            Self::resolve(
                std::env::var("LUNATIC_ASR_SIMD").ok().as_deref(),
                std::env::var("LUNATIC_ASR_VNNI").ok().as_deref(),
            )
            .unwrap_or_else(|_| Self::resolve(None, None).unwrap_or(Self::Scalar))
        })
    }
}

/// Validate `LUNATIC_ASR_SIMD` / `LUNATIC_ASR_VNNI` on engine load so invalid overrides fail closed.
pub fn validate_env() -> Result<X86Simd> {
    X86Simd::resolve(
        std::env::var("LUNATIC_ASR_SIMD").ok().as_deref(),
        std::env::var("LUNATIC_ASR_VNNI").ok().as_deref(),
    )
}

// ============================================================================
// Activation quantization (`f32` -> per-group `i8` + `f32` scale + `i32` sum)
// ============================================================================

#[inline]
pub(crate) fn quantize_group(simd: X86Simd, slice: &[f32], dst: &mut [i8]) -> (f32, i32) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { quantize_group_avx512(slice, dst) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { quantize_group_avx2(slice, dst) },
        X86Simd::Scalar => quantize_group_scalar(slice, dst),
    }
}

pub(crate) fn quantize_group_scalar(slice: &[f32], dst: &mut [i8]) -> (f32, i32) {
    let mut mx = 0.0f32;
    for &v in slice {
        let av = v.abs();
        if av > mx {
            mx = av;
        }
    }
    let sc = mx / 127.0;
    if sc == 0.0 {
        dst.fill(0);
        return (0.0, 0);
    }
    let inv = 127.0 / mx;
    let mut sum = 0i32;
    for (d, &v) in dst[..slice.len()].iter_mut().zip(slice) {
        let q = (v * inv).clamp(-127.0, 127.0).round_ties_even() as i32;
        *d = q as i8;
        sum += q;
    }
    dst[slice.len()..].fill(0);
    (sc, sum)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_group_avx2(slice: &[f32], dst: &mut [i8]) -> (f32, i32) {
    unsafe {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut vmax = _mm256_setzero_ps();
        let mut p = 0usize;
        while p + 8 <= len {
            let v = _mm256_loadu_ps(ptr.add(p));
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
            p += 8;
        }
        let hi128 = _mm256_extractf128_ps(vmax, 1);
        let lo128 = _mm256_castps256_ps128(vmax);
        let mut m4 = _mm_max_ps(lo128, hi128);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        let mut mx = _mm_cvtss_f32(m4);
        while p < len {
            mx = mx.max((*ptr.add(p)).abs());
            p += 1;
        }
        let sc = mx / 127.0;
        if sc == 0.0 {
            dst.fill(0);
            return (0.0, 0);
        }
        let inv = 127.0 / mx;
        let vinv = _mm256_set1_ps(inv);
        let vmin = _mm256_set1_ps(-127.0);
        let vmax_c = _mm256_set1_ps(127.0);
        let mut vsum = _mm256_setzero_si256();
        let dptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let f0 = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vinv), vmin),
                vmax_c,
            );
            let f1 = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(i + 8)), vinv), vmin),
                vmax_c,
            );
            let q0 = _mm256_cvtps_epi32(f0);
            let q1 = _mm256_cvtps_epi32(f1);
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
            // Pack 2x8 i32 -> 16 i8 in exact lane order.
            let p16 = _mm256_packs_epi32(q0, q1);
            let p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            let lo = _mm256_castsi256_si128(p16);
            let hi = _mm256_extracti128_si256(p16, 1);
            let b16 = _mm_packs_epi16(lo, hi);
            _mm_storeu_si128(dptr.add(i) as *mut __m128i, b16);
            i += 16;
        }
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(vsum),
            _mm256_extracti128_si256(vsum, 1),
        );
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        let mut sum = _mm_cvtsi128_si32(s32);
        while i < len {
            let q = (*ptr.add(i) * inv).clamp(-127.0, 127.0).round_ties_even() as i32;
            *dptr.add(i) = q as i8;
            sum += q;
            i += 1;
        }
        dst[len..].fill(0);
        (sc, sum)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn quantize_group_avx512(slice: &[f32], dst: &mut [i8]) -> (f32, i32) {
    unsafe {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
        let mut vmax = _mm512_setzero_ps();
        let mut p = 0usize;
        while p + 16 <= len {
            let v = _mm512_loadu_ps(ptr.add(p));
            let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            vmax = _mm512_max_ps(vmax, av);
            p += 16;
        }
        let mut mx = _mm512_reduce_max_ps(vmax);
        while p < len {
            mx = mx.max((*ptr.add(p)).abs());
            p += 1;
        }
        let sc = mx / 127.0;
        if sc == 0.0 {
            dst.fill(0);
            return (0.0, 0);
        }
        let inv = 127.0 / mx;
        let vinv = _mm512_set1_ps(inv);
        let vmin = _mm512_set1_ps(-127.0);
        let vmax_c = _mm512_set1_ps(127.0);
        let mut vsum = _mm512_setzero_si512();
        let dptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let f = _mm512_min_ps(
                _mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(ptr.add(i)), vinv), vmin),
                vmax_c,
            );
            let q = _mm512_cvtps_epi32(f);
            vsum = _mm512_add_epi32(vsum, q);
            let b16 = _mm512_cvtsepi32_epi8(q);
            _mm_storeu_si128(dptr.add(i) as *mut __m128i, b16);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_epi32(vsum);
        while i < len {
            let q = (*ptr.add(i) * inv).clamp(-127.0, 127.0).round_ties_even() as i32;
            *dptr.add(i) = q as i8;
            sum += q;
            i += 1;
        }
        dst[len..].fill(0);
        (sc, sum)
    }
}

// ============================================================================
// Quantized INT4 / INT8 GEMM (`[nb16][ng][g_k8]` panels)
// ============================================================================

/// Execute `rm x cols` quantized GEMM for 16-col panel `jb` (or paired 32-col panels `jb..jb+2`).
///
/// # Safety
/// `ob_ptr` must allow exclusive writes to `(r * out_stride + j0) .. (r * out_stride + j0 + cols)`
/// for every `r in 0..rm`. Disjoint column ranges across threads never alias.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_panel_block(
    simd: X86Simd,
    b: &Quant,
    jb: usize,
    n_panels: usize, // 1 (16 cols) or 2 (32 cols)
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    debug_assert!(n_panels == 1 || n_panels == 2);
    if n_panels == 2 {
        match simd {
            X86Simd::Avx512Vnni => unsafe {
                quant_block_32_avx512_vnni(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
            },
            X86Simd::Avx512 => unsafe {
                quant_block_32_avx512(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
            },
            _ => unsafe {
                let c0 = cols.min(NR_Q);
                quant_panel_block(
                    simd, b, jb, 1, aq, asc, asum, rm, k_pad,
                    bias.map(|bs| &bs[..c0]), ob_ptr, out_stride, j0, c0,
                );
                if cols > NR_Q {
                    let c1 = cols - NR_Q;
                    quant_panel_block(
                        simd, b, jb + 1, 1, aq, asc, asum, rm, k_pad,
                        bias.map(|bs| &bs[NR_Q..NR_Q + c1]), ob_ptr, out_stride, j0 + NR_Q, c1,
                    );
                }
            },
        }
        return;
    }

    match simd {
        X86Simd::Avx512Vnni => unsafe {
            quant_block_16_avx512_vnni(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
        },
        X86Simd::Avx512 => unsafe {
            quant_block_16_avx512(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
        },
        X86Simd::Avx2Vnni => unsafe {
            quant_block_16_avx2_vnni(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
        },
        X86Simd::Avx2 => unsafe {
            quant_block_16_avx2(b, jb, aq, asc, asum, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
        },
        X86Simd::Scalar => unsafe {
            quant_block_16_scalar(b, jb, aq, asc, rm, k_pad, bias, ob_ptr, out_stride, j0, cols);
        },
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_16_scalar(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    let ng = b.ng();
    let g_pad = b.g_pad();
    let g_k8 = g_pad / 8;
    let codes = b.codes();
    let scales = b.scales();
    let tile_bytes = if b.bits == 8 { 128 } else { 64 };
    let mut bpad = [0.0f32; NR_Q];
    if let Some(bs) = bias {
        bpad[..cols].copy_from_slice(bs);
    }

    for r in 0..rm {
        let mut acc = bpad;
        let aq_row = &aq[r * k_pad..(r + 1) * k_pad];
        let asc_row = &asc[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let as_g = asc_row[g];
            if as_g == 0.0 {
                continue;
            }
            let mut sum = [0i32; NR_Q];
            let a_g = &aq_row[g * g_pad..(g + 1) * g_pad];
            for kb in 0..g_k8 {
                let off = ((jb * ng + g) * g_k8 + kb) * tile_bytes;
                let a8 = &a_g[kb * 8..(kb + 1) * 8];
                if b.bits == 8 {
                    let c0 = &codes[off..off + 64];
                    let c1 = &codes[off + 64..off + 128];
                    for l in 0..cols {
                        let base = l * 4;
                        let mut s = 0i32;
                        for p in 0..4 {
                            s += a8[p] as i32 * (c0[base + p] as i8) as i32;
                            s += a8[4 + p] as i32 * (c1[base + p] as i8) as i32;
                        }
                        sum[l] += s;
                    }
                } else {
                    let c = &codes[off..off + 64];
                    for l in 0..cols {
                        let base = l * 4;
                        let mut s = 0i32;
                        for p in 0..4 {
                            let byte = c[base + p];
                            s += a8[p] as i32 * ((byte & 0x0f) as i32 - 8);
                            s += a8[4 + p] as i32 * ((byte >> 4) as i32 - 8);
                        }
                        sum[l] += s;
                    }
                }
            }
            let bs = &scales[(jb * ng + g) * NR_Q..(jb * ng + g + 1) * NR_Q];
            for l in 0..cols {
                acc[l] += sum[l] as f32 * (as_g * bs[l]);
            }
        }
        unsafe {
            core::ptr::copy_nonoverlapping(acc.as_ptr(), ob_ptr.add(r * out_stride + j0), cols);
        }
    }
}

// ---------- AVX-512 VNNI: 6x32, 4x32, 1x32, 4x16, 1x16 ----------

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_32_avx512_vnni(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 32];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_lo = _mm512_loadu_ps(bpad.as_ptr());
        let b_hi = _mm512_loadu_ps(bpad.as_ptr().add(16));
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c0_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let c1_base = b.codes().as_ptr().add((jb + 1) * ng * g_k8 * tile_bytes);
        let s0_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let s1_base = b.scales().as_ptr().add((jb + 1) * ng * NR_Q);
        let mask0f = _mm512_set1_epi8(0x0f);
        let xor80 = _mm512_set1_epi8(-128i8);
        let z0 = _mm512_setzero_si512();
        let mut out_tmp = [0.0f32; 32];

        let mut r = 0usize;
        while r + 6 <= rm {
            let mut f0a = b_lo; let mut f0b = b_hi;
            let mut f1a = b_lo; let mut f1b = b_hi;
            let mut f2a = b_lo; let mut f2b = b_hi;
            let mut f3a = b_lo; let mut f3b = b_hi;
            let mut f4a = b_lo; let mut f4b = b_hi;
            let mut f5a = b_lo; let mut f5b = b_hi;

            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let a4 = a3.add(k_pad);
            let a5 = a4.add(k_pad);
            let mut c0 = c0_base;
            let mut c1 = c1_base;
            let mut s0 = s0_base;
            let mut s1 = s1_base;

            for g in 0..ng {
                let mut i0a = z0; let mut i0b = z0;
                let mut i1a = z0; let mut i1b = z0;
                let mut i2a = z0; let mut i2b = z0;
                let mut i3a = z0; let mut i3b = z0;
                let mut i4a = z0; let mut i4b = z0;
                let mut i5a = z0; let mut i5b = z0;

                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let (w0l, w0h, w1l, w1h) = if is_i4 {
                        let p0 = _mm512_loadu_si512(c0 as *const __m512i);
                        let p1 = _mm512_loadu_si512(c1 as *const __m512i);
                        c0 = c0.add(64);
                        c1 = c1.add(64);
                        (
                            _mm512_and_si512(p0, mask0f),
                            _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f),
                            _mm512_and_si512(p1, mask0f),
                            _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f),
                        )
                    } else {
                        let p0l = _mm512_xor_si512(_mm512_loadu_si512(c0 as *const __m512i), xor80);
                        let p0h = _mm512_xor_si512(_mm512_loadu_si512(c0.add(64) as *const __m512i), xor80);
                        let p1l = _mm512_xor_si512(_mm512_loadu_si512(c1 as *const __m512i), xor80);
                        let p1h = _mm512_xor_si512(_mm512_loadu_si512(c1.add(64) as *const __m512i), xor80);
                        c0 = c0.add(128);
                        c1 = c1.add(128);
                        (p0l, p0h, p1l, p1h)
                    };

                    macro_rules! step_row {
                        ($ap:expr, $ia:ident, $ib:ident) => {
                            let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                            let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                            $ia = _mm512_dpbusd_epi32($ia, w0l, al);
                            $ib = _mm512_dpbusd_epi32($ib, w1l, al);
                            $ia = _mm512_dpbusd_epi32($ia, w0h, ah);
                            $ib = _mm512_dpbusd_epi32($ib, w1h, ah);
                        };
                    }
                    step_row!(a0, i0a, i0b);
                    step_row!(a1, i1a, i1b);
                    step_row!(a2, i2a, i2b);
                    step_row!(a3, i3a, i3b);
                    step_row!(a4, i4a, i4b);
                    step_row!(a5, i5a, i5b);
                }

                let bs0 = _mm512_loadu_ps(s0);
                let bs1 = _mm512_loadu_ps(s1);
                s0 = s0.add(16);
                s1 = s1.add(16);
                let shift = if is_i4 { 3 } else { 7 };

                macro_rules! flush_row {
                    ($rr:expr, $fa:ident, $fb:ident, $ia:ident, $ib:ident) => {
                        let bias_sub = _mm512_set1_epi32(*asum.get_unchecked((r + $rr) * ng + g) << shift);
                        let sc = _mm512_set1_ps(*asc.get_unchecked((r + $rr) * ng + g));
                        $fa = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32($ia, bias_sub)), _mm512_mul_ps(bs0, sc), $fa);
                        $fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32($ib, bias_sub)), _mm512_mul_ps(bs1, sc), $fb);
                    };
                }
                flush_row!(0, f0a, f0b, i0a, i0b);
                flush_row!(1, f1a, f1b, i1a, i1b);
                flush_row!(2, f2a, f2b, i2a, i2b);
                flush_row!(3, f3a, f3b, i3a, i3b);
                flush_row!(4, f4a, f4b, i4a, i4b);
                flush_row!(5, f5a, f5b, i5a, i5b);
            }

            let rows_f = [(f0a, f0b), (f1a, f1b), (f2a, f2b), (f3a, f3b), (f4a, f4b), (f5a, f5b)];
            for (rr, (fa, fb)) in rows_f.into_iter().enumerate() {
                let dst = ob_ptr.add((r + rr) * out_stride + j0);
                if cols == 32 {
                    _mm512_storeu_ps(dst, fa);
                    _mm512_storeu_ps(dst.add(16), fb);
                } else {
                    _mm512_storeu_ps(out_tmp.as_mut_ptr(), fa);
                    _mm512_storeu_ps(out_tmp.as_mut_ptr().add(16), fb);
                    core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
                }
            }
            r += 6;
        }

        while r < rm {
            let mut fa = b_lo;
            let mut fb = b_hi;
            let ar = aq.as_ptr().add(r * k_pad);
            let mut c0 = c0_base;
            let mut c1 = c1_base;
            let mut s0 = s0_base;
            let mut s1 = s1_base;
            for g in 0..ng {
                let as_g = *asc.get_unchecked(r * ng + g);
                if as_g == 0.0 {
                    c0 = c0.add(g_k8 * tile_bytes);
                    c1 = c1.add(g_k8 * tile_bytes);
                    s0 = s0.add(16);
                    s1 = s1.add(16);
                    continue;
                }
                let mut ia = z0;
                let mut ib = z0;
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let al = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko) as *const i32));
                    let ah = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko + 4) as *const i32));
                    if is_i4 {
                        let p0 = _mm512_loadu_si512(c0 as *const __m512i);
                        let p1 = _mm512_loadu_si512(c1 as *const __m512i);
                        c0 = c0.add(64);
                        c1 = c1.add(64);
                        ia = _mm512_dpbusd_epi32(ia, _mm512_and_si512(p0, mask0f), al);
                        ib = _mm512_dpbusd_epi32(ib, _mm512_and_si512(p1, mask0f), al);
                        ia = _mm512_dpbusd_epi32(ia, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), ah);
                        ib = _mm512_dpbusd_epi32(ib, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f), ah);
                    } else {
                        let w0l = _mm512_xor_si512(_mm512_loadu_si512(c0 as *const __m512i), xor80);
                        let w0h = _mm512_xor_si512(_mm512_loadu_si512(c0.add(64) as *const __m512i), xor80);
                        let w1l = _mm512_xor_si512(_mm512_loadu_si512(c1 as *const __m512i), xor80);
                        let w1h = _mm512_xor_si512(_mm512_loadu_si512(c1.add(64) as *const __m512i), xor80);
                        c0 = c0.add(128);
                        c1 = c1.add(128);
                        ia = _mm512_dpbusd_epi32(ia, w0l, al);
                        ib = _mm512_dpbusd_epi32(ib, w1l, al);
                        ia = _mm512_dpbusd_epi32(ia, w0h, ah);
                        ib = _mm512_dpbusd_epi32(ib, w1h, ah);
                    }
                }
                let bs0 = _mm512_loadu_ps(s0);
                let bs1 = _mm512_loadu_ps(s1);
                s0 = s0.add(16);
                s1 = s1.add(16);
                let shift = if is_i4 { 3 } else { 7 };
                let bias_sub = _mm512_set1_epi32(*asum.get_unchecked(r * ng + g) << shift);
                let sc = _mm512_set1_ps(as_g);
                fa = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ia, bias_sub)), _mm512_mul_ps(bs0, sc), fa);
                fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ib, bias_sub)), _mm512_mul_ps(bs1, sc), fb);
            }
            let dst = ob_ptr.add(r * out_stride + j0);
            if cols == 32 {
                _mm512_storeu_ps(dst, fa);
                _mm512_storeu_ps(dst.add(16), fb);
            } else {
                _mm512_storeu_ps(out_tmp.as_mut_ptr(), fa);
                _mm512_storeu_ps(out_tmp.as_mut_ptr().add(16), fb);
                core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_16_avx512_vnni(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 16];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_v = _mm512_loadu_ps(bpad.as_ptr());
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let s_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let mask0f = _mm512_set1_epi8(0x0f);
        let xor80 = _mm512_set1_epi8(-128i8);
        let z0 = _mm512_setzero_si512();
        let shift = if is_i4 { 3 } else { 7 };
        let mut out_tmp = [0.0f32; 16];

        let mut r = 0usize;
        while r + 4 <= rm {
            let (mut f0, mut f1, mut f2, mut f3) = (b_v, b_v, b_v, b_v);
            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let (mut i0, mut i1, mut i2, mut i3) = (z0, z0, z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let (wl, wh) = if is_i4 {
                        let p = _mm512_loadu_si512(c as *const __m512i);
                        c = c.add(64);
                        (_mm512_and_si512(p, mask0f), _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f))
                    } else {
                        let wl = _mm512_xor_si512(_mm512_loadu_si512(c as *const __m512i), xor80);
                        let wh = _mm512_xor_si512(_mm512_loadu_si512(c.add(64) as *const __m512i), xor80);
                        c = c.add(128);
                        (wl, wh)
                    };
                    macro_rules! sr {
                        ($ap:expr, $iv:ident) => {
                            let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                            let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                            $iv = _mm512_dpbusd_epi32($iv, wl, al);
                            $iv = _mm512_dpbusd_epi32($iv, wh, ah);
                        };
                    }
                    sr!(a0, i0); sr!(a1, i1); sr!(a2, i2); sr!(a3, i3);
                }
                let bs = _mm512_loadu_ps(s);
                s = s.add(16);
                macro_rules! fr {
                    ($rr:expr, $fv:ident, $iv:ident) => {
                        let sub = _mm512_set1_epi32(*asum.get_unchecked((r + $rr) * ng + g) << shift);
                        let sc = _mm512_set1_ps(*asc.get_unchecked((r + $rr) * ng + g));
                        $fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32($iv, sub)), _mm512_mul_ps(bs, sc), $fv);
                    };
                }
                fr!(0, f0, i0); fr!(1, f1, i1); fr!(2, f2, i2); fr!(3, f3, i3);
            }
            for (rr, fv) in [f0, f1, f2, f3].into_iter().enumerate() {
                let dst = ob_ptr.add((r + rr) * out_stride + j0);
                if cols == 16 {
                    _mm512_storeu_ps(dst, fv);
                } else {
                    _mm512_storeu_ps(out_tmp.as_mut_ptr(), fv);
                    core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
                }
            }
            r += 4;
        }

        while r < rm {
            let mut fv = b_v;
            let ar = aq.as_ptr().add(r * k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let as_g = *asc.get_unchecked(r * ng + g);
                if as_g == 0.0 {
                    c = c.add(g_k8 * tile_bytes);
                    s = s.add(16);
                    continue;
                }
                let mut iv = z0;
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let al = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko) as *const i32));
                    let ah = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko + 4) as *const i32));
                    if is_i4 {
                        let p = _mm512_loadu_si512(c as *const __m512i);
                        c = c.add(64);
                        iv = _mm512_dpbusd_epi32(iv, _mm512_and_si512(p, mask0f), al);
                        iv = _mm512_dpbusd_epi32(iv, _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f), ah);
                    } else {
                        let wl = _mm512_xor_si512(_mm512_loadu_si512(c as *const __m512i), xor80);
                        let wh = _mm512_xor_si512(_mm512_loadu_si512(c.add(64) as *const __m512i), xor80);
                        c = c.add(128);
                        iv = _mm512_dpbusd_epi32(iv, wl, al);
                        iv = _mm512_dpbusd_epi32(iv, wh, ah);
                    }
                }
                let bs = _mm512_loadu_ps(s);
                s = s.add(16);
                let sub = _mm512_set1_epi32(*asum.get_unchecked(r * ng + g) << shift);
                fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iv, sub)), _mm512_mul_ps(bs, _mm512_set1_ps(as_g)), fv);
            }
            let dst = ob_ptr.add(r * out_stride + j0);
            if cols == 16 {
                _mm512_storeu_ps(dst, fv);
            } else {
                _mm512_storeu_ps(out_tmp.as_mut_ptr(), fv);
                core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

// ---------- AVX-512 (no VNNI): 4x32, 1x32, 4x16, 1x16 ----------

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn dot512_u8_i8(acc: __m512i, w_u8: __m512i, a_i8: __m512i, ones16: __m512i) -> __m512i {
    let p16 = _mm512_maddubs_epi16(w_u8, a_i8);
    _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16))
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn dot512_i8_i8(
    acc: __m512i,
    w_abs: __m512i,
    neg_mask: __mmask64,
    a_i8: __m512i,
    z0: __m512i,
    ones16: __m512i,
) -> __m512i {
    // |w| in [0..128] u8, a_signed in [-127..127] i8 -> max pair sum 2*128*127 = 32512 <= 32767 (exact!).
    let a_s = _mm512_mask_sub_epi8(a_i8, neg_mask, z0, a_i8);
    let p16 = _mm512_maddubs_epi16(w_abs, a_s);
    _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16))
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_32_avx512(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 32];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_lo = _mm512_loadu_ps(bpad.as_ptr());
        let b_hi = _mm512_loadu_ps(bpad.as_ptr().add(16));
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c0_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let c1_base = b.codes().as_ptr().add((jb + 1) * ng * g_k8 * tile_bytes);
        let s0_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let s1_base = b.scales().as_ptr().add((jb + 1) * ng * NR_Q);
        let mask0f = _mm512_set1_epi8(0x0f);
        let ones16 = _mm512_set1_epi16(1);
        let z0 = _mm512_setzero_si512();
        let mut out_tmp = [0.0f32; 32];

        let mut r = 0usize;
        while r + 4 <= rm {
            let (mut f0a, mut f0b) = (b_lo, b_hi);
            let (mut f1a, mut f1b) = (b_lo, b_hi);
            let (mut f2a, mut f2b) = (b_lo, b_hi);
            let (mut f3a, mut f3b) = (b_lo, b_hi);
            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let mut c0 = c0_base;
            let mut c1 = c1_base;
            let mut s0 = s0_base;
            let mut s1 = s1_base;
            for g in 0..ng {
                let (mut i0a, mut i0b) = (z0, z0);
                let (mut i1a, mut i1b) = (z0, z0);
                let (mut i2a, mut i2b) = (z0, z0);
                let (mut i3a, mut i3b) = (z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    if is_i4 {
                        let p0 = _mm512_loadu_si512(c0 as *const __m512i);
                        let p1 = _mm512_loadu_si512(c1 as *const __m512i);
                        c0 = c0.add(64);
                        c1 = c1.add(64);
                        let w0l = _mm512_and_si512(p0, mask0f);
                        let w0h = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
                        let w1l = _mm512_and_si512(p1, mask0f);
                        let w1h = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);
                        macro_rules! sr4 {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = dot512_u8_i8($ia, w0l, al, ones16);
                                $ib = dot512_u8_i8($ib, w1l, al, ones16);
                                $ia = dot512_u8_i8($ia, w0h, ah, ones16);
                                $ib = dot512_u8_i8($ib, w1h, ah, ones16);
                            };
                        }
                        sr4!(a0, i0a, i0b); sr4!(a1, i1a, i1b); sr4!(a2, i2a, i2b); sr4!(a3, i3a, i3b);
                    } else {
                        let r0l = _mm512_loadu_si512(c0 as *const __m512i);
                        let r0h = _mm512_loadu_si512(c0.add(64) as *const __m512i);
                        let r1l = _mm512_loadu_si512(c1 as *const __m512i);
                        let r1h = _mm512_loadu_si512(c1.add(64) as *const __m512i);
                        c0 = c0.add(128);
                        c1 = c1.add(128);
                        let (w0l, m0l) = (_mm512_abs_epi8(r0l), _mm512_movepi8_mask(r0l));
                        let (w0h, m0h) = (_mm512_abs_epi8(r0h), _mm512_movepi8_mask(r0h));
                        let (w1l, m1l) = (_mm512_abs_epi8(r1l), _mm512_movepi8_mask(r1l));
                        let (w1h, m1h) = (_mm512_abs_epi8(r1h), _mm512_movepi8_mask(r1h));
                        macro_rules! sr8 {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = dot512_i8_i8($ia, w0l, m0l, al, z0, ones16);
                                $ib = dot512_i8_i8($ib, w1l, m1l, al, z0, ones16);
                                $ia = dot512_i8_i8($ia, w0h, m0h, ah, z0, ones16);
                                $ib = dot512_i8_i8($ib, w1h, m1h, ah, z0, ones16);
                            };
                        }
                        sr8!(a0, i0a, i0b); sr8!(a1, i1a, i1b); sr8!(a2, i2a, i2b); sr8!(a3, i3a, i3b);
                    }
                }
                let bs0 = _mm512_loadu_ps(s0);
                let bs1 = _mm512_loadu_ps(s1);
                s0 = s0.add(16);
                s1 = s1.add(16);
                macro_rules! fr {
                    ($rr:expr, $fa:ident, $fb:ident, $ia:ident, $ib:ident) => {
                        let ia_adj = if is_i4 { _mm512_sub_epi32($ia, _mm512_set1_epi32(*asum.get_unchecked((r + $rr) * ng + g) << 3)) } else { $ia };
                        let ib_adj = if is_i4 { _mm512_sub_epi32($ib, _mm512_set1_epi32(*asum.get_unchecked((r + $rr) * ng + g) << 3)) } else { $ib };
                        let sc = _mm512_set1_ps(*asc.get_unchecked((r + $rr) * ng + g));
                        $fa = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia_adj), _mm512_mul_ps(bs0, sc), $fa);
                        $fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib_adj), _mm512_mul_ps(bs1, sc), $fb);
                    };
                }
                fr!(0, f0a, f0b, i0a, i0b);
                fr!(1, f1a, f1b, i1a, i1b);
                fr!(2, f2a, f2b, i2a, i2b);
                fr!(3, f3a, f3b, i3a, i3b);
            }
            for (rr, (fa, fb)) in [(f0a, f0b), (f1a, f1b), (f2a, f2b), (f3a, f3b)].into_iter().enumerate() {
                let dst = ob_ptr.add((r + rr) * out_stride + j0);
                if cols == 32 {
                    _mm512_storeu_ps(dst, fa);
                    _mm512_storeu_ps(dst.add(16), fb);
                } else {
                    _mm512_storeu_ps(out_tmp.as_mut_ptr(), fa);
                    _mm512_storeu_ps(out_tmp.as_mut_ptr().add(16), fb);
                    core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
                }
            }
            r += 4;
        }

        if r < rm {
            let c0 = cols.min(16);
            quant_block_16_avx512(
                b, jb, &aq[r * k_pad..], &asc[r * ng..], &asum[r * ng..],
                rm - r, k_pad, bias.map(|bs| &bs[..c0]), ob_ptr.add(r * out_stride), out_stride, j0, c0,
            );
            if cols > 16 {
                let c1 = cols - 16;
                quant_block_16_avx512(
                    b, jb + 1, &aq[r * k_pad..], &asc[r * ng..], &asum[r * ng..],
                    rm - r, k_pad, bias.map(|bs| &bs[16..16 + c1]), ob_ptr.add(r * out_stride), out_stride, j0 + 16, c1,
                );
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_16_avx512(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 16];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_v = _mm512_loadu_ps(bpad.as_ptr());
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let s_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let mask0f = _mm512_set1_epi8(0x0f);
        let ones16 = _mm512_set1_epi16(1);
        let z0 = _mm512_setzero_si512();
        let mut out_tmp = [0.0f32; 16];

        let mut r = 0usize;
        while r + 4 <= rm {
            let (mut f0, mut f1, mut f2, mut f3) = (b_v, b_v, b_v, b_v);
            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let (mut i0, mut i1, mut i2, mut i3) = (z0, z0, z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    if is_i4 {
                        let p = _mm512_loadu_si512(c as *const __m512i);
                        c = c.add(64);
                        let wl = _mm512_and_si512(p, mask0f);
                        let wh = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                        macro_rules! sr4 {
                            ($ap:expr, $iv:ident) => {
                                let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $iv = dot512_u8_i8($iv, wl, al, ones16);
                                $iv = dot512_u8_i8($iv, wh, ah, ones16);
                            };
                        }
                        sr4!(a0, i0); sr4!(a1, i1); sr4!(a2, i2); sr4!(a3, i3);
                    } else {
                        let rl = _mm512_loadu_si512(c as *const __m512i);
                        let rh = _mm512_loadu_si512(c.add(64) as *const __m512i);
                        c = c.add(128);
                        let (wl, ml) = (_mm512_abs_epi8(rl), _mm512_movepi8_mask(rl));
                        let (wh, mh) = (_mm512_abs_epi8(rh), _mm512_movepi8_mask(rh));
                        macro_rules! sr8 {
                            ($ap:expr, $iv:ident) => {
                                let al = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm512_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $iv = dot512_i8_i8($iv, wl, ml, al, z0, ones16);
                                $iv = dot512_i8_i8($iv, wh, mh, ah, z0, ones16);
                            };
                        }
                        sr8!(a0, i0); sr8!(a1, i1); sr8!(a2, i2); sr8!(a3, i3);
                    }
                }
                let bs = _mm512_loadu_ps(s);
                s = s.add(16);
                macro_rules! fr {
                    ($rr:expr, $fv:ident, $iv:ident) => {
                        let iv_adj = if is_i4 { _mm512_sub_epi32($iv, _mm512_set1_epi32(*asum.get_unchecked((r + $rr) * ng + g) << 3)) } else { $iv };
                        let sc = _mm512_set1_ps(*asc.get_unchecked((r + $rr) * ng + g));
                        $fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iv_adj), _mm512_mul_ps(bs, sc), $fv);
                    };
                }
                fr!(0, f0, i0); fr!(1, f1, i1); fr!(2, f2, i2); fr!(3, f3, i3);
            }
            for (rr, fv) in [f0, f1, f2, f3].into_iter().enumerate() {
                let dst = ob_ptr.add((r + rr) * out_stride + j0);
                if cols == 16 {
                    _mm512_storeu_ps(dst, fv);
                } else {
                    _mm512_storeu_ps(out_tmp.as_mut_ptr(), fv);
                    core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
                }
            }
            r += 4;
        }

        while r < rm {
            let mut fv = b_v;
            let ar = aq.as_ptr().add(r * k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let as_g = *asc.get_unchecked(r * ng + g);
                if as_g == 0.0 {
                    c = c.add(g_k8 * tile_bytes);
                    s = s.add(16);
                    continue;
                }
                let mut iv = z0;
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let al = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko) as *const i32));
                    let ah = _mm512_set1_epi32(core::ptr::read_unaligned(ar.add(ko + 4) as *const i32));
                    if is_i4 {
                        let p = _mm512_loadu_si512(c as *const __m512i);
                        c = c.add(64);
                        iv = dot512_u8_i8(iv, _mm512_and_si512(p, mask0f), al, ones16);
                        iv = dot512_u8_i8(iv, _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f), ah, ones16);
                    } else {
                        let rl = _mm512_loadu_si512(c as *const __m512i);
                        let rh = _mm512_loadu_si512(c.add(64) as *const __m512i);
                        c = c.add(128);
                        iv = dot512_i8_i8(iv, _mm512_abs_epi8(rl), _mm512_movepi8_mask(rl), al, z0, ones16);
                        iv = dot512_i8_i8(iv, _mm512_abs_epi8(rh), _mm512_movepi8_mask(rh), ah, z0, ones16);
                    }
                }
                let bs = _mm512_loadu_ps(s);
                s = s.add(16);
                let iv_adj = if is_i4 { _mm512_sub_epi32(iv, _mm512_set1_epi32(*asum.get_unchecked(r * ng + g) << 3)) } else { iv };
                fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iv_adj), _mm512_mul_ps(bs, _mm512_set1_ps(as_g)), fv);
            }
            let dst = ob_ptr.add(r * out_stride + j0);
            if cols == 16 {
                _mm512_storeu_ps(dst, fv);
            } else {
                _mm512_storeu_ps(out_tmp.as_mut_ptr(), fv);
                core::ptr::copy_nonoverlapping(out_tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

// ---------- AVX2 + AVX-VNNI: 4x16 and 1x16 ----------

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_16_avx2_vnni(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 16];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let s_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let mask0f = _mm256_set1_epi8(0x0f);
        let xor80 = _mm256_set1_epi8(-128i8);
        let z0 = _mm256_setzero_si256();
        let shift = if is_i4 { 3 } else { 7 };

        let mut r = 0usize;
        while r + 4 <= rm {
            let mut acc = [bpad; 4];
            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let (mut i0a, mut i0b) = (z0, z0);
                let (mut i1a, mut i1b) = (z0, z0);
                let (mut i2a, mut i2b) = (z0, z0);
                let (mut i3a, mut i3b) = (z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    if is_i4 {
                        let p0 = _mm256_loadu_si256(c as *const __m256i);
                        let p1 = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        c = c.add(64);
                        let w0l = _mm256_and_si256(p0, mask0f);
                        let w1l = _mm256_and_si256(p1, mask0f);
                        let w0h = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask0f);
                        let w1h = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask0f);
                        macro_rules! sr {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = _mm256_dpbusd_avx_epi32($ia, w0l, al);
                                $ib = _mm256_dpbusd_avx_epi32($ib, w1l, al);
                                $ia = _mm256_dpbusd_avx_epi32($ia, w0h, ah);
                                $ib = _mm256_dpbusd_avx_epi32($ib, w1h, ah);
                            };
                        }
                        sr!(a0, i0a, i0b); sr!(a1, i1a, i1b); sr!(a2, i2a, i2b); sr!(a3, i3a, i3b);
                    } else {
                        let w0l = _mm256_xor_si256(_mm256_loadu_si256(c as *const __m256i), xor80);
                        let w1l = _mm256_xor_si256(_mm256_loadu_si256(c.add(32) as *const __m256i), xor80);
                        let w0h = _mm256_xor_si256(_mm256_loadu_si256(c.add(64) as *const __m256i), xor80);
                        let w1h = _mm256_xor_si256(_mm256_loadu_si256(c.add(96) as *const __m256i), xor80);
                        c = c.add(128);
                        macro_rules! sr {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = _mm256_dpbusd_avx_epi32($ia, w0l, al);
                                $ib = _mm256_dpbusd_avx_epi32($ib, w1l, al);
                                $ia = _mm256_dpbusd_avx_epi32($ia, w0h, ah);
                                $ib = _mm256_dpbusd_avx_epi32($ib, w1h, ah);
                            };
                        }
                        sr!(a0, i0a, i0b); sr!(a1, i1a, i1b); sr!(a2, i2a, i2b); sr!(a3, i3a, i3b);
                    }
                }
                let bs0 = _mm256_loadu_ps(s);
                let bs1 = _mm256_loadu_ps(s.add(8));
                s = s.add(16);
                for (rr, (ia, ib)) in [(i0a, i0b), (i1a, i1b), (i2a, i2b), (i3a, i3b)].into_iter().enumerate() {
                    let sub = _mm256_set1_epi32(*asum.get_unchecked((r + rr) * ng + g) << shift);
                    let sc = _mm256_set1_ps(*asc.get_unchecked((r + rr) * ng + g));
                    let fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ia, sub)), _mm256_mul_ps(bs0, sc), _mm256_loadu_ps(acc[rr].as_ptr()));
                    let fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ib, sub)), _mm256_mul_ps(bs1, sc), _mm256_loadu_ps(acc[rr].as_ptr().add(8)));
                    _mm256_storeu_ps(acc[rr].as_mut_ptr(), fa);
                    _mm256_storeu_ps(acc[rr].as_mut_ptr().add(8), fb);
                }
            }
            for rr in 0..4 {
                core::ptr::copy_nonoverlapping(acc[rr].as_ptr(), ob_ptr.add((r + rr) * out_stride + j0), cols);
            }
            r += 4;
        }

        while r < rm {
            let mut fa = _mm256_loadu_ps(bpad.as_ptr());
            let mut fb = _mm256_loadu_ps(bpad.as_ptr().add(8));
            let ar = aq.as_ptr().add(r * k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let as_g = *asc.get_unchecked(r * ng + g);
                if as_g == 0.0 {
                    c = c.add(g_k8 * tile_bytes);
                    s = s.add(16);
                    continue;
                }
                let (mut ia, mut ib) = (z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let al = _mm256_set1_epi32(core::ptr::read_unaligned(ar.add(ko) as *const i32));
                    let ah = _mm256_set1_epi32(core::ptr::read_unaligned(ar.add(ko + 4) as *const i32));
                    if is_i4 {
                        let p0 = _mm256_loadu_si256(c as *const __m256i);
                        let p1 = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        c = c.add(64);
                        ia = _mm256_dpbusd_avx_epi32(ia, _mm256_and_si256(p0, mask0f), al);
                        ib = _mm256_dpbusd_avx_epi32(ib, _mm256_and_si256(p1, mask0f), al);
                        ia = _mm256_dpbusd_avx_epi32(ia, _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask0f), ah);
                        ib = _mm256_dpbusd_avx_epi32(ib, _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask0f), ah);
                    } else {
                        let w0l = _mm256_xor_si256(_mm256_loadu_si256(c as *const __m256i), xor80);
                        let w1l = _mm256_xor_si256(_mm256_loadu_si256(c.add(32) as *const __m256i), xor80);
                        let w0h = _mm256_xor_si256(_mm256_loadu_si256(c.add(64) as *const __m256i), xor80);
                        let w1h = _mm256_xor_si256(_mm256_loadu_si256(c.add(96) as *const __m256i), xor80);
                        c = c.add(128);
                        ia = _mm256_dpbusd_avx_epi32(ia, w0l, al);
                        ib = _mm256_dpbusd_avx_epi32(ib, w1l, al);
                        ia = _mm256_dpbusd_avx_epi32(ia, w0h, ah);
                        ib = _mm256_dpbusd_avx_epi32(ib, w1h, ah);
                    }
                }
                let bs0 = _mm256_loadu_ps(s);
                let bs1 = _mm256_loadu_ps(s.add(8));
                s = s.add(16);
                let sub = _mm256_set1_epi32(*asum.get_unchecked(r * ng + g) << shift);
                let sc = _mm256_set1_ps(as_g);
                fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ia, sub)), _mm256_mul_ps(bs0, sc), fa);
                fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ib, sub)), _mm256_mul_ps(bs1, sc), fb);
            }
            let mut tmp = [0.0f32; 16];
            let dst = ob_ptr.add(r * out_stride + j0);
            if cols == 16 {
                _mm256_storeu_ps(dst, fa);
                _mm256_storeu_ps(dst.add(8), fb);
            } else {
                _mm256_storeu_ps(tmp.as_mut_ptr(), fa);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), fb);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

// ---------- AVX2 + FMA (no VNNI): 4x16 and 1x16 ----------

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot256_u8_i8(acc: __m256i, w_u8: __m256i, a_i8: __m256i, ones16: __m256i) -> __m256i {
    let p16 = _mm256_maddubs_epi16(w_u8, a_i8);
    _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot256_i8_i8(acc: __m256i, w_i8: __m256i, w_abs: __m256i, a_i8: __m256i, ones16: __m256i) -> __m256i {
    // |w| in [0..128] u8, sign(a, w) in [-127..127] i8 -> max pair sum 32512 <= 32767 (exact!).
    let p16 = _mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(a_i8, w_i8));
    _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16))
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_block_16_avx2(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    asum: &[i32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob_ptr: *mut f32,
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    unsafe {
        let mut bpad = [0.0f32; 16];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let ng = b.ng();
        let g_pad = b.g_pad();
        let g_k8 = g_pad / 8;
        let is_i4 = b.bits == 4;
        let tile_bytes = if is_i4 { 64usize } else { 128usize };
        let c_base = b.codes().as_ptr().add(jb * ng * g_k8 * tile_bytes);
        let s_base = b.scales().as_ptr().add(jb * ng * NR_Q);
        let mask0f = _mm256_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let z0 = _mm256_setzero_si256();

        let mut r = 0usize;
        while r + 4 <= rm {
            let mut acc = [bpad; 4];
            let a0 = aq.as_ptr().add(r * k_pad);
            let a1 = a0.add(k_pad);
            let a2 = a1.add(k_pad);
            let a3 = a2.add(k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let (mut i0a, mut i0b) = (z0, z0);
                let (mut i1a, mut i1b) = (z0, z0);
                let (mut i2a, mut i2b) = (z0, z0);
                let (mut i3a, mut i3b) = (z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    if is_i4 {
                        let p0 = _mm256_loadu_si256(c as *const __m256i);
                        let p1 = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        c = c.add(64);
                        let w0l = _mm256_and_si256(p0, mask0f);
                        let w1l = _mm256_and_si256(p1, mask0f);
                        let w0h = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask0f);
                        let w1h = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask0f);
                        macro_rules! sr4 {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = dot256_u8_i8($ia, w0l, al, ones16);
                                $ib = dot256_u8_i8($ib, w1l, al, ones16);
                                $ia = dot256_u8_i8($ia, w0h, ah, ones16);
                                $ib = dot256_u8_i8($ib, w1h, ah, ones16);
                            };
                        }
                        sr4!(a0, i0a, i0b); sr4!(a1, i1a, i1b); sr4!(a2, i2a, i2b); sr4!(a3, i3a, i3b);
                    } else {
                        let r0l = _mm256_loadu_si256(c as *const __m256i);
                        let r1l = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        let r0h = _mm256_loadu_si256(c.add(64) as *const __m256i);
                        let r1h = _mm256_loadu_si256(c.add(96) as *const __m256i);
                        c = c.add(128);
                        let (w0l, w1l) = (_mm256_abs_epi8(r0l), _mm256_abs_epi8(r1l));
                        let (w0h, w1h) = (_mm256_abs_epi8(r0h), _mm256_abs_epi8(r1h));
                        macro_rules! sr8 {
                            ($ap:expr, $ia:ident, $ib:ident) => {
                                let al = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko) as *const i32));
                                let ah = _mm256_set1_epi32(core::ptr::read_unaligned($ap.add(ko + 4) as *const i32));
                                $ia = dot256_i8_i8($ia, r0l, w0l, al, ones16);
                                $ib = dot256_i8_i8($ib, r1l, w1l, al, ones16);
                                $ia = dot256_i8_i8($ia, r0h, w0h, ah, ones16);
                                $ib = dot256_i8_i8($ib, r1h, w1h, ah, ones16);
                            };
                        }
                        sr8!(a0, i0a, i0b); sr8!(a1, i1a, i1b); sr8!(a2, i2a, i2b); sr8!(a3, i3a, i3b);
                    }
                }
                let bs0 = _mm256_loadu_ps(s);
                let bs1 = _mm256_loadu_ps(s.add(8));
                s = s.add(16);
                for (rr, (ia, ib)) in [(i0a, i0b), (i1a, i1b), (i2a, i2b), (i3a, i3b)].into_iter().enumerate() {
                    let ia_adj = if is_i4 { _mm256_sub_epi32(ia, _mm256_set1_epi32(*asum.get_unchecked((r + rr) * ng + g) << 3)) } else { ia };
                    let ib_adj = if is_i4 { _mm256_sub_epi32(ib, _mm256_set1_epi32(*asum.get_unchecked((r + rr) * ng + g) << 3)) } else { ib };
                    let sc = _mm256_set1_ps(*asc.get_unchecked((r + rr) * ng + g));
                    let fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia_adj), _mm256_mul_ps(bs0, sc), _mm256_loadu_ps(acc[rr].as_ptr()));
                    let fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ib_adj), _mm256_mul_ps(bs1, sc), _mm256_loadu_ps(acc[rr].as_ptr().add(8)));
                    _mm256_storeu_ps(acc[rr].as_mut_ptr(), fa);
                    _mm256_storeu_ps(acc[rr].as_mut_ptr().add(8), fb);
                }
            }
            for rr in 0..4 {
                core::ptr::copy_nonoverlapping(acc[rr].as_ptr(), ob_ptr.add((r + rr) * out_stride + j0), cols);
            }
            r += 4;
        }

        while r < rm {
            let mut fa = _mm256_loadu_ps(bpad.as_ptr());
            let mut fb = _mm256_loadu_ps(bpad.as_ptr().add(8));
            let ar = aq.as_ptr().add(r * k_pad);
            let mut c = c_base;
            let mut s = s_base;
            for g in 0..ng {
                let as_g = *asc.get_unchecked(r * ng + g);
                if as_g == 0.0 {
                    c = c.add(g_k8 * tile_bytes);
                    s = s.add(16);
                    continue;
                }
                let (mut ia, mut ib) = (z0, z0);
                let go = g * g_pad;
                for kb in 0..g_k8 {
                    let ko = go + kb * 8;
                    let al = _mm256_set1_epi32(core::ptr::read_unaligned(ar.add(ko) as *const i32));
                    let ah = _mm256_set1_epi32(core::ptr::read_unaligned(ar.add(ko + 4) as *const i32));
                    if is_i4 {
                        let p0 = _mm256_loadu_si256(c as *const __m256i);
                        let p1 = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        c = c.add(64);
                        ia = dot256_u8_i8(ia, _mm256_and_si256(p0, mask0f), al, ones16);
                        ib = dot256_u8_i8(ib, _mm256_and_si256(p1, mask0f), al, ones16);
                        ia = dot256_u8_i8(ia, _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask0f), ah, ones16);
                        ib = dot256_u8_i8(ib, _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask0f), ah, ones16);
                    } else {
                        let r0l = _mm256_loadu_si256(c as *const __m256i);
                        let r1l = _mm256_loadu_si256(c.add(32) as *const __m256i);
                        let r0h = _mm256_loadu_si256(c.add(64) as *const __m256i);
                        let r1h = _mm256_loadu_si256(c.add(96) as *const __m256i);
                        c = c.add(128);
                        ia = dot256_i8_i8(ia, r0l, _mm256_abs_epi8(r0l), al, ones16);
                        ib = dot256_i8_i8(ib, r1l, _mm256_abs_epi8(r1l), al, ones16);
                        ia = dot256_i8_i8(ia, r0h, _mm256_abs_epi8(r0h), ah, ones16);
                        ib = dot256_i8_i8(ib, r1h, _mm256_abs_epi8(r1h), ah, ones16);
                    }
                }
                let bs0 = _mm256_loadu_ps(s);
                let bs1 = _mm256_loadu_ps(s.add(8));
                s = s.add(16);
                let ia_adj = if is_i4 { _mm256_sub_epi32(ia, _mm256_set1_epi32(*asum.get_unchecked(r * ng + g) << 3)) } else { ia };
                let ib_adj = if is_i4 { _mm256_sub_epi32(ib, _mm256_set1_epi32(*asum.get_unchecked(r * ng + g) << 3)) } else { ib };
                let sc = _mm256_set1_ps(as_g);
                fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia_adj), _mm256_mul_ps(bs0, sc), fa);
                fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ib_adj), _mm256_mul_ps(bs1, sc), fb);
            }
            let mut tmp = [0.0f32; 16];
            let dst = ob_ptr.add(r * out_stride + j0);
            if cols == 16 {
                _mm256_storeu_ps(dst, fa);
                _mm256_storeu_ps(dst.add(8), fb);
            } else {
                _mm256_storeu_ps(tmp.as_mut_ptr(), fa);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), fb);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

// ============================================================================
// F32 GEMM (`Packed` `NR = 16` panels) — AVX-512, AVX2+FMA, scalar
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn f32_gemm_block(
    simd: X86Simd,
    a: &[f32],
    rm: usize,
    k: usize,
    panel: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe {
            f32_gemm_block_avx512(a, rm, k, panel, ob, n, j0, cols, bias);
        },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe {
            f32_gemm_block_avx2(a, rm, k, panel, ob, n, j0, cols, bias);
        },
        X86Simd::Scalar => {
            f32_gemm_block_scalar(a, rm, k, panel, ob, n, j0, cols, bias);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn f32_gemm_block_32(
    simd: X86Simd,
    a: &[f32],
    rm: usize,
    k: usize,
    panel0: &[f32],
    panel1: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    if matches!(simd, X86Simd::Avx512 | X86Simd::Avx512Vnni) {
        unsafe {
            f32_gemm_block_32_avx512(a, rm, k, panel0, panel1, ob, n, j0, cols, bias);
        }
    } else {
        let c0 = cols.min(NR);
        f32_gemm_block(simd, a, rm, k, panel0, ob, n, j0, c0, bias.map(|bs| &bs[..c0]));
        if cols > NR {
            let c1 = cols - NR;
            f32_gemm_block(simd, a, rm, k, panel1, ob, n, j0 + NR, c1, bias.map(|bs| &bs[NR..NR + c1]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn f32_gemm_block_scalar(
    a: &[f32],
    rm: usize,
    k: usize,
    panel: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    let mut bpad = [0.0f32; NR];
    if let Some(bs) = bias {
        bpad[..cols].copy_from_slice(bs);
    }
    let mut r = 0;
    while r + 4 <= rm {
        let mut acc = [bpad; 4];
        for p in 0..k {
            let bp = &panel[p * NR..(p + 1) * NR];
            for rr in 0..4 {
                let av = a[(r + rr) * k + p];
                for l in 0..NR {
                    acc[rr][l] += av * bp[l];
                }
            }
        }
        for rr in 0..4 {
            ob[(r + rr) * n + j0..(r + rr) * n + j0 + cols].copy_from_slice(&acc[rr][..cols]);
        }
        r += 4;
    }
    while r < rm {
        let mut acc = bpad;
        let ar = &a[r * k..(r + 1) * k];
        for p in 0..k {
            let av = ar[p];
            let bp = &panel[p * NR..(p + 1) * NR];
            for l in 0..NR {
                acc[l] += av * bp[l];
            }
        }
        ob[r * n + j0..r * n + j0 + cols].copy_from_slice(&acc[..cols]);
        r += 1;
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_gemm_block_32_avx512(
    a: &[f32],
    rm: usize,
    k: usize,
    panel0: &[f32],
    panel1: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    unsafe {
        let mut bpad = [0.0f32; 32];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_lo = _mm512_loadu_ps(bpad.as_ptr());
        let b_hi = _mm512_loadu_ps(bpad.as_ptr().add(16));
        let mut tmp = [0.0f32; 32];
        let mut r = 0usize;
        while r + 6 <= rm {
            let (mut c0a, mut c0b) = (b_lo, b_hi);
            let (mut c1a, mut c1b) = (b_lo, b_hi);
            let (mut c2a, mut c2b) = (b_lo, b_hi);
            let (mut c3a, mut c3b) = (b_lo, b_hi);
            let (mut c4a, mut c4b) = (b_lo, b_hi);
            let (mut c5a, mut c5b) = (b_lo, b_hi);
            let a0 = a.as_ptr().add(r * k);
            let a1 = a0.add(k);
            let a2 = a1.add(k);
            let a3 = a2.add(k);
            let a4 = a3.add(k);
            let a5 = a4.add(k);
            let mut bp0 = panel0.as_ptr();
            let mut bp1 = panel1.as_ptr();
            for p in 0..k {
                let b0 = _mm512_loadu_ps(bp0);
                let b1 = _mm512_loadu_ps(bp1);
                bp0 = bp0.add(NR);
                bp1 = bp1.add(NR);
                let v0 = _mm512_set1_ps(*a0.add(p));
                c0a = _mm512_fmadd_ps(b0, v0, c0a); c0b = _mm512_fmadd_ps(b1, v0, c0b);
                let v1 = _mm512_set1_ps(*a1.add(p));
                c1a = _mm512_fmadd_ps(b0, v1, c1a); c1b = _mm512_fmadd_ps(b1, v1, c1b);
                let v2 = _mm512_set1_ps(*a2.add(p));
                c2a = _mm512_fmadd_ps(b0, v2, c2a); c2b = _mm512_fmadd_ps(b1, v2, c2b);
                let v3 = _mm512_set1_ps(*a3.add(p));
                c3a = _mm512_fmadd_ps(b0, v3, c3a); c3b = _mm512_fmadd_ps(b1, v3, c3b);
                let v4 = _mm512_set1_ps(*a4.add(p));
                c4a = _mm512_fmadd_ps(b0, v4, c4a); c4b = _mm512_fmadd_ps(b1, v4, c4b);
                let v5 = _mm512_set1_ps(*a5.add(p));
                c5a = _mm512_fmadd_ps(b0, v5, c5a); c5b = _mm512_fmadd_ps(b1, v5, c5b);
            }
            for (rr, (ca, cb)) in [(c0a, c0b), (c1a, c1b), (c2a, c2b), (c3a, c3b), (c4a, c4b), (c5a, c5b)].into_iter().enumerate() {
                let dst = ob.as_mut_ptr().add((r + rr) * n + j0);
                if cols == 32 {
                    _mm512_storeu_ps(dst, ca);
                    _mm512_storeu_ps(dst.add(16), cb);
                } else {
                    _mm512_storeu_ps(tmp.as_mut_ptr(), ca);
                    _mm512_storeu_ps(tmp.as_mut_ptr().add(16), cb);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                }
            }
            r += 6;
        }
        while r < rm {
            let (mut ca, mut cb) = (b_lo, b_hi);
            let ar = a.as_ptr().add(r * k);
            let mut bp0 = panel0.as_ptr();
            let mut bp1 = panel1.as_ptr();
            for p in 0..k {
                let v = _mm512_set1_ps(*ar.add(p));
                ca = _mm512_fmadd_ps(_mm512_loadu_ps(bp0), v, ca);
                cb = _mm512_fmadd_ps(_mm512_loadu_ps(bp1), v, cb);
                bp0 = bp0.add(NR);
                bp1 = bp1.add(NR);
            }
            let dst = ob.as_mut_ptr().add(r * n + j0);
            if cols == 32 {
                _mm512_storeu_ps(dst, ca);
                _mm512_storeu_ps(dst.add(16), cb);
            } else {
                _mm512_storeu_ps(tmp.as_mut_ptr(), ca);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), cb);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_gemm_block_avx512(
    a: &[f32],
    rm: usize,
    k: usize,
    panel: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    unsafe {
        let mut bpad = [0.0f32; NR];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let bv = _mm512_loadu_ps(bpad.as_ptr());
        let mut tmp = [0.0f32; NR];
        let mut r = 0usize;
        while r + 8 <= rm {
            let (mut c0, mut c1, mut c2, mut c3) = (bv, bv, bv, bv);
            let (mut c4, mut c5, mut c6, mut c7) = (bv, bv, bv, bv);
            let a0 = a.as_ptr().add(r * k);
            let a1 = a0.add(k); let a2 = a1.add(k); let a3 = a2.add(k);
            let a4 = a3.add(k); let a5 = a4.add(k); let a6 = a5.add(k); let a7 = a6.add(k);
            let mut bp = panel.as_ptr();
            for p in 0..k {
                let b = _mm512_loadu_ps(bp);
                bp = bp.add(NR);
                c0 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a0.add(p)), c0);
                c1 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a1.add(p)), c1);
                c2 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a2.add(p)), c2);
                c3 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a3.add(p)), c3);
                c4 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a4.add(p)), c4);
                c5 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a5.add(p)), c5);
                c6 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a6.add(p)), c6);
                c7 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a7.add(p)), c7);
            }
            for (rr, cv) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
                let dst = ob.as_mut_ptr().add((r + rr) * n + j0);
                if cols == NR {
                    _mm512_storeu_ps(dst, cv);
                } else {
                    _mm512_storeu_ps(tmp.as_mut_ptr(), cv);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                }
            }
            r += 8;
        }
        while r + 4 <= rm {
            let (mut c0, mut c1, mut c2, mut c3) = (bv, bv, bv, bv);
            let a0 = a.as_ptr().add(r * k);
            let a1 = a0.add(k);
            let a2 = a1.add(k);
            let a3 = a2.add(k);
            let mut bp = panel.as_ptr();
            for p in 0..k {
                let b = _mm512_loadu_ps(bp);
                bp = bp.add(NR);
                c0 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a0.add(p)), c0);
                c1 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a1.add(p)), c1);
                c2 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a2.add(p)), c2);
                c3 = _mm512_fmadd_ps(b, _mm512_set1_ps(*a3.add(p)), c3);
            }
            for (rr, cv) in [c0, c1, c2, c3].into_iter().enumerate() {
                let dst = ob.as_mut_ptr().add((r + rr) * n + j0);
                if cols == NR {
                    _mm512_storeu_ps(dst, cv);
                } else {
                    _mm512_storeu_ps(tmp.as_mut_ptr(), cv);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                }
            }
            r += 4;
        }
        while r < rm {
            let mut cv = bv;
            let ar = a.as_ptr().add(r * k);
            let mut bp = panel.as_ptr();
            for p in 0..k {
                cv = _mm512_fmadd_ps(_mm512_loadu_ps(bp), _mm512_set1_ps(*ar.add(p)), cv);
                bp = bp.add(NR);
            }
            let dst = ob.as_mut_ptr().add(r * n + j0);
            if cols == NR {
                _mm512_storeu_ps(dst, cv);
            } else {
                _mm512_storeu_ps(tmp.as_mut_ptr(), cv);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_gemm_block_avx2(
    a: &[f32],
    rm: usize,
    k: usize,
    panel: &[f32],
    ob: &mut [f32],
    n: usize,
    j0: usize,
    cols: usize,
    bias: Option<&[f32]>,
) {
    unsafe {
        let mut bpad = [0.0f32; NR];
        if let Some(bs) = bias {
            bpad[..cols].copy_from_slice(bs);
        }
        let b_lo = _mm256_loadu_ps(bpad.as_ptr());
        let b_hi = _mm256_loadu_ps(bpad.as_ptr().add(8));
        let mut tmp = [0.0f32; NR];
        let mut r = 0usize;
        while r + 4 <= rm {
            let (mut c0a, mut c0b) = (b_lo, b_hi);
            let (mut c1a, mut c1b) = (b_lo, b_hi);
            let (mut c2a, mut c2b) = (b_lo, b_hi);
            let (mut c3a, mut c3b) = (b_lo, b_hi);
            let a0 = a.as_ptr().add(r * k);
            let a1 = a0.add(k);
            let a2 = a1.add(k);
            let a3 = a2.add(k);
            let mut bp = panel.as_ptr();
            for p in 0..k {
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                bp = bp.add(NR);
                let v0 = _mm256_set1_ps(*a0.add(p));
                c0a = _mm256_fmadd_ps(b0, v0, c0a); c0b = _mm256_fmadd_ps(b1, v0, c0b);
                let v1 = _mm256_set1_ps(*a1.add(p));
                c1a = _mm256_fmadd_ps(b0, v1, c1a); c1b = _mm256_fmadd_ps(b1, v1, c1b);
                let v2 = _mm256_set1_ps(*a2.add(p));
                c2a = _mm256_fmadd_ps(b0, v2, c2a); c2b = _mm256_fmadd_ps(b1, v2, c2b);
                let v3 = _mm256_set1_ps(*a3.add(p));
                c3a = _mm256_fmadd_ps(b0, v3, c3a); c3b = _mm256_fmadd_ps(b1, v3, c3b);
            }
            for (rr, (ca, cb)) in [(c0a, c0b), (c1a, c1b), (c2a, c2b), (c3a, c3b)].into_iter().enumerate() {
                let dst = ob.as_mut_ptr().add((r + rr) * n + j0);
                if cols == NR {
                    _mm256_storeu_ps(dst, ca);
                    _mm256_storeu_ps(dst.add(8), cb);
                } else {
                    _mm256_storeu_ps(tmp.as_mut_ptr(), ca);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), cb);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                }
            }
            r += 4;
        }
        while r < rm {
            let (mut ca, mut cb) = (b_lo, b_hi);
            let ar = a.as_ptr().add(r * k);
            let mut bp = panel.as_ptr();
            for p in 0..k {
                let v = _mm256_set1_ps(*ar.add(p));
                ca = _mm256_fmadd_ps(_mm256_loadu_ps(bp), v, ca);
                cb = _mm256_fmadd_ps(_mm256_loadu_ps(bp.add(8)), v, cb);
                bp = bp.add(NR);
            }
            let dst = ob.as_mut_ptr().add(r * n + j0);
            if cols == NR {
                _mm256_storeu_ps(dst, ca);
                _mm256_storeu_ps(dst.add(8), cb);
            } else {
                _mm256_storeu_ps(tmp.as_mut_ptr(), ca);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), cb);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
            }
            r += 1;
        }
    }
}

// ============================================================================
// Vectorized elementwise helpers (layer_norm, vec_add, vec_fmadd_slice, vec_axpy)
// ============================================================================

pub(crate) fn layer_norm_inplace(simd: X86Simd, x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { layer_norm_avx512(x, w, b, eps) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { layer_norm_avx2(x, w, b, eps) },
        X86Simd::Scalar => {
            let d = w.len();
            for row in x.chunks_exact_mut(d) {
                let mean = row.iter().sum::<f32>() / d as f32;
                let var = row.iter().map(|&v| { let t = v - mean; t * t }).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for i in 0..d {
                    row[i] = (row[i] - mean) * inv * w[i] + b[i];
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn layer_norm_avx512(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    unsafe {
        let d = w.len();
        let inv_d = 1.0 / d as f32;
        let wp = w.as_ptr();
        let bp = b.as_ptr();
        for row in x.chunks_exact_mut(d) {
            let rp = row.as_mut_ptr();
            let mut vsum = _mm512_setzero_ps();
            let mut i = 0;
            while i + 16 <= d {
                vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(rp.add(i)));
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(vsum);
            while i < d { sum += *rp.add(i); i += 1; }
            let mean = sum * inv_d;
            let vmean = _mm512_set1_ps(mean);
            let mut vvar = _mm512_setzero_ps();
            i = 0;
            while i + 16 <= d {
                let t = _mm512_sub_ps(_mm512_loadu_ps(rp.add(i)), vmean);
                vvar = _mm512_fmadd_ps(t, t, vvar);
                i += 16;
            }
            let mut var = _mm512_reduce_add_ps(vvar);
            while i < d { let t = *rp.add(i) - mean; var += t * t; i += 1; }
            let inv = 1.0 / (var * inv_d + eps).sqrt();
            let vinv = _mm512_set1_ps(inv);
            i = 0;
            while i + 16 <= d {
                let t = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(rp.add(i)), vmean), vinv);
                let out = _mm512_fmadd_ps(t, _mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(bp.add(i)));
                _mm512_storeu_ps(rp.add(i), out);
                i += 16;
            }
            while i < d {
                *rp.add(i) = (*rp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_avx2(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    unsafe {
        let d = w.len();
        let inv_d = 1.0 / d as f32;
        let wp = w.as_ptr();
        let bp = b.as_ptr();
        let hsum8 = |v: __m256| -> f32 {
            let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
        };
        for row in x.chunks_exact_mut(d) {
            let rp = row.as_mut_ptr();
            let mut vsum = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= d {
                vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(rp.add(i)));
                i += 8;
            }
            let mut sum = hsum8(vsum);
            while i < d { sum += *rp.add(i); i += 1; }
            let mean = sum * inv_d;
            let vmean = _mm256_set1_ps(mean);
            let mut vvar = _mm256_setzero_ps();
            i = 0;
            while i + 8 <= d {
                let t = _mm256_sub_ps(_mm256_loadu_ps(rp.add(i)), vmean);
                vvar = _mm256_fmadd_ps(t, t, vvar);
                i += 8;
            }
            let mut var = hsum8(vvar);
            while i < d { let t = *rp.add(i) - mean; var += t * t; i += 1; }
            let inv = 1.0 / (var * inv_d + eps).sqrt();
            let vinv = _mm256_set1_ps(inv);
            i = 0;
            while i + 8 <= d {
                let t = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(rp.add(i)), vmean), vinv);
                let out = _mm256_fmadd_ps(t, _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(bp.add(i)));
                _mm256_storeu_ps(rp.add(i), out);
                i += 8;
            }
            while i < d {
                *rp.add(i) = (*rp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }
}

/// `dst[i] += a[i] * b[i]` (used by Zipformer/Zapformer depthwise convolutions).
#[inline]
pub(crate) fn vec_fmadd_slice(simd: X86Simd, dst: &mut [f32], a: &[f32], b: &[f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { vec_fmadd_slice_avx512(dst, a, b) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { vec_fmadd_slice_avx2(dst, a, b) },
        X86Simd::Scalar => {
            for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                *d += x * y;
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_fmadd_slice_avx512(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + 16 <= n {
            let v = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), _mm512_loadu_ps(dp.add(i)));
            _mm512_storeu_ps(dp.add(i), v);
            i += 16;
        }
        while i < n { *dp.add(i) += *ap.add(i) * *bp.add(i); i += 1; }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_fmadd_slice_avx2(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), _mm256_loadu_ps(dp.add(i)));
            _mm256_storeu_ps(dp.add(i), v);
            i += 8;
        }
        while i < n { *dp.add(i) += *ap.add(i) * *bp.add(i); i += 1; }
    }
}

/// `dst[i] += s * src[i]` (used by attention relative-position accumulation).
#[inline]
pub(crate) fn vec_axpy(simd: X86Simd, dst: &mut [f32], s: f32, src: &[f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { vec_axpy_avx512(dst, s, src) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { vec_axpy_avx2(dst, s, src) },
        X86Simd::Scalar => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d += s * x;
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_axpy_avx512(dst: &mut [f32], s: f32, src: &[f32]) {
    unsafe {
        let n = dst.len().min(src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let vs = _mm512_set1_ps(s);
        let mut i = 0;
        while i + 16 <= n {
            let v = _mm512_fmadd_ps(vs, _mm512_loadu_ps(sp.add(i)), _mm512_loadu_ps(dp.add(i)));
            _mm512_storeu_ps(dp.add(i), v);
            i += 16;
        }
        while i < n { *dp.add(i) += s * *sp.add(i); i += 1; }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_axpy_avx2(dst: &mut [f32], s: f32, src: &[f32]) {
    unsafe {
        let n = dst.len().min(src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let vs = _mm256_set1_ps(s);
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_fmadd_ps(vs, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i)));
            _mm256_storeu_ps(dp.add(i), v);
            i += 8;
        }
        while i < n { *dp.add(i) += s * *sp.add(i); i += 1; }
    }
}

/// `dst[i] += src[i]`.
#[inline]
pub(crate) fn vec_add(simd: X86Simd, dst: &mut [f32], src: &[f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { vec_add_avx512(dst, src) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { vec_add_avx2(dst, src) },
        X86Simd::Scalar => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d += x;
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_add_avx512(dst: &mut [f32], src: &[f32]) {
    unsafe {
        let n = dst.len().min(src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let mut i = 0;
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_add_ps(_mm512_loadu_ps(dp.add(i)), _mm512_loadu_ps(sp.add(i))));
            i += 16;
        }
        while i < n { *dp.add(i) += *sp.add(i); i += 1; }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn vec_add_avx2(dst: &mut [f32], src: &[f32]) {
    unsafe {
        let n = dst.len().min(src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i))));
            i += 8;
        }
        while i < n { *dp.add(i) += *sp.add(i); i += 1; }
    }
}

// ============================================================================
// Vectorized fast activations (exp, softplus/swoosh/swash, silu, gelu, softmax,
// sigmoid gate, tanh mul) — < 1e-6 accuracy vs libm f32 across full domain.
// ============================================================================

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fast_exp_avx512(x: __m512) -> __m512 {
    let lo = _mm512_set1_ps(-87.33654);
    let hi = _mm512_set1_ps(88.37626);
    let x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    let log2e = _mm512_set1_ps(1.4426950408889634);
    let ln2_hi = _mm512_set1_ps(0.693145751953125);
    let ln2_lo = _mm512_set1_ps(1.428606765330187e-6);
    let kf = _mm512_roundscale_ps::<0x00>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, x));
    let mut p = _mm512_set1_ps(0.0013888889);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.008333334));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041666668));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    let ki = _mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127));
    let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    _mm512_mul_ps(p, pow2k)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fast_softplus_avx512(x: __m512) -> __m512 {
    // softplus(x) = max(x, 0) + ln(1 + exp(-|x|)); u = exp(-|x|) in [0, 1].
    // With t = u / (u + 2) in [0, 1/3]: ln(1 + u) = 2t*(1 + t^2/3 + t^4/5 + t^6/7 + t^8/9).
    let zero = _mm512_setzero_ps();
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let abs_x = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
    let neg_abs = _mm512_sub_ps(zero, abs_x);
    let u = unsafe { fast_exp_avx512(neg_abs) };
    let t = _mm512_div_ps(u, _mm512_add_ps(u, _mm512_set1_ps(2.0)));
    let t2 = _mm512_mul_ps(t, t);
    let mut poly = _mm512_set1_ps(1.0 / 9.0);
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0 / 7.0));
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0 / 5.0));
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0 / 3.0));
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0));
    let log1p = _mm512_mul_ps(_mm512_add_ps(t, t), poly);
    _mm512_add_ps(_mm512_max_ps(x, zero), log1p)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp_avx2(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-87.33654);
    let hi = _mm256_set1_ps(88.37626);
    let x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let log2e = _mm256_set1_ps(1.4426950408889634);
    let ln2_hi = _mm256_set1_ps(0.693145751953125);
    let ln2_lo = _mm256_set1_ps(1.428606765330187e-6);
    let kf = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, log2e));
    let r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, x));
    let mut p = _mm256_set1_ps(0.0013888889);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333334));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    _mm256_mul_ps(p, pow2k)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_softplus_avx2(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_x = _mm256_andnot_ps(sign_mask, x);
    let u = unsafe { fast_exp_avx2(_mm256_sub_ps(zero, abs_x)) };
    let t = _mm256_div_ps(u, _mm256_add_ps(u, _mm256_set1_ps(2.0)));
    let t2 = _mm256_mul_ps(t, t);
    let mut poly = _mm256_set1_ps(1.0 / 9.0);
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0 / 7.0));
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0 / 5.0));
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0 / 3.0));
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0));
    let log1p = _mm256_mul_ps(_mm256_add_ps(t, t), poly);
    _mm256_add_ps(_mm256_max_ps(x, zero), log1p)
}

/// `x[i] = a_sp * softplus(a_in * x[i] + b_in) + a_lin * x[i] + c_off` (swoosh_l, swoosh_r, swash).
pub(crate) fn swoosh_affine_inplace(
    simd: X86Simd,
    x: &mut [f32],
    a_in: f32,
    b_in: f32,
    a_sp: f32,
    a_lin: f32,
    c_off: f32,
) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe {
            swoosh_affine_avx512(x, a_in, b_in, a_sp, a_lin, c_off);
        },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe {
            swoosh_affine_avx2(x, a_in, b_in, a_sp, a_lin, c_off);
        },
        X86Simd::Scalar => {
            for v in x.iter_mut() {
                let t = *v;
                let z = a_in * t + b_in;
                let sp = z.max(0.0) + (1.0 + (-z.abs()).exp()).ln();
                *v = a_sp * sp + a_lin * t + c_off;
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn swoosh_affine_avx512(x: &mut [f32], a_in: f32, b_in: f32, a_sp: f32, a_lin: f32, c_off: f32) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let vai = _mm512_set1_ps(a_in);
        let vbi = _mm512_set1_ps(b_in);
        let vasp = _mm512_set1_ps(a_sp);
        let val = _mm512_set1_ps(a_lin);
        let vco = _mm512_set1_ps(c_off);
        let mut i = 0;
        while i + 16 <= n {
            let t = _mm512_loadu_ps(xp.add(i));
            let sp = fast_softplus_avx512(_mm512_fmadd_ps(vai, t, vbi));
            let y = _mm512_fmadd_ps(vasp, sp, _mm512_fmadd_ps(val, t, vco));
            _mm512_storeu_ps(xp.add(i), y);
            i += 16;
        }
        while i < n {
            let t = *xp.add(i);
            let z = a_in * t + b_in;
            *xp.add(i) = a_sp * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln()) + a_lin * t + c_off;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn swoosh_affine_avx2(x: &mut [f32], a_in: f32, b_in: f32, a_sp: f32, a_lin: f32, c_off: f32) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let vai = _mm256_set1_ps(a_in);
        let vbi = _mm256_set1_ps(b_in);
        let vasp = _mm256_set1_ps(a_sp);
        let val = _mm256_set1_ps(a_lin);
        let vco = _mm256_set1_ps(c_off);
        let mut i = 0;
        while i + 8 <= n {
            let t = _mm256_loadu_ps(xp.add(i));
            let sp = fast_softplus_avx2(_mm256_fmadd_ps(vai, t, vbi));
            let y = _mm256_fmadd_ps(vasp, sp, _mm256_fmadd_ps(val, t, vco));
            _mm256_storeu_ps(xp.add(i), y);
            i += 8;
        }
        while i < n {
            let t = *xp.add(i);
            let z = a_in * t + b_in;
            *xp.add(i) = a_sp * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln()) + a_lin * t + c_off;
            i += 1;
        }
    }
}

/// `x[i] = x[i] / (1 + exp(-x[i]))`.
pub(crate) fn silu_inplace(simd: X86Simd, x: &mut [f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { silu_avx512(x) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { silu_avx2(x) },
        X86Simd::Scalar => {
            for v in x.iter_mut() {
                *v = *v / (1.0 + (-*v).exp());
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn silu_avx512(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i + 16 <= n {
            let t = _mm512_loadu_ps(xp.add(i));
            let e = fast_exp_avx512(_mm512_sub_ps(zero, t));
            _mm512_storeu_ps(xp.add(i), _mm512_div_ps(t, _mm512_add_ps(one, e)));
            i += 16;
        }
        while i < n {
            let t = *xp.add(i);
            *xp.add(i) = t / (1.0 + (-t).exp());
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn silu_avx2(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let t = _mm256_loadu_ps(xp.add(i));
            let e = fast_exp_avx2(_mm256_sub_ps(zero, t));
            _mm256_storeu_ps(xp.add(i), _mm256_div_ps(t, _mm256_add_ps(one, e)));
            i += 8;
        }
        while i < n {
            let t = *xp.add(i);
            *xp.add(i) = t / (1.0 + (-t).exp());
            i += 1;
        }
    }
}

/// `dst[i] = a[i] * sigmoid(b[i])` (GLU gate in Zipformer/Zapformer Conv).
pub(crate) fn sigmoid_gate_mul(simd: X86Simd, dst: &mut [f32], a: &[f32], b: &[f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { sigmoid_gate_mul_avx512(dst, a, b) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { sigmoid_gate_mul_avx2(dst, a, b) },
        X86Simd::Scalar => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av / (1.0 + (-bv).exp());
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn sigmoid_gate_mul_avx512(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(ap.add(i));
            let bv = _mm512_loadu_ps(bp.add(i));
            let e = fast_exp_avx512(_mm512_sub_ps(zero, bv));
            _mm512_storeu_ps(dp.add(i), _mm512_div_ps(av, _mm512_add_ps(one, e)));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *ap.add(i) / (1.0 + (-*bp.add(i)).exp());
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_gate_mul_avx2(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(ap.add(i));
            let bv = _mm256_loadu_ps(bp.add(i));
            let e = fast_exp_avx2(_mm256_sub_ps(zero, bv));
            _mm256_storeu_ps(dp.add(i), _mm256_div_ps(av, _mm256_add_ps(one, e)));
            i += 8;
        }
        while i < n {
            *dp.add(i) = *ap.add(i) / (1.0 + (-*bp.add(i)).exp());
            i += 1;
        }
    }
}

/// `dst[i] = b[i] * tanh(a[i])` (NonlinAttn).
pub(crate) fn tanh_mul(simd: X86Simd, dst: &mut [f32], a: &[f32], b: &[f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { tanh_mul_avx512(dst, a, b) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { tanh_mul_avx2(dst, a, b) },
        X86Simd::Scalar => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = bv * av.tanh();
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn tanh_mul_avx512(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
        let sign_bit = _mm512_set1_epi32(-0x8000_0000i32);
        let neg2 = _mm512_set1_ps(-2.0);
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(ap.add(i));
            let bv = _mm512_loadu_ps(bp.add(i));
            let ai = _mm512_castps_si512(av);
            let abs_a = _mm512_castsi512_ps(_mm512_and_si512(ai, abs_mask));
            let u = fast_exp_avx512(_mm512_mul_ps(neg2, abs_a));
            let mag = _mm512_div_ps(_mm512_sub_ps(one, u), _mm512_add_ps(one, u));
            let th = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), _mm512_and_si512(ai, sign_bit)));
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(bv, th));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *bp.add(i) * (*ap.add(i)).tanh();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_mul_avx2(dst: &mut [f32], a: &[f32], b: &[f32]) {
    unsafe {
        let n = dst.len().min(a.len()).min(b.len());
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let sign_mask = _mm256_set1_ps(-0.0);
        let neg2 = _mm256_set1_ps(-2.0);
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(ap.add(i));
            let bv = _mm256_loadu_ps(bp.add(i));
            let abs_a = _mm256_andnot_ps(sign_mask, av);
            let u = fast_exp_avx2(_mm256_mul_ps(neg2, abs_a));
            let mag = _mm256_div_ps(_mm256_sub_ps(one, u), _mm256_add_ps(one, u));
            let th = _mm256_or_ps(mag, _mm256_and_ps(av, sign_mask));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(bv, th));
            i += 8;
        }
        while i < n {
            *dp.add(i) = *bp.add(i) * (*ap.add(i)).tanh();
            i += 1;
        }
    }
}

/// Tanh-approximation GELU in place (`tinylid`).
pub(crate) fn gelu_inplace(simd: X86Simd, x: &mut [f32]) {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { gelu_avx512(x) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { gelu_avx2(x) },
        X86Simd::Scalar => {
            for v in x.iter_mut() {
                let t = *v;
                *v = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn gelu_avx512(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let half = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);
        let neg2 = _mm512_set1_ps(-2.0);
        let c0 = _mm512_set1_ps(0.7978845608);
        let c1 = _mm512_set1_ps(0.044715);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
        let sign_bit = _mm512_set1_epi32(-0x8000_0000i32);
        let mut i = 0;
        while i + 16 <= n {
            let t = _mm512_loadu_ps(xp.add(i));
            let t2 = _mm512_mul_ps(t, t);
            let inner = _mm512_mul_ps(c0, _mm512_fmadd_ps(_mm512_mul_ps(c1, t2), t, t));
            let ii = _mm512_castps_si512(inner);
            let abs_in = _mm512_castsi512_ps(_mm512_and_si512(ii, abs_mask));
            let u = fast_exp_avx512(_mm512_mul_ps(neg2, abs_in));
            let mag = _mm512_div_ps(_mm512_sub_ps(one, u), _mm512_add_ps(one, u));
            let th = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), _mm512_and_si512(ii, sign_bit)));
            let y = _mm512_mul_ps(_mm512_mul_ps(half, t), _mm512_add_ps(one, th));
            _mm512_storeu_ps(xp.add(i), y);
            i += 16;
        }
        while i < n {
            let t = *xp.add(i);
            *xp.add(i) = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_avx2(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let neg2 = _mm256_set1_ps(-2.0);
        let c0 = _mm256_set1_ps(0.7978845608);
        let c1 = _mm256_set1_ps(0.044715);
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut i = 0;
        while i + 8 <= n {
            let t = _mm256_loadu_ps(xp.add(i));
            let t2 = _mm256_mul_ps(t, t);
            let inner = _mm256_mul_ps(c0, _mm256_fmadd_ps(_mm256_mul_ps(c1, t2), t, t));
            let abs_in = _mm256_andnot_ps(sign_mask, inner);
            let u = fast_exp_avx2(_mm256_mul_ps(neg2, abs_in));
            let mag = _mm256_div_ps(_mm256_sub_ps(one, u), _mm256_add_ps(one, u));
            let th = _mm256_or_ps(mag, _mm256_and_ps(inner, sign_mask));
            let y = _mm256_mul_ps(_mm256_mul_ps(half, t), _mm256_add_ps(one, th));
            _mm256_storeu_ps(xp.add(i), y);
            i += 8;
        }
        while i < n {
            let t = *xp.add(i);
            *xp.add(i) = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
            i += 1;
        }
    }
}

pub(crate) fn softmax_inplace(simd: X86Simd, x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { softmax_avx512(x) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { softmax_avx2(x) },
        X86Simd::Scalar => {
            let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in x.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in x.iter_mut() {
                *v *= inv;
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn softmax_avx512(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 16 <= n {
            vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(xp.add(i)));
            i += 16;
        }
        let mut mx = _mm512_reduce_max_ps(vmax);
        while i < n { mx = mx.max(*xp.add(i)); i += 1; }
        let vmx = _mm512_set1_ps(mx);
        let mut vsum = _mm512_setzero_ps();
        i = 0;
        while i + 16 <= n {
            let e = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), vmx));
            _mm512_storeu_ps(xp.add(i), e);
            vsum = _mm512_add_ps(vsum, e);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(vsum);
        while i < n {
            let e = (*xp.add(i) - mx).exp();
            *xp.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0 / sum;
        let vinv = _mm512_set1_ps(inv);
        i = 0;
        while i + 16 <= n {
            _mm512_storeu_ps(xp.add(i), _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), vinv));
            i += 16;
        }
        while i < n { *xp.add(i) *= inv; i += 1; }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 8 <= n {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(xp.add(i)));
            i += 8;
        }
        let m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let mut mx = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
        while i < n { mx = mx.max(*xp.add(i)); i += 1; }
        let vmx = _mm256_set1_ps(mx);
        let mut vsum = _mm256_setzero_ps();
        i = 0;
        while i + 8 <= n {
            let e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmx));
            _mm256_storeu_ps(xp.add(i), e);
            vsum = _mm256_add_ps(vsum, e);
            i += 8;
        }
        let s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
        while i < n {
            let e = (*xp.add(i) - mx).exp();
            *xp.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0 / sum;
        let vinv = _mm256_set1_ps(inv);
        i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv));
            i += 8;
        }
        while i < n { *xp.add(i) *= inv; i += 1; }
    }
}

pub(crate) fn log_sum_exp(simd: X86Simd, v: &[f32], max: f32) -> f32 {
    match simd {
        X86Simd::Avx512 | X86Simd::Avx512Vnni => unsafe { log_sum_exp_avx512(v, max) },
        X86Simd::Avx2 | X86Simd::Avx2Vnni => unsafe { log_sum_exp_avx2(v, max) },
        X86Simd::Scalar => {
            let s: f32 = v.iter().map(|&x| (x - max).exp()).sum();
            max + s.ln()
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn log_sum_exp_avx512(v: &[f32], max: f32) -> f32 {
    unsafe {
        let n = v.len();
        let vp = v.as_ptr();
        let vmx = _mm512_set1_ps(max);
        let mut vsum = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            vsum = _mm512_add_ps(vsum, fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(vp.add(i)), vmx)));
            i += 16;
        }
        let mut s = _mm512_reduce_add_ps(vsum);
        while i < n { s += (*vp.add(i) - max).exp(); i += 1; }
        max + s.ln()
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn log_sum_exp_avx2(v: &[f32], max: f32) -> f32 {
    unsafe {
        let n = v.len();
        let vp = v.as_ptr();
        let vmx = _mm256_set1_ps(max);
        let mut vsum = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            vsum = _mm256_add_ps(vsum, fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(vp.add(i)), vmx)));
            i += 8;
        }
        let s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let mut s = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
        while i < n { s += (*vp.add(i) - max).exp(); i += 1; }
        max + s.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tinyasr::kernels::{gemm_into_x86, gemm_quant_into_x86, Packed, Quant};
    use crate::tinyasr::par;

    fn supported_tiers() -> Vec<X86Simd> {
        let mut v = vec![X86Simd::Scalar];
        if X86Simd::has_avx2() {
            v.push(X86Simd::Avx2);
        }
        if X86Simd::has_avx_vnni() {
            v.push(X86Simd::Avx2Vnni);
        }
        if X86Simd::has_avx512() {
            v.push(X86Simd::Avx512);
        }
        if X86Simd::has_avx512_vnni() {
            v.push(X86Simd::Avx512Vnni);
        }
        v
    }

    #[test]
    fn resolve_env_tiers_and_rejects_invalid() {
        assert_eq!(X86Simd::resolve(Some("scalar"), None).unwrap(), X86Simd::Scalar);
        assert_eq!(X86Simd::resolve(Some("SCALAR"), Some("0")).unwrap(), X86Simd::Scalar);
        assert!(X86Simd::resolve(Some("bogus"), None).is_err());
        assert!(X86Simd::resolve(Some("auto"), Some("bogus")).is_err());
        if X86Simd::has_avx2() {
            assert_eq!(X86Simd::resolve(Some("avx2"), Some("0")).unwrap(), X86Simd::Avx2);
            let exp_vnni = if X86Simd::has_avx_vnni() { X86Simd::Avx2Vnni } else { X86Simd::Avx2 };
            assert_eq!(X86Simd::resolve(Some("avx2"), Some("1")).unwrap(), exp_vnni);
        }
        if X86Simd::has_avx512() {
            assert_eq!(X86Simd::resolve(Some("avx512"), Some("0")).unwrap(), X86Simd::Avx512);
            let exp_vnni = if X86Simd::has_avx512_vnni() { X86Simd::Avx512Vnni } else { X86Simd::Avx512 };
            assert_eq!(X86Simd::resolve(Some("avx512"), Some("auto")).unwrap(), exp_vnni);
        }
    }

    #[test]
    fn from_ints_fast_packer_matches_from_fn_exact() {
        for bits in [4u8, 8u8] {
            for &(n, k, group, row_stride) in &[
                (17, 32, 32, 32),
                (35, 50, 32, 64),
                (64, 96, 32, 96),
                (135, 64, 32, 128),
            ] {
                let ng_in = row_stride / group;
                let raw_len = if bits == 4 { n * row_stride / 2 } else { n * row_stride };
                let raw: Vec<u8> = (0..raw_len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
                let scales: Vec<f32> = (0..n * ng_in).map(|i| 0.01 * ((i % 7) + 1) as f32).collect();
                let q_fast = Quant::from_ints(n, k, bits, group, row_stride, &raw, &scales);
                let q_ref = Quant::from_fn(
                    n,
                    k,
                    bits,
                    group,
                    |r, c| {
                        let i = r * row_stride + c;
                        if bits == 8 {
                            raw[i] as i8
                        } else {
                            let b = raw[i / 2];
                            (if i % 2 == 0 { b & 15 } else { b >> 4 }) as i8 - 8
                        }
                    },
                    |r, g| scales[r * ng_in + g],
                );
                assert_eq!(q_fast.codes(), q_ref.codes(), "codes mismatch bits={bits} n={n} k={k}");
                assert_eq!(q_fast.scales(), q_ref.scales(), "scales mismatch bits={bits} n={n} k={k}");
            }
        }
    }

    #[test]
    fn quant_gemm_all_tiers_match_scalar_including_extremes() {
        let tiers = supported_tiers();
        for bits in [4u8, 8u8] {
            for &(n, k, group) in &[(17, 50, 32), (33, 64, 32), (135, 96, 32)] {
                let q = Quant::from_fn(
                    n,
                    k,
                    bits,
                    group,
                    |r, c| {
                        if bits == 8 && (r + c) % 11 == 0 {
                            // Exercise extreme -128 weight against -127 activation (maddubs non-saturation!).
                            -128i8
                        } else if bits == 8 {
                            (((r * 37 + c * 17) % 255) as i32 - 128) as i8
                        } else {
                            (((r * 13 + c * 7) % 16) as i32 - 8) as i8
                        }
                    },
                    |r, g| 0.01 * ((r + g) % 5 + 1) as f32,
                );
                let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.15).collect();
                for &m in &[1usize, 2, 4, 5, 6, 7, 13, 70] {
                    let mut a: Vec<f32> = (0..m * k)
                        .map(|i| (i as f32 * 0.19).sin() * 1.1 + (i as f32 * 0.07).cos() * 0.4)
                        .collect();
                    // Include an all-zero row and an all-negative extreme row to test sc==0 and -127*-128.
                    if m >= 3 {
                        a[k..2 * k].fill(0.0);
                        a[2 * k..3 * k].fill(-1.0);
                    }
                    let mut ref_out = vec![0.0f32; m * n];
                    par::with_threads(4, || gemm_quant_into_x86(X86Simd::Scalar, &a, m, &q, Some(&bias), &mut ref_out));
                    for &tier in &tiers[1..] {
                        let mut got = vec![0.0f32; m * n];
                        par::with_threads(4, || gemm_quant_into_x86(tier, &a, m, &q, Some(&bias), &mut got));
                        let max_diff = ref_out
                            .iter()
                            .zip(&got)
                            .map(|(x, y)| (x - y).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-3,
                            "tier={} bits={bits} m={m} n={n} k={k} max_diff={max_diff}",
                            tier.as_str()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn f32_gemm_all_tiers_match_scalar() {
        let tiers: Vec<X86Simd> = supported_tiers()
            .into_iter()
            .filter(|t| matches!(t, X86Simd::Scalar | X86Simd::Avx2 | X86Simd::Avx512))
            .collect();
        for &(n, k) in &[(15, 9), (32, 64), (47, 73)] {
            let b_raw: Vec<f32> = (0..n * k).map(|i| ((i * 17) as f32 * 0.03).sin()).collect();
            let packed = Packed::from_rows(&b_raw, n, k);
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.2).collect();
            for &m in &[1usize, 4, 6, 8, 13, 70] {
                let a: Vec<f32> = (0..m * k).map(|i| ((i * 11) as f32 * 0.05).cos()).collect();
                let mut ref_out = vec![0.0f32; m * n];
                par::with_threads(4, || gemm_into_x86(X86Simd::Scalar, &a, m, &packed, Some(&bias), &mut ref_out));
                for &tier in &tiers[1..] {
                    let mut got = vec![0.0f32; m * n];
                    par::with_threads(4, || gemm_into_x86(tier, &a, m, &packed, Some(&bias), &mut got));
                    let max_diff = ref_out
                        .iter()
                        .zip(&got)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 1e-4,
                        "f32 tier={} m={m} n={n} k={k} max_diff={max_diff}",
                        tier.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn vectorized_activations_and_elementwise_match_scalar() {
        let tiers: Vec<X86Simd> = supported_tiers()
            .into_iter()
            .filter(|t| matches!(t, X86Simd::Scalar | X86Simd::Avx2 | X86Simd::Avx512))
            .collect();
        for &len in &[1usize, 7, 8, 15, 16, 17, 63, 71] {
            let base: Vec<f32> = (0..len)
                .map(|i| -20.0 + 40.0 * (i as f32) / (len.max(2) - 1) as f32)
                .collect();
            let aux: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).cos()).collect();
            let w: Vec<f32> = (0..len).map(|i| 0.5 + (i as f32 * 0.13).sin() * 0.4).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.21).cos() * 0.1).collect();

            for &tier in &tiers[1..] {
                // swoosh_l, swoosh_r, swash
                for &(ai, bi, asp, al, co) in &[
                    (1.0, -4.0, 1.0, -0.08, -0.035),
                    (1.0, -1.0, 1.0, -0.08, -0.313261687),
                    (4.0, -1.0, 0.25, -0.08, -0.07831542),
                ] {
                    let (mut r, mut g) = (base.clone(), base.clone());
                    swoosh_affine_inplace(X86Simd::Scalar, &mut r, ai, bi, asp, al, co);
                    swoosh_affine_inplace(tier, &mut g, ai, bi, asp, al, co);
                    let d = r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                    assert!(d < 2e-5, "swoosh tier={} len={len} diff={d}", tier.as_str());
                }

                // silu
                let (mut r, mut g) = (base.clone(), base.clone());
                silu_inplace(X86Simd::Scalar, &mut r);
                silu_inplace(tier, &mut g);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 2e-5);

                // gelu
                let (mut r, mut g) = (base.clone(), base.clone());
                gelu_inplace(X86Simd::Scalar, &mut r);
                gelu_inplace(tier, &mut g);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 2e-5);

                // softmax & log_sum_exp
                let (mut r, mut g) = (aux.clone(), aux.clone());
                softmax_inplace(X86Simd::Scalar, &mut r);
                softmax_inplace(tier, &mut g);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-5);
                let mx = aux.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!((log_sum_exp(X86Simd::Scalar, &aux, mx) - log_sum_exp(tier, &aux, mx)).abs() < 1e-5);

                // sigmoid_gate_mul & tanh_mul
                let (mut r, mut g) = (vec![0.0f32; len], vec![0.0f32; len]);
                sigmoid_gate_mul(X86Simd::Scalar, &mut r, &aux, &base);
                sigmoid_gate_mul(tier, &mut g, &aux, &base);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-5);

                tanh_mul(X86Simd::Scalar, &mut r, &base, &aux);
                tanh_mul(tier, &mut g, &base, &aux);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 2e-5);

                // layer_norm, vec_add, vec_fmadd_slice, vec_axpy
                let (mut r, mut g) = (aux.clone(), aux.clone());
                layer_norm_inplace(X86Simd::Scalar, &mut r, &w, &b, 1e-5);
                layer_norm_inplace(tier, &mut g, &w, &b, 1e-5);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-5);

                let (mut r, mut g) = (aux.clone(), aux.clone());
                vec_add(X86Simd::Scalar, &mut r, &w);
                vec_add(tier, &mut g, &w);
                assert_eq!(r, g);

                vec_fmadd_slice(X86Simd::Scalar, &mut r, &w, &b);
                vec_fmadd_slice(tier, &mut g, &w, &b);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-6);

                vec_axpy(X86Simd::Scalar, &mut r, 0.37, &w);
                vec_axpy(tier, &mut g, 0.37, &w);
                assert!(r.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-6);
            }
        }
    }

    /// INT4 GEMM throughput per tier at Zipformer-encoder shapes (`cargo test -p model --lib
    /// quant_gemm_bench -- --ignored --nocapture`). Reports achieved GMAC/s (1 vpdpbusd-ymm = 32
    /// int8 MACs), median of 5 reps of 100 iterations; 1 / 4 / 8 threads.
    #[test]
    #[ignore]
    fn quant_gemm_bench() {
        use crate::tinyasr::kernels::{Linear, Quant, Weight};
        use crate::tinyasr::par;
        use std::time::Instant;
        let tier = X86Simd::active();
        let shapes = [
            (25usize, 512usize, 2048usize),
            (50, 512, 2048),
            (25, 2048, 512),
            (25, 1024, 1536),
            (64, 1536, 512),
            (1, 512, 2048),
        ];
        let mut cases = Vec::new();
        for &(m, k, n) in &shapes {
            let q = Quant::from_fn(n, k, 4, 64, |r, c| ((r * 31 + c * 17) % 16) as i8 - 8, |_, _| 0.05);
            let lin = Linear { w: Weight::Int(q), b: None };
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32 - 48.0) * 0.05).collect();
            cases.push((m, k, n, lin, a, vec![0.0f32; m * n]));
        }
        for threads in [1usize, 4, 8] {
            for (m, k, n, lin, a, out) in cases.iter_mut() {
                let (m, k, n) = (*m, *k, *n);
                par::with_threads(threads, || lin.run_into(a, m, out)); // warm
                let iters = 100u32;
                let mut reps = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t = Instant::now();
                    par::with_threads(threads, || {
                        for _ in 0..iters {
                            lin.run_into(a, m, out);
                        }
                    });
                    reps.push(t.elapsed().as_secs_f64() / iters as f64);
                }
                reps.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let secs = reps[2];
                let gmac = (m * n * k) as f64 / secs / 1e9;
                eprintln!(
                    "simd={} threads={threads} m={m:3} k={k:4} n={n:4}: {:6.3} ms  {:6.1} GMAC/s",
                    tier.as_str(),
                    secs * 1e3,
                    gmac
                );
            }
        }
    }
}
