//! Packed weight formats and CPU GEMM/GEMV kernels.

use crate::cohere_asr::WeightFmt;
use crate::cohere_asr_cpu::pool::Pool;
use half::{bf16, f16};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdPath {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdPath {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

impl SimdPath {
    pub fn detect_best() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx512;
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    pub fn resolve(requested: Option<&str>) -> anyhow::Result<Self> {
        let Some(requested) = requested else {
            return Ok(Self::detect_best());
        };
        let low = requested.trim().to_ascii_lowercase();
        if low.is_empty() || low == "auto" {
            return Ok(Self::detect_best());
        }
        let path = match low.as_str() {
            "scalar" => Self::Scalar,
            "avx2" => Self::Avx2,
            "avx512" => Self::Avx512,
            other => anyhow::bail!(
                "unknown LUNATIC_ASR_SIMD value '{other}' (expected auto, scalar, avx2, avx512)"
            ),
        };
        #[cfg(target_arch = "x86_64")]
        {
            let available = match path {
                Self::Scalar => true,
                Self::Avx2 => {
                    std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                        && std::is_x86_feature_detected!("f16c")
                }
                Self::Avx512 => {
                    std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512dq")
                        && std::is_x86_feature_detected!("avx512vl")
                        && std::is_x86_feature_detected!("f16c")
                }
            };
            anyhow::ensure!(
                available,
                "LUNATIC_ASR_SIMD={} requested but this CPU lacks the required SIMD features",
                path.as_str()
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            anyhow::ensure!(
                path == Self::Scalar,
                "LUNATIC_ASR_SIMD={} requested but only scalar is available on {}",
                path.as_str(),
                std::env::consts::ARCH
            );
        }
        Ok(path)
    }
}

pub fn default_thread_count() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut phys = 0u64;
            let mut have_phys = false;
            for line in text.lines() {
                if line.starts_with("physical id") {
                    if let Some((_, v)) = line.split_once(':') {
                        phys = v.trim().parse().unwrap_or(0);
                        have_phys = true;
                    }
                } else if line.starts_with("core id") {
                    if let Some((_, v)) = line.split_once(':') {
                        let core = v.trim().parse().unwrap_or(0);
                        cores.insert((phys, core));
                    }
                }
            }
            if have_phys && !cores.is_empty() {
                return (cores.len() as usize).max(1).min(logical);
            }
        }
    }
    logical
}

pub(crate) fn resolve_threads(requested: Option<&str>) -> anyhow::Result<usize> {
    let default_threads = default_thread_count;
    let Some(requested) = requested else {
        return Ok(default_threads());
    };
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Ok(default_threads());
    }
    let n: usize = trimmed
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid LUNATIC_ASR_THREADS value '{requested}'"))?;
    anyhow::ensure!(n > 0, "LUNATIC_ASR_THREADS must be >= 1");
    Ok(n)
}

#[derive(Clone, Debug)]
pub(crate) struct PackedMat {
    pub codes: Vec<u8>,
    pub params: Vec<u8>,
    pub rows: usize,
    pub k: usize,
    pub fmt: WeightFmt,
}

pub(crate) fn packed_sizes(fmt: WeightFmt, rows: usize, k: usize) -> (usize, usize) {
    assert!(k % 32 == 0, "k must be a multiple of 32, got {k}");
    match fmt {
        WeightFmt::Q4_0 => (rows * (k / 2), rows * (k / 16)),
        WeightFmt::Q4_1 => (rows * (k / 2), rows * (k / 8)),
        WeightFmt::Q5_0 => (rows * (k / 2), rows * (k * 3 / 16)),
        WeightFmt::Q8_0 => (rows * k, rows * (k / 16)),
        WeightFmt::F16 | WeightFmt::Bf16 => (rows * k * 2, 0),
    }
}

fn read_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

pub(crate) fn dequant_block_scalar(
    fmt: WeightFmt,
    codes: &[u8],
    params: &[u8],
    block: usize,
    out: &mut [f32; 32],
) {
    match fmt {
        WeightFmt::Q4_0 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as f32;
                let hi = (c[j] >> 4) as f32;
                out[j] = (lo - 8.0) * d;
                out[j + 16] = (hi - 8.0) * d;
            }
        }
        WeightFmt::Q4_1 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 4)).to_f32();
            let m = f16::from_bits(read_u16(params, block * 4 + 2)).to_f32();
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as f32;
                let hi = (c[j] >> 4) as f32;
                out[j] = lo * d + m;
                out[j + 16] = hi * d + m;
            }
        }
        WeightFmt::Q5_0 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 6)).to_f32();
            let qh = read_u16(params, block * 6 + 2) as u32
                | ((read_u16(params, block * 6 + 4) as u32) << 16);
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as u32;
                let hi = (c[j] >> 4) as u32;
                let lo = (lo | (((qh >> j) & 1) << 4)) as f32 - 16.0;
                let hi = (hi | (((qh >> (j + 16)) & 1) << 4)) as f32 - 16.0;
                out[j] = lo * d;
                out[j + 16] = hi * d;
            }
        }
        WeightFmt::Q8_0 => {
            let c = &codes[block * 32..block * 32 + 32];
            let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
            for j in 0..32 {
                out[j] = c[j] as i8 as f32 * d;
            }
        }
        WeightFmt::F16 => {
            let c = &codes[block * 64..block * 64 + 64];
            for j in 0..32 {
                out[j] = f16::from_bits(read_u16(c, j * 2)).to_f32();
            }
        }
        WeightFmt::Bf16 => {
            let c = &codes[block * 64..block * 64 + 64];
            for j in 0..32 {
                out[j] = bf16::from_bits(read_u16(c, j * 2)).to_f32();
            }
        }
    }
}

pub(crate) fn gemm_scalar(mat: &PackedMat, x: &[f32], m: usize, y: &mut [f32]) {
    let (rows, k) = (mat.rows, mat.k);
    assert_eq!(x.len(), m * k);
    assert_eq!(y.len(), m * rows);
    let nb = k / 32;
    let mut block = [0.0f32; 32];
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for b in 0..nb {
                dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block);
                for j in 0..32 {
                    acc += block[j] * xt[b * 32 + j];
                }
            }
            y[t * rows + r] = acc;
        }
    }
}

pub(crate) fn gemv_scalar(mat: &PackedMat, x: &[f32], y: &mut [f32]) {
    let (rows, k) = (mat.rows, mat.k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), rows);
    let nb = k / 32;
    let mut block = [0.0f32; 32];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block);
            for j in 0..32 {
                acc += block[j] * x[b * 32 + j];
            }
        }
        y[r] = acc;
    }
}

#[allow(dead_code)]
pub(crate) fn dequant_block(
    fmt: WeightFmt,
    codes: &[u8],
    params: &[u8],
    block: usize,
    out: &mut [f32; 32],
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => dequant_block_scalar(fmt, codes, params, block, out),
        SimdPath::Avx2 => unsafe { x86::dequant_block_avx2(fmt, codes, params, block, out) },
        SimdPath::Avx512 => unsafe { x86::dequant_block_avx512(fmt, codes, params, block, out) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = path;
        dequant_block_scalar(fmt, codes, params, block, out);
    }
}

pub(crate) fn gemm(
    mat: &PackedMat,
    x: &[f32],
    m: usize,
    y: &mut [f32],
    path: SimdPath,
    pool: &Pool,
) {
    if m == 0 {
        return;
    }
    if m == 1 {
        gemv(mat, &x[..mat.k], y, path, pool);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => gemm_scalar(mat, x, m, y),
        SimdPath::Avx2 => unsafe { x86::gemm_avx2(mat, x, m, y, pool) },
        SimdPath::Avx512 => unsafe { x86::gemm_avx512(mat, x, m, y, pool) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (path, pool);
        gemm_scalar(mat, x, m, y);
    }
}

pub(crate) fn gemv(
    mat: &PackedMat,
    x: &[f32],
    y: &mut [f32],
    path: SimdPath,
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => gemv_scalar(mat, x, y),
        SimdPath::Avx2 => unsafe { x86::gemv_avx2(mat, x, y, pool) },
        SimdPath::Avx512 => unsafe { x86::gemv_avx512(mat, x, y, pool) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (path, pool);
        gemv_scalar(mat, x, y);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    struct SyncPtr<T>(*mut T);
    unsafe impl<T> Send for SyncPtr<T> {}
    unsafe impl<T> Sync for SyncPtr<T> {}
    impl<T> SyncPtr<T> {
        #[inline]
        unsafe fn write(self, idx: usize, value: T) {
            unsafe { *self.0.add(idx) = value };
        }
    }
    impl SyncPtr<f32> {
        unsafe fn copy_block(self, off: usize, block: &[f32; 32]) {
            unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), self.0.add(off), 32) };
        }
        unsafe fn at(self, idx: usize) -> *const f32 {
            unsafe { self.0.add(idx) as *const f32 }
        }
    }

    const NR: usize = 16;

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn nibbles16(
        bytes: __m128i,
        scale: __m256,
        offset: __m256,
        out: *mut f32,
    ) {
        let b0 = _mm256_cvtepu8_epi32(bytes);
        let b1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes));
        let f0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(b0), scale), offset);
        let f1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(b1), scale), offset);
        unsafe {
            _mm256_storeu_ps(out, f0);
            _mm256_storeu_ps(out.add(8), f1);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dequant_block_avx2(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        block: usize,
        out: &mut [f32; 32],
    ) {
        let dst = out.as_mut_ptr();
        match fmt {
            WeightFmt::Q4_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
                let dv = _mm256_set1_ps(d);
                let off = _mm256_set1_ps(-8.0 * d);
                unsafe {
                    nibbles16(lo, dv, off, dst);
                    nibbles16(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q4_1 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = f16::from_bits(read_u16(params, block * 4)).to_f32();
                let m = f16::from_bits(read_u16(params, block * 4 + 2)).to_f32();
                let dv = _mm256_set1_ps(d);
                let mv = _mm256_set1_ps(m);
                unsafe {
                    nibbles16(lo, dv, mv, dst);
                    nibbles16(hi, dv, mv, dst.add(16));
                }
            }
            WeightFmt::Q5_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let d = f16::from_bits(read_u16(params, block * 6)).to_f32();
                let qh = read_u16(params, block * 6 + 2) as u32
                    | ((read_u16(params, block * 6 + 4) as u32) << 16);
                let mut hi_lo = [0u8; 16];
                let mut hi_hi = [0u8; 16];
                for j in 0..16 {
                    if (qh >> j) & 1 != 0 {
                        hi_lo[j] = 16;
                    }
                    if (qh >> (j + 16)) & 1 != 0 {
                        hi_hi[j] = 16;
                    }
                }
                let hlo = unsafe { _mm_loadu_si128(hi_lo.as_ptr() as *const __m128i) };
                let hhi = unsafe { _mm_loadu_si128(hi_hi.as_ptr() as *const __m128i) };
                let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                let dv = _mm256_set1_ps(d);
                let off = _mm256_set1_ps(-16.0 * d);
                unsafe {
                    nibbles16(lo, dv, off, dst);
                    nibbles16(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q8_0 => {
                let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
                let dv = _mm256_set1_ps(d);
                let src = unsafe { codes.as_ptr().add(block * 32) };
                for g in 0..4 {
                    let b = unsafe {
                        _mm_loadl_epi64(src.add(g * 8) as *const __m128i)
                    };
                    let v = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                        dv,
                    );
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
            WeightFmt::F16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..4 {
                    let bits = unsafe {
                        _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                    };
                    let v = _mm256_cvtph_ps(bits);
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
            WeightFmt::Bf16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..4 {
                    let bits = unsafe {
                        _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                    };
                    let i32v = _mm256_cvtepu16_epi32(bits);
                    let v = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32v));
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    unsafe fn nibbles16_512(
        bytes: __m128i,
        scale: __m512,
        offset: __m512,
        out: *mut f32,
    ) {
        let i = _mm512_cvtepu8_epi32(bytes);
        let f = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(i), scale), offset);
        unsafe { _mm512_storeu_ps(out, f) };
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub(super) unsafe fn dequant_block_avx512(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        block: usize,
        out: &mut [f32; 32],
    ) {
        let dst = out.as_mut_ptr();
        match fmt {
            WeightFmt::Q4_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
                let dv = _mm512_set1_ps(d);
                let off = _mm512_set1_ps(-8.0 * d);
                unsafe {
                    nibbles16_512(lo, dv, off, dst);
                    nibbles16_512(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q4_1 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = f16::from_bits(read_u16(params, block * 4)).to_f32();
                let m = f16::from_bits(read_u16(params, block * 4 + 2)).to_f32();
                let dv = _mm512_set1_ps(d);
                let mv = _mm512_set1_ps(m);
                unsafe {
                    nibbles16_512(lo, dv, mv, dst);
                    nibbles16_512(hi, dv, mv, dst.add(16));
                }
            }
            WeightFmt::Q5_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let d = f16::from_bits(read_u16(params, block * 6)).to_f32();
                let qh = read_u16(params, block * 6 + 2) as u32
                    | ((read_u16(params, block * 6 + 4) as u32) << 16);
                let mut hi_lo = [0u8; 16];
                let mut hi_hi = [0u8; 16];
                for j in 0..16 {
                    if (qh >> j) & 1 != 0 {
                        hi_lo[j] = 16;
                    }
                    if (qh >> (j + 16)) & 1 != 0 {
                        hi_hi[j] = 16;
                    }
                }
                let hlo = unsafe { _mm_loadu_si128(hi_lo.as_ptr() as *const __m128i) };
                let hhi = unsafe { _mm_loadu_si128(hi_hi.as_ptr() as *const __m128i) };
                let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                let dv = _mm512_set1_ps(d);
                let off = _mm512_set1_ps(-16.0 * d);
                unsafe {
                    nibbles16_512(lo, dv, off, dst);
                    nibbles16_512(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q8_0 => {
                let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
                let dv = _mm512_set1_ps(d);
                let src = unsafe { codes.as_ptr().add(block * 32) };
                for g in 0..2 {
                    let b = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                    let v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), dv);
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
            WeightFmt::F16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..2 {
                    let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                    let v = _mm512_cvtph_ps(bits);
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
            WeightFmt::Bf16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..2 {
                    let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let v = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s = _mm_add_ps(s, sh);
        let sh = _mm_shuffle_ps::<0x55>(s, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemm_avx2(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let mut wbuf = vec![0.0f32; rows * k];
        let wptr = SyncPtr(wbuf.as_mut_ptr());
        let next = AtomicUsize::new(0);
        pool.run(&|_worker| loop {
            let r = next.fetch_add(1, Ordering::Relaxed);
            if r >= rows {
                break;
            }
            let mut block = [0.0f32; 32];
            for b in 0..nb {
                unsafe {
                    dequant_block_avx2(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block)
                };
                unsafe { wptr.copy_block(r * k + b * 32, &block) };
            }
        });

        let m_blocks = m.div_ceil(64);
        let row_tiles = rows.div_ceil(NR);
        let total_tiles = m_blocks * row_tiles;
        let next = AtomicUsize::new(0);
        let yptr = SyncPtr(y.as_mut_ptr());
        pool.run(&|_worker| loop {
            let tile = next.fetch_add(1, Ordering::Relaxed);
            if tile >= total_tiles {
                break;
            }
            let mb = tile / row_tiles;
            let rt = tile % row_tiles;
            let m_start = mb * 64;
            let m_end = (m_start + 64).min(m);
            let r0 = rt * NR;
            let r1 = (r0 + NR).min(rows);
            let mut m0 = m_start;
            while m0 < m_end {
            let vm_end = (m0 + 4).min(m_end);
            if vm_end - m0 == 4 {
                let x0 = unsafe { x.as_ptr().add(m0 * k) };
                let x1 = unsafe { x.as_ptr().add((m0 + 1) * k) };
                let x2 = unsafe { x.as_ptr().add((m0 + 2) * k) };
                let x3 = unsafe { x.as_ptr().add((m0 + 3) * k) };
                let mut r = r0;
                while r + 3 <= r1 {
                    let w0 = unsafe { wptr.at(r * k) };
                    let w1 = unsafe { wptr.at((r + 1) * k) };
                    let w2 = unsafe { wptr.at((r + 2) * k) };
                    let mut a00 = _mm256_setzero_ps();
                    let mut a01 = _mm256_setzero_ps();
                    let mut a02 = _mm256_setzero_ps();
                    let mut a10 = _mm256_setzero_ps();
                    let mut a11 = _mm256_setzero_ps();
                    let mut a12 = _mm256_setzero_ps();
                    let mut a20 = _mm256_setzero_ps();
                    let mut a21 = _mm256_setzero_ps();
                    let mut a22 = _mm256_setzero_ps();
                    let mut a30 = _mm256_setzero_ps();
                    let mut a31 = _mm256_setzero_ps();
                    let mut a32 = _mm256_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv0 = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                        let wv1 = unsafe { _mm256_loadu_ps(w1.add(kk)) };
                        let wv2 = unsafe { _mm256_loadu_ps(w2.add(kk)) };
                        let xv = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                        a00 = _mm256_fmadd_ps(wv0, xv, a00);
                        a01 = _mm256_fmadd_ps(wv1, xv, a01);
                        a02 = _mm256_fmadd_ps(wv2, xv, a02);
                        let xv = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                        a10 = _mm256_fmadd_ps(wv0, xv, a10);
                        a11 = _mm256_fmadd_ps(wv1, xv, a11);
                        a12 = _mm256_fmadd_ps(wv2, xv, a12);
                        let xv = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                        a20 = _mm256_fmadd_ps(wv0, xv, a20);
                        a21 = _mm256_fmadd_ps(wv1, xv, a21);
                        a22 = _mm256_fmadd_ps(wv2, xv, a22);
                        let xv = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                        a30 = _mm256_fmadd_ps(wv0, xv, a30);
                        a31 = _mm256_fmadd_ps(wv1, xv, a31);
                        a32 = _mm256_fmadd_ps(wv2, xv, a32);
                        kk += 8;
                    }
                    let vals = [
                        [unsafe { hsum256(a00) }, unsafe { hsum256(a01) }, unsafe { hsum256(a02) }],
                        [unsafe { hsum256(a10) }, unsafe { hsum256(a11) }, unsafe { hsum256(a12) }],
                        [unsafe { hsum256(a20) }, unsafe { hsum256(a21) }, unsafe { hsum256(a22) }],
                        [unsafe { hsum256(a30) }, unsafe { hsum256(a31) }, unsafe { hsum256(a32) }],
                    ];
                    for (ti, row) in vals.into_iter().enumerate() {
                        for (ri, v) in row.into_iter().enumerate() {
                            unsafe { yptr.write((m0 + ti) * rows + r + ri, v) };
                        }
                    }
                    r += 3;
                }
                while r < r1 {
                    let w0 = unsafe { wptr.at(r * k) };
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                        let xv = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                        a0 = _mm256_fmadd_ps(wv, xv, a0);
                        let xv = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                        a1 = _mm256_fmadd_ps(wv, xv, a1);
                        let xv = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                        a2 = _mm256_fmadd_ps(wv, xv, a2);
                        let xv = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                        a3 = _mm256_fmadd_ps(wv, xv, a3);
                        kk += 8;
                    }
                    for (ti, val) in [
                        unsafe { hsum256(a0) },
                        unsafe { hsum256(a1) },
                        unsafe { hsum256(a2) },
                        unsafe { hsum256(a3) },
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        unsafe { yptr.write((m0 + ti) * rows + r, val) };
                    }
                    r += 1;
                }
            } else {
                let vm = vm_end - m0;
                for ti in 0..vm {
                    let xrow = unsafe { x.as_ptr().add((m0 + ti) * k) };
                    for r in r0..r1 {
                        let wrow = unsafe { wptr.at(r * k) };
                        let mut acc = _mm256_setzero_ps();
                        let mut kk = 0usize;
                        while kk < k {
                            let wv = unsafe { _mm256_loadu_ps(wrow.add(kk)) };
                            let xv = unsafe { _mm256_loadu_ps(xrow.add(kk)) };
                            acc = _mm256_fmadd_ps(wv, xv, acc);
                            kk += 8;
                        }
                        let val = unsafe { hsum256(acc) };
                        unsafe { yptr.write((m0 + ti) * rows + r, val) };
                    }
                }
            }
            m0 += 4;
            }
        });
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub(super) unsafe fn gemm_avx512(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let mut wbuf = vec![0.0f32; rows * k];
        let wptr = SyncPtr(wbuf.as_mut_ptr());
        let next = AtomicUsize::new(0);
        pool.run(&|_worker| loop {
            let r = next.fetch_add(1, Ordering::Relaxed);
            if r >= rows {
                break;
            }
            let mut block = [0.0f32; 32];
            for b in 0..nb {
                unsafe {
                    dequant_block_avx512(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block)
                };
                unsafe { wptr.copy_block(r * k + b * 32, &block) };
            }
        });

        let m_blocks = m.div_ceil(64);
        let row_tiles = rows.div_ceil(NR);
        let total_tiles = m_blocks * row_tiles;
        let next = AtomicUsize::new(0);
        let yptr = SyncPtr(y.as_mut_ptr());
        pool.run(&|_worker| loop {
            let tile = next.fetch_add(1, Ordering::Relaxed);
            if tile >= total_tiles {
                break;
            }
            let mb = tile / row_tiles;
            let rt = tile % row_tiles;
            let m_start = mb * 64;
            let m_end = (m_start + 64).min(m);
            let r0 = rt * NR;
            let r1 = (r0 + NR).min(rows);
            let mut m0 = m_start;
            while m0 < m_end {
            let vm_end = (m0 + 4).min(m_end);
            if vm_end - m0 == 4 {
                let x0 = unsafe { x.as_ptr().add(m0 * k) };
                let x1 = unsafe { x.as_ptr().add((m0 + 1) * k) };
                let x2 = unsafe { x.as_ptr().add((m0 + 2) * k) };
                let x3 = unsafe { x.as_ptr().add((m0 + 3) * k) };
                let mut r = r0;
                while r + 4 <= r1 {
                    let w0 = unsafe { wptr.at(r * k) };
                    let w1 = unsafe { wptr.at((r + 1) * k) };
                    let w2 = unsafe { wptr.at((r + 2) * k) };
                    let w3 = unsafe { wptr.at((r + 3) * k) };
                    let mut a00 = _mm512_setzero_ps();
                    let mut a01 = _mm512_setzero_ps();
                    let mut a02 = _mm512_setzero_ps();
                    let mut a03 = _mm512_setzero_ps();
                    let mut a10 = _mm512_setzero_ps();
                    let mut a11 = _mm512_setzero_ps();
                    let mut a12 = _mm512_setzero_ps();
                    let mut a13 = _mm512_setzero_ps();
                    let mut a20 = _mm512_setzero_ps();
                    let mut a21 = _mm512_setzero_ps();
                    let mut a22 = _mm512_setzero_ps();
                    let mut a23 = _mm512_setzero_ps();
                    let mut a30 = _mm512_setzero_ps();
                    let mut a31 = _mm512_setzero_ps();
                    let mut a32 = _mm512_setzero_ps();
                    let mut a33 = _mm512_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv0 = unsafe { _mm512_loadu_ps(w0.add(kk)) };
                        let wv1 = unsafe { _mm512_loadu_ps(w1.add(kk)) };
                        let wv2 = unsafe { _mm512_loadu_ps(w2.add(kk)) };
                        let wv3 = unsafe { _mm512_loadu_ps(w3.add(kk)) };
                        let xv = unsafe { _mm512_loadu_ps(x0.add(kk)) };
                        a00 = _mm512_fmadd_ps(wv0, xv, a00);
                        a01 = _mm512_fmadd_ps(wv1, xv, a01);
                        a02 = _mm512_fmadd_ps(wv2, xv, a02);
                        a03 = _mm512_fmadd_ps(wv3, xv, a03);
                        let xv = unsafe { _mm512_loadu_ps(x1.add(kk)) };
                        a10 = _mm512_fmadd_ps(wv0, xv, a10);
                        a11 = _mm512_fmadd_ps(wv1, xv, a11);
                        a12 = _mm512_fmadd_ps(wv2, xv, a12);
                        a13 = _mm512_fmadd_ps(wv3, xv, a13);
                        let xv = unsafe { _mm512_loadu_ps(x2.add(kk)) };
                        a20 = _mm512_fmadd_ps(wv0, xv, a20);
                        a21 = _mm512_fmadd_ps(wv1, xv, a21);
                        a22 = _mm512_fmadd_ps(wv2, xv, a22);
                        a23 = _mm512_fmadd_ps(wv3, xv, a23);
                        let xv = unsafe { _mm512_loadu_ps(x3.add(kk)) };
                        a30 = _mm512_fmadd_ps(wv0, xv, a30);
                        a31 = _mm512_fmadd_ps(wv1, xv, a31);
                        a32 = _mm512_fmadd_ps(wv2, xv, a32);
                        a33 = _mm512_fmadd_ps(wv3, xv, a33);
                        kk += 16;
                    }
                    let vals = [
                        [_mm512_reduce_add_ps(a00), _mm512_reduce_add_ps(a01), _mm512_reduce_add_ps(a02), _mm512_reduce_add_ps(a03)],
                        [_mm512_reduce_add_ps(a10), _mm512_reduce_add_ps(a11), _mm512_reduce_add_ps(a12), _mm512_reduce_add_ps(a13)],
                        [_mm512_reduce_add_ps(a20), _mm512_reduce_add_ps(a21), _mm512_reduce_add_ps(a22), _mm512_reduce_add_ps(a23)],
                        [_mm512_reduce_add_ps(a30), _mm512_reduce_add_ps(a31), _mm512_reduce_add_ps(a32), _mm512_reduce_add_ps(a33)],
                    ];
                    for (ti, row) in vals.into_iter().enumerate() {
                        for (ri, v) in row.into_iter().enumerate() {
                            unsafe { yptr.write((m0 + ti) * rows + r + ri, v) };
                        }
                    }
                    r += 4;
                }
                while r < r1 {
                    let w0 = unsafe { wptr.at(r * k) };
                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut a2 = _mm512_setzero_ps();
                    let mut a3 = _mm512_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv = unsafe { _mm512_loadu_ps(w0.add(kk)) };
                        let xv = unsafe { _mm512_loadu_ps(x0.add(kk)) };
                        a0 = _mm512_fmadd_ps(wv, xv, a0);
                        let xv = unsafe { _mm512_loadu_ps(x1.add(kk)) };
                        a1 = _mm512_fmadd_ps(wv, xv, a1);
                        let xv = unsafe { _mm512_loadu_ps(x2.add(kk)) };
                        a2 = _mm512_fmadd_ps(wv, xv, a2);
                        let xv = unsafe { _mm512_loadu_ps(x3.add(kk)) };
                        a3 = _mm512_fmadd_ps(wv, xv, a3);
                        kk += 16;
                    }
                    for (ti, val) in [
                        _mm512_reduce_add_ps(a0),
                        _mm512_reduce_add_ps(a1),
                        _mm512_reduce_add_ps(a2),
                        _mm512_reduce_add_ps(a3),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        unsafe { yptr.write((m0 + ti) * rows + r, val) };
                    }
                    r += 1;
                }
            } else {
                let vm = vm_end - m0;
                for ti in 0..vm {
                    let xrow = unsafe { x.as_ptr().add((m0 + ti) * k) };
                    for r in r0..r1 {
                        let wrow = unsafe { wptr.at(r * k) };
                        let mut acc = _mm512_setzero_ps();
                        let mut kk = 0usize;
                        while kk < k {
                            let wv = unsafe { _mm512_loadu_ps(wrow.add(kk)) };
                            let xv = unsafe { _mm512_loadu_ps(xrow.add(kk)) };
                            acc = _mm512_fmadd_ps(wv, xv, acc);
                            kk += 16;
                        }
                        let val = _mm512_reduce_add_ps(acc);
                        unsafe { yptr.write((m0 + ti) * rows + r, val) };
                    }
                }
            }
            m0 += 4;
            }
        });
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gemv_row_avx2(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r: usize,
        nb: usize,
        x: *const f32,
    ) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for kb in 0..nb {
                    let q = unsafe {
                        _mm_loadu_si128(
                            codes.as_ptr().add((r * nb + kb) * 16) as *const __m128i
                        )
                    };
                    let lo = _mm_and_si128(q, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)));
                    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                    let f3 =
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)));
                    let (w0, w1, w2, w3) = if fmt == WeightFmt::Q4_0 {
                        let d = f16::from_bits(read_u16(params, (r * nb + kb) * 2)).to_f32();
                        let dv = _mm256_set1_ps(d);
                        let off = _mm256_set1_ps(-8.0 * d);
                        (
                            _mm256_fmadd_ps(f0, dv, off),
                            _mm256_fmadd_ps(f1, dv, off),
                            _mm256_fmadd_ps(f2, dv, off),
                            _mm256_fmadd_ps(f3, dv, off),
                        )
                    } else {
                        let d = f16::from_bits(read_u16(params, (r * nb + kb) * 4)).to_f32();
                        let m =
                            f16::from_bits(read_u16(params, (r * nb + kb) * 4 + 2)).to_f32();
                        let dv = _mm256_set1_ps(d);
                        let mv = _mm256_set1_ps(m);
                        (
                            _mm256_fmadd_ps(f0, dv, mv),
                            _mm256_fmadd_ps(f1, dv, mv),
                            _mm256_fmadd_ps(f2, dv, mv),
                            _mm256_fmadd_ps(f3, dv, mv),
                        )
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let x0 = unsafe { _mm256_loadu_ps(xb) };
                    let x1 = unsafe { _mm256_loadu_ps(xb.add(8)) };
                    let x2 = unsafe { _mm256_loadu_ps(xb.add(16)) };
                    let x3 = unsafe { _mm256_loadu_ps(xb.add(24)) };
                    acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                    acc1 = _mm256_fmadd_ps(w1, x1, acc1);
                    acc2 = _mm256_fmadd_ps(w2, x2, acc2);
                    acc3 = _mm256_fmadd_ps(w3, x3, acc3);
                }
            }
            WeightFmt::Q5_0 => {
                let mut w = [0.0f32; 32];
                for kb in 0..nb {
                    unsafe {
                        dequant_block_avx2(fmt, codes, params, r * nb + kb, &mut w)
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr()) };
                    let xv = unsafe { _mm256_loadu_ps(xb) };
                    acc0 = _mm256_fmadd_ps(wv, xv, acc0);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(8)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(8)) };
                    acc1 = _mm256_fmadd_ps(wv, xv, acc1);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(16)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(16)) };
                    acc2 = _mm256_fmadd_ps(wv, xv, acc2);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(24)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(24)) };
                    acc3 = _mm256_fmadd_ps(wv, xv, acc3);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let d = f16::from_bits(read_u16(params, (r * nb + kb) * 2)).to_f32();
                    let dv = _mm256_set1_ps(d);
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 32) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let b = unsafe { _mm_loadl_epi64(src.add(g * 8) as *const __m128i) };
                        let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), dv);
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let bits = unsafe {
                            _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                        };
                        let f = _mm256_cvtph_ps(bits);
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
            WeightFmt::Bf16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let bits = unsafe {
                            _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                        };
                        let i32v = _mm256_cvtepu16_epi32(bits);
                        let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32v));
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        unsafe { hsum256(s) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_avx2(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        let rows = mat.rows;
        let nb = mat.k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            for r in lo..hi {
                let val = unsafe {
                    gemv_row_avx2(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                };
                unsafe { yptr.write(r, val) };
            }
        });
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    unsafe fn gemv_row_avx512(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r: usize,
        nb: usize,
        x: *const f32,
    ) -> f32 {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for kb in 0..nb {
                    let q = unsafe {
                        _mm_loadu_si128(
                            codes.as_ptr().add((r * nb + kb) * 16) as *const __m128i
                        )
                    };
                    let lo = _mm_and_si128(q, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                    let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo));
                    let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi));
                    let (w0, w1) = if fmt == WeightFmt::Q4_0 {
                        let d = f16::from_bits(read_u16(params, (r * nb + kb) * 2)).to_f32();
                        let dv = _mm512_set1_ps(d);
                        let off = _mm512_set1_ps(-8.0 * d);
                        (
                            _mm512_fmadd_ps(f0, dv, off),
                            _mm512_fmadd_ps(f1, dv, off),
                        )
                    } else {
                        let d = f16::from_bits(read_u16(params, (r * nb + kb) * 4)).to_f32();
                        let m =
                            f16::from_bits(read_u16(params, (r * nb + kb) * 4 + 2)).to_f32();
                        let dv = _mm512_set1_ps(d);
                        let mv = _mm512_set1_ps(m);
                        (
                            _mm512_fmadd_ps(f0, dv, mv),
                            _mm512_fmadd_ps(f1, dv, mv),
                        )
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let x0 = unsafe { _mm512_loadu_ps(xb) };
                    let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc0 = _mm512_fmadd_ps(w0, x0, acc0);
                    acc1 = _mm512_fmadd_ps(w1, x1, acc1);
                }
            }
            WeightFmt::Q5_0 => {
                let mut w = [0.0f32; 32];
                for kb in 0..nb {
                    unsafe { dequant_block_avx512(fmt, codes, params, r * nb + kb, &mut w) };
                    let xb = unsafe { x.add(kb * 32) };
                    let wv = unsafe { _mm512_loadu_ps(w.as_ptr()) };
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(wv, xv, acc0);
                    let wv = unsafe { _mm512_loadu_ps(w.as_ptr().add(16)) };
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(wv, xv, acc1);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let d = f16::from_bits(read_u16(params, (r * nb + kb) * 2)).to_f32();
                    let dv = _mm512_set1_ps(d);
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 32) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..2 {
                        let b = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                        let f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), dv);
                        let xv = unsafe { _mm512_loadu_ps(xb.add(g * 16)) };
                        if g == 0 {
                            acc0 = _mm512_fmadd_ps(f, xv, acc0);
                        } else {
                            acc1 = _mm512_fmadd_ps(f, xv, acc1);
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    let bits = unsafe { _mm256_loadu_si256(src as *const __m256i) };
                    let f = _mm512_cvtph_ps(bits);
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(f, xv, acc0);
                    let bits = unsafe { _mm256_loadu_si256(src.add(32) as *const __m256i) };
                    let f = _mm512_cvtph_ps(bits);
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(f, xv, acc1);
                }
            }
            WeightFmt::Bf16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    let bits = unsafe { _mm256_loadu_si256(src as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let f = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(f, xv, acc0);
                    let bits = unsafe { _mm256_loadu_si256(src.add(32) as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let f = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(f, xv, acc1);
                }
            }
        }
        _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub(super) unsafe fn gemv_avx512(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        let rows = mat.rows;
        let nb = mat.k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            for r in lo..hi {
                let val = unsafe {
                    gemv_row_avx512(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                };
                unsafe { yptr.write(r, val) };
            }
        });
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohere_asr::{
        quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows,
    };
    use half::{bf16, f16};

    fn dequant_naive(mat: &PackedMat, row: usize, k: usize) -> Vec<f32> {
        let nb = k / 32;
        let mut out = vec![0.0f32; k];
        for b in 0..nb {
            let mut block = [0.0f32; 32];
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, row * nb + b, &mut block);
            out[b * 32..(b + 1) * 32].copy_from_slice(&block);
        }
        out
    }

    fn bytes_from_f32_weights(data: &[f32], fmt: WeightFmt) -> Vec<u8> {
        match fmt {
            WeightFmt::F16 => data
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            WeightFmt::Bf16 => data
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn packed_sizes_match_existing_quantizers() {
        let (rows, k) = (5usize, 64usize);
        let data: Vec<f32> = (0..rows * k)
            .map(|i| ((i as f32) * 0.37).sin() * 1.7)
            .collect();
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
        ] {
            let (codes, params) = match fmt {
                WeightFmt::Q4_0 => {
                    let (c, p) = quantize_q4_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q4_1 => {
                    let (c, p) = quantize_q4_1_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q5_0 => {
                    let (c, p) = quantize_q5_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q8_0 => {
                    let (c, p) = quantize_q8_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                _ => unreachable!(),
            };
            let (a, b) = packed_sizes(fmt, rows, k);
            assert_eq!(a, codes.len(), "{fmt:?} codes size");
            assert_eq!(b, params.len(), "{fmt:?} params size");
        }
        assert_eq!(packed_sizes(WeightFmt::F16, rows, k), (rows * k * 2, 0));
        assert_eq!(packed_sizes(WeightFmt::Bf16, rows, k), (rows * k * 2, 0));
    }

    #[test]
    fn scalar_dequant_matches_ggml_formula() {
        // Q4_0 and Q4_1 share nibble packing: low nibble = weight j, high nibble = weight j+16.
        let q0: Vec<u8> = (0..16).map(|j| j as u8).collect();
        let q1: Vec<u8> = (0..16).map(|j| ((j + 5) % 16) as u8).collect();
        let mut codes = vec![0u8; 16];
        for j in 0..16 {
            codes[j] = q0[j] | (q1[j] << 4);
        }

        let d = f16::from_f32(0.5);
        let params = d.to_bits().to_le_bytes().to_vec();
        let mut out = [0.0f32; 32];
        dequant_block_scalar(WeightFmt::Q4_0, &codes, &params, 0, &mut out);
        for j in 0..16 {
            assert!((out[j] - (q0[j] as f32 - 8.0) * 0.5).abs() < 1e-6, "q4_0 lo {j}");
            assert!((out[j + 16] - (q1[j] as f32 - 8.0) * 0.5).abs() < 1e-6, "q4_0 hi {j}");
        }

        let d41 = f16::from_f32(0.25);
        let m41 = f16::from_f32(-1.0);
        let mut params41 = Vec::new();
        params41.extend_from_slice(&d41.to_bits().to_le_bytes());
        params41.extend_from_slice(&m41.to_bits().to_le_bytes());
        dequant_block_scalar(WeightFmt::Q4_1, &codes, &params41, 0, &mut out);
        for j in 0..16 {
            assert!((out[j] - (q0[j] as f32 * 0.25 - 1.0)).abs() < 1e-6, "q4_1 lo {j}");
            assert!((out[j + 16] - (q1[j] as f32 * 0.25 - 1.0)).abs() < 1e-6, "q4_1 hi {j}");
        }

        // Q5_0: low nibbles plus one high bit per weight from qh, signed range -16..15.
        let lo0: Vec<u8> = (0..16).map(|j| (j % 16) as u8).collect();
        let lo1: Vec<u8> = (0..16).map(|j| ((j + 3) % 16) as u8).collect();
        let hi0: Vec<u8> = (0..16).map(|j| (j % 2) as u8).collect();
        let hi1: Vec<u8> = (0..16).map(|j| ((j + 1) % 2) as u8).collect();
        let mut codes50 = vec![0u8; 16];
        let mut qh = 0u32;
        for j in 0..16 {
            codes50[j] = lo0[j] | (lo1[j] << 4);
            qh |= (hi0[j] as u32) << j;
            qh |= (hi1[j] as u32) << (j + 16);
        }
        let d50 = f16::from_f32(0.125);
        let mut params50 = Vec::new();
        params50.extend_from_slice(&d50.to_bits().to_le_bytes());
        params50.extend_from_slice(&((qh & 0xFFFF) as u16).to_le_bytes());
        params50.extend_from_slice(&((qh >> 16) as u16).to_le_bytes());
        dequant_block_scalar(WeightFmt::Q5_0, &codes50, &params50, 0, &mut out);
        for j in 0..16 {
            let e0 = (lo0[j] as f32 + 16.0 * hi0[j] as f32 - 16.0) * 0.125;
            let e1 = (lo1[j] as f32 + 16.0 * hi1[j] as f32 - 16.0) * 0.125;
            assert!((out[j] - e0).abs() < 1e-6, "q5_0 lo {j}");
            assert!((out[j + 16] - e1).abs() < 1e-6, "q5_0 hi {j}");
        }

        let q8: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();
        let codes8: Vec<u8> = q8.iter().map(|&v| v as u8).collect();
        let d8 = f16::from_f32(0.5);
        let params8 = d8.to_bits().to_le_bytes().to_vec();
        dequant_block_scalar(WeightFmt::Q8_0, &codes8, &params8, 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - q8[i] as f32 * 0.5).abs() < 1e-6, "q8_0 {i}");
        }

        let vals16: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.0).collect();
        let bits16 = bytes_from_f32_weights(&vals16, WeightFmt::F16);
        dequant_block_scalar(WeightFmt::F16, &bits16, &[], 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - vals16[i]).abs() < 1e-3, "f16 {i}");
        }
        let bitsbf = bytes_from_f32_weights(&vals16, WeightFmt::Bf16);
        dequant_block_scalar(WeightFmt::Bf16, &bitsbf, &[], 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - vals16[i]).abs() < 0.02, "bf16 {i}");
        }
    }

    #[test]
    fn scalar_gemm_and_gemv_match_naive_dot() {
        let (rows, k, m) = (9usize, 96usize, 3usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 64.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) / 48.0)
            .collect();
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let (codes, params) = match fmt {
                WeightFmt::Q4_0 => {
                    let (c, p) = quantize_q4_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q4_1 => {
                    let (c, p) = quantize_q4_1_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q5_0 => {
                    let (c, p) = quantize_q5_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q8_0 => {
                    let (c, p) = quantize_q8_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::F16 | WeightFmt::Bf16 => (bytes_from_f32_weights(&w, fmt), Vec::new()),
            };
            let mat = PackedMat { codes, params, rows, k, fmt };
            let mut y = vec![0.0f32; m * rows];
            gemm_scalar(&mat, &x, m, &mut y);
            for t in 0..m {
                for r in 0..rows {
                    let row = dequant_naive(&mat, r, k);
                    let mut expect = 0.0f64;
                    for j in 0..k {
                        expect += row[j] as f64 * x[t * k + j] as f64;
                    }
                    let tol = 1e-3 * expect.abs().max(1.0);
                    assert!(
                        (y[t * rows + r] as f64 - expect).abs() <= tol,
                        "{fmt:?} gemm t={t} r={r}: got {} expect {expect}",
                        y[t * rows + r]
                    );
                }
            }
            let mut y1 = vec![0.0f32; rows];
            gemv_scalar(&mat, &x[..k], &mut y1);
            for r in 0..rows {
                assert!(
                    (y1[r] - y[r]).abs() < 1e-5,
                    "{fmt:?} gemv != gemm row 0 at r={r}: {} vs {}",
                    y1[r],
                    y[r]
                );
            }
        }
    }

    #[test]
    fn resolve_simd_and_threads_parse() {
        assert_eq!(SimdPath::resolve(Some("scalar")).unwrap(), SimdPath::Scalar);
        assert!(SimdPath::resolve(Some("bogus")).is_err());
        assert_eq!(SimdPath::resolve(None).unwrap(), SimdPath::detect_best());
        #[cfg(target_arch = "x86_64")]
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("f16c"))
        {
            assert!(SimdPath::resolve(Some("avx512")).is_err());
        }
        assert!(resolve_threads(Some("0")).is_err());
        assert_eq!(resolve_threads(Some("3")).unwrap(), 3);
        assert!(resolve_threads(None).unwrap() >= 1);
        assert_eq!(resolve_threads(None).unwrap(), default_thread_count());
    }

    fn make_mat_for_test(fmt: WeightFmt, rows: usize, k: usize, data: &[f32]) -> PackedMat {
        match fmt {
            WeightFmt::Q4_0 => {
                let (c, p) = quantize_q4_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q4_1 => {
                let (c, p) = quantize_q4_1_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q5_0 => {
                let (c, p) = quantize_q5_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q8_0 => {
                let (c, p) = quantize_q8_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::F16 | WeightFmt::Bf16 => {
                PackedMat { codes: bytes_from_f32_weights(data, fmt), params: Vec::new(), rows, k, fmt }
            }
        }
    }

    #[test]
    fn dequant_block_simd_matches_scalar() {
        let rows = 1usize;
        let k = 64usize;
        let data: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 29 + 7) % 53) as f32 / 53.0 - 0.45) * 1.3)
            .collect();
        let paths: Vec<SimdPath> = {
            let mut v = vec![SimdPath::Scalar];
            if SimdPath::resolve(Some("avx2")).is_ok() {
                v.push(SimdPath::Avx2);
            }
            if SimdPath::resolve(Some("avx512")).is_ok() {
                v.push(SimdPath::Avx512);
            }
            v
        };
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let mat = make_mat_for_test(fmt, rows, k, &data);
            let mut expected = [0.0f32; 32];
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, 0, &mut expected);
            for path in &paths {
                let mut got = [0.0f32; 32];
                dequant_block(fmt, &mat.codes, &mat.params, 0, &mut got, *path);
                for i in 0..32 {
                    assert!(
                        (got[i] - expected[i]).abs() < 1e-6,
                        "{fmt:?} {path:?} idx {i}: {} vs {}",
                        got[i],
                        expected[i]
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_gemv_simd_match_scalar() {
        use crate::cohere_asr_cpu::pool::Pool;
        let (rows, k) = (33usize, 96usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 41 + 17) % 113) as f32 - 56.0) / 80.0)
            .collect();
        let max_m = 17usize;
        let x: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 59 + 3) % 103) as f32 - 51.0) / 70.0)
            .collect();
        let pool = Pool::new(4).unwrap();
        let mut paths = vec![SimdPath::Scalar];
        if SimdPath::resolve(Some("avx2")).is_ok() {
            paths.push(SimdPath::Avx2);
        }
        if SimdPath::resolve(Some("avx512")).is_ok() {
            paths.push(SimdPath::Avx512);
        }
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let mat = make_mat_for_test(fmt, rows, k, &w);
            for m in [1usize, 3, 17] {
                let mut expected = vec![0.0f32; m * rows];
                gemm_scalar(&mat, &x[..m * k], m, &mut expected);
                let mut expected_v = vec![0.0f32; rows];
                gemv_scalar(&mat, &x[..k], &mut expected_v);
                for path in &paths {
                    let mut got = vec![0.0f32; m * rows];
                    gemm(&mat, &x[..m * k], m, &mut got, *path, &pool);
                    for i in 0..got.len() {
                        let tol = 1e-3 * expected[i].abs().max(1.0);
                        assert!(
                            (got[i] - expected[i]).abs() <= tol,
                            "{fmt:?} {path:?} m={m} idx={i}: {} vs {}",
                            got[i],
                            expected[i]
                        );
                    }
                    let mut got_v = vec![0.0f32; rows];
                    gemv(&mat, &x[..k], &mut got_v, *path, &pool);
                    for i in 0..rows {
                        let tol = 1e-3 * expected_v[i].abs().max(1.0);
                        assert!(
                            (got_v[i] - expected_v[i]).abs() <= tol,
                            "{fmt:?} {path:?} gemv idx={i}: {} vs {}",
                            got_v[i],
                            expected_v[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_dispatch_uses_pool_threads_safely() {
        use crate::cohere_asr_cpu::pool::Pool;
        let (rows, k, m) = (33usize, 96usize, 17usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) / 70.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 31 + 9) % 83) as f32 - 41.0) / 60.0)
            .collect();
        let mat = make_mat_for_test(WeightFmt::Q4_1, rows, k, &w);
        let mut expected = vec![0.0f32; m * rows];
        gemm_scalar(&mat, &x, m, &mut expected);
        let mut expected_v = vec![0.0f32; rows];
        gemv_scalar(&mat, &x[..k], &mut expected_v);
        let pool = Pool::new(4).unwrap();
        let path = if SimdPath::resolve(Some("avx2")).is_ok() {
            SimdPath::Avx2
        } else {
            SimdPath::Scalar
        };
        for _ in 0..5 {
            let mut y = vec![0.0f32; m * rows];
            gemm(&mat, &x, m, &mut y, path, &pool);
            for i in 0..y.len() {
                assert!((y[i] - expected[i]).abs() < 1e-3 * expected[i].abs().max(1.0));
            }
            let mut yv = vec![0.0f32; rows];
            gemv(&mat, &x[..k], &mut yv, path, &pool);
            for i in 0..rows {
                assert!((yv[i] - expected_v[i]).abs() < 1e-3 * expected_v[i].abs().max(1.0));
            }
        }
    }

    #[test]
    fn scalar_kernels_reject_non_block_multiple() {
        let r = std::panic::catch_unwind(|| packed_sizes(WeightFmt::Q4_1, 4, 33));
        assert!(r.is_err());
    }
}
