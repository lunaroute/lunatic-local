//! Packed weight formats and CPU GEMM/GEMV kernels.

use crate::cohere_asr::WeightFmt;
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

pub(crate) fn resolve_threads(requested: Option<&str>) -> anyhow::Result<usize> {
    let default_threads = || {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    };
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
        assert!(resolve_threads(Some("0")).is_err());
        assert_eq!(resolve_threads(Some("3")).unwrap(), 3);
        assert!(resolve_threads(None).unwrap() >= 1);
    }

    #[test]
    fn scalar_kernels_reject_non_block_multiple() {
        let r = std::panic::catch_unwind(|| packed_sizes(WeightFmt::Q4_1, 4, 33));
        assert!(r.is_err());
    }
}
