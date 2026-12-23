//! Decoders for every canonical block format. Transliterated from
//! llama.cpp's `ggml-quants.c` so the f32 results are bit-identical: same
//! operation order, same f32 intermediates.

use crate::canonical::{segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use crate::ggml_tables::*;
use half::f16;

const QK_K: usize = 256;
const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn h(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}
#[inline]
fn u16a(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn u32a(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// 6-bit scale/min pair used by Q4_K and Q5_K.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline]
fn sgn(bit: bool) -> f32 {
    if bit { -1.0 } else { 1.0 }
}

#[inline]
pub fn ue4m3_to_fp32_half(x: u8) -> f32 {
    // Bit-identical to llama.cpp `ggml_ue4m3_to_fp32(x)` (folds the *0.5
    // compensating for doubled `KVALUES_MXFP4`).
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as u32;
    let man = (x & 0x7) as u32;
    if exp == 0 {
        (man as f32) * (1.0 / 1024.0)
    } else {
        f32::from_bits(((exp + 119) << 23) | (man << 20))
    }
}

/// Decode one OCP FP8 `E4M3FN` byte (`S1.E4.M3`, bias 7); `0x7F`/`0xFF` NaN encodings map to `0.0`.
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let exp = (b >> 3) & 0xF;
    let man = b & 0x7;
    if exp == 0xF && man == 7 {
        return 0.0;
    }
    let mag = if exp == 0 {
        (man as f32) * (1.0 / 512.0)
    } else {
        f32::from_bits(((exp as u32 + 120) << 23) | ((man as u32) << 20))
    };
    if b & 0x80 != 0 { -mag } else { mag }
}

/// Pack one contiguous `f32` row (`len % 32 == 0`) into on-disk `Q8_0` blocks (`34` bytes per 32 values).
pub fn pack_f32_to_q8_0_row(row: &[f32], dst: &mut [u8]) {
    assert_eq!(row.len() % 32, 0, "Q8_0 row length must be a multiple of 32");
    assert_eq!(dst.len(), row.len() / 32 * 34, "Q8_0 row buffer size mismatch");
    for (blk, out) in row.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_f16 = f16::from_f32(amax / 127.0);
        let d = d_f16.to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
        for (j, &v) in blk.iter().enumerate() {
            out[2 + j] = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
}

#[inline]
pub fn ue8m0_to_fp32_half(x: u8) -> f32 {
    // Bit-identical to llama.cpp `ggml_e8m0_to_fp32_half(x)` (folds the *0.5
    // compensating for doubled `KVALUES_MXFP4`).
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

pub fn dequant_block(c: Canonical, src: &[u8], y: &mut [f32]) {
    use Canonical::*;
    match c {
        F32 => {
            for (j, o) in y.iter_mut().enumerate() {
                *o = f32::from_le_bytes(src[j * 4..j * 4 + 4].try_into().unwrap());
            }
        }
        F16 => {
            for (j, o) in y.iter_mut().enumerate() {
                *o = h(src, j * 2);
            }
        }
        Bf16 => {
            for (j, o) in y.iter_mut().enumerate() {
                *o = f32::from_bits((u16a(src, j * 2) as u32) << 16);
            }
        }
        Q4_0 => {
            let d = h(src, 0);
            for j in 0..16 {
                let x0 = ((src[2 + j] & 0x0F) as i32) - 8;
                let x1 = ((src[2 + j] >> 4) as i32) - 8;
                y[j] = x0 as f32 * d;
                y[j + 16] = x1 as f32 * d;
            }
        }
        Mxfp4 => {
            let d = ue8m0_to_fp32_half(src[0]);
            for j in 0..16 {
                let x0 = KVALUES_MXFP4[(src[1 + j] & 0x0F) as usize] as f32;
                let x1 = KVALUES_MXFP4[(src[1 + j] >> 4) as usize] as f32;
                y[j] = x0 * d;
                y[j + 16] = x1 * d;
            }
        }
        Q4_1 => {
            let d = h(src, 0);
            let m = h(src, 2);
            for j in 0..16 {
                let x0 = (src[4 + j] & 0x0F) as i32;
                let x1 = (src[4 + j] >> 4) as i32;
                y[j] = x0 as f32 * d + m;
                y[j + 16] = x1 as f32 * d + m;
            }
        }
        Q5_0 => {
            let d = h(src, 0);
            let qh = u32a(src, 2);
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = (((src[6 + j] & 0x0F) as u32 | xh0) as i32) - 16;
                let x1 = (((src[6 + j] >> 4) as u32 | xh1) as i32) - 16;
                y[j] = x0 as f32 * d;
                y[j + 16] = x1 as f32 * d;
            }
        }
        Q5_1 => {
            let d = h(src, 0);
            let m = h(src, 2);
            let qh = u32a(src, 4);
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = ((src[8 + j] & 0x0F) as u32 | xh0) as i32;
                let x1 = ((src[8 + j] >> 4) as u32 | xh1) as i32;
                y[j] = x0 as f32 * d + m;
                y[j + 16] = x1 as f32 * d + m;
            }
        }
        Iq1S => {
            let d = h(src, 0);
            let qs = &src[2..34];
            for ib in 0..8 {
                let qh_ib = u16a(src, 34 + ib * 2);
                let dl = d * (2 * ((qh_ib >> 12) & 7) + 1) as f32;
                let delta = if (qh_ib & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                for l in 0..4 {
                    let idx = (qs[ib * 4 + l] as usize) | ((((qh_ib >> (3 * l)) & 7) as usize) << 8);
                    let g = IQ1S_GRID[idx].to_le_bytes();
                    let yb = &mut y[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
                    for j in 0..8 {
                        yb[j] = dl * ((g[j] as i8 as f32) + delta);
                    }
                }
            }
        }
        Iq1M => {
            let qs = &src[0..32];
            let qh = &src[32..48];
            let sc0 = u16a(src, 48);
            let sc1 = u16a(src, 50);
            let sc2 = u16a(src, 52);
            let sc3 = u16a(src, 54);
            let sc = [sc0, sc1, sc2, sc3];
            let d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
            let d = f16::from_bits(d_bits).to_f32();
            for ib in 0..8 {
                let sw = sc[ib / 2];
                let sh = 6 * (ib % 2);
                let dl1 = d * (2 * ((sw >> sh) & 7) + 1) as f32;
                let dl2 = d * (2 * ((sw >> (sh + 3)) & 7) + 1) as f32;
                let qh0 = qh[ib * 2] as usize;
                let qh1 = qh[ib * 2 + 1] as usize;
                let idx = [
                    (qs[ib * 4] as usize) | ((qh0 << 8) & 0x700),
                    (qs[ib * 4 + 1] as usize) | ((qh0 << 4) & 0x700),
                    (qs[ib * 4 + 2] as usize) | ((qh1 << 8) & 0x700),
                    (qs[ib * 4 + 3] as usize) | ((qh1 << 4) & 0x700),
                ];
                let delta = [
                    if (qh0 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if (qh0 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if (qh1 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if (qh1 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                ];
                for l in 0..4 {
                    let dl = if l < 2 { dl1 } else { dl2 };
                    let g = IQ1S_GRID[idx[l]].to_le_bytes();
                    let yb = &mut y[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
                    for j in 0..8 {
                        yb[j] = dl * ((g[j] as i8 as f32) + delta[l]);
                    }
                }
            }
        }
        Nvfp4 => {
            for s in 0..4 {
                let d = ue4m3_to_fp32_half(src[s]);
                let yb = &mut y[s * 16..s * 16 + 16];
                let qb = &src[4 + s * 8..4 + s * 8 + 8];
                for j in 0..8 {
                    let v0 = KVALUES_MXFP4[(qb[j] & 0x0F) as usize];
                    let v1 = KVALUES_MXFP4[(qb[j] >> 4) as usize];
                    yb[j] = v0 as f32 * d;
                    yb[j + 8] = v1 as f32 * d;
                }
            }
        }
        Q8 => {
            let d = h(src, 0);
            for j in 0..32 {
                *y.get_mut(j).unwrap() = d * (src[2 + j] as i8) as f32;
            }
        }

        Q2K => {
            let d = h(src, 80);
            let min = h(src, 82);
            let mut is = 0;
            let mut qo = 16;
            let mut yi = 0;
            for _ in (0..QK_K).step_by(128) {
                let mut shift = 0;
                for _ in 0..4 {
                    let sc = src[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[yi] = dl * ((src[qo + l] >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                    let sc = src[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[yi] = dl * ((src[qo + l + 16] >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                    shift += 2;
                }
                qo += 32;
            }
        }

        Q3K => {
            let d_all = h(src, 108);
            let (hm, qs, sraw) = (&src[0..32], &src[32..96], &src[96..108]);
            let mut aux = [u32a(sraw, 0), u32a(sraw, 4), u32a(sraw, 8), 0u32];
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
            aux[0] = (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4);
            aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
            let mut scales = [0i8; 16];
            for (k, a) in aux.iter().enumerate() {
                for (b, byte) in a.to_le_bytes().iter().enumerate() {
                    scales[k * 4 + b] = *byte as i8;
                }
            }

            let mut is = 0;
            let mut qo = 0;
            let mut m: u8 = 1;
            let mut yi = 0;
            for _ in (0..QK_K).step_by(128) {
                let mut shift = 0;
                for _ in 0..4 {
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let q = ((qs[qo + l] >> shift) & 3) as i32
                            - if hm[l] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * q as f32;
                        yi += 1;
                    }
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let q = ((qs[qo + l + 16] >> shift) & 3) as i32
                            - if hm[l + 16] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * q as f32;
                        yi += 1;
                    }
                    shift += 2;
                    m <<= 1;
                }
                qo += 32;
            }
        }

        Q4K => {
            let d = h(src, 0);
            let min = h(src, 2);
            let sc = &src[4..16];
            let qs = &src[16..144];
            let mut is = 0;
            let mut qo = 0;
            let mut yi = 0;
            for _ in (0..QK_K).step_by(64) {
                let (s1, m1) = scale_min_k4(is, sc);
                let (s2, m2) = scale_min_k4(is + 1, sc);
                let d1 = d * s1 as f32;
                let n1 = min * m1 as f32;
                let d2 = d * s2 as f32;
                let n2 = min * m2 as f32;
                for l in 0..32 {
                    y[yi] = d1 * (qs[qo + l] & 0xF) as f32 - n1;
                    yi += 1;
                }
                for l in 0..32 {
                    y[yi] = d2 * (qs[qo + l] >> 4) as f32 - n2;
                    yi += 1;
                }
                qo += 32;
                is += 2;
            }
        }

        Q5K => {
            let d = h(src, 0);
            let min = h(src, 2);
            let sc = &src[4..16];
            let qh = &src[16..48];
            let ql = &src[48..176];
            let mut is = 0;
            let mut qo = 0;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            let mut yi = 0;
            for _ in (0..QK_K).step_by(64) {
                let (s1, m1) = scale_min_k4(is, sc);
                let (s2, m2) = scale_min_k4(is + 1, sc);
                let d1 = d * s1 as f32;
                let n1 = min * m1 as f32;
                let d2 = d * s2 as f32;
                let n2 = min * m2 as f32;
                for l in 0..32 {
                    let q = (ql[qo + l] & 0xF) as u32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                    y[yi] = d1 * q as f32 - n1;
                    yi += 1;
                }
                for l in 0..32 {
                    let q = (ql[qo + l] >> 4) as u32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[yi] = d2 * q as f32 - n2;
                    yi += 1;
                }
                qo += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }

        Q6K => {
            let d = h(src, 208);
            let ql = &src[0..128];
            let qh = &src[128..192];
            let sc = &src[192..208];
            let mut yi = 0;
            let mut qlo = 0;
            let mut qho = 0;
            let mut sco = 0;
            for _ in (0..QK_K).step_by(128) {
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[qlo + l] & 0xF) | (((qh[qho + l]) & 3) << 4)) as i32) - 32;
                    let q2 = (((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) as i32) - 32;
                    let q3 = (((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32) - 32;
                    let q4 = (((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32) - 32;
                    y[yi + l] = d * (sc[sco + is] as i8) as f32 * q1 as f32;
                    y[yi + l + 32] = d * (sc[sco + is + 2] as i8) as f32 * q2 as f32;
                    y[yi + l + 64] = d * (sc[sco + is + 4] as i8) as f32 * q3 as f32;
                    y[yi + l + 96] = d * (sc[sco + is + 6] as i8) as f32 * q4 as f32;
                }
                yi += 128;
                qlo += 64;
                qho += 32;
                sco += 8;
            }
        }

        Iq4Nl => {
            let d = h(src, 0);
            let qs = &src[2..18];
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }

        Iq4Xs => {
            let d = h(src, 0);
            let scales_h = u16a(src, 2);
            let scales_l = &src[4..8];
            let qs = &src[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32
                    | (((scales_h >> (2 * ib)) & 3) as u32) << 4;
                let dl = d * (ls as f32 - 32.0);
                for j in 0..16 {
                    y[ib * 32 + j] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize] as f32;
                    y[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                }
            }
        }

        Iq2Xxs => {
            let d = h(src, 0);
            let qs = &src[2..66];
            let mut yi = 0;
            for ib32 in 0..8 {
                let q = &qs[8 * ib32..8 * ib32 + 8];
                let aux1 = u32a(q, 4);
                let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        y[yi + j] = db * grid[j] as f32 * sgn(signs & KMASK_IQ2XS[j] != 0);
                    }
                    yi += 8;
                }
            }
        }

        Iq2Xs => {
            let d = h(src, 0);
            let qs = &src[2..66];
            let sc = &src[66..74];
            let mut yi = 0;
            for ib32 in 0..8 {
                let db0 = d * (0.5 + (sc[ib32] & 0xF) as f32) * 0.25;
                let db1 = d * (0.5 + (sc[ib32] >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let qv = u16a(qs, 8 * ib32 + 2 * l);
                    let grid = IQ2XS_GRID[(qv & 511) as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[(qv >> 9) as usize];
                    let dl = if l < 2 { db0 } else { db1 };
                    for j in 0..8 {
                        y[yi + j] = dl * grid[j] as f32 * sgn(signs & KMASK_IQ2XS[j] != 0);
                    }
                    yi += 8;
                }
            }
        }

        Iq2S => {
            let d = h(src, 0);
            let qs_all = &src[2..66];
            let qh = &src[66..74];
            let sc = &src[74..82];
            let mut yi = 0;
            for ib32 in 0..8 {
                let db0 = d * (0.5 + (sc[ib32] & 0xF) as f32) * 0.25;
                let db1 = d * (0.5 + (sc[ib32] >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let qidx = qs_all[4 * ib32 + l] as u32
                        | ((qh[ib32] as u32) << (8 - 2 * l)) & 0x300;
                    let grid = IQ2S_GRID[qidx as usize].to_le_bytes();
                    let signs = qs_all[32 + 4 * ib32 + l];
                    let dl = if l < 2 { db0 } else { db1 };
                    for j in 0..8 {
                        y[yi + j] = dl * grid[j] as f32 * sgn(signs & KMASK_IQ2XS[j] != 0);
                    }
                    yi += 8;
                }
            }
        }

        Iq3Xxs => {
            let d = h(src, 0);
            let qs = &src[2..98];
            let ss = &qs[64..96];
            let mut yi = 0;
            for ib32 in 0..8 {
                let aux = u32a(ss, 4 * ib32);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        y[yi + j] = db * g1[j] as f32 * sgn(signs & KMASK_IQ2XS[j] != 0);
                        y[yi + j + 4] = db * g2[j] as f32 * sgn(signs & KMASK_IQ2XS[j + 4] != 0);
                    }
                    yi += 8;
                }
            }
        }

        Iq3S => {
            let d = h(src, 0);
            let qs = &src[2..66];
            let qh = &src[66..74];
            let sg = &src[74..106];
            let sc = &src[106..110];
            let mut yi = 0;
            let mut qo = 0;
            let mut so = 0;
            for hi in 0..4 {
                let db1 = d * (1 + 2 * (sc[hi] & 0xF) as i32) as f32;
                let db2 = d * (1 + 2 * (sc[hi] >> 4) as i32) as f32;
                for half in 0..2 {
                    let db = if half == 0 { db1 } else { db2 };
                    let qhb = qh[2 * hi + half] as u32;
                    for l in 0..4 {
                        let i1 = qs[qo + 2 * l] as u32 | ((qhb << (8 - 2 * l)) & 0x100);
                        let i2 = qs[qo + 2 * l + 1] as u32 | ((qhb << (7 - 2 * l)) & 0x100);
                        let g1 = IQ3S_GRID[i1 as usize].to_le_bytes();
                        let g2 = IQ3S_GRID[i2 as usize].to_le_bytes();
                        let signs = sg[so + l];
                        for j in 0..4 {
                            y[yi + j] = db * g1[j] as f32 * sgn(signs & KMASK_IQ2XS[j] != 0);
                            y[yi + j + 4] = db * g2[j] as f32 * sgn(signs & KMASK_IQ2XS[j + 4] != 0);
                        }
                        yi += 8;
                    }
                    qo += 8;
                    so += 4;
                }
            }
        }
    }
}

/// Decode `out.len()` values from `src`, block by block.
pub fn dequant_row(c: Canonical, src: &[u8], out: &mut [f32]) {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    for (i, chunk) in src.chunks_exact(bb).enumerate() {
        let lo = i * be;
        if lo + be > out.len() {
            break;
        }
        dequant_block(c, chunk, &mut out[lo..lo + be]);
    }
}

/// int8 activation quantization, one scale per 32 values (mirrors the kernels).
pub fn quantize_acts(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut scales = Vec::with_capacity(x.len().div_ceil(32));
    for (g, chunk) in x.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        scales.push(d);
        for (i, v) in chunk.iter().enumerate() {
            q[g * 32 + i] = (v * inv).round() as i8;
        }
    }
    (q, scales)
}

/// CPU reference GEMV with raw f32 activations — the yardstick for the
/// decode-then-dot kernels, which multiply dequantized weights by the
/// activation as-is.
pub fn gemv_ref_f32(
    c: Canonical,
    codes: &[u8],
    params: &[u8],
    rows: u64,
    k: u64,
    x: &[f32],
) -> Vec<f32> {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    let n_blocks = k.div_ceil(be as u64) as usize;
    let cpb: u64 = segments(c).iter().filter(|(s,_,_)| *s == STREAM_CODES).map(|(_,_,l)| *l as u64).sum();
    let ppb: u64 = segments(c).iter().filter(|(s,_,_)| *s == STREAM_PARAMS).map(|(_,_,l)| *l as u64).sum();

    let mut out = vec![0f32; rows as usize];
    let mut deq = vec![0f32; be];
    let mut block = vec![0u8; bb];
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for b in 0..n_blocks as u64 {
            let cb = (r as u64 * n_blocks as u64 + b) * cpb;
            let pb = (r as u64 * n_blocks as u64 + b) * ppb;
            let (mut co, mut po) = (0usize, 0usize);
            for (stream, start, len) in segments(c) {
                let (src, base) = if *stream == STREAM_CODES {
                    (&codes, cb as usize + co)
                } else {
                    (&params, pb as usize + po)
                };
                let seg = &src[base..base + *len as usize];
                block[*start as usize..*start as usize + *len as usize].copy_from_slice(seg);
                if *stream == STREAM_CODES { co += *len as usize } else { po += *len as usize }
            }
            dequant_block(c, &block, &mut deq);
            let av = &x[b as usize * be..b as usize * be + be];
            for i in 0..be {
                acc += deq[i] * av[i];
            }
        }
        *o = acc;
    }
    out
}

/// CPU reference GEMV: f32 weights x int8-quantized activations.
pub fn gemv_ref(
    c: Canonical,
    codes: &[u8],
    params: &[u8],
    rows: u64,
    k: u64,
    x: &[f32],
) -> Vec<f32> {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    let k = k as usize;
    let n_blocks = k.div_ceil(be);
    let (qa, sa) = quantize_acts(&x[..k]);

    // qa re-scaled back to f32 so the reference compares activation values,
    // not quantization schemes (the kernels do the same thing internally)
    let qf: Vec<f32> = qa
        .iter()
        .enumerate()
        .map(|(i, v)| *v as f32 * sa[i / 32])
        .collect();

    // the sidecar keeps codes and params in separate streams; rebuild each
    // block's on-disk byte layout so one decoder serves both layouts
    let cpb: u64 = segments(c).iter().filter(|(s,_,_)| *s == STREAM_CODES).map(|(_,_,l)| *l as u64).sum();
    let ppb: u64 = segments(c).iter().filter(|(s,_,_)| *s == STREAM_PARAMS).map(|(_,_,l)| *l as u64).sum();

    let mut out = vec![0f32; rows as usize];
    let mut deq = vec![0f32; be];
    let mut block = vec![0u8; bb];
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for b in 0..n_blocks as u64 {
            let cb = (r as u64 * n_blocks as u64 + b) * cpb;
            let pb = (r as u64 * n_blocks as u64 + b) * ppb;
            // `start` is an offset inside the on-disk block; inside each stream
            // the bytes are packed back-to-back, so track a cursor per stream
            let (mut co, mut po) = (0usize, 0usize);
            for (stream, start, len) in segments(c) {
                let (src, base) = if *stream == STREAM_CODES {
                    (&codes, cb as usize + co)
                } else {
                    (&params, pb as usize + po)
                };
                let seg = &src[base..base + *len as usize];
                block[*start as usize..*start as usize + *len as usize].copy_from_slice(seg);
                if *stream == STREAM_CODES { co += *len as usize } else { po += *len as usize }
            }
            dequant_block(c, &block, &mut deq);
            let av = &qf[b as usize * be..b as usize * be + be];
            for i in 0..be {
                acc += deq[i] * av[i];
            }
        }
        *o = acc;
    }
    out
}

#[cfg(test)]
mod fp8_e4m3_tests {
    use super::*;

    #[test]
    fn fp8_e4m3_decodes_ocp_e4m3fn_values() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // exp 7, mantissa 0
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0); // exp 1, mantissa 0
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0); // smallest subnormal
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0); // max finite
        assert_eq!(fp8_e4m3_to_f32(0x7F), 0.0); // NaN encoding
        assert_eq!(fp8_e4m3_to_f32(0xFF), 0.0);
    }

    #[test]
    fn pack_f32_to_q8_0_row_round_trips_through_decoder() {
        let row: Vec<f32> = (0..64).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let mut dst = vec![0u8; 2 * 34];
        pack_f32_to_q8_0_row(&row, &mut dst);
        let mut out = vec![0.0f32; 64];
        dequant_row(Canonical::Q8, &dst, &mut out);
        let max_err = row.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.01, "Q8_0 pack/dequant error too large: {max_err}");
    }
}
