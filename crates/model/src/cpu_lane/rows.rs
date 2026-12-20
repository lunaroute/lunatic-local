use super::CpuTensor;

pub(super) fn chunk(split: u32, rows: u32, worker: u32, n: u32) -> Option<(u32, u32)> {
    let total = rows - split;
    if total == 0 || worker >= n {
        return None;
    }
    let per = total / n;
    let rem = total % n;
    let (lo_off, len) = if worker < rem {
        (worker * (per + 1), per + 1)
    } else {
        (rem * (per + 1) + (worker - rem) * per, per)
    };
    if len == 0 {
        return None;
    }
    Some((split + lo_off, split + lo_off + len))
}

/// rows [lo, hi) of one IQ4_XS tensor: the bit-gated kernel from
/// cpu_gemv (worst rel 1.088e-6 vs the GPU's own M=1 sweep).
///
/// Safety: t's pointers must be valid; rows within [split, rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq4xs_rows(t: CpuTensor, lo: u32, hi: u32, dbg: bool, write: bool) {
    unsafe {
        use std::arch::x86_64::*;
        const K_LUT: [i8; 16] = quant::ggml_tables::KVALUES_IQ4NL;
        let mask4 = _mm_set1_epi8(0xF);
        let klut = _mm_loadu_si128(K_LUT.as_ptr() as *const _);
        let bb = 128usize; // sidecar bytes per block (nibbles only)
        let n_blocks = t.blocks_per_row as usize;
        for r in lo..hi {
            let crow = (r as usize) * (n_blocks * bb);
            let prow = (r as usize) * (n_blocks * 8);
            let mut acc_f = 0f32;
            for b in 0..n_blocks {
                let u0 = u32::from_le_bytes(std::ptr::read_unaligned(
                    (t.params as *const u8).add(prow + b * 8) as *const [u8; 4],
                ));
                let u1 = u32::from_le_bytes(std::ptr::read_unaligned(
                    (t.params as *const u8).add(prow + b * 8 + 4) as *const [u8; 4],
                ));
                let d = half::f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
                let qs = (t.codes as *const u8).add(crow + b * bb);
                let sa = t.scales.add(b * 8);
                for ib in 0..8 {
                    let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF)
                        | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
                    let dl = d * (ls as f32 - 32.0);
                    let q = _mm_loadu_si128(qs.add(ib * 16) as *const _);
                    let wlo = _mm_shuffle_epi8(klut, _mm_and_si128(q, mask4));
                    let whi = _mm_shuffle_epi8(klut, _mm_and_si128(_mm_srli_epi16(q, 4), mask4));
                    let acts = t.act.add(b * 64 + ib * 8) as *const i8;
                    let a0 = _mm_loadu_si128(acts as *const _);
                    let a1 = _mm_loadu_si128(acts.add(16) as *const _);
                    let dlo =
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(wlo), _mm256_cvtepi8_epi16(a0));
                    let dhi =
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(whi), _mm256_cvtepi8_epi16(a1));
                    let v = _mm256_add_epi32(dlo, dhi);
                    let d =
                        _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                    let dot = _mm_cvtsi128_si32(d)
                        .wrapping_add(_mm_extract_epi32(d, 1))
                        .wrapping_add(_mm_extract_epi32(d, 2))
                        .wrapping_add(_mm_extract_epi32(d, 3));
                    acc_f += dl * *sa.add(ib as usize) * dot as f32;
                }
            }
            if write {
                if dbg && (r - lo) < 3 {
                    eprintln!("row {r} acc={acc_f:.4}");
                }
                *t.out.add(r as usize) = acc_f;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn iq4xs_rows(t: CpuTensor, lo: u32, hi: u32, dbg: bool, write: bool) {
    unsafe {
        use std::arch::aarch64::*;
        const K_LUT: [i8; 16] = quant::ggml_tables::KVALUES_IQ4NL;
        let mask4 = vdupq_n_u8(0x0F);
        let klut = vld1q_s8(K_LUT.as_ptr());
        let bb = 128usize;
        let n_blocks = t.blocks_per_row as usize;
        for r in lo..hi {
            let crow = (r as usize) * (n_blocks * bb);
            let prow = (r as usize) * (n_blocks * 8);
            let mut acc_f = 0f32;
            for b in 0..n_blocks {
                let u0 = u32::from_le_bytes(std::ptr::read_unaligned(
                    (t.params as *const u8).add(prow + b * 8) as *const [u8; 4],
                ));
                let u1 = u32::from_le_bytes(std::ptr::read_unaligned(
                    (t.params as *const u8).add(prow + b * 8 + 4) as *const [u8; 4],
                ));
                let d = half::f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
                let qs = (t.codes as *const u8).add(crow + b * bb);
                let sa = t.scales.add(b * 8);
                for ib in 0..8 {
                    let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF)
                        | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
                    let dl = d * (ls as f32 - 32.0);
                    let q = vld1q_u8(qs.add(ib * 16));
                    let wlo = vqtbl1q_s8(klut, vandq_u8(q, mask4));
                    let whi = vqtbl1q_s8(klut, vshrq_n_u8::<4>(q));
                    let acts = t.act.add(b * 64 + ib * 8) as *const i8;
                    let a0 = vld1q_s8(acts);
                    let a1 = vld1q_s8(acts.add(16));
                    let sum0 = vdotq_s32(vdupq_n_s32(0), wlo, a0);
                    let sum1 = vdotq_s32(sum0, whi, a1);
                    let dot = vaddvq_s32(sum1);
                    acc_f += dl * *sa.add(ib as usize) * dot as f32;
                }
            }
            if write {
                if dbg && (r - lo) < 3 {
                    eprintln!("row {r} acc={acc_f:.4}");
                }
                *t.out.add(r as usize) = acc_f;
            }
        }
    }
}
