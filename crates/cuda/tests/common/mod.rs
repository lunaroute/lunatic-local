use half::{bf16, f16};
use quant::Canonical;

/// Deterministic finite block generator (clamps embedded FP16 scale headers to normal small magnitudes so no random Inf/NaN scales occur).
pub fn finite_quant_blocks(c: Canonical, n_blocks: usize, seed: u64) -> Vec<u8> {
    let bb = c.block_bytes() as usize;
    let mut s = seed | 1;
    let mut out = vec![0u8; n_blocks * bb];
    for b in out.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_bits = f16::from_f32(0.03125).to_bits().to_le_bytes();
    let min_bits = f16::from_f32(0.015625).to_bits().to_le_bytes();
    for blk in out.chunks_exact_mut(bb) {
        match c {
            Canonical::Q8 | Canonical::Q4_0 | Canonical::Q5_0 | Canonical::Iq4Nl | Canonical::Iq4Xs
            | Canonical::Iq1S | Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S
            | Canonical::Iq3Xxs | Canonical::Iq3S => {
                blk[0..2].copy_from_slice(&scale_bits);
            }
            Canonical::Q4_1 | Canonical::Q5_1 | Canonical::Q4K | Canonical::Q5K => {
                blk[0..2].copy_from_slice(&scale_bits);
                blk[2..4].copy_from_slice(&min_bits);
            }
            Canonical::Iq1M => {
                let d_bits = f16::from_f32(0.03125).to_bits();
                for si in 0..4 {
                    let lo12 = u16::from_le_bytes([blk[48 + si * 2], blk[49 + si * 2]]) & 0x0FFF;
                    let w = lo12 | (((d_bits >> (4 * si)) & 0xF) << 12);
                    blk[48 + si * 2..50 + si * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            Canonical::Q2K => {
                blk[80..82].copy_from_slice(&scale_bits);
                blk[82..84].copy_from_slice(&min_bits);
            }
            Canonical::Q3K => {
                blk[108..110].copy_from_slice(&scale_bits);
            }
            Canonical::Q6K => {
                blk[208..210].copy_from_slice(&scale_bits);
            }
            Canonical::Nvfp4 => {
                for j in 0..4 {
                    blk[j] = (blk[j] & 0x3F).max(0x10);
                }
            }
            Canonical::Mxfp4 => {
                blk[0] = 122;
            }
            Canonical::F16 => {
                for (j, ch) in blk.chunks_exact_mut(2).enumerate() {
                    let v = (((ch[0] as usize + j * 13) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::Bf16 => {
                for (j, ch) in blk.chunks_exact_mut(2).enumerate() {
                    let v = (((ch[0] as usize + j * 17) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::F32 => {
                for (j, ch) in blk.chunks_exact_mut(4).enumerate() {
                    let v = (((ch[0] as usize + j * 19) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}
