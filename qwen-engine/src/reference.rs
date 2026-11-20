//! CPU reference implementation of the IQ4_XS GEMV, used to validate the GPU kernel.

const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Dequantize one IQ4_XS block (136 bytes, 256 values) into `y`.
pub fn dequant_block(block: &[u8], y: &mut [f32]) {
    let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = [block[4], block[5], block[6], block[7]];
    let qs = &block[8..136];

    for ib in 0..8usize {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
            | (((scales_h >> (2 * ib)) & 3) as u32) << 4;
        let dl = d * (ls as f32 - 32.0);
        for j in 0..16usize {
            let b = qs[ib * 16 + j];
            y[ib * 32 + j] = dl * IQ4NL[(b & 0xf) as usize] as f32;
            y[ib * 32 + j + 16] = dl * IQ4NL[(b >> 4) as usize] as f32;
        }
    }
}

/// Reference GEMV: f32 weights x int8-quantized activations (per-32 group).
pub fn gemv_iq4xs_ref(weights: &[u8], acts: &[f32], rows: u32, k: u32) -> Vec<f32> {
    let n_blocks = (k / 256) as usize;
    let n_sub = (k / 32) as usize;

    // same quantization scheme as the shader
    let mut q = vec![0f32; k as usize];
    for g in 0..n_sub {
        let group = &acts[g * 32..g * 32 + 32];
        let amax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let d = amax / 127.0;
        for (i, v) in group.iter().enumerate() {
            q[g * 32 + i] = (v * inv).round() * d;
        }
    }

    let mut out = vec![0f32; rows as usize];
    let mut deq = vec![0f32; 256];
    for r in 0..rows as usize {
        let mut acc = 0f32;
        for b in 0..n_blocks {
            let off = (r * n_blocks + b) * 136;
            dequant_block(&weights[off..off + 136], &mut deq);
            let a = &q[b * 256..(b + 1) * 256];
            for i in 0..256 {
                acc += deq[i] * a[i];
            }
        }
        out[r] = acc;
    }
    out
}
