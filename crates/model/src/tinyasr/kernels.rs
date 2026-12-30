//! Native CPU matrix & elementwise kernels for TinyASR (f32, int8, int4 group-quantized).
//! Uses explicit AArch64 NEON FMA micro-kernels on Apple Silicon and clean scalar fallback elsewhere.

use super::par;

const NR: usize = 16;
const MB: usize = 64;

/// Row-major `n x k` weights packed into panels of `NR = 16` output columns, k-major inside each panel.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>,
}

impl Packed {
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Self {
        let mut data = vec![0.0f32; n.div_ceil(NR) * k * NR];
        for j in 0..n {
            let (panel, l) = (j / NR, j % NR);
            let row = &b[j * k..(j + 1) * k];
            for (p, &v) in row.iter().enumerate() {
                data[(panel * k + p) * NR + l] = v;
            }
        }
        Self { n, k, data }
    }

    pub fn from_strided_rows(b: &[f32], n: usize, k: usize, stride: usize, col0: usize) -> Self {
        let mut data = vec![0.0f32; n.div_ceil(NR) * k * NR];
        for j in 0..n {
            let (panel, l) = (j / NR, j % NR);
            let row = &b[j * stride + col0..j * stride + col0 + k];
            for (p, &v) in row.iter().enumerate() {
                data[(panel * k + p) * NR + l] = v;
            }
        }
        Self { n, k, data }
    }

    pub fn from_cols(b: &[f32], k: usize, n: usize) -> Self {
        Self::from_strided_cols(b, k, n, n, 0)
    }

    pub fn from_strided_cols(b: &[f32], k: usize, n: usize, stride: usize, col0: usize) -> Self {
        let mut data = vec![0.0f32; n.div_ceil(NR) * k * NR];
        let np = n / NR;
        for p in 0..k {
            let row = &b[p * stride + col0..p * stride + col0 + n];
            for panel in 0..np {
                let dst = (panel * k + p) * NR;
                data[dst..dst + NR].copy_from_slice(&row[panel * NR..(panel + 1) * NR]);
            }
            let j0 = np * NR;
            if j0 < n {
                let dst = (np * k + p) * NR;
                data[dst..dst + (n - j0)].copy_from_slice(&row[j0..n]);
            }
        }
        Self { n, k, data }
    }

    #[inline]
    fn panel(&self, jp: usize) -> &[f32] {
        &self.data[jp * self.k * NR..(jp + 1) * self.k * NR]
    }
}

/// Group-quantized int4/int8 weight matrix packed in `NR = 16` output-column panels.
/// Keeps weights compact in RAM (~1/8 or ~1/4 of f32) and widens one panel at a time in L1/L2 cache.
pub struct Quant {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: usize,
    /// `[n_panels][k * NR]` for 8-bit, or `[n_panels][k * (NR/2)]` for 4-bit (low/high nibbles, offset +8).
    codes: Vec<u8>,
    /// `[n_panels][n_groups * NR]` f32 scales.
    scales: Vec<f32>,
}

impl Quant {
    pub fn from_ints(
        n: usize,
        k: usize,
        bits: u8,
        group: usize,
        row_stride: usize,
        raw: &[u8],
        scales_in: &[f32],
    ) -> Self {
        let np = n.div_ceil(NR);
        let ng = k.div_ceil(group);
        let ng_in = row_stride / group;
        let mut scales = vec![0.0f32; np * ng * NR];
        for j in 0..n {
            let (panel, l) = (j / NR, j % NR);
            for g in 0..ng {
                scales[(panel * ng + g) * NR + l] = scales_in[j * ng_in + g];
            }
        }
        let code_at = |r: usize, c: usize| -> i8 {
            let i = r * row_stride + c;
            if bits == 8 {
                raw[i] as i8
            } else {
                let b = raw[i / 2];
                (if i % 2 == 0 { b & 15 } else { b >> 4 }) as i8 - 8
            }
        };
        let codes = if bits == 8 {
            let mut out = vec![0u8; np * k * NR];
            for j in 0..n {
                let (panel, l) = (j / NR, j % NR);
                for p in 0..k {
                    out[(panel * k + p) * NR + l] = code_at(j, p) as u8;
                }
            }
            out
        } else {
            let mut out = vec![0u8; np * k * (NR / 2)];
            for panel in 0..np {
                let j0 = panel * NR;
                for p in 0..k {
                    let dst = (panel * k + p) * (NR / 2);
                    for pair in 0..(NR / 2) {
                        let lo = if j0 + 2 * pair < n {
                            (code_at(j0 + 2 * pair, p) + 8) as u8
                        } else {
                            8
                        };
                        let hi = if j0 + 2 * pair + 1 < n {
                            (code_at(j0 + 2 * pair + 1, p) + 8) as u8
                        } else {
                            8
                        };
                        out[dst + pair] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                    }
                }
            }
            out
        };
        Self { n, k, bits, group, codes, scales }
    }

    /// Widen panel `jp` into `scratch` (`k * NR` f32s).
    fn widen_panel(&self, jp: usize, scratch: &mut [f32]) {
        let k = self.k;
        let group = self.group;
        let ng = k.div_ceil(group);
        let sc_base = jp * ng * NR;
        if self.bits == 8 {
            let c_base = jp * k * NR;
            for p in 0..k {
                let g = p / group;
                let sc = &self.scales[sc_base + g * NR..sc_base + (g + 1) * NR];
                let cc = &self.codes[c_base + p * NR..c_base + (p + 1) * NR];
                let dst = &mut scratch[p * NR..(p + 1) * NR];
                for l in 0..NR {
                    dst[l] = (cc[l] as i8) as f32 * sc[l];
                }
            }
        } else {
            let c_base = jp * k * (NR / 2);
            for p in 0..k {
                let g = p / group;
                let sc = &self.scales[sc_base + g * NR..sc_base + (g + 1) * NR];
                let cc = &self.codes[c_base + p * (NR / 2)..c_base + (p + 1) * (NR / 2)];
                let dst = &mut scratch[p * NR..(p + 1) * NR];
                for pair in 0..(NR / 2) {
                    let b = cc[pair];
                    let lo = ((b & 0x0f) as i32 - 8) as f32;
                    let hi = ((b >> 4) as i32 - 8) as f32;
                    dst[2 * pair] = lo * sc[2 * pair];
                    dst[2 * pair + 1] = hi * sc[2 * pair + 1];
                }
            }
        }
    }
}

pub enum Weight {
    F32(Packed),
    Int(Quant),
}

pub struct Linear {
    pub w: Weight,
    pub b: Option<Vec<f32>>,
}

impl Linear {
    pub fn n(&self) -> usize {
        match &self.w {
            Weight::F32(p) => p.n,
            Weight::Int(q) => q.n,
        }
    }

    pub fn k(&self) -> usize {
        match &self.w {
            Weight::F32(p) => p.k,
            Weight::Int(q) => q.k,
        }
    }

    pub fn run(&self, a: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * self.n()];
        self.run_into(a, m, &mut out);
        out
    }

    pub fn run_into(&self, a: &[f32], m: usize, out: &mut [f32]) {
        match &self.w {
            Weight::F32(p) => gemm_into(a, m, p, self.b.as_deref(), out),
            Weight::Int(q) => gemm_quant_into(a, m, q, self.b.as_deref(), out),
        }
    }
}

/// `out (m x n) = a (m x k) * B (+ bias)`.
pub fn gemm(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; m * b.n];
    gemm_into(a, m, b, bias, &mut out);
    out
}

pub fn gemm_into(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n, b.k);
    debug_assert!(a.len() >= m * k && out.len() == m * n);
    if m == 0 || n == 0 {
        return;
    }
    let work = m * n * k;
    par::par_chunks_mut(out, MB * n, work, |bi, ob| {
        let r0 = bi * MB;
        let rm = ob.len() / n;
        let ab = &a[r0 * k..(r0 + rm) * k];
        let np = n.div_ceil(NR);
        for jp in 0..np {
            let panel = b.panel(jp);
            let j0 = jp * NR;
            let cols = (n - j0).min(NR);
            let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
            gemm_block(ab, rm, k, panel, ob, n, j0, cols, b_slice);
        }
    });
}

fn gemm_quant_into(a: &[f32], m: usize, b: &Quant, bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n, b.k);
    debug_assert!(a.len() >= m * k && out.len() == m * n);
    if m == 0 || n == 0 {
        return;
    }
    let work = m * n * k;
    par::par_chunks_mut(out, MB * n, work, |bi, ob| {
        let r0 = bi * MB;
        let rm = ob.len() / n;
        let ab = &a[r0 * k..(r0 + rm) * k];
        let np = n.div_ceil(NR);
        let mut scratch = vec![0.0f32; k * NR];
        for jp in 0..np {
            b.widen_panel(jp, &mut scratch);
            let j0 = jp * NR;
            let cols = (n - j0).min(NR);
            let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
            gemm_block(ab, rm, k, &scratch, ob, n, j0, cols, b_slice);
        }
    });
}

fn gemm_block(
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
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon_4x16(&a[r * k..], k, panel, &mut acc);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for p in 0..k {
                let bp = &panel[p * NR..(p + 1) * NR];
                for rr in 0..4 {
                    let av = a[(r + rr) * k + p];
                    for l in 0..NR {
                        acc[rr][l] += av * bp[l];
                    }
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
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon_1x16(&a[r * k..(r + 1) * k], panel, &mut acc);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let ar = &a[r * k..(r + 1) * k];
            for p in 0..k {
                let av = ar[p];
                let bp = &panel[p * NR..(p + 1) * NR];
                for l in 0..NR {
                    acc[l] += av * bp[l];
                }
            }
        }
        ob[r * n + j0..r * n + j0 + cols].copy_from_slice(&acc[..cols]);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_4x16(a: &[f32], k: usize, panel: &[f32], acc: &mut [[f32; NR]; 4]) {
    use core::arch::aarch64::*;
    unsafe {
        let mut c00 = vld1q_f32(acc[0].as_ptr());
        let mut c01 = vld1q_f32(acc[0].as_ptr().add(4));
        let mut c02 = vld1q_f32(acc[0].as_ptr().add(8));
        let mut c03 = vld1q_f32(acc[0].as_ptr().add(12));

        let mut c10 = vld1q_f32(acc[1].as_ptr());
        let mut c11 = vld1q_f32(acc[1].as_ptr().add(4));
        let mut c12 = vld1q_f32(acc[1].as_ptr().add(8));
        let mut c13 = vld1q_f32(acc[1].as_ptr().add(12));

        let mut c20 = vld1q_f32(acc[2].as_ptr());
        let mut c21 = vld1q_f32(acc[2].as_ptr().add(4));
        let mut c22 = vld1q_f32(acc[2].as_ptr().add(8));
        let mut c23 = vld1q_f32(acc[2].as_ptr().add(12));

        let mut c30 = vld1q_f32(acc[3].as_ptr());
        let mut c31 = vld1q_f32(acc[3].as_ptr().add(4));
        let mut c32 = vld1q_f32(acc[3].as_ptr().add(8));
        let mut c33 = vld1q_f32(acc[3].as_ptr().add(12));

        let a0 = a.as_ptr();
        let a1 = a0.add(k);
        let a2 = a1.add(k);
        let a3 = a2.add(k);
        let mut bp = panel.as_ptr();

        for p in 0..k {
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            let b3 = vld1q_f32(bp.add(12));
            bp = bp.add(NR);

            let v0 = vdupq_n_f32(*a0.add(p));
            c00 = vfmaq_f32(c00, b0, v0);
            c01 = vfmaq_f32(c01, b1, v0);
            c02 = vfmaq_f32(c02, b2, v0);
            c03 = vfmaq_f32(c03, b3, v0);

            let v1 = vdupq_n_f32(*a1.add(p));
            c10 = vfmaq_f32(c10, b0, v1);
            c11 = vfmaq_f32(c11, b1, v1);
            c12 = vfmaq_f32(c12, b2, v1);
            c13 = vfmaq_f32(c13, b3, v1);

            let v2 = vdupq_n_f32(*a2.add(p));
            c20 = vfmaq_f32(c20, b0, v2);
            c21 = vfmaq_f32(c21, b1, v2);
            c22 = vfmaq_f32(c22, b2, v2);
            c23 = vfmaq_f32(c23, b3, v2);

            let v3 = vdupq_n_f32(*a3.add(p));
            c30 = vfmaq_f32(c30, b0, v3);
            c31 = vfmaq_f32(c31, b1, v3);
            c32 = vfmaq_f32(c32, b2, v3);
            c33 = vfmaq_f32(c33, b3, v3);
        }

        vst1q_f32(acc[0].as_mut_ptr(), c00);
        vst1q_f32(acc[0].as_mut_ptr().add(4), c01);
        vst1q_f32(acc[0].as_mut_ptr().add(8), c02);
        vst1q_f32(acc[0].as_mut_ptr().add(12), c03);

        vst1q_f32(acc[1].as_mut_ptr(), c10);
        vst1q_f32(acc[1].as_mut_ptr().add(4), c11);
        vst1q_f32(acc[1].as_mut_ptr().add(8), c12);
        vst1q_f32(acc[1].as_mut_ptr().add(12), c13);

        vst1q_f32(acc[2].as_mut_ptr(), c20);
        vst1q_f32(acc[2].as_mut_ptr().add(4), c21);
        vst1q_f32(acc[2].as_mut_ptr().add(8), c22);
        vst1q_f32(acc[2].as_mut_ptr().add(12), c23);

        vst1q_f32(acc[3].as_mut_ptr(), c30);
        vst1q_f32(acc[3].as_mut_ptr().add(4), c31);
        vst1q_f32(acc[3].as_mut_ptr().add(8), c32);
        vst1q_f32(acc[3].as_mut_ptr().add(12), c33);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_1x16(a: &[f32], panel: &[f32], acc: &mut [f32; NR]) {
    use core::arch::aarch64::*;
    unsafe {
        let mut c0 = vld1q_f32(acc.as_ptr());
        let mut c1 = vld1q_f32(acc.as_ptr().add(4));
        let mut c2 = vld1q_f32(acc.as_ptr().add(8));
        let mut c3 = vld1q_f32(acc.as_ptr().add(12));
        let mut bp = panel.as_ptr();
        for &av in a {
            let v = vdupq_n_f32(av);
            c0 = vfmaq_f32(c0, vld1q_f32(bp), v);
            c1 = vfmaq_f32(c1, vld1q_f32(bp.add(4)), v);
            c2 = vfmaq_f32(c2, vld1q_f32(bp.add(8)), v);
            c3 = vfmaq_f32(c3, vld1q_f32(bp.add(12)), v);
            bp = bp.add(NR);
        }
        vst1q_f32(acc.as_mut_ptr(), c0);
        vst1q_f32(acc.as_mut_ptr().add(4), c1);
        vst1q_f32(acc.as_mut_ptr().add(8), c2);
        vst1q_f32(acc.as_mut_ptr().add(12), c3);
    }
}

/// `out[i, j] = dot(q[i * q_stride + q_off .. + d], k[j * k_stride + k_off .. + d])`.
pub fn gemm_attn_qk(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    m: usize,
    n: usize,
    d: usize,
    out: &mut [f32],
) {
    let kb = Packed::from_strided_rows(k, n, d, k_stride, k_off);
    let mut qa = vec![0.0f32; m * d];
    for i in 0..m {
        qa[i * d..(i + 1) * d].copy_from_slice(&q[i * q_stride + q_off..i * q_stride + q_off + d]);
    }
    gemm_into(&qa, m, &kb, None, out);
}

/// `out[i * out_stride + out_off .. + d] = sum_j w[i, j] * v[j * v_stride + v_off .. + d]`.
pub fn gemm_attn_wv(
    w: &[f32],
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    m: usize,
    n: usize,
    d: usize,
    out: &mut [f32],
    out_stride: usize,
    out_off: usize,
) {
    let vb = Packed::from_strided_cols(v, n, d, v_stride, v_off);
    let tmp = gemm(w, m, &vb, None);
    for i in 0..m {
        out[i * out_stride + out_off..i * out_stride + out_off + d]
            .copy_from_slice(&tmp[i * d..(i + 1) * d]);
    }
}

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    x.exp()
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

#[inline(always)]
pub fn ln(x: f32) -> f32 {
    x.ln()
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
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

pub fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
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

pub fn gelu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let t = *v;
        *v = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
    }
}
