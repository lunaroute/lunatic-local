//! Native CPU matrix & elementwise kernels for TinyASR (f32, int8, int4 group-quantized).
//! - On Apple Silicon (AArch64): INT4/INT8 quantized GEMMs use hardware `i8mm` (`vmmlaq_s32`, M2–M5)
//!   and `dotprod` (`vdotq_s32`, M1–M5); F32 GEMMs use 4x16 NEON `vfmaq_f32` micro-kernels.
//! - On x86_64: runtime-dispatched AVX-512 VNNI -> AVX-512 -> AVX2+AVX-VNNI -> AVX2+FMA -> scalar
//!   fallback (`x86.rs`) over 16-column × 8-K panels, honoring `LUNATIC_ASR_SIMD` / `LUNATIC_ASR_VNNI`.

use super::par;
#[cfg(target_arch = "x86_64")]
use super::x86::{self, X86Simd, NR_Q};

pub(crate) const NR: usize = 16;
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

/// Group-quantized INT4/INT8 weight matrix packed in **4-output-column × 8-K** tiles
/// (`[n_blocks_4][ng][g_k8][4 cols][8 K]`) for direct AArch64 `i8mm` (`vmmlaq_s32`) and
/// `dotprod` (`vdotq_s32`) consumption.
pub struct Quant {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: usize,
    /// Padded group length (multiple of 8) and padded total K (`ng * g_pad`).
    g_pad: usize,
    ng: usize,
    /// For 8-bit: `[nb4][ng][g_pad / 8][32]` signed bytes (`[col0: 8B, col1: 8B, col2: 8B, col3: 8B]`).
    /// For 4-bit: `[nb4][ng][g_pad / 8][16]` packed nibbles (low nibbles = first 16B = cols 0..2,
    /// high nibbles = next 16B = cols 2..4, each stored with +8 offset).
    codes: Vec<u8>,
    /// `[nb4][ng][4]` f32 scales.
    scales: Vec<f32>,
}

impl Quant {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn ng(&self) -> usize { self.ng }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn g_pad(&self) -> usize { self.g_pad }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn codes(&self) -> &[u8] { &self.codes }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn scales(&self) -> &[f32] { &self.scales }

    #[cfg(target_arch = "x86_64")]
    pub fn from_fn(
        n: usize,
        k: usize,
        bits: u8,
        group: usize,
        code_at: impl Fn(usize, usize) -> i8,
        scale_at: impl Fn(usize, usize) -> f32,
    ) -> Self {
        let nb16 = n.div_ceil(NR_Q);
        let ng = k.div_ceil(group);
        let g_pad = group.div_ceil(8) * 8;
        let g_k8 = g_pad / 8;

        let mut scales = vec![0.0f32; nb16 * ng * NR_Q];
        for j in 0..n {
            let (jb, l) = (j / NR_Q, j % NR_Q);
            for g in 0..ng {
                scales[(jb * ng + g) * NR_Q + l] = scale_at(j, g);
            }
        }

        let tile_bytes = if bits == 8 { 128 } else { 64 };
        let fill_byte = if bits == 8 { 0u8 } else { 0x88u8 };
        let mut codes = vec![fill_byte; nb16 * ng * g_k8 * tile_bytes];
        for jb in 0..nb16 {
            let j0 = jb * NR_Q;
            let cols = (n - j0).min(NR_Q);
            for g in 0..ng {
                let k_base = g * group;
                let k_end = (k_base + group).min(k);
                for kb in 0..g_k8 {
                    let off = ((jb * ng + g) * g_k8 + kb) * tile_bytes;
                    let c_start = k_base + kb * 8;
                    for l in 0..cols {
                        let j = j0 + l;
                        let dst_l = off + l * 4;
                        if bits == 8 {
                            for p in 0..4 {
                                let c0 = c_start + p;
                                if c0 < k_end {
                                    codes[dst_l + p] = code_at(j, c0) as u8;
                                }
                                let c1 = c_start + 4 + p;
                                if c1 < k_end {
                                    codes[dst_l + 64 + p] = code_at(j, c1) as u8;
                                }
                            }
                        } else {
                            for p in 0..4 {
                                let c0 = c_start + p;
                                let lo = if c0 < k_end {
                                    ((code_at(j, c0) as i32 + 8) as u8) & 0x0f
                                } else {
                                    8
                                };
                                let c1 = c_start + 4 + p;
                                let hi = if c1 < k_end {
                                    ((code_at(j, c1) as i32 + 8) as u8) & 0x0f
                                } else {
                                    8
                                };
                                codes[dst_l + p] = lo | (hi << 4);
                            }
                        }
                    }
                }
            }
        }

        Self {
            n,
            k,
            bits,
            group,
            g_pad,
            ng,
            codes,
            scales,
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn from_fn(
        n: usize,
        k: usize,
        bits: u8,
        group: usize,
        code_at: impl Fn(usize, usize) -> i8,
        scale_at: impl Fn(usize, usize) -> f32,
    ) -> Self {
        let nb4 = n.div_ceil(4);
        let ng = k.div_ceil(group);
        let g_pad = group.div_ceil(8) * 8;
        let g_k8 = g_pad / 8;

        let mut scales = vec![0.0f32; nb4 * ng * 4];
        for j in 0..n {
            let (jb, l) = (j / 4, j % 4);
            for g in 0..ng {
                scales[(jb * ng + g) * 4 + l] = scale_at(j, g);
            }
        }

        let tile_bytes = if bits == 8 { 32 } else { 16 };
        let mut codes = vec![0u8; nb4 * ng * g_k8 * tile_bytes];
        for jb in 0..nb4 {
            let j0 = jb * 4;
            for g in 0..ng {
                let k_base = g * group;
                let k_end = (k_base + group).min(k);
                for kb in 0..g_k8 {
                    let mut tile = [0i8; 32];
                    for l in 0..4 {
                        let j = j0 + l;
                        if j < n {
                            for p in 0..8 {
                                let col = k_base + kb * 8 + p;
                                if col < k_end {
                                    tile[l * 8 + p] = code_at(j, col);
                                }
                            }
                        }
                    }
                    let off = ((jb * ng + g) * g_k8 + kb) * tile_bytes;
                    if bits == 8 {
                        for i in 0..32 {
                            codes[off + i] = tile[i] as u8;
                        }
                    } else {
                        for i in 0..16 {
                            let lo = ((tile[i] as i32 + 8) as u8) & 0x0f;
                            let hi = ((tile[16 + i] as i32 + 8) as u8) & 0x0f;
                            codes[off + i] = lo | (hi << 4);
                        }
                    }
                }
            }
        }

        Self {
            n,
            k,
            bits,
            group,
            g_pad,
            ng,
            codes,
            scales,
        }
    }

    pub fn from_ints(
        n: usize,
        k: usize,
        bits: u8,
        group: usize,
        row_stride: usize,
        raw: &[u8],
        scales_in: &[f32],
    ) -> Self {
        let ng_in = row_stride / group;
        #[cfg(target_arch = "x86_64")]
        if row_stride % 2 == 0 {
            let nb16 = n.div_ceil(NR_Q);
            let ng = k.div_ceil(group);
            let g_pad = group.div_ceil(8) * 8;
            let g_k8 = g_pad / 8;
            let mut scales = vec![0.0f32; nb16 * ng * NR_Q];
            for j in 0..n {
                let (jb, l) = (j / NR_Q, j % NR_Q);
                let srow = &scales_in[j * ng_in..j * ng_in + ng];
                for (g, &sv) in srow.iter().enumerate() {
                    scales[(jb * ng + g) * NR_Q + l] = sv;
                }
            }
            let tile_bytes = if bits == 8 { 128 } else { 64 };
            let fill_byte = if bits == 8 { 0u8 } else { 0x88u8 };
            let mut codes = vec![fill_byte; nb16 * ng * g_k8 * tile_bytes];
            for jb in 0..nb16 {
                let j0 = jb * NR_Q;
                let cols = (n - j0).min(NR_Q);
                for g in 0..ng {
                    let k_base = g * group;
                    let k_end = (k_base + group).min(k);
                    for kb in 0..g_k8 {
                        let off = ((jb * ng + g) * g_k8 + kb) * tile_bytes;
                        let c_start = k_base + kb * 8;
                        let full8 = c_start + 8 <= k_end;
                        if bits == 4 {
                            if full8 && c_start % 2 == 0 {
                                for l in 0..cols {
                                    let rbase = ((j0 + l) * row_stride + c_start) >> 1;
                                    let b0 = raw[rbase];
                                    let b1 = raw[rbase + 1];
                                    let b2 = raw[rbase + 2];
                                    let b3 = raw[rbase + 3];
                                    let dst = off + l * 4;
                                    codes[dst] = (b0 & 0x0f) | ((b2 & 0x0f) << 4);
                                    codes[dst + 1] = (b0 >> 4) | (b2 & 0xf0);
                                    codes[dst + 2] = (b1 & 0x0f) | ((b3 & 0x0f) << 4);
                                    codes[dst + 3] = (b1 >> 4) | (b3 & 0xf0);
                                }
                            } else {
                                for l in 0..cols {
                                    let row_off = (j0 + l) * row_stride;
                                    let dst = off + l * 4;
                                    for p in 0..4 {
                                        let c0 = c_start + p;
                                        let lo = if c0 < k_end {
                                            let i = row_off + c0;
                                            let b = raw[i >> 1];
                                            if i & 1 == 0 { b & 0x0f } else { b >> 4 }
                                        } else {
                                            8
                                        };
                                        let c1 = c_start + 4 + p;
                                        let hi = if c1 < k_end {
                                            let i = row_off + c1;
                                            let b = raw[i >> 1];
                                            if i & 1 == 0 { b & 0x0f } else { b >> 4 }
                                        } else {
                                            8
                                        };
                                        codes[dst + p] = lo | (hi << 4);
                                    }
                                }
                            }
                        } else if full8 {
                            for l in 0..cols {
                                let rbase = (j0 + l) * row_stride + c_start;
                                let dst = off + l * 4;
                                codes[dst..dst + 4].copy_from_slice(&raw[rbase..rbase + 4]);
                                codes[dst + 64..dst + 68].copy_from_slice(&raw[rbase + 4..rbase + 8]);
                            }
                        } else {
                            for l in 0..cols {
                                let row_off = (j0 + l) * row_stride;
                                let dst = off + l * 4;
                                for p in 0..4 {
                                    let c0 = c_start + p;
                                    if c0 < k_end {
                                        codes[dst + p] = raw[row_off + c0];
                                    }
                                    let c1 = c_start + 4 + p;
                                    if c1 < k_end {
                                        codes[dst + 64 + p] = raw[row_off + c1];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return Self {
                n,
                k,
                bits,
                group,
                g_pad,
                ng,
                codes,
                scales,
            };
        }
        Self::from_fn(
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
            |r, g| scales_in[r * ng_in + g],
        )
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
    #[cfg(target_arch = "x86_64")]
    {
        gemm_into_x86(x86::X86Simd::active(), a, m, b, bias, out);
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (n, k) = (b.n, b.k);
        debug_assert!(a.len() >= m * k && out.len() == m * n);
        if m == 0 || n == 0 {
            return;
        }
        let work = m * n * k;
        let np = n.div_ceil(NR);
        if m <= 4 && np >= 8 {
            let blk_jp = 4usize; // 64 output columns per task
            let n_tasks = np.div_ceil(blk_jp);
            let out_ptr = out.as_mut_ptr() as usize;
            par::par_for(n_tasks, work, |ci| {
                let jp0 = ci * blk_jp;
                let jp1 = (jp0 + blk_jp).min(np);
                let mut tmp = [0.0f32; 4 * NR];
                for jp in jp0..jp1 {
                    let panel = b.panel(jp);
                    let j0 = jp * NR;
                    let cols = (n - j0).min(NR);
                    let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                    gemm_block(a, m, k, panel, &mut tmp[..m * NR], NR, 0, cols, b_slice);
                    unsafe {
                        let base = out_ptr as *mut f32;
                        for r in 0..m {
                            std::ptr::copy_nonoverlapping(
                                tmp.as_ptr().add(r * NR),
                                base.add(r * n + j0),
                                cols,
                            );
                        }
                    }
                }
            });
            return;
        }
        let threads = par::current_threads().max(1);
        let mb = if m > 8 {
            (m.div_ceil(threads).div_ceil(4) * 4).clamp(8, MB)
        } else {
            MB
        };
        par::par_chunks_mut(out, mb * n, work, |bi, ob| {
            let r0 = bi * mb;
            let rm = ob.len() / n;
            let ab = &a[r0 * k..(r0 + rm) * k];
            for jp in 0..np {
                let panel = b.panel(jp);
                let j0 = jp * NR;
                let cols = (n - j0).min(NR);
                let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                gemm_block(ab, rm, k, panel, ob, n, j0, cols, b_slice);
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn gemm_into_x86(
    simd: X86Simd,
    a: &[f32],
    m: usize,
    b: &Packed,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (n, k) = (b.n, b.k);
    debug_assert!(a.len() >= m * k && out.len() == m * n);
    if m == 0 || n == 0 {
        return;
    }
    let work = m * n * k;
    let use_32 = matches!(simd, X86Simd::Avx512 | X86Simd::Avx512Vnni);
    let threads = par::current_threads().max(1);
    let mb = if m > 12 {
        (m.div_ceil(threads).div_ceil(6) * 6).clamp(12, MB)
    } else {
        MB
    };
    par::par_chunks_mut(out, mb * n, work, |bi, ob| {
        let r0 = bi * mb;
        let rm = ob.len() / n;
        let ab = &a[r0 * k..(r0 + rm) * k];
        let np = n.div_ceil(NR);
        let mut jp = 0usize;
        if use_32 && rm >= 6 {
            while jp + 1 < np {
                let j0 = jp * NR;
                let cols = (n - j0).min(2 * NR);
                let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                x86::f32_gemm_block_32(
                    simd,
                    ab,
                    rm,
                    k,
                    b.panel(jp),
                    b.panel(jp + 1),
                    ob,
                    n,
                    j0,
                    cols,
                    b_slice,
                );
                jp += 2;
            }
        }
        while jp < np {
            let panel = b.panel(jp);
            let j0 = jp * NR;
            let cols = (n - j0).min(NR);
            let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
            x86::f32_gemm_block(simd, ab, rm, k, panel, ob, n, j0, cols, b_slice);
            jp += 1;
        }
    });
}

#[cfg(target_arch = "x86_64")]
fn quantize_acts_x86(
    simd: X86Simd,
    ab: &[f32],
    rm: usize,
    k: usize,
    group: usize,
    ng: usize,
    g_pad: usize,
    aq: &mut Vec<i8>,
    asc: &mut Vec<f32>,
    asum: &mut Vec<i32>,
) {
    let k_pad = ng * g_pad;
    aq.resize(rm * k_pad, 0);
    asc.resize(rm * ng, 0.0);
    asum.resize(rm * ng, 0);
    for r in 0..rm {
        let arow = &ab[r * k..(r + 1) * k];
        for g in 0..ng {
            let k0 = g * group;
            let k1 = (k0 + group).min(k);
            let slice = &arow[k0..k1];
            let dst = &mut aq[r * k_pad + g * g_pad..r * k_pad + (g + 1) * g_pad];
            let (sc, sum) = x86::quantize_group(simd, slice, dst);
            asc[r * ng + g] = sc;
            asum[r * ng + g] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static ACT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>, Vec<i32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn gemm_quant_into_x86(
    simd: X86Simd,
    a: &[f32],
    m: usize,
    b: &Quant,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (n, k) = (b.n, b.k);
    debug_assert!(a.len() >= m * k && out.len() == m * n);
    if m == 0 || n == 0 {
        return;
    }
    let nb16 = n.div_ceil(NR_Q);
    let ng = b.ng;
    let g_pad = b.g_pad;
    let k_pad = ng * g_pad;
    let work = m * n * k;
    let use_32 = matches!(simd, X86Simd::Avx512 | X86Simd::Avx512Vnni);
    let threads = par::current_threads().max(1);

    // When `m` is too small to split across rows cleanly (e.g. beam decode `m = 1..4` and
    // downsampled Zipformer stacks `t = 16..64`), quantize activations once and parallelize across
    // disjoint 64-column-aligned output panels directly into row-major `out`.
    if m <= MB && nb16 >= 8 && threads > 1 {
        ACT_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (aq, asc, asum) = &mut *guard;
            quantize_acts_x86(simd, &a[..m * k], m, k, b.group, ng, g_pad, aq, asc, asum);
            let blk_jb = (nb16.div_ceil(threads).div_ceil(2) * 2).clamp(4, 16); // multiple of 32..256 cols
            let n_tasks = nb16.div_ceil(blk_jb);
            let out_ptr = out.as_mut_ptr() as usize;
            let (aq_s, asc_s, asum_s): (&[i8], &[f32], &[i32]) = (aq, asc, asum);
            par::par_for(n_tasks, work, |ci| {
                let jb0 = ci * blk_jb;
                let jb1 = (jb0 + blk_jb).min(nb16);
                let mut jb = jb0;
                while jb < jb1 {
                    let n_pan = if use_32 && jb + 1 < jb1 { 2 } else { 1 };
                    let col_start = jb * NR_Q;
                    let cols = (n - col_start).min(n_pan * NR_Q);
                    let b_slice = bias.map(|bs| &bs[col_start..col_start + cols]);
                    unsafe {
                        x86::quant_panel_block(
                            simd,
                            b,
                            jb,
                            n_pan,
                            aq_s,
                            asc_s,
                            asum_s,
                            m,
                            k_pad,
                            b_slice,
                            out_ptr as *mut f32,
                            n,
                            col_start,
                            cols,
                        );
                    }
                    jb += n_pan;
                }
            });
        });
        return;
    }

    let mb = if m > 12 {
        (m.div_ceil(threads).div_ceil(6) * 6).clamp(12, MB)
    } else {
        MB
    };
    par::par_chunks_mut(out, mb * n, work, |bi, ob| {
        let r0 = bi * mb;
        let rm = ob.len() / n;
        let ab = &a[r0 * k..(r0 + rm) * k];
        ACT_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (aq, asc, asum) = &mut *guard;
            quantize_acts_x86(simd, ab, rm, k, b.group, ng, g_pad, aq, asc, asum);
            let ob_ptr = ob.as_mut_ptr();
            let mut jb = 0;
            if use_32 {
                while jb + 1 < nb16 {
                    let j0 = jb * NR_Q;
                    let cols = (n - j0).min(2 * NR_Q);
                    let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                    unsafe {
                        x86::quant_panel_block(simd, b, jb, 2, aq, asc, asum, rm, k_pad, b_slice, ob_ptr, n, j0, cols);
                    }
                    jb += 2;
                }
            }
            while jb < nb16 {
                let j0 = jb * NR_Q;
                let cols = (n - j0).min(NR_Q);
                let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                unsafe {
                    x86::quant_panel_block(simd, b, jb, 1, aq, asc, asum, rm, k_pad, b_slice, ob_ptr, n, j0, cols);
                }
                jb += 1;
            }
        });
    });
}

/// Quantize `rm` activation rows (`rm x k`) into per-group `i8` (`[rm][ng][g_pad]`) + `f32` scales (`[rm][ng]`).
#[cfg(not(target_arch = "x86_64"))]
fn quantize_acts(
    ab: &[f32],
    rm: usize,
    k: usize,
    group: usize,
    ng: usize,
    g_pad: usize,
    aq: &mut Vec<i8>,
    asc: &mut Vec<f32>,
) {
    let k_pad = ng * g_pad;
    aq.resize(rm * k_pad, 0);
    asc.resize(rm * ng, 0.0);
    for r in 0..rm {
        let arow = &ab[r * k..(r + 1) * k];
        for g in 0..ng {
            let k0 = g * group;
            let k1 = (k0 + group).min(k);
            let slice = &arow[k0..k1];
            let dst = &mut aq[r * k_pad + g * g_pad..r * k_pad + (g + 1) * g_pad];
            #[cfg(target_arch = "aarch64")]
            {
                asc[r * ng + g] = unsafe { neon_quantize_group(slice, dst) };
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut mx = 0.0f32;
                for &v in slice {
                    let av = v.abs();
                    if av > mx {
                        mx = av;
                    }
                }
                let sc = mx / 127.0;
                asc[r * ng + g] = sc;
                if sc > 0.0 {
                    let inv = 127.0 / mx;
                    for (d, &v) in dst[..slice.len()].iter_mut().zip(slice) {
                        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                    for d in &mut dst[slice.len()..] {
                        *d = 0;
                    }
                } else {
                    dst.fill(0);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_quantize_group(slice: &[f32], dst: &mut [i8]) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let len = slice.len();
        let mut p = 0usize;
        let mut vmax = vdupq_n_f32(0.0);
        while p + 4 <= len {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(slice.as_ptr().add(p))));
            p += 4;
        }
        let mut mx = vmaxvq_f32(vmax);
        while p < len {
            mx = mx.max(slice[p].abs());
            p += 1;
        }
        let sc = mx / 127.0;
        if sc == 0.0 {
            dst.fill(0);
            return 0.0;
        }
        let inv = 127.0 / mx;
        let vinv = vdupq_n_f32(inv);
        let mut i = 0usize;
        while i + 16 <= len {
            let q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(slice.as_ptr().add(i)), vinv));
            let q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(slice.as_ptr().add(i + 4)), vinv));
            let q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(slice.as_ptr().add(i + 8)), vinv));
            let q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(slice.as_ptr().add(i + 12)), vinv));
            let lo16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let hi16 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let b16 = vcombine_s8(vqmovn_s16(lo16), vqmovn_s16(hi16));
            vst1q_s8(dst.as_mut_ptr().add(i), b16);
            i += 16;
        }
        while i < len {
            dst[i] = (slice[i] * inv).round().clamp(-127.0, 127.0) as i8;
            i += 1;
        }
        for d in &mut dst[len..] {
            *d = 0;
        }
        sc
    }
}

fn gemm_quant_into(a: &[f32], m: usize, b: &Quant, bias: Option<&[f32]>, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        gemm_quant_into_x86(x86::X86Simd::active(), a, m, b, bias, out);
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
    let (n, k) = (b.n, b.k);
    debug_assert!(a.len() >= m * k && out.len() == m * n);
    if m == 0 || n == 0 {
        return;
    }
    let nb4 = n.div_ceil(4);
    let ng = b.ng;
    let g_pad = b.g_pad;
    let k_pad = ng * g_pad;
    let work = m * n * k;

    // For small M (e.g. M = 1..4 in beam search joiner/decoder), parallelize over disjoint
    // output-column blocks directly into row-major `out` (zero temporary transpose buffer).
    if m <= 4 && nb4 >= 32 {
        let mut aq = Vec::new();
        let mut asc = Vec::new();
        quantize_acts(&a[..m * k], m, k, b.group, ng, g_pad, &mut aq, &mut asc);
        let blk_jb = 16usize; // 64 output columns per task
        let n_tasks = nb4.div_ceil(blk_jb);
        let out_ptr = out.as_mut_ptr() as usize;
        par::par_for(n_tasks, work, |ci| {
            let jb0 = ci * blk_jb;
            let jb1 = (jb0 + blk_jb).min(nb4);
            let mut jb = jb0;
            #[cfg(target_arch = "aarch64")]
            if m == 4 && std::arch::is_aarch64_feature_detected!("i8mm") {
                let mut tmp8 = [0.0f32; 32]; // 4 rows x 8 cols
                while jb + 1 < jb1 {
                    let col_start = jb * 4;
                    let cols = (n - col_start).min(8);
                    let b_slice = bias.map(|bs| &bs[col_start..col_start + cols]);
                    quant_block_8cols_i8mm(b, jb, &aq, &asc, 4, k_pad, b_slice, &mut tmp8, 8, 0, cols);
                    unsafe {
                        let base = out_ptr as *mut f32;
                        for r in 0..4 {
                            std::ptr::copy_nonoverlapping(
                                tmp8.as_ptr().add(r * 8),
                                base.add(r * n + col_start),
                                cols,
                            );
                        }
                    }
                    jb += 2;
                }
            }
            let mut tmp = [0.0f32; 16]; // max 4 rows x 4 cols
            while jb < jb1 {
                let col_start = jb * 4;
                let cols = (n - col_start).min(4);
                let b_slice = bias.map(|bs| &bs[col_start..col_start + cols]);
                quant_block_4cols(b, jb, &aq, &asc, m, k_pad, b_slice, &mut tmp[..m * 4], 4, 0, cols);
                unsafe {
                    let base = out_ptr as *mut f32;
                    for r in 0..m {
                        std::ptr::copy_nonoverlapping(
                            tmp.as_ptr().add(r * 4),
                            base.add(r * n + col_start),
                            cols,
                        );
                    }
                }
                jb += 1;
            }
        });
        return;
    }

    let threads = par::current_threads().max(1);
    let mb = if m > 8 {
        (m.div_ceil(threads).div_ceil(4) * 4).clamp(8, MB)
    } else {
        MB
    };
    par::par_chunks_mut(out, mb * n, work, |bi, ob| {
        let r0 = bi * mb;
        let rm = ob.len() / n;
        let ab = &a[r0 * k..(r0 + rm) * k];
        let mut aq = Vec::new();
        let mut asc = Vec::new();
        quantize_acts(ab, rm, k, b.group, ng, g_pad, &mut aq, &mut asc);
        let mut jb = 0;
        #[cfg(target_arch = "aarch64")]
        if rm >= 4 && std::arch::is_aarch64_feature_detected!("i8mm") {
            while jb + 1 < nb4 {
                let j0 = jb * 4;
                let cols = (n - j0).min(8);
                let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
                quant_block_8cols_i8mm(b, jb, &aq, &asc, rm, k_pad, b_slice, ob, n, j0, cols);
                jb += 2;
            }
        }
        while jb < nb4 {
            let j0 = jb * 4;
            let cols = (n - j0).min(4);
            let b_slice = bias.map(|bs| &bs[j0..j0 + cols]);
            quant_block_4cols(b, jb, &aq, &asc, rm, k_pad, b_slice, ob, n, j0, cols);
            jb += 1;
        }
    });
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn quant_block_8cols_i8mm(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob: &mut [f32],
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    let mut bpad = [0.0f32; 8];
    if let Some(bs) = bias {
        bpad[..cols].copy_from_slice(bs);
    }
    let mut r = 0;
    while r + 4 <= rm {
        let mut acc = [bpad; 4];
        unsafe {
            if b.bits == 4 {
                neon_i8mm_4x8_i4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
            } else {
                neon_i8mm_4x8_i8(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
            }
        }
        for rr in 0..4 {
            ob[(r + rr) * out_stride + j0..(r + rr) * out_stride + j0 + cols]
                .copy_from_slice(&acc[rr][..cols]);
        }
        r += 4;
    }
    if r < rm {
        let cols0 = cols.min(4);
        let b0 = bias.map(|bs| &bs[..cols0]);
        quant_block_4cols(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], rm - r, k_pad, b0, &mut ob[r * out_stride..], out_stride, j0, cols0);
        if cols > 4 {
            let cols1 = cols - 4;
            let b1 = bias.map(|bs| &bs[4..4 + cols1]);
            quant_block_4cols(b, jb + 1, &aq[r * k_pad..], &asc[r * b.ng..], rm - r, k_pad, b1, &mut ob[r * out_stride..], out_stride, j0 + 4, cols1);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_4x8_i4(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 8]; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);

        let mut f0a = vld1q_f32(acc[0].as_ptr());
        let mut f0b = vld1q_f32(acc[0].as_ptr().add(4));
        let mut f1a = vld1q_f32(acc[1].as_ptr());
        let mut f1b = vld1q_f32(acc[1].as_ptr().add(4));
        let mut f2a = vld1q_f32(acc[2].as_ptr());
        let mut f2b = vld1q_f32(acc[2].as_ptr().add(4));
        let mut f3a = vld1q_f32(acc[3].as_ptr());
        let mut f3b = vld1q_f32(acc[3].as_ptr().add(4));

        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let a2_base = a1_base.add(k_pad);
        let a3_base = a2_base.add(k_pad);
        let mut c0_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 16);
        let mut c1_ptr = b.codes.as_ptr().add((jb + 1) * ng * g_k8 * 16);
        let mut bs0_ptr = b.scales.as_ptr().add(jb * ng * 4);
        let mut bs1_ptr = b.scales.as_ptr().add((jb + 1) * ng * 4);

        for g in 0..ng {
            let mut s01a = vdupq_n_s32(0);
            let mut s23a = vdupq_n_s32(0);
            let mut s01b = vdupq_n_s32(0);
            let mut s23b = vdupq_n_s32(0);
            let mut s45a = vdupq_n_s32(0);
            let mut s67a = vdupq_n_s32(0);
            let mut s45b = vdupq_n_s32(0);
            let mut s67b = vdupq_n_s32(0);
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            let a2_g = a2_base.add(g * g_pad);
            let a3_g = a3_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let ava = vcombine_s8(vld1_s8(a0_g.add(kb * 8)), vld1_s8(a1_g.add(kb * 8)));
                let avb = vcombine_s8(vld1_s8(a2_g.add(kb * 8)), vld1_s8(a3_g.add(kb * 8)));

                let p0 = vld1q_u8(c0_ptr);
                c0_ptr = c0_ptr.add(16);
                let b01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask)), eight);
                let b23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), eight);
                s01a = smmla(s01a, ava, b01);
                s23a = smmla(s23a, ava, b23);
                s01b = smmla(s01b, avb, b01);
                s23b = smmla(s23b, avb, b23);

                let p1 = vld1q_u8(c1_ptr);
                c1_ptr = c1_ptr.add(16);
                let b45 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask)), eight);
                let b67 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), eight);
                s45a = smmla(s45a, ava, b45);
                s67a = smmla(s67a, ava, b67);
                s45b = smmla(s45b, avb, b45);
                s67b = smmla(s67b, avb, b67);
            }
            let bs0 = vld1q_f32(bs0_ptr);
            let bs1 = vld1q_f32(bs1_ptr);
            bs0_ptr = bs0_ptr.add(4);
            bs1_ptr = bs1_ptr.add(4);

            let a0s = *asc.get_unchecked(g);
            let a1s = *asc.get_unchecked(ng + g);
            let a2s = *asc.get_unchecked(2 * ng + g);
            let a3s = *asc.get_unchecked(3 * ng + g);

            f0a = vfmaq_f32(f0a, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01a), vget_low_s32(s23a))), vmulq_n_f32(bs0, a0s));
            f1a = vfmaq_f32(f1a, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01a), vget_high_s32(s23a))), vmulq_n_f32(bs0, a1s));
            f2a = vfmaq_f32(f2a, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01b), vget_low_s32(s23b))), vmulq_n_f32(bs0, a2s));
            f3a = vfmaq_f32(f3a, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01b), vget_high_s32(s23b))), vmulq_n_f32(bs0, a3s));

            f0b = vfmaq_f32(f0b, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s45a), vget_low_s32(s67a))), vmulq_n_f32(bs1, a0s));
            f1b = vfmaq_f32(f1b, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s45a), vget_high_s32(s67a))), vmulq_n_f32(bs1, a1s));
            f2b = vfmaq_f32(f2b, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s45b), vget_low_s32(s67b))), vmulq_n_f32(bs1, a2s));
            f3b = vfmaq_f32(f3b, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s45b), vget_high_s32(s67b))), vmulq_n_f32(bs1, a3s));
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0a);
        vst1q_f32(acc[0].as_mut_ptr().add(4), f0b);
        vst1q_f32(acc[1].as_mut_ptr(), f1a);
        vst1q_f32(acc[1].as_mut_ptr().add(4), f1b);
        vst1q_f32(acc[2].as_mut_ptr(), f2a);
        vst1q_f32(acc[2].as_mut_ptr().add(4), f2b);
        vst1q_f32(acc[3].as_mut_ptr(), f3a);
        vst1q_f32(acc[3].as_mut_ptr().add(4), f3b);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_4x8_i8(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 8]; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;

        let mut f0a = vld1q_f32(acc[0].as_ptr());
        let mut f0b = vld1q_f32(acc[0].as_ptr().add(4));
        let mut f1a = vld1q_f32(acc[1].as_ptr());
        let mut f1b = vld1q_f32(acc[1].as_ptr().add(4));
        let mut f2a = vld1q_f32(acc[2].as_ptr());
        let mut f2b = vld1q_f32(acc[2].as_ptr().add(4));
        let mut f3a = vld1q_f32(acc[3].as_ptr());
        let mut f3b = vld1q_f32(acc[3].as_ptr().add(4));

        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let a2_base = a1_base.add(k_pad);
        let a3_base = a2_base.add(k_pad);
        let mut c0_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 32) as *const i8;
        let mut c1_ptr = b.codes.as_ptr().add((jb + 1) * ng * g_k8 * 32) as *const i8;
        let mut bs0_ptr = b.scales.as_ptr().add(jb * ng * 4);
        let mut bs1_ptr = b.scales.as_ptr().add((jb + 1) * ng * 4);

        for g in 0..ng {
            let mut s01a = vdupq_n_s32(0);
            let mut s23a = vdupq_n_s32(0);
            let mut s01b = vdupq_n_s32(0);
            let mut s23b = vdupq_n_s32(0);
            let mut s45a = vdupq_n_s32(0);
            let mut s67a = vdupq_n_s32(0);
            let mut s45b = vdupq_n_s32(0);
            let mut s67b = vdupq_n_s32(0);
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            let a2_g = a2_base.add(g * g_pad);
            let a3_g = a3_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let ava = vcombine_s8(vld1_s8(a0_g.add(kb * 8)), vld1_s8(a1_g.add(kb * 8)));
                let avb = vcombine_s8(vld1_s8(a2_g.add(kb * 8)), vld1_s8(a3_g.add(kb * 8)));

                let b01 = vld1q_s8(c0_ptr);
                let b23 = vld1q_s8(c0_ptr.add(16));
                c0_ptr = c0_ptr.add(32);
                s01a = smmla(s01a, ava, b01);
                s23a = smmla(s23a, ava, b23);
                s01b = smmla(s01b, avb, b01);
                s23b = smmla(s23b, avb, b23);

                let b45 = vld1q_s8(c1_ptr);
                let b67 = vld1q_s8(c1_ptr.add(16));
                c1_ptr = c1_ptr.add(32);
                s45a = smmla(s45a, ava, b45);
                s67a = smmla(s67a, ava, b67);
                s45b = smmla(s45b, avb, b45);
                s67b = smmla(s67b, avb, b67);
            }
            let bs0 = vld1q_f32(bs0_ptr);
            let bs1 = vld1q_f32(bs1_ptr);
            bs0_ptr = bs0_ptr.add(4);
            bs1_ptr = bs1_ptr.add(4);

            let a0s = *asc.get_unchecked(g);
            let a1s = *asc.get_unchecked(ng + g);
            let a2s = *asc.get_unchecked(2 * ng + g);
            let a3s = *asc.get_unchecked(3 * ng + g);

            f0a = vfmaq_f32(f0a, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01a), vget_low_s32(s23a))), vmulq_n_f32(bs0, a0s));
            f1a = vfmaq_f32(f1a, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01a), vget_high_s32(s23a))), vmulq_n_f32(bs0, a1s));
            f2a = vfmaq_f32(f2a, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01b), vget_low_s32(s23b))), vmulq_n_f32(bs0, a2s));
            f3a = vfmaq_f32(f3a, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01b), vget_high_s32(s23b))), vmulq_n_f32(bs0, a3s));

            f0b = vfmaq_f32(f0b, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s45a), vget_low_s32(s67a))), vmulq_n_f32(bs1, a0s));
            f1b = vfmaq_f32(f1b, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s45a), vget_high_s32(s67a))), vmulq_n_f32(bs1, a1s));
            f2b = vfmaq_f32(f2b, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s45b), vget_low_s32(s67b))), vmulq_n_f32(bs1, a2s));
            f3b = vfmaq_f32(f3b, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s45b), vget_high_s32(s67b))), vmulq_n_f32(bs1, a3s));
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0a);
        vst1q_f32(acc[0].as_mut_ptr().add(4), f0b);
        vst1q_f32(acc[1].as_mut_ptr(), f1a);
        vst1q_f32(acc[1].as_mut_ptr().add(4), f1b);
        vst1q_f32(acc[2].as_mut_ptr(), f2a);
        vst1q_f32(acc[2].as_mut_ptr().add(4), f2b);
        vst1q_f32(acc[3].as_mut_ptr(), f3a);
        vst1q_f32(acc[3].as_mut_ptr().add(4), f3b);
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn quant_block_4cols(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    rm: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    ob: &mut [f32],
    out_stride: usize,
    j0: usize,
    cols: usize,
) {
    let mut bpad = [0.0f32; 4];
    if let Some(bs) = bias {
        bpad[..cols].copy_from_slice(bs);
    }

    #[cfg(target_arch = "aarch64")]
    {
        if rm >= 2 && std::arch::is_aarch64_feature_detected!("i8mm") {
            let mut r = 0;
            while r + 4 <= rm {
                let mut acc = [bpad; 4];
                unsafe {
                    if b.bits == 4 {
                        neon_i8mm_4x4_i4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
                    } else {
                        neon_i8mm_4x4_i8(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
                    }
                }
                for rr in 0..4 {
                    ob[(r + rr) * out_stride + j0..(r + rr) * out_stride + j0 + cols]
                        .copy_from_slice(&acc[rr][..cols]);
                }
                r += 4;
            }
            while r + 2 <= rm {
                let mut acc = [bpad; 2];
                unsafe {
                    if b.bits == 4 {
                        neon_i8mm_2x4_i4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
                    } else {
                        neon_i8mm_2x4_i8(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], k_pad, &mut acc);
                    }
                }
                ob[r * out_stride + j0..r * out_stride + j0 + cols].copy_from_slice(&acc[0][..cols]);
                ob[(r + 1) * out_stride + j0..(r + 1) * out_stride + j0 + cols]
                    .copy_from_slice(&acc[1][..cols]);
                r += 2;
            }
            if r < rm {
                let mut acc = bpad;
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe {
                        if b.bits == 4 {
                            neon_dotprod_1x4_i4(
                                b,
                                jb,
                                &aq[r * k_pad..],
                                &asc[r * b.ng..],
                                &mut acc,
                            );
                        } else {
                            neon_dotprod_1x4_i8(
                                b,
                                jb,
                                &aq[r * k_pad..],
                                &asc[r * b.ng..],
                                &mut acc,
                            );
                        }
                    }
                } else {
                    scalar_1x4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], &mut acc);
                }
                ob[r * out_stride + j0..r * out_stride + j0 + cols].copy_from_slice(&acc[..cols]);
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            for r in 0..rm {
                let mut acc = bpad;
                unsafe {
                    if b.bits == 4 {
                        neon_dotprod_1x4_i4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], &mut acc);
                    } else {
                        neon_dotprod_1x4_i8(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], &mut acc);
                    }
                }
                ob[r * out_stride + j0..r * out_stride + j0 + cols].copy_from_slice(&acc[..cols]);
            }
            return;
        }
    }

    for r in 0..rm {
        let mut acc = bpad;
        scalar_1x4(b, jb, &aq[r * k_pad..], &asc[r * b.ng..], &mut acc);
        ob[r * out_stride + j0..r * out_stride + j0 + cols].copy_from_slice(&acc[..cols]);
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn scalar_1x4(b: &Quant, jb: usize, aq_row: &[i8], asc_row: &[f32], acc: &mut [f32; 4]) {
    let ng = b.ng;
    let g_pad = b.g_pad;
    let g_k8 = g_pad / 8;
    let tile_bytes = if b.bits == 8 { 32 } else { 16 };
    for g in 0..ng {
        let as_g = asc_row[g];
        if as_g == 0.0 {
            continue;
        }
        let mut sum = [0i32; 4];
        let a_g = &aq_row[g * g_pad..(g + 1) * g_pad];
        for kb in 0..g_k8 {
            let off = ((jb * ng + g) * g_k8 + kb) * tile_bytes;
            let a8 = &a_g[kb * 8..(kb + 1) * 8];
            if b.bits == 8 {
                let c = &b.codes[off..off + 32];
                for l in 0..4 {
                    let mut s = 0i32;
                    for p in 0..8 {
                        s += a8[p] as i32 * (c[l * 8 + p] as i8) as i32;
                    }
                    sum[l] += s;
                }
            } else {
                let c = &b.codes[off..off + 16];
                for p in 0..8 {
                    let av = a8[p] as i32;
                    sum[0] += av * ((c[p] & 0x0f) as i32 - 8);
                    sum[1] += av * ((c[8 + p] & 0x0f) as i32 - 8);
                    sum[2] += av * ((c[p] >> 4) as i32 - 8);
                    sum[3] += av * ((c[8 + p] >> 4) as i32 - 8);
                }
            }
        }
        let bs = &b.scales[(jb * ng + g) * 4..(jb * ng + g) * 4 + 4];
        for l in 0..4 {
            acc[l] += sum[l] as f32 * (as_g * bs[l]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn smmla(mut acc: core::arch::aarch64::int32x4_t, a: core::arch::aarch64::int8x16_t, b: core::arch::aarch64::int8x16_t) -> core::arch::aarch64::int32x4_t {
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_4x4_i4(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 4]; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);

        let mut f0 = vld1q_f32(acc[0].as_ptr());
        let mut f1 = vld1q_f32(acc[1].as_ptr());
        let mut f2 = vld1q_f32(acc[2].as_ptr());
        let mut f3 = vld1q_f32(acc[3].as_ptr());
        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let a2_base = a1_base.add(k_pad);
        let a3_base = a2_base.add(k_pad);
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 16);
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01a = vdupq_n_s32(0);
            let mut s23a = vdupq_n_s32(0);
            let mut s01b = vdupq_n_s32(0);
            let mut s23b = vdupq_n_s32(0);
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            let a2_g = a2_base.add(g * g_pad);
            let a3_g = a3_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let ava = vcombine_s8(vld1_s8(a0_g.add(kb * 8)), vld1_s8(a1_g.add(kb * 8)));
                let avb = vcombine_s8(vld1_s8(a2_g.add(kb * 8)), vld1_s8(a3_g.add(kb * 8)));

                let packed = vld1q_u8(c_ptr);
                c_ptr = c_ptr.add(16);
                let b01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
                let b23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), eight);

                s01a = smmla(s01a, ava, b01);
                s23a = smmla(s23a, ava, b23);
                s01b = smmla(s01b, avb, b01);
                s23b = smmla(s23b, avb, b23);
            }
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01a), vget_low_s32(s23a))), vmulq_n_f32(bs, *asc.get_unchecked(g)));
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01a), vget_high_s32(s23a))), vmulq_n_f32(bs, *asc.get_unchecked(ng + g)));
            f2 = vfmaq_f32(f2, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01b), vget_low_s32(s23b))), vmulq_n_f32(bs, *asc.get_unchecked(2 * ng + g)));
            f3 = vfmaq_f32(f3, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01b), vget_high_s32(s23b))), vmulq_n_f32(bs, *asc.get_unchecked(3 * ng + g)));
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0);
        vst1q_f32(acc[1].as_mut_ptr(), f1);
        vst1q_f32(acc[2].as_mut_ptr(), f2);
        vst1q_f32(acc[3].as_mut_ptr(), f3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_4x4_i8(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 4]; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;

        let mut f0 = vld1q_f32(acc[0].as_ptr());
        let mut f1 = vld1q_f32(acc[1].as_ptr());
        let mut f2 = vld1q_f32(acc[2].as_ptr());
        let mut f3 = vld1q_f32(acc[3].as_ptr());
        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let a2_base = a1_base.add(k_pad);
        let a3_base = a2_base.add(k_pad);
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 32) as *const i8;
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01a = vdupq_n_s32(0);
            let mut s23a = vdupq_n_s32(0);
            let mut s01b = vdupq_n_s32(0);
            let mut s23b = vdupq_n_s32(0);
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            let a2_g = a2_base.add(g * g_pad);
            let a3_g = a3_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let ava = vcombine_s8(vld1_s8(a0_g.add(kb * 8)), vld1_s8(a1_g.add(kb * 8)));
                let avb = vcombine_s8(vld1_s8(a2_g.add(kb * 8)), vld1_s8(a3_g.add(kb * 8)));

                let b01 = vld1q_s8(c_ptr);
                let b23 = vld1q_s8(c_ptr.add(16));
                c_ptr = c_ptr.add(32);

                s01a = smmla(s01a, ava, b01);
                s23a = smmla(s23a, ava, b23);
                s01b = smmla(s01b, avb, b01);
                s23b = smmla(s23b, avb, b23);
            }
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01a), vget_low_s32(s23a))), vmulq_n_f32(bs, *asc.get_unchecked(g)));
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01a), vget_high_s32(s23a))), vmulq_n_f32(bs, *asc.get_unchecked(ng + g)));
            f2 = vfmaq_f32(f2, vcvtq_f32_s32(vcombine_s32(vget_low_s32(s01b), vget_low_s32(s23b))), vmulq_n_f32(bs, *asc.get_unchecked(2 * ng + g)));
            f3 = vfmaq_f32(f3, vcvtq_f32_s32(vcombine_s32(vget_high_s32(s01b), vget_high_s32(s23b))), vmulq_n_f32(bs, *asc.get_unchecked(3 * ng + g)));
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0);
        vst1q_f32(acc[1].as_mut_ptr(), f1);
        vst1q_f32(acc[2].as_mut_ptr(), f2);
        vst1q_f32(acc[3].as_mut_ptr(), f3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_2x4_i4(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 4]; 2],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);

        let mut f0 = vld1q_f32(acc[0].as_ptr());
        let mut f1 = vld1q_f32(acc[1].as_ptr());
        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 16);
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01 = vdupq_n_s32(0); // [r0c0, r0c1, r1c0, r1c1]
            let mut s23 = vdupq_n_s32(0); // [r0c2, r0c3, r1c2, r1c3]
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let av0 = vld1_s8(a0_g.add(kb * 8));
                let av1 = vld1_s8(a1_g.add(kb * 8));
                let av = vcombine_s8(av0, av1);

                let packed = vld1q_u8(c_ptr);
                c_ptr = c_ptr.add(16);
                let b01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
                let b23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), eight);

                s01 = smmla(s01, av, b01);
                s23 = smmla(s23, av, b23);
            }
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            let r0_s = vcombine_s32(vget_low_s32(s01), vget_low_s32(s23));
            let r1_s = vcombine_s32(vget_high_s32(s01), vget_high_s32(s23));
            let sc0 = vmulq_n_f32(bs, *asc.get_unchecked(g));
            let sc1 = vmulq_n_f32(bs, *asc.get_unchecked(ng + g));
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(r0_s), sc0);
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(r1_s), sc1);
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0);
        vst1q_f32(acc[1].as_mut_ptr(), f1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn neon_i8mm_2x4_i8(
    b: &Quant,
    jb: usize,
    aq: &[i8],
    asc: &[f32],
    k_pad: usize,
    acc: &mut [[f32; 4]; 2],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;

        let mut f0 = vld1q_f32(acc[0].as_ptr());
        let mut f1 = vld1q_f32(acc[1].as_ptr());
        let a0_base = aq.as_ptr();
        let a1_base = a0_base.add(k_pad);
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 32) as *const i8;
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01 = vdupq_n_s32(0);
            let mut s23 = vdupq_n_s32(0);
            let a0_g = a0_base.add(g * g_pad);
            let a1_g = a1_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let av0 = vld1_s8(a0_g.add(kb * 8));
                let av1 = vld1_s8(a1_g.add(kb * 8));
                let av = vcombine_s8(av0, av1);

                let b01 = vld1q_s8(c_ptr);
                let b23 = vld1q_s8(c_ptr.add(16));
                c_ptr = c_ptr.add(32);

                s01 = smmla(s01, av, b01);
                s23 = smmla(s23, av, b23);
            }
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            let r0_s = vcombine_s32(vget_low_s32(s01), vget_low_s32(s23));
            let r1_s = vcombine_s32(vget_high_s32(s01), vget_high_s32(s23));
            let sc0 = vmulq_n_f32(bs, *asc.get_unchecked(g));
            let sc1 = vmulq_n_f32(bs, *asc.get_unchecked(ng + g));
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(r0_s), sc0);
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(r1_s), sc1);
        }

        vst1q_f32(acc[0].as_mut_ptr(), f0);
        vst1q_f32(acc[1].as_mut_ptr(), f1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_dotprod_1x4_i4(
    b: &Quant,
    jb: usize,
    aq_row: &[i8],
    asc_row: &[f32],
    acc: &mut [f32; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);

        let mut f0 = vld1q_f32(acc.as_ptr());
        let a_base = aq_row.as_ptr();
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 16);
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01 = vdupq_n_s32(0); // lanes [0,1] = col0, lanes [2,3] = col1
            let mut s23 = vdupq_n_s32(0); // lanes [0,1] = col2, lanes [2,3] = col3
            let a_g = a_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let a8 = vld1_s8(a_g.add(kb * 8));
                let aa = vcombine_s8(a8, a8);
                let packed = vld1q_u8(c_ptr);
                c_ptr = c_ptr.add(16);
                let b01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
                let b23 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), eight);
                s01 = vdotq_s32(s01, aa, b01);
                s23 = vdotq_s32(s23, aa, b23);
            }
            let sum4 = vpaddq_s32(s01, s23);
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            let sc = vmulq_n_f32(bs, *asc_row.get_unchecked(g));
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(sum4), sc);
        }

        vst1q_f32(acc.as_mut_ptr(), f0);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_dotprod_1x4_i8(
    b: &Quant,
    jb: usize,
    aq_row: &[i8],
    asc_row: &[f32],
    acc: &mut [f32; 4],
) {
    use core::arch::aarch64::*;
    unsafe {
        let ng = b.ng;
        let g_pad = b.g_pad;
        let g_k8 = g_pad / 8;

        let mut f0 = vld1q_f32(acc.as_ptr());
        let a_base = aq_row.as_ptr();
        let mut c_ptr = b.codes.as_ptr().add(jb * ng * g_k8 * 32) as *const i8;
        let mut bs_ptr = b.scales.as_ptr().add(jb * ng * 4);

        for g in 0..ng {
            let mut s01 = vdupq_n_s32(0);
            let mut s23 = vdupq_n_s32(0);
            let a_g = a_base.add(g * g_pad);
            for kb in 0..g_k8 {
                let a8 = vld1_s8(a_g.add(kb * 8));
                let aa = vcombine_s8(a8, a8);
                let b01 = vld1q_s8(c_ptr);
                let b23 = vld1q_s8(c_ptr.add(16));
                c_ptr = c_ptr.add(32);
                s01 = vdotq_s32(s01, aa, b01);
                s23 = vdotq_s32(s23, aa, b23);
            }
            let sum4 = vpaddq_s32(s01, s23);
            let bs = vld1q_f32(bs_ptr);
            bs_ptr = bs_ptr.add(4);
            let sc = vmulq_n_f32(bs, *asc_row.get_unchecked(g));
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(sum4), sc);
        }

        vst1q_f32(acc.as_mut_ptr(), f0);
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_fast_exp(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.33654)), vdupq_n_f32(88.37626));
    let kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634)));
    let r = vfmsq_f32(vfmsq_f32(x, kf, vdupq_n_f32(0.693145751953125)), kf, vdupq_n_f32(1.428606765330187e-6));
    let mut p = vdupq_n_f32(0.0013888889);
    p = vfmaq_f32(vdupq_n_f32(0.008333334), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041666668), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let ki = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
    let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ki));
    vmulq_f32(p, pow2k)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_fast_softplus(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let u = neon_fast_exp(vnegq_f32(vabsq_f32(x)));
    let t = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2.0)));
    let t2 = vmulq_f32(t, t);
    let mut poly = vdupq_n_f32(1.0 / 9.0);
    poly = vfmaq_f32(vdupq_n_f32(1.0 / 7.0), poly, t2);
    poly = vfmaq_f32(vdupq_n_f32(1.0 / 5.0), poly, t2);
    poly = vfmaq_f32(vdupq_n_f32(1.0 / 3.0), poly, t2);
    poly = vfmaq_f32(vdupq_n_f32(1.0), poly, t2);
    let log1p = vmulq_f32(vaddq_f32(t, t), poly);
    vaddq_f32(vmaxq_f32(x, zero), log1p)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_fast_tanh(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let abs_x = vabsq_f32(x);
    let e = neon_fast_exp(vmulq_f32(abs_x, vdupq_n_f32(-2.0)));
    let one = vdupq_n_f32(1.0);
    let mag = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    let sign_mask = vdupq_n_u32(0x8000_0000);
    vreinterpretq_f32_u32(vorrq_u32(
        vandq_u32(vreinterpretq_u32_f32(x), sign_mask),
        vreinterpretq_u32_f32(mag),
    ))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_swoosh_affine_inplace(
    x: &mut [f32],
    a_in: f32,
    b_in: f32,
    a_sp: f32,
    a_lin: f32,
    c_off: f32,
) {
    use std::arch::aarch64::*;
    let n = x.len();
    let p = x.as_mut_ptr();
    let va_in = vdupq_n_f32(a_in);
    let vb_in = vdupq_n_f32(b_in);
    let va_sp = vdupq_n_f32(a_sp);
    let va_lin = vdupq_n_f32(a_lin);
    let vc = vdupq_n_f32(c_off);
    let mut i = 0;
    while i + 4 <= n {
        let vx = vld1q_f32(p.add(i));
        let z = vfmaq_f32(vb_in, va_in, vx);
        let sp = neon_fast_softplus(z);
        let y = vfmaq_f32(vfmaq_f32(vc, va_lin, vx), va_sp, sp);
        vst1q_f32(p.add(i), y);
        i += 4;
    }
    while i < n {
        let t = *p.add(i);
        let z = a_in * t + b_in;
        *p.add(i) = a_sp * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln()) + a_lin * t + c_off;
        i += 1;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::softmax_inplace(x86::X86Simd::active(), x);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if x.is_empty() {
            return;
        }
        unsafe {
            use std::arch::aarch64::*;
            let n = x.len();
            let p = x.as_mut_ptr();
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 4 <= n {
                vmax = vmaxq_f32(vmax, vld1q_f32(p.add(i)));
                i += 4;
            }
            let mut mx = vmaxvq_f32(vmax);
            while i < n {
                mx = mx.max(*p.add(i));
                i += 1;
            }
            let vmx = vdupq_n_f32(mx);
            let mut vsum = vdupq_n_f32(0.0);
            i = 0;
            while i + 4 <= n {
                let e = neon_fast_exp(vsubq_f32(vld1q_f32(p.add(i)), vmx));
                vst1q_f32(p.add(i), e);
                vsum = vaddq_f32(vsum, e);
                i += 4;
            }
            let mut sum = vaddvq_f32(vsum);
            while i < n {
                let e = (*p.add(i) - mx).exp();
                *p.add(i) = e;
                sum += e;
                i += 1;
            }
            let inv = 1.0 / sum;
            let vinv = vdupq_n_f32(inv);
            i = 0;
            while i + 4 <= n {
                vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), vinv));
                i += 4;
            }
            while i < n {
                *p.add(i) *= inv;
                i += 1;
            }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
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
}

pub fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::layer_norm_inplace(x86::X86Simd::active(), x, w, b, eps);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let d = w.len();
        let inv_d = 1.0 / d as f32;
        let wp = w.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            for row in x.chunks_exact_mut(d) {
                let rp = row.as_mut_ptr();
                let mut vs = vdupq_n_f32(0.0);
                let mut i = 0;
                while i + 4 <= d {
                    vs = vaddq_f32(vs, vld1q_f32(rp.add(i)));
                    i += 4;
                }
                let mut s = vaddvq_f32(vs);
                while i < d { s += *rp.add(i); i += 1; }
                let mean = s * inv_d;
                let vmean = vdupq_n_f32(mean);
                let mut vv = vdupq_n_f32(0.0);
                i = 0;
                while i + 4 <= d {
                    let t = vsubq_f32(vld1q_f32(rp.add(i)), vmean);
                    vv = vfmaq_f32(vv, t, t);
                    i += 4;
                }
                let mut var = vaddvq_f32(vv);
                while i < d { let t = *rp.add(i) - mean; var += t * t; i += 1; }
                let inv = 1.0 / (var * inv_d + eps).sqrt();
                let vinv = vdupq_n_f32(inv);
                i = 0;
                while i + 4 <= d {
                    let t = vmulq_f32(vsubq_f32(vld1q_f32(rp.add(i)), vmean), vinv);
                    let y = vfmaq_f32(vld1q_f32(bp.add(i)), t, vld1q_f32(wp.add(i)));
                    vst1q_f32(rp.add(i), y);
                    i += 4;
                }
                while i < d {
                    *rp.add(i) = (*rp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                    i += 1;
                }
            }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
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

#[inline]
pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::vec_add(x86::X86Simd::active(), dst, src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(dp.add(i), vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i))));
                i += 4;
            }
            while i < n { *dp.add(i) += *sp.add(i); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

#[inline]
pub fn vec_fmadd_slice_inplace(dst: &mut [f32], a: &[f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::vec_fmadd_slice(x86::X86Simd::active(), dst, a, b);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = dst.len().min(a.len()).min(b.len());
        let dp = dst.as_mut_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
                i += 4;
            }
            while i < n { *dp.add(i) += *ap.add(i) * *bp.add(i); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d += x * y;
    }
}

#[inline]
pub fn vec_axpy_inplace(dst: &mut [f32], s: f32, src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::vec_axpy(x86::X86Simd::active(), dst, s, src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let vs = vdupq_n_f32(s);
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), vs, vld1q_f32(sp.add(i))));
                i += 4;
            }
            while i < n { *dp.add(i) += s * *sp.add(i); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for (d, &x) in dst.iter_mut().zip(src) {
        *d += s * x;
    }
}

pub fn gelu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::gelu_inplace(x86::X86Simd::active(), x);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = x.len();
        let p = x.as_mut_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let vhalf = vdupq_n_f32(0.5);
            let vone = vdupq_n_f32(1.0);
            let vk0 = vdupq_n_f32(0.7978845608);
            let vk1 = vdupq_n_f32(0.044715);
            let mut i = 0;
            while i + 4 <= n {
                let t = vld1q_f32(p.add(i));
                let t3 = vmulq_f32(vmulq_f32(t, t), t);
                let u = vmulq_f32(vk0, vfmaq_f32(t, vk1, t3));
                let y = vmulq_f32(vmulq_f32(vhalf, t), vaddq_f32(vone, neon_fast_tanh(u)));
                vst1q_f32(p.add(i), y);
                i += 4;
            }
            while i < n {
                let t = *p.add(i);
                *p.add(i) = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
                i += 1;
            }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for v in x.iter_mut() {
        let t = *v;
        *v = 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh());
    }
}

pub fn swoosh_l_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::swoosh_affine_inplace(x86::X86Simd::active(), x, 1.0, -4.0, 1.0, -0.08, -0.035);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_swoosh_affine_inplace(x, 1.0, -4.0, 1.0, -0.08, -0.035) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for v in x.iter_mut() {
        let t = *v;
        let z = t - 4.0;
        *v = z.max(0.0) + (1.0 + (-z.abs()).exp()).ln() - 0.08 * t - 0.035;
    }
}

pub fn swoosh_r_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::swoosh_affine_inplace(x86::X86Simd::active(), x, 1.0, -1.0, 1.0, -0.08, -0.313261687);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_swoosh_affine_inplace(x, 1.0, -1.0, 1.0, -0.08, -0.313261687) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for v in x.iter_mut() {
        let t = *v;
        let z = t - 1.0;
        *v = z.max(0.0) + (1.0 + (-z.abs()).exp()).ln() - 0.08 * t - 0.313261687;
    }
}

pub fn swash_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::swoosh_affine_inplace(x86::X86Simd::active(), x, 4.0, -1.0, 0.25, -0.08, -0.078_315_42);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_swoosh_affine_inplace(x, 4.0, -1.0, 0.25, -0.08, -0.078_315_42) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for v in x.iter_mut() {
        let t = *v;
        let z = 4.0 * t - 1.0;
        *v = 0.25 * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln()) - 0.08 * t - 0.078_315_42;
    }
}

pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::silu_inplace(x86::X86Simd::active(), x);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = x.len();
        let p = x.as_mut_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let vone = vdupq_n_f32(1.0);
            let mut i = 0;
            while i + 4 <= n {
                let vx = vld1q_f32(p.add(i));
                let e = neon_fast_exp(vnegq_f32(vx));
                vst1q_f32(p.add(i), vdivq_f32(vx, vaddq_f32(vone, e)));
                i += 4;
            }
            while i < n { let t = *p.add(i); *p.add(i) = t * sigmoid(t); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for v in x.iter_mut() {
        *v = *v * sigmoid(*v);
    }
}

#[inline]
pub fn sigmoid_gate_mul_inplace(dst: &mut [f32], a: &[f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::sigmoid_gate_mul(x86::X86Simd::active(), dst, a, b);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = dst.len().min(a.len()).min(b.len());
        let dp = dst.as_mut_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let vone = vdupq_n_f32(1.0);
            let mut i = 0;
            while i + 4 <= n {
                let va = vld1q_f32(ap.add(i));
                let vb = vld1q_f32(bp.add(i));
                let e = neon_fast_exp(vnegq_f32(vb));
                vst1q_f32(dp.add(i), vdivq_f32(va, vaddq_f32(vone, e)));
                i += 4;
            }
            while i < n { *dp.add(i) = *ap.add(i) * sigmoid(*bp.add(i)); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
        *d = av * sigmoid(bv);
    }
}

#[inline]
pub fn add_tanh_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        let dp = dst.as_mut_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let mut i = 0;
            while i + 4 <= n {
                let s = vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                vst1q_f32(dp.add(i), neon_fast_tanh(s));
                i += 4;
            }
            while i < n {
                *dp.add(i) = tanh(*ap.add(i) + *bp.add(i));
                i += 1;
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        dst[i] = tanh(a[i] + b[i]);
    }
}

#[inline]
pub fn tanh_mul_inplace(dst: &mut [f32], a: &[f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        x86::tanh_mul(x86::X86Simd::active(), dst, a, b);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = dst.len().min(a.len()).min(b.len());
        let dp = dst.as_mut_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let mut i = 0;
            while i + 4 <= n {
                let va = vld1q_f32(ap.add(i));
                let vb = vld1q_f32(bp.add(i));
                vst1q_f32(dp.add(i), vmulq_f32(vb, neon_fast_tanh(va)));
                i += 4;
            }
            while i < n { *dp.add(i) = *bp.add(i) * tanh(*ap.add(i)); i += 1; }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
        *d = bv * tanh(av);
    }
}

#[inline]
pub fn max_slice(v: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let n = v.len();
        let p = v.as_ptr();
        unsafe {
            use std::arch::aarch64::*;
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 4 <= n {
                vmax = vmaxq_f32(vmax, vld1q_f32(p.add(i)));
                i += 4;
            }
            let mut mx = vmaxvq_f32(vmax);
            while i < n {
                mx = mx.max(*p.add(i));
                i += 1;
            }
            return mx;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[inline]
pub fn log_sum_exp(v: &[f32], max: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        return x86::log_sum_exp(x86::X86Simd::active(), v, max);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = v.len();
        let p = v.as_ptr();
        let s = unsafe {
            use std::arch::aarch64::*;
            let vmx = vdupq_n_f32(max);
            let mut vsum = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 4 <= n {
                vsum = vaddq_f32(vsum, neon_fast_exp(vsubq_f32(vld1q_f32(p.add(i)), vmx)));
                i += 4;
            }
            let mut acc = vaddvq_f32(vsum);
            while i < n {
                acc += exp(*p.add(i) - max);
                i += 1;
            }
            acc
        };
        return max + ln(s);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let s: f32 = v.iter().map(|&x| exp(x - max)).sum();
        max + ln(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_gemm_matches_f32_reference_i4_and_i8() {
        let n = 135; // non-multiple of 4 and > 128 to exercise column-parallel small-M too
        let k = 96;
        let group = 32;
        for bits in [4u8, 8u8] {
            let mut w_f32 = vec![0.0f32; n * k];
            let q = Quant::from_fn(
                n,
                k,
                bits,
                group,
                |r, c| {
                    let v = ((r * 13 + c * 7) % 15) as i8 - 7;
                    if bits == 4 { v } else { v.saturating_mul(8) }
                },
                |r, g| 0.01 * ((r + g) % 5 + 1) as f32,
            );
            for r in 0..n {
                for c in 0..k {
                    let v = ((r * 13 + c * 7) % 15) as i8 - 7;
                    let code = if bits == 4 { v } else { v.saturating_mul(8) };
                    let sc = 0.01 * ((r + c / group) % 5 + 1) as f32;
                    w_f32[r * k + c] = code as f32 * sc;
                }
            }
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.003 - 0.1).collect();
            let lin_q = Linear { w: Weight::Int(q), b: Some(bias.clone()) };
            let lin_f = Linear { w: Weight::F32(Packed::from_rows(&w_f32, n, k)), b: Some(bias) };

            for m in [1usize, 2, 4, 5, 37] {
                let a: Vec<f32> = (0..m * k)
                    .map(|i| (i as f32 * 0.17).sin() * 0.8 + (i as f32 * 0.03).cos() * 0.3)
                    .collect();
                let out_q = par::with_threads(4, || lin_q.run(&a, m));
                let out_f = lin_f.run(&a, m);
                let mut max_err = 0.0f32;
                for (&x, &y) in out_q.iter().zip(&out_f) {
                    max_err = max_err.max((x - y).abs());
                }
                assert!(
                    max_err < 0.08,
                    "bits={bits} m={m} max_err={max_err} too high"
                );
            }
        }
    }

    #[test]
    fn activations_and_reductions_match_scalar_libm() {
        let src: Vec<f32> = (0..67).map(|i| (i as f32 - 33.0) * 0.27).collect();
        let src_b: Vec<f32> = (0..67).map(|i| ((i as f32) * 0.19).cos() * 2.5).collect();

        // softmax_inplace
        let mut sm = src.clone();
        softmax_inplace(&mut sm);
        let mx = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ref_sm_raw: Vec<f32> = src.iter().map(|&v| (v - mx).exp()).collect();
        let ref_sm_sum: f32 = ref_sm_raw.iter().sum();
        for (&g, &r) in sm.iter().zip(&ref_sm_raw) {
            assert!((g - r / ref_sm_sum).abs() < 1e-5, "softmax diff");
        }

        // log_sum_exp
        let lse = log_sum_exp(&src, mx);
        let ref_lse = mx + ref_sm_sum.ln();
        assert!((lse - ref_lse).abs() < 1e-5, "lse diff: {lse} vs {ref_lse}");

        // swoosh_l, swoosh_r, swash, silu, gelu
        for (name, f, ref_f) in [
            ("swoosh_l", swoosh_l_inplace as fn(&mut [f32]), (|t: f32| { let z = t - 4.0; z.max(0.0) + (1.0 + (-z.abs()).exp()).ln() - 0.08 * t - 0.035 }) as fn(f32) -> f32),
            ("swoosh_r", swoosh_r_inplace as fn(&mut [f32]), (|t: f32| { let z = t - 1.0; z.max(0.0) + (1.0 + (-z.abs()).exp()).ln() - 0.08 * t - 0.313261687 }) as fn(f32) -> f32),
            ("swash", swash_inplace as fn(&mut [f32]), (|t: f32| { let z = 4.0 * t - 1.0; 0.25 * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln()) - 0.08 * t - 0.078_315_42 }) as fn(f32) -> f32),
            ("silu", silu_inplace as fn(&mut [f32]), (|t: f32| t / (1.0 + (-t).exp())) as fn(f32) -> f32),
            ("gelu", gelu_inplace as fn(&mut [f32]), (|t: f32| 0.5 * t * (1.0 + (0.7978845608 * (t + 0.044715 * t * t * t)).tanh())) as fn(f32) -> f32),
        ] {
            let mut got = src.clone();
            f(&mut got);
            for (&g, &x) in got.iter().zip(&src) {
                let r = ref_f(x);
                assert!((g - r).abs() < 2e-5, "{name} mismatch at {x}: {g} vs {r}");
            }
        }

        // sigmoid_gate_mul_inplace & tanh_mul_inplace
        let mut g1 = vec![0.0f32; src.len()];
        let mut g2 = vec![0.0f32; src.len()];
        sigmoid_gate_mul_inplace(&mut g1, &src, &src_b);
        tanh_mul_inplace(&mut g2, &src, &src_b);
        for i in 0..src.len() {
            let r1 = src[i] / (1.0 + (-src_b[i]).exp());
            let r2 = src_b[i] * src[i].tanh();
            assert!((g1[i] - r1).abs() < 2e-5, "sigmoid_gate_mul mismatch");
            assert!((g2[i] - r2).abs() < 2e-5, "tanh_mul mismatch");
        }

        // layer_norm_inplace
        let d = 19usize;
        let mut ln_x: Vec<f32> = (0..3 * d).map(|i| ((i as f32) * 0.31).sin() * 2.0).collect();
        let ln_w: Vec<f32> = (0..d).map(|i| 0.5 + 0.05 * i as f32).collect();
        let ln_b: Vec<f32> = (0..d).map(|i| -0.2 + 0.03 * i as f32).collect();
        let ln_orig = ln_x.clone();
        layer_norm_inplace(&mut ln_x, &ln_w, &ln_b, 1e-5);
        for r in 0..3 {
            let row = &ln_orig[r * d..(r + 1) * d];
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..d {
                let want = (row[i] - mean) * inv * ln_w[i] + ln_b[i];
                assert!((ln_x[r * d + i] - want).abs() < 1e-5, "layer_norm mismatch");
            }
        }
    }
}
