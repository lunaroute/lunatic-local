// Each lane is a frame. Four groups reuse one broadcast of the same weight.
#[derive(Clone, Copy, Default)]
#[repr(align(32))]
struct Frames {
    q: [[[i32; 8]; 4]; 8],
    scale: [[f32; 8]; 4],
    sum: [[f32; 8]; 4],
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quant_block<const DECODER: bool>(x: &[f32]) -> (__m256i, f32, f32) {
    debug_assert_eq!(x.len(), 32);
    let v: [__m256; 4] = std::array::from_fn(|i| unsafe { _mm256_loadu_ps(x.as_ptr().add(i * 8)) });
    let a = v.map(|z| _mm256_andnot_ps(_mm256_set1_ps(-0.), z));
    let mx = _mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3]));
    let mx = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps::<1>(mx));
    let mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
    let d = _mm_cvtss_f32(_mm_max_ss(mx, _mm_shuffle_ps::<85>(mx, mx))) / 127.;
    let inv = _mm256_set1_ps(if d > 0. { d.recip() } else { 0. });
    let q = v.map(|z| {
        let f = _mm256_mul_ps(z, inv);
        if DECODER {
            // As in f32::round, bias by the float just below 0.5, with the input sign.
            let bias = _mm256_or_ps(
                _mm256_and_ps(f, _mm256_set1_ps(-0.)),
                _mm256_set1_ps(f32::from_bits(0x3eff_ffff)),
            );
            _mm256_cvttps_epi32(_mm256_add_ps(f, bias))
        } else {
            _mm256_cvtps_epi32(f)
        }
    });
    let packed = _mm256_packs_epi16(
        _mm256_packs_epi32(q[0], q[1]),
        _mm256_packs_epi32(q[2], q[3]),
    );
    // AVX2 packs each 128-bit half independently; restore feature order.
    let ordered = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    (ordered, d, x.iter().sum())
}

#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn gemm_int(
    mat: &PackedMat,
    x: &[f32],
    m: usize,
    y: &mut [f32],
    pool: &Pool,
    vnni: bool,
) {
    assert_eq!(mat.fmt, WeightFmt::Q4_1);
    assert_eq!(x.len(), m * mat.k);
    assert_eq!(y.len(), m * mat.rows);
    let nb = mat.k / 32;
    assert_eq!(mat.codes.len(), mat.rows * nb * 16);
    assert_eq!(mat.params.len(), mat.rows * nb * 4);
    let count = m.div_ceil(32) * nb;
    let mut frames = vec![Frames::default(); count];
    let ptr = SyncPtr(frames.as_mut_ptr());
    // Partition by packed blocks, never by frame: eight frames share each vector.
    let chunk = count.div_ceil(pool.threads());
    pool.run(&|id| {
        for index in id * chunk..((id + 1) * chunk).min(count) {
            let start = index / nb * 32;
            let mut f = Frames::default();
            for t in start..(start + 32).min(m) {
                let off = t * mat.k + index % nb * 32;
                let xb = &x[off..off + 32];
                let g = t / 8 % 4;
                let lane = t % 8;
                let (q, d, sum) = unsafe { quant_block::<false>(xb) };
                f.scale[g][lane] = d;
                f.sum[g][lane] = sum;
                let words: [i32; 8] = unsafe { std::mem::transmute(q) };
                for j in 0..8 {
                    f.q[j][g][lane] = words[j];
                }
            }
            unsafe { ptr.write(index, f) };
        }
    });
    let next = AtomicUsize::new(0);
    let dst = SyncPtr(y.as_mut_ptr());
    let tiles = mat.rows.div_ceil(16);
    let kernel = if vnni { frame_vnni } else { frame_avx2 };
    pool.run(&|_| loop {
        let tile = next.fetch_add(1, Ordering::Relaxed);
        if tile >= tiles * m.div_ceil(32) {
            break;
        }
        let t = tile / tiles * 32;
        let r = tile % tiles * 16;
        let f = &frames[t / 32 * nb..][..nb];
        // Each worker owns a disjoint 32-frame by 16-output rectangle.
        unsafe { kernel(mat, f, dst, t, (t + 32).min(m), r, (r + 16).min(mat.rows)) };
    });
}

#[target_feature(enable = "avx2,f16c,fma,avxvnni")]
unsafe fn frame_vnni(
    mat: &PackedMat,
    f: &[Frames],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r: usize,
    r1: usize,
) {
    unsafe { frame_tile::<true>(mat, f, dst, t, end, r, r1) }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn frame_avx2(
    mat: &PackedMat,
    f: &[Frames],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r: usize,
    r1: usize,
) {
    unsafe { frame_tile::<false>(mat, f, dst, t, end, r, r1) }
}

#[inline(always)]
unsafe fn frame_tile<const VNNI: bool>(
    mat: &PackedMat,
    frames: &[Frames],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r0: usize,
    r1: usize,
) {
    unsafe {
        for r in r0..r1 {
            let mut acc = [_mm256_setzero_ps(); 4];
            for (b, f) in frames.iter().enumerate() {
                let block = r * frames.len() + b;
                let p = mat.params.as_ptr();
                let d = _mm256_set1_ps(rd_f16(p, block * 4));
                let min = _mm256_set1_ps(rd_f16(p, block * 4 + 2));
                let mut dot = [_mm256_setzero_si256(); 4];
                for j in 0..8 {
                    let packed = mat
                        .codes
                        .as_ptr()
                        .add(block * 16 + (j % 4) * 4)
                        .cast::<i32>()
                        .read_unaligned();
                    let w = _mm256_set1_epi32((packed >> ((j / 4) * 4)) & 0x0f0f0f0f);
                    for g in 0..4 {
                        let q = _mm256_loadu_si256(f.q[j][g].as_ptr().cast());
                        dot[g] = if VNNI {
                            _mm256_dpbusd_avx_epi32(dot[g], w, q)
                        } else {
                            // 16 products per i16 lane: 16 * 15 * 128 fits without saturation.
                            _mm256_add_epi16(dot[g], _mm256_maddubs_epi16(w, q))
                        };
                    }
                }
                for g in 0..4 {
                    if !VNNI {
                        dot[g] = _mm256_madd_epi16(dot[g], _mm256_set1_epi16(1));
                    }
                    let scale = _mm256_loadu_ps(f.scale[g].as_ptr());
                    let sum = _mm256_loadu_ps(f.sum[g].as_ptr());
                    // Q4_1's minimum multiplies the original (unquantized) frame sum.
                    acc[g] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(dot[g]),
                        _mm256_mul_ps(scale, d),
                        _mm256_fmadd_ps(sum, min, acc[g]),
                    );
                }
            }
            let lanes: [f32; 32] = std::mem::transmute(acc);
            for (j, &value) in lanes.iter().enumerate().take(end - t) {
                dst.write((t + j) * mat.rows + r, value);
            }
        }
    }
}

// AVX-512 VNNI encoder GEMM: 16 lanes per zmm cover 64 frames in four groups.
#[repr(align(64))]
pub(crate) struct Frames512 {
    q: [[[i32; 16]; 4]; 8],
    scale: [[f32; 16]; 4],
    sum: [[f32; 16]; 4],
    qbias128: [[i32; 16]; 4],
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
pub(crate) unsafe fn pack_frames_avx512(x: &[f32], m: usize, k: usize, pool: &Pool) -> Vec<Frames512> {
    assert_eq!(x.len(), m * k);
    let nb = k / 32;
    let count = m.div_ceil(64) * nb;
    let mut frames: Vec<std::mem::MaybeUninit<Frames512>> = Vec::with_capacity(count);
    // SAFETY: Every element `0..count` is fully initialized by the parallel
    // quantization pass below before `frames` is returned as `Vec<Frames512>`.
    unsafe { frames.set_len(count) };
    let ptr = SyncPtr(frames.as_mut_ptr().cast::<Frames512>());
    let next_q = AtomicUsize::new(0);
    let q_step = (count / (pool.threads() * 8)).clamp(1, 16);
    pool.run(&|_| {
        let ptr = &ptr;
        let bias_w = _mm512_set1_epi32(0x8080_8080u32 as i32);
        loop {
            let base = next_q.fetch_add(q_step, Ordering::Relaxed);
            if base >= count {
                break;
            }
            for index in base..(base + q_step).min(count) {
                let start = index / nb * 64;
                let valid = (m - start).min(64);
                let dst_f = unsafe { ptr.0.add(index) };
                if valid < 64 {
                    unsafe { std::ptr::write_bytes(dst_f, 0, 1) };
                }
                let k_off = index % nb * 32;
                for local in 0..valid {
                    let t = start + local;
                    let off = t * k + k_off;
                    let xb = &x[off..off + 32];
                    let g = local / 16;
                    let lane = local % 16;
                    let (q, d, sum) = unsafe { quant_block::<false>(xb) };
                    let words: [i32; 8] = unsafe { std::mem::transmute(q) };
                    unsafe {
                        (*dst_f).scale[g][lane] = d;
                        (*dst_f).sum[g][lane] = sum;
                        for j in 0..8 {
                            (*dst_f).q[j][g][lane] = words[j];
                        }
                    }
                }
                unsafe {
                    for g in 0..4 {
                        let mut qb = _mm512_setzero_si512();
                        for j in 0..8 {
                            let qv =
                                _mm512_loadu_si512((*dst_f).q[j][g].as_ptr().cast::<__m512i>());
                            qb = _mm512_dpbusd_epi32(qb, bias_w, qv);
                        }
                        _mm512_storeu_si512(
                            (*dst_f).qbias128[g].as_mut_ptr().cast::<__m512i>(),
                            qb,
                        );
                    }
                }
            }
        }
    });
    let raw = frames.as_mut_ptr().cast::<Frames512>();
    let cap = frames.capacity();
    std::mem::forget(frames);
    unsafe { Vec::from_raw_parts(raw, count, cap) }
}

// Signed Q8_0 weights × pre-packed int8 `Frames512` activations using unsigned
// `vpdpbusd` via `(w_s8 ^ 0x80)` and subtracting `128 * x_sum` per 32-element block:
//   sum_i w_i * xq_i = sum_i ((w_i + 128) * xq_i) - 128 * sum_i xq_i
// And since `x_sum = sum_i x_i ≈ scale_x * sum_i xq_i`, we compute the exact
// integer sum `sum_i xq_i` via `vpdpbusd(0x80808080, q)` so Q8_0 dot products
// are 100% exact wrt quantized int8 activations!
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
pub(crate) unsafe fn gemm_q8_prepacked_avx512(
    mat: &PackedMat,
    frames: &[Frames512],
    m: usize,
    y: &mut [f32],
    pool: &Pool,
) {
    assert_eq!(mat.fmt, WeightFmt::Q8_0);
    assert_eq!(y.len(), m * mat.rows);
    let nb = mat.k / 32;
    assert_eq!(frames.len(), m.div_ceil(64) * nb);
    assert_eq!(mat.codes.len(), mat.rows * nb * 32);
    assert_eq!(mat.params.len(), mat.rows * nb * 2);
    let next = AtomicUsize::new(0);
    let dst = SyncPtr(y.as_mut_ptr());
    let row_tiles = mat.rows.div_ceil(16);
    let m_tiles = m.div_ceil(64);
    let total_tiles = row_tiles * m_tiles;
    let step = if total_tiles >= pool.threads() * 64 { 4 } else { 1 };
    pool.run(&|_| loop {
        let base = next.fetch_add(step, Ordering::Relaxed);
        if base >= total_tiles {
            break;
        }
        for tile in base..(base + step).min(total_tiles) {
            let r = (tile / m_tiles) * 16;
            let t = (tile % m_tiles) * 64;
            let f = &frames[t / 64 * nb..][..nb];
            unsafe {
                frame_q8_vnni_512(mat, f, dst, t, (t + 64).min(m), r, (r + 16).min(mat.rows))
            };
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
#[inline]
unsafe fn store_transpose_4x16(
    a0: __m512,
    a1: __m512,
    a2: __m512,
    a3: __m512,
    dst: *mut f32,
    stride: usize,
    valid: usize,
) {
    unsafe {
        if valid == 16 {
            macro_rules! quad {
                ($imm:expr, $base:expr) => {{
                    let r0 = _mm512_extractf32x4_ps::<$imm>(a0);
                    let r1 = _mm512_extractf32x4_ps::<$imm>(a1);
                    let r2 = _mm512_extractf32x4_ps::<$imm>(a2);
                    let r3 = _mm512_extractf32x4_ps::<$imm>(a3);
                    let t01 = _mm_unpacklo_ps(r0, r1);
                    let t23 = _mm_unpacklo_ps(r2, r3);
                    let u01 = _mm_unpackhi_ps(r0, r1);
                    let u23 = _mm_unpackhi_ps(r2, r3);
                    let p0 = dst.add(($base) * stride);
                    _mm_storeu_ps(p0, _mm_movelh_ps(t01, t23));
                    _mm_storeu_ps(p0.add(stride), _mm_movehl_ps(t23, t01));
                    _mm_storeu_ps(p0.add(2 * stride), _mm_movelh_ps(u01, u23));
                    _mm_storeu_ps(p0.add(3 * stride), _mm_movehl_ps(u23, u01));
                }};
            }
            quad!(0, 0);
            quad!(1, 4);
            quad!(2, 8);
            quad!(3, 12);
            return;
        }
        let mut lanes = [[0.0f32; 16]; 4];
        _mm512_storeu_ps(lanes[0].as_mut_ptr(), a0);
        _mm512_storeu_ps(lanes[1].as_mut_ptr(), a1);
        _mm512_storeu_ps(lanes[2].as_mut_ptr(), a2);
        _mm512_storeu_ps(lanes[3].as_mut_ptr(), a3);
        for local in 0..valid {
            let row4 = _mm_setr_ps(
                lanes[0][local],
                lanes[1][local],
                lanes[2][local],
                lanes[3][local],
            );
            _mm_storeu_ps(dst.add(local * stride), row4);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
unsafe fn frame_q8_vnni_512(
    mat: &PackedMat,
    frames: &[Frames512],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let nb = frames.len();
        let code_row = nb * 32;
        let param_row = nb * 2;
        let codes = mat.codes.as_ptr();
        let params = mat.params.as_ptr();
        let count = end - t;
        let groups = count.div_ceil(16).min(4);
        let mut r = r0;
        while r + 4 <= r1 {
            if groups == 4 {
                let mut acc = [[_mm512_setzero_ps(); 4]; 4];
                for (b, f) in frames.iter().enumerate() {
                    let pbase = params.add(r * param_row + b * 2);
                    let cbase = codes.add(r * code_row + b * 32);
                    let mut dot = [[_mm512_setzero_si512(); 4]; 4];
                    for j in 0..8 {
                        let q0 = _mm512_loadu_si512(f.q[j][0].as_ptr().cast::<__m512i>());
                        let q1 = _mm512_loadu_si512(f.q[j][1].as_ptr().cast::<__m512i>());
                        let q2 = _mm512_loadu_si512(f.q[j][2].as_ptr().cast::<__m512i>());
                        let q3 = _mm512_loadu_si512(f.q[j][3].as_ptr().cast::<__m512i>());
                        let cj = cbase.add(j * 4);
                        for rr in 0..4 {
                            let packed = cj.add(rr * code_row).cast::<i32>().read_unaligned();
                            let w = _mm512_set1_epi32(packed ^ (0x8080_8080u32 as i32));
                            dot[rr][0] = _mm512_dpbusd_epi32(dot[rr][0], w, q0);
                            dot[rr][1] = _mm512_dpbusd_epi32(dot[rr][1], w, q1);
                            dot[rr][2] = _mm512_dpbusd_epi32(dot[rr][2], w, q2);
                            dot[rr][3] = _mm512_dpbusd_epi32(dot[rr][3], w, q3);
                        }
                    }
                    for g in 0..4 {
                        let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                        let qb = _mm512_loadu_si512(f.qbias128[g].as_ptr().cast::<__m512i>());
                        for rr in 0..4 {
                            let d = _mm512_set1_ps(rd_f16(pbase.add(rr * param_row), 0));
                            let sdot = _mm512_sub_epi32(dot[rr][g], qb);
                            acc[rr][g] = _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(sdot),
                                _mm512_mul_ps(scale, d),
                                acc[rr][g],
                            );
                        }
                    }
                }
                for g in 0..4 {
                    let g_valid = count.saturating_sub(g * 16).min(16);
                    store_transpose_4x16(
                        acc[0][g],
                        acc[1][g],
                        acc[2][g],
                        acc[3][g],
                        dst.0.add((t + g * 16) * mat.rows + r),
                        mat.rows,
                        g_valid,
                    );
                }
            } else {
                for g in 0..groups {
                    let mut acc = [_mm512_setzero_ps(); 4];
                    for (b, f) in frames.iter().enumerate() {
                        let pbase = params.add(r * param_row + b * 2);
                        let cbase = codes.add(r * code_row + b * 32);
                        let mut dot = [_mm512_setzero_si512(); 4];
                        for j in 0..8 {
                            let q = _mm512_loadu_si512(f.q[j][g].as_ptr().cast::<__m512i>());
                            let cj = cbase.add(j * 4);
                            for rr in 0..4 {
                                let packed = cj.add(rr * code_row).cast::<i32>().read_unaligned();
                                let w = _mm512_set1_epi32(packed ^ (0x8080_8080u32 as i32));
                                dot[rr] = _mm512_dpbusd_epi32(dot[rr], w, q);
                            }
                        }
                        let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                        let qb = _mm512_loadu_si512(f.qbias128[g].as_ptr().cast::<__m512i>());
                        for rr in 0..4 {
                            let d = _mm512_set1_ps(rd_f16(pbase.add(rr * param_row), 0));
                            let sdot = _mm512_sub_epi32(dot[rr], qb);
                            acc[rr] = _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(sdot),
                                _mm512_mul_ps(scale, d),
                                acc[rr],
                            );
                        }
                    }
                    let g_valid = count.saturating_sub(g * 16).min(16);
                    store_transpose_4x16(
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                        dst.0.add((t + g * 16) * mat.rows + r),
                        mat.rows,
                        g_valid,
                    );
                }
            }
            r += 4;
        }
        while r < r1 {
            for g in 0..groups {
                let mut acc = _mm512_setzero_ps();
                for (b, f) in frames.iter().enumerate() {
                    let d = _mm512_set1_ps(rd_f16(params.add(r * param_row + b * 2), 0));
                    let cbase = codes.add(r * code_row + b * 32);
                    let mut dot = _mm512_setzero_si512();
                    for j in 0..8 {
                        let q = _mm512_loadu_si512(f.q[j][g].as_ptr().cast::<__m512i>());
                        let packed = cbase.add(j * 4).cast::<i32>().read_unaligned();
                        let w = _mm512_set1_epi32(packed ^ (0x8080_8080u32 as i32));
                        dot = _mm512_dpbusd_epi32(dot, w, q);
                    }
                    let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                    let qb = _mm512_loadu_si512(f.qbias128[g].as_ptr().cast::<__m512i>());
                    let sdot = _mm512_sub_epi32(dot, qb);
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sdot), _mm512_mul_ps(scale, d), acc);
                }
                let mut lanes = [0.0f32; 16];
                _mm512_storeu_ps(lanes.as_mut_ptr(), acc);
                let g_valid = count.saturating_sub(g * 16).min(16);
                for local in 0..g_valid {
                    dst.write((t + g * 16 + local) * mat.rows + r, lanes[local]);
                }
            }
            r += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
pub(super) unsafe fn gemm_int_avx512(
    mat: &PackedMat,
    x: &[f32],
    m: usize,
    y: &mut [f32],
    pool: &Pool,
) {
    assert_eq!(mat.fmt, WeightFmt::Q4_1);
    assert_eq!(x.len(), m * mat.k);
    assert_eq!(y.len(), m * mat.rows);
    let nb = mat.k / 32;
    assert_eq!(mat.codes.len(), mat.rows * nb * 16);
    assert_eq!(mat.params.len(), mat.rows * nb * 4);
    let frames_vec = unsafe { pack_frames_avx512(x, m, mat.k, pool) };
    let frames: &[Frames512] = &frames_vec;
    let next = AtomicUsize::new(0);
    let dst = SyncPtr(y.as_mut_ptr());
    let row_tiles = mat.rows.div_ceil(16);
    let m_tiles = m.div_ceil(64);
    let total_tiles = row_tiles * m_tiles;
    let step = if total_tiles >= pool.threads() * 64 { 4 } else { 1 };
    pool.run(&|_| loop {
        let base = next.fetch_add(step, Ordering::Relaxed);
        if base >= total_tiles {
            break;
        }
        for tile in base..(base + step).min(total_tiles) {
            // Row-outer order: consecutive tiles keep the same 16 weight rows
            // hot in L1/L2 across all 64-frame activation slices.
            let r = (tile / m_tiles) * 16;
            let t = (tile % m_tiles) * 64;
            let f = &frames[t / 64 * nb..][..nb];
            // Each worker owns a disjoint 64-frame by 16-output rectangle.
            unsafe { frame_vnni_512(mat, f, dst, t, (t + 64).min(m), r, (r + 16).min(mat.rows)) };
        }
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
unsafe fn frame_vnni_512(
    mat: &PackedMat,
    frames: &[Frames512],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let mut r = r0;
        while r + 4 <= r1 {
            frame_vnni_512_rows4(mat, frames, dst, t, end, r);
            r += 4;
        }
        while r + 2 <= r1 {
            frame_vnni_512_rows2(mat, frames, dst, t, end, r);
            r += 2;
        }
        while r < r1 {
            frame_vnni_512_row1(mat, frames, dst, t, end, r);
            r += 1;
        }
    }
}

// Four output rows × all active 16-frame groups (up to 64 frames): each 16-byte
// weight block is unpacked once and reused across up to 64 frames (vs 16 frames
// in the single-group loop), keeping 16 dot accumulators + 16 float accumulators
// in zmm registers with minimal activation reloads from L1.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
unsafe fn frame_vnni_512_rows4(
    mat: &PackedMat,
    frames: &[Frames512],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r: usize,
) {
    unsafe {
        let nb = frames.len();
        let code_row = nb * 16;
        let param_row = nb * 4;
        let codes = mat.codes.as_ptr();
        let params = mat.params.as_ptr();
        let count = end - t;
        let groups = count.div_ceil(16).min(4);
        if groups == 4 {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            for (b, f) in frames.iter().enumerate() {
                let pbase = params.add(r * param_row + b * 4);
                let cbase = codes.add(r * code_row + b * 16);
                let mut dot = [[_mm512_setzero_si512(); 4]; 4];
                for j in 0..8 {
                    let q0 = _mm512_loadu_si512(f.q[j][0].as_ptr().cast::<__m512i>());
                    let q1 = _mm512_loadu_si512(f.q[j][1].as_ptr().cast::<__m512i>());
                    let q2 = _mm512_loadu_si512(f.q[j][2].as_ptr().cast::<__m512i>());
                    let q3 = _mm512_loadu_si512(f.q[j][3].as_ptr().cast::<__m512i>());
                    let cj = cbase.add((j % 4) * 4);
                    let shift = (j / 4) * 4;
                    for rr in 0..4 {
                        let packed = cj.add(rr * code_row).cast::<i32>().read_unaligned();
                        let w = _mm512_set1_epi32((packed >> shift) & 0x0f0f0f0f);
                        dot[rr][0] = _mm512_dpbusd_epi32(dot[rr][0], w, q0);
                        dot[rr][1] = _mm512_dpbusd_epi32(dot[rr][1], w, q1);
                        dot[rr][2] = _mm512_dpbusd_epi32(dot[rr][2], w, q2);
                        dot[rr][3] = _mm512_dpbusd_epi32(dot[rr][3], w, q3);
                    }
                }
                for g in 0..4 {
                    let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                    let sum = _mm512_loadu_ps(f.sum[g].as_ptr());
                    for rr in 0..4 {
                        let p = pbase.add(rr * param_row);
                        let d = _mm512_set1_ps(rd_f16(p, 0));
                        let min = _mm512_set1_ps(rd_f16(p, 2));
                        acc[rr][g] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(dot[rr][g]),
                            _mm512_mul_ps(scale, d),
                            _mm512_fmadd_ps(sum, min, acc[rr][g]),
                        );
                    }
                }
            }
            for g in 0..4 {
                let g_valid = count.saturating_sub(g * 16).min(16);
                store_transpose_4x16(
                    acc[0][g],
                    acc[1][g],
                    acc[2][g],
                    acc[3][g],
                    dst.0.add((t + g * 16) * mat.rows + r),
                    mat.rows,
                    g_valid,
                );
            }
            return;
        }
        for g in 0..groups {
            let mut acc = [_mm512_setzero_ps(); 4];
            for (b, f) in frames.iter().enumerate() {
                let pbase = params.add(r * param_row + b * 4);
                let cbase = codes.add(r * code_row + b * 16);
                let mut dot = [_mm512_setzero_si512(); 4];
                for j in 0..8 {
                    let q = _mm512_loadu_si512(f.q[j][g].as_ptr().cast::<__m512i>());
                    let cj = cbase.add((j % 4) * 4);
                    let shift = (j / 4) * 4;
                    for rr in 0..4 {
                        let packed = cj.add(rr * code_row).cast::<i32>().read_unaligned();
                        let w = _mm512_set1_epi32((packed >> shift) & 0x0f0f0f0f);
                        dot[rr] = _mm512_dpbusd_epi32(dot[rr], w, q);
                    }
                }
                let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                let sum = _mm512_loadu_ps(f.sum[g].as_ptr());
                for rr in 0..4 {
                    let p = pbase.add(rr * param_row);
                    let d = _mm512_set1_ps(rd_f16(p, 0));
                    let min = _mm512_set1_ps(rd_f16(p, 2));
                    acc[rr] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(dot[rr]),
                        _mm512_mul_ps(scale, d),
                        _mm512_fmadd_ps(sum, min, acc[rr]),
                    );
                }
            }
            let g_valid = count.saturating_sub(g * 16).min(16);
            store_transpose_4x16(
                acc[0],
                acc[1],
                acc[2],
                acc[3],
                dst.0.add((t + g * 16) * mat.rows + r),
                mat.rows,
                g_valid,
            );
        }
    }
}

// Two output rows share every 64-byte frame load; one frame group is
// accumulated at a time so all eight weight broadcasts stay in registers.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
unsafe fn frame_vnni_512_rows2(
    mat: &PackedMat,
    frames: &[Frames512],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r: usize,
) {
    unsafe {
        let nb = frames.len();
        let code_row = nb * 16;
        let param_row = nb * 4;
        let codes = mat.codes.as_ptr();
        let params = mat.params.as_ptr();
        let count = end - t;
        // Skip trailing 16-frame groups that contain no active frames.
        let groups = count.div_ceil(16).min(4);
        for g in 0..groups {
            let mut acc = [_mm512_setzero_ps(); 2];
            for (b, f) in frames.iter().enumerate() {
                let pbase = params.add(r * param_row + b * 4);
                let cbase = codes.add(r * code_row + b * 16);
                let mut dot = [_mm512_setzero_si512(); 2];
                for j in 0..8 {
                    let q =
                        _mm512_loadu_si512(f.q[j][g].as_ptr().cast::<__m512i>());
                    let cj = cbase.add((j % 4) * 4);
                    let shift = (j / 4) * 4;
                    let p0 = cj.cast::<i32>().read_unaligned();
                    let p1 = cj.add(code_row).cast::<i32>().read_unaligned();
                    let w0 = _mm512_set1_epi32((p0 >> shift) & 0x0f0f0f0f);
                    let w1 = _mm512_set1_epi32((p1 >> shift) & 0x0f0f0f0f);
                    dot[0] = _mm512_dpbusd_epi32(dot[0], w0, q);
                    dot[1] = _mm512_dpbusd_epi32(dot[1], w1, q);
                }
                let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                let sum = _mm512_loadu_ps(f.sum[g].as_ptr());
                for (rr, dot) in dot.into_iter().enumerate() {
                    let p = pbase.add(rr * param_row);
                    let d = _mm512_set1_ps(rd_f16(p, 0));
                    let min = _mm512_set1_ps(rd_f16(p, 2));
                    // Q4_1's minimum multiplies the original (unquantized) frame sum.
                    acc[rr] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(dot),
                        _mm512_mul_ps(scale, d),
                        _mm512_fmadd_ps(sum, min, acc[rr]),
                    );
                }
            }
            let mut lanes = [[0.0f32; 16]; 2];
            for (rr, value) in acc.iter().enumerate() {
                _mm512_storeu_ps(lanes[rr].as_mut_ptr(), *value);
            }
            for (local, &value) in lanes[0].iter().enumerate() {
                let idx = g * 16 + local;
                if idx < count {
                    dst.write((t + idx) * mat.rows + r, value);
                }
            }
            for (local, &value) in lanes[1].iter().enumerate() {
                let idx = g * 16 + local;
                if idx < count {
                    dst.write((t + idx) * mat.rows + r + 1, value);
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2")]
unsafe fn frame_vnni_512_row1(
    mat: &PackedMat,
    frames: &[Frames512],
    dst: SyncPtr<f32>,
    t: usize,
    end: usize,
    r: usize,
) {
    unsafe {
        let mut acc = [_mm512_setzero_ps(); 4];
        for (b, f) in frames.iter().enumerate() {
            let block = r * frames.len() + b;
            let p = mat.params.as_ptr();
            let d = _mm512_set1_ps(rd_f16(p, block * 4));
            let min = _mm512_set1_ps(rd_f16(p, block * 4 + 2));
            let mut dot = [_mm512_setzero_si512(); 4];
            for j in 0..8 {
                let packed = mat
                    .codes
                    .as_ptr()
                    .add(block * 16 + (j % 4) * 4)
                    .cast::<i32>()
                    .read_unaligned();
                let w = _mm512_set1_epi32((packed >> ((j / 4) * 4)) & 0x0f0f0f0f);
                for g in 0..4 {
                    let q = _mm512_loadu_si512(f.q[j][g].as_ptr().cast::<__m512i>());
                    dot[g] = _mm512_dpbusd_epi32(dot[g], w, q);
                }
            }
            for g in 0..4 {
                let scale = _mm512_loadu_ps(f.scale[g].as_ptr());
                let sum = _mm512_loadu_ps(f.sum[g].as_ptr());
                acc[g] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(dot[g]),
                    _mm512_mul_ps(scale, d),
                    _mm512_fmadd_ps(sum, min, acc[g]),
                );
            }
        }
        let mut lanes = [0.0f32; 64];
        for (g, value) in acc.iter().enumerate() {
            _mm512_storeu_ps(lanes.as_mut_ptr().add(g * 16), *value);
        }
        for (j, &value) in lanes.iter().enumerate().take(end - t) {
            dst.write((t + j) * mat.rows + r, value);
        }
    }
}
