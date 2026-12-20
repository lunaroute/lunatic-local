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
