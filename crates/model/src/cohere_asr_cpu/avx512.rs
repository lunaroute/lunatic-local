// 512-bit AVX-512 helper kernels (included inside `mod x86` in `kernels.rs`).

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2")]
#[inline]
unsafe fn hsum4_512(a0: __m512, a1: __m512, a2: __m512, a3: __m512) -> __m128 {
    let b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps::<1>(a0));
    let b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps::<1>(a1));
    let b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps::<1>(a2));
    let b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps::<1>(a3));
    let t01 = _mm256_hadd_ps(b0, b1);
    let t23 = _mm256_hadd_ps(b2, b3);
    let u = _mm256_hadd_ps(t01, t23);
    _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps::<1>(u))
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
#[inline]
unsafe fn exp512_ps(x: __m512) -> __m512 {
    let x = _mm512_min_ps(
        _mm512_max_ps(x, _mm512_set1_ps(-88.0)),
        _mm512_set1_ps(88.0),
    );
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(0.693359375);
    let ln2_lo = _mm512_set1_ps(-2.12194440e-4);
    let n = _mm512_roundscale_ps::<8>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(n, ln2_lo, _mm512_fnmadd_ps(n, ln2_hi, x));
    let mut p = _mm512_set1_ps(1.0 / 720.0);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    let ni = _mm512_cvtps_epi32(n);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
        ni,
        _mm512_set1_epi32(127),
    )));
    _mm512_mul_ps(p, pow2n)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
#[inline]
unsafe fn silu512_ps(x: __m512) -> __m512 {
    let denom = _mm512_add_ps(
        _mm512_set1_ps(1.0),
        unsafe { exp512_ps(_mm512_sub_ps(_mm512_setzero_ps(), x)) },
    );
    _mm512_div_ps(x, denom)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
#[inline]
unsafe fn sigmoid512_ps(x: __m512) -> __m512 {
    let denom = _mm512_add_ps(
        _mm512_set1_ps(1.0),
        unsafe { exp512_ps(_mm512_sub_ps(_mm512_setzero_ps(), x)) },
    );
    _mm512_div_ps(_mm512_set1_ps(1.0), denom)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn rms_norm_row_avx512(
    src: *const f32,
    dst: *mut f32,
    dim: usize,
    w: *const f32,
    eps: f32,
) {
    let mut ss = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= dim {
        let v = unsafe { _mm512_loadu_ps(src.add(i)) };
        ss = _mm512_fmadd_ps(v, v, ss);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(ss);
    while i < dim {
        let v = unsafe { *src.add(i) };
        sum += v * v;
        i += 1;
    }
    let scale = (sum / dim as f32 + eps).sqrt().recip();
    let sv = _mm512_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= dim {
        let v = unsafe { _mm512_loadu_ps(src.add(i)) };
        let wv = unsafe { _mm512_loadu_ps(w.add(i)) };
        let r = _mm512_mul_ps(_mm512_mul_ps(v, sv), wv);
        unsafe { _mm512_storeu_ps(dst.add(i), r) };
        i += 16;
    }
    while i < dim {
        let v = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = v * scale * *w.add(i) };
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn add_scaled_bias_norm_row_avx512(
    h: *mut f32,
    out: *const f32,
    bias: *const f32,
    w: *const f32,
    dst: *mut f32,
    n: usize,
    scale: f32,
    eps: f32,
) {
    let sv = _mm512_set1_ps(scale);
    let mut ss = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let hv = unsafe { _mm512_loadu_ps(h.add(i)) };
        let ov = unsafe { _mm512_loadu_ps(out.add(i)) };
        let bv = unsafe { _mm512_loadu_ps(bias.add(i)) };
        let r = _mm512_fmadd_ps(sv, _mm512_add_ps(ov, bv), hv);
        unsafe { _mm512_storeu_ps(h.add(i), r) };
        ss = _mm512_fmadd_ps(r, r, ss);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(ss);
    while i < n {
        let v = unsafe { *h.add(i) };
        let r = v + scale * (unsafe { *out.add(i) } + unsafe { *bias.add(i) });
        unsafe { *h.add(i) = r };
        sum += r * r;
        i += 1;
    }
    let nscale = (sum / n as f32 + eps).sqrt().recip();
    let nsv = _mm512_set1_ps(nscale);
    let mut i = 0usize;
    while i + 16 <= n {
        let hv = unsafe { _mm512_loadu_ps(h.add(i)) };
        let wv = unsafe { _mm512_loadu_ps(w.add(i)) };
        let r = _mm512_mul_ps(_mm512_mul_ps(hv, nsv), wv);
        unsafe { _mm512_storeu_ps(dst.add(i), r) };
        i += 16;
    }
    while i < n {
        let v = unsafe { *h.add(i) };
        unsafe { *dst.add(i) = v * nscale * *w.add(i) };
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn swiglu_row_avx512(
    gu: *const f32,
    bias: *const f32,
    act: *mut f32,
    inter: usize,
) {
    let mut i = 0usize;
    while i + 16 <= inter {
        let g = _mm512_add_ps(
            unsafe { _mm512_loadu_ps(gu.add(i)) },
            unsafe { _mm512_loadu_ps(bias.add(i)) },
        );
        let u = _mm512_add_ps(
            unsafe { _mm512_loadu_ps(gu.add(inter + i)) },
            unsafe { _mm512_loadu_ps(bias.add(inter + i)) },
        );
        let r = _mm512_mul_ps(unsafe { silu512_ps(g) }, u);
        unsafe { _mm512_storeu_ps(act.add(i), r) };
        i += 16;
    }
    while i < inter {
        let g = unsafe { *gu.add(i) } + unsafe { *bias.add(i) };
        let u = unsafe { *gu.add(inter + i) } + unsafe { *bias.add(inter + i) };
        unsafe { *act.add(i) = silu_f32(g) * u };
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn glu_row_avx512(
    gu: *const f32,
    bias: *const f32,
    out: *mut f32,
    d: usize,
) {
    let mut i = 0usize;
    while i + 16 <= d {
        let a = _mm512_add_ps(
            unsafe { _mm512_loadu_ps(gu.add(i)) },
            unsafe { _mm512_loadu_ps(bias.add(i)) },
        );
        let b = _mm512_add_ps(
            unsafe { _mm512_loadu_ps(gu.add(d + i)) },
            unsafe { _mm512_loadu_ps(bias.add(d + i)) },
        );
        let r = _mm512_mul_ps(a, unsafe { sigmoid512_ps(b) });
        unsafe { _mm512_storeu_ps(out.add(i), r) };
        i += 16;
    }
    while i < d {
        let a = unsafe { *gu.add(i) } + unsafe { *bias.add(i) };
        let b = unsafe { *gu.add(d + i) } + unsafe { *bias.add(d + i) };
        unsafe { *out.add(i) = a * sigmoid_f32(b) };
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn silu_bias_row_avx512(
    x: *mut f32,
    bias: *const f32,
    n: usize,
) {
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_add_ps(
            unsafe { _mm512_loadu_ps(x.add(i)) },
            unsafe { _mm512_loadu_ps(bias.add(i)) },
        );
        unsafe { _mm512_storeu_ps(x.add(i), silu512_ps(v)) };
        i += 16;
    }
    if i < n {
        unsafe { silu_bias_row_avx2(x.add(i), bias.add(i), n - i) };
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn depthwise_conv9_row_avx512(
    glu: *const f32,
    out: *mut f32,
    ti: usize,
    t: usize,
    d: usize,
    w_t: *const f32,
    bias: *const f32,
) {
    let mut c = 0usize;
    while c + 16 <= d {
        let mut acc = unsafe { _mm512_loadu_ps(bias.add(c)) };
        for k in 0..9 {
            let it = ti as isize + k as isize - 4;
            if it >= 0 && it < t as isize {
                let g = unsafe { _mm512_loadu_ps(glu.add(it as usize * d + c)) };
                let wv = unsafe { _mm512_loadu_ps(w_t.add(k * d + c)) };
                acc = _mm512_fmadd_ps(wv, g, acc);
            }
        }
        unsafe { _mm512_storeu_ps(out.add(c), silu512_ps(acc)) };
        c += 16;
    }
    while c < d {
        let mut s = unsafe { *bias.add(c) };
        for k in 0..9 {
            let it = ti as isize + k as isize - 4;
            if it >= 0 && it < t as isize {
                s += unsafe { *w_t.add(k * d + c) } * unsafe { *glu.add(it as usize * d + c) };
            }
        }
        unsafe { *out.add(c) = silu_f32(s) };
        c += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
pub(super) unsafe fn conv0_pos_avx512(
    patch: &[f32; 9],
    w_t: *const f32,
    bias: *const f32,
    out: *mut f32,
    channels: usize,
) {
    let p: [__m512; 9] = std::array::from_fn(|k| _mm512_set1_ps(patch[k]));
    let mut c = 0usize;
    while c + 32 <= channels {
        let mut a0 = unsafe { _mm512_loadu_ps(bias.add(c)) };
        let mut a1 = unsafe { _mm512_loadu_ps(bias.add(c + 16)) };
        for (k, &pv) in p.iter().enumerate() {
            let w0 = unsafe { _mm512_loadu_ps(w_t.add(k * channels + c)) };
            let w1 = unsafe { _mm512_loadu_ps(w_t.add(k * channels + c + 16)) };
            a0 = _mm512_fmadd_ps(w0, pv, a0);
            a1 = _mm512_fmadd_ps(w1, pv, a1);
        }
        unsafe {
            _mm512_storeu_ps(out.add(c), silu512_ps(a0));
            _mm512_storeu_ps(out.add(c + 16), silu512_ps(a1));
        }
        c += 32;
    }
    while c + 16 <= channels {
        let mut a0 = unsafe { _mm512_loadu_ps(bias.add(c)) };
        for (k, &pv) in p.iter().enumerate() {
            let w0 = unsafe { _mm512_loadu_ps(w_t.add(k * channels + c)) };
            a0 = _mm512_fmadd_ps(w0, pv, a0);
        }
        unsafe { _mm512_storeu_ps(out.add(c), silu512_ps(a0)) };
        c += 16;
    }
    while c < channels {
        let mut acc = unsafe { *bias.add(c) };
        for k in 0..9 {
            acc += unsafe { *w_t.add(k * channels + c) } * patch[k];
        }
        unsafe { *out.add(c) = silu_f32(acc) };
        c += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dw_conv_pos_avx512(
    inp: *const f32,
    out: *mut f32,
    to: usize,
    fo: usize,
    t_in: usize,
    f_in: usize,
    channels: usize,
    w_t: *const f32,
    bias: *const f32,
) {
    // Precompute the <=9 active (weight_tap_offset, input_offset) pairs once per position.
    let mut taps = [(0usize, 0usize); 9];
    let mut ntaps = 0usize;
    for kt in 0..3 {
        let it = to as isize * 2 + kt as isize - 1;
        if it < 0 || it >= t_in as isize {
            continue;
        }
        let it = it as usize;
        for kf in 0..3 {
            let jf = fo as isize * 2 + kf as isize - 1;
            if jf < 0 || jf >= f_in as isize {
                continue;
            }
            let jf = jf as usize;
            taps[ntaps] = ((kt * 3 + kf) * channels, (it * f_in + jf) * channels);
            ntaps += 1;
        }
    }
    let taps = &taps[..ntaps];
    let mut c = 0usize;
    while c + 32 <= channels {
        let mut a0 = unsafe { _mm512_loadu_ps(bias.add(c)) };
        let mut a1 = unsafe { _mm512_loadu_ps(bias.add(c + 16)) };
        for &(wo, io) in taps {
            let w0 = unsafe { _mm512_loadu_ps(w_t.add(wo + c)) };
            let w1 = unsafe { _mm512_loadu_ps(w_t.add(wo + c + 16)) };
            let x0 = unsafe { _mm512_loadu_ps(inp.add(io + c)) };
            let x1 = unsafe { _mm512_loadu_ps(inp.add(io + c + 16)) };
            a0 = _mm512_fmadd_ps(w0, x0, a0);
            a1 = _mm512_fmadd_ps(w1, x1, a1);
        }
        unsafe {
            _mm512_storeu_ps(out.add(c), a0);
            _mm512_storeu_ps(out.add(c + 16), a1);
        }
        c += 32;
    }
    while c + 16 <= channels {
        let mut a0 = unsafe { _mm512_loadu_ps(bias.add(c)) };
        for &(wo, io) in taps {
            let w0 = unsafe { _mm512_loadu_ps(w_t.add(wo + c)) };
            let x0 = unsafe { _mm512_loadu_ps(inp.add(io + c)) };
            a0 = _mm512_fmadd_ps(w0, x0, a0);
        }
        unsafe { _mm512_storeu_ps(out.add(c), a0) };
        c += 16;
    }
    while c < channels {
        let mut acc = unsafe { *bias.add(c) };
        for &(wo, io) in taps {
            acc += unsafe { *w_t.add(wo + c) } * unsafe { *inp.add(io + c) };
        }
        unsafe { *out.add(c) = acc };
        c += 1;
    }
}

// Fused Q/K RMSNorm + RoPE (+ query attention scale) + V copy for one (head, frame).
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn qk_norm_rope_v_avx512(
    qsrc: *const f32,
    ksrc: *const f32,
    vsrc: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    rope_row: *const f32,
    qdst: *mut f32,
    kdst: *mut f32,
    vdst: *mut f32,
    dh: usize,
    eps: f32,
    q_attn_scale: f32,
) {
    let mut qss = _mm512_setzero_ps();
    let mut kss = _mm512_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= dh {
        let qv = unsafe { _mm512_loadu_ps(qsrc.add(j)) };
        let kv = unsafe { _mm512_loadu_ps(ksrc.add(j)) };
        let vv = unsafe { _mm512_loadu_ps(vsrc.add(j)) };
        qss = _mm512_fmadd_ps(qv, qv, qss);
        kss = _mm512_fmadd_ps(kv, kv, kss);
        unsafe { _mm512_storeu_ps(vdst.add(j), vv) };
        j += 16;
    }
    let qscale = (_mm512_reduce_add_ps(qss) / dh as f32 + eps).sqrt().recip() * q_attn_scale;
    let kscale = (_mm512_reduce_add_ps(kss) / dh as f32 + eps).sqrt().recip();
    let half = dh / 2;
    if half % 16 == 0 {
        let qsv = _mm512_set1_ps(qscale);
        let ksv = _mm512_set1_ps(kscale);
        let idx_cos = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        );
        let idx_sin = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
        );
        let mut i = 0usize;
        while i + 16 <= half {
            let r0 = unsafe { _mm512_loadu_ps(rope_row.add(2 * i)) };
            let r1 = unsafe { _mm512_loadu_ps(rope_row.add(2 * i + 16)) };
            let cos = _mm512_permutex2var_ps(r0, idx_cos, r1);
            let sin = _mm512_permutex2var_ps(r0, idx_sin, r1);

            let qa = _mm512_mul_ps(
                _mm512_mul_ps(unsafe { _mm512_loadu_ps(qsrc.add(i)) }, unsafe {
                    _mm512_loadu_ps(q_norm.add(i))
                }),
                qsv,
            );
            let qb = _mm512_mul_ps(
                _mm512_mul_ps(unsafe { _mm512_loadu_ps(qsrc.add(half + i)) }, unsafe {
                    _mm512_loadu_ps(q_norm.add(half + i))
                }),
                qsv,
            );
            let q_lo = _mm512_fnmadd_ps(qb, sin, _mm512_mul_ps(qa, cos));
            let q_hi = _mm512_fmadd_ps(qa, sin, _mm512_mul_ps(qb, cos));
            unsafe {
                _mm512_storeu_ps(qdst.add(i), q_lo);
                _mm512_storeu_ps(qdst.add(half + i), q_hi);
            }

            let ka = _mm512_mul_ps(
                _mm512_mul_ps(unsafe { _mm512_loadu_ps(ksrc.add(i)) }, unsafe {
                    _mm512_loadu_ps(k_norm.add(i))
                }),
                ksv,
            );
            let kb = _mm512_mul_ps(
                _mm512_mul_ps(unsafe { _mm512_loadu_ps(ksrc.add(half + i)) }, unsafe {
                    _mm512_loadu_ps(k_norm.add(half + i))
                }),
                ksv,
            );
            let k_lo = _mm512_fnmadd_ps(kb, sin, _mm512_mul_ps(ka, cos));
            let k_hi = _mm512_fmadd_ps(ka, sin, _mm512_mul_ps(kb, cos));
            unsafe {
                _mm512_storeu_ps(kdst.add(i), k_lo);
                _mm512_storeu_ps(kdst.add(half + i), k_hi);
            }
            i += 16;
        }
    } else {
        for i in 0..half {
            let cos = unsafe { *rope_row.add(2 * i) };
            let sin = unsafe { *rope_row.add(2 * i + 1) };
            let qa = unsafe { *qsrc.add(i) * *q_norm.add(i) } * qscale;
            let qb = unsafe { *qsrc.add(half + i) * *q_norm.add(half + i) } * qscale;
            unsafe {
                *qdst.add(i) = qa * cos - qb * sin;
                *qdst.add(half + i) = qb * cos + qa * sin;
            }
            let ka = unsafe { *ksrc.add(i) * *k_norm.add(i) } * kscale;
            let kb = unsafe { *ksrc.add(half + i) * *k_norm.add(half + i) } * kscale;
            unsafe {
                *kdst.add(i) = ka * cos - kb * sin;
                *kdst.add(half + i) = kb * cos + ka * sin;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn softmax_inplace_avx512(scores: &mut [f32], max_s: f32) -> f32 {
    let t = scores.len();
    let maxv = _mm512_set1_ps(max_s);
    let mut zv = _mm512_setzero_ps();
    let mut si = 0usize;
    while si + 16 <= t {
        let v = unsafe { _mm512_loadu_ps(scores.as_ptr().add(si)) };
        let w = unsafe { exp512_ps(_mm512_sub_ps(v, maxv)) };
        unsafe { _mm512_storeu_ps(scores.as_mut_ptr().add(si), w) };
        zv = _mm512_add_ps(zv, w);
        si += 16;
    }
    let mut z = _mm512_reduce_add_ps(zv);
    while si < t {
        let w = (scores[si] - max_s).exp();
        scores[si] = w;
        z += w;
        si += 1;
    }
    z
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn attn_head_avx512(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    t: usize,
    dh: usize,
    out: *mut f32,
    weights: *mut f32,
    store_weights: bool,
) {
    // Fast single-query online FlashAttention for dh == 64 (Whisper decoder cross-attn
    // and self-attn) when per-key weights do not need to be stored: zero heap allocation
    // for T=1500 and single fused K+V sweep in 16-key AVX-512 blocks.
    if dh == 64 && !store_weights && t >= 16 {
        let q0 = unsafe { _mm512_loadu_ps(q) };
        let q1 = unsafe { _mm512_loadu_ps(q.add(16)) };
        let q2 = unsafe { _mm512_loadu_ps(q.add(32)) };
        let q3 = unsafe { _mm512_loadu_ps(q.add(48)) };
        let mut m_run = f32::NEG_INFINITY;
        let mut l_run = 0.0f32;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut blk = [0.0f32; 16];
        let mut tk = 0usize;
        while tk + 16 <= t {
            for g in 0..4 {
                let kr = unsafe { k.add((tk + g * 4) * 64) };
                macro_rules! kdot {
                    ($off:expr) => {{
                        let kp = kr.add($off);
                        _mm512_fmadd_ps(
                            q3,
                            _mm512_loadu_ps(kp.add(48)),
                            _mm512_fmadd_ps(
                                q2,
                                _mm512_loadu_ps(kp.add(32)),
                                _mm512_fmadd_ps(
                                    q1,
                                    _mm512_loadu_ps(kp.add(16)),
                                    _mm512_mul_ps(q0, _mm512_loadu_ps(kp)),
                                ),
                            ),
                        )
                    }};
                }
                let s4 = unsafe { hsum4_512(kdot!(0), kdot!(64), kdot!(128), kdot!(192)) };
                unsafe { _mm_storeu_ps(blk.as_mut_ptr().add(g * 4), s4) };
            }
            let sv = unsafe { _mm512_loadu_ps(blk.as_ptr()) };
            let m_blk = _mm512_reduce_max_ps(sv);
            let m_new = m_run.max(m_blk);
            if m_run > f32::NEG_INFINITY {
                let alpha = (m_run - m_new).exp();
                l_run *= alpha;
                let av = _mm512_set1_ps(alpha);
                acc0 = _mm512_mul_ps(acc0, av);
                acc1 = _mm512_mul_ps(acc1, av);
                acc2 = _mm512_mul_ps(acc2, av);
                acc3 = _mm512_mul_ps(acc3, av);
            }
            m_run = m_new;
            let wv = unsafe { exp512_ps(_mm512_sub_ps(sv, _mm512_set1_ps(m_new))) };
            l_run += _mm512_reduce_add_ps(wv);
            unsafe { _mm512_storeu_ps(blk.as_mut_ptr(), wv) };
            for j in 0..16 {
                let vr = unsafe { v.add((tk + j) * 64) };
                let w = _mm512_set1_ps(blk[j]);
                acc0 = _mm512_fmadd_ps(w, unsafe { _mm512_loadu_ps(vr) }, acc0);
                acc1 = _mm512_fmadd_ps(w, unsafe { _mm512_loadu_ps(vr.add(16)) }, acc1);
                acc2 = _mm512_fmadd_ps(w, unsafe { _mm512_loadu_ps(vr.add(32)) }, acc2);
                acc3 = _mm512_fmadd_ps(w, unsafe { _mm512_loadu_ps(vr.add(48)) }, acc3);
            }
            tk += 16;
        }
        while tk < t {
            let kp = unsafe { k.add(tk * 64) };
            let s = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                q3,
                unsafe { _mm512_loadu_ps(kp.add(48)) },
                _mm512_fmadd_ps(
                    q2,
                    unsafe { _mm512_loadu_ps(kp.add(32)) },
                    _mm512_fmadd_ps(
                        q1,
                        unsafe { _mm512_loadu_ps(kp.add(16)) },
                        _mm512_mul_ps(q0, unsafe { _mm512_loadu_ps(kp) }),
                    ),
                ),
            ));
            let m_new = m_run.max(s);
            if m_run > f32::NEG_INFINITY {
                let alpha = (m_run - m_new).exp();
                l_run *= alpha;
                let av = _mm512_set1_ps(alpha);
                acc0 = _mm512_mul_ps(acc0, av);
                acc1 = _mm512_mul_ps(acc1, av);
                acc2 = _mm512_mul_ps(acc2, av);
                acc3 = _mm512_mul_ps(acc3, av);
            }
            m_run = m_new;
            let w = (s - m_new).exp();
            l_run += w;
            let vr = unsafe { v.add(tk * 64) };
            let wv = _mm512_set1_ps(w);
            acc0 = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(vr) }, acc0);
            acc1 = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(vr.add(16)) }, acc1);
            acc2 = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(vr.add(32)) }, acc2);
            acc3 = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(vr.add(48)) }, acc3);
            tk += 1;
        }
        let iv = _mm512_set1_ps(1.0 / l_run);
        unsafe {
            _mm512_storeu_ps(out, _mm512_mul_ps(acc0, iv));
            _mm512_storeu_ps(out.add(16), _mm512_mul_ps(acc1, iv));
            _mm512_storeu_ps(out.add(32), _mm512_mul_ps(acc2, iv));
            _mm512_storeu_ps(out.add(48), _mm512_mul_ps(acc3, iv));
        }
        return;
    }
    let mut stack_scores = [0.0f32; 512];
    let mut heap_scores;
    let scores: &mut [f32] = if t <= 512 {
        &mut stack_scores[..t]
    } else {
        heap_scores = vec![0.0f32; t];
        &mut heap_scores[..]
    };
    let mut max_s = f32::NEG_INFINITY;
    let mut tk = 0usize;
    while tk + 4 <= t {
        let k0 = unsafe { k.add(tk * dh) };
        let k1 = unsafe { k0.add(dh) };
        let k2 = unsafe { k1.add(dh) };
        let k3 = unsafe { k2.add(dh) };
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= dh {
            let qv = unsafe { _mm512_loadu_ps(q.add(j)) };
            a0 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(k0.add(j)) }, a0);
            a1 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(k1.add(j)) }, a1);
            a2 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(k2.add(j)) }, a2);
            a3 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(k3.add(j)) }, a3);
            j += 16;
        }
        let s4 = unsafe { hsum4_512(a0, a1, a2, a3) };
        unsafe { _mm_storeu_ps(scores.as_mut_ptr().add(tk), s4) };
        for i in 0..4 {
            let val = scores[tk + i];
            if val > max_s {
                max_s = val;
            }
        }
        tk += 4;
    }
    while tk < t {
        let k0 = unsafe { k.add(tk * dh) };
        let mut a0 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= dh {
            let qv = unsafe { _mm512_loadu_ps(q.add(j)) };
            a0 = _mm512_fmadd_ps(qv, unsafe { _mm512_loadu_ps(k0.add(j)) }, a0);
            j += 16;
        }
        let val = _mm512_reduce_add_ps(a0);
        scores[tk] = val;
        if val > max_s {
            max_s = val;
        }
        tk += 1;
    }
    let z = unsafe { softmax_inplace_avx512(scores, max_s) };
    let inv = 1.0 / z;
    if store_weights {
        let iv = _mm512_set1_ps(inv);
        let mut p = 0usize;
        while p + 16 <= t {
            let sv = unsafe { _mm512_loadu_ps(scores.as_ptr().add(p)) };
            unsafe { _mm512_storeu_ps(weights.add(p), _mm512_mul_ps(sv, iv)) };
            p += 16;
        }
        while p < t {
            unsafe { *weights.add(p) = scores[p] * inv };
            p += 1;
        }
    }
    let nvec = dh / 16;
    if nvec <= 16 {
        let mut acc = [_mm512_setzero_ps(); 16];
        for (p, &ws) in scores.iter().enumerate() {
            let wv = _mm512_set1_ps(ws);
            let vr = unsafe { v.add(p * dh) };
            for g in 0..nvec {
                acc[g] = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(vr.add(g * 16)) }, acc[g]);
            }
        }
        let iv = _mm512_set1_ps(inv);
        for g in 0..nvec {
            unsafe { _mm512_storeu_ps(out.add(g * 16), _mm512_mul_ps(acc[g], iv)) };
        }
        return;
    }
    let mut jb = 0usize;
    while jb + 16 <= dh {
        let mut a0 = _mm512_setzero_ps();
        for (p, &ws) in scores.iter().enumerate() {
            let wv = _mm512_set1_ps(ws);
            a0 = _mm512_fmadd_ps(wv, unsafe { _mm512_loadu_ps(v.add(p * dh + jb)) }, a0);
        }
        unsafe { _mm512_storeu_ps(out.add(jb), _mm512_mul_ps(a0, _mm512_set1_ps(inv))) };
        jb += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn attention_range_avx512(
    q_head: *const f32,
    k_head: *const f32,
    v_head: *const f32,
    out_base: *mut f32,
    out_stride: usize,
    t: usize,
    dh: usize,
    qs: usize,
    qe: usize,
) {
    const BQ: usize = 4;
    let mut stack = [[0.0f32; 512]; BQ];
    let mut heap;
    let scores_buf: &mut [f32] = if t <= 512 {
        unsafe { std::slice::from_raw_parts_mut(stack.as_mut_ptr().cast::<f32>(), BQ * 512) }
    } else {
        heap = vec![0.0f32; BQ * t];
        &mut heap[..]
    };
    let s_stride = if t <= 512 { 512 } else { t };
    let nvec = dh / 16;
    let mut tq = qs;

    // Fast path for dh == 64 (Whisper Large v3 / Turbo, 4 zmm per head):
    // block-16 online FlashAttention over 4 queries simultaneously — zero heap
    // allocation, zero scores array reload, and single fused K+V pass per 16-key tile.
    if dh == 64 {
        while tq + 4 <= qe {
            let q0 = unsafe { q_head.add(tq * 64) };
            let q1 = unsafe { q0.add(64) };
            let q2 = unsafe { q1.add(64) };
            let q3 = unsafe { q2.add(64) };
            let q00 = unsafe { _mm512_loadu_ps(q0) };
            let q01 = unsafe { _mm512_loadu_ps(q0.add(16)) };
            let q02 = unsafe { _mm512_loadu_ps(q0.add(32)) };
            let q03 = unsafe { _mm512_loadu_ps(q0.add(48)) };
            let q10 = unsafe { _mm512_loadu_ps(q1) };
            let q11 = unsafe { _mm512_loadu_ps(q1.add(16)) };
            let q12 = unsafe { _mm512_loadu_ps(q1.add(32)) };
            let q13 = unsafe { _mm512_loadu_ps(q1.add(48)) };
            let q20 = unsafe { _mm512_loadu_ps(q2) };
            let q21 = unsafe { _mm512_loadu_ps(q2.add(16)) };
            let q22 = unsafe { _mm512_loadu_ps(q2.add(32)) };
            let q23 = unsafe { _mm512_loadu_ps(q2.add(48)) };
            let q30 = unsafe { _mm512_loadu_ps(q3) };
            let q31 = unsafe { _mm512_loadu_ps(q3.add(16)) };
            let q32 = unsafe { _mm512_loadu_ps(q3.add(32)) };
            let q33 = unsafe { _mm512_loadu_ps(q3.add(48)) };

            let mut m_run = [f32::NEG_INFINITY; 4];
            let mut l_run = [0.0f32; 4];
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            let mut blk = [[0.0f32; 16]; 4];
            let mut tk = 0usize;
            while tk + 16 <= t {
                for g in 0..4 {
                    let kr = unsafe { k_head.add((tk + g * 4) * 64) };
                    macro_rules! key_dots {
                        ($kptr:expr) => {{
                            let kp = $kptr;
                            let kv0 = unsafe { _mm512_loadu_ps(kp) };
                            let kv1 = unsafe { _mm512_loadu_ps(kp.add(16)) };
                            let kv2 = unsafe { _mm512_loadu_ps(kp.add(32)) };
                            let kv3 = unsafe { _mm512_loadu_ps(kp.add(48)) };
                            let a0 = _mm512_fmadd_ps(
                                q03,
                                kv3,
                                _mm512_fmadd_ps(
                                    q02,
                                    kv2,
                                    _mm512_fmadd_ps(q01, kv1, _mm512_mul_ps(q00, kv0)),
                                ),
                            );
                            let a1 = _mm512_fmadd_ps(
                                q13,
                                kv3,
                                _mm512_fmadd_ps(
                                    q12,
                                    kv2,
                                    _mm512_fmadd_ps(q11, kv1, _mm512_mul_ps(q10, kv0)),
                                ),
                            );
                            let a2 = _mm512_fmadd_ps(
                                q23,
                                kv3,
                                _mm512_fmadd_ps(
                                    q22,
                                    kv2,
                                    _mm512_fmadd_ps(q21, kv1, _mm512_mul_ps(q20, kv0)),
                                ),
                            );
                            let a3 = _mm512_fmadd_ps(
                                q33,
                                kv3,
                                _mm512_fmadd_ps(
                                    q32,
                                    kv2,
                                    _mm512_fmadd_ps(q31, kv1, _mm512_mul_ps(q30, kv0)),
                                ),
                            );
                            unsafe { hsum4_512(a0, a1, a2, a3) }
                        }};
                    }
                    let s0 = key_dots!(kr);
                    let s1 = key_dots!(unsafe { kr.add(64) });
                    let s2 = key_dots!(unsafe { kr.add(128) });
                    let s3 = key_dots!(unsafe { kr.add(192) });
                    let t01 = _mm_unpacklo_ps(s0, s1);
                    let t23 = _mm_unpacklo_ps(s2, s3);
                    let u01 = _mm_unpackhi_ps(s0, s1);
                    let u23 = _mm_unpackhi_ps(s2, s3);
                    unsafe {
                        _mm_storeu_ps(blk[0].as_mut_ptr().add(g * 4), _mm_movelh_ps(t01, t23));
                        _mm_storeu_ps(blk[1].as_mut_ptr().add(g * 4), _mm_movehl_ps(t23, t01));
                        _mm_storeu_ps(blk[2].as_mut_ptr().add(g * 4), _mm_movelh_ps(u01, u23));
                        _mm_storeu_ps(blk[3].as_mut_ptr().add(g * 4), _mm_movehl_ps(u23, u01));
                    }
                }
                for qi in 0..4 {
                    let sv = unsafe { _mm512_loadu_ps(blk[qi].as_ptr()) };
                    let m_blk = _mm512_reduce_max_ps(sv);
                    let m_new = m_run[qi].max(m_blk);
                    if m_run[qi] > f32::NEG_INFINITY {
                        let alpha = (m_run[qi] - m_new).exp();
                        l_run[qi] *= alpha;
                        let av = _mm512_set1_ps(alpha);
                        acc[qi][0] = _mm512_mul_ps(acc[qi][0], av);
                        acc[qi][1] = _mm512_mul_ps(acc[qi][1], av);
                        acc[qi][2] = _mm512_mul_ps(acc[qi][2], av);
                        acc[qi][3] = _mm512_mul_ps(acc[qi][3], av);
                    }
                    m_run[qi] = m_new;
                    let wv = unsafe { exp512_ps(_mm512_sub_ps(sv, _mm512_set1_ps(m_new))) };
                    l_run[qi] += _mm512_reduce_add_ps(wv);
                    unsafe { _mm512_storeu_ps(blk[qi].as_mut_ptr(), wv) };
                }
                for j in 0..16 {
                    let vr = unsafe { v_head.add((tk + j) * 64) };
                    let vv0 = unsafe { _mm512_loadu_ps(vr) };
                    let vv1 = unsafe { _mm512_loadu_ps(vr.add(16)) };
                    let vv2 = unsafe { _mm512_loadu_ps(vr.add(32)) };
                    let vv3 = unsafe { _mm512_loadu_ps(vr.add(48)) };
                    let w0 = _mm512_set1_ps(blk[0][j]);
                    let w1 = _mm512_set1_ps(blk[1][j]);
                    let w2 = _mm512_set1_ps(blk[2][j]);
                    let w3 = _mm512_set1_ps(blk[3][j]);
                    acc[0][0] = _mm512_fmadd_ps(w0, vv0, acc[0][0]);
                    acc[0][1] = _mm512_fmadd_ps(w0, vv1, acc[0][1]);
                    acc[0][2] = _mm512_fmadd_ps(w0, vv2, acc[0][2]);
                    acc[0][3] = _mm512_fmadd_ps(w0, vv3, acc[0][3]);
                    acc[1][0] = _mm512_fmadd_ps(w1, vv0, acc[1][0]);
                    acc[1][1] = _mm512_fmadd_ps(w1, vv1, acc[1][1]);
                    acc[1][2] = _mm512_fmadd_ps(w1, vv2, acc[1][2]);
                    acc[1][3] = _mm512_fmadd_ps(w1, vv3, acc[1][3]);
                    acc[2][0] = _mm512_fmadd_ps(w2, vv0, acc[2][0]);
                    acc[2][1] = _mm512_fmadd_ps(w2, vv1, acc[2][1]);
                    acc[2][2] = _mm512_fmadd_ps(w2, vv2, acc[2][2]);
                    acc[2][3] = _mm512_fmadd_ps(w2, vv3, acc[2][3]);
                    acc[3][0] = _mm512_fmadd_ps(w3, vv0, acc[3][0]);
                    acc[3][1] = _mm512_fmadd_ps(w3, vv1, acc[3][1]);
                    acc[3][2] = _mm512_fmadd_ps(w3, vv2, acc[3][2]);
                    acc[3][3] = _mm512_fmadd_ps(w3, vv3, acc[3][3]);
                }
                tk += 16;
            }
            while tk < t {
                let kr = unsafe { k_head.add(tk * 64) };
                let kv0 = unsafe { _mm512_loadu_ps(kr) };
                let kv1 = unsafe { _mm512_loadu_ps(kr.add(16)) };
                let kv2 = unsafe { _mm512_loadu_ps(kr.add(32)) };
                let kv3 = unsafe { _mm512_loadu_ps(kr.add(48)) };
                let a0 = _mm512_fmadd_ps(
                    q03,
                    kv3,
                    _mm512_fmadd_ps(q02, kv2, _mm512_fmadd_ps(q01, kv1, _mm512_mul_ps(q00, kv0))),
                );
                let a1 = _mm512_fmadd_ps(
                    q13,
                    kv3,
                    _mm512_fmadd_ps(q12, kv2, _mm512_fmadd_ps(q11, kv1, _mm512_mul_ps(q10, kv0))),
                );
                let a2 = _mm512_fmadd_ps(
                    q23,
                    kv3,
                    _mm512_fmadd_ps(q22, kv2, _mm512_fmadd_ps(q21, kv1, _mm512_mul_ps(q20, kv0))),
                );
                let a3 = _mm512_fmadd_ps(
                    q33,
                    kv3,
                    _mm512_fmadd_ps(q32, kv2, _mm512_fmadd_ps(q31, kv1, _mm512_mul_ps(q30, kv0))),
                );
                let mut vals = [0.0f32; 4];
                unsafe { _mm_storeu_ps(vals.as_mut_ptr(), hsum4_512(a0, a1, a2, a3)) };
                let vr = unsafe { v_head.add(tk * 64) };
                let vv0 = unsafe { _mm512_loadu_ps(vr) };
                let vv1 = unsafe { _mm512_loadu_ps(vr.add(16)) };
                let vv2 = unsafe { _mm512_loadu_ps(vr.add(32)) };
                let vv3 = unsafe { _mm512_loadu_ps(vr.add(48)) };
                for qi in 0..4 {
                    let s = vals[qi];
                    let m_new = m_run[qi].max(s);
                    if m_run[qi] > f32::NEG_INFINITY {
                        let alpha = (m_run[qi] - m_new).exp();
                        l_run[qi] *= alpha;
                        let av = _mm512_set1_ps(alpha);
                        acc[qi][0] = _mm512_mul_ps(acc[qi][0], av);
                        acc[qi][1] = _mm512_mul_ps(acc[qi][1], av);
                        acc[qi][2] = _mm512_mul_ps(acc[qi][2], av);
                        acc[qi][3] = _mm512_mul_ps(acc[qi][3], av);
                    }
                    m_run[qi] = m_new;
                    let w = (s - m_new).exp();
                    l_run[qi] += w;
                    let wv = _mm512_set1_ps(w);
                    acc[qi][0] = _mm512_fmadd_ps(wv, vv0, acc[qi][0]);
                    acc[qi][1] = _mm512_fmadd_ps(wv, vv1, acc[qi][1]);
                    acc[qi][2] = _mm512_fmadd_ps(wv, vv2, acc[qi][2]);
                    acc[qi][3] = _mm512_fmadd_ps(wv, vv3, acc[qi][3]);
                }
                tk += 1;
            }
            for qi in 0..4 {
                let iv = _mm512_set1_ps(1.0 / l_run[qi]);
                let out_q = unsafe { out_base.add((tq + qi) * out_stride) };
                for g in 0..4 {
                    unsafe { _mm512_storeu_ps(out_q.add(g * 16), _mm512_mul_ps(acc[qi][g], iv)) };
                }
            }
            tq += 4;
        }
    }

    let (scores0_all, scores1_rest) = scores_buf.split_at_mut(s_stride);
    let scores0 = &mut scores0_all[..t];
    let scores1 = &mut scores1_rest[..t];
    // Process 2 queries per sweep over K and V to halve K/V memory traffic.
    while tq + 2 <= qe {
        let q0 = unsafe { q_head.add(tq * dh) };
        let q1 = unsafe { q_head.add((tq + 1) * dh) };
        let mut max0 = f32::NEG_INFINITY;
        let mut max1 = f32::NEG_INFINITY;
        let mut tk = 0usize;
        while tk + 4 <= t {
            let k0 = unsafe { k_head.add(tk * dh) };
            let k1 = unsafe { k0.add(dh) };
            let k2 = unsafe { k1.add(dh) };
            let k3 = unsafe { k2.add(dh) };
            let mut a00 = _mm512_setzero_ps();
            let mut a01 = _mm512_setzero_ps();
            let mut a02 = _mm512_setzero_ps();
            let mut a03 = _mm512_setzero_ps();
            let mut a10 = _mm512_setzero_ps();
            let mut a11 = _mm512_setzero_ps();
            let mut a12 = _mm512_setzero_ps();
            let mut a13 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= dh {
                let qv0 = unsafe { _mm512_loadu_ps(q0.add(j)) };
                let qv1 = unsafe { _mm512_loadu_ps(q1.add(j)) };
                let kv0 = unsafe { _mm512_loadu_ps(k0.add(j)) };
                let kv1 = unsafe { _mm512_loadu_ps(k1.add(j)) };
                let kv2 = unsafe { _mm512_loadu_ps(k2.add(j)) };
                let kv3 = unsafe { _mm512_loadu_ps(k3.add(j)) };
                a00 = _mm512_fmadd_ps(qv0, kv0, a00);
                a01 = _mm512_fmadd_ps(qv0, kv1, a01);
                a02 = _mm512_fmadd_ps(qv0, kv2, a02);
                a03 = _mm512_fmadd_ps(qv0, kv3, a03);
                a10 = _mm512_fmadd_ps(qv1, kv0, a10);
                a11 = _mm512_fmadd_ps(qv1, kv1, a11);
                a12 = _mm512_fmadd_ps(qv1, kv2, a12);
                a13 = _mm512_fmadd_ps(qv1, kv3, a13);
                j += 16;
            }
            let s0 = unsafe { hsum4_512(a00, a01, a02, a03) };
            let s1 = unsafe { hsum4_512(a10, a11, a12, a13) };
            unsafe {
                _mm_storeu_ps(scores0.as_mut_ptr().add(tk), s0);
                _mm_storeu_ps(scores1.as_mut_ptr().add(tk), s1);
            }
            for i in 0..4 {
                if scores0[tk + i] > max0 {
                    max0 = scores0[tk + i];
                }
                if scores1[tk + i] > max1 {
                    max1 = scores1[tk + i];
                }
            }
            tk += 4;
        }
        while tk < t {
            let k0 = unsafe { k_head.add(tk * dh) };
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= dh {
                let kv = unsafe { _mm512_loadu_ps(k0.add(j)) };
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(q0.add(j)) }, kv, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(q1.add(j)) }, kv, a1);
                j += 16;
            }
            let v0 = _mm512_reduce_add_ps(a0);
            let v1 = _mm512_reduce_add_ps(a1);
            scores0[tk] = v0;
            scores1[tk] = v1;
            if v0 > max0 {
                max0 = v0;
            }
            if v1 > max1 {
                max1 = v1;
            }
            tk += 1;
        }
        let z0 = unsafe { softmax_inplace_avx512(scores0, max0) };
        let z1 = unsafe { softmax_inplace_avx512(scores1, max1) };
        let iv0 = _mm512_set1_ps(1.0 / z0);
        let iv1 = _mm512_set1_ps(1.0 / z1);
        let out0 = unsafe { out_base.add(tq * out_stride) };
        let out1 = unsafe { out_base.add((tq + 1) * out_stride) };
        if nvec <= 10 {
            // Nano (dh=96 -> 6), Decoder (128 -> 8), Full (160 -> 10) fit in 20 zmm registers.
            let mut acc0 = [_mm512_setzero_ps(); 10];
            let mut acc1 = [_mm512_setzero_ps(); 10];
            for tk in 0..t {
                let w0 = _mm512_set1_ps(scores0[tk]);
                let w1 = _mm512_set1_ps(scores1[tk]);
                let vr = unsafe { v_head.add(tk * dh) };
                for g in 0..nvec {
                    let vv = unsafe { _mm512_loadu_ps(vr.add(g * 16)) };
                    acc0[g] = _mm512_fmadd_ps(w0, vv, acc0[g]);
                    acc1[g] = _mm512_fmadd_ps(w1, vv, acc1[g]);
                }
            }
            for g in 0..nvec {
                unsafe {
                    _mm512_storeu_ps(out0.add(g * 16), _mm512_mul_ps(acc0[g], iv0));
                    _mm512_storeu_ps(out1.add(g * 16), _mm512_mul_ps(acc1[g], iv1));
                }
            }
        } else {
            let mut jb = 0usize;
            while jb + 16 <= dh {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                for tk in 0..t {
                    let vv = unsafe { _mm512_loadu_ps(v_head.add(tk * dh + jb)) };
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(scores0[tk]), vv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(scores1[tk]), vv, a1);
                }
                unsafe {
                    _mm512_storeu_ps(out0.add(jb), _mm512_mul_ps(a0, iv0));
                    _mm512_storeu_ps(out1.add(jb), _mm512_mul_ps(a1, iv1));
                }
                jb += 16;
            }
        }
        tq += 2;
    }
    if tq < qe {
        unsafe {
            attn_head_avx512(
                q_head.add(tq * dh),
                k_head,
                v_head,
                t,
                dh,
                out_base.add(tq * out_stride),
                std::ptr::null_mut(),
                false,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
pub(super) unsafe fn gemv_block4_avx512(
    fmt: WeightFmt,
    codes: *const u8,
    params: *const u8,
    r: usize,
    nb: usize,
    x: *const f32,
) -> __m128 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    match fmt {
        WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
            let mask = _mm_set1_epi8(0x0F);
            let is_q41 = fmt == WeightFmt::Q4_1;
            for kb in 0..nb {
                let xb = unsafe { x.add(kb * 32) };
                let x0 = unsafe { _mm512_loadu_ps(xb) };
                let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                macro_rules! row {
                    ($rr:expr, $acc:ident) => {{
                        let block = ($rr) * nb + kb;
                        let q = unsafe { _mm_loadu_si128(codes.add(block * 16) as *const __m128i) };
                        let lo = _mm_and_si128(q, mask);
                        let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi));
                        let (dv, off) = if is_q41 {
                            let d = unsafe { rd_f16(params, block * 4) };
                            let m = unsafe { rd_f16(params, block * 4 + 2) };
                            (_mm512_set1_ps(d), _mm512_set1_ps(m))
                        } else {
                            let d = unsafe { rd_f16(params, block * 2) };
                            (_mm512_set1_ps(d), _mm512_set1_ps(-8.0 * d))
                        };
                        $acc = _mm512_fmadd_ps(_mm512_fmadd_ps(f0, dv, off), x0, $acc);
                        $acc = _mm512_fmadd_ps(_mm512_fmadd_ps(f1, dv, off), x1, $acc);
                    }};
                }
                row!(r, a0);
                row!(r + 1, a1);
                row!(r + 2, a2);
                row!(r + 3, a3);
            }
        }
        WeightFmt::Q8_0 => {
            for kb in 0..nb {
                let xb = unsafe { x.add(kb * 32) };
                let x0 = unsafe { _mm512_loadu_ps(xb) };
                let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                macro_rules! row {
                    ($rr:expr, $acc:ident) => {{
                        let block = ($rr) * nb + kb;
                        let dv = _mm512_set1_ps(unsafe { rd_f16(params, block * 2) });
                        let src = unsafe { codes.add(block * 32) };
                        let b0 = unsafe { _mm_loadu_si128(src as *const __m128i) };
                        let b1 = unsafe { _mm_loadu_si128(src.add(16) as *const __m128i) };
                        let f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b0)), dv);
                        let f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b1)), dv);
                        $acc = _mm512_fmadd_ps(f0, x0, $acc);
                        $acc = _mm512_fmadd_ps(f1, x1, $acc);
                    }};
                }
                row!(r, a0);
                row!(r + 1, a1);
                row!(r + 2, a2);
                row!(r + 3, a3);
            }
        }
        WeightFmt::F16 => {
            for kb in 0..nb {
                let xb = unsafe { x.add(kb * 32) };
                let x0 = unsafe { _mm512_loadu_ps(xb) };
                let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                macro_rules! row {
                    ($rr:expr, $acc:ident) => {{
                        let src = unsafe { codes.add((($rr) * nb + kb) * 64) };
                        let f0 =
                            _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(src as *const __m256i) });
                        let f1 = _mm512_cvtph_ps(unsafe {
                            _mm256_loadu_si256(src.add(32) as *const __m256i)
                        });
                        $acc = _mm512_fmadd_ps(f0, x0, $acc);
                        $acc = _mm512_fmadd_ps(f1, x1, $acc);
                    }};
                }
                row!(r, a0);
                row!(r + 1, a1);
                row!(r + 2, a2);
                row!(r + 3, a3);
            }
        }
        WeightFmt::Bf16 => {
            for kb in 0..nb {
                let xb = unsafe { x.add(kb * 32) };
                let x0 = unsafe { _mm512_loadu_ps(xb) };
                let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                macro_rules! row {
                    ($rr:expr, $acc:ident) => {{
                        let src = unsafe { codes.add((($rr) * nb + kb) * 64) };
                        let b0 = unsafe { _mm256_loadu_si256(src as *const __m256i) };
                        let b1 = unsafe { _mm256_loadu_si256(src.add(32) as *const __m256i) };
                        let f0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(
                            _mm512_cvtepu16_epi32(b0),
                        ));
                        let f1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(
                            _mm512_cvtepu16_epi32(b1),
                        ));
                        $acc = _mm512_fmadd_ps(f0, x0, $acc);
                        $acc = _mm512_fmadd_ps(f1, x1, $acc);
                    }};
                }
                row!(r, a0);
                row!(r + 1, a1);
                row!(r + 2, a2);
                row!(r + 3, a3);
            }
        }
        WeightFmt::Q5_0 => {
            let mask = _mm_set1_epi8(0x0F);
            for kb in 0..nb {
                let xb = unsafe { x.add(kb * 32) };
                let x0 = unsafe { _mm512_loadu_ps(xb) };
                let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                macro_rules! row {
                    ($rr:expr, $acc:ident) => {{
                        let block = ($rr) * nb + kb;
                        let q = unsafe { _mm_loadu_si128(codes.add(block * 16) as *const __m128i) };
                        let d = unsafe { rd_f16(params, block * 6) };
                        let qh = unsafe { rd_u16_raw(params, block * 6 + 2) } as u32
                            | ((unsafe { rd_u16_raw(params, block * 6 + 4) } as u32) << 16);
                        let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                        let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                        let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                        let dv = _mm512_set1_ps(d);
                        let off = _mm512_set1_ps(-16.0 * d);
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi));
                        $acc = _mm512_fmadd_ps(_mm512_fmadd_ps(f0, dv, off), x0, $acc);
                        $acc = _mm512_fmadd_ps(_mm512_fmadd_ps(f1, dv, off), x1, $acc);
                    }};
                }
                row!(r, a0);
                row!(r + 1, a1);
                row!(r + 2, a2);
                row!(r + 3, a3);
            }
        }
    }
    unsafe { hsum4_512(a0, a1, a2, a3) }
}

// 512-bit AVX-512 VNNI 4-row int8-activation GEMV block kernel.
// Processes pairs of 32-weight blocks (64 weights per `vpdpbusd`) and handles
// signed Q8_0 weights via `(w ^ 0x80)` unsigned bias subtraction so CPUs with
// `avx512_vnni` (such as Zen 4/5) do not need `avx_vnni_int8`. Accumulates
// block pairs in the exact sequential order of `block_avx2` for bit-identical outputs.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,avx2,fma")]
pub(super) unsafe fn block_vnni512(
    fmt: WeightFmt,
    codes: *const u8,
    params: *const u8,
    r: usize,
    nb: usize,
    xq: *const i8,
    dx: *const f32,
    xsum: *const f32,
) -> [f32; 4] {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let mut off2 = 0.0f32;
    let mut off3 = 0.0f32;
    let zero512 = _mm512_setzero_si512();
    let mut kb = 0usize;
    match fmt {
        WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
            let mask256 = _mm256_set1_epi8(0x0F);
            let is_q41 = fmt == WeightFmt::Q4_1;
            while kb + 2 <= nb {
                let xv = unsafe { _mm512_loadu_si512(xq.add(kb * 32).cast::<__m512i>()) };
                let dxb0 = unsafe { *dx.add(kb) };
                let dxb1 = unsafe { *dx.add(kb + 1) };
                let xsb0 = unsafe { *xsum.add(kb) };
                let xsb1 = unsafe { *xsum.add(kb + 1) };
                macro_rules! row2 {
                    ($rr:expr, $acc:ident, $off:ident) => {{
                        let block = ($rr) * nb + kb;
                        let q01 =
                            unsafe { _mm256_loadu_si256(codes.add(block * 16) as *const __m256i) };
                        let lo01 = _mm256_and_si256(q01, mask256);
                        let hi01 = _mm256_and_si256(_mm256_srli_epi16::<4>(q01), mask256);
                        let b0 = _mm256_permute2x128_si256::<0x20>(lo01, hi01);
                        let b1 = _mm256_permute2x128_si256::<0x31>(lo01, hi01);
                        let wv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(b0), b1);
                        let p32 = _mm512_dpbusd_epi32(zero512, wv, xv);
                        let pf = _mm512_cvtepi32_ps(p32);
                        let pf0 = _mm512_castps512_ps256(pf);
                        let pf1 = _mm512_extractf32x8_ps::<1>(pf);
                        let (d0, m0, d1, m1) = if is_q41 {
                            (
                                unsafe { rd_f16(params, block * 4) },
                                unsafe { rd_f16(params, block * 4 + 2) },
                                unsafe { rd_f16(params, (block + 1) * 4) },
                                unsafe { rd_f16(params, (block + 1) * 4 + 2) },
                            )
                        } else {
                            let d0 = unsafe { rd_f16(params, block * 2) };
                            let d1 = unsafe { rd_f16(params, (block + 1) * 2) };
                            (d0, -8.0 * d0, d1, -8.0 * d1)
                        };
                        $acc = _mm256_fmadd_ps(pf0, _mm256_set1_ps(d0 * dxb0), $acc);
                        $acc = _mm256_fmadd_ps(pf1, _mm256_set1_ps(d1 * dxb1), $acc);
                        $off += m0 * xsb0;
                        $off += m1 * xsb1;
                    }};
                }
                row2!(r, acc0, off0);
                row2!(r + 1, acc1, off1);
                row2!(r + 2, acc2, off2);
                row2!(r + 3, acc3, off3);
                kb += 2;
            }
        }
        WeightFmt::Q8_0 => {
            let bias128 = _mm512_set1_epi8(-128i8);
            while kb + 2 <= nb {
                let xv = unsafe { _mm512_loadu_si512(xq.add(kb * 32).cast::<__m512i>()) };
                let x_bias = _mm512_dpbusd_epi32(zero512, bias128, xv);
                let dxb0 = unsafe { *dx.add(kb) };
                let dxb1 = unsafe { *dx.add(kb + 1) };
                macro_rules! row2 {
                    ($rr:expr, $acc:ident) => {{
                        let block = ($rr) * nb + kb;
                        let w = unsafe {
                            _mm512_loadu_si512(codes.add(block * 32).cast::<__m512i>())
                        };
                        let p32 = _mm512_sub_epi32(
                            _mm512_dpbusd_epi32(zero512, _mm512_xor_si512(w, bias128), xv),
                            x_bias,
                        );
                        let pf = _mm512_cvtepi32_ps(p32);
                        let pf0 = _mm512_castps512_ps256(pf);
                        let pf1 = _mm512_extractf32x8_ps::<1>(pf);
                        let d0 = unsafe { rd_f16(params, block * 2) };
                        let d1 = unsafe { rd_f16(params, (block + 1) * 2) };
                        $acc = _mm256_fmadd_ps(pf0, _mm256_set1_ps(d0 * dxb0), $acc);
                        $acc = _mm256_fmadd_ps(pf1, _mm256_set1_ps(d1 * dxb1), $acc);
                    }};
                }
                row2!(r, acc0);
                row2!(r + 1, acc1);
                row2!(r + 2, acc2);
                row2!(r + 3, acc3);
                kb += 2;
            }
        }
        WeightFmt::Q5_0 => {
            let mask = _mm_set1_epi8(0x0F);
            while kb + 2 <= nb {
                let xv = unsafe { _mm512_loadu_si512(xq.add(kb * 32).cast::<__m512i>()) };
                let dxb0 = unsafe { *dx.add(kb) };
                let dxb1 = unsafe { *dx.add(kb + 1) };
                let xsb0 = unsafe { *xsum.add(kb) };
                let xsb1 = unsafe { *xsum.add(kb + 1) };
                macro_rules! row2 {
                    ($rr:expr, $acc:ident, $off:ident) => {{
                        let block = ($rr) * nb + kb;
                        let q0 = unsafe { _mm_loadu_si128(codes.add(block * 16) as *const __m128i) };
                        let q1 = unsafe {
                            _mm_loadu_si128(codes.add((block + 1) * 16) as *const __m128i)
                        };
                        let d0 = unsafe { rd_f16(params, block * 6) };
                        let qh0 = unsafe { rd_u16_raw(params, block * 6 + 2) } as u32
                            | ((unsafe { rd_u16_raw(params, block * 6 + 4) } as u32) << 16);
                        let (hlo0, hhi0) = unsafe { q5_hi_bits(qh0) };
                        let w0 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_add_epi8(_mm_and_si128(q0, mask), hlo0)),
                            _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask), hhi0),
                        );
                        let d1 = unsafe { rd_f16(params, (block + 1) * 6) };
                        let qh1 = unsafe { rd_u16_raw(params, (block + 1) * 6 + 2) } as u32
                            | ((unsafe { rd_u16_raw(params, (block + 1) * 6 + 4) } as u32) << 16);
                        let (hlo1, hhi1) = unsafe { q5_hi_bits(qh1) };
                        let w1 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_add_epi8(_mm_and_si128(q1, mask), hlo1)),
                            _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), mask), hhi1),
                        );
                        let wv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1);
                        let p32 = _mm512_dpbusd_epi32(zero512, wv, xv);
                        let pf = _mm512_cvtepi32_ps(p32);
                        $acc = _mm256_fmadd_ps(
                            _mm512_castps512_ps256(pf),
                            _mm256_set1_ps(d0 * dxb0),
                            $acc,
                        );
                        $acc = _mm256_fmadd_ps(
                            _mm512_extractf32x8_ps::<1>(pf),
                            _mm256_set1_ps(d1 * dxb1),
                            $acc,
                        );
                        $off += -16.0 * d0 * xsb0;
                        $off += -16.0 * d1 * xsb1;
                    }};
                }
                row2!(r, acc0, off0);
                row2!(r + 1, acc1, off1);
                row2!(r + 2, acc2, off2);
                row2!(r + 3, acc3, off3);
                kb += 2;
            }
        }
        WeightFmt::F16 | WeightFmt::Bf16 => {}
    }
    if kb < nb {
        // Odd trailing block fallback (`nb` is odd only in small synthetic tests).
        let mask = _mm_set1_epi8(0x0F);
        let xv = unsafe { _mm256_loadu_si256(xq.add(kb * 32) as *const __m256i) };
        let dxb = unsafe { *dx.add(kb) };
        let xsb = unsafe { *xsum.add(kb) };
        for (ri, (acc, off)) in [
            (&mut acc0, &mut off0),
            (&mut acc1, &mut off1),
            (&mut acc2, &mut off2),
            (&mut acc3, &mut off3),
        ]
        .into_iter()
        .enumerate()
        {
            let block = (r + ri) * nb + kb;
            match fmt {
                WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                    let q = unsafe { _mm_loadu_si128(codes.add(block * 16) as *const __m128i) };
                    let wv = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_and_si128(q, mask)),
                        _mm_and_si128(_mm_srli_epi16(q, 4), mask),
                    );
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(wv, xv),
                        _mm256_set1_epi16(1),
                    );
                    let (d, m) = if fmt == WeightFmt::Q4_1 {
                        (
                            unsafe { rd_f16(params, block * 4) },
                            unsafe { rd_f16(params, block * 4 + 2) },
                        )
                    } else {
                        let d = unsafe { rd_f16(params, block * 2) };
                        (d, -8.0 * d)
                    };
                    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * dxb), *acc);
                    *off += m * xsb;
                }
                WeightFmt::Q5_0 => {
                    let q = unsafe { _mm_loadu_si128(codes.add(block * 16) as *const __m128i) };
                    let d = unsafe { rd_f16(params, block * 6) };
                    let qh = unsafe { rd_u16_raw(params, block * 6 + 2) } as u32
                        | ((unsafe { rd_u16_raw(params, block * 6 + 4) } as u32) << 16);
                    let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                    let wv = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_add_epi8(_mm_and_si128(q, mask), hlo)),
                        _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi),
                    );
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(wv, xv),
                        _mm256_set1_epi16(1),
                    );
                    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * dxb), *acc);
                    *off += -16.0 * d * xsb;
                }
                WeightFmt::Q8_0 => {
                    let w = unsafe { _mm256_loadu_si256(codes.add(block * 32) as *const __m256i) };
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w)),
                        _mm256_set1_epi16(1),
                    );
                    let d = unsafe { rd_f16(params, block * 2) };
                    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * dxb), *acc);
                }
                WeightFmt::F16 | WeightFmt::Bf16 => {}
            }
        }
    }
    unsafe {
        [
            hsum256(acc0) + off0,
            hsum256(acc1) + off1,
            hsum256(acc2) + off2,
            hsum256(acc3) + off3,
        ]
    }
}

pub(super) unsafe fn gemv_vnni512(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
    unsafe { gemv_impl_fn(mat, x, y, pool, block_vnni512) }
}
