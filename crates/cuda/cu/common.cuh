// Shared device helpers for every lf-kernels source (P04; P05/P06 include this, never copy it).
// Numerics are bit-exact with lf-common (02 §2, 01 §3) where the spec pins a rounding.
#pragma once
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <float.h>
#include "params.h"

#ifdef __CUDA_ARCH__
#define LF_ARCH __CUDA_ARCH__
#else
#define LF_ARCH 0
#endif

#define LF_KERNEL(name, Args) extern "C" __global__ void name(const __grid_constant__ Args a)
#define LF_DEV static __device__ __forceinline__

// ---------------------------------------------------------------- PDL (04 preamble)
LF_DEV void lf_pdl_wait() {
#if LF_ARCH >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
LF_DEV void lf_pdl_launch() {
#if LF_ARCH >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ---------------------------------------------------------------- float bit keys
// `a ^ m` as an opaque integer op. NVVM rewrites `bits(f) | 0x80000000` / `bits(f) ^ 0x80000000`
// into `neg.f32(abs.f32(f))` / `neg.f32(f)` on sm_100a, and PTX abs/neg.f32 return a canonical
// NaN for NaN inputs, so a positive NaN's key became 0x7FFFFFFF (below every finite key) instead
// of 0xFFC00000 (above +inf). Every float→key transform goes through this.
LF_DEV uint32_t lf_xor_b32(uint32_t a, uint32_t m) {
    uint32_t r;
    asm("xor.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(m));
    return r;
}
// Monotone key `sign ? ~bits : bits | 0x80000000` (04 §4.5), bit-exact for NaN payloads.
LF_DEV uint32_t lf_f32_mono_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return lf_xor_b32(b, (b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// ---------------------------------------------------------------- bf16
LF_DEV float lf_bf(bf16_t v) { return __bfloat162float(v); }
LF_DEV bf16_t lf_tobf(float v) { return __float2bfloat16_rn(v); }
LF_DEV float lf_rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// ---------------------------------------------------------------- E4M3 (02 §2.1)
// Exact software RNE encode, saturating to 0x7e/0xfe, NaN -> 0x7f (lf_common::e4m3_from_f32).
LF_DEV uint8_t lf_e4m3_from_f32_soft(float x) {
    if (isnan(x)) return 0x7f;
    uint32_t bits = __float_as_uint(x);
    uint8_t s = (bits >> 31) ? 0x80 : 0;
    float a = fabsf(x);
    if (a >= 448.f) return s | 0x7e;
    if (a < 0.015625f) {  // 2^-6: subnormal codes m * 2^-9
        return s | (uint8_t)rintf(__fmul_rn(a, 512.f));
    }
    int e = (int)((__float_as_uint(a) >> 23) & 0xff) - 127;
    float sc = __uint_as_float((uint32_t)(127 + 3 - e) << 23);
    int q = (int)rintf(__fmul_rn(a, sc));
    if (q == 16) { e += 1; q = 8; }
    return s | (uint8_t)(((e + 7) << 3) | (q - 8));
}
LF_DEV uint8_t lf_e4m3_from_f32(float x) {
#if LF_ARCH >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return (uint8_t)(r & 0xff);
#else
    return lf_e4m3_from_f32_soft(x);
#endif
}
// Two values → two E4M3 codes in one conversion (same codes as lf_e4m3_from_f32 on each).
LF_DEV void lf_e4m3x2_from_f32(float a, float b, uint8_t& ca, uint8_t& cb) {
#if LF_ARCH >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
    ca = (uint8_t)(r & 0xff);
    cb = (uint8_t)(r >> 8);
#else
    ca = lf_e4m3_from_f32_soft(a);
    cb = lf_e4m3_from_f32_soft(b);
#endif
}
// Exact decode; 0x7f/0xff -> NaN (0x7fc00000 | sign).
LF_DEV float lf_e4m3_to_f32_soft(uint8_t c) {
    uint32_t e = (c >> 3) & 15, m = c & 7, s = (uint32_t)(c & 0x80) << 24;
    if (e == 15 && m == 7) return __uint_as_float(0x7fc00000u | s);
    if (e == 0) return __uint_as_float(__float_as_uint((float)m * 0.001953125f) | s);  // m * 2^-9
    return __uint_as_float(s | ((e - 7 + 127) << 23) | (m << 20));
}

// Fast branchless packed 2x E4M3 -> packed f16x2 (`uint32_t`):
// - `sm_89+`: 1 hardware `cvt.rn.f16x2.e4m3x2` instruction.
// - `sm_80..86` (Ampere RTX 3090): 8-op branchless SIMD-in-a-register + 1 `sub.rn.f16x2` instruction,
//   bit-exact across all 65,536 `uint16_t` pairs (normals, subnormals, +-0, and +-NaN).
LF_DEV uint32_t lf_e4m3x2_to_f16x2_u32(uint16_t pair) {
#if LF_ARCH >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
    return r;
#elif LF_ARCH >= 800
    uint32_t w = __byte_perm((uint32_t)pair, 0u, 0x5140u);
    uint32_t s = (w & 0x00800080u) << 8;
    uint32_t u = w & 0x007f007fu;
    uint32_t nz = (((u & 0x00780078u) + 0x00780078u) >> 7) & 0x00010001u;
    uint32_t ez = 0x00010001u - nz;
    uint32_t raw = (u << 7) + 0x20002000u + (ez << 10);
    uint32_t sub = ez * 0x2400u;
    uint32_t mag;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(mag) : "r"(raw), "r"(sub));
    uint32_t is_nan = ((u + 0x00010001u) >> 7) & 0x00010001u;
    mag |= is_nan * 0x7e00u;
    return s | mag;
#else
    __half2 h2 = __floats2half2_rn(
        lf_e4m3_to_f32_soft((uint8_t)(pair & 0xffu)),
        lf_e4m3_to_f32_soft((uint8_t)(pair >> 8)));
    uint32_t out;
    *(uint32_t*)&out = *(const uint32_t*)&h2;
    return out;
#endif
}

// Fast branchless packed 2x E4M3 -> packed bf16x2 (`uint32_t`), lossless for all finite E4M3 values.
LF_DEV uint32_t lf_e4m3x2_to_bf16x2_u32(uint16_t pair) {
#if LF_ARCH >= 800
    uint32_t h2 = lf_e4m3x2_to_f16x2_u32(pair);
    uint32_t s = h2 & 0x80008000u;
    uint32_t m = h2 & 0x7fff7fffu;
    uint32_t nz = ((m + 0x7fff7fffu) & 0x80008000u) >> 15;
    uint32_t bf = (m >> 3) + (nz * 0x3800u);
    uint32_t is_nan = (((m & 0x7c007c00u) + 0x04000400u) >> 15) & 0x00010001u;
    return s | (bf | (is_nan * 0x7fc0u));
#else
    bf16_t b0 = lf_tobf(lf_e4m3_to_f32_soft((uint8_t)(pair & 0xffu)));
    bf16_t b1 = lf_tobf(lf_e4m3_to_f32_soft((uint8_t)(pair >> 8)));
    uint32_t out;
    bf16_t* dst = (bf16_t*)&out;
    dst[0] = b0;
    dst[1] = b1;
    return out;
#endif
}

// Same values through the hardware/SIMD E4M3 → f16 conversion (exact: every E4M3 value, subnormals
// included, is an f16) and f16 → f32; the NaN codes keep the soft decoder's payload.
LF_DEV float lf_e4m3_to_f32(uint8_t c) {
#if LF_ARCH >= 800
    uint32_t h = lf_e4m3x2_to_f16x2_u32((uint16_t)c);
    const float v = __half2float(__ushort_as_half((unsigned short)(h & 0xffffu)));
    return (c & 0x7f) == 0x7f ? __uint_as_float(0x7fc00000u | ((uint32_t)(c & 0x80) << 24)) : v;
#else
    return lf_e4m3_to_f32_soft(c);
#endif
}
LF_DEV __half lf_e4m3_to_f16(uint8_t c) {  // exact (= __float2half_rn(lf_e4m3_to_f32(c)))
#if LF_ARCH >= 800
    if ((c & 0x7f) != 0x7f) {
        uint32_t h = lf_e4m3x2_to_f16x2_u32((uint16_t)c);
        return __ushort_as_half((unsigned short)(h & 0xffffu));
    }
#endif
    return __float2half_rn(lf_e4m3_to_f32(c));
}

LF_DEV uint32_t lf_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Exact lossless unpack of 4 packed E2M1 nibbles (`bits 0..15`) into 4 signed int8 bytes (`2 * e2m1 in [-12, +12]`).
// Uses 3 raw `prmt.b32` ops + `lop3` (bypassing CUDA `__byte_perm`'s `& 0x7777` mask!) and maps `-0` (`0x8`) cleanly to `0x00`.
LF_DEV uint32_t lf_unpack_e2m1x4_to_s8x4(uint32_t nib4) {
    uint32_t mag = nib4 & 0x7777u;
    uint32_t pos = lf_prmt_b32(0x03020100u, 0x0c080604u, mag);
    uint32_t neg = lf_prmt_b32(0xfdfeff00u, 0xf4f8fafcu, mag);
    uint32_t sgn = nib4 & 0x8888u;
    uint32_t ctl = sgn | ((sgn ^ 0x8888u) >> 3);
    uint32_t msk = lf_prmt_b32(0x00000080u, 0u, ctl);
    return (pos & ~msk) | (neg & msk);
}

LF_DEV void lf_unpack_e2m1x8_to_s8x8(uint32_t packed8, uint32_t& lo_s8x4, uint32_t& hi_s8x4) {
    lo_s8x4 = lf_unpack_e2m1x4_to_s8x4(packed8 & 0xffffu);
    hi_s8x4 = lf_unpack_e2m1x4_to_s8x4(packed8 >> 16);
}

// Ampere+ (`sm_80+`, 284 TOPS on RTX 3090) `m16n8k16` and `m16n8k32` `s8 x s8 -> s32` Tensor-Core MMA helpers.
LF_DEV void lf_imma_m16n8k16_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t + col_off;
        int sum0 = 0, sum1 = 0;
        for (int kt = 0; kt < 4; ++kt) {
            int aw0 = (int)__shfl_sync(0xffffffffu, a0, (g << 2) | kt);
            int aw1 = (int)__shfl_sync(0xffffffffu, a1, (g << 2) | kt);
            int bw  = (int)__shfl_sync(0xffffffffu, b0, (n << 2) | kt);
            sum0 = __dp4a(aw0, bw, sum0);
            sum1 = __dp4a(aw1, bw, sum1);
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

LF_DEV void lf_imma_m16n8k32_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    lf_imma_m16n8k16_s8(d, a[0], a[1], b0);
    lf_imma_m16n8k16_s8(d, a[2], a[3], b1);
#endif
}

// ---------------------------------------------------------------- E2M1 (02 §2)
// Software on every arch. Sign -> bit 3; RNE ties-to-even over {0,.5,1,1.5,2,3,4,6}; |x| > 6 -> 7.
// NaN -> 0x7 (lf-common ruling: PTX satfinite maps NaN to +MAX_NORM).
LF_DEV uint8_t lf_e2m1_from_f32(float x) {
    if (isnan(x)) return 0x7;
    uint8_t s = (__float_as_uint(x) >> 31) ? 0x8 : 0;
    float a = fabsf(x);
    uint8_t m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3
              : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
    return s | m;
}
LF_DEV float lf_e2m1_to_f32(uint8_t c) {
    uint32_t m = c & 7, e = m >> 1;
    float v = e == 0 ? (float)(m & 1) * 0.5f : __uint_as_float((e - 1 + 127) << 23) * (1.f + 0.5f * (float)(m & 1));
    return (c & 8) ? -v : v;
}

// ---------------------------------------------------------------- E8M0 / pow2ceil (02 §2.2)
LF_DEV float lf_e8m0_value(uint8_t c) {
    // select form (no divergent branches in the per-k-step weight-scale decode)
    uint32_t b = (uint32_t)c << 23;
    b = c == 0 ? 0x00400000u : b;  // 2^-127
    b = c == 255 ? 0x7fc00000u : b;
    return __uint_as_float(b);
}
LF_DEV uint8_t lf_e8m0_from_pow2(float s) { return (uint8_t)((__float_as_uint(s) >> 23) & 0xff); }
LF_DEV float lf_pow2ceil(float v) {
    uint32_t bits = __float_as_uint(v);
    int e = (int)((bits >> 23) & 0xff) - 127;
    if (bits & 0x007fffffu) e += 1;
    if (e >= 128) return __uint_as_float(0x7f800000u);
    if (e < -126) return FLT_MIN;
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

// x / s, correctly rounded (= __fdiv_rn(x, s)). When s is a normal power of two whose reciprocal
// is a normal float, x·(1/s) is the same correctly rounded value of the same real quotient, so the
// IEEE division (MUFU + Newton steps + an FCHK slow-path call for zero/denormal/large operands)
// becomes one multiply; any other s takes __fdiv_rn.
LF_DEV float lf_div_pow2(float x, float s) {
    const uint32_t b = __float_as_uint(s), e = (b >> 23) & 0xff;
    if ((b & 0x807fffffu) == 0 && e >= 1 && e <= 253) return __fmul_rn(x, __uint_as_float((254u - e) << 23));
    return __fdiv_rn(x, s);
}

// q[i] = v[i] / s for N values sharing s: one test, then N multiplies (or N divisions).
template <int N>
LF_DEV void lf_div_pow2_n(const float (&v)[N], float s, float (&q)[N]) {
    const uint32_t b = __float_as_uint(s), e = (b >> 23) & 0xff;
    if ((b & 0x807fffffu) == 0 && e >= 1 && e <= 253) {
        const float r = __uint_as_float((254u - e) << 23);
#pragma unroll
        for (int i = 0; i < N; ++i) q[i] = __fmul_rn(v[i], r);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) q[i] = __fdiv_rn(v[i], s);
    }
}

// ---------------------------------------------------------------- reductions
// Max over LANES consecutive lanes (xor butterfly; LANES in {1,2,4,8,16,32}); the full warp
// must be converged. fmaxf drops NaN like lf_common::amax.
template <int LANES>
LF_DEV float lf_amax_group(float local) {
#pragma unroll
    for (int o = LANES / 2; o > 0; o >>= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, o));
    return local;
}
LF_DEV float lf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
LF_DEV float lf_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Block sum over NWARPS warps; smem holds NWARPS floats. Every thread gets the total (warp order).
template <int NWARPS>
LF_DEV float lf_block_sum(float v, float* smem) {
    v = lf_warp_sum(v);
    int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smem[w] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < NWARPS; ++i) t += smem[i];
    __syncthreads();
    return t;
}

// ---------------------------------------------------------------- quantizers (01 §3)
LF_DEV float lf_clamp6(float v) { return isnan(v) ? v : fminf(fmaxf(v, -6.f), 6.f); }
LF_DEV float lf_fp4_rt(float x, float s) { return lf_e2m1_to_f32(lf_e2m1_from_f32(lf_clamp6(lf_div_pow2(x, s)))) * s; }
LF_DEV float lf_act_scale(float amax) { return lf_pow2ceil(__fdiv_rn(fmaxf(amax, 1e-4f), 448.f)); }

// Q_FP8 per 32 (one element per lane, LANES = 32/EPT lanes per group).
template <int EPT>
LF_DEV void lf_q_fp8_32_ept(float (&v)[EPT]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) a = fmaxf(a, fabsf(v[i]));
    float s = lf_act_scale(lf_amax_group<32 / EPT>(a));
    float q[EPT];
    lf_div_pow2_n<EPT>(v, s, q);
#pragma unroll
    for (int i = 0; i < EPT; ++i) v[i] = lf_e4m3_to_f32(lf_e4m3_from_f32(q[i])) * s;
}
LF_DEV float lf_q_fp8_32(float x) { float v[1] = {x}; lf_q_fp8_32_ept<1>(v); return v[0]; }

// Q_FP4_E8M0 per 32.
template <int EPT>
LF_DEV void lf_q_fp4_e8m0_32_ept(float (&v)[EPT]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) a = fmaxf(a, fabsf(v[i]));
    float s = lf_pow2ceil(__fdiv_rn(fmaxf(lf_amax_group<32 / EPT>(a), 6.f * FLT_MIN), 6.f));
#pragma unroll
    for (int i = 0; i < EPT; ++i) v[i] = lf_fp4_rt(v[i], s);
}
LF_DEV float lf_q_fp4_e8m0_32(float x) { float v[1] = {x}; lf_q_fp4_e8m0_32_ept<1>(v); return v[0]; }
// Scale (power of two) of a Q_FP4_E8M0 group whose amax is `amax`.
LF_DEV float lf_fp4_e8m0_scale(float amax) { return lf_pow2ceil(__fdiv_rn(fmaxf(amax, 6.f * FLT_MIN), 6.f)); }

// Q_FP4_E4M3 per 16.
template <int EPT>
LF_DEV void lf_q_fp4_e4m3_16_ept(float (&v)[EPT]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) a = fmaxf(a, fabsf(v[i]));
    float s = lf_e4m3_to_f32(lf_e4m3_from_f32(__fdiv_rn(fmaxf(lf_amax_group<16 / EPT>(a), 6.f / 512.f), 6.f)));
#pragma unroll
    for (int i = 0; i < EPT; ++i) v[i] = lf_fp4_rt(v[i], s);
}
LF_DEV float lf_q_fp4_e4m3_16(float x) { float v[1] = {x}; lf_q_fp4_e4m3_16_ept<1>(v); return v[0]; }

// E4M3 block quantization per 32: codes + E8M0 scale byte (returned); *sv = scale value.
template <int EPT>
LF_DEV uint8_t lf_e4m3_block_quant32_ept(const float (&v)[EPT], uint8_t (&codes)[EPT], float* sv = nullptr) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) a = fmaxf(a, fabsf(v[i]));
    float s = lf_act_scale(lf_amax_group<32 / EPT>(a));
    float q[EPT];
    lf_div_pow2_n<EPT>(v, s, q);
    if constexpr (EPT % 2 == 0) {
#pragma unroll
        for (int i = 0; i < EPT; i += 2) lf_e4m3x2_from_f32(q[i], q[i + 1], codes[i], codes[i + 1]);
    } else {
#pragma unroll
        for (int i = 0; i < EPT; ++i) codes[i] = lf_e4m3_from_f32(q[i]);
    }
    if (sv) *sv = s;
    return lf_e8m0_from_pow2(s);
}
LF_DEV uint8_t lf_e4m3_block_quant32(float x, uint8_t* code, float* sv = nullptr) {
    float v[1] = {x};
    uint8_t c[1];
    uint8_t sb = lf_e4m3_block_quant32_ept<1>(v, c, sv);
    *code = c[0];
    return sb;
}

// ---------------------------------------------------------------- math
// 04 §3.4 verbatim (fast exp/log intrinsics).
LF_DEV float lf_sqrt_softplus(float x) {
    float e = __expf(x);
    float l = e < (1.f / 128.f) ? e * (1.f - e * (0.5f - __fdiv_rn(e, 3.f))) : __logf(1.f + e);
    return sqrtf(x > 20.f ? x : l);
}
LF_DEV float lf_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
LF_DEV float lf_silu(float g) { return g / (1.f + expf(-g)); }
LF_DEV float lf_rms_rs(float ss, int n, float eps) { return 1.f / sqrtf(ss / (float)n + eps); }
LF_DEV float lf_rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// RoPE pair (01 §4); callers round each output to bf16.
LF_DEV void lf_rot_pair(float a, float b, float c, float s, bool inverse, float& o0, float& o1) {
    if (!inverse) {
        o0 = fmaf(a, c, -__fmul_rn(b, s));
        o1 = fmaf(a, s, __fmul_rn(b, c));
    } else {
        o0 = fmaf(a, c, __fmul_rn(b, s));
        o1 = fmaf(b, c, -__fmul_rn(a, s));
    }
}

// Hyper-connection block input (01 §5.3).
LF_DEV float lf_hc_xraw(const float pre[4], const float h[4]) {
    return fmaf(pre[3], h[3], fmaf(pre[2], h[2], fmaf(pre[1], h[1], __fmul_rn(pre[0], h[0]))));
}

static __host__ __device__ __forceinline__ int lf_kpos32(int k) {
    return 8 * ((k & 7) >> 1) + (k & 1) + 2 * ((k >> 3) & 1) + 4 * (k >> 4);
}

// ---------------------------------------------------------------- system-scope memory (07 §6)
LF_DEV void lf_st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
LF_DEV uint32_t lf_ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
LF_DEV uint16_t lf_ld_cv_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}

// ---------------------------------------------------------------- clusters (>= 900)
LF_DEV uint32_t lf_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
LF_DEV int lf_cluster_rank() {
#if LF_ARCH >= 900
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return (int)r;
#else
    return 0;
#endif
}
LF_DEV int lf_cluster_size() {
#if LF_ARCH >= 900
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r));
    return (int)r;
#else
    return 1;
#endif
}
LF_DEV void lf_cluster_sync() {
#if LF_ARCH >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
}
template <class T>
LF_DEV T* lf_dsmem_map(T* p, int rank) {
#if LF_ARCH >= 900
    uint64_t out;
    asm volatile("mapa.u64 %0, %1, %2;" : "=l"(out) : "l"((uint64_t)p), "r"(rank));
    return (T*)out;
#else
    (void)rank;
    return p;
#endif
}

// ---------------------------------------------------------------- async copies
LF_DEV void lf_cp_async16(void* smem, const void* g) {
#if LF_ARCH >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(lf_smem_u32(smem)), "l"(g) : "memory");
#else
    *(int4*)smem = *(const int4*)g;
#endif
}
LF_DEV void lf_cp_async_commit() {
#if LF_ARCH >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
LF_DEV void lf_cp_async_wait() {
#if LF_ARCH >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

#if LF_ARCH >= 900
LF_DEV void lf_mbar_init(uint64_t* bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(lf_smem_u32(bar)), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
LF_DEV void lf_mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(lf_smem_u32(bar)), "r"(bytes) : "memory");
}
LF_DEV void lf_mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(lf_smem_u32(bar)) : "memory");
}
LF_DEV void lf_mbar_wait(uint64_t* bar, uint32_t phase) {
    uint32_t done = 0;
    while (!done) {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done)
            : "r"(lf_smem_u32(bar)), "r"(phase)
            : "memory");
    }
}
LF_DEV void lf_bulk_g2s(void* smem, const void* g, uint32_t bytes, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(lf_smem_u32(smem)),
        "l"(g), "r"(bytes), "r"(lf_smem_u32(bar))
        : "memory");
}
#endif

// Whole-block copy of `bytes` (multiple of 16, 16-aligned) into shared memory. At >= 900 `bar` is
// an mbarrier initialised with count 1 and `phase` its current parity; below, a cooperative copy.
LF_DEV void lf_block_copy(void* smem, const void* g, uint32_t bytes, uint64_t* bar, uint32_t phase) {
#if LF_ARCH >= 900
    if (threadIdx.x == 0) {
        lf_mbar_expect_tx(bar, bytes);
        lf_bulk_g2s(smem, g, bytes, bar);
    }
    lf_mbar_wait(bar, phase);
#else
    (void)bar;
    (void)phase;
    for (uint32_t i = threadIdx.x * 16; i < bytes; i += blockDim.x * 16) *(int4*)((char*)smem + i) = *(const int4*)((const char*)g + i);
    __syncthreads();
#endif
}

// Interleaved Qwen4 text/time, y, x pairs (11,11,10). KV addresses remain physical.
LF_DEV unsigned lf_q4_position(const uint4* positions, unsigned pos, int pair) {
    if (!positions) return pos;
    uint4 p=positions[pos];
    return pair%3==1 && pair<33 ? p.y : pair%3==2 && pair<30 ? p.z : p.x;
}
// Scalar pooled-key position follows the Vulkan indexer at the end of each pool.
LF_DEV unsigned lf_q4_pool_position(const uint4* positions, unsigned first, unsigned width) {
    if (!positions) return first;
    unsigned last=positions[first+width-1].x;
    return last>=width-1 ? last-(width-1) : first;
}
