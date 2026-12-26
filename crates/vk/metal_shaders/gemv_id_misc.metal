// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for quantized MoE expert decode & M<=8 verify (`gemv_id_misc.metal`)
// - Zero-bank-conflict `SB_STRIDE = 17` (`gcd(17, 32) == 1`) `threadgroup half2 sh_af[128 * 17]`
// - Zero-extra-SLM `int sh_ai8[2048]` alias when `1024 < cnt * k_u32 <= 2048` (covers cnt=3..4 @ K=2048 M=4 MTP verify!)
// - 16-lane/block 100% simdgroup utilization even at `K=512` (`n_blocks=2` `w_down_exps`!)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 2u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif

// Flint IQ2_XXS expert decode specializes K/256 and threadgroup width.
#ifndef SPEC_2
#define SPEC_2 0u
#endif
#ifndef SPEC_3
#define SPEC_3 256u
#endif
#ifndef SPEC_4
#define SPEC_4 0u
#endif
#ifndef SPEC_5
#define SPEC_5 0u
#endif
#ifndef SPEC_6
#define SPEC_6 0u
#endif
#ifndef SPEC_7
#define SPEC_7 0u
#endif
constexpr constant uint WG = SPEC_3;
constexpr constant uint FMT = SPEC_0;
constexpr constant uint M   = SPEC_1;
constexpr constant uint TWO_ROWS = SPEC_4;
constexpr constant uint EXP_C_BYTES = SPEC_5;
constexpr constant uint EXP_P_BYTES = SPEC_6;
constexpr constant uint PINNED_PARAMS = SPEC_7;

struct Pc {
    uint n_rows;
    uint n_blocks;
    uint act_stride_u32;
    uint sa_stride;
    uint apply_rw;
};

constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant short IQ4NL_S[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) {
    return float(int(v) - (int(v & 0x80u) << 1));
}
inline float h16_p(device const uint* params, uint off) {
    uint lo = p8(params, off) | (p8(params, off + 1u) << 8u);
    return float(as_type<half2>(lo).x);
}
inline uint u32_p(device const uint* params, uint off) {
    return p8(params, off) | (p8(params, off + 1u) << 8u) | (p8(params, off + 2u) << 16u) | (p8(params, off + 3u) << 24u);
}
inline float dot4_u8_i8(uint w, int a) {
    uchar4 wb = as_type<uchar4>(w);
    char4  ab = as_type<char4>(a);
    return (float(wb.x) * float(ab.x) + float(wb.y) * float(ab.y))
         + (float(wb.z) * float(ab.z) + float(wb.w) * float(ab.w));
}
inline int sum4_i8(int a) {
    char4 ab = as_type<char4>(a);
    return (int(ab.x) + int(ab.y)) + (int(ab.z) + int(ab.w));
}
inline float4 unpack_iq_u8x4(uint gword, uint s4) {
    if (FMT >= 13u && FMT <= 16u) {
        // IQ3_XXS, IQ2_S, IQ2_XS and IQ2_XXS: spread four sign bits to
        // byte LSBs. All grid magnitudes are in 1..127, so negating
        // selected bytes in two's complement cannot carry across bytes.
        uint neg = (s4 * 0x204081u) & 0x01010101u;
        return float4(as_type<char4>((gword ^ (neg * 255u)) + neg));
    }
    float4 f = float4(as_type<uchar4>(gword));
    uint4 sb = (uint4(s4) << uint4(31u, 30u, 29u, 28u)) & 0x80000000u;
    return as_type<float4>(as_type<uint4>(f) ^ sb);
}
inline float4 unpack_iq1_s8x4(uint gword, float dv) {
    char4 b = as_type<char4>(gword);
    return float4(float(b.x) + dv, float(b.y) + dv, float(b.z) + dv, float(b.w) + dv);
}
inline float mxfp4_k(uint nib) {
    uint mag = nib & 7u;
    uint e = mag >> 1u;
    int iv = (e == 0u) ? int(mag) : ((2 + int(mag & 1u)) << (e - 1u));
    return float(((nib & 8u) != 0u) ? -iv : iv);
}

template <uint MAX_M>
inline void accum_sub16_f4(
    float4 w0,
    float4 w1,
    float4 w2,
    float4 w3,
    float scale_db,
    uint sb,
    uint h,
    uint cnt,
    uint k_sc,
    uint k_u32,
    bool use_sh,
    bool use_sh_multi,
    bool use_sh_i8,
    threadgroup const half2* sh_af,
    threadgroup const float* sh_sa,
    threadgroup const int* sh_ai8,
    device const int* act,
    device const float* asc,
    thread const uint* ao,
    thread const uint* so,
    thread float* acc_m
) {
    constexpr uint SB_STR = 17u;
    if (use_sh) {
        uint a2 = sb * SB_STR + h * 8u;
        float4 p = w0 * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
        p = fma(w1, float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), p);
        p = fma(w2, float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u])), p);
        p = fma(w3, float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u])), p);
        acc_m[0] = fma(scale_db * sh_sa[sb], (p.x + p.y) + (p.z + p.w), acc_m[0]);
    } else if (use_sh_multi) {
        #pragma unroll
        for (uint k = 0u; k < MAX_M; ++k) {
            if (k < cnt) {
                uint a2 = (k * k_sc + sb) * SB_STR + h * 8u;
                float4 p = w0 * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                p = fma(w1, float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), p);
                p = fma(w2, float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u])), p);
                p = fma(w3, float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u])), p);
                acc_m[k] = fma(scale_db * sh_sa[k * k_sc + sb], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    } else {
        uint a_off = sb * 8u + h * 4u;
        #pragma unroll
        for (uint k = 0u; k < MAX_M; ++k) {
            if (k < cnt) {
                int4 av = use_sh_i8
                    ? *reinterpret_cast<threadgroup const int4*>(sh_ai8 + k * k_u32 + a_off)
                    : *reinterpret_cast<device const int4*>(act + ao[k] + a_off);
                float sa = use_sh_i8 ? sh_sa[k * k_sc + sb] : asc[so[k] + sb];
                float4 p = w0 * float4(as_type<char4>(av.x));
                p = fma(w1, float4(as_type<char4>(av.y)), p);
                p = fma(w2, float4(as_type<char4>(av.z)), p);
                p = fma(w3, float4(as_type<char4>(av.w)), p);
                acc_m[k] = fma(scale_db * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
}

template <uint MAX_M, uint ROWS>
inline void accum_sub16_f4_2row(
    float4 w0, float4 w1, float4 w2, float4 w3, float scale_db0,
    float4 w10, float4 w11, float4 w12, float4 w13, float scale_db1, bool has1,
    uint sb, uint h, uint cnt, uint k_sc, uint k_u32,
    bool use_sh, bool use_sh_multi, bool use_sh_i8,
    threadgroup const half2* sh_af,
    threadgroup const float* sh_sa,
    threadgroup const int* sh_ai8,
    device const int* act,
    device const float* asc,
    thread const uint* ao,
    thread const uint* so,
    thread float* acc_m,
    thread float* acc1_m
) {
    constexpr uint SB_STR = 17u;
    if (use_sh) {
        uint a2 = sb * SB_STR + h * 8u;
        float4 a0 = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
        float4 a1 = float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u]));
        float4 a2v = float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u]));
        float4 a3v = float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u]));
        float sa = sh_sa[sb];
        float4 p = fma(w3, a3v, fma(w2, a2v, fma(w1, a1, w0 * a0)));
        acc_m[0] = fma(scale_db0 * sa, (p.x + p.y) + (p.z + p.w), acc_m[0]);
        if (ROWS == 2u && has1) {
            float4 p1 = fma(w13, a3v, fma(w12, a2v, fma(w11, a1, w10 * a0)));
            acc1_m[0] = fma(scale_db1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[0]);
        }
    } else if (use_sh_multi) {
        #pragma unroll
        for (uint k = 0u; k < MAX_M; ++k) {
            if (k < cnt) {
                uint a2 = (k * k_sc + sb) * SB_STR + h * 8u;
                float4 a0 = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                float4 a1 = float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u]));
                float4 a2v = float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u]));
                float4 a3v = float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u]));
                float sa = sh_sa[k * k_sc + sb];
                float4 p = fma(w3, a3v, fma(w2, a2v, fma(w1, a1, w0 * a0)));
                acc_m[k] = fma(scale_db0 * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                if (ROWS == 2u && has1) {
                    float4 p1 = fma(w13, a3v, fma(w12, a2v, fma(w11, a1, w10 * a0)));
                    acc1_m[k] = fma(scale_db1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                }
            }
        }
    } else {
        uint a_off = sb * 8u + h * 4u;
        #pragma unroll
        for (uint k = 0u; k < MAX_M; ++k) {
            if (k < cnt) {
                int4 av = use_sh_i8
                    ? *reinterpret_cast<threadgroup const int4*>(sh_ai8 + k * k_u32 + a_off)
                    : *reinterpret_cast<device const int4*>(act + ao[k] + a_off);
                float sa = use_sh_i8 ? sh_sa[k * k_sc + sb] : asc[so[k] + sb];
                float4 a0 = float4(as_type<char4>(av.x)), a1 = float4(as_type<char4>(av.y));
                float4 a2v = float4(as_type<char4>(av.z)), a3v = float4(as_type<char4>(av.w));
                float4 p = fma(w3, a3v, fma(w2, a2v, fma(w1, a1, w0 * a0)));
                acc_m[k] = fma(scale_db0 * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                if (ROWS == 2u && has1) {
                    float4 p1 = fma(w13, a3v, fma(w12, a2v, fma(w11, a1, w10 * a0)));
                    acc1_m[k] = fma(scale_db1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                }
            }
        }
    }
}

inline int dot_q4_2l_s4(uint2 qw, short4 al0, short4 al1, short4 ah0, short4 ah1) {
    short4 p = short4(as_type<uchar4>(qw.x & 0x0F0F0F0Fu)) * al0;
    p += short4(as_type<uchar4>(qw.y & 0x0F0F0F0Fu)) * al1;
    p += short4(as_type<uchar4>((qw.x >> 4u) & 0x0F0F0F0Fu)) * ah0;
    p += short4(as_type<uchar4>((qw.y >> 4u) & 0x0F0F0F0Fu)) * ah1;
    return (int(p.x) + int(p.y)) + (int(p.z) + int(p.w));
}

inline int dot_iq4nl_2l_s4(uint2 qw, short4 al0, short4 al1, short4 ah0, short4 ah1) {
    uint x = qw.x, y = qw.y;
    short4 p0 = short4(IQ4NL_S[x & 15u], IQ4NL_S[(x >> 8u) & 15u], IQ4NL_S[(x >> 16u) & 15u], IQ4NL_S[(x >> 24u) & 15u]) * al0;
    short4 p1 = short4(IQ4NL_S[y & 15u], IQ4NL_S[(y >> 8u) & 15u], IQ4NL_S[(y >> 16u) & 15u], IQ4NL_S[(y >> 24u) & 15u]) * al1;
    x >>= 4u; y >>= 4u;
    short4 p2 = short4(IQ4NL_S[x & 15u], IQ4NL_S[(x >> 8u) & 15u], IQ4NL_S[(x >> 16u) & 15u], IQ4NL_S[(x >> 24u) & 15u]) * ah0;
    short4 p3 = short4(IQ4NL_S[y & 15u], IQ4NL_S[(y >> 8u) & 15u], IQ4NL_S[(y >> 16u) & 15u], IQ4NL_S[(y >> 24u) & 15u]) * ah1;
    // Sum two short4 products at a time in int (max |-127*-128| = 16256, 2 terms <= 32512 <= 32767).
    int4 sum4 = int4(p0 + p1) + int4(p2 + p3);
    return (sum4.x + sum4.y) + (sum4.z + sum4.w);
}

inline int dot_q5_4l_s4(uint vui, uint qh, uint sub, short4 al, short4 ah) {
    uint qh_lo = (qh >> (sub * 4u)) & 0xFu;
    uint qh_hi = (qh >> (16u + sub * 4u)) & 0xFu;
    uint h0 = (qh_lo * 0x02040810u) & 0x10101010u;
    uint h1 = (qh_hi * 0x02040810u) & 0x10101010u;
    short4 p = short4(as_type<uchar4>((vui & 0x0F0F0F0Fu) | h0)) * al
             + short4(as_type<uchar4>(((vui >> 4u) & 0x0F0F0F0Fu) | h1)) * ah;
    return (int(p.x) + int(p.y)) + (int(p.z) + int(p.w));
}

inline float dot_q8_4l_f4(uint2 qw, float4 a0, float4 a1) {
    float4 p = fma(float4(as_type<char4>(qw.y)), a1, float4(as_type<char4>(qw.x)) * a0);
    return (p.x + p.y) + (p.z + p.w);
}

#if SPEC_0 == 0u || SPEC_0 == 1u || SPEC_0 == 5u || SPEC_0 == 10u || SPEC_0 == 11u
template <uint ROWS_PER_SG>
inline void accum_m1_fast_tile(
    uint t_len,
    uint b_tile,
    uint lane,
    device const uint* codes,
    device const uint* params,
    threadgroup const int* sh_ai8,
    threadgroup const float* sh_sa,
    uint cbase0, uint cbase1, uint cbase2, uint cbase3,
    uint pbase0, uint pbase1, uint pbase2, uint pbase3,
    thread float& acc0, thread float& acc1, thread float& acc2, thread float& acc3
) {
#if SPEC_0 == 1u || SPEC_0 == 10u || SPEC_0 == 11u
#if SPEC_0 == 1u || SPEC_0 == 10u
    device const half* params_h = reinterpret_cast<device const half*>(params);
#endif
    uint lb = lane >> 1u, sub2 = lane & 1u;
    for (uint base = 0u; base < t_len; base += 16u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            int2 al_v = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + l_blk * 8u + sub2 * 2u);
            int2 ah_v = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + l_blk * 8u + 4u + sub2 * 2u);
            float sa = sh_sa[l_blk];
            short4 al0 = short4(as_type<char4>(al_v.x)), al1 = short4(as_type<char4>(al_v.y));
            short4 ah0 = short4(as_type<char4>(ah_v.x)), ah1 = short4(as_type<char4>(ah_v.y));
    #if SPEC_0 != 1u
            short4 s4 = (al0 + al1) + (ah0 + ah1);
            int iasum = (int(s4.x) + int(s4.y)) + (int(s4.z) + int(s4.w));
    #endif

            uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase0 + blk * 4u + sub2 * 2u);
            uint2 qw1 = (ROWS_PER_SG >= 2u) ? *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 4u + sub2 * 2u) : uint2(0u);
    #if SPEC_0 == 1u
            float d0 = float(params_h[pbase0 + blk]);
            float d1 = (ROWS_PER_SG >= 2u) ? float(params_h[pbase1 + blk]) : 0.0f;
            acc0 = fma(sa * d0, float(dot_iq4nl_2l_s4(qw0, al0, al1, ah0, ah1)), acc0);
            if (ROWS_PER_SG >= 2u) {
                acc1 = fma(sa * d1, float(dot_iq4nl_2l_s4(qw1, al0, al1, ah0, ah1)), acc1);
            }
            if (ROWS_PER_SG >= 4u) {
                uint2 qw2 = *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 4u + sub2 * 2u);
                uint2 qw3 = *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 4u + sub2 * 2u);
                float d2 = float(params_h[pbase2 + blk]);
                float d3 = float(params_h[pbase3 + blk]);
                acc2 = fma(sa * d2, float(dot_iq4nl_2l_s4(qw2, al0, al1, ah0, ah1)), acc2);
                acc3 = fma(sa * d3, float(dot_iq4nl_2l_s4(qw3, al0, al1, ah0, ah1)), acc3);
            }
    #elif SPEC_0 == 10u
            float d0 = float(params_h[pbase0 + blk]);
            float d1 = (ROWS_PER_SG >= 2u) ? float(params_h[pbase1 + blk]) : 0.0f;
            int id0 = dot_q4_2l_s4(qw0, al0, al1, ah0, ah1);
            acc0 = fma(sa * d0, float(id0 - (iasum << 3)), acc0);
            if (ROWS_PER_SG >= 2u) {
                int id1 = dot_q4_2l_s4(qw1, al0, al1, ah0, ah1);
                acc1 = fma(sa * d1, float(id1 - (iasum << 3)), acc1);
            }
            if (ROWS_PER_SG >= 4u) {
                uint2 qw2 = *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 4u + sub2 * 2u);
                uint2 qw3 = *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 4u + sub2 * 2u);
                float d2 = float(params_h[pbase2 + blk]);
                float d3 = float(params_h[pbase3 + blk]);
                int id2 = dot_q4_2l_s4(qw2, al0, al1, ah0, ah1);
                int id3 = dot_q4_2l_s4(qw3, al0, al1, ah0, ah1);
                acc2 = fma(sa * d2, float(id2 - (iasum << 3)), acc2);
                acc3 = fma(sa * d3, float(id3 - (iasum << 3)), acc3);
            }
    #else
            half2 dm0 = as_type<half2>(params[pbase0 + blk]);
            half2 dm1 = (ROWS_PER_SG >= 2u) ? as_type<half2>(params[pbase1 + blk]) : half2(0.0h);
            int id0 = dot_q4_2l_s4(qw0, al0, al1, ah0, ah1);
            acc0 = fma(sa, fma(float(dm0.x), float(id0), float(dm0.y) * float(iasum)), acc0);
            if (ROWS_PER_SG >= 2u) {
                int id1 = dot_q4_2l_s4(qw1, al0, al1, ah0, ah1);
                acc1 = fma(sa, fma(float(dm1.x), float(id1), float(dm1.y) * float(iasum)), acc1);
            }
            if (ROWS_PER_SG >= 4u) {
                uint2 qw2 = *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 4u + sub2 * 2u);
                uint2 qw3 = *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 4u + sub2 * 2u);
                half2 dm2 = as_type<half2>(params[pbase2 + blk]);
                half2 dm3 = as_type<half2>(params[pbase3 + blk]);
                int id2 = dot_q4_2l_s4(qw2, al0, al1, ah0, ah1);
                int id3 = dot_q4_2l_s4(qw3, al0, al1, ah0, ah1);
                acc2 = fma(sa, fma(float(dm2.x), float(id2), float(dm2.y) * float(iasum)), acc2);
                acc3 = fma(sa, fma(float(dm3.x), float(id3), float(dm3.y) * float(iasum)), acc3);
            }
    #endif
        }
    }
#elif SPEC_0 == 0u
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    uint lb = lane >> 2u, sub = lane & 3u;
    for (uint base = 0u; base < t_len; base += 8u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            device const ushort* pu0 = reinterpret_cast<device const ushort*>(params8 + pbase0 + blk * 6u);
            float d0 = float(as_type<half>(pu0[0]));
            uint qh0 = uint(pu0[1]) | (uint(pu0[2]) << 16u);
            uint vui0 = codes[cbase0 + blk * 4u + sub];
            float d1 = 0.0f;
            uint qh1 = 0u, vui1 = 0u;
            if (ROWS_PER_SG >= 2u) {
                device const ushort* pu1 = reinterpret_cast<device const ushort*>(params8 + pbase1 + blk * 6u);
                d1 = float(as_type<half>(pu1[0]));
                qh1 = uint(pu1[1]) | (uint(pu1[2]) << 16u);
                vui1 = codes[cbase1 + blk * 4u + sub];
            }

            int a0 = sh_ai8[l_blk * 8u + sub];
            int a1 = sh_ai8[l_blk * 8u + 4u + sub];
            float sa = sh_sa[l_blk];
            short4 al = short4(as_type<char4>(a0)), ah = short4(as_type<char4>(a1));
            short4 s4 = al + ah;
            int iasum = (int(s4.x) + int(s4.y)) + (int(s4.z) + int(s4.w));

            acc0 = fma(sa * d0, float(dot_q5_4l_s4(vui0, qh0, sub, al, ah) - (iasum << 4)), acc0);
            if (ROWS_PER_SG >= 2u) {
                acc1 = fma(sa * d1, float(dot_q5_4l_s4(vui1, qh1, sub, al, ah) - (iasum << 4)), acc1);
            }
            if (ROWS_PER_SG >= 4u) {
                device const ushort* pu2 = reinterpret_cast<device const ushort*>(params8 + pbase2 + blk * 6u);
                float d2 = float(as_type<half>(pu2[0]));
                uint qh2 = uint(pu2[1]) | (uint(pu2[2]) << 16u);
                uint vui2 = codes[cbase2 + blk * 4u + sub];
                acc2 = fma(sa * d2, float(dot_q5_4l_s4(vui2, qh2, sub, al, ah) - (iasum << 4)), acc2);

                device const ushort* pu3 = reinterpret_cast<device const ushort*>(params8 + pbase3 + blk * 6u);
                float d3 = float(as_type<half>(pu3[0]));
                uint qh3 = uint(pu3[1]) | (uint(pu3[2]) << 16u);
                uint vui3 = codes[cbase3 + blk * 4u + sub];
                acc3 = fma(sa * d3, float(dot_q5_4l_s4(vui3, qh3, sub, al, ah) - (iasum << 4)), acc3);
            }
        }
    }
#elif SPEC_0 == 5u
    uint lb = lane >> 2u, sub = lane & 3u;
    for (uint base = 0u; base < t_len; base += 8u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase0 + blk * 8u + sub * 2u);
            uint pidx0 = pbase0 + blk;
            half2 ph0 = as_type<half2>(params[pidx0 >> 1u]);
            float d0 = float(((pidx0 & 1u) == 0u) ? ph0.x : ph0.y);
            uint2 qw1 = uint2(0u);
            float d1 = 0.0f;
            if (ROWS_PER_SG >= 2u) {
                qw1 = *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 8u + sub * 2u);
                uint pidx1 = pbase1 + blk;
                half2 ph1 = as_type<half2>(params[pidx1 >> 1u]);
                d1 = float(((pidx1 & 1u) == 0u) ? ph1.x : ph1.y);
            }

            int2 av = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + l_blk * 8u + sub * 2u);
            float sa = sh_sa[l_blk];
            float4 a0 = float4(as_type<char4>(av.x)), a1 = float4(as_type<char4>(av.y));

            acc0 = fma(d0 * sa, dot_q8_4l_f4(qw0, a0, a1), acc0);
            if (ROWS_PER_SG >= 2u) {
                acc1 = fma(d1 * sa, dot_q8_4l_f4(qw1, a0, a1), acc1);
            }
            if (ROWS_PER_SG >= 4u) {
                uint2 qw2 = *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 8u + sub * 2u);
                uint pidx2 = pbase2 + blk;
                half2 ph2 = as_type<half2>(params[pidx2 >> 1u]);
                float d2 = float(((pidx2 & 1u) == 0u) ? ph2.x : ph2.y);
                acc2 = fma(d2 * sa, dot_q8_4l_f4(qw2, a0, a1), acc2);

                uint2 qw3 = *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 8u + sub * 2u);
                uint pidx3 = pbase3 + blk;
                half2 ph3 = as_type<half2>(params[pidx3 >> 1u]);
                float d3 = float(((pidx3 & 1u) == 0u) ? ph3.x : ph3.y);
                acc3 = fma(d3 * sa, dot_q8_4l_f4(qw3, a0, a1), acc3);
            }
        }
    }
#endif
}

template <uint ROWS_PER_SG, uint MAX_M>
inline void accum_multi_fast_tile(
    uint t_len,
    uint b_tile,
    uint cnt,
    uint lane,
    device const uint* codes,
    device const uint* params,
    threadgroup const int* sh_ai8,
    threadgroup const float* sh_sa,
    uint cbase0, uint cbase1, uint cbase2, uint cbase3,
    uint pbase0, uint pbase1, uint pbase2, uint pbase3,
    thread float* acc0_m, thread float* acc1_m, thread float* acc2_m, thread float* acc3_m
) {
#if SPEC_0 == 1u || SPEC_0 == 10u || SPEC_0 == 11u
#if SPEC_0 == 1u || SPEC_0 == 10u
    device const half* params_h = reinterpret_cast<device const half*>(params);
#endif
    uint lb = lane >> 1u, sub2 = lane & 1u;
    for (uint base = 0u; base < t_len; base += 16u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase0 + blk * 4u + sub2 * 2u);
            uint2 qw1 = (ROWS_PER_SG >= 2u) ? *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 4u + sub2 * 2u) : uint2(0u);
            uint2 qw2 = (ROWS_PER_SG >= 4u) ? *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 4u + sub2 * 2u) : uint2(0u);
            uint2 qw3 = (ROWS_PER_SG >= 4u) ? *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 4u + sub2 * 2u) : uint2(0u);
    #if SPEC_0 == 1u || SPEC_0 == 10u
            float d0 = float(params_h[pbase0 + blk]);
            float d1 = (ROWS_PER_SG >= 2u) ? float(params_h[pbase1 + blk]) : 0.0f;
            float d2 = (ROWS_PER_SG >= 4u) ? float(params_h[pbase2 + blk]) : 0.0f;
            float d3 = (ROWS_PER_SG >= 4u) ? float(params_h[pbase3 + blk]) : 0.0f;
    #else
            half2 dm0 = as_type<half2>(params[pbase0 + blk]);
            half2 dm1 = (ROWS_PER_SG >= 2u) ? as_type<half2>(params[pbase1 + blk]) : half2(0.0h);
            half2 dm2 = (ROWS_PER_SG >= 4u) ? as_type<half2>(params[pbase2 + blk]) : half2(0.0h);
            half2 dm3 = (ROWS_PER_SG >= 4u) ? as_type<half2>(params[pbase3 + blk]) : half2(0.0h);
    #endif
    #if SPEC_0 == 1u
            // Unpack row 0 (& row 1) IQ4_NL LUT weights once across all `cnt` tokens (saves cnt x 16 LUT ops!).
            short4 w0_l0 = short4(IQ4NL_S[qw0.x & 15u], IQ4NL_S[(qw0.x >> 8u) & 15u], IQ4NL_S[(qw0.x >> 16u) & 15u], IQ4NL_S[(qw0.x >> 24u) & 15u]);
            short4 w0_l1 = short4(IQ4NL_S[qw0.y & 15u], IQ4NL_S[(qw0.y >> 8u) & 15u], IQ4NL_S[(qw0.y >> 16u) & 15u], IQ4NL_S[(qw0.y >> 24u) & 15u]);
            short4 w0_h0 = short4(IQ4NL_S[(qw0.x >> 4u) & 15u], IQ4NL_S[(qw0.x >> 12u) & 15u], IQ4NL_S[(qw0.x >> 20u) & 15u], IQ4NL_S[(qw0.x >> 28u) & 15u]);
            short4 w0_h1 = short4(IQ4NL_S[(qw0.y >> 4u) & 15u], IQ4NL_S[(qw0.y >> 12u) & 15u], IQ4NL_S[(qw0.y >> 20u) & 15u], IQ4NL_S[(qw0.y >> 28u) & 15u]);
            short4 w1_l0 = (ROWS_PER_SG >= 2u) ? short4(IQ4NL_S[qw1.x & 15u], IQ4NL_S[(qw1.x >> 8u) & 15u], IQ4NL_S[(qw1.x >> 16u) & 15u], IQ4NL_S[(qw1.x >> 24u) & 15u]) : short4(0);
            short4 w1_l1 = (ROWS_PER_SG >= 2u) ? short4(IQ4NL_S[qw1.y & 15u], IQ4NL_S[(qw1.y >> 8u) & 15u], IQ4NL_S[(qw1.y >> 16u) & 15u], IQ4NL_S[(qw1.y >> 24u) & 15u]) : short4(0);
            short4 w1_h0 = (ROWS_PER_SG >= 2u) ? short4(IQ4NL_S[(qw1.x >> 4u) & 15u], IQ4NL_S[(qw1.x >> 12u) & 15u], IQ4NL_S[(qw1.x >> 20u) & 15u], IQ4NL_S[(qw1.x >> 28u) & 15u]) : short4(0);
            short4 w1_h1 = (ROWS_PER_SG >= 2u) ? short4(IQ4NL_S[(qw1.y >> 4u) & 15u], IQ4NL_S[(qw1.y >> 12u) & 15u], IQ4NL_S[(qw1.y >> 20u) & 15u], IQ4NL_S[(qw1.y >> 28u) & 15u]) : short4(0);
    #endif
            for (uint k = 0u; k < cnt; ++k) {
                uint sb_l = k * t_len + l_blk;
                int2 al_v = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + sb_l * 8u + sub2 * 2u);
                int2 ah_v = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + sb_l * 8u + 4u + sub2 * 2u);
                float sa = sh_sa[sb_l];
                short4 al0 = short4(as_type<char4>(al_v.x)), al1 = short4(as_type<char4>(al_v.y));
                short4 ah0 = short4(as_type<char4>(ah_v.x)), ah1 = short4(as_type<char4>(ah_v.y));
    #if SPEC_0 == 1u
                int4 s0 = int4(w0_l0 * al0 + w0_l1 * al1) + int4(w0_h0 * ah0 + w0_h1 * ah1);
                acc0_m[k] = fma(sa * d0, float((s0.x + s0.y) + (s0.z + s0.w)), acc0_m[k]);
                if (ROWS_PER_SG >= 2u) {
                    int4 s1 = int4(w1_l0 * al0 + w1_l1 * al1) + int4(w1_h0 * ah0 + w1_h1 * ah1);
                    acc1_m[k] = fma(sa * d1, float((s1.x + s1.y) + (s1.z + s1.w)), acc1_m[k]);
                }
                if (ROWS_PER_SG >= 4u) {
                    acc2_m[k] = fma(sa * d2, float(dot_iq4nl_2l_s4(qw2, al0, al1, ah0, ah1)), acc2_m[k]);
                    acc3_m[k] = fma(sa * d3, float(dot_iq4nl_2l_s4(qw3, al0, al1, ah0, ah1)), acc3_m[k]);
                }
    #else
                short4 s4 = (al0 + al1) + (ah0 + ah1);
                int iasum = (int(s4.x) + int(s4.y)) + (int(s4.z) + int(s4.w));

                int id0 = dot_q4_2l_s4(qw0, al0, al1, ah0, ah1);
        #if SPEC_0 == 10u
                acc0_m[k] = fma(sa * d0, float(id0 - (iasum << 3)), acc0_m[k]);
        #else
                acc0_m[k] = fma(sa, fma(float(dm0.x), float(id0), float(dm0.y) * float(iasum)), acc0_m[k]);
        #endif
                if (ROWS_PER_SG >= 2u) {
                    int id1 = dot_q4_2l_s4(qw1, al0, al1, ah0, ah1);
        #if SPEC_0 == 10u
                    acc1_m[k] = fma(sa * d1, float(id1 - (iasum << 3)), acc1_m[k]);
        #else
                    acc1_m[k] = fma(sa, fma(float(dm1.x), float(id1), float(dm1.y) * float(iasum)), acc1_m[k]);
        #endif
                }
                if (ROWS_PER_SG >= 4u) {
                    int id2 = dot_q4_2l_s4(qw2, al0, al1, ah0, ah1);
                    int id3 = dot_q4_2l_s4(qw3, al0, al1, ah0, ah1);
        #if SPEC_0 == 10u
                    acc2_m[k] = fma(sa * d2, float(id2 - (iasum << 3)), acc2_m[k]);
                    acc3_m[k] = fma(sa * d3, float(id3 - (iasum << 3)), acc3_m[k]);
        #else
                    acc2_m[k] = fma(sa, fma(float(dm2.x), float(id2), float(dm2.y) * float(iasum)), acc2_m[k]);
                    acc3_m[k] = fma(sa, fma(float(dm3.x), float(id3), float(dm3.y) * float(iasum)), acc3_m[k]);
        #endif
                }
    #endif
            }
        }
    }
#elif SPEC_0 == 0u
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    uint lb = lane >> 2u, sub = lane & 3u;
    for (uint base = 0u; base < t_len; base += 8u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            device const ushort* pu0 = reinterpret_cast<device const ushort*>(params8 + pbase0 + blk * 6u);
            float d0 = float(as_type<half>(pu0[0]));
            uint qh0 = uint(pu0[1]) | (uint(pu0[2]) << 16u);
            uint vui0 = codes[cbase0 + blk * 4u + sub];
            float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint qh1 = 0u, qh2 = 0u, qh3 = 0u, vui1 = 0u, vui2 = 0u, vui3 = 0u;
            if (ROWS_PER_SG >= 2u) {
                device const ushort* pu1 = reinterpret_cast<device const ushort*>(params8 + pbase1 + blk * 6u);
                d1 = float(as_type<half>(pu1[0]));
                qh1 = uint(pu1[1]) | (uint(pu1[2]) << 16u);
                vui1 = codes[cbase1 + blk * 4u + sub];
            }
            if (ROWS_PER_SG >= 4u) {
                device const ushort* pu2 = reinterpret_cast<device const ushort*>(params8 + pbase2 + blk * 6u);
                d2 = float(as_type<half>(pu2[0]));
                qh2 = uint(pu2[1]) | (uint(pu2[2]) << 16u);
                vui2 = codes[cbase2 + blk * 4u + sub];
                device const ushort* pu3 = reinterpret_cast<device const ushort*>(params8 + pbase3 + blk * 6u);
                d3 = float(as_type<half>(pu3[0]));
                qh3 = uint(pu3[1]) | (uint(pu3[2]) << 16u);
                vui3 = codes[cbase3 + blk * 4u + sub];
            }
            for (uint k = 0u; k < cnt; ++k) {
                uint sb_l = k * t_len + l_blk;
                int a0 = sh_ai8[sb_l * 8u + sub];
                int a1 = sh_ai8[sb_l * 8u + 4u + sub];
                float sa = sh_sa[sb_l];
                short4 al = short4(as_type<char4>(a0)), ah = short4(as_type<char4>(a1));
                short4 s4 = al + ah;
                int iasum = (int(s4.x) + int(s4.y)) + (int(s4.z) + int(s4.w));

                acc0_m[k] = fma(sa * d0, float(dot_q5_4l_s4(vui0, qh0, sub, al, ah) - (iasum << 4)), acc0_m[k]);
                if (ROWS_PER_SG >= 2u) {
                    acc1_m[k] = fma(sa * d1, float(dot_q5_4l_s4(vui1, qh1, sub, al, ah) - (iasum << 4)), acc1_m[k]);
                }
                if (ROWS_PER_SG >= 4u) {
                    acc2_m[k] = fma(sa * d2, float(dot_q5_4l_s4(vui2, qh2, sub, al, ah) - (iasum << 4)), acc2_m[k]);
                    acc3_m[k] = fma(sa * d3, float(dot_q5_4l_s4(vui3, qh3, sub, al, ah) - (iasum << 4)), acc3_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 5u
    uint lb = lane >> 2u, sub = lane & 3u;
    for (uint base = 0u; base < t_len; base += 8u) {
        uint l_blk = base + lb;
        if (l_blk < t_len) {
            uint blk = b_tile + l_blk;
            uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase0 + blk * 8u + sub * 2u);
            uint pidx0 = pbase0 + blk;
            half2 ph0 = as_type<half2>(params[pidx0 >> 1u]);
            float d0 = float(((pidx0 & 1u) == 0u) ? ph0.x : ph0.y);
            uint2 qw1 = uint2(0u), qw2 = uint2(0u), qw3 = uint2(0u);
            float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (ROWS_PER_SG >= 2u) {
                qw1 = *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 8u + sub * 2u);
                uint pidx1 = pbase1 + blk;
                half2 ph1 = as_type<half2>(params[pidx1 >> 1u]);
                d1 = float(((pidx1 & 1u) == 0u) ? ph1.x : ph1.y);
            }
            if (ROWS_PER_SG >= 4u) {
                qw2 = *reinterpret_cast<device const uint2*>(codes + cbase2 + blk * 8u + sub * 2u);
                uint pidx2 = pbase2 + blk;
                half2 ph2 = as_type<half2>(params[pidx2 >> 1u]);
                d2 = float(((pidx2 & 1u) == 0u) ? ph2.x : ph2.y);

                qw3 = *reinterpret_cast<device const uint2*>(codes + cbase3 + blk * 8u + sub * 2u);
                uint pidx3 = pbase3 + blk;
                half2 ph3 = as_type<half2>(params[pidx3 >> 1u]);
                d3 = float(((pidx3 & 1u) == 0u) ? ph3.x : ph3.y);
            }
            for (uint k = 0u; k < cnt; ++k) {
                uint sb_l = k * t_len + l_blk;
                int2 av = *reinterpret_cast<threadgroup const int2*>(sh_ai8 + sb_l * 8u + sub * 2u);
                float sa = sh_sa[sb_l];
                float4 a0 = float4(as_type<char4>(av.x)), a1 = float4(as_type<char4>(av.y));

                acc0_m[k] = fma(d0 * sa, dot_q8_4l_f4(qw0, a0, a1), acc0_m[k]);
                if (ROWS_PER_SG >= 2u) {
                    acc1_m[k] = fma(d1 * sa, dot_q8_4l_f4(qw1, a0, a1), acc1_m[k]);
                }
                if (ROWS_PER_SG >= 4u) {
                    acc2_m[k] = fma(d2 * sa, dot_q8_4l_f4(qw2, a0, a1), acc2_m[k]);
                    acc3_m[k] = fma(d3 * sa, dot_q8_4l_f4(qw3, a0, a1), acc3_m[k]);
                }
            }
        }
    }
#endif
}
#endif

kernel void main0(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device const uint*  ids    [[buffer(4)]],
    device const float* rwb    [[buffer(5)]],
    device float*       outv   [[buffer(6)]],
    device const uint*  tab    [[buffer(7)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    if (M > 1u && wg_id.y >= ids[0]) return;

    uint eid, cnt;
    uint sl[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (M == 1u) {
        sl[0] = wg_id.y;
        eid   = ids[sl[0]];
        cnt   = 1u;
    } else {
        uint ubase = 1u + wg_id.y * (2u + M);
        eid = ids[ubase + 0u];
        cnt = ids[ubase + 1u];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) {
            sl[k] = (k < cnt) ? ids[ubase + 2u + k] : 0u;
        }
    }

    if (EXP_C_BYTES != 0u) {
        if (eid == 0xFFFFFFFFu) return;
        uint slot_id  = (PINNED_PARAMS != 0u) ? (eid & 0xFFFFu) : eid;
        uint param_id = (PINNED_PARAMS != 0u) ? (eid >> 16u)    : eid;
        codes = reinterpret_cast<device const uint*>(
            reinterpret_cast<device const uchar*>(codes) + ulong(slot_id) * ulong(EXP_C_BYTES)
        );
        params = reinterpret_cast<device const uint*>(
            reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
        );
        eid = 0u;
    }

    uint rw_lo = pc.apply_rw & 0xFFu;
    uint act_ov = (pc.apply_rw >> 8u) & 0xFFFFu;
    // Experts per token (`slot / top_k` = token row of the gate/up activations); 0 means 8.
    uint top_k = pc.apply_rw >> 24u;
    top_k = (top_k == 0u) ? 8u : top_k;
    uint as0 = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[0] / top_k) : sl[0]);
    uint ao0 = as0 * pc.act_stride_u32;
    uint so0 = as0 * pc.sa_stride;

    // Fit all SLM strictly within ~10 KiB for Q4_K (FMT 3) so M4 executes 3 WGs/core at M=8;
    // keep 2048 words for IQ4_XS (FMT 2) at M>=4 so K=2048 uses 2 passes instead of 4.
#if SPEC_0 == 0u || SPEC_0 == 1u || SPEC_0 == 5u || SPEC_0 == 10u || SPEC_0 == 11u
    // Compact 9.0 KiB pure-int8 SLM (3 WGs/core on Apple M4) with un-tiled fast path + SPEC_4 in {0,1,2} (1/2/4 rows/sg)
    threadgroup int   sh_ai8[2048];
    threadgroup float sh_sa[256];

    constexpr uint ROWS_PER_SG = (SPEC_4 == 2u) ? 4u : ((SPEC_4 == 1u) ? 2u : 1u);
    uint row = (wg_id.x * (WG / 32u) + sg_id) * ROWS_PER_SG;
    bool row_valid = (row < pc.n_rows);
    uint tr0 = row_valid ? (eid * pc.n_rows + row) : 0u;
    uint tr1 = (row_valid && ((row + 1u) < pc.n_rows)) ? (eid * pc.n_rows + row + 1u) : tr0;
    uint tr2 = (row_valid && ((row + 2u) < pc.n_rows)) ? (eid * pc.n_rows + row + 2u) : tr0;
    uint tr3 = (row_valid && ((row + 3u) < pc.n_rows)) ? (eid * pc.n_rows + row + 3u) : tr0;
    #if SPEC_0 == 0u
    constexpr uint C_MUL = 4u, P_MUL = 6u;
    #elif SPEC_0 == 5u
    constexpr uint C_MUL = 8u, P_MUL = 1u;
    #else
    constexpr uint C_MUL = 4u, P_MUL = 1u;
    #endif
    uint cbase0 = tr0 * pc.n_blocks * C_MUL, pbase0 = tr0 * pc.n_blocks * P_MUL;
    uint cbase1 = tr1 * pc.n_blocks * C_MUL, pbase1 = tr1 * pc.n_blocks * P_MUL;
    uint cbase2 = tr2 * pc.n_blocks * C_MUL, pbase2 = tr2 * pc.n_blocks * P_MUL;
    uint cbase3 = tr3 * pc.n_blocks * C_MUL, pbase3 = tr3 * pc.n_blocks * P_MUL;

    bool single_tile = (cnt * pc.n_blocks <= 256u);

    if (cnt == 1u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (single_tile) {
            uint t_words = pc.n_blocks * 8u;
            for (uint i = tid; i < t_words; i += WG) { sh_ai8[i] = act[ao0 + i]; }
            for (uint i = tid; i < pc.n_blocks; i += WG) { sh_sa[i] = asc[so0 + i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                accum_m1_fast_tile<ROWS_PER_SG>(
                    pc.n_blocks, 0u, lane, codes, params, sh_ai8, sh_sa,
                    cbase0, cbase1, cbase2, cbase3, pbase0, pbase1, pbase2, pbase3,
                    acc0, acc1, acc2, acc3
                );
            }
        } else {
            uint tile_blks = 256u;
            for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
                uint t_len = min(tile_blks, pc.n_blocks - b_tile);
                uint t_words = t_len * 8u;
                uint aok = ao0 + b_tile * 8u;
                uint sok = so0 + b_tile;
                for (uint i = tid; i < t_words; i += WG) { sh_ai8[i] = act[aok + i]; }
                for (uint i = tid; i < t_len;   i += WG) { sh_sa[i]  = asc[sok + i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (row_valid) {
                    accum_m1_fast_tile<ROWS_PER_SG>(
                        t_len, b_tile, lane, codes, params, sh_ai8, sh_sa,
                        cbase0, cbase1, cbase2, cbase3, pbase0, pbase1, pbase2, pbase3,
                        acc0, acc1, acc2, acc3
                    );
                }
                if (b_tile + tile_blks < pc.n_blocks) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        if (!row_valid) { return; }
        float rw0 = (rw_lo != 0u) ? rwb[sl[0]] : 1.0f;
        float v0 = simd_sum(acc0);
        if (lane == 0u) { outv[sl[0] * pc.n_rows + row] = (rw_lo != 0u) ? (v0 * rw0) : v0; }
        if (ROWS_PER_SG >= 2u) {
            float v1 = simd_sum(acc1);
            if (lane == 0u && (row + 1u) < pc.n_rows) {
                outv[sl[0] * pc.n_rows + row + 1u] = (rw_lo != 0u) ? (v1 * rw0) : v1;
            }
        }
        if (ROWS_PER_SG >= 4u) {
            float v2 = simd_sum(acc2);
            float v3 = simd_sum(acc3);
            if (lane == 0u) {
                if ((row + 2u) < pc.n_rows) { outv[sl[0] * pc.n_rows + row + 2u] = (rw_lo != 0u) ? (v2 * rw0) : v2; }
                if ((row + 3u) < pc.n_rows) { outv[sl[0] * pc.n_rows + row + 3u] = (rw_lo != 0u) ? (v3 * rw0) : v3; }
            }
        }
        return;
    }

    float acc0_m[M], acc1_m[M], acc2_m[M], acc3_m[M];
    #pragma unroll
    for (uint k = 0u; k < M; ++k) {
        acc0_m[k] = 0.0f;
        acc1_m[k] = 0.0f;
        acc2_m[k] = 0.0f;
        acc3_m[k] = 0.0f;
    }

    if (single_tile) {
        uint t_words = pc.n_blocks * 8u;
        for (uint k = 0u; k < cnt; ++k) {
            uint ask_k = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] / top_k) : sl[k]);
            uint aok = ask_k * pc.act_stride_u32;
            uint sok = ask_k * pc.sa_stride;
            for (uint i = tid; i < t_words; i += WG) { sh_ai8[k * t_words + i] = act[aok + i]; }
            for (uint i = tid; i < pc.n_blocks; i += WG) { sh_sa[k * pc.n_blocks + i] = asc[sok + i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid) {
            accum_multi_fast_tile<ROWS_PER_SG, M>(
                pc.n_blocks, 0u, cnt, lane, codes, params, sh_ai8, sh_sa,
                cbase0, cbase1, cbase2, cbase3, pbase0, pbase1, pbase2, pbase3,
                acc0_m, acc1_m, acc2_m, acc3_m
            );
        }
    } else {
        uint tile_blks = max(16u, (256u / cnt) & ~15u);
        for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
            uint t_len = min(tile_blks, pc.n_blocks - b_tile);
            uint t_words = t_len * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                uint ask_k = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] / top_k) : sl[k]);
                uint aok = ask_k * pc.act_stride_u32 + b_tile * 8u;
                uint sok = ask_k * pc.sa_stride + b_tile;
                for (uint i = tid; i < t_words; i += WG) { sh_ai8[k * t_words + i] = act[aok + i]; }
                for (uint i = tid; i < t_len;   i += WG) { sh_sa[k * t_len + i]   = asc[sok + i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                accum_multi_fast_tile<ROWS_PER_SG, M>(
                    t_len, b_tile, cnt, lane, codes, params, sh_ai8, sh_sa,
                    cbase0, cbase1, cbase2, cbase3, pbase0, pbase1, pbase2, pbase3,
                    acc0_m, acc1_m, acc2_m, acc3_m
                );
            }
            if (b_tile + tile_blks < pc.n_blocks) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (!row_valid) { return; }
    for (uint k = 0u; k < cnt; ++k) {
        float rw_k = (rw_lo != 0u) ? rwb[sl[k]] : 1.0f;
        float v0 = simd_sum(acc0_m[k]);
        if (lane == 0u) { outv[sl[k] * pc.n_rows + row] = (rw_lo != 0u) ? (v0 * rw_k) : v0; }
        if (ROWS_PER_SG >= 2u) {
            float v1 = simd_sum(acc1_m[k]);
            if (lane == 0u && (row + 1u) < pc.n_rows) {
                outv[sl[k] * pc.n_rows + row + 1u] = (rw_lo != 0u) ? (v1 * rw_k) : v1;
            }
        }
        if (ROWS_PER_SG >= 4u) {
            float v2 = simd_sum(acc2_m[k]);
            float v3 = simd_sum(acc3_m[k]);
            if (lane == 0u) {
                if ((row + 2u) < pc.n_rows) { outv[sl[k] * pc.n_rows + row + 2u] = (rw_lo != 0u) ? (v2 * rw_k) : v2; }
                if ((row + 3u) < pc.n_rows) { outv[sl[k] * pc.n_rows + row + 3u] = (rw_lo != 0u) ? (v3 * rw_k) : v3; }
            }
        }
    }
    return;
#else

    constexpr uint K_WORDS_HALF = SPEC_2 != 0u ? SPEC_2 * 64u : (FMT == 3u || (FMT >= 7u && FMT <= 18u)) ? 1024u : (M >= 2u) ? 2048u : 1024u;
    constexpr uint K_WORDS_I8   = (SPEC_2 != 0u) ? 0u : (FMT == 3u) ? 1024u : 2048u;
    constexpr uint MAX_IQ_TILE_BLKS = (K_WORDS_HALF >> 6u);
    constexpr uint MAX_SA_LEN   = (SPEC_2 != 0u) ? (SPEC_2 * 8u) : (((K_WORDS_HALF > K_WORDS_I8 ? K_WORDS_HALF : K_WORDS_I8) >> 3u));
    constexpr uint SB_STRIDE    = 17u;
#if SPEC_0 == 1u || SPEC_0 == 2u
    threadgroup half2 pair_tab[256]; // 1,024 B (no unused codebook grids)
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[MAX_SA_LEN];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#elif SPEC_0 == 3u || SPEC_0 == 4u || SPEC_0 == 6u || SPEC_0 == 7u || SPEC_0 == 9u || SPEC_0 == 12u
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[MAX_SA_LEN];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#if SPEC_0 == 3u || SPEC_0 == 4u
    threadgroup float sh_sum[K_WORDS_HALF >> 3u];
#endif
#else
    // Trim unused SLM tables per format so all IQ1/IQ2/IQ3/IQ4 kernels stay <= 7.7 KiB SLM (4 WGs/core = 1,024 threads 100% occupancy!)
    threadgroup uint  sh_grid[(SPEC_0 == 8u || SPEC_0 == 15u || SPEC_0 == 16u) ? 512u : ((SPEC_0 == 13u) ? 256u : 1u)];
    threadgroup uchar sh_ksigns[(SPEC_0 == 13u || SPEC_0 == 15u) ? 128u : 4u];
    threadgroup uint2 sh_neg[1];
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[MAX_SA_LEN];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#endif

#if SPEC_0 == 1u || SPEC_0 == 2u
    pair_tab[tid] = half2(IQ4NL_H[tid & 15u], IQ4NL_H[tid >> 4u]);
#elif SPEC_0 == 8u
    sh_grid[tid]        = tab[3976u + tid];
    sh_grid[tid + 256u] = tab[3976u + 256u + tid];
#elif SPEC_0 == 13u
    sh_grid[tid] = tab[3720u + tid];
    if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
#elif SPEC_0 == 15u
    sh_grid[tid]        = tab[648u + tid];
    sh_grid[tid + 256u] = tab[648u + 256u + tid];
    if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
#elif SPEC_0 == 16u
    if (tid < 256u) reinterpret_cast<threadgroup uint2*>(sh_grid)[tid] = uint2(tab[136u + tid], tab[392u + tid]);
#endif

    uint k_u32 = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? (pc.n_blocks * 8u) : (pc.n_blocks * 64u);
    uint k_sc  = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? pc.n_blocks        : (pc.n_blocks * 8u);
    if (SPEC_2 != 0u) { k_u32 = SPEC_2 * 64u; k_sc = SPEC_2 * 8u; }
    bool use_sh       = (cnt == 1u) && (k_u32 <= K_WORDS_HALF);
    bool use_sh_multi = (cnt > 1u)  && (cnt * k_u32 <= K_WORDS_HALF);
    bool use_sh_i8    = (cnt > 1u)  && (!use_sh_multi) && (cnt * k_u32 <= K_WORDS_I8);

    if (use_sh) {
        for (uint i = tid; i < k_u32; i += WG) {
            uint sb    = i >> 3u;
            uint in_sb = (i & 7u) * 2u;
            char4 c4 = as_type<char4>(act[ao0 + i]);
            sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
            sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
#if SPEC_0 == 3u || SPEC_0 == 4u
            float s4 = float(int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w));
            s4 += simd_shuffle_xor(s4, 1u);
            s4 += simd_shuffle_xor(s4, 2u);
            s4 += simd_shuffle_xor(s4, 4u);
            if ((i & 7u) == 0u) sh_sum[sb] = s4;
#endif
        }
        for (uint i = tid; i < k_sc; i += 256u) sh_sa[i] = asc[so0 + i];
    } else if (use_sh_multi) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] / top_k) : sl[k]);
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) {
                uint sb    = k * k_sc + (i >> 3u);
                uint in_sb = (i & 7u) * 2u;
                char4 c4 = as_type<char4>(act[aok + i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
#if SPEC_0 == 3u || SPEC_0 == 4u
                float s4 = float(int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w));
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                s4 += simd_shuffle_xor(s4, 4u);
                if ((i & 7u) == 0u) sh_sum[sb] = s4;
#endif
            }
            for (uint i = tid; i < k_sc; i += 256u) sh_sa[k * k_sc + i] = asc[sok + i];
        }
    } else if (use_sh_i8) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] / top_k) : sl[k]);
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) sh_ai8[k * k_u32 + i] = act[aok + i];
            for (uint i = tid; i < k_sc;  i += 256u) sh_sa[k * k_sc + i]   = asc[sok + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr bool SUPPORTS_TWO_ROWS = (FMT == 1u || FMT == 2u || FMT == 3u || FMT == 4u || FMT == 6u || FMT == 7u || FMT == 8u || FMT == 9u || FMT == 13u || FMT == 14u || FMT == 15u || FMT == 16u || FMT == 17u || FMT == 18u);
    constexpr uint EFF_ROWS_PER_SG = (TWO_ROWS != 0u && SUPPORTS_TWO_ROWS) ? 2u : 1u;
    constexpr uint ROW_PASSES = (SUPPORTS_TWO_ROWS && TWO_ROWS == 3u) ? 4u : ((SUPPORTS_TWO_ROWS && TWO_ROWS == 2u) ? 2u : 1u);
    constexpr bool MAY_KTILE = (M >= 2u && (FMT == 2u || FMT == 3u || FMT == 4u || FMT == 6u || FMT == 7u || FMT == 8u || FMT == 9u || FMT == 13u || FMT == 15u || FMT == 16u || FMT == 17u || FMT == 18u));

    if (ROW_PASSES == 1u) {
        uint row0_chk = (wg_id.x * (WG / 32u) + sg_id) * EFF_ROWS_PER_SG;
        if (row0_chk >= pc.n_rows && !MAY_KTILE) return;
    }

    if (cnt == 1u && FMT >= 2u && FMT <= 6u && EFF_ROWS_PER_SG == 1u) {
        uint row = (wg_id.x * (WG / 32u) + sg_id) * EFF_ROWS_PER_SG;
        bool row_valid = (row < pc.n_rows);
        uint total_row = row_valid ? (eid * pc.n_rows + row) : 0u;
        float acc = 0.0f;
#if SPEC_0 == 2u
        uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
        uint cbase = total_row * pc.n_blocks * 32u;
        uint pbase = total_row * pc.n_blocks * 2u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint blk = blk_base + lb2;
            if (blk < pc.n_blocks) {
                uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
                float d  = float(as_type<half2>(pu.x).x);
                uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                float dl = d * float(int(ls) - 32);
                uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
                uint2 vhi = vui >> 4u;
                half4 wl0 = half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]);
                half4 wl1 = half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]);
                half4 wh0 = half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]);
                half4 wh1 = half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]);
                uint sb = blk * 8u + ib;
                if (use_sh) {
                    uint a2 = sb * SB_STRIDE + h * 4u;
                    float4 p = float4(wl0) * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                    p = fma(float4(wl1), float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  p);
                    p = fma(float4(wh0), float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  p);
                    p = fma(float4(wh1), float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), p);
                    acc = fma(dl * sh_sa[sb], (p.x + p.y) + (p.z + p.w), acc);
                } else {
                    uint a_off = ao0 + sb * 8u + h * 2u;
                    int2 alo = *reinterpret_cast<device const int2*>(act + a_off);
                    int2 ahi = *reinterpret_cast<device const int2*>(act + a_off + 4u);
                    float4 p = float4(wl0) * float4(as_type<char4>(alo.x));
                    p = fma(float4(wl1), float4(as_type<char4>(alo.y)), p);
                    p = fma(float4(wh0), float4(as_type<char4>(ahi.x)), p);
                    p = fma(float4(wh1), float4(as_type<char4>(ahi.y)), p);
                    acc = fma(dl * asc[so0 + sb], (p.x + p.y) + (p.z + p.w), acc);
                }
            }
        }
#elif SPEC_0 == 3u || SPEC_0 == 4u
        uint sub16 = lane & 15u, pair = sub16 >> 2u, qlane = sub16 & 3u, lb2 = lane >> 4u;
        constexpr uint CW = (FMT == 3u) ? 32u : 40u;
        uint cbase_u32 = total_row * pc.n_blocks * CW;
        uint pbase_u32 = total_row * pc.n_blocks * 4u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint b = blk_base + lb2;
            if (b < pc.n_blocks) {
                uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u);
                half2 d_dm = as_type<half2>(pv.x);
                float d = float(d_dm.x), dmin = float(d_dm.y);
                uint sc_lo, mn_lo, sc_hi, mn_hi;
                if (pair < 2u) {
                    uint sh16 = pair * 16u;
                    sc_lo = (pv.y >> sh16) & 63u;         sc_hi = (pv.y >> (sh16 + 8u)) & 63u;
                    mn_lo = (pv.z >> sh16) & 63u;         mn_hi = (pv.z >> (sh16 + 8u)) & 63u;
                } else {
                    uint sh16 = (pair - 2u) * 16u;
                    uint pw = pv.w >> sh16, py = pv.y >> sh16, pz = pv.z >> sh16;
                    sc_lo = (pw & 0xFu)         | (((py >> 6u)  & 3u) << 4u);
                    sc_hi = ((pw >> 8u) & 0xFu) | (((py >> 14u) & 3u) << 4u);
                    mn_lo = ((pw >> 4u) & 0xFu) | (((pz >> 6u)  & 3u) << 4u);
                    mn_hi = ((pw >> 12u)& 0xFu) | (((pz >> 14u) & 3u) << 4u);
                }
                float dl_lo = d * float(sc_lo), ml_lo = dmin * float(mn_lo);
                float dl_hi = d * float(sc_hi), ml_hi = dmin * float(mn_hi);
                uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
                uint c_u32 = cbase_u32 + b * CW;
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + ((FMT == 4u) ? 8u : 0u) + sub16 * 2u);
                uint2 w_lo = qw & 0x0F0F0F0Fu;
                uint2 w_hi = (qw >> 4u) & 0x0F0F0F0Fu;
                if (FMT == 4u) {
                    uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                    w_lo |= (((hw >> sb_lo) & 0x01010101u) << 4u);
                    w_hi |= (((hw >> sb_hi) & 0x01010101u) << 4u);
                }
                float4 wl0 = float4(as_type<uchar4>(w_lo.x)), wl1 = float4(as_type<uchar4>(w_lo.y));
                float4 wh0 = float4(as_type<uchar4>(w_hi.x)), wh1 = float4(as_type<uchar4>(w_hi.y));
                if (use_sh) {
                    uint sb_base = b * 8u;
                    uint a2_lo = (sb_base + sb_lo) * SB_STRIDE + qlane * 4u;
                    uint a2_hi = a2_lo + SB_STRIDE;
                    float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                    float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                    float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                    float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                    float4 pl = fma(wl1, al1, wl0 * al0);
                    float4 ph = fma(wh1, ah1, wh0 * ah0);
                    float mln = (qlane == 0u) ? ml_lo : 0.0f;
                    float mhn = (qlane == 0u) ? ml_hi : 0.0f;
                    acc = fma(sh_sa[sb_base + sb_lo], fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -mln * sh_sum[sb_base + sb_lo]), acc);
                    acc = fma(sh_sa[sb_base + sb_hi], fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -mhn * sh_sum[sb_base + sb_hi]), acc);
                } else {
                    uint ao_lo = b * 64u + sb_lo * 8u;
                    int2 alo = *reinterpret_cast<device const int2*>(act + ao0 + ao_lo + qlane * 2u);
                    int2 ahi = *reinterpret_cast<device const int2*>(act + ao0 + ao_lo + 8u + qlane * 2u);
                    char4 cl0 = as_type<char4>(alo.x), cl1 = as_type<char4>(alo.y);
                    char4 ch0 = as_type<char4>(ahi.x), ch1 = as_type<char4>(ahi.y);
                    float4 pl = fma(wl1, float4(cl1), wl0 * float4(cl0));
                    float4 ph = fma(wh1, float4(ch1), wh0 * float4(ch0));
                    short4 sl8 = short4(cl0) + short4(cl1), sh8 = short4(ch0) + short4(ch1);
                    acc = fma(asc[so0 + b * 8u + sb_lo], dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * float((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc);
                    acc = fma(asc[so0 + b * 8u + sb_hi], dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * float((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc);
                }
            }
        }
#elif SPEC_0 == 6u
        uint sub16 = lane & 15u, half128 = sub16 >> 3u, l8 = sub16 & 7u, h16 = l8 >> 2u, lb2 = lane >> 4u;
        uint cbase_u32 = total_row * pc.n_blocks * 48u;
        uint pbase     = total_row * pc.n_blocks * 18u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint b = blk_base + lb2;
            if (b < pc.n_blocks) {
                uint pb = pbase + b * 18u;
                float d25 = 0.25f * h16_p(params, pb + 16u);
                uint so = pb + half128 * 8u;
                float ds0 = d25 * pi8f(p8(params, so + 0u + h16)), ds1 = d25 * pi8f(p8(params, so + 2u + h16));
                float ds2 = d25 * pi8f(p8(params, so + 4u + h16)), ds3 = d25 * pi8f(p8(params, so + 6u + h16));
                uint c_u32 = cbase_u32 + b * 48u;
                uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 16u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
                float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                uint sb_base = half128 * 4u;
                if (use_sh) {
                    uint sc_idx = b * 8u + sb_base;
                    uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                    float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                    float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                    float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                    float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                    acc = fma(sh_sa[sc_idx + 0u] * ds0, dot(w0, a0), acc);
                    acc = fma(sh_sa[sc_idx + 1u] * ds1, dot(w1, a1), acc);
                    acc = fma(sh_sa[sc_idx + 2u] * ds2, dot(w2, a2), acc);
                    acc = fma(sh_sa[sc_idx + 3u] * ds3, dot(w3, a3), acc);
                } else {
                    uint ao_base = b * 64u + sb_base * 8u + l8;
                    float4 a0 = float4(as_type<char4>(act[ao0 + ao_base + 0u])),  a1 = float4(as_type<char4>(act[ao0 + ao_base + 8u]));
                    float4 a2 = float4(as_type<char4>(act[ao0 + ao_base + 16u])), a3 = float4(as_type<char4>(act[ao0 + ao_base + 24u]));
                    uint sc_idx = so0 + b * 8u + sb_base;
                    acc = fma(asc[sc_idx + 0u] * ds0, dot(w0, a0), acc);
                    acc = fma(asc[sc_idx + 1u] * ds1, dot(w1, a1), acc);
                    acc = fma(asc[sc_idx + 2u] * ds2, dot(w2, a2), acc);
                    acc = fma(asc[sc_idx + 3u] * ds3, dot(w3, a3), acc);
                }
            }
        }
#endif
        if (!row_valid) return;
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (rw_lo != 0u) acc *= rwb[sl[0]];
            outv[sl[0] * pc.n_rows + row] = acc;
        }
        return;
    }

    uint ao[M], so[M];
    #pragma unroll
    for (uint k = 0u; k < M; ++k) {
        uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] / top_k) : sl[k]);
        ao[k] = ask * pc.act_stride_u32;
        so[k] = ask * pc.sa_stride;
    }
    bool in_sh = use_sh || use_sh_multi;

    for (uint r_pass = 0u; r_pass < ROW_PASSES; ++r_pass) {
    uint row = ((wg_id.x * (WG / 32u) + sg_id) * ROW_PASSES + r_pass) * EFF_ROWS_PER_SG;
    bool row_valid = (row < pc.n_rows);
    bool has1 = (EFF_ROWS_PER_SG == 2u) && row_valid && ((row + 1u) < pc.n_rows);
    uint total_row  = row_valid ? (eid * pc.n_rows + row) : 0u;
    uint total_row1 = has1 ? (total_row + 1u) : total_row;
    if (!row_valid && !MAY_KTILE) continue;

    float acc_m[M];
    float acc1_m[M];
    #pragma unroll
    for (uint k = 0u; k < M; ++k) {
        acc_m[k]  = 0.0f;
        acc1_m[k] = 0.0f;
    }

#if SPEC_0 == 2u
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase  = total_row  * pc.n_blocks * 32u, pbase  = total_row  * pc.n_blocks * 2u;
    uint cbase1 = total_row1 * pc.n_blocks * 32u, pbase1 = total_row1 * pc.n_blocks * 2u;
    if (M >= 2u && !in_sh && cnt > 1u && SPEC_2 == 0u) {
        constexpr uint MAX_SH_BLKS = (K_WORDS_HALF >> 6u);
        uint tile_blks = max((MAX_SH_BLKS / cnt) & ~1u, 2u);
        for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
            uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
            uint t_words = t_blks * 64u, t_sc = t_blks * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u;
                uint sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l  = k * t_sc + (i >> 3u);
                    uint in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                    uint tb = lb_off + lb2;
                    if (tb < t_blks) {
                        uint blk = b_tile + tb;
                        uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
                        float d  = float(as_type<half2>(pu.x).x);
                        uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                        float dl = d * float(int(ls) - 32);
                        uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
                        uint2 vhi = vui >> 4u;
                        float4 wl0 = float4(half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]));
                        float4 wl1 = float4(half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]));
                        float4 wh0 = float4(half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]));
                        float4 wh1 = float4(half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]));
                        float dl1 = 0.0f;
                        float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f);
                        if (EFF_ROWS_PER_SG == 2u && has1) {
                            uint2 pu1 = *reinterpret_cast<device const uint2*>(params + pbase1 + blk * 2u);
                            uint ls1  = ((pu1.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu1.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                            dl1 = float(as_type<half2>(pu1.x).x) * float(int(ls1) - 32);
                            uint2 vui1 = *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 32u + ib * 4u + h * 2u);
                            uint2 vhi1 = vui1 >> 4u;
                            wl10 = float4(half4(pair_tab[(vui1.x & 15u) | (((vui1.x >> 8u) & 15u) << 4u)], pair_tab[((vui1.x >> 16u) & 15u) | (((vui1.x >> 24u) & 15u) << 4u)]));
                            wl11 = float4(half4(pair_tab[(vui1.y & 15u) | (((vui1.y >> 8u) & 15u) << 4u)], pair_tab[((vui1.y >> 16u) & 15u) | (((vui1.y >> 24u) & 15u) << 4u)]));
                            wh10 = float4(half4(pair_tab[(vhi1.x & 15u) | (((vhi1.x >> 8u) & 15u) << 4u)], pair_tab[((vhi1.x >> 16u) & 15u) | (((vhi1.x >> 24u) & 15u) << 4u)]));
                            wh11 = float4(half4(pair_tab[(vhi1.y & 15u) | (((vhi1.y >> 8u) & 15u) << 4u)], pair_tab[((vhi1.y >> 16u) & 15u) | (((vhi1.y >> 24u) & 15u) << 4u)]));
                        }
                        uint sb_loc = tb * 8u + ib;
                        for (uint k = 0u; k < cnt; ++k) {
                            uint a2 = (k * t_sc + sb_loc) * SB_STRIDE + h * 4u;
                            float4 a0  = float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                            float4 a1  = float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u]));
                            float4 a2v = float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u]));
                            float4 a3v = float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u]));
                            float sa_k = sh_sa[k * t_sc + sb_loc];
                            float4 p = fma(wh1, a3v, fma(wh0, a2v, fma(wl1, a1, wl0 * a0)));
                            acc_m[k] = fma(dl * sa_k, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                            if (EFF_ROWS_PER_SG == 2u && has1) {
                                float4 p1 = fma(wh11, a3v, fma(wh10, a2v, fma(wl11, a1, wl10 * a0)));
                                acc1_m[k] = fma(dl1 * sa_k, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                            }
                        }
                    }
                }
            }
            if (b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (row_valid) for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
        uint blk = blk_base + lb2;
        if (blk < pc.n_blocks) {
            uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
            float d  = float(as_type<half2>(pu.x).x);
            uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
            float dl = d * float(int(ls) - 32);
            uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
            uint2 vhi = vui >> 4u;
            float4 wl0 = float4(half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]));
            float4 wl1 = float4(half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]));
            float4 wh0 = float4(half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]));
            float4 wh1 = float4(half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]));
            float dl1 = 0.0f;
            float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f);
            if (EFF_ROWS_PER_SG == 2u && has1) {
                uint2 pu1 = *reinterpret_cast<device const uint2*>(params + pbase1 + blk * 2u);
                uint ls1  = ((pu1.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu1.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                dl1 = float(as_type<half2>(pu1.x).x) * float(int(ls1) - 32);
                uint2 vui1 = *reinterpret_cast<device const uint2*>(codes + cbase1 + blk * 32u + ib * 4u + h * 2u);
                uint2 vhi1 = vui1 >> 4u;
                wl10 = float4(half4(pair_tab[(vui1.x & 15u) | (((vui1.x >> 8u) & 15u) << 4u)], pair_tab[((vui1.x >> 16u) & 15u) | (((vui1.x >> 24u) & 15u) << 4u)]));
                wl11 = float4(half4(pair_tab[(vui1.y & 15u) | (((vui1.y >> 8u) & 15u) << 4u)], pair_tab[((vui1.y >> 16u) & 15u) | (((vui1.y >> 24u) & 15u) << 4u)]));
                wh10 = float4(half4(pair_tab[(vhi1.x & 15u) | (((vhi1.x >> 8u) & 15u) << 4u)], pair_tab[((vhi1.x >> 16u) & 15u) | (((vhi1.x >> 24u) & 15u) << 4u)]));
                wh11 = float4(half4(pair_tab[(vhi1.y & 15u) | (((vhi1.y >> 8u) & 15u) << 4u)], pair_tab[((vhi1.y >> 16u) & 15u) | (((vhi1.y >> 24u) & 15u) << 4u)]));
            }
            uint sb = blk * 8u + ib;
            if (in_sh) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint a2 = (k * k_sc + sb) * SB_STRIDE + h * 4u;
                    float4 a0  = float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                    float4 a1  = float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u]));
                    float4 a2v = float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u]));
                    float4 a3v = float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u]));
                    float sa_k = sh_sa[k * k_sc + sb];
                    float4 p = fma(wh1, a3v, fma(wh0, a2v, fma(wl1, a1, wl0 * a0)));
                    acc_m[k] = fma(dl * sa_k, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        float4 p1 = fma(wh11, a3v, fma(wh10, a2v, fma(wl11, a1, wl10 * a0)));
                        acc1_m[k] = fma(dl1 * sa_k, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                    }
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    uint a_off = sb * 8u + h * 2u;
                    int2 alo = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + a_off)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + a_off);
                    int2 ahi = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + a_off + 4u)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + a_off + 4u);
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + sb] : asc[so[k] + sb];
                    float4 a0  = float4(as_type<char4>(alo.x)), a1  = float4(as_type<char4>(alo.y));
                    float4 a2v = float4(as_type<char4>(ahi.x)), a3v = float4(as_type<char4>(ahi.y));
                    float4 p = fma(wh1, a3v, fma(wh0, a2v, fma(wl1, a1, wl0 * a0)));
                    acc_m[k] = fma(dl * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        float4 p1 = fma(wh11, a3v, fma(wh10, a2v, fma(wl11, a1, wl10 * a0)));
                        acc1_m[k] = fma(dl1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                    }
                }
            }
        }
    }
#elif SPEC_0 == 3u || SPEC_0 == 4u
    uint sub16 = lane & 15u, pair = sub16 >> 2u, qlane = sub16 & 3u, lb2 = lane >> 4u;
    constexpr uint CW = (FMT == 3u) ? 32u : 40u;
    constexpr uint MAX_SH_BLKS = (K_WORDS_HALF >> 6u);
    uint cbase_u32  = total_row  * pc.n_blocks * CW, pbase_u32  = total_row  * pc.n_blocks * 4u;
    uint cbase1_u32 = total_row1 * pc.n_blocks * CW, pbase1_u32 = total_row1 * pc.n_blocks * 4u;
    bool ktile = (M >= 4u) && (!in_sh) && (cnt > 1u) && (SPEC_2 == 0u);
    uint tile_blks = ktile ? max((MAX_SH_BLKS / cnt) & ~1u, 2u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                    float s4 = float(int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w));
                    s4 += simd_shuffle_xor(s4, 1u);
                    s4 += simd_shuffle_xor(s4, 2u);
                    s4 += simd_shuffle_xor(s4, 4u);
                    if ((i & 7u) == 0u) sh_sum[sb_l] = s4;
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint b = b_tile + tb;
                    uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u);
                    half2 d_dm = as_type<half2>(pv.x);
                    uint scales_u = pair < 2u ? pv.y : (pv.w & 0x0f0f0f0fu) | ((pv.y >> 2u) & 0x30303030u);
                    uint mins_u   = pair < 2u ? pv.z : ((pv.w >> 4u) & 0x0f0f0f0fu) | ((pv.z >> 2u) & 0x30303030u);
                    uint shift16  = (pair & 1u) * 16u;
                    float dl_lo = float(d_dm.x) * float((scales_u >> shift16) & 63u);
                    float dl_hi = float(d_dm.x) * float((scales_u >> (shift16 + 8u)) & 63u);
                    float ml_lo = float(d_dm.y) * float((mins_u   >> shift16) & 63u);
                    float ml_hi = float(d_dm.y) * float((mins_u   >> (shift16 + 8u)) & 63u);
                    uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
                    uint c_u32 = cbase_u32 + b * CW;
                    uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + ((FMT == 4u) ? 8u : 0u) + sub16 * 2u);
                    uint2 w_lo = qw & 0x0F0F0F0Fu, w_hi = (qw >> 4u) & 0x0F0F0F0Fu;
                    if (FMT == 4u) {
                        uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                        w_lo |= (((hw >> sb_lo) & 0x01010101u) << 4u);
                        w_hi |= (((hw >> sb_hi) & 0x01010101u) << 4u);
                    }
                    float4 wl0 = float4(as_type<uchar4>(w_lo.x)), wl1 = float4(as_type<uchar4>(w_lo.y));
                    float4 wh0 = float4(as_type<uchar4>(w_hi.x)), wh1 = float4(as_type<uchar4>(w_hi.y));

                    float dl1_lo = 0.0f, dl1_hi = 0.0f, ml1_lo = 0.0f, ml1_hi = 0.0f;
                    float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        uint4 pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u);
                        half2 d_dm1 = as_type<half2>(pv1.x);
                        uint sc1_u = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u);
                        uint mn1_u = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u);
                        dl1_lo = float(d_dm1.x) * float((sc1_u >> shift16) & 63u);
                        dl1_hi = float(d_dm1.x) * float((sc1_u >> (shift16 + 8u)) & 63u);
                        ml1_lo = float(d_dm1.y) * float((mn1_u >> shift16) & 63u);
                        ml1_hi = float(d_dm1.y) * float((mn1_u >> (shift16 + 8u)) & 63u);
                        uint c1_u32 = cbase1_u32 + b * CW;
                        uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + ((FMT == 4u) ? 8u : 0u) + sub16 * 2u);
                        uint2 w1_lo = qw1 & 0x0F0F0F0Fu, w1_hi = (qw1 >> 4u) & 0x0F0F0F0Fu;
                        if (FMT == 4u) {
                            uint2 hw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + qlane * 2u);
                            w1_lo |= (((hw1 >> sb_lo) & 0x01010101u) << 4u);
                            w1_hi |= (((hw1 >> sb_hi) & 0x01010101u) << 4u);
                        }
                        wl10 = float4(as_type<uchar4>(w1_lo.x)); wl11 = float4(as_type<uchar4>(w1_lo.y));
                        wh10 = float4(as_type<uchar4>(w1_hi.x)); wh11 = float4(as_type<uchar4>(w1_hi.y));
                    }

                    if (in_sh || ktile) {
                        uint eff_sc = ktile ? t_sc : k_sc;
                        uint eff_b8 = (ktile ? tb : b) * 8u;
                        float mln  = (qlane == 0u) ? ml_lo  : 0.0f;
                        float mhn  = (qlane == 0u) ? ml_hi  : 0.0f;
                        float mln1 = (qlane == 0u) ? ml1_lo : 0.0f;
                        float mhn1 = (qlane == 0u) ? ml1_hi : 0.0f;
                        for (uint k = 0u; k < cnt; ++k) {
                            uint sb_m  = k * eff_sc + eff_b8;
                            uint a2_lo = (sb_m + sb_lo) * SB_STRIDE + qlane * 4u;
                            uint a2_hi = a2_lo + SB_STRIDE;
                            float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                            float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                            float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                            float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                            float sa_l = sh_sa[sb_m + sb_lo], sa_h = sh_sa[sb_m + sb_hi];
                            float sm_l = sh_sum[sb_m + sb_lo], sm_h = sh_sum[sb_m + sb_hi];
                            float4 pl = fma(wl1, al1, wl0 * al0);
                            float4 ph = fma(wh1, ah1, wh0 * ah0);
                            acc_m[k] = fma(sa_l, fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -mln * sm_l), acc_m[k]);
                            acc_m[k] = fma(sa_h, fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -mhn * sm_h), acc_m[k]);
                            if (EFF_ROWS_PER_SG == 2u && has1) {
                                float4 pl1 = fma(wl11, al1, wl10 * al0);
                                float4 ph1 = fma(wh11, ah1, wh10 * ah0);
                                acc1_m[k] = fma(sa_l, fma(dl1_lo, (pl1.x + pl1.y) + (pl1.z + pl1.w), -mln1 * sm_l), acc1_m[k]);
                                acc1_m[k] = fma(sa_h, fma(dl1_hi, (ph1.x + ph1.y) + (ph1.z + ph1.w), -mhn1 * sm_h), acc1_m[k]);
                            }
                        }
                    } else {
                        uint ao_lo = b * 64u + sb_lo * 8u;
                        for (uint k = 0u; k < cnt; ++k) {
                            int2 alo = use_sh_i8
                                ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + ao_lo + qlane * 2u)
                                : *reinterpret_cast<device const int2*>(act + ao[k] + ao_lo + qlane * 2u);
                            int2 ahi = use_sh_i8
                                ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + ao_lo + 8u + qlane * 2u)
                                : *reinterpret_cast<device const int2*>(act + ao[k] + ao_lo + 8u + qlane * 2u);
                            float sa_lo = use_sh_i8 ? sh_sa[k * k_sc + b * 8u + sb_lo] : asc[so[k] + b * 8u + sb_lo];
                            float sa_hi = use_sh_i8 ? sh_sa[k * k_sc + b * 8u + sb_hi] : asc[so[k] + b * 8u + sb_hi];
                            char4 cl0 = as_type<char4>(alo.x), cl1 = as_type<char4>(alo.y);
                            char4 ch0 = as_type<char4>(ahi.x), ch1 = as_type<char4>(ahi.y);
                            float4 pl = fma(wl1, float4(cl1), wl0 * float4(cl0));
                            float4 ph = fma(wh1, float4(ch1), wh0 * float4(ch0));
                            short4 sl8 = short4(cl0) + short4(cl1), sh8 = short4(ch0) + short4(ch1);
                            float sum_l = float((sl8.x + sl8.y) + (sl8.z + sl8.w));
                            float sum_h = float((sh8.x + sh8.y) + (sh8.z + sh8.w));
                            acc_m[k] = fma(sa_lo, dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * sum_l, acc_m[k]);
                            acc_m[k] = fma(sa_hi, dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * sum_h, acc_m[k]);
                            if (EFF_ROWS_PER_SG == 2u && has1) {
                                float4 pl1 = fma(wl11, float4(cl1), wl10 * float4(cl0));
                                float4 ph1 = fma(wh11, float4(ch1), wh10 * float4(ch0));
                                acc1_m[k] = fma(sa_lo, dl1_lo * ((pl1.x + pl1.y) + (pl1.z + pl1.w)) - ml1_lo * sum_l, acc1_m[k]);
                                acc1_m[k] = fma(sa_hi, dl1_hi * ((ph1.x + ph1.y) + (ph1.z + ph1.w)) - ml1_hi * sum_h, acc1_m[k]);
                            }
                        }
                    }
                }
            }
        }
        if (ktile && (b_tile + tile_blks < pc.n_blocks)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 1u
    // FMT == 1u: IQ4_NL (32 elems = 16B codes + 2B f16 d/block; 8 lanes/block -> 2 blocks/iter = 100% SIMD at K=512 + TWO_ROWS!)
    uint sub4 = lane & 3u, lb8 = lane >> 2u;
    uint cbase  = total_row  * pc.n_blocks * 4u, pbase  = total_row  * pc.n_blocks * 2u;
    uint cbase1 = total_row1 * pc.n_blocks * 4u, pbase1 = total_row1 * pc.n_blocks * 2u;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb8;
        if (blk < pc.n_blocks) {
            float d = h16_p(params, pbase + blk * 2u);
            uint vui = codes[cbase + blk * 4u + sub4], vhi = vui >> 4u;
            float4 wl = float4(half4(pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)], pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)]));
            float4 wh = float4(half4(pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)], pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)]));
            float d1 = 0.0f;
            float4 wl1 = float4(0.0f), wh1 = float4(0.0f);
            if (EFF_ROWS_PER_SG == 2u && has1) {
                d1 = h16_p(params, pbase1 + blk * 2u);
                uint vui1 = codes[cbase1 + blk * 4u + sub4], vhi1 = vui1 >> 4u;
                wl1 = float4(half4(pair_tab[(vui1 & 15u) | (((vui1 >> 8u) & 15u) << 4u)], pair_tab[((vui1 >> 16u) & 15u) | (((vui1 >> 24u) & 15u) << 4u)]));
                wh1 = float4(half4(pair_tab[(vhi1 & 15u) | (((vhi1 >> 8u) & 15u) << 4u)], pair_tab[((vhi1 >> 16u) & 15u) | (((vhi1 >> 24u) & 15u) << 4u)]));
            }
            if (use_sh) {
                uint a2 = blk * SB_STRIDE + sub4 * 2u;
                float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                float4 p0 = fma(wh, ah, wl * al);
                float sa = sh_sa[blk];
                acc_m[0] = fma(d * sa, (p0.x + p0.y) + (p0.z + p0.w), acc_m[0]);
                if (EFF_ROWS_PER_SG == 2u && has1) {
                    float4 p1 = fma(wh1, ah, wl1 * al);
                    acc1_m[0] = fma(d1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[0]);
                }
            } else if (use_sh_multi) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_k = k * k_sc + blk;
                    uint a2 = sb_k * SB_STRIDE + sub4 * 2u;
                    float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                    float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                    float4 p0 = fma(wh, ah, wl * al);
                    float sa = sh_sa[sb_k];
                    acc_m[k] = fma(d * sa, (p0.x + p0.y) + (p0.z + p0.w), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        float4 p1 = fma(wh1, ah, wl1 * al);
                        acc1_m[k] = fma(d1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                    }
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    int a0 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + sub4]      : act[ao[k] + blk * 8u + sub4];
                    int a1 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + 4u + sub4] : act[ao[k] + blk * 8u + 4u + sub4];
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + blk] : asc[so[k] + blk];
                    float4 al = float4(as_type<char4>(a0)), ah = float4(as_type<char4>(a1));
                    float4 p0 = fma(wh, ah, wl * al);
                    acc_m[k] = fma(d * sa, (p0.x + p0.y) + (p0.z + p0.w), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        float4 p1 = fma(wh1, ah, wl1 * al);
                        acc1_m[k] = fma(d1 * sa, (p1.x + p1.y) + (p1.z + p1.w), acc1_m[k]);
                    }
                }
            }
        }
    }
#elif SPEC_0 == 6u
    uint sub16 = lane & 15u, half128 = sub16 >> 3u, l8 = sub16 & 7u, h16 = l8 >> 2u, lb2 = lane >> 4u;
    constexpr uint MAX_SH_BLKS = (K_WORDS_HALF >> 6u);
    uint cbase_u32  = total_row  * pc.n_blocks * 48u, pbase  = total_row  * pc.n_blocks * 18u;
    uint cbase1_u32 = total_row1 * pc.n_blocks * 48u, pbase1 = total_row1 * pc.n_blocks * 18u;
    bool ktile = (M >= 4u) && (!in_sh) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint tile_blks = ktile ? max((MAX_SH_BLKS / cnt) & ~1u, 2u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint b = b_tile + tb;
            uint pb = pbase + b * 18u, sop = pb + half128 * 8u;
            float d25 = 0.25f * h16_p(params, pb + 16u);
            float ds0 = d25 * pi8f(p8(params, sop + 0u + h16)), ds1 = d25 * pi8f(p8(params, sop + 2u + h16));
            float ds2 = d25 * pi8f(p8(params, sop + 4u + h16)), ds3 = d25 * pi8f(p8(params, sop + 6u + h16));
            uint c_u32 = cbase_u32 + b * 48u;
            uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 16u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
            float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            float ds10 = 0.0f, ds11 = 0.0f, ds12 = 0.0f, ds13 = 0.0f;
            float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
            if (EFF_ROWS_PER_SG == 2u && has1) {
                uint pb1 = pbase1 + b * 18u, sop1 = pb1 + half128 * 8u;
                float d25_1 = 0.25f * h16_p(params, pb1 + 16u);
                ds10 = d25_1 * pi8f(p8(params, sop1 + 0u + h16)); ds11 = d25_1 * pi8f(p8(params, sop1 + 2u + h16));
                ds12 = d25_1 * pi8f(p8(params, sop1 + 4u + h16)); ds13 = d25_1 * pi8f(p8(params, sop1 + 6u + h16));
                uint c1_u32 = cbase1_u32 + b * 48u;
                uint ql10 = codes[c1_u32 + half128 * 16u + l8], ql11 = codes[c1_u32 + half128 * 16u + 8u + l8], qhw1 = codes[c1_u32 + 32u + half128 * 8u + l8];
                w10 = float4(as_type<char4>((((ql10 & 0x0F0F0F0Fu) << 2u) | ((qhw1 & 0x03030303u) << 6u)) ^ 0x80808080u));
                w11 = float4(as_type<char4>((((ql11 & 0x0F0F0F0Fu) << 2u) | (((qhw1 >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                w12 = float4(as_type<char4>((((ql10 >> 2u) & 0x3C3C3C3Cu) | (((qhw1 >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                w13 = float4(as_type<char4>((((ql11 >> 2u) & 0x3C3C3C3Cu) | (((qhw1 >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            }
            uint sb_base = half128 * 4u, ao_base = b * 64u + sb_base * 8u + l8;
            uint eff_sc = ktile ? t_sc : k_sc;
            uint eff_b8 = (ktile ? tb : b) * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                if (use_sh || (M >= 4u && (use_sh_multi || ktile))) {
                    uint sc_idx = k * eff_sc + eff_b8 + sb_base;
                    uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                    float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                    float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                    float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                    float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                    float s0 = sh_sa[sc_idx + 0u], s1 = sh_sa[sc_idx + 1u], s2 = sh_sa[sc_idx + 2u], s3 = sh_sa[sc_idx + 3u];
                    acc_m[k] = fma(s0 * ds0, dot(w0, a0), acc_m[k]);
                    acc_m[k] = fma(s1 * ds1, dot(w1, a1), acc_m[k]);
                    acc_m[k] = fma(s2 * ds2, dot(w2, a2), acc_m[k]);
                    acc_m[k] = fma(s3 * ds3, dot(w3, a3), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        acc1_m[k] = fma(s0 * ds10, dot(w10, a0), acc1_m[k]);
                        acc1_m[k] = fma(s1 * ds11, dot(w11, a1), acc1_m[k]);
                        acc1_m[k] = fma(s2 * ds12, dot(w12, a2), acc1_m[k]);
                        acc1_m[k] = fma(s3 * ds13, dot(w13, a3), acc1_m[k]);
                    }
                } else {
                    float4 a0 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 0u]  : act[ao[k] + ao_base + 0u]));
                    float4 a1 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 8u]  : act[ao[k] + ao_base + 8u]));
                    float4 a2 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 16u] : act[ao[k] + ao_base + 16u]));
                    float4 a3 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 24u] : act[ao[k] + ao_base + 24u]));
                    uint sc_idx = b * 8u + sb_base;
                    float s0 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 0u] : asc[so[k] + sc_idx + 0u];
                    float s1 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 1u] : asc[so[k] + sc_idx + 1u];
                    float s2 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 2u] : asc[so[k] + sc_idx + 2u];
                    float s3 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 3u] : asc[so[k] + sc_idx + 3u];
                    acc_m[k] = fma(s0 * ds0, dot(w0, a0), acc_m[k]);
                    acc_m[k] = fma(s1 * ds1, dot(w1, a1), acc_m[k]);
                    acc_m[k] = fma(s2 * ds2, dot(w2, a2), acc_m[k]);
                    acc_m[k] = fma(s3 * ds3, dot(w3, a3), acc_m[k]);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        acc1_m[k] = fma(s0 * ds10, dot(w10, a0), acc1_m[k]);
                        acc1_m[k] = fma(s1 * ds11, dot(w11, a1), acc1_m[k]);
                        acc1_m[k] = fma(s2 * ds12, dot(w12, a2), acc1_m[k]);
                        acc1_m[k] = fma(s3 * ds13, dot(w13, a3), acc1_m[k]);
                    }
                }
            }
                }
            }
        }
        if (ktile && (b_tile + tile_blks < pc.n_blocks)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 7u
    // FMT == 7u: Q2_K (64B codes + 20B params/block; 16 lanes/block -> 100% SIMD at K=512 + K-tiled sh_af SRAM + TWO_ROWS!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint sh = (ib & 3u) * 2u, half_off = (ib >> 2u) * 32u;
    uint cbase  = total_row  * pc.n_blocks * 64u, pbase  = total_row  * pc.n_blocks * 20u;
    uint cbase1 = total_row1 * pc.n_blocks * 64u, pbase1 = total_row1 * pc.n_blocks * 20u;
    bool ktile = (M >= 2u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint qo = ((cbase + blk * 64u + half_off) >> 2u) + h * 4u, pb = pbase + blk * 20u;
                    float d = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
                    uint sc = p8(params, pb + sub16);
                    float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4u);
                    uint4 cw = *reinterpret_cast<device const uint4*>(codes + qo);
                    float4 w0 = fma(float4(as_type<uchar4>((cw.x >> sh) & 0x03030303u)), float4(dl), float4(-ml));
                    float4 w1 = fma(float4(as_type<uchar4>((cw.y >> sh) & 0x03030303u)), float4(dl), float4(-ml));
                    float4 w2 = fma(float4(as_type<uchar4>((cw.z >> sh) & 0x03030303u)), float4(dl), float4(-ml));
                    float4 w3 = fma(float4(as_type<uchar4>((cw.w >> sh) & 0x03030303u)), float4(dl), float4(-ml));
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        uint qo1 = ((cbase1 + blk * 64u + half_off) >> 2u) + h * 4u, pb1 = pbase1 + blk * 20u;
                        float d1 = h16_p(params, pb1 + 16u), dmin1 = h16_p(params, pb1 + 18u);
                        uint sc1 = p8(params, pb1 + sub16);
                        float dl1 = d1 * float(sc1 & 15u), ml1 = dmin1 * float(sc1 >> 4u);
                        uint4 cw1 = *reinterpret_cast<device const uint4*>(codes + qo1);
                        w10 = fma(float4(as_type<uchar4>((cw1.x >> sh) & 0x03030303u)), float4(dl1), float4(-ml1));
                        w11 = fma(float4(as_type<uchar4>((cw1.y >> sh) & 0x03030303u)), float4(dl1), float4(-ml1));
                        w12 = fma(float4(as_type<uchar4>((cw1.z >> sh) & 0x03030303u)), float4(dl1), float4(-ml1));
                        w13 = fma(float4(as_type<uchar4>((cw1.w >> sh) & 0x03030303u)), float4(dl1), float4(-ml1));
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, 1.0f,
                        w10, w11, w12, w13, 1.0f, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 8u
    // FMT == 8u: IQ3_S (64B codes + 46B params/block; 16 lanes/block -> 100% SIMD at K=512; sh_grid[512] + K-tiled sh_af SRAM + TWO_ROWS!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase  = total_row  * pc.n_blocks * 64u, pbase  = total_row  * pc.n_blocks * 46u;
    uint cbase1 = total_row1 * pc.n_blocks * 64u, pbase1 = total_row1 * pc.n_blocks * 46u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 2u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    device const uchar* pb8 = params8 + pbase + blk * 46u;
                    float d = float(*reinterpret_cast<device const half*>(pb8));
                    uint sc_b = uint(pb8[42u + (ib >> 1u)]);
                    float db = d * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u)));
                    uint qhb = uint(pb8[2u + ib]);
                    uint cw = codes[(cbase + blk * 64u + ib * 8u + h * 4u) >> 2u];
                    uint i0 = (cw & 0xFFu)          | ((qhb << (8u - 4u * h)) & 0x100u);
                    uint i1 = ((cw >> 8u) & 0xFFu)  | ((qhb << (7u - 4u * h)) & 0x100u);
                    uint i2 = ((cw >> 16u) & 0xFFu) | ((qhb << (6u - 4u * h)) & 0x100u);
                    uint i3 = (cw >> 24u)           | ((qhb << (5u - 4u * h)) & 0x100u);
                    ushort s16 = *reinterpret_cast<device const ushort*>(pb8 + 10u + ib * 4u + h * 2u);
                    uint sgn0 = uint(s16 & 0xFFu), sgn1 = uint(s16 >> 8u);
                    float4 w0 = unpack_iq_u8x4(sh_grid[i0], sgn0 & 0xFu);
                    float4 w1 = unpack_iq_u8x4(sh_grid[i1], sgn0 >> 4u);
                    float4 w2 = unpack_iq_u8x4(sh_grid[i2], sgn1 & 0xFu);
                    float4 w3 = unpack_iq_u8x4(sh_grid[i3], sgn1 >> 4u);
                    float db1 = 0.0f;
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        device const uchar* pb1 = params8 + pbase1 + blk * 46u;
                        float d1 = float(*reinterpret_cast<device const half*>(pb1));
                        uint sc_b1 = uint(pb1[42u + (ib >> 1u)]);
                        db1 = d1 * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b1 & 0xFu) : (sc_b1 >> 4u)));
                        uint qhb1 = uint(pb1[2u + ib]);
                        uint cw1 = codes[(cbase1 + blk * 64u + ib * 8u + h * 4u) >> 2u];
                        uint j0 = (cw1 & 0xFFu)          | ((qhb1 << (8u - 4u * h)) & 0x100u);
                        uint j1 = ((cw1 >> 8u) & 0xFFu)  | ((qhb1 << (7u - 4u * h)) & 0x100u);
                        uint j2 = ((cw1 >> 16u) & 0xFFu) | ((qhb1 << (6u - 4u * h)) & 0x100u);
                        uint j3 = (cw1 >> 24u)           | ((qhb1 << (5u - 4u * h)) & 0x100u);
                        ushort s16_1 = *reinterpret_cast<device const ushort*>(pb1 + 10u + ib * 4u + h * 2u);
                        uint sg0 = uint(s16_1 & 0xFFu), sg1 = uint(s16_1 >> 8u);
                        w10 = unpack_iq_u8x4(sh_grid[j0], sg0 & 0xFu);
                        w11 = unpack_iq_u8x4(sh_grid[j1], sg0 >> 4u);
                        w12 = unpack_iq_u8x4(sh_grid[j2], sg1 & 0xFu);
                        w13 = unpack_iq_u8x4(sh_grid[j3], sg1 >> 4u);
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, db,
                        w10, w11, w12, w13, db1, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 9u
    // FMT == 9u: Q3_K (96B codes = hmask[32] + qs[64], 14B params = scales[12] + d[2]/block; 16 lanes/block -> 100% SIMD at K=512 + K-tiled sh_af SRAM + TWO_ROWS!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint half_i = ib >> 2u, shift = (ib & 3u) * 2u;
    uint cbase  = total_row  * pc.n_blocks * 96u, pbase  = total_row  * pc.n_blocks * 14u;
    uint cbase1 = total_row1 * pc.n_blocks * 96u, pbase1 = total_row1 * pc.n_blocks * 14u;
    bool ktile = (M >= 2u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint cb = cbase + blk * 96u, pb = pbase + blk * 14u;
                    float d_all = h16_p(params, pb + 12u);
                    uint sc0 = u32_p(params, pb), sc1 = u32_p(params, pb + 4u), tmp = u32_p(params, pb + 8u);
                    uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
                    uint aux[4] = {
                        (sc0 & km2) | ((tmp & km1) << 4u),
                        (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
                        ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
                        ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
                    };
                    float dl = d_all * float(int((aux[sub16 >> 2u] >> ((sub16 & 3u) * 8u)) & 0xFFu) - 32);
                    uint hb = (cb >> 2u) + h * 4u, qb = ((cb + 32u + half_i * 32u) >> 2u) + h * 4u;
                    uint4 q4 = *reinterpret_cast<device const uint4*>(codes + qb);
                    uint4 h4 = *reinterpret_cast<device const uint4*>(codes + hb);
                    uint wu0 = ((q4.x >> shift) & 0x03030303u) | (((h4.x >> ib) & 0x01010101u) << 2u);
                    uint wu1 = ((q4.y >> shift) & 0x03030303u) | (((h4.y >> ib) & 0x01010101u) << 2u);
                    uint wu2 = ((q4.z >> shift) & 0x03030303u) | (((h4.z >> ib) & 0x01010101u) << 2u);
                    uint wu3 = ((q4.w >> shift) & 0x03030303u) | (((h4.w >> ib) & 0x01010101u) << 2u);
                    float4 w0 = float4(as_type<uchar4>(wu0)) - 4.0f;
                    float4 w1 = float4(as_type<uchar4>(wu1)) - 4.0f;
                    float4 w2 = float4(as_type<uchar4>(wu2)) - 4.0f;
                    float4 w3 = float4(as_type<uchar4>(wu3)) - 4.0f;
                    float dl1 = 0.0f;
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        uint cb1 = cbase1 + blk * 96u, pb1 = pbase1 + blk * 14u;
                        float d_all1 = h16_p(params, pb1 + 12u);
                        uint s10 = u32_p(params, pb1), s11 = u32_p(params, pb1 + 4u), tmp1 = u32_p(params, pb1 + 8u);
                        uint aux1[4] = {
                            (s10 & km2) | ((tmp1 & km1) << 4u),
                            (s11 & km2) | (((tmp1 >> 2u) & km1) << 4u),
                            ((s10 >> 4u) & km2) | (((tmp1 >> 4u) & km1) << 4u),
                            ((s11 >> 4u) & km2) | (((tmp1 >> 6u) & km1) << 4u)
                        };
                        dl1 = d_all1 * float(int((aux1[sub16 >> 2u] >> ((sub16 & 3u) * 8u)) & 0xFFu) - 32);
                        uint hb1 = (cb1 >> 2u) + h * 4u, qb1 = ((cb1 + 32u + half_i * 32u) >> 2u) + h * 4u;
                        uint4 q41 = *reinterpret_cast<device const uint4*>(codes + qb1);
                        uint4 h41 = *reinterpret_cast<device const uint4*>(codes + hb1);
                        uint v0 = ((q41.x >> shift) & 0x03030303u) | (((h41.x >> ib) & 0x01010101u) << 2u);
                        uint v1 = ((q41.y >> shift) & 0x03030303u) | (((h41.y >> ib) & 0x01010101u) << 2u);
                        uint v2 = ((q41.z >> shift) & 0x03030303u) | (((h41.z >> ib) & 0x01010101u) << 2u);
                        uint v3 = ((q41.w >> shift) & 0x03030303u) | (((h41.w >> ib) & 0x01010101u) << 2u);
                        w10 = float4(as_type<uchar4>(v0)) - 4.0f;
                        w11 = float4(as_type<uchar4>(v1)) - 4.0f;
                        w12 = float4(as_type<uchar4>(v2)) - 4.0f;
                        w13 = float4(as_type<uchar4>(v3)) - 4.0f;
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, dl,
                        w10, w11, w12, w13, dl1, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 12u
    // FMT == 12u: Q5_1 (16B codes + 8B params = d[2], m[2], qh[4]); 4 lanes/block + sh_af SRAM!
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 8u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            device const uint* pu = reinterpret_cast<device const uint*>(params8 + pbase + blk * 8u);
            half2 dmh = as_type<half2>(pu[0]);
            float d = float(dmh.x), m_val = float(dmh.y);
            uint qh = pu[1];
            uint vui = codes[cbase + blk * 4u + sub];
            uint qh_lo = (qh >> (sub * 4u)) & 0xFu, qh_hi = (qh >> (16u + sub * 4u)) & 0xFu;
            uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
            uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
            float4 wl = float4(as_type<uchar4>((vui & 0x0F0F0F0Fu) | h0));
            float4 wh = float4(as_type<uchar4>(((vui >> 4u) & 0x0F0F0F0Fu) | h1));
            if (use_sh) {
                uint a2 = blk * SB_STRIDE + sub * 2u;
                float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                float4 p = fma(wh, ah, wl * al);
                float4 s = al + ah;
                acc_m[0] = fma(sh_sa[blk], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[0]);
            } else if (use_sh_multi) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_k = k * k_sc + blk;
                    uint a2 = sb_k * SB_STRIDE + sub * 2u;
                    float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                    float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sh_sa[sb_k], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    int a0 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + sub]      : act[ao[k] + blk * 8u + sub];
                    int a1 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + 4u + sub] : act[ao[k] + blk * 8u + 4u + sub];
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + blk] : asc[so[k] + blk];
                    float4 al = float4(as_type<char4>(a0)), ah = float4(as_type<char4>(a1));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sa, d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 13u
    // FMT == 13u: IQ3_XXS (96B codes + 2B params/block; 16 lanes/block; sh_grid[256] + sh_ksigns[128] + K-tiled sh_af SRAM + TWO_ROWS!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase  = total_row  * pc.n_blocks * 96u, pbase  = total_row  * pc.n_blocks * 2u;
    uint cbase1 = total_row1 * pc.n_blocks * 96u, pbase1 = total_row1 * pc.n_blocks * 2u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 2u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile), t_sc = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint cb = cbase + blk * 96u;
                    float d = float(*reinterpret_cast<device const half*>(params8 + pbase + blk * 2u));
                    uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
                    float db = d * (0.5f + float(aux >> 28u)) * 0.5f;
                    uint cw = codes[(cb + 8u * ib + 4u * h) >> 2u];
                    uint sgn0 = uint(sh_ksigns[(aux >> (14u * h)) & 127u]);
                    uint sgn1 = uint(sh_ksigns[(aux >> (14u * h + 7u)) & 127u]);
                    float4 w0 = unpack_iq_u8x4(sh_grid[cw & 0xFFu], sgn0 & 0xFu);
                    float4 w1 = unpack_iq_u8x4(sh_grid[(cw >> 8u) & 0xFFu], sgn0 >> 4u);
                    float4 w2 = unpack_iq_u8x4(sh_grid[(cw >> 16u) & 0xFFu], sgn1 & 0xFu);
                    float4 w3 = unpack_iq_u8x4(sh_grid[cw >> 24u], sgn1 >> 4u);
                    float db1 = 0.0f;
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        uint cb1 = cbase1 + blk * 96u;
                        float d1 = float(*reinterpret_cast<device const half*>(params8 + pbase1 + blk * 2u));
                        uint aux1 = codes[(cb1 + 64u + 4u * ib) >> 2u];
                        db1 = d1 * (0.5f + float(aux1 >> 28u)) * 0.5f;
                        uint cw1 = codes[(cb1 + 8u * ib + 4u * h) >> 2u];
                        uint sg0 = uint(sh_ksigns[(aux1 >> (14u * h)) & 127u]);
                        uint sg1 = uint(sh_ksigns[(aux1 >> (14u * h + 7u)) & 127u]);
                        w10 = unpack_iq_u8x4(sh_grid[cw1 & 0xFFu], sg0 & 0xFu);
                        w11 = unpack_iq_u8x4(sh_grid[(cw1 >> 8u) & 0xFFu], sg0 >> 4u);
                        w12 = unpack_iq_u8x4(sh_grid[(cw1 >> 16u) & 0xFFu], sg1 & 0xFu);
                        w13 = unpack_iq_u8x4(sh_grid[cw1 >> 24u], sg1 >> 4u);
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, db,
                        w10, w11, w12, w13, db1, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 16u && SPEC_1 == 1u
    uint ib = (lane & 15u) >> 1u, h = lane & 1u;
    uint nb = SPEC_2 != 0u ? SPEC_2 : pc.n_blocks;
    for (uint b = lane >> 4u; b < nb; b += 2u) {
        uint index = total_row * nb + b;
        uint2 u2 = reinterpret_cast<device const uint2*>(codes)[index * 8u + ib];
        float d = float(reinterpret_cast<device const half*>(params)[index]);
        float db = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
        uint idx = u2.x >> (16u * h), signs = u2.y >> (14u * h);
        uint i0 = idx & 255u, i1 = (idx >> 8u) & 255u;
        uint sg0 = signs & 127u;
        uint sg0e = sg0 | ((popcount(sg0) & 1u) << 7u);
        uint sg1 = (signs >> 7u) & 127u;
        uint sg1e = sg1 | ((popcount(sg1) & 1u) << 7u);
        uint2 s0 = uint2(((sg0e & 15u) * 0x204081u) & 0x01010101u, ((sg0e >> 4u) * 0x204081u) & 0x01010101u);
        uint2 s1 = uint2(((sg1e & 15u) * 0x204081u) & 0x01010101u, ((sg1e >> 4u) * 0x204081u) & 0x01010101u);
        uint2 lo = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i0] ^ (s0 * 255u)) + s0;
        uint2 hi = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i1] ^ (s1 * 255u)) + s1;
        float db1 = 0.0f;
        float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
        if (EFF_ROWS_PER_SG == 2u && has1) {
            uint index1 = total_row1 * nb + b;
            uint2 v2 = reinterpret_cast<device const uint2*>(codes)[index1 * 8u + ib];
            float d1 = float(reinterpret_cast<device const half*>(params)[index1]);
            db1 = d1 * (0.5f + float(v2.y >> 28u)) * 0.25f;
            uint idx1 = v2.x >> (16u * h), sgn1 = v2.y >> (14u * h);
            uint j0 = idx1 & 255u, j1 = (idx1 >> 8u) & 255u;
            uint tg0 = sgn1 & 127u;
            uint tg0e = tg0 | ((popcount(tg0) & 1u) << 7u);
            uint tg1 = (sgn1 >> 7u) & 127u;
            uint tg1e = tg1 | ((popcount(tg1) & 1u) << 7u);
            uint2 t0 = uint2(((tg0e & 15u) * 0x204081u) & 0x01010101u, ((tg0e >> 4u) * 0x204081u) & 0x01010101u);
            uint2 t1 = uint2(((tg1e & 15u) * 0x204081u) & 0x01010101u, ((tg1e >> 4u) * 0x204081u) & 0x01010101u);
            uint2 lo1 = (reinterpret_cast<threadgroup uint2*>(sh_grid)[j0] ^ (t0 * 255u)) + t0;
            uint2 hi1 = (reinterpret_cast<threadgroup uint2*>(sh_grid)[j1] ^ (t1 * 255u)) + t1;
            w10 = float4(as_type<char4>(lo1.x)); w11 = float4(as_type<char4>(lo1.y));
            w12 = float4(as_type<char4>(hi1.x)); w13 = float4(as_type<char4>(hi1.y));
        }
        accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
            float4(as_type<char4>(lo.x)), float4(as_type<char4>(lo.y)),
            float4(as_type<char4>(hi.x)), float4(as_type<char4>(hi.y)), db,
            w10, w11, w12, w13, db1, has1,
            b * 8u + ib, h, cnt, k_sc, k_u32, use_sh, false, false,
            sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
        );
    }
#elif SPEC_0 == 14u || SPEC_0 == 15u || SPEC_0 == 16u
    // FMT == 14u: IQ2_S (64B+18B), 15u: IQ2_XS (64B+10B), 16u: IQ2_XXS (64B+2B); 16 lanes/block + sh_grid + K-tiled sh_af SRAM!
    constexpr uint PB = (FMT == 14u) ? 18u : ((FMT == 15u) ? 10u : 2u);
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase  = total_row  * pc.n_blocks * 64u, pbase  = total_row  * pc.n_blocks * PB;
    uint cbase1 = total_row1 * pc.n_blocks * 64u, pbase1 = total_row1 * pc.n_blocks * PB;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 2u && FMT != 14u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile), t_sc = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint cb = cbase + blk * 64u;
                    device const uchar* pb8 = params8 + pbase + blk * PB;
                    float d = float(*reinterpret_cast<device const half*>(pb8));
                    float db_h, db1_h = 0.0f;
                    float4 w0, w1, w2, w3;
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (FMT == 14u) {
                        uint scb = uint(pb8[10u + ib]), qh = uint(pb8[2u + ib]);
                        db_h = d * (0.5f + float((h == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
                        uint idx_pair = (codes[(cb + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                        uint sgn_pair = (codes[(cb + 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                        uint i0 = (idx_pair & 0xFFu) | ((qh << (8u - 4u * h)) & 0x300u);
                        uint i1 = (idx_pair >> 8u)   | ((qh << (6u - 4u * h)) & 0x300u);
                        uint sgn0 = sgn_pair & 0xFFu, sgn1 = sgn_pair >> 8u;
                        w0 = unpack_iq_u8x4(tab[1672u + i0], sgn0 & 0xFu);
                        w1 = unpack_iq_u8x4(tab[2696u + i0], sgn0 >> 4u);
                        w2 = unpack_iq_u8x4(tab[1672u + i1], sgn1 & 0xFu);
                        w3 = unpack_iq_u8x4(tab[2696u + i1], sgn1 >> 4u);
                        if (EFF_ROWS_PER_SG == 2u && has1) {
                            uint cb1 = cbase1 + blk * 64u;
                            device const uchar* pb1 = params8 + pbase1 + blk * PB;
                            float d1 = float(*reinterpret_cast<device const half*>(pb1));
                            uint scb1 = uint(pb1[10u + ib]), qh1 = uint(pb1[2u + ib]);
                            db1_h = d1 * (0.5f + float((h == 0u) ? (scb1 & 0xFu) : (scb1 >> 4u))) * 0.25f;
                            uint ip1 = (codes[(cb1 + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                            uint sp1 = (codes[(cb1 + 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                            uint j0 = (ip1 & 0xFFu) | ((qh1 << (8u - 4u * h)) & 0x300u);
                            uint j1 = (ip1 >> 8u)   | ((qh1 << (6u - 4u * h)) & 0x300u);
                            uint sg0 = sp1 & 0xFFu, sg1 = sp1 >> 8u;
                            w10 = unpack_iq_u8x4(tab[1672u + j0], sg0 & 0xFu);
                            w11 = unpack_iq_u8x4(tab[2696u + j0], sg0 >> 4u);
                            w12 = unpack_iq_u8x4(tab[1672u + j1], sg1 & 0xFu);
                            w13 = unpack_iq_u8x4(tab[2696u + j1], sg1 >> 4u);
                        }
                    } else if (FMT == 15u) {
                        uint scb = uint(pb8[2u + ib]);
                        db_h = d * (0.5f + float((h == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
                        uint qpair = codes[((cb + 8u * ib) >> 2u) + h];
                        uint q0 = qpair & 0xFFFFu, q1 = qpair >> 16u;
                        uint i0 = q0 & 511u, i1 = q1 & 511u;
                        uint sgn0 = uint(sh_ksigns[q0 >> 9u]), sgn1 = uint(sh_ksigns[q1 >> 9u]);
                        w0 = unpack_iq_u8x4(sh_grid[i0], sgn0 & 0xFu);
                        w1 = unpack_iq_u8x4(tab[1160u + i0], sgn0 >> 4u);
                        w2 = unpack_iq_u8x4(sh_grid[i1], sgn1 & 0xFu);
                        w3 = unpack_iq_u8x4(tab[1160u + i1], sgn1 >> 4u);
                        if (EFF_ROWS_PER_SG == 2u && has1) {
                            uint cb1 = cbase1 + blk * 64u;
                            device const uchar* pb1 = params8 + pbase1 + blk * PB;
                            float d1 = float(*reinterpret_cast<device const half*>(pb1));
                            uint scb1 = uint(pb1[2u + ib]);
                            db1_h = d1 * (0.5f + float((h == 0u) ? (scb1 & 0xFu) : (scb1 >> 4u))) * 0.25f;
                            uint qp1 = codes[((cb1 + 8u * ib) >> 2u) + h];
                            uint r0 = qp1 & 0xFFFFu, r1 = qp1 >> 16u;
                            uint j0 = r0 & 511u, j1 = r1 & 511u;
                            uint sg0 = uint(sh_ksigns[r0 >> 9u]), sg1 = uint(sh_ksigns[r1 >> 9u]);
                            w10 = unpack_iq_u8x4(sh_grid[j0], sg0 & 0xFu);
                            w11 = unpack_iq_u8x4(tab[1160u + j0], sg0 >> 4u);
                            w12 = unpack_iq_u8x4(sh_grid[j1], sg1 & 0xFu);
                            w13 = unpack_iq_u8x4(tab[1160u + j1], sg1 >> 4u);
                        }
                    } else {
                        uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
                        db_h = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
                        uint idx = u2.x >> (16u * h), signs = u2.y >> (14u * h);
                        uint i0 = idx & 255u, i1 = (idx >> 8u) & 255u;
                        uint sg0 = signs & 127u;
                        uint sg0e = sg0 | ((popcount(sg0) & 1u) << 7u);
                        uint sg1 = (signs >> 7u) & 127u;
                        uint sg1e = sg1 | ((popcount(sg1) & 1u) << 7u);
                        uint2 s0 = uint2(((sg0e & 15u) * 0x204081u) & 0x01010101u, ((sg0e >> 4u) * 0x204081u) & 0x01010101u);
                        uint2 s1 = uint2(((sg1e & 15u) * 0x204081u) & 0x01010101u, ((sg1e >> 4u) * 0x204081u) & 0x01010101u);
                        uint2 lo = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i0] ^ (s0 * 255u)) + s0;
                        uint2 hi = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i1] ^ (s1 * 255u)) + s1;
                        w0 = float4(as_type<char4>(lo.x)); w1 = float4(as_type<char4>(lo.y));
                        w2 = float4(as_type<char4>(hi.x)); w3 = float4(as_type<char4>(hi.y));
                        if (EFF_ROWS_PER_SG == 2u && has1) {
                            uint cb1 = cbase1 + blk * 64u;
                            device const uchar* pb1 = params8 + pbase1 + blk * PB;
                            float d1 = float(*reinterpret_cast<device const half*>(pb1));
                            uint2 v2 = *reinterpret_cast<device const uint2*>(codes + ((cb1 + 8u * ib) >> 2u));
                            db1_h = d1 * (0.5f + float(v2.y >> 28u)) * 0.25f;
                            uint idx1 = v2.x >> (16u * h), sgn1 = v2.y >> (14u * h);
                            uint j0 = idx1 & 255u, j1 = (idx1 >> 8u) & 255u;
                            uint tg0 = sgn1 & 127u;
                            uint tg0e = tg0 | ((popcount(tg0) & 1u) << 7u);
                            uint tg1 = (sgn1 >> 7u) & 127u;
                            uint tg1e = tg1 | ((popcount(tg1) & 1u) << 7u);
                            uint2 t0 = uint2(((tg0e & 15u) * 0x204081u) & 0x01010101u, ((tg0e >> 4u) * 0x204081u) & 0x01010101u);
                            uint2 t1 = uint2(((tg1e & 15u) * 0x204081u) & 0x01010101u, ((tg1e >> 4u) * 0x204081u) & 0x01010101u);
                            uint2 lo1 = (reinterpret_cast<threadgroup uint2*>(sh_grid)[j0] ^ (t0 * 255u)) + t0;
                            uint2 hi1 = (reinterpret_cast<threadgroup uint2*>(sh_grid)[j1] ^ (t1 * 255u)) + t1;
                            w10 = float4(as_type<char4>(lo1.x)); w11 = float4(as_type<char4>(lo1.y));
                            w12 = float4(as_type<char4>(hi1.x)); w13 = float4(as_type<char4>(hi1.y));
                        }
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, db_h,
                        w10, w11, w12, w13, db1_h, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 17u || SPEC_0 == 18u
    // FMT == 17u: IQ1_S (32B+18B), 18u: IQ1_M (32B+24B); 16 lanes/block + K-tiled sh_af SRAM + TWO_ROWS!
    constexpr uint PB = (FMT == 17u) ? 18u : 24u;
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase  = total_row  * pc.n_blocks * 32u, pbase  = total_row  * pc.n_blocks * PB;
    uint cbase1 = total_row1 * pc.n_blocks * 32u, pbase1 = total_row1 * pc.n_blocks * PB;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 2u) && (!use_sh) && (!use_sh_multi) && (!use_sh_i8) && (cnt > 1u) && (SPEC_2 == 0u);
    uint raw_tb = MAX_IQ_TILE_BLKS / max(cnt, 1u);
    uint tile_blks = ktile ? ((raw_tb >= 2u) ? (raw_tb & ~1u) : 1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile), t_sc = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    device const uchar* pb8 = params8 + pbase + blk * PB;
                    uint qs_pair = (codes[(cbase + blk * 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                    float dl_h, dv0, dv1, dl1_h = 0.0f;
                    uint i0, i1;
                    if (FMT == 17u) {
                        float d = float(*reinterpret_cast<device const half*>(pb8));
                        uint qh_ib = uint(*reinterpret_cast<device const ushort*>(pb8 + 2u + 2u * ib));
                        dl_h = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
                        dv0 = dv1 = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
                        i0 = (qs_pair & 0xFFu) | (((qh_ib >> (6u * h)) & 7u) << 8u);
                        i1 = (qs_pair >> 8u)   | (((qh_ib >> (6u * h + 3u)) & 7u) << 8u);
                    } else {
                        device const ushort* sc16 = reinterpret_cast<device const ushort*>(pb8 + 16u);
                        uint sc0 = uint(sc16[0]), sc1 = uint(sc16[1]), sc2 = uint(sc16[2]), sc3 = uint(sc16[3]);
                        uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
                        float d = float(as_type<half>(ushort(d_bits)));
                        uint sw = uint(sc16[ib >> 1u]);
                        uint sh = 6u * (ib & 1u) + 3u * h;
                        dl_h = d * float(2u * ((sw >> sh) & 7u) + 1u);
                        uint qh_b = uint(pb8[2u * ib + h]);
                        i0 = (qs_pair & 0xFFu) | ((qh_b << 8u) & 0x700u);
                        i1 = (qs_pair >> 8u)   | ((qh_b << 4u) & 0x700u);
                        dv0 = ((qh_b & 0x08u) != 0u) ? -0.125f : 0.125f;
                        dv1 = ((qh_b & 0x80u) != 0u) ? -0.125f : 0.125f;
                    }
                    float4 w0 = unpack_iq1_s8x4(tab[4488u + i0], dv0);
                    float4 w1 = unpack_iq1_s8x4(tab[6536u + i0], dv0);
                    float4 w2 = unpack_iq1_s8x4(tab[4488u + i1], dv1);
                    float4 w3 = unpack_iq1_s8x4(tab[6536u + i1], dv1);
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (EFF_ROWS_PER_SG == 2u && has1) {
                        device const uchar* pb1 = params8 + pbase1 + blk * PB;
                        uint qp1 = (codes[(cbase1 + blk * 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                        float dv10, dv11;
                        uint j0, j1;
                        if (FMT == 17u) {
                            float d1 = float(*reinterpret_cast<device const half*>(pb1));
                            uint qh1 = uint(*reinterpret_cast<device const ushort*>(pb1 + 2u + 2u * ib));
                            dl1_h = d1 * float(2u * ((qh1 >> 12u) & 7u) + 1u);
                            dv10 = dv11 = ((qh1 & 0x8000u) != 0u) ? -0.125f : 0.125f;
                            j0 = (qp1 & 0xFFu) | (((qh1 >> (6u * h)) & 7u) << 8u);
                            j1 = (qp1 >> 8u)   | (((qh1 >> (6u * h + 3u)) & 7u) << 8u);
                        } else {
                            device const ushort* s1 = reinterpret_cast<device const ushort*>(pb1 + 16u);
                            uint c0 = uint(s1[0]), c1 = uint(s1[1]), c2 = uint(s1[2]), c3 = uint(s1[3]);
                            uint db1 = (c0 >> 12u) | ((c1 >> 8u) & 0x00F0u) | ((c2 >> 4u) & 0x0F00u) | (c3 & 0xF000u);
                            float d1 = float(as_type<half>(ushort(db1)));
                            uint sw1 = uint(s1[ib >> 1u]);
                            uint sh1 = 6u * (ib & 1u) + 3u * h;
                            dl1_h = d1 * float(2u * ((sw1 >> sh1) & 7u) + 1u);
                            uint qb1 = uint(pb1[2u * ib + h]);
                            j0 = (qp1 & 0xFFu) | ((qb1 << 8u) & 0x700u);
                            j1 = (qp1 >> 8u)   | ((qb1 << 4u) & 0x700u);
                            dv10 = ((qb1 & 0x08u) != 0u) ? -0.125f : 0.125f;
                            dv11 = ((qb1 & 0x80u) != 0u) ? -0.125f : 0.125f;
                        }
                        w10 = unpack_iq1_s8x4(tab[4488u + j0], dv10);
                        w11 = unpack_iq1_s8x4(tab[6536u + j0], dv10);
                        w12 = unpack_iq1_s8x4(tab[4488u + j1], dv11);
                        w13 = unpack_iq1_s8x4(tab[6536u + j1], dv11);
                    }
                    accum_sub16_f4_2row<M, EFF_ROWS_PER_SG>(
                        w0, w1, w2, w3, dl_h,
                        w10, w11, w12, w13, dl1_h, has1,
                        (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m, acc1_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 19u || SPEC_0 == 20u
    // FMT == 19u: BF16, FMT == 20u: F16 (32 elems = 16 u32 words per blk, 0B params)
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 16u;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint4 wu = *reinterpret_cast<device const uint4*>(codes + cbase + blk * 16u + sub * 4u);
            float4 w0, w1;
            if (FMT == 19u) {
                w0 = float4(as_type<float>((wu.x & 0xFFFFu) << 16u), as_type<float>(wu.x & 0xFFFF0000u),
                            as_type<float>((wu.y & 0xFFFFu) << 16u), as_type<float>(wu.y & 0xFFFF0000u));
                w1 = float4(as_type<float>((wu.z & 0xFFFFu) << 16u), as_type<float>(wu.z & 0xFFFF0000u),
                            as_type<float>((wu.w & 0xFFFFu) << 16u), as_type<float>(wu.w & 0xFFFF0000u));
            } else {
                half2 h0 = as_type<half2>(wu.x), h1 = as_type<half2>(wu.y);
                half2 h2 = as_type<half2>(wu.z), h3 = as_type<half2>(wu.w);
                w0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
                w1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
            }
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#elif SPEC_0 == 22u
    // FMT == 22u: MXFP4 (32 elems = 4 u32 words codes + 1B E8M0 scale per blk; 8 lanes/blk = 100% SIMD at K=512!)
    uint sub4 = lane & 3u, lb8 = lane >> 2u;
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb8;
        if (blk < pc.n_blocks) {
            uint ex = p8(params, pbase + blk);
            float d = as_type<float>((ex < 2u) ? (0x00200000u << ex) : ((ex - 1u) << 23u));
            uint vui = codes[cbase + blk * 4u + sub4], vhi = vui >> 4u;
            float4 wl = float4(mxfp4_k(vui & 15u), mxfp4_k((vui >> 8u) & 15u), mxfp4_k((vui >> 16u) & 15u), mxfp4_k((vui >> 24u) & 15u));
            float4 wh = float4(mxfp4_k(vhi & 15u), mxfp4_k((vhi >> 8u) & 15u), mxfp4_k((vhi >> 16u) & 15u), mxfp4_k((vhi >> 24u) & 15u));
            for (uint k = 0u; k < cnt; ++k) {
                float4 p = fma(wh, float4(as_type<char4>(act[ao[k] + blk * 8u + 4u + sub4])), wl * float4(as_type<char4>(act[ao[k] + blk * 8u + sub4])));
                acc_m[k] = fma(asc[so[k] + blk] * d, (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#else
    // FMT == 21u: F32 (32 elems = 32 u32 words per blk, 0B params)
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 32u;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint co = cbase + blk * 32u + sub * 8u;
            float4 w0 = *reinterpret_cast<device const float4*>(codes + co);
            float4 w1 = *reinterpret_cast<device const float4*>(codes + co + 4u);
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#endif

    if (row_valid) {
        for (uint k = 0u; k < cnt; ++k) {
            float rw_k = (rw_lo != 0u) ? rwb[sl[k]] : 1.0f;
            float v = simd_sum(acc_m[k]);
            if (lane == 0u) {
                outv[sl[k] * pc.n_rows + row] = (rw_lo != 0u) ? (v * rw_k) : v;
            }
            if (EFF_ROWS_PER_SG == 2u) {
                float v1 = simd_sum(acc1_m[k]);
                if (lane == 0u && has1) {
                    outv[sl[k] * pc.n_rows + row + 1u] = (rw_lo != 0u) ? (v1 * rw_k) : v1;
                }
            }
        }
    }
    if (ROW_PASSES > 1u && (r_pass + 1u) < ROW_PASSES && MAY_KTILE && !in_sh && cnt > 1u && SPEC_2 == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }
#endif
}
