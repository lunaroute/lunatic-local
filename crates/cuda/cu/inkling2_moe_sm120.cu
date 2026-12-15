// Inkling 2 router + SM120 block-scaled MMA NVFP4 (`OMMA.SF.16864`) & MXFP8 (`QMMA.SF.16832`) MoE.
#include "inkling2_common.cuh"

// Quantize one 16-value block using `fouroversix_mae` (`routed_quant.cuh`), with row-hoisted encoder/decoder/outer.
LF_DEV void ink2_e2m1x2_enc_dec(float v0, float v1, uint8_t& byte_out, float& r0, float& r1) {
#if LF_ARCH >= 1000
    if (!isnan(v0) && !isnan(v1)) {
        unsigned short b16;
        uint32_t f16x2;
        asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %2, %3;\n\tcvt.u16.u8 %0, b;\n\tcvt.rn.f16x2.e2m1x2 %1, b;\n\t}"
            : "=h"(b16), "=r"(f16x2) : "f"(v1), "f"(v0));
        byte_out = (uint8_t)(b16 & 0xFFu);
        r0 = __half2float(__ushort_as_half((unsigned short)(f16x2 & 0xFFFFu)));
        r1 = __half2float(__ushort_as_half((unsigned short)(f16x2 >> 16)));
        return;
    }
#endif
    uint8_t c0 = lf_e2m1_from_f32(v0) & 0xFu;
    uint8_t c1 = lf_e2m1_from_f32(v1) & 0xFu;
    byte_out = c0 | (uint8_t)(c1 << 4);
    r0 = lf_e2m1_to_f32(c0);
    r1 = lf_e2m1_to_f32(c1);
}

LF_DEV void ink2_quant_nvfp4_blk16_hoisted(
    const float (&v)[16],
    float row_amax,
    float encoder,
    float decoder,
    float outer,
    uint64_t& packed64,
    uint8_t& scale_out
) {
    if (row_amax <= 0.f) {
        packed64 = 0ull;
        scale_out = 0;
        return;
    }
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));

    uint8_t b6, b4;
    lf_e4m3x2_from_f32(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 1.f / 6.f)), 448.f),
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.f),
        b6,
        b4
    );
    float s6 = lf_e4m3_to_f32(b6);
    float s4 = lf_e4m3_to_f32(b4);
    float sd6 = __fmul_rn(s6, decoder);
    float sd4 = __fmul_rn(s4, decoder);
    float inv6 = (sd6 > 0.f) ? fminf(__fdiv_rn(1.f, sd6), FLT_MAX) : 0.f;
    float inv4 = (sd4 > 0.f) ? fminf(__fdiv_rn(1.f, sd4), FLT_MAX) : 0.f;
    float so6 = __fmul_rn(s6, outer);
    float so4 = __fmul_rn(s4, outer);

    uint64_t p6 = 0ull, p4 = 0ull;
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        float x0 = v[2 * pair], x1 = v[2 * pair + 1];
        uint8_t pb6, pb4;
        float r6_0, r6_1, r4_0, r4_1;
        ink2_e2m1x2_enc_dec(__fmul_rn(x0, inv6), __fmul_rn(x1, inv6), pb6, r6_0, r6_1);
        ink2_e2m1x2_enc_dec(__fmul_rn(x0, inv4), __fmul_rn(x1, inv4), pb4, r4_0, r4_1);
        e6 = __fadd_rn(e6, fabsf(__fsub_rn(__fmul_rn(r6_0, so6), x0)));
        e6 = __fadd_rn(e6, fabsf(__fsub_rn(__fmul_rn(r6_1, so6), x1)));
        e4 = __fadd_rn(e4, fabsf(__fsub_rn(__fmul_rn(r4_0, so4), x0)));
        e4 = __fadd_rn(e4, fabsf(__fsub_rn(__fmul_rn(r4_1, so4), x1)));
        p6 |= (uint64_t)pb6 << (8 * pair);
        p4 |= (uint64_t)pb4 << (8 * pair);
    }
    if (e4 < e6) {
        packed64 = p4;
        scale_out = b4;
    } else {
        packed64 = p6;
        scale_out = b6;
    }
}

LF_DEV void ink2_e4m3x4_to_f32x4(uint32_t u4, float (&f)[4]) {
    uint32_t h01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u4 & 0xffffu));
    uint32_t h23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u4 >> 16));
    const __half* p01 = (const __half*)&h01;
    const __half* p23 = (const __half*)&h23;
    f[0] = __half2float(p01[0]);
    f[1] = __half2float(p01[1]);
    f[2] = __half2float(p23[0]);
    f[3] = __half2float(p23[1]);
}

struct Ink2Nvfp4PreA {
    uint32_t a0[4];
    uint32_t a1[4];
    float sa0[4];
    float sa1[4];
};

LF_DEV void ink2_prep_nvfp4_a(Ink2Nvfp4PreA& pa, const uint32_t (&ra)[4], uint32_t sfa) {
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1);
    ink2_e4m3x4_to_f32x4(sfa_m0, pa.sa0);
    ink2_e4m3x4_to_f32x4(sfa_m1, pa.sa1);
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        pa.sa0[sub] *= 0.25f;
        pa.sa1[sub] *= 0.25f;
        int v2 = sub >> 1;
        int src_lane = (g << 2) | ((sub & 1) * 2 + (t0 >> 1));
        pa.a0[sub] = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? ra[0] : ra[2], src_lane) >> sh) & 0xffffu);
        pa.a1[sub] = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? ra[1] : ra[3], src_lane) >> sh) & 0xffffu);
    }
}

// SM120 hardware `OMMA.SF.16864` (`m16n8k64` E2M1 × E2M1 + UE4M3 4X scales),
// SM80/SM86 Ampere `4 x IMMA.16816` (`284 TOPS` exact lossless `2*E2M1` int8 Tensor Cores),
// and portable fallback.
LF_DEV void ink2_mma_nvfp4_m16n8k64(
    float (&d)[4],
    const uint32_t (&ra)[4],
    const uint32_t (&rb)[2],
    uint32_t sfa,
    uint32_t sfb
) {
#if LF_ARCH >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]),
          "r"(rb[0]), "r"(rb[1]),
          "r"(sfa), "r"(sfb)
    );
#elif LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;

    Ink2Nvfp4PreA pa;
    ink2_prep_nvfp4_a(pa, ra, sfa);
    float sb0[4], sb1[4];
    ink2_e4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfb, (2 * t0) << 2), sb0);
    ink2_e4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfb, (2 * t0 + 1) << 2), sb1);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        int v2 = sub >> 1;
        int src_lane = (g << 2) | ((sub & 1) * 2 + (t0 >> 1));
        uint32_t b0_s8 = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? rb[0] : rb[1], src_lane) >> sh) & 0xffffu);

        int c[4] = {0, 0, 0, 0};
        lf_imma_m16n8k16_s8(c, pa.a0[sub], pa.a1[sub], b0_s8);

        d[0] += ((float)c[0] * pa.sa0[sub]) * sb0[sub];
        d[1] += ((float)c[1] * pa.sa0[sub]) * sb1[sub];
        d[2] += ((float)c[2] * pa.sa1[sub]) * sb0[sub];
        d[3] += ((float)c[3] * pa.sa1[sub]) * sb1[sub];
    }
#else
    // Portable software mirror of SM120_16x8x64_TN_VS layout via warp shuffles (sm_75 tests).
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    // Broadcast sfa (`m_sf = 8*(lane%2) + g`) for m = g (even lane) and m = g + 8 (odd lane)
    int even_lane = g << 2;
    int odd_lane = even_lane | 1;
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, even_lane);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, odd_lane);

    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t0 + col_off;
        int src_lane_base = n << 2;
        uint32_t sfb_n = __shfl_sync(0xffffffffu, sfb, src_lane_base);
        float sum0 = 0.f, sum1 = 0.f;
        for (int sub = 0; sub < 4; ++sub) {
            // sub = 0..4 corresponds to 4×16 = 64 elements: k_blk = sub
            float sa0 = lf_e4m3_to_f32((sfa_m0 >> (8 * sub)) & 0xFFu);
            float sa1 = lf_e4m3_to_f32((sfa_m1 >> (8 * sub)) & 0xFFu);
            float sb = lf_e4m3_to_f32((sfb_n >> (8 * sub)) & 0xFFu);
            // Each 16-element k_blk spans two `t0` steps: `2*(sub%2)` and `2*(sub%2)+1`, in v2 = sub/2
            float blk0 = 0.f, blk1 = 0.f;
            for (int half_b = 0; half_b < 2; ++half_b) {
                int kt = (sub & 1) * 2 + half_b;
                int v2 = sub >> 1;
                uint32_t a_w0 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[0] : ra[2], (g << 2) | kt);
                uint32_t a_w1 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[1] : ra[3], (g << 2) | kt);
                uint32_t b_w  = __shfl_sync(0xffffffffu, v2 == 0 ? rb[0] : rb[1], src_lane_base | kt);
                for (int nib = 0; nib < 8; ++nib) {
                    float bv = lf_e2m1_to_f32((b_w >> (4 * nib)) & 0xFu);
                    blk0 += lf_e2m1_to_f32((a_w0 >> (4 * nib)) & 0xFu) * bv;
                    blk1 += lf_e2m1_to_f32((a_w1 >> (4 * nib)) & 0xFu) * bv;
                }
            }
            sum0 += blk0 * sa0 * sb;
            sum1 += blk1 * sa1 * sb;
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

LF_DEV void ink2_mma_nvfp4_dual_m16n8k64(
    float (&d0)[4],
    float (&d1)[4],
    const uint32_t (&ra0)[4],
    const uint32_t (&ra1)[4],
    const uint32_t (&rb)[2],
    uint32_t sfa0,
    uint32_t sfa1,
    uint32_t sfb
) {
#if LF_ARCH >= 800 && LF_ARCH < 1200
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;

    Ink2Nvfp4PreA pa0, pa1;
    ink2_prep_nvfp4_a(pa0, ra0, sfa0);
    ink2_prep_nvfp4_a(pa1, ra1, sfa1);
    float sb0[4], sb1[4];
    ink2_e4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfb, (2 * t0) << 2), sb0);
    ink2_e4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfb, (2 * t0 + 1) << 2), sb1);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        int v2 = sub >> 1;
        int src_lane = (g << 2) | ((sub & 1) * 2 + (t0 >> 1));
        uint32_t b0_s8 = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? rb[0] : rb[1], src_lane) >> sh) & 0xffffu);

        int c0[4] = {0, 0, 0, 0};
        int c1[4] = {0, 0, 0, 0};
        lf_imma_m16n8k16_s8(c0, pa0.a0[sub], pa0.a1[sub], b0_s8);
        lf_imma_m16n8k16_s8(c1, pa1.a0[sub], pa1.a1[sub], b0_s8);

        d0[0] += ((float)c0[0] * pa0.sa0[sub]) * sb0[sub];
        d0[1] += ((float)c0[1] * pa0.sa0[sub]) * sb1[sub];
        d0[2] += ((float)c0[2] * pa0.sa1[sub]) * sb0[sub];
        d0[3] += ((float)c0[3] * pa0.sa1[sub]) * sb1[sub];

        d1[0] += ((float)c1[0] * pa1.sa0[sub]) * sb0[sub];
        d1[1] += ((float)c1[1] * pa1.sa0[sub]) * sb1[sub];
        d1[2] += ((float)c1[2] * pa1.sa1[sub]) * sb0[sub];
        d1[3] += ((float)c1[3] * pa1.sa1[sub]) * sb1[sub];
    }
#else
    ink2_mma_nvfp4_m16n8k64(d0, ra0, rb, sfa0, sfb);
    ink2_mma_nvfp4_m16n8k64(d1, ra1, rb, sfa1, sfb);
#endif
}

LF_DEV void ink2_mma_nvfp4_pre_a_smem_b(
    float (&d)[4],
    const Ink2Nvfp4PreA& pa,
    const uint8_t* b_row_g,
    uint32_t sfb_n0,
    uint32_t sfb_n1,
    int t0
) {
    float sb0[4], sb1[4];
    ink2_e4m3x4_to_f32x4(sfb_n0, sb0);
    ink2_e4m3x4_to_f32x4(sfb_n1, sb1);
    uint32_t b_s8[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        uint16_t nib4 = *(const uint16_t*)(b_row_g + sub * 8 + t0 * 2);
        b_s8[sub] = lf_unpack_e2m1x4_to_s8x4((uint32_t)nib4);
    }
    int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
    int c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
    lf_imma_m16n8k16_s8(c0, pa.a0[0], pa.a1[0], b_s8[0]);
    lf_imma_m16n8k16_s8(c1, pa.a0[1], pa.a1[1], b_s8[1]);
    lf_imma_m16n8k16_s8(c2, pa.a0[2], pa.a1[2], b_s8[2]);
    lf_imma_m16n8k16_s8(c3, pa.a0[3], pa.a1[3], b_s8[3]);
    auto fold = [&](const int (&c)[4], int sub) {
        float s00 = pa.sa0[sub] * sb0[sub], s01 = pa.sa0[sub] * sb1[sub];
        float s10 = pa.sa1[sub] * sb0[sub], s11 = pa.sa1[sub] * sb1[sub];
        d[0] = fmaf(s00, (float)c[0], d[0]);
        d[1] = fmaf(s01, (float)c[1], d[1]);
        d[2] = fmaf(s10, (float)c[2], d[2]);
        d[3] = fmaf(s11, (float)c[3], d[3]);
    };
    fold(c0, 0); fold(c1, 1); fold(c2, 2); fold(c3, 3);
}

#if LF_ARCH >= 800 && LF_ARCH < 1200
// Bit-exact E2M1 (16-entry) -> BF16 warp-register LUT (`e2m1 * e4m3` has <= 6 sig bits, 100% exact in BF16!).
LF_DEV uint32_t ink2_init_e2m1_bf16_lut(int lane) {
    static const uint16_t kE2m1Bf16[16] = {
        0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
        0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
    };
    return (uint32_t)kE2m1Bf16[lane & 15];
}

LF_DEV uint32_t ink2_e2m1x2_to_bf16x2_scaled(uint8_t byte_2nib, uint32_t lut_u16, uint32_t sc2) {
    uint32_t b0 = __shfl_sync(0xffffffffu, lut_u16, (int)(byte_2nib & 0xFu));
    uint32_t b1 = __shfl_sync(0xffffffffu, lut_u16, (int)(byte_2nib >> 4));
    uint32_t pair = (b0 & 0xFFFFu) | (b1 << 16);
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(pair) : "r"(pair), "r"(sc2), "r"(0u));
    return pair;
}

LF_DEV uint32_t ink2_e4m3_to_bf16x2_splat(uint8_t sc_u8) {
    uint32_t b = lf_e4m3x2_to_bf16x2_u32((uint16_t)sc_u8) & 0xFFFFu;
    return b | (b << 16);
}

LF_DEV void ink2_hmma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

// Cooperative 128-thread unpack of `64 x 64` E2M1 + E4M3 scales -> bit-exact `bf16_t s_x_bf[64][72]` ONCE per `sub`!
LF_DEV void ink2_unpack_nvfp4_smem_x_bf16(
    bf16_t (&s_x_bf)[64][72],
    const uint8_t (&s_bq)[64][80],
    const uint32_t (&s_bs)[64][2],
    int sub,
    int cnt_tot,
    int tid,
    uint32_t lut_u16
) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 128; // 0..255 = 64 rows x 4 microblocks of 16 elems
        int r = idx >> 2;
        int blk = idx & 3;
        bf16_t* dst = &s_x_bf[r][blk * 16];
        // All 32 lanes of every warp execute `__shfl_sync` unconditionally (zero lane divergence!)
        uint8_t sc_u8 = (r < cnt_tot) ? (uint8_t)((s_bs[r][sub] >> (blk * 8)) & 0xFFu) : 0u;
        uint32_t sc2 = ink2_e4m3_to_bf16x2_splat(sc_u8);
        uint2 nibs = (r < cnt_tot)
            ? *(const uint2*)&s_bq[r][sub * 32 + blk * 8]
            : make_uint2(0u, 0u);
        uint4 o0, o1;
        o0.x = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)(nibs.x & 0xFFu), lut_u16, sc2);
        o0.y = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((nibs.x >> 8) & 0xFFu), lut_u16, sc2);
        o0.z = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((nibs.x >> 16) & 0xFFu), lut_u16, sc2);
        o0.w = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)(nibs.x >> 24), lut_u16, sc2);
        o1.x = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)(nibs.y & 0xFFu), lut_u16, sc2);
        o1.y = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((nibs.y >> 8) & 0xFFu), lut_u16, sc2);
        o1.z = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((nibs.y >> 16) & 0xFFu), lut_u16, sc2);
        o1.w = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)(nibs.y >> 24), lut_u16, sc2);
        *(uint4*)(dst + 0) = o0;
        *(uint4*)(dst + 8) = o1;
    }
}

// Pure `154.1 TFLOPS` `HMMA.16816.F32.BF16` compute across `sb = 0..n_sb` using cooperative `s_x_bf[64][72]`!
// Unpacks each `k=16` slice `sub_k = 0..3` of `A` into 4 BF16 regs ONCE, then runs pure `ldmatrix + HMMA` across all `sb`!
LF_DEV void ink2_nvfp4_stage64_hmma_bf16(
    float (&d)[8][4],
    const uint32_t (&ra)[4],
    uint32_t sfa,
    const bf16_t (&s_x_bf)[64][72],
    int n_sb,
    int lane,
    int g,
    int t0,
    uint32_t lut_u16
) {
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1);
    int b_r = lane & 7;
    int b_c8 = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int sub_k = 0; sub_k < 4; ++sub_k) {
        uint32_t sc_m0 = ink2_e4m3_to_bf16x2_splat((uint8_t)((sfa_m0 >> (8 * sub_k)) & 0xFFu));
        uint32_t sc_m1 = ink2_e4m3_to_bf16x2_splat((uint8_t)((sfa_m1 >> (8 * sub_k)) & 0xFFu));
        int v2 = sub_k >> 1;
        int src_lo = (g << 2) | ((sub_k & 1) * 2 + 0);
        int src_hi = src_lo | 1;
        uint32_t w0_lo = __shfl_sync(0xffffffffu, v2 ? ra[2] : ra[0], src_lo);
        uint32_t w1_lo = __shfl_sync(0xffffffffu, v2 ? ra[3] : ra[1], src_lo);
        uint32_t w0_hi = __shfl_sync(0xffffffffu, v2 ? ra[2] : ra[0], src_hi);
        uint32_t w1_hi = __shfl_sync(0xffffffffu, v2 ? ra[3] : ra[1], src_hi);
        int bsh = t0 * 8;
        uint32_t ha[4];
        ha[0] = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((w0_lo >> bsh) & 0xFFu), lut_u16, sc_m0);
        ha[1] = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((w1_lo >> bsh) & 0xFFu), lut_u16, sc_m1);
        ha[2] = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((w0_hi >> bsh) & 0xFFu), lut_u16, sc_m0);
        ha[3] = ink2_e2m1x2_to_bf16x2_scaled((uint8_t)((w1_hi >> bsh) & 0xFFu), lut_u16, sc_m1);
        int k_col = sub_k * 16 + b_c8;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            if (sb < n_sb) {
                uint32_t b0, b1;
                uint32_t sa = lf_smem_u32(&s_x_bf[sb * 8 + b_r][k_col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(sa));
                ink2_hmma_bf16_16816(d[sb], ha, b0, b1);
            }
        }
    }
}
#endif

// ink2_mma_mxfp8_m16n8k32 is defined in inkling2_common.cuh.
#if LF_ARCH >= 800 && LF_ARCH < 1200
LF_DEV void ink2_hmma_16816_f16(float (&d)[4], const uint32_t (&ha)[4], uint32_t hb0, uint32_t hb1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ha[0]), "r"(ha[1]), "r"(ha[2]), "r"(ha[3]), "r"(hb0), "r"(hb1)
    );
}

struct Ink2Mxfp8PreA {
    uint32_t ha_lo[4];
    uint32_t ha_hi[4];
    float sa0;
    float sa1;
};

LF_DEV void ink2_prep_mxfp8_a(Ink2Mxfp8PreA& pa, const uint32_t (&ra)[4], uint32_t sfa) {
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;
    uint8_t sfa_u0 = (uint8_t)(__shfl_sync(0xffffffffu, sfa, g << 2) & 0xffu);
    uint8_t sfa_u1 = (uint8_t)(__shfl_sync(0xffffffffu, sfa, (g << 2) | 1) & 0xffu);
    pa.sa0 = (sfa_u0 == 0u) ? 0.f : lf_e8m0_value(sfa_u0);
    pa.sa1 = (sfa_u1 == 0u) ? 0.f : lf_e8m0_value(sfa_u1);
    int src0 = (g << 2) | (t0 >> 1);
    int src1 = (g << 2) | (2 + (t0 >> 1));
    pa.ha_lo[0] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[0], src0) >> sh));
    pa.ha_lo[1] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[1], src0) >> sh));
    pa.ha_lo[2] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[0], src1) >> sh));
    pa.ha_lo[3] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[1], src1) >> sh));
    pa.ha_hi[0] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[2], src0) >> sh));
    pa.ha_hi[1] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[3], src0) >> sh));
    pa.ha_hi[2] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[2], src1) >> sh));
    pa.ha_hi[3] = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, ra[3], src1) >> sh));
}

LF_DEV void ink2_mma_mxfp8_pre_a_smem_b(
    float (&d)[4],
    const Ink2Mxfp8PreA& pa,
    const uint8_t* b_row_g,
    uint8_t sfb_u0,
    uint8_t sfb_u1,
    int t0
) {
    float sb0 = (sfb_u0 == 0u) ? 0.f : lf_e8m0_value(sfb_u0);
    float sb1 = (sfb_u1 == 0u) ? 0.f : lf_e8m0_value(sfb_u1);
    uint32_t hb0 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)(b_row_g + 2 * t0));
    uint32_t hb1 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)(b_row_g + 8 + 2 * t0));
    uint32_t hb2 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)(b_row_g + 16 + 2 * t0));
    uint32_t hb3 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)(b_row_g + 24 + 2 * t0));
    float raw[4] = {0.f, 0.f, 0.f, 0.f};
    ink2_hmma_16816_f16(raw, pa.ha_lo, hb0, hb1);
    ink2_hmma_16816_f16(raw, pa.ha_hi, hb2, hb3);
    d[0] = fmaf(pa.sa0 * sb0, raw[0], d[0]);
    d[1] = fmaf(pa.sa0 * sb1, raw[1], d[1]);
    d[2] = fmaf(pa.sa1 * sb0, raw[2], d[2]);
    d[3] = fmaf(pa.sa1 * sb1, raw[3], d[3]);
}

LF_DEV void ink2_mma_mxfp8_pre_a_reg_b(
    float (&d)[4],
    const Ink2Mxfp8PreA& pa,
    const uint32_t (&rb)[2],
    uint32_t sfb
) {
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;
    uint8_t sfb_u0 = (uint8_t)(__shfl_sync(0xffffffffu, sfb, (2 * t0) << 2) & 0xffu);
    uint8_t sfb_u1 = (uint8_t)(__shfl_sync(0xffffffffu, sfb, (2 * t0 + 1) << 2) & 0xffu);
    float sb0 = (sfb_u0 == 0u) ? 0.f : lf_e8m0_value(sfb_u0);
    float sb1 = (sfb_u1 == 0u) ? 0.f : lf_e8m0_value(sfb_u1);
    int src0 = (g << 2) | (t0 >> 1);
    int src1 = (g << 2) | (2 + (t0 >> 1));
    uint32_t hb0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, rb[0], src0) >> sh));
    uint32_t hb1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, rb[0], src1) >> sh));
    uint32_t hb2 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, rb[1], src0) >> sh));
    uint32_t hb3 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, rb[1], src1) >> sh));
    float raw[4] = {0.f, 0.f, 0.f, 0.f};
    ink2_hmma_16816_f16(raw, pa.ha_lo, hb0, hb1);
    ink2_hmma_16816_f16(raw, pa.ha_hi, hb2, hb3);
    d[0] = fmaf(pa.sa0 * sb0, raw[0], d[0]);
    d[1] = fmaf(pa.sa0 * sb1, raw[1], d[1]);
    d[2] = fmaf(pa.sa1 * sb0, raw[2], d[2]);
    d[3] = fmaf(pa.sa1 * sb1, raw[3], d[3]);
}
#endif

// Load NVFP4 MMA weight & scale tile (either warp-coalesced repacked `(a._pad & 1) != 0` or raw row-major).
LF_DEV void ink2_load_nvfp4_w_mma(
    uint32_t (&ra)[4],
    uint32_t& sfa,
    const uint8_t* w_exp,
    const uint8_t* ws_exp,
    int m_tile,
    int ks,
    int k64_steps,
    int K,
    int lane,
    int g,
    int t0,
    int m_sf,
    bool repacked
) {
    if (repacked) {
        int64_t tile_idx = (int64_t)(m_tile >> 4) * k64_steps + ks;
        uint4 q = __ldg(((const uint4*)w_exp) + tile_idx * 32 + lane);
        ra[0] = q.x;
        ra[1] = q.y;
        ra[2] = q.z;
        ra[3] = q.w;
        sfa = __ldg(((const uint32_t*)ws_exp) + tile_idx * 16 + m_sf);
    } else {
        const uint8_t* wr0 = w_exp + (int64_t)(m_tile + g) * (K / 2) + ks * 32;
        const uint8_t* wr1 = w_exp + (int64_t)(m_tile + g + 8) * (K / 2) + ks * 32;
        ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
        ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
        ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        sfa = __ldg((const uint32_t*)(ws_exp + (int64_t)(m_tile + m_sf) * (K / 16) + ks * 4));
    }
}

// Load MXFP8 MMA weight & scale tile (either warp-coalesced repacked `(a._pad & 1) != 0` or raw row-major).
LF_DEV void ink2_load_mxfp8_w_mma(
    uint32_t (&ra)[4],
    uint32_t& sfa,
    const uint8_t* w_exp,
    const uint8_t* ws_exp,
    int m_tile,
    int ks,
    int k32_steps,
    int K,
    int lane,
    int g,
    int t0,
    int m_sf,
    bool repacked
) {
    if (repacked) {
        int64_t tile_idx = (int64_t)(m_tile >> 4) * k32_steps + ks;
        uint4 q = __ldg(((const uint4*)w_exp) + tile_idx * 32 + lane);
        ra[0] = q.x;
        ra[1] = q.y;
        ra[2] = q.z;
        ra[3] = q.w;
        int64_t pair_idx = (int64_t)(m_tile >> 4) * (k32_steps >> 1) + (ks >> 1);
        uint16_t sp = __ldg(((const uint16_t*)ws_exp) + pair_idx * 16 + m_sf);
        sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
    } else {
        const uint8_t* wr0 = w_exp + (int64_t)(m_tile + g) * K + ks * 32;
        const uint8_t* wr1 = w_exp + (int64_t)(m_tile + g + 8) * K + ks * 32;
        ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
        ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
        ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        sfa = (uint32_t)__ldg(ws_exp + (int64_t)(m_tile + m_sf) * k32_steps + ks);
    }
}

// Repack `[n_experts, rows, row_bytes]` (`rows % 16 == 0, row_bytes % 32 == 0`) into
// warp-coalesced `[n_experts, rows / 16, row_bytes / 32, 32] uint4` MMA tiles (`grid = [(rows/16)*(row_bytes/32), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_moe_codes_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_steps = a.row_bytes >> 5;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * k_steps || lane >= 32) return;

    int mt = tile_idx / k_steps;
    int ks = tile_idx % k_steps;
    int m_tile = mt << 4;
    int g = lane >> 2;
    int t0 = lane & 3;
    const uint8_t* exp_base = a.src + (int64_t)eid * a.rows * a.row_bytes;
    const uint8_t* wr0 = exp_base + (int64_t)(m_tile + g) * a.row_bytes + ks * 32;
    const uint8_t* wr1 = exp_base + (int64_t)(m_tile + g + 8) * a.row_bytes + ks * 32;
    uint4 out_q = make_uint4(
        *(const uint32_t*)(wr0 + t0 * 4),
        *(const uint32_t*)(wr1 + t0 * 4),
        *(const uint32_t*)(wr0 + 16 + t0 * 4),
        *(const uint32_t*)(wr1 + 16 + t0 * 4)
    );
    ((uint4*)a.dst)[((int64_t)eid * m_tiles * k_steps + tile_idx) * 32 + lane] = out_q;
}

// Repack NVFP4 scales `[n_experts, rows, scale_cols]` (`rows % 16 == 0, scale_cols % 4 == 0`) into
// `[n_experts, rows / 16, scale_cols / 4, 16] uint32_t` (`grid = [(rows/16)*(scale_cols/4), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_nvfp4_scales_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_steps = a.row_bytes >> 2;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * k_steps || tid >= 16) return;

    int mt = tile_idx / k_steps;
    int ks = tile_idx % k_steps;
    int r = (mt << 4) + tid;
    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + ks * 4;
    ((uint32_t*)a.dst)[((int64_t)eid * m_tiles * k_steps + tile_idx) * 16 + tid] = *(const uint32_t*)src_p;
}

// Repack MXFP8 scales `[n_experts, rows, scale_cols]` (`rows % 16 == 0, scale_cols % 2 == 0`) into
// `[n_experts, rows / 16, scale_cols / 2, 16] uint16_t` (`grid = [(rows/16)*(scale_cols/2), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_mxfp8_scales_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_pairs = a.row_bytes >> 1;
    int pair_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || pair_idx >= m_tiles * k_pairs || tid >= 16) return;

    int mt = pair_idx / k_pairs;
    int kp = pair_idx % k_pairs;
    int r = (mt << 4) + tid;
    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + kp * 2;
    ((uint16_t*)a.dst)[((int64_t)eid * m_tiles * k_pairs + pair_idx) * 16 + tid] = *(const uint16_t*)src_p;
}

LF_KERNEL(ink2_route_topk8, Ink2RouteArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_sel[512];
    __shared__ float s_log[512];

    const float* lf = (const float*)a.logits + (int64_t)tok * a.n_experts;
    const bf16_t* lb = (const bf16_t*)a.logits + (int64_t)tok * a.n_experts;
    const bool softmax_route = (a.logits_is_bf16 & 2) != 0;
    const bool is_bf16 = (a.logits_is_bf16 & 1) != 0;
    if (!softmax_route && a.n_experts <= 128 && blockDim.x >= 32) {
        if (threadIdx.x < 32) {
            int lane = threadIdx.x;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            float r_sel[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
            float r_log[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int e = lane + 32 * q;
                if (e < a.n_experts) {
                    float l = a.logits_is_bf16 ? lf_bf(lb[e]) : lf[e];
                    r_log[q] = l;
                    r_sel[q] = 1.f / (1.f + expf(-l)) + (a.bias ? a.bias[e] : 0.f);
                }
            }
            float lps[16];
            float max_lp = -FLT_MAX;
            for (int k = 0; k < a.top_k; ++k) {
                float best_s = -FLT_MAX;
                int best_e = INT32_MAX;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int e = lane + 32 * q;
                    if (r_sel[q] > best_s || (r_sel[q] == best_s && e < best_e)) {
                        best_s = r_sel[q];
                        best_e = e;
                    }
                }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                    int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                    if (os > best_s || (os == best_s && oe < best_e)) {
                        best_s = os;
                        best_e = oe;
                    }
                }
                int win_lane = best_e & 31;
                int win_q = best_e >> 5;
                float my_log = (win_q == 0) ? r_log[0] : (win_q == 1 ? r_log[1] : (win_q == 2 ? r_log[2] : r_log[3]));
                float x = __shfl_sync(0xffffffffu, my_log, win_lane);
                float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                lps[k] = lp;
                max_lp = fmaxf(max_lp, lp);
                if (lane == 0) out_i[k] = best_e;
                if (lane == win_lane) {
                    if (win_q == 0) r_sel[0] = -FLT_MAX;
                    else if (win_q == 1) r_sel[1] = -FLT_MAX;
                    else if (win_q == 2) r_sel[2] = -FLT_MAX;
                    else r_sel[3] = -FLT_MAX;
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.top_k; ++k) {
                    lps[k] = expf(lps[k] - max_lp);
                    sum += lps[k];
                }
                float inv = a.route_scale / sum;
                for (int k = 0; k < a.top_k; ++k) {
                    out_w[k] = lps[k] * inv;
                }
            }
        }
        return;
    }

    for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) {
        float l = is_bf16 ? lf_bf(lb[e]) : lf[e];
        s_log[e] = l;
        if (softmax_route) {
            s_sel[e] = l + (a.bias ? a.bias[e] : 0.f);
        } else {
            float sig = 1.f / (1.f + expf(-l));
            s_sel[e] = sig + (a.bias ? a.bias[e] : 0.f);
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
        float* out_w = a.out_weights + (int64_t)tok * a.top_k;
        float lps[16];
        float max_lp = -FLT_MAX;
        for (int k = 0; k < a.top_k; ++k) {
            float best_s = -FLT_MAX;
            int best_e = INT32_MAX;
            for (int e = lane; e < a.n_experts; e += 32) {
                float sv = s_sel[e];
                if (sv > best_s || (sv == best_s && e < best_e)) {
                    best_s = sv;
                    best_e = e;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            float x = s_log[best_e];
            float lp = softmax_route ? x : (fminf(x, 0.f) - log1pf(expf(-fabsf(x))));
            lps[k] = lp;
            max_lp = fmaxf(max_lp, lp);
            if (lane == 0) {
                out_i[k] = best_e;
                s_sel[best_e] = -FLT_MAX;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                lps[k] = expf(lps[k] - max_lp);
                sum += lps[k];
            }
            float inv = a.route_scale / sum;
            for (int k = 0; k < a.top_k; ++k) {
                out_w[k] = lps[k] * inv;
            }
        }
    }
}

LF_KERNEL(ink2_moe_build_offsets, Ink2MoeBuildOffsetsArgs) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.total_pairs; i += blockDim.x) {
        int e = a.ids[i];
        if (e >= 0 && e < a.n_experts) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int running = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int e = base_e + lane;
            int cnt = (e < a.n_experts) ? s_counts[e] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (e < a.n_experts) {
                a.expert_offsets[e] = excl;
                s_cursor[e] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) {
            a.expert_offsets[a.n_experts] = running;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.total_pairs; i += blockDim.x) {
        int e = a.ids[i];
        if (e >= 0 && e < a.n_experts) {
            int pos = atomicAdd(&s_cursor[e], 1);
            a.dst2src[pos] = i;
        }
    }
}

LF_KERNEL(ink2_nvfp4_quant_x, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int row = blockIdx.x;
    if (row >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    __shared__ float s_scales[3];
    const bf16_t* src = a.x + (int64_t)row * a.hidden;

    float lmax = 0.f;
    if ((a.hidden & 7) == 0) {
        const uint4* s8 = (const uint4*)src;
        int n8 = a.hidden >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            uint4 u = s8[i];
            const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
        }
    }
    float amax = ink2_block_max(lmax, s_red);
    if (threadIdx.x == 0) {
        a.x_amax[row] = amax;
        if (amax > 0.f) {
            float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
            s_scales[0] = enc;
            s_scales[1] = __fdiv_rn(1.f, enc);
            s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
        }
    }
    __syncthreads();

    float enc = s_scales[0], dec = s_scales[1], out_s = s_scales[2];
    int n_blks = a.hidden / 16;
    uint64_t* dst_p = (uint64_t*)(a.x_q + (int64_t)row * (a.hidden / 2));
    uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[16];
        const uint4* blk8 = (const uint4*)(src + b * 16);
        uint4 u0 = blk8[0], u1 = blk8[1];
        const bf16_t* b0 = (const bf16_t*)&u0;
        const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = lf_bf(b0[i]);
            v[8 + i] = lf_bf(b1[i]);
        }
        uint64_t p64;
        uint8_t sc;
        ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
        dst_p[b] = p64;
        dst_s[b] = sc;
    }
    lf_pdl_launch();
}

// Grouped SM120 NVFP4 W13 + capped-SwiGLU + mid NVFP4 quantization:
// Grid: `(num_m_tiles, n_experts, 1)` or 1D over `(expert, n8_batch)`?
// Since `expert_offsets` is on device (CUDA Graph safe!), we launch a persistent/grid-stride pool of CTAs:
// Block = 128 threads (4 warps). Each CTA loops over `(expert, n8_batch)` work items dynamically from `expert_offsets`!
LF_KERNEL(ink2_nvfp4_w13_swiglu, Ink2MoeNvfp4Args) {
    __shared__ int32_t s_off[513];
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    // Prefill (`a.tokens > 16`) groups 32 tokens (4 × N=8 MMA tiles) per CTA so each expert weight tile
    union SmemU {
        struct {
            uint8_t bq[2][64][80];
            uint32_t bs[2][64][2];
            uint4 rw[2][2][4][32];
            uint32_t rs[2][2][4][16];
            int32_t tok[64];
#if LF_ARCH >= 800 && LF_ARCH < 1200
            __align__(16) bf16_t x_bf[64][72];
#endif
        } pf;
        struct {
            uint4 rw[4][4][32];
            uint32_t rs[4][4][16];
        } rg;
    };
    __shared__ __align__(16) SmemU smu;
    auto& s_bq = smu.pf.bq;
    auto& s_bs = smu.pf.bs;
    auto& s_tok = smu.pf.tok;
    auto& s_rw = smu.rg.rw;
    auto& s_rs = smu.rg.rs;

    bool stage64 = (a.tokens > 16) && ((a.hidden & 127) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        int cnt = s_off[e + 1] - s_off[e];
        total_batches += (cnt + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.hidden;
    int M_total = 2 * a.inter; // interleaved (gate, up)
    int k64_steps = K / 64;
    float rcp13 = 1.f / (1536.f * a.w13_denom[0]);
    const uint32_t zero_u32 = 0u;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * (K / 2);
        const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * (K / 16);
        const bool qwen4_moe = (a._pad & 4) != 0;
        float w_amax = qwen4_moe ? a.w13_amax[2 * eid] : a.w13_amax[eid];
        float w_amax_u = qwen4_moe ? a.w13_amax[2 * eid + 1] : w_amax;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int my_tok = my_pid / a.top_k;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            float outer0 = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax * rcp13) : 0.f;
            float outer1 = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax * rcp13) : 0.f;
            float outer0_u = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax_u * rcp13) : 0.f;
            float outer1_u = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax_u * rcp13) : 0.f;
            float gamma0 = qwen4_moe ? 1.f : ((2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f);
            float gamma1 = qwen4_moe ? 1.f : ((2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f);
            const uint8_t* my_xr = a.x_q + (int64_t)my_tok * (K / 2);
            const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * (K / 16);

            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#if LF_ARCH >= 800
                if (repacked && k64_steps > 0) {
                    const uint64_t ev_pol = ink2_evict_first_policy();
                    int64_t tile_base = (int64_t)(m_tile >> 4) * k64_steps;
                    auto issue_stage = [&](int ks_i) {
                        int st = ks_i & 3;
                        int64_t ti = tile_base + ks_i;
                        ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                        if (lane < 4) {
                            ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                        }
                        asm volatile("cp.async.commit_group;\n");
                    };
                    int prime = min(3, k64_steps);
                    for (int p = 0; p < prime; ++p) issue_stage(p);
                    for (int ks = 0; ks < k64_steps; ++ks) {
                        if (ks + 3 < k64_steps) {
                            issue_stage(ks + 3);
                            asm volatile("cp.async.wait_group 3;\n");
                        } else {
                            int rem_g = (k64_steps - 1) - ks;
                            if (rem_g == 2) {
                                asm volatile("cp.async.wait_group 2;\n");
                            } else if (rem_g == 1) {
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                asm volatile("cp.async.wait_group 0;\n");
                            }
                        }
                        __syncwarp();
                        int st = ks & 3;
                        uint4 q = s_rw[wid][st][lane];
                        uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                        uint32_t sfa = s_rs[wid][st][m_sf];
                        __syncwarp();
                        uint32_t rb[2] = {zero_u32, zero_u32};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = __ldg((const uint32_t*)(my_xs + ks * 4));
                        }
                        ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                    }
                } else
#endif
                {
#pragma unroll 4
                    for (int ks = 0; ks < k64_steps; ++ks) {
                        uint32_t ra[4];
                        uint32_t sfa;
                        ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                        uint32_t rb[2] = {zero_u32, zero_u32};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = __ldg((const uint32_t*)(my_xs + ks * 4));
                        }
                        ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                    }
                }
                float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
                float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
                float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
                float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
                if ((g & 1) == 0) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    if (2 * t0 < cnt) {
                        float g0 = lf_rbf(lf_rbf(d[0]) * outer0);
                        float u0 = lf_rbf(lf_rbf(partner0) * outer0_u);
                        a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c0] =
                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma0, a.gate_cap, a.up_cap));
                        float g1 = lf_rbf(lf_rbf(d[2]) * outer0);
                        float u1 = lf_rbf(lf_rbf(partner2) * outer0_u);
                        a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c1] =
                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma0, a.gate_cap, a.up_cap));
                    }
                    if (2 * t0 + 1 < cnt) {
                        float g0 = lf_rbf(lf_rbf(d[1]) * outer1);
                        float u0 = lf_rbf(lf_rbf(partner1) * outer1_u);
                        a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c0] =
                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma1, a.gate_cap, a.up_cap));
                        float g1 = lf_rbf(lf_rbf(d[3]) * outer1);
                        float u1 = lf_rbf(lf_rbf(partner3) * outer1_u);
                        a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c1] =
                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma1, a.gate_cap, a.up_cap));
                    }
                }
            }
            if (stage64) __syncthreads();
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                int p = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
                s_tok[tid] = p / a.top_k;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
                const uint64_t ev_pol = ink2_evict_first_policy();
                const int n_pairs_k = k64_steps >> 1;

                auto issue_pf_pair = [&](int st, int ks0) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        void* dst = &s_bq[st][r][c16];
#if LF_ARCH >= 800
                        int tok_safe = (r < cnt_tot) ? s_tok[r] : 0;
                        const void* gx = a.x_q + (int64_t)tok_safe * (K / 2) + ks0 * 32 + c16;
                        int sz = (r < cnt_tot) ? 16 : 0;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(lf_smem_u32(dst)), "l"(gx), "r"(sz) : "memory");
#else
                        *(uint4*)dst = (r < cnt_tot)
                            ? __ldg((const uint4*)(a.x_q + (int64_t)s_tok[r] * (K / 2) + ks0 * 32 + c16))
                            : make_uint4(0, 0, 0, 0);
#endif
                    }
                    if (tid < 64) {
#if LF_ARCH >= 800
                        int tok_safe = (tid < cnt_tot) ? s_tok[tid] : 0;
                        const void* gxs = a.x_scale + (int64_t)tok_safe * (K / 16) + ks0 * 4;
                        int sz8 = (tid < cnt_tot) ? 8 : 0;
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                                     :: "r"(lf_smem_u32(&s_bs[st][tid][0])), "l"(gxs), "r"(sz8) : "memory");
#else
                        if (tid < cnt_tot) {
                            uint2 su = __ldg((const uint2*)(a.x_scale + (int64_t)s_tok[tid] * (K / 16) + ks0 * 4));
                            s_bs[st][tid][0] = su.x;
                            s_bs[st][tid][1] = su.y;
                        } else {
                            s_bs[st][tid][0] = 0u;
                            s_bs[st][tid][1] = 0u;
                        }
#endif
                    }
                    if (repacked && valid_m) {
                        int64_t tile_base = (int64_t)(m_tile >> 4) * k64_steps;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int64_t ti = tile_base + ks0 + sub;
                            ink2_cp_async16_evict(&smu.pf.rw[st][sub][wid][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                            if (lane < 4) {
                                ink2_cp_async16_evict(&smu.pf.rs[st][sub][wid][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                            }
                        }
                    }
                    lf_cp_async_commit();
                };

                if (n_pairs_k > 0) issue_pf_pair(0, 0);
                for (int step = 0; step < n_pairs_k; ++step) {
                    int cur = step & 1;
                    if (step + 1 < n_pairs_k) {
                        issue_pf_pair(cur ^ 1, (step + 1) * 2);
                        lf_cp_async_wait<1>();
                    } else {
                        lf_cp_async_wait<0>();
                    }
                    __syncthreads();

#if LF_ARCH >= 800 && LF_ARCH < 1200
                    {
                        uint32_t lut_u16 = ink2_init_e2m1_bf16_lut(lane);
                        int ks0 = step * 2;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            ink2_unpack_nvfp4_smem_x_bf16(smu.pf.x_bf, s_bq[cur], s_bs[cur], sub, cnt_tot, tid, lut_u16);
                            __syncthreads();
                            if (valid_m) {
                                uint32_t ra[4];
                                uint32_t sfa;
                                if (repacked) {
                                    uint4 q = smu.pf.rw[cur][sub][wid][lane];
                                    ra[0] = q.x; ra[1] = q.y; ra[2] = q.z; ra[3] = q.w;
                                    sfa = smu.pf.rs[cur][sub][wid][m_sf];
                                } else {
                                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks0 + sub, k64_steps, K, lane, g, t0, m_sf, repacked);
                                }
                                ink2_nvfp4_stage64_hmma_bf16(d, ra, sfa, smu.pf.x_bf, n_sb, lane, g, t0, lut_u16);
                            }
                            __syncthreads();
                        }
                    }
#else
                    if (valid_m) {
                        int ks0 = step * 2;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            uint32_t ra[4];
                            uint32_t sfa;
                            if (repacked) {
                                uint4 q = smu.pf.rw[cur][sub][wid][lane];
                                ra[0] = q.x; ra[1] = q.y; ra[2] = q.z; ra[3] = q.w;
                                sfa = smu.pf.rs[cur][sub][wid][m_sf];
                            } else {
                                ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks0 + sub, k64_steps, K, lane, g, t0, m_sf, repacked);
                            }
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[cur][r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[cur][r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = s_bs[cur][r][sub];
                                    ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
#endif
                }

                if (valid_m) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        if (sb < n_sb) {
                            int cnt = min(8, cnt_tot - sb * 8);
                            float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                            float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                            float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                            float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                            if ((g & 1) == 0) {
#pragma unroll
                                for (int col_off = 0; col_off < 2; ++col_off) {
                                    int n = 2 * t0 + col_off;
                                    if (n < cnt) {
                                        int pid = a.dst2src[base_pos + sb * 8 + n];
                                        int tok_i = pid / a.top_k;
                                        float outer = a.x_amax[tok_i] * w_amax * rcp13;
                                        float outer_u = a.x_amax[tok_i] * w_amax_u * rcp13;
                                        float gamma = qwen4_moe ? 1.f : a.weights[pid];
                                        float g0 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer);
                                        float u0 = lf_rbf(lf_rbf(col_off == 0 ? partner0 : partner1) * outer_u);
                                        a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                        float g1 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer);
                                        float u1 = lf_rbf(lf_rbf(col_off == 0 ? partner2 : partner3) * outer_u);
                                        a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_tok[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                int p = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
                my_tok[sb] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {zero_u32, zero_u32};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* xr = a.x_q + (int64_t)my_tok[sb] * (K / 2) + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                                sfb = __ldg((const uint32_t*)(a.x_scale + (int64_t)my_tok[sb] * (K / 16) + ks * 4));
                            }
                            ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    if (sb < n_sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                        float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                        float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                        float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                        if ((g & 1) == 0) {
#pragma unroll
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = a.dst2src[base_pos + sb * 8 + n];
                                    int tid = pid / a.top_k;
                                    float outer = a.x_amax[tid] * w_amax * rcp13;
                                    float outer_u = a.x_amax[tid] * w_amax_u * rcp13;
                                    float gamma = qwen4_moe ? 1.f : a.weights[pid];
                                    float g0 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer);
                                    float u0 = lf_rbf(lf_rbf(col_off == 0 ? partner0 : partner1) * outer_u);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                        lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                    float g1 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer);
                                    float u1 = lf_rbf(lf_rbf(col_off == 0 ? partner2 : partner3) * outer_u);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                        lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_nvfp4_quant_mid, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int pid = blockIdx.x;
    int total = a.tokens * a.top_k;
    if (pid >= total) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    __shared__ float s_scales[3];
    const bf16_t* src = a.mid_bf16 + (int64_t)pid * a.inter;
    const int tid = (int)threadIdx.x;

    // Fast single-pass register-resident path for `inter == 1152` (`72` blocks of 16 BF16s, `tid < 72` holds its block in regs!)
    if (a.inter == 1152 && blockDim.x >= 72) {
        float v[16];
        float lmax = 0.f;
        if (tid < 72) {
            const uint4* blk8 = (const uint4*)(src + tid * 16);
            uint4 u0 = __ldg(blk8);
            uint4 u1 = __ldg(blk8 + 1);
            const bf16_t* b0 = (const bf16_t*)&u0;
            const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = lf_bf(b0[i]);
                v[8 + i] = lf_bf(b1[i]);
                lmax = fmaxf(lmax, fmaxf(fabsf(v[i]), fabsf(v[8 + i])));
            }
        }
        float amax = ink2_block_max(lmax, s_red);
        if (tid == 0) {
            a.mid_amax[pid] = amax;
            if (amax > 0.f) {
                float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                s_scales[0] = enc;
                s_scales[1] = __fdiv_rn(1.f, enc);
                s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
            } else {
                s_scales[0] = 0.f;
                s_scales[1] = 0.f;
                s_scales[2] = 0.f;
            }
        }
        __syncthreads();
        lf_pdl_launch();
        if (tid < 72) {
            uint64_t p64;
            uint8_t sc;
            ink2_quant_nvfp4_blk16_hoisted(v, amax, s_scales[0], s_scales[1], s_scales[2], p64, sc);
            ((uint64_t*)(a.mid_q + (int64_t)pid * 576))[tid] = p64;
            (a.mid_scale + (int64_t)pid * 72)[tid] = sc;
        }
        return;
    }

    float lmax = 0.f;
    if ((a.inter & 7) == 0) {
        const uint4* s8 = (const uint4*)src;
        int n8 = a.inter >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            uint4 u = s8[i];
            const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
        }
    } else {
        for (int c = threadIdx.x; c < a.inter; c += blockDim.x) {
            lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
        }
    }
    float amax = ink2_block_max(lmax, s_red);
    if (threadIdx.x == 0) {
        a.mid_amax[pid] = amax;
        if (amax > 0.f) {
            float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
            s_scales[0] = enc;
            s_scales[1] = __fdiv_rn(1.f, enc);
            s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
        } else {
            s_scales[0] = 0.f;
            s_scales[1] = 0.f;
            s_scales[2] = 0.f;
        }
    }
    __syncthreads();

    float enc = s_scales[0], dec = s_scales[1], out_s = s_scales[2];
    int n_blks = a.inter / 16;
    uint64_t* dst_p = (uint64_t*)(a.mid_q + (int64_t)pid * (a.inter / 2));
    uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[16];
        const uint4* blk8 = (const uint4*)(src + b * 16);
        uint4 u0 = blk8[0], u1 = blk8[1];
        const bf16_t* b0 = (const bf16_t*)&u0;
        const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = lf_bf(b0[i]);
            v[8 + i] = lf_bf(b1[i]);
        }
        uint64_t p64;
        uint8_t sc;
        ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
        dst_p[b] = p64;
        dst_s[b] = sc;
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_nvfp4_w2, Ink2MoeNvfp4Args) {
    __shared__ int32_t s_off[513];
    union SmemU {
        struct {
            uint8_t bq[2][64][80];
            uint32_t bs[2][64][2];
            uint4 rw[2][2][4][32];
            uint32_t rs[2][2][4][16];
            int32_t pid[64];
#if LF_ARCH >= 800 && LF_ARCH < 1200
            __align__(16) bf16_t x_bf[64][72];
#endif
        } pf;
        struct {
            uint4 rw[4][4][32];
            uint32_t rs[4][4][16];
        } rg;
    };
    __shared__ __align__(16) SmemU smu;
    auto& s_bq = smu.pf.bq;
    auto& s_bs = smu.pf.bs;
    auto& s_pid = smu.pf.pid;
    auto& s_rw = smu.rg.rw;
    auto& s_rs = smu.rg.rs;
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.inter & 127) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.inter;
    int M_total = a.hidden;
    int k64_steps = K / 64;
    float rcp2 = 1.f / (1536.f * a.w2_denom[0]);
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * (K / 2);
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * (K / 16);
        float w_amax = a.w2_amax[eid];
        const bool qwen4_moe = (a._pad & 4) != 0;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            float outer0 = (2 * t0 < cnt) ? (a.mid_amax[ep_pid0] * w_amax * rcp2 * (qwen4_moe ? a.weights[ep_pid0] : 1.f)) : 0.f;
            float outer1 = (2 * t0 + 1 < cnt) ? (a.mid_amax[ep_pid1] * w_amax * rcp2 * (qwen4_moe ? a.weights[ep_pid1] : 1.f)) : 0.f;
            const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * (K / 2);
            const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * (K / 16);

            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#if LF_ARCH >= 800
                if (repacked && k64_steps > 0) {
                    const uint64_t ev_pol = ink2_evict_first_policy();
                    int64_t tile_base = (int64_t)(m_tile >> 4) * k64_steps;
                    auto issue_stage = [&](int ks_i) {
                        int st = ks_i & 3;
                        int64_t ti = tile_base + ks_i;
                        ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                        if (lane < 4) {
                            ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                        }
                        asm volatile("cp.async.commit_group;\n");
                    };
                    int prime = min(3, k64_steps);
                    for (int p = 0; p < prime; ++p) issue_stage(p);
                    for (int ks = 0; ks < k64_steps; ++ks) {
                        if (ks + 3 < k64_steps) {
                            issue_stage(ks + 3);
                            asm volatile("cp.async.wait_group 3;\n");
                        } else {
                            int rem_g = (k64_steps - 1) - ks;
                            if (rem_g == 2) {
                                asm volatile("cp.async.wait_group 2;\n");
                            } else if (rem_g == 1) {
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                asm volatile("cp.async.wait_group 0;\n");
                            }
                        }
                        __syncwarp();
                        int st = ks & 3;
                        uint4 q = s_rw[wid][st][lane];
                        uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                        uint32_t sfa = s_rs[wid][st][m_sf];
                        __syncwarp();
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* mr = my_mr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                            sfb = __ldg((const uint32_t*)(my_ms + ks * 4));
                        }
                        ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                    }
                } else
#endif
                {
#pragma unroll 4
                    for (int ks = 0; ks < k64_steps; ++ks) {
                        uint32_t ra[4];
                        uint32_t sfa;
                        ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* mr = my_mr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                            sfb = __ldg((const uint32_t*)(my_ms + ks * 4));
                        }
                        ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                    }
                }
                if (2 * t0 < cnt) {
                    a.partials[(int64_t)ep_pid0 * M_total + m_tile + g] = lf_rbf(d[0]) * outer0;
                    a.partials[(int64_t)ep_pid0 * M_total + m_tile + g + 8] = lf_rbf(d[2]) * outer0;
                }
                if (2 * t0 + 1 < cnt) {
                    a.partials[(int64_t)ep_pid1 * M_total + m_tile + g] = lf_rbf(d[1]) * outer1;
                    a.partials[(int64_t)ep_pid1 * M_total + m_tile + g + 8] = lf_rbf(d[3]) * outer1;
                }
            }
            if (stage64) __syncthreads();
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                s_pid[tid] = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
                const uint64_t ev_pol = ink2_evict_first_policy();
                const int n_pairs_k = k64_steps >> 1;

                auto issue_pf_w2 = [&](int st, int ks0) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        void* dst = &s_bq[st][r][c16];
#if LF_ARCH >= 800
                        int pid_safe = (r < cnt_tot) ? s_pid[r] : 0;
                        const void* gm = a.mid_q + (int64_t)pid_safe * (K / 2) + ks0 * 32 + c16;
                        int sz = (r < cnt_tot) ? 16 : 0;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(lf_smem_u32(dst)), "l"(gm), "r"(sz) : "memory");
#else
                        *(uint4*)dst = (r < cnt_tot)
                            ? __ldg((const uint4*)(a.mid_q + (int64_t)s_pid[r] * (K / 2) + ks0 * 32 + c16))
                            : make_uint4(0, 0, 0, 0);
#endif
                    }
                    if (tid < 64) {
#if LF_ARCH >= 800
                        int pid_safe = (tid < cnt_tot) ? s_pid[tid] : 0;
                        const void* gms = a.mid_scale + (int64_t)pid_safe * (K / 16) + ks0 * 4;
                        int sz8 = (tid < cnt_tot) ? 8 : 0;
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                                     :: "r"(lf_smem_u32(&s_bs[st][tid][0])), "l"(gms), "r"(sz8) : "memory");
#else
                        if (tid < cnt_tot) {
                            uint2 su = __ldg((const uint2*)(a.mid_scale + (int64_t)s_pid[tid] * (K / 16) + ks0 * 4));
                            s_bs[st][tid][0] = su.x;
                            s_bs[st][tid][1] = su.y;
                        } else {
                            s_bs[st][tid][0] = 0u;
                            s_bs[st][tid][1] = 0u;
                        }
#endif
                    }
                    if (repacked && valid_m) {
                        int64_t tile_base = (int64_t)(m_tile >> 4) * k64_steps;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int64_t ti = tile_base + ks0 + sub;
                            ink2_cp_async16_evict(&smu.pf.rw[st][sub][wid][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                            if (lane < 4) {
                                ink2_cp_async16_evict(&smu.pf.rs[st][sub][wid][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                            }
                        }
                    }
                    lf_cp_async_commit();
                };

                if (n_pairs_k > 0) issue_pf_w2(0, 0);
                for (int step = 0; step < n_pairs_k; ++step) {
                    int cur = step & 1;
                    if (step + 1 < n_pairs_k) {
                        issue_pf_w2(cur ^ 1, (step + 1) * 2);
                        lf_cp_async_wait<1>();
                    } else {
                        lf_cp_async_wait<0>();
                    }
                    __syncthreads();

#if LF_ARCH >= 800 && LF_ARCH < 1200
                    {
                        uint32_t lut_u16 = ink2_init_e2m1_bf16_lut(lane);
                        int ks0 = step * 2;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            ink2_unpack_nvfp4_smem_x_bf16(smu.pf.x_bf, s_bq[cur], s_bs[cur], sub, cnt_tot, tid, lut_u16);
                            __syncthreads();
                            if (valid_m) {
                                uint32_t ra[4];
                                uint32_t sfa;
                                if (repacked) {
                                    uint4 q = smu.pf.rw[cur][sub][wid][lane];
                                    ra[0] = q.x; ra[1] = q.y; ra[2] = q.z; ra[3] = q.w;
                                    sfa = smu.pf.rs[cur][sub][wid][m_sf];
                                } else {
                                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks0 + sub, k64_steps, K, lane, g, t0, m_sf, repacked);
                                }
                                ink2_nvfp4_stage64_hmma_bf16(d, ra, sfa, smu.pf.x_bf, n_sb, lane, g, t0, lut_u16);
                            }
                            __syncthreads();
                        }
                    }
#else
                    if (valid_m) {
                        int ks0 = step * 2;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            uint32_t ra[4];
                            uint32_t sfa;
                            if (repacked) {
                                uint4 q = smu.pf.rw[cur][sub][wid][lane];
                                ra[0] = q.x; ra[1] = q.y; ra[2] = q.z; ra[3] = q.w;
                                sfa = smu.pf.rs[cur][sub][wid][m_sf];
                            } else {
                                ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks0 + sub, k64_steps, K, lane, g, t0, m_sf, repacked);
                            }
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[cur][r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[cur][r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = s_bs[cur][r][sub];
                                    ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
#endif
                }

                if (valid_m) {
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        if (sb < n_sb) {
                            int cnt = min(8, cnt_tot - sb * 8);
#pragma unroll
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = s_pid[sb * 8 + n];
                                    float outer = a.mid_amax[pid] * w_amax * rcp2 * (qwen4_moe ? a.weights[pid] : 1.f);
                                    a.partials[(int64_t)pid * M_total + m_tile + g] =
                                        lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer;
                                    a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                        lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer;
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_pid[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                my_pid[sb] = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* mr = a.mid_q + (int64_t)my_pid[sb] * (K / 2) + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                                sfb = __ldg((const uint32_t*)(a.mid_scale + (int64_t)my_pid[sb] * (K / 16) + ks * 4));
                            }
                            ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    if (sb < n_sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
#pragma unroll
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = a.dst2src[base_pos + sb * 8 + n];
                                float outer = a.mid_amax[pid] * w_amax * rcp2 * (qwen4_moe ? a.weights[pid] : 1.f);
                                a.partials[(int64_t)pid * M_total + m_tile + g] =
                                    lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer;
                                a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                    lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer;
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_moe_combine_partials, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    if ((a.hidden & 3) == 0) {
        const int h4 = a.hidden >> 2;
        const int c4_start = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
        const int c4_stride = (int)gridDim.y * (int)blockDim.x;
        const float4* part_tok = ((const float4*)a.partials) + (int64_t)tok * a.top_k * h4;
        uint2* out_tok = (uint2*)(a.out + (int64_t)tok * a.hidden);
        if (a.top_k == 8 && gridDim.y > 1) {
            for (int c4 = c4_start; c4 < h4; c4 += c4_stride) {
                float4 p[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    p[k] = __ldg(part_tok + k * h4 + c4);
                }
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum.x += p[k].x;
                    sum.y += p[k].y;
                    sum.z += p[k].z;
                    sum.w += p[k].w;
                }
                uint2 out_u;
                bf16_t* dst = (bf16_t*)&out_u;
                dst[0] = lf_tobf(sum.x);
                dst[1] = lf_tobf(sum.y);
                dst[2] = lf_tobf(sum.z);
                dst[3] = lf_tobf(sum.w);
                out_tok[c4] = out_u;
            }
        } else {
            for (int c4 = c4_start; c4 < h4; c4 += c4_stride) {
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < a.top_k; ++k) {
                    float4 p = __ldg(part_tok + k * h4 + c4);
                    sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
                }
                uint2 out_u;
                bf16_t* dst = (bf16_t*)&out_u;
                dst[0] = lf_tobf(sum.x); dst[1] = lf_tobf(sum.y); dst[2] = lf_tobf(sum.z); dst[3] = lf_tobf(sum.w);
                out_tok[c4] = out_u;
            }
        }
    } else {
        const int c_start = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
        const int c_stride = (int)gridDim.y * (int)blockDim.x;
        for (int c = c_start; c < a.hidden; c += c_stride) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                sum += a.partials[((int64_t)tok * a.top_k + k) * a.hidden + c];
            }
            a.out[(int64_t)tok * a.hidden + c] = lf_tobf(sum);
        }
    }
    lf_pdl_launch();
}

// ---------------- MXFP8 (L20..23) ----------------

LF_KERNEL(ink2_mxfp8_quant_x, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int row = blockIdx.x;
    if (row >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    const bf16_t* src = a.x + (int64_t)row * a.hidden;
    int n_blks = a.hidden >> 5;
    uint8_t* dst_q = a.x_q + (int64_t)row * a.hidden;
    uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int b = wid; b < n_blks; b += nwarps) {
        float val = lf_bf(__ldg(src + b * 32 + lane));
        float bmax = lf_warp_max(fabsf(val));
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        if (lane == 0) dst_s[b] = ue;
        dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_w13_swiglu, Ink2MoeMxfp8Args) {
    __shared__ int32_t s_off[513];
    union SmemU {
        struct {
            uint8_t bq[64][80];
            uint8_t bs[64][4];
            int32_t tok[64];
        } pf;
        struct {
            uint4 rw[4][4][32];
            uint16_t rs16[4][4][16];
        } rg;
    };
    __shared__ __align__(16) SmemU smu;
    auto& s_bq = smu.pf.bq;
    auto& s_bs = smu.pf.bs;
    auto& s_tok = smu.pf.tok;
    auto& s_rw = smu.rg.rw;
    auto& s_rs16 = smu.rg.rs16;
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.hidden & 63) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.hidden;
    int M_total = 2 * a.inter;
    int k32_steps = K / 32;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * K;
        const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * k32_steps;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int my_tok = my_pid / a.top_k;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            float gamma0 = (2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f;
            float gamma1 = (2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f;
            const uint8_t* my_xr = a.x_q + (int64_t)my_tok * K;
            const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * k32_steps;

            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#if LF_ARCH >= 800
                if (repacked && k32_steps > 0) {
                    const uint64_t ev_pol = ink2_evict_first_policy();
                    int64_t tile_base = (int64_t)(m_tile >> 4) * k32_steps;
                    int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_steps >> 1);
                    auto issue_stage = [&](int ks_i) {
                        int st = ks_i & 3;
                        int64_t ti = tile_base + ks_i;
                        int64_t pi = pair_base + (ks_i >> 1);
                        ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                        if (lane < 2) {
                            ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                        }
                        asm volatile("cp.async.commit_group;\n");
                    };
                    int prime = min(3, k32_steps);
                    for (int p = 0; p < prime; ++p) issue_stage(p);
                    for (int ks = 0; ks < k32_steps; ++ks) {
                        if (ks + 3 < k32_steps) {
                            issue_stage(ks + 3);
                            asm volatile("cp.async.wait_group 3;\n");
                        } else {
                            int rem_g = (k32_steps - 1) - ks;
                            if (rem_g == 2) {
                                asm volatile("cp.async.wait_group 2;\n");
                            } else if (rem_g == 1) {
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                asm volatile("cp.async.wait_group 0;\n");
                            }
                        }
                        __syncwarp();
                        int st = ks & 3;
                        uint4 q = s_rw[wid][st][lane];
                        uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                        uint16_t sp = s_rs16[wid][st][m_sf];
                        uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                        __syncwarp();
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_xs + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                } else
#endif
                {
#pragma unroll 4
                    for (int ks = 0; ks < k32_steps; ++ks) {
                        uint32_t ra[4];
                        uint32_t sfa;
                        ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_xs + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                }
                float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
                float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
                float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
                float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
                if ((g & 1) == 0) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    if (2 * t0 < cnt) {
                        float g0 = lf_rbf(d[0]);
                        float u0 = lf_rbf(partner0);
                        a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c0] =
                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma0, a.gate_cap, a.up_cap));
                        float g1 = lf_rbf(d[2]);
                        float u1 = lf_rbf(partner2);
                        a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c1] =
                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma0, a.gate_cap, a.up_cap));
                    }
                    if (2 * t0 + 1 < cnt) {
                        float g0 = lf_rbf(d[1]);
                        float u0 = lf_rbf(partner1);
                        a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c0] =
                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma1, a.gate_cap, a.up_cap));
                        float g1 = lf_rbf(d[3]);
                        float u1 = lf_rbf(partner3);
                        a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c1] =
                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma1, a.gate_cap, a.up_cap));
                    }
                }
            }
            if (stage64) __syncthreads();
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                int p = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
                s_tok[tid] = p / a.top_k;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k32_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* xr = a.x_q + (int64_t)s_tok[r] * K + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)xr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint16_t sc2 = __ldg((const uint16_t*)(a.x_scale + (int64_t)s_tok[tid] * k32_steps + ks0));
                            s_bs[tid][0] = (uint8_t)(sc2 & 0xFFu);
                            s_bs[tid][1] = (uint8_t)(sc2 >> 8);
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#if LF_ARCH >= 800 && LF_ARCH < 1200
                            Ink2Mxfp8PreA pa;
                            ink2_prep_mxfp8_a(pa, ra, sfa);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r_base = sb * 8;
                                    ink2_mma_mxfp8_pre_a_smem_b(
                                        d[sb],
                                        pa,
                                        &s_bq[r_base + g][sub * 32],
                                        s_bs[r_base + 2 * t0][sub],
                                        s_bs[r_base + 2 * t0 + 1][sub],
                                        t0
                                    );
                                }
                            }
#else
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = (uint32_t)s_bs[r][sub];
                                    ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                                }
                            }
#endif
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        if (sb < n_sb) {
                            int cnt = min(8, cnt_tot - sb * 8);
                            float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                            float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                            float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                            float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                            if ((g & 1) == 0) {
#pragma unroll
                                for (int col_off = 0; col_off < 2; ++col_off) {
                                    int n = 2 * t0 + col_off;
                                    if (n < cnt) {
                                        int pid = a.dst2src[base_pos + sb * 8 + n];
                                        float gamma = a.weights[pid];
                                        float g0 = lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                        float u0 = lf_rbf(col_off == 0 ? partner0 : partner1);
                                        a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                            lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                        float g1 = lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                                        float u1 = lf_rbf(col_off == 0 ? partner2 : partner3);
                                        a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                            lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_tok[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                int p = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
                my_tok[sb] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#if LF_ARCH >= 800 && LF_ARCH < 1200
                    Ink2Mxfp8PreA pa;
                    ink2_prep_mxfp8_a(pa, ra, sfa);
#endif
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* xr = a.x_q + (int64_t)my_tok[sb] * K + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                                sfb = (uint32_t)__ldg(a.x_scale + (int64_t)my_tok[sb] * k32_steps + ks);
                            }
#if LF_ARCH >= 800 && LF_ARCH < 1200
                            ink2_mma_mxfp8_pre_a_reg_b(d[sb], pa, rb, sfb);
#else
                            ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
#endif
                        }
                    }
                }
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    if (sb < n_sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                        float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                        float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                        float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                        if ((g & 1) == 0) {
#pragma unroll
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = a.dst2src[base_pos + sb * 8 + n];
                                    float gamma = a.weights[pid];
                                    float g0 = lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                    float u0 = lf_rbf(col_off == 0 ? partner0 : partner1);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                        lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                    float g1 = lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                                    float u1 = lf_rbf(col_off == 0 ? partner2 : partner3);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                        lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_quant_mid, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int pid = blockIdx.x;
    int total = a.tokens * a.top_k;
    if (pid >= total) {
        lf_pdl_launch();
        return;
    }
    const bf16_t* src = a.mid_bf16 + (int64_t)pid * a.inter;
    int n_blks = a.inter >> 5;
    uint8_t* dst_q = a.mid_q + (int64_t)pid * a.inter;
    uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int b = wid; b < n_blks; b += nwarps) {
        float val = lf_bf(__ldg(src + b * 32 + lane));
        float bmax = lf_warp_max(fabsf(val));
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        if (lane == 0) dst_s[b] = ue;
        dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_w2, Ink2MoeMxfp8Args) {
    __shared__ int32_t s_off[513];
    union SmemU {
        struct {
            uint8_t bq[64][80];
            uint8_t bs[64][4];
            int32_t pid[64];
        } pf;
        struct {
            uint4 rw[4][4][32];
            uint16_t rs16[4][4][16];
        } rg;
    };
    __shared__ __align__(16) SmemU smu;
    auto& s_bq = smu.pf.bq;
    auto& s_bs = smu.pf.bs;
    auto& s_pid = smu.pf.pid;
    auto& s_rw = smu.rg.rw;
    auto& s_rs16 = smu.rg.rs16;
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.inter & 63) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.inter;
    int M_total = a.hidden;
    int k32_steps = K / 32;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * K;
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * k32_steps;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * K;
            const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * k32_steps;

            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#if LF_ARCH >= 800
                if (repacked && k32_steps > 0) {
                    const uint64_t ev_pol = ink2_evict_first_policy();
                    int64_t tile_base = (int64_t)(m_tile >> 4) * k32_steps;
                    int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_steps >> 1);
                    auto issue_stage = [&](int ks_i) {
                        int st = ks_i & 3;
                        int64_t ti = tile_base + ks_i;
                        int64_t pi = pair_base + (ks_i >> 1);
                        ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                        if (lane < 2) {
                            ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                        }
                        asm volatile("cp.async.commit_group;\n");
                    };
                    int prime = min(3, k32_steps);
                    for (int p = 0; p < prime; ++p) issue_stage(p);
                    for (int ks = 0; ks < k32_steps; ++ks) {
                        if (ks + 3 < k32_steps) {
                            issue_stage(ks + 3);
                            asm volatile("cp.async.wait_group 3;\n");
                        } else {
                            int rem_g = (k32_steps - 1) - ks;
                            if (rem_g == 2) {
                                asm volatile("cp.async.wait_group 2;\n");
                            } else if (rem_g == 1) {
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                asm volatile("cp.async.wait_group 0;\n");
                            }
                        }
                        __syncwarp();
                        int st = ks & 3;
                        uint4 q = s_rw[wid][st][lane];
                        uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                        uint16_t sp = s_rs16[wid][st][m_sf];
                        uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                        __syncwarp();
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* mr = my_mr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_ms + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                } else
#endif
                {
#pragma unroll 4
                    for (int ks = 0; ks < k32_steps; ++ks) {
                        uint32_t ra[4];
                        uint32_t sfa;
                        ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* mr = my_mr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_ms + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                }
                if (2 * t0 < cnt) {
                    a.partials[(int64_t)ep_pid0 * M_total + m_tile + g] = lf_rbf(d[0]);
                    a.partials[(int64_t)ep_pid0 * M_total + m_tile + g + 8] = lf_rbf(d[2]);
                }
                if (2 * t0 + 1 < cnt) {
                    a.partials[(int64_t)ep_pid1 * M_total + m_tile + g] = lf_rbf(d[1]);
                    a.partials[(int64_t)ep_pid1 * M_total + m_tile + g + 8] = lf_rbf(d[3]);
                }
            }
            if (stage64) __syncthreads();
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                s_pid[tid] = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k32_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* mr = a.mid_q + (int64_t)s_pid[r] * K + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)mr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint16_t sc2 = __ldg((const uint16_t*)(a.mid_scale + (int64_t)s_pid[tid] * k32_steps + ks0));
                            s_bs[tid][0] = (uint8_t)(sc2 & 0xFFu);
                            s_bs[tid][1] = (uint8_t)(sc2 >> 8);
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#if LF_ARCH >= 800 && LF_ARCH < 1200
                            Ink2Mxfp8PreA pa;
                            ink2_prep_mxfp8_a(pa, ra, sfa);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r_base = sb * 8;
                                    ink2_mma_mxfp8_pre_a_smem_b(
                                        d[sb],
                                        pa,
                                        &s_bq[r_base + g][sub * 32],
                                        s_bs[r_base + 2 * t0][sub],
                                        s_bs[r_base + 2 * t0 + 1][sub],
                                        t0
                                    );
                                }
                            }
#else
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = (uint32_t)s_bs[r][sub];
                                    ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                                }
                            }
#endif
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        if (sb < n_sb) {
                            int cnt = min(8, cnt_tot - sb * 8);
#pragma unroll
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = s_pid[sb * 8 + n];
                                    a.partials[(int64_t)pid * M_total + m_tile + g] =
                                        lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                    a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                        lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_pid[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                my_pid[sb] = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#if LF_ARCH >= 800 && LF_ARCH < 1200
                    Ink2Mxfp8PreA pa;
                    ink2_prep_mxfp8_a(pa, ra, sfa);
#endif
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* mr = a.mid_q + (int64_t)my_pid[sb] * K + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                                sfb = (uint32_t)__ldg(a.mid_scale + (int64_t)my_pid[sb] * k32_steps + ks);
                            }
#if LF_ARCH >= 800 && LF_ARCH < 1200
                            ink2_mma_mxfp8_pre_a_reg_b(d[sb], pa, rb, sfb);
#else
                            ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
#endif
                        }
                    }
                }
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    if (sb < n_sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
#pragma unroll
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = a.dst2src[base_pos + sb * 8 + n];
                                a.partials[(int64_t)pid * M_total + m_tile + g] =
                                    lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                    lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_combine_partials, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    if ((a.hidden & 3) == 0) {
        int h4 = a.hidden >> 2;
        for (int c4 = threadIdx.x; c4 < h4; c4 += blockDim.x) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < a.top_k; ++k) {
                float4 p = __ldg(((const float4*)a.partials) + ((int64_t)tok * a.top_k + k) * h4 + c4);
                sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
            }
            uint2 out_u;
            bf16_t* dst = (bf16_t*)&out_u;
            dst[0] = lf_tobf(sum.x); dst[1] = lf_tobf(sum.y); dst[2] = lf_tobf(sum.z); dst[3] = lf_tobf(sum.w);
            ((uint2*)(a.out + (int64_t)tok * a.hidden))[c4] = out_u;
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                sum += a.partials[((int64_t)tok * a.top_k + k) * a.hidden + c];
            }
            a.out[(int64_t)tok * a.hidden + c] = lf_tobf(sum);
        }
    }
    lf_pdl_launch();
}

// Fast small-batch router GEMV (`grid = [tokens, ceil(n_experts/4), 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_route_gemv_bf16, Ink2RouteFusedArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;

    int h = a.hidden;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    int e = (int)blockIdx.y * nwarps + wid;
    if (e >= a.n_experts) return;

    const bf16_t* xr = a.x + (int64_t)tok * h;
    const bf16_t* wr = a.gate_w + (int64_t)e * h;
    float acc = 0.f;
    if ((h & 7) == 0) {
        const uint4* x8 = (const uint4*)xr;
        const uint4* w8 = (const uint4*)wr;
        int n8 = h >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 xu = __ldg(x8 + i);
            uint4 wu = __ldg(w8 + i);
            const bf16_t* xb = (const bf16_t*)&xu;
            const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
        }
    } else {
        for (int c = lane; c < h; c += 32) {
            acc = fmaf(lf_bf(xr[c]), lf_bf(wr[c]), acc);
        }
    }
    acc = lf_warp_sum(acc);
    if (lane == 0) {
        a.logits_scratch[(int64_t)tok * a.n_experts + e] = acc;
    }
}

// Fused multi-token `topk8` + `build_offsets` for `tokens <= 8` (`grid = [1, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_route_topk8_offsets, Ink2RouteFusedArgs) {
    __shared__ float s_sel[8][256];
    __shared__ float s_log[8][256];
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if (a.tokens <= 8 && a.n_experts <= 256 && blockDim.x == 256 && gridDim.x == 1) {
        if (wid < a.tokens) {
            int tok = wid;
            const float* lf = a.logits_scratch + (int64_t)tok * a.n_experts;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            float lps[16];
            float max_lp = -FLT_MAX;

            if (a.n_experts <= 128) {
                // Keep all <=4 expert scores & logits per lane directly in registers!
                float r_sel[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                float r_log[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int e = lane + 32 * q;
                    if (e < a.n_experts) {
                        float l = lf[e];
                        r_log[q] = l;
                        r_sel[q] = 1.f / (1.f + expf(-l)) + (a.bias ? a.bias[e] : 0.f);
                    }
                }
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int e = lane + 32 * q;
                        if (r_sel[q] > best_s || (r_sel[q] == best_s && e < best_e)) {
                            best_s = r_sel[q];
                            best_e = e;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    int win_lane = best_e & 31;
                    int win_q = best_e >> 5;
                    float my_win_log = (win_q == 0) ? r_log[0] : (win_q == 1 ? r_log[1] : (win_q == 2 ? r_log[2] : r_log[3]));
                    float x = __shfl_sync(0xffffffffu, my_win_log, win_lane);
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) out_i[k] = best_e;
                    if (lane == win_lane) {
                        if (win_q == 0) r_sel[0] = -FLT_MAX;
                        else if (win_q == 1) r_sel[1] = -FLT_MAX;
                        else if (win_q == 2) r_sel[2] = -FLT_MAX;
                        else r_sel[3] = -FLT_MAX;
                    }
                }
            } else {
                for (int e = lane; e < a.n_experts; e += 32) {
                    float l = lf[e];
                    float sig = 1.f / (1.f + expf(-l));
                    s_log[tok][e] = l;
                    s_sel[tok][e] = sig + (a.bias ? a.bias[e] : 0.f);
                }
                __syncwarp();
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
                    for (int e = lane; e < a.n_experts; e += 32) {
                        float sv = s_sel[tok][e];
                        if (sv > best_s || (sv == best_s && e < best_e)) {
                            best_s = sv;
                            best_e = e;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    float x = s_log[tok][best_e];
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) {
                        out_i[k] = best_e;
                        s_sel[tok][best_e] = -FLT_MAX;
                    }
                    __syncwarp();
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.top_k; ++k) {
                    lps[k] = expf(lps[k] - max_lp);
                    sum += lps[k];
                }
                float inv = a.route_scale / sum;
                for (int k = 0; k < a.top_k; ++k) {
                    out_w[k] = lps[k] * inv;
                }
            }
        }
        __syncthreads();

        int total_pairs = a.tokens * a.top_k;
        for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) s_counts[e] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
            int e = a.out_ids[i];
            if (e >= 0 && e < a.n_experts) atomicAdd(&s_counts[e], 1);
        }
        __syncthreads();
        if (wid == 0) {
            int running = 0;
            for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
                int e = base_e + lane;
                int cnt = (e < a.n_experts) ? s_counts[e] : 0;
                int scan = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int n = __shfl_up_sync(0xffffffffu, scan, off);
                    if (lane >= off) scan += n;
                }
                int excl = running + scan - cnt;
                if (e < a.n_experts) {
                    a.expert_offsets[e] = excl;
                    s_cursor[e] = excl;
                }
                running += __shfl_sync(0xffffffffu, scan, 31);
            }
            if (lane == 0) {
                a.expert_offsets[a.n_experts] = running;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
            int e = a.out_ids[i];
            if (e >= 0 && e < a.n_experts) {
                int pos = atomicAdd(&s_cursor[e], 1);
                a.dst2src[pos] = i;
            }
        }
    }
}

// Quantize BF16 weight matrix `a.x [tokens, hidden]` into MXFP8 `a.w13 [tokens, hidden]` E4M3 +
// `a.w13_scale [tokens, hidden / 32]` UE8M0 (`grid = [tokens, 1, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_mxfp8_quant_w, Ink2MoeMxfp8Args) {
    int row = blockIdx.x;
    if (row >= a.tokens) return;
    const bf16_t* src = a.x + (int64_t)row * a.hidden;
    int n_blks = a.hidden / 32;
    uint8_t* dst_q = (uint8_t*)a.w13 + (int64_t)row * a.hidden;
    uint8_t* dst_s = (uint8_t*)a.w13_scale + (int64_t)row * n_blks;

    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[32];
        float bmax = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = lf_bf(src[b * 32 + i]);
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        dst_s[b] = ue;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            dst_q[b * 32 + i] = lf_e4m3_from_f32(v[i] * inv);
        }
    }
}

// Dense SM120 MXFP8 (`QMMA.SF.16832`) linear `partials[tokens, inter] = x_q[tokens, hidden] @ w13[inter, hidden]^T`
// for `tokens <= 8` (`grid = [ceil(inter / 64), 1, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_mxfp8_linear_f32, Ink2MoeMxfp8Args) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int m_tile = ((int)blockIdx.x * 4 + wid) * 16;
    int M_total = a.inter;
    int K = a.hidden;
    int k32_steps = K / 32;
    if (m_tile >= M_total || a.tokens <= 0 || a.tokens > 8) return;

    int r0 = m_tile + g;
    int r1 = m_tile + g + 8;
    int m_sf = ((lane & 1) << 3) | g;
    int r_sf = m_tile + m_sf;
    bool v0 = (r0 < M_total);
    bool v1 = (r1 < M_total);
    bool vsf = (r_sf < M_total);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < k32_steps; ++ks) {
        uint32_t ra[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            const uint8_t* wr0 = a.w13 + (int64_t)r0 * K + ks * 32;
            ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
            ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        }
        if (v1) {
            const uint8_t* wr1 = a.w13 + (int64_t)r1 * K + ks * 32;
            ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
            ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        }
        uint32_t rb[2] = {0u, 0u};
        uint32_t sfb = 0u;
        if (g < a.tokens) {
            const uint8_t* xr = a.x_q + (int64_t)g * K + ks * 32;
            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
            sfb = (uint32_t)__ldg(a.x_scale + (int64_t)g * k32_steps + ks);
        }
        uint32_t sfa = vsf ? (uint32_t)__ldg(a.w13_scale + (int64_t)r_sf * k32_steps + ks) : 0u;
        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
    }

#pragma unroll
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t0 + col_off;
        if (n < a.tokens) {
            if (v0) a.partials[(int64_t)n * M_total + r0] = (col_off == 0) ? d[0] : d[1];
            if (v1) a.partials[(int64_t)n * M_total + r1] = (col_off == 0) ? d[2] : d[3];
        }
    }
}

// ================================================================ tcgen05 repack & B-pack helpers
// Repack `[n_experts, rows, row_bytes]` code matrix (`rows % 128 == 0`, `row_bytes % 32 == 0`) into
// `[n_experts, rows / 128, row_bytes / 32, 4096]` `TC_SW_NONE` tiles (`g * 256 + c * 128 + j * 16 + x`).
// Grid: `[(rows / 128) * (row_bytes / 32), n_experts, 1]`, Block: `[256, 1, 1]`.
LF_KERNEL(ink2_repack_codes_tc, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 7;
    int n_steps = a.row_bytes >> 5;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    if (eid >= a.n_experts || tile_idx >= m_tiles * n_steps) return;

    int mt = tile_idx / n_steps;
    int ks = tile_idx % n_steps;
    int tid = (int)threadIdx.x; // 0..255 -> 256 × 16B = 4096B!
    if (tid >= 256) return;

    int r_local = tid >> 1;      // 0..127
    int c = tid & 1;             // 0..1
    int g = r_local >> 3;        // 0..15
    int j = r_local & 7;         // 0..7
    int r = (mt << 7) + r_local;

    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + ks * 32 + c * 16;
    uint8_t* dst_p = a.dst + (((int64_t)eid * m_tiles + mt) * n_steps + ks) * 4096 + g * 256 + c * 128 + j * 16;
    *(uint4*)dst_p = *(const uint4*)src_p;
}

// Repack `[n_experts, rows, scale_cols]` scale matrix (`rows % 128 == 0`, `scale_cols % 4 == 0`) into
// `[n_experts, rows / 128, scale_cols / 4, 512]` `SF512` blocks (`(r & 31) * 16 + (r >> 5) * 4 + kb`).
// Grid: `[(rows / 128) * (scale_cols / 4), n_experts, 1]`, Block: `[128, 1, 1]`.
LF_KERNEL(ink2_repack_scales_tc, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 7;
    int n_sf = a.row_bytes >> 2;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * n_sf || tid >= 128) return;

    int mt = tile_idx / n_sf;
    int st = tile_idx % n_sf;
    int l = tid >> 2;             // 0..31
    int q = tid & 3;              // 0..3
    int r_local = (q << 5) | l;   // inverse of `(r & 31) * 4 + (r >> 5)`!
    int r = (mt << 7) + r_local;

    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + st * 4;
    uint32_t* dst_w = (uint32_t*)(a.dst + (((int64_t)eid * m_tiles + mt) * n_sf + st) * 512);
    dst_w[tid] = *(const uint32_t*)src_p;
}

// Gather & pack routed activation rows into contiguous `[B_codes | B_scales]` per batch (`N ∈ {8, 32, 128}`).
// Grid: `[max_batches, n_outer, 1]` (`n_outer = row_bytes / 32` for NVFP4, `row_bytes / 128` for MXFP8),
// Block: `[256, 1, 1]`.
LF_KERNEL(ink2_moe_pack_b_tc, Ink2MoePackBArgs) {
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_bpref[513];
    __shared__ int32_t s_row[128];

    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int n_exp = a.n_experts;
    for (int e = tid; e <= n_exp; e += (int)blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int shift = a.chunk_shift; // 3 (N = 8), 5 (N = 32), or 7 (N = 128)
    int n_tile = 1 << shift;
    if (tid < 32) {
        int lane = tid;
        int running = 0;
        for (int base_e = 0; base_e < n_exp; base_e += 32) {
            int e = base_e + lane;
            int nb = (e < n_exp) ? ((s_off[e + 1] - s_off[e] + n_tile - 1) >> shift) : 0;
            int scan = nb;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int v = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) scan += v;
            }
            if (e < n_exp) s_bpref[e] = running + scan - nb;
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) s_bpref[n_exp] = running;
    }
    __syncthreads();

    int batch_idx = (int)blockIdx.x;
    int total_batches = s_bpref[n_exp];
    if (batch_idx >= total_batches) {
        lf_pdl_launch();
        return;
    }

    int lo = 0, hi = n_exp;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_bpref[mid] <= batch_idx) lo = mid;
        else hi = mid;
    }
    int eid = lo;
    int rem = batch_idx - s_bpref[eid];
    int base_pos = s_off[eid] + (rem << shift);
    int cnt = min(n_tile, s_off[eid + 1] - base_pos);

    if (tid < n_tile) {
        s_row[tid] = (tid < cnt) ? (a.dst2src[base_pos + tid] / a.top_k_div) : -1;
    }
    __syncthreads();

    if (a.is_mxfp8 == 0) {
        int n_steps = a.row_bytes >> 5;
        int ks = (int)blockIdx.y;
        if (ks < n_steps) {
            int64_t code_tile_bytes = (int64_t)n_tile * 32;
            int64_t batch_bytes = (int64_t)n_steps * (code_tile_bytes + 512);
            uint8_t* batch_base = a.dst_b + (int64_t)batch_idx * batch_bytes;
            uint8_t* dst_codes = batch_base + (int64_t)ks * code_tile_bytes;
            uint32_t* dst_sf = (uint32_t*)(batch_base + (int64_t)n_steps * code_tile_bytes + (int64_t)ks * 512);

            for (int u = tid; u < 2 * n_tile; u += (int)blockDim.x) {
                int n = u >> 1;
                int c = u & 1;
                int g = n >> 3;
                int j = n & 7;
                int r = s_row[n];
                uint4 val = (r >= 0)
                    ? *(const uint4*)(a.src_q + (int64_t)r * a.row_bytes + ks * 32 + c * 16)
                    : make_uint4(0, 0, 0, 0);
                *(uint4*)(dst_codes + g * 256 + c * 128 + j * 16) = val;
            }
            if (tid < 128) {
                int l = tid >> 2;
                int q = tid & 3;
                int n = (q << 5) | l;
                uint32_t sv = 0u;
                if (n < cnt) {
                    int r = s_row[n];
                    sv = *(const uint32_t*)(a.src_scale + (int64_t)r * a.scale_cols + ks * 4);
                }
                dst_sf[tid] = sv;
            }
        }
    } else {
        int n_groups = a.row_bytes >> 7;
        int kg = (int)blockIdx.y;
        if (kg < n_groups) {
            int64_t code_tile_bytes = (int64_t)n_tile * 32;
            int64_t batch_bytes = (int64_t)n_groups * (4 * code_tile_bytes + 512);
            uint8_t* batch_base = a.dst_b + (int64_t)batch_idx * batch_bytes;
            uint8_t* dst_codes = batch_base + (int64_t)(4 * kg) * code_tile_bytes;
            uint32_t* dst_sf = (uint32_t*)(batch_base + (int64_t)(4 * n_groups) * code_tile_bytes + (int64_t)kg * 512);

            for (int u = tid; u < 8 * n_tile; u += (int)blockDim.x) {
                int kb = u / (2 * n_tile);
                int rem_u = u % (2 * n_tile);
                int n = rem_u >> 1;
                int c = rem_u & 1;
                int g = n >> 3;
                int j = n & 7;
                int r = s_row[n];
                uint4 val = (r >= 0)
                    ? *(const uint4*)(a.src_q + (int64_t)r * a.row_bytes + kg * 128 + kb * 32 + c * 16)
                    : make_uint4(0, 0, 0, 0);
                *(uint4*)(dst_codes + kb * code_tile_bytes + g * 256 + c * 128 + j * 16) = val;
            }
            if (tid < 128) {
                int l = tid >> 2;
                int q = tid & 3;
                int n = (q << 5) | l;
                uint32_t sv = 0u;
                if (n < cnt) {
                    int r = s_row[n];
                    sv = *(const uint32_t*)(a.src_scale + (int64_t)r * a.scale_cols + kg * 4);
                }
                dst_sf[tid] = sv;
            }
        }
    }
    lf_pdl_launch();
}

// Single-launch MoE preparation for small-batch decode/verify (`tokens <= 16`, `n_experts <= 256`):
// `grid = [tokens + ceil(n_experts / 8), 1, 1], block = [256, 1, 1]`.
// - CTAs `0 .. tokens - 1` quantize `x[row]` into NVFP4 (`(is_mxfp8 & 1) == 0`) or MXFP8 (`(is_mxfp8 & 1) != 0`).
//   When `(is_mxfp8 & 2) != 0`, CTA 0 also zeroes the persistent MoE work queues & `mid_amax_u32` slots.
// - CTAs `tokens .. tokens + ceil(n_experts / 8) - 1` (`16` CTAs for 128 experts) preload `gate_w[e]`
//   BEFORE `lf_pdl_wait()` and multiply against all `t = 0 .. tokens - 1` (`weight-once` across rows!).
// Fast `sm_86`-saturated `n_experts == 128, hidden == 2304, top_k == 8, tokens <= 16` MoE prep:
// - Optional `skip_quant` (`a.is_mxfp8 & 16`) skips wasted NVFP4 activation quant on QSC `Q8_0` layers.
// - Expands router GEMV from `32` CTAs to `64` CTAs (`32` expert-groups x `2` token-halves when `tokens >= 2`)
//   so `quant_ctas + 64 <= 80 <= 82` SMs executes in 1 wave while preserving exact `k_half=0,1` FP32 FMA order.
// - Replaces 256-thread `MEMBAR.GL` with PTX-MCM `bar.cta.sync` + `tid==0` `atom.add.acq_rel.gpu.u32`.
// - Evaluates all `1..16` tokens' `topk8` in 1 parallel pass (16 half-warps) and scans all 128 `expert_offsets`/`bdesc`
//   across 4 warps in parallel (`REG <= 64, STACK:0, SHARED < 2.5 KiB`).
extern "C" __global__ __launch_bounds__(256, 4)
void ink2_moe_prep_128_fast(const __grid_constant__ Ink2MoePrepFusedArgs a) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int T = a.tokens;
    if (T <= 0 || T > 16 || a.hidden != 2304 || a.n_experts != 128 || a.top_k != 8) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    __shared__ union {
        struct {
            float red[32];
            float scales[3];
        } q;
        float rtr_hi[4][8];
        struct {
            int32_t counts[128];
            int32_t cursor[128];
            int32_t ids[128];
            int32_t wcnt[4];
            int32_t wnb[4];
            int32_t is_last;
        } tail;
    } sm;

    const int quant_ctas = ((a.is_mxfp8 & 16) != 0) ? 0 : T;

    // 1. Activation quantization CTAs (`0 .. quant_ctas - 1`)
    if (blk < quant_ctas) {
        if (blk == 0 && (a.is_mxfp8 & 2) != 0) {
            if (tid < 2) {
                a.expert_offsets[130 + tid] = 0;
            }
            const int tot_p = T * 8;
            if (tid < tot_p) {
                a.expert_offsets[136 + tid] = 0;
            }
        }
        lf_pdl_wait();
        const int row = blk;
        const bf16_t* src = a.x + (int64_t)row * 2304;
        if ((a.is_mxfp8 & 1) != 0) {
            uint8_t* dst_q = a.x_q + (int64_t)row * 2304;
            uint8_t* dst_s = a.x_scale + (int64_t)row * 72;
            for (int b = wid; b < 72; b += 8) {
                float val = lf_bf(__ldg(src + b * 32 + lane));
                float bmax = lf_warp_max(fabsf(val));
                uint8_t ue = 0;
                float inv = 0.f;
                if (bmax > 0.f) {
                    float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
                    ue = lf_e8m0_from_pow2(p2);
                    inv = 1.f / p2;
                }
                if (lane == 0) dst_s[b] = ue;
                dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
            }
        } else {
            float v[16];
            float lmax = 0.f;
            if (tid < 144) {
                const uint4* blk8 = (const uint4*)(src + tid * 16);
                uint4 u0 = __ldg(blk8);
                uint4 u1 = __ldg(blk8 + 1);
                const bf16_t* b0 = (const bf16_t*)&u0;
                const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = lf_bf(b0[i]);
                    v[8 + i] = lf_bf(b1[i]);
                    lmax = fmaxf(lmax, fmaxf(fabsf(v[i]), fabsf(v[8 + i])));
                }
            }
            float amax = ink2_block_max(lmax, sm.q.red);
            if (tid == 0) {
                a.x_amax[row] = amax;
                if (amax > 0.f) {
                    float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                    sm.q.scales[0] = enc;
                    sm.q.scales[1] = __fdiv_rn(1.f, enc);
                    sm.q.scales[2] = __fmul_rn(amax, 1.f / 1536.f);
                } else {
                    sm.q.scales[0] = 0.f;
                    sm.q.scales[1] = 0.f;
                    sm.q.scales[2] = 0.f;
                }
            }
            __syncthreads();
            if (tid < 144) {
                uint64_t p64;
                uint8_t sc;
                ink2_quant_nvfp4_blk16_hoisted(v, amax, sm.q.scales[0], sm.q.scales[1], sm.q.scales[2], p64, sc);
                ((uint64_t*)(a.x_q + (int64_t)row * 1152))[tid] = p64;
                (a.x_scale + (int64_t)row * 144)[tid] = sc;
            }
        }
        return;
    }

    // 2. Router GEMV CTAs (`32` CTAs at `T == 1`; `64` CTAs = `32` expert-groups x `2` token-halves at `T >= 2`)
    const int rtr_blk = blk - quant_ctas;
    const int rtr_ctas = (int)gridDim.x - quant_ctas;
    if (rtr_blk >= rtr_ctas || (rtr_ctas != 32 && rtr_ctas != 64)) {
        lf_pdl_wait();
        return;
    }

    const int e_grp = (rtr_ctas == 64) ? (rtr_blk & 31) : rtr_blk;
    const int t_half = (rtr_ctas == 64) ? (rtr_blk >> 5) : 0;
    const int t_mid = (T + 1) >> 1;
    const int t_lo = (rtr_ctas == 64 && t_half == 1) ? t_mid : 0;
    const int t_hi = (rtr_ctas == 64 && t_half == 0) ? t_mid : T;
    const int t_cnt = t_hi - t_lo;

    const int exp_loc = wid >> 1;
    const int k_half = wid & 1;
    const int e = e_grp * 4 + exp_loc;
    const uint4* w8 = (const uint4*)(a.gate_w + (int64_t)e * 2304);
    uint4 wr[5];
    if (k_half == 0) {
#pragma unroll
        for (int u = 0; u < 5; ++u) wr[u] = __ldg(w8 + u * 32 + lane);
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) wr[u] = __ldg(w8 + (5 + u) * 32 + lane);
    }
    lf_pdl_wait();

    float my_lo = 0.f;
    for (int ti = 0; ti < t_cnt; ++ti) {
        const uint4* x8 = (const uint4*)(a.x + (int64_t)(t_lo + ti) * 2304);
        float acc = 0.f;
        if (k_half == 0) {
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                uint4 xu = __ldg(x8 + u * 32 + lane);
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
            float s = lf_warp_sum(acc);
            if (lane == ti) my_lo = s;
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xu = __ldg(x8 + (5 + u) * 32 + lane);
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
            float s = lf_warp_sum(acc);
            if (lane == 0) sm.rtr_hi[exp_loc][ti] = s;
        }
    }
    __syncthreads();

    volatile float* logits_vol = (volatile float*)a.logits_scratch;
    if (k_half == 0 && lane < t_cnt) {
        logits_vol[(int64_t)(t_lo + lane) * 128 + e] = my_lo + sm.rtr_hi[exp_loc][lane];
    }
    __syncthreads();

    if (tid == 0) {
        int prev;
#if LF_ARCH >= 700
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;"
                     : "=r"(prev) : "l"(&a.expert_offsets[129]) : "memory");
#else
        __threadfence();
        prev = atomicAdd(&a.expert_offsets[129], 1);
#endif
        if (prev + 1 == rtr_ctas) {
            a.expert_offsets[129] = 0;
            sm.tail.is_last = 1;
        } else {
            sm.tail.is_last = 0;
        }
    }
    __syncthreads();
    if (!sm.tail.is_last) return;

    // 3. Single-pass 16-half-warp `topk8` across all `T <= 16` tokens simultaneously!
    // Enter on warp-uniform `(wid << 1) < T` so all 32 lanes stay converged across `0xffffffffu` shuffles on odd `T`.
    const bool softmax_route = (a.is_mxfp8 & 8) != 0;
    const int hw = tid >> 4;
    const int sub = tid & 15;
    if ((wid << 1) < T) {
        const bool active_tok = (hw < T);
        const int tok = active_tok ? hw : 0;
        volatile const float* lf = logits_vol + (int64_t)tok * 128;
        int32_t* out_i = a.out_ids + (int64_t)tok * 8;
        float* out_w = a.out_weights + (int64_t)tok * 8;

        float r_sel[8];
        float r_val[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ex = sub + 16 * q;
            float l = active_tok ? lf[ex] : 0.f;
            float b = a.bias ? __ldg(a.bias + ex) : 0.f;
            if (softmax_route) {
                r_val[q] = l;
                r_sel[q] = l + b;
            } else {
                float sig = 1.f / (1.f + expf(-l));
                r_val[q] = sig;
                r_sel[q] = sig + b;
            }
        }

        float val8[8];
        float max_val = -FLT_MAX;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_s = -FLT_MAX;
            int best_e = INT32_MAX;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ex = sub + 16 * q;
                if (r_sel[q] > best_s || (r_sel[q] == best_s && ex < best_e)) {
                    best_s = r_sel[q];
                    best_e = ex;
                }
            }
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            int win_sub = best_e & 15;
            int win_q = best_e >> 4;
            float my_win = (win_q < 4)
                ? ((win_q < 2) ? (win_q == 0 ? r_val[0] : r_val[1]) : (win_q == 2 ? r_val[2] : r_val[3]))
                : ((win_q < 6) ? (win_q == 4 ? r_val[4] : r_val[5]) : (win_q == 6 ? r_val[6] : r_val[7]));
            float v_win = __shfl_sync(0xffffffffu, my_win, (lane & 16) | win_sub);
            val8[k] = v_win;
            max_val = fmaxf(max_val, v_win);
            if (active_tok && sub == 0) {
                out_i[k] = best_e;
                sm.tail.ids[tok * 8 + k] = best_e;
            }
            if (sub == win_sub) {
                if (win_q == 0) r_sel[0] = -FLT_MAX;
                else if (win_q == 1) r_sel[1] = -FLT_MAX;
                else if (win_q == 2) r_sel[2] = -FLT_MAX;
                else if (win_q == 3) r_sel[3] = -FLT_MAX;
                else if (win_q == 4) r_sel[4] = -FLT_MAX;
                else if (win_q == 5) r_sel[5] = -FLT_MAX;
                else if (win_q == 6) r_sel[6] = -FLT_MAX;
                else r_sel[7] = -FLT_MAX;
            }
        }
        if (active_tok && sub == 0) {
            float sum = 0.f;
            if (softmax_route) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    val8[k] = expf(val8[k] - max_val);
                    sum += val8[k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) sum += val8[k];
            }
            float inv = a.route_scale / sum;
#pragma unroll
            for (int k = 0; k < 8; ++k) out_w[k] = val8[k] * inv;
        }
    }
    __syncthreads();

    const bool want_bdesc = ((a.is_mxfp8 & 4) != 0);
    uint32_t* bdesc = (uint32_t*)(a.expert_offsets + 144);
    if (want_bdesc && T == 1) {
        if (tid < 8) {
            int ex = sm.tail.ids[tid];
            bdesc[1 + tid] = ((uint32_t)ex & 0x3FFu) | ((uint32_t)tid << 10) | (1u << 20);
            a.dst2src[tid] = tid;
        }
        if (tid == 0) {
            bdesc[0] = 8u;
        }
        lf_pdl_launch();
        return;
    }

    const int total_pairs = T * 8;
    if (tid < 128) sm.tail.counts[tid] = 0;
    __syncthreads();
    if (tid < total_pairs) {
        int ex = sm.tail.ids[tid];
        unsigned same = __match_any_sync(__activemask(), ex);
        int leader = __ffs(same) - 1;
        if (lane == leader) {
            atomicAdd(&sm.tail.counts[ex], __popc(same));
        }
    }
    __syncthreads();

    // 4-warp parallel prefix scan over all 128 experts (`tid < 128`)
    int cnt = 0, nb = 0, scan = 0, bscan = 0;
    if (tid < 128) {
        cnt = sm.tail.counts[tid];
        nb = (cnt + 7) >> 3;
        scan = cnt;
        bscan = nb;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, scan, off);
            int bn = __shfl_up_sync(0xffffffffu, bscan, off);
            if (lane >= off) {
                scan += n;
                bscan += bn;
            }
        }
        if (lane == 31) {
            sm.tail.wcnt[wid] = scan;
            sm.tail.wnb[wid] = bscan;
        }
    }
    __syncthreads();

    if (tid < 128) {
        int running = 0, b_run = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wid) {
                running += sm.tail.wcnt[w];
                b_run += sm.tail.wnb[w];
            }
        }
        int excl = running + scan - cnt;
        a.expert_offsets[tid] = excl;
        sm.tail.cursor[tid] = excl;
        if (want_bdesc) {
            int b0 = b_run + bscan - nb;
            for (int r = 0; r < nb; ++r) {
                if (b0 + r < 512) {
                    int c_sub = min(8, cnt - (r << 3));
                    bdesc[1 + b0 + r] = ((uint32_t)tid & 0x3FFu)
                        | (((uint32_t)(excl + (r << 3)) & 0x3FFu) << 10)
                        | ((uint32_t)c_sub << 20);
                }
            }
        }
        if (tid == 127) {
            a.expert_offsets[128] = running + scan;
            if (want_bdesc) bdesc[0] = (uint32_t)min(b_run + bscan, 512);
        }
    }
    __syncthreads();

    if (tid < total_pairs) {
        int ex = sm.tail.ids[tid];
        int pos = atomicAdd(&sm.tail.cursor[ex], 1);
        a.dst2src[pos] = tid;
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_moe_prep_fused, Ink2MoePrepFusedArgs) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = a.hidden;

    // 1. Activation quantization CTAs (`0 .. tokens - 1`)
    if (blk < a.tokens) {
        if (blk == 0 && (a.is_mxfp8 & 2) != 0) {
            if (tid < 2) {
                a.expert_offsets[a.n_experts + 2 + tid] = 0;
            }
            const int tot_p = a.tokens * a.top_k;
            for (int p = tid; p < tot_p; p += (int)blockDim.x) {
                a.expert_offsets[a.n_experts + 8 + p] = 0;
            }
        }
        lf_pdl_wait();
        const int row = blk;
        const bf16_t* src = a.x + (int64_t)row * h;
        if ((a.is_mxfp8 & 1) != 0) {
            const int n_blks = h >> 5;
            uint8_t* dst_q = a.x_q + (int64_t)row * h;
            uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
            const int nwarps_q = (int)blockDim.x >> 5;
            for (int b = wid; b < n_blks; b += nwarps_q) {
                float val = lf_bf(__ldg(src + b * 32 + lane));
                float bmax = lf_warp_max(fabsf(val));
                uint8_t ue = 0;
                float inv = 0.f;
                if (bmax > 0.f) {
                    float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
                    ue = lf_e8m0_from_pow2(p2);
                    inv = 1.f / p2;
                }
                if (lane == 0) dst_s[b] = ue;
                dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
            }
        } else {
            __shared__ float s_red_q[32];
            __shared__ float s_scales_q[3];
            const int n_blks = h >> 4;
            if ((h == 2304 || h == 2048) && blockDim.x >= n_blks) {
                // Single-pass register-resident NVFP4 quant (`tid < n_blks` holds all 16 BF16s of block `tid` in regs!)
                float v[16];
                float lmax = 0.f;
                if (tid < n_blks) {
                    const uint4* blk8 = (const uint4*)(src + tid * 16);
                    uint4 u0 = __ldg(blk8);
                    uint4 u1 = __ldg(blk8 + 1);
                    const bf16_t* b0 = (const bf16_t*)&u0;
                    const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = lf_bf(b0[i]);
                        v[8 + i] = lf_bf(b1[i]);
                        lmax = fmaxf(lmax, fmaxf(fabsf(v[i]), fabsf(v[8 + i])));
                    }
                }
                float amax = ink2_block_max(lmax, s_red_q);
                if (tid == 0) {
                    a.x_amax[row] = amax;
                    if (amax > 0.f) {
                        float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                        s_scales_q[0] = enc;
                        s_scales_q[1] = __fdiv_rn(1.f, enc);
                        s_scales_q[2] = __fmul_rn(amax, 1.f / 1536.f);
                    } else {
                        s_scales_q[0] = 0.f;
                        s_scales_q[1] = 0.f;
                        s_scales_q[2] = 0.f;
                    }
                }
                __syncthreads();
                if (tid < n_blks) {
                    uint64_t p64;
                    uint8_t sc;
                    ink2_quant_nvfp4_blk16_hoisted(v, amax, s_scales_q[0], s_scales_q[1], s_scales_q[2], p64, sc);
                    ((uint64_t*)(a.x_q + (int64_t)row * (h / 2)))[tid] = p64;
                    (a.x_scale + (int64_t)row * n_blks)[tid] = sc;
                }
                return;
            }
            float lmax = 0.f;
            if ((h & 7) == 0) {
                const uint4* s8 = (const uint4*)src;
                const int n8 = h >> 3;
                for (int i = tid; i < n8; i += (int)blockDim.x) {
                    uint4 u = s8[i];
                    const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
                }
            } else {
                for (int c = tid; c < h; c += (int)blockDim.x) {
                    lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
                }
            }
            float amax = ink2_block_max(lmax, s_red_q);
            if (tid == 0) {
                a.x_amax[row] = amax;
                if (amax > 0.f) {
                    float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                    s_scales_q[0] = enc;
                    s_scales_q[1] = __fdiv_rn(1.f, enc);
                    s_scales_q[2] = __fmul_rn(amax, 1.f / 1536.f);
                } else {
                    s_scales_q[0] = 0.f;
                    s_scales_q[1] = 0.f;
                    s_scales_q[2] = 0.f;
                }
            }
            __syncthreads();

            float enc = s_scales_q[0], dec = s_scales_q[1], out_s = s_scales_q[2];
            uint64_t* dst_p = (uint64_t*)(a.x_q + (int64_t)row * (h / 2));
            uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
            for (int b = tid; b < n_blks; b += (int)blockDim.x) {
                float v[16];
                const uint4* blk8 = (const uint4*)(src + b * 16);
                uint4 u0 = blk8[0], u1 = blk8[1];
                const bf16_t* b0 = (const bf16_t*)&u0;
                const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = lf_bf(b0[i]);
                    v[8 + i] = lf_bf(b1[i]);
                }
                uint64_t p64;
                uint8_t sc;
                ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
                dst_p[b] = p64;
                dst_s[b] = sc;
            }
        }
        return;
    }

    // 2. Router GEMM/GEMV CTAs (`blk >= a.tokens`):
    //    - `gridDim.x == tokens + 8` (`8` BF16 Tensor-Core CTAs * `16` experts/CTA = `128` experts):
    //      8 warps K-split `2304` into `288` cols (`18` `m16n8k16` tiles/warp), evaluating ALL `1..16` tokens
    //      in parallel on Tensor Cores with 100% row-invariant bit-exactness between `m = 1` and `m = 2..16`!
    //    - `gridDim.x == tokens + 32` (`32` SIMT CTAs): 2 warps split `K = 2304`.
    //    - `gridDim.x == tokens + e_groups` (`16` SIMT CTAs): 1 warp per expert.
    const int rtr_blk = blk - a.tokens;
    const int e_groups = (a.n_experts + 7) >> 3;
    const bool tc8_rtr = (a.n_experts == 128 && h == 2304 && a.tokens <= 16 && (int)gridDim.x == a.tokens + 8);
    const bool split2_q4_rtr = (a.n_experts == 256 && h == 2048 && (int)gridDim.x == a.tokens + 64);
    const bool tc16_q4_rtr = (!split2_q4_rtr && a.n_experts == 256 && h == 2048 && a.tokens <= 16 && (int)gridDim.x == a.tokens + 16);
    const bool tc_rtr = tc8_rtr || tc16_q4_rtr;
    const bool split2_rtr = (!tc_rtr && !split2_q4_rtr && a.n_experts == 128 && h == 2304 && (int)gridDim.x == a.tokens + 32);
    const bool weight_once = tc_rtr || split2_rtr || split2_q4_rtr || ((int)gridDim.x <= a.tokens + e_groups);
    const int rtr_ctas = tc8_rtr ? 8 : (split2_q4_rtr ? 64 : (tc16_q4_rtr ? 16 : (split2_rtr ? 32 : (weight_once ? e_groups : (a.tokens * e_groups)))));
    if (rtr_blk >= rtr_ctas || a.tokens <= 0 || a.tokens > 64) {
        lf_pdl_wait();
        return;
    }

    union TailSmem {
        float tc_acc[8][16][16];
        struct {
            int32_t counts[256];
            int32_t cursor[256];
            int32_t ids[512];
        } fast;
        struct {
            float sel[8][256];
            float log[8][256];
            int32_t counts[512];
            int32_t cursor[512];
        } gen;
    };
    __shared__ TailSmem tsm;

    volatile float* logits_vol = (volatile float*)a.logits_scratch;

    if (tc_rtr) {
        const int e0 = rtr_blk * 16;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int k_per_w = h >> 3; // 288 for h=2304, 256 for h=2048
        const int n_ks = k_per_w >> 4; // 18 for h=2304, 16 for h=2048
        const int k_base = wid * k_per_w;
        uint32_t af_pre[3][4];
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            int k0 = k_base + ks * 16;
            af_pre[ks][0] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + g)     * h + k0 + 2 * t));
            af_pre[ks][1] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + 8 + g) * h + k0 + 2 * t));
            af_pre[ks][2] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + g)     * h + k0 + 8 + 2 * t));
            af_pre[ks][3] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + 8 + g) * h + k0 + 8 + 2 * t));
        }
        lf_pdl_wait();

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ks = 0; ks < n_ks; ++ks) {
            int k0 = k_base + ks * 16;
            uint32_t af[4];
            if (ks < 3) {
                af[0] = af_pre[ks][0]; af[1] = af_pre[ks][1];
                af[2] = af_pre[ks][2]; af[3] = af_pre[ks][3];
            } else {
                af[0] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + g)     * h + k0 + 2 * t));
                af[1] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + 8 + g) * h + k0 + 2 * t));
                af[2] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + g)     * h + k0 + 8 + 2 * t));
                af[3] = __ldg((const uint32_t*)(a.gate_w + (int64_t)(e0 + 8 + g) * h + k0 + 8 + 2 * t));
            }
            uint32_t b0 = (g < a.tokens) ? *(const uint32_t*)(a.x + (int64_t)g * h + k0 + 2 * t) : 0u;
            uint32_t b1 = (g < a.tokens) ? *(const uint32_t*)(a.x + (int64_t)g * h + k0 + 8 + 2 * t) : 0u;
#if LF_ARCH >= 800
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b0), "r"(b1));
#else
            for (int col_off = 0; col_off < 2; ++col_off) {
                int n_c = 2 * t + col_off;
                int b_src = n_c << 2;
                float s0 = 0.f, s1 = 0.f;
                for (int hk = 0; hk < 2; ++hk) {
                    for (int ki = 0; ki < 4; ++ki) {
                        uint32_t aw0 = __shfl_sync(0xffffffffu, hk == 0 ? af[0] : af[2], (g << 2) | ki);
                        uint32_t aw1 = __shfl_sync(0xffffffffu, hk == 0 ? af[1] : af[3], (g << 2) | ki);
                        uint32_t bw  = __shfl_sync(0xffffffffu, hk == 0 ? b0 : b1, b_src | ki);
                        const bf16_t* a0p = (const bf16_t*)&aw0;
                        const bf16_t* a1p = (const bf16_t*)&aw1;
                        const bf16_t* bp  = (const bf16_t*)&bw;
                        s0 = fmaf(lf_bf(a0p[0]), lf_bf(bp[0]), fmaf(lf_bf(a0p[1]), lf_bf(bp[1]), s0));
                        s1 = fmaf(lf_bf(a1p[0]), lf_bf(bp[0]), fmaf(lf_bf(a1p[1]), lf_bf(bp[1]), s1));
                    }
                }
                acc0[col_off] += s0;
                acc0[2 + col_off] += s1;
            }
#endif
            if (a.tokens > 8) {
                uint32_t b2 = (8 + g < a.tokens) ? *(const uint32_t*)(a.x + (int64_t)(8 + g) * h + k0 + 2 * t) : 0u;
                uint32_t b3 = (8 + g < a.tokens) ? *(const uint32_t*)(a.x + (int64_t)(8 + g) * h + k0 + 8 + 2 * t) : 0u;
#if LF_ARCH >= 800
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b2), "r"(b3));
#else
                for (int col_off = 0; col_off < 2; ++col_off) {
                    int n_c = 2 * t + col_off;
                    int b_src = n_c << 2;
                    float s0 = 0.f, s1 = 0.f;
                    for (int hk = 0; hk < 2; ++hk) {
                        for (int ki = 0; ki < 4; ++ki) {
                            uint32_t aw0 = __shfl_sync(0xffffffffu, hk == 0 ? af[0] : af[2], (g << 2) | ki);
                            uint32_t aw1 = __shfl_sync(0xffffffffu, hk == 0 ? af[1] : af[3], (g << 2) | ki);
                            uint32_t bw  = __shfl_sync(0xffffffffu, hk == 0 ? b2 : b3, b_src | ki);
                            const bf16_t* a0p = (const bf16_t*)&aw0;
                            const bf16_t* a1p = (const bf16_t*)&aw1;
                            const bf16_t* bp  = (const bf16_t*)&bw;
                            s0 = fmaf(lf_bf(a0p[0]), lf_bf(bp[0]), fmaf(lf_bf(a0p[1]), lf_bf(bp[1]), s0));
                            s1 = fmaf(lf_bf(a1p[0]), lf_bf(bp[0]), fmaf(lf_bf(a1p[1]), lf_bf(bp[1]), s1));
                        }
                    }
                    acc1[col_off] += s0;
                    acc1[2 + col_off] += s1;
                }
#endif
            }
        }
        tsm.tc_acc[wid][2 * t + 0][g] = acc0[0];
        tsm.tc_acc[wid][2 * t + 1][g] = acc0[1];
        tsm.tc_acc[wid][2 * t + 0][8 + g] = acc0[2];
        tsm.tc_acc[wid][2 * t + 1][8 + g] = acc0[3];
        if (a.tokens > 8) {
            tsm.tc_acc[wid][8 + 2 * t + 0][g] = acc1[0];
            tsm.tc_acc[wid][8 + 2 * t + 1][g] = acc1[1];
            tsm.tc_acc[wid][8 + 2 * t + 0][8 + g] = acc1[2];
            tsm.tc_acc[wid][8 + 2 * t + 1][8 + g] = acc1[3];
        }
        __syncthreads();

        const int out_tok = tid >> 4;
        const int out_eloc = tid & 15;
        if (out_tok < a.tokens) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += tsm.tc_acc[w][out_tok][out_eloc];
            logits_vol[(int64_t)out_tok * a.n_experts + e0 + out_eloc] = sum;
        }
    } else if (split2_rtr) {
        __shared__ float s_rtr_hi[4][64];
        const int exp_loc = wid >> 1;
        const int k_half = wid & 1;
        const int e = rtr_blk * 4 + exp_loc;
        const uint4* w8 = (const uint4*)(a.gate_w + (int64_t)e * 2304);
        uint4 wr[5];
        if (k_half == 0) {
#pragma unroll
            for (int u = 0; u < 5; ++u) wr[u] = __ldg(w8 + u * 32 + lane);
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) wr[u] = __ldg(w8 + (5 + u) * 32 + lane);
        }
        if (a.tokens > 0) {
            lf_pdl_wait();
        }
        float my_lo0 = 0.f, my_lo1 = 0.f;
        for (int rtr_tok = 0; rtr_tok < a.tokens; ++rtr_tok) {
            const uint4* x8 = (const uint4*)(a.x + (int64_t)rtr_tok * 2304);
            float acc = 0.f;
            if (k_half == 0) {
#pragma unroll
                for (int u = 0; u < 5; ++u) {
                    uint4 xu = x8[u * 32 + lane];
                    const bf16_t* xb = (const bf16_t*)&xu;
                    const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
                }
                float s = lf_warp_sum(acc);
                if (lane == rtr_tok) my_lo0 = s;
                if (lane + 32 == rtr_tok) my_lo1 = s;
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint4 xu = x8[(5 + u) * 32 + lane];
                    const bf16_t* xb = (const bf16_t*)&xu;
                    const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
                }
                float s = lf_warp_sum(acc);
                if (lane == 0) s_rtr_hi[exp_loc][rtr_tok] = s;
            }
        }
        __syncthreads();
        if (k_half == 0) {
            if (lane < a.tokens) {
                logits_vol[(int64_t)lane * 128 + e] = my_lo0 + s_rtr_hi[exp_loc][lane];
            }
            if (lane + 32 < a.tokens) {
                logits_vol[(int64_t)(lane + 32) * 128 + e] = my_lo1 + s_rtr_hi[exp_loc][lane + 32];
            }
        }
    } else if (split2_q4_rtr) {
        __shared__ float s_rtr_hi[4][64];
        const int exp_loc = wid >> 1;
        const int k_half = wid & 1;
        const int e = rtr_blk * 4 + exp_loc;
        const uint4* w8 = (const uint4*)(a.gate_w + (int64_t)e * 2048);
        uint4 wr[4];
        int u_base = k_half * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) wr[u] = __ldg(w8 + (u_base + u) * 32 + lane);
        if (a.tokens > 0) {
            lf_pdl_wait();
        }
        float my_lo0 = 0.f, my_lo1 = 0.f;
        for (int rtr_tok = 0; rtr_tok < a.tokens; ++rtr_tok) {
            const uint4* x8 = (const uint4*)(a.x + (int64_t)rtr_tok * 2048);
            float acc = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xu = x8[(u_base + u) * 32 + lane];
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
            float s = lf_warp_sum(acc);
            if (k_half == 0) {
                if (lane == rtr_tok) my_lo0 = s;
                if (lane + 32 == rtr_tok) my_lo1 = s;
            } else if (lane == 0) {
                s_rtr_hi[exp_loc][rtr_tok] = s;
            }
        }
        __syncthreads();
        if (k_half == 0) {
            if (lane < a.tokens) {
                logits_vol[(int64_t)lane * 256 + e] = my_lo0 + s_rtr_hi[exp_loc][lane];
            }
            if (lane + 32 < a.tokens) {
                logits_vol[(int64_t)(lane + 32) * 256 + e] = my_lo1 + s_rtr_hi[exp_loc][lane + 32];
            }
        }
    } else if (weight_once && h == 2048) {
        const int e = rtr_blk * 8 + wid;
        if (e < a.n_experts) {
            const uint4* w8 = (const uint4*)(a.gate_w + (int64_t)e * 2048);
            uint4 wr[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                wr[u] = __ldg(w8 + u * 32 + lane);
            }
            if (a.tokens > 0) {
                lf_pdl_wait();
            }
            for (int rtr_tok = 0; rtr_tok < a.tokens; ++rtr_tok) {
                const uint4* x8 = (const uint4*)(a.x + (int64_t)rtr_tok * 2048);
                float acc = 0.f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint4 xu = x8[u * 32 + lane];
                    const bf16_t* xb = (const bf16_t*)&xu;
                    const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
                }
                float s = lf_warp_sum(acc);
                if (lane == 0) logits_vol[(int64_t)rtr_tok * a.n_experts + e] = s;
            }
        }
    } else if (weight_once && h == 2304) {
        const int e = rtr_blk * 8 + wid;
        if (e < a.n_experts) {
        // Preload ALL 9 `uint4`s (72 BF16s/lane = 2304 cols) of `gate_w[e]` BEFORE `lf_pdl_wait()`!
        const uint4* w8 = (const uint4*)(a.gate_w + (int64_t)e * 2304);
        uint4 wr[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            wr[u] = __ldg(w8 + u * 32 + lane);
        }
        if (a.tokens > 0) {
            lf_pdl_wait();
        }

        for (int rtr_tok = 0; rtr_tok < a.tokens; ++rtr_tok) {
            const uint4* x8 = (const uint4*)(a.x + (int64_t)rtr_tok * 2304);
            float acc = 0.f;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                uint4 xu = x8[u * 32 + lane];
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wr[u];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
            float s = lf_warp_sum(acc);
            if (lane == 0) logits_vol[(int64_t)rtr_tok * a.n_experts + e] = s;
        }
        }
    } else {
        const int e_grp = weight_once ? rtr_blk : (rtr_blk % e_groups);
        const int e = e_grp * 8 + wid;
        lf_pdl_wait();
        if (e < a.n_experts) {
            int t_lo = weight_once ? 0 : (rtr_blk / e_groups);
            int t_hi = weight_once ? a.tokens : (t_lo + 1);
            const bf16_t* wr_ptr = a.gate_w + (int64_t)e * h;
            for (int rtr_tok = t_lo; rtr_tok < t_hi; ++rtr_tok) {
                const bf16_t* xr = a.x + (int64_t)rtr_tok * h;
                float acc = 0.f;
                if ((h & 7) == 0) {
                    const uint4* x8 = (const uint4*)xr;
                    const uint4* w8 = (const uint4*)wr_ptr;
                    const int n8 = h >> 3;
                    for (int i = lane; i < n8; i += 32) {
                        uint4 xu = x8[i];
                        uint4 wu = __ldg(w8 + i);
                        const bf16_t* xb = (const bf16_t*)&xu;
                        const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
                    }
                } else {
                    for (int c = lane; c < h; c += 32) acc = fmaf(lf_bf(xr[c]), lf_bf(wr_ptr[c]), acc);
                }
                float s = lf_warp_sum(acc);
                if (lane == 0) logits_vol[(int64_t)rtr_tok * a.n_experts + e] = s;
            }
        }
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (tid == 0) {
        int prev = atomicAdd(&a.expert_offsets[a.n_experts + 1], 1);
        if (prev + 1 == rtr_ctas) {
            a.expert_offsets[a.n_experts + 1] = 0;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // 3. Last retiring router CTA runs `topk8` + warp-scan `build_offsets` in place (`STACK:0` unrolled for `top_k == 8`).
    const bool softmax_route = (a.is_mxfp8 & 8) != 0;
    if (a.n_experts <= 256 && a.top_k == 8 && a.tokens <= 64) {
        for (int tok_base = 0; tok_base < a.tokens; tok_base += 8) {
            int tok = tok_base + wid;
            if (tok < a.tokens) {
                volatile const float* lf = logits_vol + (int64_t)tok * a.n_experts;
                int32_t* out_i = a.out_ids + (int64_t)tok * 8;
                float* out_w = a.out_weights + (int64_t)tok * 8;

                float r_sel[8] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                float r_val[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int ex = lane + 32 * q;
                    if (ex < a.n_experts) {
                        float l = lf[ex];
                        if (softmax_route) {
                            r_val[q] = l;
                            r_sel[q] = l + (a.bias ? __ldg(a.bias + ex) : 0.f);
                        } else {
                            float sig = 1.f / (1.f + expf(-l));
                            r_val[q] = sig;
                            r_sel[q] = sig + (a.bias ? __ldg(a.bias + ex) : 0.f);
                        }
                    }
                }
                float val8[8];
                float max_val = -FLT_MAX;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        int ex = lane + 32 * q;
                        if (r_sel[q] > best_s || (r_sel[q] == best_s && ex < best_e)) {
                            best_s = r_sel[q];
                            best_e = ex;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    int win_lane = best_e & 31;
                    int win_q = best_e >> 5;
                    float my_win = (win_q < 4)
                        ? ((win_q < 2) ? (win_q == 0 ? r_val[0] : r_val[1]) : (win_q == 2 ? r_val[2] : r_val[3]))
                        : ((win_q < 6) ? (win_q == 4 ? r_val[4] : r_val[5]) : (win_q == 6 ? r_val[6] : r_val[7]));
                    float v_win = __shfl_sync(0xffffffffu, my_win, win_lane);
                    val8[k] = v_win;
                    max_val = fmaxf(max_val, v_win);
                    if (lane == 0) {
                        out_i[k] = best_e;
                        tsm.fast.ids[tok * 8 + k] = best_e;
                    }
                    if (lane == win_lane) {
                        if (win_q == 0) r_sel[0] = -FLT_MAX;
                        else if (win_q == 1) r_sel[1] = -FLT_MAX;
                        else if (win_q == 2) r_sel[2] = -FLT_MAX;
                        else if (win_q == 3) r_sel[3] = -FLT_MAX;
                        else if (win_q == 4) r_sel[4] = -FLT_MAX;
                        else if (win_q == 5) r_sel[5] = -FLT_MAX;
                        else if (win_q == 6) r_sel[6] = -FLT_MAX;
                        else r_sel[7] = -FLT_MAX;
                    }
                }
                if (lane == 0) {
                    float sum = 0.f;
                    if (softmax_route) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            val8[k] = expf(val8[k] - max_val);
                            sum += val8[k];
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 8; ++k) sum += val8[k];
                    }
                    float inv = a.route_scale / sum;
#pragma unroll
                    for (int k = 0; k < 8; ++k) out_w[k] = val8[k] * inv;
                }
            }
        }
        __syncthreads();

        const bool want_bdesc = ((a.is_mxfp8 & 4) != 0);
        uint32_t* bdesc = (uint32_t*)(a.expert_offsets + a.n_experts + 16);
        if (want_bdesc && a.tokens == 1) {
            if (tid < 8) {
                int ex = tsm.fast.ids[tid];
                bdesc[1 + tid] = ((uint32_t)ex & 0x3FFu) | ((uint32_t)tid << 10) | (1u << 20);
                a.dst2src[tid] = tid;
            }
            if (tid == 0) {
                bdesc[0] = 8u;
            }
            lf_pdl_launch();
            return;
        }

        const int total_pairs = a.tokens * 8;
        if (tid < a.n_experts) tsm.fast.counts[tid] = 0;
        __syncthreads();
        for (int p = tid; p < total_pairs; p += 256) {
            int ex = tsm.fast.ids[p];
            unsigned same = __match_any_sync(__activemask(), ex);
            int leader = __ffs(same) - 1;
            if (lane == leader && ex >= 0 && ex < a.n_experts) {
                atomicAdd(&tsm.fast.counts[ex], __popc(same));
            }
        }
        __syncthreads();
        if (wid == 0) {
            int running = 0;
            int b_run = 0;
            for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
                int ex = base_e + lane;
                int cnt = (ex < a.n_experts) ? tsm.fast.counts[ex] : 0;
                int scan = cnt;
                int nb = (cnt + 7) >> 3;
                int bscan = nb;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int n = __shfl_up_sync(0xffffffffu, scan, off);
                    int bn = __shfl_up_sync(0xffffffffu, bscan, off);
                    if (lane >= off) {
                        scan += n;
                        bscan += bn;
                    }
                }
                int excl = running + scan - cnt;
                if (ex < a.n_experts) {
                    a.expert_offsets[ex] = excl;
                    tsm.fast.cursor[ex] = excl;
                }
                if (want_bdesc) {
                    int b0 = b_run + bscan - nb;
                    for (int r = 0; r < nb; ++r) {
                        if (b0 + r < 512) {
                            int c_sub = min(8, cnt - (r << 3));
                            bdesc[1 + b0 + r] = ((uint32_t)ex & 0x3FFu)
                                | (((uint32_t)(excl + (r << 3)) & 0x3FFu) << 10)
                                | ((uint32_t)c_sub << 20);
                        }
                    }
                }
                running += __shfl_sync(0xffffffffu, scan, 31);
                b_run += __shfl_sync(0xffffffffu, bscan, 31);
            }
            if (lane == 0) {
                a.expert_offsets[a.n_experts] = running;
                if (want_bdesc) bdesc[0] = (uint32_t)min(b_run, 512);
            }
        }
        __syncthreads();
        for (int p = tid; p < total_pairs; p += 256) {
            int ex = tsm.fast.ids[p];
            if (ex >= 0 && ex < a.n_experts) {
                int pos = atomicAdd(&tsm.fast.cursor[ex], 1);
                a.dst2src[pos] = p;
            }
        }
        lf_pdl_launch();
        return;
    }

    for (int tok_base = 0; tok_base < a.tokens; tok_base += 8) {
        int tok = tok_base + wid;
        if (tok < a.tokens) {
            volatile const float* lf = logits_vol + (int64_t)tok * a.n_experts;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            {
                float max_lp = -FLT_MAX;
                for (int ex = lane; ex < a.n_experts; ex += 32) {
                    float l = lf[ex];
                    tsm.gen.log[wid][ex] = l;
                    if (softmax_route) {
                        tsm.gen.sel[wid][ex] = l + (a.bias ? a.bias[ex] : 0.f);
                    } else {
                        float sig = 1.f / (1.f + expf(-l));
                        tsm.gen.sel[wid][ex] = sig + (a.bias ? a.bias[ex] : 0.f);
                    }
                }
                __syncwarp();
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
                    for (int ex = lane; ex < a.n_experts; ex += 32) {
                        float sv = tsm.gen.sel[wid][ex];
                        if (sv > best_s || (sv == best_s && ex < best_e)) {
                            best_s = sv;
                            best_e = ex;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    float x = tsm.gen.log[wid][best_e];
                    float lp = softmax_route ? x : (fminf(x, 0.f) - log1pf(expf(-fabsf(x))));
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) {
                        out_i[k] = best_e;
                        out_w[k] = lp;
                        tsm.gen.sel[wid][best_e] = -FLT_MAX;
                    }
                    __syncwarp();
                }
                if (lane == 0) {
                    float sum = 0.f;
                    for (int k = 0; k < a.top_k; ++k) {
                        float e_lp = expf(out_w[k] - max_lp);
                        out_w[k] = e_lp;
                        sum += e_lp;
                    }
                    float inv = a.route_scale / sum;
                    for (int k = 0; k < a.top_k; ++k) {
                        out_w[k] *= inv;
                    }
                }
            }
        }
        __syncthreads();
    }

    const int total_pairs = a.tokens * a.top_k;
    for (int ex = tid; ex < a.n_experts; ex += (int)blockDim.x) tsm.gen.counts[ex] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += (int)blockDim.x) {
        int ex = a.out_ids[i];
        if (ex >= 0 && ex < a.n_experts) atomicAdd(&tsm.gen.counts[ex], 1);
    }
    __syncthreads();
    if (wid == 0) {
        const bool want_bdesc = ((a.is_mxfp8 & 4) != 0) && (a.tokens <= 64);
        uint32_t* bdesc = (uint32_t*)(a.expert_offsets + a.n_experts + 16);
        int running = 0;
        int b_run = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < a.n_experts) ? tsm.gen.counts[ex] : 0;
            int scan = cnt;
            int nb = (cnt + 7) >> 3;
            int bscan = nb;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                int bn = __shfl_up_sync(0xffffffffu, bscan, off);
                if (lane >= off) {
                    scan += n;
                    bscan += bn;
                }
            }
            int excl = running + scan - cnt;
            if (ex < a.n_experts) {
                a.expert_offsets[ex] = excl;
                tsm.gen.cursor[ex] = excl;
            }
            if (want_bdesc) {
                int b0 = b_run + bscan - nb;
                for (int r = 0; r < nb; ++r) {
                    if (b0 + r < 512) {
                        int c_sub = min(8, cnt - (r << 3));
                        bdesc[1 + b0 + r] = ((uint32_t)ex & 0x3FFu)
                            | (((uint32_t)(excl + (r << 3)) & 0x3FFu) << 10)
                            | ((uint32_t)c_sub << 20);
                    }
                }
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
            b_run += __shfl_sync(0xffffffffu, bscan, 31);
        }
        if (lane == 0) {
            a.expert_offsets[a.n_experts] = running;
            if (want_bdesc) {
                bdesc[0] = (uint32_t)min(b_run, 512);
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < total_pairs; i += (int)blockDim.x) {
        int ex = a.out_ids[i];
        if (ex >= 0 && ex < a.n_experts) {
            int pos = atomicAdd(&tsm.gen.cursor[ex], 1);
            a.dst2src[pos] = i;
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// Single-Launch Co-Resident Persistent MoE Megakernels (`m = 1..8`, SM80+)
// Fuse `w13 + capped_SwiGLU + quant_mid + w2` into ONE kernel launch with
// dynamic work-stealing and `L2::evict_first` weight streaming (`-96` nodes/pass).
// ============================================================================

LF_DEV uint32_t ink2_ld_cg_u32(const void* p) {
#if LF_ARCH >= 800
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *(const volatile uint32_t*)p;
#endif
}

LF_DEV uint8_t ink2_ld_cg_u8(const void* p) {
#if LF_ARCH >= 800
    uint16_t v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return (uint8_t)v;
#else
    return *(const volatile uint8_t*)p;
#endif
}

LF_DEV uint4 ink2_ld_cg_u4(const void* p) {
#if LF_ARCH >= 800
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    const volatile uint32_t* u = (const volatile uint32_t*)p;
    return make_uint4(u[0], u[1], u[2], u[3]);
#endif
}

LF_DEV void ink2_persistent_grid_sync(uint32_t* arrive_and_epoch) {
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
#if LF_ARCH >= 700
        uint32_t cur_ep;
        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(cur_ep) : "l"(arrive_and_epoch + 1));
        uint32_t prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(arrive_and_epoch) : "memory");
        if (prev + 1u == (uint32_t)gridDim.x) {
            asm volatile("st.relaxed.gpu.u32 [%0], 0;" :: "l"(arrive_and_epoch) : "memory");
            asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(arrive_and_epoch + 1), "r"(cur_ep + 1u) : "memory");
        } else {
            for (;;) {
                uint32_t seen;
                asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(seen) : "l"(arrive_and_epoch + 1) : "memory");
                if (seen != cur_ep) break;
                asm volatile("nanosleep.u32 32;");
            }
        }
#else
        volatile uint32_t* ep_v = (volatile uint32_t*)(arrive_and_epoch + 1);
        uint32_t cur_ep = *ep_v;
        uint32_t prev = atomicAdd(arrive_and_epoch, 1u);
        if (prev + 1u == (uint32_t)gridDim.x) {
            arrive_and_epoch[0] = 0u;
            __threadfence();
            *ep_v = cur_ep + 1u;
        } else {
            while (*ep_v == cur_ep) {}
        }
#endif
    }
    __syncthreads();
}

LF_KERNEL(ink2_nvfp4_mlp_persistent, Ink2MoeNvfp4Args) {
    __shared__ int32_t s_off[257];
    __shared__ uint16_t s_beid[128];
    __shared__ uint16_t s_bbase[128];
    __shared__ uint8_t s_bcnt[128];
    __shared__ int32_t s_tot_batches;
    __shared__ uint32_t s_wi;
    __shared__ uint32_t s_pmax[4][8];
    __shared__ float s_scales[3];
    __shared__ __align__(16) uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint32_t s_rs[4][4][16];

    lf_pdl_wait();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 128) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int e = base_e + lane;
            int cnt = (e < a.n_experts) ? (s_off[e + 1] - s_off[e]) : 0;
            int nb = (cnt + 7) >> 3;
            int scan = nb;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) scan += n;
            }
            int b0 = running + scan - nb;
            for (int r = 0; r < nb; ++r) {
                int bi = b0 + r;
                if (bi < 128) {
                    s_beid[bi] = (uint16_t)e;
                    s_bbase[bi] = (uint16_t)(s_off[e] + (r << 3));
                    s_bcnt[bi] = (uint8_t)min(8, cnt - (r << 3));
                }
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) s_tot_batches = min(running, 128);
    }
    __syncthreads();

    const int tot_batches = s_tot_batches;
    uint32_t* sync_u32 = (uint32_t*)(a.expert_offsets + a.n_experts + 2);
    uint32_t* mid_amax_u32 = (uint32_t*)(a.expert_offsets + a.n_experts + 8);
    const uint64_t ev_pol = ink2_evict_first_policy();
    const bool repacked = (a._pad & 1) != 0;

    // ---------------- Phase 1: Dynamic W13 + Capped SwiGLU + per-pair amax ----------------
    const int K1 = a.hidden;
    const int M1 = 2 * a.inter;
    const int k64_1 = K1 >> 6;
    const int groups_1 = (M1 + 63) >> 6;
    const uint32_t tot_w13 = (uint32_t)(tot_batches * groups_1);
    const float rcp13 = 1.f / (1536.f * a.w13_denom[0]);

    for (;;) {
        __syncthreads();
        if (tid == 0) s_wi = atomicAdd(&sync_u32[0], 1u);
        __syncthreads();
        uint32_t wi = s_wi;
        if (wi >= tot_w13) break;

        int bi = (int)(wi / (uint32_t)groups_1);
        int grp = (int)(wi % (uint32_t)groups_1);
        int eid = (int)s_beid[bi];
        int base_pos = (int)s_bbase[bi];
        int cnt = (int)s_bcnt[bi];
        int m_tile = (grp * 4 + wid) * 16;

        float pmax0 = 0.f, pmax1 = 0.f;
        if (m_tile < M1) {
            const uint8_t* w_exp = a.w13 + (int64_t)eid * M1 * (K1 / 2);
            const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M1 * (K1 / 16);
            const bool qwen4_moe = (a._pad & 4) != 0;
            float w_amax = __ldg(a.w13_amax + (qwen4_moe ? 2 * eid : eid));
            float w_amax_u = qwen4_moe ? __ldg(a.w13_amax + 2 * eid + 1) : w_amax;

            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int my_tok = my_pid / a.top_k;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            float outer0 = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax * rcp13) : 0.f;
            float outer1 = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax * rcp13) : 0.f;
            float outer0_u = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax_u * rcp13) : 0.f;
            float outer1_u = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax_u * rcp13) : 0.f;
            float gamma0 = qwen4_moe ? 1.f : ((2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f);
            float gamma1 = qwen4_moe ? 1.f : ((2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f);
            const uint8_t* my_xr = a.x_q + (int64_t)my_tok * (K1 / 2);
            const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * (K1 / 16);

            float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
            if (repacked && k64_1 > 0) {
                int64_t tile_base = (int64_t)(m_tile >> 4) * k64_1;
                auto issue_s = [&](int ks_i) {
                    int st = ks_i & 3;
                    int64_t ti = tile_base + ks_i;
                    ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                    if (lane < 4) {
                        ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                    }
                    lf_cp_async_commit();
                };
                int prime = min(3, k64_1);
                for (int p = 0; p < prime; ++p) issue_s(p);
                for (int ks = 0; ks < k64_1; ++ks) {
                    if (ks + 3 < k64_1) { issue_s(ks + 3); lf_cp_async_wait<3>(); }
                    else if (ks + 2 < k64_1) { lf_cp_async_wait<2>(); }
                    else if (ks + 1 < k64_1) { lf_cp_async_wait<1>(); }
                    else { lf_cp_async_wait<0>(); }
                    __syncwarp();
                    int st = ks & 3;
                    uint4 q = s_rw[wid][st][lane];
                    uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                    uint32_t sfa = s_rs[wid][st][m_sf];
                    __syncwarp();
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = *(const uint32_t*)(xr + t0 * 4);
                        rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                        sfb = *(const uint32_t*)(my_xs + ks * 4);
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            } else
#endif
            {
                for (int ks = 0; ks < k64_1; ++ks) {
                    uint32_t ra[4], sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_1, K1, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = *(const uint32_t*)(xr + t0 * 4);
                        rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                        sfb = *(const uint32_t*)(my_xs + ks * 4);
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            }

            float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
            float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
            float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
            float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
            if ((g & 1) == 0) {
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
                if (2 * t0 < cnt) {
                    bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[0]) * outer0), lf_rbf(lf_rbf(partner0) * outer0_u), gamma0, a.gate_cap, a.up_cap));
                    bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[2]) * outer0), lf_rbf(lf_rbf(partner2) * outer0_u), gamma0, a.gate_cap, a.up_cap));
                    a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c0] = b0;
                    a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c1] = b1;
                    pmax0 = fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1)));
                }
                if (2 * t0 + 1 < cnt) {
                    bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[1]) * outer1), lf_rbf(lf_rbf(partner1) * outer1_u), gamma1, a.gate_cap, a.up_cap));
                    bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[3]) * outer1), lf_rbf(lf_rbf(partner3) * outer1_u), gamma1, a.gate_cap, a.up_cap));
                    a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c0] = b0;
                    a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c1] = b1;
                    pmax1 = fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1)));
                }
            }
#pragma unroll
            for (int mask = 16; mask >= 4; mask >>= 1) {
                pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, mask));
                pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, mask));
            }
        }
        if (g == 0) {
            s_pmax[wid][2 * t0] = __float_as_uint(pmax0);
            s_pmax[wid][2 * t0 + 1] = __float_as_uint(pmax1);
        }
        __syncthreads();
        if (tid < cnt) {
            uint32_t u = max(max(s_pmax[0][tid], s_pmax[1][tid]), max(s_pmax[2][tid], s_pmax[3][tid]));
            if (u > 0u) {
                atomicMax(&mid_amax_u32[a.dst2src[base_pos + tid]], u);
            }
        }
    }

    ink2_persistent_grid_sync(sync_u32 + 2);

    // ---------------- Phase 1.5: In-L2 `quant_mid` across co-resident CTAs ----------------
    const int tot_pairs = a.tokens * a.top_k;
    const int n_blks_mid = a.inter >> 4;
    for (int pid = (int)blockIdx.x; pid < tot_pairs; pid += (int)gridDim.x) {
        float amax = __uint_as_float(ink2_ld_cg_u32(&mid_amax_u32[pid]));
        if (tid == 0) {
            a.mid_amax[pid] = amax;
            if (amax > 0.f) {
                float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                s_scales[0] = enc;
                s_scales[1] = __fdiv_rn(1.f, enc);
                s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
            } else {
                s_scales[0] = 0.f;
                s_scales[1] = 0.f;
                s_scales[2] = 0.f;
            }
        }
        __syncthreads();
        float enc = s_scales[0], dec = s_scales[1], out_s = s_scales[2];
        const bf16_t* src_m = a.mid_bf16 + (int64_t)pid * a.inter;
        uint64_t* dst_p = (uint64_t*)(a.mid_q + (int64_t)pid * (a.inter / 2));
        uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks_mid;
        for (int b = tid; b < n_blks_mid; b += 128) {
            const uint4* blk8 = (const uint4*)(src_m + b * 16);
            uint4 u0 = ink2_ld_cg_u4(blk8);
            uint4 u1 = ink2_ld_cg_u4(blk8 + 1);
            const bf16_t* b0 = (const bf16_t*)&u0;
            const bf16_t* b1 = (const bf16_t*)&u1;
            float v[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = lf_bf(b0[i]);
                v[8 + i] = lf_bf(b1[i]);
            }
            uint64_t p64;
            uint8_t sc;
            ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
            dst_p[b] = p64;
            dst_s[b] = sc;
        }
        __syncthreads();
    }

    ink2_persistent_grid_sync(sync_u32 + 2);

    // ---------------- Phase 2: Dynamic W2 ----------------
    const int K2 = a.inter;
    const int M2 = a.hidden;
    const int k64_2 = K2 >> 6;
    const int groups_2 = (M2 + 63) >> 6;
    const uint32_t tot_w2 = (uint32_t)(tot_batches * groups_2);
    const float rcp2 = 1.f / (1536.f * a.w2_denom[0]);

    for (;;) {
        __syncthreads();
        if (tid == 0) s_wi = atomicAdd(&sync_u32[1], 1u);
        __syncthreads();
        uint32_t wi = s_wi;
        if (wi >= tot_w2) break;

        int bi = (int)(wi / (uint32_t)groups_2);
        int grp = (int)(wi % (uint32_t)groups_2);
        int eid = (int)s_beid[bi];
        int base_pos = (int)s_bbase[bi];
        int cnt = (int)s_bcnt[bi];
        int m_tile = (grp * 4 + wid) * 16;
        if (m_tile >= M2) continue;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M2 * (K2 / 2);
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M2 * (K2 / 16);
        const bool qwen4_moe = (a._pad & 4) != 0;
        float w_amax = __ldg(a.w2_amax + eid);

        int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
        int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
        int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
        float ma0 = (2 * t0 < cnt) ? __uint_as_float(ink2_ld_cg_u32(&a.mid_amax[ep_pid0])) : 0.f;
        float ma1 = (2 * t0 + 1 < cnt) ? __uint_as_float(ink2_ld_cg_u32(&a.mid_amax[ep_pid1])) : 0.f;
        float outer0 = ma0 * w_amax * rcp2 * (qwen4_moe && 2 * t0 < cnt ? a.weights[ep_pid0] : 1.f);
        float outer1 = ma1 * w_amax * rcp2 * (qwen4_moe && 2 * t0 + 1 < cnt ? a.weights[ep_pid1] : 1.f);
        const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * (K2 / 2);
        const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * (K2 / 16);

        float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
        if (repacked && k64_2 > 0) {
            int64_t tile_base = (int64_t)(m_tile >> 4) * k64_2;
            auto issue_s2 = [&](int ks_i) {
                int st = ks_i & 3;
                int64_t ti = tile_base + ks_i;
                ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                if (lane < 4) {
                    ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                }
                lf_cp_async_commit();
            };
            int prime = min(3, k64_2);
            for (int p = 0; p < prime; ++p) issue_s2(p);
            for (int ks = 0; ks < k64_2; ++ks) {
                if (ks + 3 < k64_2) { issue_s2(ks + 3); lf_cp_async_wait<3>(); }
                else if (ks + 2 < k64_2) { lf_cp_async_wait<2>(); }
                else if (ks + 1 < k64_2) { lf_cp_async_wait<1>(); }
                else { lf_cp_async_wait<0>(); }
                __syncwarp();
                int st = ks & 3;
                uint4 q = s_rw[wid][st][lane];
                uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                uint32_t sfa = s_rs[wid][st][m_sf];
                __syncwarp();
                uint32_t rb[2] = {0u, 0u};
                uint32_t sfb = 0u;
                if (g < cnt) {
                    const uint8_t* mr = my_mr + ks * 32;
                    rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                    rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                    sfb = ink2_ld_cg_u32(my_ms + ks * 4);
                }
                ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
            }
        } else
#endif
        {
            for (int ks = 0; ks < k64_2; ++ks) {
                uint32_t ra[4], sfa;
                ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_2, K2, lane, g, t0, m_sf, repacked);
                uint32_t rb[2] = {0u, 0u};
                uint32_t sfb = 0u;
                if (g < cnt) {
                    const uint8_t* mr = my_mr + ks * 32;
                    rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                    rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                    sfb = ink2_ld_cg_u32(my_ms + ks * 4);
                }
                ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
            }
        }

        if (2 * t0 < cnt) {
            a.partials[(int64_t)ep_pid0 * M2 + m_tile + g] = lf_rbf(d[0]) * outer0;
            a.partials[(int64_t)ep_pid0 * M2 + m_tile + g + 8] = lf_rbf(d[2]) * outer0;
        }
        if (2 * t0 + 1 < cnt) {
            a.partials[(int64_t)ep_pid1 * M2 + m_tile + g] = lf_rbf(d[1]) * outer1;
            a.partials[(int64_t)ep_pid1 * M2 + m_tile + g + 8] = lf_rbf(d[3]) * outer1;
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_mlp_persistent, Ink2MoeMxfp8Args) {
    __shared__ int32_t s_off[257];
    __shared__ uint16_t s_beid[128];
    __shared__ uint16_t s_bbase[128];
    __shared__ uint8_t s_bcnt[128];
    __shared__ int32_t s_tot_batches;
    __shared__ uint32_t s_wi;
    __shared__ float s_mid32[8][33];
    __shared__ __align__(16) uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint16_t s_rs16[4][4][16];

    lf_pdl_wait();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 128) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int e = base_e + lane;
            int cnt = (e < a.n_experts) ? (s_off[e + 1] - s_off[e]) : 0;
            int nb = (cnt + 7) >> 3;
            int scan = nb;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) scan += n;
            }
            int b0 = running + scan - nb;
            for (int r = 0; r < nb; ++r) {
                int bi = b0 + r;
                if (bi < 128) {
                    s_beid[bi] = (uint16_t)e;
                    s_bbase[bi] = (uint16_t)(s_off[e] + (r << 3));
                    s_bcnt[bi] = (uint8_t)min(8, cnt - (r << 3));
                }
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) s_tot_batches = min(running, 128);
    }
    __syncthreads();

    const int tot_batches = s_tot_batches;
    uint32_t* sync_u32 = (uint32_t*)(a.expert_offsets + a.n_experts + 2);
    const uint64_t ev_pol = ink2_evict_first_policy();
    const bool repacked = (a._pad & 1) != 0;

    // ---------------- Phase 1: Dynamic W13 + Capped SwiGLU + Inline MXFP8 Block Quant ----------------
    const int K1 = a.hidden;
    const int M1 = 2 * a.inter;
    const int k32_1 = K1 >> 5;
    const int groups_1 = a.inter >> 5; // 1 CTA (`4` warps) computes 32 SwiGLU cols = 1 MXFP8 block!
    const uint32_t tot_w13 = (uint32_t)(tot_batches * groups_1);

    for (;;) {
        __syncthreads();
        if (tid == 0) s_wi = atomicAdd(&sync_u32[0], 1u);
        __syncthreads();
        uint32_t wi = s_wi;
        if (wi >= tot_w13) break;

        int bi = (int)(wi / (uint32_t)groups_1);
        int grp = (int)(wi % (uint32_t)groups_1);
        int eid = (int)s_beid[bi];
        int base_pos = (int)s_bbase[bi];
        int cnt = (int)s_bcnt[bi];
        int m_tile = (grp * 4 + wid) * 16;

        if (m_tile < M1) {
            const uint8_t* w_exp = a.w13 + (int64_t)eid * M1 * K1;
            const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M1 * k32_1;

            int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
            int my_tok = my_pid / a.top_k;
            int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
            int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
            float gamma0 = (2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f;
            float gamma1 = (2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f;
            const uint8_t* my_xr = a.x_q + (int64_t)my_tok * K1;
            const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * k32_1;

            float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
            if (repacked && k32_1 > 0) {
                int64_t tile_base = (int64_t)(m_tile >> 4) * k32_1;
                int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_1 >> 1);
                auto issue_s = [&](int ks_i) {
                    int st = ks_i & 3;
                    int64_t ti = tile_base + ks_i;
                    int64_t pi = pair_base + (ks_i >> 1);
                    ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                    if (lane < 2) {
                        ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                    }
                    lf_cp_async_commit();
                };
                int prime = min(3, k32_1);
                for (int p = 0; p < prime; ++p) issue_s(p);
                for (int ks = 0; ks < k32_1; ++ks) {
                    if (ks + 3 < k32_1) { issue_s(ks + 3); lf_cp_async_wait<3>(); }
                    else if (ks + 2 < k32_1) { lf_cp_async_wait<2>(); }
                    else if (ks + 1 < k32_1) { lf_cp_async_wait<1>(); }
                    else { lf_cp_async_wait<0>(); }
                    __syncwarp();
                    int st = ks & 3;
                    uint4 q = s_rw[wid][st][lane];
                    uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                    uint16_t sp = s_rs16[wid][st][m_sf];
                    uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                    __syncwarp();
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = *(const uint32_t*)(xr + t0 * 4);
                        rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                        sfb = (uint32_t)my_xs[ks];
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
            } else
#endif
            {
                for (int ks = 0; ks < k32_1; ++ks) {
                    uint32_t ra[4], sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_1, K1, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = *(const uint32_t*)(xr + t0 * 4);
                        rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                        sfb = (uint32_t)my_xs[ks];
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
            }

            float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
            float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
            float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
            float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
            if ((g & 1) == 0) {
                int loc_c0 = wid * 8 + (g >> 1);
                int loc_c1 = wid * 8 + 4 + (g >> 1);
                if (2 * t0 < cnt) {
                    s_mid32[2 * t0][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[0]), lf_rbf(partner0), gamma0, a.gate_cap, a.up_cap));
                    s_mid32[2 * t0][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[2]), lf_rbf(partner2), gamma0, a.gate_cap, a.up_cap));
                }
                if (2 * t0 + 1 < cnt) {
                    s_mid32[2 * t0 + 1][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[1]), lf_rbf(partner1), gamma1, a.gate_cap, a.up_cap));
                    s_mid32[2 * t0 + 1][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[3]), lf_rbf(partner3), gamma1, a.gate_cap, a.up_cap));
                }
            }
        }
        __syncthreads();

        // Quantize all `cnt` 32-element MXFP8 blocks directly from `s_mid32` (`ZERO` `mid_bf16` round-trip!)
        for (int p = wid; p < cnt; p += 4) {
            int pid = a.dst2src[base_pos + p];
            float val = s_mid32[p][lane];
            float bmax = lf_warp_max(fabsf(val));
            uint8_t ue = 0;
            float inv = 0.f;
            if (bmax > 0.f) {
                float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
                ue = lf_e8m0_from_pow2(p2);
                inv = 1.f / p2;
            }
            if (lane == 0) a.mid_scale[(int64_t)pid * groups_1 + grp] = ue;
            a.mid_q[(int64_t)pid * a.inter + grp * 32 + lane] = lf_e4m3_from_f32(val * inv);
        }
        __syncthreads();
    }

    ink2_persistent_grid_sync(sync_u32 + 2);

    // ---------------- Phase 2: Dynamic W2 ----------------
    const int K2 = a.inter;
    const int M2 = a.hidden;
    const int k32_2 = K2 >> 5;
    const int groups_2 = (M2 + 63) >> 6;
    const uint32_t tot_w2 = (uint32_t)(tot_batches * groups_2);

    for (;;) {
        __syncthreads();
        if (tid == 0) s_wi = atomicAdd(&sync_u32[1], 1u);
        __syncthreads();
        uint32_t wi = s_wi;
        if (wi >= tot_w2) break;

        int bi = (int)(wi / (uint32_t)groups_2);
        int grp = (int)(wi % (uint32_t)groups_2);
        int eid = (int)s_beid[bi];
        int base_pos = (int)s_bbase[bi];
        int cnt = (int)s_bcnt[bi];
        int m_tile = (grp * 4 + wid) * 16;
        if (m_tile >= M2) continue;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M2 * K2;
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M2 * k32_2;

        int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
        int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
        int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
        const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * K2;
        const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * k32_2;

        float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
        if (repacked && k32_2 > 0) {
            int64_t tile_base = (int64_t)(m_tile >> 4) * k32_2;
            int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_2 >> 1);
            auto issue_s2 = [&](int ks_i) {
                int st = ks_i & 3;
                int64_t ti = tile_base + ks_i;
                int64_t pi = pair_base + (ks_i >> 1);
                ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                if (lane < 2) {
                    ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                }
                lf_cp_async_commit();
            };
            int prime = min(3, k32_2);
            for (int p = 0; p < prime; ++p) issue_s2(p);
            for (int ks = 0; ks < k32_2; ++ks) {
                if (ks + 3 < k32_2) { issue_s2(ks + 3); lf_cp_async_wait<3>(); }
                else if (ks + 2 < k32_2) { lf_cp_async_wait<2>(); }
                else if (ks + 1 < k32_2) { lf_cp_async_wait<1>(); }
                else { lf_cp_async_wait<0>(); }
                __syncwarp();
                int st = ks & 3;
                uint4 q = s_rw[wid][st][lane];
                uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                uint16_t sp = s_rs16[wid][st][m_sf];
                uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                __syncwarp();
                uint32_t rb[2] = {0u, 0u};
                uint32_t sfb = 0u;
                if (g < cnt) {
                    const uint8_t* mr = my_mr + ks * 32;
                    rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                    rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                    sfb = (uint32_t)ink2_ld_cg_u8(my_ms + ks);
                }
                ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
            }
        } else
#endif
        {
            for (int ks = 0; ks < k32_2; ++ks) {
                uint32_t ra[4], sfa;
                ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_2, K2, lane, g, t0, m_sf, repacked);
                uint32_t rb[2] = {0u, 0u};
                uint32_t sfb = 0u;
                if (g < cnt) {
                    const uint8_t* mr = my_mr + ks * 32;
                    rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                    rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                    sfb = (uint32_t)ink2_ld_cg_u8(my_ms + ks);
                }
                ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
            }
        }

        if (2 * t0 < cnt) {
            a.partials[(int64_t)ep_pid0 * M2 + m_tile + g] = lf_rbf(d[0]);
            a.partials[(int64_t)ep_pid0 * M2 + m_tile + g + 8] = lf_rbf(d[2]);
        }
        if (2 * t0 + 1 < cnt) {
            a.partials[(int64_t)ep_pid1 * M2 + m_tile + g] = lf_rbf(d[1]);
            a.partials[(int64_t)ep_pid1 * M2 + m_tile + g + 8] = lf_rbf(d[3]);
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// Dedicated High-Occupancy (`9.2 KiB` smem, `~64` regs -> `8` CTAs / `32` warps/SM!)
// Small-Batch (`m = 1..16`, `batch_size <= 8`) MoE Kernels with O(1) `bdesc` lookup
// and pre-`pdl_wait` `w2` weight ring priming!
// ============================================================================

LF_KERNEL(ink2_nvfp4_w13_m8, Ink2MoeNvfp4Args) {
    __shared__ __align__(16) uint4 s_rw[4][3][2][32];
    __shared__ __align__(16) uint32_t s_rs[4][3][2][16];

    if (a.tokens > 0) {
        lf_pdl_wait();
    }
    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const uint32_t tot_b = bdesc[0];
    const uint32_t bi = blockIdx.x;
    if (bi >= tot_b) {
        if (bi == 0) lf_pdl_launch();
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;
    const int M_total = 2 * a.inter;
    const bool split_m64 = (a._pad & 8) != 0;
    const int m_tile = ((int)blockIdx.y * 4 + wid) * (split_m64 ? 16 : 32);
    if (m_tile >= M_total) {
        if (bi == 0 && m_tile == 0) lf_pdl_launch();
        return;
    }

    const uint32_t pk = bdesc[1 + bi];
    const int eid = (int)(pk & 0x3FFu);
    const int base_pos = (int)((pk >> 10) & 0x3FFu);
    const int cnt = (int)(pk >> 20);
    const int K = a.hidden;
    const int k64_steps = K >> 6;
    const float rcp13 = 1.f / (1536.f * __ldg(a.w13_denom));
    const bool qwen4_moe = (a._pad & 4) != 0;
    const float w_amax = __ldg(a.w13_amax + (qwen4_moe ? 2 * eid : eid));
    const float w_amax_u = qwen4_moe ? __ldg(a.w13_amax + 2 * eid + 1) : w_amax;
    const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * (K / 2);
    const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * (K / 16);

    const int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
    const int my_tok = my_pid / a.top_k;
    const int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
    const int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
    const float outer0 = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax * rcp13) : 0.f;
    const float outer1 = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax * rcp13) : 0.f;
    const float outer0_u = (2 * t0 < cnt) ? (a.x_amax[ep_pid0 / a.top_k] * w_amax_u * rcp13) : 0.f;
    const float outer1_u = (2 * t0 + 1 < cnt) ? (a.x_amax[ep_pid1 / a.top_k] * w_amax_u * rcp13) : 0.f;
    const float gamma0 = qwen4_moe ? 1.f : ((2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f);
    const float gamma1 = qwen4_moe ? 1.f : ((2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f);
    const uint8_t* my_xr = a.x_q + (int64_t)my_tok * (K / 2);
    const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * (K / 16);
    const bool has_u1 = !split_m64 && (m_tile + 16 < M_total);

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    const bool repacked = (a._pad & 1) != 0;
#if LF_ARCH >= 800
    if (repacked && k64_steps > 0) {
        const uint64_t ev_pol = ink2_evict_first_policy();
        const int64_t tb0 = (int64_t)(m_tile >> 4) * k64_steps;
        const int64_t tb1 = tb0 + k64_steps;
        auto issue_stage = [&](int ks_i) {
            if (ks_i < k64_steps) {
                int st = ks_i % 3;
                int64_t ti0 = tb0 + ks_i;
                ink2_cp_async16_evict(&s_rw[wid][st][0][lane], ((const uint4*)w_exp) + ti0 * 32 + lane, ev_pol);
                if (lane < 4) {
                    ink2_cp_async16_evict(&s_rs[wid][st][0][lane * 4], ((const uint4*)ws_exp) + ti0 * 4 + lane, ev_pol);
                }
                if (has_u1) {
                    int64_t ti1 = tb1 + ks_i;
                    ink2_cp_async16_evict(&s_rw[wid][st][1][lane], ((const uint4*)w_exp) + ti1 * 32 + lane, ev_pol);
                    if (lane < 4) {
                        ink2_cp_async16_evict(&s_rs[wid][st][1][lane * 4], ((const uint4*)ws_exp) + ti1 * 4 + lane, ev_pol);
                    }
                }
            }
            lf_cp_async_commit();
        };
        issue_stage(0);
        issue_stage(1);
        for (int ks = 0; ks < k64_steps; ++ks) {
            issue_stage(ks + 2);
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* xr = my_xr + ks * 32;
                rb[0] = *(const uint32_t*)(xr + t0 * 4);
                rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                sfb = *(const uint32_t*)(my_xs + ks * 4);
            }
            lf_cp_async_wait<2>();
            __syncwarp();
            int st = ks % 3;
            uint4 q0 = s_rw[wid][st][0][lane];
            uint32_t ra0[4] = {q0.x, q0.y, q0.z, q0.w};
            uint32_t sfa0 = s_rs[wid][st][0][m_sf];
            if (has_u1) {
                uint4 q1 = s_rw[wid][st][1][lane];
                uint32_t ra1[4] = {q1.x, q1.y, q1.z, q1.w};
                uint32_t sfa1 = s_rs[wid][st][1][m_sf];
                ink2_mma_nvfp4_dual_m16n8k64(d0, d1, ra0, ra1, rb, sfa0, sfa1, sfb);
            } else {
                ink2_mma_nvfp4_m16n8k64(d0, ra0, rb, sfa0, sfb);
            }
            __syncwarp();
        }
        lf_cp_async_wait<0>();
    } else
#endif
    {
        for (int ks = 0; ks < k64_steps; ++ks) {
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* xr = my_xr + ks * 32;
                rb[0] = *(const uint32_t*)(xr + t0 * 4);
                rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                sfb = *(const uint32_t*)(my_xs + ks * 4);
            }
            uint32_t ra0[4], sfa0;
            ink2_load_nvfp4_w_mma(ra0, sfa0, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
            ink2_mma_nvfp4_m16n8k64(d0, ra0, rb, sfa0, sfb);
            if (has_u1) {
                uint32_t ra1[4], sfa1;
                ink2_load_nvfp4_w_mma(ra1, sfa1, w_exp, ws_exp, m_tile + 16, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                ink2_mma_nvfp4_m16n8k64(d1, ra1, rb, sfa1, sfb);
            }
        }
    }

    const bool inline_qmid = ((a._pad & 2) != 0) && (a.inter == 1152);

    float pmax0 = 0.f, pmax1 = 0.f;
    auto write_swiglu = [&](const float (&dv)[4], int mt) {
        float partner0 = __shfl_xor_sync(0xffffffffu, dv[0], 4);
        float partner1 = __shfl_xor_sync(0xffffffffu, dv[1], 4);
        float partner2 = __shfl_xor_sync(0xffffffffu, dv[2], 4);
        float partner3 = __shfl_xor_sync(0xffffffffu, dv[3], 4);
        if ((g & 1) == 0) {
            int inter_c0 = (mt + g) >> 1;
            int inter_c1 = (mt + g + 8) >> 1;
            if (2 * t0 < cnt) {
                bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(dv[0]) * outer0), lf_rbf(lf_rbf(partner0) * outer0_u), gamma0, a.gate_cap, a.up_cap));
                bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(dv[2]) * outer0), lf_rbf(lf_rbf(partner2) * outer0_u), gamma0, a.gate_cap, a.up_cap));
                a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c0] = b0;
                a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c1] = b1;
                pmax0 = fmaxf(pmax0, fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1))));
            }
            if (2 * t0 + 1 < cnt) {
                bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(dv[1]) * outer1), lf_rbf(lf_rbf(partner1) * outer1_u), gamma1, a.gate_cap, a.up_cap));
                bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(dv[3]) * outer1), lf_rbf(lf_rbf(partner3) * outer1_u), gamma1, a.gate_cap, a.up_cap));
                a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c0] = b0;
                a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c1] = b1;
                pmax1 = fmaxf(pmax1, fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1))));
            }
        }
    };
    write_swiglu(d0, m_tile);
    if (has_u1) write_swiglu(d1, m_tile + 16);

    if (!inline_qmid) {
        lf_pdl_launch();
        return;
    }

    // Non-blocking last-CTA `quant_mid` fusion: the 18th CTA finishing `w13` for `bi` quantizes
    // L2-resident `mid_bf16` -> `mid_q` + `mid_scale` + `mid_amax`, eliminating `ink2_nvfp4_quant_mid` launches!
#pragma unroll
    for (int mask = 16; mask >= 8; mask >>= 1) {
        pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, mask));
        pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, mask));
    }
    __syncthreads();
    uint32_t (*s_pmax)[8] = (uint32_t (*)[8])&s_rs[0][0][0][0];
    if (g == 0) {
        s_pmax[wid][2 * t0] = __float_as_uint(pmax0);
        s_pmax[wid][2 * t0 + 1] = __float_as_uint(pmax1);
    }
    __syncthreads();

    const int tid = (int)threadIdx.x;
    uint32_t* w13_cta_done = (uint32_t*)(a.expert_offsets + a.n_experts + 300);
    uint32_t* mid_amax_u32 = (uint32_t*)(a.expert_offsets + a.n_experts + 432);
    if (tid < cnt) {
        uint32_t u = max(max(s_pmax[0][tid], s_pmax[1][tid]), max(s_pmax[2][tid], s_pmax[3][tid]));
        if (u > 0u) {
            atomicMax(&mid_amax_u32[a.dst2src[base_pos + tid]], u);
        }
    }
    __syncthreads();
    uint32_t* s_last = &s_rs[1][0][0][0];
    if (tid == 0) {
        __threadfence();
        uint32_t prev;
#if LF_ARCH >= 700
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&w13_cta_done[bi]) : "memory");
#else
        prev = atomicAdd(&w13_cta_done[bi], 1u);
#endif
        if (prev + 1u == gridDim.y) {
            atomicExch(&w13_cta_done[bi], 0u);
            *s_last = 1u;
        } else {
            *s_last = 0u;
        }
    }
    __syncthreads();
    if (*s_last != 0u) {
        __threadfence();
        for (int p = 0; p < cnt; ++p) {
            int pid = a.dst2src[base_pos + p];
            float amax = __uint_as_float(ink2_ld_cg_u32(&mid_amax_u32[pid]));
            __syncthreads();
            if (tid == 0) {
                mid_amax_u32[pid] = 0u;
                a.mid_amax[pid] = amax;
            }
            float enc = 0.f, dec = 0.f, out_s = 0.f;
            if (amax > 0.f) {
                enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                dec = __fdiv_rn(1.f, enc);
                out_s = __fmul_rn(amax, 1.f / 1536.f);
            }
            if (tid < 72) {
                const uint4* blk8 = (const uint4*)(a.mid_bf16 + (int64_t)pid * 1152 + tid * 16);
                uint4 u0 = ink2_ld_cg_u4(blk8);
                uint4 u1 = ink2_ld_cg_u4(blk8 + 1);
                const bf16_t* b0 = (const bf16_t*)&u0;
                const bf16_t* b1 = (const bf16_t*)&u1;
                float v[16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = lf_bf(b0[i]);
                    v[8 + i] = lf_bf(b1[i]);
                }
                uint64_t p64;
                uint8_t sc;
                ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
                ((uint64_t*)(a.mid_q + (int64_t)pid * 576))[tid] = p64;
                (a.mid_scale + (int64_t)pid * 72)[tid] = sc;
            }
        }
        __threadfence();
        lf_pdl_launch();
    }
}

LF_KERNEL(ink2_nvfp4_w2_m8, Ink2MoeNvfp4Args) {
    __shared__ __align__(16) uint4 s_rw[4][3][2][32];
    __shared__ __align__(16) uint32_t s_rs[4][3][2][16];

    if (a.tokens > 0) {
        lf_pdl_wait();
    }
    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const uint32_t tot_b = bdesc[0];
    const uint32_t bi = blockIdx.x;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;
    const int M_total = a.hidden;
    const bool split_m64 = (a._pad & 8) != 0;
    const int m_tile = ((int)blockIdx.y * 4 + wid) * (split_m64 ? 16 : 32);

    if (bi >= tot_b || m_tile >= M_total) {
        if (bi == 0 && m_tile == 0) {
            lf_pdl_launch();
        }
        return;
    }

    const uint32_t pk = bdesc[1 + bi];
    const int eid = (int)(pk & 0x3FFu);
    const int base_pos = (int)((pk >> 10) & 0x3FFu);
    const int cnt = (int)(pk >> 20);
    const int K = a.inter;
    const int k64_steps = K >> 6;
    const float rcp2 = 1.f / (1536.f * __ldg(a.w2_denom));
    const float w_amax = __ldg(a.w2_amax + eid);
    const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * (K / 2);
    const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * (K / 16);

    const int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
    const int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
    const int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
    const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * (K / 2);
    const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * (K / 16);
    const bool has_u1 = !split_m64 && (m_tile + 16 < M_total);

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    const bool repacked = (a._pad & 1) != 0;
#if LF_ARCH >= 800
    if (repacked && k64_steps > 0) {
        const uint64_t ev_pol = ink2_evict_first_policy();
        const int64_t tb0 = (int64_t)(m_tile >> 4) * k64_steps;
        const int64_t tb1 = tb0 + k64_steps;
        auto issue_stage = [&](int ks_i) {
            if (ks_i < k64_steps) {
                int st = ks_i % 3;
                int64_t ti0 = tb0 + ks_i;
                ink2_cp_async16_evict(&s_rw[wid][st][0][lane], ((const uint4*)w_exp) + ti0 * 32 + lane, ev_pol);
                if (lane < 4) {
                    ink2_cp_async16_evict(&s_rs[wid][st][0][lane * 4], ((const uint4*)ws_exp) + ti0 * 4 + lane, ev_pol);
                }
                if (has_u1) {
                    int64_t ti1 = tb1 + ks_i;
                    ink2_cp_async16_evict(&s_rw[wid][st][1][lane], ((const uint4*)w_exp) + ti1 * 32 + lane, ev_pol);
                    if (lane < 4) {
                        ink2_cp_async16_evict(&s_rs[wid][st][1][lane * 4], ((const uint4*)ws_exp) + ti1 * 4 + lane, ev_pol);
                    }
                }
            }
            lf_cp_async_commit();
        };
        issue_stage(0);
        issue_stage(1);

        for (int ks = 0; ks < k64_steps; ++ks) {
            issue_stage(ks + 2);
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* mr = my_mr + ks * 32;
                rb[0] = *(const uint32_t*)(mr + t0 * 4);
                rb[1] = *(const uint32_t*)(mr + 16 + t0 * 4);
                sfb = *(const uint32_t*)(my_ms + ks * 4);
            }
            lf_cp_async_wait<2>();
            __syncwarp();
            int st = ks % 3;
            uint4 q0 = s_rw[wid][st][0][lane];
            uint32_t ra0[4] = {q0.x, q0.y, q0.z, q0.w};
            uint32_t sfa0 = s_rs[wid][st][0][m_sf];
            if (has_u1) {
                uint4 q1 = s_rw[wid][st][1][lane];
                uint32_t ra1[4] = {q1.x, q1.y, q1.z, q1.w};
                uint32_t sfa1 = s_rs[wid][st][1][m_sf];
                ink2_mma_nvfp4_dual_m16n8k64(d0, d1, ra0, ra1, rb, sfa0, sfa1, sfb);
            } else {
                ink2_mma_nvfp4_m16n8k64(d0, ra0, rb, sfa0, sfb);
            }
            __syncwarp();
        }
        lf_cp_async_wait<0>();
    } else
#endif
    {
        for (int ks = 0; ks < k64_steps; ++ks) {
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* mr = my_mr + ks * 32;
                rb[0] = *(const uint32_t*)(mr + t0 * 4);
                rb[1] = *(const uint32_t*)(mr + 16 + t0 * 4);
                sfb = *(const uint32_t*)(my_ms + ks * 4);
            }
            uint32_t ra0[4], sfa0;
            ink2_load_nvfp4_w_mma(ra0, sfa0, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
            ink2_mma_nvfp4_m16n8k64(d0, ra0, rb, sfa0, sfb);
            if (has_u1) {
                uint32_t ra1[4], sfa1;
                ink2_load_nvfp4_w_mma(ra1, sfa1, w_exp, ws_exp, m_tile + 16, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                ink2_mma_nvfp4_m16n8k64(d1, ra1, rb, sfa1, sfb);
            }
        }
    }

    const bool qwen4_moe = (a._pad & 4) != 0;
    const float outer0 = (2 * t0 < cnt) ? (a.mid_amax[ep_pid0] * w_amax * rcp2 * (qwen4_moe ? a.weights[ep_pid0] : 1.f)) : 0.f;
    const float outer1 = (2 * t0 + 1 < cnt) ? (a.mid_amax[ep_pid1] * w_amax * rcp2 * (qwen4_moe ? a.weights[ep_pid1] : 1.f)) : 0.f;
    lf_pdl_launch();
    if (2 * t0 < cnt) {
        a.partials[(int64_t)ep_pid0 * M_total + m_tile + g] = lf_rbf(d0[0]) * outer0;
        a.partials[(int64_t)ep_pid0 * M_total + m_tile + g + 8] = lf_rbf(d0[2]) * outer0;
        if (has_u1) {
            a.partials[(int64_t)ep_pid0 * M_total + m_tile + 16 + g] = lf_rbf(d1[0]) * outer0;
            a.partials[(int64_t)ep_pid0 * M_total + m_tile + 24 + g] = lf_rbf(d1[2]) * outer0;
        }
    }
    if (2 * t0 + 1 < cnt) {
        a.partials[(int64_t)ep_pid1 * M_total + m_tile + g] = lf_rbf(d0[1]) * outer1;
        a.partials[(int64_t)ep_pid1 * M_total + m_tile + g + 8] = lf_rbf(d0[3]) * outer1;
        if (has_u1) {
            a.partials[(int64_t)ep_pid1 * M_total + m_tile + 16 + g] = lf_rbf(d1[1]) * outer1;
            a.partials[(int64_t)ep_pid1 * M_total + m_tile + 24 + g] = lf_rbf(d1[3]) * outer1;
        }
    }
}

LF_KERNEL(ink2_mxfp8_w13_m8, Ink2MoeMxfp8Args) {
    __shared__ uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint16_t s_rs16[4][4][16];
    __shared__ float s_mid32[8][33];

    if (a.tokens > 0) {
        lf_pdl_wait();
    }
    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const uint32_t tot_b = bdesc[0];
    const uint32_t bi = blockIdx.x;
    const int grp = (int)blockIdx.y;
    const int groups_1 = a.inter >> 5;
    if (bi >= tot_b || grp >= groups_1) {
        lf_pdl_launch();
        return;
    }

    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;
    const int M_total = 2 * a.inter;
    const int m_tile = (grp * 4 + wid) * 16;

    const uint32_t pk = bdesc[1 + bi];
    const int eid = (int)(pk & 0x3FFu);
    const int base_pos = (int)((pk >> 10) & 0x3FFu);
    const int cnt = (int)(pk >> 20);
    const int K = a.hidden;
    const int k32_steps = K >> 5;
    const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * K;
    const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * k32_steps;

    const int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
    const int my_tok = my_pid / a.top_k;
    const int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
    const int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 2 * t0 + 1] : 0;
    const float gamma0 = (2 * t0 < cnt) ? a.weights[ep_pid0] : 0.f;
    const float gamma1 = (2 * t0 + 1 < cnt) ? a.weights[ep_pid1] : 0.f;
    const uint8_t* my_xr = a.x_q + (int64_t)my_tok * K;
    const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * k32_steps;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const bool repacked = (a._pad & 1) != 0;
#if LF_ARCH >= 800
    if (repacked && k32_steps > 0) {
        const uint64_t ev_pol = ink2_evict_first_policy();
        const int64_t tile_base = (int64_t)(m_tile >> 4) * k32_steps;
        const int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_steps >> 1);
        auto issue_stage = [&](int ks_i) {
            if (ks_i < k32_steps) {
                int st = ks_i & 3;
                int64_t ti = tile_base + ks_i;
                int64_t pi = pair_base + (ks_i >> 1);
                ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                if (lane < 2) {
                    ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                }
            }
            lf_cp_async_commit();
        };
        issue_stage(0);
        issue_stage(1);
        issue_stage(2);
        for (int ks = 0; ks < k32_steps; ++ks) {
            issue_stage(ks + 3);
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* xr = my_xr + ks * 32;
                rb[0] = *(const uint32_t*)(xr + t0 * 4);
                rb[1] = *(const uint32_t*)(xr + 16 + t0 * 4);
                sfb = (uint32_t)my_xs[ks];
            }
            lf_cp_async_wait<3>();
            __syncwarp();
            int st = ks & 3;
            uint4 q = s_rw[wid][st][lane];
            uint32_t ra[4] = {q.x, q.y, q.z, q.w};
            uint16_t sp = s_rs16[wid][st][m_sf];
            uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
            ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
            __syncwarp();
        }
        lf_cp_async_wait<0>();
    } else
#endif
    {
        for (int ks = 0; ks < k32_steps; ++ks) {
            uint32_t ra[4], sfa;
            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* xr = my_xr + ks * 32;
                rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                sfb = (uint32_t)__ldg(my_xs + ks);
            }
            ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
        }
    }

    float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
    float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
    float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
    float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
    if ((g & 1) == 0) {
        int loc_c0 = wid * 8 + (g >> 1);
        int loc_c1 = wid * 8 + 4 + (g >> 1);
        if (2 * t0 < cnt) {
            s_mid32[2 * t0][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[0]), lf_rbf(partner0), gamma0, a.gate_cap, a.up_cap));
            s_mid32[2 * t0][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[2]), lf_rbf(partner2), gamma0, a.gate_cap, a.up_cap));
        }
        if (2 * t0 + 1 < cnt) {
            s_mid32[2 * t0 + 1][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[1]), lf_rbf(partner1), gamma1, a.gate_cap, a.up_cap));
            s_mid32[2 * t0 + 1][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[3]), lf_rbf(partner3), gamma1, a.gate_cap, a.up_cap));
        }
    }
    __syncthreads();

    for (int p = wid; p < cnt; p += 4) {
        int pid = a.dst2src[base_pos + p];
        float val = s_mid32[p][lane];
        float bmax = lf_warp_max(fabsf(val));
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        if (lane == 0) a.mid_scale[(int64_t)pid * groups_1 + grp] = ue;
        a.mid_q[(int64_t)pid * a.inter + grp * 32 + lane] = lf_e4m3_from_f32(val * inv);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_w2_m8, Ink2MoeMxfp8Args) {
    __shared__ uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint16_t s_rs16[4][4][16];

    if (a.tokens > 0) {
        lf_pdl_wait();
    }
    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const uint32_t tot_b = bdesc[0];
    const uint32_t bi = blockIdx.x;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;
    const int M_total = a.hidden;
    const int m_tile = ((int)blockIdx.y * 4 + wid) * 16;

    if (bi >= tot_b || m_tile >= M_total) {
        lf_pdl_launch();
        return;
    }

    const uint32_t pk = bdesc[1 + bi];
    const int eid = (int)(pk & 0x3FFu);
    const int base_pos = (int)((pk >> 10) & 0x3FFu);
    const int cnt = (int)(pk >> 20);
    const int K = a.inter;
    const int k32_steps = K >> 5;
    const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * K;
    const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * k32_steps;

    const int my_pid = (g < cnt) ? a.dst2src[base_pos + g] : 0;
    const int ep_pid0 = (2 * t0 < cnt) ? a.dst2src[base_pos + 2 * t0] : 0;
    const int ep_pid1 = (2 * t0 + 1 < cnt) ? a.dst2src[base_pos + 1 + 2 * t0] : 0;
    const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * K;
    const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * k32_steps;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const bool repacked = (a._pad & 1) != 0;
#if LF_ARCH >= 800
    if (repacked && k32_steps > 0) {
        const uint64_t ev_pol = ink2_evict_first_policy();
        const int64_t tile_base = (int64_t)(m_tile >> 4) * k32_steps;
        const int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_steps >> 1);
        auto issue_stage = [&](int ks_i) {
            int st = ks_i & 3;
            int64_t ti = tile_base + ks_i;
            int64_t pi = pair_base + (ks_i >> 1);
            ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
            if (lane < 2) {
                ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
            }
            lf_cp_async_commit();
        };
        const int prime = min(3, k32_steps);
        for (int p = 0; p < prime; ++p) issue_stage(p);

        for (int ks = 0; ks < k32_steps; ++ks) {
            if (ks + 3 < k32_steps) { issue_stage(ks + 3); lf_cp_async_wait<3>(); }
            else if (ks + 2 < k32_steps) { lf_cp_async_wait<2>(); }
            else if (ks + 1 < k32_steps) { lf_cp_async_wait<1>(); }
            else { lf_cp_async_wait<0>(); }
            __syncwarp();
            int st = ks & 3;
            uint4 q = s_rw[wid][st][lane];
            uint32_t ra[4] = {q.x, q.y, q.z, q.w};
            uint16_t sp = s_rs16[wid][st][m_sf];
            uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
            __syncwarp();
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* mr = my_mr + ks * 32;
                rb[0] = *(const uint32_t*)(mr + t0 * 4);
                rb[1] = *(const uint32_t*)(mr + 16 + t0 * 4);
                sfb = (uint32_t)my_ms[ks];
            }
            ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
        }
    } else
#endif
    {
        for (int ks = 0; ks < k32_steps; ++ks) {
            uint32_t ra[4], sfa;
            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
            uint32_t rb[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (g < cnt) {
                const uint8_t* mr = my_mr + ks * 32;
                rb[0] = *(const uint32_t*)(mr + t0 * 4);
                rb[1] = *(const uint32_t*)(mr + 16 + t0 * 4);
                sfb = (uint32_t)my_ms[ks];
            }
            ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
        }
    }

    lf_pdl_launch();
    if (2 * t0 < cnt) {
        a.partials[(int64_t)ep_pid0 * M_total + m_tile + g] = lf_rbf(d[0]);
        a.partials[(int64_t)ep_pid0 * M_total + m_tile + g + 8] = lf_rbf(d[2]);
    }
    if (2 * t0 + 1 < cnt) {
        a.partials[(int64_t)ep_pid1 * M_total + m_tile + g] = lf_rbf(d[1]);
        a.partials[(int64_t)ep_pid1 * M_total + m_tile + g + 8] = lf_rbf(d[3]);
    }
}

LF_DEV void ink2_wait_u32_acquire(const uint32_t* ptr, uint32_t target, int lane) {
    if (lane == 0) {
        uint32_t v;
        do {
            asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
            if (v >= target) break;
            __nanosleep(64);
        } while (true);
    }
    __syncwarp();
}

LF_DEV void ink2_inc_u32_release(uint32_t* ptr, int lane) {
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    }
}

// Single-launch high-occupancy (`6 CTAs/SM = 24 warps/SM`, `9.2 KiB` smem; sm_86 `REG:80 STACK:32` — pre-existing spill, LB(128,6) caps at 85 regs; do not raise to 8 without eliminating the spill) fused NVFP4 MoE MLP (`m <= 16`):
// Monotonic 3-stage dynamic warp queue (`Stage A: w13` -> `Stage B: L2 quant_mid` -> `Stage C: w2` with pre-wait weight prime)
// synchronized per expert via GPU `release`/`acquire` counters (zero full-grid spin barrier, bit-exact with 3-launch `m8`).
extern "C" __global__ void __launch_bounds__(128, 6)
ink2_nvfp4_mlp_fused_m8(const __grid_constant__ Ink2MoeNvfp4Args a) {
    __shared__ __align__(16) uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint32_t s_rs[4][4][16];
    __shared__ int s_is_last;

    if (a.tokens > 0) {
        lf_pdl_wait();
    }

    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const int tot_b = (int)__ldg(bdesc);
    if (tot_b <= 0) {
        lf_pdl_launch();
        return;
    }

    uint32_t* sync_q = (uint32_t*)(a.expert_offsets + a.n_experts + 256);
    uint32_t* w13_done = sync_q + 4;
    uint32_t* quant_done = sync_q + 132;
    uint32_t* mid_amax_u32 = sync_q + 260;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;

    const int K1 = a.hidden;
    const int M1 = 2 * a.inter;
    const int k64_1 = K1 >> 6;
    const int tiles13 = M1 >> 4;

    const int K2 = a.inter;
    const int M2 = a.hidden;
    const int k64_2 = K2 >> 6;
    const int tiles2 = M2 >> 4;
    const int n_blks_mid = K2 >> 4;

    const uint32_t end_a = (uint32_t)(tot_b * tiles13);
    const uint32_t end_b = end_a + (uint32_t)(tot_b * 4);
    const uint32_t end_c = end_b + (uint32_t)(tot_b * tiles2);

    const float rcp13 = 1.f / (1536.f * __ldg(a.w13_denom));
    const float rcp2 = 1.f / (1536.f * __ldg(a.w2_denom));
    const bool repacked = (a._pad & 1) != 0;
    const uint64_t ev_pol = 0ull;

    for (;;) {
        uint32_t task;
        if (lane == 0) {
            task = atomicAdd(&sync_q[0], 1u);
        }
        task = __shfl_sync(0xffffffffu, task, 0);
        if (task >= end_c) break;

        if (task < end_a) {
            const int bi = (int)(task / (uint32_t)tiles13);
            const int tile13 = (int)(task % (uint32_t)tiles13);
            const int m_tile = tile13 * 16;
            const uint32_t pk = __ldg(bdesc + 1 + bi);
            const int eid = (int)(pk & 0x3FFu);
            const int base_pos = (int)((pk >> 10) & 0x3FFu);
            const int cnt = (int)(pk >> 20);

            const float w_amax = __ldg(a.w13_amax + eid);
            const uint8_t* w_exp = a.w13 + (int64_t)eid * M1 * (K1 / 2);
            const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M1 * (K1 / 16);

            const int my_pid = (g < cnt) ? __ldg(a.dst2src + base_pos + g) : 0;
            const int my_tok = my_pid / a.top_k;
            const int ep_pid0 = (2 * t0 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0) : 0;
            const int ep_pid1 = (2 * t0 + 1 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0 + 1) : 0;
            const float outer0 = (2 * t0 < cnt) ? (__ldg(a.x_amax + (ep_pid0 / a.top_k)) * w_amax * rcp13) : 0.f;
            const float outer1 = (2 * t0 + 1 < cnt) ? (__ldg(a.x_amax + (ep_pid1 / a.top_k)) * w_amax * rcp13) : 0.f;
            const float gamma0 = (2 * t0 < cnt) ? __ldg(a.weights + ep_pid0) : 0.f;
            const float gamma1 = (2 * t0 + 1 < cnt) ? __ldg(a.weights + ep_pid1) : 0.f;
            const uint8_t* my_xr = a.x_q + (int64_t)my_tok * (K1 / 2);
            const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * (K1 / 16);

            float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
            if (repacked && k64_1 > 0) {
                const int64_t tile_base = (int64_t)tile13 * k64_1;
                auto issue_s1 = [&](int ks_i) {
                    int st = ks_i & 3;
                    int64_t ti = tile_base + ks_i;
                    ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                    if (lane < 4) {
                        ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                    }
                    lf_cp_async_commit();
                };
                const int prime = min(3, k64_1);
                for (int p = 0; p < prime; ++p) issue_s1(p);
                for (int ks = 0; ks < k64_1; ++ks) {
                    if (ks + 3 < k64_1) { issue_s1(ks + 3); lf_cp_async_wait<3>(); }
                    else if (ks + 2 < k64_1) { lf_cp_async_wait<2>(); }
                    else if (ks + 1 < k64_1) { lf_cp_async_wait<1>(); }
                    else { lf_cp_async_wait<0>(); }
                    __syncwarp();
                    int st = ks & 3;
                    uint4 q = s_rw[wid][st][lane];
                    uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                    uint32_t sfa = s_rs[wid][st][m_sf];
                    __syncwarp();
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                        sfb = __ldg((const uint32_t*)(my_xs + ks * 4));
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            } else
#endif
            {
                for (int ks = 0; ks < k64_1; ++ks) {
                    uint32_t ra[4], sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_1, K1, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = my_xr + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                        sfb = __ldg((const uint32_t*)(my_xs + ks * 4));
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            }

            float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
            float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
            float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
            float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
            float pmax0 = 0.f, pmax1 = 0.f;
            if ((g & 1) == 0) {
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
                if (2 * t0 < cnt) {
                    bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[0]) * outer0), lf_rbf(lf_rbf(partner0) * outer0), gamma0, a.gate_cap, a.up_cap));
                    bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[2]) * outer0), lf_rbf(lf_rbf(partner2) * outer0), gamma0, a.gate_cap, a.up_cap));
                    a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c0] = b0;
                    a.mid_bf16[(int64_t)ep_pid0 * a.inter + inter_c1] = b1;
                    pmax0 = fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1)));
                }
                if (2 * t0 + 1 < cnt) {
                    bf16_t b0 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[1]) * outer1), lf_rbf(lf_rbf(partner1) * outer1), gamma1, a.gate_cap, a.up_cap));
                    bf16_t b1 = lf_tobf(ink2_capped_swiglu(lf_rbf(lf_rbf(d[3]) * outer1), lf_rbf(lf_rbf(partner3) * outer1), gamma1, a.gate_cap, a.up_cap));
                    a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c0] = b0;
                    a.mid_bf16[(int64_t)ep_pid1 * a.inter + inter_c1] = b1;
                    pmax1 = fmaxf(fabsf(lf_bf(b0)), fabsf(lf_bf(b1)));
                }
            }
#pragma unroll
            for (int mask = 16; mask >= 4; mask >>= 1) {
                pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, mask));
                pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, mask));
            }
            if (g == 0) {
                if (2 * t0 < cnt && pmax0 > 0.f) {
                    atomicMax(&mid_amax_u32[ep_pid0], __float_as_uint(pmax0));
                }
                if (2 * t0 + 1 < cnt && pmax1 > 0.f) {
                    atomicMax(&mid_amax_u32[ep_pid1], __float_as_uint(pmax1));
                }
            }
            ink2_inc_u32_release(&w13_done[bi], lane);
        } else if (task < end_b) {
            const uint32_t q_idx = task - end_a;
            const int bi = (int)(q_idx >> 2);
            const int qw = (int)(q_idx & 3u);
            const int q_tid = qw * 32 + lane;
            const uint32_t pk = __ldg(bdesc + 1 + bi);
            const int base_pos = (int)((pk >> 10) & 0x3FFu);
            const int cnt = (int)(pk >> 20);

            ink2_wait_u32_acquire(&w13_done[bi], (uint32_t)tiles13, lane);

            for (int p = 0; p < cnt; ++p) {
                const int pid = __ldg(a.dst2src + base_pos + p);
                const float amax = __uint_as_float(ink2_ld_cg_u32(&mid_amax_u32[pid]));
                if (q_tid == 0) {
                    a.mid_amax[pid] = amax;
                }
                float enc = 0.f, dec = 0.f, out_s = 0.f;
                if (amax > 0.f) {
                    enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                    dec = __fdiv_rn(1.f, enc);
                    out_s = __fmul_rn(amax, 1.f / 1536.f);
                }
                const bf16_t* src_m = a.mid_bf16 + (int64_t)pid * K2;
                uint64_t* dst_p = (uint64_t*)(a.mid_q + (int64_t)pid * (K2 / 2));
                uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks_mid;
                for (int b = q_tid; b < n_blks_mid; b += 128) {
                    const uint4* blk8 = (const uint4*)(src_m + b * 16);
                    uint4 u0 = ink2_ld_cg_u4(blk8);
                    uint4 u1 = ink2_ld_cg_u4(blk8 + 1);
                    const bf16_t* b0 = (const bf16_t*)&u0;
                    const bf16_t* b1 = (const bf16_t*)&u1;
                    float v[16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = lf_bf(b0[i]);
                        v[8 + i] = lf_bf(b1[i]);
                    }
                    uint64_t p64;
                    uint8_t sc;
                    ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
                    dst_p[b] = p64;
                    dst_s[b] = sc;
                }
            }
            ink2_inc_u32_release(&quant_done[bi], lane);
        } else {
            const uint32_t w2_idx = task - end_b;
            const int bi = (int)(w2_idx / (uint32_t)tiles2);
            const int tile2 = (int)(w2_idx % (uint32_t)tiles2);
            const int m_tile = tile2 * 16;
            const uint32_t pk = __ldg(bdesc + 1 + bi);
            const int eid = (int)(pk & 0x3FFu);
            const int base_pos = (int)((pk >> 10) & 0x3FFu);
            const int cnt = (int)(pk >> 20);

            const float w_amax = __ldg(a.w2_amax + eid);
            const uint8_t* w_exp = a.w2 + (int64_t)eid * M2 * (K2 / 2);
            const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M2 * (K2 / 16);
            const int my_pid = (g < cnt) ? __ldg(a.dst2src + base_pos + g) : 0;
            const int ep_pid0 = (2 * t0 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0) : 0;
            const int ep_pid1 = (2 * t0 + 1 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0 + 1) : 0;
            const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * (K2 / 2);
            const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * n_blks_mid;

            float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
            if (repacked && k64_2 > 0) {
                const int64_t tile_base = (int64_t)tile2 * k64_2;
                auto issue_s2 = [&](int ks_i) {
                    int st = ks_i & 3;
                    int64_t ti = tile_base + ks_i;
                    ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                    if (lane < 4) {
                        ink2_cp_async16_evict(&s_rs[wid][st][lane * 4], ((const uint4*)ws_exp) + ti * 4 + lane, ev_pol);
                    }
                    lf_cp_async_commit();
                };
                // Overlap `w2` weight prefetch with `quant_done[bi]` wait!
                const int prime = min(3, k64_2);
                for (int p = 0; p < prime; ++p) issue_s2(p);

                ink2_wait_u32_acquire(&quant_done[bi], 4u, lane);

                for (int ks = 0; ks < k64_2; ++ks) {
                    if (ks + 3 < k64_2) { issue_s2(ks + 3); lf_cp_async_wait<3>(); }
                    else if (ks + 2 < k64_2) { lf_cp_async_wait<2>(); }
                    else if (ks + 1 < k64_2) { lf_cp_async_wait<1>(); }
                    else { lf_cp_async_wait<0>(); }
                    __syncwarp();
                    int st = ks & 3;
                    uint4 q = s_rw[wid][st][lane];
                    uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                    uint32_t sfa = s_rs[wid][st][m_sf];
                    __syncwarp();
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = my_mr + ks * 32;
                        rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                        rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                        sfb = ink2_ld_cg_u32(my_ms + ks * 4);
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            } else
#endif
            {
                ink2_wait_u32_acquire(&quant_done[bi], 4u, lane);
                for (int ks = 0; ks < k64_2; ++ks) {
                    uint32_t ra[4], sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_2, K2, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = my_mr + ks * 32;
                        rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                        rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                        sfb = ink2_ld_cg_u32(my_ms + ks * 4);
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
            }

            const float ma0 = (2 * t0 < cnt) ? __uint_as_float(ink2_ld_cg_u32((const uint32_t*)&a.mid_amax[ep_pid0])) : 0.f;
            const float ma1 = (2 * t0 + 1 < cnt) ? __uint_as_float(ink2_ld_cg_u32((const uint32_t*)&a.mid_amax[ep_pid1])) : 0.f;
            const float outer0 = ma0 * w_amax * rcp2;
            const float outer1 = ma1 * w_amax * rcp2;
            if (2 * t0 < cnt) {
                a.partials[(int64_t)ep_pid0 * M2 + m_tile + g] = lf_rbf(lf_rbf(d[0]) * outer0);
                a.partials[(int64_t)ep_pid0 * M2 + m_tile + g + 8] = lf_rbf(lf_rbf(d[2]) * outer0);
            }
            if (2 * t0 + 1 < cnt) {
                a.partials[(int64_t)ep_pid1 * M2 + m_tile + g] = lf_rbf(lf_rbf(d[1]) * outer1);
                a.partials[(int64_t)ep_pid1 * M2 + m_tile + g + 8] = lf_rbf(lf_rbf(d[3]) * outer1);
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        uint32_t prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&sync_q[1]) : "memory");
        s_is_last = (prev + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int tot_pairs = a.tokens * a.top_k;
        for (int i = tid; i < tot_b; i += 128) {
            w13_done[i] = 0u;
            quant_done[i] = 0u;
        }
        for (int i = tid; i < tot_pairs; i += 128) {
            mid_amax_u32[i] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sync_q[0] = 0u;
            sync_q[1] = 0u;
        }
    }
    lf_pdl_launch();
}

// Single-launch high-occupancy (`8 CTAs/SM = 32 warps/SM`, `9.8 KiB` smem, `STACK:0`) fused MXFP8 MoE MLP (`m <= 16`):
// 2-stage CTA work queue (`Stage A: w13 + inline shared-memory MXFP8 mid_q quant` -> `Stage B: w2` with pre-wait weight prime).
extern "C" __global__ void __launch_bounds__(128, 8)
ink2_mxfp8_mlp_fused_m8(const __grid_constant__ Ink2MoeMxfp8Args a) {
    __shared__ __align__(16) uint4 s_rw[4][4][32];
    __shared__ __align__(16) uint16_t s_rs16[4][4][16];
    __shared__ float s_mid32[8][33];
    __shared__ uint32_t s_task;
    __shared__ int s_is_last;

    if (a.tokens > 0) {
        lf_pdl_wait();
    }

    const uint32_t* bdesc = (const uint32_t*)(a.expert_offsets + a.n_experts + 16);
    const int tot_b = (int)__ldg(bdesc);
    if (tot_b <= 0) {
        lf_pdl_launch();
        return;
    }

    uint32_t* sync_q = (uint32_t*)(a.expert_offsets + a.n_experts + 256);
    uint32_t* w13_done = sync_q + 4;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int g = lane >> 2;
    const int m_sf = ((lane & 1) << 3) | g;

    const int K1 = a.hidden;
    const int M1 = 2 * a.inter;
    const int k32_1 = K1 >> 5;
    const int grp32 = a.inter >> 5;

    const int K2 = a.inter;
    const int M2 = a.hidden;
    const int k32_2 = K2 >> 5;
    const int m2_blocks = (M2 + 63) >> 6;

    const uint32_t end_a = (uint32_t)(tot_b * grp32);
    const uint32_t end_b = end_a + (uint32_t)(tot_b * m2_blocks);
    const bool repacked = (a._pad & 1) != 0;
    const uint64_t ev_pol = 0ull;

    for (;;) {
        __syncthreads();
        if (tid == 0) {
            s_task = atomicAdd(&sync_q[0], 1u);
        }
        __syncthreads();
        const uint32_t task = s_task;
        if (task >= end_b) break;

        if (task < end_a) {
            const int bi = (int)(task / (uint32_t)grp32);
            const int grp = (int)(task % (uint32_t)grp32);
            const int m_tile = (grp * 4 + wid) * 16;
            const uint32_t pk = __ldg(bdesc + 1 + bi);
            const int eid = (int)(pk & 0x3FFu);
            const int base_pos = (int)((pk >> 10) & 0x3FFu);
            const int cnt = (int)(pk >> 20);

            if (m_tile < M1) {
                const uint8_t* w_exp = a.w13 + (int64_t)eid * M1 * K1;
                const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M1 * k32_1;
                const int my_pid = (g < cnt) ? __ldg(a.dst2src + base_pos + g) : 0;
                const int my_tok = my_pid / a.top_k;
                const int ep_pid0 = (2 * t0 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0) : 0;
                const int ep_pid1 = (2 * t0 + 1 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0 + 1) : 0;
                const float gamma0 = (2 * t0 < cnt) ? __ldg(a.weights + ep_pid0) : 0.f;
                const float gamma1 = (2 * t0 + 1 < cnt) ? __ldg(a.weights + ep_pid1) : 0.f;
                const uint8_t* my_xr = a.x_q + (int64_t)my_tok * K1;
                const uint8_t* my_xs = a.x_scale + (int64_t)my_tok * k32_1;

                float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
                if (repacked && k32_1 > 0) {
                    const int64_t tile_base = (int64_t)(m_tile >> 4) * k32_1;
                    const int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_1 >> 1);
                    auto issue_m1 = [&](int ks_i) {
                        int st = ks_i & 3;
                        int64_t ti = tile_base + ks_i;
                        int64_t pi = pair_base + (ks_i >> 1);
                        ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                        if (lane < 2) {
                            ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                        }
                        lf_cp_async_commit();
                    };
                    const int prime = min(3, k32_1);
                    for (int p = 0; p < prime; ++p) issue_m1(p);
                    for (int ks = 0; ks < k32_1; ++ks) {
                        if (ks + 3 < k32_1) { issue_m1(ks + 3); lf_cp_async_wait<3>(); }
                        else if (ks + 2 < k32_1) { lf_cp_async_wait<2>(); }
                        else if (ks + 1 < k32_1) { lf_cp_async_wait<1>(); }
                        else { lf_cp_async_wait<0>(); }
                        __syncwarp();
                        int st = ks & 3;
                        uint4 q = s_rw[wid][st][lane];
                        uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                        uint16_t sp = s_rs16[wid][st][m_sf];
                        uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                        __syncwarp();
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_xs + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                } else
#endif
                {
                    for (int ks = 0; ks < k32_1; ++ks) {
                        uint32_t ra[4], sfa;
                        ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_1, K1, lane, g, t0, m_sf, repacked);
                        uint32_t rb[2] = {0u, 0u};
                        uint32_t sfb = 0u;
                        if (g < cnt) {
                            const uint8_t* xr = my_xr + ks * 32;
                            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                            sfb = (uint32_t)__ldg(my_xs + ks);
                        }
                        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                    }
                }

                float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
                float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
                float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
                float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
                if ((g & 1) == 0) {
                    int loc_c0 = wid * 8 + (g >> 1);
                    int loc_c1 = wid * 8 + 4 + (g >> 1);
                    if (2 * t0 < cnt) {
                        s_mid32[2 * t0][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[0]), lf_rbf(partner0), gamma0, a.gate_cap, a.up_cap));
                        s_mid32[2 * t0][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[2]), lf_rbf(partner2), gamma0, a.gate_cap, a.up_cap));
                    }
                    if (2 * t0 + 1 < cnt) {
                        s_mid32[2 * t0 + 1][loc_c0] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[1]), lf_rbf(partner1), gamma1, a.gate_cap, a.up_cap));
                        s_mid32[2 * t0 + 1][loc_c1] = lf_rbf(ink2_capped_swiglu(lf_rbf(d[3]), lf_rbf(partner3), gamma1, a.gate_cap, a.up_cap));
                    }
                }
            }
            __syncthreads();

            for (int p = wid; p < cnt; p += 4) {
                int pid = __ldg(a.dst2src + base_pos + p);
                float val = s_mid32[p][lane];
                float bmax = lf_warp_max(fabsf(val));
                uint8_t ue = 0;
                float inv = 0.f;
                if (bmax > 0.f) {
                    float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
                    ue = lf_e8m0_from_pow2(p2);
                    inv = 1.f / p2;
                }
                if (lane == 0) a.mid_scale[(int64_t)pid * grp32 + grp] = ue;
                a.mid_q[(int64_t)pid * K2 + grp * 32 + lane] = lf_e4m3_from_f32(val * inv);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(&w13_done[bi]) : "memory");
            }
        } else {
            const uint32_t w2_idx = task - end_a;
            const int bi = (int)(w2_idx / (uint32_t)m2_blocks);
            const int blk2 = (int)(w2_idx % (uint32_t)m2_blocks);
            const int m_tile = (blk2 * 4 + wid) * 16;
            const uint32_t pk = __ldg(bdesc + 1 + bi);
            const int eid = (int)(pk & 0x3FFu);
            const int base_pos = (int)((pk >> 10) & 0x3FFu);
            const int cnt = (int)(pk >> 20);

            const uint8_t* w_exp = a.w2 + (int64_t)eid * M2 * K2;
            const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M2 * k32_2;
            const int my_pid = (g < cnt) ? __ldg(a.dst2src + base_pos + g) : 0;
            const int ep_pid0 = (2 * t0 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0) : 0;
            const int ep_pid1 = (2 * t0 + 1 < cnt) ? __ldg(a.dst2src + base_pos + 2 * t0 + 1) : 0;
            const uint8_t* my_mr = a.mid_q + (int64_t)my_pid * K2;
            const uint8_t* my_ms = a.mid_scale + (int64_t)my_pid * k32_2;

            float d[4] = {0.f, 0.f, 0.f, 0.f};
#if LF_ARCH >= 800
            if (repacked && k32_2 > 0 && m_tile < M2) {
                const int64_t tile_base = (int64_t)(m_tile >> 4) * k32_2;
                const int64_t pair_base = (int64_t)(m_tile >> 4) * (k32_2 >> 1);
                auto issue_m2 = [&](int ks_i) {
                    int st = ks_i & 3;
                    int64_t ti = tile_base + ks_i;
                    int64_t pi = pair_base + (ks_i >> 1);
                    ink2_cp_async16_evict(&s_rw[wid][st][lane], ((const uint4*)w_exp) + ti * 32 + lane, ev_pol);
                    if (lane < 2) {
                        ink2_cp_async16_evict(&s_rs16[wid][st][lane * 8], ((const uint4*)ws_exp) + pi * 2 + lane, ev_pol);
                    }
                    lf_cp_async_commit();
                };
                const int prime = min(3, k32_2);
                for (int p = 0; p < prime; ++p) issue_m2(p);

                ink2_wait_u32_acquire(&w13_done[bi], (uint32_t)grp32, lane);

                for (int ks = 0; ks < k32_2; ++ks) {
                    if (ks + 3 < k32_2) { issue_m2(ks + 3); lf_cp_async_wait<3>(); }
                    else if (ks + 2 < k32_2) { lf_cp_async_wait<2>(); }
                    else if (ks + 1 < k32_2) { lf_cp_async_wait<1>(); }
                    else { lf_cp_async_wait<0>(); }
                    __syncwarp();
                    int st = ks & 3;
                    uint4 q = s_rw[wid][st][lane];
                    uint32_t ra[4] = {q.x, q.y, q.z, q.w};
                    uint16_t sp = s_rs16[wid][st][m_sf];
                    uint32_t sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
                    __syncwarp();
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = my_mr + ks * 32;
                        rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                        rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                        sfb = (uint32_t)ink2_ld_cg_u8(my_ms + ks);
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
            } else
#endif
            if (m_tile < M2) {
                ink2_wait_u32_acquire(&w13_done[bi], (uint32_t)grp32, lane);
                for (int ks = 0; ks < k32_2; ++ks) {
                    uint32_t ra[4], sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_2, K2, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = my_mr + ks * 32;
                        rb[0] = ink2_ld_cg_u32(mr + t0 * 4);
                        rb[1] = ink2_ld_cg_u32(mr + 16 + t0 * 4);
                        sfb = (uint32_t)ink2_ld_cg_u8(my_ms + ks);
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
            }

            if (m_tile < M2) {
                if (2 * t0 < cnt) {
                    a.partials[(int64_t)ep_pid0 * M2 + m_tile + g] = lf_rbf(d[0]);
                    a.partials[(int64_t)ep_pid0 * M2 + m_tile + g + 8] = lf_rbf(d[2]);
                }
                if (2 * t0 + 1 < cnt) {
                    a.partials[(int64_t)ep_pid1 * M2 + m_tile + g] = lf_rbf(d[1]);
                    a.partials[(int64_t)ep_pid1 * M2 + m_tile + g + 8] = lf_rbf(d[3]);
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        uint32_t prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&sync_q[1]) : "memory");
        s_is_last = (prev + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        for (int i = tid; i < tot_b; i += 128) {
            w13_done[i] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sync_q[0] = 0u;
            sync_q[1] = 0u;
        }
    }
    lf_pdl_launch();
}
