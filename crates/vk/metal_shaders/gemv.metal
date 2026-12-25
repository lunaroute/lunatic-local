// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6
// LMTL_PUSH: 30
// Native Apple Silicon port of `gemv.comp` (decode-then-dot GEMV, one warp per output row).
// FORMAT (id=0) is the canonical id: 0 F32 1 F16 2 Q8 3 Q2K 4 Q3K 5 Q4K 6 Q5K 7 Q6K
// 8 Iq2Xxs 9 Iq2Xs 10 Iq2S 11 Iq3Xxs 12 Iq3S 13 Iq4Nl 14 Iq4Xs
// 15 Bf16 16 Q5_0 17 Nvfp4 18 Q4_0 19 Q4_1 20 Q5_1 21 Iq1S 22 Iq1M
// CB (id=1): codes bytes per block. PB (id=2): params bytes per block.
// Reduce with butterfly shuffles, NOT simd_sum: after the divergent block loop this
// SIMD16 driver drops the second 16-lane pass from simd_sum, silently zeroing blocks 16+.
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 14u
#endif
#ifndef SPEC_1
#define SPEC_1 128u
#endif
#ifndef SPEC_2
#define SPEC_2 8u
#endif
constexpr constant uint FORMAT = SPEC_0;
constexpr constant uint CB = SPEC_1;
constexpr constant uint PB = SPEC_2;

struct Pc {
    uint n_rows;
    uint blocks_per_row;
    uint weights_per_row;
};

constant uint T_KMASK = 0u, T_KSIGNS = 8u, T_G2XXSL = 136u, T_G2XXSH = 392u,
          T_G2XSL = 648u, T_G2XSH = 1160u, T_G2SL = 1672u, T_G2SH = 2696u,
          T_G3XXS = 3720u, T_G3S = 3976u, T_G1SL = 4488u, T_G1SH = 6536u;

constant int IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float h16(uint bits) { return float(as_type<half2>(bits & 0xFFFFu).x); }

kernel void main0(
    device const uint* c [[buffer(0)]],
    device const uint* p [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* o [[buffer(3)]],
    device const uint* q8 [[buffer(4)]],
    device const float* sa [[buffer(5)]],
    device const uint* tab [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tpg [[threads_per_threadgroup]],
    uint t [[thread_index_in_threadgroup]]
) {
    // Grid-format lookup tables as a storage buffer: u32-indexed, packed by
    // kernels::tables_u32(). Dynamic indexing into constant arrays demotes them to
    // per-thread scratch and kills the device.
    auto tkm = [&](uint j) -> uint { return tab[T_KMASK + j]; };
    auto tks = [&](uint i) -> uint { return tab[T_KSIGNS + i]; };
    auto tg2xxsl = [&](uint i) -> uint { return tab[T_G2XXSL + i]; };
    auto tg2xxsh = [&](uint i) -> uint { return tab[T_G2XXSH + i]; };
    auto tg2xsl = [&](uint i) -> uint { return tab[T_G2XSL + i]; };
    auto tg2xsh = [&](uint i) -> uint { return tab[T_G2XSH + i]; };
    auto tg2sl = [&](uint i) -> uint { return tab[T_G2SL + i]; };
    auto tg2sh = [&](uint i) -> uint { return tab[T_G2SH + i]; };
    auto tg3xxs = [&](uint i) -> uint { return tab[T_G3XXS + i]; };
    auto tg3s = [&](uint i) -> uint { return tab[T_G3S + i]; };

    // fp16 at a byte offset: params streams pack fp16s back-to-back, so a block's
    // scale can sit in either half of a u32.
    auto h16_at = [&](uint byte_off) -> float {
        uint w = p[byte_off >> 2];
        uint h = ((byte_off & 2u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
        return float(as_type<half2>(h).x);
    };
    auto u32_at = [&](uint byte_off) -> uint { return c[byte_off >> 2]; };
    auto p32_at = [&](uint byte_off) -> uint { return p[byte_off >> 2]; };
    auto i8 = [&](uint v) -> int { return int(v & 0xFFu) - (int(v & 0x80u) << 1); };
    auto sgn = [&](bool neg) -> float { return neg ? -1.0 : 1.0; };
    auto p8 = [&](uint off) -> uint { return (p[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; };
    // u32 at a byte offset in the params stream: block strides are not multiples
    // of 4, so a word read can straddle u32 boundaries
    auto p32b = [&](uint off) -> uint {
        return p8(off) | (p8(off + 1u) << 8u) | (p8(off + 2u) << 16u) | (p8(off + 3u) << 24u);
    };
    auto c8 = [&](uint off) -> uint { return (c[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; };
    auto p_i8 = [&](uint off) -> int { return i8(p8(off)); };

    // 6-bit (scale, min) pair used by Q4_K and Q5_K.
    auto scale_min_k4 = [&](uint j, uint s, thread uint& sc, thread uint& mn) {
        if (j < 4u) { sc = p8(s + j) & 63u; mn = p8(s + j + 4u) & 63u; }
        else {
            sc = (p8(s + j + 4u) & 0xFu) | ((p8(s + j - 4u) >> 6u) << 4u);
            mn = (p8(s + j + 4u) >> 4u) | ((p8(s + j) >> 6u) << 4u);
        }
    };

    // grid accessors: u64 tables are split into lo/hi u32 halves
    auto gbyte2 = [&](uint tab_l, uint tab_h, uint i, uint j) -> uint {
        return (j < 4u) ? ((tab_l >> (8u * j)) & 0xFFu) : ((tab_h >> (8u * (j - 4u))) & 0xFFu);
    };
    auto sg = [&](uint signs, uint j) -> float { return (signs & tkm(j)) != 0u ? -1.0 : 1.0; };

    auto xv = [&](uint i) -> float { return x[i]; };

    auto dot_block = [&](uint cb, uint pb, uint ab, uint be) -> float {
        float acc = 0.0;

        // FORMAT is a specialization constant: one uniform branch, folded by the
        // compiler per pipeline. All branches must survive compilation.
        if (FORMAT == 0u) {
            for (uint i = 0u; i < 32u; ++i) {
                acc += as_type<float>(u32_at(cb + 4u * i)) * xv(ab + i);
            }
        } else if (FORMAT == 1u) {
            for (uint i = 0u; i < 32u; ++i) {
                uint w = c[(cb >> 2) + (i >> 1)];
                acc += float(as_type<half2>((i & 1u) == 0u ? (w & 0xFFFFu) : (w >> 16u)).x) * xv(ab + i);
            }
        } else if (FORMAT == 2u) {   // Q8_0: 32 int8 with one fp16 scale
            float d = h16_at(pb);
            for (uint i = 0u; i < 32u; ++i) {
                acc += d * float(i8(c8(cb + i))) * xv(ab + i);
            }

        } else if (FORMAT == 3u) {   // Q2_K: 2-bit codes, per-16 scale+min, super scale/min in params[16..20]
            float d = h16_at(pb + 16u);
            float mn = h16_at(pb + 18u);
            uint is = 0u;
            for (uint n = 0u; n < 256u; n += 128u) {
                uint shift = 0u;
                uint qo = cb + (n >> 2);
                for (uint j = 0u; j < 4u; ++j) {
                    uint sc = p8(pb + is); ++is;
                    float dl = d * float(sc & 0xFu);
                    float ml = mn * float(sc >> 4u);
                    for (uint l = 0u; l < 16u; ++l) {
                        acc += (dl * float((c8(qo + l) >> shift) & 3u) - ml) * xv(ab + n + j * 32u + l);
                    }
                    sc = p8(pb + is); ++is;
                    dl = d * float(sc & 0xFu);
                    ml = mn * float(sc >> 4u);
                    for (uint l = 0u; l < 16u; ++l) {
                        acc += (dl * float((c8(qo + l + 16u) >> shift) & 3u) - ml) * xv(ab + n + j * 32u + 16u + l);
                    }
                    shift += 2u;
                }
            }

        } else if (FORMAT == 4u) {   // Q3_K: 2-bit codes + high mask, 6-bit scales unpacked from 12 bytes
            float d_all = h16_at(pb + 12u);
            uint sc0 = p32b(pb), sc1 = p32b(pb + 4u), tmp = p32b(pb + 8u);
            uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint a0 = (sc0 & km2) | ((tmp & km1) << 4u);
            uint a1 = (sc1 & km2) | (((tmp >> 2u) & km1) << 4u);
            uint a2 = ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u);
            uint a3 = ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u);
            uint aux[4] = {a0, a1, a2, a3};
            uint is = 0u, m = 1u;
            for (uint n = 0u; n < 256u; n += 128u) {
                uint shift = 0u;
                // codes stream = hmask[0..32] then qs[32..96]: qs advances 32 B
                // per 128 weights. hmask does NOT advance: `m` is never reset, so
                // bits 0..3 of each byte serve the first 128 weights and bits 4..7
                // the second — matching ggml's packing exactly.
                uint qb = cb + 32u + (n >> 2);
                for (uint j = 0u; j < 4u; ++j) {
                    uint s = (aux[is >> 2u] >> ((is & 3u) * 8u)) & 0xFFu;
                    float dl = d_all * float(int(s) - 32);
                    ++is;
                    for (uint l = 0u; l < 16u; ++l) {
                        int q = int((c8(qb + l) >> shift) & 3u) - ((c8(cb + l) & m) != 0u ? 0 : 4);
                        acc += dl * float(q) * xv(ab + n + j * 32u + l);
                    }
                    s = (aux[is >> 2u] >> ((is & 3u) * 8u)) & 0xFFu;
                    dl = d_all * float(int(s) - 32);
                    ++is;
                    for (uint l = 0u; l < 16u; ++l) {
                        int q = int((c8(qb + l + 16u) >> shift) & 3u) - ((c8(cb + l + 16u) & m) != 0u ? 0 : 4);
                        acc += dl * float(q) * xv(ab + n + j * 32u + 16u + l);
                    }
                    shift += 2u;
                    m <<= 1u;
                }
            }

        } else if (FORMAT == 5u || FORMAT == 6u) {   // Q4_K / Q5_K: 4 (or 5) bit codes, per-32 scale and min
            float d = h16_at(pb);
            float mn = h16_at(pb + 2u);
            uint s = pb + 4u;
            uint is = 0u;
            uint u1 = 1u, u2 = 2u;
            uint qh_bytes = (FORMAT == 6u) ? 32u : 0u;   // Q5_K carries a high-bit plane
            for (uint n = 0u; n < 256u; n += 64u) {
                uint sc1, mn1, sc2, mn2;
                scale_min_k4(is, s, sc1, mn1);
                scale_min_k4(is + 1u, s, sc2, mn2);
                float d1 = d * float(sc1), m1 = mn * float(mn1);
                float d2 = d * float(sc2), m2 = mn * float(mn2);
                uint qo = cb + qh_bytes + (n >> 1);
                for (uint l = 0u; l < 32u; ++l) {
                    uint q = c8(qo + l) & 0xFu;
                    if (FORMAT == 6u) { q += ((c8(cb + l) & u1) != 0u) ? 16u : 0u; }
                    acc += (d1 * float(q) - m1) * xv(ab + n + l);
                }
                for (uint l = 0u; l < 32u; ++l) {
                    uint q = c8(qo + l) >> 4u;
                    if (FORMAT == 6u) { q += ((c8(cb + l) & u2) != 0u) ? 16u : 0u; }
                    acc += (d2 * float(q) - m2) * xv(ab + n + 32u + l);
                }
                is += 2u;
                u1 <<= 2u; u2 <<= 2u;
            }
        } else if (FORMAT == 7u) {   // Q6_K: codes 0..192, scales[16] + fp16 d in params
            float d = h16_at(pb + 16u);
            for (uint n = 0u; n < 256u; n += 128u) {
                uint qlo = cb + (n >> 1);
                uint qho = cb + 128u + (n >> 2);
                for (uint l = 0u; l < 32u; ++l) {
                    uint is = l / 16u;
                    uint hi = c8(qho + l);
                    int q1 = int((c8(qlo + l) & 0xFu) | ((hi & 3u) << 4u)) - 32;
                    int q2 = int((c8(qlo + 32u + l) & 0xFu) | (((hi >> 2u) & 3u) << 4u)) - 32;
                    int q3 = int((c8(qlo + l) >> 4u) | (((hi >> 4u) & 3u) << 4u)) - 32;
                    int q4 = int((c8(qlo + 32u + l) >> 4u) | (((hi >> 6u) & 3u) << 4u)) - 32;
                    uint so = pb + (n >> 4);
                    acc += d * float(p_i8(so + is)) * float(q1) * xv(ab + n + l);
                    acc += d * float(p_i8(so + is + 2u)) * float(q2) * xv(ab + n + 32u + l);
                    acc += d * float(p_i8(so + is + 4u)) * float(q3) * xv(ab + n + 64u + l);
                    acc += d * float(p_i8(so + is + 6u)) * float(q4) * xv(ab + n + 96u + l);
                }
            }

        } else if (FORMAT == 14u) {   // IQ4_XS: 8 sub-blocks of 32, 6-bit sub-scales, 16-entry signed table
            float d = h16_at(pb);
            uint scales_h = (p32_at(pb) >> 16u) & 0xFFFFu;
            for (uint ib = 0u; ib < 8u; ++ib) {
                uint ls_low = (p8(pb + 4u + ib / 2u) >> (4u * (ib % 2u))) & 0xFu;
                uint ls = ls_low | (((scales_h >> (2u * ib)) & 3u) << 4u);
                float dl = d * (float(ls) - 32.0);
                for (uint j = 0u; j < 16u; ++j) {
                    uint v = c8(cb + ib * 16u + j);
                    acc += dl * float(IQ4NL[v & 0xFu]) * xv(ab + ib * 32u + j);
                    acc += dl * float(IQ4NL[v >> 4u]) * xv(ab + ib * 32u + j + 16u);
                }
            }

        } else if (FORMAT == 8u) {   // IQ2_XXS: codes = 64 B of qs; params = fp16 d
            float d = h16_at(pb);
            for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
                uint w0 = c[(cb >> 2) + 2u * ib32];        // 4 grid indices
                uint aux = c[(cb >> 2) + 2u * ib32 + 1u];  // scale + signs
                float db = d * (0.5 + float(aux >> 28u)) * 0.25;
                for (uint l = 0u; l < 4u; ++l) {
                    uint idx = (w0 >> (8u * l)) & 0xFFu;
                    uint signs = tks((aux >> (7u * l)) & 127u);
                    for (uint j = 0u; j < 8u; ++j) {
                        acc += db * float(gbyte2(tg2xxsl(idx), tg2xxsh(idx), idx, j)) * sg(signs, j)
                             * xv(ab + ib32 * 32u + l * 8u + j);
                    }
                }
            }

        } else if (FORMAT == 9u) {   // IQ2_XS: codes = 64 B (u16 indices); params = d + 8 scale bytes
            float d = h16_at(pb);
            for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
                float db0 = d * (0.5 + float(p8(pb + 2u + ib32) & 0xFu)) * 0.25;
                float db1 = d * (0.5 + float(p8(pb + 2u + ib32) >> 4u)) * 0.25;
                for (uint l = 0u; l < 4u; ++l) {
                    uint word = c[(cb >> 2) + 2u * ib32 + (l >> 1u)];
                    uint qv = ((l & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
                    uint idx = qv & 511u;
                    uint signs = tks(qv >> 9u);
                    float dl = (l < 2u) ? db0 : db1;
                    for (uint j = 0u; j < 8u; ++j) {
                        acc += dl * float(gbyte2(tg2xsl(idx), tg2xsh(idx), idx, j)) * sg(signs, j)
                             * xv(ab + ib32 * 32u + l * 8u + j);
                    }
                }
            }

        } else if (FORMAT == 10u) {   // IQ2_S: codes = 64 B (indices + sign bytes); params = d + qh + scales
            float d = h16_at(pb);
            for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
                float db0 = d * (0.5 + float(p8(pb + 10u + ib32) & 0xFu)) * 0.25;
                float db1 = d * (0.5 + float(p8(pb + 10u + ib32) >> 4u)) * 0.25;
                uint qh = p8(pb + 2u + ib32);
                for (uint l = 0u; l < 4u; ++l) {
                    uint idx = c8(cb + 4u * ib32 + l) | ((qh << (8u - 2u * l)) & 0x300u);
                    uint signs = c8(cb + 32u + 4u * ib32 + l);
                    float dl = (l < 2u) ? db0 : db1;
                    for (uint j = 0u; j < 8u; ++j) {
                        acc += dl * float(gbyte2(tg2sl(idx), tg2sh(idx), idx, j)) * sg(signs, j)
                             * xv(ab + ib32 * 32u + l * 8u + j);
                    }
                }
            }

        } else if (FORMAT == 11u) {   // IQ3_XXS: codes = 96 B (indices + scale/sign bytes); params = fp16 d
            float d = h16_at(pb);
            for (uint ib32 = 0u; ib32 < 8u; ++ib32) {
                uint aux = c[(cb >> 2) + 16u + ib32];
                float db = d * (0.5 + float(aux >> 28u)) * 0.5;
                for (uint l = 0u; l < 4u; ++l) {
                    uint signs = tks((aux >> (7u * l)) & 127u);
                    uint i1 = c8(cb + 8u * ib32 + 2u * l);
                    uint i2 = c8(cb + 8u * ib32 + 2u * l + 1u);
                    for (uint j = 0u; j < 4u; ++j) {
                        acc += db * float((tg3xxs(i1) >> (8u * j)) & 0xFFu) * sg(signs, j)
                             * xv(ab + ib32 * 32u + l * 8u + j);
                        acc += db * float((tg3xxs(i2) >> (8u * j)) & 0xFFu) * sg(signs, j + 4u)
                             * xv(ab + ib32 * 32u + l * 8u + j + 4u);
                    }
                }
            }

        } else if (FORMAT == 12u) {   // IQ3_S: codes = 64 B indices; params = d + qh(8) + signs(32) + scales(4)
            float d = h16_at(pb);
            for (uint hi = 0u; hi < 4u; ++hi) {
                float db1 = d * float(1 + 2 * int(p8(pb + 42u + hi) & 0xFu));
                float db2 = d * float(1 + 2 * int(p8(pb + 42u + hi) >> 4u));
                for (uint hf = 0u; hf < 2u; ++hf) {
                    float db = (hf == 0u) ? db1 : db2;
                    uint qhb = p8(pb + 2u + 2u * hi + hf);
                    uint qo = 16u * hi + 8u * hf;
                    uint so = 8u * hi + 4u * hf;
                    for (uint l = 0u; l < 4u; ++l) {
                        uint i1 = c8(cb + qo + 2u * l)       | ((qhb << (8u - 2u * l)) & 0x100u);
                        uint i2 = c8(cb + qo + 2u * l + 1u)  | ((qhb << (7u - 2u * l)) & 0x100u);
                        uint signs = p8(pb + 10u + so + l);
                        for (uint j = 0u; j < 4u; ++j) {
                            acc += db * float((tg3s(i1) >> (8u * j)) & 0xFFu) * sg(signs, j)
                                 * xv(ab + qo * 4u + 2u * l * 4u + j);
                            acc += db * float((tg3s(i2) >> (8u * j)) & 0xFFu) * sg(signs, j + 4u)
                                 * xv(ab + qo * 4u + 2u * l * 4u + j + 4u);
                        }
                    }
                }
            }

        } else if (FORMAT == 13u) {   // IQ4_NL: 32-elem blocks; codes = 16 B; params = fp16 d
            float d = h16_at(pb);
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                acc += d * float(IQ4NL[v & 0xFu]) * xv(ab + i);
                acc += d * float(IQ4NL[v >> 4u]) * xv(ab + i + 16u);
            }

        } else if (FORMAT == 15u) {   // BF16: 32-elem blocks; codes = 64 B (16 u32)
            for (uint i = 0u; i < 16u; ++i) {
                uint u = c[(cb >> 2u) + i];
                acc += as_type<float>((u & 0xFFFFu) << 16u) * xv(ab + i * 2u);
                acc += as_type<float>(u & 0xFFFF0000u)      * xv(ab + i * 2u + 1u);
            }

        } else if (FORMAT == 16u) {   // Q5_0: 32-elem blocks; codes = 16 B; params = fp16 d + u32 qh (6 B)
            float d = h16_at(pb);
            uint qh = p32b(pb + 2u);
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                uint h0 = ((qh >> i) & 1u) << 4u;
                uint h1 = ((qh >> (i + 16u)) & 1u) << 4u;
                acc += d * float(int((v & 0xFu) | h0) - 16) * xv(ab + i);
                acc += d * float(int((v >> 4u)  | h1) - 16) * xv(ab + i + 16u);
            }

        } else if (FORMAT == 17u) {   // NVFP4: 64-elem blocks; codes = 32 B; params = 4 x UE4M3 scales (4 B)
            for (uint s = 0u; s < 4u; ++s) {
                uint u = p8(pb + s);
                uint ue = (u >> 3u) & 15u;
                uint um = u & 7u;
                float d = (u == 0x7Fu) ? 0.0 : ((ue == 0u) ? (float(um) * (1.0 / 1024.0)) : as_type<float>(((ue + 119u) << 23u) | (um << 20u)));
                for (uint j = 0u; j < 8u; ++j) {
                    uint v = c8(cb + s * 8u + j);
                    uint n0 = v & 15u;
                    uint n1 = v >> 4u;
                    uint m0 = n0 & 7u; uint e0 = m0 >> 1u;
                    int iv0 = (e0 == 0u) ? int(m0) : ((2 + int(m0 & 1u)) << (e0 - 1u));
                    float f0 = float(((n0 & 8u) != 0u) ? -iv0 : iv0);
                    uint m1 = n1 & 7u; uint e1 = m1 >> 1u;
                    int iv1 = (e1 == 0u) ? int(m1) : ((2 + int(m1 & 1u)) << (e1 - 1u));
                    float f1 = float(((n1 & 8u) != 0u) ? -iv1 : iv1);
                    acc += d * f0 * xv(ab + s * 16u + j);
                    acc += d * f1 * xv(ab + s * 16u + j + 8u);
                }
            }

        } else if (FORMAT == 18u) {   // Q4_0: 32-elem blocks; codes = 16 B; params = fp16 d (2 B)
            float d = h16_at(pb);
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                acc += d * float(int(v & 0xFu) - 8) * xv(ab + i);
                acc += d * float(int(v >> 4u)  - 8) * xv(ab + i + 16u);
            }

        } else if (FORMAT == 19u) {   // Q4_1: 32-elem blocks; codes = 16 B; params = fp16 d + fp16 m (4 B)
            float d = h16_at(pb);
            float m = h16_at(pb + 2u);
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                acc += (d * float(v & 0xFu) + m) * xv(ab + i);
                acc += (d * float(v >> 4u)  + m) * xv(ab + i + 16u);
            }

        } else if (FORMAT == 20u) {   // Q5_1: 32-elem blocks; codes = 16 B; params = fp16 d + fp16 m + u32 qh (8 B)
            float d = h16_at(pb);
            float m = h16_at(pb + 2u);
            uint qh = p32b(pb + 4u);
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                uint h0 = ((qh >> i) & 1u) << 4u;
                uint h1 = ((qh >> (i + 16u)) & 1u) << 4u;
                acc += (d * float((v & 0xFu) | h0) + m) * xv(ab + i);
                acc += (d * float((v >> 4u)  | h1) + m) * xv(ab + i + 16u);
            }

        } else if (FORMAT == 21u) {   // IQ1_S: 256-elem blocks; codes = 32 B; params = fp16 d + u16 qh[8] (18 B)
            float d = h16_at(pb);
            for (uint ib = 0u; ib < 8u; ++ib) {
                uint qh_ib = p8(pb + 2u + ib * 2u) | (p8(pb + 3u + ib * 2u) << 8u);
                float dl = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
                float delta = ((qh_ib & 0x8000u) != 0u) ? -0.125 : 0.125;
                for (uint l = 0u; l < 4u; ++l) {
                    uint idx = c8(cb + ib * 4u + l) | (((qh_ib >> (3u * l)) & 7u) << 8u);
                    uint g1 = tab[T_G1SL + idx];
                    uint g2 = tab[T_G1SH + idx];
                    for (uint j = 0u; j < 4u; ++j) {
                        acc += dl * (float(i8(g1 >> (8u * j))) + delta) * xv(ab + ib * 32u + l * 8u + j);
                        acc += dl * (float(i8(g2 >> (8u * j))) + delta) * xv(ab + ib * 32u + l * 8u + 4u + j);
                    }
                }
            }

        } else if (FORMAT == 22u) {   // IQ1_M: 256-elem blocks; codes = 32 B; params = qh[16] + scales[8] (24 B)
            uint sc0 = p8(pb + 16u) | (p8(pb + 17u) << 8u);
            uint sc1 = p8(pb + 18u) | (p8(pb + 19u) << 8u);
            uint sc2 = p8(pb + 20u) | (p8(pb + 21u) << 8u);
            uint sc3 = p8(pb + 22u) | (p8(pb + 23u) << 8u);
            uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
            float d = h16(d_bits);
            for (uint ib = 0u; ib < 8u; ++ib) {
                uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
                uint sh = 6u * (ib & 1u);
                float dl1 = d * float(2u * ((sw >> sh) & 7u) + 1u);
                float dl2 = d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u);
                uint qh0 = p8(pb + ib * 2u);
                uint qh1 = p8(pb + ib * 2u + 1u);
                for (uint l = 0u; l < 4u; ++l) {
                    uint qhb = (l < 2u) ? qh0 : qh1;
                    uint idx = c8(cb + ib * 4u + l) | (((l & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
                    float delta = ((qhb & (((l & 1u) == 0u) ? 0x08u : 0x80u)) != 0u) ? -0.125 : 0.125;
                    float dl = (l < 2u) ? dl1 : dl2;
                    uint g1 = tab[T_G1SL + idx];
                    uint g2 = tab[T_G1SH + idx];
                    for (uint j = 0u; j < 4u; ++j) {
                        acc += dl * (float(i8(g1 >> (8u * j))) + delta) * xv(ab + ib * 32u + l * 8u + j);
                        acc += dl * (float(i8(g2 >> (8u * j))) + delta) * xv(ab + ib * 32u + l * 8u + 4u + j);
                    }
                }
            }

        } else if (FORMAT == 23u) {   // MXFP4: 32-elem blocks; codes = 16 B; params = 1 x E8M0 scale (1 B)
            uint ex = p8(pb);
            float d = as_type<float>((ex < 2u) ? (0x00200000u << ex) : ((ex - 1u) << 23u));
            for (uint i = 0u; i < 16u; ++i) {
                uint v = c8(cb + i);
                uint n0 = v & 15u;
                uint n1 = v >> 4u;
                uint m0 = n0 & 7u; uint e0 = m0 >> 1u;
                int iv0 = (e0 == 0u) ? int(m0) : ((2 + int(m0 & 1u)) << (e0 - 1u));
                float f0 = float(((n0 & 8u) != 0u) ? -iv0 : iv0);
                uint m1 = n1 & 7u; uint e1 = m1 >> 1u;
                int iv1 = (e1 == 0u) ? int(m1) : ((2 + int(m1 & 1u)) << (e1 - 1u));
                float f1 = float(((n1 & 8u) != 0u) ? -iv1 : iv1);
                acc += d * f0 * xv(ab + i);
                acc += d * f1 * xv(ab + i + 16u);
            }

        } else {
            acc = 0.0;   // unreachable: every canonical format has a branch
        }

        return acc;
    };

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint warps = tpg.x / 32u;
    uint row = wg_id.x * warps + warp;
    // No early return: every thread must reach the end, including rows past the end.
    bool row_ok = row < pc.n_rows;

    uint cbase = row * pc.blocks_per_row * CB;    // bytes
    uint pbase = row * pc.blocks_per_row * PB;
    uint be = pc.weights_per_row / pc.blocks_per_row;   // weights per block

    uint tok = wg_id.y;
    uint x_off = tok * pc.weights_per_row;
    float acc = 0.0;
    if (row_ok) {
        for (uint b = lane; b < pc.blocks_per_row; b += 32u) {
            uint cb = cbase + b * CB;
            uint pb = pbase + b * PB;
            uint ab = x_off + b * be;
            acc += dot_block(cb, pb, ab, be);
        }
    }
    // butterfly reduce: pure data shuffles, every lane executes every step
    // (simd_sum after the divergent b-loop loses lanes 16+ on this driver)
    for (uint off = 16u; off > 0u; off >>= 1u) { acc += simd_shuffle_xor(acc, off); }
    if (lane == 0u && row_ok) { o[tok * pc.n_rows + row] = acc; }
}
