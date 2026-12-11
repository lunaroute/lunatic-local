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

constexpr constant uint FMT = SPEC_0;
constexpr constant uint M   = SPEC_1;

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

    uint rw_lo = pc.apply_rw & 0xFFu;
    uint act_ov = pc.apply_rw >> 8u;
    uint as0 = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[0] >> 3u) : sl[0]);
    uint ao0 = as0 * pc.act_stride_u32;
    uint so0 = as0 * pc.sa_stride;

    constexpr uint K_WORDS_HALF = (M >= 2u) ? 2048u : 1024u; // M==1: 10.2 KiB (3 WGs/core); M>=2: 19.0 KiB (covers cnt<=4 @ K=2048!)
    constexpr uint K_WORDS_I8   = 2048u;
    constexpr uint SB_STRIDE    = 17u;
    threadgroup half2 pair_tab[256];
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[256];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);

    if (FMT == 1u || FMT == 2u) {
        pair_tab[tid] = half2(IQ4NL_H[tid & 15u], IQ4NL_H[tid >> 4u]);
    } else if (FMT == 3u) {
        pair_tab[tid] = half2(half(tid & 15u), half((tid >> 4u) & 15u));
    }

    uint k_u32 = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? (pc.n_blocks * 8u) : (pc.n_blocks * 64u);
    uint k_sc  = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? pc.n_blocks        : (pc.n_blocks * 8u);
    bool use_sh       = (cnt == 1u) && (k_u32 <= K_WORDS_HALF);
    bool use_sh_multi = (cnt > 1u)  && (cnt * k_u32 <= K_WORDS_HALF);
    bool use_sh_i8    = (cnt > 1u)  && (!use_sh_multi) && (cnt * k_u32 <= K_WORDS_I8);

    if (use_sh) {
        for (uint i = tid; i < k_u32; i += 256u) {
            uint sb    = i >> 3u;
            uint in_sb = (i & 7u) * 2u;
            char4 c4 = as_type<char4>(act[ao0 + i]);
            sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
            sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
        }
        for (uint i = tid; i < k_sc; i += 256u) sh_sa[i] = asc[so0 + i];
    } else if (use_sh_multi) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (pc.apply_rw == 0u) ? (sl[k] >> 3u) : sl[k];
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) {
                uint sb    = k * k_sc + (i >> 3u);
                uint in_sb = (i & 7u) * 2u;
                char4 c4 = as_type<char4>(act[aok + i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
            }
            for (uint i = tid; i < k_sc; i += 256u) sh_sa[k * k_sc + i] = asc[sok + i];
        }
    } else if (use_sh_i8) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (pc.apply_rw == 0u) ? (sl[k] >> 3u) : sl[k];
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) sh_ai8[k * k_u32 + i] = act[aok + i];
            for (uint i = tid; i < k_sc;  i += 256u) sh_sa[k * k_sc + i]   = asc[sok + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg_id.x * 8u + sg_id;
    if (row >= pc.n_rows) return;
    uint total_row = eid * pc.n_rows + row;

    if (cnt == 1u && FMT <= 7u) {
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
                    uint a2_lo = (b * 8u + sb_lo) * SB_STRIDE + qlane * 4u;
                    uint a2_hi = a2_lo + SB_STRIDE;
                    float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                    float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                    float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                    float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                    float4 pl = fma(wl1, al1, wl0 * al0);
                    float4 ph = fma(wh1, ah1, wh0 * ah0);
                    float4 sl8 = al0 + al1, sh8 = ah0 + ah1;
                    acc = fma(sh_sa[b * 8u + sb_lo], dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * ((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc);
                    acc = fma(sh_sa[b * 8u + sb_hi], dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * ((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc);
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
#elif SPEC_0 == 5u
        uint lb = lane >> 2u, sub = lane & 3u;
        uint cbase = total_row * pc.n_blocks * 8u;
        uint pbase = total_row * pc.n_blocks;
        for (uint base = 0u; base < pc.n_blocks; base += 8u) {
            uint blk = base + lb;
            if (blk < pc.n_blocks) {
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 8u + sub * 2u);
                uint pidx = pbase + blk;
                half2 ph = as_type<half2>(params[pidx >> 1u]);
                float d = float(((pidx & 1u) == 0u) ? ph.x : ph.y);
                char4 w0 = as_type<char4>(qw.x), w1 = as_type<char4>(qw.y);
                if (use_sh) {
                    uint a2 = blk * SB_STRIDE + sub * 4u;
                    float4 p = fma(float4(w1), float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), float4(w0) * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u])));
                    acc = fma(d * sh_sa[blk], (p.x + p.y) + (p.z + p.w), acc);
                } else {
                    int2 av = *reinterpret_cast<device const int2*>(act + ao0 + blk * 8u + sub * 2u);
                    float4 p = fma(float4(w1), float4(as_type<char4>(av.y)), float4(w0) * float4(as_type<char4>(av.x)));
                    acc = fma(d * asc[so0 + blk], (p.x + p.y) + (p.z + p.w), acc);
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
                float d = h16_p(params, pb + 16u);
                uint so = pb + half128 * 8u;
                float ds0 = d * pi8f(p8(params, so + 0u + h16)), ds1 = d * pi8f(p8(params, so + 2u + h16));
                float ds2 = d * pi8f(p8(params, so + 4u + h16)), ds3 = d * pi8f(p8(params, so + 6u + h16));
                uint c_u32 = cbase_u32 + b * 48u;
                uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 8u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
                ql1 = codes[c_u32 + half128 * 16u + 8u + l8];
                float4 w0 = float4(as_type<uchar4>((ql0 & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4u)));
                float4 w1 = float4(as_type<uchar4>((ql1 & 0x0F0F0F0Fu) | (((qhw >> 2u) & 0x03030303u) << 4u)));
                float4 w2 = float4(as_type<uchar4>(((ql0 >> 4u) & 0x0F0F0F0Fu) | (((qhw >> 4u) & 0x03030303u) << 4u)));
                float4 w3 = float4(as_type<uchar4>(((ql1 >> 4u) & 0x0F0F0F0Fu) | (((qhw >> 6u) & 0x03030303u) << 4u)));
                uint sb_base = half128 * 4u;
                if (use_sh) {
                    uint sc_idx = b * 8u + sb_base;
                    uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                    float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                    float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                    float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                    float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                    acc = fma(sh_sa[sc_idx + 0u] * ds0, ((w0.x*a0.x + w0.y*a0.y) + (w0.z*a0.z + w0.w*a0.w)) - 32.0f * ((a0.x+a0.y)+(a0.z+a0.w)), acc);
                    acc = fma(sh_sa[sc_idx + 1u] * ds1, ((w1.x*a1.x + w1.y*a1.y) + (w1.z*a1.z + w1.w*a1.w)) - 32.0f * ((a1.x+a1.y)+(a1.z+a1.w)), acc);
                    acc = fma(sh_sa[sc_idx + 2u] * ds2, ((w2.x*a2.x + w2.y*a2.y) + (w2.z*a2.z + w2.w*a2.w)) - 32.0f * ((a2.x+a2.y)+(a2.z+a2.w)), acc);
                    acc = fma(sh_sa[sc_idx + 3u] * ds3, ((w3.x*a3.x + w3.y*a3.y) + (w3.z*a3.z + w3.w*a3.w)) - 32.0f * ((a3.x+a3.y)+(a3.z+a3.w)), acc);
                } else {
                    uint ao_base = b * 64u + sb_base * 8u + l8;
                    float4 a0 = float4(as_type<char4>(act[ao0 + ao_base + 0u])),  a1 = float4(as_type<char4>(act[ao0 + ao_base + 8u]));
                    float4 a2 = float4(as_type<char4>(act[ao0 + ao_base + 16u])), a3 = float4(as_type<char4>(act[ao0 + ao_base + 24u]));
                    uint sc_idx = so0 + b * 8u + sb_base;
                    acc = fma(asc[sc_idx + 0u] * ds0, ((w0.x*a0.x + w0.y*a0.y) + (w0.z*a0.z + w0.w*a0.w)) - 32.0f * ((a0.x+a0.y)+(a0.z+a0.w)), acc);
                    acc = fma(asc[sc_idx + 1u] * ds1, ((w1.x*a1.x + w1.y*a1.y) + (w1.z*a1.z + w1.w*a1.w)) - 32.0f * ((a1.x+a1.y)+(a1.z+a1.w)), acc);
                    acc = fma(asc[sc_idx + 2u] * ds2, ((w2.x*a2.x + w2.y*a2.y) + (w2.z*a2.z + w2.w*a2.w)) - 32.0f * ((a2.x+a2.y)+(a2.z+a2.w)), acc);
                    acc = fma(asc[sc_idx + 3u] * ds3, ((w3.x*a3.x + w3.y*a3.y) + (w3.z*a3.z + w3.w*a3.w)) - 32.0f * ((a3.x+a3.y)+(a3.z+a3.w)), acc);
                }
            }
        }
#elif SPEC_0 == 0u
        uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 6u;
        for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
            uint pb = pbase + blk * 6u;
            float d = h16_p(params, pb);
            uint qh = u32_p(params, pb + 2u), cb = cbase + blk * 4u;
            float dot = 0.0f; int asum = 0;
            for (uint j = 0u; j < 4u; ++j) {
                uint vui = codes[cb + j], qh_lo = (qh >> (j * 4u)) & 0xFu, qh_hi = (qh >> (16u + j * 4u)) & 0xFu;
                uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
                uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
                int a0 = act[ao0 + blk * 8u + j], a1 = act[ao0 + blk * 8u + 4u + j];
                dot += dot4_u8_i8((vui & 0x0F0F0F0Fu) | h0, a0) + dot4_u8_i8(((vui >> 4u) & 0x0F0F0F0Fu) | h1, a1);
                asum += sum4_i8(a0) + sum4_i8(a1);
            }
            acc += asc[so0 + blk] * d * (dot - 16.0f * float(asum));
        }
#elif SPEC_0 == 1u
        uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 2u;
        for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
            float d = h16_p(params, pbase + blk * 2u), dot = 0.0f;
            uint cb = cbase + blk * 4u;
            for (uint j = 0u; j < 4u; ++j) {
                uint vui = codes[cb + j], vhi = vui >> 4u;
                float4 wl = float4(half4(pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)], pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)]));
                float4 wh = float4(half4(pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)], pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)]));
                float4 p = fma(wh, float4(as_type<char4>(act[ao0 + blk * 8u + 4u + j])), wl * float4(as_type<char4>(act[ao0 + blk * 8u + j])));
                dot += (p.x + p.y) + (p.z + p.w);
            }
            acc += asc[so0 + blk] * d * dot;
        }
#else
        uint ib = lane & 7u, lb = lane >> 3u;
        uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 20u;
        uint sh = (ib & 3u) * 2u, half_off = (ib >> 2u) * 32u;
        for (uint base = 0u; base < pc.n_blocks; base += 4u) {
            uint blk = base + lb;
            if (blk < pc.n_blocks) {
                uint qo = (cbase + blk * 64u + half_off) >> 2u, pb = pbase + blk * 20u;
                float d = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
                uint sc0 = p8(params, pb + ib * 2u), sc1 = p8(params, pb + ib * 2u + 1u);
                float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
                float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
                uint sb_idx = blk * 8u + ib, a_rel = ao0 + sb_idx * 8u;
                float da = 0.0f, db = 0.0f; int ha = 0, hb = 0;
                for (uint j = 0u; j < 4u; ++j) {
                    int a0 = act[a_rel + j], a1 = act[a_rel + 4u + j];
                    da += dot4_u8_i8((codes[qo + j] >> sh) & 0x03030303u, a0);
                    db += dot4_u8_i8((codes[qo + 4u + j] >> sh) & 0x03030303u, a1);
                    ha += sum4_i8(a0); hb += sum4_i8(a1);
                }
                acc += asc[so0 + sb_idx] * ((dl0 * da - ml0 * float(ha)) + (dl1 * db - ml1 * float(hb)));
            }
        }
#endif
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (rw_lo != 0u) acc *= rwb[sl[0]];
            outv[sl[0] * pc.n_rows + row] = acc;
        }
        return;
    }

    uint ao[M], so[M];
    float acc_m[M];
    #pragma unroll
    for (uint k = 0u; k < M; ++k) {
        uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] >> 3u) : sl[k]);
        ao[k] = ask * pc.act_stride_u32;
        so[k] = ask * pc.sa_stride;
        acc_m[k] = 0.0f;
    }

#if SPEC_0 == 2u
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 32u, pbase = total_row * pc.n_blocks * 2u;
    for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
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
            uint sb = blk * 8u + ib;
            if (use_sh_multi) {
                if (M == 2u) {
                    // Compile-time hoisted 2-slot deduplicated MTP verify fast path (zero dynamic loop/array spill!)
                    uint a2_0 = sb * SB_STRIDE + h * 4u;
                    uint a2_1 = (k_sc + sb) * SB_STRIDE + h * 4u;
                    float4 p0 = wl0 * float4(half4(sh_af[a2_0 + 0u],  sh_af[a2_0 + 1u]));
                    p0 = fma(wl1, float4(half4(sh_af[a2_0 + 2u],  sh_af[a2_0 + 3u])),  p0);
                    p0 = fma(wh0, float4(half4(sh_af[a2_0 + 8u],  sh_af[a2_0 + 9u])),  p0);
                    p0 = fma(wh1, float4(half4(sh_af[a2_0 + 10u], sh_af[a2_0 + 11u])), p0);
                    float4 p1 = wl0 * float4(half4(sh_af[a2_1 + 0u],  sh_af[a2_1 + 1u]));
                    p1 = fma(wl1, float4(half4(sh_af[a2_1 + 2u],  sh_af[a2_1 + 3u])),  p1);
                    p1 = fma(wh0, float4(half4(sh_af[a2_1 + 8u],  sh_af[a2_1 + 9u])),  p1);
                    p1 = fma(wh1, float4(half4(sh_af[a2_1 + 10u], sh_af[a2_1 + 11u])), p1);
                    acc_m[0] = fma(dl * sh_sa[sb],        (p0.x + p0.y) + (p0.z + p0.w), acc_m[0]);
                    acc_m[1] = fma(dl * sh_sa[k_sc + sb], (p1.x + p1.y) + (p1.z + p1.w), acc_m[1]);
                } else {
                    for (uint k = 0u; k < cnt; ++k) {
                        uint a2 = (k * k_sc + sb) * SB_STRIDE + h * 4u;
                        float4 p = wl0 * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                        p = fma(wl1, float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  p);
                        p = fma(wh0, float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  p);
                        p = fma(wh1, float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), p);
                        acc_m[k] = fma(dl * sh_sa[k * k_sc + sb], (p.x + p.y) + (p.z + p.w), acc_m[k]);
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
                    float4 p = wl0 * float4(as_type<char4>(alo.x));
                    p = fma(wl1, float4(as_type<char4>(alo.y)), p);
                    p = fma(wh0, float4(as_type<char4>(ahi.x)), p);
                    p = fma(wh1, float4(as_type<char4>(ahi.y)), p);
                    acc_m[k] = fma(dl * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 3u || SPEC_0 == 4u
    uint sub16 = lane & 15u, pair = sub16 >> 2u, qlane = sub16 & 3u, lb2 = lane >> 4u;
    constexpr uint CW = (FMT == 3u) ? 32u : 40u;
    uint cbase_u32 = total_row * pc.n_blocks * CW, pbase_u32 = total_row * pc.n_blocks * 4u;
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
            uint2 w_lo = qw & 0x0F0F0F0Fu, w_hi = (qw >> 4u) & 0x0F0F0F0Fu;
            if (FMT == 4u) {
                uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                w_lo |= (((hw >> sb_lo) & 0x01010101u) << 4u);
                w_hi |= (((hw >> sb_hi) & 0x01010101u) << 4u);
            }
            float4 wl0 = float4(as_type<uchar4>(w_lo.x)), wl1 = float4(as_type<uchar4>(w_lo.y));
            float4 wh0 = float4(as_type<uchar4>(w_hi.x)), wh1 = float4(as_type<uchar4>(w_hi.y));
            if (use_sh_multi) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_m  = k * k_sc + b * 8u;
                    uint a2_lo = (sb_m + sb_lo) * SB_STRIDE + qlane * 4u;
                    uint a2_hi = a2_lo + SB_STRIDE;
                    float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                    float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                    float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                    float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                    float4 pl = fma(wl1, al1, wl0 * al0);
                    float4 ph = fma(wh1, ah1, wh0 * ah0);
                    float4 sl8 = al0 + al1, sh8 = ah0 + ah1;
                    acc_m[k] = fma(sh_sa[sb_m + sb_lo], dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * ((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc_m[k]);
                    acc_m[k] = fma(sh_sa[sb_m + sb_hi], dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * ((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc_m[k]);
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
                    acc_m[k] = fma(sa_lo, dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * float((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc_m[k]);
                    acc_m[k] = fma(sa_hi, dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * float((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 0u
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 6u;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        uint pb = pbase + blk * 6u, qh = u32_p(params, pb + 2u), cb = cbase + blk * 4u;
        float d = h16_p(params, pb);
        float dm[M]; int sm[M];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) { dm[k] = 0.0f; sm[k] = 0; }
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j], qh_lo = (qh >> (j * 4u)) & 0xFu, qh_hi = (qh >> (16u + j * 4u)) & 0xFu;
            uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
            uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
            uint w0 = (vui & 0x0F0F0F0Fu) | h0, w1 = ((vui >> 4u) & 0x0F0F0F0Fu) | h1;
            for (uint k = 0u; k < cnt; ++k) {
                int a0 = act[ao[k] + blk * 8u + j], a1 = act[ao[k] + blk * 8u + 4u + j];
                dm[k] += dot4_u8_i8(w0, a0) + dot4_u8_i8(w1, a1);
                sm[k] += sum4_i8(a0) + sum4_i8(a1);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * d * (dm[k] - 16.0f * float(sm[k]));
    }
#elif SPEC_0 == 1u
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 2u;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        float d = h16_p(params, pbase + blk * 2u), dm[M];
        uint cb = cbase + blk * 4u;
        #pragma unroll
        for (uint k = 0u; k < M; ++k) dm[k] = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j], vhi = vui >> 4u;
            float4 wl = float4(half4(pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)], pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)]));
            float4 wh = float4(half4(pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)], pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)]));
            for (uint k = 0u; k < cnt; ++k) {
                float4 p = fma(wh, float4(as_type<char4>(act[ao[k] + blk * 8u + 4u + j])), wl * float4(as_type<char4>(act[ao[k] + blk * 8u + j])));
                dm[k] += (p.x + p.y) + (p.z + p.w);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * d * dm[k];
    }
#elif SPEC_0 == 5u
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 8u, pbase = total_row * pc.n_blocks;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint2 qw = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 8u + sub * 2u);
            uint pidx = pbase + blk;
            half2 ph = as_type<half2>(params[pidx >> 1u]);
            float d = float(((pidx & 1u) == 0u) ? ph.x : ph.y);
            float4 w0 = float4(as_type<char4>(qw.x)), w1 = float4(as_type<char4>(qw.y));
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(d * asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#elif SPEC_0 == 6u
    uint sub16 = lane & 15u, half128 = sub16 >> 3u, l8 = sub16 & 7u, h16 = l8 >> 2u, lb2 = lane >> 4u;
    uint cbase_u32 = total_row * pc.n_blocks * 48u, pbase = total_row * pc.n_blocks * 18u;
    for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
        uint b = blk_base + lb2;
        if (b < pc.n_blocks) {
            uint pb = pbase + b * 18u, sop = pb + half128 * 8u;
            float d = h16_p(params, pb + 16u);
            float ds0 = d * pi8f(p8(params, sop + 0u + h16)), ds1 = d * pi8f(p8(params, sop + 2u + h16));
            float ds2 = d * pi8f(p8(params, sop + 4u + h16)), ds3 = d * pi8f(p8(params, sop + 6u + h16));
            uint c_u32 = cbase_u32 + b * 48u;
            uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 16u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
            float4 w0 = float4(as_type<uchar4>((ql0 & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4u)));
            float4 w1 = float4(as_type<uchar4>((ql1 & 0x0F0F0F0Fu) | (((qhw >> 2u) & 0x03030303u) << 4u)));
            float4 w2 = float4(as_type<uchar4>(((ql0 >> 4u) & 0x0F0F0F0Fu) | (((qhw >> 4u) & 0x03030303u) << 4u)));
            float4 w3 = float4(as_type<uchar4>(((ql1 >> 4u) & 0x0F0F0F0Fu) | (((qhw >> 6u) & 0x03030303u) << 4u)));
            uint sb_base = half128 * 4u, ao_base = b * 64u + sb_base * 8u + l8;
            for (uint k = 0u; k < cnt; ++k) {
                float4 a0 = float4(as_type<char4>(act[ao[k] + ao_base + 0u])),  a1 = float4(as_type<char4>(act[ao[k] + ao_base + 8u]));
                float4 a2 = float4(as_type<char4>(act[ao[k] + ao_base + 16u])), a3 = float4(as_type<char4>(act[ao[k] + ao_base + 24u]));
                uint sc_idx = so[k] + b * 8u + sb_base;
                acc_m[k] = fma(asc[sc_idx + 0u] * ds0, ((w0.x*a0.x + w0.y*a0.y) + (w0.z*a0.z + w0.w*a0.w)) - 32.0f * ((a0.x+a0.y)+(a0.z+a0.w)), acc_m[k]);
                acc_m[k] = fma(asc[sc_idx + 1u] * ds1, ((w1.x*a1.x + w1.y*a1.y) + (w1.z*a1.z + w1.w*a1.w)) - 32.0f * ((a1.x+a1.y)+(a1.z+a1.w)), acc_m[k]);
                acc_m[k] = fma(asc[sc_idx + 2u] * ds2, ((w2.x*a2.x + w2.y*a2.y) + (w2.z*a2.z + w2.w*a2.w)) - 32.0f * ((a2.x+a2.y)+(a2.z+a2.w)), acc_m[k]);
                acc_m[k] = fma(asc[sc_idx + 3u] * ds3, ((w3.x*a3.x + w3.y*a3.y) + (w3.z*a3.z + w3.w*a3.w)) - 32.0f * ((a3.x+a3.y)+(a3.z+a3.w)), acc_m[k]);
            }
        }
    }
#elif SPEC_0 == 7u
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 20u;
    uint sh = (ib & 3u) * 2u, half_off = (ib >> 2u) * 32u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint qo = (cbase + blk * 64u + half_off) >> 2u, pb = pbase + blk * 20u;
            float d = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
            uint sc0 = p8(params, pb + ib * 2u), sc1 = p8(params, pb + ib * 2u + 1u);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            uint sb_idx = blk * 8u + ib;
            for (uint k = 0u; k < cnt; ++k) {
                uint a_rel = ao[k] + sb_idx * 8u;
                float da = 0.0f, db = 0.0f; int ha = 0, hb = 0;
                for (uint j = 0u; j < 4u; ++j) {
                    int a0 = act[a_rel + j], a1 = act[a_rel + 4u + j];
                    da += dot4_u8_i8((codes[qo + j] >> sh) & 0x03030303u, a0);
                    db += dot4_u8_i8((codes[qo + 4u + j] >> sh) & 0x03030303u, a1);
                    ha += sum4_i8(a0); hb += sum4_i8(a1);
                }
                acc_m[k] += asc[so[k] + sb_idx] * ((dl0 * da - ml0 * float(ha)) + (dl1 * db - ml1 * float(hb)));
            }
        }
    }
#elif SPEC_0 == 8u
    // FMT == 8u: IQ3_S (64B codes + 46B params per 256-elem block; grid table in tab[3976..4488])
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 46u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint cb = cbase + blk * 64u, pb = pbase + blk * 46u;
            float d = h16_p(params, pb);
            uint sc_b = p8(params, pb + 42u + (ib >> 1u));
            float db = d * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u)));
            uint qhb = p8(params, pb + 2u + ib);
            uint sb_idx = blk * 8u + ib;
            uint a_rel_base = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float dsum = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    uint cw = codes[(cb + ib * 8u + l * 2u) >> 2u];
                    uint b_pair = ((l & 1u) == 0u) ? (cw & 0xFFFFu) : (cw >> 16u);
                    uint i1 = (b_pair & 0xFFu) | ((qhb << (8u - 2u * l)) & 0x100u);
                    uint i2 = (b_pair >> 8u)   | ((qhb << (7u - 2u * l)) & 0x100u);
                    uint signs = p8(params, pb + 10u + ib * 4u + l);
                    uchar4 g1 = as_type<uchar4>(tab[3976u + i1]);
                    uchar4 g2 = as_type<uchar4>(tab[3976u + i2]);
                    char4 a1 = as_type<char4>(act[ao[k] + a_rel_base + l * 2u]);
                    char4 a2 = as_type<char4>(act[ao[k] + a_rel_base + l * 2u + 1u]);
                    dsum += (((signs &   1u) != 0u) ? -float(g1.x) : float(g1.x)) * float(a1.x);
                    dsum += (((signs &   2u) != 0u) ? -float(g1.y) : float(g1.y)) * float(a1.y);
                    dsum += (((signs &   4u) != 0u) ? -float(g1.z) : float(g1.z)) * float(a1.z);
                    dsum += (((signs &   8u) != 0u) ? -float(g1.w) : float(g1.w)) * float(a1.w);
                    dsum += (((signs &  16u) != 0u) ? -float(g2.x) : float(g2.x)) * float(a2.x);
                    dsum += (((signs &  32u) != 0u) ? -float(g2.y) : float(g2.y)) * float(a2.y);
                    dsum += (((signs &  64u) != 0u) ? -float(g2.z) : float(g2.z)) * float(a2.z);
                    dsum += (((signs & 128u) != 0u) ? -float(g2.w) : float(g2.w)) * float(a2.w);
                }
                acc_m[k] += asc[so[k] + sb_idx] * db * dsum;
            }
        }
    }
#elif SPEC_0 == 9u
    // FMT == 9u: Q3_K (96B codes = hmask[32] + qs[64], 14B params = scales[12] + d[2] per 256-elem block)
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 96u, pbase = total_row * pc.n_blocks * 14u;
    uint half_i = ib >> 2u, shift = (ib & 3u) * 2u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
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
            uint is0 = ib * 2u, is1 = is0 + 1u;
            float dl0 = d_all * float(int((aux[is0 >> 2u] >> ((is0 & 3u) * 8u)) & 0xFFu) - 32);
            float dl1 = d_all * float(int((aux[is1 >> 2u] >> ((is1 & 3u) * 8u)) & 0xFFu) - 32);
            uint hb = cb >> 2u, qb = (cb + 32u + half_i * 32u) >> 2u;
            uint sb_idx = blk * 8u + ib, a_rel = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float da = 0.0f, db = 0.0f; int ha = 0, hb_s = 0;
                for (uint u = 0u; u < 4u; ++u) {
                    uint w0 = ((codes[qb + u] >> shift) & 0x03030303u) | (((codes[hb + u] >> ib) & 0x01010101u) << 2u);
                    uint w1 = ((codes[qb + 4u + u] >> shift) & 0x03030303u) | (((codes[hb + 4u + u] >> ib) & 0x01010101u) << 2u);
                    int a0 = act[ao[k] + a_rel + u], a1 = act[ao[k] + a_rel + 4u + u];
                    da += dot4_u8_i8(w0, a0); ha += sum4_i8(a0);
                    db += dot4_u8_i8(w1, a1); hb_s += sum4_i8(a1);
                }
                acc_m[k] += asc[so[k] + sb_idx] * (dl0 * (da - 4.0f * float(ha)) + dl1 * (db - 4.0f * float(hb_s)));
            }
        }
    }
#elif SPEC_0 == 10u || SPEC_0 == 11u
    // FMT == 10u: Q4_0 (16B codes + 2B params), FMT == 11u: Q4_1 (16B codes + 4B params)
    constexpr uint PB = (FMT == 10u) ? 2u : 4u;
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * PB;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        uint pb = pbase + blk * PB, cb = cbase + blk * 4u;
        float d = h16_p(params, pb);
        float m_val = (FMT == 10u) ? (-8.0f * d) : h16_p(params, pb + 2u);
        float dm[M]; int sm[M];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) { dm[k] = 0.0f; sm[k] = 0; }
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j];
            uint w0 = vui & 0x0F0F0F0Fu, w1 = (vui >> 4u) & 0x0F0F0F0Fu;
            for (uint k = 0u; k < cnt; ++k) {
                int a0 = act[ao[k] + blk * 8u + j], a1 = act[ao[k] + blk * 8u + 4u + j];
                dm[k] += dot4_u8_i8(w0, a0) + dot4_u8_i8(w1, a1);
                sm[k] += sum4_i8(a0) + sum4_i8(a1);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * (d * dm[k] + m_val * float(sm[k]));
    }
#elif SPEC_0 == 12u
    // FMT == 12u: Q5_1 (16B codes + 8B params = d[2], m[2], qh[4])
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 8u;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        uint pb = pbase + blk * 8u, qh = u32_p(params, pb + 4u), cb = cbase + blk * 4u;
        float d = h16_p(params, pb), m_val = h16_p(params, pb + 2u);
        float dm[M]; int sm[M];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) { dm[k] = 0.0f; sm[k] = 0; }
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j], qh_lo = (qh >> (j * 4u)) & 0xFu, qh_hi = (qh >> (16u + j * 4u)) & 0xFu;
            uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
            uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
            uint w0 = (vui & 0x0F0F0F0Fu) | h0, w1 = ((vui >> 4u) & 0x0F0F0F0Fu) | h1;
            for (uint k = 0u; k < cnt; ++k) {
                int a0 = act[ao[k] + blk * 8u + j], a1 = act[ao[k] + blk * 8u + 4u + j];
                dm[k] += dot4_u8_i8(w0, a0) + dot4_u8_i8(w1, a1);
                sm[k] += sum4_i8(a0) + sum4_i8(a1);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * (d * dm[k] + m_val * float(sm[k]));
    }
#elif SPEC_0 == 13u
    // FMT == 13u: IQ3_XXS (96B codes + 2B params per 256-elem block; grid in tab[3720..3976], ksigns in tab[8..136])
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 96u, pbase = total_row * pc.n_blocks * 2u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint cb = cbase + blk * 96u, pb = pbase + blk * 2u;
            float d = h16_p(params, pb);
            uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
            float db = d * (0.5f + float(aux >> 28u)) * 0.5f;
            uint sb_idx = blk * 8u + ib, a_rel = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float dsum = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    uint cw = codes[(cb + 8u * ib + 2u * l) >> 2u];
                    uint bp = ((l & 1u) == 0u) ? (cw & 0xFFFFu) : (cw >> 16u);
                    uint signs = tab[8u + ((aux >> (7u * l)) & 127u)];
                    uchar4 g1 = as_type<uchar4>(tab[3720u + (bp & 0xFFu)]);
                    uchar4 g2 = as_type<uchar4>(tab[3720u + (bp >> 8u)]);
                    char4 a1 = as_type<char4>(act[ao[k] + a_rel + l * 2u]);
                    char4 a2 = as_type<char4>(act[ao[k] + a_rel + l * 2u + 1u]);
                    dsum += (((signs &   1u) != 0u) ? -float(g1.x) : float(g1.x)) * float(a1.x);
                    dsum += (((signs &   2u) != 0u) ? -float(g1.y) : float(g1.y)) * float(a1.y);
                    dsum += (((signs &   4u) != 0u) ? -float(g1.z) : float(g1.z)) * float(a1.z);
                    dsum += (((signs &   8u) != 0u) ? -float(g1.w) : float(g1.w)) * float(a1.w);
                    dsum += (((signs &  16u) != 0u) ? -float(g2.x) : float(g2.x)) * float(a2.x);
                    dsum += (((signs &  32u) != 0u) ? -float(g2.y) : float(g2.y)) * float(a2.y);
                    dsum += (((signs &  64u) != 0u) ? -float(g2.z) : float(g2.z)) * float(a2.z);
                    dsum += (((signs & 128u) != 0u) ? -float(g2.w) : float(g2.w)) * float(a2.w);
                }
                acc_m[k] += asc[so[k] + sb_idx] * db * dsum;
            }
        }
    }
#elif SPEC_0 == 14u || SPEC_0 == 15u || SPEC_0 == 16u
    // FMT == 14u: IQ2_S (64B codes + 18B params), 15u: IQ2_XS (64B + 10B), 16u: IQ2_XXS (64B + 2B)
    constexpr uint PB = (FMT == 14u) ? 18u : ((FMT == 15u) ? 10u : 2u);
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * PB;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint cb = cbase + blk * 64u, pb = pbase + blk * PB;
            float d = h16_p(params, pb);
            float db0, db1;
            uint g_idx[4], g_sgn[4];
            if (FMT == 14u) {
                uint scb = p8(params, pb + 10u + ib), qh = p8(params, pb + 2u + ib);
                db0 = d * (0.5f + float(scb & 0xFu)) * 0.25f;
                db1 = d * (0.5f + float(scb >> 4u))  * 0.25f;
                uint idx_w = codes[(cb + 4u * ib) >> 2u], sgn_w = codes[(cb + 32u + 4u * ib) >> 2u];
                for (uint l = 0u; l < 4u; ++l) {
                    g_idx[l] = ((idx_w >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
                    g_sgn[l] = (sgn_w >> (8u * l)) & 0xFFu;
                }
            } else if (FMT == 15u) {
                uint scb = p8(params, pb + 2u + ib);
                db0 = d * (0.5f + float(scb & 0xFu)) * 0.25f;
                db1 = d * (0.5f + float(scb >> 4u))  * 0.25f;
                uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
                uint qv[4] = { u2.x & 0xFFFFu, u2.x >> 16u, u2.y & 0xFFFFu, u2.y >> 16u };
                for (uint l = 0u; l < 4u; ++l) {
                    g_idx[l] = qv[l] & 511u;
                    g_sgn[l] = tab[8u + (qv[l] >> 9u)];
                }
            } else {
                uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
                db0 = db1 = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
                for (uint l = 0u; l < 4u; ++l) {
                    g_idx[l] = (u2.x >> (8u * l)) & 0xFFu;
                    g_sgn[l] = tab[8u + ((u2.y >> (7u * l)) & 127u)];
                }
            }
            constexpr uint GL = (FMT == 14u) ? 1672u : ((FMT == 15u) ? 648u : 136u);
            constexpr uint GH = (FMT == 14u) ? 2696u : ((FMT == 15u) ? 1160u : 392u);
            uint sb_idx = blk * 8u + ib, a_rel = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float s_lo = 0.0f, s_hi = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    uchar4 g1 = as_type<uchar4>(tab[GL + g_idx[l]]), g2 = as_type<uchar4>(tab[GH + g_idx[l]]);
                    uint signs = g_sgn[l];
                    char4 a1 = as_type<char4>(act[ao[k] + a_rel + l * 2u]);
                    char4 a2 = as_type<char4>(act[ao[k] + a_rel + l * 2u + 1u]);
                    float p = 0.0f;
                    p += (((signs &   1u) != 0u) ? -float(g1.x) : float(g1.x)) * float(a1.x);
                    p += (((signs &   2u) != 0u) ? -float(g1.y) : float(g1.y)) * float(a1.y);
                    p += (((signs &   4u) != 0u) ? -float(g1.z) : float(g1.z)) * float(a1.z);
                    p += (((signs &   8u) != 0u) ? -float(g1.w) : float(g1.w)) * float(a1.w);
                    p += (((signs &  16u) != 0u) ? -float(g2.x) : float(g2.x)) * float(a2.x);
                    p += (((signs &  32u) != 0u) ? -float(g2.y) : float(g2.y)) * float(a2.y);
                    p += (((signs &  64u) != 0u) ? -float(g2.z) : float(g2.z)) * float(a2.z);
                    p += (((signs & 128u) != 0u) ? -float(g2.w) : float(g2.w)) * float(a2.w);
                    if (l < 2u) s_lo += p; else s_hi += p;
                }
                acc_m[k] += asc[so[k] + sb_idx] * (db0 * s_lo + db1 * s_hi);
            }
        }
    }
#elif SPEC_0 == 17u || SPEC_0 == 18u
    // FMT == 17u: IQ1_S (32B codes + 18B params), 18u: IQ1_M (32B codes + 24B params); grid in tab[4488..8584]
    constexpr uint PB = (FMT == 17u) ? 18u : 24u;
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 32u, pbase = total_row * pc.n_blocks * PB;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint cb = cbase + blk * 32u, pb = pbase + blk * PB;
            uint qs_w = codes[(cb + 4u * ib) >> 2u];
            float dl1, dl2;
            uint g_idx[4];
            float delta[4];
            if (FMT == 17u) {
                float d = h16_p(params, pb);
                uint qh_ib = p8(params, pb + 2u + 2u * ib) | (p8(params, pb + 3u + 2u * ib) << 8u);
                dl1 = dl2 = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
                float dv = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
                for (uint l = 0u; l < 4u; ++l) {
                    g_idx[l] = ((qs_w >> (8u * l)) & 0xFFu) | (((qh_ib >> (3u * l)) & 7u) << 8u);
                    delta[l] = dv;
                }
            } else {
                uint sc0 = p8(params, pb + 16u) | (p8(params, pb + 17u) << 8u);
                uint sc1 = p8(params, pb + 18u) | (p8(params, pb + 19u) << 8u);
                uint sc2 = p8(params, pb + 20u) | (p8(params, pb + 21u) << 8u);
                uint sc3 = p8(params, pb + 22u) | (p8(params, pb + 23u) << 8u);
                uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
                float d = float(as_type<half2>(d_bits).x);
                uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
                uint sh = 6u * (ib & 1u);
                dl1 = d * float(2u * ((sw >> sh) & 7u) + 1u);
                dl2 = d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u);
                uint qh0 = p8(params, pb + 2u * ib), qh1 = p8(params, pb + 2u * ib + 1u);
                g_idx[0] = (qs_w & 0xFFu)         | ((qh0 << 8u) & 0x700u);
                g_idx[1] = ((qs_w >> 8u) & 0xFFu) | ((qh0 << 4u) & 0x700u);
                g_idx[2] = ((qs_w >> 16u)& 0xFFu) | ((qh1 << 8u) & 0x700u);
                g_idx[3] = ((qs_w >> 24u)& 0xFFu) | ((qh1 << 4u) & 0x700u);
                delta[0] = ((qh0 & 0x08u) != 0u) ? -0.125f : 0.125f;
                delta[1] = ((qh0 & 0x80u) != 0u) ? -0.125f : 0.125f;
                delta[2] = ((qh1 & 0x08u) != 0u) ? -0.125f : 0.125f;
                delta[3] = ((qh1 & 0x80u) != 0u) ? -0.125f : 0.125f;
            }
            uint sb_idx = blk * 8u + ib, a_rel = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float s_lo = 0.0f, s_hi = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    char4 g1 = as_type<char4>(tab[4488u + g_idx[l]]), g2 = as_type<char4>(tab[6536u + g_idx[l]]);
                    char4 a1 = as_type<char4>(act[ao[k] + a_rel + l * 2u]);
                    char4 a2 = as_type<char4>(act[ao[k] + a_rel + l * 2u + 1u]);
                    float dv = delta[l];
                    float p = (float(g1.x) + dv) * float(a1.x) + (float(g1.y) + dv) * float(a1.y)
                            + (float(g1.z) + dv) * float(a1.z) + (float(g1.w) + dv) * float(a1.w)
                            + (float(g2.x) + dv) * float(a2.x) + (float(g2.y) + dv) * float(a2.y)
                            + (float(g2.z) + dv) * float(a2.z) + (float(g2.w) + dv) * float(a2.w);
                    if (l < 2u) s_lo += p; else s_hi += p;
                }
                acc_m[k] += asc[so[k] + sb_idx] * (dl1 * s_lo + dl2 * s_hi);
            }
        }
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

    for (uint k = 0u; k < cnt; ++k) {
        float v = simd_sum(acc_m[k]);
        if (lane == 0u) {
            if (rw_lo != 0u) v *= rwb[sl[k]];
            outv[sl[k] * pc.n_rows + row] = v;
        }
    }
}
