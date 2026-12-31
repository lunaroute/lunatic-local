// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon Metal NVFP4 expert-indexed & dense GEMV (`gemv_nvfp4_id`).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
#ifndef SPEC_2
#define SPEC_2 0u
#endif
#ifndef SPEC_3
#define SPEC_3 0u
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

constexpr constant uint M = SPEC_0;
// SPEC_1 (legacy use_swar) is accepted for pipeline compatibility and ignored.
constexpr constant uint TWO_ROWS = SPEC_2;
static_assert(SPEC_3 == 0u || (M == 1u && TWO_ROWS == 0u && (SPEC_3 == 1u || SPEC_3 == 3u)),
              "EXTRA_ROWS requires dense M=1 with two or four tokens");
constexpr constant uint EXP_C_BYTES = SPEC_5;
constexpr constant uint EXP_P_BYTES = SPEC_6;
constexpr constant uint PINNED_PARAMS = SPEC_7;

struct Pc {
    uint n_rows;
    uint n_blocks64;
    uint act_stride_u32;
    uint sa_stride;
    uint apply_rw;
};

// Doubled E2M1 magnitudes (llama.cpp kvalues_mxfp4); the UE4M3 decode folds the *0.5.
constant half E2M1_H[16] = {
    0.0h,  1.0h,  2.0h,  3.0h,  4.0h,  6.0h,  8.0h,  12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h
};

// UE4M3 (e4m3fn) decode, bit-identical to llama.cpp ggml_ue4m3_to_fp32.
// 0x00/0x7F -> 0.0 (matches the reference); 0xFF decodes via the normal formula (240.0).
constant half UE4M3_H[256] = {
    0.0h, 0.0009765625h, 0.001953125h, 0.0029296875h, 0.00390625h, 0.0048828125h, 0.005859375h, 0.0068359375h,
    0.0078125h, 0.0087890625h, 0.009765625h, 0.0107421875h, 0.01171875h, 0.0126953125h, 0.013671875h, 0.0146484375h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 0.0h,
    0.0h, 0.0009765625h, 0.001953125h, 0.0029296875h, 0.00390625h, 0.0048828125h, 0.005859375h, 0.0068359375h,
    0.0078125h, 0.0087890625h, 0.009765625h, 0.0107421875h, 0.01171875h, 0.0126953125h, 0.013671875h, 0.0146484375h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
};

inline float4 unpack_i8x4(int packed) {
    char4 c = as_type<char4>(packed);
    return float4(float(c.x), float(c.y), float(c.z), float(c.w));
}

inline float4 e2m1_expand4(uint nibs) {
    return float4(
        float(E2M1_H[nibs & 15u]),
        float(E2M1_H[(nibs >> 8u) & 15u]),
        float(E2M1_H[(nibs >> 16u) & 15u]),
        float(E2M1_H[(nibs >> 24u) & 15u])
    );
}

inline float dp16_nvfp4(uint2 v, int4 av) {
    float4 w0 = e2m1_expand4(v.x);
    float4 w1 = e2m1_expand4(v.y);
    float4 w2 = e2m1_expand4(v.x >> 4u);
    float4 w3 = e2m1_expand4(v.y >> 4u);
    float4 s = w0 * unpack_i8x4(av.x);
    s = fma(w1, unpack_i8x4(av.y), s);
    s = fma(w2, unpack_i8x4(av.z), s);
    s = fma(w3, unpack_i8x4(av.w), s);
    return (s.x + s.y) + (s.z + s.w);
}

// M>1 threadgroup activation cache. Exact fit for this model (e = 2304: gate_up
// n_blocks64 = 36 -> n_a4 = 144 int4, n_sa = 72 floats; down_proj is smaller).
// Larger K falls back to global reads (see use_sh).
constexpr constant uint SH_ACT_SZ = (M > 1u) ? 144u : 1u;
constexpr constant uint SH_SA_SZ  = (M > 1u) ? 72u  : 1u;

kernel void main0(
    device const uint2* codes2 [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const int4* act4 [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device const float* ws [[buffer(5)]],
    device const float* rw [[buffer(6)]],
    device float* outv [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup int4  sh_act[M][SH_ACT_SZ];
    threadgroup float sh_sa[M][SH_SA_SZ];

    if (M == 1u) {
        uint lb = lane >> 2u;
        uint sub = lane & 3u;
        ushort leader = ushort(lane & ~3u);

        if (TWO_ROWS != 0u) {
            uint row0 = (tgid.x * 8u + warp) * 2u;
            if (row0 >= pc.n_rows) { return; }
            uint row1 = row0 + 1u;
            bool has1 = row1 < pc.n_rows;
            uint slot = tgid.y;
            uint eid = ids[slot];
            uint logical_eid = eid;
            if (EXP_C_BYTES != 0u) {
                if (eid == 0xFFFFFFFFu) { return; }
                uint slot_id  = (PINNED_PARAMS != 0u) ? (eid & 0xFFFFu) : eid;
                uint param_id = (PINNED_PARAMS != 0u) ? (eid >> 16u)    : eid;
                logical_eid = param_id;
                codes2 = reinterpret_cast<device const uint2*>(
                    reinterpret_cast<device const uchar*>(codes2) + ulong(slot_id) * ulong(EXP_C_BYTES)
                );
                params = reinterpret_cast<device const uint*>(
                    reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
                );
                eid = 0u;
            }
            uint tr0 = eid * pc.n_rows + row0;
            uint tr1 = has1 ? (tr0 + 1u) : tr0;
            uint cb0 = tr0 * pc.n_blocks64 * 4u;
            uint cb1 = tr1 * pc.n_blocks64 * 4u;
            uint pb0 = tr0 * pc.n_blocks64;
            uint pb1 = tr1 * pc.n_blocks64;
            uint act_slot = ((pc.apply_rw >> 8u) != 0u) ? ((pc.apply_rw >> 8u) - 1u) : slot;
            uint a4_off = (act_slot * pc.act_stride_u32) >> 2u;
            uint sa_off = act_slot * pc.sa_stride;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
                uint blk = base + lb;
                uint p0_own = (sub == 0u && blk < pc.n_blocks64) ? params[pb0 + blk] : 0u;
                uint p1_own = (sub == 0u && blk < pc.n_blocks64) ? params[pb1 + blk] : 0u;
                uint pw0 = simd_shuffle(p0_own, leader);
                uint pw1 = simd_shuffle(p1_own, leader);
                if (blk < pc.n_blocks64) {
                    uint2 v0 = codes2[cb0 + blk * 4u + sub];
                    uint2 v1 = codes2[cb1 + blk * 4u + sub];
                    int4 av = act4[a4_off + blk * 4u + sub];
                    uint q8_blk = blk * 2u + (sub >> 1u);
                    float sa = asc[sa_off + q8_blk];
                    float ds0 = float(UE4M3_H[(pw0 >> (sub * 8u)) & 0xFFu]);
                    float ds1 = float(UE4M3_H[(pw1 >> (sub * 8u)) & 0xFFu]);
                    acc0 = fma(dp16_nvfp4(v0, av), sa * ds0, acc0);
                    acc1 = fma(dp16_nvfp4(v1, av), sa * ds1, acc1);
                }
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                // Match the single-row / M>1 rounding order: (acc * ws) * rw, not acc * (ws * rw).
                float y0 = acc0 * ws[logical_eid];
                float y1 = acc1 * ws[logical_eid];
                if ((pc.apply_rw & 0xFFu) != 0u) {
                    float rwv = rw[slot];
                    y0 *= rwv;
                    y1 *= rwv;
                }
                outv[slot * pc.n_rows + row0] = y0;
                if (has1) { outv[slot * pc.n_rows + row1] = y1; }
            }
            return;
        }

        uint row = tgid.x * 8u + warp;
        if (row >= pc.n_rows) { return; }
        uint slot = tgid.y;
        uint eid = ids[slot];
        uint logical_eid = eid;
        if (EXP_C_BYTES != 0u) {
            if (eid == 0xFFFFFFFFu) { return; }
            uint slot_id  = (PINNED_PARAMS != 0u) ? (eid & 0xFFFFu) : eid;
            uint param_id = (PINNED_PARAMS != 0u) ? (eid >> 16u)    : eid;
            logical_eid = param_id;
            codes2 = reinterpret_cast<device const uint2*>(
                reinterpret_cast<device const uchar*>(codes2) + ulong(slot_id) * ulong(EXP_C_BYTES)
            );
            params = reinterpret_cast<device const uint*>(
                reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
            );
            eid = 0u;
        }
        uint total_row = eid * pc.n_rows + row;
        uint cbase = total_row * pc.n_blocks64 * 4u;
        uint pbase = total_row * pc.n_blocks64;
        uint act_slot = ((pc.apply_rw >> 8u) != 0u) ? ((pc.apply_rw >> 8u) - 1u) : slot;
        uint a4_off = (act_slot * pc.act_stride_u32) >> 2u;
        uint sa_off = act_slot * pc.sa_stride;

        float acc = 0.0f;
#if SPEC_3 != 0
        // Dense EXTRA_ROWS shares each weight across two or four packed activations.
        float extra[SPEC_3] = {};
#endif
        for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
            uint blk = base + lb;
            uint p_own = (sub == 0u && blk < pc.n_blocks64) ? params[pbase + blk] : 0u;
            uint p_word = simd_shuffle(p_own, leader);
            if (blk < pc.n_blocks64) {
                uint2 v = codes2[cbase + blk * 4u + sub];
                float ds = float(UE4M3_H[(p_word >> (sub * 8u)) & 0xFFu]);
                uint q8_blk = blk * 2u + (sub >> 1u);
                int4 av = act4[a4_off + blk * 4u + sub];
                acc = fma(dp16_nvfp4(v, av), asc[sa_off + q8_blk] * ds, acc);
#if SPEC_3 != 0
                #pragma unroll
                for (uint j = 0u; j < SPEC_3; ++j) {
                    uint off = (j + 1u) * pc.n_blocks64;
                    int4 x = act4[(off + blk) * 4u + sub];
                    extra[j] = fma(dp16_nvfp4(v, x), asc[off * 2u + q8_blk] * ds, extra[j]);
                }
#endif
            }
        }
#if SPEC_3 != 0
        // As in gemv_nvfp4_id.comp, only the base row uses the routing weight.
        #pragma unroll
        for (uint j = 0u; j < SPEC_3; ++j) {
            float sum = simd_sum(extra[j]);
            if (lane == 0u) { outv[(j + 1u) * pc.n_rows + row] = sum * ws[logical_eid]; }
        }
#endif
        acc = simd_sum(acc);
        if (lane == 0u) {
            float y = acc * ws[logical_eid];
            if ((pc.apply_rw & 0xFFu) != 0u) { y *= rw[slot]; }
            outv[slot * pc.n_rows + row] = y;
        }
        return;
    }

    // M > 1: Threadgroup-SRAM-pinned deduplicated expert GEMV (M = 2..8)
    if (tgid.y >= ids[0]) { return; }

    if (TWO_ROWS != 0u) {
        uint ubase2 = 1u + tgid.y * (2u + M);
        uint eid2 = ids[ubase2];
        uint logical_eid2 = eid2;
        if (EXP_C_BYTES != 0u) {
            if (eid2 == 0xFFFFFFFFu) { return; }
            uint slot_id  = (PINNED_PARAMS != 0u) ? (eid2 & 0xFFFFu) : eid2;
            uint param_id = (PINNED_PARAMS != 0u) ? (eid2 >> 16u)    : eid2;
            logical_eid2 = param_id;
            codes2 = reinterpret_cast<device const uint2*>(
                reinterpret_cast<device const uchar*>(codes2) + ulong(slot_id) * ulong(EXP_C_BYTES)
            );
            params = reinterpret_cast<device const uint*>(
                reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
            );
            eid2 = 0u;
        }
        uint cnt2 = ids[ubase2 + 1u];
        uint slots2[8];
        uint act_idx2[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            slots2[s] = (s < M && s < cnt2) ? ids[ubase2 + 2u + s] : 0u;
            act_idx2[s] = (pc.apply_rw == 0u) ? (slots2[s] >> 3u) : slots2[s];
        }
        uint n_a4_2 = pc.n_blocks64 * 4u;
        uint n_sa_2 = pc.n_blocks64 * 2u;
        uint stride4_2 = pc.act_stride_u32 >> 2u;
        bool use_sh2 = (n_a4_2 <= SH_ACT_SZ) && (n_sa_2 <= SH_SA_SZ);
        if (use_sh2) {
            for (uint s = 0u; s < cnt2 && s < M; ++s) {
                uint as_idx = act_idx2[s];
                if (t < n_a4_2) { sh_act[s][t] = act4[as_idx * stride4_2 + t]; }
                if (t < n_sa_2) { sh_sa[s][t] = asc[as_idx * pc.sa_stride + t]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row0 = (tgid.x * 8u + warp) * 2u;
        if (row0 >= pc.n_rows) { return; }
        uint row1 = row0 + 1u;
        bool has1 = row1 < pc.n_rows;
        uint total_row0 = eid2 * pc.n_rows + row0;
        uint total_row1 = has1 ? (total_row0 + 1u) : total_row0;
        uint cbase0 = total_row0 * pc.n_blocks64 * 4u;
        uint cbase1 = total_row1 * pc.n_blocks64 * 4u;
        uint pbase0 = total_row0 * pc.n_blocks64;
        uint pbase1 = total_row1 * pc.n_blocks64;

        float acc0[M];
        float acc1[M];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        uint sub2 = lane & 3u;
        uint lb2  = lane >> 2u;
        for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
            uint blk = base + lb2;
            if (blk < pc.n_blocks64) {
                uint2 v20 = codes2[cbase0 + blk * 4u + sub2];
                uint2 v21 = codes2[cbase1 + blk * 4u + sub2];
                float ds0 = float(UE4M3_H[(params[pbase0 + blk] >> (sub2 * 8u)) & 0xFFu]);
                float ds1 = float(UE4M3_H[(params[pbase1 + blk] >> (sub2 * 8u)) & 0xFFu]);
                float4 w00 = e2m1_expand4(v20.x);
                float4 w01 = e2m1_expand4(v20.y);
                float4 w02 = e2m1_expand4(v20.x >> 4u);
                float4 w03 = e2m1_expand4(v20.y >> 4u);
                float4 w10 = e2m1_expand4(v21.x);
                float4 w11 = e2m1_expand4(v21.y);
                float4 w12 = e2m1_expand4(v21.x >> 4u);
                float4 w13 = e2m1_expand4(v21.y >> 4u);
                uint a4_idx = blk * 4u + sub2;
                uint sa_idx = blk * 2u + (sub2 >> 1u);

                #pragma unroll
                for (uint m = 0u; m < M; ++m) {
                    if (m < cnt2) {
                        int4 av = use_sh2 ? sh_act[m][a4_idx] : act4[act_idx2[m] * stride4_2 + a4_idx];
                        float sa = use_sh2 ? sh_sa[m][sa_idx] : asc[act_idx2[m] * pc.sa_stride + sa_idx];
                        float4 a0 = unpack_i8x4(av.x);
                        float4 a1 = unpack_i8x4(av.y);
                        float4 a2 = unpack_i8x4(av.z);
                        float4 a3 = unpack_i8x4(av.w);
                        float4 s0 = w00 * a0;
                        s0 = fma(w01, a1, s0);
                        s0 = fma(w02, a2, s0);
                        s0 = fma(w03, a3, s0);
                        float dp0 = (s0.x + s0.y) + (s0.z + s0.w);
                        acc0[m] = fma(dp0, sa * ds0, acc0[m]);
                        float4 s1 = w10 * a0;
                        s1 = fma(w11, a1, s1);
                        s1 = fma(w12, a2, s1);
                        s1 = fma(w13, a3, s1);
                        float dp1 = (s1.x + s1.y) + (s1.z + s1.w);
                        acc1[m] = fma(dp1, sa * ds1, acc1[m]);
                    }
                }
            }
        }

        float wscale2 = ws[logical_eid2];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            if (m < cnt2) {
                float sum0 = simd_sum(acc0[m]);
                float sum1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    uint sl = slots2[m];
                    float y0 = sum0 * wscale2;
                    float y1 = sum1 * wscale2;
                    if (pc.apply_rw != 0u) { float rwv = rw[sl]; y0 *= rwv; y1 *= rwv; }
                    outv[sl * pc.n_rows + row0] = y0;
                    if (has1) { outv[sl * pc.n_rows + row1] = y1; }
                }
            }
        }
        return;
    }

    uint ubase = 1u + tgid.y * (2u + M);
    uint eid = ids[ubase];
    uint logical_eid = eid;
    if (EXP_C_BYTES != 0u) {
        if (eid == 0xFFFFFFFFu) { return; }
        uint slot_id  = (PINNED_PARAMS != 0u) ? (eid & 0xFFFFu) : eid;
        uint param_id = (PINNED_PARAMS != 0u) ? (eid >> 16u)    : eid;
        logical_eid = param_id;
        codes2 = reinterpret_cast<device const uint2*>(
            reinterpret_cast<device const uchar*>(codes2) + ulong(slot_id) * ulong(EXP_C_BYTES)
        );
        params = reinterpret_cast<device const uint*>(
            reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
        );
        eid = 0u;
    }
    uint cnt = ids[ubase + 1u];
    uint slots[8];
    uint act_idx[8];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        slots[s] = (s < M && s < cnt) ? ids[ubase + 2u + s] : 0u;
        act_idx[s] = (pc.apply_rw == 0u) ? (slots[s] >> 3u) : slots[s];
    }

    uint n_a4 = pc.n_blocks64 * 4u;
    uint n_sa = pc.n_blocks64 * 2u;
    uint stride4 = pc.act_stride_u32 >> 2u;
    // Fall back to global reads when the activation block exceeds the threadgroup cache
    // (K > 3072); the cache is sized for the gate_up shape.
    bool use_sh = (n_a4 <= SH_ACT_SZ) && (n_sa <= SH_SA_SZ);
    if (use_sh) {
        for (uint s = 0u; s < cnt && s < M; ++s) {
            uint as_idx = act_idx[s];
            if (t < n_a4) { sh_act[s][t] = act4[as_idx * stride4 + t]; }
            if (t < n_sa) { sh_sa[s][t] = asc[as_idx * pc.sa_stride + t]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid.x * 8u + warp;
    if (row >= pc.n_rows) { return; }

    uint sub = lane & 3u;
    uint lb  = lane >> 2u;
    uint total_row = eid * pc.n_rows + row;
    uint cbase4 = total_row * pc.n_blocks64 * 4u;
    uint pbase  = total_row * pc.n_blocks64;

    float acc[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; }

    for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks64) {
            uint2 v2 = codes2[cbase4 + blk * 4u + sub];
            float ds = float(UE4M3_H[(params[pbase + blk] >> (sub * 8u)) & 0xFFu]);
            float4 w0 = e2m1_expand4(v2.x);
            float4 w1 = e2m1_expand4(v2.y);
            float4 w2 = e2m1_expand4(v2.x >> 4u);
            float4 w3 = e2m1_expand4(v2.y >> 4u);
            uint a4_idx = blk * 4u + sub;
            uint sa_idx = blk * 2u + (sub >> 1u);

            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                if (m < cnt) {
                    int4 av = use_sh ? sh_act[m][a4_idx] : act4[act_idx[m] * stride4 + a4_idx];
                    float sa = use_sh ? sh_sa[m][sa_idx] : asc[act_idx[m] * pc.sa_stride + sa_idx];
                    float4 s = w0 * unpack_i8x4(av.x);
                    s = fma(w1, unpack_i8x4(av.y), s);
                    s = fma(w2, unpack_i8x4(av.z), s);
                    s = fma(w3, unpack_i8x4(av.w), s);
                    float dp = (s.x + s.y) + (s.z + s.w);
                    acc[m] = fma(dp, sa * ds, acc[m]);
                }
            }
        }
    }

    float wscale = ws[logical_eid];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        if (m < cnt) {
            float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                uint sl = slots[m];
                float y = sum * wscale;
                if (pc.apply_rw != 0u) { y *= rw[sl]; }
                outv[sl * pc.n_rows + row] = y;
            }
        }
    }
}
