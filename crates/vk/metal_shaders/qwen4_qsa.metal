// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for Qwen4 Sparse Attention prep, indexer scoring & 3-pass radix top-512 (`qwen4_qsa.metal`)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif
#ifndef SPEC_2
#define SPEC_2 0u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;
constexpr constant uint KV_FMT  = SPEC_2;

constexpr constant uint QSA_OP_PREP        = 0u;
constexpr constant uint QSA_OP_IDX_PREP    = 1u;
constexpr constant uint QSA_OP_IDX_SCORE   = 2u;
constexpr constant uint QSA_OP_IDX_TOPK    = 3u;
constexpr constant uint QSA_OP_ATTN_GATE_Q     = 4u;
constexpr constant uint QSA_OP_ATTN_GATE_WHT_Q = 5u;
constexpr constant uint IDX_RAW_RING       = 4096u;
constexpr constant uint IDX_RAW_MASK       = 4095u;
constexpr constant uint Q4_RMODE_MULTISLOT = 0x04000000u;
constexpr constant uint Q4_MS_POS_OFF      = 16u;
constexpr constant uint Q4_MS_SLOT_OFF     = 24u;

struct Pc {
    uint  op;
    uint  layer;
    uint  ctx;
    uint  n_head;
    uint  n_kv;
    uint  hd;
    uint  n_rot;
    uint  top_blk;
    float f0;
    float f1;
};

inline void store_kv_q8_b6(
    device uint* b6u,
    threadgroup float* sm,
    uint head_base,
    float val,
    uint t,
    uint warp,
    uint lane
) {
    float amax = simd_max(fabs(val));
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q  = clamp(int(rint(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q)  & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b6u[head_base + 4u + warp * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) sm[warp] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
        b6u[head_base + t] = as_type<uint>(half2(half(sm[t * 2u]), half(sm[t * 2u + 1u])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// NVFP4 KV quantize/dequantize adapted from Splash 1.9.2 runtime/metal/kernels/common/kv_nvfp4.h (commit 9b9c018, Apache-2.0).
constant float NVFP4_MIDPOINTS[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
constexpr constant uint NVFP4_NAN_SCALE = 0x7Fu;

inline float nvfp4_scale(float amax) {
    const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
    const uint exponent = max(as_type<uint>(y) >> 23u, 127u - 6u) - 3u;
    const float quantum = as_type<float>(exponent << 23u);
    const float inverse = as_type<float>((254u - exponent) << 23u);
    return rint(y * inverse) * quantum;
}

inline uint nvfp4_scale_byte(float scale) {
    return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7u;
}

inline uint nvfp4_code(float value, float scale) {
    const float magnitude = as_type<float>(as_type<uint>(value) & 0x7FFFFFFFu);
    uint code = 0u;
    #pragma unroll
    for (uint m = 0u; m < 7u; ++m) {
        code += uint((m & 1u) != 0u ? (magnitude >= NVFP4_MIDPOINTS[m] * scale)
                                    : (magnitude >  NVFP4_MIDPOINTS[m] * scale));
    }
    return (code != 0u && (as_type<uint>(value) & 0x80000000u) != 0u) ? (code | 8u) : code;
}

inline void store_kv_nvfp4_b6(
    device uint* b6u,
    threadgroup float* sm,
    uint head_base,
    float val,
    uint t,
    uint warp,
    uint lane
) {
    const uint bits = as_type<uint>(val);
    uint nonfinite = uint((bits & 0x7F800000u) == 0x7F800000u);
    float amax = (nonfinite != 0u) ? 0.0f : as_type<float>(bits & 0x7FFFFFFFu);
    #pragma unroll
    for (ushort mask = 8u; mask > 0u; mask >>= 1u) {
        amax = max(amax, simd_shuffle_xor(amax, mask));
        nonfinite |= simd_shuffle_xor(nonfinite, mask);
    }
    const float scale = nvfp4_scale(amax);
    const uint sc_byte = (nonfinite != 0u) ? NVFP4_NAN_SCALE : nvfp4_scale_byte(scale);
    const uint code = nvfp4_code(val, scale);
    const uint b0 = code | (simd_shuffle_xor(code, 1u) << 4u);
    const uint p16 = b0 | (simd_shuffle_xor(b0, 2u) << 8u);
    const uint p32 = p16 | (simd_shuffle_xor(p16, 4u) << 16u);
    if ((lane & 7u) == 0u) {
        b6u[head_base + 4u + (t >> 3u)] = p32;
    }
    if ((lane & 15u) == 0u) {
        reinterpret_cast<threadgroup uchar*>(sm)[warp * 2u + (lane >> 4u)] = uchar(sc_byte);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
        b6u[head_base + t] = reinterpret_cast<threadgroup uint*>(sm)[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float load_kv_b2(device const uint* b2u, uint head_base, uint t, uint warp, uint hd) {
    if (t >= hd) return 0.0f;
    if (KV_FMT == 0u) {
        half2 p = as_type<half2>(b2u[head_base + (t >> 1u)]);
        return float(((t & 1u) != 0u) ? p.y : p.x);
    }
    if (KV_FMT == 2u) {
        const uint nb = t >> 4u;
        const uint sb = (b2u[head_base + (nb >> 2u)] >> ((nb & 3u) * 8u)) & 0xFFu;
        const float scaled = float(as_type<half>(ushort((sb & 0x7Fu) << 7u))) * 0x1p22f;
        const uint nan_f = (sb == NVFP4_NAN_SCALE) ? 0x7FC00000u : 0u;
        const uint w = b2u[head_base + 4u + (t >> 3u)];
        const uint nib = (w >> ((t & 7u) * 4u)) & 0xFu;
        const float mag = float(as_type<half>(ushort((nib & 7u) << 9u))) * scaled;
        return as_type<float>(as_type<uint>(mag) | ((nib & 8u) << 28u) | nan_f);
    }
    half2 ds = as_type<half2>(b2u[head_base + (warp >> 1u)]);
    float d = float(((warp & 1u) != 0u) ? ds.y : ds.x);
    char4 q4 = as_type<char4>(b2u[head_base + 4u + (t >> 2u)]);
    int q = ((t & 3u) == 0u) ? int(q4.x) : (((t & 3u) == 1u) ? int(q4.y) : (((t & 3u) == 2u) ? int(q4.z) : int(q4.w)));
    return float(q) * d;
}

inline float apply_partial_imrope(
    threadgroup float* sm_rope,
    float v,
    uint t,
    uint pt,
    uint py,
    uint px,
    uint n_rot,
    float base
) {
    if (t < n_rot) sm_rope[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = v;
    if (t < n_rot) {
        uint half_r = n_rot >> 1u;
        uint pair = (t < half_r) ? t : (t - half_r);
        uint r = pair % 3u;
        uint p = (r == 1u && pair < 33u) ? py : ((r == 2u && pair < 30u) ? px : pt);
        float freq = pow(base, -2.0f * float(pair) / float(n_rot));
        float ang  = float(p) * freq;
        float c;
        float s = sincos(ang, c);
        float x0 = sm_rope[pair];
        float x1 = sm_rope[pair + half_r];
        out_v = (t < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out_v;
}

inline uint3 read_mrope_b7(device const uint* b7u, uint tok_m, uint kv_pos) {
    bool is_tree = (b7u[6] & 0x08000000u) != 0u;
    uint eff_off = is_tree
        ? ((BATCH_M <= 8u)
            ? ((b7u[9] >> (tok_m * 4u)) & 7u)
            : (((tok_m < 8u ? b7u[9] : b7u[14]) >> ((tok_m & 7u) * 4u)) & 15u))
        : tok_m;
    if ((b7u[3] & 0x80000000u) != 0u) {
        uint mode = b7u[4];
        if (mode == 1u) {
            uint rp = b7u[5] + eff_off;
            return uint3(rp, rp, rp);
        } else if (mode == 2u) {
            uint base = 8u + tok_m * 3u;
            return uint3(b7u[base], b7u[base + 1u], b7u[base + 2u]);
        }
    }
    if (is_tree) {
        uint rp = b7u[0] + eff_off;
        return uint3(rp, rp, rp);
    }
    return uint3(kv_pos, kv_pos, kv_pos);
}

inline void warp_quant_store_b6_b7(float val, uint lane, uint q8_blk_idx, uint sa_idx, device uint* b6u, device float* b7f) {
    float amax = simd_max(fabs(val));
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q  = clamp(int(rint(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q)  & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b6u[q8_blk_idx * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) b7f[sa_idx] = d;
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device float* b6f [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    constant Pc&  pc  [[buffer(30)]],
    uint3         wg_id   [[threadgroup_position_in_grid]],
    uint3         num_wgs [[threadgroups_per_grid]],
    uint          t       [[thread_index_in_threadgroup]],
    uint          lane  [[thread_index_in_simdgroup]],
    uint          warp  [[simdgroup_index_in_threadgroup]]
) {
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device uint* b6u = reinterpret_cast<device uint*>(b6f);
    device uint* b7u = reinterpret_cast<device uint*>(b7f);

    threadgroup float sm[8];
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    threadgroup float sm3[8];
    threadgroup float sm_rope[64];
    threadgroup atomic_uint sm_hist[256];
    threadgroup uint sm_piv_hi;
    threadgroup uint sm_rem_hi;
    threadgroup uint sm_piv_u16;
    threadgroup atomic_uint sm_wr;

    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    if (op == QSA_OP_PREP) {
        uint wg = wg_id.x, tok_m = wg_id.y;
        uint rmode = b7u[6];
        bool ms = (rmode & Q4_RMODE_MULTISLOT) != 0u;
        uint m_lim = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
        if (ms && tok_m >= m_lim) return;
        uint pos = ms ? b7u[Q4_MS_POS_OFF + tok_m] : (b7u[0] + tok_m);
        uint kv_layer = ms ? (b7u[Q4_MS_SLOT_OFF + tok_m] * b7u[13] + pc.layer * pc.ctx) : (pc.layer * pc.ctx);
        uint hd = pc.hd;
        if (wg < pc.n_head) {
            uint h = wg;
            uint in_base  = (tok_m * pc.n_head + h) * (2u * hd);
            uint out_base = (tok_m * pc.n_head + h) * hd;
            float qv = (t < hd) ? b0f[in_base + t] : 0.0f;
            if (t < hd) b5f[out_base + t] = b0f[in_base + hd + t];
            float ss = simd_sum(qv * qv);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / float(hd) + pc.f0);
            if (t < hd) qv = qv * sc * b3f[t];
            uint3 rp = read_mrope_b7(b7u, tok_m, pos);
            qv = apply_partial_imrope(sm_rope, qv, t, rp.x, rp.y, rp.z, pc.n_rot, pc.f1);
            if (t < hd) b4f[out_base + t] = qv;
        } else {
            uint h = wg - pc.n_head;
            uint in_base = (tok_m * pc.n_kv + h) * hd;
            float kv = (t < hd) ? b1f[in_base + t] : 0.0f;
            float vv = (t < hd) ? b2f[in_base + t] : 0.0f;
            float ss = simd_sum(kv * kv);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / float(hd) + pc.f0);
            if (t < hd) kv = kv * sc * b3f[hd + t];
            uint3 rp = read_mrope_b7(b7u, tok_m, pos);
            kv = apply_partial_imrope(sm_rope, kv, t, rp.x, rp.y, rp.z, pc.n_rot, pc.f1);
            if (KV_FMT == 0u) {
                float kv_hi = simd_shuffle_xor(kv, 1u);
                float vv_hi = simd_shuffle_xor(vv, 1u);
                if (t < hd && (t & 1u) == 0u) {
                    uint hd2 = hd >> 1u;
                    uint slot_stride = 2u * pc.n_kv * hd2;
                    uint base = (kv_layer + pos) * slot_stride;
                    b6u[base + h * hd2 + (t >> 1u)]              = as_type<uint>(half2(half(kv), half(kv_hi)));
                    b6u[base + (pc.n_kv + h) * hd2 + (t >> 1u)] = as_type<uint>(half2(half(vv), half(vv_hi)));
                }
            } else if (KV_FMT == 2u) {
                uint head_u32 = 36u;
                uint slot_stride = 2u * pc.n_kv * head_u32;
                uint base = (kv_layer + pos) * slot_stride;
                store_kv_nvfp4_b6(b6u, sm, base + h * head_u32, kv, t, warp, lane);
                store_kv_nvfp4_b6(b6u, sm, base + (pc.n_kv + h) * head_u32, vv, t, warp, lane);
            } else {
                uint head_u32 = 68u;
                uint slot_stride = 2u * pc.n_kv * head_u32;
                uint base = (kv_layer + pos) * slot_stride;
                store_kv_q8_b6(b6u, sm, base + h * head_u32, kv, t, warp, lane);
                store_kv_q8_b6(b6u, sm, base + (pc.n_kv + h) * head_u32, vv, t, warp, lane);
            }
        }
        return;
    }

    if (op == QSA_OP_IDX_PREP) {
        uint wg = wg_id.x;
        uint hd = pc.hd;
        uint hd2 = hd >> 1u;
        uint pos0 = b7u[0];
        uint rmode = b7u[6];
        bool ms = (rmode & Q4_RMODE_MULTISLOT) != 0u;
        uint m_lim = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
        uint rows = ms ? m_lim : BATCH_M;
        if (wg < pc.n_head) {
            uint h = wg;
            uint m0 = (num_wgs.y > 1u) ? wg_id.y : 0u;
            uint m1 = (num_wgs.y > 1u) ? min(m0 + 1u, rows) : rows;
            for (uint m = m0; m < m1; ++m) {
                uint pos = ms ? b7u[Q4_MS_POS_OFF + m] : (pos0 + m);
                uint off = (m * pc.n_head + h) * hd;
                float qv = (t < hd) ? b0f[off + t] : 0.0f;
                float ss = simd_sum(qv * qv);
                if (lane == 0u) sm[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3])) / float(hd) + pc.f0);
                if (t < hd) qv = qv * sc * b2f[t];
                uint3 rp = read_mrope_b7(b7u, m, pos);
                qv = apply_partial_imrope(sm_rope, qv, t, rp.x, rp.y, rp.z, pc.n_rot, pc.f1);
                if (t < hd) b0f[off + t] = qv;
            }
        } else {
            uint raw_layer_off  = pc.layer * IDX_RAW_RING * hd2;
            uint pool_layer_off = pc.layer * (pc.ctx >> 2u) * hd2;
            bool replay_commit = (rmode & 0x40000000u) != 0u;
            bool tree_mode     = (rmode & 0x08000000u) != 0u;
            if (tree_mode && !replay_commit) {
                uint m = wg_id.y;
                if (m >= BATCH_M) return;
                uint pos = pos0 + m;
                float kv = (t < hd) ? b1f[m * hd + t] : 0.0f;
                float kv_hi = simd_shuffle_xor(kv, 1u);
                if (t < hd && (t & 1u) == 0u) {
                    b3u[raw_layer_off + (pos & IDX_RAW_MASK) * hd2 + (t >> 1u)] = as_type<uint>(half2(half(kv), half(kv_hi)));
                }
                return;
            }
            if (wg_id.y != 0u) return;
            if (replay_commit) {
                if (!tree_mode) return;
                uint n_kept = rmode & 0xFFu;
                uint path_lo = b7u[12];
                uint path_hi = (BATCH_M > 8u) ? b7u[15] : 0u;
                for (uint k = 0u; k < n_kept; ++k) {
                    uint src_s = (BATCH_M <= 8u)
                        ? ((path_lo >> (k * 4u)) & 7u)
                        : (((k < 8u ? path_lo : path_hi) >> ((k & 7u) * 4u)) & 15u);
                    uint pos = pos0 + k;
                    if (src_s != k) {
                        if (t < hd && (t & 1u) == 0u) {
                            b3u[raw_layer_off + (pos & IDX_RAW_MASK) * hd2 + (t >> 1u)] =
                                b3u[raw_layer_off + ((pos0 + src_s) & IDX_RAW_MASK) * hd2 + (t >> 1u)];
                        }
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    }
                    if ((pos & 3u) == 3u) {
                        uint b_start = pos - 3u;
                        float avg = 0.0f;
                        if (t < hd) {
                            uint pair_idx = t >> 1u;
                            bool is_hi = (t & 1u) != 0u;
                            for (uint j = 0u; j < 4u; ++j) {
                                half2 p = as_type<half2>(b3u[raw_layer_off + ((b_start + j) & IDX_RAW_MASK) * hd2 + pair_idx]);
                                avg += float(is_hi ? p.y : p.x);
                            }
                            avg *= 0.25f;
                        }
                        float ss = simd_sum(avg * avg);
                        if (lane == 0u) sm[warp] = ss;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3])) / float(hd) + pc.f0);
                        if (t < hd) avg = avg * sc * b2f[hd + t];
                        uint bp = ((b7u[3] & 0x80000000u) != 0u && b7u[4] == 1u)
                            ? ((b7u[5] + k >= 3u) ? (b7u[5] + k - 3u) : b_start)
                            : b_start;
                        avg = apply_partial_imrope(sm_rope, avg, t, bp, bp, bp, pc.n_rot, pc.f1);
                        float a_hi = simd_shuffle_xor(avg, 1u);
                        if (t < hd && (t & 1u) == 0u) {
                            b4u[pool_layer_off + (b_start >> 2u) * hd2 + (t >> 1u)] = as_type<uint>(half2(half(avg), half(a_hi)));
                        }
                    }
                }
                return;
            }
            for (uint m = 0u; m < rows; ++m) {
                uint pos = ms ? b7u[Q4_MS_POS_OFF + m] : (pos0 + m);
                uint rlo = raw_layer_off;
                uint plo = pool_layer_off;
                if (ms) {
                    uint sl = b7u[Q4_MS_SLOT_OFF + m];
                    rlo = (sl * b7u[15] + pc.layer * IDX_RAW_RING) * hd2;
                    plo = (sl * b7u[14] + pc.layer * (pc.ctx >> 2u)) * hd2;
                }
                float kv = (t < hd) ? b1f[m * hd + t] : 0.0f;
                float kv_hi = simd_shuffle_xor(kv, 1u);
                if (t < hd && (t & 1u) == 0u) {
                    b3u[rlo + (pos & IDX_RAW_MASK) * hd2 + (t >> 1u)] = as_type<uint>(half2(half(kv), half(kv_hi)));
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (!tree_mode && (pos & 3u) == 3u) {
                    uint b_start = pos - 3u;
                    float avg = 0.0f;
                    if (t < hd) {
                        uint pair_idx = t >> 1u;
                        bool is_hi = (t & 1u) != 0u;
                        for (uint k = 0u; k < 4u; ++k) {
                            half2 p = as_type<half2>(b3u[rlo + ((b_start + k) & IDX_RAW_MASK) * hd2 + pair_idx]);
                            avg += float(is_hi ? p.y : p.x);
                        }
                        avg *= 0.25f;
                    }
                    float ss = simd_sum(avg * avg);
                    if (lane == 0u) sm[warp] = ss;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3])) / float(hd) + pc.f0);
                    if (t < hd) avg = avg * sc * b2f[hd + t];
                    uint3 rp = read_mrope_b7(b7u, m, pos);
                    uint bp = (rp.x >= 3u) ? (rp.x - 3u) : b_start;
                    avg = apply_partial_imrope(sm_rope, avg, t, bp, bp, bp, pc.n_rot, pc.f1);
                    float a_hi = simd_shuffle_xor(avg, 1u);
                    if (t < hd && (t & 1u) == 0u) {
                        b4u[plo + (b_start >> 2u) * hd2 + (t >> 1u)] = as_type<uint>(half2(half(avg), half(a_hi)));
                    }
                }
            }
        }
        return;
    }

    if (op == QSA_OP_IDX_SCORE) {
        bool is_tree = (b7u[6] & 0x08000000u) != 0u;
        bool ms = (b7u[6] & Q4_RMODE_MULTISLOT) != 0u;
        uint m_lim = ((b7u[6] & 0xFFu) > 0u) ? min(BATCH_M, b7u[6] & 0xFFu) : BATCH_M;
        uint n_pool_max = is_tree ? (b7u[0] >> 2u) : ((b7u[0] + BATCH_M) >> 2u);
        if (ms) {
            uint maxp = 0u;
            for (uint m = 0u; m < m_lim; ++m) { maxp = max(maxp, b7u[Q4_MS_POS_OFF + m]); }
            n_pool_max = (maxp + 1u) >> 2u;
        }
        if (n_pool_max <= pc.top_blk) return;
        uint blk = wg_id.x * 8u + warp;
        if (blk >= n_pool_max) return;
        uint hd = pc.hd;
        uint hd2 = hd >> 1u;
        uint max_pool = pc.ctx >> 2u;
        if (ms) {
            for (uint tok_m = 0u; tok_m < m_lim; ++tok_m) {
                uint n_pool = (b7u[Q4_MS_POS_OFF + tok_m] + 1u) >> 2u;
                if (n_pool > pc.top_blk && blk < n_pool) {
                    uint k_off = ((b7u[Q4_MS_SLOT_OFF + tok_m] * b7u[14] + pc.layer * max_pool) + blk) * hd2 + lane * 2u;
                    half2 kp0 = as_type<half2>(b1u[k_off]);
                    half2 kp1 = as_type<half2>(b1u[k_off + 1u]);
                    float4 k4 = float4(float(kp0.x), float(kp0.y), float(kp1.x), float(kp1.y));
                    float score = 0.0f;
                    for (uint h = 0u; h < pc.n_head; ++h) {
                        uint q_off = (tok_m * pc.n_head + h) * hd + lane * 4u;
                        float4 q4 = *reinterpret_cast<device const float4*>(b0f + q_off);
                        score += max(simd_sum(dot(q4, k4)), 0.0f);
                    }
                    if (lane == 0u) {
                        b2f[tok_m * max_pool + blk] = score * pc.f1;
                    }
                }
            }
            return;
        }
        uint k_off = (pc.layer * max_pool + blk) * hd2 + lane * 2u;
        half2 kp0 = as_type<half2>(b1u[k_off]);
        half2 kp1 = as_type<half2>(b1u[k_off + 1u]);
        float4 k4 = float4(float(kp0.x), float(kp0.y), float(kp1.x), float(kp1.y));
        for (uint tok_m = 0u; tok_m < BATCH_M; ++tok_m) {
            uint n_pool = is_tree ? n_pool_max : ((b7u[0] + tok_m + 1u) >> 2u);
            if (n_pool > pc.top_blk && blk < n_pool) {
                float score = 0.0f;
                for (uint h = 0u; h < pc.n_head; ++h) {
                    uint q_off = (tok_m * pc.n_head + h) * hd + lane * 4u;
                    float4 q4 = *reinterpret_cast<device const float4*>(b0f + q_off);
                    score += max(simd_sum(dot(q4, k4)), 0.0f);
                }
                if (lane == 0u) {
                    b2f[tok_m * max_pool + blk] = score * pc.f1;
                }
            }
        }
        return;
    }

    if (op == QSA_OP_IDX_TOPK) {
        uint tok_m = wg_id.y;
        uint live_m = b7u[6] & 0xFFu;
        if (live_m != 0u && tok_m >= live_m) return;
        bool is_tree = (b7u[6] & 0x08000000u) != 0u;
        bool ms = (b7u[6] & Q4_RMODE_MULTISLOT) != 0u;
        uint pos = ms ? b7u[Q4_MS_POS_OFF + tok_m] : (b7u[0] + tok_m);
        uint n_pool = is_tree ? (b7u[0] >> 2u) : ((pos + 1u) >> 2u);
        if (n_pool <= pc.top_blk) return;
        uint max_pool = pc.ctx >> 2u;
        uint sbase = tok_m * max_pool;
        device const float* sc_ptr = b0f + sbase;
        const uint n_vec = n_pool >> 2u;
        device const packed_float4* sc_ptr4 = reinterpret_cast<device const packed_float4*>(sc_ptr);

        // Pass 1: 256-bin coarse histogram of h16 >> 7 (float4 vectorized).
        atomic_store_explicit(&sm_hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = t; v < n_vec; v += 256u) {
            float4 f = max(float4(sc_ptr4[v]), float4(0.0f));
            ushort4 h = as_type<ushort4>(half4(f)) & ushort4(0x7FFFu);
            if (h.x != 0u) atomic_fetch_add_explicit(&sm_hist[uint(h.x) >> 7u], 1u, memory_order_relaxed);
            if (h.y != 0u) atomic_fetch_add_explicit(&sm_hist[uint(h.y) >> 7u], 1u, memory_order_relaxed);
            if (h.z != 0u) atomic_fetch_add_explicit(&sm_hist[uint(h.z) >> 7u], 1u, memory_order_relaxed);
            if (h.w != 0u) atomic_fetch_add_explicit(&sm_hist[uint(h.w) >> 7u], 1u, memory_order_relaxed);
        }
        if ((n_vec << 2u) + t < n_pool) {
            uint h16 = uint(as_type<ushort>(half(max(sc_ptr[(n_vec << 2u) + t], 0.0f)))) & 0x7FFFu;
            if (h16 != 0u) atomic_fetch_add_explicit(&sm_hist[h16 >> 7u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint nz_tot = 0u;
            for (uint i = 0u; i < 256u; ++i) nz_tot += atomic_load_explicit(&sm_hist[i], memory_order_relaxed);
            uint h0 = atomic_load_explicit(&sm_hist[0], memory_order_relaxed) + (n_pool - nz_tot);
            atomic_store_explicit(&sm_hist[0], h0, memory_order_relaxed);
            uint acc = 0u, piv = 0u;
            for (int i = 255; i >= 0; --i) {
                uint c = atomic_load_explicit(&sm_hist[uint(i)], memory_order_relaxed);
                if (acc + c >= pc.top_blk) { piv = uint(i); break; }
                acc += c;
            }
            sm_piv_hi = piv;
            sm_rem_hi = pc.top_blk - acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint piv_hi = sm_piv_hi;
        uint rem_hi = sm_rem_hi;

        // Pass 2: 128-bin fine histogram inside `piv_hi` (float4 vectorized).
        if (t < 128u) atomic_store_explicit(&sm_hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = t; v < n_vec; v += 256u) {
            float4 f = max(float4(sc_ptr4[v]), float4(0.0f));
            ushort4 h = as_type<ushort4>(half4(f)) & ushort4(0x7FFFu);
            if (h.x != 0u && (uint(h.x) >> 7u) == piv_hi) atomic_fetch_add_explicit(&sm_hist[uint(h.x) & 127u], 1u, memory_order_relaxed);
            if (h.y != 0u && (uint(h.y) >> 7u) == piv_hi) atomic_fetch_add_explicit(&sm_hist[uint(h.y) & 127u], 1u, memory_order_relaxed);
            if (h.z != 0u && (uint(h.z) >> 7u) == piv_hi) atomic_fetch_add_explicit(&sm_hist[uint(h.z) & 127u], 1u, memory_order_relaxed);
            if (h.w != 0u && (uint(h.w) >> 7u) == piv_hi) atomic_fetch_add_explicit(&sm_hist[uint(h.w) & 127u], 1u, memory_order_relaxed);
        }
        if ((n_vec << 2u) + t < n_pool) {
            uint h16 = uint(as_type<ushort>(half(max(sc_ptr[(n_vec << 2u) + t], 0.0f)))) & 0x7FFFu;
            if (h16 != 0u && (h16 >> 7u) == piv_hi) atomic_fetch_add_explicit(&sm_hist[h16 & 127u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            if (piv_hi == 0u) {
                atomic_store_explicit(&sm_hist[0], n_pool, memory_order_relaxed);
                uint acc = 0u, piv_lo = 0u;
                for (int i = 127; i >= 0; --i) {
                    uint c = atomic_load_explicit(&sm_hist[uint(i)], memory_order_relaxed);
                    if (acc + c >= rem_hi) { piv_lo = uint(i); break; }
                    acc += c;
                }
                sm_piv_u16 = piv_lo;
            } else {
                uint acc = 0u, piv_lo = 0u;
                for (int i = 127; i >= 0; --i) {
                    uint c = atomic_load_explicit(&sm_hist[uint(i)], memory_order_relaxed);
                    if (acc + c >= rem_hi) { piv_lo = uint(i); break; }
                    acc += c;
                }
                sm_piv_u16 = (piv_hi << 7u) | piv_lo;
            }
            atomic_store_explicit(&sm_wr, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint piv = sm_piv_u16;
        uint obase = tok_m * pc.top_blk;

        // Pass 3: Single fused ascending scan (1,024 blocks/iter = 12x fewer barriers, zero 4th scan!).
        // Emits `h16 > piv` directly to `b1u` and buffers up to 512 lowest `h16 == piv` ties in `sm_eq`.
        threadgroup uint sm_gt_wcnt[8];
        threadgroup uint sm_gt_woff[8];
        threadgroup uint sm_eq_wcnt[8];
        threadgroup uint sm_eq_woff[8];
        threadgroup uint sm_gt_tot;
        threadgroup uint sm_eq_tot;
        threadgroup uint sm_eq[512];
        if (t == 0u) { sm_gt_tot = 0u; sm_eq_tot = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint eq_cap = min(pc.top_blk, 512u);
        for (uint b_base = 0u; b_base < n_pool; b_base += 1024u) {
            uint b0 = b_base + (t << 2u);
            uint gt_mask = 0u, eq_mask = 0u;
            bool need_eq = (sm_eq_tot < eq_cap);
            if (b0 + 3u < n_pool) {
                float4 f = max(float4(sc_ptr4[b0 >> 2u]), float4(0.0f));
                ushort4 h = as_type<ushort4>(half4(f)) & ushort4(0x7FFFu);
                gt_mask = uint(h.x > piv) | (uint(h.y > piv) << 1u) | (uint(h.z > piv) << 2u) | (uint(h.w > piv) << 3u);
                if (need_eq) {
                    eq_mask = uint(h.x == piv) | (uint(h.y == piv) << 1u) | (uint(h.z == piv) << 2u) | (uint(h.w == piv) << 3u);
                }
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    uint bk = b0 + k;
                    if (bk < n_pool) {
                        uint h16 = uint(as_type<ushort>(half(max(sc_ptr[bk], 0.0f)))) & 0x7FFFu;
                        if (h16 > piv) gt_mask |= (1u << k);
                        else if (need_eq && h16 == piv) eq_mask |= (1u << k);
                    }
                }
            }
            uint gt_c = popcount(gt_mask);
            uint eq_c = popcount(eq_mask);
            uint gt_in_sg = simd_prefix_exclusive_sum(gt_c);
            uint gt_sg = simd_sum(gt_c);
            uint eq_in_sg = simd_prefix_exclusive_sum(eq_c);
            uint eq_sg = simd_sum(eq_c);
            if (lane == 0u) {
                sm_gt_wcnt[warp] = gt_sg;
                sm_eq_wcnt[warp] = eq_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                uint rg = sm_gt_tot, re = sm_eq_tot;
                for (uint w = 0u; w < 8u; ++w) {
                    sm_gt_woff[w] = rg; rg += sm_gt_wcnt[w];
                    sm_eq_woff[w] = re; re += sm_eq_wcnt[w];
                }
                sm_gt_tot = rg;
                sm_eq_tot = re;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gt_mask != 0u) {
                uint dst = sm_gt_woff[warp] + gt_in_sg;
                for (uint k = 0u; k < 4u; ++k) {
                    if (((gt_mask >> k) & 1u) != 0u && dst < pc.top_blk) {
                        b1u[obase + dst++] = b0 + k;
                    }
                }
            }
            if (eq_mask != 0u) {
                uint dst = sm_eq_woff[warp] + eq_in_sg;
                for (uint k = 0u; k < 4u; ++k) {
                    if (((eq_mask >> k) & 1u) != 0u && dst < eq_cap) {
                        sm_eq[dst++] = b0 + k;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gt_done = min(sm_gt_tot, pc.top_blk);
        uint need = pc.top_blk - gt_done;
        for (uint i = t; i < need; i += 256u) {
            if (i < eq_cap) b1u[obase + gt_done + i] = sm_eq[i];
        }
        return;
    }

    if (op == QSA_OP_ATTN_GATE_Q || op == QSA_OP_ATTN_GATE_WHT_Q) {
        uint h = wg_id.x, tok_m = wg_id.y;
        uint rmode = b5u[6];
        bool ms = (rmode & Q4_RMODE_MULTISLOT) != 0u;
        uint live_m = rmode & 0xFFu;
        if (live_m != 0u && tok_m >= live_m) return;
        uint pos = ms ? b5u[Q4_MS_POS_OFF + tok_m] : (b5u[0] + tok_m);
        uint hd = pc.hd;
        uint hd2 = hd >> 1u;
        uint gqa_rep = pc.n_head / pc.n_kv;
        uint kvh = h / gqa_rep;
        uint q_off = (tok_m * pc.n_head + h) * hd;
        float qv = (t < hd) ? (b0f[q_off + t] * pc.f0) : 0.0f;

        uint head_u32 = (KV_FMT == 2u) ? 36u : ((KV_FMT == 1u) ? 68u : hd2);
        uint slot_stride = 2u * pc.n_kv * head_u32;
        uint kv_layer = ms ? (b5u[Q4_MS_SLOT_OFF + tok_m] * b5u[13] + pc.layer * pc.ctx) : (pc.layer * pc.ctx);
        uint k_layer_base = kv_layer * slot_stride + kvh * head_u32;
        uint v_layer_base = kv_layer * slot_stride + (pc.n_kv + kvh) * head_u32;

        float m_max = -3.4e38f;
        float l_sum = 0.0f;
        float acc   = 0.0f;

        uint pos0 = b5u[0];
        bool is_tree = (b5u[6] & 0x08000000u) != 0u;
        uint anc_mask = is_tree
            ? ((BATCH_M <= 8u)
                ? (((tok_m < 4u ? b5u[10] : b5u[11]) >> ((tok_m & 3u) * 8u)) & 0xFFu)
                : ((b5u[16u + (tok_m >> 1u)] >> ((tok_m & 1u) * 16u)) & 0xFFFFu))
            : 0xFFFFu;
        uint m_lim_t = ((b5u[6] & 0xFFu) > 0u) ? min(BATCH_M, b5u[6] & 0xFFu) : BATCH_M;
        uint end_pos = is_tree ? (pos0 + m_lim_t - 1u) : pos;
        uint n_pool = is_tree ? (pos0 >> 2u) : ((pos + 1u) >> 2u);
        if (n_pool <= pc.top_blk) {
            for (uint p = 0u; p <= end_pos; ++p) {
                if (is_tree && p >= pos0 && (((anc_mask >> (p - pos0)) & 1u) == 0u)) continue;
                uint p_off = p * slot_stride;
                float prod = simd_sum(qv * load_kv_b2(b2u, k_layer_base + p_off, t, warp, hd));
                if (lane == 0u) sm[warp] = prod;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float m_new = max(m_max, score);
                float alpha = exp(m_max - m_new);
                float w     = exp(score - m_new);
                acc   = acc * alpha + w * load_kv_b2(b2u, v_layer_base + p_off, t, warp, hd);
                l_sum = l_sum * alpha + w;
                m_max = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint sb_base = tok_m * pc.top_blk;
            for (uint bi = 0u; bi < pc.top_blk; ++bi) {
                uint p0 = b3u[sb_base + bi] << 2u;
                uint o0 = p0 * slot_stride, o1 = o0 + slot_stride, o2 = o1 + slot_stride, o3 = o2 + slot_stride;
                float qk0 = simd_sum(qv * load_kv_b2(b2u, k_layer_base + o0, t, warp, hd));
                float qk1 = simd_sum(qv * load_kv_b2(b2u, k_layer_base + o1, t, warp, hd));
                float qk2 = simd_sum(qv * load_kv_b2(b2u, k_layer_base + o2, t, warp, hd));
                float qk3 = simd_sum(qv * load_kv_b2(b2u, k_layer_base + o3, t, warp, hd));
                if (lane == 0u) { sm[warp] = qk0; sm1[warp] = qk1; sm2[warp] = qk2; sm3[warp] = qk3; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float s0 = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float s1 = (sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7]);
                float s2 = (sm2[0]+sm2[1]) + (sm2[2]+sm2[3]) + (sm2[4]+sm2[5]) + (sm2[6]+sm2[7]);
                float s3 = (sm3[0]+sm3[1]) + (sm3[2]+sm3[3]) + (sm3[4]+sm3[5]) + (sm3[6]+sm3[7]);
                float m_new = max(m_max, max(max(s0, s1), max(s2, s3)));
                float alpha = exp(m_max - m_new);
                float w0 = exp(s0 - m_new), w1 = exp(s1 - m_new), w2 = exp(s2 - m_new), w3 = exp(s3 - m_new);
                acc = acc * alpha
                    + w0 * load_kv_b2(b2u, v_layer_base + o0, t, warp, hd)
                    + w1 * load_kv_b2(b2u, v_layer_base + o1, t, warp, hd)
                    + w2 * load_kv_b2(b2u, v_layer_base + o2, t, warp, hd)
                    + w3 * load_kv_b2(b2u, v_layer_base + o3, t, warp, hd);
                l_sum = l_sum * alpha + (w0 + w1 + w2 + w3);
                m_max = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint p = (n_pool << 2u); p <= end_pos; ++p) {
                if (is_tree && p >= pos0 && (((anc_mask >> (p - pos0)) & 1u) == 0u)) continue;
                uint p_off = p * slot_stride;
                float prod = simd_sum(qv * load_kv_b2(b2u, k_layer_base + p_off, t, warp, hd));
                if (lane == 0u) sm[warp] = prod;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float m_new = max(m_max, score);
                float alpha = exp(m_max - m_new);
                float w     = exp(score - m_new);
                acc   = acc * alpha + w * load_kv_b2(b2u, v_layer_base + p_off, t, warp, hd);
                l_sum = l_sum * alpha + w;
                m_max = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float gv = (t < hd) ? b1f[q_off + t] : 0.0f;
        float out_v = (t < hd) ? ((acc / l_sum) / (1.0f + exp(-gv))) : 0.0f;
        if (pc.top_blk == 0x7FFFFFFFu && t < hd) { b1f[q_off + t] = out_v; }
        if (op == QSA_OP_ATTN_GATE_WHT_Q) {
            threadgroup float sm_wht[256];
            float wv = out_v;
            #pragma unroll
            for (uint st = 1u; st < 32u; st <<= 1u) {
                float o = simd_shuffle_xor(wv, st);
                wv = ((lane & st) == 0u) ? (wv + o) : (o - wv);
            }
            sm_wht[t] = wv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp < (hd >> 5u)) {
                uint base_w = warp & ~3u;
                uint sub_w = warp & 3u;
                float a0 = sm_wht[(base_w + 0u) * 32u + lane];
                float a1 = sm_wht[(base_w + 1u) * 32u + lane];
                float a2 = sm_wht[(base_w + 2u) * 32u + lane];
                float a3 = sm_wht[(base_w + 3u) * 32u + lane];
                out_v = ((sub_w == 0u) ? ((a0 + a1) + (a2 + a3))
                      :  (sub_w == 1u) ? ((a0 - a1) + (a2 - a3))
                      :  (sub_w == 2u) ? ((a0 + a1) - (a2 + a3))
                                       : ((a0 - a1) - (a2 - a3))) * 0.08838834764831844f;
                uint g = (tok_m * pc.n_head + h) * (hd >> 5u) + warp;
                warp_quant_store_b6_b7(out_v, lane, g, g, b6u, b7f);
            }
            return;
        }
        if (warp < (hd >> 5u)) {
            uint g = (tok_m * pc.n_head + h) * (hd >> 5u) + warp;
            warp_quant_store_b6_b7(out_v, lane, g, g, b6u, b7f);
        }
        return;
    }
}
