// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for all 16 Qwen4 (`qwen4exp`) fused HC/PLE/GDN/MoE/BF16-GEMV/MTP ops (`qwen4_ops.metal`)
// - Hardware single-instruction `simd_sum`, `simd_max`, `simd_min` across all norms, routers, and quantizers
// - Threadgroup `float4` activation caching + `uint4` 128-bit weight loads in `Q4_OP_GEMV_BF16` (`w_router`, `w_ba`, `w_hc_down`, `w_hc_up`, `ple`)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;

constexpr constant uint Q4_OP_HC_NORM_Q          = 0u;
constexpr constant uint Q4_OP_HC_LO_SILU_Q       = 1u;
constexpr constant uint Q4_OP_HC_GATE_MIX_Q      = 2u;
constexpr constant uint Q4_OP_HC_COMBINE         = 3u;
constexpr constant uint Q4_OP_PLE_GATE_NORM      = 4u;
constexpr constant uint Q4_OP_PLE_CONV_ADD       = 5u;
constexpr constant uint Q4_OP_GDN_CONV_SILU      = 6u;
constexpr constant uint Q4_OP_GDN_QK_NORM_GB     = 7u;
constexpr constant uint Q4_OP_GDN_NORM_GATE_Q    = 8u;
constexpr constant uint Q4_OP_ROUTER_TOP8        = 9u;
constexpr constant uint Q4_OP_ROUTER_DEDUP       = 10u;
constexpr constant uint Q4_OP_SWIGLU_Q           = 11u;
constexpr constant uint Q4_OP_MOE_SHEXP_COMBINE  = 12u;
constexpr constant uint Q4_OP_GEMV_BF16          = 13u;
constexpr constant uint Q4_OP_MTP_PREP_Q         = 14u;
constexpr constant uint Q4_OP_HC_COMBINE_NORM_Q  = 15u;
constexpr constant uint Q4_OP_RMS_NORM_Q         = 16u;

struct Pc {
    uint  op;
    uint  a0;
    uint  a1;
    uint  a2;
    uint  a3;
    uint  a4;
    float f0;
    float f1;
};

inline void warp_quant_store(
    float val,
    uint lane,
    uint q8_blk_idx,
    uint sa_idx,
    device int*   out_q8,
    device float* out_sa
) {
    float amax = simd_max( fabs(val) );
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
        out_q8[q8_blk_idx * 8u + (lane >> 2u)] = int(packed);
    }
    if (lane == 0u) {
        out_sa[sa_idx] = d;
    }
}

inline float4 unpack_bf16_or_f16_x4(uint2 u01, bool is_f16) {
    if (is_f16) {
        half2 h0 = as_type<half2>(u01.x);
        half2 h1 = as_type<half2>(u01.y);
        return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
    } else {
        return float4(
            as_type<float>((u01.x & 0xFFFFu) << 16u),
            as_type<float>(u01.x & 0xFFFF0000u),
            as_type<float>((u01.y & 0xFFFFu) << 16u),
            as_type<float>(u01.y & 0xFFFF0000u)
        );
    }
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device float* b6f [[buffer(6)]],
    constant Pc&  pc  [[buffer(30)]],
    uint3         wg_id [[threadgroup_position_in_grid]],
    uint3         gid   [[thread_position_in_grid]],
    uint          t     [[thread_index_in_threadgroup]],
    uint          lane  [[thread_index_in_simdgroup]],
    uint          warp  [[simdgroup_index_in_threadgroup]]
) {
    device uint*   b0u  = reinterpret_cast<device uint*>(b0f);
    device uint2*  b0u2 = reinterpret_cast<device uint2*>(b0f);
    device uint*   b1u  = reinterpret_cast<device uint*>(b1f);
    device float4* b1v4 = reinterpret_cast<device float4*>(b1f);
    device uint*   b3u  = reinterpret_cast<device uint*>(b3f);
    device int*    b3i  = reinterpret_cast<device int*>(b3f);
    device uint*   b5u  = reinterpret_cast<device uint*>(b5f);
    device int*    b5i  = reinterpret_cast<device int*>(b5f);

    constexpr uint op_c = SPEC_OP;
    uint op = (op_c < 255u) ? op_c : pc.op;

#if SPEC_0 == 13u || SPEC_0 == 255u
    // Dedicated fast-path for `Q4_OP_GEMV_BF16` with 8 KiB `threadgroup float4` activation caching
    // for multi-row mode (`rows > 264`, e.g. `w_hc_up` 8192x256 across 40 layers!) and 128-bit `uint4` loads!
    if (op == Q4_OP_GEMV_BF16) {
        threadgroup float sm[4][8];
        threadgroup float4 sh_x[512]; // 8.0 KiB -> caches up to K = 2048 for M=1..4 (`BATCH_M * k4 <= 512`)!

        uint k4 = pc.a1 >> 2u;
        bool is_f16 = (pc.a3 != 0u);
        if (pc.a2 != 0u) {
            uint row = wg_id.x;
            if (row >= pc.a0) return;
            uint rbase4 = row * k4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            uint k8 = k4 >> 1u;
            device const uint4* w_u4 = reinterpret_cast<device const uint4*>(b0u2 + rbase4);
            for (uint i = t; i < k8; i += 256u) {
                uint4 u4 = w_u4[i];
                float4 wv0 = unpack_bf16_or_f16_x4(u4.xy, is_f16);
                float4 wv1 = unpack_bf16_or_f16_x4(u4.zw, is_f16);
                uint x_idx = i * 2u;
                acc0 = fma(dot(wv0, b1v4[x_idx]), 1.0f, fma(dot(wv1, b1v4[x_idx + 1u]), 1.0f, acc0));
                if (BATCH_M > 1u) acc1 += dot(wv0, b1v4[k4 + x_idx]) + dot(wv1, b1v4[k4 + x_idx + 1u]);
                if (BATCH_M > 2u) acc2 += dot(wv0, b1v4[2u * k4 + x_idx]) + dot(wv1, b1v4[2u * k4 + x_idx + 1u]);
                if (BATCH_M > 3u) acc3 += dot(wv0, b1v4[3u * k4 + x_idx]) + dot(wv1, b1v4[3u * k4 + x_idx + 1u]);
            }
            if ((k4 & 1u) != 0u && t == 0u) {
                uint last = k4 - 1u;
                float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + last], is_f16);
                acc0 += dot(wv, b1v4[last]);
                if (BATCH_M > 1u) acc1 += dot(wv, b1v4[k4 + last]);
                if (BATCH_M > 2u) acc2 += dot(wv, b1v4[2u * k4 + last]);
                if (BATCH_M > 3u) acc3 += dot(wv, b1v4[3u * k4 + last]);
            }
            acc0 = simd_sum(acc0);
            if (BATCH_M > 1u) acc1 = simd_sum(acc1);
            if (BATCH_M > 2u) acc2 = simd_sum(acc2);
            if (BATCH_M > 3u) acc3 = simd_sum(acc3);
            if (lane == 0u) {
                sm[0][warp] = acc0;
                if (BATCH_M > 1u) sm[1][warp] = acc1;
                if (BATCH_M > 2u) sm[2][warp] = acc2;
                if (BATCH_M > 3u) sm[3][warp] = acc3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                b2f[row] = (sm[0][0]+sm[0][1]) + (sm[0][2]+sm[0][3]) + (sm[0][4]+sm[0][5]) + (sm[0][6]+sm[0][7]);
                if (BATCH_M > 1u) b2f[pc.a0 + row] = (sm[1][0]+sm[1][1]) + (sm[1][2]+sm[1][3]) + (sm[1][4]+sm[1][5]) + (sm[1][6]+sm[1][7]);
                if (BATCH_M > 2u) b2f[2u * pc.a0 + row] = (sm[2][0]+sm[2][1]) + (sm[2][2]+sm[2][3]) + (sm[2][4]+sm[2][5]) + (sm[2][6]+sm[2][7]);
                if (BATCH_M > 3u) b2f[3u * pc.a0 + row] = (sm[3][0]+sm[3][1]) + (sm[3][2]+sm[3][3]) + (sm[3][4]+sm[3][5]) + (sm[3][6]+sm[3][7]);
            }
            return;
        }

        uint total_x4 = BATCH_M * k4;
        bool use_sh = (total_x4 <= 512u);
        if (use_sh) {
            for (uint i = t; i < total_x4; i += 256u) {
                sh_x[i] = b1v4[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint row = wg_id.x * 8u + warp;
        if (row >= pc.a0) return;
        uint rbase4 = row * k4;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (use_sh) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + i], is_f16);
                acc0 += dot(wv, sh_x[i]);
                if (BATCH_M > 1u) acc1 += dot(wv, sh_x[k4 + i]);
                if (BATCH_M > 2u) acc2 += dot(wv, sh_x[2u * k4 + i]);
                if (BATCH_M > 3u) acc3 += dot(wv, sh_x[3u * k4 + i]);
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + i], is_f16);
                acc0 += dot(wv, b1v4[i]);
                if (BATCH_M > 1u) acc1 += dot(wv, b1v4[k4 + i]);
                if (BATCH_M > 2u) acc2 += dot(wv, b1v4[2u * k4 + i]);
                if (BATCH_M > 3u) acc3 += dot(wv, b1v4[3u * k4 + i]);
            }
        }
        acc0 = simd_sum(acc0);
        if (BATCH_M > 1u) acc1 = simd_sum(acc1);
        if (BATCH_M > 2u) acc2 = simd_sum(acc2);
        if (BATCH_M > 3u) acc3 = simd_sum(acc3);
        if (lane == 0u) {
            b2f[row] = acc0;
            if (BATCH_M > 1u) b2f[pc.a0 + row] = acc1;
            if (BATCH_M > 2u) b2f[2u * pc.a0 + row] = acc2;
            if (BATCH_M > 3u) b2f[3u * pc.a0 + row] = acc3;
        }
        return;
    }
#endif

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup int   sm_eid[256];

    if (op == Q4_OP_HC_NORM_Q) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base = (tok_m * hc + s) * n;
        uint wbase = s * n;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float sc = rsqrt(tot / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = (tok_m * hc + s) * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b1f[wbase + i];
            b2f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_HC_LO_SILU_Q) {
        uint tok_m = wg_id.y;
        uint lr = pc.a0, stride = pc.a1, hc = pc.a2;
        uint src_base = tok_m * stride;
        uint n_grp = lr >> 5u;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float v = b0f[src_base + i] * pc.f0;
            float y = v / (1.0f + exp(-v));
            if (pc.a3 != 0u) b2f[tok_m * lr + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        if (hc != 0u && t < hc) {
            float iv = b0f[src_base + lr + t] * pc.f0;
            b1f[tok_m * hc + t] = 2.0f / (1.0f + exp(-iv));
        }
        return;
    }

    if (op == Q4_OP_HC_GATE_MIX_Q) {
        uint tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint n_grp = n >> 5u;
        uint g = wg_id.x * 8u + warp;
        if (g >= n_grp) return;
        uint i = g * 32u + lane;
        float acc = 0.0f;
        uint m_base = tok_m * hc * n + i;
        for (uint s = 0u; s < hc; ++s) {
            uint off = m_base + s * n;
            float gv = b1f[off];
            acc += b0f[off] / (1.0f + exp(-gv));
        }
        float y = acc * pc.f0;
        b2f[tok_m * n + i] = y;
        warp_quant_store(y, lane, tok_m * n_grp + g, tok_m * n_grp + g, b3i, b4f);
        return;
    }

    if (op == Q4_OP_HC_COMBINE) {
        uint idx = wg_id.x * 256u + t;
        uint n = pc.a0, hc = pc.a1;
        uint hc_dim = hc * n;
        if (idx >= hc_dim) return;
        uint tok_m = wg_id.y;
        uint s = idx / n;
        uint c = idx - s * n;
        b0f[tok_m * hc_dim + idx] += b1f[tok_m * n + c] * b2f[tok_m * hc + s];
        return;
    }

    if (op == Q4_OP_PLE_GATE_NORM) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint hc_dim = hc * n;
        uint base = (tok_m * hc + s) * n;
        uint wbase = s * n;

        float ssk = 0.0f, ssq = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float kv = b0f[base + i], qv = b1f[base + i];
            ssk = fma(kv, kv, ssk);
            ssq = fma(qv, qv, ssq);
        }
        ssk = simd_sum(ssk);
        ssq = simd_sum(ssq);
        if (lane == 0u) { sm0[warp] = ssk; sm1[warp] = ssq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tk = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float tq = (sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7]);
        float sck = rsqrt(tk / float(n) + pc.f0);
        float scq = rsqrt(tq / float(n) + pc.f0);

        float dotv = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float kn = b0f[base + i] * sck * b3f[wbase + i];
            float qn = b1f[base + i] * scq * b3f[hc_dim + wbase + i];
            dotv = fma(kn, qn, dotv);
        }
        dotv = simd_sum(dotv);
        if (lane == 0u) sm0[warp] = dotv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d = ((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * rsqrt(float(n));
        float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        float gate = 1.0f / (1.0f + exp(-(sgn * sqrt(max(fabs(d), 1e-6f)))));

        uint vbase = tok_m * n;
        float ssg = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float gv = b2f[vbase + i] * gate;
            b4f[base + i] = gv;
            ssg = fma(gv, gv, ssg);
        }
        ssg = simd_sum(ssg);
        if (lane == 0u) sm0[warp] = ssg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tg = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float scg = rsqrt(tg / float(n) + pc.f0);
        for (uint i = t; i < n; i += 256u) {
            b5f[base + i] = b4f[base + i] * scg * b3f[2u * hc_dim + wbase + i];
        }
        return;
    }

    if (op == Q4_OP_PLE_CONV_ADD) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint src_slot = b5u[1];
        uint n_slots  = max(b5u[2], 1u);
        uint so  = c * 9u;
        uint sso = src_slot * pc.a1 + so;
        float h0 = b2f[sso + 0u], h1 = b2f[sso + 1u], h2 = b2f[sso + 2u];
        float h3 = b2f[sso + 3u], h4 = b2f[sso + 4u], h5 = b2f[sso + 5u];
        float h6 = b2f[sso + 6u], h7 = b2f[sso + 7u], h8 = b2f[sso + 8u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            float x = b0f[m * ch + c];
            float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
            float co = acc / (1.0f + exp(-acc));
            b4f[m * ch + c] += b3f[m * ch + c] + co;
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
            uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
            uint dso = dst_slot * pc.a1 + so;
            b2f[dso + 0u] = h0; b2f[dso + 1u] = h1; b2f[dso + 2u] = h2;
            b2f[dso + 3u] = h3; b2f[dso + 4u] = h4; b2f[dso + 5u] = h5;
            b2f[dso + 6u] = h6; b2f[dso + 7u] = h7; b2f[dso + 8u] = h8;
        }
        return;
    }

    if (op == Q4_OP_GDN_CONV_SILU) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint src_slot = b5u[1];
        uint n_slots  = max(b5u[2], 1u);
        uint so  = pc.a1 + c * 3u;
        uint sso = src_slot * pc.a3 + so;
        float h0 = b2f[sso], h1 = b2f[sso + 1u], h2 = b2f[sso + 2u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            float x = b0f[m * pc.a2 + c];
            float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            b3f[m * ch + c] = y / (1.0f + exp(-y));
            h0 = h1; h1 = h2; h2 = x;
            uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
            uint dso = dst_slot * pc.a3 + so;
            b2f[dso] = h0; b2f[dso + 1u] = h1; b2f[dso + 2u] = h2;
        }
        return;
    }

    if (op == Q4_OP_GDN_QK_NORM_GB) {
        uint wg = wg_id.x, tok_m = wg_id.y;
        uint nk = pc.a0, hd = pc.a1, nv = pc.a2;
        if (wg < 2u * nk) {
            uint off = tok_m * pc.a3 + wg * hd;
            float v = (t < hd) ? b0f[off + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]);
            if (hd > 128u) tot += (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
            float inv = rsqrt(tot + pc.f0);
            if (t < hd) b0f[off + t] = v * inv;
        } else if (t < nv) {
            uint ba_off = tok_m * (2u * nv);
            float b_raw = b1f[ba_off + t];
            float a_raw = b1f[ba_off + nv + t] + b2f[t];
            float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + exp(a_raw));
            b4f[ba_off + t]      = b3f[t] * sp;
            b4f[ba_off + nv + t] = 1.0f / (1.0f + exp(-b_raw));
        }
        return;
    }

    if (op == Q4_OP_GDN_NORM_GATE_Q) {
        uint h = wg_id.x, tok_m = wg_id.y;
        uint hd = pc.a0, nv = pc.a1;
        uint d_off = (tok_m * nv + h) * hd;
        float v = (t < hd) ? b0f[d_off + t] : 0.0f;
        float ss = simd_sum(v * v);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]);
        if (hd > 128u) tot += (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float sc = rsqrt(tot / float(hd) + pc.f0);
        if (t < hd) {
            float zv = b1f[tok_m * pc.a3 + pc.a2 + h * hd + t];
            float gate_v = (pc.a4 != 0u) ? (zv / (1.0f + exp(-zv))) : (1.0f / (1.0f + exp(-zv)));
            float y  = (v * sc * b2f[t]) * gate_v;
            if ((pc.a4 & 2u) != 0u) { b5f[d_off + t] = y; }
            uint g   = (tok_m * nv + h) * (hd >> 5u) + warp;
            warp_quant_store(y, lane, g, g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_ROUTER_TOP8) {
        bool fuse_dedup = (pc.a2 != 0u);
        if (!fuse_dedup && warp != 0u) return;
        uint tok_m = fuse_dedup ? warp : wg_id.y;
        uint ne = pc.a0, k_sel = pc.a1;
        if (!fuse_dedup || warp < BATCH_M) {
            uint rb = tok_m * ne;
            uint ob = tok_m * k_sel;
            uint idx[8];
            float l[8], s_arr[8], w_sel[8];
            float mx = -3.4e38f;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                idx[c] = lane + c * 32u;
                l[c] = (idx[c] < ne) ? b0f[rb + idx[c]] : -3.4e38f;
                mx = max(mx, l[c]);
                w_sel[c] = 0.0f;
            }
            mx = simd_max(mx);
            float psum = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                float p = (idx[c] < ne) ? exp(l[c] - mx) : 0.0f;
                s_arr[c] = p;
                psum += p;
            }
            float inv_e = 1.0f / simd_sum(psum);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                s_arr[c] = (idx[c] < ne) ? (s_arr[c] * inv_e) : -1.0f;
            }

            float wsum = 0.0f;
            for (uint r = 0u; r < k_sel; ++r) {
                float lm = s_arr[0];
                uint  li = idx[0];
                #pragma unroll
                for (uint c = 1u; c < 8u; ++c) {
                    if (s_arr[c] > lm) { lm = s_arr[c]; li = idx[c]; }
                }
                float gm = simd_max(lm);
                uint cand = simd_min((lm == gm) ? li : 0xFFFFFFFFu);
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    if (idx[c] == cand) s_arr[c] = -1.0f;
                }
                if (lane == 0u) {
                    b3u[ob + r] = cand;
                    wsum += gm;
                    w_sel[r] = gm;
                }
            }
            if (lane == 0u) {
                float inv = pc.f0 / max(wsum, 6.103515625e-5f);
                for (uint r = 0u; r < k_sel; ++r) {
                    b4f[ob + r] = w_sel[r] * inv;
                }
            }
        }
        if (fuse_dedup) {
            sm_eid[t] = -1;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (t == 0u) {
                uint uniq = 0u;
                uint stride = 2u + BATCH_M;
                uint total_s = BATCH_M * k_sel;
                for (uint s = 0u; s < total_s; ++s) {
                    uint eid = b3u[s];
                    int idx = sm_eid[eid];
                    if (idx < 0) {
                        uint u = uniq++;
                        sm_eid[eid] = int(u);
                        uint ub = 1u + u * stride;
                        b5u[ub + 0u] = eid;
                        b5u[ub + 1u] = 1u;
                        b5u[ub + 2u] = s;
                    } else {
                        uint ub = 1u + uint(idx) * stride;
                        uint c  = b5u[ub + 1u];
                        b5u[ub + 2u + c] = s;
                        b5u[ub + 1u] = c + 1u;
                    }
                }
                b5u[0] = uniq;
            }
        }
        return;
    }

    if (op == Q4_OP_ROUTER_DEDUP) {
        sm_eid[t] = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint uniq = 0u;
            uint stride = 2u + BATCH_M;
            for (uint s = 0u; s < pc.a0; ++s) {
                uint eid = b0u[s];
                int idx = sm_eid[eid];
                if (idx < 0) {
                    uint u = uniq++;
                    sm_eid[eid] = int(u);
                    uint ub = 1u + u * stride;
                    b1u[ub + 0u] = eid;
                    b1u[ub + 1u] = 1u;
                    b1u[ub + 2u] = s;
                } else {
                    uint ub = 1u + uint(idx) * stride;
                    uint c  = b1u[ub + 1u];
                    b1u[ub + 2u + c] = s;
                    b1u[ub + 1u] = c + 1u;
                }
            }
            b1u[0] = uniq;
        }
        return;
    }

    if (op == Q4_OP_SWIGLU_Q) {
        uint g = wg_id.x * 8u + warp;
        if (g >= pc.a1) return;
        uint slot = wg_id.y;
        uint i = g * 32u + lane;
        float gv, uv;
        if (pc.a2 != 0u) {
            uint base = slot * (2u * pc.a0);
            gv = b0f[base + i];
            uv = b0f[base + pc.a0 + i];
        } else {
            uint off = slot * pc.a0 + i;
            gv = b0f[off];
            uv = b1f[off];
        }
        float y = (gv / (1.0f + exp(-gv))) * uv;
        if (pc.a3 != 0u) { b2f[slot * pc.a0 + i] = y; }
        uint qblk = slot * pc.a1 + g;
        warp_quant_store(y, lane, qblk, qblk, b3i, b4f);
        return;
    }

    if (op == Q4_OP_MOE_SHEXP_COMBINE) {
        uint tok_m = wg_id.y;
        uint n = pc.a0, k_exp = pc.a1, hc = pc.a2;
        uint cbase = tok_m * n;
        float gdot = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            gdot = fma(b2f[cbase + i], b3f[i], gdot);
        }
        gdot = simd_sum(gdot);
        if (lane == 0u) sm0[warp] = gdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = 1.0f / (1.0f + exp(-((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]))));

        float iw0 = b4f[tok_m * hc + 0u];
        float iw1 = (hc > 1u) ? b4f[tok_m * hc + 1u] : 0.0f;
        float iw2 = (hc > 2u) ? b4f[tok_m * hc + 2u] : 0.0f;
        float iw3 = (hc > 3u) ? b4f[tok_m * hc + 3u] : 0.0f;
        uint rbase = tok_m * hc * n;
        uint dbase = tok_m * k_exp * n;
        for (uint i = t; i < n; i += 256u) {
            float acc = sh_g * b1f[cbase + i];
            for (uint e = 0u; e < k_exp; ++e) {
                acc += b0f[dbase + e * n + i];
            }
            b5f[rbase + i] += acc * iw0;
            if (hc > 1u) b5f[rbase + n + i] += acc * iw1;
            if (hc > 2u) b5f[rbase + 2u * n + i] += acc * iw2;
            if (hc > 3u) b5f[rbase + 3u * n + i] += acc * iw3;
        }
        return;
    }

    if (op == Q4_OP_MTP_PREP_Q) {
        uint s = wg_id.x;
        uint n = pc.a0;
        uint sbase = s * n;
        float sse = 0.0f, ssh = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float ev = b0f[i], hv = b1f[sbase + i];
            sse = fma(ev, ev, sse);
            ssh = fma(hv, hv, ssh);
        }
        sse = simd_sum(sse);
        ssh = simd_sum(ssh);
        if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sce = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        float sch = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = s * (2u * n_grp);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float ye = b0f[i] * sce * b2f[i];
            float yh = b1f[sbase + i] * sch * b2f[n + sbase + i];
            if (pc.a2 != 0u) {
                b5f[s * (2u * n) + i] = ye;
                b5f[s * (2u * n) + n + i] = yh;
            }
            warp_quant_store(ye, lane, g_base + g, g_base + g, b3i, b4f);
            warp_quant_store(yh, lane, g_base + n_grp + g, g_base + n_grp + g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_HC_COMBINE_NORM_Q) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base  = (tok_m * hc + s) * n;
        uint sbase = tok_m * n;
        uint wbase = s * n;
        float iw = b2f[tok_m * hc + s];
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = fma(b1f[sbase + i], iw, b0f[base + i]);
            b0f[base + i] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = (tok_m * hc + s) * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b3f[wbase + i];
            b4f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b5i, b6f);
        }
        return;
    }

    if (op == Q4_OP_RMS_NORM_Q) {
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint base = tok_m * n;
        if (pc.a2 != 0u) {
            for (uint i = t; i < n; i += 256u) {
                b0f[base + i] += b5f[base + i];
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            if (pc.a1 != 0u) {
                v += b5f[base + i];
                b0f[base + i] = v;
            }
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b1f[i];
            b2f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        return;
    }
}
