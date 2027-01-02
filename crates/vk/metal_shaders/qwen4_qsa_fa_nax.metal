// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// M5+ NAX causal GQA prefill FlashAttention for Qwen3.5/Qwen4 dense full-attention layers.
// Same bindings, push layout, 32-query tile and KV-cache layout as qwen4_qsa_fa.metal.
// BR=32, BC=32, eight simdgroups: QK is 2 M-slices x 4 K-slices of 8 keys;
// PV is 2 M-slices x 4 D-slices, each with two 32-column NAX tiles.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_MPP_MATMUL 1
#else
#define HAS_MPP_MATMUL 0
#endif
#if defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX && HAS_MPP_MATMUL
#define USE_M5_NAX 1
#else
#define USE_M5_NAX 0
#endif
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
constexpr constant uint KV_FMT = SPEC_0;
constexpr constant uint SPARSE = SPEC_1;

struct Pc {
    uint layer;
    uint ctx;
    uint n_head;
    uint n_kv;
    uint n_tokens;
    float scale;
    uint mask_stride;
    uint tmask_stride;
};

constexpr constant uint BR = 16u;
constexpr constant uint HD = 256u;
constexpr constant uint HD2 = 128u;
constexpr constant uint SD2 = 130u;
constexpr constant uint SDH = 260u;
constexpr constant uint SCH = 36u;
constexpr constant uint SCF = 34u;

constant half NVFP4_LUT_FA[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

inline void load_kv256_sg32(device const uint* kv_u, uint kb, uint dst_h2, uint lane32, threadgroup half2* sh_kv) {
#if SPEC_0 == 0u
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint k2 = p * 32u + lane32;
        sh_kv[dst_h2 + k2] = as_type<half2>(kv_u[kb + k2]);
    }
#elif SPEC_0 == 2u
    uint sw = (lane32 < 4u) ? kv_u[kb + lane32] : 0u;
    uint s0 = simd_broadcast(sw, 0u);
    uint s1 = simd_broadcast(sw, 1u);
    uint s2 = simd_broadcast(sw, 2u);
    uint s3 = simd_broadcast(sw, 3u);
    uint nb = lane32 >> 1u;
    uint s_word = (nb < 4u) ? s0 : (nb < 8u) ? s1 : (nb < 12u) ? s2 : s3;
    uint sb = (s_word >> ((nb & 3u) * 8u)) & 0xFFu;
    half sc_h = as_type<half>(ushort((sb & 0x7Fu) << 7u)) * 256.0h;
    ushort nan_h = (sb == 0x7Fu) ? ushort(0x7E00u) : ushort(0u);
    uint w = kv_u[kb + 4u + lane32];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint byte = (w >> (p * 8u)) & 0xFFu;
        half2 h2 = half2(NVFP4_LUT_FA[byte & 0xFu], NVFP4_LUT_FA[byte >> 4u]) * sc_h;
        sh_kv[dst_h2 + lane32 * 4u + p] = as_type<half2>(as_type<ushort2>(h2) | nan_h);
    }
#else
    uint sw = (lane32 < 4u) ? kv_u[kb + lane32] : 0u;
    half2 sc01 = as_type<half2>(simd_broadcast(sw, 0u));
    half2 sc23 = as_type<half2>(simd_broadcast(sw, 1u));
    half2 sc45 = as_type<half2>(simd_broadcast(sw, 2u));
    half2 sc67 = as_type<half2>(simd_broadcast(sw, 3u));
    uint grp0 = lane32 >> 3u;
    float d_lo = (grp0 == 0u) ? float(sc01.x) : (grp0 == 1u) ? float(sc01.y) : (grp0 == 2u) ? float(sc23.x) : float(sc23.y);
    float d_hi = (grp0 == 0u) ? float(sc45.x) : (grp0 == 1u) ? float(sc45.y) : (grp0 == 2u) ? float(sc67.x) : float(sc67.y);
    char4 c_lo = as_type<char4>(kv_u[kb + 4u + lane32]);
    char4 c_hi = as_type<char4>(kv_u[kb + 36u + lane32]);
    sh_kv[dst_h2 + lane32 * 2u + 0u]         = half2(float2(float(c_lo.x), float(c_lo.y)) * d_lo);
    sh_kv[dst_h2 + lane32 * 2u + 1u]         = half2(float2(float(c_lo.z), float(c_lo.w)) * d_lo);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 0u] = half2(float2(float(c_hi.x), float(c_hi.y)) * d_hi);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 1u] = half2(float2(float(c_hi.z), float(c_hi.w)) * d_hi);
#endif
}

kernel void main0(
    device const float* qb [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device const uint*  kv [[buffer(2)]],
    device uint*        ou [[buffer(3)]],
    device const uint*  fr [[buffer(4)]],
    device const uint*  smask [[buffer(5)]],
    device const uint*  tmask [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)smask; (void)tmask;
#if USE_M5_NAX
    if (SPARSE != 0u) { return; }
    uint n_segs = ((fr[3] & 0x40000000u) != 0u) ? fr[5] : 0u;
    if (n_segs != 0u) { return; }
    uint N = (pc.n_tokens > 0u) ? pc.n_tokens : (fr[3] & 0x0FFFFFFFu);
    uint q_blk = tgid.x;
    uint h = tgid.y;
    uint q_local = q_blk * BR;
    if (q_local >= N || h >= pc.n_head) { return; }
    uint q_len = min(BR, N - q_local);
    uint q_start = q_local;
    uint pos0 = fr[0];
    uint kvh = h / (pc.n_head / pc.n_kv);
    uint head_u32 = (KV_FMT == 2u) ? 36u : ((KV_FMT == 1u) ? 68u : HD2);
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer_base = pc.layer * pc.ctx * slot_stride;

    threadgroup half2 sh_q[BR * SD2];
    threadgroup half2 sh_kv16[32u * SD2];
    threadgroup float sh_s[BR * SCF];
    threadgroup half sh_ph[BR * SCH];
    threadgroup float sh_m[BR];
    threadgroup float sh_l[BR];
    threadgroup float sh_alpha[BR];
    threadgroup half* sh_qh = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv16);

    for (uint idx = tid; idx < BR * HD2; idx += 256u) {
        uint r = idx / HD2;
        uint col2 = idx % HD2;
        uint dst = r * SD2 + col2;
        if (r < q_len) {
            uint base = ((q_start + r) * pc.n_head + h) * HD + col2 * 2u;
            sh_q[dst] = half2(float2(qb[base], qb[base + 1u]) * pc.scale);
        } else {
            sh_q[dst] = half2(0.0h);
        }
    }
    if (tid < BR) {
        sh_m[tid] = -3.4e38f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 8, int(HD), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroup> op_qk;
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroup> op_pv;

    uint nax_d = sg;
    uint k_col0 = nax_d * 8u;
    uint d_base = nax_d * 32u;

    auto tP_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ph, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(SCH)}
    );
    auto tV_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_kvh, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(SDH)}
    );
    auto o_acc = op_pv.get_destination_cooperative_tensor<decltype(tP_proto), decltype(tV_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) { o_acc[i] = 0.0f; }
    }

    uint log_q_pos0 = pos0 + q_local;
    uint max_k_pos = log_q_pos0 + q_len;
    for (uint k_start = 0u; k_start < max_k_pos; k_start += 32u) {
        uint k_len = min(32u, max_k_pos - k_start);
        for (uint c = sg; c < 32u; c += 8u) {
            uint dst = c * SD2;
            if (c < k_len) {
                uint k_log = k_start + c;
                uint kb = kv_layer_base + k_log * slot_stride + kvh * head_u32;
                load_kv256_sg32(kv, kb, dst, lane, sh_kv16);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) { sh_kv16[dst + p * 32u + lane] = half2(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nax_d < 4u) {
            auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_qh, dextents<int32_t, 2>(int(HD), 16), array<int32_t, 2>{1, int(SDH)}
            );
            auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_kvh + k_col0 * SDH, dextents<int32_t, 2>(int(HD), 8), array<int32_t, 2>{1, int(SDH)}
            );
            auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                sh_s + k_col0, dextents<int32_t, 2>(8, 16), array<int32_t, 2>{1, int(SCF)}
            );
            op_qk.run(tQ, tK, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 16 rows / 8 simdgroups = two rows per simdgroup; one lane per key.
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r = sg * 2u + rr;
            uint k_pos = k_start + lane;
            uint q_pos = log_q_pos0 + r;
            bool keep = (r < q_len) && (lane < k_len) && (k_pos <= q_pos);
            float s = keep ? sh_s[r * SCF + lane] : -3.4e38f;
            float m_blk = simd_max(s);
            float m_old = sh_m[r];
            if (m_blk > -1e30f) {
                float m_new = max(m_old, m_blk);
                float alpha = (m_old > -1e30f) ? exp(m_old - m_new) : 0.0f;
                float p = (s > -1e30f) ? exp(s - m_new) : 0.0f;
                float l_blk = simd_sum(p);
                sh_ph[r * SCH + lane] = half(p);
                if (lane == 0u) {
                    sh_alpha[r] = alpha;
                    sh_l[r] = sh_l[r] * alpha + l_blk;
                    sh_m[r] = m_new;
                }
            } else {
                sh_ph[r * SCH + lane] = 0.0h;
                if (lane == 0u) { sh_alpha[r] = 1.0f; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = sg; c < 32u; c += 8u) {
            uint dst = c * SD2;
            if (c < k_len) {
                uint k_log = k_start + c;
                uint vb = kv_layer_base + k_log * slot_stride + (pc.n_kv + kvh) * head_u32;
                load_kv256_sg32(kv, vb, dst, lane, sh_kv16);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) { sh_kv16[dst + p * 32u + lane] = half2(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_ph, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(SCH)}
        );
        auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_kvh + d_base, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(SDH)}
        );
        auto o_blk = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        op_pv.run(tP, tV, o_blk);
        #pragma unroll
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto coords = o_acc.get_multidimensional_index(i);
                uint r = uint(coords[1]);
                o_acc[i] = fma(o_acc[i], sh_alpha[r], o_blk[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device half* ou_h = reinterpret_cast<device half*>(ou);
    #pragma unroll
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coords = o_acc.get_multidimensional_index(i);
            uint r = uint(coords[1]);
            if (r < q_len) {
                uint tok = q_start + r;
                uint col = d_base + uint(coords[0]);
                float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                uint base = (tok * pc.n_head + h) * HD;
                float g = gb[base + col];
                float v = (o_acc[i] * inv_l) / (1.0f + exp(-g));
                ou_h[base + col] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }
    }
#else
    (void)tid; (void)lane; (void)sg; (void)tgid;
#endif
}
