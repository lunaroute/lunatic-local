// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6
// LMTL_PUSH: 30
// M5+ (Apple10+) NAX causal GQA prefill attention for Qwen3.5-class HD=256 heads.
// Qwen35MetalEngine/GpuPrefill layout: A holds the interleaved Q+gate token rows,
// K and V are separate [position, kv_head, HD] half caches. BR=16 query rows,
// 32-key tiles, eight simdgroups; QK uses four 16x8x256 NAX tiles and PV uses
// eight 16x32x32 NAX tiles, with an FP32 online softmax between them.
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

constexpr constant uint BR = 16u;
constexpr constant uint HD = 256u;
constexpr constant uint HD2 = HD >> 1u;
constexpr constant uint SD = HD2 + 2u;
constexpr constant uint SDH = SD * 2u;
constexpr constant uint SCF = 34u;
constexpr constant uint SC = 18u;
constexpr constant uint SCH = SC * 2u;
constexpr constant uint SH_KV_SZ = 32u * SD;

struct Pc {
    uint op;
    uint pos;
    uint ctx;
    uint n_heads;
    uint n_kv;
    uint hd;
    float scale;
    uint meta;
};

kernel void main0(
    device const float* A       [[buffer(0)]],
    device float*       B       [[buffer(1)]],
    device uint*        K       [[buffer(2)]],
    device uint*        V       [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    device float*       scr     [[buffer(5)]],
    device const uint*  pos_buf [[buffer(6)]],
    constant Pc&        pc      [[buffer(30)]],
    uint3               tgid [[threadgroup_position_in_grid]],
    uint                tid  [[thread_index_in_threadgroup]],
    uint                lane [[thread_index_in_simdgroup]],
    uint                sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)B; (void)scr; (void)pos_buf;
#if USE_M5_NAX
    threadgroup half2 sh_q[BR * SD];
    threadgroup half2 sh_kv[SH_KV_SZ];
    threadgroup float sh_s[BR * SCF];
    threadgroup half2 sh_p[BR * SC];
    threadgroup float sh_m[BR];
    threadgroup float sh_l[BR];
    threadgroup float sh_alpha[BR];

    threadgroup half* sh_qh = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);
    threadgroup half* sh_ph = reinterpret_cast<threadgroup half*>(sh_p);

    uint q_tile = tgid.x / pc.n_heads;
    uint h = tgid.x - q_tile * pc.n_heads;
    uint n_tok = pc.meta & 0xFFFFu;
    uint q_base = q_tile * BR;
    if (q_base >= n_tok || h >= pc.n_heads || pc.hd != HD) { return; }
    uint q_len = min(BR, n_tok - q_base);
    uint rep = pc.n_heads / pc.n_kv;
    uint kvh = h / rep;
    uint q_stride = pc.n_heads * HD;
    uint pos0 = pc.pos;

    for (uint idx = tid; idx < BR * SCF; idx += 256u) { sh_s[idx] = 0.0f; }
    // Load Q (with gate) into threadgroup as half; the gate stays in A for the epilogue.
    for (uint idx = tid; idx < BR * HD2; idx += 256u) {
        uint qr = idx / HD2;
        uint col2 = idx % HD2;
        uint gt = q_base + qr;
        if (qr < q_len) {
            uint base = (gt * 2u * q_stride) + h * HD + col2 * 2u;
            float2 qv = float2(A[base], A[base + 1u]) * pc.scale;
            sh_q[qr * SD + col2] = half2(qv);
        } else {
            sh_q[qr * SD + col2] = half2(0.0h);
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

    uint max_kv = pos0 + q_base + q_len;
    device const half* K_h = reinterpret_cast<device const half*>(K);
    device const half* V_h = reinterpret_cast<device const half*>(V);
    uint nax_d = sg;

    for (uint k0 = 0u; k0 < max_kv; k0 += 32u) {
        uint k_len = min(32u, max_kv - k0);

        for (uint c = sg; c < 32u; c += 8u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint k_base = ((k0 + c) * pc.n_kv + kvh) * HD;
                for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                    sh_kv[dst + col2] = half2(K_h[k_base + col2 * 2u], K_h[k_base + col2 * 2u + 1u]);
                }
            } else {
                for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                    sh_kv[dst + col2] = half2(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Four simdgroups cover the 32 keys of this tile, eight keys each.
        if (nax_d < 4u) {
            uint c0 = nax_d * 8u;
            auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_qh, dextents<int32_t, 2>(int(HD), 16), array<int32_t, 2>{1, int(SDH)}
            );
            auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_kvh + c0 * SDH, dextents<int32_t, 2>(int(HD), 8), array<int32_t, 2>{1, int(SDH)}
            );
            auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                sh_s + c0, dextents<int32_t, 2>(8, 16), array<int32_t, 2>{1, int(SCF)}
            );
            op_qk.run(tQ, tK, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over the 32 keys; lanes of each simdgroup cover one query row.
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r = sg * 2u + rr;
            uint kp = k0 + lane;
            bool keep = (r < q_len) && (lane < k_len) && (kp <= pos0 + q_base + r);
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
            uint dst = c * SD;
            if (c < k_len) {
                uint v_base = ((k0 + c) * pc.n_kv + kvh) * HD;
                for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                    sh_kv[dst + col2] = half2(V_h[v_base + col2 * 2u], V_h[v_base + col2 * 2u + 1u]);
                }
            } else {
                for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                    sh_kv[dst + col2] = half2(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_ph, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(SCH)}
        );
        auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_kvh + nax_d * 32u, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(SDH)}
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

    device half* O_h = reinterpret_cast<device half*>(O);
    #pragma unroll
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coords = o_acc.get_multidimensional_index(i);
            uint d = nax_d * 32u + uint(coords[0]);
            uint r = uint(coords[1]);
            if (r < q_len && d < HD) {
                uint gt = q_base + r;
                float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                float gate = A[(gt * 2u + 1u) * q_stride + h * HD + d];
                float sig = 1.0f / (1.0f + exp(-gate));
                O_h[(gt * pc.n_heads + h) * HD + d] = half(o_acc[i] * inv_l * sig);
            }
        }
    }
#else
    (void)tgid; (void)tid; (void)lane; (void)sg;
#endif
}
