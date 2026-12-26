// LMTL_SLOTS: 0,1,2,3
// LMTL_PUSH: 30
// Native Apple Silicon Metal bidirectional FlashAttention-2 (`simdgroup_matrix`, Dh = 128)
// for the Nemotron 3.5 Transcribe PEE ASR branch.
// 4 simdgroups x 8 Q-rows = 32 Q-rows/WG (matching `PEE_ATTN_ROWS = 32`), BK = 32, WG = 128.
// SLM: sh_k[32*128] half (8 KiB) + sh_v[32*128] half (8 KiB) + sh_s[32*32] float (4 KiB) = 20 KiB.
// Push constants (`PcWhisper`): a0 = L, a1 = H, a2 = d (0 -> 128), a3 = keys (0 -> L), f0 = softmax scale.
// Q, K, V f16 [H, L, 128]; output f16 [L, H * d]. Grid: (ceil(L / 32), H, 1), WG = 128.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Pc {
    uint a0;
    uint a1;
    uint a2;
    uint a3;
    uint a4;
    uint a5;
    float f0;
    float f1;
};

kernel void main0(
    device float* b0 [[buffer(0)]],
    device float* b1 [[buffer(1)]],
    device float* b2 [[buffer(2)]],
    device float* b3 [[buffer(3)]],
    constant Pc& pc  [[buffer(30)]],
    uint tid         [[thread_index_in_threadgroup]],
    uint lane        [[thread_index_in_simdgroup]],
    uint sg          [[simdgroup_index_in_threadgroup]],
    uint3 tgid       [[threadgroup_position_in_grid]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D  = 128u;
    constexpr uint D4 = 32u;

    uint T = pc.a0;
    uint H = pc.a1;
    uint d_out = (pc.a2 == 0u) ? D : pc.a2;
    uint TK = (pc.a3 == 0u) ? T : min(pc.a3, T);
    if (T == 0u || TK == 0u) { return; }

    uint q0 = tgid.x * BQ;
    if (q0 >= T) { return; }
    uint h = tgid.y;

    threadgroup half  sh_k[BK * D];   // 8.0 KiB (also holds initial Q[32, 128] load)
    threadgroup half  sh_v[BK * D];   // 8.0 KiB
    threadgroup float sh_s[BQ * BK];  // 4.0 KiB (aliased with per-sg sh_p & epilogue staging)

    device const half* q_in = reinterpret_cast<device const half*>(b0) + h * T * D;
    device const half* k_in = reinterpret_cast<device const half*>(b1) + h * T * D;
    device const half* v_in = reinterpret_cast<device const half*>(b2) + h * T * D;
    device half* o_out = reinterpret_cast<device half*>(b3);

    if (tid < 64u) { sh_s[tid] = float(tid); }
    half hscale_log2 = half(pc.f0 * 1.4426950408889634f);
    for (uint idx4 = tid; idx4 < BQ * D4; idx4 += 128u) {
        uint r = idx4 >> 5u;
        uint d4 = idx4 & 31u;
        uint qt = q0 + r;
        half4 v = (qt < T)
            ? (reinterpret_cast<device const half4*>(q_in + qt * D)[d4] * hscale_log2)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(sh_k + r * D + (d4 << 2u)) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, sh_s, 8u, ulong2(0, 0), false);
    uint tr0 = uint(idx_m.thread_elements()[0]) >> 3u;
    uint tr1 = uint(idx_m.thread_elements()[1]) >> 3u;

    uint qr0 = sg * 8u;
    simdgroup_half8x8 mq[16];
    #pragma unroll
    for (uint dt = 0u; dt < 16u; ++dt) {
        simdgroup_load(mq[dt], sh_k + qr0 * D + dt * 8u, D, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_cur[8];
    float l_cur[8];
    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { m_cur[r] = -3.4e38f; l_cur[r] = 0.0f; }
    #pragma unroll
    for (uint dt = 0u; dt < 16u; ++dt) { o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

    threadgroup half* sh_p_sg = reinterpret_cast<threadgroup half*>(sh_s + qr0 * BK);

    for (uint k0 = 0u; k0 < TK; k0 += BK) {
        uint k_len = min(BK, TK - k0);
        for (uint idx4 = tid; idx4 < BK * D4; idx4 += 128u) {
            uint r = idx4 >> 5u;
            uint d4 = idx4 & 31u;
            bool ok = (r < k_len);
            half4 kv = ok ? reinterpret_cast<device const half4*>(k_in + (k0 + r) * D)[d4] : half4(0.0h);
            half4 vv = ok ? reinterpret_cast<device const half4*>(v_in + (k0 + r) * D)[d4] : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sh_k + r * D + (d4 << 2u)) = kv;
            *reinterpret_cast<threadgroup half4*>(sh_v + r * D + (d4 << 2u)) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 32] = Q_reg[8, 128] @ K[32, 128]^T
        #pragma unroll
        for (uint ct = 0u; ct < 4u; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint dt = 0u; dt < 16u; ++dt) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sh_k + (ct * 8u) * D + dt * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, mq[dt], mk, acc);
            }
            simdgroup_store(acc, sh_s + qr0 * BK + ct * 8u, BK, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float s_r[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            s_r[r] = (lane < k_len) ? sh_s[(qr0 + r) * BK + lane] : -3.4e38f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float m_blk = simd_max(s_r[r]);
            float m_new = max(m_cur[r], m_blk);
            float a = exp2(m_cur[r] - m_new);
            float p = (lane < k_len) ? exp2(s_r[r] - m_new) : 0.0f;
            float l_blk = simd_sum(p);
            l_cur[r] = l_cur[r] * a + l_blk;
            m_cur[r] = m_new;
            alpha[r] = a;
            sh_p_sg[r * BK + lane] = half(p);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            float a0 = alpha[tr0], a1 = alpha[tr1];
            #pragma unroll
            for (uint dt = 0u; dt < 16u; ++dt) {
                o_acc[dt].thread_elements()[0] *= a0;
                o_acc[dt].thread_elements()[1] *= a1;
            }
        }

        simdgroup_half8x8 mp[4];
        #pragma unroll
        for (uint kt = 0u; kt < 4u; ++kt) {
            simdgroup_load(mp[kt], sh_p_sg + kt * 8u, BK, ulong2(0, 0), false);
        }
        #pragma unroll
        for (uint dt = 0u; dt < 16u; ++dt) {
            #pragma unroll
            for (uint kt = 0u; kt < 4u; ++kt) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_v + (kt * 8u) * D + dt * 8u, D, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[dt], mp[kt], mv, o_acc[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float il0 = (l_cur[tr0] > 0.0f) ? (1.0f / l_cur[tr0]) : 0.0f;
    float il1 = (l_cur[tr1] > 0.0f) ? (1.0f / l_cur[tr1]) : 0.0f;
    #pragma unroll
    for (uint dt = 0u; dt < 16u; ++dt) {
        o_acc[dt].thread_elements()[0] *= il0;
        o_acc[dt].thread_elements()[1] *= il1;
        simdgroup_store(o_acc[dt], sh_s + qr0 * BK, BK, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint r = idx >> 3u;
            uint c = idx & 7u;
            uint qt = q0 + qr0 + r;
            uint col = dt * 8u + c;
            if (qt < T && col < d_out) {
                o_out[(qt * H + h) * d_out + col] = half(sh_s[(qr0 + r) * BK + c]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
