// LMTL_SLOTS: 0,1,2,3
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Bidirectional FlashAttention-2 for ViT (`qwen3vl` & `inkling2v`).
// 128 threads = 4 native 32-lane `simdgroup`s (each `simdgroup` handles 16 Q-rows x 32 K-cols!).
// Threadgroup SRAM: sh_q (11.0 KiB) + sh_kv (5.5 KiB) + sh_s (8.0 KiB) + sh_p (4.0 KiB) = 28.5 KiB < 32 KiB!
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Pc {
    uint op;
    uint a0; // N
    uint a1; // n_head
    uint a2; // d_head (<= 80: 64 for Inkling2v, 72 for Qwen3VL)
    uint a3;
    uint a4;
    float f0; // scale = 1 / sqrt(d_head)
    float f1;
};

constexpr constant uint BQ = 64u;
constexpr constant uint BK = 32u;
constexpr constant uint D_PAD = 80u;
constexpr constant uint D_STR = 88u; // +8 half pad

kernel void main0(
    device const float* b0f [[buffer(0)]],
    device const float* b1f [[buffer(1)]],
    device const float* b2f [[buffer(2)]],
    device uint* b3u [[buffer(3)]],
    constant Pc& pc [[buffer(30)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half  sh_q[BQ * D_STR];
    threadgroup half  sh_kv[BK * D_STR];
    threadgroup float sh_s[BQ * BK];
    threadgroup half  sh_p[BQ * BK];

    uint q0_blk = tgid.x * BQ;
    uint h = tgid.y;
    uint N = pc.a0;
    uint H = pc.a1;
    uint D = pc.a2;
    uint h_base = h * N * D;
    uint n_d8 = (D + 7u) >> 3u; // <= 10 (8 for D=64, 9 for D=72)

    // 1. Load Q[64, D_PAD] pre-scaled by `pc.f0` into sh_q
    for (uint idx = t; idx < BQ * D_PAD; idx += 128u) {
        uint qr = idx / D_PAD;
        uint d = idx - qr * D_PAD;
        uint q_tok = q0_blk + qr;
        float v = (q_tok < N && d < D) ? (b0f[h_base + q_tok * D + d] * pc.f0) : 0.0f;
        sh_q[qr * D_STR + d] = half(v);
    }

    // Each of the 4 simdgroups owns 16 Q-rows: q_row0 = sg * 16 (2 x 8-row tiles)
    uint q_row0 = sg * 16u;
    float m_cur[16];
    float l_cur[16];
    simdgroup_float8x8 o_acc[2][10];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        m_cur[r] = -3.4e38f;
        l_cur[r] = 0.0f;
    }
    #pragma unroll
    for (uint rt = 0u; rt < 2u; ++rt) {
        #pragma unroll
        for (uint dt = 0u; dt < 10u; ++dt) {
            o_acc[rt][dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k_start = 0u; k_start < N; k_start += BK) {
        uint k_len = min(BK, N - k_start);

        // 2a. Load K[32, D_PAD]
        for (uint idx = t; idx < BK * D_PAD; idx += 128u) {
            uint ki = idx / D_PAD;
            uint d = idx - ki * D_PAD;
            float v = (ki < k_len && d < D) ? b1f[h_base + (k_start + ki) * D + d] : 0.0f;
            sh_kv[ki * D_STR + d] = half(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. S[16, 32] = Q[16, D] * K[32, D]^T via 2x4 `simdgroup_float8x8` tiles
        simdgroup_float8x8 ms[2][4];
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                ms[rt][ct] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint kt = 0u; kt < n_d8; ++kt) {
            uint kd = kt * 8u;
            simdgroup_half8x8 mq0, mq1;
            simdgroup_load(mq0, sh_q + (q_row0 + 0u) * D_STR + kd, D_STR, ulong2(0, 0), false);
            simdgroup_load(mq1, sh_q + (q_row0 + 8u) * D_STR + kd, D_STR, ulong2(0, 0), false);
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sh_kv + (ct * 8u) * D_STR + kd, D_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms[0][ct], mq0, mk, ms[0][ct]);
                simdgroup_multiply_accumulate(ms[1][ct], mq1, mk, ms[1][ct]);
            }
        }
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_store(ms[rt][ct], sh_s + (q_row0 + rt * 8u) * BK + ct * 8u, BK, ulong2(0, 0), false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Online softmax across 16 Q-rows (32 lanes = 32 K-cols in 1 single pass per row!)
        float alpha_r[16];
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            uint ro = (q_row0 + r) * BK;
            float s = (lane < k_len) ? sh_s[ro + lane] : -3.4e38f;
            float m_blk = simd_max(s);
            float m_new = max(m_cur[r], m_blk);
            float alpha = exp(m_cur[r] - m_new);
            float p = (lane < k_len) ? exp(s - m_new) : 0.0f;
            l_cur[r] = l_cur[r] * alpha + simd_sum(p);
            m_cur[r] = m_new;
            alpha_r[r] = alpha;
            sh_p[ro + lane] = half(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Load V[32, D_PAD] into sh_kv, and build 2x `8x8` diagonal row-rescale matrices in sh_s!
        for (uint idx = t; idx < BK * D_PAD; idx += 128u) {
            uint ki = idx / D_PAD;
            uint d = idx - ki * D_PAD;
            float v = (ki < k_len && d < D) ? b2f[h_base + (k_start + ki) * D + d] : 0.0f;
            sh_kv[ki * D_STR + d] = half(v);
        }
        // Build diagonal 8x8 matrices for rt=0 and rt=1 in sh_s[(q_row0 + rt*8)*BK ..] (64 floats each)
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            threadgroup float* diag_buf = sh_s + (q_row0 + rt * 8u) * BK;
            for (uint i = lane; i < 64u; i += 32u) {
                uint dr = i >> 3u;
                uint dc = i & 7u;
                diag_buf[i] = (dr == dc) ? alpha_r[rt * 8u + dr] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_acc[rt][dt] = diag(alpha) * o_acc[rt][dt] + P * V via hardware simdgroup_multiply!
        simdgroup_float8x8 dmat[2];
        simdgroup_load(dmat[0], sh_s + (q_row0 + 0u) * BK, 8u, ulong2(0, 0), false);
        simdgroup_load(dmat[1], sh_s + (q_row0 + 8u) * BK, 8u, ulong2(0, 0), false);

        simdgroup_half8x8 mp[2][4];
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_load(mp[rt][ct], sh_p + (q_row0 + rt * 8u) * BK + ct * 8u, BK, ulong2(0, 0), false);
            }
        }
        for (uint dt = 0u; dt < n_d8; ++dt) {
            uint dd = dt * 8u;
            simdgroup_multiply(o_acc[0][dt], dmat[0], o_acc[0][dt]);
            simdgroup_multiply(o_acc[1][dt], dmat[1], o_acc[1][dt]);
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_kv + (ct * 8u) * D_STR + dd, D_STR, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[0][dt], mp[0][ct], mv, o_acc[0][dt]);
                simdgroup_multiply_accumulate(o_acc[1][dt], mp[1][ct], mv, o_acc[1][dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Stage O[16, D_PAD] via sh_s (16 * 80 floats = 1280 floats, fits inside sg's 16*32=512? Do per-dt 16x8 = 128 floats!)
    uint d2_stride = (H * D) >> 1u;
    uint h_off2 = (h * D) >> 1u;
    threadgroup float* sg_out = sh_s + q_row0 * BK; // 16 * 32 = 512 floats owned exclusively by this sg!
    for (uint dt = 0u; dt < n_d8; ++dt) {
        simdgroup_store(o_acc[0][dt], sg_out + 0u,  8u, ulong2(0, 0), false);
        simdgroup_store(o_acc[1][dt], sg_out + 64u, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 32 lanes write 16 rows x 4 half2 pairs = 64 half2 pairs (2 pairs per lane!)
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = it * 32u + lane; // 0..63
            uint r = idx >> 2u;         // 0..15
            uint p2 = idx & 3u;         // 0..3 (col pair within 8 cols)
            uint q_tok = q0_blk + q_row0 + r;
            uint d = dt * 8u + p2 * 2u;
            if (q_tok < N && d < D) {
                float inv_l = 1.0f / l_cur[r];
                float v0 = sg_out[r * 8u + p2 * 2u + 0u] * inv_l;
                float v1 = sg_out[r * 8u + p2 * 2u + 1u] * inv_l;
                b3u[q_tok * d2_stride + h_off2 + (d >> 1u)] = as_type<uint>(half2(half(v0), half(v1)));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
