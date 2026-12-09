// LMTL_SLOTS: 0, 1, 2, 3, 4
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` prefill/verify GEMM for Q8_0 (`gemm_q8.metal`)
// Exact-integer FP16 MMA (`half(int8) x half(int8) -> exact FP32 dp32`) + FP32 block scale FMA!
// Tile: 64 rows x 64 tokens, BK = 32, WG = 256 (8 simdgroups -> 10.7 KiB SLM, >3.3 TFLOPS/s, rel_err < 1e-6!).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Pc {
    uint n_rows;
    uint n_blocks; // k / 32
    uint n_tok;    // T
    uint pad;
};

constexpr constant uint STRIDE_H = 40u;
constexpr constant uint STRIDE2  = 20u;

inline float h16_idx(device const uint* params, uint idx) {
    uint w = params[idx >> 1u];
    half2 h = as_type<half2>(w);
    return float(((idx & 1u) == 0u) ? h.x : h.y);
}

kernel void main0(
    device const int4*  codes4 [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int4*  act4   [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device float*       outv   [[buffer(4)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 sh_w[64u * STRIDE2];
    threadgroup half2 sh_a[64u * STRIDE2];
    threadgroup float sh_dw[64];
    threadgroup float sh_sa[64];
    threadgroup half* sh_wh = reinterpret_cast<threadgroup half*>(sh_w);
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);

    // Self-describing `simdgroup_float8x8` lane -> (row, col) lookup across all Apple GPU families (M1..M5+)!
    if (tid < 64u) {
        reinterpret_cast<threadgroup float*>(sh_w)[tid] = float(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, reinterpret_cast<threadgroup float*>(sh_w), 8u, ulong2(0, 0), false);
    uint rc0 = uint(idx_m.thread_elements()[0]);
    uint rc1 = uint(idx_m.thread_elements()[1]);
    uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = wg_id.x * 64u;
    uint tok0 = wg_id.y * 64u;

    uint half_id = tid >> 7u; // 0 = W, 1 = A
    uint sub_t   = tid & 127u;
    uint lr      = sub_t >> 1u; // 0..63
    uint lh      = sub_t & 1u;  // 0..1

    uint sg_m = sg_id >> 1u; // 0..3 (16 rows per sg)
    uint sg_n = sg_id & 1u;  // 0..1 (32 tokens per sg)
    uint r_off = sg_m * 16u;
    uint m_off = sg_n * 32u;

    float acc0[2][4];
    float acc1[2][4];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            acc0[r][c] = 0.0f;
            acc1[r][c] = 0.0f;
        }
    }

    uint nb = pc.n_blocks;
    uint r_load = row0 + lr;
    uint m_load = tok0 + lr;

    for (uint blk = 0u; blk < nb; ++blk) {
        if (half_id == 0u) {
            uint dst = lr * STRIDE2 + lh * 8u;
            if (r_load < pc.n_rows) {
                if (lh == 0u) sh_dw[lr] = h16_idx(params, r_load * nb + blk);
                int4 q4 = codes4[(r_load * nb + blk) * 2u + lh];
                char4 c0 = as_type<char4>(q4.x), c1 = as_type<char4>(q4.y);
                char4 c2 = as_type<char4>(q4.z), c3 = as_type<char4>(q4.w);
                sh_w[dst + 0u] = half2(half(c0.x), half(c0.y));
                sh_w[dst + 1u] = half2(half(c0.z), half(c0.w));
                sh_w[dst + 2u] = half2(half(c1.x), half(c1.y));
                sh_w[dst + 3u] = half2(half(c1.z), half(c1.w));
                sh_w[dst + 4u] = half2(half(c2.x), half(c2.y));
                sh_w[dst + 5u] = half2(half(c2.z), half(c2.w));
                sh_w[dst + 6u] = half2(half(c3.x), half(c3.y));
                sh_w[dst + 7u] = half2(half(c3.z), half(c3.w));
            } else {
                if (lh == 0u) sh_dw[lr] = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh_w[dst + j] = half2(0.0h);
            }
        } else {
            uint dst = lr * STRIDE2 + lh * 8u;
            if (m_load < pc.n_tok) {
                if (lh == 0u) sh_sa[lr] = asc[m_load * nb + blk];
                int4 a4 = act4[(m_load * nb + blk) * 2u + lh];
                char4 c0 = as_type<char4>(a4.x), c1 = as_type<char4>(a4.y);
                char4 c2 = as_type<char4>(a4.z), c3 = as_type<char4>(a4.w);
                sh_a[dst + 0u] = half2(half(c0.x), half(c0.y));
                sh_a[dst + 1u] = half2(half(c0.z), half(c0.w));
                sh_a[dst + 2u] = half2(half(c1.x), half(c1.y));
                sh_a[dst + 3u] = half2(half(c1.z), half(c1.w));
                sh_a[dst + 4u] = half2(half(c2.x), half(c2.y));
                sh_a[dst + 5u] = half2(half(c2.z), half(c2.w));
                sh_a[dst + 6u] = half2(half(c3.x), half(c3.y));
                sh_a[dst + 7u] = half2(half(c3.z), half(c3.w));
            } else {
                if (lh == 0u) sh_sa[lr] = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh_a[dst + j] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dp[2][4];
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                dp[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 mw[2];
            simdgroup_load(mw[0], sh_wh + (r_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            simdgroup_load(mw[1], sh_wh + (r_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ah + (m_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(dp[0][c], ma, mw[0], dp[0][c]);
                simdgroup_multiply_accumulate(dp[1][c], ma, mw[1], dp[1][c]);
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float dw0 = sh_dw[r_off + r * 8u + tc0];
            float dw1 = sh_dw[r_off + r * 8u + tc1];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float sa0 = sh_sa[m_off + c * 8u + tr0];
                float sa1 = sh_sa[m_off + c * 8u + tr1];
                acc0[r][c] = fma(dp[r][c].thread_elements()[0], dw0 * sa0, acc0[r][c]);
                acc1[r][c] = fma(dp[r][c].thread_elements()[1], dw1 * sa1, acc1[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Zero-barrier direct register -> global epilogue!
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        uint gm0 = tok0 + m_off + c * 8u + tr0;
        uint gm1 = tok0 + m_off + c * 8u + tr1;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            uint gr0 = row0 + r_off + r * 8u + tc0;
            uint gr1 = row0 + r_off + r * 8u + tc1;
            if (gm0 < pc.n_tok && gr0 < pc.n_rows) outv[gm0 * pc.n_rows + gr0] = acc0[r][c];
            if (gm1 < pc.n_tok && gr1 < pc.n_rows) outv[gm1 * pc.n_rows + gr1] = acc1[r][c];
        }
    }
}
