// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` Grouped MoE GEMM for NVFP4 (`gemm_nvfp4_moe.metal`)
// Exact-integer FP16 activations (`half(int8)`) + exact `E2M1 * ue4m3` (7-bit float -> 100% exact in `half`!)
// + FP32 per-block `sa` scaling -> BIT-EXACT DP4A PRECISION ON HARDWARE `simdgroup_matrix`!
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Pc {
    uint n_rows;         // rows per expert
    uint n_blocks64;     // k / 64
    uint act_stride_u32; // k / 4
    uint sa_stride;      // k / 32
    uint apply_rw;       // 0 for gate_up (act_row = slot>>3), 1 for down (act_row = slot)
};

constexpr constant uint STRIDE_H = 40u;
constexpr constant uint STRIDE2  = 20u;

constant half E2M1_H[16] = {
    0.0h, 1.0h, 2.0h, 3.0h, 4.0h, 6.0h, 8.0h, 12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h
};

// `ue4m3` has only 3 mantissa bits (`1.xxx * 2^(e-8)`), and `E2M1` (`0..12`) has at most 2 mantissa bits
// (`1.0` or `1.5`), so `E2M1 * ue4m3` has AT MOST 4 mantissa bits — 100.000% BIT-EXACT in IEEE-754 `half` (10 mantissa bits)!
inline half ue4m3_h(uint u) {
    if (u == 0u || u == 0x7Fu) return 0.0h;
    uint e = (u >> 3u) & 15u;
    uint m = u & 7u;
    if (e == 0u) return half(float(m) * (1.0f / 1024.0f));
    return half(as_type<float>(((e + 119u) << 23u) | (m << 20u)));
}

kernel void main0(
    device const uint2* codes2 [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int4*  act4   [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device const uint*  tlb    [[buffer(4)]],
    device const uint*  slb    [[buffer(5)]],
    device const float* wsb    [[buffer(6)]],
    device const float* rwb    [[buffer(7)]],
    device float*       outv   [[buffer(8)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint ti = wg_id.y;
    if (ti >= tlb[0]) return;

    threadgroup half2 sh_w[64u * STRIDE2]; // 5,120 B
    threadgroup half2 sh_a[32u * STRIDE2]; // 2,560 B
    threadgroup half2 pair_tab[256];       // 1,024 B
    threadgroup uint  sh_sl[32];           //   128 B
    threadgroup uint  sh_as[32];           //   128 B
    threadgroup float sh_sa[32];           //   128 B -> Total 9,088 B (8.88 KiB -> 3 WGs/core!)

    if (tid < 64u) {
        reinterpret_cast<threadgroup float*>(sh_w)[tid] = float(tid);
    }
    pair_tab[tid]        = half2(E2M1_H[tid & 15u],          E2M1_H[tid >> 4u]);
    pair_tab[tid + 128u] = half2(E2M1_H[(tid + 128u) & 15u], E2M1_H[(tid + 128u) >> 4u]);

    uint tb = 1u + ti * 3u;
    uint eid   = tlb[tb + 0u];
    uint start = tlb[tb + 1u];
    uint tlen  = tlb[tb + 2u];
    if (tid < 32u) {
        uint sl = (tid < tlen) ? slb[start + tid] : 0u;
        sh_sl[tid] = sl;
        sh_as[tid] = (pc.apply_rw == 0u) ? (sl >> 3u) : sl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, reinterpret_cast<threadgroup float*>(sh_w), 8u, ulong2(0, 0), false);
    uint rc0 = uint(idx_m.thread_elements()[0]);
    uint rc1 = uint(idx_m.thread_elements()[1]);
    uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half* sh_wh = reinterpret_cast<threadgroup half*>(sh_w);
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);

    uint row0 = wg_id.x * 64u;
    uint exp_row_base = eid * pc.n_rows;
    uint act_stride4  = pc.act_stride_u32 >> 2u;

    uint lr = tid >> 1u; // 0..63
    uint lh = tid & 1u;  // 0..1
    uint r_load = row0 + lr;

    uint sg_m = sg_id >> 1u; // 0..1 (32 rows per sg)
    uint sg_n = sg_id & 1u;  // 0..1 (16 slots per sg)
    uint r_off = sg_m * 32u;
    uint m_off = sg_n * 16u;

    float acc0[4][2];
    float acc1[4][2];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc0[r][0] = 0.0f; acc0[r][1] = 0.0f;
        acc1[r][0] = 0.0f; acc1[r][1] = 0.0f;
    }

    uint n_k32 = pc.n_blocks64 * 2u;
    for (uint k32 = 0u; k32 < n_k32; ++k32) {
        uint blk64  = k32 >> 1u;
        uint half_b = k32 & 1u;
        uint dst_w  = lr * STRIDE2 + lh * 8u;

        if (r_load < pc.n_rows) {
            uint2 v2 = codes2[(exp_row_base + r_load) * pc.n_blocks64 * 4u + blk64 * 4u + half_b * 2u + lh];
            uint pw  = params[(exp_row_base + r_load) * pc.n_blocks64 + blk64];
            half ds  = ue4m3_h((pw >> (half_b * 16u + lh * 8u)) & 0xFFu);
            uint x0 = v2.x & 0x0F0F0F0Fu, y0 = v2.y & 0x0F0F0F0Fu;
            uint x1 = (v2.x >> 4u) & 0x0F0F0F0Fu, y1 = (v2.y >> 4u) & 0x0F0F0F0Fu;
            sh_w[dst_w + 0u] = pair_tab[(x0 & 15u) | (((x0 >> 8u)  & 15u) << 4u)] * ds;
            sh_w[dst_w + 1u] = pair_tab[((x0 >> 16u) & 15u) | (((x0 >> 24u) & 15u) << 4u)] * ds;
            sh_w[dst_w + 2u] = pair_tab[(y0 & 15u) | (((y0 >> 8u)  & 15u) << 4u)] * ds;
            sh_w[dst_w + 3u] = pair_tab[((y0 >> 16u) & 15u) | (((y0 >> 24u) & 15u) << 4u)] * ds;
            sh_w[dst_w + 4u] = pair_tab[(x1 & 15u) | (((x1 >> 8u)  & 15u) << 4u)] * ds;
            sh_w[dst_w + 5u] = pair_tab[((x1 >> 16u) & 15u) | (((x1 >> 24u) & 15u) << 4u)] * ds;
            sh_w[dst_w + 6u] = pair_tab[(y1 & 15u) | (((y1 >> 8u)  & 15u) << 4u)] * ds;
            sh_w[dst_w + 7u] = pair_tab[((y1 >> 16u) & 15u) | (((y1 >> 24u) & 15u) << 4u)] * ds;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh_w[dst_w + j] = half2(0.0h);
        }

        if (tid < 64u) {
            uint am = tid >> 1u;
            uint ah = tid & 1u;
            uint dst_a = am * STRIDE2 + ah * 8u;
            if (am < tlen) {
                uint act_row = sh_as[am];
                if (ah == 0u) sh_sa[am] = asc[act_row * pc.sa_stride + k32];
                int4 a4 = act4[act_row * act_stride4 + k32 * 2u + ah];
                char4 c0 = as_type<char4>(a4.x), c1 = as_type<char4>(a4.y);
                char4 c2 = as_type<char4>(a4.z), c3 = as_type<char4>(a4.w);
                sh_a[dst_a + 0u] = half2(half(c0.x), half(c0.y));
                sh_a[dst_a + 1u] = half2(half(c0.z), half(c0.w));
                sh_a[dst_a + 2u] = half2(half(c1.x), half(c1.y));
                sh_a[dst_a + 3u] = half2(half(c1.z), half(c1.w));
                sh_a[dst_a + 4u] = half2(half(c2.x), half(c2.y));
                sh_a[dst_a + 5u] = half2(half(c2.z), half(c2.w));
                sh_a[dst_a + 6u] = half2(half(c3.x), half(c3.y));
                sh_a[dst_a + 7u] = half2(half(c3.z), half(c3.w));
            } else {
                if (ah == 0u) sh_sa[am] = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh_a[dst_a + j] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dp[4][2];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            dp[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[2];
            simdgroup_load(ma[0], sh_ah + (m_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            simdgroup_load(ma[1], sh_ah + (m_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, sh_wh + (r_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(dp[r][0], ma[0], mw, dp[r][0]);
                simdgroup_multiply_accumulate(dp[r][1], ma[1], mw, dp[r][1]);
            }
        }

        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            float sa0 = sh_sa[m_off + c * 8u + tr0];
            float sa1 = sh_sa[m_off + c * 8u + tr1];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                acc0[r][c] = fma(dp[r][c].thread_elements()[0], sa0, acc0[r][c]);
                acc1[r][c] = fma(dp[r][c].thread_elements()[1], sa1, acc1[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ws = wsb[eid];
    #pragma unroll
    for (uint c = 0u; c < 2u; ++c) {
        uint m0 = m_off + c * 8u + tr0;
        uint m1 = m_off + c * 8u + tr1;
        uint sl0 = (m0 < tlen) ? sh_sl[m0] : 0u;
        uint sl1 = (m1 < tlen) ? sh_sl[m1] : 0u;
        float s0 = ws * ((pc.apply_rw != 0u && m0 < tlen) ? rwb[sl0] : 1.0f);
        float s1 = ws * ((pc.apply_rw != 0u && m1 < tlen) ? rwb[sl1] : 1.0f);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint gr0 = row0 + r_off + r * 8u + tc0;
            uint gr1 = row0 + r_off + r * 8u + tc1;
            if (m0 < tlen && gr0 < pc.n_rows) outv[sl0 * pc.n_rows + gr0] = acc0[r][c] * s0;
            if (m1 < tlen && gr1 < pc.n_rows) outv[sl1 * pc.n_rows + gr1] = acc1[r][c] * s1;
        }
    }
}
